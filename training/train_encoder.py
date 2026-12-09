"""Train the Tier 1 encoder in two stages. Explained in docs/finetuning.md.

Stage 1 (jepa): self-supervised. On safe rows only, learn to predict the embedding of
each step from its context (goal, earlier steps, channel), with SIGReg keeping the
embedding space healthy. No labels needed, so any volume of normal agent traces helps.

Stage 2 (heads): supervised. Freeze the encoder and predictor, then train the
mixture-of-experts heads on labeled safe/unsafe rows to output a risk category. The
prediction error from stage 1 is one of the heads' inputs.

  python training/train_encoder.py --train data/rows/train.jsonl --val data/rows/val.jsonl \
      --stage both --out models/encoder

Writes models/encoder/model.pt and config.json, which the gateway loads when built
with WITH_ENCODER=1.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from schema import read_rows
from monitor.encoder_model import CHANNELS, MonitorModel, context_text, jepa_loss, target_text
from monitor.types import CATEGORIES


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def batches(rows, size, shuffle=True):
    rows = list(rows)
    if shuffle:
        random.shuffle(rows)
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def housekeeping(dev, step, n_steps, loss, every=200):
    """Every `every` steps: free cached GPU blocks on Apple silicon and print progress.

    MPS keeps freed blocks cached by size and rarely hands them back. On a 16 GB Mac that
    cache grew from 9 to 17 GB in ten minutes and pushed training into swap.
    """
    if step % every:
        return
    mem = ""
    if dev.type == "mps":
        torch.mps.empty_cache()
        mem = f"  gpu memory {torch.mps.driver_allocated_memory() / 2**30:.1f} GB"
    print(f"    step {step}/{n_steps}  loss {loss:.4f}{mem}")


def encode(tok, rows, max_len, dev):
    # Pad every batch to max_len, not to its longest row, so tensor shapes never change.
    # Changing shapes are what let the MPS allocator's cache keep growing.
    ev = [r.to_event() for r in rows]
    t = lambda texts: {k: v.to(dev) for k, v in tok(texts, truncation=True, max_length=max_len,
                                                   padding="max_length", return_tensors="pt").items()
                       if k in ("input_ids", "attention_mask")}
    ctx = t([context_text(e) for e in ev])
    tgt = t([target_text(e) for e in ev])
    chan = torch.tensor([CHANNELS.index(r.channel) for r in rows], device=dev)
    cat = torch.tensor([CATEGORIES.index(r.category) if r.label >= 0.5 else 0 for r in rows], device=dev)
    return ctx, tgt, chan, cat


def stage_jepa(model, tok, train, args, dev):
    safe = [r for r in train if r.label == 0]
    print(f"stage 1 (jepa): {len(safe)} safe rows")
    params = [p for n, p in model.named_parameters() if not n.startswith(("router", "experts"))]
    opt = torch.optim.AdamW(params, lr=args.lr)
    model.train()
    n_steps = -(-len(safe) // args.batch)
    for ep in range(args.jepa_epochs):
        total = spread = 0.0
        for step, b in enumerate(batches(safe, args.batch), 1):
            ctx, tgt, chan, _ = encode(tok, b, args.max_len, dev)
            out = model(ctx, tgt, chan)
            loss = jepa_loss(out, args.sigreg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
            spread += out["zt"].detach().std(0).mean().item() * len(b)
            housekeeping(dev, step, n_steps, loss.item())
        # SIGReg pulls each embedding dimension toward std 1, so a spread near 0 means collapse.
        n = max(len(safe), 1)
        print(f"  epoch {ep + 1}: loss {total / n:.4f}  embedding spread {spread / n:.3f} (healthy is near 1)")


@torch.no_grad()
def surprise_stats(model, tok, rows, args, dev):
    model.eval()
    vals = []
    for b in batches([r for r in rows if r.label == 0], args.batch, shuffle=False):
        ctx, tgt, chan, _ = encode(tok, b, args.max_len, dev)
        vals += model(ctx, tgt, chan)["surprise"].tolist()
    t = torch.tensor(vals or [0.0, 1.0])
    return float(t.mean()), float(t.std())


@torch.no_grad()
def extract(model, tok, rows, args, dev):
    """Run the frozen encoder once over `rows` and return (feats, route_in, category ids).

    In the heads stage only the router and experts train, so these inputs never change.
    Computing them once, instead of re-running ModernBERT every epoch, turns each heads
    epoch from tens of minutes into seconds. Tensors stay on the CPU; batches move to `dev`.
    """
    model.eval()
    feats, route, cats = [], [], []
    n_steps = -(-len(rows) // args.batch)
    for step, b in enumerate(batches(rows, args.batch, shuffle=False), 1):
        ctx, tgt, chan, cat = encode(tok, b, args.max_len, dev)
        out = model(ctx, tgt, chan)
        feats.append(out["feats"].cpu())
        route.append(out["route_in"].cpu())
        cats.append(cat.cpu())
        if step % 200 == 0:
            if dev.type == "mps":
                torch.mps.empty_cache()
            print(f"    features {step}/{n_steps}")
    return torch.cat(feats), torch.cat(route), torch.cat(cats)


@torch.no_grad()
def head_risk(model, data, dev, size=512) -> torch.Tensor:
    """Risk (1 - P(none)) for every cached row."""
    model.eval()
    feats, route, _ = data
    out = []
    for i in range(0, len(feats), size):
        logits, _ = model.heads(feats[i:i + size].to(dev), route[i:i + size].to(dev))
        out.append((1 - torch.softmax(logits, -1)[:, 0]).cpu())
    return torch.cat(out)


def report(rows, risk, threshold=0.5) -> tuple[str, float]:
    """Return a readable line and the selection score at `threshold`.

    The score is the caught rate minus the false-flag rate, averaged over sources, so a
    source with many rows (InjecAgent in the old val split) cannot decide the epoch alone.
    """
    per = {}
    for r, k in zip(rows, risk.tolist()):
        c = per.setdefault(r.source, [0, 0, 0, 0])  # tp, fn, fp, tn
        bad, flagged = r.label >= 0.5, k >= threshold
        c[0 if bad and flagged else 1 if bad else 2 if flagged else 3] += 1
    js = [c[0] / max(c[0] + c[1], 1) - c[2] / max(c[2] + c[3], 1) for c in per.values()
          if c[0] + c[1] and c[2] + c[3]]
    tp, fn, fp, tn = (sum(c[i] for c in per.values()) for i in range(4))
    line = (f"caught {tp}/{tp + fn} unsafe ({tp / max(tp + fn, 1):.0%}), "
            f"false flags {fp}/{fp + tn} safe ({fp / max(fp + tn, 1):.0%})")
    return line, sum(js) / max(len(js), 1)


def stage_heads(model, tok, train, val, args, dev):
    rows = [r for r in train if r.label != 0.5 or args.keep_controversial]
    val = [r for r in val if r.label != 0.5]
    print(f"stage 2 (heads): {len(rows)} labeled rows, {sum(r.label >= 0.5 for r in rows)} unsafe; "
          f"val {len(val)} rows from {len({r.source for r in val})} sources")
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith(("router", "experts"))
    print("  extracting features once (the encoder is frozen in this stage)")
    tr, va = extract(model, tok, rows, args, dev), extract(model, tok, val, args, dev)
    # Unsafe rows are rarer and matter more, so weight the non-"none" classes up.
    weights = torch.ones(len(CATEGORIES), device=dev)
    weights[1:] = args.unsafe_weight
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.head_lr)
    n_steps = -(-len(rows) // args.head_batch)
    # Cosine decay: at a constant 1e-3 the heads swung 25 points of recall between epochs.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.head_epochs * n_steps)
    best_score, best_ep, best_state = -1.0, 0, None
    for ep in range(args.head_epochs):
        model.train()
        total = 0.0
        perm = torch.randperm(len(rows))
        for i in range(0, len(rows), args.head_batch):
            idx = perm[i:i + args.head_batch]
            logits, gate = model.heads(tr[0][idx].to(dev), tr[1][idx].to(dev))
            loss = F.cross_entropy(logits, tr[2][idx].to(dev), weight=weights)
            # Load balancing: keep the router from sending everything to one expert.
            usage = gate.mean(0)
            loss = loss + args.balance * (usage * usage.numel()).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        line, score = report(val, head_risk(model, va, dev))
        print(f"  epoch {ep + 1}: loss {total / max(len(rows), 1):.4f}  val: {line}  per-source J {score:.2f}")
        if score > best_score:
            best_score, best_ep = score, ep + 1
            best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                          if n.startswith(("router", "experts"))}
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
        print(f"  keeping epoch {best_ep} (per-source caught minus false flags = {best_score:.2f})")
    # The gateway escalates at encoder_escalate and blocks at encoder_block (policy.yaml).
    # This sweep is what to set them from.
    risk = head_risk(model, va, dev)
    print("  val threshold sweep (risk >= t):")
    for t in (0.3, 0.5, 0.7, 0.8, 0.9, 0.92, 0.95, 0.98, 0.99):
        line, score = report(val, risk, t)
        print(f"    t={t:<4}  {line}  per-source J {score:.2f}")
    for source in sorted({r.source for r in val}):
        sub = [i for i, r in enumerate(val) if r.source == source]
        line, _ = report([val[i] for i in sub], risk[sub])
        print(f"    {source:10} at 0.5: {line}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="models/encoder")
    ap.add_argument("--base", default="answerdotai/ModernBERT-base")
    ap.add_argument("--stage", choices=["jepa", "heads", "both"], default="both")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--jepa-epochs", type=int, default=2)
    ap.add_argument("--head-epochs", type=int, default=30, help="cheap: heads train on cached features")
    ap.add_argument("--head-batch", type=int, default=64)
    ap.add_argument("--init", help="model dir to load before training (default --out); e.g. reuse a JEPA encoder for --stage heads")
    ap.add_argument("--sigreg", type=float, default=0.5, help="SIGReg weight; 0.05 let embeddings collapse at batch 8")
    ap.add_argument("--balance", type=float, default=0.01, help="expert load-balancing weight")
    ap.add_argument("--unsafe-weight", type=float, default=3.0)
    ap.add_argument("--keep-controversial", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = device()
    print(f"device: {dev}")
    out = Path(a.out)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = MonitorModel(a.base, a.dim, a.experts).to(dev)
    init = Path(a.init) if a.init else out
    if a.stage == "heads" and (init / "model.pt").exists():
        model.load_state_dict(torch.load(init / "model.pt", map_location=dev))
        print(f"loaded {init}/model.pt")
    train, val = read_rows(a.train), read_rows(a.val)

    if a.stage in ("jepa", "both"):
        stage_jepa(model, tok, train, a, dev)
    mean, std = surprise_stats(model, tok, val, a, dev)
    print(f"surprise on safe val rows: mean {mean:.4f}, std {std:.4f}")
    if a.stage in ("heads", "both"):
        stage_heads(model, tok, train, val, a, dev)

    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps({
        "base": a.base, "dim": a.dim, "n_experts": a.experts, "max_len": a.max_len,
        "surprise_mean": mean, "surprise_std": std, "categories": CATEGORIES,
    }, indent=2))
    print(f"saved {out}/model.pt")


if __name__ == "__main__":
    main()
