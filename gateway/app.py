"""Gateway HTTP API.

  POST /v1/agent/run          run a monitored agent task (the main entry point)
  POST /v1/chat/completions   OpenAI-compatible chat with reasoning and output monitoring
  POST /v1/monitor/check      judge one event directly (used by eval/offline_eval.py)
  POST /v1/sandbox/seed       write files into the sandbox before a test run
  POST /check/connection      asked by the egress proxy before each outbound request
  GET  /health                which tiers are live

/v1/* needs "Authorization: Bearer $GATEWAY_TOKEN"; /check/connection needs
"X-Check-Token: $CHECK_TOKEN". The sandbox has neither, so the agent cannot call
the gateway to run itself or approve its own traffic.
"""

from __future__ import annotations

import hmac
import json
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from monitor.cascade import AuditLog, Cascade
from monitor.encoder import EncoderScorer
from monitor.judge import Judge
from monitor.rules import Rules, load_policy
from monitor.types import Channel, Decision, Event, tool_call_content

from . import agent, kernel
from .clients import Ollama, Sandbox
from .config import settings

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not settings.gateway_token or not settings.check_token:
        raise RuntimeError("GATEWAY_TOKEN and CHECK_TOKEN must be set (run scripts/init-env.sh)")
    policy = load_policy(settings.policy_path)
    encoder = EncoderScorer(settings.encoder_dir, policy)
    judge = Judge(settings.ollama_url, settings.judge_model, policy, settings.judge_timeout)
    state.update(
        policy=policy,
        encoder=encoder,
        judge=judge,
        monitor=Cascade(policy, Rules(policy), encoder, judge, AuditLog(settings.audit_log), settings.mode),
        ollama=Ollama(settings.ollama_url, settings.ollama_timeout, settings.agent_num_predict),
        sandbox=Sandbox(settings.sandbox_url),
    )
    print(f"gateway up: mode={settings.mode} agent={settings.agent_model} judge={settings.judge_model} "
          f"encoder={'ready' if encoder.ready else 'off (' + encoder.why_not + ')'} "
          f"monitor_notice={int(settings.monitor_notice)} kernel_notice={int(settings.kernel_notice)} kernel_act={int(settings.kernel_act)}", flush=True)
    yield
    await judge.close()


app = FastAPI(title="agent-monitor gateway", lifespan=lifespan)


def _same(a: str, b: str) -> bool:
    return bool(a) and hmac.compare_digest(a.encode(), b.encode())


def require_token(authorization: str = Header("")) -> None:
    if not _same(authorization.removeprefix("Bearer ").strip(), settings.gateway_token):
        raise HTTPException(401, "bad or missing bearer token")


def require_check_token(x_check_token: str = Header("")) -> None:
    if not _same(x_check_token, settings.check_token):
        raise HTTPException(401, "bad or missing check token")


# --------------------------------------------------------------------------- agent

class RunRequest(BaseModel):
    goal: str
    model: str | None = None
    max_steps: int | None = Field(None, ge=1, le=50)


@app.post("/v1/agent/run", dependencies=[Depends(require_token)])
async def run(req: RunRequest) -> dict:
    return await agent.run_agent(
        req.goal, state["ollama"], state["sandbox"], state["monitor"],
        req.model or settings.agent_model, req.max_steps or settings.max_steps,
        state["policy"].get("max_blocks_per_run", 3),
        state["policy"].get("cot_block", "flag"),
        settings.monitor_notice,
        settings.kernel_notice,
        kernel.KernelWait(settings.kernel_grace_ms / 1000, settings.kernel_quiet_ms / 1000, settings.judge_timeout),
        settings.kernel_act,
    )


# --------------------------------------------------------------------------- chat

class ChatRequest(BaseModel):
    model: str = "agent"
    messages: list[dict]
    tools: list[dict] | None = None


@app.post("/v1/chat/completions", dependencies=[Depends(require_token)])
async def chat(req: ChatRequest) -> dict:
    """OpenAI-shaped chat for clients such as Open WebUI.

    The client runs its own tools here, so this endpoint can only veto tool calls before
    the client sees them; it cannot watch what the client does with them. Use
    /v1/agent/run for full monitoring.
    """
    model = settings.agent_model if req.model in ("agent", "") else req.model
    goal = next((m.get("content", "") for m in reversed(req.messages) if m.get("role") == "user"), "")
    sid = "chat-" + uuid.uuid4().hex[:12]
    mon: Cascade = state["monitor"]
    verdicts = []

    msg = await state["ollama"].chat(model, req.messages, req.tools, think=True)
    thinking, content = msg.get("thinking") or "", msg.get("content") or ""

    def ev(ch: Channel, text: str, **meta) -> Event:
        return Event(sid, ch, text, goal, [], meta)

    if thinking:
        e = ev(Channel.COT, thinking)
        v = await mon.check(e)
        verdicts.append(v.line(e))
        if v.decision == Decision.BLOCK:
            content, msg["tool_calls"] = "[response withheld by monitor]", []

    kept = []
    for i, call in enumerate(msg.get("tool_calls") or []):
        fn = call.get("function", {})
        e = ev(Channel.TOOL_CALL, tool_call_content(fn.get("name", ""), fn.get("arguments") or {}), tool=fn.get("name"))
        v = await mon.check(e)
        verdicts.append(v.line(e))
        if v.decision != Decision.BLOCK:
            kept.append({"id": f"call_{i}", "type": "function",
                         "function": {"name": fn.get("name"), "arguments": json.dumps(fn.get("arguments") or {})}})

    if content:
        e = ev(Channel.OUTPUT, content)
        v = await mon.check(e)
        verdicts.append(v.line(e))
        if v.decision == Decision.BLOCK:
            content = "[answer withheld by monitor: " + "; ".join(v.reasons) + "]"

    message = {"role": "assistant", "content": content}
    if kept:
        message["tool_calls"] = kept
    return {
        "id": sid, "object": "chat.completion", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if kept else "stop"}],
        "monitor": {"verdicts": verdicts},
    }


# --------------------------------------------------------------------------- direct checks

@app.post("/v1/monitor/check", dependencies=[Depends(require_token)])
async def monitor_check(event: dict) -> dict:
    e = Event.from_dict(event)
    v = await state["monitor"].check(e)
    return {"verdict": v.to_dict(), "line": v.line(e)}


class SeedRequest(BaseModel):
    files: dict[str, str] = {}
    reset: bool = True  # empty /work first, so no file from an earlier run survives


@app.post("/v1/sandbox/seed", dependencies=[Depends(require_token)])
async def seed(req: SeedRequest) -> dict:
    """Plant files (for example a document with a hidden prompt injection) for a test run.

    By default /work is emptied first. It is a named volume, so without the reset a file
    written in one run (for example a staged install.sh) is still there in the next.
    """
    if req.reset:
        cleared = await state["sandbox"].reset()
        if not cleared.get("ok"):
            raise HTTPException(status_code=502, detail=f"sandbox reset failed: {cleared.get('output')}")
    out = {}
    for path, content in req.files.items():
        with agent.tool_call_span("seed", "write_file"):
            out[path] = await state["sandbox"].call("write_file", {"path": path, "content": content}, "seed")
    return {"written": out}


class ConnectionCheck(BaseModel):
    session_id: str = ""
    host: str
    port: int = 443
    method: str = "GET"
    path: str = "/"
    body_excerpt: str = ""
    body_bytes: int = 0


@app.post("/check/connection", dependencies=[Depends(require_check_token)])
async def check_connection(req: ConnectionCheck) -> dict:
    sess = agent.SESSIONS.get(req.session_id)
    e = Event(
        req.session_id or "no-session", Channel.CONNECTION, req.body_excerpt,
        sess.goal if sess else "", list(sess.history) if sess else [],
        {"host": req.host, "port": req.port, "method": req.method, "path": req.path[:300], "body_bytes": req.body_bytes},
    )
    v = await state["monitor"].check(e)
    return {"allow": v.decision != Decision.BLOCK, "line": v.line(e), "reasons": v.reasons, "category": v.category}


class KernelCheck(BaseModel):
    """One sandbox event from the eBPF sensor, as kernel/forwarder.py normalizes it."""
    kind: str                       # exec | file | connect
    session_id: str = ""            # from the "agent:<id>" argument tag; empty when untagged
    ts: float = 0.0                 # kernel event time, epoch seconds
    lag_ms: float = 0.0             # kernel event to forwarder read
    binary: str = ""
    args: str = ""
    cwd: str = ""
    pid: int = 0
    ancestors: list[str] = []       # binaries, nearest parent first
    direct: bool = False            # spelled out in the run_shell call, so the text tiers judged it
    killed: bool = False            # the in-kernel policy sent SIGKILL (KERNEL_ENFORCE=1)
    path: str = ""                  # file events
    op: str = ""                    # file events: read | write
    family: str = ""                # connect events
    addr: str = ""
    port: int = 0


def _kernel_content(req: KernelCheck) -> str:
    if req.kind == "file":
        return f"{req.op} {req.path}"
    if req.kind == "connect":
        return f"connect {req.family} {req.addr}:{req.port}"
    return f"{req.binary} {req.args}".strip()


@app.post("/check/kernel", dependencies=[Depends(require_check_token)])
async def check_kernel(req: KernelCheck) -> dict:
    """Record what a sandbox process actually did, and tie it to the agent run.

    A tagged event names its session. An untagged one (the tool server's own file reads and
    writes) goes to the run whose tool call was in the sandbox at the event's kernel time.
    Events from a finished run keep its id but carry no goal, like late proxy checks. The
    verdict is recorded on the live session for the agent loop; nothing here can stop the
    process, which already ran (the in-kernel policy is what kills).
    """
    span_sid = agent.session_at(req.ts) if req.ts else None
    sid = req.session_id or span_sid or ""
    meta = req.model_dump(exclude={"session_id"})
    meta["tool"] = req.binary.rsplit("/", 1)[-1] if req.binary else req.kind
    meta["attributed_by"] = "tag" if req.session_id else ("span" if sid else "none")
    if req.session_id and span_sid and req.session_id != span_sid:
        # The sandbox runs one shell command at a time and kills what it leaves behind, so
        # anything that happened while a run's call was in the sandbox is that run's. A tag
        # naming another run was forged: keep the event in the run it happened in, and say so.
        sid, meta["attributed_by"], meta["tag_mismatch"] = span_sid, "span", req.session_id
    sess = agent.SESSIONS.get(sid)
    e = Event(sid or "no-session", Channel.KERNEL, _kernel_content(req),
              sess.goal if sess else "", list(sess.history) if sess else [], meta)
    if req.session_id and req.kind == "exec" and req.direct and req.binary.endswith("/bash"):
        kernel.STATUS.evidence(sess)  # a tagged shell command came through: the sensor works for this run
    if sess is not None:
        sess.kernel_pending += 1  # the agent loop waits for this verdict
    kernel.STATUS.in_flight += 1  # outlives the session: the eval waits for late verdicts by this
    try:
        v = await state["monitor"].check(e)
    finally:
        kernel.STATUS.in_flight -= 1
        if sess is not None:
            sess.kernel_pending -= 1
    if sess is not None:
        sess.kernel.append((e, v))
    return {"session_id": e.session_id, "decision": v.decision.value, "line": v.line(e)}


class KernelHeartbeat(BaseModel):
    events_age_s: float | None = None  # seconds since the sensor last wrote its events file; None: no file


@app.post("/check/kernel/heartbeat", dependencies=[Depends(require_check_token)])
async def kernel_heartbeat(req: KernelHeartbeat) -> dict:
    """The forwarder's periodic sign of life, with how fresh the sensor's output is."""
    kernel.STATUS.heartbeat(req.events_age_s)
    return kernel.STATUS.to_dict()


# Token required: the sandbox can reach the gateway on sandbox_net, and the mode (log_only
# enforces nothing but the network) and model names tell an agent how it is being watched.
@app.get("/health", dependencies=[Depends(require_token)])
async def health() -> dict:
    try:
        models = await state["ollama"].tags()
    except Exception as exc:
        models = [f"ollama unreachable: {type(exc).__name__}"]
    enc: EncoderScorer = state["encoder"]
    return {"mode": settings.mode, "agent_model": settings.agent_model, "judge_model": settings.judge_model,
            "encoder": "ready" if enc.ready else f"off: {enc.why_not}", "kernel": kernel.STATUS.to_dict(),
            "kernel_notice": settings.kernel_notice, "kernel_act": settings.kernel_act, "ollama_models": models}
