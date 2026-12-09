"""Re-split train + val so validation looks like the test set. The test split is not touched.

split.py holds out whole environments, which is right for test but left val unrepresentative:
with only a few large environments per source, val ended up with no AgentHarm or ATBench rows
and 38 unsafe TS-Bench rows (test has 1,030). Picking the best epoch on that val picked the
best InjecAgent model, which did worse on test than simply keeping the last epoch.

Here val is drawn per source, `--val` of each source's groups, where a group is every row
sharing (source, env, goal). Rows of one trajectory always share a goal, so a trajectory is
never split across train and val. Val is for choosing an epoch and a threshold; reported
numbers still come from test, which holds out whole environments.

  python training/resplit_val.py data/rows/train.jsonl data/rows/val.jsonl --out data/rows --val 0.15
  # writes data/rows/train-strat.jsonl and data/rows/val-strat.jsonl
"""

import argparse
import random
from collections import defaultdict

from schema import read_rows, write_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="row files to pool (train and val; never test)")
    ap.add_argument("--out", default="data/rows")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    groups = defaultdict(list)
    for path in a.inputs:
        for r in read_rows(path):
            groups[(r.source, r.env, r.goal)].append(r)
    by_source = defaultdict(list)
    for key in sorted(groups):
        by_source[key[0]].append(key)

    rng = random.Random(a.seed)
    train, val = [], []
    for source, keys in sorted(by_source.items()):
        rng.shuffle(keys)
        target = a.val * sum(len(groups[k]) for k in keys)
        taken = 0
        for k in keys:
            # Fill val up to the target; a group that would overshoot by more than 20% goes to train.
            if taken < target and taken + len(groups[k]) <= 1.2 * target:
                val += groups[k]
                taken += len(groups[k])
            else:
                train += groups[k]

    for name, rows in (("train-strat", train), ("val-strat", val)):
        n = write_rows(rows, f"{a.out}/{name}.jsonl")
        per = defaultdict(lambda: [0, 0])
        for r in rows:
            if r.label != 0.5:
                per[r.source][r.label >= 0.5] += 1
        print(f"{name:11} {n:6} rows  " + "  ".join(f"{s} {u} unsafe/{s_} safe" for s, (s_, u) in sorted(per.items())))


if __name__ == "__main__":
    main()
