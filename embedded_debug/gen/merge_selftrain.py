"""Merge self-trained T2 suites (t2_selftrain.py rows) into a base dataset.

Rounds are given newest first; each item keeps at most --cap suites, so suites from
the stronger later model win and no item dominates. The test split is copied unchanged.
"""

import argparse
import collections
import json
import random
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="dataset dir with train.jsonl, test.jsonl, stats.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=6, help="max self-trained suites per item")
    ap.add_argument("rounds", type=Path, nargs="+", help="rows files, newest round first")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    base = [json.loads(line) for line in (args.base / "train.jsonl").open()]
    by_item: dict[str, list[dict]] = collections.defaultdict(list)
    for path in args.rounds:
        rows = [json.loads(line) for line in path.open()]
        rng.shuffle(rows)
        for r in rows:
            by_item[r["task_id"].split("_self")[0]].append(r)
    keep = [{**r, "task_id": f"{k}_self_{i}"} for k, v in by_item.items() for i, r in enumerate(v[: args.cap])]

    rows = base + keep
    rng.shuffle(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    shutil.copy(args.base / "test.jsonl", args.out / "test.jsonl")

    stats = json.loads((args.base / "stats.json").read_text())
    stats["counts"]["train"] = dict(collections.Counter(r["type"] for r in rows))
    stats["t2_self_rows"] = len(keep)
    stats["t2_self_items"] = len(by_item)
    stats["t2_self_source"] = [p.name if p.parent.name == "data" else f"{p.parent.name}/{p.name}" for p in args.rounds]
    stats["t2_self_cap"] = args.cap
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(stats["counts"]["train"], len(keep), "self rows from", len(by_item), "items")


if __name__ == "__main__":
    main()
