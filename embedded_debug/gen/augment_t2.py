"""Add per-function T2 training rows to an existing dataset, keeping its train/test split.

    python embedded_debug/gen/augment_t2.py --dataset <dir with train.jsonl, test.jsonl, stats.json> \
        --items <dir>/items [<dir2>/items ...] --out <dir>

Reads the train item names from stats.json, builds the rows with build_dataset.function_test_rows (no teacher
calls), and writes train.jsonl (old rows plus the new ones, shuffled), a copy of test.jsonl and stats.json.
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen.build_dataset import function_test_rows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stats = json.loads((args.dataset / "stats.json").read_text())
    by_name = {d.name: d for root in args.items for d in root.iterdir() if (d / "meta.json").exists()}
    missing = [n for n in stats["train_items"] if n not in by_name]
    if missing:
        raise SystemExit(f"{len(missing)} train items not found under --items, e.g. {missing[:3]}")
    test_items = set(stats["test_items"])
    dirs = [by_name[n] for n in stats["train_items"] if n not in test_items]
    rows = [json.loads(line) for line in (args.dataset / "train.jsonl").read_text().splitlines() if line.strip()]
    new = function_test_rows(dirs, args.workers)
    rows += new
    random.Random(args.seed).shuffle(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    shutil.copy(args.dataset / "test.jsonl", args.out / "test.jsonl")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    stats["counts"]["train"] = counts
    stats["augmented_from"] = str(args.dataset)
    stats["fn_test_rows"] = len(new)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({"fn_test_rows": len(new), "train": counts}))


if __name__ == "__main__":
    main()
