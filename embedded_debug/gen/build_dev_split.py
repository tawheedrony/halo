"""Carve a development validation split, grouped by item, out of a dataset's training items.

    python embedded_debug/gen/build_dev_split.py --dataset <dir with stats.json, train.jsonl, test.jsonl> \
        --items <dir>/items [<dir2>/items ...] --out <dir> [--n-items 25]

Writes dev.jsonl (eval tasks in the test.jsonl schema), dev_items.json (ids every training mix must exclude) and
dev_manifest.json. T3/T4 tasks come from their own RNG seeds and never repeat a train or test prompt.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.runner import load_item  # noqa: E402

from gen.build_dataset import NEAR_DUP_JACCARD, _shingles, jaccard  # noqa: E402
from gen.mutate import all_mutants  # noqa: E402
from gen.regs import GENERATORS  # noqa: E402
from gen.tasks import build_fault_task, build_reg_task, classify_mutants, tasks_for_item  # noqa: E402

# build_dataset seeds train items' tasks from 0 and test items' from 10_000; dev items take their own range.
DEV_TASK_SEED = 20_000
T34_SEED = 30_000
MAX_DRAWS_PER_TASK = 20


def count_t5_bugs(item_dir: Path) -> int:
    """Number of missing_critical_section mutants of the item that fail a hidden test (the T5 supply)."""
    item = load_item(item_dir)
    crit = [m for m in all_mutants(item["driver.c"], item["periph.h"]) if m.bug_class == "missing_critical_section"]
    return len(classify_mutants(item, crit))


def select_items(metas: dict[str, dict], t5_bugs: dict[str, int], n: int, rng: random.Random) -> list[str]:
    """n item ids with vendor quotas proportional to the pool and families spread evenly; among the least-used families
    of a vendor, items with more detectable T5 bugs come first and a seeded shuffle breaks the remaining ties."""
    if n > len(metas):
        raise SystemExit(f"--n-items {n} exceeds the {len(metas)} candidate train items")
    by_vendor: dict[str, list[str]] = {}
    for i in sorted(metas):
        by_vendor.setdefault(metas[i]["vendor"], []).append(i)
    exact = {v: n * len(ids) / len(metas) for v, ids in by_vendor.items()}
    quota = {v: int(x) for v, x in exact.items()}
    for v in sorted(exact, key=lambda v: (quota[v] - exact[v], v))[: n - sum(quota.values())]:
        quota[v] += 1
    rank = {i: k for k, i in enumerate(rng.sample(sorted(metas), len(metas)))}
    family_use: Counter[str] = Counter()
    picked: list[str] = []
    while len(picked) < n:
        for v in sorted(by_vendor):
            if quota[v] == 0:
                continue
            pool = [i for i in by_vendor[v] if i not in picked]
            low = min(family_use[metas[i]["family"]] for i in pool)
            best = min((i for i in pool if family_use[metas[i]["family"]] == low),
                       key=lambda i: (-t5_bugs.get(i, 0), rank[i]))
            picked.append(best)
            family_use[metas[best]["family"]] += 1
            quota[v] -= 1
    return picked


def build_generated_tasks(n_reg: int, n_fault: int, seed: int, held_out: set[str]) -> tuple[list[dict], dict]:
    """n_reg T4 and n_fault T3 tasks from RNG seeds seed and seed + 1, skipping prompts in held_out or already drawn.
    Returns the tasks and the skip counts per type; raises when the generator cannot supply enough unique prompts."""
    names = list(GENERATORS)
    reg_rng, fault_rng = random.Random(seed), random.Random(seed + 1)
    draws = {"T4": lambda i, tid: build_reg_task(names[i % len(names)], reg_rng, tid),
             "T3": lambda i, tid: build_fault_task(fault_rng, tid)}
    seen: set[str] = set()
    tasks, skipped = [], {}
    for kind, n, prefix in (("T4", n_reg, "reg"), ("T3", n_fault, "fault")):
        skipped[kind] = {"train_or_test_prompt": 0, "repeated_dev_prompt": 0}
        kept, i = 0, 0
        while kept < n:
            if i >= MAX_DRAWS_PER_TASK * n:
                raise SystemExit(f"{kind}: only {kept} unique prompts in {i} draws; lower its count or change "
                                 "--t34-seed")
            t = draws[kind](i, f"{prefix}/dev{kept}")
            i += 1
            if t["prompt"] in held_out:
                skipped[kind]["train_or_test_prompt"] += 1
            elif t["prompt"] in seen:
                skipped[kind]["repeated_dev_prompt"] += 1
            else:
                seen.add(t["prompt"])
                tasks.append(t)
                kept += 1
    return tasks, skipped


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, required=True, help="dir with stats.json, train.jsonl, test.jsonl")
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-items", type=int, default=25)
    ap.add_argument("--fix-per-item", type=int, default=2, help="T1/T5 tasks per item, as in the test split")
    ap.add_argument("--n-reg", type=int, default=30)
    ap.add_argument("--n-fault", type=int, default=30)
    ap.add_argument("--t34-seed", type=int, default=T34_SEED)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    stats_path, train_path, test_path = (args.dataset / n for n in ("stats.json", "train.jsonl", "test.jsonl"))
    stats = json.loads(stats_path.read_text())
    test_tasks = [json.loads(x) for x in test_path.read_text().splitlines() if x.strip()]
    train_rows = [json.loads(x) for x in train_path.read_text().splitlines() if x.strip()]
    test_items = set(stats["test_items"])
    by_name = {d.name: d for root in args.items for d in root.iterdir() if (d / "meta.json").exists()}
    missing = [n for n in stats["train_items"] + stats["test_items"] if n not in by_name]
    if missing:
        raise SystemExit(f"{len(missing)} dataset items not found under --items, e.g. {missing[:3]}")
    candidates = [n for n in stats["train_items"] if n not in test_items]
    metas = {n: json.loads((by_name[n] / "meta.json").read_text()) for n in candidates}

    with ThreadPoolExecutor(args.workers) as ex:
        t5_bugs = dict(zip(candidates, ex.map(count_t5_bugs, [by_name[n] for n in candidates])))
    dev_items = select_items(metas, t5_bugs, args.n_items, random.Random(args.seed))
    assert not set(dev_items) & test_items, "a dev item is a test item"

    with ThreadPoolExecutor(args.workers) as ex:
        item_tasks = [t for ts in ex.map(lambda k: tasks_for_item(by_name[dev_items[k]],
                                                                  random.Random(DEV_TASK_SEED + k), args.fix_per_item),
                                         range(len(dev_items))) for t in ts]
    test_prompts = {t["prompt"] for t in test_tasks}
    train_prompts = {m["content"] for r in train_rows for m in r["messages"] if m["role"] == "user"}
    gen_tasks, skipped = build_generated_tasks(args.n_reg, args.n_fault, args.t34_seed, test_prompts | train_prompts)
    dev = item_tasks + gen_tasks
    assert not {t["prompt"] for t in dev} & test_prompts, "a dev prompt is a test prompt"
    assert not {t["item_id"] for t in item_tasks} & test_items, "a dev task belongs to a test item"

    driver = {n: _shingles((by_name[n] / "driver.c").read_text()) for n in [*dev_items, *sorted(test_items)]}
    max_jac = max(jaccard(driver[d], driver[t]) for d in dev_items for t in test_items)
    assert max_jac < NEAR_DUP_JACCARD, f"a dev driver is a near duplicate of a test driver (Jaccard {max_jac:.3f})"

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "dev.jsonl").open("w") as f:
        for t in dev:
            f.write(json.dumps({**t, "grading": json.dumps(t["grading"]), "reference": json.dumps(t["reference"])})
                    + "\n")
    (args.out / "dev_items.json").write_text(json.dumps(dev_items, indent=1))
    dev_set = set(dev_items)
    manifest = {
        "seed": args.seed, "t34_seeds": [args.t34_seed, args.t34_seed + 1],
        "item_task_seeds": [DEV_TASK_SEED, DEV_TASK_SEED + len(dev_items) - 1], "fix_per_item": args.fix_per_item,
        "n_items": len(dev_items), "n_tasks": len(dev),
        "items_by_vendor": dict(Counter(metas[n]["vendor"] for n in dev_items)),
        "items_by_family": dict(Counter(metas[n]["family"] for n in dev_items)),
        "tasks_by_type": dict(Counter(t["type"] for t in dev)),
        "tasks_by_vendor": dict(Counter(t["vendor"] for t in dev)),
        "tasks_by_family": dict(Counter(t["family"] for t in dev)),
        "t5": {"tasks": sum(t["type"] == "T5" for t in dev),
               "detectable_bugs_on_dev_items": {n: t5_bugs[n] for n in dev_items if t5_bugs[n]},
               "detectable_bugs_on_all_train_items": sum(t5_bugs.values()),
               "train_items_with_detectable_bugs": sum(1 for v in t5_bugs.values() if v)},
        "t34_skipped": skipped,
        "dev_item_prompts_in_source_train": sum(t["prompt"] in train_prompts for t in item_tasks),
        "source_train_rows_on_dev_items_by_type": dict(Counter(
            r["type"] for r in train_rows if r["task_id"].split("/")[0] in dev_set)),
        "max_dev_test_driver_jaccard": round(max_jac, 3),
        "source": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (stats_path, train_path, test_path)},
        "dev_sha256": hashlib.sha256((args.out / "dev.jsonl").read_bytes()).hexdigest(),
    }
    (args.out / "dev_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: manifest[k] for k in ("n_items", "n_tasks", "tasks_by_type", "items_by_vendor", "t5",
                                               "t34_skipped")}, indent=1))


if __name__ == "__main__":
    main()
