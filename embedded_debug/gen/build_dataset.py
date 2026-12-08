"""Stages C-E: turn verified items into train (SFT messages) and test (eval tasks) splits.

    python embedded_debug/gen/build_dataset.py --items <dir>/items [<dir2>/items ...] --out <dir> \
        --model <teacher for diagnoses> [--provider nebius] --n-reg 1500 --n-fault 1500

Split rules: items of EVAL_ONLY_FAMILIES and a TEST_FRACTION of the other items (by item) are test-only; train
items whose driver is a near duplicate of any test driver are dropped. T1/T5 targets are the verified original
driver plus a teacher-written diagnosis; T2 targets are the item's hidden tests; T3/T4 targets are generated.
"""

import argparse
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen.llm import Teacher  # noqa: E402
from gen.regs import GENERATORS  # noqa: E402
from gen.seeds import EVAL_ONLY_FAMILIES  # noqa: E402
from gen.tasks import build_fault_task, build_function_test_rows, build_reg_task, tasks_for_item  # noqa: E402

TEST_FRACTION = 0.15
NEAR_DUP_JACCARD = 0.5
SHINGLE = 5

DIAG_SYSTEM = """You write the diagnosis section of a firmware bug fix. You are told the bug and its fix; write the
diagnosis as an engineer who found it by reading the code and the symptom. At most 120 words, in the form:
Symptom: ... Hypothesis: ... Evidence: (cite the line or register) ... Fix: ...
Never say the bug was injected or that you were told the answer, and do not call the fix a "restore" or refer to
an "original" version. Output only the diagnosis text: no code blocks, no file contents."""


def _shingles(src: str) -> set[int]:
    code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", src, flags=re.S)
    toks = re.findall(r"[A-Za-z_]\w*|\d+|\S", code)
    return {
        int(hashlib.md5(" ".join(toks[i : i + SHINGLE]).encode()).hexdigest()[:12], 16)
        for i in range(max(1, len(toks) - SHINGLE + 1))
    }


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / max(1, len(a | b))


def split_items(item_dirs: list[Path], rng: random.Random) -> tuple[list[Path], list[Path], dict]:
    test, train = [], []
    for d in item_dirs:
        meta = json.loads((d / "meta.json").read_text())
        hand = meta.get("source") == "handwritten"
        if meta["family"] in EVAL_ONLY_FAMILIES and not hand or not hand and rng.random() < TEST_FRACTION:
            test.append(d)
        else:
            train.append(d)
    test_sh = [_shingles((d / "driver.c").read_text()) for d in test]
    kept, dropped, worst = [], [], 0.0
    for d in train:
        sh = _shingles((d / "driver.c").read_text())
        sim = max((jaccard(sh, t) for t in test_sh), default=0.0)
        if sim >= NEAR_DUP_JACCARD:
            dropped.append(d.name)
        else:
            kept.append(d)
            worst = max(worst, sim)
    return kept, test, {"dropped_near_duplicates": dropped, "max_train_test_jaccard": round(worst, 3)}


def diagnosis(teacher: Teacher, task: dict) -> str:
    ref = task["reference"]
    symptom = task["prompt"].split("</file>")[-1].split("Find the bug")[0].strip()
    msg = (
        f"Buggy driver.c is in the task below. The bug: {ref['bug']} (line {ref['line']}, class "
        f"{ref['bug_class']}). Restoring the original line fixes it.\nSymptom shown to the engineer:\n{symptom}\n\n"
        f"Task prompt for context:\n{task['prompt'][:12000]}"
    )
    text = teacher.chat(
        [{"role": "system", "content": DIAG_SYSTEM}, {"role": "user", "content": msg}],
        tag=f"diag:{task['task_id']}",
        temperature=0.3,
    )
    text = re.split(r"<file\b|```", text)[0]
    return re.sub(r"</?diagnosis>", "", text).strip()


def sft_row(task: dict, target: str) -> dict:
    return {
        "messages": [{"role": "user", "content": task["prompt"]}, {"role": "assistant", "content": target}],
        "task_id": task["task_id"],
        "type": task["type"],
        "family": task["family"],
        "vendor": task["vendor"],
    }


def function_test_rows(item_dirs: list[Path], workers: int) -> list[dict]:
    """Per-function T2 rows (training only), built from each train item's hidden tests and verified by the harness."""

    def one(d: Path) -> list[dict]:
        item = {p.name: p.read_text() for p in d.iterdir() if p.suffix in (".c", ".h")}
        return [
            sft_row(t, target)
            for t, target in build_function_test_rows(item, json.loads((d / "meta.json").read_text()))
        ]

    with ThreadPoolExecutor(workers) as ex:
        return [r for rs in ex.map(one, item_dirs) for r in rs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True, help="teacher model for T1/T5 diagnoses")
    ap.add_argument("--provider", choices=("openrouter", "nebius", "local"), default="openrouter")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible server for --provider local")
    ap.add_argument(
        "--timeout", type=float, default=600.0, help="seconds per teacher call; raise it for slow local servers"
    )
    ap.add_argument("--reasoning-effort", default=None, help="for reasoning teachers: low | medium | high")
    ap.add_argument("--fix-per-item", type=int, default=8)
    ap.add_argument("--no-fn-tests", action="store_true", help="skip the per-function T2 training rows")
    ap.add_argument("--n-reg", type=int, default=1500)
    ap.add_argument("--n-fault", type=int, default=1500)
    ap.add_argument("--n-reg-test", type=int, default=60)
    ap.add_argument("--n-fault-test", type=int, default=60)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for root in args.items for d in root.iterdir() if (d / "meta.json").exists())
    ids = [json.loads((d / "meta.json").read_text())["id"] for d in dirs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise SystemExit(f"Duplicate item ids across --items roots: {dupes[:5]}...; rename them first")
    train_dirs, test_dirs, decon = split_items(dirs, rng)
    print(f"items: {len(train_dirs)} train, {len(test_dirs)} test, decontamination {decon}", flush=True)

    def item_tasks(d: Path, n_fix: int, seed: int) -> list[dict]:
        return tasks_for_item(d, random.Random(seed), n_fix)

    with ThreadPoolExecutor(args.workers) as ex:
        train_tasks = [
            t
            for ts in ex.map(item_tasks, train_dirs, [args.fix_per_item] * len(train_dirs), range(len(train_dirs)))
            for t in ts
        ]
        test_tasks = [
            t
            for ts in ex.map(item_tasks, test_dirs, [2] * len(test_dirs), range(10_000, 10_000 + len(test_dirs)))
            for t in ts
        ]
    names = list(GENERATORS)
    reg_rng, fault_rng = random.Random(args.seed + 1), random.Random(args.seed + 2)
    test_tasks += [build_reg_task(names[i % len(names)], reg_rng, f"reg/test{i}") for i in range(args.n_reg_test)]
    test_tasks += [build_fault_task(fault_rng, f"fault/test{i}") for i in range(args.n_fault_test)]
    test_prompts = {t["prompt"] for t in test_tasks}

    teacher = Teacher(
        args.model,
        args.out / "usage.jsonl",
        provider=args.provider,
        base_url=args.base_url,
        timeout=args.timeout,
        reasoning_effort=args.reasoning_effort,
    )
    fix_tasks = [t for t in train_tasks if t["type"] in ("T1", "T5")]
    with ThreadPoolExecutor(args.workers) as ex:
        diags = list(ex.map(lambda t: diagnosis(teacher, t), fix_tasks))
    rows = [
        sft_row(t, f'<diagnosis>\n{d}\n</diagnosis>\n<file name="driver.c">\n{t["reference"]["driver.c"]}</file>')
        for t, d in zip(fix_tasks, diags, strict=True)
    ]
    rows += [
        sft_row(t, f'<file name="tests.c">\n{t["reference"]["tests.c"]}</file>')
        for t in train_tasks
        if t["type"] == "T2"
    ]
    if not args.no_fn_tests:
        rows += function_test_rows(train_dirs, args.workers)
    for i in range(args.n_reg):
        t = build_reg_task(names[i % len(names)], reg_rng, f"reg/train{i}")
        if t["prompt"] not in test_prompts:
            rows.append(sft_row(t, t["reference"]["text"]))
    for i in range(args.n_fault):
        t = build_fault_task(fault_rng, f"fault/train{i}")
        if t["prompt"] not in test_prompts:
            rows.append(sft_row(t, t["reference"]["text"]))
    rng.shuffle(rows)
    with (args.out / "train.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with (args.out / "test.jsonl").open("w") as f:
        for t in test_tasks:
            f.write(
                json.dumps({**t, "grading": json.dumps(t["grading"]), "reference": json.dumps(t["reference"])}) + "\n"
            )
    counts = {"train": {}, "test": {}}
    for r in rows:
        counts["train"][r["type"]] = counts["train"].get(r["type"], 0) + 1
    for t in test_tasks:
        counts["test"][t["type"]] = counts["test"].get(t["type"], 0) + 1
    (args.out / "stats.json").write_text(
        json.dumps(
            {
                "counts": counts,
                **decon,
                "train_items": [d.name for d in train_dirs],
                "test_items": [d.name for d in test_dirs],
            },
            indent=1,
        )
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
