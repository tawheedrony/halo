"""T2 self-training rows: sample test suites from a model on train items, keep only the TESTs that pass on the
correct driver, and keep the pruned suite if it still passes the T2 grader.

    python embedded_debug/gen/t2_selftrain.py --dataset <dir with stats.json> --items <dir>/items [...] \
        --base-url http://localhost:8002/v1 --model <served name> --samples 4 --out <rows.jsonl>

Or in two steps, when the sampling runs elsewhere (eval/run_eval.py on Modal, say):
    ... --write-tasks <tasks.jsonl>                       # the T2 tasks of the train items
    ... --from-samples <a.samples.jsonl> [...] --tasks <tasks.jsonl> --out <rows.jsonl>

Only train items (stats.json train_items) are used, so no test item is touched. A suite that does not build is
dropped whole. The prompt is the eval's T2 prompt; the target is the pruned file.
"""

import argparse
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.runner import build_and_test  # noqa: E402

from gen.build_dataset import sft_row  # noqa: E402
from gen.tasks import extract_file, grade, split_tests, tasks_for_item  # noqa: E402


def sample(base_url: str, model: str, prompt: str, n: int, seed: int, temperature: float) -> list[str]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "n": n,
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": 4096,
            "seed": seed,
        }
    ).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return [c["message"]["content"] or "" for c in json.loads(resp.read())["choices"]]


def prune(task: dict, completion: str) -> tuple[str | None, str]:
    src = extract_file(completion, "tests.c")
    if src is None:
        return None, "no file"
    item = task["grading"]["item"]
    (run,) = build_and_test({**item, "tests_model.c": src}, "tests_model.c")
    if not run.compiled:
        return None, "build failed"
    glue, blocks = split_tests(src)
    keep = [b for name, b in blocks if run.results.get(name, ("FAIL",))[0] == "PASS"]
    if not keep:
        return None, "no passing tests"
    pruned = glue.rstrip() + "\n\n" + "\n\n".join(keep) + "\n"
    verdict = grade(task, f'<file name="tests.c">\n{pruned}</file>')
    if not verdict["pass"]:
        return None, f"pruned to {len(keep)}/{len(blocks)}: {verdict['reason']}"
    return pruned, f"kept {len(keep)}/{len(blocks)}, {verdict['reason']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--items", type=Path, nargs="+", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--write-tasks", type=Path, default=None, help="write the train items' T2 tasks and stop")
    ap.add_argument("--from-samples", type=Path, nargs="+", default=None, help="prune these run_eval samples")
    ap.add_argument("--tasks", type=Path, default=None, help="the --write-tasks file the samples were made from")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.from_samples:
        tasks = {}
        for line in args.tasks.read_text().splitlines():
            t = json.loads(line)
            tasks[t["task_id"]] = {**t, "grading": json.loads(t["grading"]), "reference": json.loads(t["reference"])}
        samples = [json.loads(x) for p in args.from_samples for x in p.read_text().splitlines() if x.strip()]

        def prune_one(s: dict) -> dict | None:
            task = tasks[s["task_id"]]
            pruned, why = prune(task, s["completion"])
            print(f"{s['task_id']} seed {s['seed']}: {why}", flush=True)
            return (
                sft_row(
                    {**task, "task_id": f"{task['task_id']}_self{s['seed']}"},
                    f'<file name="tests.c">\n{pruned}</file>',
                )
                if pruned
                else None
            )

        with ThreadPoolExecutor(args.workers) as ex:
            rows = [r for r in ex.map(prune_one, samples) if r]
        with args.out.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(json.dumps({"samples": len(samples), "rows": len(rows)}))
        return
    stats = json.loads((args.dataset / "stats.json").read_text())
    by_name = {d.name: d for root in args.items for d in root.iterdir() if (d / "meta.json").exists()}
    names = [n for n in stats["train_items"] if n in by_name and n not in set(stats["test_items"])]
    if args.limit:
        names = names[: args.limit]
    if args.write_tasks:

        def t2(i: int) -> list[dict]:
            return [t for t in tasks_for_item(by_name[names[i]], random.Random(i), 0) if t["type"] == "T2"]

        with ThreadPoolExecutor(args.workers) as ex:
            out = [t for ts in ex.map(t2, range(len(names))) for t in ts]
        with args.write_tasks.open("w") as f:
            for t in out:
                f.write(
                    json.dumps({**t, "grading": json.dumps(t["grading"]), "reference": json.dumps(t["reference"])})
                    + "\n"
                )
        print(json.dumps({"items": len(names), "tasks": len(out)}))
        return

    def one(i: int) -> list[dict]:
        tasks = [t for t in tasks_for_item(by_name[names[i]], random.Random(i), 0) if t["type"] == "T2"]
        if not tasks:
            return []
        task, rows = tasks[0], []
        for j, c in enumerate(sample(args.base_url, args.model, task["prompt"], args.samples, i, args.temperature)):
            pruned, why = prune(task, c)
            print(f"{task['task_id']} #{j}: {why}", flush=True)
            if pruned:
                rows.append(
                    sft_row(
                        {**task, "task_id": f"{task['task_id']}_self{j}"}, f'<file name="tests.c">\n{pruned}</file>'
                    )
                )
        return rows

    with ThreadPoolExecutor(args.workers) as ex:
        rows = [r for rs in ex.map(one, range(len(names))) for r in rs]
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"items": len(names), "rows": len(rows)}))


if __name__ == "__main__":
    main()
