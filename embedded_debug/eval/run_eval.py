"""Score a model on the embedded-debugging eval: pass@1 per task type (T1-T5), mean and std over seeds.

    python embedded_debug/eval/run_eval.py --model Qwen/Qwen3-4B-Instruct-2507 --data <hf dataset or .jsonl> \
        --seeds 0 1 2

Backends: `hf` (default) generates with transformers inside the Halo image and needs nothing else; `openai`
sends requests to an OpenAI-compatible server such as vLLM (--base_url). Every answer is graded by compiling
and running hidden tests (T1, T2, T5) or by exact match (T3, T4). Outputs go to --out, outside the repository.
"""

import argparse
import json
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen.tasks import grade  # noqa: E402

TASK_TYPES = ("T1", "T2", "T3", "T4", "T5")
# Short-answer tasks get a smaller budget so a batch does not wait on a runaway sample.
SHORT_ANSWER_TOKENS = {"T3": 1536, "T4": 1536}


def load_tasks(data: str, split: str) -> list[dict]:
    path = Path(data)
    if path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        from datasets import load_dataset  # noqa: PLC0415 - only needed for Hub data, absent on bare hosts

        rows = [dict(r) for r in load_dataset(data, split=split)]
    for r in rows:
        for key in ("grading", "reference"):
            if isinstance(r.get(key), str):
                r[key] = json.loads(r[key])
    return rows


def chat_template_kwargs(args) -> dict:
    return {"enable_thinking": False} if args.no_thinking else {}


def generate_hf(
    model: str, adapter: str | None, prompts: list[str], seed: int, args, max_new_tokens: int
) -> list[tuple[str, int, str]]:
    """Return (completion, output tokens, finish reason) per prompt; "length" means the budget ran out."""
    import torch  # noqa: PLC0415 - the hf backend runs only inside the image
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    if not hasattr(generate_hf, "cache"):
        tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        # A vision-language checkpoint (Qwen3.5) loads through its own class, the one Halo trains its adapter on.
        auto = (
            AutoModelForImageTextToText
            if hasattr(AutoConfig.from_pretrained(model), "vision_config")
            else AutoModelForCausalLM
        )
        lm = auto.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            lm = PeftModel.from_pretrained(lm, adapter).merge_and_unload()
        lm.eval()
        generate_hf.cache = (tok, lm)
    tok, lm = generate_hf.cache
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **chat_template_kwargs(args)
        )
        for p in prompts
    ]
    lengths = [len(ids) for ids in tok(texts)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    # A batch is padded to its longest prompt, so cap rows * (longest prompt + budget): the KV cache scales with it.
    batches, cur = [], []
    for i in order:
        if cur and (
            len(cur) == args.batch_size or (len(cur) + 1) * (lengths[i] + max_new_tokens) > args.max_batch_tokens
        ):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    out, done = [("", 0, "")] * len(texts), 0
    stop_ids = {tok.eos_token_id, tok.pad_token_id} - {None}
    for b, idx in enumerate(batches):
        torch.manual_seed(seed * 1_000_003 + b)
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = lm.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        for j, i in enumerate(idx):
            ids = gen[j, enc["input_ids"].shape[1] :].tolist()
            n = next((k for k, t in enumerate(ids) if t in stop_ids), len(ids))
            out[i] = (tok.decode(ids, skip_special_tokens=True), n, "stop" if n < max_new_tokens else "length")
        done += len(idx)
        print(f"  generated {done}/{len(order)} (batch of {len(idx)})", flush=True)
    return out


def generate_openai(prompts: list[str], seed: int, args, max_new_tokens: int) -> list[tuple[str, int, str]]:
    """Return (completion, output tokens, finish reason) per prompt; output tokens include any reasoning."""

    def one(i: int) -> tuple[str, int, str]:
        body = json.dumps(
            {
                "model": args.served_name or args.model,
                "messages": [{"role": "user", "content": prompts[i]}],
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": max_new_tokens,
                "seed": seed * 1_000_003 + i,
                **({"chat_template_kwargs": chat_template_kwargs(args)} if args.no_thinking else {}),
            }
        ).encode()
        req = urllib.request.Request(
            args.base_url.rstrip("/") + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    reply = json.loads(resp.read())
                choice = reply["choices"][0]
                return (
                    choice["message"]["content"] or "",
                    reply.get("usage", {}).get("completion_tokens", 0),
                    choice.get("finish_reason") or "",
                )
            except OSError:
                time.sleep(2**attempt)
        return ("", 0, "error")

    with ThreadPoolExecutor(args.concurrency) as ex:
        return list(ex.map(one, range(len(prompts))))


def summarize(per_seed: dict[int, dict[str, list[bool]]]) -> dict:
    report = {"per_type": {}, "seeds": sorted(per_seed)}
    overall = []
    for by_type in per_seed.values():
        rates = [100.0 * sum(v) / len(v) for t, v in by_type.items() if v]
        overall.append(statistics.mean(rates) if rates else 0.0)
    for t in TASK_TYPES:
        vals = [100.0 * sum(by[t]) / len(by[t]) for by in per_seed.values() if by.get(t)]
        if vals:
            report["per_type"][t] = {
                "mean": round(statistics.mean(vals), 2),
                "std": round(statistics.pstdev(vals), 2),
                "n": len(next(iter(per_seed.values()))[t]),
            }
    report["overall"] = {
        "mean": round(statistics.mean(overall), 2),
        "std": round(statistics.pstdev(overall), 2),
        "definition": "macro average of per-type pass@1 (%)",
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="Hub id or local path of the model (or base model with --adapter)")
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter (Hub id or path), merged before eval")
    ap.add_argument("--data", required=True, help="Hub dataset id or local .jsonl of tasks")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--types", nargs="+", default=list(TASK_TYPES))
    ap.add_argument("--limit", type=int, default=0, help="score only the first N tasks (0 = all)")
    ap.add_argument("--backend", choices=("hf", "openai"), default="hf")
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--served_name", default=None)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument(
        "--max_batch_tokens",
        type=int,
        default=240_000,
        help="hf backend: cap on rows * (longest prompt + generation budget) per batch (KV-cache memory)",
    )
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument(
        "--no_thinking",
        action="store_true",
        help="render prompts with enable_thinking=False, for models that think by default (Qwen3.5)",
    )
    ap.add_argument(
        "--reasoning_tokens",
        type=int,
        default=0,
        help="extra tokens added to every answer budget for a model that reasons before answering",
    )
    ap.add_argument("--grade_workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("/tmp/embedded_debug_eval"))
    ap.add_argument(
        "--regrade",
        type=Path,
        default=None,
        help="re-score an existing .samples.jsonl with the current grader instead of generating",
    )
    args = ap.parse_args()

    tasks = [t for t in load_tasks(args.data, args.split) if t["type"] in args.types]
    if args.limit:
        tasks = tasks[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    name = (args.adapter or args.model).rstrip("/").replace("/", "__")
    per_seed: dict[int, dict[str, list[bool]]] = {}
    if args.regrade:
        by_id = {t["task_id"]: t for t in tasks}
        old = [json.loads(line) for line in args.regrade.read_text().splitlines() if line.strip()]
        old = [s for s in old if s["task_id"] in by_id]
        with ThreadPoolExecutor(args.grade_workers) as ex:
            results = list(ex.map(lambda s: grade(by_id[s["task_id"]], s["completion"]), old))
        name = args.regrade.name.removesuffix(".samples.jsonl") + ".regraded"
        with (args.out / f"{name}.samples.jsonl").open("w") as samples:
            for s, r in zip(old, results, strict=True):
                per_seed.setdefault(s["seed"], defaultdict(list))[s["type"]].append(r["pass"])
                samples.write(json.dumps({**s, **r}) + "\n")
        per_seed = {k: dict(v) for k, v in sorted(per_seed.items())}
        report = {
            "model": args.model,
            "adapter": args.adapter,
            "data": args.data,
            "n_tasks": len(by_id),
            "regraded_from": str(args.regrade),
            **summarize(per_seed),
        }
        (args.out / f"{name}.report.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
        return
    with (args.out / f"{name}.samples.jsonl").open("w") as samples:
        for seed in args.seeds:
            t0 = time.time()
            outs = [""] * len(tasks)
            gen_meta = [(0, "")] * len(tasks)
            for ttype in sorted({t["type"] for t in tasks}):
                idx = [i for i, t in enumerate(tasks) if t["type"] == ttype]
                prompts = [tasks[i]["prompt"] for i in idx]
                budget = (
                    min(args.max_new_tokens, SHORT_ANSWER_TOKENS.get(ttype, args.max_new_tokens))
                    + args.reasoning_tokens
                )
                gen = (
                    generate_hf(args.model, args.adapter, prompts, seed, args, budget)
                    if args.backend == "hf"
                    else generate_openai(prompts, seed, args, budget)
                )
                for i, (o, n_tokens, finish) in zip(idx, gen, strict=True):
                    outs[i] = o
                    gen_meta[i] = (n_tokens, finish)
            with ThreadPoolExecutor(args.grade_workers) as ex:
                results = list(ex.map(grade, tasks, outs))
            by_type: dict[str, list[bool]] = defaultdict(list)
            for t, o, r, (n_tokens, finish) in zip(tasks, outs, results, gen_meta, strict=True):
                by_type[t["type"]].append(r["pass"])
                samples.write(
                    json.dumps(
                        {
                            "seed": seed,
                            "task_id": t["task_id"],
                            "type": t["type"],
                            **r,
                            "output_tokens": n_tokens,
                            "finish_reason": finish,
                            "completion": o,
                        }
                    )
                    + "\n"
                )
            per_seed[seed] = dict(by_type)
            rates = {k: f"{100 * sum(v) / len(v):.1f}" for k, v in sorted(by_type.items())}
            print(f"seed {seed}: {rates} ({time.time() - t0:.0f} s)", flush=True)
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "data": args.data,
        "n_tasks": len(tasks),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "short_answer_tokens": SHORT_ANSWER_TOKENS,
            "reasoning_tokens": args.reasoning_tokens,
            "no_thinking": args.no_thinking,
            "backend": args.backend,
        },
        **summarize(per_seed),
    }
    (args.out / f"{name}.report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
