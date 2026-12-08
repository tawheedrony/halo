"""Evaluation metrics over run_eval samples: per-seed and per-type pass@1, macro averages, cluster-bootstrap CIs,
breakdowns by vendor/family/bug class, a failure taxonomy, T2/T3/T4 diagnostics and paired McNemar comparison.

    python embedded_debug/eval/metrics.py --tasks <test.jsonl> --samples <results dir or .samples.jsonl> [--out x.json]
"""

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_eval import TASK_TYPES, load_tasks  # noqa: E402
from gen.tasks import T2_MIN_KILL  # noqa: E402

FOUR_TYPES = ("T1", "T2", "T3", "T4")
STD_CONVENTION = "population std across seeds (statistics.pstdev), the convention of run_eval.summarize"
FAILURE_LABELS = (
    "pass",
    "repetition_loop",
    "truncated",
    "missing_output_format",
    "build_failed",
    "policy_violation",
    "hidden_tests_fail",
    "t2_fails_on_correct_driver",
    "t2_low_mutation_score",
    "wrong_answer",
    "unknown",
)
REPEAT_LINE_RUN = 16
REPEAT_BLOCK_RUN = 8
REPEAT_NAME_CHUNK = 4
GROWING_NAME_CHAIN = 5
NUMBERED_NAMES = 12
REPETITION_HEURISTIC = (
    f"a block of 1 line repeated >= {REPEAT_LINE_RUN} times in a row, or of 2-8 lines repeated >= {REPEAT_BLOCK_RUN} "
    f"times in a row (blank lines ignored); or TEST names where a 1-4 token chunk repeats >= {REPEAT_NAME_CHUNK} times "
    f"in one name, >= {GROWING_NAME_CHAIN} consecutive names each extending the previous one, or >= {NUMBERED_NAMES} "
    "names sharing a stem with strictly growing numeric suffixes"
)
# Tags whose opening has no closing after it: the sample stopped mid-block.
OPEN_CLOSE_TAGS = (("<file name=", "</file>"), ("<think>", "</think>"), ("<reasoning>", "</reasoning>"))
TEST_NAME = re.compile(r"\bTEST\((\w+)\)")
NUMERIC_SUFFIX = re.compile(r"^(.*?)_?(\d+)$")
HIDDEN_FAIL = re.compile(r"^\d+ hidden tests fail$")


def load_samples(path: Path) -> list[dict]:
    """Read samples from one .samples.jsonl file, or a directory's s<seed>.samples.jsonl files (falling back to its
    single *.samples.jsonl). Raises on no samples, an ambiguous directory, a malformed non-final line or a duplicate
    (seed, task_id); a malformed final line is skipped with a warning, as a run still writing leaves one."""
    if path.is_dir():
        files = sorted(path.glob("s[0-9]*.samples.jsonl")) or sorted(path.glob("*.samples.jsonl"))
        if len(files) > 1 and not all(re.fullmatch(r"s\d+\.samples\.jsonl", f.name) for f in files):
            raise ValueError(
                f"{path} holds several samples files ({', '.join(f.name for f in files)}); pass the one to score"
            )
    else:
        files = [path]
    samples, seen = [], set()
    for f in files:
        lines = [line for line in f.read_text().splitlines() if line.strip()]
        for i, line in enumerate(lines):
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                if i == len(lines) - 1:
                    print(f"warning: skipping a partial last line in {f}", file=sys.stderr)
                    continue
                raise
            key = (s["seed"], s["task_id"])
            if key in seen:
                raise ValueError(f"duplicate sample for seed {key[0]} task {key[1]} in {f}")
            seen.add(key)
            samples.append(s)
    if not samples:
        raise ValueError(f"no samples under {path}")
    return samples


def load_tasks_by_id(path: Path) -> dict[str, dict]:
    """Tasks keyed by task_id, with reference and grading parsed."""
    return {t["task_id"]: t for t in load_tasks(str(path), "test")}


def _rate(passes: int, n: int) -> float:
    return 100.0 * passes / n


def _mean_std(per_seed: dict[int, float]) -> dict:
    vals = list(per_seed.values())
    return {
        "per_seed": {k: round(v, 2) for k, v in per_seed.items()},
        "mean": round(statistics.mean(vals), 2),
        "std": round(statistics.pstdev(vals), 2),
    }


def _percentile_ci(vals: list[float]) -> list[float]:
    if len(set(vals)) == 1:
        return [round(vals[0], 2)] * 2
    cuts = statistics.quantiles(vals, n=40, method="inclusive")
    return [round(cuts[0], 2), round(cuts[-1], 2)]


def _repeats_chunk(tokens: list[str], min_repeats: int) -> bool:
    for size in range(1, 5):
        for start in range(len(tokens) - size * min_repeats + 1):
            chunk = tokens[start : start + size]
            if all(tokens[start + k * size : start + (k + 1) * size] == chunk for k in range(1, min_repeats)):
                return True
    return False


def is_repetition_loop(completion: str) -> bool:
    """True when the completion matches REPETITION_HEURISTIC."""
    lines = [line.strip() for line in completion.splitlines() if line.strip()]
    for period in range(1, 9):
        need = REPEAT_LINE_RUN if period == 1 else REPEAT_BLOCK_RUN
        run = 0
        for i in range(period, len(lines)):
            run = run + 1 if lines[i] == lines[i - period] else 0
            if (run + period) / period >= need:
                return True
    names = TEST_NAME.findall(completion)
    if any(_repeats_chunk(n.split("_"), REPEAT_NAME_CHUNK) for n in names):
        return True
    chain = 1
    for prev, cur in pairwise(names):
        chain = chain + 1 if cur.startswith(prev) and cur != prev else 1
        if chain >= GROWING_NAME_CHAIN:
            return True
    numbered: dict[str, list[int]] = defaultdict(list)
    for n in names:
        m = NUMERIC_SUFFIX.match(n)
        if m:
            numbered[m.group(1)].append(int(m.group(2)))
    return any(len(v) >= NUMBERED_NAMES and all(a < b for a, b in pairwise(v)) for v in numbered.values())


def has_unclosed_block(completion: str) -> bool:
    """True when a <file name=...>, <think> or <reasoning> block opens after the last matching close tag."""
    return any(completion.rfind(op) > completion.rfind(cl) for op, cl in OPEN_CLOSE_TAGS)


def classify_failure(sample: dict) -> str:
    """One FAILURE_LABELS label per sample. Precedence: pass, repetition_loop, truncated, then the grader's reason.
    truncated means finish_reason "length", or no gradable output with a block left open (an answer the grader did
    parse stays labeled by the grader even if a later block is open)."""
    if sample["pass"]:
        return "pass"
    completion, reason, ttype = sample["completion"], sample["reason"], sample["type"]
    if is_repetition_loop(completion):
        return "repetition_loop"
    if sample.get("finish_reason") == "length":
        return "truncated"
    if reason.startswith("no <file name=") or reason == "no parsable <answer>":
        return "truncated" if has_unclosed_block(completion) else "missing_output_format"
    if reason == "build failed":
        return "build_failed"
    if reason.startswith("policy:"):
        return "policy_violation"
    if ttype in ("T1", "T5") and HIDDEN_FAIL.match(reason):
        return "hidden_tests_fail"
    if ttype == "T2" and "pass on the correct driver" in reason:
        return "t2_fails_on_correct_driver"
    if ttype == "T2" and reason.startswith("mutation score"):
        return "t2_low_mutation_score"
    if ttype in ("T3", "T4") and reason == "wrong answer":
        return "wrong_answer"
    return "unknown"


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: twice the binomial(b + c, 1/2) tail at min(b, c), capped at 1."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_ci(samples: list[dict], tasks_by_id: dict[str, dict], reps: int, seed: int) -> dict:
    """95% percentile CI per type and for the macro averages, resampling item_id clusters with replacement within each
    task type (all seeds of a cluster's tasks move together). A type with a single cluster gets a zero-width CI."""
    clusters: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for s in samples:
        cell = clusters[s["type"]][tasks_by_id[s["task_id"]]["item_id"]]
        cell[0] += int(s["pass"])
        cell[1] += 1
    rng = random.Random(seed)
    types = [t for t in TASK_TYPES if t in clusters]
    cells = {t: list(clusters[t].values()) for t in types}
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(reps):
        rates = {}
        for t in types:
            picked = rng.choices(cells[t], k=len(cells[t]))
            rates[t] = _rate(sum(p for p, _ in picked), sum(n for _, n in picked))
            draws[t].append(rates[t])
        draws["macro_all"].append(statistics.mean(rates.values()))
        four = [rates[t] for t in FOUR_TYPES if t in rates]
        if four:
            draws["macro_t1_t4"].append(statistics.mean(four))
    return {k: _percentile_ci(v) for k, v in draws.items()}


def _breakdown(samples: list[dict], key) -> dict:
    cells: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    tasks: dict[str, set] = defaultdict(set)
    for s in samples:
        k = key(s)
        if k is None:
            continue
        cells[k][0] += int(s["pass"])
        cells[k][1] += 1
        tasks[k].add(s["task_id"])
    return {
        k: {"pass_rate": round(_rate(p, n), 2), "n_tasks": len(tasks[k]), "n_samples": n}
        for k, (p, n) in sorted(cells.items())
    }


def _t2_diagnostics(t2: list[dict]) -> dict | None:
    if not t2:
        return None
    valid = [s for s in t2 if "kill_vector" in s or s["reason"].startswith("mutation score")]
    return {
        "n_samples": len(t2),
        "valid_suite_rate": round(_rate(len(valid), len(t2)), 2),
        "mean_mutation_score_valid": round(statistics.mean(s["score"] for s in valid), 4) if valid else None,
        "threshold": T2_MIN_KILL,
        "threshold_pass_rate_valid": round(_rate(sum(s["pass"] for s in valid), len(valid)), 2) if valid else None,
        "definition": "valid = suite builds and passes all (>= 5) tests on the correct driver; pass = valid and "
        f"mutation score >= {T2_MIN_KILL}",
    }


def _token_stats(samples: list[dict]) -> dict | None:
    with_tokens = [s for s in samples if s.get("output_tokens")]
    with_finish = [s for s in samples if s.get("finish_reason")]
    if not with_tokens and not with_finish:
        return None
    out = {}
    for t in TASK_TYPES:
        toks = [s["output_tokens"] for s in with_tokens if s["type"] == t]
        fin = [s["finish_reason"] for s in with_finish if s["type"] == t]
        if not toks and not fin:
            continue
        out[t] = {
            "n": len(toks),
            "mean": round(statistics.mean(toks), 1) if toks else None,
            "p95": (
                statistics.quantiles(toks, n=20, method="inclusive")[18]
                if len(toks) > 1
                else (toks[0] if toks else None)
            ),
            "truncation_rate": round(_rate(fin.count("length"), len(fin)), 2) if fin else None,
        }
    return out


def summarize_samples(samples: list[dict], tasks_by_id: dict[str, dict], reps: int = 1000, seed: int = 0) -> dict:
    """All metrics for one model's samples; percentages rounded to 2 decimals. Raises on a sample whose task_id is not
    in tasks_by_id."""
    unknown = sorted({s["task_id"] for s in samples} - tasks_by_id.keys())
    if unknown:
        raise ValueError(f"{len(unknown)} sample task_ids are not in the tasks file, e.g. {unknown[:3]}")
    expected = defaultdict(int)
    for task in tasks_by_id.values():
        expected[task["type"]] += 1
    per_seed: dict[int, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for s in samples:
        per_seed[s["seed"]][s["type"]].append(bool(s["pass"]))
    seeds = sorted(per_seed)
    complete = all(sum(len(v) for v in per_seed[sd].values()) == len(tasks_by_id) for sd in seeds)
    rates = {sd: {t: _rate(sum(v), len(v)) for t, v in per_seed[sd].items()} for sd in seeds}
    cis = bootstrap_ci(samples, tasks_by_id, reps, seed)
    per_type = {}
    for t in TASK_TYPES:
        vals = {sd: rates[sd][t] for sd in seeds if t in rates[sd]}
        if vals:
            per_type[t] = {
                **_mean_std(vals),
                "n_tasks": expected[t],
                "ci95": cis[t],
                "n_samples_per_seed": {sd: len(per_seed[sd][t]) for sd in seeds},
            }
    macro_all = _mean_std({sd: statistics.mean(rates[sd].values()) for sd in seeds})
    four_seeds = {
        sd: statistics.mean(rates[sd][t] for t in FOUR_TYPES if t in rates[sd])
        for sd in seeds
        if any(t in rates[sd] for t in FOUR_TYPES)
    }
    weighted = _mean_std(
        {
            sd: _rate(sum(sum(v) for v in per_seed[sd].values()), sum(len(v) for v in per_seed[sd].values()))
            for sd in seeds
        }
    )
    t5 = per_type.get("T5")
    failures = {t: dict.fromkeys(FAILURE_LABELS, 0) for t in per_type}
    for s in samples:
        failures[s["type"]][classify_failure(s)] += 1
    parse = {}
    for t in ("T3", "T4"):
        rows = [s for s in samples if s["type"] == t]
        if rows:
            ok = sum(s["reason"] != "no parsable <answer>" for s in rows)
            parse[t] = round(_rate(ok, len(rows)), 2)
    return {
        "seeds": seeds,
        "n_samples": len(samples),
        "coverage": {
            "expected_tasks": len(tasks_by_id),
            "complete": complete,
            "per_seed": {sd: sum(len(v) for v in per_seed[sd].values()) for sd in seeds},
        },
        "std_convention": STD_CONVENTION,
        "per_type": per_type,
        "macro_all": {
            **macro_all,
            "ci95": cis["macro_all"],
            "definition": "mean over task types present of per-type pass@1 (%), as run_eval.summarize",
        },
        "macro_t1_t4": (
            {**_mean_std(four_seeds), "ci95": cis.get("macro_t1_t4"), "definition": "mean of T1-T4 pass@1 (%)"}
            if four_seeds
            else None
        ),
        "t5": (
            {
                "mean": t5["mean"],
                "std": t5["std"],
                "n_tasks": t5["n_tasks"],
                "warning": f"T5 has {t5['n_tasks']} test task(s); its pass@1 is not a reliable estimate",
            }
            if t5
            else None
        ),
        "sample_weighted": {**weighted, "definition": "passes / samples over all task types, per seed"},
        "by_vendor": _breakdown(samples, lambda s: tasks_by_id[s["task_id"]]["vendor"]),
        "by_family": _breakdown(samples, lambda s: tasks_by_id[s["task_id"]]["family"]),
        "by_bug_class": _breakdown(
            samples,
            lambda s: tasks_by_id[s["task_id"]]["reference"].get("bug_class") if s["type"] in ("T1", "T5") else None,
        ),
        "failures": failures,
        "repetition_heuristic": REPETITION_HEURISTIC,
        "t2": _t2_diagnostics([s for s in samples if s["type"] == "T2"]),
        "answer_parse_rate": parse,
        "output_tokens": _token_stats(samples),
        "bootstrap": {
            "reps": reps,
            "seed": seed,
            "level": 0.95,
            "method": "percentile; item_id clusters resampled with replacement within each task type, "
            "pooled over seeds",
        },
    }


def compare_paired(samples_a: list[dict], samples_b: list[dict]) -> dict:
    """Paired outcome counts over the (task_id, seed) pairs both models have, overall and per type, with the exact
    McNemar p-value; b = A passes and B fails, c = A fails and B passes."""
    a = {(s["task_id"], s["seed"]): s for s in samples_a}
    b = {(s["task_id"], s["seed"]): s for s in samples_b}
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise ValueError("the two models share no (task_id, seed) pair")
    groups: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for k in shared:
        pair = (bool(a[k]["pass"]), bool(b[k]["pass"]))
        groups["all"].append(pair)
        groups[a[k]["type"]].append(pair)
    out = {}
    for g in ["all", *[t for t in TASK_TYPES if t in groups]]:
        pairs = groups[g]
        n_b = sum(pa and not pb for pa, pb in pairs)
        n_c = sum(pb and not pa for pa, pb in pairs)
        out[g] = {
            "n_pairs": len(pairs),
            "b_a_only": n_b,
            "c_b_only": n_c,
            "both_pass": sum(pa and pb for pa, pb in pairs),
            "p_value": mcnemar_exact(n_b, n_c),
        }
    return {
        "pairs": out,
        "unpaired_a": len(a) - len(shared),
        "unpaired_b": len(b) - len(shared),
        "note": "pairs are task_id x seed; seeds of one task are not independent, so p-values are optimistic",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks", type=Path, required=True, help="frozen test tasks (.jsonl)")
    ap.add_argument("--samples", type=Path, required=True, help="results dir (s<seed>.samples.jsonl) or one file")
    ap.add_argument("--reps", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    ap.add_argument("--out", type=Path, default=None, help="write the JSON here instead of stdout")
    args = ap.parse_args()
    summary = {
        "samples": str(args.samples),
        "tasks": str(args.tasks),
        **summarize_samples(load_samples(args.samples), load_tasks_by_id(args.tasks), args.reps, args.seed),
    }
    text = json.dumps(summary, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
