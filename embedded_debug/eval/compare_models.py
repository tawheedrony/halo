"""Compare models on the FirmFix test set: a markdown table of per-type pass@1, macro averages and CIs, plus a JSON
file with every metric from eval.metrics and an optional paired McNemar test.

    python embedded_debug/eval/compare_models.py --tasks <test.jsonl> --model base=<results> --model sft=<results> \
        --out <path>.json [--table <path>] [--paired base sft]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import (  # noqa: E402
    FAILURE_LABELS,
    FOUR_TYPES,
    STD_CONVENTION,
    compare_paired,
    load_samples,
    load_tasks_by_id,
    summarize_samples,
)
from eval.run_eval import TASK_TYPES  # noqa: E402


def _cell(m: dict | None) -> str:
    return "-" if m is None else f"{m['mean']:.2f} ± {m['std']:.2f}"


def _ci(ci: list[float] | None) -> str:
    return "-" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def build_markdown(summaries: dict[str, dict], paired: dict | None, paired_names: list[str] | None) -> str:
    """The comparison as markdown: headline table, per-type CIs, failure taxonomy, T2 diagnostics, paired test."""
    n_t5 = next((s["t5"]["n_tasks"] for s in summaries.values() if s["t5"]), 0)
    head = [
        "model",
        *FOUR_TYPES,
        f"T5 (n={n_t5})",
        "macro (all)",
        "macro T1-T4",
        "sample-weighted",
        "macro 95% CI",
        "macro T1-T4 95% CI",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, s in summaries.items():
        label = name if s["coverage"]["complete"] else f"{name} (partial)"
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    *[_cell(s["per_type"].get(t)) for t in FOUR_TYPES],
                    _cell(s["per_type"].get("T5")),
                    _cell(s["macro_all"]),
                    _cell(s["macro_t1_t4"]),
                    _cell(s["sample_weighted"]),
                    _ci(s["macro_all"]["ci95"]),
                    _ci(s["macro_t1_t4"]["ci95"] if s["macro_t1_t4"] else None),
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"pass@1 in %, mean ± {STD_CONVENTION} (seeds per model: "
        + ", ".join(f"{n}: {s['seeds']}" for n, s in summaries.items())
        + ").",
        f"T5 has {n_t5} test task(s): reported apart and not a reliable estimate; macro (all) includes it "
        "as run_eval does, macro T1-T4 leaves it out.",
        "95% CIs: percentile bootstrap over item_id clusters within each task type, pooled over seeds.",
    ]
    partial = [n for n, s in summaries.items() if not s["coverage"]["complete"]]
    if partial:
        lines.append(
            "Partial runs (not every seed scored every task): "
            + ", ".join(
                f"{n} {summaries[n]['coverage']['per_seed']} of {summaries[n]['coverage']['expected_tasks']}"
                for n in partial
            )
            + "."
        )
    lines += [
        "",
        "Per-type 95% CI:",
        "",
        "| model | " + " | ".join(TASK_TYPES) + " |",
        "|" + "---|" * (len(TASK_TYPES) + 1),
    ]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | "
            + " | ".join(_ci(s["per_type"][t]["ci95"]) if t in s["per_type"] else "-" for t in TASK_TYPES)
            + " |"
        )
    used = [
        lab for lab in FAILURE_LABELS if any(f.get(lab) for s in summaries.values() for f in s["failures"].values())
    ]
    lines += [
        "",
        "Failure taxonomy (samples, all seeds):",
        "",
        "| model | type | " + " | ".join(used) + " |",
        "|" + "---|" * (len(used) + 2),
    ]
    for name, s in summaries.items():
        for t, counts in s["failures"].items():
            lines.append(f"| {name} | {t} | " + " | ".join(str(counts[lab]) for lab in used) + " |")
    lines += [
        "",
        "T2 and answer diagnostics:",
        "",
        "| model | T2 valid-suite % | mean mutation score (valid) | T2 pass % among valid | T3 parse % | "
        "T4 parse % | output tokens mean / p95 | truncation % |",
        "|" + "---|" * 8,
    ]
    for name, s in summaries.items():
        t2 = s["t2"] or {}
        toks = s["output_tokens"]
        tok_cell = trunc_cell = "n/a"
        if toks:
            tok_cell = ", ".join(f"{t} {v['mean']}/{v['p95']}" for t, v in toks.items() if v["mean"] is not None)
            trunc_cell = ", ".join(
                f"{t} {v['truncation_rate']}" for t, v in toks.items() if v["truncation_rate"] is not None
            )
        lines.append(
            f"| {name} | {t2.get('valid_suite_rate', '-')} | {t2.get('mean_mutation_score_valid', '-')} | "
            f"{t2.get('threshold_pass_rate_valid', '-')} | {s['answer_parse_rate'].get('T3', '-')} | "
            f"{s['answer_parse_rate'].get('T4', '-')} | {tok_cell or 'n/a'} | {trunc_cell or 'n/a'} |"
        )
    if paired:
        a, b = paired_names
        lines += [
            "",
            f"Paired comparison, A = {a}, B = {b} (task_id x seed pairs; exact two-sided McNemar):",
            "",
            "| group | pairs | b: A pass, B fail | c: A fail, B pass | both pass | p |",
            "|" + "---|" * 6,
        ]
        for g, v in paired["pairs"].items():
            lines.append(
                f"| {g} | {v['n_pairs']} | {v['b_a_only']} | {v['c_b_only']} | {v['both_pass']} | {v['p_value']:.4g} |"
            )
        lines.append(f"Note: {paired['note']}.")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks", type=Path, required=True, help="frozen test tasks (.jsonl)")
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="a model's results dir (s<seed>.samples.jsonl) or one .samples.jsonl file; repeatable",
    )
    ap.add_argument("--out", type=Path, required=True, help="JSON output path (keep it outside the repository)")
    ap.add_argument("--table", type=Path, default=None, help="also write the markdown table to this path")
    ap.add_argument("--paired", nargs=2, metavar=("A", "B"), default=None, help="McNemar test between two models")
    ap.add_argument("--reps", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    args = ap.parse_args()

    paths = {}
    for spec in args.model:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--model takes NAME=PATH, got {spec!r}")
        if name in paths:
            raise SystemExit(f"--model name {name!r} given twice")
        paths[name] = Path(path)
    if args.paired and not set(args.paired) <= paths.keys():
        raise SystemExit(f"--paired names {args.paired} must be among the --model names {sorted(paths)}")
    tasks_by_id = load_tasks_by_id(args.tasks)
    samples = {name: load_samples(p) for name, p in paths.items()}
    summaries = {name: summarize_samples(s, tasks_by_id, args.reps, args.seed) for name, s in samples.items()}
    paired = compare_paired(samples[args.paired[0]], samples[args.paired[1]]) if args.paired else None
    table = build_markdown(summaries, paired, args.paired)
    out = {
        "tasks": str(args.tasks),
        "models": {n: {"path": str(p), **summaries[n]} for n, p in paths.items()},
        "paired": ({"a": args.paired[0], "b": args.paired[1], **paired} if paired else None),
        "markdown": table,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    if args.table:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(table)
    print(table)


if __name__ == "__main__":
    main()
