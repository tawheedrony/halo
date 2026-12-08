"""Verify, tier and de-duplicate generated K rows and write a composition report.

Tier A: a program in the answer built and passed its asserts; B: the deterministic answer check passed; C: the prompt
quotes an excerpt of a registered document; D: none (kept apart unless --include-unverified). Failed checks and near
duplicates of a kept row or of a frozen test prompt (--test) are rejected with a reason.
"""

import argparse
import dataclasses
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.runner import BANNED_IN_MODEL_C, Executor, policy_violations, subprocess_executor  # noqa: E402

from gen.build_dataset import NEAR_DUP_JACCARD, _shingles  # noqa: E402
from gen.knowledge.generate_sft import load_sources, resolve_generator  # noqa: E402
from gen.tasks import FILE_OUT, extract_answer  # noqa: E402

TIERS = ("A", "B", "C", "D")
SYNTAX_FLAGS = ("-std=c11 -fsyntax-only -Wall -Werror=implicit-function-declaration -Werror=implicit-int "
                "-Werror=int-conversion -Werror=incompatible-pointer-types -Werror=return-type")
RUN_FLAGS = "-std=c11 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all"
RUN_TIMEOUT_S = 10
RUN_MEMORY_KB = 1 << 20
EXEC_TIMEOUT_S = 120.0
ALLOWED_HEADERS = frozenset({"assert.h", "inttypes.h", "limits.h", "stdalign.h", "stdatomic.h", "stdbool.h",
                             "stddef.h", "stdint.h", "stdio.h", "stdlib.h", "string.h"})
INCLUDE = re.compile(r'#\s*include\s*([<"])([^>"]+)[>"]')
C_FENCE = re.compile(r"```(?:c|h|cpp|c\+\+)[ \t]*\n", re.I)
MAIN = re.compile(r"\bint\s+main\s*\(")
ASSERT = re.compile(r"\bassert\s*\(")
MARKER = re.compile(r"^(SYNTAX|RUN|BUILD) (\S+) (OK|FAIL|EXIT \d+)$", re.M)
BANNED = tuple(b for b in BANNED_IN_MODEL_C if b[1] in ("process control", "inline assembly", "attribute")) + (
    (re.compile(r"\b(?:fopen|freopen|remove|rename|tmpfile|tmpnam|getenv)\s*\("), "file system access"),)


@dataclasses.dataclass
class CodeCheck:
    reason: str  # "" when every file compiled and every program passed
    checked: int  # files syntax-checked
    ran: int  # programs with asserts that exited 0


@dataclasses.dataclass
class Verdict:
    tier: str  # "" when rejected
    reason: str
    result: str


def _code_script(names: list[str], programs: list[str], libs: list[str]) -> str:
    parts = [f'if gcc {SYNTAX_FLAGS} {n} > {n}.syn 2>&1; then echo "SYNTAX {n} OK"; '
             f'else echo "SYNTAX {n} FAIL"; grep -m1 "error" {n}.syn; fi' for n in names]
    for n in programs:
        others = " ".join(x for x in libs if x != n)
        parts.append(f'if gcc {RUN_FLAGS} {n} {others} -o {n}.bin -lm > {n}.bld 2>&1; then '
                     f'(ulimit -v {RUN_MEMORY_KB}; timeout {RUN_TIMEOUT_S} ./{n}.bin > {n}.out 2>&1); '
                     f'echo "RUN {n} EXIT $?"; tail -n 3 {n}.out; else echo "BUILD {n} FAIL"; grep -m1 "error" '
                     f'{n}.bld; fi')
    return "\n".join(parts)


def check_code(files: dict[str, str], run: bool, executor: Executor = subprocess_executor) -> CodeCheck:
    """Policy-check every file, syntax-check each .c file, and (when run) build and run each .c file that defines
    main() and uses assert(), linked with the files that define no main()."""
    for name, body in files.items():
        if name.startswith("."):
            return CodeCheck(f"bad_file_name: {name}", 0, 0)
        bad = policy_violations(body, BANNED)
        if bad:
            return CodeCheck(f"policy: {name}: {', '.join(bad)}", 0, 0)
        code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", body, flags=re.S)
        for kind, header in INCLUDE.findall(code):
            if (kind == "<" and header not in ALLOWED_HEADERS) or (kind == '"' and header not in files):
                return CodeCheck(f"include: {name}: {header}", 0, 0)
    c_files = sorted(n for n in files if n.endswith(".c"))
    if not c_files:
        return CodeCheck("", 0, 0)
    programs = [n for n in c_files if run and MAIN.search(files[n]) and ASSERT.search(files[n])]
    libs = [n for n in c_files if not MAIN.search(files[n])]
    res = executor(_code_script(c_files, programs, libs), files, EXEC_TIMEOUT_S)
    if res.timed_out:
        return CodeCheck("timeout", 0, 0)
    marks = list(MARKER.finditer(res.stdout))
    detail = {(m.group(1), m.group(2)): (m.group(3), res.stdout[m.end():marks[i + 1].start() if i + 1 < len(marks)
                                                                    else len(res.stdout)].strip()[:300])
              for i, m in enumerate(marks)}
    for n in c_files:
        status, why = detail.get(("SYNTAX", n), ("FAIL", "no result"))
        if status != "OK":
            return CodeCheck(f"compile_error: {n}: {why}", 0, 0)
    for n in programs:
        if ("BUILD", n) in detail:
            return CodeCheck(f"build_failed: {n}: {detail[('BUILD', n)][1]}", len(c_files), 0)
        status, why = detail.get(("RUN", n), ("EXIT -1", "no result"))
        if status != "EXIT 0":
            return CodeCheck(f"run_failed: {n}: {status.lower()} {why}".strip(), len(c_files), 0)
    return CodeCheck("", len(c_files), len(programs))


def _squash(text: str) -> str:
    return " ".join(text.split())


def verify_row(row: dict, sources: dict[str, dict], executor: Executor = subprocess_executor) -> Verdict:
    """Run every check that applies to the row and give its tier, or the first failed check as the reason."""
    user, answer = row["messages"][0]["content"], row["messages"][-1]["content"]

    def reject(reason: str) -> Verdict:
        return Verdict("", reason, "")

    if C_FENCE.search(user) or C_FENCE.search(answer):
        return reject("unchecked_code_fence: C code outside a <file> block")
    notes = []
    if row.get("generator"):
        spec = resolve_generator(row["generator"])
        pred = extract_answer(answer)
        if pred is None:
            return reject("no_answer")
        if not spec.grade(row["reference_answer"], pred):
            return reject("answer_mismatch")
        notes.append(f"answer matches {spec.name}")
    ran = 0
    for where, text, run in (("question", user, False), ("response", answer, True)):
        files = dict(FILE_OUT.findall(text))
        if not files:
            continue
        chk = check_code(files, run, executor)
        if chk.reason:
            return reject(f"{chk.reason} (in {where})")
        ran += chk.ran
        notes.append(f"{where}: {chk.checked} C file(s) compile" +
                     (f", {chk.ran} program(s) passed their asserts" if chk.ran else ""))
    if row.get("task_type") in ("C", "D") and not ran:
        return reject("missing_runnable_program")
    src = sources.get(row.get("source") or "")
    grounded = bool(src and src["source_type"] not in ("generator", "model") and row.get("source_excerpt")
                    and _squash(row["source_excerpt"]) in _squash(user))
    if grounded:
        notes.append(f"quotes an excerpt of {src['id']} ({row.get('source_revision')})")
    tier = "A" if ran else "B" if row.get("generator") else "C" if grounded else "D"
    return Verdict(tier, "", "; ".join(notes) or "no executable, deterministic or source check applies")


class ShingleIndex:
    """Shingle sets behind an inverted index: the best Jaccard of a new set against every added set, computed from
    shared-shingle counts so only sets sharing a shingle are touched."""

    def __init__(self) -> None:
        self._sizes: list[int] = []
        self._postings: dict[int, list[int]] = defaultdict(list)

    def add(self, shingles: set[int]) -> None:
        idx = len(self._sizes)
        self._sizes.append(len(shingles))
        for s in shingles:
            self._postings[s].append(idx)

    def best(self, shingles: set[int]) -> float:
        shared = Counter(i for s in shingles for i in self._postings.get(s, ()))
        return max((k / (len(shingles) + self._sizes[i] - k) for i, k in shared.items()), default=0.0)


def deduplicate(rows: list[dict], test_prompts: list[str], threshold: float) -> tuple[list[dict], list[dict], float]:
    """(kept, rejected, max Jaccard of a kept free-form row against the test prompts). Rows from a deterministic
    template share its fixed text by design, so they are de-duplicated on exact prompt text; free-form rows on
    5-token shingle Jaccard >= threshold, against kept rows and test prompts."""
    test_exact = set(test_prompts)
    test_index = ShingleIndex()
    for p in test_prompts:
        test_index.add(_shingles(p))
    kept_index, seen, kept, rejected, worst = ShingleIndex(), set(), [], [], 0.0
    for row in sorted(rows, key=lambda r: TIERS.index(r["verification_tier"])):
        prompt = row["messages"][0]["content"]
        if prompt in test_exact:
            rejected.append({**row, "reject_reason": "test_prompt_duplicate"})
            continue
        if row.get("generator"):
            if prompt in seen:
                rejected.append({**row, "reject_reason": "duplicate"})
                continue
            seen.add(prompt)
            kept.append(row)
            continue
        sh = _shingles(prompt)
        vs_test = test_index.best(sh)
        if vs_test >= threshold:
            rejected.append({**row, "reject_reason": f"near_duplicate_test: jaccard {vs_test:.2f}"})
            continue
        vs_kept = kept_index.best(sh)
        if vs_kept >= threshold:
            rejected.append({**row, "reject_reason": f"near_duplicate: jaccard {vs_kept:.2f}"})
            continue
        kept_index.add(sh)
        kept.append(row)
        worst = max(worst, vs_test)
    return kept, rejected, worst


def _reason_class(reason: str) -> str:
    return reason.split(":")[0].split(" (")[0]


def build_report(n_in: int, kept: list[dict], rejected: list[dict], include_unverified: bool, worst: float,
                 threshold: float, test: Path | None) -> dict:
    by: dict[str, dict[str, Counter]] = {k: defaultdict(Counter) for k in ("concept", "task_type", "generator")}
    for r in kept:
        for key in by:
            by[key][r.get(key) or "free-form"][r["verification_tier"]] += 1
    production = [r for r in kept if r["verification_tier"] != "D" or include_unverified]
    return {"input_rows": n_in, "production_rows": len(production), "unverified_rows": len(kept) - len(production),
            "rejected_rows": len(rejected), "by_tier": dict(Counter(r["verification_tier"] for r in kept)),
            **{f"by_{k}": {name: dict(c) for name, c in sorted(v.items())} for k, v in by.items()},
            "rejected_by_reason": dict(Counter(_reason_class(r["reject_reason"]) for r in rejected).most_common()),
            "near_duplicate_threshold": threshold, "test_file": str(test) if test else None,
            "max_free_form_jaccard_vs_test": round(worst, 3)}


def verify_rows(rows: list[dict], sources: dict[str, dict], test_prompts: list[str], threshold: float,
                workers: int, executor: Executor = subprocess_executor) -> tuple[list[dict], list[dict], float]:
    """(kept rows with their tier set, rejected rows with reject_reason, max free-form Jaccard vs test)."""
    with ThreadPoolExecutor(workers) as ex:
        verdicts = list(ex.map(lambda r: verify_row(r, sources, executor), rows))
    passed, rejected = [], []
    for row, v in zip(rows, verdicts):
        if v.tier:
            passed.append({**row, "verification_tier": v.tier, "verification_result": v.result})
        else:
            rejected.append({**row, "verification_tier": "", "verification_result": v.reason,
                             "reject_reason": v.reason})
    kept, dups, worst = deduplicate(passed, test_prompts, threshold)
    return kept, rejected + dups, worst


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=Path, nargs="+", required=True, help="generate_sft.py output JSONL file(s)")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--test", type=Path, default=None, help="frozen test split (read only) to de-duplicate against")
    ap.add_argument("--include-unverified", action="store_true", help="put tier D rows in production.jsonl too")
    ap.add_argument("--threshold", type=float, default=NEAR_DUP_JACCARD)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = [json.loads(line) for p in args.rows for line in p.read_text().splitlines() if line.strip()]
    test_prompts = ([json.loads(line)["prompt"] for line in args.test.read_text().splitlines() if line.strip()]
                    if args.test else [])
    kept, rejected, worst = verify_rows(rows, load_sources(), test_prompts, args.threshold, args.workers)
    order = {r["id"]: i for i, r in enumerate(rows)}
    kept.sort(key=lambda r: order[r["id"]])
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "production.jsonl",
           [r for r in kept if r["verification_tier"] != "D" or args.include_unverified])
    _write(args.out / "unverified.jsonl",
           [r for r in kept if r["verification_tier"] == "D" and not args.include_unverified])
    _write(args.out / "rejected.jsonl", rejected)
    report = build_report(len(rows), kept, rejected, args.include_unverified, worst, args.threshold, args.test)
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("by_") or k == "by_tier"}, indent=1))


if __name__ == "__main__":
    main()
