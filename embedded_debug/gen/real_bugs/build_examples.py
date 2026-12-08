"""Turn mined real bug-fix candidates into type "R" SFT rows (fix and diff variants) and held-out eval records.

    python embedded_debug/gen/real_bugs/build_examples.py --candidates <candidates.jsonl> [...] \
        --test <ds>/test.jsonl --external <benchmark dir> [...] --out <dir> [--holdout-fraction 0.1]

Writes <out>/train.jsonl, <out>/heldout.jsonl and <out>/composition.json. Prompts never hold the commit message.
"""

import argparse
import difflib
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.decontam import EXTS, code_blocks  # noqa: E402

from gen.build_dataset import NEAR_DUP_JACCARD, _shingles, jaccard  # noqa: E402
from gen.llm import Teacher  # noqa: E402

DIAGNOSIS_WORDS = 120
DROP_EXAMPLES = 20
EXTERNAL_MAX_BYTES = 200_000  # decontam's size cap for external files
DIAGNOSIS_SPEC = "What is wrong and how the fix addresses it, at most 120 words."
TRAILER = re.compile(r"^\s*(?:[\w-]+-by|fixes|closes|resolves|change-id|link|refs?|see|bug|issue|jira|cc|"
                     r"upstream-status|\(cherry picked from)\b.*$", re.I | re.M)
REFERENCE = re.compile(r"\s*\([^()]*#\d+[^()]*\)|\s*#\d+\b|\s*\b[0-9a-f]{12,40}\b")  # issue/PR numbers, hashes
AREA_PREFIX = re.compile(r"^(?:[\w./,+\-\[\]]+:\s*)+")
SAFE_NAME = re.compile(r"[\w.]+")
DIAGNOSIS_OUT = re.compile(r"<diagnosis>\s*(.*?)\s*</diagnosis>", re.S)
TEACHER_PROMPT = """A maintainer fixed a defect in this firmware code. Explain the defect for a developer who sees only \
the code before the fix.

The commit message, for your understanding only (do not quote it, mention commits, or refer to "the patch"):
{message}

The fix as a unified diff:
```diff
{diff}```

Write the explanation as: symptom -> cause in the code (name the line, variable or register) -> how the fix \
addresses it, in 40 to 120 words, inside <diagnosis></diagnosis> and nothing else."""


class ShingleIndex:
    """Shingle sets under keys, with an inverted index so a near-duplicate query touches only overlapping sets."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.sets: list[set[int]] = []
        self.postings: dict[int, list[int]] = defaultdict(list)

    def add(self, key: str, shingles: set[int]) -> None:
        idx = len(self.keys)
        self.keys.append(key)
        self.sets.append(shingles)
        for s in shingles:
            self.postings[s].append(idx)

    def near(self, shingles: set[int], threshold: float) -> list[tuple[str, float]]:
        """Every (key, Jaccard) at or above threshold, best first."""
        counts = Counter(i for s in shingles for i in self.postings.get(s, ()))
        hits = []
        for idx, inter in counts.items():
            # Jaccard >= t needs |A & B| >= t * max(|A|, |B|); only those pairs pay for the exact value.
            if (inter >= threshold * max(len(shingles), len(self.sets[idx]))
                    and (j := jaccard(shingles, self.sets[idx])) >= threshold):
                hits.append((self.keys[idx], j))
        return sorted(hits, key=lambda h: -h[1])


def load_test_index(test_path: Path) -> ShingleIndex:
    """Every code block of the frozen test prompts, as decontam selects them."""
    rows = [json.loads(x) for x in test_path.read_text().splitlines() if x.strip()]
    index = ShingleIndex()
    for body, key in {b: k for k, b in code_blocks(rows)}.items():
        index.add(key, _shingles(body))
    return index


def load_external_index(roots: list[Path]) -> ShingleIndex:
    """Every C/C++/markdown file under the benchmark roots, as decontam selects them."""
    index = ShingleIndex()
    for root in roots:
        if not root.is_dir():
            raise SystemExit(f"--external {root} is not a directory")
        name = root.name if root.name != "repo" else root.parent.name
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in EXTS and p.stat().st_size < EXTERNAL_MAX_BYTES:
                index.add(f"{name}:{p.relative_to(root)}", _shingles(p.read_text(errors="ignore")))
    return index


def file_name(path: str) -> str:
    """The <file name=...> tag for a source path: its basename, restricted to the characters FILE_OUT accepts."""
    base = path.rsplit("/", 1)[-1]
    return base if SAFE_NAME.fullmatch(base) else re.sub(r"[^\w.]", "_", base)


def _ordered(functions: list[dict], side: str) -> list[str]:
    present = [f for f in functions if f[side] is not None]
    return [f[side] for f in sorted(present, key=lambda f: f[f"{side}_start_line"])]


def code_blocks_of(cand: dict) -> list[tuple[str, str, str]]:
    """(tag name, before block, after block) per file: the touched functions in source order."""
    return [(file_name(f["path"]), "\n".join(_ordered(f["functions"], "before")),
             "\n".join(_ordered(f["functions"], "after"))) for f in cand["files"]]


def diagnosis(cand: dict) -> str:
    """The commit's own explanation, without area prefixes, trailers, links, issue numbers or hashes."""
    subject, body = (REFERENCE.sub("", t) for t in (cand["subject"], cand["body"]))
    subject = AREA_PREFIX.sub("", subject).strip()
    body = "\n".join(ln for ln in TRAILER.sub("", body).split("\n") if "http" not in ln)
    text = f"{subject[:1].upper()}{subject[1:]}".rstrip(".") + ". " + body
    words = text.split()
    if len(words) > DIAGNOSIS_WORDS:
        cut = " ".join(words[:DIAGNOSIS_WORDS])
        end = cut.rfind(". ")
        text = cut[:end + 1] if end > len(cut) // 2 else cut + " ..."
    else:
        text = " ".join(words)
    funcs = ", ".join(f"`{fn['name']}`" for f in cand["files"] for fn in f["functions"])
    return f"{text}\nFix location: {funcs}."


def build_prompt(cand: dict, variant: str) -> str:
    blocks = code_blocks_of(cand)
    n_funcs = sum(1 for f in cand["files"] for fn in f["functions"] if fn["before"] is not None)
    where = " and ".join(f"{cand['repo']}/{f['path']}" for f in cand["files"])
    intro = (f"This function from {where} has a defect." if n_funcs == 1
             else f"These functions from {where} have a defect.")
    parts = [f"{intro} Find it and give a minimal fix."]
    for f, (name, before, _) in zip(cand["files"], blocks):
        if f["context"].strip():
            parts.append(f"Includes and definitions from {name} that the code uses:\n```c\n"
                         f"{f['context'].rstrip()}\n```")
        parts.append(f'<file name="{name}">\n{before.rstrip()}\n</file>')
    names = " / ".join(name for name, _, _ in blocks)
    if variant == "fix":
        fmt = (f"Answer in exactly this format:\n<diagnosis>\n{DIAGNOSIS_SPEC}\n</diagnosis>\n"
               f'<file name="{blocks[0][0]}">\n...the corrected function(s) shown above, complete, and nothing else '
               "from the file...\n</file>" + ("\nwith one <file> block per file." if len(blocks) > 1 else ""))
    else:
        fmt = (f"Answer in exactly this format:\n<diagnosis>\n{DIAGNOSIS_SPEC}\n</diagnosis>\n```diff\n...a minimal "
               f"unified diff against the code shown above (--- a/{names} +++ b/{names})...\n```")
    return "\n\n".join(parts + [fmt])


def unified_diff(cand: dict) -> str:
    """The fix as a unified diff between the shown (before) and fixed (after) code blocks."""
    return "".join("".join(difflib.unified_diff((before.rstrip() + "\n").splitlines(keepends=True),
                                                (after.rstrip() + "\n").splitlines(keepends=True),
                                                f"a/{name}", f"b/{name}", n=3))
                   for name, before, after in code_blocks_of(cand))


def teacher_diagnosis(cand: dict, teacher: Teacher) -> str | None:
    """A teacher-written diagnosis of the fix, or None when the reply is missing, too short or too long."""
    message = f"{cand['subject'].strip()}\n\n{TRAILER.sub('', cand['body']).strip()}".strip()
    reply = teacher.chat([{"role": "user", "content": TEACHER_PROMPT.format(message=message, diff=unified_diff(cand))}],
                         tag=f"real_bug_diagnosis:{cand['repo']}")
    m = DIAGNOSIS_OUT.search(reply)
    text = REFERENCE.sub("", m.group(1)).strip() if m else ""
    return text if 25 <= len(text.split()) <= 140 else None


def build_target(cand: dict, variant: str) -> str:
    head = f"<diagnosis>\n{cand.get('teacher_diagnosis') or diagnosis(cand)}\n</diagnosis>\n"
    if variant == "fix":
        return head + "\n".join(f'<file name="{name}">\n{after.rstrip()}\n</file>'
                                for name, _, after in code_blocks_of(cand))
    return f"{head}```diff\n{unified_diff(cand)}```"


def leaks(cand: dict, prompt: str) -> bool:
    """True when the prompt holds the commit subject, its body or any changed function's fixed text."""
    texts = [cand["subject"].strip(), cand["body"].strip()]
    texts += [fn["after"] for f in cand["files"] for fn in f["functions"]
              if fn["after"] is not None and fn["after"] != fn["before"]]
    return any(len(t) >= 12 and t in prompt for t in texts)


def structural_reason(cand: dict) -> str | None:
    funcs = [fn for f in cand["files"] for fn in f["functions"]]
    if not any(fn["before"] is not None for fn in funcs):
        return "no_before_function"
    if any(fn["after"] is None for fn in funcs):
        return "function_removed"
    names = [file_name(f["path"]) for f in cand["files"]]
    if len(set(names)) < len(names):
        return "duplicate_basename"
    return None


def provenance(cand: dict) -> dict:
    return {"repo": cand["repo"], "url": cand["url"], "commit": cand["commit"], "parent": cand["parent"],
            "author_date": cand["author_date"], "license": cand["license"],
            "files": [{"path": f["path"], "file_spdx": f["file_spdx"],
                       "functions": [fn["name"] for fn in f["functions"]]} for f in cand["files"]]}


def build_records(cand: dict, heldout: bool) -> list[dict]:
    """The fix and diff variants of one candidate: SFT rows, or eval records when held out."""
    out = []
    for variant in ("fix", "diff"):
        prompt, target = build_prompt(cand, variant), build_target(cand, variant)
        meta = {"task_id": f"real/{cand['repo']}/{cand['commit'][:12]}/{variant}", "type": "R",
                "family": cand["bug_category_guess"], "vendor": cand["vendor"], "variant": variant,
                "verification_tier": "C", "verification_result": "not_executed",
                "diagnosis_source": cand.get("diagnosis_source", "commit_message"),
                "matched_keywords": cand["matched_keywords"], "provenance": provenance(cand)}
        if heldout:
            reference = {"target": target, "files": {n: a for n, _, a in code_blocks_of(cand)}}
            grading = {"before": {n: b for n, b, _ in code_blocks_of(cand)}, "context":
                       {file_name(f["path"]): f["context"] for f in cand["files"]}}
            out.append({**meta, "prompt": prompt, "reference": json.dumps(reference), "grading": json.dumps(grading)})
        else:
            out.append({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
                        **meta})
    return out


def holdout_groups(cands: list[dict]) -> dict[str, str]:
    """Commit -> group id, where commits touching the same function of the same file share a group.

    One fix's fixed function can be the next fix's buggy input, so such commits must land in the same split.
    """
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for cand in cands:
        for f in cand["files"]:
            for fn in f["functions"]:
                a, b = root(cand["commit"]), root(f"{cand['repo']}:{f['path']}:{fn['name']}")
                parent[max(a, b)] = min(a, b)
    return {cand["commit"]: root(cand["commit"]) for cand in cands}


def is_heldout(group: str, fraction: float) -> bool:
    """Stable per group id, so reruns and added candidates rarely move a commit between splits."""
    return int(hashlib.sha256(group.encode()).hexdigest()[:15], 16) / 16 ** 15 < fraction


def select(cands: list[dict], test_index: ShingleIndex, ext_index: ShingleIndex) -> tuple[list[dict], list[dict]]:
    """Kept candidates and dropped ones ({"repo", "commit", "reason", "match"}), one decision per commit."""
    kept, dropped, seen, sigs, changes = [], [], set(), ShingleIndex(), {}
    for cand in cands:
        reason, match = structural_reason(cand), None
        if reason is None and cand["commit"] in seen:
            reason = "duplicate_commit"
        if reason is None and leaks(cand, build_prompt(cand, "fix") + build_prompt(cand, "diff")):
            reason = "fixed_code_in_prompt"
        texts = [t for f in cand["files"] for fn in f["functions"] for t in (fn["before"], fn["after"]) if t]
        for idx, why in ((test_index, "decontam_test"), (ext_index, "decontam_external")):
            for t in texts if reason is None else ():
                if hits := idx.near(_shingles(t), NEAR_DUP_JACCARD):
                    reason, match = why, {"key": hits[0][0][:200], "jaccard": round(hits[0][1], 3)}
                    break
        # A near duplicate has near-identical code and changes: two different fixes of one function are both kept.
        sig = _shingles("\n".join(texts))
        change = _shingles("".join(ln for ln in unified_diff(cand).splitlines(keepends=True)
                                   if ln[:1] in "+-" and ln[:3] not in ("+++", "---")))
        for key, j in sigs.near(sig, NEAR_DUP_JACCARD) if reason is None else ():
            if jaccard(change, changes[key]) >= NEAR_DUP_JACCARD:
                reason, match = "near_duplicate", {"key": key, "jaccard": round(j, 3)}
                break
        if reason is None:
            kept.append(cand)
            seen.add(cand["commit"])
            key = f"{cand['repo']}:{cand['commit']}"
            sigs.add(key, sig)
            changes[key] = change
        else:
            dropped.append({"repo": cand["repo"], "commit": cand["commit"], "reason": reason, "match": match})
    return kept, dropped


def composition(cands: list[dict], kept: list[dict], dropped: list[dict], train: list[dict],
                heldout: list[dict]) -> dict:
    by_reason: dict[str, list] = defaultdict(list)
    for d in dropped:
        by_reason[d["reason"]].append(d)
    count = lambda key: dict(Counter(key(c) for c in kept).most_common())  # noqa: E731
    return {"candidates": len(cands), "kept_commits": len(kept), "train_rows": len(train),
            "heldout_rows": len(heldout), "heldout_commits": len({r["provenance"]["commit"] for r in heldout}),
            "by_repo": count(lambda c: c["repo"]), "by_category": count(lambda c: c["bug_category_guess"]),
            "by_license": count(lambda c: c["license"]["spdx_guess"]),
            "by_diagnosis_source": count(lambda c: c.get("diagnosis_source", "commit_message")),
            "by_file_spdx": count(lambda c: " + ".join(sorted({f["file_spdx"] or "none" for f in c["files"]}))),
            "dropped_by_reason": {k: len(v) for k, v in sorted(by_reason.items(), key=lambda kv: -len(kv[1]))},
            "dropped_examples": {k: v[:DROP_EXAMPLES] for k, v in by_reason.items()},
            "threshold": NEAR_DUP_JACCARD}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidates", type=Path, nargs="+", required=True)
    ap.add_argument("--test", type=Path, required=True, help="frozen FirmFix test.jsonl")
    ap.add_argument("--external", type=Path, nargs="+", required=True, help="external benchmark directories")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout-fraction", type=float, default=0.0)
    ap.add_argument("--teacher-model", default=None,
                    help="rewrite each diagnosis with this model (served name); default: the cleaned commit message")
    ap.add_argument("--teacher-url", default=None, help="OpenAI-compatible base URL of a local teacher")
    ap.add_argument("--teacher-provider", default="local", choices=("local", "nebius", "openrouter"))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    cands = [json.loads(x) for p in args.candidates for x in p.read_text().splitlines() if x.strip()]
    test_index, ext_index = load_test_index(args.test), load_external_index(args.external)
    print(f"{len(cands)} candidates; {len(test_index.keys)} test code blocks, {len(ext_index.keys)} external files",
          flush=True)
    kept, dropped = select(cands, test_index, ext_index)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.teacher_model:
        teacher = Teacher(args.teacher_model, args.out / "teacher_ledger.jsonl", temperature=0.3, max_tokens=2048,
                          provider=args.teacher_provider, base_url=args.teacher_url)
        with ThreadPoolExecutor(args.workers) as ex:
            texts = list(ex.map(lambda c: teacher_diagnosis(c, teacher), kept))
        for cand, text in zip(kept, texts):
            if text:
                cand["teacher_diagnosis"], cand["diagnosis_source"] = text, f"teacher:{args.teacher_model}"
        print(f"teacher diagnoses: {sum(t is not None for t in texts)}/{len(kept)} (the rest keep the commit message)",
              flush=True)
    train, heldout = [], []
    groups = holdout_groups(kept)
    for cand in kept:
        h = is_heldout(groups[cand["commit"]], args.holdout_fraction)
        (heldout if h else train).extend(build_records(cand, h))
    for name, rows in (("train.jsonl", train), ("heldout.jsonl", heldout)):
        with (args.out / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    report = composition(cands, kept, dropped, train, heldout)
    (args.out / "composition.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "dropped_examples"}, indent=1))


if __name__ == "__main__":
    main()
