"""Check FirmFix training data for overlap with external embedded benchmarks and with its own test split.

    python embedded_debug/eval/decontam.py --train <ds>/train.jsonl --test <ds>/test.jsonl \
        --external <benchmark dir> [<benchmark dir> ...] --out <report.json>

Every C source in the training rows (driver.c, tests.c and file blocks in prompts and targets) is compared with every
C/C++ file and prompt.md under each external directory using the 5-token shingle Jaccard of build_dataset, and with
the test split's prompts. A benchmark canary string found anywhere in the training data is also reported.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen.build_dataset import NEAR_DUP_JACCARD, _shingles, jaccard  # noqa: E402

FILE_BLOCK = re.compile(r'<file name="([\w.]+)">\s*\n?(.*?)</file>', re.S)
CANARIES = ("62620701-1621-49f9-846a-98c5fb38b92b",)  # EmbedGym
EXTS = {".c", ".h", ".cpp", ".ino", ".md"}
# Shared harness files appear in every prompt; comparing them would only measure the harness.
SKIP = {"test.h", "hal_model.h", "hal.h"}


def code_blocks(rows: list[dict]) -> list[tuple[str, str]]:
    out = []
    for r in rows:
        text = "\n".join(m["content"] for m in r.get("messages", [])) or r.get("prompt", "")
        for name, body in FILE_BLOCK.findall(text):
            if name not in SKIP and len(body) > 200:
                out.append((f"{r['task_id']}:{name}", body))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--external", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    load = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()]  # noqa: E731
    train, test = load(args.train), load(args.test)
    raw = args.train.read_text()
    blocks = code_blocks(train)
    uniq = {}
    for key, body in blocks:
        uniq.setdefault(body, key)
    train_sh = [(k, _shingles(b)) for b, k in uniq.items()]
    report = {
        "train_rows": len(train),
        "train_code_files": len(train_sh),
        "threshold": NEAR_DUP_JACCARD,
        "canaries_found": [c for c in CANARIES if c in raw],
        "external": {},
    }
    for root in args.external:
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix in EXTS and p.stat().st_size < 200_000]
        ext_sh = [(str(p.relative_to(root)), _shingles(p.read_text(errors="ignore"))) for p in files]
        best = (0.0, "", "")
        hits = []
        for k, sh in train_sh:
            for name, esh in ext_sh:
                j = jaccard(sh, esh)
                if j > best[0]:
                    best = (j, k, name)
                if j >= NEAR_DUP_JACCARD:
                    hits.append({"train": k, "external": name, "jaccard": round(j, 3)})
        report["external"][root.name if root.name != "repo" else root.parent.name] = {
            "files": len(ext_sh),
            "max_jaccard": round(best[0], 3),
            "max_pair": best[1:],
            "near_duplicates": hits,
        }
    # Train vs test, per file name: the split bounds driver.c; headers that describe the same simulated peripheral
    # are task context and may be close. Answers are compared separately (T2 targets vs test reference tests).
    test_by_name: dict[str, list] = {}
    for body, key in {b: k for k, b in code_blocks(test)}.items():
        test_by_name.setdefault(key.split(":")[-1], []).append(_shingles(body))
    per_file = {}
    for k, sh in train_sh:
        name = k.split(":")[-1]
        best = max((jaccard(sh, t) for t in test_by_name.get(name, [])), default=0.0)
        per_file[name] = max(per_file.get(name, 0.0), round(best, 3))
    t2_train = [_shingles(r["messages"][1]["content"]) for r in train if r["type"] == "T2"]
    t2_test = [
        _shingles(
            json.loads(t["reference"])["tests.c"] if isinstance(t["reference"], str) else t["reference"]["tests.c"]
        )
        for t in test
        if t["type"] == "T2"
    ]
    report["test_split"] = {
        "max_train_test_jaccard_by_file": per_file,
        "max_t2_target_vs_test_reference": round(
            max((jaccard(a, b) for a in t2_train for b in t2_test), default=0.0), 3
        ),
        "identical_prompts": len({r["messages"][0]["content"] for r in train} & {t["prompt"] for t in test}),
    }
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "external"}, indent=1))
    for k, v in report["external"].items():
        print(
            k,
            v["files"],
            "files, max Jaccard",
            v["max_jaccard"],
            v["max_pair"],
            len(v["near_duplicates"]),
            "near dups",
        )


if __name__ == "__main__":
    main()
