"""Dataset manifest: checksums, split sizes, counts by type/vendor/family/bug class and token budget of a FirmFix
dataset directory (train.jsonl, test.jsonl, stats.json).

    python embedded_debug/eval/manifest.py <dataset dir> [--tokenizer Qwen/Qwen3-4B-Instruct-2507] [--out x.json]
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

SPLITS = ("train", "test")
# Without a tokenizer, tokens are estimated from characters at this ratio.
CHARS_PER_TOKEN = 3.5


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file's bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get_git_revision(repo: Path) -> str:
    """`git rev-parse HEAD` of the repository holding `repo`; raises if it is not a git checkout."""
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def load_tokenizer(name: str | None):
    """A transformers tokenizer for `name`, or None when no name is given or transformers is not installed."""
    if not name:
        return None
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415 - optional: exact token counts only
    except ImportError:
        return None
    return AutoTokenizer.from_pretrained(name)


def _bug_class(row: dict) -> str:
    ref = row.get("reference")
    if isinstance(ref, str):
        ref = json.loads(ref)
    return (ref or {}).get("bug_class") or "unknown"


def _row_tokens(row: dict, tokenizer) -> tuple[int, int]:
    """(assistant tokens, whole-row tokens) for a chat row, exact when a tokenizer is given, else estimated."""
    messages = row["messages"]
    assistant = [m["content"] for m in messages if m["role"] == "assistant"]
    if tokenizer is None:
        return (round(sum(map(len, assistant)) / CHARS_PER_TOKEN),
                round(sum(len(m["content"]) for m in messages) / CHARS_PER_TOKEN))
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return (sum(len(tokenizer(a, add_special_tokens=False)["input_ids"]) for a in assistant),
            len(tokenizer(text, add_special_tokens=False)["input_ids"]))


def summarize_split(rows: list[dict], tokenizer, max_length: int) -> dict:
    """Counts and token budget of one split; assistant fields cover only rows that carry chat `messages`."""
    chat = [r for r in rows if "messages" in r]
    tokens = [_row_tokens(r, tokenizer) for r in chat]
    return {
        "rows": len(rows),
        "by_type": dict(sorted(Counter(r.get("type") or "unknown" for r in rows).items())),
        "by_vendor": dict(sorted(Counter(r.get("vendor") or "unknown" for r in rows).items())),
        "by_family": dict(sorted(Counter(r.get("family") or "unknown" for r in rows).items())),
        "by_bug_class": dict(sorted(Counter(_bug_class(r) for r in rows).items())),
        "unique_items": len({r["task_id"].split("/")[0] for r in rows}),
        "rows_with_messages": len(chat),
        "assistant_chars": sum(len(m["content"]) for r in chat for m in r["messages"] if m["role"] == "assistant"),
        "assistant_tokens": sum(a for a, _ in tokens),
        "rows_over_max_length": sum(t > max_length for _, t in tokens),
    }


def build_manifest(dataset_dir: Path, tokenizer_name: str | None = None, max_length: int = 8192,
                   repo: Path | None = None) -> dict:
    """Manifest of a dataset directory. Raises if it holds neither train.jsonl nor test.jsonl."""
    present = [s for s in SPLITS if (dataset_dir / f"{s}.jsonl").is_file()]
    if not present:
        raise FileNotFoundError(f"{dataset_dir} holds neither train.jsonl nor test.jsonl")
    tokenizer = load_tokenizer(tokenizer_name)
    splits = {}
    for s in present:
        rows = [json.loads(line) for line in (dataset_dir / f"{s}.jsonl").read_text().splitlines() if line.strip()]
        splits[s] = summarize_split(rows, tokenizer, max_length)
    stats_path = dataset_dir / "stats.json"
    stats_counts = json.loads(stats_path.read_text()).get("counts") if stats_path.is_file() else None
    if tokenizer is None:
        token_note = (f"estimated as characters / {CHARS_PER_TOKEN}"
                      + (f"; tokenizer {tokenizer_name!r} unavailable (transformers not installed)"
                         if tokenizer_name else ""))
    else:
        token_note = f"exact, tokenizer {tokenizer_name!r} with its chat template"
    return {
        "name": dataset_dir.resolve().name,
        "path": str(dataset_dir.resolve()),
        "git_revision": get_git_revision(repo or Path(__file__).resolve().parent),
        "files": {f.name: sha256_file(f) for f in sorted(dataset_dir.iterdir()) if f.is_file()},
        "splits": splits,
        "stats_counts_match": (None if stats_counts is None else
                               all(stats_counts.get(s) == splits[s]["by_type"] for s in present)),
        "max_length": max_length,
        "tokens_exact": tokenizer is not None,
        "token_counts": token_note,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path, help="dataset directory")
    ap.add_argument("--tokenizer", default=None, help="tokenizer for exact counts (needs transformers)")
    ap.add_argument("--max-length", type=int, default=8192, help="rows longer than this many tokens are counted")
    ap.add_argument("--out", type=Path, default=None, help="write the JSON here instead of stdout")
    args = ap.parse_args()
    text = json.dumps(build_manifest(args.dataset, args.tokenizer, args.max_length), indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
