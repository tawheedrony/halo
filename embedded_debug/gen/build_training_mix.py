"""Build a FirmFix training set from several SFT-row sources at target shares of supervised (assistant) tokens.

    python embedded_debug/gen/build_training_mix.py --config <mix.json> [--out <dir>]

Rows of excluded or test items and rows repeating a held-out prompt are dropped; no row is used more than its source's
max_repeat times, and a short source is used whole with its shortfall reported instead of duplicated.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path

CHARS_PER_TOKEN = 3.5
CONFIG_KEYS = {"seed", "base_test", "exclude_items", "exclude_prompts", "out", "sources", "total_tokens", "anchor",
               "tokenizer", "notes"}
SOURCE_KEYS = {"name", "path", "share", "types", "max_repeat", "notes"}


def resolve_path(raw: str, base: Path) -> Path:
    """Expand environment variables and resolve a relative path against base; raises on an unset variable."""
    expanded = os.path.expandvars(raw)
    if "$" in expanded:
        raise SystemExit(f"unset environment variable in path {raw!r}: export it before building the mix")
    p = Path(expanded)
    return p if p.is_absolute() else (base / p).resolve()


def load_config(path: Path) -> dict:
    """Read a mix config; paths are resolved against the config's directory. Raises on unknown keys, duplicate
    source names, shares that are not positive or do not sum to 1, max_repeat below 1 or an unknown anchor."""
    cfg = json.loads(path.read_text())
    base = path.resolve().parent
    if unknown := set(cfg) - CONFIG_KEYS:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)}; allowed: {sorted(CONFIG_KEYS)}")
    for key in ("seed", "base_test", "sources"):
        if key not in cfg:
            raise SystemExit(f"{path}: missing required key {key!r}")
    sources = cfg["sources"]
    names = [s["name"] for s in sources]
    if len(set(names)) != len(names) or not names:
        raise SystemExit(f"{path}: source names must be unique and non-empty, got {names}")
    for s in sources:
        if unknown := set(s) - SOURCE_KEYS:
            raise SystemExit(f"{path}: source {s['name']}: unknown keys {sorted(unknown)}")
        if not s.get("share", 0) > 0:
            raise SystemExit(f"{path}: source {s['name']}: share must be > 0")
        if s.setdefault("max_repeat", 1) < 1:
            raise SystemExit(f"{path}: source {s['name']}: max_repeat must be >= 1")
        s["path"] = resolve_path(s["path"], base)
    if not math.isclose(sum(s["share"] for s in sources), 1.0, abs_tol=1e-6):
        raise SystemExit(f"{path}: shares sum to {sum(s['share'] for s in sources)}, not 1")
    if cfg.get("anchor") is not None and cfg["anchor"] not in names:
        raise SystemExit(f"{path}: anchor {cfg['anchor']!r} is not a source name")
    cfg["base_test"] = resolve_path(cfg["base_test"], base)
    cfg["exclude_items"] = [resolve_path(p, base) for p in cfg.get("exclude_items", [])]
    cfg["exclude_prompts"] = [resolve_path(p, base) for p in cfg.get("exclude_prompts", [])]
    if cfg.get("out") is not None:
        cfg["out"] = resolve_path(cfg["out"], base)
    return cfg


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} does not exist: build that source first")
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def build_token_counter(tokenizer: str | None) -> Callable[[str], float]:
    """Supervised-token counter: exact with a transformers tokenizer, else characters / CHARS_PER_TOKEN (estimated)."""
    if tokenizer is None:
        return lambda text: len(text) / CHARS_PER_TOKEN
    from transformers import AutoTokenizer  # noqa: PLC0415 - optional: exact counts only where transformers exists

    tok = AutoTokenizer.from_pretrained(tokenizer)
    return lambda text: float(len(tok(text, add_special_tokens=False)["input_ids"]))


def read_item_ids(path: Path) -> list[str]:
    """Item ids from a JSON list file such as build_dev_split's dev_items.json; raises on any other shape."""
    ids = json.loads(path.read_text())
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise SystemExit(f"{path}: expected a JSON list of item ids")
    return ids


def row_item(row: dict) -> str:
    return row["task_id"].split("/")[0]


def row_tokens(row: dict, count: Callable[[str], float]) -> float:
    return sum(count(m["content"]) for m in row["messages"] if m["role"] == "assistant")


def plan_copies(tokens: list[float], target: float, max_repeat: int, rng: random.Random) -> list[int]:
    """Row indices (a row repeats at most max_repeat times) whose tokens approach target: whole passes over the source,
    then a seeded subsample whose cut is the row that lands closest to the remainder."""
    total = sum(tokens)
    if total == 0 or target <= 0:
        return []
    passes = min(max_repeat, math.floor(target / total + 1e-9))
    picks = list(range(len(tokens))) * passes
    remainder = target - passes * total
    if passes == max_repeat or remainder <= 0:
        return picks
    order = rng.sample(range(len(tokens)), len(tokens))
    got = 0.0
    for i in order:
        if got + tokens[i] >= remainder:
            if got + tokens[i] - remainder < remainder - got:
                picks.append(i)
            break
        picks.append(i)
        got += tokens[i]
    return picks


def build_mix(cfg: dict, out: Path) -> dict:
    """Write train.jsonl, test.jsonl, stats.json and mix_manifest.json under out; returns the manifest."""
    rng = random.Random(cfg["seed"])
    count = build_token_counter(cfg.get("tokenizer"))
    test = read_jsonl(cfg["base_test"])
    test_prompts = {t["prompt"] for t in test}
    test_items = {t["item_id"] for t in test if t["task_id"].split("/")[0] == t["item_id"]}
    excluded_items = {i for p in cfg["exclude_items"] for i in read_item_ids(p)}
    held_out_prompts = {t["prompt"] for p in cfg["exclude_prompts"] for t in read_jsonl(p)}

    kept: dict[str, list[dict]] = {}
    report: dict[str, dict] = {}
    for s in cfg["sources"]:
        rows = read_jsonl(s["path"])
        dropped: Counter[str] = Counter()
        keep = []
        for r in rows:
            user = {m["content"] for m in r["messages"] if m["role"] == "user"}
            if s.get("types") is not None and r["type"] not in s["types"]:
                dropped["type_filtered"] += 1
            elif row_item(r) in test_items:
                dropped["test_item"] += 1
            elif row_item(r) in excluded_items:
                dropped["excluded_item"] += 1
            elif user & test_prompts:
                dropped["test_prompt"] += 1
            elif user & held_out_prompts:
                dropped["held_out_prompt"] += 1
            else:
                keep.append(r)
        kept[s["name"]] = keep
        report[s["name"]] = {"path": str(s["path"]), "sha256": hashlib.sha256(s["path"].read_bytes()).hexdigest(),
                             "rows_in": len(rows), "rows_eligible": len(keep), "dropped": dict(dropped),
                             "types": s.get("types"), "max_repeat": s["max_repeat"], "target_share": s["share"]}

    tokens = {name: [row_tokens(r, count) for r in rows] for name, rows in kept.items()}
    anchor = cfg.get("anchor") or max(cfg["sources"], key=lambda s: s["share"])["name"]
    share = {s["name"]: s["share"] for s in cfg["sources"]}
    total_target = cfg.get("total_tokens") or sum(tokens[anchor]) / share[anchor]
    if total_target <= 0:
        raise SystemExit(f"anchor source {anchor} has no eligible tokens; set total_tokens or another anchor")

    mix, got = [], {}
    for s in cfg["sources"]:
        name, target = s["name"], share[s["name"]] * total_target
        picks = plan_copies(tokens[name], target, s["max_repeat"], rng)
        copies = Counter(picks)
        mix += [{**kept[name][i], "source": name} for i in picks]
        got[name] = sum(tokens[name][i] for i in picks)
        report[name].update({"eligible_tokens": round(sum(tokens[name])), "target_tokens": round(target),
                             "rows": len(picks), "tokens": round(got[name]),
                             "shortfall_tokens": round(max(0.0, target - got[name])),
                             "rows_repeated": sum(1 for c in copies.values() if c > 1),
                             "max_copies": max(copies.values(), default=0)})
    mix_tokens = sum(got.values())
    for name, r in report.items():
        r["achieved_share"] = round(got[name] / mix_tokens, 4) if mix_tokens else 0.0
    rng.shuffle(mix)

    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.jsonl").open("w") as f:
        for r in mix:
            f.write(json.dumps(r) + "\n")
    shutil.copyfile(cfg["base_test"], out / "test.jsonl")

    def tally(key: str) -> dict[str, dict]:
        acc: dict[str, dict] = {}
        for r in mix:
            a = acc.setdefault(str(r.get(key)), {"rows": 0, "tokens": 0.0})
            a["rows"] += 1
            a["tokens"] += row_tokens(r, count)
        return {k: {"rows": v["rows"], "tokens": round(v["tokens"])} for k, v in sorted(acc.items())}

    manifest = {
        "seed": cfg["seed"],
        "token_count": cfg.get("tokenizer") or f"estimate: assistant characters / {CHARS_PER_TOKEN}",
        "anchor": anchor, "total_target_tokens": round(total_target), "rows": len(mix), "tokens": round(mix_tokens),
        "sources": report, "by_type": tally("type"), "by_vendor": tally("vendor"),
        "dropped": dict(sum((Counter(r["dropped"]) for r in report.values()), Counter())),
        "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (cfg["base_test"], *cfg["exclude_items"], *cfg["exclude_prompts"])},
        "outputs": {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("train.jsonl", "test.jsonl")},
    }
    (out / "mix_manifest.json").write_text(json.dumps(manifest, indent=1))
    counts = {"train": dict(Counter(r["type"] for r in mix)), "test": dict(Counter(t["type"] for t in test))}
    stats = {"counts": counts,
             "test_items": sorted(test_items), "excluded_items": sorted(excluded_items)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="overrides the config's out")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = args.out or cfg.get("out")
    if out is None:
        raise SystemExit("no output directory: set out in the config or pass --out")
    manifest = build_mix(cfg, out)
    print(json.dumps({"rows": manifest["rows"], "tokens": manifest["tokens"], "dropped": manifest["dropped"],
                      "sources": {k: {f: v[f] for f in ("rows", "tokens", "target_share", "achieved_share",
                                                        "shortfall_tokens")} for k, v in manifest["sources"].items()}},
                     indent=1))


if __name__ == "__main__":
    main()
