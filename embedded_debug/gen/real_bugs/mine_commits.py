"""Mine small C bug-fix commits from public firmware repositories into before/after function candidates.

    python embedded_debug/gen/real_bugs/mine_commits.py --sources embedded_debug/gen/real_bugs/sources.json \
        --cache <clone dir> --out <candidates.jsonl> [--only nrfx] [--limit 200] [--since 2020-01-01]

Per-commit drop reasons are counted into <out>.stats.json next to the candidates.
"""

import argparse
import bisect
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

GIT_GREP = ("race|interrupt|irq|dma|time-?out|overflow|underflow|dead-?lock|atomic|register|initiali[sz]"
            "|memory corruption|critical[ -]section|fix")
KEYWORDS = {
    "race": r"\brac(?:e|es|y|ing)\b",
    "interrupt": r"\binterrupts?\b",
    "irq": r"\birq",
    "dma": r"\bdma",
    "timeout": r"\btime-?outs?\b|\btimed out\b",
    "overflow": r"\boverflow",
    "underflow": r"\bunderflow",
    "deadlock": r"\bdead-?lock",
    "atomic": r"\batomic",
    "register": r"\bregisters?\b",
    "initialization": r"\b(?:un)?initiali[sz](?:ation|ed|e)\b",
    "memory corruption": r"\bmemory corruption\b",
    "critical section": r"\bcritical[ -]sections?\b",
    "fix": r"\bfix(?:es|ed|ing)?\b|\bbug-?fix",
}
# First matching category wins, so the more specific mechanisms come first.
CATEGORIES = (
    ("concurrency", ("race", "deadlock", "atomic", "critical section")),
    ("memory_corruption", ("memory corruption",)),
    ("overflow", ("overflow", "underflow")),
    ("dma", ("dma",)),
    ("interrupt", ("interrupt", "irq")),
    ("timeout", ("timeout",)),
    ("initialization", ("initialization",)),
    ("register_access", ("register",)),
    ("other", ("fix",)),
)
# "register" or "irq" alone also match feature commits; a kept commit must also read as a fix.
FIX_HINT = re.compile(r"\b(?:fix(?:es|ed|ing)?|bugs?|rac(?:e|y)|dead-?lock|hangs?|stuck|lock-?up|crash\w*|corrupt\w*"
                      r"|overflow\w*|underflow\w*|leak\w*|wrong|incorrect\w*|missing|prevent\w*|avoid\w*|correct\w*"
                      r"|broken|uninitiali[sz]ed|null)\b", re.I)
# Subjects of commits that change no runtime behavior worth debugging (warnings, typos, build breaks, logs).
NON_FUNCTIONAL = re.compile(r"\b(?:warnings?|typos?|spelling|cosmetic|whitespace|indent\w*|formatting|style|lint"
                            r"|compil(?:e|er|ation)|build (?:error|failure|break)|(?:log|logging|error|panic|debug) messages?"
                            r"|unused|clarity|readability|refactor\w*|renam\w+|clean-?ups?|clean up)\b", re.I)
REVERT = re.compile(r"^\s*(?:\S+:\s*)*revert\b", re.I)
DEP_BUMP = re.compile(r"^\s*(?:\S+:\s*)*(?:bump|upgrade|update)\b.*\b(?:to\s+v?\d|version|submodule|revision)", re.I)
C_SUFFIXES = (".c", ".h")
LICENSE_FILE = re.compile(r"^(?:licen[cs]e|copying)(?:[.-][\w.-]*)?$", re.I)
LICENSE_SIGNATURES = (
    ("Apache-2.0", r"apache license,?\s+version 2\.0"),
    ("GPL-2.0", r"gnu general public license\s+version 2"),
    ("GPL-3.0", r"gnu general public license\s+version 3"),
    ("LGPL-2.1", r"gnu lesser general public license\s+version 2\.1"),
    ("MIT", r"permission is hereby granted, free of charge"),
    ("BSD", r"redistribution and use in source and binary forms|bsd[- ][23][- ]clause"),
    ("MPL-2.0", r"mozilla public license"),
)
SPDX_LINE = re.compile(r"SPDX-License-Identifier:\s*([^\n*]+?)\s*(?:\*/)?\s*$", re.M)
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)
IDENT = re.compile(r"[A-Za-z_]\w*")
NOT_A_NAME = {"__attribute__", "__attribute", "__declspec", "__asm__", "__asm", "asm", "alignas", "_Alignas",
              "__aligned", "if", "while", "for", "switch", "return", "sizeof"}
TYPE_WORDS = {"typedef", "struct", "union", "enum", "const", "volatile", "static", "extern", "unsigned", "signed",
              "int", "char", "short", "long", "void", "float", "double"}


class UnparsedC(ValueError):
    """The file's braces do not balance after comments, literals and inactive preprocessor branches are removed."""


@dataclass(frozen=True)
class CFunction:
    name: str
    start: int  # 1-based first line of the signature
    end: int  # 1-based line of the closing brace
    text: str


@dataclass(frozen=True)
class CDefinition:
    names: frozenset[str]
    start: int
    text: str


@dataclass(frozen=True)
class MineLimits:
    max_lines: int
    max_files: int
    max_function_lines: int
    max_context_lines: int


class Dropped(Exception):
    """A commit failed a filter; args[0] is the reason counted in the stats."""


# ----------------------------------------------------------------------------------------------- C source parsing

def strip_comments_and_literals(text: str) -> str:
    """Same length and line layout as text, with comments and string/char literal contents replaced by spaces."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("/*", i):
            start, j = i, text.find("*/", i + 2)
            nxt = j = n if j < 0 else j + 2
        elif text.startswith("//", i):
            start, j = i, text.find("\n", i)
            nxt = j = n if j < 0 else j
        elif c in "\"'":
            # The quotes stay, so `extern "C"` stays recognizable; a literal never runs past its line.
            start = j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j, n)
            nxt = j + 1 if j < n and text[j] == c else j
        else:
            i += 1
            continue
        for k in range(start, j):
            if out[k] != "\n":
                out[k] = " "
        i = nxt
    return "".join(out)


def mask_preprocessor(text: str) -> str:
    """Blank directive lines and every #elif/#else branch, so `#if A {` / `#else {` pairs leave braces balanced."""
    lines = text.split("\n")
    stack: list[bool] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        if stripped.startswith("#"):
            directive = re.match(r"#\s*(\w*)", stripped).group(1)
            if directive in ("if", "ifdef", "ifndef"):
                stack.append(True)
            elif directive in ("elif", "else", "elifdef", "elifndef") and stack:
                stack[-1] = False
            elif directive == "endif" and stack:
                stack.pop()
            while lines[i].rstrip().endswith("\\") and i + 1 < len(lines):
                lines[i] = " " * len(lines[i])
                i += 1
            lines[i] = " " * len(lines[i])
        elif not all(stack):
            lines[i] = " " * len(lines[i])
        i += 1
    return "\n".join(lines)


def _function_name(header: str) -> str | None:
    if not header.endswith(")") or re.search(r"=", re.sub(r"\([^()]*\)", "", header)):
        return None
    name, depth = None, 0
    for m in re.finditer(r"[()]", header):
        if m.group() == "(":
            if depth == 0:
                prev = re.search(r"([A-Za-z_]\w*)\s*$", header[:m.start()])
                if prev and prev.group(1) not in NOT_A_NAME:
                    name = prev.group(1)
            depth += 1
        else:
            depth -= 1
    return name


def _definition_names(stmt: str) -> frozenset[str]:
    """Names a top-level statement defines: tag, typedef names, enumerators, declared variables; none for prototypes."""
    m = re.match(r"\s*(typedef\s+)?(?:(?:static|const|volatile|extern)\s+)*(struct|union|enum)?\s*(\w+)?", stmt)
    names = set()
    decl = stmt.split("=", 1)[0]
    if "{" in decl:
        if m.group(2) and m.group(3):
            names.add(m.group(3))
        open_at, depth = stmt.index("{"), 0
        for k in range(open_at, len(stmt)):
            depth += {"{": 1, "}": -1}.get(stmt[k], 0)
            if depth == 0:
                break
        if m.group(2) == "enum":
            names.update(e.group(1) for e in re.finditer(r"(?:^|,)\s*([A-Za-z_]\w*)", stmt[open_at + 1:k]))
        declarators = stmt[k + 1:]
    elif m.group(1) and (fptr := re.search(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)", stmt)):
        return frozenset({fptr.group(1)})
    elif "(" in decl:
        return frozenset()
    else:
        declarators = decl
    for part in re.sub(r"\[[^\]]*\]", "", declarators).split(","):
        if idents := [t for t in IDENT.findall(part) if t not in TYPE_WORDS and t not in NOT_A_NAME]:
            names.add(idents[-1])
    return frozenset(names)


def parse_c(text: str) -> tuple[list[CFunction], list[CDefinition]]:
    """Top-level functions and definitions (types, typedefs, enumerators, variables) of a C file; raises UnparsedC."""
    masked = mask_preprocessor(strip_comments_and_literals(text))
    line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
    raw_lines = text.split("\n")
    line_of = lambda pos: bisect.bisect_right(line_starts, pos)  # noqa: E731

    def span(first: int, last: int) -> str:
        return "\n".join(raw_lines[first - 1:last]) + "\n"

    funcs, defs = [], []
    stack: list[tuple[bool, int, str]] = []  # (transparent, header start, header) per open brace
    last_stop = 0
    for i, c in enumerate(masked):
        if c not in "{};":
            continue
        depth = sum(1 for t, _, _ in stack if not t)
        if c == "{":
            if depth == 0:
                header = " ".join(masked[last_stop:i].split())
                start = last_stop + len(masked[last_stop:i]) - len(masked[last_stop:i].lstrip())
                transparent = re.fullmatch(r'extern\s*"\s*"', header) is not None
                stack.append((transparent, start, header))
                if transparent:
                    last_stop = i + 1
            else:
                stack.append((False, -1, ""))
        elif c == "}":
            if not stack:
                raise UnparsedC(f"unmatched '}}' at line {line_of(i)}")
            transparent, start, header = stack.pop()
            if transparent:
                last_stop = i + 1
            elif depth == 1 and (name := _function_name(header)):
                funcs.append(CFunction(name, line_of(start), line_of(i), span(line_of(start), line_of(i))))
                last_stop = i + 1
        elif depth == 0:
            stmt = masked[last_stop:i + 1]
            if names := _definition_names(stmt):
                first = line_of(last_stop + len(stmt) - len(stmt.lstrip()))
                defs.append(CDefinition(names, first, span(first, line_of(i))))
            last_stop = i + 1
    if stack:
        raise UnparsedC(f"{len(stack)} unclosed '{{'")
    return funcs, defs


def macro_definitions(text: str) -> list[CDefinition]:
    """Every #define in the file (continuation lines joined), named by its macro."""
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        m = re.match(r"\s*#\s*define\s+([A-Za-z_]\w*)", lines[i])
        first = i
        while lines[i].rstrip().endswith("\\") and i + 1 < len(lines):
            i += 1
        if m:
            out.append(CDefinition(frozenset({m.group(1)}), first + 1, "\n".join(lines[first:i + 1]) + "\n"))
        i += 1
    return out


def function_context(text: str, funcs: list[CFunction], defs: list[CDefinition], max_lines: int) -> tuple[str, bool]:
    """Includes plus the same file's macros, types and file-scope variables the functions reference, two levels deep.

    Returns (context, truncated): definitions are kept in file order until max_lines is reached.
    """
    includes = [ln for ln in text.split("\n") if re.match(r"\s*#\s*include\b", ln)]
    pool = defs + macro_definitions(text)
    wanted = set(IDENT.findall(strip_comments_and_literals("".join(f.text for f in funcs))))
    chosen: list[CDefinition] = []
    for _ in range(2):
        new = [d for d in pool if d not in chosen and d.names & wanted]
        chosen += new
        wanted |= set(IDENT.findall(strip_comments_and_literals("".join(d.text for d in new))))
    chosen.sort(key=lambda d: d.start)
    budget, kept, truncated = max_lines - len(includes), [], False
    for d in chosen:
        n = d.text.count("\n")
        if n > budget:
            truncated = True
            continue
        kept.append(d.text.rstrip())
        budget -= n
    parts = ["\n".join(includes)] if includes else []
    return "\n\n".join(parts + kept) + ("\n" if parts or kept else ""), truncated


# ----------------------------------------------------------------------------------------------- git


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    res = subprocess.run(["git", "-C", str(repo), "-c", "core.quotePath=false", *args], capture_output=True,
                         text=True, errors="replace", env=env)
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} in {repo} failed: {res.stderr.strip()[:500]}")
    return res.stdout


def ensure_clone(source: dict, cache: Path) -> Path:
    """Blobless bare clone of the source's branch under cache, reused when it already holds that branch."""
    dest = cache / source["name"]
    if dest.exists():
        _git(dest, "rev-parse", "--verify", f"refs/heads/{source['branch']}")
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["git", "clone", "--bare", "--filter=blob:none", "--single-branch", "--branch",
                          source["branch"], source["url"], str(dest)], capture_output=True, text=True,
                         env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if res.returncode != 0:
        raise RuntimeError(f"clone of {source['url']} failed: {res.stderr.strip()[:500]}")
    return dest


def guess_spdx(text: str) -> str:
    """Best-effort SPDX id: an explicit identifier, else the license whose signature appears first in the text."""
    if m := SPDX_LINE.search(text):
        return m.group(1).strip()
    flat = " ".join(text.lower().split())
    hits = [(m.start(), spdx) for spdx, sig in LICENSE_SIGNATURES if (m := re.search(sig, flat))]
    if not hits:
        return "unknown"
    best = min(hits)[1]
    if best == "BSD":
        return "BSD-3-Clause" if re.search(r"neither the name|bsd[- ]3[- ]clause", flat) else "BSD-2-Clause"
    return best


def detect_license(repo: Path, rev: str) -> dict:
    """License files at the repository root of rev with their sha256 and a guessed SPDX id (flagged as a guess)."""
    files = []
    for name in _git(repo, "ls-tree", "--name-only", rev).split("\n"):
        if LICENSE_FILE.match(name):
            body = _git(repo, "show", f"{rev}:{name}")
            files.append({"path": name, "sha256": hashlib.sha256(body.encode()).hexdigest(),
                          "spdx_guess": guess_spdx(body)})
    guesses = sorted({f["spdx_guess"] for f in files})
    return {"revision": rev, "files": files, "spdx_guess": " AND ".join(guesses) or "NOASSERTION",
            "spdx_is_guess": True}


def _glob_regex(pattern: str) -> re.Pattern:
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def path_matches(path: str, patterns: list[str]) -> bool:
    """Glob match where `*` stays inside one path component and `**` spans directories."""
    return any(_glob_regex(p).match(path) for p in patterns)


def matched_keywords(message: str) -> list[str]:
    return [k for k, rx in KEYWORDS.items() if re.search(rx, message, re.I)]


def bug_category(keywords: list[str]) -> str:
    return next((cat for cat, keys in CATEGORIES if set(keys) & set(keywords)), "other")


def _hunks(diff: str) -> list[tuple[int, int, int, int]]:
    return [(int(a), int(b or 1), int(c), int(d or 1)) for a, b, c, d in HUNK.findall(diff)]


def _enclosing(funcs: list[CFunction], first: int, last: int) -> CFunction | None:
    return next((f for f in funcs if f.start <= first and last <= f.end), None)


def _code_only(text: str) -> str:
    return " ".join(strip_comments_and_literals(text).split())


def _file_record(repo: Path, parent: str, commit: str, path: str, limits: MineLimits) -> dict:
    before = _git(repo, "show", f"{parent}:{path}")
    after = _git(repo, "show", f"{commit}:{path}")
    try:
        b_funcs, b_defs = parse_c(before)
        a_funcs, _ = parse_c(after)
    except UnparsedC as e:
        raise Dropped("unparsed_c") from e
    touched_b, touched_a = [], []
    for os_, oc, ns, nc in _hunks(_git(repo, "diff", "-U0", "--no-color", parent, commit, "--", path)):
        fb = _enclosing(b_funcs, os_, os_ + oc - 1) if oc else None
        fa = _enclosing(a_funcs, ns, ns + nc - 1) if nc else None
        if (oc and fb is None) or (nc and fa is None):
            raise Dropped("hunk_outside_function")
        # A pure insertion (deletion) sits between two lines; it belongs to a function only if both are inside it.
        if oc == 0:
            fb = _enclosing(b_funcs, os_, os_ + 1)
        if nc == 0:
            fa = _enclosing(a_funcs, ns, ns + 1)
        for f, acc in ((fb, touched_b), (fa, touched_a)):
            if f is not None and f not in acc:
                acc.append(f)
    if any(f.end - f.start + 1 > limits.max_function_lines for f in touched_b + touched_a):
        raise Dropped("function_too_long")
    functions, after_left = [], list(touched_a)
    for fb in touched_b:
        fa = next((f for f in after_left if f.name == fb.name), None)
        if fa is not None:
            after_left.remove(fa)
        functions.append({"name": fb.name, "before": fb.text, "after": fa.text if fa else None,
                          "before_start_line": fb.start, "after_start_line": fa.start if fa else None})
    functions += [{"name": fa.name, "before": None, "after": fa.text, "before_start_line": None,
                   "after_start_line": fa.start} for fa in after_left]
    if all(f["before"] and f["after"] and _code_only(f["before"]) == _code_only(f["after"]) for f in functions):
        raise Dropped("comment_only")
    context, truncated = function_context(before, touched_b, b_defs, limits.max_context_lines)
    spdx = SPDX_LINE.search(before)
    return {"path": path, "file_spdx": spdx.group(1).strip() if spdx else None, "context": context,
            "context_truncated": truncated, "functions": functions}


def _check_paths(files: list[str], include: list[str], exclude: list[str], max_files: int) -> list[str]:
    considered = [f for f in files if not path_matches(f, exclude)]
    if any(not f.endswith(C_SUFFIXES) for f in considered):
        raise Dropped("non_c_change")
    code = [f for f in considered if not include or path_matches(f, include)]
    if not code:
        raise Dropped("no_c_change_in_scope")
    if len(code) < len(considered):
        raise Dropped("c_change_out_of_scope")
    if len(code) > max_files:
        raise Dropped("too_many_files")
    return code


def mine_commit(repo: Path, entry: dict, include: list[str], exclude: list[str], limits: MineLimits) -> dict:
    """One commit's candidate fields (without source-level fields); raises Dropped with the filter that failed."""
    message = entry["message"]
    subject = message.split("\n", 1)[0].strip()
    keywords = matched_keywords(message)
    if not keywords:
        raise Dropped("no_keyword_match")
    if REVERT.match(subject):
        raise Dropped("revert")
    if DEP_BUMP.match(subject):
        raise Dropped("dependency_bump")
    if NON_FUNCTIONAL.search(subject):
        raise Dropped("non_functional")
    if not FIX_HINT.search(message):
        raise Dropped("no_fix_indicator")
    if not entry["parent"]:
        raise Dropped("root_commit")
    parent, commit = entry["parent"], entry["commit"]
    code = _check_paths(entry["files"], include, exclude, limits.max_files)
    status = _git(repo, "diff", "--name-status", parent, commit, "--", *code).splitlines()
    if any(not ln.startswith("M\t") for ln in status):
        raise Dropped("file_added_deleted_or_renamed")
    numstat = _git(repo, "diff", "--numstat", parent, commit, "--", *code)
    lines = sum(int(a) + int(d) for a, d, _ in (ln.split("\t", 2) for ln in numstat.splitlines())
                if a != "-")
    if lines > limits.max_lines:
        raise Dropped("too_many_lines")
    if "\n@@" not in "\n" + _git(repo, "diff", "-w", "--ignore-blank-lines", parent, commit, "--", *code):
        raise Dropped("formatting_only")
    files = [_file_record(repo, parent, commit, p, limits) for p in code]
    return {"commit": commit, "parent": parent, "author_date": entry["author_date"], "subject": subject,
            "body": message.split("\n", 1)[1].strip() if "\n" in message else "", "files": files,
            "lines_changed": lines, "matched_keywords": keywords, "bug_category_guess": bug_category(keywords)}


def list_commits(repo: Path, ref: str, limit: int | None, since: str | None) -> list[dict]:
    """Non-merge commits on ref whose message matches GIT_GREP, newest first, with first parent and changed paths."""
    args = ["log", "--no-merges", "-i", "-E", f"--grep={GIT_GREP}",
            "--format=%x1e%H%x1f%P%x1f%aI%x1f%B%x1d", "--name-only"]
    if limit:
        args.append(f"-n{limit}")
    if since:
        args.append(f"--since={since}")
    out = []
    for chunk in _git(repo, *args, ref).split("\x1e")[1:]:
        head, names = chunk.split("\x1d", 1)
        sha, parents, date, message = head.split("\x1f", 3)
        out.append({"commit": sha, "parent": parents.split()[0] if parents else "", "author_date": date,
                    "message": message.strip(), "files": [n for n in names.split("\n") if n.strip()]})
    return out


def mine_source(source: dict, repo: Path, default_exclude: list[str], limits: MineLimits, limit: int | None,
                since: str | None) -> tuple[list[dict], dict]:
    """Candidates of one source and its stats: commits scanned, kept and dropped by reason."""
    ref = f"refs/heads/{source['branch']}"
    rev = _git(repo, "rev-parse", ref).strip()
    license_info = detect_license(repo, rev)
    include = source["path_filters"].get("include", [])
    exclude = default_exclude + source["path_filters"].get("exclude", [])
    entries = list_commits(repo, ref, limit, since)
    kept, dropped = [], Counter()
    for k, entry in enumerate(entries):
        if k and k % 50 == 0:
            print(f"  {source['name']}: {k}/{len(entries)} scanned, {len(kept)} kept", flush=True)
        try:
            cand = mine_commit(repo, entry, include, exclude, limits)
        except Dropped as e:
            dropped[e.args[0]] += 1
            continue
        kept.append({"repo": source["name"], "vendor": source["vendor"], "url": source["url"],
                     "branch": source["branch"], "mined_revision": rev, "license": license_info, **cand})
    stats = {"scanned": len(entries), "kept": len(kept), "dropped_by_reason": dict(dropped.most_common()),
             "mined_revision": rev, "license": license_info}
    return kept, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sources", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True, help="directory holding the blobless clones")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="+", default=None, help="source names to mine (also enables disabled ones)")
    ap.add_argument("--limit", type=int, default=None, help="keyword-matching commits scanned per source")
    ap.add_argument("--since", default=None, help="YYYY-MM-DD")
    ap.add_argument("--max-lines", type=int, default=40, help="changed lines (added + deleted) per commit")
    ap.add_argument("--max-files", type=int, default=2)
    ap.add_argument("--max-function-lines", type=int, default=200)
    ap.add_argument("--max-context-lines", type=int, default=60)
    args = ap.parse_args()
    cfg = json.loads(args.sources.read_text())
    names = [s["name"] for s in cfg["sources"]]
    unknown = sorted(set(args.only or []) - set(names))
    if unknown:
        raise SystemExit(f"--only names {unknown} are not in {args.sources}; known: {names}")
    sources = [s for s in cfg["sources"] if (s["name"] in args.only if args.only else s.get("enabled", True))]
    limits = MineLimits(args.max_lines, args.max_files, args.max_function_lines, args.max_context_lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    all_stats = {}
    with args.out.open("w") as f:
        for source in sources:
            print(f"{source['name']}: cloning/reusing {source['url']}", flush=True)
            repo = ensure_clone(source, args.cache)
            cands, stats = mine_source(source, repo, cfg["default_exclude"], limits, args.limit, args.since)
            for c in cands:
                f.write(json.dumps(c) + "\n")
            all_stats[source["name"]] = stats
            print(f"{source['name']}: {stats['scanned']} scanned, {stats['kept']} kept, "
                  f"dropped {stats['dropped_by_reason']}", flush=True)
    stats_path = args.out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "sources": all_stats},
                                     indent=1))
    print(f"wrote {args.out} and {stats_path}")


if __name__ == "__main__":
    main()
