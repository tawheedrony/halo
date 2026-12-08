"""Task instances (T1-T5): one prompt renderer and one grader per task type, shared by data export and eval.

A task is a JSON-able dict: {"task_id", "type", "item_id", "family", "vendor", "prompt", "reference", "grading"}.
"grading" holds everything the grader needs (item files, answers, mutants), so a task file is self-contained.
"""

import json
import random
import re
from pathlib import Path

from harness.runner import (
    BANNED_IN_MODEL_TESTS,
    CORE_DIR,
    build_and_test,
    check_fixed_driver,
    policy_violations,
)

from gen import faults, regs
from gen.mutate import Mutant, all_mutants, sample_mutants

FILE_OUT = re.compile(r'<file name="([\w.]+)">\s*\n?(.*?)</file>', re.S)
ANSWER_OUT = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.S)
FENCE = re.compile(r"^\s*```[a-zA-Z]*\n(.*?)\n```\s*$", re.S)
FENCED_BLOCK = re.compile(r"```[a-zA-Z]*\n(.*?)\n```", re.S)
T2_MIN_TESTS = 5
T2_MIN_KILL = 0.6
T2_MUTANTS = 10

FIX_FORMAT = (
    "Answer in exactly this format:\n<diagnosis>\nSymptom -> hypothesis -> evidence (line or register) "
    '-> fix, at most 120 words.\n</diagnosis>\n<file name="driver.c">\n...the complete corrected '
    "driver.c...\n</file>"
)


def _files_block(item: dict[str, str], names: tuple[str, ...], override: dict[str, str] | None = None) -> str:
    src = {**item, **(override or {})}
    return "\n".join(f'<file name="{n}">\n{src[n].rstrip()}\n</file>' for n in names)


def _symptom(fail: tuple[str, str, str], hidden: bool) -> str:
    name, status, msg = fail
    msg = re.sub(r"^\S+\.c:\d+:\s*", "", msg)
    where = "A field test" if hidden else "The visible test"
    detail = {
        "PASS": "",
        "FAIL": f": {msg}",
        "TIMEOUT": ": it hangs (timeout after 5 s)",
        "CRASH": f": it crashes ({msg})",
    }[status]
    return f"- {where} `{name}` fails{detail}"


def build_fix_task(
    item: dict[str, str], meta: dict, mutant: Mutant, vis_fails: list, hid_fails: list, task_id: str
) -> dict:
    """T1 (or T5 for a concurrency bug): find and fix the injected bug."""
    concurrency = mutant.bug_class == "missing_critical_section"
    if vis_fails:
        symptoms = "\n".join(_symptom(f, False) for f in vis_fails[:3])
        context = _files_block(item, ("periph.h", "driver.h", "periph_model.h", "tests_visible.c"))
    else:
        symptoms = "\n".join(_symptom(f, True) for f in hid_fails[:2])
        context = _files_block(item, ("periph.h", "driver.h"))
    intro = "Under interrupt load the firmware misbehaves intermittently." if concurrency else "The driver has a bug."
    prompt = (
        f"You are debugging a {meta['vendor'].upper()} firmware driver ({meta['family']}). It runs against a "
        "simulated chip: hardware is reached only through sys_read32/sys_write32, time through hal_millis/"
        f"hal_delay_us, interrupts are Zephyr-style (irq_lock/irq_unlock).\n\n{context}\n\n"
        f"{_files_block(item, ('driver.c',), {'driver.c': mutant.source})}\n\n{intro}\n{symptoms}\n\n"
        f"Find the bug and fix it without changing the public API. {FIX_FORMAT}"
    )
    return {
        "task_id": task_id,
        "type": "T5" if concurrency else "T1",
        "item_id": meta["id"],
        "family": meta["family"],
        "vendor": meta["vendor"],
        "prompt": prompt,
        "reference": {
            "driver.c": item["driver.c"],
            "bug_class": mutant.bug_class,
            "bug": mutant.description,
            "line": mutant.line,
        },
        "grading": {"item": {k: v for k, v in item.items() if k.endswith((".c", ".h"))}},
    }


def build_test_task(item: dict[str, str], meta: dict, killable: list[Mutant], task_id: str) -> dict:
    """T2: write a test file that passes on the correct driver and catches the item's bugs."""
    prompt = (
        f"Write unit tests for this {meta['vendor'].upper()} {meta['family']} driver. Tests run on a PC "
        "against the simulated chip below; each TEST starts from a freshly reset chip.\n\n"
        f"{_files_block({'test.h': (CORE_DIR / 'test.h').read_text(), 'hal_model.h': (CORE_DIR / 'hal_model.h').read_text()}, ('test.h', 'hal_model.h'))}\n"
        f"{_files_block(item, ('periph.h', 'periph_model.h', 'driver.h', 'driver.c', 'tests_visible.c'))}\n\n"
        f"Write a new test file with at least {T2_MIN_TESTS + 3} TEST cases that check every clause of "
        "driver.h, edge cases, error paths and timeouts, so that any small bug in driver.c fails a test. "
        "Include only test.h, driver.h, periph.h, periph_model.h and standard headers.\n"
        'Answer with the file only: <file name="tests.c">\n...\n</file>'
    )
    return {
        "task_id": task_id,
        "type": "T2",
        "item_id": meta["id"],
        "family": meta["family"],
        "vendor": meta["vendor"],
        "prompt": prompt,
        "reference": {"tests.c": item["tests_hidden.c"]},
        "grading": {
            "item": {k: v for k, v in item.items() if k.endswith((".c", ".h"))},
            "mutants": [m.source for m in killable],
        },
    }


TEST_HEAD = re.compile(r"^TEST\((\w+)\)\s*\{", re.M)
PROTOTYPE = re.compile(r"^[\w\s\*]*?\b(\w+)\s*\([^;{]*\)\s*;", re.M)


def split_tests(src: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a test file into its support code (includes and helpers, wherever they sit, in file order) and its TEST
    blocks, by brace matching."""
    heads = list(TEST_HEAD.finditer(src))
    if not heads:
        return src, []
    blocks, support, pos = [], [], 0
    for h in heads:
        depth, i = 0, h.end() - 1
        while i < len(src):
            depth += {"{": 1, "}": -1}.get(src[i], 0)
            if depth == 0:
                break
            i += 1
        blocks.append((h.group(1), src[h.start() : i + 1]))
        support.append(src[pos : h.start()])
        pos = i + 1
    support.append(src[pos:])
    glue = "\n".join(part.strip("\n") for part in support if part.strip())
    return glue + "\n", blocks


def build_function_test_rows(item: dict[str, str], meta: dict, min_tests: int = 2) -> list[tuple[dict, str]]:
    """Training-only T2 variants: for each driver.h function, ask for its tests alone; the target is the prelude of
    the item's hidden tests (its support code plus every TEST that calls it). A target that does not build and pass on the
    correct driver (an unused static helper, for example) is dropped."""
    prelude, blocks = split_tests(item["tests_hidden.c"])
    rows = []
    for fn in dict.fromkeys(PROTOTYPE.findall(item["driver.h"])):
        mine = [b for _, b in blocks if re.search(rf"\b{fn}\s*\(", b)]
        if len(mine) < min_tests or len(mine) == len(blocks):
            continue
        target = prelude.rstrip() + "\n\n" + "\n\n".join(mine) + "\n"
        (run,) = build_and_test({**item, "tests_model.c": target}, "tests_model.c")
        if not (run.compiled and run.all_pass and run.total == len(mine)):
            continue
        prompt = (
            f"Write unit tests for {fn}() in this {meta['vendor'].upper()} {meta['family']} driver. Tests run "
            "on a PC against the simulated chip below; each TEST starts from a freshly reset chip.\n\n"
            f"{_files_block({'test.h': (CORE_DIR / 'test.h').read_text(), 'hal_model.h': (CORE_DIR / 'hal_model.h').read_text()}, ('test.h', 'hal_model.h'))}\n"
            f"{_files_block(item, ('periph.h', 'periph_model.h', 'driver.h', 'driver.c', 'tests_visible.c'))}\n\n"
            f"Write a new test file with {len(mine)} TEST cases for {fn}(): its normal behaviour, edge cases and "
            "error paths, calling only functions declared in the headers above. Include only test.h, driver.h, "
            "periph.h, periph_model.h and standard headers.\n"
            'Answer with the file only: <file name="tests.c">\n...\n</file>'
        )
        task = {
            "task_id": f"{meta['id']}/tests_{fn}",
            "type": "T2",
            "item_id": meta["id"],
            "family": meta["family"],
            "vendor": meta["vendor"],
            "prompt": prompt,
        }
        rows.append((task, f'<file name="tests.c">\n{target}</file>'))
    return rows


def build_reg_task(gen_name: str, rng: random.Random, task_id: str) -> dict:
    it = regs.GENERATORS[gen_name](rng)
    return {
        "task_id": task_id,
        "type": "T4",
        "item_id": gen_name,
        "family": it.family,
        "vendor": it.vendor,
        "prompt": it.prompt() + "\nShow brief working in <reasoning>...</reasoning>, then the registers as "
        'JSON with hex strings in <answer>{"REG": "0x........", ...}</answer>.',
        "reference": {"text": it.target()},
        "grading": {"answer": it.answer},
    }


def build_fault_task(rng: random.Random, task_id: str) -> dict:
    it = faults.generate(rng)
    return {
        "task_id": task_id,
        "type": "T3",
        "item_id": it.answer["cause"],
        "family": "fault",
        "vendor": it.part,
        "prompt": it.prompt() + "\nShow brief working in <reasoning>...</reasoning>, then "
        "the JSON in <answer>...</answer>.",
        "reference": {"text": it.target()},
        "grading": {"answer": it.answer},
    }


def classify_mutants(item: dict[str, str], mutants: list[Mutant]) -> list[tuple[Mutant, list, list]]:
    """Run each mutant; keep those failing a hidden test, with (name, status, msg) failure lists."""
    out = []
    for m in mutants:
        vis, hid = build_and_test(item, ["tests_visible.c", "tests_hidden.c"], overrides={"driver.c": m.source})
        if not hid.compiled or hid.all_pass:
            continue  # does not compile (not a realistic bug) or equivalent
        vf = [(n, s, msg) for n, (s, msg) in vis.results.items() if s != "PASS"]
        hf = [(n, s, msg) for n, (s, msg) in hid.results.items() if s != "PASS"]
        out.append((m, vf, hf))
    return out


def tasks_for_item(item_dir: Path, rng: random.Random, n_fix: int) -> list[dict]:
    item = {p.name: p.read_text() for p in item_dir.iterdir() if p.suffix in (".c", ".h")}
    meta = json.loads((item_dir / "meta.json").read_text())
    pool = sample_mutants(item["driver.c"], item["periph.h"], max(3 * n_fix, T2_MUTANTS + n_fix), rng)
    # Missing-critical-section bugs are the only T5 source and few are detectable, so try every one of them.
    seen = {m.source for m in pool}
    pool += [
        m
        for m in all_mutants(item["driver.c"], item["periph.h"])
        if m.bug_class == "missing_critical_section" and m.source not in seen
    ]
    live = classify_mutants(item, pool)
    tasks = []
    crit = [x for x in live if x[0].bug_class == "missing_critical_section"]
    rest = [x for x in live if x[0].bug_class != "missing_critical_section"]
    chosen = crit[:2] + rest[: max(0, n_fix - len(crit[:2]))]
    for i, (m, vf, hf) in enumerate(chosen):
        tasks.append(build_fix_task(item, meta, m, vf, hf, f"{meta['id']}/fix{i}"))
    killable = [m for m, _, _ in live][:T2_MUTANTS]
    if len(killable) >= 5:
        tasks.append(build_test_task(item, meta, killable, f"{meta['id']}/tests"))
    return tasks


# ----------------------------------------------------------------------------------------------- grading


def extract_file(completion: str, name: str) -> str | None:
    found = dict(FILE_OUT.findall(completion))
    body = found.get(name)
    if body is None and len(found) == 1:
        body = next(iter(found.values()))
    if body is None and not found:
        # Untagged answers are graded too, so the score measures the code rather than the tag: the longest fence.
        blocks = FENCED_BLOCK.findall(completion)
        body = max(blocks, key=len) if blocks else None
    if body is None:
        return None
    m = FENCE.match(body)
    return (m.group(1) if m else body).strip() + "\n"


def extract_answer(completion: str) -> dict | None:
    m = ANSWER_OUT.findall(completion)
    if not m:
        return None
    try:
        return json.loads(m[-1])
    except json.JSONDecodeError:
        return None


def grade(task: dict, completion: str) -> dict:
    """Score one completion. Returns {"pass": bool, "score": float, "reason": str}; a T2 suite that runs clean on the
    correct driver also gets "kill_vector" (1 per mutant it catches, in task order) and "n_tests"."""
    t = task["type"]
    g = task["grading"]
    if t in ("T3", "T4"):
        pred = extract_answer(completion)
        if pred is None:
            return {"pass": False, "score": 0.0, "reason": "no parsable <answer>"}
        ok = (faults.grade if t == "T3" else regs.grade)(g["answer"], pred)
        return {"pass": ok, "score": float(ok), "reason": "" if ok else "wrong answer"}
    if t in ("T1", "T5"):
        src = extract_file(completion, "driver.c")
        if src is None:
            return {"pass": False, "score": 0.0, "reason": 'no <file name="driver.c">'}
        bad = check_fixed_driver(src)
        if bad:
            return {"pass": False, "score": 0.0, "reason": "policy: " + ", ".join(bad)}
        (hid,) = build_and_test(g["item"], "tests_hidden.c", overrides={"driver.c": src})
        if not hid.compiled:
            return {"pass": False, "score": 0.0, "reason": "build failed"}
        score = hid.passed / max(1, hid.total)
        return {
            "pass": hid.all_pass,
            "score": score,
            "reason": "" if hid.all_pass else f"{hid.total - hid.passed} hidden tests fail",
        }
    if t == "T2":
        src = extract_file(completion, "tests.c")
        if src is None:
            return {"pass": False, "score": 0.0, "reason": 'no <file name="tests.c">'}
        bad = policy_violations(src, BANNED_IN_MODEL_TESTS)
        if bad:
            return {"pass": False, "score": 0.0, "reason": "policy: " + ", ".join(bad)}
        item = {**g["item"], "tests_model.c": src}
        (ref,) = build_and_test(item, "tests_model.c")
        if not ref.compiled:
            return {"pass": False, "score": 0.0, "reason": "build failed"}
        if not ref.all_pass or ref.total < T2_MIN_TESTS:
            return {
                "pass": False,
                "score": 0.0,
                "reason": f"{ref.passed}/{ref.total} pass on the correct driver (need all, >= {T2_MIN_TESTS})",
            }
        kills = []
        for mut in g["mutants"]:
            (r,) = build_and_test(item, "tests_model.c", overrides={"driver.c": mut})
            kills.append(int((not r.compiled) or (not r.all_pass)))
        score = sum(kills) / max(1, len(kills))
        return {
            "pass": score >= T2_MIN_KILL,
            "score": score,
            "reason": f"mutation score {score:.2f}",
            "kill_vector": kills,
            "n_tests": ref.total,
        }
    raise ValueError(f"unknown task type {t}")
