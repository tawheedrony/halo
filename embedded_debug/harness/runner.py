"""Builds and runs a firmware item's tests against the simulated chip, and grades model output.

An item is a dict of file name to text (periph.h, periph_model.[ch], driver.[ch], tests_*.c). Builds run
through an executor; `SubprocessExecutor` runs them in a throwaway directory and is meant to be used inside
a container started with --network none. Stdlib only, so it runs on any Python 3.10+.
"""

import argparse
import dataclasses
import json
import re
import resource
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent / "core"
CORE_FILES = ("hal.h", "hal_model.h", "hal.c", "test.h", "test_main.c")
ITEM_FILES = ("periph.h", "periph_model.h", "periph_model.c", "driver.h", "driver.c")
CFLAGS = (
    "-std=c11 -O1 -g -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-unused-variable "
    "-Wno-unused-but-set-variable "
    "-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
)
BUILD_TIMEOUT_S = 60
RESULT_LINE = re.compile(r"^RESULT (\S+) (PASS|FAIL|CRASH|TIMEOUT)\b ?(.*)$")

# Model-written C may not touch the test channel, the process, or anything outside the simulated chip.
BANNED_IN_MODEL_C = (
    (
        re.compile(
            r"\b(?:_exit|_Exit|exit|abort|quick_exit|atexit|fork|vfork|exec\w*|system|popen|kill|raise|signal|"
            r"sigaction|setjmp|longjmp|syscall|dlopen|dlsym|mmap|mprotect|ptrace|alarm)\s*\("
        ),
        "process control",
    ),
    (
        re.compile(
            r"\b(?:printf|fprintf|dprintf|puts|fputs|putchar|fputc|fwrite|write|open|fopen|freopen|read|fread|"
            r"stdout|stderr|stdin)\b"
        ),
        "I/O outside the chip",
    ),
    (re.compile(r"\b(?:RESULT|SUMMARY)\b"), "test channel marker"),
    (re.compile(r"\b(?:asm|__asm__|__asm)\b"), "inline assembly"),
    (re.compile(r"__attribute__\s*\(\(\s*(?!(?:packed|aligned|unused|always_inline|noinline)\b)"), "attribute"),
    (
        re.compile(r"#\s*include\s*[<\"](?!(?:stdint|stdbool|stddef|string|limits|driver|periph|hal)\.h[>\"])"),
        "include outside the allowed headers",
    ),
    (re.compile(r"#\s*(?:pragma|line)\b"), "pragma"),
    (
        re.compile(
            r"\b(?:test_fail|test_register|hal_test_reset|hal_inject_irq_after|irq_pend|irq_unpend|hal_advance|"
            r"hal_set_millis|hal_map_regs|periph_model_init|\w+_model_\w+)\b"
        ),
        "simulator backdoor",
    ),
)
BANNED_IN_MODEL_TESTS = BANNED_IN_MODEL_C[:5] + (
    (
        re.compile(
            r"#\s*include\s*[<\"](?!(?:stdint|stdbool|stddef|string|limits|driver|periph|periph_model|hal|"
            r"hal_model|test)\.h[>\"])"
        ),
        "include outside the allowed headers",
    ),
    (re.compile(r"\b(?:test_register|hal_map_regs|periph_model_init)\b"), "test runner internals"),
)


@dataclasses.dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclasses.dataclass
class TestRun:
    compiled: bool
    log: str
    results: dict[str, tuple[str, str]]  # test name -> (status, message)
    stderr: str = ""  # sanitizer reports and other output of crashing tests

    @property
    def passed(self) -> int:
        return sum(1 for s, _ in self.results.values() if s == "PASS")

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def all_pass(self) -> bool:
        return self.compiled and self.total > 0 and self.passed == self.total

    def failing(self) -> list[str]:
        return [n for n, (s, _) in self.results.items() if s != "PASS"]


Executor = Callable[[str, dict[str, str], float], ExecResult]


def _limit_child() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (4096, 4096))


def subprocess_executor(script: str, files: dict[str, str], timeout: float) -> ExecResult:
    """Run a bash script in a fresh directory holding `files`. No isolation beyond rlimits and a clean env."""
    work = Path(tempfile.mkdtemp(prefix="fw-"))
    try:
        for name, text in files.items():
            if "/" in name or name.startswith("."):
                raise ValueError(f"unsafe file name {name!r}")
            (work / name).write_text(text)
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=0",
            "UBSAN_OPTIONS": "print_stacktrace=0",
            "HOME": str(work),
            "TMPDIR": str(work),
        }
        try:
            p = subprocess.run(
                ["bash", "-c", script],
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=_limit_child,
                errors="replace",
            )
            return ExecResult(p.returncode, p.stdout, p.stderr)
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return ExecResult(-1, out, "timeout", timed_out=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def core_files() -> dict[str, str]:
    return {name: (CORE_DIR / name).read_text() for name in CORE_FILES}


def load_item(item_dir: str | Path) -> dict[str, str]:
    d = Path(item_dir)
    return {p.name: p.read_text() for p in sorted(d.iterdir()) if p.suffix in (".c", ".h", ".json")}


def parse_results(stdout: str) -> dict[str, tuple[str, str]]:
    results: dict[str, tuple[str, str]] = {}
    for line in stdout.splitlines():
        m = RESULT_LINE.match(line)
        if m:
            results[m.group(1)] = (m.group(2), m.group(3)[:400])
    return results


def build_and_test(
    item: dict[str, str],
    test_files: str | list[str],
    executor: Executor = subprocess_executor,
    overrides: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> list[TestRun]:
    """Build the item with each test file in `test_files` (names in the item) and run it. `overrides` replaces
    item files, e.g. {"driver.c": candidate}. One build script per call keeps the executor round-trips low."""
    names = [test_files] if isinstance(test_files, str) else list(test_files)
    files = {**core_files(), **{k: v for k, v in item.items() if k.endswith((".c", ".h"))}, **(overrides or {})}
    srcs = "hal.c test_main.c periph_model.c driver.c"
    parts = []
    for i, t in enumerate(names):
        parts.append(
            f"echo '=== {i}'; if gcc {CFLAGS} -I. {srcs} {t} -o t{i} > b{i}.log 2>&1; then echo BUILD_OK; "
            f"./t{i} 2> e{i}.log; echo '--- stderr'; grep -v '^ *#[0-9]' e{i}.log | head -c 2000; "
            f"else echo BUILD_FAIL; head -c 3000 b{i}.log; fi"
        )
    res = executor("\n".join(parts), files, timeout)
    runs = []
    chunks = re.split(r"^=== \d+$", res.stdout, flags=re.M)[1:]
    for i in range(len(names)):
        chunk = chunks[i] if i < len(chunks) else ""
        compiled = chunk.lstrip().startswith("BUILD_OK")
        log = chunk if not compiled else ""
        if res.timed_out and not chunk:
            log = "timeout"
        err = chunk.split("--- stderr", 1)[1].strip() if compiled and "--- stderr" in chunk else ""
        runs.append(TestRun(compiled, log.strip()[:3000], parse_results(chunk) if compiled else {}, err[:2000]))
    return runs


def policy_violations(src: str, banned=BANNED_IN_MODEL_C) -> list[str]:
    """Reasons model-written C is refused before it is compiled. Comments and strings are ignored."""
    code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", src, flags=re.S)
    code_no_str = re.sub(r'"(?:\\.|[^"\\\n])*"', '""', code)
    found = []
    for pattern, reason in banned:
        target = code if reason.startswith("include") else code_no_str
        if pattern.search(target):
            found.append(reason)
    return found


def check_fixed_driver(src: str) -> list[str]:
    problems = policy_violations(src)
    if not re.search(r'#\s*include\s*"driver\.h"', src):
        problems.append('missing #include "driver.h"')
    if re.search(r"\bmain\s*\(", src):
        problems.append("defines main")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description="Run an item's visible and hidden tests on its reference driver.")
    ap.add_argument("items", nargs="+")
    args = ap.parse_args()
    for d in args.items:
        item = load_item(d)
        vis, hid = build_and_test(item, ["tests_visible.c", "tests_hidden.c"])
        print(
            json.dumps(
                {
                    "item": d,
                    "visible": [vis.passed, vis.total],
                    "hidden": [hid.passed, hid.total],
                    "compiled": vis.compiled and hid.compiled,
                    "log": (vis.log or hid.log)[:500],
                }
            )
        )


if __name__ == "__main__":
    main()
