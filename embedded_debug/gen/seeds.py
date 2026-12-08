"""Stage A: the teacher writes complete firmware items; only verified ones are kept.

An item is kept when it compiles warning-free under the sanitizers, its reference driver passes every visible and
hidden test, and its hidden tests kill enough of a mutant sample. Failures go back to the teacher with the build or
test output, for up to REPAIR_ROUNDS repairs.

    python embedded_debug/gen/seeds.py --out <dir> --n 50 --model <teacher model id> [--provider nebius] --workers 8
"""

import argparse
import dataclasses
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.runner import BANNED_IN_MODEL_C, CORE_DIR, ITEM_FILES, build_and_test, load_item, policy_violations  # noqa: E402

from gen.llm import Teacher  # noqa: E402
from gen.mutate import all_mutants, sample_mutants  # noqa: E402

SEEDS_DIR = Path(__file__).resolve().parents[1] / "seeds"
REQUIRED_FILES = ITEM_FILES + ("tests_visible.c", "tests_hidden.c")
REPAIR_ROUNDS = 4
MUTANT_SAMPLE = 12
MIN_KILL_RATE = 0.6
CONCURRENCY_FRACTION = 0.5
# hal_inject_irq_after counts register accesses, so an interrupt can land inside a critical section only between two
# of its register accesses. A section that is testable has to contain one.
RACE_RULE = (
    "The simulated interrupt can fire only right after a register access (sys_read32, sys_write32, "
    "sys_set_bits, sys_clear_bits), so at least one critical section must read a register and then write "
    "state that the interrupt handler also writes: for example a read-modify-write of a register the handler "
    "also modifies, as in the RP2040 example. A lock around RAM-only code, or around writes the handler "
    "never touches, cannot be tested and does not count."
)
FILE_BLOCK = re.compile(r'<file name="([\w.]+)">\n?(.*?)</file>', re.S)

VENDORS = {
    "stm32": "STM32 (ST reference-manual names: USARTx_SR/CR1, TIMx_CNT/ARR/CCRx, SPIx_CR1, I2Cx_ISR/ICR, "
    "RCC_AHB1ENR...; registers addressed as BASE + offset)",
    "nrf52": "nRF52 (Nordic tasks/events/shortcuts model: TASKS_START, EVENTS_ENDRX (write 0 to clear), "
    "INTENSET/INTENCLR, SHORTS, EasyDMA PTR/MAXCNT/AMOUNT)",
    "rp2040": "RP2040 (SDK-style names: UART_UARTFR, PWM_CHx_CSR, SIO_GPIO_OUT, atomic SET/CLR/XOR alias "
    "registers at +0x2000/+0x3000/+0x1000, TIMER_INTR write-1-to-clear)",
    "esp32": "ESP32 (ESP-IDF register names: UART_STATUS_REG, UART_INT_RAW/ST/ENA/CLR, LEDC_*, GPIO_OUT_W1TS/"
    "W1TC, SPI_CMD_REG...)",
}

FAMILIES = {
    "uart": [
        "TX FIFO with threshold interrupt",
        "RX ring buffer fed by interrupt",
        "break/framing error handling",
        "line-oriented reader with timeout",
        "DMA-less blocking API with per-byte timeout",
    ],
    "spi": [
        "full-duplex transfer with chip-select control",
        "SPI flash read/program/erase-status polling",
        "mode/clock configuration",
        "multi-byte register read with dummy byte",
    ],
    "i2c": [
        "register read/write with NACK and timeout handling",
        "repeated-start read",
        "bus recovery",
        "polling sensor driver with retry",
    ],
    "gpio": [
        "debounced button with edge interrupt",
        "shared output register between ISR and main loop",
        "pin-change event queue",
        "LED pattern driver using set/clear alias registers",
    ],
    "timer_pwm": [
        "PWM duty update with preload",
        "microsecond timeout helper on a free-running counter that wraps",
        "input capture frequency measurement",
        "one-shot alarm scheduler",
    ],
    "adc": [
        "multi-channel scan with averaging",
        "threshold watchdog interrupt",
        "calibration and conversion",
        "DMA-less sampling with end-of-conversion polling",
    ],
    "flash": [
        "EEPROM emulation over two flash pages",
        "page erase/program with busy polling and lock/unlock",
        "wear-levelled counter",
    ],
    "crc": ["hardware CRC peripheral with software fallback", "CRC-16/CCITT frame checker"],
    "protocol": [
        "byte-stream frame parser state machine with escape bytes",
        "command dispatcher with length checks",
        "Modbus-RTU style frame assembler with inter-frame timeout",
    ],
    "power_clock": ["clock tree configuration with PLL lock timeout", "sleep entry with wakeup source setup"],
    "can": ["CAN frame TX mailbox management", "CAN RX filter and FIFO release"],
    "dma": ["memory-to-peripheral DMA with half/complete interrupts", "circular DMA RX with head index tracking"],
    "watchdog": ["independent watchdog setup and refresh window", "task-liveness supervisor feeding a watchdog"],
}
EVAL_ONLY_FAMILIES = ("can", "dma", "watchdog")


@dataclasses.dataclass
class Spec:
    id: str
    family: str
    vendor: str
    feature: str
    concurrency: bool
    style: str

    def text(self) -> str:
        conc = (
            "The driver MUST share state between an interrupt handler and main-loop code and protect every "
            "shared read-modify-write (RAM or register) with irq_lock()/irq_unlock(). " + RACE_RULE + " Hidden "
            "tests MUST include sweeps that call hal_inject_irq_after(k, IRQ) for k = 1..8 around each critical "
            "main-loop operation and check that no update is lost, like the RP2040 example."
            if self.concurrency
            else "Use interrupts only if the feature needs them."
        )
        return (
            f"Peripheral family: {self.family}. Feature: {self.feature}. Register naming style: "
            f"{VENDORS[self.vendor]}. Coding style: {self.style}. {conc}"
        )


def _prompt_examples() -> str:
    parts = []
    for name in ("stm32_usart_ring", "rp2040_gpio_shared"):
        item = load_item(SEEDS_DIR / name)
        files = "\n".join(f'<file name="{f}">\n{item[f]}</file>' for f in REQUIRED_FILES)
        parts.append(f"### Example item `{name}`\n{files}")
    return "\n\n".join(parts)


def _harness_api() -> str:
    return "\n".join(
        f'<file name="{f}">\n{(CORE_DIR / f).read_text()}</file>' for f in ("hal.h", "hal_model.h", "test.h")
    )


SYSTEM = """You are a senior embedded firmware engineer building a test bench item for a simulated microcontroller.
Code runs on a PC against a simulated chip: drivers reach hardware only through sys_read32/sys_write32 (and
sys_set_bits/sys_clear_bits), time comes from hal_millis()/hal_delay_us(), interrupts are Zephyr-style.
The behaviour model (periph_model.c) implements the hardware described in periph.h's comment block, which acts
as the datasheet. Tests drive the model through the backdoor in periph_model.h.

Rules:
- Write C11 that compiles with gcc -Wall -Wextra -Werror -fsanitize=address,undefined. No printf, no malloc,
  no other headers than <stdint.h> <stdbool.h> <stddef.h> <string.h> <limits.h> and the item's own headers.
- driver.c includes only "driver.h" and "periph.h". driver.h documents every public function's contract
  precisely (return values, edge cases): a reader must be able to write the driver from driver.h + periph.h.
- periph.h: base addresses, register offsets, bit masks, IRQ numbers, and a datasheet-style comment of every
  register's semantics (reset value, read/write side effects such as clear-on-read, write-1-to-clear, FIFO
  behaviour, status bits that set after N cycles). Base addresses must not overlap; IRQ numbers below 64.
- periph_model.c defines periph_model_init() and models that hardware faithfully, including the side effects.
- The driver is realistic production code of 80-200 lines, with several functions and real edge cases
  (timeouts, wraparound, error flags, buffer limits, ordering of register writes).
- tests_visible.c: 3-4 basic tests. tests_hidden.c: 10-16 thorough tests covering every contract clause,
  edge cases, error paths, timeouts (use hal_set_millis near 0xFFFFFFFF for wraparound), and register-level
  effects, so that a small bug anywhere in the driver fails at least one hidden test.
- Every test starts from a freshly reset chip; a test may call hal_test_reset() itself to loop over cases.
- Output files as blocks <file name="NAME">...</file> and nothing else. When asked to fix something, output only
  the files you change, each complete.
"""

STAGE1_ASK = (
    "Now write a NEW item, different from the examples. In this first step write six files: periph.h, "
    "periph_model.h, periph_model.c, driver.h, driver.c, tests_visible.c (no tests_hidden.c yet)."
)
STAGE2_ASK = (
    "The item compiles and its visible tests pass. Now write tests_hidden.c: 10-16 thorough tests covering "
    "every clause of driver.h, edge cases, error paths, timeouts (hal_set_millis near 0xFFFFFFFF for "
    "wraparound), interrupt behaviour and register-level effects, so that a small bug anywhere in "
    'driver.c fails at least one hidden test. Output only <file name="tests_hidden.c">. If a test '
    "exposes a real driver or model bug, you may also output fixed driver.c / periph_model.c."
)
STAGE1_FILES = ITEM_FILES + ("tests_visible.c",)

STYLES = (
    "Zephyr-like snake_case with explicit error codes",
    "vendor-HAL-like with a handle struct passed to each function",
    "compact bare-metal style with static module state",
    "defensive style with argument checks returning negative errno values",
)


def build_specs(
    n: int, rng: random.Random, families: list[str], tag: str = "", concurrency_fraction: float = CONCURRENCY_FRACTION
) -> list[Spec]:
    specs = []
    for i in range(n):
        fam = families[i % len(families)]
        vendor = rng.choice(list(VENDORS))
        specs.append(
            Spec(
                f"{fam}_{vendor}{tag}_{i:04d}",
                fam,
                vendor,
                rng.choice(FAMILIES[fam]),
                concurrency=rng.random() < concurrency_fraction,
                style=rng.choice(STYLES),
            )
        )
    return specs


def parse_files(text: str) -> dict[str, str]:
    return {name: body.strip() + "\n" for name, body in FILE_BLOCK.findall(text)}


NEEDS_CRITICAL_SECTIONS = (
    "This driver must share state between an interrupt handler and main-loop code and protect each shared "
    "read-modify-write with a critical section written exactly as\n    uint32_t key = irq_lock();\n"
    "    ...shared update...\n    irq_unlock(key);\nin the same function. driver.c has none in that form. Add them."
)


def _critical_sections(item: dict[str, str]) -> list:
    return [m for m in all_mutants(item["driver.c"], item["periph.h"]) if m.bug_class == "missing_critical_section"]


def verify_stage1(item: dict[str, str], concurrency: bool = False) -> tuple[bool, str]:
    missing = [f for f in STAGE1_FILES if f not in item]
    if missing:
        return False, f"Missing files: {missing}. Output them."
    unsafe = {f: v for f in STAGE1_FILES if (v := policy_violations(item[f], BANNED_IN_MODEL_C[:4]))}
    if unsafe:
        return False, f"Forbidden constructs (no I/O, process control, test-channel markers or asm): {unsafe}"
    (vis,) = build_and_test(item, "tests_visible.c")
    if not vis.compiled:
        return False, f"Build failed:\n{vis.log}"
    if not vis.all_pass or vis.total < 3:
        bad = [f"{n}: {st} {m}" for n, (st, m) in vis.results.items() if st != "PASS"] or ["fewer than 3 tests ran"]
        err = f"\nSanitizer / runtime output:\n{vis.stderr[:1800]}" if vis.stderr else ""
        return False, "Visible tests fail on the reference driver:\n" + "\n".join(bad[:10]) + err
    if concurrency and not _critical_sections(item):
        return False, NEEDS_CRITICAL_SECTIONS
    return True, ""


def verify(item: dict[str, str], rng: random.Random, concurrency: bool = False) -> tuple[bool, str, dict]:
    missing = [f for f in REQUIRED_FILES if f not in item]
    if missing:
        return False, f"Missing files: {missing}", {}
    unsafe = {f: policy_violations(item[f], BANNED_IN_MODEL_C[:4]) for f in REQUIRED_FILES}
    unsafe = {f: v for f, v in unsafe.items() if v}
    if unsafe:
        return False, f"Forbidden constructs (no I/O, process control, test-channel markers or asm): {unsafe}", {}
    vis, hid = build_and_test(item, ["tests_visible.c", "tests_hidden.c"])
    if not (vis.compiled and hid.compiled):
        return False, f"Build failed:\n{vis.log or hid.log}", {}
    if not vis.all_pass or not hid.all_pass:
        bad = [f"{n}: {s} {m}" for run in (vis, hid) for n, (s, m) in run.results.items() if s != "PASS"]
        if not bad:
            bad = ["no tests ran (does each file define TEST(...) cases?)"]
        err = (vis.stderr + "\n" + hid.stderr).strip()
        detail = f"\nSanitizer / runtime output:\n{err[:1800]}" if err else ""
        return False, "Reference driver fails its own tests:\n" + "\n".join(bad[:12]) + detail, {}
    if hid.total < 8:
        return False, f"Only {hid.total} hidden tests; write at least 10.", {}
    muts = sample_mutants(item["driver.c"], item["periph.h"], MUTANT_SAMPLE, rng)
    killed, survivors = 0, []
    for m in muts:
        (h,) = build_and_test(item, "tests_hidden.c", overrides={"driver.c": m.source})
        if not h.compiled or not h.all_pass:
            killed += 1
        else:
            survivors.append(m.description)
    # A concurrency spec needs at least one critical section that some hidden test depends on: only those yield
    # T5 tasks. Untested sections elsewhere are harmless (they are correct code), so they do not fail the item.
    sections = _critical_sections(item)
    if concurrency and not sections:
        return (
            False,
            NEEDS_CRITICAL_SECTIONS
            + (
                " Then add hidden tests that use hal_inject_irq_after(k, IRQ) for k = 1..8 to show each one is needed."
            ),
            {},
        )
    unguarded = []
    for m in sections:
        (h,) = build_and_test(item, "tests_hidden.c", overrides={"driver.c": m.source})
        if h.compiled and h.all_pass:
            unguarded.append(m.line)
    rate = killed / max(1, len(muts))
    stats = {
        "visible": vis.total,
        "hidden": hid.total,
        "mutants": len(muts),
        "killed": killed,
        "critical_sections_untested": len(unguarded),
    }
    if concurrency and len(unguarded) == len(sections):
        lines = ", ".join(str(n) for n in unguarded)
        return (
            False,
            (
                f"Removing the irq_lock()/irq_unlock() pair that starts at driver.c line(s) {lines} still "
                "passes every hidden test, so nothing checks that those critical sections matter. For each, "
                "add a hidden test that calls hal_inject_irq_after(k, IRQ) for k = 1..8 just before the "
                "protected main-loop operation, with an ISR that touches the same state, and asserts that no "
                "update is lost (see the RP2040 example). At least one critical section must be covered this way. "
                + RACE_RULE
            ),
            stats,
        )
    if rate < MIN_KILL_RATE:
        return (
            False,
            (
                "Hidden tests are too weak: these injected bugs still pass every hidden test:\n- "
                + "\n- ".join(survivors[:8])
                + "\nAdd hidden tests that catch them (keep the driver correct)."
            ),
            stats,
        )
    return True, "", stats


def generate_one(teacher: Teacher, spec: Spec, out: Path, seed: int) -> dict:
    """Stage 1 builds the hardware model, driver and visible tests; stage 2 adds hidden tests. Each stage gets
    REPAIR_ROUNDS repairs, and a repair resends only the files it changes."""
    rng = random.Random(seed)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Harness headers:\n{_harness_api()}\n\n{_prompt_examples()}\n\n{STAGE1_ASK}\n{spec.text()}",
        },
    ]
    item: dict[str, str] = {}
    log, stats = [], {}
    for stage in (1, 2):
        ok = False
        for round_ in range(REPAIR_ROUNDS + 1):
            reply = teacher.chat(messages, tag=f"seed:{spec.id}:s{stage}r{round_}")
            (raw / f"{spec.id}_s{stage}r{round_}.txt").write_text(reply)
            item.update(parse_files(reply))
            if stage == 1:
                ok, feedback = verify_stage1(item, spec.concurrency)
            else:
                ok, feedback, stats = verify(item, rng, spec.concurrency)
            log.append({"stage": stage, "round": round_, "ok": ok, "feedback": feedback[:500], **stats})
            messages += [{"role": "assistant", "content": reply}]
            if ok:
                break
            messages += [{"role": "user", "content": f"{feedback}\n\nFix it: output only the files you change."}]
        if not ok:
            return {"id": spec.id, "ok": False, "log": log}
        if stage == 1:
            messages += [{"role": "user", "content": STAGE2_ASK}]
    d = out / "items" / spec.id
    d.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_FILES:
        (d / name).write_text(item[name])
    meta = {
        "id": spec.id,
        "family": spec.family,
        "vendor": spec.vendor,
        "feature": spec.feature,
        "concurrency": spec.concurrency,
        "style": spec.style,
        "source": f"teacher:{teacher.model}",
        "calls": len(log),
        **stats,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return {"id": spec.id, "ok": True, "log": log}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", choices=("openrouter", "nebius", "local"), default="openrouter")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible server for --provider local")
    ap.add_argument(
        "--timeout", type=float, default=600.0, help="seconds per teacher call; raise it for slow local servers"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reasoning-effort", default=None, help="for reasoning teachers: low | medium | high")
    ap.add_argument("--families", default=",".join(FAMILIES), help="comma-separated subset of families")
    ap.add_argument(
        "--concurrency-fraction",
        type=float,
        default=CONCURRENCY_FRACTION,
        help="share of specs that must use interrupt-shared state (the T5 source)",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(
        args.model,
        args.out / "usage.jsonl",
        reasoning_effort=args.reasoning_effort,
        provider=args.provider,
        base_url=args.base_url,
        timeout=args.timeout,
    )
    rng = random.Random(args.seed)
    specs = build_specs(
        args.n,
        rng,
        args.families.split(","),
        tag=f"_s{args.seed}" if args.seed > 2 else "",
        concurrency_fraction=args.concurrency_fraction,
    )
    # A spec counts as done unless its last attempt died on an API or infrastructure error: those are retried.
    done = set()
    if (args.out / "seeds_log.jsonl").exists():
        for line in (args.out / "seeds_log.jsonl").open():
            r = json.loads(line)
            if r["ok"] or not any("error" in x for x in r["log"]):
                done.add(r["id"])
    specs = [s for s in specs if s.id not in done]
    ok = 0
    with ThreadPoolExecutor(args.workers) as ex, (args.out / "seeds_log.jsonl").open("a") as logf:
        futs = {ex.submit(generate_one, teacher, s, args.out, args.seed * 100003 + i): s for i, s in enumerate(specs)}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # a failed call must not stop the batch
                r = {"id": futs[f].id, "ok": False, "log": [{"error": str(e)[:300]}]}
            ok += r["ok"]
            logf.write(json.dumps(r) + "\n")
            logf.flush()
            print(f"{r['id']}: {'kept' if r['ok'] else 'dropped'} ({ok} kept)", flush=True)


if __name__ == "__main__":
    main()
