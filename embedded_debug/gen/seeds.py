"""Stage A: the teacher writes complete firmware items; only verified ones are kept.

An item is kept when it compiles warning-free under the sanitizers, its reference driver passes every visible and
hidden test, and its hidden tests kill enough of a mutant sample. Failures go back to the teacher with the build or
test output, for up to REPAIR_ROUNDS repairs.

    python embedded_debug/gen/seeds.py --out <dir> --n 50 --model <openrouter model id> --workers 8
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

from gen.llm import Teacher  # noqa: E402
from gen.mutate import sample_mutants  # noqa: E402
from harness.runner import CORE_DIR, ITEM_FILES, build_and_test, load_item  # noqa: E402

SEEDS_DIR = Path(__file__).resolve().parents[1] / "seeds"
REQUIRED_FILES = ITEM_FILES + ("tests_visible.c", "tests_hidden.c")
REPAIR_ROUNDS = 2
MUTANT_SAMPLE = 12
MIN_KILL_RATE = 0.6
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
    "uart": ["TX FIFO with threshold interrupt", "RX ring buffer fed by interrupt", "break/framing error handling",
             "line-oriented reader with timeout", "DMA-less blocking API with per-byte timeout"],
    "spi": ["full-duplex transfer with chip-select control", "SPI flash read/program/erase-status polling",
            "mode/clock configuration", "multi-byte register read with dummy byte"],
    "i2c": ["register read/write with NACK and timeout handling", "repeated-start read", "bus recovery",
            "polling sensor driver with retry"],
    "gpio": ["debounced button with edge interrupt", "shared output register between ISR and main loop",
             "pin-change event queue", "LED pattern driver using set/clear alias registers"],
    "timer_pwm": ["PWM duty update with preload", "microsecond timeout helper on a free-running counter that wraps",
                  "input capture frequency measurement", "one-shot alarm scheduler"],
    "adc": ["multi-channel scan with averaging", "threshold watchdog interrupt", "calibration and conversion",
            "DMA-less sampling with end-of-conversion polling"],
    "flash": ["EEPROM emulation over two flash pages", "page erase/program with busy polling and lock/unlock",
              "wear-levelled counter"],
    "crc": ["hardware CRC peripheral with software fallback", "CRC-16/CCITT frame checker"],
    "protocol": ["byte-stream frame parser state machine with escape bytes", "command dispatcher with length checks",
                 "Modbus-RTU style frame assembler with inter-frame timeout"],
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
        conc = ("The driver MUST share state between an interrupt handler and main-loop code and protect every "
                "shared read-modify-write (RAM or register) with irq_lock()/irq_unlock(). Hidden tests MUST "
                "include sweeps that call hal_inject_irq_after(k, IRQ) for k = 1..8 around each critical main-loop "
                "operation and check that no update is lost, like the RP2040 example."
                if self.concurrency else
                "Use interrupts only if the feature needs them.")
        return (f"Peripheral family: {self.family}. Feature: {self.feature}. Register naming style: "
                f"{VENDORS[self.vendor]}. Coding style: {self.style}. {conc}")


def _prompt_examples() -> str:
    parts = []
    for name in ("stm32_usart_ring", "rp2040_gpio_shared"):
        item = load_item(SEEDS_DIR / name)
        files = "\n".join(f'<file name="{f}">\n{item[f]}</file>' for f in REQUIRED_FILES)
        parts.append(f"### Example item `{name}`\n{files}")
    return "\n\n".join(parts)


def _harness_api() -> str:
    return "\n".join(f'<file name="{f}">\n{(CORE_DIR / f).read_text()}</file>' for f in ("hal.h", "hal_model.h", "test.h"))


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
- Output exactly seven blocks, in this order, and nothing else:
  <file name="periph.h">, <file name="periph_model.h">, <file name="periph_model.c">, <file name="driver.h">,
  <file name="driver.c">, <file name="tests_visible.c">, <file name="tests_hidden.c">, each closed by </file>.
"""

STYLES = ("Zephyr-like snake_case with explicit error codes", "vendor-HAL-like with a handle struct passed to each "
          "function", "compact bare-metal style with static module state", "defensive style with argument checks "
          "returning negative errno values")


def build_specs(n: int, rng: random.Random, families: list[str]) -> list[Spec]:
    specs = []
    for i in range(n):
        fam = families[i % len(families)]
        vendor = rng.choice(list(VENDORS))
        specs.append(Spec(f"{fam}_{vendor}_{i:04d}", fam, vendor, rng.choice(FAMILIES[fam]),
                          concurrency=rng.random() < 0.3, style=rng.choice(STYLES)))
    return specs


def parse_files(text: str) -> dict[str, str]:
    return {name: body.strip() + "\n" for name, body in FILE_BLOCK.findall(text)}


def verify(item: dict[str, str], rng: random.Random) -> tuple[bool, str, dict]:
    missing = [f for f in REQUIRED_FILES if f not in item]
    if missing:
        return False, f"Missing files: {missing}", {}
    vis, hid = build_and_test(item, ["tests_visible.c", "tests_hidden.c"])
    if not (vis.compiled and hid.compiled):
        return False, f"Build failed:\n{vis.log or hid.log}", {}
    if not vis.all_pass or not hid.all_pass:
        bad = [f"{n}: {s} {m}" for run in (vis, hid) for n, (s, m) in run.results.items() if s != "PASS"]
        if not bad:
            bad = ["no tests ran (does each file define TEST(...) cases?)"]
        return False, "Reference driver fails its own tests:\n" + "\n".join(bad[:12]), {}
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
    rate = killed / max(1, len(muts))
    stats = {"visible": vis.total, "hidden": hid.total, "mutants": len(muts), "killed": killed}
    if rate < MIN_KILL_RATE:
        return False, ("Hidden tests are too weak: these injected bugs still pass every hidden test:\n- "
                       + "\n- ".join(survivors[:8]) + "\nAdd hidden tests that catch them (keep the driver correct)."),\
            stats
    return True, "", stats


def generate_one(teacher: Teacher, spec: Spec, out: Path, seed: int) -> dict:
    rng = random.Random(seed)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Harness headers:\n{_harness_api()}\n\n{_prompt_examples()}\n\n"
                                            f"Now write a NEW item, different from the examples.\n{spec.text()}"}]
    log = []
    for round_ in range(REPAIR_ROUNDS + 1):
        reply = teacher.chat(messages, tag=f"seed:{spec.id}:r{round_}")
        item = parse_files(reply)
        ok, feedback, stats = verify(item, rng)
        log.append({"round": round_, "ok": ok, "feedback": feedback[:500], **stats})
        if ok:
            d = out / "items" / spec.id
            d.mkdir(parents=True, exist_ok=True)
            for name in REQUIRED_FILES:
                (d / name).write_text(item[name])
            meta = {"id": spec.id, "family": spec.family, "vendor": spec.vendor, "feature": spec.feature,
                    "concurrency": spec.concurrency, "style": spec.style, "source": f"teacher:{teacher.model}",
                    "repair_rounds": round_, **stats}
            (d / "meta.json").write_text(json.dumps(meta, indent=1))
            return {"id": spec.id, "ok": True, "log": log}
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": f"{feedback}\n\nFix the item and output all seven files again."}]
    return {"id": spec.id, "ok": False, "log": log}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", default=",".join(FAMILIES), help="comma-separated subset of families")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(args.model, args.out / "usage.jsonl")
    rng = random.Random(args.seed)
    specs = build_specs(args.n, rng, args.families.split(","))
    done = {json.loads(line)["id"] for line in (args.out / "seeds_log.jsonl").open()} \
        if (args.out / "seeds_log.jsonl").exists() else set()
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
