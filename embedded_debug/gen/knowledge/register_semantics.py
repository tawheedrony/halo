"""Deterministic register and interrupt reasoning problems (type K, no teacher): W1C clears, access-type simulation,
read-modify-write bug spotting, field masks, NVIC preemption and PRIMASK nesting.

Every register map and rule is given in the prompt (illustrative, not a real device); answers are computed exactly
and graded by exact match, so the same problems are SFT targets and held-out eval tasks.
"""

import argparse
import dataclasses
import json
import random
import re
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gen.tasks import extract_answer  # noqa: E402

ACCESS_RULES = {
    "RW": "read/write",
    "RO": "read-only: hardware sets and clears it, writes are ignored",
    "WO": "write-only: reads return 0, nothing is stored",
    "W1C": "hardware sets it; writing 1 clears it, writing 0 has no effect",
    "W0C": "hardware sets it; writing 0 clears it, writing 1 has no effect",
    "RC": "hardware sets it; a read of the register returns it and then clears it; writes are ignored",
    "SC": "writing 1 sets it and starts an operation, writing 0 has no effect; hardware clears it when the operation "
          "completes",
}
FORMAT_SUFFIX = "\nShow brief working in <reasoning>...</reasoning>, then the JSON in <answer>...</answer>."
GIVEN = "The register map below is given for this problem only; it is illustrative, not a specific real device."
NUMBER = re.compile(r"^\s*(0[xX][0-9a-fA-F]+|[0-9]+)\s*$")

# Flag, control-bit, multi-bit field, self-clearing command and write-only names per peripheral, so a map reads like
# its peripheral. They carry no claim about where any real device puts them.
PERIPHERALS = {
    "uart": (("RXNE", "TC", "ORE", "FE", "PE", "IDLE", "NF"), ("EN", "RXIE", "TXIE", "TCIE", "LOOP"), "WLEN", "SBK",
             "FLUSH"),
    "spi": (("RXNE", "TXE", "OVR", "MODF", "CRCERR", "UDR"), ("SPE", "RXIE", "TXIE", "ERRIE", "SSOE"), "BR",
            "CRCNEXT", "FLUSH"),
    "i2c": (("ADDR", "BTF", "NACKF", "STOPF", "ARLO", "BERR"), ("PE", "ACK", "ERRIE", "EVTIE", "BUFIE"), "DNF",
            "START", "SWRST"),
    "adc": (("EOC", "EOS", "OVR", "AWD", "JEOC", "RDY"), ("ADEN", "EOCIE", "OVRIE", "CONT", "DMAEN"), "RES",
            "ADSTART", "CALCLR"),
    "dma": (("TCIF", "HTIF", "TEIF", "FEIF", "DMEIF"), ("EN", "TCIE", "HTIE", "TEIE", "CIRC"), "PL", "SWREQ",
            "FLUSH"),
    "timer": (("UIF", "CC1IF", "CC2IF", "CC1OF", "TIF", "BIF"), ("CEN", "UIE", "CC1IE", "ARPE", "OPM"), "CMS", "UG",
              "CNTCLR"),
    "can": (("FMP", "FULL", "FOVR", "EWGF", "BOFF", "RQCP"), ("INRQ", "SLEEP", "TXFP", "ABOM", "FMPIE"), "SJW",
            "ABRQ", "TXREQ"),
}
# Vendor flavour: register expression style and (status, control) register names.
VENDORS = {
    "stm32": ("{P}1->{R}", ("SR", "CR1")),
    "nrf": ("NRF_{P}0->{R}", ("EVTSTAT", "CONFIG")),
    "rp2040": ("{p}0_hw->{r}", ("intr", "ctrl")),
    "esp32": ("{P}0.{r}", ("int_st", "conf0")),
    "sam": ("{P}0->{R}", ("INTFLAG", "CTRLA")),
}
IRQ_NAMES = ("USART1_IRQn", "SPI2_IRQn", "TIM2_IRQn", "DMA1_CH3_IRQn", "EXTI4_IRQn", "ADC1_IRQn", "I2C1_EV_IRQn",
             "CAN1_RX0_IRQn", "TIM6_IRQn", "UART4_IRQn")
FUNC_NAMES = ("ring_put", "log_event", "stats_update", "timer_rearm", "fifo_flush", "adc_kick", "led_set", "crc_feed",
              "queue_push", "pwm_reload")
BUG_CLASSES = {
    "rmw_clears_w1c_flags": "a read-modify-write (|=) of a W1C register writes 1 back to every pending flag",
    "w1c_cleared_with_and_not": "&= ~flag on a W1C register leaves the flag set and clears the other pending flags",
    "rmw_retriggers_self_clearing": "a read-modify-write writes back a self-clearing bit that reads 1, restarting "
                                    "the operation",
    "store_clobbers_fields": "a plain store (=) to a control register zeroes the fields it meant to keep",
    "clear_alias_with_inverted_mask": "writing an inverted mask to a CLR alias clears every bit except the target",
}
BLOCKERS = ("disabled", "primask", "basepri", "active_priority")


@dataclasses.dataclass(frozen=True)
class Field:
    name: str
    lsb: int
    width: int
    access: str

    @property
    def mask(self) -> int:
        return ((1 << self.width) - 1) << self.lsb

    @property
    def bits(self) -> str:
        return f"bit {self.lsb}" if self.width == 1 else f"bits {self.lsb + self.width - 1}:{self.lsb}"

    def get(self, value: int) -> int:
        return (value & self.mask) >> self.lsb


@dataclasses.dataclass
class Problem:
    kind: str
    variant: str
    family: str
    vendor: str
    device_family: str
    architecture: str
    difficulty: str
    text: str
    answer: dict
    work: str

    def prompt(self) -> str:
        return self.text.strip() + FORMAT_SUFFIX

    def target(self) -> str:
        return f"<reasoning>\n{self.work.strip()}\n</reasoning>\n<answer>{json.dumps(self.answer)}</answer>"


class RegisterModel:
    """One 32-bit register whose fields follow ACCESS_RULES; reserved bits and WO fields hold 0."""

    def __init__(self, fields: list[Field], reset: int):
        self.fields = fields
        self.value = reset & self._mask("RW", "RO", "W1C", "W0C", "RC", "SC")

    def _mask(self, *access: str) -> int:
        return sum(f.mask for f in self.fields if f.access in access)

    def field(self, name: str) -> Field:
        return next(f for f in self.fields if f.name == name)

    def read(self) -> int:
        v = self.value
        self.value &= ~self._mask("RC")
        return v

    def write(self, v: int) -> None:
        new = self.value
        for f in self.fields:
            if f.access == "RW":
                new = (new & ~f.mask) | (v & f.mask)
            elif f.access == "W1C":
                new &= ~(v & f.mask)
            elif f.access == "W0C":
                new &= ~(f.mask & ~v)
            elif f.access == "SC":
                new |= v & f.mask
        self.value = new

    def hw_set(self, name: str) -> None:
        self.value |= self.field(name).mask

    def hw_clear(self, name: str) -> None:
        self.value &= ~self.field(name).mask

    def set_alias(self, v: int) -> None:
        self.value |= v & self._mask("RW")

    def clr_alias(self, v: int) -> None:
        self.value &= ~(v & self._mask("RW"))


def _hex(v: int) -> str:
    return f"0x{v:08X}"


def _place(rng: random.Random, specs: list[tuple[str, int, str]], span: int = 16) -> list[Field]:
    """Non-overlapping random bit positions for (name, width, access) specs, sorted by bit."""
    used: set[int] = set()
    out = []
    for name, width, access in sorted(specs, key=lambda sp: -sp[1]):  # widest first, so a gap always fits
        starts = [s for s in range(span - width + 1) if not used & set(range(s, s + width))]
        s = rng.choice(starts)
        used |= set(range(s, s + width))
        out.append(Field(name, s, width, access))
    return sorted(out, key=lambda f: f.lsb)


def _layout(reg: str, fields: list[Field], reset: int | None = None) -> str:
    head = f"{reg} (32-bit)" + (f", reset value {_hex(reset)}" if reset is not None else "") + ":"
    rows = [f"  {f.name:<8} {f.bits:<10} {f.access}" for f in sorted(fields, key=lambda f: -f.lsb)]
    rows.append("  all other bits reserved: read as 0, writes ignored, written as 0")
    return "\n".join([head, *rows])


def _legend(fields: list[Field]) -> str:
    used = sorted({f.access for f in fields}, key=list(ACCESS_RULES).index)
    return "Access types:\n" + "\n".join(f"  {a}: {ACCESS_RULES[a]}" for a in used)


def _diff(fields: list[Field], before: int, after: int) -> str:
    changes = [f"{f.name} {f.get(before)}->{f.get(after)}" for f in fields if f.get(before) != f.get(after)]
    return ", ".join(changes) or "no change"


def _flavour(rng: random.Random) -> tuple[str, str, str, str, tuple]:
    """(family, vendor, status register expression, control register expression, name pool)."""
    family = rng.choice(list(PERIPHERALS))
    vendor = rng.choice(list(VENDORS))
    style, (sr, cr) = VENDORS[vendor]

    def expr(r: str) -> str:
        return style.format(P=family.upper(), p=family, R=r, r=r)

    return family, vendor, expr(sr), expr(cr), PERIPHERALS[family]


def _macro(reg_expr: str, name: str) -> str:
    """Mask macro for a field, e.g. UART1->SR + ORE -> SR_ORE."""
    return f"{re.split(r'->|\.', reg_expr)[-1].upper()}_{name}"


# ----------------------------------------------------------------------------------------------- problem kinds

def w1c_clear_value(fields: list[Field], current: int, target: str) -> tuple[int, list[str]]:
    """(value that clears only W1C flag `target` and keeps every RW field, sorted W1C flags that `REG |= target`
    would clear given the register reads `current`)."""
    rw_mask = sum(f.mask for f in fields if f.access == "RW")
    flag = next(f for f in fields if f.name == target and f.access == "W1C")
    read_back = current | flag.mask
    return (current & rw_mask) | flag.mask, sorted(f.name for f in fields if f.access == "W1C" and read_back & f.mask)


def w1c_clear(rng: random.Random) -> Problem:
    family, vendor, sr, _, (flags, ctrl, mode, _, _) = _flavour(rng)
    names = rng.sample(flags, rng.randint(3, 5))
    mixed = rng.random() < 0.6
    specs = [(n, 1, "W1C") for n in names]
    if mixed:
        specs += [(c, 1, "RW") for c in rng.sample(ctrl, rng.randint(1, 2))]
        if rng.random() < 0.5:
            specs.append((mode, rng.randint(2, 3), "RW"))
    if rng.random() < 0.5:
        specs.append(("BUSY", 1, "RO"))
    fields = _place(rng, specs)
    pick = rng.choice(names)
    target = next(f for f in fields if f.name == pick)
    others = [f for f in fields if f.access == "W1C" and f is not target]
    cur = target.mask | rng.choice(others).mask
    for f in fields:
        if f.access != "W1C" or (f is not target and rng.random() < 0.5):
            cur |= rng.randrange(1 << f.width) << f.lsb
    rw = [f for f in fields if f.access == "RW"]
    rw_mask = sum(f.mask for f in rw)
    value, pending = w1c_clear_value(fields, cur, target.name)
    macro = _macro(sr, target.name)
    text = (f"{GIVEN}\n{_layout(sr, fields)}\n{_legend(fields)}\n\n{sr} currently reads {_hex(cur)}.\n"
            f"(1) Give the single 32-bit value to write to {sr} so that only {target.name} is cleared and every other "
            "field keeps its current state. Bits whose written value has no effect must be written as 0.\n"
            f"(2) Which flags would the statement `{sr} |= {macro};` clear?\n"
            'Answer JSON: {"value": "0x........", "rmw_clears": [flag names]}')
    rw_text = (f"RW fields keep their state only if written with their current value: "
               f"{', '.join(f'{f.name}={f.get(cur)}' for f in rw)} -> {_hex(cur & rw_mask)}." if rw else
               "There are no RW fields to preserve.")
    work = (f"{target.name} is W1C at {target.bits}: write 1 there -> {_hex(target.mask)}.\n{rw_text}\n"
            f"The other W1C flags ({', '.join(f.name for f in others)}) get 0, since 1 would clear them; RO and "
            f"reserved bits get 0.\nvalue = {_hex(target.mask)} | {_hex(cur & rw_mask)} = {_hex(value)}.\n"
            f"`|=` reads {_hex(cur)} and writes back {_hex(cur | target.mask)}: every pending W1C flag reads 1 and is "
            f"written 1, so it clears {', '.join(pending)}.")
    return Problem("w1c_clear", "mixed" if rw else "pure", family, f"{vendor}-style", f"{vendor}-style {family}",
                   "any", "medium" if rw else "easy", text, {"value": _hex(value), "rmw_clears": pending}, work)


def register_sequence(rng: random.Random) -> Problem:
    family, vendor, sr, _, (flags, ctrl, mode, sc, wo) = _flavour(rng)
    names = rng.sample(flags, rng.randint(2, 3))
    specs = [(n, 1, rng.choice(["W1C", "W1C", "W0C", "RC", "RO"])) for n in names]
    specs += [(c, 1, "RW") for c in rng.sample(ctrl, rng.randint(1, 2))] + [(mode, rng.randint(2, 3), "RW")]
    if rng.random() < 0.5:
        specs.append((sc, 1, "SC"))
    if rng.random() < 0.3:
        specs.append((wo, 1, "WO"))
    aliases = rng.random() < 0.4
    fields = _place(rng, specs)
    defined = sum(f.mask for f in fields)
    rw = [f for f in fields if f.access == "RW"]
    reset = sum(rng.randrange(1 << f.width) << f.lsb for f in rw) if rng.random() < 0.6 else 0
    model = RegisterModel(fields, reset)
    lines, work, reads = [], [f"Start at reset: {_hex(model.value)}."], []
    kinds = ["write", "hw_set", "hw_set", "hw_clear", "read", "read", "rmw_or", "rmw_and"]
    kinds += ["set_alias", "clr_alias"] if aliases else []
    n_steps = rng.randint(4, 7)
    while len(lines) < n_steps or not reads:
        kind = rng.choice(kinds) if len(lines) < n_steps else "read"
        before = model.value
        hw_settable = [f for f in fields if f.access in ("W1C", "W0C", "RC", "RO")]
        hw_clearable = [f for f in fields if f.access in ("SC", "RO") and model.value & f.mask]
        if kind == "write":
            v = rng.getrandbits(32) & defined
            stmt = f"{sr} = {_hex(v)};"
            model.write(v)
            note = _diff(fields, before, model.value)
        elif kind == "hw_set":
            f = rng.choice([f for f in hw_settable if not model.value & f.mask] or hw_settable)
            stmt = f"/* hardware sets {f.name} */"
            model.hw_set(f.name)
            note = _diff(fields, before, model.value)
        elif kind == "hw_clear":
            if not hw_clearable:
                continue
            f = rng.choice(hw_clearable)
            stmt = (f"/* the operation completes: hardware clears {f.name} */" if f.access == "SC"
                    else f"/* hardware clears {f.name} */")
            model.hw_clear(f.name)
            note = _diff(fields, before, model.value)
        elif kind == "read":
            reads.append(model.read())
            stmt = f"r{len(reads)} = {sr};"
            cleared = _diff(fields, before, model.value)
            note = f"r{len(reads)} = {_hex(reads[-1])}" + ("" if cleared == "no change" else
                                                          f"; the read clears RC: {cleared}")
        elif kind in ("rmw_or", "rmw_and"):
            f = rng.choice(rw + [f for f in fields if f.access in ("W1C", "W0C") and f.width == 1])
            got = model.read()
            wrote = got | f.mask if kind == "rmw_or" else got & ~f.mask
            stmt = f"{sr} |= {_hex(f.mask)};" if kind == "rmw_or" else f"{sr} &= ~{_hex(f.mask)};"
            model.write(wrote)
            note = f"reads {_hex(got)}, writes {_hex(wrote)}: {_diff(fields, before, model.value)}"
        else:
            f = rng.choice(rw)
            v = f.mask if f.width == 1 else (rng.randrange(1, 1 << f.width) << f.lsb)
            suffix = "_SET" if kind == "set_alias" else "_CLR"
            stmt = f"{sr}{suffix} = {_hex(v)};"
            (model.set_alias if kind == "set_alias" else model.clr_alias)(v)
            note = _diff(fields, before, model.value)
        lines.append(stmt)
        work.append(f"{len(lines)}. {stmt} {note} -> {_hex(model.value)}")
    alias_rule = (f"\n{sr}_SET / {sr}_CLR: writing 1 to a bit sets / clears that bit of an RW field; 0 bits and "
                  "non-RW fields are unaffected." if aliases else "")
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(lines, 1))
    text = (f"{GIVEN}\n{_layout(sr, fields, reset)}\n{_legend(fields)}{alias_rule}\n\n"
            "The register holds its reset value. These steps run in order (comments are hardware events):\n"
            f"{steps}\n\n"
            "Give each value read into r1, r2, ... and the register's final contents (WO and reserved bits as 0, "
            "observed without a read side effect).\n"
            'Answer JSON: {"reads": ["0x........", ...], "final": "0x........"}')
    access = {f.access for f in fields}
    difficulty = "hard" if len(lines) >= 7 or len(access & {"W0C", "RC", "SC"}) >= 2 else (
        "medium" if access & {"W0C", "RC", "SC"} or aliases else "easy")
    return Problem("register_sequence", "aliases" if aliases else "plain", family, f"{vendor}-style",
                   f"{vendor}-style {family}", "any", difficulty, text,
                   {"reads": [_hex(r) for r in reads], "final": _hex(model.value)}, "\n".join(work))


def rmw_bug(rng: random.Random) -> Problem:
    family, vendor, sr, cr, (flags, ctrl, mode, sc, _) = _flavour(rng)
    fnames = rng.sample(flags, 3)
    en, ie1, ie2 = rng.sample(ctrl, 3)
    sfields = _place(rng, [(n, 1, "W1C") for n in fnames] + [("BUSY", 1, "RO")])
    cfields = _place(rng, [(en, 1, "RW"), (ie1, 1, "RW"), (ie2, 1, "RW"), (mode, 2, "RW"), (sc, 1, "SC")])
    sf = {f.name: f for f in sfields}
    cf = {f.name: f for f in cfields}
    bug = rng.choice(list(BUG_CLASSES))
    busy = bug == "rmw_retriggers_self_clearing" or rng.random() < 0.3
    pending = rng.sample(fnames, rng.randint(2, 3))
    mode_val = rng.randint(1, 3)
    new_mode = rng.choice([m for m in range(4) if m != mode_val])
    status = sum(sf[n].mask for n in pending) | (sf["BUSY"].mask if busy else 0)
    ctrl_val = cf[en].mask | cf[ie2].mask | (mode_val << cf[mode].lsb) | (cf[sc].mask if busy else 0)
    S, C = (lambda n: _macro(sr, n)), (lambda n: _macro(cr, n))
    clear_flag = rng.choice(fnames)
    check_flag = rng.choice(fnames)
    target = rng.choice(pending)
    others = [n for n in pending if n != target]
    rmw_note = (f"{sc} reads 1 while the operation runs; writing the read value back writes 1 to {sc} and starts "
                "another operation")
    correct = [
        (f"{sr} = {S(clear_flag)};  // clear {clear_flag} only",
         f"writes 1 only to {clear_flag}; the other flags see 0: correct"),
        (f"if ({sr} & {S(check_flag)}) {{ {sr} = {S(check_flag)}; }}  // acknowledge {check_flag} if pending",
         f"reading {sr} has no side effect and the store writes 1 only to {check_flag}: correct"),
        (f"{cr}_SET = {C(ie1)};  // set {ie1}", f"the SET alias sets only {ie1}: correct"),
        (f"{cr}_CLR = {C(ie2)};  // clear {ie2}", f"the CLR alias clears only {ie2}: correct"),
    ]
    if not busy:
        correct += [
            (f"{cr} |= {C(ie1)};  // set {ie1}",
             f"{sc} reads 0, so writing the read value back changes only {ie1}: correct"),
            (f"{cr} = ({cr} & ~{C(mode)}_Msk) | ({new_mode}u << {C(mode)}_Pos);  // select {mode} = {new_mode}",
             f"{sc} reads 0 and the other RW fields are written with their read value: correct"),
        ]
    if bug == "rmw_clears_w1c_flags":
        wrong = (f"{sr} |= {S(target)};  // clear {target} only",
                 f"reads {_hex(status)} and writes it back with every pending flag at 1, clearing "
                 f"{', '.join(sorted(pending))}, not only {target}")
    elif bug == "w1c_cleared_with_and_not":
        wrong = (f"{sr} &= ~{S(target)};  // clear {target} only",
                 f"writes 0 to {target} (no effect: it stays pending) and 1 to {', '.join(sorted(others))}, "
                 "clearing them")
    elif bug == "rmw_retriggers_self_clearing":
        wrong = rng.choice([
            (f"{cr} |= {C(ie1)};  // set {ie1}", rmw_note),
            (f"{cr} = ({cr} & ~{C(mode)}_Msk) | ({new_mode}u << {C(mode)}_Pos);  // select {mode} = {new_mode}",
             rmw_note)])
    elif bug == "store_clobbers_fields":
        wrong = (f"{cr} = {C(ie1)};  // set {ie1}",
                 f"a plain store also writes 0 to {en}, {ie2} and {mode}, clearing fields it meant to keep")
    else:
        wrong = (f"{cr}_CLR = ~{C(ie2)};  // clear {ie2}",
                 f"the inverted mask clears every RW bit except {ie2}: {en} and {mode} are cleared, {ie2} stays set")
    lines = rng.sample(correct, rng.randint(3, 4))
    at = rng.randrange(len(lines) + 1)
    lines.insert(at, wrong)
    code = "\n".join(f"{i}: {s}" for i, (s, _) in enumerate(lines, 1))
    state_ctrl = f"{en}=1, {ie2}=1, {ie1}=0, {mode}={mode_val}" + (
        f", {sc}=1 (an operation is in progress)" if busy else f", {sc}=0")
    classes = "\n".join(f"  {k}: {v}" for k, v in BUG_CLASSES.items())
    text = (f"{GIVEN}\n{_layout(sr, sfields)}\n{_layout(cr, cfields)}\n{_legend(sfields + cfields)}\n"
            f"{cr}_SET / {cr}_CLR: writing 1 to a bit sets / clears that bit of an RW field of {cr}; 0 bits and the "
            f"{sc} bit are unaffected. Masks are named <REG>_<FIELD>, e.g. {C(ie1)}; {C(mode)}_Msk and "
            f"{C(mode)}_Pos describe the {mode} field.\n\n"
            f"Current state: {sr} = {_hex(status)} ({', '.join(sorted(pending))} pending"
            f"{', BUSY=1' if busy else ''}); {cr} = {_hex(ctrl_val)} ({state_ctrl}).\n\n"
            "Each line below is a separate proposal from a code review, judged alone against this state. Exactly "
            f"one does not do what its comment says.\n{code}\n\nBug classes:\n{classes}\n"
            f'Answer JSON: {{"line": <number>, "bug": one of {", ".join(BUG_CLASSES)}}}')
    work = "\n".join(f"line {i}: {why}" for i, (_, why) in enumerate(lines, 1))
    return Problem("rmw_bug", bug, family, f"{vendor}-style", f"{vendor}-style {family}", "any",
                   "hard" if bug == "rmw_retriggers_self_clearing" else "medium", text,
                   {"line": at + 1, "bug": bug}, work)


def field_update(rng: random.Random) -> Problem:
    family, vendor, _, cr, (_, _, mode, _, _) = _flavour(rng)
    width = rng.randint(1, 8)
    lsb = rng.randint(0, 32 - width)
    f = Field(mode, lsb, width, "RW")
    cur = rng.getrandbits(32)
    v = rng.choice([x for x in range(1 << width) if x != f.get(cur)] or [0])
    variant = rng.choice(["update", "extract", "unmasked_or"])
    head = (f"{cr} is a 32-bit RW register. Field {mode} occupies {f.bits} ({width} bit{'s' if width > 1 else ''}"
            f", {mode}_Pos = {lsb}). {cr} currently reads {_hex(cur)}.\n")
    mask_step = f"mask = ((1 << {width}) - 1) << {lsb} = {_hex(f.mask)}"
    if variant == "update":
        result = (cur & ~f.mask) | (v << lsb)
        text = (head + f"Set {mode} to {v} and leave every other bit unchanged. Give the field mask in place, the new "
                "field value shifted into place, and the register value after the update.\n"
                'Answer JSON: {"mask": "0x........", "value": "0x........", "result": "0x........"}')
        answer = {"mask": _hex(f.mask), "value": _hex(v << lsb), "result": _hex(result)}
        work = (f"{mask_step}; value = {v} << {lsb} = {_hex(v << lsb)}\n{_hex(cur)} & ~{_hex(f.mask)} = "
                f"{_hex(cur & ~f.mask)}; | {_hex(v << lsb)} = {_hex(result)}")
    elif variant == "extract":
        text = (head + f"What is the value of {mode}?\n" + 'Answer JSON: {"field": <integer>}')
        answer = {"field": f.get(cur)}
        work = (f"{mask_step}; {_hex(cur)} & {_hex(f.mask)} = {_hex(cur & f.mask)}; >> {lsb} = {f.get(cur)}")
    else:
        result = cur | (v << lsb)
        got = f.get(result)
        text = (head + f"The code `{cr} |= ({v}u << {mode}_Pos);` is meant to set {mode} to {v}. Give the register "
                f"value after it, the value {mode} then holds, and whether that equals {v}.\n"
                'Answer JSON: {"result": "0x........", "field": <integer>, "correct": true|false}')
        answer = {"result": _hex(result), "field": got, "correct": got == v}
        work = (f"{v} << {lsb} = {_hex(v << lsb)}; {_hex(cur)} | {_hex(v << lsb)} = {_hex(result)}\n"
                f"OR only sets bits, never clears the old {mode} bits: {mode} = {f.get(cur)} | {v} = {got}, "
                f"{'which happens to equal' if got == v else 'not'} {v}; clear the field with & ~{mode}_Msk first")
    return Problem("field_update", variant, family, f"{vendor}-style", f"{vendor}-style {family}", "any",
                   "medium" if variant == "unmasked_or" else "easy", text, answer, work)


def nvic_decision(prio_bits: int, prigroup: int, pending: int, enabled: bool, active: int | None, basepri: int,
                  primask: int) -> dict:
    """Preemption verdict from raw priority bytes as written (unimplemented bits are dropped here), per ARMv7-M:
    group priority clears bits [prigroup:0]; execution priority is boosted by BASEPRI (when nonzero) and PRIMASK."""
    impl = (0xFF << (8 - prio_bits)) & 0xFF

    def group(b: int) -> int:
        return b & ~((2 << prigroup) - 1) & 0xFF

    pend = pending & impl
    gp = group(pend)
    bp = basepri & impl
    execution = 256 if active is None else group(active & impl)
    if bp:
        execution = min(execution, group(bp))
    if primask:
        execution = 0
    blocked = []
    if not enabled:
        blocked.append("disabled")
    if primask:
        blocked.append("primask")
    if bp and gp >= group(bp):
        blocked.append("basepri")
    if active is not None and gp >= group(active & impl):
        blocked.append("active_priority")
    return {"pending_priority": pend, "group_priority": gp, "execution_priority": execution,
            "preempts": enabled and gp < execution, "blocked_by": sorted(blocked)}


def nvic_preempt(rng: random.Random) -> Problem:
    bits = rng.choice([2, 3, 3, 4, 4, 8])
    prigroup = rng.choice([g for g in range(7) for _ in range(3 if g >= 8 - bits else 1)])
    impl = (0xFF << (8 - bits)) & 0xFF
    irq_pend, irq_act = rng.sample(IRQ_NAMES, 2)

    def priority(irq: str) -> tuple[int, str]:
        if rng.random() < 0.6:
            p = rng.randrange(1 << bits)
            return (p << (8 - bits)) & 0xFF, f"NVIC_SetPriority({irq}, {p});"
        b = rng.randrange(256)
        return b, f"NVIC_PRIO_BYTE({irq}) = 0x{b:02X};"

    pend_b, pend_code = priority(irq_pend)
    active = rng.random() < 0.6
    act_b, act_code = priority(irq_act) if active else (None, "")
    r = rng.random()
    if r < 0.5:
        basepri = 0
    elif r < 0.8:
        basepri = (rng.randrange(1, 1 << bits) << (8 - bits)) & 0xFF
    else:
        basepri = rng.randrange(1, 1 << bits)
    primask = int(rng.random() < 0.15)
    enabled = rng.random() < 0.9
    ans = nvic_decision(bits, prigroup, pend_b, enabled, act_b, basepri, primask)
    code = [pend_code] + ([act_code] if active else []) + ([f"__set_BASEPRI(0x{basepri:02X});"] if basepri else [])
    if enabled:
        code.append(f"NVIC_EnableIRQ({irq_pend});")
    ctx = (f"The CPU is executing the handler of {irq_act}." if active else
           "The CPU is in thread mode; no exception is active.")
    text = ("Cortex-M (ARMv7-M) interrupt priority, with these rules given:\n"
            f"- Priority registers are 8 bits; this device implements the top {bits} bits (mask 0x{impl:02X}); the "
            "other bits read as 0 and ignore writes. A lower value is more urgent.\n"
            f"- NVIC_SetPriority(IRQn, p) stores (p << {8 - bits}) into the IRQ's priority byte. __set_BASEPRI(x) "
            "writes x to BASEPRI, which also implements only the top bits. NVIC_PRIO_BYTE(IRQn) is the IRQ's "
            "priority byte itself, written as is.\n"
            f"- AIRCR.PRIGROUP = {prigroup}: the group priority of a priority byte is the byte with bits "
            f"[{prigroup}:0] cleared; only group priority decides preemption.\n"
            "- Execution priority = group priority of the active handler (256 when none is active); if BASEPRI != 0 "
            "it is lowered to BASEPRI's group priority when that is lower; if PRIMASK = 1 it is 0.\n"
            "- A pending interrupt is taken only if it is enabled and its group priority is lower than the "
            "execution priority.\n\nCode that ran (nothing else touched these settings):\n"
            + "\n".join(f"  {c}" for c in code)
            + f"\n\n{ctx} PRIMASK = {primask}. Now {irq_pend} becomes pending.\n"
            'Answer JSON: {"pending_priority": <stored priority byte of the pending IRQ>, "group_priority": <its '
            'group priority>, "execution_priority": <integer>, "preempts": true|false, "blocked_by": [any of '
            '"disabled", "primask", "basepri", "active_priority"]}')

    def group(b: int) -> int:
        return b & ~((2 << prigroup) - 1) & 0xFF

    work = [f"Implemented mask 0x{impl:02X}; PRIGROUP {prigroup} clears bits [{prigroup}:0] for the group priority.",
            f"{irq_pend}: byte 0x{pend_b:02X} & 0x{impl:02X} = 0x{ans['pending_priority']:02X} -> group "
            f"{ans['group_priority']}."]
    work.append(f"Active {irq_act}: 0x{act_b:02X} & 0x{impl:02X} = 0x{act_b & impl:02X} -> group "
                f"{group(act_b & impl)}." if active else "Thread mode: base execution priority 256.")
    if basepri:
        bp = basepri & impl
        work.append(f"BASEPRI 0x{basepri:02X} & 0x{impl:02X} = 0x{bp:02X}" + (
            f" -> group {group(bp)}." if bp else ": the written bits are unimplemented, so BASEPRI = 0 masks "
                                                   "nothing."))
    if primask:
        work.append("PRIMASK = 1: execution priority 0.")
    verdict = ("taken: it preempts" if ans["preempts"] else
               f"not taken, blocked by {', '.join(ans['blocked_by'])}")
    work.append(f"Execution priority = {ans['execution_priority']}; {irq_pend} "
                f"{'enabled' if enabled else 'never enabled'}, group {ans['group_priority']} -> {verdict}.")
    hard = basepri and not basepri & impl or pend_b & ~impl or prigroup >= 8 - bits
    return Problem("nvic_preempt", "active" if active else "thread", "nvic", "cortex-m", "Cortex-M (ARMv7-M) NVIC",
                   "armv7-m", "hard" if hard else "medium", text, ans, "\n".join(work))


def primask_nesting(rng: random.Random) -> Problem:
    n = rng.randint(2, 4)
    names = rng.sample(FUNC_NAMES, n)
    parent = {i: rng.randrange(i) for i in range(1, n)}
    styles = [rng.choice(["unconditional", "saved", "saved", "none"]) for _ in range(n)]
    if all(s == "none" for s in styles):
        styles[0] = "unconditional"
    bodies: list[list[tuple]] = []
    for i in range(n):
        inner = [("call", j) for j in range(1, n) if parent[j] == i]
        if styles[i] != "none":
            inner.append(("touch",))
        rng.shuffle(inner)
        body: list[tuple] = []
        if styles[i] == "none":
            for st in inner:
                body += [st, ("slot", False, st[0] == "call")]
        else:
            body += [("slot", False, False), ("lock",)]
            for st in inner:
                body += [st, ("slot", True, st[0] == "call")]
            body += [("unlock",), ("slot", False, False)]
        bodies.append(body)
    slots = [(i, k) for i in range(n) for k, st in enumerate(bodies[i]) if st[0] == "slot"]
    after_call = [s for s in slots if bodies[s[0]][s[1]][1] and bodies[s[0]][s[1]][2]]
    chosen = set(rng.sample(after_call, 1) if after_call else [])
    rest = [s for s in slots if s not in chosen]
    chosen |= set(rng.sample(rest, min(len(rest), rng.randint(2, 4) - len(chosen))))
    # Source order is deepest helper first (each callee is defined before its caller); checkpoints number that way.
    order = list(range(n - 1, -1, -1))
    cp_name, k = {}, 0
    for i in order:
        for j in range(len(bodies[i])):
            if (i, j) in chosen:
                k += 1
                cp_name[(i, j)] = f"CP{k}"
    init = int(rng.random() < 0.3)
    state = {"primask": init, "bug": False}
    seen: dict[str, int] = {}
    trace = [f"{names[0]} entered with PRIMASK={init}"]

    def run(i: int) -> None:
        entry, saved = state["primask"], None
        for j, st in enumerate(bodies[i]):
            if st[0] == "lock":
                if styles[i] == "saved":
                    saved = state["primask"]
                    trace.append(f"{names[i]}: saves PRIMASK={saved}, __disable_irq -> 1")
                else:
                    trace.append(f"{names[i]}: __disable_irq -> 1")
                state["primask"] = 1
            elif st[0] == "unlock":
                state["primask"] = 0 if styles[i] == "unconditional" else saved
                trace.append(f"{names[i]}: " + ("__enable_irq -> 0" if styles[i] == "unconditional" else
                                                f"__set_PRIMASK({saved}) -> {saved}"))
            elif st[0] == "call":
                trace.append(f"{names[i]} calls {names[st[1]]}")
                run(st[1])
            elif (i, j) in cp_name:
                name = cp_name[(i, j)]
                seen[name] = state["primask"]
                exposed = st[1] and state["primask"] == 0
                state["bug"] |= exposed
                trace.append(f"{name} = {state['primask']}" + (
                    f" inside {names[i]}'s critical section: interrupts are enabled there" if exposed else ""))
        if state["primask"] != entry:
            state["bug"] = True
            trace.append(f"{names[i]} returns with PRIMASK={state['primask']} but was called with {entry}")

    run(0)
    lock_line = {"unconditional": ["__disable_irq();"], "saved": ["uint32_t primask = __get_PRIMASK();",
                                                                 "__disable_irq();"]}
    unlock_line = {"unconditional": "__enable_irq();", "saved": "__set_PRIMASK(primask);"}
    src = ["static volatile uint32_t shared_events;", ""]
    for i in order:
        head = f"void {names[i]}(void)" if i == 0 else f"static void {names[i]}(void)"
        src += [head, "{"]
        for j, st in enumerate(bodies[i]):
            if st[0] == "lock":
                src += [f"    {x}" for x in lock_line[styles[i]]]
            elif st[0] == "unlock":
                src.append(f"    {unlock_line[styles[i]]}")
            elif st[0] == "call":
                src.append(f"    {names[st[1]]}();")
            elif st[0] == "touch":
                src.append("    shared_events++;")
            elif (i, j) in cp_name:
                src.append(f"    /* {cp_name[(i, j)]} */")
        src += ["}", ""]
    text = ("Cortex-M interrupt masking, with these rules given: __disable_irq() sets PRIMASK = 1, __enable_irq() "
            "sets PRIMASK = 0, __get_PRIMASK() returns PRIMASK and __set_PRIMASK(x) writes it. No interrupt handler "
            "changes PRIMASK.\n\n" + "\n".join(src).rstrip() + "\n\n"
            f"{names[0]}() is called with PRIMASK = {init}. Give PRIMASK when execution reaches each checkpoint, "
            f"PRIMASK when {names[0]}() returns, and bug = true if a checkpoint that lies between a function's own "
            "disable and its matching re-enable/restore runs with PRIMASK = 0, or if any function returns with a "
            "PRIMASK different from the one it was called with.\n"
            'Answer JSON: {"checkpoints": {"CP1": 0|1, ...}, "final_primask": 0|1, "bug": true|false}')
    answer = {"checkpoints": dict(sorted(seen.items(), key=lambda kv: int(kv[0][2:]))),
              "final_primask": state["primask"], "bug": state["bug"]}
    trace.append(f"{names[0]} returns with PRIMASK={state['primask']}")
    variant = "unconditional" if "unconditional" in styles else "saved"
    return Problem("primask_nesting", variant, "interrupts", "cortex-m", "Cortex-M (ARMv6-M/ARMv7-M)", "cortex-m",
                   "hard" if n >= 4 else "medium", text, answer, "\n".join(trace))


@dataclasses.dataclass(frozen=True)
class Kind:
    build: Callable[[random.Random], Problem]
    task_type: str  # FirmFix knowledge example type (E register configuration, F review, G evidence)


KINDS = {
    "w1c_clear": Kind(w1c_clear, "E"),
    "field_update": Kind(field_update, "E"),
    "register_sequence": Kind(register_sequence, "G"),
    "nvic_preempt": Kind(nvic_preempt, "G"),
    "rmw_bug": Kind(rmw_bug, "F"),
    "primask_nesting": Kind(primask_nesting, "F"),
}


# ----------------------------------------------------------------------------------------------- tasks and grading

def build_task(kind: str, rng: random.Random, task_id: str) -> dict:
    """An eval-format task (the gen.tasks layout with type "K"); its reference text is the template target."""
    p = KINDS[kind].build(rng)
    return {"task_id": task_id, "type": "K", "item_id": f"{kind}/{p.variant}", "family": p.family,
            "vendor": p.vendor, "prompt": p.prompt(), "reference": {"text": p.target()},
            "grading": {"answer": p.answer, "kind": kind}, "difficulty": p.difficulty,
            "device_family": p.device_family, "architecture": p.architecture}


def _normalize(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, str):
        m = NUMBER.match(v)
        if not m:
            return v.strip()
        s = m.group(1)
        return int(s, 16) if s[:2].lower() == "0x" else int(s)
    if isinstance(v, list):
        items = [_normalize(x) for x in v]
        return sorted(items) if all(isinstance(x, str) for x in items) else items
    if isinstance(v, dict):
        return {str(k): _normalize(x) for k, x in v.items()}
    return v


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def grade(answer: dict, predicted: dict) -> bool:
    """Exact match on every answer key. Numbers may be ints or hex/decimal strings; booleans must be JSON booleans;
    lists of names compare as sets; extra predicted keys are ignored."""
    if not isinstance(predicted, dict):
        return False
    return all(k in predicted and _same(_normalize(v), _normalize(predicted[k])) for k, v in answer.items())


def grade_task(task: dict, completion: str) -> dict:
    """Score one completion of a K task: {"pass", "score", "reason"} as gen.tasks.grade returns."""
    pred = extract_answer(completion)
    if pred is None:
        return {"pass": False, "score": 0.0, "reason": "no parsable <answer>"}
    ok = grade(task["grading"]["answer"], pred)
    return {"pass": ok, "score": float(ok), "reason": "" if ok else "wrong answer"}


def build_eval_tasks(n: int, seed: int, kinds: list[str] | None = None) -> list[dict]:
    """n held-out tasks cycling over kinds, reproducible from seed."""
    names = kinds or list(KINDS)
    rng = random.Random(seed)
    return [build_task(names[i % len(names)], rng, f"K/{names[i % len(names)]}/eval{seed}-{i}") for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Write held-out K register-semantics tasks in the test.jsonl layout.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", nargs="*", choices=list(KINDS))
    args = ap.parse_args()
    with args.out.open("w") as f:
        for t in build_eval_tasks(args.n, args.seed, args.kinds):
            f.write(json.dumps({**t, "grading": json.dumps(t["grading"]), "reference": json.dumps(t["reference"])})
                    + "\n")


if __name__ == "__main__":
    main()
