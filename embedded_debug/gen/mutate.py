"""Bug injection: small, labelled source edits of a correct driver.c (Stage B).

Every mutator yields Mutant(bug_class, description, line, source). Edits never touch comments, strings or
preprocessor lines. Whether a mutant is a real bug (fails a hidden test) is decided later by running it.
"""

import dataclasses
import hashlib
import random
import re
from collections.abc import Iterator
from itertools import pairwise


@dataclasses.dataclass(frozen=True)
class Mutant:
    bug_class: str
    description: str
    line: int
    source: str

    @property
    def key(self) -> str:
        return hashlib.sha1(re.sub(r"\s+", "", self.source).encode()).hexdigest()


def _code_mask(src: str) -> list[bool]:
    """True where a character is code: not in a comment, string, char literal or preprocessor line."""
    mask = [True] * len(src)
    for m in re.finditer(
        r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|^[ \t]*#[^\n]*", src, flags=re.S | re.M
    ):
        for i in range(m.start(), m.end()):
            mask[i] = False
    return mask


def _line_of(src: str, pos: int) -> int:
    return src.count("\n", 0, pos) + 1


def _line_text(src: str, pos: int) -> str:
    start = src.rfind("\n", 0, pos) + 1
    end = src.find("\n", pos)
    return src[start : end if end >= 0 else len(src)].strip()


class _Ctx:
    def __init__(self, src: str, periph_h: str):
        self.src = src
        self.mask = _code_mask(src)
        self.macros = re.findall(r"^\s*#\s*define\s+([A-Z][A-Z0-9_]+)\s+\S", periph_h, flags=re.M)

    def code_matches(self, pattern: str, flags: int = 0) -> Iterator[re.Match]:
        for m in re.finditer(pattern, self.src, flags):
            if all(self.mask[m.start() : m.end()]):
                yield m

    def replace(self, start: int, end: int, text: str) -> str:
        return self.src[:start] + text + self.src[end:]

    def mutant(self, bug_class: str, start: int, end: int, text: str, what: str) -> Mutant:
        line = _line_of(self.src, start)
        before = _line_text(self.src, start)
        out = self.replace(start, end, text)
        after = _line_text(out, start)
        return Mutant(bug_class, f"{what}: `{before}` -> `{after}`", line, out)


def relational_boundary(c: _Ctx) -> Iterator[Mutant]:
    swap = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
    for m in c.code_matches(r"(?<![<>\-=!])(<=|>=|<|>)(?![<>=])"):
        yield c.mutant("off_by_one", m.start(), m.end(), swap[m.group(1)], "comparison boundary")


def arithmetic_off_by_one(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(r"\s*([+-])\s*1[uU]?\b(?!\s*<<)"):
        yield c.mutant("off_by_one", m.start(), m.end(), "", "dropped +/-1")
    for m in c.code_matches(r"(?<=[<>=]\s)(\d+)[uU]?\b"):
        n = int(m.group(1))
        if n > 0:
            yield c.mutant("off_by_one", m.start(1), m.end(1), str(n + 1), "constant +1")


def shift_amount(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(r"<<\s*(\d+)[uU]?"):
        n = int(m.group(1))
        yield c.mutant("wrong_mask", m.start(1), m.end(1), str(n + 1), "shift amount")
        if n > 0:
            yield c.mutant("wrong_mask", m.start(1), m.end(1), str(n - 1), "shift amount")
    for m in c.code_matches(r">>\s*(\d+)[uU]?"):
        n = int(m.group(1))
        yield c.mutant("wrong_mask", m.start(1), m.end(1), str(n + 4 if n < 28 else n - 4), "shift amount")


def mask_errors(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(r"\(\s*([A-Za-z_]\w*)\s*-\s*1[uU]?\s*\)"):
        yield c.mutant("wrong_mask", m.start(), m.end(), m.group(1), "size used as mask")
    for m in c.code_matches(r"&\s*~"):
        yield c.mutant("wrong_mask", m.start(), m.end(), "& ", "dropped ~ in clear mask")
    for m in c.code_matches(r"0x([0-9A-Fa-f]+)[uU]?"):
        v = int(m.group(1), 16)
        if v >= 3:
            low = v & -v
            yield c.mutant(
                "wrong_mask", m.start(), m.end(), hex(v ^ low) + "u" if v ^ low else hex(v << 1) + "u", "mask constant"
            )


def wrong_macro(c: _Ctx) -> Iterator[Mutant]:
    names = set(c.macros)
    for m in c.code_matches(r"\b([A-Z][A-Z0-9_]+)\b"):
        name = m.group(1)
        if name not in names:
            continue
        prefix = name.rsplit("_", 1)[0]
        siblings = sorted(n for n in names if n != name and n.rsplit("_", 1)[0] == prefix)
        for sib in siblings[:3]:
            yield c.mutant("wrong_register_or_bit", m.start(), m.end(), sib, "wrong macro")


def set_clear_swap(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(r"\bsys_(set|clear)_bits\b"):
        other = "clear" if m.group(1) == "set" else "set"
        yield c.mutant("wrong_bit_operation", m.start(), m.end(), f"sys_{other}_bits", "set/clear swapped")
    for m in c.code_matches(r"(?<![|&])([|&])=(?!=)"):
        yield c.mutant(
            "wrong_bit_operation", m.start(), m.end(), ("&" if m.group(1) == "|" else "|") + "=", "compound bit op"
        )


def write_one_to_clear(c: _Ctx) -> Iterator[Mutant]:
    """sys_write32(FLAG, ICR) style clears become read-modify-write clears (wrong for W1C registers)."""
    for m in c.code_matches(r"sys_write32\(\s*([A-Za-z_][\w|() ]*?)\s*,\s*([^;]+?)\);"):
        val, addr = m.group(1), m.group(2)
        if re.search(r"(CLR|CLEAR|ICR|IFCR|INTCLR|EVENTS_|SR\b|STATUS)", addr + val):
            yield c.mutant(
                "w1c_misuse",
                m.start(),
                m.end(),
                f"sys_clear_bits({addr}, {val});",
                "write-1-to-clear done as read-modify-write",
            )


def logic_inversion(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(r"&&|\|\|"):
        yield c.mutant("logic_error", m.start(), m.end(), "||" if m.group() == "&&" else "&&", "logic operator")
    for m in c.code_matches(r"[!=]="):
        yield c.mutant("logic_error", m.start(), m.end(), "!=" if m.group() == "==" else "==", "equality inverted")
    for m in c.code_matches(r"!(?=[\s(]*[A-Za-z_(])(?!=)"):
        yield c.mutant("logic_error", m.start(), m.end(), "", "dropped negation")


def missing_critical_section(c: _Ctx) -> Iterator[Mutant]:
    for lk in c.code_matches(
        r"^[ \t]*(?:unsigned(?: int)?|uint32_t|int)\s+(\w+)\s*=\s*irq_lock\(\)\s*;[ \t]*\n", re.M
    ):
        fn_end = re.compile(r"^\}", re.M).search(c.src, lk.end())
        stop = fn_end.start() if fn_end else len(c.src)
        unlock = re.compile(rf"^[ \t]*irq_unlock\(\s*{lk.group(1)}\s*\)\s*;[ \t]*\n", re.M)
        body = c.src[lk.end() : stop]
        if not unlock.search(body):
            continue
        out = c.src[: lk.start()] + unlock.sub("", body) + c.src[stop:]
        yield Mutant(
            "missing_critical_section",
            "removed irq_lock/irq_unlock around a shared-state update",
            _line_of(c.src, lk.start()),
            out,
        )


def timer_wraparound(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(
        r"\(\s*(\w+\(\))\s*-\s*(\w+)\s*\)\s*(>=|>)\s*(\w+)|(\w+\(\))\s*-\s*(\w+)\s*(>=|>)\s*(\w+)"
    ):
        g = m.groups()
        now, start, op, limit = g[0:4] if g[0] else g[4:8]
        yield c.mutant(
            "timer_wraparound", m.start(), m.end(), f"{now} {op} {start} + {limit}", "elapsed-time check not wrap-safe"
        )


def narrowing(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(r"^([ \t]+)(uint32_t|uint16_t|size_t|int32_t)(\s+\w+\s*=)", re.M):
        ty = m.group(2)
        for new in {
            "uint32_t": ("uint8_t", "int16_t"),
            "uint16_t": ("uint8_t", "int8_t"),
            "size_t": ("uint8_t",),
            "int32_t": ("int8_t", "uint32_t"),
        }[ty]:
            yield c.mutant("integer_width_or_sign", m.start(2), m.end(2), new, "local variable type")


def swapped_write_args(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(r"sys_write32\(\s*([^,;]+?)\s*,\s*([^;]+?)\s*\);"):
        yield c.mutant(
            "wrong_argument_order",
            m.start(),
            m.end(),
            f"sys_write32({m.group(2)}, {m.group(1)});",
            "value and address swapped",
        )


_DECLARATION = re.compile(
    r"^\s*(?:static\s+)?(?:const\s+)?(?:volatile\s+)?(?:unsigned|signed|int|char|bool|"
    r"size_t|\w+_t|struct\s+\w+)\b[\s*]+\w+"
)


def _statements(c: _Ctx) -> list[re.Match]:
    """Single-line statements inside function bodies, declarations excluded (removing one rarely compiles)."""
    out = []
    for m in c.code_matches(
        r"^[ \t]+(?![ \t])(?!return\b|break\b|continue\b|case\b|default\b|else\b)[^\n{}]*;[ \t]*$", re.M
    ):
        depth = c.src.count("{", 0, m.start()) - c.src.count("}", 0, m.start())
        if depth >= 1 and not _DECLARATION.match(m.group()):
            out.append(m)
    return out


def dropped_statement(c: _Ctx) -> Iterator[Mutant]:
    for m in _statements(c):
        text = m.group().strip()
        cls = "missing_step"
        if re.search(r"=\s*0[uU]?\s*;|init", text + _enclosing_function(c.src, m.start())):
            cls = "uninitialized_state"
        if text.startswith("if"):
            cls = "missing_check"
        yield Mutant(
            cls, f"removed statement `{text}`", _line_of(c.src, m.start()), c.src[: m.start()] + c.src[m.end() :]
        )


def swapped_statements(c: _Ctx) -> Iterator[Mutant]:
    stmts = _statements(c)
    for a, b in pairwise(stmts):
        between = c.src[a.end() : b.start()]
        if between.strip() or not (re.search(r"sys_|irq_", a.group()) or re.search(r"sys_|irq_", b.group())):
            continue
        out = c.src[: a.start()] + b.group() + between + a.group() + c.src[b.end() :]
        yield Mutant(
            "wrong_order", f"swapped `{a.group().strip()}` and `{b.group().strip()}`", _line_of(c.src, a.start()), out
        )


def dropped_guard(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(
        r"^[ \t]+if\s*\([^\n]*\)\s*(?:return[^;\n]*|break|continue|\w+\s*(?:\+\+|--|=)[^;\n]*);"
        r"[ \t]*\n",
        re.M,
    ):
        yield Mutant(
            "missing_check",
            f"removed guard `{m.group().strip()}`",
            _line_of(c.src, m.start()),
            c.src[: m.start()] + c.src[m.end() :],
        )


def wrong_return(c: _Ctx) -> Iterator[Mutant]:
    for m in c.code_matches(r"\breturn\s+(-\d+|0)\s*;"):
        new = "0" if m.group(1) != "0" else "-1"
        yield c.mutant("wrong_error_handling", m.start(1), m.end(1), new, "return value")


def _enclosing_function(src: str, pos: int) -> str:
    heads = list(re.finditer(r"^\w[^\n;]*\b(\w+)\s*\([^;{]*\)\s*\{", src[:pos], flags=re.M))
    return heads[-1].group(1) if heads else ""


MUTATORS = (
    relational_boundary,
    arithmetic_off_by_one,
    shift_amount,
    mask_errors,
    wrong_macro,
    set_clear_swap,
    write_one_to_clear,
    logic_inversion,
    missing_critical_section,
    timer_wraparound,
    narrowing,
    swapped_write_args,
    dropped_statement,
    swapped_statements,
    dropped_guard,
    wrong_return,
)


def all_mutants(driver_c: str, periph_h: str) -> list[Mutant]:
    c = _Ctx(driver_c, periph_h)
    seen, out = {c_key(driver_c)}, []
    for mut in MUTATORS:
        for m in mut(c):
            if m.key not in seen:
                seen.add(m.key)
                out.append(m)
    return out


def c_key(src: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", "", src).encode()).hexdigest()


def sample_mutants(driver_c: str, periph_h: str, k: int, rng: random.Random) -> list[Mutant]:
    """Up to k mutants, spread across bug classes rather than dominated by the most prolific mutator."""
    by_class: dict[str, list[Mutant]] = {}
    for m in all_mutants(driver_c, periph_h):
        by_class.setdefault(m.bug_class, []).append(m)
    for v in by_class.values():
        rng.shuffle(v)
    out: list[Mutant] = []
    classes = sorted(by_class)
    rng.shuffle(classes)
    while len(out) < k and any(by_class.values()):
        for cls in classes:
            if by_class[cls] and len(out) < k:
                out.append(by_class[cls].pop())
    return out
