"""T4 items: configure peripheral registers from a requirement and a datasheet excerpt (Stage D).

Each generator returns a RegItem whose answer is computed exactly from the excerpt's rules, plus a short worked
solution used as the SFT target. Answers are dicts of register name -> integer, graded by exact match.
"""

import dataclasses
import random
from collections.abc import Callable


@dataclasses.dataclass
class RegItem:
    family: str
    vendor: str
    datasheet: str
    request: str
    answer: dict[str, int]
    work: str  # worked solution

    def prompt(self) -> str:
        regs = ", ".join(self.answer)
        return (
            f"Datasheet excerpt ({self.vendor}):\n{self.datasheet.strip()}\n\nRequirement:\n{self.request.strip()}"
            f"\n\nGive the value of each register: {regs}. Registers not mentioned in the requirement keep their "
            "reset value 0 in every field you do not set."
        )

    def target(self) -> str:
        body = ", ".join(f'"{k}": "0x{v:08X}"' for k, v in self.answer.items())
        return f"<reasoning>\n{self.work.strip()}\n</reasoning>\n<answer>{{{body}}}</answer>"


def _hex_steps(n: int) -> str:
    """Decimal to hex nibble by nibble, e.g. 10000 = 2*4096 + 7*256 + 1*16 + 0 = 0x2710."""
    if n < 16:
        return f"{n} = 0x{n:X}"
    digits, terms, place = f"{n:X}", [], 16 ** (len(f"{n:X}") - 1)
    for d in digits:
        terms.append(f"{int(d, 16)}*{place}" if place > 1 else f"{int(d, 16)}")
        place //= 16
    return f"{n} = {' + '.join(terms)} = 0x{n:X}"


def _round_div(a: int, b: int) -> int:
    return (2 * a + b) // (2 * b)


def _div_steps(a: int, b: int, rounding: str = "floor") -> str:
    """Integer division spelled out as quotient and remainder, e.g. 48000000 / 740 = 64864 r 640 -> round up 64865."""
    q, r = divmod(a, b)
    if rounding == "floor":
        return f"{a} // {b} = {q} (remainder {r})"
    up = 2 * r >= b
    return f"{a} / {b} = {q} r {r}; 2*{r} {'>=' if up else '<'} {b} -> round {'up' if up else 'down'} = {q + int(up)}"


def _compose(name: str, terms: list[tuple[str, int, int]]) -> str:
    """A register built field by field: each (label, value, shift) shown shifted into place in hex, then OR-ed."""

    def placed(label: str, v: int, s: int) -> str:
        if not s:
            return f"{label}={v}=0x{v:X}"
        if s < 4 or s % 4 == 0:
            return f"{label}={v}<<{s}=0x{v << s:X}"
        # Split the shift: a small multiply by 2^(s%4), then whole hex digits (appended zeros).
        return f"{label}={v}<<{s} = 0x{v << (s % 4):X}<<{s - s % 4} = 0x{v << s:X}"

    parts = [placed(label, v, s) for label, v, s in terms if v]
    total = 0
    for _, v, s in terms:
        total |= v << s
    if not parts:
        return f"{name} = 0"
    tail = f" -> {' | '.join(f'0x{v << s:X}' for _, v, s in terms if v)} = 0x{total:X}" if len(parts) > 1 else ""
    return f"{name}: {', '.join(parts)}{tail}"


def _smallest_fit(param: str, chosen: int, lowest: int, value_at: Callable[[int], int], limit: int, what: str) -> str:
    """Why `chosen` is the smallest setting whose `what` is <= limit: the setting below overflows, `chosen` fits."""
    fit = f"{param} = {chosen}: {what} = {value_at(chosen)} <= {limit}, fits"
    if chosen == lowest:
        return f"{fit} (lowest allowed {param})"
    return f"{param} = {chosen - 1}: {what} = {value_at(chosen - 1)} > {limit}, too big; {fit}"


def stm32_usart(rng: random.Random) -> RegItem:
    clk = rng.choice([8_000_000, 16_000_000, 24_000_000, 36_000_000, 42_000_000, 48_000_000, 72_000_000, 84_000_000])
    baud = rng.choice([4800, 9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600])
    over8 = rng.random() < 0.35
    while (clk * (2 if over8 else 1)) // baud < 16:
        baud //= 2
    nine = rng.random() < 0.2
    parity = rng.choice(["none", "none", "even", "odd"])
    stop = rng.choice(["1", "1", "2", "0.5", "1.5"])
    rx_irq = rng.random() < 0.5
    if over8:
        div = _round_div(2 * clk, baud)
        brr = (div & 0xFFF0) | ((div & 0xF) >> 1)
        brr_work = (
            f"OVER8=1: D = round(2*{clk}/{baud}): {_div_steps(2 * clk, baud, 'round')}; "
            f"{_hex_steps(div)}\nBRR[15:4] = D[15:4] = 0x{div & 0xFFF0:X}, BRR[2:0] = {div & 0xF} >> 1 = "
            f"{(div & 0xF) >> 1}, BRR[3] = 0 -> BRR = 0x{brr:X}"
        )
    else:
        brr = _round_div(clk, baud)
        brr_work = f"OVER8=0: BRR = round({clk}/{baud}): {_div_steps(clk, baud, 'round')}; {_hex_steps(brr)}"
    cr1_terms = [
        ("OVER8", int(over8), 15),
        ("UE", 1, 13),
        ("M", int(nine), 12),
        ("PCE", int(parity != "none"), 10),
        ("PS", int(parity == "odd"), 9),
        ("RXNEIE", int(rx_irq), 5),
        ("TE", 1, 3),
        ("RE", 1, 2),
    ]
    cr1 = sum(v << s for _, v, s in cr1_terms)
    stop_code = {"1": 0, "0.5": 1, "2": 2, "1.5": 3}[stop]
    cr2 = stop_code << 12
    data_bits = "9" if nine else "8"
    frame = f"{data_bits} data bits (including the parity bit if any), parity {parity}, {stop} stop bits"
    return RegItem(
        "uart",
        "STM32F4 USART",
        """BRR: oversampling by 16 (OVER8=0): BRR = round(fCK / baud), the 16-bit result written as is.
Oversampling by 8 (OVER8=1): D = round(2 * fCK / baud); BRR[15:4] = D[15:4], BRR[3] = 0, BRR[2:0] = D[3:0] >> 1.
CR1: OVER8 bit 15, UE bit 13, M bit 12 (1 = 9 data bits), PCE bit 10, PS bit 9 (1 = odd), RXNEIE bit 5,
TE bit 3, RE bit 2.
CR2: STOP[13:12]: 00 = 1, 01 = 0.5, 10 = 2, 11 = 1.5 stop bits.""",
        f"fCK = {clk} Hz. {baud} baud, oversampling by {'8' if over8 else '16'}, {frame}. Enable the USART, "
        f"transmitter and receiver{', and the RX-not-empty interrupt' if rx_irq else ''}.",
        {"BRR": brr, "CR1": cr1, "CR2": cr2},
        f"{brr_work}\n{_compose('CR1', cr1_terms)}\n{stop} stop bits -> STOP = {stop_code:02b}; "
        f"{_compose('CR2', [('STOP', stop_code, 12)])}",
    )


def stm32_timer_pwm(rng: random.Random) -> RegItem:
    clk = rng.choice([16_000_000, 48_000_000, 72_000_000, 84_000_000, 168_000_000])
    freq = rng.choice([1, 2, 10, 50, 100, 400, 1000, 2000, 20000, 25000, 40000])
    duty = rng.choice([0, 5, 10, 12.5, 25, 33, 50, 75, 90, 100])
    ch = rng.randint(1, 4)
    psc = 0
    while _round_div(clk, (psc + 1) * freq) - 1 > 0xFFFF:
        psc += 1
    arr = _round_div(clk, (psc + 1) * freq) - 1
    ccr = _round_div(int(duty * 10) * (arr + 1), 1000)
    off = 8 if ch % 2 == 0 else 0
    ccmr_name = "CCMR1" if ch <= 2 else "CCMR2"
    ccmr_terms = [(f"OC{ch}M", 6, 4 + off), (f"OC{ch}PE", 1, 3 + off)]
    ccmr = sum(v << s for _, v, s in ccmr_terms)
    ccer = 1 << (4 * (ch - 1))

    def arr_at(p: int) -> int:
        return _round_div(clk, (p + 1) * freq) - 1

    return RegItem(
        "timer_pwm",
        "STM32 general-purpose timer",
        """Counter clock = fTIM / (PSC + 1). PWM period = (ARR + 1) counter ticks; duty = CCRx / (ARR + 1).
Choose the smallest PSC for which ARR = round(fTIM / ((PSC + 1) * fPWM)) - 1 fits in 16 bits.
CCRx = round(duty * (ARR + 1)).
CCMR1 configures channels 1 (bits 7:0) and 2 (bits 15:8); CCMR2 channels 3 and 4 the same way. In each byte:
OCxM bits 6:4 (110 = PWM mode 1), OCxPE bit 3 (preload enable).
CCER: CCxE (output enable) at bit 4*(x-1).""",
        f"fTIM = {clk} Hz. PWM on channel {ch}, {freq} Hz, {duty}% duty, PWM mode 1 with preload, output enabled.",
        {"PSC": psc, "ARR": arr, f"CCR{ch}": ccr, ccmr_name: ccmr, "CCER": ccer},
        f"Ticks per period = {clk}/{freq} = {clk / freq:g}; / 65536 = {clk / freq / 65536:.2f}, so PSC + 1 is about "
        f"{max(1, -(-clk // (freq * 65536)))}\n"
        f"{_smallest_fit('PSC', psc, 0, arr_at, 0xFFFF, 'ARR')}\n"
        f"ARR = round({clk}/({psc + 1}*{freq})) - 1: {_div_steps(clk, (psc + 1) * freq, 'round')}; minus 1 = {arr}\n"
        f"CCR{ch} = round({duty}% * {arr + 1}) = round({duty * (arr + 1) / 100:g}) = {ccr}\n"
        f"{_hex_steps(psc)}; {_hex_steps(arr)}; {_hex_steps(ccr)}\n"
        f"{_compose(ccmr_name, ccmr_terms)}\n{_compose('CCER', [(f'CC{ch}E', 1, 4 * (ch - 1))])}",
    )


def stm32_gpio(rng: random.Random) -> RegItem:
    pins = rng.sample(range(16), rng.randint(2, 4))
    terms: dict[str, list[tuple[str, int, int]]] = {
        r: [] for r in ("MODER", "OTYPER", "OSPEEDR", "PUPDR", "AFRL", "AFRH")
    }
    lines, work = [], []
    for p in sorted(pins):
        kind = rng.choice(["output", "input", "af", "analog"])
        if kind == "output":
            od = rng.random() < 0.3
            speed = rng.randint(0, 3)
            terms["MODER"].append((f"PA{p}", 1, 2 * p))
            terms["OTYPER"].append((f"PA{p}", int(od), p))
            terms["OSPEEDR"].append((f"PA{p}", speed, 2 * p))
            lines.append(f"PA{p}: output, {'open-drain' if od else 'push-pull'}, speed {speed}")
            work.append(f"PA{p}: MODER=01, OT={int(od)}, OSPEED={speed:02b}, all at pin offset {p}")
        elif kind == "input":
            pull = rng.choice(["none", "pull-up", "pull-down"])
            code = {"none": 0, "pull-up": 1, "pull-down": 2}[pull]
            terms["PUPDR"].append((f"PA{p}", code, 2 * p))
            lines.append(f"PA{p}: input, {pull}")
            work.append(f"PA{p}: MODER=00, PUPD={code:02b}")
        elif kind == "af":
            af = rng.randint(1, 15)
            terms["MODER"].append((f"PA{p}", 2, 2 * p))
            terms["OSPEEDR"].append((f"PA{p}", 3, 2 * p))
            terms["AFRL" if p < 8 else "AFRH"].append((f"PA{p}", af, 4 * (p % 8)))
            lines.append(f"PA{p}: alternate function AF{af}, very high speed, push-pull")
            work.append(f"PA{p}: MODER=10, OSPEED=11, AFR{'L' if p < 8 else 'H'} nibble {p % 8} = {af}")
        else:
            terms["MODER"].append((f"PA{p}", 3, 2 * p))
            lines.append(f"PA{p}: analog")
            work.append(f"PA{p}: MODER=11")
    regs = {name: sum(v << s for _, v, s in ts) for name, ts in terms.items()}
    return RegItem(
        "gpio",
        "STM32 GPIO",
        """MODER: 2 bits per pin y at [2y+1:2y]: 00 input, 01 output, 10 alternate function, 11 analog.
OTYPER: 1 bit per pin: 0 push-pull, 1 open-drain. OSPEEDR: 2 bits per pin, 00 low .. 11 very high.
PUPDR: 2 bits per pin: 00 none, 01 pull-up, 10 pull-down.
AFRL: 4 bits per pin for pins 0-7 at [4y+3:4y]; AFRH: pins 8-15 at [4(y-8)+3:4(y-8)].""",
        "Port A, all other pins at reset (input, no pull, all fields 0):\n" + "\n".join(lines),
        regs,
        "\n".join(work) + "\n" + "\n".join(_compose(name, ts) for name, ts in terms.items()),
    )


def stm32_adc_sequence(rng: random.Random) -> RegItem:
    n = rng.randint(1, 6)
    chans = [rng.randint(0, 18) for _ in range(n)]
    smp = {c: rng.randint(0, 7) for c in set(chans)}
    terms: dict[str, list[tuple[str, int, int]]] = {
        "SQR1": [("L", n - 1, 20)],
        "SQR2": [],
        "SQR3": [],
        "SMPR1": [],
        "SMPR2": [],
    }
    for i, c in enumerate(chans):
        terms["SQR3" if i < 6 else "SQR2"].append((f"SQ{i + 1}", c, 5 * (i % 6)))
    for c, s in sorted(smp.items()):
        terms["SMPR1" if c >= 10 else "SMPR2"].append((f"SMP{c}", s, 3 * (c % 10)))
    regs = {name: sum(v << s for _, v, s in ts) for name, ts in terms.items()}
    cycles = [3, 15, 28, 56, 84, 112, 144, 480]
    desc = ", ".join(f"channel {c}" for c in chans)
    samp = "; ".join(f"channel {c}: {cycles[s]} cycles" for c, s in sorted(smp.items()))
    return RegItem(
        "adc",
        "STM32F4 ADC",
        """SQR1: L[23:20] = number of conversions - 1. SQR3 holds conversions 1-6, SQR2 conversions 7-12: conversion k
(1-based) in its register at bits [5j+4:5j], j = (k-1) mod 6, value = channel number.
SMPR2: channels 0-9, 3 bits each at [3c+2:3c]. SMPR1: channels 10-18 at [3(c-10)+2:3(c-10)].
Sample time codes: 000=3, 001=15, 010=28, 011=56, 100=84, 101=112, 110=144, 111=480 cycles.""",
        f"Regular sequence, in order: {desc}. Sampling times: {samp}.",
        regs,
        f"L = {n} - 1 = {n - 1}; sequence slots: "
        + ", ".join(f"SQ{i + 1}={c}" for i, c in enumerate(chans))
        + "\n"
        + "; ".join(f"ch{c} SMP={s:03b} ({cycles[s]} cycles)" for c, s in sorted(smp.items()))
        + "\n"
        + "\n".join(_compose(name, ts) for name, ts in terms.items()),
    )


def stm32_spi(rng: random.Random) -> RegItem:
    pclk = rng.choice([16_000_000, 42_000_000, 50_000_000, 84_000_000, 100_000_000])
    fmax = rng.choice([400_000, 1_000_000, 2_000_000, 8_000_000, 10_000_000, 20_000_000, 25_000_000])
    mode = rng.randint(0, 3)
    lsb = rng.random() < 0.2
    dff16 = rng.random() < 0.3
    br = next((b for b in range(8) if pclk >> (b + 1) <= fmax), 7)
    cr1_terms = [
        ("DFF", int(dff16), 11),
        ("SSM", 1, 9),
        ("SSI", 1, 8),
        ("LSBFIRST", int(lsb), 7),
        ("SPE", 1, 6),
        ("BR", br, 3),
        ("MSTR", 1, 2),
        ("CPOL", mode >> 1, 1),
        ("CPHA", mode & 1, 0),
    ]
    cr1 = sum(v << s for _, v, s in cr1_terms)
    if pclk >> (br + 1) <= fmax:
        br_work = _smallest_fit("BR", br, 0, lambda b: pclk >> (b + 1), fmax, f"SCK = {pclk}/2^(BR+1)")
    else:
        br_work = f"even BR = 7 gives SCK = {pclk >> 8} > {fmax}, so BR = 7"
    return RegItem(
        "spi",
        "STM32 SPI",
        """CR1: CPHA bit 0, CPOL bit 1, MSTR bit 2, BR[5:3] (fSCK = fPCLK / 2^(BR+1)), SPE bit 6, LSBFIRST bit 7,
SSI bit 8, SSM bit 9, DFF bit 11 (1 = 16-bit frames). SPI mode m: CPOL = m >> 1, CPHA = m & 1.
Pick the smallest BR whose SCK does not exceed the device maximum (BR = 7 if none does).""",
        f"fPCLK = {pclk} Hz. Master, software slave management (SSM=1, SSI=1), SPI mode {mode}, "
        f"{'16' if dff16 else '8'}-bit frames, {'LSB' if lsb else 'MSB'} first, device max SCK {fmax} Hz, "
        "enabled.",
        {"CR1": cr1},
        f"{br_work}\nmode {mode}: CPOL = {mode} >> 1 = {mode >> 1}, CPHA = {mode} & 1 = {mode & 1}\n"
        f"{_compose('CR1', cr1_terms)}",
    )


def nrf_uarte(rng: random.Random) -> RegItem:
    baud = rng.choice([1200, 2400, 9600, 14400, 19200, 38400, 57600, 115200, 230400, 460800, 921600, 1000000])
    raw = (baud * (1 << 32) + 8_000_000) // 16_000_000
    val = ((raw + 0x800) & 0xFFFFF000) & 0xFFFFFFFF
    hwfc = rng.random() < 0.3
    parity = rng.random() < 0.3
    stop2 = rng.random() < 0.2
    config_terms = [("STOP", int(stop2), 4), ("PARITY", 7 * int(parity), 1), ("HWFC", int(hwfc), 0)]
    config = sum(v << s for _, v, s in config_terms)
    tx_pin, rx_pin = rng.sample(range(32), 2)
    port = rng.randint(0, 1)
    psel_tx = tx_pin | (port << 5)
    psel_rx = rx_pin | (port << 5)
    return RegItem(
        "uart",
        "nRF52840 UARTE",
        """BAUDRATE = (round(baud * 2^32 / 16000000) + 0x800) & 0xFFFFF000.
CONFIG: HWFC bit 0, PARITY bits 3:1 (000 excluded, 111 included even parity), STOP bit 4 (1 = two stop bits).
PSEL.TXD / PSEL.RXD: PIN bits 4:0, PORT bit 5, CONNECT bit 31 (0 = connected).
ENABLE: 8 = UARTE enabled.""",
        f"{baud} baud, {'hardware flow control' if hwfc else 'no flow control'}, "
        f"{'even parity' if parity else 'no parity'}, {'2' if stop2 else '1'} stop bit(s). TXD on P{port}.{tx_pin:02d}, "
        f"RXD on P{port}.{rx_pin:02d}, both connected. Enable the UARTE.",
        {"BAUDRATE": val, "CONFIG": config, "PSEL_TXD": psel_tx, "PSEL_RXD": psel_rx, "ENABLE": 8},
        f"2^32/16000000 = 268.435456, so round({baud}*2^32/16000000) = round({baud * 268.435456:.3f}) = {raw}; "
        f"{_hex_steps(raw)}\n0x{raw:X} + 0x800 = 0x{raw + 0x800:X}; clear the low 12 bits -> 0x{val:08X}\n"
        f"{_compose('CONFIG', config_terms)}\n{_compose('PSEL_TXD', [('PIN', tx_pin, 0), ('PORT', port, 5)])}\n"
        f"{_compose('PSEL_RXD', [('PIN', rx_pin, 0), ('PORT', port, 5)])}\nENABLE = 8 = 0x8",
    )


def rp2040_uart(rng: random.Random) -> RegItem:
    clk = rng.choice([48_000_000, 125_000_000, 133_000_000, 100_000_000])
    baud = rng.choice([300, 1200, 9600, 19200, 115200, 230400, 460800, 921600, 3000000])
    div = 8 * clk // baud
    ibrd = div >> 7
    if ibrd == 0:
        ibrd, fbrd = 1, 0
    elif ibrd >= 65535:
        ibrd, fbrd = 65535, 0
    else:
        fbrd = ((div & 0x7F) + 1) // 2
    bits = rng.choice([5, 6, 7, 8, 8, 8])
    parity = rng.choice(["none", "none", "even", "odd"])
    stop2 = rng.random() < 0.2
    fifo = rng.random() < 0.7
    lcr_terms = [
        ("WLEN", bits - 5, 5),
        ("FEN", int(fifo), 4),
        ("STP2", int(stop2), 3),
        ("EPS", int(parity == "even"), 2),
        ("PEN", int(parity != "none"), 1),
    ]
    lcr = sum(v << s for _, v, s in lcr_terms)
    cr_terms = [("RXE", 1, 9), ("TXE", 1, 8), ("UARTEN", 1, 0)]
    cr = sum(v << s for _, v, s in cr_terms)
    return RegItem(
        "uart",
        "RP2040 PL011 UART",
        """baud_div = (8 * clk_peri) // baud (integer division). IBRD = baud_div >> 7. If IBRD == 0: IBRD = 1, FBRD = 0.
If IBRD >= 65535: IBRD = 65535, FBRD = 0. Otherwise FBRD = ((baud_div & 0x7F) + 1) >> 1.
UARTLCR_H: WLEN bits 6:5 (00 = 5 bits .. 11 = 8 bits), FEN bit 4 (FIFOs), STP2 bit 3, EPS bit 2 (1 = even),
PEN bit 1 (parity enable). UARTCR: UARTEN bit 0, TXE bit 8, RXE bit 9.""",
        f"clk_peri = {clk} Hz. {baud} baud, {bits} data bits, parity {parity}, {'2' if stop2 else '1'} stop bit(s), "
        f"FIFOs {'enabled' if fifo else 'disabled'}. Enable UART, TX and RX.",
        {"UARTIBRD": ibrd, "UARTFBRD": fbrd, "UARTLCR_H": lcr, "UARTCR": cr},
        f"baud_div = {_div_steps(8 * clk, baud)}\nIBRD = baud_div >> 7 = {_div_steps(div, 128)}"
        + (
            f" -> clamped to {ibrd}, FBRD = 0"
            if ibrd != div >> 7 or div >> 7 == 0
            else f"; FBRD = ({div & 0x7F} + 1) >> 1 = {fbrd}"
        )
        + f"\n{_hex_steps(ibrd)}; {_hex_steps(fbrd)}\n{_compose('UARTLCR_H', lcr_terms)}\n{_compose('UARTCR', cr_terms)}",
    )


def rp2040_pwm(rng: random.Random) -> RegItem:
    clk = rng.choice([125_000_000, 133_000_000, 48_000_000])
    freq = rng.choice([50, 100, 1000, 5000, 20000, 25000, 100000])
    duty = rng.choice([0, 10, 25, 50, 75, 100])
    chan = rng.choice(["A", "B"])
    phase = rng.random() < 0.25
    mult = 2 if phase else 1
    div16 = 16
    while clk * 16 // (div16 * freq * mult) - 1 > 0xFFFF:
        div16 += 1
    top = clk * 16 // (div16 * freq * mult) - 1
    level = _round_div(duty * (top + 1), 100)
    cc = level << (16 if chan == "B" else 0)
    csr = 1 | (int(phase) << 1)

    def top_at(d: int) -> int:
        return clk * 16 // (d * freq * mult) - 1

    return RegItem(
        "timer_pwm",
        "RP2040 PWM slice",
        """Period in counter ticks = (TOP + 1), times 2 when phase-correct (CSR.PH_CORRECT bit 1).
DIV is 8.4 fixed point (INT bits 11:4, FRAC bits 3:0): fcount = fsys * 16 / DIV.
Choose the smallest DIV (DIV >= 16, i.e. 1.0) for which TOP = fsys*16 // (DIV * fPWM * (2 if phase-correct else 1))
- 1 fits in 16 bits. CC: channel A level bits 15:0, channel B bits 31:16; level = round(duty * (TOP + 1)).
CSR: EN bit 0, PH_CORRECT bit 1.""",
        f"fsys = {clk} Hz. {freq} Hz, {duty}% duty on channel {chan}, "
        f"{'phase-correct' if phase else 'trailing-edge'} mode, slice enabled.",
        {"DIV": div16, "TOP": top, "CC": cc, "CSR": csr},
        f"{_smallest_fit('DIV', div16, 16, top_at, 0xFFFF, 'TOP')}\n"
        f"TOP = {clk}*16 // ({div16}*{freq}*{mult}) - 1: {_div_steps(clk * 16, div16 * freq * mult)}; minus 1 = {top}\n"
        f"level = round({duty}% * {top + 1}) = round({duty * (top + 1) / 100:g}) = {level}\n"
        f"{_hex_steps(div16)}; {_hex_steps(top)}\n"
        f"{_compose('CC', [(chan, level, 16 if chan == 'B' else 0)])}\n"
        f"{_compose('CSR', [('PH_CORRECT', int(phase), 1), ('EN', 1, 0)])}",
    )


def esp32_uart(rng: random.Random) -> RegItem:
    clk = rng.choice([80_000_000, 40_000_000])
    baud = rng.choice([9600, 19200, 74880, 115200, 230400, 460800, 921600, 1500000])
    div = (clk << 4) // baud
    clkdiv = (div >> 4) | ((div & 0xF) << 20)
    bits = rng.choice([5, 6, 7, 8, 8])
    parity = rng.choice(["none", "even", "odd"])
    stop = rng.choice([1, 2])
    conf0_terms = [
        ("STOP_BIT_NUM", {1: 1, 2: 3}[stop], 4),
        ("BIT_NUM", bits - 5, 2),
        ("PARITY_EN", int(parity != "none"), 1),
        ("PARITY", int(parity == "odd"), 0),
    ]
    conf0 = sum(v << s for _, v, s in conf0_terms)
    return RegItem(
        "uart",
        "ESP32 UART",
        """UART_CLKDIV_REG: CLKDIV bits 19:0 (integer part), CLKDIV_FRAG bits 23:20 (sixteenths):
d = (APB_CLK * 16) // baud; CLKDIV = d >> 4; FRAG = d & 0xF.
UART_CONF0_REG: PARITY bit 0 (1 = odd), PARITY_EN bit 1, BIT_NUM bits 3:2 (0 = 5 bits .. 3 = 8 bits),
STOP_BIT_NUM bits 5:4 (1 = 1 bit, 2 = 1.5 bits, 3 = 2 bits).""",
        f"APB_CLK = {clk} Hz. {baud} baud, {bits} data bits, parity {parity}, {stop} stop bit(s).",
        {"UART_CLKDIV": clkdiv, "UART_CONF0": conf0},
        f"d = {_div_steps(clk * 16, baud)}; {_hex_steps(div)}\nCLKDIV = d >> 4 = 0x{div >> 4:X}, FRAG = d & 0xF = "
        f"0x{div & 0xF:X}\n{_compose('UART_CLKDIV', [('FRAG', div & 0xF, 20), ('CLKDIV', div >> 4, 0)])}\n"
        f"{_compose('UART_CONF0', conf0_terms)}",
    )


def esp32_ledc(rng: random.Random) -> RegItem:
    clk = 80_000_000
    freq = rng.choice([50, 500, 1000, 5000, 10000, 20000])
    req = rng.choice([8, 10, 12, 13, 14, 16])
    res = req
    while (clk << 8) // (freq << res) < 256:
        res -= 1
    duty_pct = rng.choice([0, 10, 25, 50, 75])
    div = (clk << 8) // (freq << res)
    duty = (duty_pct * (1 << res) // 100) << 4
    timer_conf = res | (div << 5)
    return RegItem(
        "timer_pwm",
        "ESP32 LEDC (high-speed timer, APB clock)",
        """LEDC_HSTIMERx_CONF_REG: DUTY_RES bits 4:0 (counter width in bits), DIV_NUM bits 22:5, 10.8 fixed point:
DIV_NUM = (APB_CLK << 8) // (freq << DUTY_RES). The requested resolution is lowered by one bit at a time until
DIV_NUM >= 256 (a divider of at least 1.0).
LEDC_HSCHn_DUTY_REG: duty in bits 24:4 with 4 fractional bits below: DUTY = (pct * 2^DUTY_RES // 100) << 4.""",
        f"APB_CLK = {clk} Hz. {freq} Hz PWM, requested resolution {req} bits, {duty_pct}% duty.",
        {"LEDC_HSTIMER_CONF": timer_conf, "LEDC_HSCH_DUTY": duty},
        (
            ""
            if res == req
            else f"DUTY_RES = {res + 1}: DIV_NUM = {(clk << 8) // (freq << (res + 1))} < 256, too small; "
        )
        + f"DUTY_RES = {res}: DIV_NUM = ({clk}<<8) // ({freq}<<{res}) = {_div_steps(clk << 8, freq << res)}, >= 256\n"
        f"{_hex_steps(div)}\n{_compose('LEDC_HSTIMER_CONF', [('DIV_NUM', div, 5), ('DUTY_RES', res, 0)])}\n"
        f"{duty_pct}*2^{res} // 100 = {duty_pct * (1 << res)} // 100 = {duty >> 4}; "
        f"{_compose('LEDC_HSCH_DUTY', [('DUTY', duty >> 4, 4)])}",
    )


GENERATORS: dict[str, Callable[[random.Random], RegItem]] = {
    "stm32_usart": stm32_usart,
    "stm32_timer_pwm": stm32_timer_pwm,
    "stm32_gpio": stm32_gpio,
    "stm32_adc_sequence": stm32_adc_sequence,
    "stm32_spi": stm32_spi,
    "nrf_uarte": nrf_uarte,
    "rp2040_uart": rp2040_uart,
    "rp2040_pwm": rp2040_pwm,
    "esp32_uart": esp32_uart,
    "esp32_ledc": esp32_ledc,
}


def grade(answer: dict[str, int], predicted: dict) -> bool:
    """Exact match on every register; values may be ints or hex/decimal strings."""
    try:
        got = {k: (int(v, 0) if isinstance(v, str) else int(v)) for k, v in predicted.items()}
    except (TypeError, ValueError):
        return False
    return all(got.get(k) == v for k, v in answer.items())
