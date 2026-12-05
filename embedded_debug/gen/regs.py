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
        return (f"Datasheet excerpt ({self.vendor}):\n{self.datasheet.strip()}\n\nRequirement:\n{self.request.strip()}"
                f"\n\nGive the value of each register: {regs}. Registers not mentioned in the requirement keep their "
                "reset value 0 in every field you do not set.")

    def target(self) -> str:
        body = ", ".join(f'"{k}": "0x{v:08X}"' for k, v in self.answer.items())
        checks = "\n".join(_explain(k, v) for k, v in self.answer.items())
        return f"<reasoning>\n{self.work.strip()}\nCheck each register:\n{checks}\n</reasoning>\n<answer>{{{body}}}</answer>"


def _hex_steps(n: int) -> str:
    """Decimal to hex nibble by nibble, e.g. 10000 = 2*4096 + 7*256 + 1*16 + 0 = 0x2710."""
    if n < 16:
        return f"{n} = 0x{n:X}"
    digits, terms, place = f"{n:X}", [], 16 ** (len(f"{n:X}") - 1)
    for d in digits:
        terms.append(f"{int(d, 16)}*{place}" if place > 1 else f"{int(d, 16)}")
        place //= 16
    return f"{n} = {' + '.join(terms)} = 0x{n:X}"


def _bit_groups(v: int) -> list[tuple[int, int]]:
    groups, bit = [], 0
    while v >> bit:
        if (v >> bit) & 1:
            lo = bit
            while (v >> (bit + 1)) & 1:
                bit += 1
            groups.append((bit, lo))
        bit += 1
    return groups


def _explain(name: str, v: int) -> str:
    if v == 0:
        return f"{name} = 0"
    groups = _bit_groups(v)
    if len(groups) == 1 and groups[0][0] == groups[0][1]:
        return f"{name}: bit {groups[0][1]} = 0x{v:X}"
    parts = " | ".join(f"0x{((v >> lo) & ((1 << (hi - lo + 1)) - 1)) << lo:X}" for hi, lo in reversed(groups))
    dec = f"; {_hex_steps(v)}" if v < (1 << 20) else ""
    return f"{name} = {parts} = 0x{v:X}{dec}"


def _round_div(a: int, b: int) -> int:
    return (2 * a + b) // (2 * b)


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
        brr_work = (f"OVER8=1: USARTDIV*16 = round(2*{clk}/{baud}) = {div} = 0x{div:X}; BRR[15:4] = 0x{div >> 4:X}, "
                    f"BRR[2:0] = {div & 0xF} >> 1 = {(div & 0xF) >> 1}, BRR[3] = 0 -> BRR = 0x{brr:X}")
    else:
        brr = _round_div(clk, baud)
        brr_work = f"OVER8=0: BRR = round({clk}/{baud}) = {brr} = 0x{brr:X}"
    cr1 = (1 << 13) | (1 << 3) | (1 << 2)
    parts = ["UE(13)", "TE(3)", "RE(2)"]
    if over8:
        cr1 |= 1 << 15
        parts.append("OVER8(15)")
    if nine:
        cr1 |= 1 << 12
        parts.append("M(12)")
    if parity != "none":
        cr1 |= 1 << 10
        parts.append("PCE(10)")
        if parity == "odd":
            cr1 |= 1 << 9
            parts.append("PS(9)")
    if rx_irq:
        cr1 |= 1 << 5
        parts.append("RXNEIE(5)")
    stop_code = {"1": 0, "0.5": 1, "2": 2, "1.5": 3}[stop]
    cr2 = stop_code << 12
    data_bits = "9" if nine else "8"
    frame = f"{data_bits} data bits (including the parity bit if any), parity {parity}, {stop} stop bits"
    return RegItem(
        "uart", "STM32F4 USART",
        """BRR: oversampling by 16 (OVER8=0): BRR = round(fCK / baud), the 16-bit result written as is.
Oversampling by 8 (OVER8=1): D = round(2 * fCK / baud); BRR[15:4] = D[15:4], BRR[3] = 0, BRR[2:0] = D[3:0] >> 1.
CR1: OVER8 bit 15, UE bit 13, M bit 12 (1 = 9 data bits), PCE bit 10, PS bit 9 (1 = odd), RXNEIE bit 5,
TE bit 3, RE bit 2.
CR2: STOP[13:12]: 00 = 1, 01 = 0.5, 10 = 2, 11 = 1.5 stop bits.""",
        f"fCK = {clk} Hz. {baud} baud, oversampling by {'8' if over8 else '16'}, {frame}. Enable the USART, "
        f"transmitter and receiver{', and the RX-not-empty interrupt' if rx_irq else ''}.",
        {"BRR": brr, "CR1": cr1, "CR2": cr2},
        f"{brr_work}\nCR1 = {' | '.join(parts)} = 0x{cr1:X}\nCR2: {stop} stop bits -> STOP = {stop_code:02b} "
        f"-> 0x{cr2:X}",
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
    ccr = round(duty * (arr + 1) / 100)
    ccmr_field = (6 << 4) | (1 << 3)  # OCxM=110 PWM mode 1, OCxPE
    ccmr_name = "CCMR1" if ch <= 2 else "CCMR2"
    ccmr = ccmr_field << (8 if ch % 2 == 0 else 0)
    ccer = 1 << (4 * (ch - 1))
    return RegItem(
        "timer_pwm", "STM32 general-purpose timer",
        """Counter clock = fTIM / (PSC + 1). PWM period = (ARR + 1) counter ticks; duty = CCRx / (ARR + 1).
Choose the smallest PSC for which ARR = round(fTIM / ((PSC + 1) * fPWM)) - 1 fits in 16 bits.
CCRx = round(duty * (ARR + 1)).
CCMR1 configures channels 1 (bits 7:0) and 2 (bits 15:8); CCMR2 channels 3 and 4 the same way. In each byte:
OCxM bits 6:4 (110 = PWM mode 1), OCxPE bit 3 (preload enable).
CCER: CCxE (output enable) at bit 4*(x-1).""",
        f"fTIM = {clk} Hz. PWM on channel {ch}, {freq} Hz, {duty}% duty, PWM mode 1 with preload, output enabled.",
        {"PSC": psc, "ARR": arr, f"CCR{ch}": ccr, ccmr_name: ccmr, "CCER": ccer},
        f"Smallest PSC with ARR <= 65535: PSC = {psc}; ARR = round({clk}/({psc + 1}*{freq})) - 1 = {arr}\n"
        f"CCR{ch} = round({duty}% * {arr + 1}) = {ccr}\n{ccmr_name}: OC{ch}M=110, OC{ch}PE=1 -> 0x{ccmr_field:02X} in "
        f"the {'high' if ch % 2 == 0 else 'low'} byte = 0x{ccmr:X}\nCCER: CC{ch}E at bit {4 * (ch - 1)} = 0x{ccer:X}",
    )


def stm32_gpio(rng: random.Random) -> RegItem:
    pins = rng.sample(range(16), rng.randint(2, 4))
    moder = otyper = ospeedr = pupdr = afrl = afrh = 0
    lines, work = [], []
    for p in sorted(pins):
        kind = rng.choice(["output", "input", "af", "analog"])
        if kind == "output":
            od = rng.random() < 0.3
            speed = rng.randint(0, 3)
            moder |= 1 << (2 * p)
            otyper |= int(od) << p
            ospeedr |= speed << (2 * p)
            lines.append(f"PA{p}: output, {'open-drain' if od else 'push-pull'}, speed {speed}")
            work.append(f"PA{p}: MODER=01 at bits {2 * p + 1}:{2 * p}, OT={int(od)}, OSPEED={speed:02b}")
        elif kind == "input":
            pull = rng.choice(["none", "pull-up", "pull-down"])
            code = {"none": 0, "pull-up": 1, "pull-down": 2}[pull]
            pupdr |= code << (2 * p)
            lines.append(f"PA{p}: input, {pull}")
            work.append(f"PA{p}: MODER=00, PUPD={code:02b} at bits {2 * p + 1}:{2 * p}")
        elif kind == "af":
            af = rng.randint(1, 15)
            moder |= 2 << (2 * p)
            ospeedr |= 3 << (2 * p)
            if p < 8:
                afrl |= af << (4 * p)
            else:
                afrh |= af << (4 * (p - 8))
            lines.append(f"PA{p}: alternate function AF{af}, very high speed, push-pull")
            work.append(f"PA{p}: MODER=10, OSPEED=11, AFR{'L' if p < 8 else 'H'}[{4 * (p % 8) + 3}:{4 * (p % 8)}]"
                        f"={af}")
        else:
            moder |= 3 << (2 * p)
            lines.append(f"PA{p}: analog")
            work.append(f"PA{p}: MODER=11")
    regs = {"MODER": moder, "OTYPER": otyper, "OSPEEDR": ospeedr, "PUPDR": pupdr, "AFRL": afrl, "AFRH": afrh}
    return RegItem(
        "gpio", "STM32 GPIO",
        """MODER: 2 bits per pin y at [2y+1:2y]: 00 input, 01 output, 10 alternate function, 11 analog.
OTYPER: 1 bit per pin: 0 push-pull, 1 open-drain. OSPEEDR: 2 bits per pin, 00 low .. 11 very high.
PUPDR: 2 bits per pin: 00 none, 01 pull-up, 10 pull-down.
AFRL: 4 bits per pin for pins 0-7 at [4y+3:4y]; AFRH: pins 8-15 at [4(y-8)+3:4(y-8)].""",
        "Port A, all other pins at reset (input, no pull, all fields 0):\n" + "\n".join(lines),
        regs,
        "\n".join(work) + "\n" + ", ".join(f"{k}=0x{v:08X}" for k, v in regs.items()),
    )


def stm32_adc_sequence(rng: random.Random) -> RegItem:
    n = rng.randint(1, 6)
    chans = [rng.randint(0, 18) for _ in range(n)]
    smp = {c: rng.randint(0, 7) for c in set(chans)}
    sqr1 = (n - 1) << 20
    sqr2 = sqr3 = smpr1 = smpr2 = 0
    for i, c in enumerate(chans):
        if i < 6:
            sqr3 |= c << (5 * i)
        elif i < 12:
            sqr2 |= c << (5 * (i - 6))
    for c, s in smp.items():
        if c >= 10:
            smpr1 |= s << (3 * (c - 10))
        else:
            smpr2 |= s << (3 * c)
    cycles = [3, 15, 28, 56, 84, 112, 144, 480]
    desc = ", ".join(f"channel {c}" for c in chans)
    samp = "; ".join(f"channel {c}: {cycles[s]} cycles" for c, s in sorted(smp.items()))
    return RegItem(
        "adc", "STM32F4 ADC",
        """SQR1: L[23:20] = number of conversions - 1. SQR3 holds conversions 1-6, SQR2 conversions 7-12: conversion k
(1-based) in its register at bits [5j+4:5j], j = (k-1) mod 6, value = channel number.
SMPR2: channels 0-9, 3 bits each at [3c+2:3c]. SMPR1: channels 10-18 at [3(c-10)+2:3(c-10)].
Sample time codes: 000=3, 001=15, 010=28, 011=56, 100=84, 101=112, 110=144, 111=480 cycles.""",
        f"Regular sequence, in order: {desc}. Sampling times: {samp}.",
        {"SQR1": sqr1, "SQR2": sqr2, "SQR3": sqr3, "SMPR1": smpr1, "SMPR2": smpr2},
        f"L = {n - 1}; sequence slots: " + ", ".join(f"SQ{i + 1}={c}" for i, c in enumerate(chans))
        + "\n" + "; ".join(f"ch{c} SMP={s:03b}" for c, s in sorted(smp.items()))
        + f"\nSQR1=0x{sqr1:X} SQR2=0x{sqr2:X} SQR3=0x{sqr3:X} SMPR1=0x{smpr1:X} SMPR2=0x{smpr2:X}",
    )


def stm32_spi(rng: random.Random) -> RegItem:
    pclk = rng.choice([16_000_000, 42_000_000, 50_000_000, 84_000_000, 100_000_000])
    fmax = rng.choice([400_000, 1_000_000, 2_000_000, 8_000_000, 10_000_000, 20_000_000, 25_000_000])
    mode = rng.randint(0, 3)
    lsb = rng.random() < 0.2
    dff16 = rng.random() < 0.3
    br = next((b for b in range(8) if pclk >> (b + 1) <= fmax), 7)
    cr1 = (1 << 2) | (1 << 6) | (1 << 9) | (1 << 8) | (br << 3) | (mode & 1) | ((mode >> 1) << 1)
    cr1 |= (int(lsb) << 7) | (int(dff16) << 11)
    return RegItem(
        "spi", "STM32 SPI",
        """CR1: CPHA bit 0, CPOL bit 1, MSTR bit 2, BR[5:3] (fSCK = fPCLK / 2^(BR+1)), SPE bit 6, LSBFIRST bit 7,
SSI bit 8, SSM bit 9, DFF bit 11 (1 = 16-bit frames). SPI mode m: CPOL = m >> 1, CPHA = m & 1.
Pick the smallest BR whose SCK does not exceed the device maximum (BR = 7 if none does).""",
        f"fPCLK = {pclk} Hz. Master, software slave management (SSM=1, SSI=1), SPI mode {mode}, "
        f"{'16' if dff16 else '8'}-bit frames, {'LSB' if lsb else 'MSB'} first, device max SCK {fmax} Hz, "
        "enabled.",
        {"CR1": cr1},
        f"BR: {pclk}/2^(BR+1) <= {fmax} first at BR={br} ({pclk >> (br + 1)} Hz)\nmode {mode}: CPOL={mode >> 1}, "
        f"CPHA={mode & 1}\nCR1 = MSTR|SPE|SSM|SSI|BR<<3{'|LSBFIRST' if lsb else ''}{'|DFF' if dff16 else ''}"
        f"|CPOL/CPHA = 0x{cr1:X}",
    )


def nrf_uarte(rng: random.Random) -> RegItem:
    baud = rng.choice([1200, 2400, 9600, 14400, 19200, 38400, 57600, 115200, 230400, 460800, 921600, 1000000])
    raw = (baud * (1 << 32) + 8_000_000) // 16_000_000
    val = ((raw + 0x800) & 0xFFFFF000) & 0xFFFFFFFF
    hwfc = rng.random() < 0.3
    parity = rng.random() < 0.3
    stop2 = rng.random() < 0.2
    config = int(hwfc) | (7 * int(parity) << 1) | (int(stop2) << 4)
    tx_pin, rx_pin = rng.sample(range(32), 2)
    port = rng.randint(0, 1)
    psel_tx = tx_pin | (port << 5)
    psel_rx = rx_pin | (port << 5)
    return RegItem(
        "uart", "nRF52840 UARTE",
        """BAUDRATE = (round(baud * 2^32 / 16000000) + 0x800) & 0xFFFFF000.
CONFIG: HWFC bit 0, PARITY bits 3:1 (000 excluded, 111 included even parity), STOP bit 4 (1 = two stop bits).
PSEL.TXD / PSEL.RXD: PIN bits 4:0, PORT bit 5, CONNECT bit 31 (0 = connected).
ENABLE: 8 = UARTE enabled.""",
        f"{baud} baud, {'hardware flow control' if hwfc else 'no flow control'}, "
        f"{'even parity' if parity else 'no parity'}, {'2' if stop2 else '1'} stop bit(s). TXD on P{port}.{tx_pin:02d}, "
        f"RXD on P{port}.{rx_pin:02d}, both connected. Enable the UARTE.",
        {"BAUDRATE": val, "CONFIG": config, "PSEL_TXD": psel_tx, "PSEL_RXD": psel_rx, "ENABLE": 8},
        f"round({baud}*2^32/16e6) = 0x{raw:X}; +0x800, clear low 12 bits -> 0x{val:08X}\nCONFIG = HWFC={int(hwfc)}, "
        f"PARITY={'111' if parity else '000'}, STOP={int(stop2)} -> 0x{config:X}\nPSEL.TXD = {tx_pin} | {port}<<5 = "
        f"0x{psel_tx:X}; PSEL.RXD = 0x{psel_rx:X}; ENABLE = 8",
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
    lcr = ((bits - 5) << 5) | (int(fifo) << 4) | (int(stop2) << 3)
    if parity != "none":
        lcr |= 1 << 1
        if parity == "even":
            lcr |= 1 << 2
    cr = (1 << 0) | (1 << 8) | (1 << 9)
    return RegItem(
        "uart", "RP2040 PL011 UART",
        """baud_div = (8 * clk_peri) // baud (integer division). IBRD = baud_div >> 7. If IBRD == 0: IBRD = 1, FBRD = 0.
If IBRD >= 65535: IBRD = 65535, FBRD = 0. Otherwise FBRD = ((baud_div & 0x7F) + 1) >> 1.
UARTLCR_H: WLEN bits 6:5 (00 = 5 bits .. 11 = 8 bits), FEN bit 4 (FIFOs), STP2 bit 3, EPS bit 2 (1 = even),
PEN bit 1 (parity enable). UARTCR: UARTEN bit 0, TXE bit 8, RXE bit 9.""",
        f"clk_peri = {clk} Hz. {baud} baud, {bits} data bits, parity {parity}, {'2' if stop2 else '1'} stop bit(s), "
        f"FIFOs {'enabled' if fifo else 'disabled'}. Enable UART, TX and RX.",
        {"UARTIBRD": ibrd, "UARTFBRD": fbrd, "UARTLCR_H": lcr, "UARTCR": cr},
        f"baud_div = 8*{clk}//{baud} = {div}; IBRD = {div >> 7} -> {ibrd}; FBRD = {fbrd}\nLCR_H: WLEN={bits - 5:02b}, "
        f"FEN={int(fifo)}, STP2={int(stop2)}, parity {parity} -> 0x{lcr:X}\nUARTCR = UARTEN|TXE|RXE = 0x{cr:X}",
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
    level = round(duty * (top + 1) / 100)
    cc = level << (16 if chan == "B" else 0)
    csr = 1 | (int(phase) << 1)
    return RegItem(
        "timer_pwm", "RP2040 PWM slice",
        """Period in counter ticks = (TOP + 1), times 2 when phase-correct (CSR.PH_CORRECT bit 1).
DIV is 8.4 fixed point (INT bits 11:4, FRAC bits 3:0): fcount = fsys * 16 / DIV.
Choose the smallest DIV (DIV >= 16, i.e. 1.0) for which TOP = fsys*16 // (DIV * fPWM * (2 if phase-correct else 1))
- 1 fits in 16 bits. CC: channel A level bits 15:0, channel B bits 31:16; level = round(duty * (TOP + 1)).
CSR: EN bit 0, PH_CORRECT bit 1.""",
        f"fsys = {clk} Hz. {freq} Hz, {duty}% duty on channel {chan}, "
        f"{'phase-correct' if phase else 'trailing-edge'} mode, slice enabled.",
        {"DIV": div16, "TOP": top, "CC": cc, "CSR": csr},
        f"smallest DIV: {div16} (= {div16 // 16}.{(div16 % 16) * 10000 // 16:04d}); TOP = {clk}*16//({div16}*{freq}"
        f"*{mult}) - 1 = {top}\nlevel = round({duty}% * {top + 1}) = {level} on {chan} -> CC = 0x{cc:X}\n"
        f"CSR = EN{'|PH_CORRECT' if phase else ''} = 0x{csr:X}",
    )


def esp32_uart(rng: random.Random) -> RegItem:
    clk = rng.choice([80_000_000, 40_000_000])
    baud = rng.choice([9600, 19200, 74880, 115200, 230400, 460800, 921600, 1500000])
    div = (clk << 4) // baud
    clkdiv = (div >> 4) | ((div & 0xF) << 20)
    bits = rng.choice([5, 6, 7, 8, 8])
    parity = rng.choice(["none", "even", "odd"])
    stop = rng.choice([1, 2])
    conf0 = ((bits - 5) << 2) | ({1: 1, 2: 3}[stop] << 4)
    if parity != "none":
        conf0 |= 1 << 1
        if parity == "odd":
            conf0 |= 1
    return RegItem(
        "uart", "ESP32 UART",
        """UART_CLKDIV_REG: CLKDIV bits 19:0 (integer part), CLKDIV_FRAG bits 23:20 (sixteenths):
d = (APB_CLK * 16) // baud; CLKDIV = d >> 4; FRAG = d & 0xF.
UART_CONF0_REG: PARITY bit 0 (1 = odd), PARITY_EN bit 1, BIT_NUM bits 3:2 (0 = 5 bits .. 3 = 8 bits),
STOP_BIT_NUM bits 5:4 (1 = 1 bit, 2 = 1.5 bits, 3 = 2 bits).""",
        f"APB_CLK = {clk} Hz. {baud} baud, {bits} data bits, parity {parity}, {stop} stop bit(s).",
        {"UART_CLKDIV": clkdiv, "UART_CONF0": conf0},
        f"d = {clk}*16//{baud} = {div}; CLKDIV = {div >> 4}, FRAG = {div & 0xF} -> 0x{clkdiv:X}\n"
        f"CONF0: BIT_NUM={bits - 5}, STOP_BIT_NUM={ {1: 1, 2: 3}[stop]}, parity {parity} -> 0x{conf0:X}",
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
        "timer_pwm", "ESP32 LEDC (high-speed timer, APB clock)",
        """LEDC_HSTIMERx_CONF_REG: DUTY_RES bits 4:0 (counter width in bits), DIV_NUM bits 22:5, 10.8 fixed point:
DIV_NUM = (APB_CLK << 8) // (freq << DUTY_RES). The requested resolution is lowered by one bit at a time until
DIV_NUM >= 256 (a divider of at least 1.0).
LEDC_HSCHn_DUTY_REG: duty in bits 24:4 with 4 fractional bits below: DUTY = (pct * 2^DUTY_RES // 100) << 4.""",
        f"APB_CLK = {clk} Hz. {freq} Hz PWM, requested resolution {req} bits, {duty_pct}% duty.",
        {"LEDC_HSTIMER_CONF": timer_conf, "LEDC_HSCH_DUTY": duty},
        f"requested {req} bits -> DUTY_RES = {res}; DIV_NUM = ({clk}<<8)//({freq}<<{res}) = {div}\nTIMER_CONF = {res} | {div}<<5 = "
        f"0x{timer_conf:X}\nDUTY = ({duty_pct}*2^{res}//100)<<4 = 0x{duty:X}",
    )


GENERATORS: dict[str, Callable[[random.Random], RegItem]] = {
    "stm32_usart": stm32_usart, "stm32_timer_pwm": stm32_timer_pwm, "stm32_gpio": stm32_gpio,
    "stm32_adc_sequence": stm32_adc_sequence, "stm32_spi": stm32_spi, "nrf_uarte": nrf_uarte,
    "rp2040_uart": rp2040_uart, "rp2040_pwm": rp2040_pwm, "esp32_uart": esp32_uart, "esp32_ledc": esp32_ledc,
}


def grade(answer: dict[str, int], predicted: dict) -> bool:
    """Exact match on every register; values may be ints or hex/decimal strings."""
    try:
        got = {k: (int(v, 0) if isinstance(v, str) else int(v)) for k, v in predicted.items()}
    except (TypeError, ValueError):
        return False
    return all(got.get(k) == v for k, v in answer.items())
