"""T3 items: diagnose a Cortex-M fault from a register dump, symbols and disassembly (Stage D).

Scenarios are built so every register is consistent with the ARMv7-M / ARMv6-M fault model; MMFAR and BFAR hold
stale values unless their VALID bit is set. The answer is exact: fault, escalation, cause, address, function.
"""

import dataclasses
import json
import random

CAUSES = (
    "null_pointer_dereference",
    "stack_overflow",
    "divide_by_zero",
    "unaligned_access",
    "invalid_thumb_state",
    "execute_never_region",
    "instruction_bus_error",
    "undefined_instruction",
    "fpu_disabled",
    "imprecise_bus_error",
    "invalid_address_access",
    "invalid_exc_return",
    "unstacking_error",
    "vector_table_read",
)

FUNCS = (
    "uart_send",
    "spi_transfer",
    "i2c_read_reg",
    "sensor_poll",
    "ring_push",
    "ring_pop",
    "adc_sample",
    "pwm_set_duty",
    "flash_write_page",
    "crc16_update",
    "parse_frame",
    "can_rx_dispatch",
    "dma_start",
    "wdt_kick",
    "rtc_read_time",
    "log_printf",
    "motor_ctrl_step",
    "pid_update",
    "button_debounce",
    "eeprom_emul_read",
    "usb_ep_write",
    "lcd_draw_char",
    "fifo_get",
    "proto_handle_cmd",
    "timer_cb_run",
    "app_main_loop",
    "battery_update",
    "imu_read_fifo",
    "ble_adv_update",
    "modbus_crc",
)

V7_PARTS = (
    {
        "name": "STM32F407 (Cortex-M4F)",
        "flash": (0x08000000, 0x100000),
        "ram": (0x20000000, 0x20000),
        "periph": 0x40000000,
        "reserved": (0x40008000, 0x40007FFF),
    },
    {
        "name": "nRF52840 (Cortex-M4F)",
        "flash": (0x00000000, 0x100000),
        "ram": (0x20000000, 0x40000),
        "periph": 0x40000000,
        "reserved": (0x40040000, 0x0FFFF),
    },
)
M0_PART = {
    "name": "RP2040 (Cortex-M0+)",
    "flash": (0x10000000, 0x200000),
    "ram": (0x20000000, 0x42000),
    "periph": 0x40000000,
    "reserved": (0x30000000, 0x0FFFFFFF),
}

# CFSR bits
IACCVIOL, DACCVIOL, MUNSTKERR, MSTKERR, MMARVALID = 1 << 0, 1 << 1, 1 << 3, 1 << 4, 1 << 7
IBUSERR, PRECISERR, IMPRECISERR, UNSTKERR, STKERR, BFARVALID = 1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 15
UNDEFINSTR, INVSTATE, INVPC, NOCP, UNALIGNED, DIVBYZERO = 1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 24, 1 << 25
HFSR_VECTTBL, HFSR_FORCED = 1 << 1, 1 << 30
FAULT_IPSR = {"HardFault": 3, "MemManage": 4, "BusFault": 5, "UsageFault": 6}
CFSR_NAMES = {
    0: "IACCVIOL",
    1: "DACCVIOL",
    3: "MUNSTKERR",
    4: "MSTKERR",
    7: "MMARVALID",
    8: "IBUSERR",
    9: "PRECISERR",
    10: "IMPRECISERR",
    11: "UNSTKERR",
    12: "STKERR",
    15: "BFARVALID",
    16: "UNDEFINSTR",
    17: "INVSTATE",
    18: "INVPC",
    19: "NOCP",
    24: "UNALIGNED",
    25: "DIVBYZERO",
}


def decode_status(cfsr: int, hfsr: int) -> str:
    """One line naming every set CFSR/HFSR bit and its sub-register, the first step of a diagnosis."""

    def sub(b: int) -> str:
        return "MMFSR" if b < 8 else "BFSR" if b < 16 else "UFSR"

    bits = [f"bit {b} {CFSR_NAMES[b]} ({sub(b)})" for b in sorted(CFSR_NAMES) if cfsr >> b & 1]
    hf = [n for b, n in ((1, "VECTTBL"), (30, "FORCED"), (31, "DEBUGEVT")) if hfsr >> b & 1]
    return (
        f"Decode: CFSR=0x{cfsr:08X} -> {', '.join(bits) or 'no bits set'}; HFSR=0x{hfsr:08X} -> "
        f"{', '.join(hf) or 'no bits set'}; MMFAR valid: {'yes' if cfsr & MMARVALID else 'no'}, "
        f"BFAR valid: {'yes' if cfsr & BFARVALID else 'no'}"
    )


@dataclasses.dataclass
class FaultItem:
    part: str
    dump: str
    answer: dict
    work: str

    def prompt(self) -> str:
        return (
            f"Target: {self.part}\n{self.dump.strip()}\n\nDiagnose the fault. Answer with JSON: "
            '{"fault": "HardFault|MemManage|BusFault|UsageFault" (the fault that first occurred), '
            '"escalated": true|false (whether it escalated to HardFault), "cause": one of '
            f"{', '.join(CAUSES)}, "
            '"address": "0x........" (the faulting data or instruction address, or null if none can be '
            'determined), "function": the function whose code was executing or that made the bad call/jump '
            "(null for a fault in exception entry/return)}."
        )

    def target(self) -> str:
        return f"<reasoning>\n{self.work.strip()}\n</reasoning>\n<answer>{json.dumps(self.answer)}</answer>"


class _Layout:
    def __init__(self, rng: random.Random, part: dict):
        self.rng = rng
        base, size = part["flash"]
        names = rng.sample(FUNCS, 8)
        addr = base + rng.randrange(0x400, 0x8000, 0x40)
        self.funcs = []
        for n in names:
            length = rng.randrange(0x40, 0x180, 0x10)
            self.funcs.append((addr, addr + length, n))
            addr += length + rng.randrange(0, 0x100, 0x10)
        rbase, rsize = part["ram"]
        self.stack_top = rbase + rsize
        self.stack_bottom = self.stack_top - rng.choice([0x800, 0x1000, 0x2000])

    def pc_in(self, i: int) -> int:
        lo, hi, _ = self.funcs[i]
        return lo + self.rng.randrange(0x10, hi - lo - 0x10, 2)

    def name(self, i: int) -> str:
        return self.funcs[i][2]

    def symbols(self) -> str:
        return "\n".join(f"  0x{lo:08X}-0x{hi - 1:08X} {n}" for lo, hi, n in self.funcs)


def _disasm(pc: int, lines: list[str], at: int) -> str:
    out = []
    for i, text in enumerate(lines):
        addr = pc + 2 * (i - at)
        out.append(f"{'>' if i == at else ' '} {addr:08X}:  {text}")
    return "\n".join(out)


def _regs(rng: random.Random, fixed: dict[str, int]) -> dict[str, int]:
    regs = {
        f"R{i}": rng.choice(
            [0, rng.randrange(0, 0x100), rng.randrange(0x20000000, 0x20010000, 4), rng.getrandbits(32)]
        )
        for i in range(4)
    }
    regs["R12"] = rng.getrandbits(32)
    regs.update(fixed)
    return regs


def _dump(
    part: dict,
    lay: _Layout,
    *,
    exc: str,
    cfsr: int | None,
    hfsr: int | None,
    mmfar: int,
    bfar: int,
    regs: dict[str, int],
    lr: int,
    pc: int,
    xpsr: int,
    sp: int,
    disasm: str,
    extra: str = "",
    shcsr: str = "",
    exc_return: int = 0xFFFFFFF9,
) -> str:
    frame = " ".join(f"{k}=0x{regs[k]:08X}" for k in ("R0", "R1", "R2", "R3", "R12"))
    lines = [f"Exception: {exc} (IPSR={FAULT_IPSR[exc]}), LR on handler entry (EXC_RETURN) = 0x{exc_return:08X}"]
    if shcsr:
        lines.append(shcsr)
    if cfsr is not None:
        lines += [f"CFSR  = 0x{cfsr:08X}", f"HFSR  = 0x{hfsr:08X}", f"MMFAR = 0x{mmfar:08X}", f"BFAR  = 0x{bfar:08X}"]
    lines += [
        f"Stacked frame at SP=0x{sp:08X}:",
        f"  {frame}",
        f"  LR=0x{lr:08X} PC=0x{pc:08X} xPSR=0x{xpsr:08X}",
        f"Stack region: 0x{lay.stack_bottom:08X}-0x{lay.stack_top - 1:08X}",
    ]
    if extra:
        lines.append(extra)
    lines += ["Symbols:", lay.symbols()]
    if disasm:
        lines += ["Disassembly around the stacked PC:", disasm]
    return "\n".join(lines)


def _stale(rng: random.Random) -> int:
    return rng.choice([0xE000EDF8, 0xE000ED34, 0x00000000, rng.getrandbits(32)])


def v7_item(rng: random.Random) -> FaultItem:
    part = rng.choice(V7_PARTS)
    lay = _Layout(rng, part)
    cause = rng.choice(CAUSES)
    fi = rng.randrange(len(lay.funcs))
    caller = rng.choice([i for i in range(len(lay.funcs)) if i != fi])
    pc = lay.pc_in(fi)
    lr = lay.pc_in(caller) | 1
    sp = lay.stack_bottom + rng.randrange(0x100, 0x600, 8)
    xpsr = 0x01000000 | rng.choice([0, 0x20000000, 0x80000000])
    mmfar, bfar = _stale(rng), _stale(rng)
    rnum = rng.randint(0, 3)
    r = f"r{rnum}"
    fixed: dict[str, int] = {}
    address: int | None = None
    function: str | None = lay.name(fi)
    mpu = ""
    work = []
    disasm_lines = ["push {r4, r5, lr}", "mov r4, r0", "ldr r3, [r4, #8]", "adds r5, r3, #1", "str r5, [r4, #8]"]
    at = 2
    exc_return = rng.choice([0xFFFFFFF9, 0xFFFFFFFD, 0xFFFFFFE9])

    if cause == "null_pointer_dereference":
        fault, off = "MemManage", rng.choice([0, 4, 8, 0xC, 0x10, 0x14, 0x24, 0x40])
        verb = rng.choice(["ldr", "str", "ldrh", "ldrb"])
        disasm_lines = ["ldr r3, [sp, #4]", "movs r2, #1", f"{verb} r1, [{r}, #{off}]", "adds r1, #1", "bx lr"]
        fixed[f"R{rnum}"] = 0
        bits = DACCVIOL | MMARVALID
        mmfar = address = off
        mpu = "MPU: region 0 = 0x00000000-0x000003FF, no access (null guard); background region enabled"
        work.append(
            f"MMFSR DACCVIOL+MMARVALID: data access violation at MMFAR=0x{off:08X}, inside the null guard; "
            f"the instruction at PC dereferences {r}=0 with offset #{off}"
        )
    elif cause == "stack_overflow":
        fault = "MemManage"
        guard = lay.stack_bottom - 0x20
        mpu = f"MPU: region 7 = 0x{guard:08X}-0x{lay.stack_bottom - 1:08X}, no access (stack guard)"
        if rng.random() < 0.5:
            bits = MSTKERR
            sp = lay.stack_bottom - rng.randrange(8, 0x20, 8)
            disasm_lines = [
                "sub sp, #136",
                "add r7, sp, #0",
                "str r0, [r7, #4]",
                "bl " + lay.name(caller),
                "ldr r3, [r7, #4]",
            ]
            work.append(
                f"MMFSR MSTKERR: stacking the exception frame faulted; SP=0x{sp:08X} is below the stack "
                "bottom, inside the stack guard. MMFAR is not valid, so no address"
            )
        else:
            bits = DACCVIOL | MMARVALID
            sp = lay.stack_bottom + rng.randrange(0, 0x10, 4)
            mmfar = address = guard + rng.randrange(0x10, 0x20, 4)
            disasm_lines = [
                "sub sp, #64",
                "str r0, [sp, #-8]!",
                "push {r4, r5, r6, r7, lr}",
                "mov r6, r1",
                "ldr r0, [r6, #0]",
            ]
            work.append(
                f"MMFSR DACCVIOL+MMARVALID at MMFAR=0x{mmfar:08X}, inside the stack guard just below the "
                f"stack bottom 0x{lay.stack_bottom:08X}; the faulting instruction pushes to the stack"
            )
        at = 2
    elif cause == "divide_by_zero":
        fault, bits = "UsageFault", DIVBYZERO
        d = rng.choice(["sdiv", "udiv"])
        rz = (rnum + 1) % 4
        fixed[f"R{rz}"] = 0
        disasm_lines = [
            "ldr r3, [r0, #12]",
            "ldr r2, [r0, #16]",
            f"{d} r{rnum}, r{(rnum + 2) % 4}, r{rz}",
            f"str r{rnum}, [r0, #20]",
            "pop {r4, pc}",
        ]
        work.append(f"UFSR DIVBYZERO (CCR.DIV_0_TRP=1): {d} at PC with divisor r{rz}=0; no fault address")
    elif cause == "unaligned_access":
        fault, bits = "UsageFault", UNALIGNED
        base = rng.randrange(0x20000000, 0x20008000, 4) + rng.choice([1, 2, 3])
        off = rng.choice([0, 4, 8])
        ins = rng.choice(["ldrd r0, r1", "ldm", "ldr r0"])
        if ins == "ldm":
            base = rng.randrange(0x20000000, 0x20008000, 4) + 2
            off = 0
            text = f"ldm {r}, {{r4, r5}}"
        else:
            text = f"{ins}, [{r}, #{off}]"
        fixed[f"R{rnum}"] = base
        disasm_lines = ["adds r2, #1", "mov r3, r0", text, "adds r0, r0, r1", "bx lr"]
        address = base + off
        trap = "CCR.UNALIGN_TRP=1" if ins == "ldr r0" else "LDRD/LDM always trap unaligned"
        work.append(f"UFSR UNALIGNED ({trap}): effective address {r}+{off} = 0x{address:08X} is not word aligned")
    elif cause == "invalid_thumb_state":
        fault, bits = "UsageFault", INVSTATE
        target = lay.funcs[rng.randrange(len(lay.funcs))][0]
        pc, xpsr = target, xpsr & ~0x01000000
        address, function = target, lay.name(caller)
        disasm_lines = []
        work.append(
            f"UFSR INVSTATE and xPSR.T=0: a branch reached 0x{target:08X} with bit 0 clear (a function "
            f"pointer without the Thumb bit). LR=0x{lr:08X} is in {lay.name(caller)}, the caller"
        )
    elif cause == "execute_never_region":
        fault, bits = "MemManage", IACCVIOL
        pc = rng.randrange(part["ram"][0], part["ram"][0] + 0x4000, 2)
        address, function = pc, lay.name(caller)
        mpu = f"MPU: region 2 = 0x{part['ram'][0]:08X}-0x{part['ram'][0] + part['ram'][1] - 1:08X}, RW, XN=1"
        disasm_lines = []
        work.append(
            f"MMFSR IACCVIOL (MMARVALID is not set for instruction fetches): PC=0x{pc:08X} is in SRAM, "
            f"which the MPU marks execute-never; the jump came from {lay.name(caller)} (LR)"
        )
    elif cause == "instruction_bus_error":
        fault, bits = "BusFault", IBUSERR
        lo, sz = part["reserved"]
        pc = (lo + rng.randrange(0, sz, 2)) & ~1
        address, function = pc, lay.name(caller)
        disasm_lines = []
        work.append(
            f"BFSR IBUSERR: instruction fetch from 0x{pc:08X}, an unmapped address; BFAR is not valid for "
            f"fetches; the bad jump came from {lay.name(caller)} (LR)"
        )
    elif cause == "undefined_instruction":
        fault, bits = "UsageFault", UNDEFINSTR
        disasm_lines = ["ldr r3, [r0, #4]", "cmp r3, #0", ".inst.w 0xffffffff", "movs r0, #0", "bx lr"]
        work.append(
            "UFSR UNDEFINSTR: the opcode at PC is not a valid instruction (erased flash 0xFFFFFFFF); "
            f"PC is inside {lay.name(fi)}"
        )
    elif cause == "fpu_disabled":
        fault, bits = "UsageFault", NOCP
        disasm_lines = [
            "push {r4, lr}",
            "vldr s0, [r0, #0]",
            "vmul.f32 s0, s0, s1",
            "vstr s0, [r0, #4]",
            "pop {r4, pc}",
        ]
        at = 1
        mpu = "CPACR = 0x00000000"
        work.append("UFSR NOCP: a floating-point instruction ran while CPACR leaves CP10/CP11 disabled")
    elif cause == "imprecise_bus_error":
        fault, bits = "BusFault", IMPRECISERR
        lo, sz = part["reserved"]
        bad = lo + rng.randrange(0, min(sz, 0x1000), 4)
        fixed[f"R{rnum}"] = bad
        disasm_lines = [f"str r1, [{r}, #0]", "adds r2, #1", "cmp r2, #8", "bne.n 0x" + f"{pc - 6:08X}", "bx lr"]
        at = 2
        work.append(
            f"BFSR IMPRECISERR, BFARVALID=0: a buffered write faulted after the instruction retired, so "
            f"no address is reported; the store just before PC wrote {r}=0x{bad:08X}, an unmapped address"
        )
    elif cause == "invalid_address_access":
        fault, bits = "BusFault", PRECISERR | BFARVALID
        lo, sz = part["reserved"]
        bfar = address = lo + rng.randrange(0, min(sz, 0x1000), 4)
        fixed[f"R{rnum}"] = address
        disasm_lines = ["movs r1, #1", "lsls r1, r1, #4", f"ldr r0, [{r}, #0]", "ands r0, r1", "bx lr"]
        work.append(
            f"BFSR PRECISERR+BFARVALID: precise data bus error at BFAR=0x{address:08X}, an unmapped (reserved) address"
        )
    elif cause == "invalid_exc_return":
        fault, bits = "UsageFault", INVPC
        function = None
        exc_return = rng.choice([0xFFFFFFF0, 0xFFFFFFF1, 0x0800ABCD | 1, 0xFFFFFFE0])
        disasm_lines = []
        work.append(
            "UFSR INVPC: an exception return used an illegal EXC_RETURN value (LR corrupted in a "
            "handler, e.g. a stack overrun in the ISR); fault during exception return"
        )
    elif cause == "unstacking_error":
        fault, bits = "BusFault", UNSTKERR
        function = None
        disasm_lines = []
        work.append(
            "BFSR UNSTKERR: unstacking the exception frame on return faulted (corrupted SP in the "
            "handler); fault during exception return"
        )
    else:  # vector_table_read
        fault, bits = "HardFault", 0
        function = None
        disasm_lines = []
        mpu = "VTOR = 0x2003F000"
        work.append(
            "HFSR VECTTBL: the vector table read during exception entry faulted (VTOR points past "
            "the end of SRAM); CFSR is 0"
        )

    div_trp = 1 if cause == "divide_by_zero" else rng.randint(0, 1)
    unalign_trp = 1 if cause == "unaligned_access" and "UNALIGN_TRP" in work[0] else rng.randint(0, 1)
    mpu = "\n".join(x for x in (f"CCR: DIV_0_TRP={div_trp} UNALIGN_TRP={unalign_trp}", mpu) if x)
    enabled = fault != "HardFault" and rng.random() < 0.4
    escalated = fault != "HardFault" and not enabled
    hfsr = HFSR_VECTTBL if fault == "HardFault" else (HFSR_FORCED if escalated else 0)
    exc = "HardFault" if fault == "HardFault" or escalated else fault
    ena = {"MemManage": "MEMFAULTENA", "BusFault": "BUSFAULTENA", "UsageFault": "USGFAULTENA"}.get(fault)
    shcsr = "SHCSR: MEMFAULTENA=0 BUSFAULTENA=0 USGFAULTENA=0" if not enabled else f"SHCSR: {ena}=1 (others 0)"
    if escalated:
        work.append(f"HFSR.FORCED=1 and SHCSR.{ena}=0: the {fault} escalated to HardFault")
    regs = _regs(rng, fixed)
    disasm = _disasm(pc, disasm_lines, at) if disasm_lines else ""
    if function and cause not in ("invalid_thumb_state", "execute_never_region", "instruction_bus_error"):
        work.append(f"PC=0x{pc:08X} lies in {function}")
    dump = _dump(
        part,
        lay,
        exc=exc,
        cfsr=bits,
        hfsr=hfsr,
        mmfar=mmfar,
        bfar=bfar,
        regs=regs,
        lr=lr,
        pc=pc,
        xpsr=xpsr,
        sp=sp,
        disasm=disasm,
        extra=mpu,
        shcsr=shcsr,
        exc_return=exc_return,
    )
    answer = {
        "fault": fault,
        "escalated": escalated,
        "cause": cause,
        "address": None if address is None else f"0x{address:08X}",
        "function": function,
    }
    return FaultItem(part["name"], dump, answer, "\n".join([decode_status(bits, hfsr), *work]))


def m0_item(rng: random.Random) -> FaultItem:
    """ARMv6-M has no fault status registers: the cause comes from the instruction and register values."""
    part = M0_PART
    lay = _Layout(rng, part)
    fi = rng.randrange(len(lay.funcs))
    caller = rng.choice([i for i in range(len(lay.funcs)) if i != fi])
    pc, lr = lay.pc_in(fi), lay.pc_in(caller) | 1
    sp = lay.stack_bottom + rng.randrange(0x100, 0x600, 8)
    xpsr = 0x01000000
    rnum = rng.randint(0, 3)
    r = f"r{rnum}"
    fixed: dict[str, int] = {}
    function: str | None = lay.name(fi)
    cause = rng.choice(
        ["unaligned_access", "invalid_thumb_state", "invalid_address_access", "null_pointer_dereference"]
    )
    if cause == "unaligned_access":
        base = rng.randrange(0x20000000, 0x20008000, 4) + rng.choice([1, 2, 3])
        off = rng.choice([0, 4, 8])
        fixed[f"R{rnum}"] = base
        address = base + off
        lines = ["movs r2, #3", "ands r2, r0", f"ldr r1, [{r}, #{off}]", "adds r1, r1, r2", "bx lr"]
        work = f"ARMv6-M faults on any unaligned word access: {r}+{off} = 0x{address:08X} is not word aligned"
    elif cause == "invalid_thumb_state":
        target = lay.funcs[rng.randrange(len(lay.funcs))][0]
        pc, xpsr, address, function = target, 0, target, lay.name(caller)
        lines = []
        work = (
            f"xPSR.T=0 with PC=0x{target:08X} (even): a call through a function pointer without the Thumb "
            f"bit; LR=0x{lr:08X} is in {lay.name(caller)}"
        )
    elif cause == "invalid_address_access":
        lo, sz = part["reserved"]
        address = lo + rng.randrange(0, 0x10000, 4)
        fixed[f"R{rnum}"] = address
        lines = ["ldr r2, [pc, #8]", "movs r1, #0", f"str r1, [{r}, #0]", "adds r2, #4", "bx lr"]
        work = f"the store at PC writes {r}=0x{address:08X}, an unmapped address: bus error"
    else:
        off = rng.choice([0, 4, 8, 12])
        fixed[f"R{rnum}"] = 0
        address = off
        lines = ["ldr r3, [r0, #4]", "movs r2, #1", f"str r2, [{r}, #{off}]", "adds r3, #1", "bx lr"]
        work = f"the store at PC writes through {r}=0 (offset #{off}) into the boot ROM at 0x{off:08X}: bus error"
    regs = _regs(rng, fixed)
    disasm = _disasm(pc, lines, 2) if lines else ""
    if function and cause != "invalid_thumb_state":
        work += f"; PC=0x{pc:08X} lies in {function}"
    dump = _dump(
        part,
        lay,
        exc="HardFault",
        cfsr=None,
        hfsr=None,
        mmfar=0,
        bfar=0,
        regs=regs,
        lr=lr,
        pc=pc,
        xpsr=xpsr,
        sp=sp,
        disasm=disasm,
        extra="Cortex-M0+: no CFSR/HFSR/MMFAR/BFAR; every fault is a HardFault",
    )
    answer = {
        "fault": "HardFault",
        "escalated": False,
        "cause": cause,
        "address": f"0x{address:08X}",
        "function": function,
    }
    work = (
        "Cortex-M0+ has no fault status registers: read the instruction at the stacked PC and the register "
        f"values.\n{work}"
    )
    return FaultItem(part["name"], dump, answer, work)


def generate(rng: random.Random) -> FaultItem:
    return m0_item(rng) if rng.random() < 0.2 else v7_item(rng)


def grade(answer: dict, predicted: dict) -> bool:
    try:
        addr_ok = (answer["address"] is None and predicted.get("address") in (None, "null", "")) or (
            answer["address"] is not None and int(str(predicted.get("address")), 0) == int(answer["address"], 0)
        )
    except (TypeError, ValueError):
        return False
    return (
        predicted.get("fault") == answer["fault"]
        and bool(predicted.get("escalated")) == answer["escalated"]
        and predicted.get("cause") == answer["cause"]
        and addr_ok
        and predicted.get("function") == answer["function"]
    )
