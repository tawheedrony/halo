/* The simulated chip behind hal.h and hal_model.h. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hal_model.h"

#define MAX_BLOCKS 16

typedef struct {
    mm_reg_t base;
    uint32_t *regs;
    uint32_t nregs;
    hal_read_hook on_read;
    hal_write_hook on_write;
    hal_tick_hook on_tick;
    void *ctx;
} block_t;

static block_t blocks[MAX_BLOCKS];
static int nblocks;
static uint64_t now_cycles;
static uint64_t ms_offset_cycles;
static uint64_t accesses;
static uint64_t unmapped;
static irq_handler_t handlers[HAL_MAX_IRQS];
static bool enabled[HAL_MAX_IRQS];
static bool pending[HAL_MAX_IRQS];
static unsigned int lock_depth;
static bool in_isr;
static uint64_t inject_at;
static int inject_irqn = -1;

static void deliver_irqs(void) {
    if (in_isr || lock_depth > 0) return;
    for (int n = 0; n < HAL_MAX_IRQS; n++) {
        if (pending[n] && enabled[n] && handlers[n]) {
            pending[n] = false;
            in_isr = true;
            handlers[n]();
            in_isr = false;
            n = -1; /* a handler may pend another line: rescan from the top priority */
        }
    }
}

static void tick(uint64_t cycles) {
    now_cycles += cycles;
    for (int i = 0; i < nblocks; i++)
        if (blocks[i].on_tick) blocks[i].on_tick(blocks[i].ctx, now_cycles);
}

static block_t *find_block(mm_reg_t addr, uint32_t *off) {
    for (int i = 0; i < nblocks; i++) {
        if (addr >= blocks[i].base && addr < blocks[i].base + 4u * blocks[i].nregs) {
            *off = (uint32_t)(addr - blocks[i].base);
            return &blocks[i];
        }
    }
    return NULL;
}

static void after_access(void) {
    accesses++;
    tick(1);
    if (inject_irqn >= 0 && accesses >= inject_at) {
        pending[inject_irqn] = true;
        inject_irqn = -1;
    }
    deliver_irqs();
}

uint32_t sys_read32(mm_reg_t addr) {
    uint32_t off = 0, v = 0;
    block_t *b = find_block(addr, &off);
    if (!b || (off & 3u)) {
        unmapped++;
    } else {
        v = b->on_read ? b->on_read(b->ctx, off) : b->regs[off / 4];
    }
    after_access();
    return v;
}

void sys_write32(uint32_t value, mm_reg_t addr) {
    uint32_t off = 0;
    block_t *b = find_block(addr, &off);
    if (!b || (off & 3u)) {
        unmapped++;
    } else if (b->on_write) {
        b->on_write(b->ctx, off, value);
    } else {
        b->regs[off / 4] = value;
    }
    after_access();
}

uint32_t hal_millis(void) { return (uint32_t)((now_cycles + ms_offset_cycles) / HAL_CYCLES_PER_MS); }
uint32_t hal_cycles(void) { return (uint32_t)now_cycles; }

void hal_delay_us(uint32_t us) { hal_advance((uint64_t)us * (HAL_CYCLES_PER_MS / 1000u)); }

void irq_connect(int irqn, irq_handler_t handler) {
    if (irqn < 0 || irqn >= HAL_MAX_IRQS) abort();
    handlers[irqn] = handler;
}
void irq_enable(int irqn) {
    if (irqn < 0 || irqn >= HAL_MAX_IRQS) abort();
    enabled[irqn] = true;
    deliver_irqs();
}
void irq_disable(int irqn) {
    if (irqn < 0 || irqn >= HAL_MAX_IRQS) abort();
    enabled[irqn] = false;
}
unsigned int irq_lock(void) { return lock_depth++; }
void irq_unlock(unsigned int key) {
    (void)key;
    if (lock_depth > 0) lock_depth--;
    deliver_irqs();
}

void hal_map_regs(mm_reg_t base, uint32_t *regs, uint32_t nregs, hal_read_hook on_read,
                  hal_write_hook on_write, hal_tick_hook on_tick, void *ctx) {
    if (nblocks == MAX_BLOCKS) abort();
    blocks[nblocks++] = (block_t){base, regs, nregs, on_read, on_write, on_tick, ctx};
}

void irq_pend(int irqn) {
    if (irqn < 0 || irqn >= HAL_MAX_IRQS) abort();
    pending[irqn] = true;
}
void irq_unpend(int irqn) {
    if (irqn < 0 || irqn >= HAL_MAX_IRQS) abort();
    pending[irqn] = false;
}
bool irq_is_enabled(int irqn) { return irqn >= 0 && irqn < HAL_MAX_IRQS && enabled[irqn]; }

uint64_t hal_now(void) { return now_cycles; }
void hal_advance(uint64_t cycles) {
    /* ends at an absolute time: register accesses made by handlers meanwhile count toward it */
    uint64_t end = now_cycles + cycles;
    while (now_cycles < end) {
        if (inject_irqn >= 0) { /* an injection not reached by register accesses fires as time moves on */
            pending[inject_irqn] = true;
            inject_irqn = -1;
        }
        tick(1);
        deliver_irqs();
    }
}
void hal_set_millis(uint32_t ms) {
    uint64_t target = (uint64_t)ms * HAL_CYCLES_PER_MS;
    ms_offset_cycles = target - now_cycles;
}

void hal_inject_irq_after(uint64_t n, int irqn) {
    if (irqn < 0 || irqn >= HAL_MAX_IRQS || n == 0) abort();
    inject_at = accesses + n;
    inject_irqn = irqn;
}
uint64_t hal_access_count(void) { return accesses; }
uint64_t hal_unmapped_accesses(void) { return unmapped; }

void hal_test_reset(void) {
    memset(blocks, 0, sizeof blocks);
    nblocks = 0;
    now_cycles = ms_offset_cycles = accesses = unmapped = 0;
    memset(handlers, 0, sizeof handlers);
    memset(enabled, 0, sizeof enabled);
    memset(pending, 0, sizeof pending);
    lock_depth = 0;
    in_isr = false;
    inject_irqn = -1;
    periph_model_init();
}
