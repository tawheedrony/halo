/* API for peripheral behaviour models and tests: map register blocks, raise interrupts,
 * drive time, and inject interrupts at chosen register accesses. Drivers never include it. */
#ifndef HAL_MODEL_H
#define HAL_MODEL_H

#include "hal.h"

#define HAL_MAX_IRQS 64

/* on_read returns the value the CPU sees; NULL reads regs[off / 4].
 * on_write handles a CPU write; NULL stores the value in regs[off / 4].
 * on_tick runs once per elapsed cycle batch with the new cycle count. */
typedef uint32_t (*hal_read_hook)(void *ctx, uint32_t off);
typedef void (*hal_write_hook)(void *ctx, uint32_t off, uint32_t value);
typedef void (*hal_tick_hook)(void *ctx, uint64_t now);

void hal_map_regs(mm_reg_t base, uint32_t *regs, uint32_t nregs, hal_read_hook on_read,
                  hal_write_hook on_write, hal_tick_hook on_tick, void *ctx);

/* Raise or clear an interrupt line from a model. */
void irq_pend(int irqn);
void irq_unpend(int irqn);
bool irq_is_enabled(int irqn);

/* Cycle clock. hal_now never wraps; hal_set_millis moves the 32-bit ms view (e.g. to 0xFFFFFF00). */
uint64_t hal_now(void);
void hal_advance(uint64_t cycles);
void hal_set_millis(uint32_t ms);

/* Fault injection for tests: pend irqn right after the n-th register access from now (n >= 1), or at the next
 * hal_advance / hal_delay_us if fewer accesses happen first. Sweeping n = 1..N covers every interleaving of a
 * section of up to N accesses. */
void hal_inject_irq_after(uint64_t n, int irqn);
uint64_t hal_access_count(void);

/* Count of register accesses that hit no mapped block; tests may assert it stays 0. */
uint64_t hal_unmapped_accesses(void);

/* Reset the whole simulated chip and run the item's periph_model_init again. */
void hal_test_reset(void);

/* Defined by every item's periph_model.c. */
void periph_model_init(void);

#endif
