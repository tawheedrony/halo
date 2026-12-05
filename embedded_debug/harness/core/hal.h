/* Simulated MCU hardware layer: memory-mapped register access, time and interrupts.
 * Drivers include this file only. Every register access goes through sys_read32/sys_write32,
 * which lets peripheral models react to reads and writes and lets tests fire an interrupt
 * between any two accesses. */
#ifndef HAL_H
#define HAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef uintptr_t mm_reg_t;

/* One register access costs one cycle; HAL_CYCLES_PER_MS cycles make one millisecond. */
#define HAL_CYCLES_PER_MS 1000u

uint32_t sys_read32(mm_reg_t addr);
void sys_write32(uint32_t value, mm_reg_t addr);

/* Read-modify-write helpers: two separate accesses, so not atomic against interrupts. */
static inline void sys_set_bits(mm_reg_t addr, uint32_t mask) { sys_write32(sys_read32(addr) | mask, addr); }
static inline void sys_clear_bits(mm_reg_t addr, uint32_t mask) { sys_write32(sys_read32(addr) & ~mask, addr); }

/* Time. hal_millis wraps at 2^32 like a real SysTick counter; tests may start it near the wrap. */
uint32_t hal_millis(void);
uint32_t hal_cycles(void);
void hal_delay_us(uint32_t us);

/* Interrupts, Zephyr-style. A pending, enabled interrupt runs between register accesses,
 * in hal_delay_us, and on irq_unlock, unless interrupts are locked or a handler is running. */
typedef void (*irq_handler_t)(void);
void irq_connect(int irqn, irq_handler_t handler);
void irq_enable(int irqn);
void irq_disable(int irqn);
unsigned int irq_lock(void);
void irq_unlock(unsigned int key);

#endif
