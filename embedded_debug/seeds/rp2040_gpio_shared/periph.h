/* RP2040-style SIO GPIO block and a periodic alarm timer (subset). Access only via sys_read32/sys_write32.
 *
 * SIO_GPIO_OUT (0x010) output level of GPIO0..29, one bit per pin. Plain read/write register.
 * SIO_GPIO_OE  (0x020) output enable, one bit per pin.
 * SIO_GPIO_IN  (0x004) input level, read-only.
 *
 * TIMER_ALARM0 (0x10) write a value: the alarm fires when the microsecond counter reaches it.
 * TIMER_INTR   (0x34) raw interrupt status; bit 0 = alarm 0. Write 1 to clear (W1C). Writing 0 has no effect.
 * TIMER_INTE   (0x38) interrupt enable; bit 0 = alarm 0.
 * TIMER_TIMERAWL (0x28) low 32 bits of the microsecond counter (1 us = 1 cycle here), read-only.
 * The alarm interrupt is TIMER_IRQ_0. It stays pending while INTR bit 0 and INTE bit 0 are both set.
 */
#ifndef PERIPH_H
#define PERIPH_H

#include "hal.h"

#define SIO_BASE 0xD0000000u
#define SIO_GPIO_IN 0x004u
#define SIO_GPIO_OUT 0x010u
#define SIO_GPIO_OE 0x020u

#define TIMER_BASE 0x40054000u
#define TIMER_ALARM0 0x10u
#define TIMER_TIMERAWL 0x28u
#define TIMER_INTR 0x34u
#define TIMER_INTE 0x38u
#define TIMER_ALARM0_BIT (1u << 0)
#define TIMER_IRQ_0 0

#define NUM_GPIO 30u

#endif
