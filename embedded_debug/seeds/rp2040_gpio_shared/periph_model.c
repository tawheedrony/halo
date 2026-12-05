#include <string.h>

#include "hal_model.h"
#include "periph.h"
#include "periph_model.h"

static uint32_t sio[0x30 / 4];
static uint32_t timer[0x40 / 4];
static uint32_t alarm_at;
static bool alarm_armed;

static void timer_update_irq(void) {
    if ((timer[TIMER_INTR / 4] & TIMER_ALARM0_BIT) && (timer[TIMER_INTE / 4] & TIMER_ALARM0_BIT))
        irq_pend(TIMER_IRQ_0);
    else
        irq_unpend(TIMER_IRQ_0);
}

static uint32_t sio_read(void *ctx, uint32_t off) {
    (void)ctx;
    if (off == SIO_GPIO_IN) return sio[SIO_GPIO_OUT / 4] & sio[SIO_GPIO_OE / 4];
    return sio[off / 4];
}

static void sio_write(void *ctx, uint32_t off, uint32_t value) {
    (void)ctx;
    if (off == SIO_GPIO_IN) return;
    sio[off / 4] = value & ((1u << NUM_GPIO) - 1u);
}

static uint32_t timer_read(void *ctx, uint32_t off) {
    (void)ctx;
    if (off == TIMER_TIMERAWL) return (uint32_t)hal_now();
    return timer[off / 4];
}

static void timer_write(void *ctx, uint32_t off, uint32_t value) {
    (void)ctx;
    if (off == TIMER_TIMERAWL) return;
    if (off == TIMER_INTR) {
        timer[off / 4] &= ~value; /* W1C */
    } else if (off == TIMER_ALARM0) {
        timer[off / 4] = value;
        alarm_at = value;
        alarm_armed = true;
    } else {
        timer[off / 4] = value;
    }
    timer_update_irq();
}

static void timer_tick(void *ctx, uint64_t now) {
    (void)ctx;
    if (alarm_armed && (uint32_t)now == alarm_at) {
        alarm_armed = false;
        timer[TIMER_INTR / 4] |= TIMER_ALARM0_BIT;
        timer_update_irq();
    }
}

void periph_model_init(void) {
    memset(sio, 0, sizeof sio);
    memset(timer, 0, sizeof timer);
    alarm_armed = false;
    hal_map_regs(SIO_BASE, sio, 0x30 / 4, sio_read, sio_write, NULL, NULL);
    hal_map_regs(TIMER_BASE, timer, 0x40 / 4, timer_read, timer_write, timer_tick, NULL);
}

uint32_t sio_model_out(void) { return sio[SIO_GPIO_OUT / 4]; }
uint32_t sio_model_oe(void) { return sio[SIO_GPIO_OE / 4]; }
void timer_model_fire(void) {
    timer[TIMER_INTR / 4] |= TIMER_ALARM0_BIT;
    timer_update_irq();
}
uint32_t timer_model_intr(void) { return timer[TIMER_INTR / 4]; }
