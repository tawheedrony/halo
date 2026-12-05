#include "driver.h"

#include "periph.h"

#define SIO(off) (SIO_BASE + (off))
#define TIMER(off) (TIMER_BASE + (off))

static uint32_t led_mask;
static uint32_t period;
static volatile uint32_t toggles;

int gpio_init_outputs(uint32_t out_mask) {
    if (out_mask >> NUM_GPIO) return -1;
    unsigned int key = irq_lock();
    sys_write32(sys_read32(SIO(SIO_GPIO_OUT)) & ~out_mask, SIO(SIO_GPIO_OUT));
    sys_write32(sys_read32(SIO(SIO_GPIO_OE)) | out_mask, SIO(SIO_GPIO_OE));
    irq_unlock(key);
    return 0;
}

void gpio_set(uint32_t mask) {
    unsigned int key = irq_lock();
    sys_set_bits(SIO(SIO_GPIO_OUT), mask);
    irq_unlock(key);
}

void gpio_clear(uint32_t mask) {
    unsigned int key = irq_lock();
    sys_clear_bits(SIO(SIO_GPIO_OUT), mask);
    irq_unlock(key);
}

int heartbeat_start(uint32_t led_pin, uint32_t period_us) {
    if (led_pin >= NUM_GPIO || period_us == 0) return -1;
    if (!(sys_read32(SIO(SIO_GPIO_OE)) & (1u << led_pin))) return -1;
    led_mask = 1u << led_pin;
    period = period_us;
    toggles = 0;
    irq_connect(TIMER_IRQ_0, TIMER_IRQ_0_Handler);
    sys_write32(TIMER_ALARM0_BIT, TIMER(TIMER_INTR));
    sys_write32(sys_read32(TIMER(TIMER_TIMERAWL)) + period, TIMER(TIMER_ALARM0));
    sys_set_bits(TIMER(TIMER_INTE), TIMER_ALARM0_BIT);
    irq_enable(TIMER_IRQ_0);
    return 0;
}

uint32_t heartbeat_count(void) { return toggles; }

void TIMER_IRQ_0_Handler(void) {
    sys_write32(TIMER_ALARM0_BIT, TIMER(TIMER_INTR));
    sys_write32(sys_read32(SIO(SIO_GPIO_OUT)) ^ led_mask, SIO(SIO_GPIO_OUT));
    toggles++;
    sys_write32(sys_read32(TIMER(TIMER_ALARM0)) + period, TIMER(TIMER_ALARM0));
}
