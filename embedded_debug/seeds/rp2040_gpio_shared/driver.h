/* GPIO outputs shared between the main loop and a periodic heartbeat interrupt.
 * The heartbeat toggles the LED pin every period_us microseconds from the TIMER_IRQ_0 handler;
 * the main loop sets and clears other pins. Both update the same SIO_GPIO_OUT register. */
#ifndef DRIVER_H
#define DRIVER_H

#include <stdint.h>

/* Make pins in out_mask outputs driven low. Returns 0, or -1 if the mask names a pin >= 30. */
int gpio_init_outputs(uint32_t out_mask);
/* Drive pins in mask high / low, leaving every other pin unchanged. */
void gpio_set(uint32_t mask);
void gpio_clear(uint32_t mask);
/* Start the heartbeat on led_pin (must be an output set up by gpio_init_outputs): toggles every period_us.
 * Returns 0, or -1 if led_pin is not an output or period_us is 0. */
int heartbeat_start(uint32_t led_pin, uint32_t period_us);
/* Number of heartbeat toggles so far. */
uint32_t heartbeat_count(void);
void TIMER_IRQ_0_Handler(void);

#endif
