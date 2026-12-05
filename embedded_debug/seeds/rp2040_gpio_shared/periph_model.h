/* Test backdoor into the simulated SIO and timer. */
#ifndef PERIPH_MODEL_H
#define PERIPH_MODEL_H

#include <stdint.h>

uint32_t sio_model_out(void);
uint32_t sio_model_oe(void);
/* Make the alarm interrupt pending now, as if the counter had reached ALARM0. */
void timer_model_fire(void);
uint32_t timer_model_intr(void);

#endif
