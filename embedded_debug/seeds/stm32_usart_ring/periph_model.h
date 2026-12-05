/* Test backdoor into the simulated USART1. Not part of the device: tests use it to play the
 * other end of the line. */
#ifndef PERIPH_MODEL_H
#define PERIPH_MODEL_H

#include <stddef.h>
#include <stdint.h>

/* A byte arrives on RX. If RXNE is still set, it is lost and ORE is set. */
void usart_model_rx(uint8_t byte);
/* Bytes that left the TX shift register so far, oldest first. Returns the count. */
size_t usart_model_tx_log(uint8_t *out, size_t max);
uint32_t usart_model_brr(void);
uint32_t usart_model_cr1(void);

#endif
