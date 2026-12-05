/* Interrupt-driven USART1 driver: blocking transmit, received bytes buffered by the RX interrupt. */
#ifndef DRIVER_H
#define DRIVER_H

#include <stddef.h>
#include <stdint.h>

#define UART_RX_BUF_SIZE 16u /* power of two; holds at most UART_RX_BUF_SIZE - 1 bytes */

/* Program BRR for the baud rate (oversampling 16, rounded to nearest), enable the USART,
 * transmitter, receiver and RX interrupt. Returns 0, or -1 if baud is 0 or above pclk_hz / 16. */
int uart_init(uint32_t pclk_hz, uint32_t baud);
/* Send len bytes, waiting on TXE before each. Returns len, or -1 if TXE stays clear for
 * timeout_ms milliseconds while waiting for any one byte. */
int uart_write(const uint8_t *buf, size_t len, uint32_t timeout_ms);
/* Bytes waiting in the RX buffer. */
size_t uart_available(void);
/* Pop the oldest received byte. Returns 0, or -1 if the buffer is empty. */
int uart_read_byte(uint8_t *out);
/* Bytes lost so far: dropped because the buffer was full, or lost to a hardware overrun. */
uint32_t uart_dropped(void);
void USART1_IRQHandler(void);

#endif
