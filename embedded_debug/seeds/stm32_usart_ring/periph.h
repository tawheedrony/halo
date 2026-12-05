/* STM32F4-style USART1 register map (subset). Access registers only through sys_read32/sys_write32.
 *
 * SR  (0x00) status, read-only except as noted:
 *   RXNE (bit 5) a received byte waits in DR. Cleared by reading DR.
 *   TC   (bit 6) transmission complete.
 *   TXE  (bit 7) DR can take the next byte. Cleared by writing DR; set again once the byte has
 *                moved to the shift register (USART_TX_CYCLES cycles later). If TE or UE is
 *                cleared before then, TXE stays clear until the next write with TE=1.
 *   ORE  (bit 3) overrun: a byte arrived while RXNE was still set and was lost. Cleared by the
 *                sequence "read SR, then read DR".
 * DR  (0x04) data. Read: received byte. Write: byte to transmit (only while TE=1).
 * BRR (0x08) baud divider, oversampling by 16: BRR = round(PCLK / baud), mantissa in [15:4],
 *            fraction in [3:0].
 * CR1 (0x0C) control: UE (bit 13) enable, TE (bit 3) transmitter, RE (bit 2) receiver,
 *            RXNEIE (bit 5) interrupt on RXNE or ORE, TXEIE (bit 7) interrupt on TXE.
 */
#ifndef PERIPH_H
#define PERIPH_H

#include "hal.h"

#define USART1_BASE 0x40011000u
#define USART1_IRQn 37

#define USART_SR 0x00u
#define USART_DR 0x04u
#define USART_BRR 0x08u
#define USART_CR1 0x0Cu

#define USART_SR_ORE (1u << 3)
#define USART_SR_RXNE (1u << 5)
#define USART_SR_TC (1u << 6)
#define USART_SR_TXE (1u << 7)

#define USART_CR1_RE (1u << 2)
#define USART_CR1_TE (1u << 3)
#define USART_CR1_RXNEIE (1u << 5)
#define USART_CR1_TXEIE (1u << 7)
#define USART_CR1_UE (1u << 13)

#define USART_TX_CYCLES 10u

#endif
