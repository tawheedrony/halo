#include "driver.h"

#include "periph.h"

#define REG(off) (USART1_BASE + (off))

static uint8_t rx_buf[UART_RX_BUF_SIZE];
static volatile uint32_t rx_head; /* written by the interrupt */
static volatile uint32_t rx_tail; /* written by the main loop */
static volatile uint32_t dropped;

int uart_init(uint32_t pclk_hz, uint32_t baud) {
    if (baud == 0 || baud > pclk_hz / 16u) return -1;
    rx_head = 0;
    rx_tail = 0;
    dropped = 0;
    sys_write32(0, REG(USART_CR1));
    sys_write32((pclk_hz + baud / 2u) / baud, REG(USART_BRR));
    irq_connect(USART1_IRQn, USART1_IRQHandler);
    sys_write32(USART_CR1_UE | USART_CR1_TE | USART_CR1_RE | USART_CR1_RXNEIE, REG(USART_CR1));
    irq_enable(USART1_IRQn);
    return 0;
}

int uart_write(const uint8_t *buf, size_t len, uint32_t timeout_ms) {
    for (size_t i = 0; i < len; i++) {
        uint32_t start = hal_millis();
        while (!(sys_read32(REG(USART_SR)) & USART_SR_TXE)) {
            if (hal_millis() - start >= timeout_ms) return -1;
        }
        sys_write32(buf[i], REG(USART_DR));
    }
    return (int)len;
}

size_t uart_available(void) {
    return (rx_head - rx_tail) & (UART_RX_BUF_SIZE - 1u);
}

int uart_read_byte(uint8_t *out) {
    if (rx_head == rx_tail) return -1;
    *out = rx_buf[rx_tail];
    rx_tail = (rx_tail + 1u) & (UART_RX_BUF_SIZE - 1u);
    return 0;
}

uint32_t uart_dropped(void) { return dropped; }

void USART1_IRQHandler(void) {
    uint32_t sr = sys_read32(REG(USART_SR));
    if (sr & (USART_SR_RXNE | USART_SR_ORE)) {
        uint8_t byte = (uint8_t)sys_read32(REG(USART_DR)); /* clears RXNE, and ORE after the SR read */
        if (sr & USART_SR_ORE) dropped++;
        if (sr & USART_SR_RXNE) {
            uint32_t next = (rx_head + 1u) & (UART_RX_BUF_SIZE - 1u);
            if (next == rx_tail) {
                dropped++;
            } else {
                rx_buf[rx_head] = byte;
                rx_head = next;
            }
        }
    }
}
