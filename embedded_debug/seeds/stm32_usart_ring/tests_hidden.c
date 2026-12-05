#include "driver.h"
#include "periph.h"
#include "periph_model.h"
#include "test.h"

TEST(init_rejects_bad_baud) {
    ASSERT_EQ(uart_init(16000000u, 0), -1);
    ASSERT_EQ(uart_init(16000000u, 1000001u), -1);
    ASSERT_EQ(uart_init(16000000u, 1000000u), 0);
    ASSERT_EQ(usart_model_brr(), 16);
}

TEST(brr_rounds_to_nearest) {
    uart_init(84000000u, 921600u); /* 91.15 -> 91 */
    ASSERT_EQ(usart_model_brr(), 91);
    uart_init(42000000u, 115200u); /* 364.58 -> 365 */
    ASSERT_EQ(usart_model_brr(), 365);
}

TEST(rx_interrupt_not_tx_interrupt) {
    uart_init(16000000u, 115200u);
    ASSERT_FALSE(usart_model_cr1() & USART_CR1_TXEIE);
}

TEST(write_long_message) {
    uart_init(16000000u, 115200u);
    uint8_t msg[40];
    for (int i = 0; i < 40; i++) msg[i] = (uint8_t)(i * 7 + 1);
    ASSERT_EQ(uart_write(msg, 40, 5), 40);
    uint8_t log[64];
    ASSERT_EQ(usart_model_tx_log(log, sizeof log), 40);
    for (int i = 0; i < 40; i++) ASSERT_EQ(log[i], msg[i]);
}

TEST(write_times_out_when_transmitter_off) {
    uart_init(16000000u, 115200u);
    sys_write32(0x41, USART1_BASE + USART_DR);                          /* TXE clears */
    sys_write32(USART_CR1_UE | USART_CR1_RE, USART1_BASE + USART_CR1); /* TE off: TXE never sets */
    const uint8_t msg[] = {1, 2};
    uint32_t t0 = hal_millis();
    ASSERT_EQ(uart_write(msg, 2, 3), -1);
    ASSERT_GE(hal_millis() - t0, 3);
    ASSERT_LE(hal_millis() - t0, 4);
}

TEST(write_timeout_across_millis_wrap) {
    uart_init(16000000u, 115200u);
    hal_set_millis(0xFFFFFFFEu);
    const uint8_t msg[] = {0x55, 0xAA, 0x5A};
    ASSERT_EQ(uart_write(msg, 3, 2), 3);
}

TEST(write_zero_length) {
    uart_init(16000000u, 115200u);
    ASSERT_EQ(uart_write(NULL, 0, 1), 0);
    uint8_t log[4];
    ASSERT_EQ(usart_model_tx_log(log, sizeof log), 0);
}

TEST(buffer_holds_size_minus_one_then_drops) {
    uart_init(16000000u, 115200u);
    for (int i = 0; i < 20; i++) usart_model_rx((uint8_t)i);
    ASSERT_EQ(uart_available(), UART_RX_BUF_SIZE - 1u);
    ASSERT_EQ(uart_dropped(), 20 - (UART_RX_BUF_SIZE - 1u));
    uint8_t b;
    for (uint32_t i = 0; i < UART_RX_BUF_SIZE - 1u; i++) {
        ASSERT_EQ(uart_read_byte(&b), 0);
        ASSERT_EQ(b, i);
    }
    ASSERT_EQ(uart_read_byte(&b), -1);
}

TEST(ring_wraps_many_times) {
    uart_init(16000000u, 115200u);
    uint8_t b;
    for (int i = 0; i < 100; i++) {
        usart_model_rx((uint8_t)(0x80 + i));
        usart_model_rx((uint8_t)i);
        ASSERT_EQ(uart_available(), 2);
        ASSERT_EQ(uart_read_byte(&b), 0);
        ASSERT_EQ(b, (uint8_t)(0x80 + i));
        ASSERT_EQ(uart_read_byte(&b), 0);
        ASSERT_EQ(b, (uint8_t)i);
    }
    ASSERT_EQ(uart_dropped(), 0);
}

TEST(overrun_counted_and_cleared) {
    uart_init(16000000u, 115200u);
    unsigned int key = irq_lock();
    usart_model_rx(0x11);
    usart_model_rx(0x22); /* lost: RXNE still set */
    irq_unlock(key);
    ASSERT_EQ(uart_available(), 1);
    ASSERT_EQ(uart_dropped(), 1);
    ASSERT_FALSE(sys_read32(USART1_BASE + USART_SR) & USART_SR_ORE);
    usart_model_rx(0x33);
    uint8_t b;
    ASSERT_EQ(uart_read_byte(&b), 0);
    ASSERT_EQ(b, 0x11);
    ASSERT_EQ(uart_read_byte(&b), 0);
    ASSERT_EQ(b, 0x33);
    ASSERT_EQ(uart_dropped(), 1);
}

TEST(reinit_clears_buffer) {
    uart_init(16000000u, 115200u);
    usart_model_rx(1);
    usart_model_rx(2);
    uart_init(16000000u, 115200u);
    ASSERT_EQ(uart_available(), 0);
    ASSERT_EQ(uart_dropped(), 0);
}

TEST(rx_during_transmit) {
    uart_init(16000000u, 115200u);
    const uint8_t msg[] = {9, 8, 7, 6};
    hal_inject_irq_after(3, USART1_IRQn); /* spurious interrupt mid-write must be harmless */
    ASSERT_EQ(uart_write(msg, 4, 5), 4);
    usart_model_rx(0x42);
    uint8_t b;
    ASSERT_EQ(uart_read_byte(&b), 0);
    ASSERT_EQ(b, 0x42);
    ASSERT_EQ(uart_available(), 0);
    ASSERT_EQ(hal_unmapped_accesses(), 0);
}
