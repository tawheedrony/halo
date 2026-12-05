#include "driver.h"
#include "periph.h"
#include "periph_model.h"
#include "test.h"

TEST(init_programs_brr_and_enables) {
    ASSERT_EQ(uart_init(16000000u, 115200u), 0);
    ASSERT_EQ(usart_model_brr(), 139); /* 16e6 / 115200 = 138.9 -> 139 */
    uint32_t cr1 = usart_model_cr1();
    ASSERT_TRUE(cr1 & USART_CR1_UE);
    ASSERT_TRUE(cr1 & USART_CR1_TE);
    ASSERT_TRUE(cr1 & USART_CR1_RE);
    ASSERT_TRUE(cr1 & USART_CR1_RXNEIE);
}

TEST(write_sends_bytes_in_order) {
    uart_init(16000000u, 115200u);
    const uint8_t msg[] = {'h', 'i', '!'};
    ASSERT_EQ(uart_write(msg, 3, 10), 3);
    uint8_t log[8];
    ASSERT_EQ(usart_model_tx_log(log, sizeof log), 3);
    ASSERT_EQ(log[0], 'h');
    ASSERT_EQ(log[2], '!');
}

TEST(receive_two_bytes) {
    uart_init(16000000u, 9600u);
    usart_model_rx(0x10);
    usart_model_rx(0x20);
    ASSERT_EQ(uart_available(), 2);
    uint8_t b = 0;
    ASSERT_EQ(uart_read_byte(&b), 0);
    ASSERT_EQ(b, 0x10);
    ASSERT_EQ(uart_read_byte(&b), 0);
    ASSERT_EQ(b, 0x20);
    ASSERT_EQ(uart_read_byte(&b), -1);
}
