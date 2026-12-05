#include "driver.h"
#include "periph.h"
#include "periph_model.h"
#include "test.h"

TEST(init_makes_outputs_low) {
    ASSERT_EQ(gpio_init_outputs((1u << 3) | (1u << 25)), 0);
    ASSERT_EQ(sio_model_oe(), (1u << 3) | (1u << 25));
    ASSERT_EQ(sio_model_out(), 0);
}

TEST(set_and_clear_pins) {
    gpio_init_outputs(0xFu);
    gpio_set(0x5u);
    ASSERT_EQ(sio_model_out(), 0x5u);
    gpio_clear(0x1u);
    ASSERT_EQ(sio_model_out(), 0x4u);
}

TEST(heartbeat_toggles_led) {
    gpio_init_outputs(1u << 25);
    ASSERT_EQ(heartbeat_start(25, 100), 0);
    hal_delay_us(105);
    ASSERT_EQ(heartbeat_count(), 1);
    ASSERT_EQ(sio_model_out(), 1u << 25);
    hal_delay_us(100);
    ASSERT_EQ(heartbeat_count(), 2);
    ASSERT_EQ(sio_model_out(), 0);
}
