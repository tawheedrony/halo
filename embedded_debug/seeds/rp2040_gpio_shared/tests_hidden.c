#include "driver.h"
#include "periph.h"
#include "periph_model.h"
#include "test.h"

#define LED 25u
#define PIN (1u << 3)

static void setup(void) {
    hal_test_reset();
    gpio_init_outputs(PIN | (1u << LED) | (1u << 7));
    heartbeat_start(LED, 1000000u); /* far away: only injected interrupts fire */
}

TEST(init_rejects_bad_pins) {
    ASSERT_EQ(gpio_init_outputs(1u << 30), -1);
    ASSERT_EQ(sio_model_oe(), 0);
    ASSERT_EQ(gpio_init_outputs(1u << 29), 0);
}

TEST(init_keeps_other_outputs) {
    gpio_init_outputs(1u << 2);
    gpio_set(1u << 2);
    gpio_init_outputs(1u << 9);
    ASSERT_EQ(sio_model_oe(), (1u << 2) | (1u << 9));
    ASSERT_EQ(sio_model_out(), 1u << 2);
}

TEST(heartbeat_rejects_bad_args) {
    gpio_init_outputs(1u << 4);
    ASSERT_EQ(heartbeat_start(5, 100), -1);
    ASSERT_EQ(heartbeat_start(4, 0), -1);
    ASSERT_EQ(heartbeat_start(30, 100), -1);
    ASSERT_EQ(heartbeat_start(4, 100), 0);
}

TEST(heartbeat_period_is_steady) {
    gpio_init_outputs(1u << LED);
    heartbeat_start(LED, 50);
    hal_delay_us(50 * 10 + 5);
    ASSERT_EQ(heartbeat_count(), 10);
    ASSERT_EQ(timer_model_intr() & TIMER_ALARM0_BIT, 0);
}

TEST(heartbeat_leaves_other_pins) {
    gpio_init_outputs(PIN | (1u << LED));
    gpio_set(PIN);
    heartbeat_start(LED, 20);
    hal_delay_us(20 * 3 + 2);
    ASSERT_EQ(sio_model_out(), PIN | (1u << LED));
}

TEST(set_is_atomic_against_heartbeat) {
    for (uint64_t k = 1; k <= 8; k++) {
        setup();
        hal_inject_irq_after(k, TIMER_IRQ_0);
        gpio_set(PIN);
        hal_advance(2);
        ASSERT_EQ(heartbeat_count(), 1);
        ASSERT_EQ(sio_model_out(), PIN | (1u << LED));
    }
}

TEST(clear_is_atomic_against_heartbeat) {
    for (uint64_t k = 1; k <= 8; k++) {
        setup();
        gpio_set(PIN | (1u << 7));
        hal_inject_irq_after(k, TIMER_IRQ_0);
        gpio_clear(PIN);
        hal_advance(2);
        ASSERT_EQ(heartbeat_count(), 1);
        ASSERT_EQ(sio_model_out(), (1u << 7) | (1u << LED));
    }
}

TEST(init_is_atomic_against_heartbeat) {
    for (uint64_t k = 1; k <= 8; k++) {
        setup();
        hal_inject_irq_after(k, TIMER_IRQ_0);
        gpio_init_outputs(1u << 12);
        hal_advance(2);
        ASSERT_EQ(heartbeat_count(), 1);
        ASSERT_EQ(sio_model_out(), 1u << LED);
        ASSERT_TRUE(sio_model_oe() & (1u << 12));
    }
}

TEST(alarm_flag_cleared_each_time) {
    gpio_init_outputs(1u << LED);
    timer_model_fire(); /* a stale flag from before start must not toggle at once */
    heartbeat_start(LED, 30);
    ASSERT_EQ(heartbeat_count(), 0);
    hal_delay_us(31);
    ASSERT_EQ(timer_model_intr() & TIMER_ALARM0_BIT, 0);
    ASSERT_EQ(heartbeat_count(), 1);
}

TEST(no_stray_accesses) {
    setup();
    gpio_set(PIN);
    gpio_clear(PIN);
    hal_delay_us(10);
    ASSERT_EQ(hal_unmapped_accesses(), 0);
}
