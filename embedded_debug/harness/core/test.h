/* Minimal test framework. Each TEST runs in its own forked process on a freshly reset chip
 * (hal_test_reset), so a crash, a sanitizer report or a hang fails only that test.
 *
 *   TEST(uart_sends_byte) { uart_init(); ASSERT_EQ(uart_send(0x41), 0); }
 */
#ifndef TEST_H
#define TEST_H

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include "hal_model.h"

typedef void (*test_fn)(void);
void test_register(const char *name, test_fn fn);
void test_fail(const char *file, int line, const char *msg);

#define TEST(name)                                                                  \
    static void name(void);                                                         \
    __attribute__((constructor)) static void test_register_##name(void) {           \
        test_register(#name, name);                                                 \
    }                                                                               \
    static void name(void)

#define ASSERT_TRUE(cond)                                                           \
    do {                                                                            \
        if (!(cond)) test_fail(__FILE__, __LINE__, "ASSERT_TRUE(" #cond ")");       \
    } while (0)

#define ASSERT_FALSE(cond) ASSERT_TRUE(!(cond))

#define TEST_CMP_(a, b, op, opname)                                                   \
    do {                                                                              \
        long long test_a_ = (long long)(a), test_b_ = (long long)(b);                 \
        if (!(test_a_ op test_b_)) {                                                  \
            char test_msg_[256];                                                      \
            snprintf(test_msg_, sizeof test_msg_,                                     \
                     opname "(" #a ", " #b "): %lld (0x%llx) vs %lld (0x%llx)",       \
                     test_a_, (unsigned long long)test_a_, test_b_,                   \
                     (unsigned long long)test_b_);                                    \
            test_fail(__FILE__, __LINE__, test_msg_);                                 \
        }                                                                             \
    } while (0)

#define ASSERT_EQ(a, b) TEST_CMP_(a, b, ==, "ASSERT_EQ")
#define ASSERT_NE(a, b) TEST_CMP_(a, b, !=, "ASSERT_NE")
#define ASSERT_LT(a, b) TEST_CMP_(a, b, <, "ASSERT_LT")
#define ASSERT_LE(a, b) TEST_CMP_(a, b, <=, "ASSERT_LE")
#define ASSERT_GT(a, b) TEST_CMP_(a, b, >, "ASSERT_GT")
#define ASSERT_GE(a, b) TEST_CMP_(a, b, >=, "ASSERT_GE")

#endif
