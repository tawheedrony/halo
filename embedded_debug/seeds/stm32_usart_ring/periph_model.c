#include <string.h>

#include "hal_model.h"
#include "periph.h"
#include "periph_model.h"

static uint32_t regs[4];
static uint8_t rx_data;
static uint8_t tx_log[512];
static size_t tx_len;
static uint64_t tx_done_at;
static bool tx_busy;
static bool ore_armed; /* SR was read while ORE was set: the next DR read clears ORE */

static void update_irq(void) {
    uint32_t sr = regs[0], cr1 = regs[3];
    bool rx = (cr1 & USART_CR1_RXNEIE) && (sr & (USART_SR_RXNE | USART_SR_ORE));
    bool tx = (cr1 & USART_CR1_TXEIE) && (sr & USART_SR_TXE);
    if ((cr1 & USART_CR1_UE) && (rx || tx))
        irq_pend(USART1_IRQn);
    else
        irq_unpend(USART1_IRQn);
}

static uint32_t on_read(void *ctx, uint32_t off) {
    (void)ctx;
    if (off == USART_SR) {
        ore_armed = (regs[0] & USART_SR_ORE) != 0;
        return regs[0];
    }
    if (off == USART_DR) {
        regs[0] &= ~USART_SR_RXNE;
        if (ore_armed) regs[0] &= ~USART_SR_ORE;
        ore_armed = false;
        update_irq();
        return rx_data;
    }
    return regs[off / 4];
}

static void on_write(void *ctx, uint32_t off, uint32_t value) {
    (void)ctx;
    if (off == USART_SR) return; /* read-only */
    if (off == USART_DR) {
        uint32_t cr1 = regs[3];
        if (!(cr1 & USART_CR1_UE) || !(cr1 & USART_CR1_TE) || !(regs[0] & USART_SR_TXE)) return;
        if (tx_len < sizeof tx_log) tx_log[tx_len++] = (uint8_t)value;
        regs[0] &= ~(USART_SR_TXE | USART_SR_TC);
        tx_busy = true;
        tx_done_at = hal_now() + USART_TX_CYCLES;
        update_irq();
        return;
    }
    regs[off / 4] = value;
    update_irq();
}

static void on_tick(void *ctx, uint64_t now) {
    (void)ctx;
    if (tx_busy && now >= tx_done_at) {
        tx_busy = false;
        /* a transmitter switched off mid-byte never reports the byte done */
        if ((regs[3] & USART_CR1_UE) && (regs[3] & USART_CR1_TE)) regs[0] |= USART_SR_TXE | USART_SR_TC;
        update_irq();
    }
}

void periph_model_init(void) {
    memset(regs, 0, sizeof regs);
    regs[0] = USART_SR_TXE | USART_SR_TC;
    rx_data = 0;
    tx_len = 0;
    tx_busy = false;
    ore_armed = false;
    hal_map_regs(USART1_BASE, regs, 4, on_read, on_write, on_tick, NULL);
}

void usart_model_rx(uint8_t byte) {
    if (!(regs[3] & USART_CR1_UE) || !(regs[3] & USART_CR1_RE)) return;
    if (regs[0] & USART_SR_RXNE) {
        regs[0] |= USART_SR_ORE;
    } else {
        rx_data = byte;
        regs[0] |= USART_SR_RXNE;
    }
    update_irq();
    hal_advance(1); /* let a pending interrupt run */
}

size_t usart_model_tx_log(uint8_t *out, size_t max) {
    size_t n = tx_len < max ? tx_len : max;
    memcpy(out, tx_log, n);
    return n;
}
uint32_t usart_model_brr(void) { return regs[2]; }
uint32_t usart_model_cr1(void) { return regs[3]; }
