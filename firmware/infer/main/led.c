/*
 * LED RGB (WS2812) da ESP32-S3-DevKitC-1 no GPIO48, controlado por RMT.
 * Um simbolo RMT por bit: T0H=0,3us T0L=0,9us / T1H=0,9us T1L=0,3us.
 */
#include "led.h"

#include "driver/rmt_encoder.h"
#include "driver/rmt_tx.h"
#include "esp_rom_sys.h"

#define LED_GPIO 38 /* ESP32-S3-DevKitC-1 v1.1 (WROOM-2): RGB em GPIO38 */
#define LED_RES_HZ 10000000 /* 1 tick = 0,1 us */

static rmt_channel_handle_t s_chan = NULL;
static rmt_encoder_handle_t s_enc = NULL;
static uint8_t s_ultimo[3] = {0, 0, 0};

void led_init(void)
{
    rmt_tx_channel_config_t cfg = {
        .gpio_num = LED_GPIO,
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = LED_RES_HZ,
        .mem_block_symbols = 64,
        .trans_queue_depth = 4,
    };
    if (rmt_new_tx_channel(&cfg, &s_chan) != ESP_OK) {
        s_chan = NULL;
        return;
    }
    rmt_copy_encoder_config_t ecfg = {0};
    if (rmt_new_copy_encoder(&ecfg, &s_enc) != ESP_OK) {
        s_chan = NULL;
        return;
    }
    if (rmt_enable(s_chan) != ESP_OK) {
        s_chan = NULL;
    }
}

void led_set(uint8_t r, uint8_t g, uint8_t b)
{
    if (s_chan == NULL) {
        return;
    }
    if (r == s_ultimo[0] && g == s_ultimo[1] && b == s_ultimo[2]) {
        return;
    }
    s_ultimo[0] = r;
    s_ultimo[1] = g;
    s_ultimo[2] = b;

    const uint8_t grb[3] = {g, r, b};
    rmt_symbol_word_t sym[24];
    int k = 0;
    for (int i = 0; i < 3; i++) {
        for (int bit = 7; bit >= 0; bit--) {
            const int um = (grb[i] >> bit) & 1;
            sym[k].level0 = 1;
            sym[k].duration0 = um ? 9 : 3;
            sym[k].level1 = 0;
            sym[k].duration1 = um ? 3 : 9;
            k++;
        }
    }
    rmt_transmit_config_t tc = {.loop_count = 0};
    if (rmt_transmit(s_chan, s_enc, sym, sizeof(sym), &tc) == ESP_OK) {
        rmt_tx_wait_all_done(s_chan, 20);
    }
}

void led_off(void)
{
    led_set(0, 0, 0);
}

void led_busy(int camada)
{
    /* alterna verde/ciano a cada camada (~36 ms) para dar a sensacao de varredura */
    if (camada & 1) {
        led_set(0, 18, 70);
    } else {
        led_set(0, 70, 25);
    }
}

void led_idle(void)
{
    led_set(24, 14, 0);
}

void led_token(void)
{
    led_set(110, 110, 110);
    esp_rom_delay_us(45000);
    led_busy(1);
}

void led_error(void)
{
    led_set(110, 0, 0);
}
