#pragma once

#include <stdint.h>

/* LED RGB endereçável (WS2812) da placa, via RMT. */
void led_init(void);
void led_set(uint8_t r, uint8_t g, uint8_t b);
void led_off(void);

/* cores de estado */
void led_busy(int camada);   /* anima enquanto um bloco é processado */
void led_idle(void);         /* âmbar fraco: pronto */
void led_token(void);        /* branco: token gerado */
void led_error(void);        /* vermelho: cartão recusado/erro */
