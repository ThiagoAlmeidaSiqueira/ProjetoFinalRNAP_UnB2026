/*
 * Inferencia da ancora no ESP32-S3 + cartao de conhecimento no SD.
 *
 *   flash  : particao "anchor" (model.bin int4, lida por mmap/XIP, fixa)
 *   SD     : manifesto + centroides + banco hierarquico (permutavel a quente)
 *
 * Protocolo serial (uma linha por comando):
 *   G            teste-ouro contra golden.json
 *   T id id ...  forward dos tokens, devolve top-5
 *   B n          benchmark com n tokens
 *   C            remonta o cartao e valida contra a ancora da flash
 *   U            ejeta o cartao
 *   S            estado do dispositivo
 *   H            ajuda
 */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_psram.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mbedtls/sha256.h"
#include "sdmmc_cmd.h"
#include "spi_flash_mmap.h"

#define PIN_CS 10
#define PIN_MOSI 11
#define PIN_SCK 12
#define PIN_MISO 13
#define MOUNT_POINT "/sdcard"
#define MAXT 16

#define D CFG_D_MODEL
#define FF CFG_D_FF
#define NH CFG_N_HEADS
#define HD CFG_HEAD_DIM
#define V CFG_VOCAB

typedef struct {
    const char *name;
    uint32_t off;
    uint32_t packed;
    uint32_t n;
    uint16_t rows;
    uint16_t cols;
} tensor_t;

#include "golden_ref.h"
#include "led.h"
#include "model_layout.h"

static const uint8_t *g_W = NULL;
static const uint8_t *g_flash_W = NULL;
static uint8_t *g_mirror = NULL;
static float g_inv_freq[HD / 2];
static float g_n1[LAYER_COUNT][D];
static float g_n2[LAYER_COUNT][D];
static float g_nf[D];

static float *g_x, *g_xn, *g_q, *g_k, *g_v, *g_ao, *g_h1, *g_h2;
static float g_logits[V];

static char g_anchor_sha[65];
static bool g_anchor_verified = false;
static sdmmc_card_t *g_card = NULL;
static char g_card_info[96] = "nao montado";

static inline uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

static inline float h2f(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -1;
            do {
                mant <<= 1;
                e++;
            } while ((mant & 0x400u) == 0);
            bits = sign | ((uint32_t)(112 - e) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static const float QF[16] = {-8, -7, -6, -5, -4, -3, -2, -1,
                             0,  1,  2,  3,  4,  5,  6,  7};

static void matvec(const uint8_t *restrict W, int ti, const float *restrict x,
                   float *restrict y)
{
    const tensor_t *t = &LAYOUT[ti];
    const uint8_t *restrict packed = W + t->off;
    const uint8_t *restrict scales = packed + t->packed;
    const int rows = t->rows, cols = t->cols;

    for (int r = 0; r < rows; r++) {
        const uint32_t start = (uint32_t)r * (uint32_t)cols;
        const uint32_t end = start + (uint32_t)cols;
        uint32_t idx = start;
        float acc = 0.0f;

        while (idx < end) {
            const uint32_t g = idx >> 6;
            const float s = h2f(rd16(scales + 2 * g));
            uint32_t stop = (g + 1) << 6;
            if (stop > end) {
                stop = end;
            }
            if (stop - idx < 64) {
                for (; idx < stop; idx++) {
                    const uint8_t b = packed[idx >> 1];
                    const int q = (idx & 1u) ? (int)(b >> 4) : (int)(b & 0x0F);
                    acc += QF[q] * s * x[idx - start];
                }
                continue;
            }
            {
                const uint8_t *pk = packed + (idx >> 1);
                const float *xp = x + (idx - start);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int k = 0; k < 16; k++) {
                    const uint8_t b0 = pk[2 * k];
                    const uint8_t b1 = pk[2 * k + 1];
                    a0 += QF[b0 & 0x0F] * xp[4 * k];
                    a1 += QF[b0 >> 4] * xp[4 * k + 1];
                    a2 += QF[b1 & 0x0F] * xp[4 * k + 2];
                    a3 += QF[b1 >> 4] * xp[4 * k + 3];
                }
                acc += ((a0 + a1) + (a2 + a3)) * s;
                idx += 64;
            }
        }
        y[r] = acc;
    }
}

static void dequant_row(int ti, int r, float *y)
{
    const tensor_t *t = &LAYOUT[ti];
    const uint8_t *packed = g_W + t->off;
    const uint8_t *scales = packed + t->packed;
    uint32_t idx = (uint32_t)r * (uint32_t)t->cols;
    for (int c = 0; c < t->cols; c++, idx++) {
        float s = h2f(rd16(scales + 2 * (idx >> 6)));
        uint8_t b = packed[idx >> 1];
        int q = (idx & 1u) ? (int)(b >> 4) : (int)(b & 0x0F);
        y[c] = (float)(q - 8) * s;
    }
}

static void rmsnorm(const float *x, const float *w, float *y, int n)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) {
        ss += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(ss / (float)n + CFG_RMS_EPS);
    for (int i = 0; i < n; i++) {
        y[i] = w[i] * x[i] * inv;
    }
}

static void rope(float *q, int pos, int hd)
{
    for (int i = 0; i < hd / 2; i++) {
        float a = (float)pos * g_inv_freq[i];
        float c = cosf(a), s = sinf(a);
        float x1 = q[i], x2 = q[i + hd / 2];
        q[i] = x1 * c - x2 * s;
        q[i + hd / 2] = x2 * c + x1 * s;
    }
}

static float dot(const float *a, const float *b, int n)
{
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

static void forward(const int *ids, int T, float *logits)
{
    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
    for (int t = 0; t < T; t++) {
        dequant_row(IDX_EMBED, ids[t], g_x + t * D);
    }

    for (int l = 0; l < LAYER_COUNT; l++) {
        led_busy(l);
        const int i_q = IDX_LAYER(l, 1), i_k = IDX_LAYER(l, 2), i_v = IDX_LAYER(l, 3);
        const int i_o = IDX_LAYER(l, 4), i_gate = IDX_LAYER(l, 6);
        const int i_up = IDX_LAYER(l, 7), i_down = IDX_LAYER(l, 8);

        for (int t = 0; t < T; t++) {
            rmsnorm(g_x + t * D, g_n1[l], g_xn + t * D, D);
            matvec(g_W, i_q, g_xn + t * D, g_q + t * D);
            matvec(g_W, i_k, g_xn + t * D, g_k + t * D);
            matvec(g_W, i_v, g_xn + t * D, g_v + t * D);
            for (int h = 0; h < NH; h++) {
                rope(g_q + t * D + h * HD, t, HD);
                rope(g_k + t * D + h * HD, t, HD);
            }
        }

        memset(g_ao, 0, (size_t)T * D * sizeof(float));
        float probs[MAXT];
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                const int base = h * HD;
                float maxv = -INFINITY;
                for (int j = 0; j <= t; j++) {
                    float s = dot(g_q + t * D + base, g_k + j * D + base, HD) * inv_sqrt_hd;
                    probs[j] = s;
                    if (s > maxv) {
                        maxv = s;
                    }
                }
                float sum = 0.0f;
                for (int j = 0; j <= t; j++) {
                    float e = expf(probs[j] - maxv);
                    probs[j] = e;
                    sum += e;
                }
                for (int j = 0; j <= t; j++) {
                    probs[j] /= sum;
                }
                for (int d2 = 0; d2 < HD; d2++) {
                    float acc = 0.0f;
                    for (int j = 0; j <= t; j++) {
                        acc += probs[j] * g_v[j * D + base + d2];
                    }
                    g_ao[t * D + base + d2] = acc;
                }
            }
        }

        for (int t = 0; t < T; t++) {
            matvec(g_W, i_o, g_ao + t * D, g_xn + t * D);
            for (int c = 0; c < D; c++) {
                g_x[t * D + c] += g_xn[t * D + c];
            }
            rmsnorm(g_x + t * D, g_n2[l], g_xn + t * D, D);
            matvec(g_W, i_gate, g_xn + t * D, g_h1 + t * FF);
            matvec(g_W, i_up, g_xn + t * D, g_h2 + t * FF);
            for (int j = 0; j < FF; j++) {
                float g = g_h1[t * FF + j];
                g_h2[t * FF + j] = (g / (1.0f + expf(-g))) * g_h2[t * FF + j];
            }
            matvec(g_W, i_down, g_h2 + t * FF, g_xn + t * D);
            for (int c = 0; c < D; c++) {
                g_x[t * D + c] += g_xn[t * D + c];
            }
        }
    }

    rmsnorm(g_x + (T - 1) * D, g_nf, g_xn + (T - 1) * D, D);
    matvec(g_W, IDX_EMBED, g_xn + (T - 1) * D, logits);
}

/* ---------------- cartao ---------------- */

static void sha256_hex(const uint8_t *data, size_t len, char out[65])
{
    unsigned char d[32];
    mbedtls_sha256(data, len, d, 0);
    for (int i = 0; i < 32; i++) {
        sprintf(out + i * 2, "%02x", d[i]);
    }
    out[64] = '\0';
}

static bool sd_mount(void)
{
    if (g_card != NULL) {
        return true;
    }
    esp_vfs_fat_sdmmc_mount_config_t mc = {
        .format_if_mount_failed = false,
        .max_files = 5,
        .allocation_unit_size = 16 * 1024,
    };
    spi_bus_config_t bus = {
        .mosi_io_num = PIN_MOSI,
        .miso_io_num = PIN_MISO,
        .sclk_io_num = PIN_SCK,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = 4000,
    };
    if (spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO) != ESP_OK) {
        snprintf(g_card_info, sizeof(g_card_info), "SPI indisponivel");
        return false;
    }
    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.slot = SPI2_HOST;
    host.max_freq_khz = 20000;
    sdspi_device_config_t slot = SDSPI_DEVICE_CONFIG_DEFAULT();
    slot.gpio_cs = PIN_CS;
    slot.host_id = SPI2_HOST;
    if (esp_vfs_fat_sdspi_mount(MOUNT_POINT, &host, &slot, &mc, &g_card) != ESP_OK) {
        spi_bus_free(SPI2_HOST);
        g_card = NULL;
        snprintf(g_card_info, sizeof(g_card_info), "montagem falhou");
        return false;
    }
    return true;
}

static void sd_unmount(void)
{
    if (g_card != NULL) {
        esp_vfs_fat_sdcard_unmount(MOUNT_POINT, g_card);
        spi_bus_free(SPI2_HOST);
        g_card = NULL;
        snprintf(g_card_info, sizeof(g_card_info), "ejetado");
    }
}

static bool json_str(const char *json, const char *key, char *out, size_t n)
{
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (p == NULL) {
        return false;
    }
    p = strchr(p + strlen(pat), '"');
    if (p == NULL) {
        return false;
    }
    const char *e = strchr(++p, '"');
    if (e == NULL) {
        return false;
    }
    size_t len = (size_t)(e - p);
    if (len >= n) {
        len = n - 1;
    }
    memcpy(out, p, len);
    out[len] = '\0';
    return true;
}

static long json_int_from(const char *json, const char *key, long dflt)
{
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (p == NULL) {
        return dflt;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == NULL) {
        return dflt;
    }
    return strtol(p + 1, NULL, 10);
}

static double json_double_from(const char *json, const char *key, double dflt)
{
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (p == NULL) {
        return dflt;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == NULL) {
        return dflt;
    }
    return strtod(p + 1, NULL);
}

static const char *json_bool_from(const char *json, const char *key, const char *dflt)
{
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (p == NULL) {
        return dflt;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == NULL) {
        return dflt;
    }
    p++;
    while (*p == ' ') {
        p++;
    }
    if (strncmp(p, "true", 4) == 0) {
        return "true";
    }
    if (strncmp(p, "false", 5) == 0) {
        return "false";
    }
    return dflt;
}

static char *read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len != NULL) {
        *out_len = got;
    }
    return buf;
}

static bool card_check(void)
{
    if (!sd_mount()) {
        printf("[cartao] %s\n", g_card_info);
        return false;
    }
    size_t len = 0;
    char *manifest = read_file(MOUNT_POINT "/manifest.json", &len);
    if (manifest == NULL) {
        snprintf(g_card_info, sizeof(g_card_info), "sem manifest.json");
        printf("[cartao] %s â€” conteudo da raiz:\n", g_card_info);
        DIR *dir = opendir(MOUNT_POINT);
        if (dir != NULL) {
            struct dirent *e;
            while ((e = readdir(dir)) != NULL) {
                if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) {
                    continue;
                }
                char path[300];
                struct stat st;
                snprintf(path, sizeof(path), "%s/%s", MOUNT_POINT, e->d_name);
                if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
                    printf("[cartao]   %-28s <dir>\n", e->d_name);
                } else if (stat(path, &st) == 0) {
                    printf("[cartao]   %-28s %ld bytes\n", e->d_name, (long)st.st_size);
                } else {
                    printf("[cartao]   %s\n", e->d_name);
                }
            }
            closedir(dir);
        }
        return false;
    }

    char fmt[32] = "", fp[80] = "", embedder[32] = "";
    json_str(manifest, "format", fmt, sizeof(fmt));
    json_str(manifest, "fingerprint_sha256", fp, sizeof(fp));
    json_str(manifest, "embedder", embedder, sizeof(embedder));
    const char *frozen = json_bool_from(manifest, "frozen", "?");

    bool ok_fmt = strcmp(fmt, "hier-mem-card/v1") == 0;
    bool ok_anchor = g_anchor_sha[0] != '\0' && strcmp(fp, g_anchor_sha) == 0;
    g_anchor_verified = ok_anchor;

    const char *bank = strstr(manifest, "\"bank\"");
    if (bank == NULL) {
        bank = manifest;
    }
    long l1 = json_int_from(strstr(bank, "\"l1\"") ? strstr(bank, "\"l1\"") : bank, "blocks", -1);
    long l2 = json_int_from(strstr(bank, "\"l2\"") ? strstr(bank, "\"l2\"") : bank, "blocks", -1);
    long l3 = json_int_from(strstr(bank, "\"l3\"") ? strstr(bank, "\"l3\"") : bank, "blocks", -1);
    double total = json_double_from(manifest, "MiB", -1.0);

    snprintf(g_card_info, sizeof(g_card_info), "%s (%s)",
             ok_anchor ? "valido" : "RECUSADO", ok_fmt ? "formato ok" : "formato desconhecido");

    printf("[cartao] formato=%s embedder=%s ancora_congelada=%s\n", fmt, embedder, frozen);
    printf("[cartao] fingerprint do cartao = %.16s...\n", fp);
    printf("[cartao] fingerprint da flash  = %.16s...\n", g_anchor_sha);
    printf("[cartao] banco: L1=%ld L2=%ld L3=%ld blocos (%.1f MiB no cartao)\n",
           l1, l2, l3, total);
    printf("[cartao] verificacao=%s%s\n", ok_anchor ? "CONFERE" : "DIVERGE",
           ok_anchor ? " -> cartao aceito" : " -> cartao recusado (ancora diferente)");
    printf("[cartao] tokenizer: nao verificavel no dispositivo (nao ha tokenizer na flash)\n");
    free(manifest);
    return ok_anchor && ok_fmt;
}

/* ---------------- testes ---------------- */

static void golden_test(void)
{
    int64_t t0 = esp_timer_get_time();
    forward(GOLDEN_TOKENS, GOLDEN_N, g_logits);
    int64_t dt = esp_timer_get_time() - t0;

    double max_abs = 0.0, sum_abs = 0.0;
    for (int i = 0; i < GOLDEN_LOGITS_N; i++) {
        double d = fabs((double)g_logits[i] - (double)GOLDEN_LOGITS[i]);
        sum_abs += d;
        if (d > max_abs) {
            max_abs = d;
        }
    }
    int arg_dev = 0, arg_ref = 0;
    for (int i = 1; i < GOLDEN_LOGITS_N; i++) {
        if (g_logits[i] > g_logits[arg_dev]) {
            arg_dev = i;
        }
        if (GOLDEN_LOGITS[i] > GOLDEN_LOGITS[arg_ref]) {
            arg_ref = i;
        }
    }
    printf("[ouro] %d tokens em %lld ms (%.0f ms/token)\n", GOLDEN_N,
           (long long)(dt / 1000), (double)dt / 1000.0 / GOLDEN_N);
    printf("[ouro] logits[0..%d]: max|dif|=%.5f media|dif|=%.5f\n",
           GOLDEN_LOGITS_N - 1, max_abs, sum_abs / GOLDEN_LOGITS_N);
    printf("[ouro] top-1 ref=%d dev=%d %s\n", arg_ref, arg_dev,
           arg_ref == arg_dev ? "IGUAL" : "DIFERENTE");
    printf("[ouro] amostra ref/dev:");
    for (int i = 0; i < 4; i++) {
        printf(" %.4f/%.4f", GOLDEN_LOGITS[i], g_logits[i]);
    }
    printf("\n");
    printf("[ouro] veredito=%s\n", max_abs < 0.5 ? "OK (int4)" : (max_abs < 2.0 ? "PROXIMO" : "DIVERGE"));
    led_idle();
}

static void top5(void)
{
    int idx[5] = {-1, -1, -1, -1, -1};
    for (int v = 0; v < V; v++) {
        for (int k = 0; k < 5; k++) {
            if (idx[k] < 0 || g_logits[v] > g_logits[idx[k]]) {
                for (int m = 4; m > k; m--) {
                    idx[m] = idx[m - 1];
                }
                idx[k] = v;
                break;
            }
        }
    }
    for (int k = 0; k < 5; k++) {
        printf("TOK %d %.6f\n", idx[k], g_logits[idx[k]]);
    }
}

static void bench(int n)
{
    if (n < 1) {
        n = 1;
    }
    if (n > MAXT) {
        n = MAXT;
    }
    int ids[MAXT];
    for (int i = 0; i < n; i++) {
        ids[i] = (i * 137 + 11) % V;
    }
    int64_t t0 = esp_timer_get_time();
    forward(ids, n, g_logits);
    int64_t dt = esp_timer_get_time() - t0;
    double macs = (double)n * (double)LAYER_COUNT *
                  (4.0 * D * D + 3.0 * D * FF);
    printf("[bench] %d tokens em %lld ms -> %.1f ms/token, %.3f tok/s, %.1f Mop/s\n", n,
           (long long)(dt / 1000), (double)dt / 1000.0 / n,
           (double)n * 1e6 / (double)dt, macs * 2.0 / (double)dt);
    led_idle();
}

static bool mirror_anchor(void)
{
    if (g_mirror != NULL) {
        g_W = g_mirror;
        return true;
    }
    g_mirror = heap_caps_malloc(MODEL_BYTES, MALLOC_CAP_SPIRAM);
    if (g_mirror == NULL) {
        printf("[ancora] sem PSRAM livre para espelhar o modelo\n");
        return false;
    }
    int64_t t0 = esp_timer_get_time();
    memcpy(g_mirror, g_flash_W, MODEL_BYTES);
    int64_t dt = esp_timer_get_time() - t0;
    printf("[ancora] espelho PSRAM: %u bytes em %lld ms (%.1f MB/s)\n",
           (unsigned)MODEL_BYTES, (long long)(dt / 1000),
           (double)MODEL_BYTES / (double)dt);
    g_W = g_mirror;
    return true;
}

static void unmirror_anchor(void)
{
    if (g_mirror != NULL) {
        heap_caps_free(g_mirror);
        g_mirror = NULL;
    }
    g_W = g_flash_W;
}

static void nll_check(const int *ids, int T)
{
    for (int t = 0; t < T; t++) {
        rmsnorm(g_x + t * D, g_nf, g_xn + t * D, D);
    }
    double nll = 0.0;
    int hits = 0;
    for (int t = 0; t + 1 < T; t++) {
        matvec(g_W, IDX_EMBED, g_xn + t * D, g_logits);
        float mx = g_logits[0];
        for (int v = 1; v < V; v++) {
            if (g_logits[v] > mx) {
                mx = g_logits[v];
            }
        }
        double se = 0.0;
        int arg = 0;
        for (int v = 0; v < V; v++) {
            se += exp((double)(g_logits[v] - mx));
            if (g_logits[v] > g_logits[arg]) {
                arg = v;
            }
        }
        if (arg == ids[t + 1]) {
            hits++;
        }
        nll += -((double)(g_logits[ids[t + 1]] - mx) - log(se));
    }
    int n = T - 1;
    printf("NLL %.5f %d %.4f\n", nll / n, n, exp(nll / n));
    printf("TOP1 %d %d\n", hits, n);
    printf("END\n");
}

static void status(void)
{
    printf("[estado] ancora=%s (%u bytes na particao 'anchor', fonte=%s)\n",
           g_anchor_sha[0] ? g_anchor_sha : "?", (unsigned)MODEL_BYTES,
           g_mirror ? "PSRAM" : "flash/XIP");
    printf("[estado] cartao=%s\n", g_card_info);
    printf("[estado] heap interno=%u KB  PSRAM=%u KB\n",
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

static void help(void)
{
    printf("G            teste-ouro (golden.json)\n");
    printf("T id id ...  forward dos tokens -> top-5\n");
    printf("P n id ...   gera n tokens (greedy) depois do prompt\n");
    printf("N id id ...  NLL por token e acerto top-1 (teacher forcing)\n");
    printf("B n          benchmark com n tokens (1..%d)\n", MAXT);
    printf("M            alterna ancora flash/XIP <-> espelho em PSRAM\n");
    printf("C            remonta e valida o cartao\n");
    printf("U            ejeta o cartao\n");
    printf("S            estado\n");
    printf("L            testa o LED RGB (GPIO38)\n");
    printf("H            ajuda\n");
}

/* ---------------- init ---------------- */

static bool load_anchor(void)
{
    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "anchor");
    if (part == NULL) {
        printf("[ancora] particao 'anchor' nao encontrada na tabela\n");
        return false;
    }
    if (part->size < MODEL_BYTES) {
        printf("[ancora] particao de %u bytes < modelo de %u bytes\n",
               (unsigned)part->size, (unsigned)MODEL_BYTES);
        return false;
    }
    const void *ptr = NULL;
    spi_flash_mmap_handle_t handle;
    esp_err_t err = esp_partition_mmap(part, 0, MODEL_BYTES, SPI_FLASH_MMAP_DATA, &ptr, &handle);
    if (err != ESP_OK) {
        printf("[ancora] mmap falhou: %s\n", esp_err_to_name(err));
        return false;
    }
    g_W = (const uint8_t *)ptr;
    g_flash_W = g_W;

    int64_t t0 = esp_timer_get_time();
    sha256_hex(g_W, MODEL_BYTES, g_anchor_sha);
    int64_t dt = esp_timer_get_time() - t0;
    printf("[ancora] %u bytes em mmap (XIP) Â· SHA-256 em %lld ms\n",
           (unsigned)MODEL_BYTES, (long long)(dt / 1000));
    printf("[ancora] sha256=%s\n", g_anchor_sha);

    for (int l = 0; l < LAYER_COUNT; l++) {
        dequant_row(IDX_LAYER(l, 0), 0, g_n1[l]);
        dequant_row(IDX_LAYER(l, 5), 0, g_n2[l]);
    }
    dequant_row(IDX_NORMF, 0, g_nf);
    for (int i = 0; i < HD / 2; i++) {
        g_inv_freq[i] = powf(CFG_ROPE_THETA, -2.0f * (float)i / (float)HD);
    }
    return true;
}

static bool alloc_buffers(void)
{
    const size_t d = (size_t)MAXT * D * sizeof(float);
    const size_t f = (size_t)MAXT * FF * sizeof(float);
    /* ativacoes pequenas na RAM interna; as grandes (FFN) na PSRAM */
    g_x = heap_caps_malloc(d, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_xn = heap_caps_malloc(d, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_q = heap_caps_malloc(d, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_k = heap_caps_malloc(d, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_v = heap_caps_malloc(d, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_ao = heap_caps_malloc(d, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_h1 = heap_caps_malloc(f, MALLOC_CAP_SPIRAM);
    g_h2 = heap_caps_malloc(f, MALLOC_CAP_SPIRAM);
    if (!g_x || !g_xn || !g_q || !g_k || !g_v || !g_ao || !g_h1 || !g_h2) {
        printf("[mem] falha ao alocar ativacoes\n");
        return false;
    }
    printf("[mem] ativacoes: %u KB internos + %u KB PSRAM\n",
           (unsigned)(6 * d / 1024), (unsigned)(2 * f / 1024));
    return true;
}

void app_main(void)
{
    esp_task_wdt_deinit();
    vTaskDelay(pdMS_TO_TICKS(300));
    usb_serial_jtag_driver_config_t usj = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    esp_err_t usj_err = usb_serial_jtag_driver_install(&usj);
    if (usj_err == ESP_OK) {
        usb_serial_jtag_vfs_use_driver();
        usb_serial_jtag_vfs_set_rx_line_endings(ESP_LINE_ENDINGS_CR);
        usb_serial_jtag_vfs_set_tx_line_endings(ESP_LINE_ENDINGS_CRLF);
    }
    setvbuf(stdin, NULL, _IONBF, 0);
    setvbuf(stdout, NULL, _IONBF, 0);

    printf("\n\n=== INFERENCIA ESP32-S3 Â· ancora na flash, cartao no SD ===\n");
    esp_chip_info_t info;
    esp_chip_info(&info);
    printf("[chip] ESP32-S3 rev v%d.%d Â· PSRAM %u KB Â· CPU %u MHz\n", info.revision / 100,
           info.revision % 100, (unsigned)(esp_psram_get_size() / 1024),
           (unsigned)CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);

    if (!load_anchor() || !alloc_buffers()) {
        printf("[fatal] bring-up da ancora falhou\n");
        led_error();
        return;
    }
    led_init();
    led_set(0, 8, 24);   /* azul: carregando/testando */
    golden_test();
    if (mirror_anchor()) {
        printf("[ancora] fonte=PSRAM (use M para alternar flash/XIP, B n para benchmark)\n");
    }

    if (sd_mount()) {
        printf("[cartao] montado em %s (SPI 20 MHz)\n", MOUNT_POINT);
        if (!card_check()) {
            led_error();
        }
    }
    status();
    led_idle();
    printf("READY\n");

    char line[512];
    while (fgets(line, sizeof(line), stdin) != NULL) {
        char *p = line;
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        switch (*p) {
        case 'G':
        case 'g':
            golden_test();
            break;
        case 'T':
        case 't': {
            int ids[MAXT];
            int n = 0;
            char *tok = strtok(p + 1, " \t\r\n");
            while (tok != NULL && n < MAXT) {
                ids[n++] = atoi(tok);
                tok = strtok(NULL, " \t\r\n");
            }
            if (n == 0) {
                printf("ERRO sem tokens\n");
                break;
            }
            int64_t t0 = esp_timer_get_time();
            forward(ids, n, g_logits);
            int64_t dt = esp_timer_get_time() - t0;
            printf("MS %lld %.1f\n", (long long)(dt / 1000), (double)dt / 1000.0 / n);
            top5();
            printf("END\n");
            led_idle();
            break;
        }
        case 'N':
        case 'n': {
            int ids[MAXT];
            int n = 0;
            char *tok = strtok(p + 1, " \t\r\n");
            while (tok != NULL && n < MAXT) {
                ids[n++] = atoi(tok);
                tok = strtok(NULL, " \t\r\n");
            }
            if (n < 2) {
                printf("ERRO uso: N id id ...\n");
                break;
            }
            forward(ids, n, g_logits);
            nll_check(ids, n);
            break;
        }
        case 'B':
        case 'b':
            bench(atoi(p + 1));
            break;
        case 'P':
        case 'p': {
            char *tok = strtok(p + 1, " \t\r\n");
            int gen = tok ? atoi(tok) : 0;
            int ids[MAXT];
            int n = 0;
            tok = strtok(NULL, " \t\r\n");
            while (tok != NULL && n < MAXT) {
                ids[n++] = atoi(tok);
                tok = strtok(NULL, " \t\r\n");
            }
            if (n == 0 || gen <= 0) {
                printf("ERRO uso: P <n> id id ...\n");
                break;
            }
            if (n + gen > MAXT) {
                gen = MAXT - n;
            }
            int64_t t0 = esp_timer_get_time();
            for (int k = 0; k < gen; k++) {
                forward(ids, n + k, g_logits);
                int best = 0;
                for (int v = 1; v < V; v++) {
                    if (g_logits[v] > g_logits[best]) {
                        best = v;
                    }
                }
                ids[n + k] = best;
                printf("GEN %d %.4f\n", best, g_logits[best]);
                led_token();
            }
            int64_t dt = esp_timer_get_time() - t0;
            printf("MS %lld %.1f\n", (long long)(dt / 1000), (double)dt / 1000.0 / gen);
            printf("END\n");
            led_idle();
            break;
        }
        case 'M':
        case 'm':
            if (g_mirror != NULL) {
                unmirror_anchor();
                printf("[ancora] fonte=flash/XIP\n");
            } else {
                mirror_anchor();
                printf("[ancora] fonte=PSRAM\n");
            }
            bench(4);
            break;
        case 'C':
        case 'c':
            sd_unmount();
            if (sd_mount()) {
                card_check();
            } else {
                printf("[cartao] %s\n", g_card_info);
            }
            break;
        case 'U':
        case 'u':
            sd_unmount();
            printf("[cartao] %s\n", g_card_info);
            break;
        case 'S':
        case 's':
            status();
            break;
        case 'L':
        case 'l':
            printf("[led] testando GPIO38: vermelho, verde, azul, branco\n");
            led_set(40, 0, 0);
            vTaskDelay(pdMS_TO_TICKS(350));
            led_set(0, 40, 0);
            vTaskDelay(pdMS_TO_TICKS(350));
            led_set(0, 0, 40);
            vTaskDelay(pdMS_TO_TICKS(350));
            led_set(40, 40, 40);
            vTaskDelay(pdMS_TO_TICKS(350));
            led_idle();
            printf("[led] fim do teste (se nada acendeu, o LED nao esta no GPIO38)\n");
            break;
        case 'H':
        case 'h':
            help();
            break;
        case '\r':
        case '\n':
        case '\0':
            break;
        default:
            printf("ERRO comando desconhecido (H para ajuda)\n");
            break;
        }
    }
}
