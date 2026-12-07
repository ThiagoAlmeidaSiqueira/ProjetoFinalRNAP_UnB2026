#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_mac.h"
#include "esp_psram.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mbedtls/sha256.h"
#include "sdmmc_cmd.h"

#define PIN_CS 10
#define PIN_MOSI 11
#define PIN_SCK 12
#define PIN_MISO 13
#define MOUNT_POINT "/sdcard"

static const char *EXPECTED_SHA =
    "06f66bc30fb92898d330bc517d62c9a2071b95258ee0eed5511260a48625bce1";

static void print_chip(void)
{
    esp_chip_info_t info;
    esp_chip_info(&info);
    uint32_t flash = 0;
    esp_flash_get_size(NULL, &flash);
    uint8_t mac[6] = {0};
    esp_read_mac(mac, ESP_MAC_WIFI_STA);

    printf("[chip] modelo=ESP32-S3 nucleos=%d revisao=v%d.%d flash=%lu MB\n",
           info.cores, info.revision / 100, info.revision % 100,
           (unsigned long)(flash / (1024 * 1024)));
    printf("[chip] MAC=%02X:%02X:%02X:%02X:%02X:%02X\n",
           mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
    printf("[mem] PSRAM inicializada=%s tamanho=%u KB\n",
           esp_psram_is_initialized() ? "sim" : "nao",
           (unsigned)(esp_psram_get_size() / 1024));
    printf("[mem] heap interno=%u KB livre, PSRAM=%u KB livre de %u KB\n",
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024),
           (unsigned)(heap_caps_get_total_size(MALLOC_CAP_SPIRAM) / 1024));
}

static void bench_psram(void)
{
    const size_t bytes = 8 * 1024 * 1024;
    volatile uint32_t *buf = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM);
    if (buf == NULL) {
        printf("[bench] PSRAM: sem 8 MB contiguos\n");
        return;
    }
    const size_t words = bytes / 4;
    const int iters = 20;
    int64_t t0 = esp_timer_get_time();
    for (int it = 0; it < iters; it++) {
        for (size_t i = 0; i < words; i++) {
            buf[i] = (uint32_t)(i + it);
        }
    }
    int64_t dt = esp_timer_get_time() - t0;
    uint32_t sum = 0;
    int64_t t1 = esp_timer_get_time();
    for (size_t i = 0; i < words; i++) {
        sum += buf[i];
    }
    int64_t dt_read = esp_timer_get_time() - t1;
    double mb = (double)bytes * iters / (1024.0 * 1024.0);
    double mb_read = (double)bytes / (1024.0 * 1024.0);
    printf("[bench] PSRAM escrita: %.1f MB/s · leitura: %.1f MB/s (soma=%lu)\n",
           mb * 1e6 / (double)dt, mb_read * 1e6 / (double)dt_read, (unsigned long)sum);
    heap_caps_free((void *)buf);
}

static void bench_matvec(void)
{
    const int rows = 896, cols = 224;
    int8_t *w8 = heap_caps_malloc((size_t)rows * cols, MALLOC_CAP_SPIRAM);
    uint8_t *w4 = heap_caps_malloc((size_t)rows * cols / 2, MALLOC_CAP_SPIRAM);
    int8_t *x8 = heap_caps_malloc(cols, MALLOC_CAP_SPIRAM);
    if (w8 == NULL || w4 == NULL || x8 == NULL) {
        printf("[bench] matvec: sem memoria\n");
        return;
    }
    for (int i = 0; i < rows * cols; i++) {
        w8[i] = (int8_t)(i * 37);
    }
    for (int i = 0; i < rows * cols / 2; i++) {
        w4[i] = (uint8_t)(i * 53);
    }
    for (int i = 0; i < cols; i++) {
        x8[i] = (int8_t)(i % 9 - 4);
    }

    const int iters = 200;
    int32_t sink = 0;
    int64_t t0 = esp_timer_get_time();
    for (int it = 0; it < iters; it++) {
        for (int r = 0; r < rows; r++) {
            const int8_t *row = w8 + (size_t)r * cols;
            int32_t acc = 0;
            for (int c = 0; c < cols; c++) {
                acc += (int32_t)row[c] * (int32_t)x8[c];
            }
            sink += acc;
        }
    }
    int64_t dt8 = esp_timer_get_time() - t0;

    t0 = esp_timer_get_time();
    for (int it = 0; it < iters; it++) {
        for (int r = 0; r < rows; r++) {
            const uint8_t *row = w4 + (size_t)r * (cols / 2);
            int32_t acc = 0;
            for (int c = 0; c < cols / 2; c++) {
                uint8_t v = row[c];
                int32_t lo = (int32_t)(v & 0x0F) - 8;
                int32_t hi = (int32_t)(v >> 4) - 8;
                acc += lo * (int32_t)x8[2 * c] + hi * (int32_t)x8[2 * c + 1];
            }
            sink += acc;
        }
    }
    int64_t dt4 = esp_timer_get_time() - t0;

    double ops = 2.0 * rows * cols * iters;
    printf("[bench] matvec int8 %dx%d x%d: %.1f ms -> %.2f Mops/s\n",
           rows, cols, iters, dt8 / 1000.0, ops / (double)dt8);
    printf("[bench] matvec int4 desquantizado (nibble): %.1f ms -> %.2f Mops/s (sink=%ld)\n",
           dt4 / 1000.0, ops / (double)dt4, (long)sink);
    heap_caps_free(w8);
    heap_caps_free(w4);
    heap_caps_free(x8);
}

static void sha256_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        printf("[sd] %s nao encontrado (copie runs/fixed/export/model.bin para a raiz do cartao)\n", path);
        return;
    }
    uint8_t *buf = heap_caps_malloc(32 * 1024, MALLOC_CAP_INTERNAL);
    if (buf == NULL) {
        printf("[sd] sem buffer para SHA-256\n");
        fclose(f);
        return;
    }
    mbedtls_sha256_context ctx;
    mbedtls_sha256_init(&ctx);
    mbedtls_sha256_starts(&ctx, 0);

    size_t total = 0;
    int64_t t0 = esp_timer_get_time();
    size_t n;
    while ((n = fread(buf, 1, 32 * 1024, f)) > 0) {
        mbedtls_sha256_update(&ctx, buf, n);
        total += n;
    }
    int64_t dt = esp_timer_get_time() - t0;
    unsigned char digest[32];
    mbedtls_sha256_finish(&ctx, digest);
    mbedtls_sha256_free(&ctx);
    fclose(f);
    heap_caps_free(buf);

    char hex[65];
    for (int i = 0; i < 32; i++) {
        sprintf(hex + i * 2, "%02x", digest[i]);
    }
    hex[64] = '\0';
    double mb = total / (1024.0 * 1024.0);
    printf("[sd] %s: %u bytes (%.2f MiB) em %.1f ms -> %.1f MB/s\n",
           path, (unsigned)total, mb, dt / 1000.0, mb * 1e6 / (double)dt);
    printf("[sd] sha256=%s\n", hex);
    printf("[sd] esperado=%s\n", EXPECTED_SHA);
    printf("[sd] resultado=%s\n", strcmp(hex, EXPECTED_SHA) == 0 ? "CONFERE" : "DIVERGE");
    double mbps = mb * 1e6 / (double)dt;
    if (mbps > 0.01) {
        printf("[sd] fetch de 821 KB (0,80 MiB) a essa taxa: %.0f ms\n", 0.8018 / mbps * 1000.0);
    }
}

static void sd_test(void)
{
    esp_vfs_fat_sdmmc_mount_config_t mount_config = {
        .format_if_mount_failed = false,
        .max_files = 5,
        .allocation_unit_size = 16 * 1024,
    };
    const int freqs[] = {20000};
    sdmmc_card_t *card = NULL;
    esp_err_t err = ESP_FAIL;
    int used_khz = 0;

    for (int i = 0; i < 1 && card == NULL; i++) {
        spi_bus_config_t bus = {
            .mosi_io_num = PIN_MOSI,
            .miso_io_num = PIN_MISO,
            .sclk_io_num = PIN_SCK,
            .quadwp_io_num = -1,
            .quadhd_io_num = -1,
            .max_transfer_sz = 4000,
        };
        err = spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO);
        if (err != ESP_OK) {
            printf("[sd] falha ao iniciar SPI: %s\n", esp_err_to_name(err));
            return;
        }
        sdmmc_host_t host = SDSPI_HOST_DEFAULT();
        host.slot = SPI2_HOST;
        host.max_freq_khz = freqs[i];
        sdspi_device_config_t slot = SDSPI_DEVICE_CONFIG_DEFAULT();
        slot.gpio_cs = PIN_CS;
        slot.host_id = SPI2_HOST;
        err = esp_vfs_fat_sdspi_mount(MOUNT_POINT, &host, &slot, &mount_config, &card);
        if (err == ESP_OK) {
            used_khz = freqs[i];
        } else {
            spi_bus_free(SPI2_HOST);
        }
    }
    if (card == NULL) {
        printf("[sd] montagem falhou (%s). Verifique CS=GPIO10, MOSI=11, SCK=12, MISO=13 e alimentacao 3.3V.\n",
               esp_err_to_name(err));
        return;
    }
    printf("[sd] cartao montado em %s (SPI %d kHz)\n", MOUNT_POINT, used_khz);
    sdmmc_card_print_info(stdout, card);

    DIR *dir = opendir(MOUNT_POINT);
    if (dir != NULL) {
        printf("[sd] conteudo da raiz:\n");
        struct dirent *e;
        while ((e = readdir(dir)) != NULL) {
            if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) {
                continue;
            }
            char path[300];
            struct stat st;
            snprintf(path, sizeof(path), "%s/%s", MOUNT_POINT, e->d_name);
            if (stat(path, &st) == 0) {
                printf("      %-32s %ld bytes\n", e->d_name, (long)st.st_size);
            } else {
                printf("      %s\n", e->d_name);
            }
        }
        closedir(dir);
    }

    sha256_file(MOUNT_POINT "/model.bin");
    esp_vfs_fat_sdcard_unmount(MOUNT_POINT, card);
    spi_bus_free(SPI2_HOST);
}

void app_main(void)
{
    esp_task_wdt_deinit();
    vTaskDelay(pdMS_TO_TICKS(300));
    printf("\n\n=== BRINGUP ESP32-S3 (ancora/banco) ===\n");
    print_chip();
    bench_psram();
    bench_matvec();
    sd_test();
    printf("=== BRINGUP FIM ===\n");

    uint32_t beat = 0;
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(10000));
        printf("[vivo] %lu s\n", (unsigned long)(++beat * 10));
    }
}
