idf_component_register(
    SRCS "infer.c" "led.c"
    INCLUDE_DIRS "."
    PRIV_REQUIRES fatfs sdmmc spi_flash mbedtls esp_psram driver esp_timer esp_partition
                  esp_driver_rmt
)
