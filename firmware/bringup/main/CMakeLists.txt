idf_component_register(
    SRCS "bringup.c"
    INCLUDE_DIRS "."
    PRIV_REQUIRES fatfs sdmmc spi_flash mbedtls esp_psram driver esp_timer
)
