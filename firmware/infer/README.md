# Firmware de inferência (ESP32-S3)

Executa a âncora no microcontrolador e usa o SD como **cartão de conhecimento**
permutável.

```
flash  particao "anchor" 0x310000, 8 MB   model.bin int4 (mmap/XIP, fixo)
SD     /manifest.json, centroids_l*.bin, bank_l*.bin, bank_l*_scales.bin
```

## Build e gravação

```powershell
# layout/tabela gerados a partir do export
python tools/export_layout.py

# copie firmware/infer para um caminho sem caracteres não-ASCII (o toolchain quebra)
robocopy firmware\infer C:\Users\thiag\esp\infer /E /XF build
& $env:ComSpec /c 'call C:\Users\thiag\esp\esp-idf\export.bat && cd /d C:\Users\thiag\esp\infer && idf.py build'

$py = "C:\Users\thiag\.espressif\python_env\idf5.3_py3.11_env\Scripts\python.exe"
& $py -m esptool --chip esp32s3 -p COM13 -b 921600 write_flash `
    0x0 build\bootloader\bootloader.bin `
    0x8000 build\partition_table\partition-table.bin `
    0x10000 build\infer.bin `
    0x310000 ..\..\runs\fixed\export\model.bin
```

A âncora só precisa ser gravada quando o checkpoint muda; o app pode ser
regravado sozinho (`0x10000`).

## Protocolo serial (115200, console USB-Serial/JTAG)

| comando | efeito |
|---|---|
| `G` | teste-ouro contra `golden.json`, imprime `max|dif|` e top-1 |
| `T id id ...` | forward dos IDs, imprime `MS <total> <ms/token>`, top-5 e `END` |
| `B n` | benchmark com `n` tokens (1..16) |
| `M` | alterna âncora flash/XIP ↔ espelho em PSRAM e mede |
| `C` | remonta o cartão e valida o SHA-256 contra a flash |
| `U` | ejeta o cartão |
| `S` | estado (hashes, fonte da âncora, heap) |
| `L` | testa o LED RGB (vermelho → verde → azul → branco) |
| `H` | ajuda |

O PC tokeniza e decodifica:

```powershell
python tools\esp_text.py --port COM13 --text "The capital of France is"
```

## Chat web

```powershell
python tools\chat_esp32.py --port COM13 --http-port 5000
# abra http://127.0.0.1:5000
```

A página conversa com a âncora: o PC tokeniza com SentencePiece, envia `P n ids`
e decodifica a resposta. A porta serial pode ser escolhida na lista da página.
Endpoints: `GET /api/status`, `GET /api/ports`, `POST /api/port`,
`POST /api/chat` (`{"text": "...", "gen": 4}`) e `POST /api/top5`. Limite do
firmware: prompt + geração ≤ 16 tokens. Sem cache de KV, o custo cresce com o
prefixo, então 4 tokens gerados a partir de 6 de prompt custam ~20 s.

## Contrato do cartão

O firmware recusa o cartão quando `anchor.fingerprint_sha256` do manifesto é
diferente do SHA-256 da partição `anchor`. Isso permite trocar o banco sem
regravar a flash, mas impede usar um banco treinado com outra âncora.

## LED de estado

O LED RGB da placa (WS2812 no **GPIO38**, na v1.1 com WROOM-2; o GPIO48 é da v1.0)
é controlado por RMT a 10 MHz e indica o que o chip está fazendo:

| cor | significado |
|---|---|
| verde ↔ ciano alternando (~36 ms por camada) | processando um bloco: dá para ver a varredura das 18 camadas |
| branco (45 ms) | token gerado |
| âmbar fraco | pronto, ocioso |
| vermelho | erro (cartão recusado, âncora ausente) |

`L` na serial percorre vermelho → verde → azul → branco para conferir o LED.

## Números medidos (ESP32-S3, 240 MHz, 16 MB PSRAM octal)

| fonte da âncora | ms/token | tok/s | Mop/s |
|---|---|---|---|
| flash (mmap/XIP) | 705 | 1,42 | 41,0 |
| espelho em PSRAM | 656 | 1,53 | 44,1 |

Verificação: logits idênticos aos da reconstrução int4 em Python
(`max|dif| = 1,24786`, top-1 igual); contra o fp32, `max|dif| = 2,85` e top-5
com trocas apenas entre posições vizinhas.
