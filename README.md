# ProjetoFinalRNAP_UnB2026

Reprodução em escala reduzida de **Pretraining with Hierarchical Memories** (ICLR 2026) e
implantação da âncora quantizada em um **ESP32-S3**.

- **Aluno:** Thiago Almeida Siqueira — 262114616
- **Disciplina:** Redes Neurais e Aprendizado Profundo — PPGI/UnB — 2026/2
- **Professor:** Dr. Díbio Leandro Borges

## Pergunta de pesquisa

Uma memória paramétrica hierárquica, acoplada a um modelo de linguagem compacto, melhora a
recuperação de fatos raros em relação a uma âncora sem memória, preservando o desempenho geral
e respeitando as limitações de memória e armazenamento de um ESP32-S3?

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `train_hier_mem.py` | `prepare`, `anchor`, `memory`, `export` e `card` |
| `harness.py` | adaptador do `lm-evaluation-harness` para o modelo |
| `stat_eval.py` | avaliação pareada das três condições com bootstrap de lotes |
| `config_sim.json` | orçamento de parâmetros e hiperparâmetros |
| `run_corrected.sh` | reprodução dos passos 2 a 5 (foi o usado no artigo) |
| `tools/` | exportação int4, layout do firmware, chat serial e utilitários |
| `tests/` | testes das correções de treino e do chat |
| `firmware/bringup` | teste de placa (PSRAM, SD, LED) |
| `firmware/infer` | inferência int4 da âncora no ESP32-S3 |
| `paper/` | artigo IEEE (fonte LaTeX, PDF e figuras) |
| `relatorios/` | relatório de uso de ferramentas de IA e slides de 4 páginas |
| `runs/fixed/` | resultados, manifesto do cartão e `model.bin` int4 |
| `visualizacoes/` | visualizações 3D/2D da âncora e do banco |

## Como reproduzir

Requisitos: Python 3.11, PyTorch 2.x, `sentencepiece`, `numpy`, `flask` + `pyserial` (chat) e
ESP-IDF 5.3 (firmware). Os experimentos usaram WSL Ubuntu com `lm_eval==0.4.13`.

```bash
# 1. corpus: baixe os shards DCLM em data/dclm/raw e prepare
python train_hier_mem.py prepare --data data/dclm --corpus data/dclm/raw

# 2. âncora (238M alvos, 8.521 passos, ~5h53 em RTX 3060 Laptop 6 GB)
python train_hier_mem.py anchor --data data/dclm --out runs/fixed/anchor \
    --config config_sim.json --steps auto --tokens 238M

# 3. co-treino do banco (48M alvos, 1.721 passos, ~1h24)
python train_hier_mem.py memory --data data/dclm --ckpt runs/fixed/anchor/final.pt \
    --out runs/fixed/mem --config config_sim.json --tokens 48M

# 4. avaliação pareada das três condições (1.500 lotes)
python stat_eval.py --data data/dclm --out runs/fixed --config config_sim.json

# 5. export int4 + cartão de conhecimento
python train_hier_mem.py export --ckpt runs/fixed/mem/final.pt --out runs/fixed/export \
    --config config_sim.json
python train_hier_mem.py card --ckpt runs/fixed/mem/final.pt --bank runs/fixed/bank \
    --model-bin runs/fixed/export/model.bin --data data/dclm --out runs/fixed/card \
    --config config_sim.json
```

O corpus tokenizado (`tokens.bin`, 454 MB) e os checkpoints (`*.pt`, ~1,9 GB) não vão para o
repositório; os comandos acima os regeneram. `runs/fixed/export/model.bin` (7,79 MiB) está
incluído porque é o artefato gravado na flash e alvo do teste-ouro do firmware.

## Firmware

```bash
python tools/export_layout.py            # gera model_layout.h e golden_ref.h
robocopy firmware\infer C:\esp\infer /E  # caminho sem caractere não-ASCII
idf.py build
python -m esptool --chip esp32s3 -p COM13 -b 921600 write_flash \
    0x0 build\bootloader\bootloader.bin 0x8000 build\partition_table\partition-table.bin \
    0x10000 build\infer.bin 0x310000 resultados\export\model.bin
```

Comandos seriais e contrato do cartão: [`firmware/infer/README.md`](firmware/infer/README.md).

## Resultados principais

| Condição | ppl | bpb |
|---|---|---|
| (A) âncora | 27,913 | 1,4173 |
| (B) co-treino sem banco | 27,722 | 1,4144 |
| (C) co-treino + banco | **27,460** | **1,4104** |

A memória responde por 1,04% da queda de perplexidade (IC 95% 0,86%–1,23%) e o co-treino por
0,57%; o total de 1,62% é 16,7× menor que os 17,4% do artigo. No ESP32-S3 a âncora int4 executa
a 656 ms/token (1,53 tok/s), valida o cartão de 230,09 MiB por SHA-256 e mede NLL no próprio chip.

## Documentos

- Artigo (IEEE, 8 páginas): [`paper/262114616 - Thiago A Siqueira - Projeto Individual 2.pdf`](paper/262114616%20-%20Thiago%20A%20Siqueira%20-%20Projeto%20Individual%202.pdf)
- Relatório de uso de IA (2 páginas): [`relatorios/relatorio_uso_ia.pdf`](relatorios/relatorio_uso_ia.pdf)
- Slides (4 páginas): [`relatorios/slides_4_paginas.pdf`](relatorios/slides_4_paginas.pdf)

## Entrega (Aprender3)

Os três arquivos a submeter estão reunidos em `dist/entrega_projeto2_FINAL.zip`:

| # | Arquivo | Requisito |
|---|---|---|
| 1 | `01_artigo_IEEE_262114616.pdf` | Artigo IEEE conferência, 6--8 páginas (tem 8) |
| 2 | `02_relatorio_uso_IA_262114616.pdf` | Relatório de uso de IA, 2 páginas |
| 3 | `03_apresentacao_4_slides_262114616.pdf` | Apresentação oral de 5 min, 4 slides |

O repositório público do projeto é <https://github.com/ThiagoAlmeidaSiqueira/ProjetoFinalRNAP_UnB2026>
(diretório `/ProjetoFinalRNAP_UnB2026`, como pedido no enunciado).

## Citação

```bibtex
@misc{siqueira2026hier,
  author = {Siqueira, Thiago Almeida},
  title  = {Memórias paramétricas hierárquicas para conhecimento de cauda longa:
            reprodução em escala reduzida e análise de viabilidade em dispositivo de borda},
  year   = {2026},
  note   = {Projeto Individual 2, Redes Neurais e Aprendizado Profundo, PPGI/UnB},
  url    = {https://github.com/ThiagoAlmeidaSiqueira/ProjetoFinalRNAP_UnB2026}
}
```
