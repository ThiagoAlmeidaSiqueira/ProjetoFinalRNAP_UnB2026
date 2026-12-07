#!/usr/bin/env python3
"""Empacota a entrega: PDFs, código-fonte, artefatos de resultado e firmware.

Uso:
    python tools/make_delivery.py                 # gera dist/entrega_projeto2_<data>.zip
    python tools/make_delivery.py --out dist/x.zip
    python tools/make_delivery.py --no-model-bin  # omite os 7,8 MB do modelo int4

O pacote NÃO inclui os binários grandes (checkpoints, banco hierárquico, corpus);
o README e o MANIFEST.json dizem o tamanho de cada um e como regenerá-los.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PASTA = "projeto2_hier_mem"

# (padrão de origem, pasta de destino) — os padrões são relativos à raiz
INCLUIR: list[tuple[str, str]] = [
    # documentos
    ("paper/262114616 - Thiago A Siqueira - Projeto Individual 2.pdf", "documentos/artigo"),
   # ("paper/262114616 - Thiago A Siqueira - Projeto Individual 2.tex", "documentos/artigo"),
    ("paper/IEEEtran.cls", "documentos/artigo"),
    ("paper/figs/*", "documentos/artigo/figs"),
    ("apresentacao/262114616 - Thiago A Siqueira - Projeto Individual 2.pdf",
     "documentos/apresentacao"),
  #  ("apresentacao/262114616 - Thiago A Siqueira - Projeto Individual 2.odp", "documentos/apresentacao"),
    # código do pipeline
    ("train_hier_mem.py", "codigo"),
    ("stat_eval.py", "codigo"),
    ("harness.py", "codigo"),
    ("config_sim.json", "codigo"),
    ("run_corrected.sh", "codigo"),
    ("run_pipeline.sh", "codigo"),
    ("run_harness_fixed.sh", "codigo"),
    ("run_holdout.sh", "codigo"),
    ("tests/*.py", "codigo/tests"),
    # ferramentas
    ("tools/*.py", "codigo/tools"),
    ("paper/make_figs.py", "codigo/figuras"),
    ("paper/make_arch_figs.py", "codigo/figuras"),
    ("apresentacao/update_deck.py", "codigo/figuras"),
    # firmware
    ("firmware/infer/CMakeLists.txt", "firmware/infer"),
    ("firmware/infer/partitions.csv", "firmware/infer"),
    ("firmware/infer/sdkconfig.defaults", "firmware/infer"),
    ("firmware/infer/README.md", "firmware/infer"),
    ("firmware/infer/main/*", "firmware/infer/main"),
    ("firmware/bringup/CMakeLists.txt", "firmware/bringup"),
    ("firmware/bringup/partitions.csv", "firmware/bringup"),
    ("firmware/bringup/sdkconfig.defaults", "firmware/bringup"),
    ("firmware/bringup/main/*", "firmware/bringup/main"),
    # visualizações
    ("fluxo_ancora_banco_2d.html", "visualizacoes"),
    ("visualizacao_ancora_3d.html", "visualizacoes"),
    ("visualizacao_banco_3d.html", "visualizacoes"),
    ("calculadora_de_mem_ria_tinyllm_esp32_s3.html", "visualizacoes"),
    # dados: só metadados
    ("data/dclm/manifest.json", "dados"),
    ("data/dclm/config.json", "dados"),
    # resultados
    ("runs/fixed/stat_eval.json", "resultados"),
    ("runs/fixed/int4_eval.json", "resultados"),
    ("runs/fixed/report.md", "resultados"),
    ("runs/fixed/STATUS", "resultados"),
    ("runs/fixed/anchor/eval.json", "resultados/anchor"),
    ("runs/fixed/anchor/harness.json", "resultados/anchor"),
    ("runs/fixed/anchor/run.json", "resultados/anchor"),
    ("runs/fixed/anchor/metrics.jsonl", "resultados/anchor"),
    ("runs/fixed/mem/eval.json", "resultados/mem"),
    ("runs/fixed/mem/harness.json", "resultados/mem"),
    ("runs/fixed/mem/run.json", "resultados/mem"),
    ("runs/fixed/mem/metrics.jsonl", "resultados/mem"),
    ("runs/fixed/mem_noBank/eval.json", "resultados/mem_noBank"),
    ("runs/fixed/export/model_index.json", "resultados/export"),
    ("runs/fixed/export/golden.json", "resultados/export"),
    ("runs/fixed/card/manifest.json", "resultados/card"),
]

MODELO = ("runs/fixed/export/model.bin", "resultados/export")

# artefatos deliberadamente fora do pacote
EXCLUIDOS = [
    ("data/dclm/tokens.bin", 464.6, "corpus tokenizado (uint16, 238M tokens)",
     "python train_hier_mem.py prepare --data data/dclm --corpus <shards DCLM>"),
    ("data/dclm/docs.npy", 3.4, "índice (início, tamanho, folha) por documento",
     "gerado pelo mesmo `prepare`"),
    ("data/dclm/centroids.npz", 6.4, "centróides das 3 camadas da árvore (k-means)",
     "gerado pelo mesmo `prepare`"),
    ("runs/fixed/anchor/final.pt", 58.7, "checkpoint da âncora (fp32)",
     "./run_corrected.sh anchor"),
    ("runs/fixed/anchor/last.pt", 176.2, "estado do otimizador para retomar", "idem"),
    ("runs/fixed/mem/final.pt", 58.7, "checkpoint co-treinado com o banco", "./run_corrected.sh memory"),
    ("runs/fixed/bank/bank_l{1,2,3}.pt", 1708.4, "banco hierárquico em fp32 (447,8M parâmetros)",
     "./run_corrected.sh memory"),
    ("runs/fixed/card/bank_l*.bin + escalas", 230.1, "cartão de conhecimento quantizado (int4)",
     "python train_hier_mem.py card ..."),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def coletar(incluir_modelo: bool) -> list[tuple[Path, str]]:
    pares: list[tuple[Path, str]] = []
    padroes = list(INCLUIR) + ([MODELO] if incluir_modelo else [])
    for padrao, destino in padroes:
        if any(c in padrao for c in "*?["):
            achados = sorted(ROOT.glob(padrao))
        else:
            alvo = ROOT / padrao
            if not alvo.exists():
                print(f"[aviso] ausente: {padrao}")
                continue
            achados = [alvo]
        for src in achados:
            if not src.is_file() or "__pycache__" in src.parts:
                continue
            pares.append((src, destino))
    destinos = [(d, s.name) for s, d in pares]
    repetidos = {x for x in destinos if destinos.count(x) > 1}
    if repetidos:
        raise SystemExit(f"destino duplicado no pacote: {sorted(repetidos)}")
    return pares


def contar_por_grupo(pares: list[tuple[Path, str]]) -> dict[str, tuple[int, int]]:
    grupos: dict[str, tuple[int, int]] = {}
    for src, destino in pares:
        n, tam = grupos.get(destino, (0, 0))
        grupos[destino] = (n + 1, tam + src.stat().st_size)
    return grupos


def escrever_readme(destino: Path, grupos: dict[str, tuple[int, int]], sha_modelo: str | None) -> None:
    linhas = [
        "# Entrega — Memórias Paramétricas Hierárquicas em microcontrolador",
        "",
        "Thiago Almeida Siqueira — 262114616 — PPGI/UnB — Redes Neurais e Aprendizado Profundo",
        "",
        f"Pacote gerado em {time.strftime('%Y-%m-%d %H:%M')}. Conteúdo:",
        "",
        "| pasta | arquivos | tamanho |",
        "|---|---|---|",
    ]
    for pasta, (n, tam) in sorted(grupos.items()):
        tamanho = f"{tam / 1e6:.2f} MB" if tam >= 1e6 else f"{tam / 1e3:.0f} KB"
        linhas.append(f"| `{pasta}/` | {n} | {tamanho} |")
    linhas += [
        "",
        "## Como reproduzir",
        "",
        "Requisitos: Python 3.11, PyTorch 2.x, `sentencepiece`, `numpy`, `flask`+`pyserial` (chat),",
        "ESP-IDF 5.3 (firmware). Os experimentos usaram WSL Ubuntu com `lm_eval==0.4.13`.",
        "",
        "```bash",
        "# 1. corpus: baixe os shards DCLM em data/dclm/raw e prepare",
        "python train_hier_mem.py prepare --data data/dclm --corpus data/dclm/raw",
        "",
        "# 2. âncora (238M alvos, 8.521 passos, ~5h53 em RTX 3060 Laptop 6 GB)",
        "python train_hier_mem.py anchor --data data/dclm --out runs/fixed/anchor \\",
        "    --config config_sim.json --steps auto --tokens 238M",
        "",
        "# 3. co-treino do banco (48M alvos, 1.721 passos, ~1h24)",
        "python train_hier_mem.py memory --data data/dclm --ckpt runs/fixed/anchor/final.pt \\",
        "    --out runs/fixed/mem --config config_sim.json --tokens 48M",
        "",
        "# 4. avaliação pareada das três condições (1.500 lotes, 1,69M alvos cada)",
        "python stat_eval.py --data data/dclm --out runs/fixed --config config_sim.json",
        "",
        "# 5. export int4 + cartão de conhecimento",
        "python train_hier_mem.py export --ckpt runs/fixed/mem/final.pt --out runs/fixed/export \\",
        "    --config config_sim.json",
        "python train_hier_mem.py card --ckpt runs/fixed/mem/final.pt --bank runs/fixed/bank \\",
        "    --model-bin runs/fixed/export/model.bin --data data/dclm --out runs/fixed/card \\",
        "    --config config_sim.json",
        "```",
        "",
        "O atalho `./run_corrected.sh` executa os passos 2 a 5 em sequência (foi o usado no artigo).",
        "",
        "## Resultados incluídos",
        "",
        "- `resultados/stat_eval.json`: perplexidade das três condições, deltas e IC 95% por bootstrap;",
        "- `resultados/int4_eval.json`: comparação pareada fp32 × int4 nos 400 lotes de validação",
        "  (perplexidade, IC 95% por bootstrap, concordância de top-1 e desvio de logits) e os cinco",
        "  prompts executados no PC e no ESP32-S3;",
        "- `resultados/anchor|mem|mem_noBank/`: `eval.json`, `harness.json` (12 tarefas do lm-eval),",
        "  `run.json` (orçamento, hiperparâmetros) e `metrics.jsonl` (perda passo a passo);",
        "- `resultados/export/model_index.json`: offsets, `n`, grupo e forma de cada tensor int4;",
        "- `resultados/export/golden.json`: 8 tokens e 64 logits de referência fp32;",
        "- `resultados/card/manifest.json`: manifesto do cartão (SHA-256 da âncora, árvore, banco).",
        "",
    ]
    if sha_modelo:
        linhas += [
            "## Modelo implantável",
            "",
            "`resultados/export/model.bin` é o artefato int4 de 7,79 MiB gravado na partição de",
            "flash do ESP32-S3. Seu SHA-256 é o `fingerprint` que o firmware compara com o",
            "manifesto do cartão:",
            "",
            f"    {sha_modelo}",
            "",
            "É exatamente o valor registrado em `resultados/card/manifest.json` e citado no artigo.",
            "",
        ]
    linhas += [
        "## Firmware",
        "",
        "```bash",
        "python codigo/tools/export_layout.py          # gera model_layout.h e golden_ref.h",
        "robocopy firmware\\infer C:\\esp\\infer /E      # caminho sem caractere não-ASCII",
        "idf.py build",
        "python -m esptool --chip esp32s3 -p COM13 -b 921600 write_flash \\",
        "    0x0 build\\bootloader\\bootloader.bin 0x8000 build\\partition_table\\partition-table.bin \\",
        "    0x10000 build\\infer.bin 0x310000 resultados\\export\\model.bin",
        "```",
        "",
        "Comandos seriais: `G` teste-ouro, `T ids`, `P n ids`, `N ids`, `B n`, `M`, `C`, `U`, `S`, `L`, `H`.",
        "Chat web: `python codigo/tools/chat_esp32.py --port COM13` → http://127.0.0.1:5000.",
        "",
        "## Fora do pacote",
        "",
        "| arquivo | tamanho | conteúdo | como regenerar |",
        "|---|---|---|---|",
    ]
    for nome, mb, desc, como in EXCLUIDOS:
        linhas.append(f"| `{nome}` | {mb:.1f} MB | {desc} | `{como}` |")
    linhas += [
        "",
        "Os binários grandes ficam fora por tamanho (2,5 GB no total). Os checkpoints podem ser",
        "regenerados com os comandos acima; `model.bin` está incluído porque é o artefato medido",
        "no hardware e o alvo do teste-ouro.",
        "",
    ]
    destino.write_text("\n".join(linhas), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--no-model-bin", action="store_true")
    args = ap.parse_args()

    incluir_modelo = not args.no_model_bin
    pares = coletar(incluir_modelo)
    if not pares:
        raise SystemExit("nada a empacotar")
    grupos = contar_por_grupo(pares)

    saida = Path(args.out) if args.out else Path("dist") / (
        f"entrega_projeto2_{time.strftime('%Y%m%d')}.zip")
    saida.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        raiz = Path(tmp) / PASTA
        manifesto = []
        sha_modelo = None
        for src, destino in pares:
            rel = src.relative_to(ROOT)
            alvo = raiz / destino / rel.name
            alvo.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, alvo)
            digest = sha256(alvo)
            if rel.as_posix() == MODELO[0]:
                sha_modelo = digest
            manifesto.append({
                "arquivo": (Path(destino) / rel.name).as_posix(),
                "origem": rel.as_posix(),
                "bytes": alvo.stat().st_size,
                "sha256": digest,
            })

        escrever_readme(raiz / "README.md", grupos, sha_modelo)
        (raiz / "MANIFEST.json").write_text(
            json.dumps({"gerado": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "raiz": ROOT.name, "arquivos": manifesto}, indent=1, ensure_ascii=False),
            encoding="utf-8")

        with zipfile.ZipFile(saida, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for arquivo in sorted(raiz.rglob("*")):
                if arquivo.is_file():
                    zf.write(arquivo, arquivo.relative_to(Path(tmp)))

    total_src = sum(s.stat().st_size for s, _ in pares)
    print(f"[entrega] {len(pares)} arquivos · {total_src / 1e6:.1f} MB descomprimidos")
    for pasta, (n, tam) in sorted(grupos.items()):
        print(f"          {pasta + '/':28s} {n:3d} arquivos {tam / 1e6:8.2f} MB")
    print(f"[entrega] {saida} · {saida.stat().st_size / 1e6:.1f} MB compactados")
    if sha_modelo:
        print(f"[entrega] model.bin sha256={sha_modelo}")


if __name__ == "__main__":
    main()
