#!/usr/bin/env bash
# Reprodução com o pipeline corrigido (indexação global, acúmulo de gradientes,
# janelas aleatórias, padding mascarado). Orçamento idêntico ao run publicado:
# âncora 238M alvos válidos, banco 48M, batch 8x8, seed 0.
#
#   ./run_corrected.sh            # execução completa (~6 h na RTX 3060 Laptop)
#
# Saídas em runs/fixed: anchor/, mem/, mem_noBank/, stat_eval.json, export/,
# card/, harness.json por condição e report.md. O sentinela runs/fixed/STATUS
# recebe "done" ou "failed:<etapa>".
set -uo pipefail
cd "$(dirname "$0")"

PY=${PY:-python3}
EXPORT_PY=${EXPORT_PY:-python3}
RUN=${RUN:-runs/fixed}
DATA=${DATA:-data/dclm}
CFG=${CFG:-config_sim.json}
TOK_ANCHOR=${TOK_ANCHOR:-238M}
TOK_MEM=${TOK_MEM:-48M}
PPL_BATCHES=${PPL_BATCHES:-400}
STAT_BATCHES=${STAT_BATCHES:-1500}
HARNESS_LIMIT=${HARNESS_LIMIT:-200}
export RUN LOG_PREFIX=${LOG_PREFIX:-fixed_}
mkdir -p logs "$RUN"
echo "running" > "$RUN/STATUS"

log() { echo "[fixed $(date +%H:%M:%S)] $*"; }
fail() { echo "failed:$1" > "$RUN/STATUS"; log "FALHOU em $1"; exit 1; }

log "=== âncora: $TOK_ANCHOR alvos válidos ==="
$PY train_hier_mem.py anchor --config "$CFG" --data "$DATA" \
  --tokens "$TOK_ANCHOR" --batch 8 --accum 8 --lr 5e-3 --warmup 500 \
  --seed 0 --log-every 10 --save-every 0 --ckpt-every 500 --resume --device cuda \
  --out "$RUN/anchor" 2>&1 | tee "logs/${LOG_PREFIX}anchor.log" | grep -vE "^I0000|^W0000" \
  || fail anchor

log "=== banco: $TOK_MEM alvos válidos ==="
$PY train_hier_mem.py memory --config "$CFG" --data "$DATA" \
  --anchor "$RUN/anchor/final.pt" \
  --bank-params 448M --r-shape paper --max-blocks 4096 \
  --tokens "$TOK_MEM" --batch 8 --accum 8 \
  --lr-anchor 5e-4 --lr-bank 5e-3 --bank-device cpu --device cuda \
  --leaf-sampling doc --seed 0 --log-every 10 --save-every 0 \
  --out "$RUN/mem" 2>&1 | tee "logs/${LOG_PREFIX}memory.log" | grep -vE "^I0000|^W0000" \
  || fail memory

log "=== eval: âncora sem banco ==="
$PY train_hier_mem.py eval --config "$CFG" --data "$DATA" \
  --ckpt "$RUN/anchor/final.pt" --ppl-batches "$PPL_BATCHES" --batch 8 --atomic --split val \
  --leaf-sampling --out "$RUN/anchor" 2>&1 | tee "logs/${LOG_PREFIX}eval_anchor.log" \
  | grep -vE "^I0000|^W0000" || fail eval_anchor

log "=== eval: co-treino sem banco ==="
$PY train_hier_mem.py eval --config "$CFG" --data "$DATA" \
  --ckpt "$RUN/mem/final.pt" --ppl-batches "$PPL_BATCHES" --batch 8 --atomic --split val \
  --leaf-sampling --out "$RUN/mem_noBank" 2>&1 | tee "logs/${LOG_PREFIX}eval_mem_nobank.log" \
  | grep -vE "^I0000|^W0000" || fail eval_mem_nobank

log "=== eval: co-treino + banco ==="
$PY train_hier_mem.py eval --config "$CFG" --data "$DATA" \
  --ckpt "$RUN/mem/final.pt" --bank "$RUN/mem/bank" --ppl-batches "$PPL_BATCHES" --batch 8 \
  --atomic --split val --out "$RUN/mem" 2>&1 | tee "logs/${LOG_PREFIX}eval_mem.log" \
  | grep -vE "^I0000|^W0000" || fail eval_mem

log "=== stat_eval: 3 condições pareadas ($STAT_BATCHES lotes) ==="
$PY stat_eval.py --config "$CFG" --data "$DATA" \
  --anchor "$RUN/anchor/final.pt" --mem "$RUN/mem/final.pt" --bank "$RUN/mem/bank" \
  --batches "$STAT_BATCHES" --batch 8 --split val --seed 0 \
  --out "$RUN/stat_eval.json" 2>&1 | tee "logs/${LOG_PREFIX}stat_eval.log" \
  | grep -vE "^I0000|^W0000" || fail stat_eval

log "=== export int4 ==="
$PY train_hier_mem.py export --config "$CFG" \
  --ckpt "$RUN/mem/final.pt" --out "$RUN/export" 2>&1 | tee "logs/${LOG_PREFIX}export.log" \
  | grep -vE "^I0000|^W0000" || fail export

log "=== cartão de conhecimento ==="
$PY train_hier_mem.py card --config "$CFG" --ckpt "$RUN/mem/final.pt" \
  --model-bin "$RUN/export/model.bin" --bank "$RUN/mem/bank" --data "$DATA" \
  --out "$RUN/card" 2>&1 | tee "logs/${LOG_PREFIX}card.log" | grep -vE "^I0000|^W0000" \
  || fail card

log "=== harness: âncora ==="
$EXPORT_PY harness.py --ckpt "$RUN/anchor/final.pt" --data "$DATA" \
  --tasks all --limit "$HARNESS_LIMIT" --device cuda --out "$RUN/anchor" \
  2>&1 | tee "logs/${LOG_PREFIX}harness_anchor.log" | grep -vE "^I0000|^W0000" \
  || fail harness_anchor

log "=== harness: co-treino + banco ==="
$EXPORT_PY harness.py --ckpt "$RUN/mem/final.pt" --data "$DATA" --bank "$RUN/mem/bank" \
  --tasks all --limit "$HARNESS_LIMIT" --device cuda --out "$RUN/mem" \
  2>&1 | tee "logs/${LOG_PREFIX}harness_mem.log" | grep -vE "^I0000|^W0000" \
  || fail harness_mem

log "=== tabela final ==="
$PY train_hier_mem.py report --runs "$RUN" --out "$RUN/report.md" \
  2>&1 | tee "logs/${LOG_PREFIX}report.log" || fail report

echo "done" > "$RUN/STATUS"
log "CONCLUÍDO — $RUN/report.md"
