#!/usr/bin/env bash
# Pipeline completo do train_hier_mem.py na config de config_sim.json.
# Encadeia as fases na ordem correta e para no primeiro erro.
#
#   ./run_pipeline.sh            # espera a âncora atual terminar (se estiver rodando)
#   SKIP_ANCHOR=1 ./run_pipeline.sh   # só as fases seguintes
#
# Escala ajustada ao hardware local (RTX 3060 Laptop 6 GB):
#   âncora  = orçamento nominal de 238 M alvos (janelas aleatórias por documento)
#   banco   = orçamento nominal de 48 M alvos de co-treino
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python3}
CFG=config_sim.json
DATA=data/dclm
RUN=${RUN:-runs/real}
TOK_ANCHOR=${TOK_ANCHOR:-238M}
TOK_MEM=${TOK_MEM:-48M}
BANK_PARAMS=${BANK_PARAMS:-448M}
PPL_BATCHES=${PPL_BATCHES:-400}
LP=${LOG_PREFIX:-}
STAT_BATCHES=${STAT_BATCHES:-1500}
export NVIDIA_TF32_OVERRIDE=1
mkdir -p logs "$RUN"

log() { echo "[pipeline $(date +%H:%M:%S)] $*"; }

# ---- 0) espera a âncora, se já estiver em execução
if [ -z "${SKIP_ANCHOR:-}" ] && pgrep -f "train_hier_mem.py anchor" >/dev/null; then
  log "âncora em execução — aguardando terminar (não mata o processo)"
  while pgrep -f "train_hier_mem.py anchor" >/dev/null; do sleep 30; done
fi

if [ ! -f "$RUN/anchor/final.pt" ]; then
  log "ERRO: $RUN/anchor/final.pt não existe — rode a fase anchor antes"
  exit 1
fi
log "âncora OK: $(du -h "$RUN/anchor/final.pt" | cut -f1)"

# ---- 1) banco hierárquico FFN-Mem (co-treino, r resolvido por solve_r)
log "=== memory: |W|=$BANK_PARAMS · r-shape paper · $TOK_MEM tokens ==="
$PY train_hier_mem.py memory \
  --config "$CFG" --data "$DATA" \
  --anchor "$RUN/anchor/final.pt" \
  --bank-params "$BANK_PARAMS" --r-shape paper --max-blocks 4096 \
  --tokens "$TOK_MEM" --batch 8 --accum 8 \
  --lr-anchor 5e-4 --lr-bank 5e-3 --bank-device cpu --device cuda \
  --leaf-sampling doc --seed 0 --log-every 10 --save-every 0 \
  --out "$RUN/mem" 2>&1 | tee logs/${LP}memory.log | grep -vE "^I0000|^W0000"

# ---- 2) avaliação: baseline sem memórias (split de validação)
# --leaf-sampling em TODAS as condições: os lotes são montados do mesmo jeito (folha
# aleatória -> documentos dela), então as três linhas da tabela são comparáveis entre si.
log "=== eval: âncora sem banco ==="
$PY train_hier_mem.py eval --config "$CFG" --data "$DATA" \
  --ckpt "$RUN/anchor/final.pt" --ppl-batches "$PPL_BATCHES" --batch 8 --atomic --split val \
  --leaf-sampling --out "$RUN/anchor" 2>&1 | tee logs/${LP}eval_anchor.log | grep -vE "^I0000|^W0000"

# ---- 3) avaliação: pesos do co-treino SEM banco (isola o co-treino)
log "=== eval: co-treino sem banco ==="
$PY train_hier_mem.py eval --config "$CFG" --data "$DATA" \
  --ckpt "$RUN/mem/final.pt" --ppl-batches "$PPL_BATCHES" --batch 8 --atomic --split val \
  --leaf-sampling --out "$RUN/mem_noBank" 2>&1 | tee logs/${LP}eval_mem_nobank.log | grep -vE "^I0000|^W0000"

# ---- 4) avaliação: com memórias buscadas por documento
log "=== eval: âncora + banco ==="
$PY train_hier_mem.py eval --config "$CFG" --data "$DATA" \
  --ckpt "$RUN/mem/final.pt" --bank "$RUN/mem/bank" --ppl-batches "$PPL_BATCHES" --batch 8 \
  --atomic --split val --out "$RUN/mem" 2>&1 | tee logs/${LP}eval_mem.log | grep -vE "^I0000|^W0000"

# ---- 4b) avaliação estatística pareada no held-out (3 condições, mesmos lotes)
log "=== stat_eval: 3 condições pareadas em validação ==="
$PY stat_eval.py --config "$CFG" --data "$DATA" \
  --anchor "$RUN/anchor/final.pt" --mem "$RUN/mem/final.pt" --bank "$RUN/mem/bank" \
  --batches "$STAT_BATCHES" --batch 8 --split val --seed 0 \
  --out "$RUN/stat_eval.json" 2>&1 | tee logs/${LP}stat_eval.log | grep -vE "^I0000|^W0000"

# ---- 5) export int4 para o firmware
log "=== export int4 ==="
$PY train_hier_mem.py export --config "$CFG" \
  --ckpt "$RUN/mem/final.pt" --out "$RUN/export" 2>&1 | tee logs/${LP}export.log | grep -vE "^I0000|^W0000"

# ---- 6) cartão de conhecimento (troca de domínio sem reflashar)
log "=== card ==="
$PY train_hier_mem.py card --config "$CFG" --ckpt "$RUN/mem/final.pt" \
  --model-bin "$RUN/export/model.bin" --bank "$RUN/mem/bank" --data "$DATA" \
  --out "$RUN/card" 2>&1 | tee logs/${LP}card.log | grep -vE "^I0000|^W0000"

# ---- 7) tabela final
log "=== report ==="
$PY train_hier_mem.py report --runs "$RUN" --out "$RUN/report.md" 2>&1 | tee logs/${LP}report.log

log "CONCLUÍDO — tabela em $RUN/report.md"
