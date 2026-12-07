#!/usr/bin/env bash
# Retreino com conjunto de validação reservado (held-out real).
#
# O split NÃO é feito aqui: ele está gravado em data/dclm/manifest.json
# (`val_frac`, `n_val_docs`, `split_seed`, ver DocStore). Este script só garante que
# a âncora e o banco treinem apenas nos documentos de treino e encadeia as avaliações
# no split de validação.
#
#   ./run_holdout.sh                 # retreina a âncora e roda todo o pipeline
#   RUN=runs/real_holdout ./run_holdout.sh
#   FORCE_ANCHOR=1 ./run_holdout.sh  # refaz a âncora mesmo se final.pt existir
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python3}
CFG=config_sim.json
DATA=data/dclm
RUN=${RUN:-runs/real_holdout}
export RUN LOG_PREFIX=${LOG_PREFIX:-holdout_}
mkdir -p logs "$RUN"

log() { echo "[holdout $(date +%H:%M:%S)] $*"; }

# ---- 0) sanidade do split
$PY - "$DATA" <<'PY'
import json, sys
man = json.loads(open(f"{sys.argv[1]}/manifest.json", encoding="utf-8").read())
n_val = int(man.get("n_val_docs", 0))
if n_val <= 0:
    sys.exit("[holdout] ERRO: manifesto sem n_val_docs — rode o prepare com --val-frac > 0 "
             "ou acrescente o split ao manifesto antes de treinar")
print(f"[holdout] docs={man['docs']:,} · treino={man.get('n_train_docs', 0):,} · "
      f"validação={n_val:,} ({100*n_val/man['docs']:.1f} %) · seed={man.get('split_seed')}")
PY

# ---- 1) âncora (somente documentos de treino; retomável)
if [ ! -f "$RUN/anchor/final.pt" ] || [ -n "${FORCE_ANCHOR:-}" ]; then
  if [ -f "$RUN/anchor/last.pt" ]; then
    log "=== anchor: RETOMANDO de $RUN/anchor/last.pt ==="
  else
    log "=== anchor: ${TOK_ANCHOR:-238M} tokens, batch 8x8x512 ==="
  fi
  # --ckpt-every grava last.pt (modelo + AdamW + scheduler + RNG) a cada 500 steps;
  # --resume retoma de onde parou se o processo for interrompido.
  $PY train_hier_mem.py anchor --config "$CFG" --data "$DATA" \
    --tokens "${TOK_ANCHOR:-238M}" --batch 8 --accum 8 --lr 5e-3 --warmup 500 \
    --seed 0 --log-every 10 --save-every 0 --ckpt-every 500 --resume --device cuda \
    --out "$RUN/anchor" 2>&1 | tee -a "logs/${LOG_PREFIX}anchor.log" | grep -vE "^I0000|^W0000"
else
  log "âncora já existe em $RUN/anchor — pulando (FORCE_ANCHOR=1 refaz)"
fi

# ---- 2) banco + avaliações + export + cartão + tabela
SKIP_ANCHOR=1 ./run_pipeline.sh

log "CONCLUÍDO — resultados em $RUN (tabela: $RUN/report.md)"
