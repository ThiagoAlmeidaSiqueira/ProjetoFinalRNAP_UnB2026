#!/usr/bin/env bash
# Harness nas 12 tarefas disponíveis (coqa fora: depende de transformers.data.metrics).
set -uo pipefail
cd "$(dirname "$0")"
RUN=${RUN:-runs/fixed}
DATA=${DATA:-data/dclm}
LIMIT=${LIMIT:-200}
TASKS=lambada_openai,boolq,squad,winograd,winogrande,hellaswag,arc_easy,arc_challenge,triviaqa,nq_open,piqa,openbookqa

mkdir -p logs "$RUN"
python3 harness.py --ckpt "$RUN/anchor/final.pt" --data "$DATA" \
  --tasks "$TASKS" --limit "$LIMIT" --device cuda --out "$RUN/anchor" \
  > "logs/fixed_harness_anchor.log" 2>&1
echo "anchor_rc=$?"

python3 harness.py --ckpt "$RUN/mem/final.pt" --data "$DATA" --bank "$RUN/mem/bank" \
  --tasks "$TASKS" --limit "$LIMIT" --device cuda --out "$RUN/mem" \
  > "logs/fixed_harness_mem.log" 2>&1
echo "mem_rc=$?"

python3 train_hier_mem.py report --runs "$RUN" --out "$RUN/report.md" \
  > "logs/fixed_report.log" 2>&1
echo "report_rc=$?"
