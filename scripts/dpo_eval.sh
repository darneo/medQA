#!/usr/bin/env bash
# DPO v2 on the test: with RAG v2 (own answer hidden), then without RAG. Resumable: --cache keeps finished answers.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
LOG=results/dpo_eval_queue.log
echo "$(date '+%F %H:%M') start rag2same" >> $LOG
env MEDQUAD_RAG2_LANGS=same MEDQUAD_RAG2_DEVICE=cuda $PY scripts/run_harness.py --models medbot_dpo2 --suite heldout_rag2hidden --limit 150 \
  --tag _rag2same --batch-size 4 --cache results/lm_cache/dpo2_rag2same > results/harness_queue_medbot_dpo2_rag2same.log 2>&1
echo "$(date '+%F %H:%M') rag2same exit $?" >> $LOG
$PY scripts/run_harness.py --models medbot_dpo2 --suite heldout --limit 150 --tag "" --batch-size 8 \
  --cache results/lm_cache/dpo2_plain > results/harness_queue_medbot_dpo2.log 2>&1
echo "$(date '+%F %H:%M') plain exit $?" >> $LOG
echo "$(date '+%F %H:%M') queue finished" >> $LOG
