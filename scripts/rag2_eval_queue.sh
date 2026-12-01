#!/usr/bin/env bash
# Evaluation queue after RAFT training (user approved all queued items on 2026-12-01 ~05:20).
# Waits for models/medbot_raft/train_report.json, then runs harness evaluations one by one on the GPU.
# Every run: 150 test rows × 3 languages; RAG v2 hides the row's own answer in all languages.
# Settings are fixed BEFORE seeing any results (no tuning on the test): reranker threshold 0.5 (sigmoid score).
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
LOG=results/rag2_eval_queue.log
say() { echo "$(date '+%F %H:%M') $*" | tee -a "$LOG"; }

say "waiting for RAFT training"
until [ -f models/medbot_raft/train_report.json ]; do
  if grep -qs "Traceback" results/raft_data.log results/train_raft.log; then say "RAFT failed (Traceback), queue stopped"; exit 1; fi
  sleep 300
done
say "RAFT done: $(grep -o '"best": {[^}]*}' models/medbot_raft/train_report.json | head -1)"

run() {  # tag model suite [ENV=VAL ...]
  local tag=$1 model=$2 suite=$3; shift 3
  say "start $model $suite tag=$tag $*"
  env "$@" $PY scripts/run_harness.py --models "$model" --suite "$suite" --limit 150 --tag "$tag" \
    >> "results/harness_queue_${model}${tag}.log" 2>&1 && say "done $model$tag" || say "FAILED $model$tag"
}

# 1. RAFT with RAG v2 (same-language search, hybrid BM25 + bge-m3, no threshold) — the main question
run _rag2same medbot_raft heldout_rag2hidden MEDQUAD_RAG2_LANGS=same
# 2. RAFT without RAG — did it get worse as a plain medbot?
run "" medbot_raft heldout
# 3. baseline: medbot_plus_A (RAFT's starting point) with the same RAG v2 — RAFT effect = 1 vs 3
run _rag2same medbot_plus_A heldout_rag2hidden MEDQUAD_RAG2_LANGS=same
# 4. cross-lingual: search the English (original NIH) passages for every language
run _rag2en medbot_raft heldout_rag2hidden MEDQUAD_RAG2_LANGS=en
# 5. reranker + threshold 0.5: add context only when a passage is judged relevant
run _rag2rr05 medbot_raft heldout_rag2hidden MEDQUAD_RAG2_LANGS=same MEDQUAD_RAG2_RERANK=1 MEDQUAD_RAG2_THRESHOLD=0.5
say "queue finished"
