#!/bin/sh
# Runs several judge models in parallel (each: validate on 60 hand labels, then the 450 test questions).
cd "$(dirname "$0")/.."
for m in ${JUDGES:-gemma-4-31b-it gemma-4-26b-a4b-it gemini-3.5-flash-lite gemini-3.1-flash-lite gemini-3.6-flash}; do
  (JUDGE_MODEL=$m PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/llm_judge.py validate \
   && JUDGE_MODEL=$m PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/llm_judge.py test) \
   > "results/llm_judge/run_$m.log" 2>&1 &
done
wait
