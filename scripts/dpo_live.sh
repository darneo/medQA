#!/usr/bin/env bash
# Judge DPO v2 + RAG answers while the test eval is still running (llm_judge.py dpo_live), three judges in parallel.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
KEY1=$(grep '^GEMINI_API_KEY=' .env | cut -d= -f2- | tr -d '\r')
KEY2=$(grep '^GEMINI_API_KEY_2=' .env | cut -d= -f2- | tr -d '\r')
GEMINI_API_KEY=$KEY1 JUDGE_MODEL=gemini-3.5-flash-lite $PY scripts/llm_judge.py dpo_live > results/llm_judge/dpo_live_flash35.log 2>&1 &
GEMINI_API_KEY=$KEY2 JUDGE_MODEL=gemini-3.1-flash-lite $PY scripts/llm_judge.py dpo_live > results/llm_judge/dpo_live_flash31.log 2>&1 &
GEMINI_API_KEY=$KEY1 JUDGE_MODEL=gemma-4-31b-it $PY scripts/llm_judge.py dpo_live > results/llm_judge/dpo_live_gemma.log 2>&1 &
wait
