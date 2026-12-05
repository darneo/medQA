#!/usr/bin/env bash
# After scripts/dpo_eval.sh: invented-number metric for DPO v2 and two LLM judges, Gemini Flash-Lite 3.5 / 3.1 (Gemma dropped by the user; DPO v2 + RAG v2 vs RAFT + RAG v2 and
# plus_A without RAG). Each judge gets up to 6 passes (the API drops requests on overload; the cache keeps finished ones).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
LOG=results/dpo_finish.log
KEY1=$(grep '^GEMINI_API_KEY=' .env | cut -d= -f2- | tr -d '\r')
KEY2=$(grep '^GEMINI_API_KEY_2=' .env | cut -d= -f2- | tr -d '\r')

echo "$(date '+%F %H:%M') waiting for DPO v2 + RAG v2 eval" >> $LOG
until grep -q "rag2same exit" results/dpo_eval_queue.log; do sleep 30; done
# the user dropped the run without RAG (05.12): stop dpo_eval.sh and its second run
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.ProcessId -ne \$PID -and \$_.CommandLine -match 'dpo_eval\.sh\s*$|dpo2_plain\s*$' } | ForEach-Object { taskkill /F /T /PID \$_.ProcessId }" >> $LOG 2>&1
echo "$(date '+%F %H:%M') rag2same done; run without RAG cancelled" >> $LOG
echo "$(date '+%F %H:%M') run without RAG cancelled by the user" >> results/dpo_eval_queue.log

$PY scripts/invented_numbers.py medbot_old medbot_plus_A medbot_plus_B medbot_plus_A_rag2same medbot_raft \
  medbot_raft_rag2same medbot_raft_rag2rr05 medbot_dpo2_rag2same > results/harness/invented_numbers.md
echo "$(date '+%F %H:%M') invented numbers done" >> $LOG

judge() {  # model key logname
  for pass in 1 2 3 4 5 6 7; do
    out=$(GEMINI_API_KEY=$2 JUDGE_MODEL=$1 $PY scripts/llm_judge.py dpo 2>&1)
    echo "$out" >> results/llm_judge/$3.log
    echo "$(date '+%F %H:%M') $1 pass $pass: $(echo "$out" | head -1)" >> $LOG
    echo "$out" | grep -q "failed" || break
    sleep 300
  done
}
judge gemini-3.5-flash-lite "$KEY1" dpo_flash35 &
judge gemini-3.1-flash-lite "$KEY2" dpo_flash31 &
wait
PLUS_JUDGES=gemini-3.5-flash-lite,gemini-3.1-flash-lite $PY scripts/llm_judge.py dpo_report > /dev/null 2>&1
echo "$(date '+%F %H:%M') judges done, report results/llm_judge/dpo.md" >> $LOG
