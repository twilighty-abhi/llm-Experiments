#!/bin/bash
# Local-model benchmark chain (sequential: one local model in memory at a time).
cd "$(dirname "$0")"
PY=.venv/bin/python
L=bench_irrigation/results_local.jsonl
M="qwen3.5:4b-mlx,mlx:mlx-community/Qwen3.5-9B-4bit"
LOG=bench_irrigation/log_local.txt
echo "=== chain start $(date)" >> $LOG
$PY bench_irrigation.py run --models "$M" --modes code_guarded --results $L >> $LOG 2>&1
$PY bench_irrigation.py run --models "$M" --modes direct --qids E1,E3,E5,N3,N4,N5,J3,J5,J6,J9 --results $L >> $LOG 2>&1
$PY bench_irrigation.py run --models "$M" --modes code_profile --results $L >> $LOG 2>&1
$PY inject_test.py run --models "$M" >> $LOG 2>&1
echo "=== chain end $(date)" >> $LOG
