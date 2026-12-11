#!/bin/bash
# Restricted-tools experiment, local models (one model in memory at a time).
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=bench_irrigation/tools/log_local.txt
Q9="mlx:mlx-community/Qwen3.5-9B-4bit"
Q4="qwen3.5:4b-mlx"
echo "=== start $(date)" >> $LOG
# questions on the frontier-built views (the idli split): tool first, then SQL, then free pandas
$PY tools_bench.py run --models "$Q9" --arms views_tool,views_sql,views_pandas --views claude-sonnet-5-5 >> $LOG 2>&1
$PY tools_bench.py run --models "$Q4" --arms views_tool,views_sql,views_pandas --views claude-sonnet-5-5 >> $LOG 2>&1
# can the 9B also build the views itself? (better error messages this time), then answer on its own views
$PY tools_bench.py build --builder "$Q9" >> $LOG 2>&1
$PY tools_bench.py check --builder "$Q9" >> $LOG 2>&1 && \
  $PY tools_bench.py run --models "$Q9" --arms views_tool --views "$Q9" >> $LOG 2>&1
$PY tools_bench.py report >> $LOG 2>&1
echo "=== end $(date)" >> $LOG
