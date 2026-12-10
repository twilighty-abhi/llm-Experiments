#!/bin/bash
# After night_chain6.sh: two-stage seat — the 4B first picks a route (one constrained word), then plans under a per-route
# grammar (sheet_rows: only query / get sheet / list rows). Raw data and views data.
cd "$(dirname "$0")/../.."
sleep 90
while pgrep -f "night_chain5.sh|night_chain6.sh" >/dev/null; do sleep 30; done
PY=core/.venv/bin/python
B=benchmarks/slm_seat
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170; }
run qwen4bmlx-l-route-r1        mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --lark --route"
run qwen4bmlx-l-route-vf-views  mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --lark --route --views-first" --pristine $HOME/idli-sbx/slm-seat-views
$PY $B/run.py report
$PY $B/make_seat_report.py
echo "=== done $(date)"
