#!/bin/bash
# After night_chain8.sh: deterministic router (store vocabulary -> sheet_rows) + per-route grammar, raw and views data.
cd "$(dirname "$0")/../.."
sleep 60
while pgrep -f "night_chain8.sh" >/dev/null; do sleep 30; done
PY=core/.venv/bin/python
B=benchmarks/slm_seat
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170; }
run qwen4bmlx-l-rr-vf-views mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --lark --route-rules --views-first" --pristine $HOME/idli-sbx/slm-seat-views
run qwen4bmlx-l-rr-r1       mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --lark --route-rules"
$PY $B/run.py report
$PY $B/make_seat_report.py
echo "=== done $(date)"
