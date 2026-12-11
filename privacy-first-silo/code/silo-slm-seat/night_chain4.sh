#!/bin/bash
# After night_chain3.sh: FULLY LOCAL — seat = 4B + LoRA (Lark grammar, views first), judge = 4B base with JSON-schema grammar.
cd "$(dirname "$0")/../.."
sleep 90
while pgrep -f "night_chain.sh|night_chain2.sh|night_chain3.sh" >/dev/null; do sleep 30; done
PY=core/.venv/bin/python
B=benchmarks/slm_seat
P=$HOME/idli-sbx/slm-seat-views
G="--grammar --strict-plan --lark --views-first"
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170; }
run qwen4bmlx-lora-l-vf-views-localjudge mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "$G --adapter $PWD/$B/train/adapter-4b-best" \
    --pristine $P --judge mlx:mlx-community/Qwen3.5-4B-4bit --judge-args "--grammar"
$PY $B/run.py report
$PY $B/make_seat_report.py
echo "=== done $(date)"
