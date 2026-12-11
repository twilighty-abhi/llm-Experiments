#!/bin/bash
# Corrected arms: views-first and the vocabulary router now read the menu from the USER message (where idli puts it).
cd "$(dirname "$0")/../.."
PY=core/.venv/bin/python
B=benchmarks/slm_seat
V=$HOME/idli-sbx/slm-seat-views
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170; }
run qwen4bmlx-l-vf-views    mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --lark --views-first" --pristine $V
run qwen4bmlx-l-rr-vf-views mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --lark --route-rules --views-first" --pristine $V
run qwen4bmlx-l-rr-r1       mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --lark --route-rules"
run sonnet-vf-views         anthropic:claude-sonnet-5-5 --pristine $V --seat-args=--views-first
$PY $B/run.py report
echo "=== done $(date)"
