#!/bin/bash
# After night_chain2.sh: the "product config" — views sandbox (header fix + Claude-made views), views first in the menu,
# escape-safe grammar; base 4B vs LoRA 4B vs Sonnet, all 28 tasks.
cd "$(dirname "$0")/../.."
sleep 60
while pgrep -f "night_chain.sh|night_chain2.sh" >/dev/null; do sleep 30; done
PY=core/.venv/bin/python
B=benchmarks/slm_seat
P=$HOME/idli-sbx/slm-seat-views
G="--grammar --strict-plan --lark --views-first"
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170; }
run sonnet-vf-views          anthropic:claude-sonnet-5-5 --pristine $P
run qwen4bmlx-lora-l-vf-views mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "$G --adapter $PWD/$B/train/adapter-4b-best" --pristine $P
run qwen4bmlx-l-vf-views      mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "$G" --pristine $P
run haiku-vf-views           anthropic:claude-haiku-5-5 --pristine $P
$PY $B/run.py report
echo "=== done $(date)"
