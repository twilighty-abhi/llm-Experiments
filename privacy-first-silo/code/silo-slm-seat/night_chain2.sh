#!/bin/bash
# After night_chain.sh: the escape-safe Lark grammar (--lark) on the full 28 tasks, plain and with LoRA adapters.
cd "$(dirname "$0")/../.."
while pgrep -f night_chain.sh >/dev/null; do sleep 30; done
PY=core/.venv/bin/python
B=benchmarks/slm_seat
G="--grammar --strict-plan --lark"
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170; }
run qwen4bmlx-l-r1      mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "$G"
run qwen4bmlx-lora-l-r1 mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "$G --adapter $PWD/$B/train/adapter-4b-best"
run qwen2b-lora-l-r1    mlx:mlx-community/Qwen3.5-2B-4bit --seat-args "$G --adapter $PWD/$B/train/adapter-2b-300"
run qwen9b-l-r1         mlx:mlx-community/Qwen3.5-9B-4bit --seat-args "$G"
run qwen4bmlx-lora-l-r2 mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "$G --adapter $PWD/$B/train/adapter-4b-best"
$PY $B/run.py report
echo "=== done $(date)"
