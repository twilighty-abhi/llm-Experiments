#!/bin/bash
# Round 2: local seats, one at a time (they share ports 8291/8292 and the Mac's memory). Judge = Claude Haiku.
cd "$(dirname "$0")/../.."
PY=core/.venv/bin/python
B=benchmarks/slm_seat
LIB=$B/train/fewshot_library.jsonl
A2=$B/train/adapter-2b-300
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-160; }
run qwen9b-r1      mlx:mlx-community/Qwen3.5-9B-4bit
run qwen9b-g-r1    mlx:mlx-community/Qwen3.5-9B-4bit --seat-args "--grammar --strict-plan"
run qwen9b-gf-r1   mlx:mlx-community/Qwen3.5-9B-4bit --seat-args "--grammar --strict-plan" --fewshot $LIB
run qwen4b-f-r1    ollama:qwen3.5:4b-mlx --fewshot $LIB
$PY $B/run.py report
echo "=== done $(date)"
