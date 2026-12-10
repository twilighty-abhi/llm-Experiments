#!/bin/bash
# All arms, one after another (they share ports 8291/8292). Judge = Claude Haiku for every arm.
cd "$(dirname "$0")/../.."
PY=core/.venv/bin/python
B=benchmarks/slm_seat
rm -rf $B/runs/smoke-haiku
for spec in "haiku anthropic:claude-haiku-5-5" "sonnet anthropic:claude-sonnet-5-5" \
            "qwen9b mlx:mlx-community/Qwen3.5-9B-4bit" "qwen4b ollama:qwen3.5:4b-mlx"; do
  set -- $spec
  echo "=== $1 ($2) $(date)"
  $PY $B/run.py --arm "$1" --seat "$2"
done
$PY $B/run.py report
echo "=== done $(date)"
