#!/bin/bash
cd "$(dirname "$0")/../.."
for r in 2 3; do
  for spec in "haiku anthropic:claude-haiku-5-5" "sonnet anthropic:claude-sonnet-5-5"; do
    set -- $spec
    core/.venv/bin/python benchmarks/slm_seat/run.py --arm "$1-r$r" --seat "$2" 2>&1 | grep -c -E "^[A-Z][0-9]{2} +(OK|XX)"
  done
done
