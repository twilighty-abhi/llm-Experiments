#!/bin/bash
# After night_chain5.sh: FULLY LOCAL product config — seat = base 4B (Lark grammar, views first), judge = same 4B with JSON grammar.
cd "$(dirname "$0")/../.."
sleep 60
while pgrep -f "night_chain5.sh" >/dev/null; do sleep 30; done
PY=core/.venv/bin/python
B=benchmarks/slm_seat
P=$HOME/idli-sbx/slm-seat-views
echo "=== qwen4bmlx-l-vf-views-localjudge $(date)"
$PY $B/run.py --arm qwen4bmlx-l-vf-views-localjudge --seat mlx:mlx-community/Qwen3.5-4B-4bit \
  --seat-args "--grammar --strict-plan --lark --views-first" --pristine $P \
  --judge mlx:mlx-community/Qwen3.5-4B-4bit --judge-args=--grammar 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170
$PY $B/run.py report
$PY $B/make_seat_report.py
echo "=== done $(date)"
