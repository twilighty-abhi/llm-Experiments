#!/bin/bash
# Re-run of the worlds 1-4 4B LoRA (the first attempt died of Metal OOM when a smoke test ran alongside). Nothing else may run.
cd "$(dirname "$0")/../.."
PY=core/.venv/bin/python
B=benchmarks/slm_seat
A=$PWD/$B/train
rm -rf $A/adapter-4b-w14 $B/runs/qwen4bmlx-loraw14-l-r1
echo "=== train $(date)"
$HOME/dev/rapidmlx-venv/bin/python -m rapid_mlx._finetune_runner --qwen35 --train --fine-tune-type=lora \
  --model=mlx-community/Qwen3.5-4B-4bit --data=$A/sft --adapter-path=$A/adapter-4b-w14 --iters=300 --batch-size=1 \
  --num-layers=16 --learning-rate=3e-5 --max-seq-length=4096 --mask-prompt --grad-checkpoint --steps-per-report=25 \
  --steps-per-eval=100 --val-batches=12 --save-every=100 > $B/train/lora-4b-w14.log 2>&1 || { echo "TRAINING FAILED"; exit 1; }
grep -E "Val loss" $B/train/lora-4b-w14.log
echo "=== qwen4bmlx-loraw14-l-r1 $(date)"
$PY $B/run.py --arm qwen4bmlx-loraw14-l-r1 --seat mlx:mlx-community/Qwen3.5-4B-4bit \
  --seat-args "--grammar --strict-plan --lark --adapter $A/adapter-4b-w14" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170
$PY $B/run.py report
$PY $B/make_seat_report.py
echo "=== done $(date)"
