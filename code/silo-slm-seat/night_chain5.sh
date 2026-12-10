#!/bin/bash
# After night_chain4.sh: why did the 4B LoRA (worlds 1-8, 779 pairs) regress on mail/calendar while gaining on sheets?
#  (a) earlier checkpoint (iter 100) of the same run;  (b) 4B trained on the 2B's recipe (worlds 1-4 only, 300 steps).
cd "$(dirname "$0")/../.."
sleep 120
while pgrep -f "night_chain.sh|night_chain2.sh|night_chain3.sh|night_chain4.sh" >/dev/null; do sleep 30; done
PY=core/.venv/bin/python
B=benchmarks/slm_seat
G="--grammar --strict-plan --lark"
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170; }
A=$PWD/$B/train
mkdir -p $A/adapter-4b-100 && cp $A/adapter-4b/adapter_config.json $A/adapter-4b-100/ && cp $A/adapter-4b/0000100_adapters.safetensors $A/adapter-4b-100/adapters.safetensors
run qwen4bmlx-lora100-l-r1 mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "$G --adapter $A/adapter-4b-100"
echo "=== train 4B LoRA on worlds 1-4 $(date)"
rm -rf $A/adapter-4b-w14
$HOME/dev/rapidmlx-venv/bin/python -m rapid_mlx._finetune_runner --qwen35 --train --fine-tune-type=lora \
  --model=mlx-community/Qwen3.5-4B-4bit --data=$A/sft --adapter-path=$A/adapter-4b-w14 --iters=300 --batch-size=1 \
  --num-layers=16 --learning-rate=3e-5 --max-seq-length=4096 --mask-prompt --grad-checkpoint --steps-per-report=25 \
  --steps-per-eval=100 --val-batches=12 --save-every=100 > $B/train/lora-4b-w14.log 2>&1
grep -E "Val loss" $B/train/lora-4b-w14.log
run qwen4bmlx-loraw14-l-r1 mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "$G --adapter $A/adapter-4b-w14"
$PY $B/run.py report
$PY $B/make_seat_report.py
echo "=== done $(date)"
