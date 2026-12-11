#!/bin/bash
# Rest of the night: data-layer variants, then a LoRA for the 4B on all teacher data, then its benchmark run.
cd "$(dirname "$0")/../.."
PY=core/.venv/bin/python
B=benchmarks/slm_seat
S="S01,S02,S03"
run() { echo "=== $1 $(date)"; $PY $B/run.py --arm "$1" --seat "$2" "${@:3}" 2>&1 | grep -E "^[A-Z][0-9]{2} +(OK|XX)" | cut -c1-170; }
for v in hdr views; do
  P=$HOME/idli-sbx/slm-seat-$v
  run sonnet-$v     anthropic:claude-sonnet-5-5 --only $S --pristine $P
  run qwen9b-g-$v   mlx:mlx-community/Qwen3.5-9B-4bit --seat-args "--grammar --strict-plan" --only $S --pristine $P
  run qwen4b-$v     ollama:qwen3.5:4b-mlx --only $S --pristine $P
  run qwen2b-lora-g-$v mlx:mlx-community/Qwen3.5-2B-4bit --seat-args "--grammar --strict-plan --adapter $PWD/$B/train/adapter-2b-300" --only $S --pristine $P
done
ollama stop qwen3.5:4b-mlx 2>/dev/null
echo "=== train 4B LoRA $(date)"
OUT=$PWD/$B/train/adapter-4b
rm -rf $OUT
$HOME/dev/rapidmlx-venv/bin/python -m rapid_mlx._finetune_runner --qwen35 --train --fine-tune-type=lora \
  --model=mlx-community/Qwen3.5-4B-4bit --data=$PWD/$B/train/sft2 --adapter-path=$OUT --iters=400 --batch-size=1 \
  --num-layers=16 --learning-rate=3e-5 --max-seq-length=4096 --mask-prompt --grad-checkpoint --steps-per-report=25 \
  --steps-per-eval=100 --val-batches=20 --save-every=100 > $B/train/lora-4b.log 2>&1
BEST=$(grep -E "^Iter [0-9]+: Val loss" $B/train/lora-4b.log | awk '{gsub(":","",$2); print $2, $5}' | sed 's/,//' | sort -k2 -g | head -1 | awk '{print $1}')
echo "best checkpoint: iter $BEST"; grep -E "Val loss" $B/train/lora-4b.log
mkdir -p $OUT-best && cp $OUT/adapter_config.json $OUT-best/
if [ "$BEST" = "1" ] || [ -z "$BEST" ]; then cp $OUT/adapters.safetensors $OUT-best/; else cp $OUT/$(printf "%07d" $BEST)_adapters.safetensors $OUT-best/adapters.safetensors; fi
run qwen4bmlx-lora-g-r1 mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --adapter $OUT-best"
run qwen4bmlx-lora-g-views mlx:mlx-community/Qwen3.5-4B-4bit --seat-args "--grammar --strict-plan --adapter $OUT-best" --only $S --pristine $HOME/idli-sbx/slm-seat-views
$PY $B/run.py report
echo "=== done $(date)"
