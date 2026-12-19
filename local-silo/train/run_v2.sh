#!/usr/bin/env bash
# LoRA v2 (2026-12-16): base model's own graded-correct runs on training worlds + oracle data -> LoRA -> GGUF
# Q4_K_M, plain and with an imatrix from the training prompts. Synthetic data only. Run as a runner "cmd" job (gpu).
#
#   bash train/run_v2.sh                 # waits for runs/n17 training-world runs, then everything
#   STEPS="data train export imatrix" bash train/run_v2.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
RUNS="${RUNS:-runs/n17}"
DATA="${DATA:-$ROOT/train/data_self}"
ADAPTER="${ADAPTER:-$ROOT/train/adapters/lsft2-4b}"
NAME="${NAME:-Qwen3.5-4B-lsft2}"
LCPP="$HOME/dev/e2e-llamacpp"
BIN="$LCPP/llama-b13144"
STEPS="${STEPS:-wait data train export imatrix}"
OUT="$ROOT/runs/lora/v2-$(date +%Y%m%d-%H%M)"
mkdir -p "$OUT"
log() { echo "[run_v2 $(date +%H:%M:%S)] $*" | tee -a "$OUT/run_v2.log"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

if has wait; then  # all 17 training-world runs finished (or 40 min passed)
  for i in $(seq 1 40); do
    n=$(ls -d $RUNS/*-trainw*-r1/summary.json 2>/dev/null | wc -l | tr -d ' ')
    [ "$n" -ge 17 ] && break
    log "waiting for training-world runs: $n/17"; sleep 60
  done
fi
if has data; then
  log "data"
  .venv/bin/python train/make_sft_self.py --runs "$RUNS" --match "${MATCH:-}" ${WIDE:+--wide-oracle "$WIDE"} --oracle train/data --out "$DATA" --oracle-n "${ORACLE_N:-2600}" --oracle-kinds "${ORACLE_KINDS:-plan,answer,final}" \
    > "$OUT/data.log" 2>&1
  tail -20 "$OUT/data.log" | tee -a "$OUT/run_v2.log"
fi
if has train; then
  log "train"
  DATA="$DATA" ADAPTER="$ADAPTER" OUT="$OUT/lora" STEPS="stats train check" LORA_YAML="${LORA_YAML:-train/lora.yaml}" bash train/run_all.sh >> "$OUT/run_v2.log" 2>&1
fi
if has export; then
  log "export"
  ADAPTER="$ADAPTER" NAME="$NAME" BASELINE=0 KEEP_BF16=1 QUANTS="Q4_K_M" HF_HUB_OFFLINE=1 \
    bash train/export_gguf.sh > "$OUT/export.log" 2>&1
  tail -3 "$OUT/export.log" | tee -a "$OUT/run_v2.log"
fi
if has imatrix; then
  log "imatrix calibration text from training prompts (synthetic worlds)"
  .venv/bin/python - "$DATA/train.jsonl" "$OUT/calib.txt" <<'EOF'
import json, random, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
random.Random(0).shuffle(rows)
with open(sys.argv[2], 'w') as f:
    for r in rows[:160]:
        f.write('\n'.join(m['content'] for m in r['messages']) + '\n\n')
EOF
  "$BIN/llama-imatrix" -m "$LCPP/$NAME-BF16.gguf" -f "$OUT/calib.txt" -o "$OUT/imatrix.gguf" -c 2048 --chunks 120 \
    -ngl 99 > "$OUT/imatrix.log" 2>&1 || { log "imatrix failed, see $OUT/imatrix.log"; exit 1; }
  "$BIN/llama-quantize" --imatrix "$OUT/imatrix.gguf" "$LCPP/$NAME-BF16.gguf" "$LCPP/${NAME}i-Q4_K_M.gguf" Q4_K_M 8 \
    > "$OUT/quant_i.log" 2>&1
  ls -la "$LCPP/${NAME}i-Q4_K_M.gguf" | tee -a "$OUT/run_v2.log"
  rm -f "$LCPP/$NAME-BF16.gguf"   # made by this script; the merged HF folder stays for later quants
fi
log "done"
