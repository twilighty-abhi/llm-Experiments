#!/usr/bin/env bash
# Phase 3 option A, unattended: SFT data -> LoRA on Qwen3.5-4B (MLX) -> adapter check -> GGUF Q4_K_M / Q8_0.
#
#   train/run_all.sh                     # everything, logs in runs/lora/<time>/
#   STEPS="data train" train/run_all.sh  # only some steps: data stats selftest train check export
#   ITERS=600 train/run_all.sh           # shorter training (see the time estimate in train/README.md)
#
# Needs: training worlds in testdata/worlds/train/ (built by the world generator; never w1-w3), the project .venv,
# ~/dev/rapidmlx-venv (mlx_lm), ~/dev/e2e-llamacpp/llama-b13144. Synthetic data only. No LLM API calls; the only
# downloads are llama.cpp source / converter packages / the Qwen3.5-4B HF weights (export step, first time).
# Run it with the Mac's GPU free: training wants ~7-9 GB of unified memory. It refuses to start while a
# llama-server is running unless FORCE=1 (then it also sets LSFT_NO_WIRED=1).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STAMP="$(date +%Y%m%d-%H%M)"
OUT="${OUT:-$ROOT/runs/lora/$STAMP}"
DATA="${DATA:-$ROOT/train/data}"
ADAPTER="${ADAPTER:-$ROOT/train/adapters/lsft-4b-$STAMP}"
STEPS="${STEPS:-data stats selftest train check export}"
MLXPY="${MLXPY:-$HOME/dev/rapidmlx-venv/bin/python}"
AUG="${AUG:-3}"
EXTRA=()
[ -n "${ITERS:-}" ] && EXTRA+=(--iters "$ITERS")
[ -n "${MODEL:-}" ] && EXTRA+=(--model "$MODEL")
mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 LSFT_LOSS_LOG="$OUT/losses.jsonl" LSFT_STOP_IF_FLAT="${LSFT_STOP_IF_FLAT:-1}"

log() { echo "[run_all $(date +%H:%M:%S)] $*" | tee -a "$OUT/run_all.log"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
step() { local name="$1"; shift; log "START $name"; local t0=$SECONDS
  if "$@" > >(tee "$OUT/$name.log") 2>&1; then log "OK    $name ($((SECONDS - t0)) s)"
  else log "FAIL  $name ($((SECONDS - t0)) s), see $OUT/$name.log"; exit 1; fi; }

if pgrep -x llama-server >/dev/null && { has train || has check; }; then
  if [ "${FORCE:-0}" != 1 ]; then log "a llama-server is running (GPU busy); stop it or FORCE=1"; exit 1; fi
  export LSFT_NO_WIRED=1
fi
log "out $OUT  data $DATA  adapter $ADAPTER  steps: $STEPS"
git -C "$ROOT" rev-parse --short HEAD > "$OUT/git_head.txt" 2>/dev/null || true
LORA_YAML="${LORA_YAML:-train/lora.yaml}"
cp "$ROOT/$LORA_YAML" "$OUT/lora.yaml"

has data     && step data     .venv/bin/python train/make_sft.py --out "$DATA" --aug "$AUG"
[ -f "$DATA/NOT_FOR_TRAINING.txt" ] && { log "$DATA is a smoke build (world 1): refusing to train on it"; exit 1; }
has stats    && step stats    "$MLXPY" train/token_stats.py "$DATA"
has selftest && step selftest bash -c "'$MLXPY' train/qwen35_chunked.py && '$MLXPY' train/lora_train.py --selftest"
has train    && step train    "$MLXPY" train/lora_train.py -c "$LORA_YAML" --data "$DATA" --adapter-path "$ADAPTER" ${EXTRA[@]+"${EXTRA[@]}"}
has check    && step check    "$MLXPY" train/check_adapter.py --data "$DATA" --adapter "$ADAPTER" -n 16 --compare-base
has export   && step export   env ADAPTER="$ADAPTER" HF_HUB_OFFLINE=0 train/export_gguf.sh

cp "$DATA/report.json" "$OUT/sft_report.json" 2>/dev/null || true
cp "$DATA/token_stats.json" "$OUT/" 2>/dev/null || true
cp "$ADAPTER/check_adapter.json" "$OUT/" 2>/dev/null || true
log "done. Next: serve ~/dev/e2e-llamacpp/Qwen3.5-4B-lsft-Q4_K_M.gguf (and -nolora-Q4_K_M) with the eval's"
log "llama-server flags and run eval/run_eval.py on worlds 1-3 for both."
