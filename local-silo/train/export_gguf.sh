#!/usr/bin/env bash
# Adapter -> merged HF bf16 -> GGUF bf16 -> Q4_K_M and Q8_0, for llama-server (same server + grammar as the eval).
#
#   train/export_gguf.sh                       # adapter train/adapters/lsft-4b
#   ADAPTER=path NAME=Qwen3.5-4B-lsft2 train/export_gguf.sh
#
# Steps (CPU only, no model server):
#   1. llama.cpp source b13144 (matches the llama-server binaries) in ~/dev/e2e-llamacpp/src, and its converter
#      requirements in train/.venv-convert (never the project .venv);
#   2. the ORIGINAL Qwen/Qwen3.5-4B bf16 weights (~9 GB, pinned revision) in ~/dev/e2e-llamacpp/hf/Qwen3.5-4B;
#   3. merge_lora_hf.py: adapter delta into those weights (not `mlx_lm fuse`: see merge_lora_hf.py for why);
#   4. convert_hf_to_gguf.py -> BF16 GGUF; llama-quantize -> Q4_K_M and Q8_0;
#   5. BASELINE=1 (default): the same pipeline without the adapter -> Qwen3.5-4B-nolora-Q4_K_M/Q8_0.gguf. The existing
#      Qwen3.5-4B-Q4_K_M.gguf is Unsloth's, quantized with an imatrix; ours are not, so compare lsft with nolora.
# Outputs: ~/dev/e2e-llamacpp/${NAME}-Q4_K_M.gguf, ${NAME}-Q8_0.gguf (+ nolora twins).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LCPP="${LCPP:-$HOME/dev/e2e-llamacpp}"
TAG=b13144
SRC="$LCPP/src/llama.cpp-$TAG"
BIN="$LCPP/llama-$TAG"
VENV="$ROOT/train/.venv-convert"
ADAPTER="${ADAPTER:-$ROOT/train/adapters/lsft-4b}"
NAME="${NAME:-Qwen3.5-4B-lsft}"
HF_REPO=Qwen/Qwen3.5-4B
HF_REV="${HF_REV:-851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"   # the revision checked on 2026-12-13
HF_BASE="${HF_BASE:-$LCPP/hf/Qwen3.5-4B}"
MERGED="$LCPP/hf/$NAME"
BASELINE="${BASELINE:-1}"
KEEP_BF16="${KEEP_BF16:-0}"       # 1 keeps the ~8.7 GB BF16 GGUFs and the merged HF folder
QUANTS="${QUANTS:-Q4_K_M Q8_0}"
THREADS="${THREADS:-8}"

say() { echo "[export $(date +%H:%M:%S)] $*"; }

[ -f "$ADAPTER/adapters.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
[ -x "$BIN/llama-quantize" ] || { echo "no llama-quantize in $BIN"; exit 1; }

# 1. converter source and venv
if [ ! -f "$SRC/convert_hf_to_gguf.py" ]; then
  say "downloading llama.cpp $TAG source"
  mkdir -p "$LCPP/src"
  tmp="$(mktemp -d)"
  curl -sSfL -o "$tmp/src.tar.gz" "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz"
  tar xzf "$tmp/src.tar.gz" -C "$LCPP/src"
  rm -rf "$tmp"
fi
if [ ! -x "$VENV/bin/python" ]; then
  say "creating $VENV"
  python3.12 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  grep -v '^gguf\|^-r' "$SRC/requirements/requirements-convert_hf_to_gguf.txt" > "$VENV/req.txt"
  "$VENV/bin/pip" install -q -r "$VENV/req.txt" -r "$SRC/requirements/requirements-convert_legacy_llama.txt"
  "$VENV/bin/pip" install -q "$SRC/gguf-py"
fi
PY="$VENV/bin/python"

# 2. original HF weights
if [ ! -f "$HF_BASE/model.safetensors.index.json" ] || \
   [ "$(ls "$HF_BASE"/model.safetensors-*.safetensors 2>/dev/null | wc -l | tr -d ' ')" != "2" ]; then
  say "downloading $HF_REPO@$HF_REV (~9 GB) to $HF_BASE"
  "$PY" -I -c "from huggingface_hub import snapshot_download as s; s('$HF_REPO', revision='$HF_REV', local_dir='$HF_BASE')"
fi

convert() {  # $1 = HF folder, $2 = output name stem
  local bf16="$LCPP/$2-BF16.gguf"
  say "convert $1 -> $bf16"
  "$PY" "$SRC/convert_hf_to_gguf.py" "$1" --outtype bf16 --outfile "$bf16"
  for q in $QUANTS; do
    say "quantize $q -> $LCPP/$2-$q.gguf"
    "$BIN/llama-quantize" "$bf16" "$LCPP/$2-$q.gguf" "$q" "$THREADS"
  done
  "$PY" -I -c "
from gguf import GGUFReader
import os, sys
for q in sys.argv[1:]:
    p = os.path.join('$LCPP', '$2-' + q + '.gguf')
    r = GGUFReader(p)
    arch = bytes(r.fields['general.architecture'].parts[-1]).decode()
    print(f'  {os.path.basename(p)}: {os.path.getsize(p)/1e9:.2f} GB, {len(r.tensors)} tensors, arch {arch}')
" $QUANTS
  [ "$KEEP_BF16" = 1 ] || rm -f "$bf16"
}

# 3. merge, 4. convert + quantize
say "merging $ADAPTER into $HF_BASE -> $MERGED"
"$PY" "$ROOT/train/merge_lora_hf.py" --base "$HF_BASE" --adapter "$ADAPTER" --out "$MERGED"
convert "$MERGED" "$NAME"
[ "$KEEP_BF16" = 1 ] || rm -f "$MERGED"/*.safetensors

# 5. same-pipeline baseline
if [ "$BASELINE" = 1 ] && [ ! -f "$LCPP/Qwen3.5-4B-nolora-Q4_K_M.gguf" ]; then
  convert "$HF_BASE" "Qwen3.5-4B-nolora"
fi
say "done. Serve exactly like the eval, e.g.:"
say "  $BIN/llama-server -m $LCPP/$NAME-Q4_K_M.gguf <same flags as the baseline run>"
