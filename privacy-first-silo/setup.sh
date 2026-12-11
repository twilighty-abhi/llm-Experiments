#!/bin/bash
# Recreate the working layout used by these experiments on a fresh Mac (Apple Silicon, Python 3.12, git, Homebrew).
# Safe to re-run: it never overwrites an existing ~/dev/silo/benchmarks/slm_seat or an existing venv.
#   ./setup.sh            # default WORK=~/dev
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HOME/dev}"
PY="${PY:-python3.12}"
mkdir -p "$WORK"

# 1) silo (idli) at the commit the benchmark was built against
if [ ! -d "$WORK/silo/.git" ]; then
  git clone https://github.com/bprashanth/silo.git "$WORK/silo"
  git -C "$WORK/silo" checkout 2ac766b
fi
if [ ! -e "$WORK/silo/benchmarks/slm_seat" ]; then
  ln -s "$HERE/code/silo-slm-seat" "$WORK/silo/benchmarks/slm_seat"
  echo "linked benchmarks/slm_seat -> $HERE/code/silo-slm-seat"
fi
if [ ! -x "$WORK/silo/core/.venv/bin/python" ]; then
  "$PY" -m venv "$WORK/silo/core/.venv"
  "$WORK/silo/core/.venv/bin/pip" install -q -r "$HERE/env/silo-core.requirements.txt"
fi

# 2) privacy-harness-spike (also provides MLX_PY for the seat benchmark)
if [ ! -d "$WORK/privacy-harness-spike" ]; then
  cp -R "$HERE/code/privacy-harness-spike" "$WORK/privacy-harness-spike"
fi
if [ ! -x "$WORK/privacy-harness-spike/.venv/bin/python" ]; then
  "$PY" -m venv "$WORK/privacy-harness-spike/.venv"
  "$WORK/privacy-harness-spike/.venv/bin/pip" install -q -r "$HERE/env/privacy-harness-spike.requirements.txt"
fi

# 3) Rapid-MLX venv for LoRA training (Qwen3.5 RMSNorm patch lives in rapid_mlx/patches/qwen3_5_norm_shift.py)
if [ ! -x "$WORK/rapidmlx-venv/bin/python" ]; then
  "$PY" -m venv "$WORK/rapidmlx-venv"
  "$WORK/rapidmlx-venv/bin/pip" install -q -r "$HERE/env/rapidmlx-venv.requirements.txt"
fi

# 4) models (downloads ~10 GB on first run)
"$WORK/privacy-harness-spike/.venv/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download
for r in ['mlx-community/Qwen3.5-4B-4bit', 'mlx-community/Qwen3.5-2B-4bit', 'mlx-community/Qwen3.5-9B-4bit', 'openai/privacy-filter']:
    print(r, snapshot_download(r))
EOF
command -v ollama >/dev/null && ollama pull qwen3.5:4b-mlx || echo "ollama not installed (only needed for the qwen4b Ollama arms)"

# 5) synthetic idli sandboxes (the eval world and its data variants)
mkdir -p "$HOME/idli-sbx"
for d in slm-seat-pristine slm-seat-hdr slm-seat-views; do
  [ -e "$HOME/idli-sbx/$d" ] || cp -R "$HERE/data-synthetic/$d" "$HOME/idli-sbx/$d"
done

cat <<MSG
Done. Still needed by hand:
  - ANTHROPIC_API_KEY=... in ~/.hermes/.env (scripts read it from there)
  - the real irrigation workbook at ~/Downloads/irrigation_grant_impact_2026.xlsx (only for the irrigation bench;
    copy from SENSITIVE_LOCAL_ONLY/ — never upload it)
  - Google Chrome (PDF reports are printed with headless Chrome)
Smoke test:
  cd $WORK/silo && core/.venv/bin/python benchmarks/slm_seat/run.py --arm smoke --seat mlx:mlx-community/Qwen3.5-4B-4bit \\
     --seat-args "--grammar --strict-plan --lark" --only M01,K01,S04
MSG
