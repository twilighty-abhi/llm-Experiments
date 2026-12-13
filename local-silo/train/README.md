# train/: LoRA for local-silo's typed actions (roadmap stage 4b, 16-hour plan Phase 3 option A)

The aim is to teach Qwen3.5-4B to pick local-silo's actions correctly, then serve it with the same llama-server and
JSON-schema grammar the eval uses. Training data comes **only** from training worlds (`testdata/worlds/train/w4..w20`),
never from world 1, w2 or w3.

## Launch (unattended, GPU free)

```sh
train/run_all.sh                      # logs and copies in runs/lora/<time>/
ITERS=600 train/run_all.sh            # shorter run
STEPS="data stats" train/run_all.sh   # only build and measure the data
```

Steps: `data` → `stats` → `selftest` → `train` → `check` → `export`.

- The run refuses to start while a llama-server is running, unless `FORCE=1`.
- It stops itself if the training loss is not falling after 25% of the iterations (the plan's stop rule).
- Outputs:
  - `~/dev/e2e-llamacpp/Qwen3.5-4B-lsft-Q4_K_M.gguf` and `-Q8_0.gguf`;
  - the same-pipeline baselines `Qwen3.5-4B-nolora-Q4_K_M.gguf` and `-Q8_0.gguf`.

## Files

| File | What it does |
|---|---|
| `make_sft.py` | Ingests each training world. Replays its oracle through the real `agent.ask` and records every model call: the exact system and user messages, plus the reply. The reply's keys are ordered the way llama.cpp's grammar forces them, and it is validated against `plan_schema`. Answers are composed from the results by code and kept only if `eval/score.py` passes them. Questions get template paraphrases (no LLM). Writes `train.jsonl` and `valid.jsonl` (the last world is held out) plus `report.json`. `--smoke` uses world 1 and writes a NOT-FOR-TRAINING marker. |
| `token_stats.py` | Token lengths under the real Qwen3.5 chat template |
| `lora.yaml` | mlx_lm config: 4-bit QLoRA, rank 16, scale 2, last 16 layers, attention + linear-attention + MLP projections, prompt masked, max_seq 4096, batch 1 × grad-accum 4, 800 iters, lr 1.5e-4 cosine |
| `lora_train.py` | `mlx_lm lora` with the memory fixes Qwen3.5 needs (see Risks). `--selftest` checks the loss. |
| `qwen35_chunked.py` | Chunked gated-delta rule for training. Its selftest checks it against mlx_lm's recurrence (outputs and gradients). |
| `check_adapter.py` | Greedy MLX generation on validation samples, with and without the adapter |
| `merge_lora_hf.py` | Merges the adapter into the original HF bf16 weights. `--selftest` checks it. |
| `export_gguf.sh` | llama.cpp b13144 source and `train/.venv-convert` → merge → `convert_hf_to_gguf.py` → `llama-quantize` Q4_K_M and Q8_0, for both lsft and nolora |

## Time (Apple M5, 16 GB)

- Prompts are ~2.1k tokens (world 1: p50 2069, max 3058). Each step trains on 1 sample, and only ~50 of its
  tokens carry loss.
- **Measured on 2026-12-13 with the GPU shared with a 9B eval:** 60–140 s per step, peak 7.1 GB. That number is
  not usable for planning.
- With the GPU free, I expect about 7–12 s per step. This is an inference from the eval's prefill speed, not a
  measurement:
  - 800 iters: about 1.5–2.7 h;
  - 600 iters: about 1.2–2 h.
- `losses.jsonl` shows it/s after the first 10 steps. If that is below 0.08 it/s, stop and rerun with `ITERS=600`.
- Export, CPU only, after the first ~9 GB download: about 15–30 min for both models.

## Risks

1. **mlx_lm cannot train Qwen3.5 at these lengths without the patch.** In training mode, the linear-attention layers
   run a per-token Python loop that keeps ~6 MB per token per layer (~13 GB per layer at 2k tokens). The default loss
   also builds 2k × 248k-vocab logits.
   - `lora_train.py` swaps in a chunked WY-form gated-delta rule (verified against mlx_lm's recurrence).
   - It computes logits only over a 512-token window from the first assistant token (verified equal to mlx_lm's
     loss).
   - It keeps the frozen lower layers on the fast kernel.
   - A first version used a power-series inverse and gave NaN on real keys. It is fixed, and a correlated-key test
     was added.
2. **Fuse/convert:** `mlx_lm fuse` output can't go to `convert_hf_to_gguf.py`. MLX stores Qwen3.5 norms already +1
   and conv1d transposed, and the converter adds the +1 again. So we merge into the original HF weights instead.
   - The b13144 converter supports `Qwen3_5ForConditionalGeneration`.
   - A header-only dry run on Qwen/Qwen3.5-4B gave 393 tensors and no errors. Unsloth's GGUF has 426 tensors,
     probably because it also has the MTP head; llama-server doesn't need it.
   - transformers 4.57.6, pinned by llama.cpp, doesn't know `qwen3_5`. The converter falls back to config.json
     (warning only).
3. **Fair comparison:** the existing `Qwen3.5-4B-Q4_K_M.gguf` is Unsloth's, made with an imatrix. Ours has no
   imatrix, so compare lsft against **nolora** (same pipeline). An imatrix from the training prompts
   (`llama-imatrix`) is a possible follow-up.
4. **Answer style:** trained answers are code-composed ("3 found (date | subject): - …"). They pass the grader but
   are terse. Use `make_sft.py --kinds plan` to train only the plan rounds if answers get worse.
5. **Untested at full scale:** the 8-bit base, a full run's speed and memory, and the full merge/convert/quantize
   (only dry-run and selftests so far).
6. **Oracle module format** for the new worlds is assumed to be `models(task_id, question)` returning
   `(model, judge_model)`, in `oracle.py` (or any `.py` in the world folder with `def models(`). Data is read from
   `<world>/data/`, `<world>/store/` or the world folder itself.
