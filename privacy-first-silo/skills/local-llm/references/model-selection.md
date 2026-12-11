# Model selection, runtimes, fine-tuning (~4–9B open-weight)

## Shortlist (re-verify recency with a web search)

| Model | License | Why / caveats |
|---|---|---|
| Qwen3.5-9B | Apache 2.0 | Best general and tool-calling model at ~9B (vendor scores: BFCL-V4 66.1, TAU2 79.1). 262K context. Its hybrid Gated DeltaNet layers keep the KV cache small. Vision is built in. Thinking is on by default. |
| Qwen3.5-4B | Apache 2.0 | Same family and chat template as the 9B. Use it to prototype fine-tunes on a 16 GB Mac. |
| Granite 4.2 8B (IBM) | Apache 2.0 | Standard attention, so easier to fine-tune. Its KV cache at 32K context is ~5× larger than Qwen3.5-9B's. |
| Gemma 4 E4B | Apache 2.0 | Good small multimodal model. |

Qwen 3.6, 3.8 and 4 ship open weights only at 27B and up. The Qwen4 open model is a 35B-A3B MoE, ~37 GB at 4-bit, so it won't fit 16 GB. For machines with 16 GB or less, the newest small Qwen is still 3.5. Dense rivals with higher vendor scores (Granite 4.2 8B, Ministral 3 8B, K2-Horizon-7B) need 4–5× the KV cache at long context, and cross-vendor scores for the same model can differ widely, so judge them on the user's eval.

## Measured: Apple M5, 16 GB, everyday apps open

| Build / runtime | Memory | Gen tok/s | Notes |
|---|---|---|---|
| Ollama `qwen3.5:4b-mlx` | 4.1–5.2 GB | ~30 (~15 while swap was busy) | Prefill ~530 tok/s. Routing 8/8 with Ollama `format` schema. Masked-schema pandas codegen 2/5 first try, 5/5 after one exception/type-driven retry. |
| Ollama `qwen3.5:9b-mlx` | 8.9 GB | 3–4 | System free memory 10–14% and swap ~10 GB; the eval run stalled. Not usable on 16 GB. |
| mlx-lm `mlx-community/Qwen3.5-9B-4bit` | 5.0 GB active, 6.6 GB peak with a 2.3k-token prompt | ~18 (14–20) | Prefill 245–295 tok/s. Routing 8/8 correct but 6/8 replies were invalid JSON (dropped closing quote): extract the enum by regex or use constrained decoding. Codegen 3/5, and the retry did not fix either failure (rambling masking code; `df[mask] & (...)` precedence bug). |

- **Thinking on, one routing call:** 4B took 162 s and 2.1k tokens, 9B-4bit took 129 s and 2.0k tokens. With thinking off, each call is 1–5 s.
- **On n=5 codegen tasks the 9B-4bit was no better than the 4B.** Build a 50–100-question eval from the user's own sheets before choosing a size. That eval set doubles as fine-tuning data.
- **Keep the policy metadata in the frontier payload away from the coding model.** Adding a `privacy: MASK_COLUMN` field to the schema led the 9B to write masking code. Strip or explain that field in the payload.

## Measured: messy two-sheet workbook, 31 pandas questions (code mode, masked profile)

| Model | Correct | Typical time per question |
|---|---|---|
| Claude Haiku / Sonnet / Opus 5.5 | 31/31 each (also 31/31 with synthetic-only payloads; strict profile: 30 / 31 / 31) | 3–7 s |
| Claude, headers + 5 rows only | Haiku 28, Sonnet 27, Opus 31. Every miss was a kept subtotal row | 3–8 s |
| Ollama `qwen3.5:4b-mlx`, greedy | 8/31 | ~28 s (p90 44 s) |
| same, guard + Qwen sampling | 8/31 (more crashes) | ~21 s |
| mlx-lm `Qwen3.5-9B-4bit`, greedy | 6/31 | ~178 s (p90 ~275 s), ~2.4k output tokens |
| same, guard + Qwen sampling | **12/31** | ~68 s, ~800 output tokens |
| Direct read, 10 trap-heavy questions | 4B 4/10, 9B 2/10 | 75–95 s |

- **Before the guard, the local failures were mostly fabricated toy data and "other".** With the guard they are trap handling (subtotals 0/4 for both models) and misread questions. Keep the local coder's role narrow until it is fine-tuned or the data is pre-cleaned: route spreadsheet analysis to the frontier model with the strict profile, and keep local models for routing, classification, drafting and simple questions on clean tables.
- **With greedy decoding, the 9B-4bit was no better than the 4B and 6× slower.** With Qwen sampling plus the guard it led 12 vs 8, at ~3× the time. Don't assume size helps without an eval, and fix sampling before comparing sizes.

## Speed levers on a 16 GB M5 (research, late 2026; re-verify)

- **Baseline to expect:** public runs of `mlx-community/Qwen3.5-9B-4bit` on a base M5 (8-core GPU) reach ~26 tok/s generation and ~680 tok/s prefill, at a ~6 GB peak. Measuring ~18 / ~270 here points to swap, so close apps and re-measure before tuning anything else.
- **Prompt-cache reuse is the biggest win for repeated payloads.**
  - `mlx_lm.server` checkpoints the cache just before the last user message.
  - Put the masked profile in the system message, serialised byte-identically, with nothing variable before it. That gave a ~98% cache hit and ~2.9× lower latency on the 9B.
  - In-process, prefill once per file and save and reload the cache for each question.
- **Speculative decoding (Qwen3.5's built-in MTP head):** only ~1.1–1.3× for a dense 9B on Apple Silicon. Draft 1 token per round; drafting 2–4 can be slower than no speculation.
  - Ollama's MLX engine uses the MTP head automatically.
  - Upstream mlx-lm has no MTP yet.
  - DFlash's 3–4× results came from a 64 GB Mac with a bf16 target, so they don't transfer to 16 GB.
- **Don't stack a grammar with speculation or a thinking budget without measuring.** Some engines silently drop MTP when a JSON schema is set, or put the JSON inside the reasoning block.
- **Quantisation:**
  - Stock mlx-community 4-bit has KL ~0.08 from bf16 and ~88% top-token agreement.
  - Mixed 4/5-bit packs reach KL ~0.025–0.03 at +5–40% size, but showed no task gains on GSM8K.
  - 6-bit and 8-bit don't fit next to everyday apps.
  - Compare quants on the user's benchmark, not on KL.
- **Thinking policy:**
  - Off for routing, classification and extraction.
  - For code: thinking off, execute, retry once with the error. Escalate to thinking with a 1–2k-token budget only on failure, then to the cloud model.
  - Most thinking tokens come after the answer is already fixed.

## mlx-lm recipe

```bash
/opt/homebrew/bin/python3.12 -m venv .venv      # need Python >=3.10; macOS /usr/bin/python3 is older
.venv/bin/pip install mlx-lm
.venv/bin/hf download mlx-community/Qwen3.5-9B-4bit
```

```python
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
model, tok = load("mlx-community/Qwen3.5-9B-4bit")
p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
for r in stream_generate(model, tok, p, max_tokens=512, sampler=make_sampler(temp=0.0)):
    text += r.text; last = r
# last.prompt_tps, last.generation_tps, last.peak_memory (GB)
```

With thinking enabled, the output contains `...</think>`. Split on that tag to separate the reasoning from the answer.

**Qwen3.5 sampling (model card).** Greedy decoding is not what the model is tuned for.
- **Non-thinking:** `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`.
- **Thinking, general:** `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5`.
- **Thinking, precise coding:** `temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0`.
- **mlx-lm:** pass `sampler=make_sampler(temp=..., top_p=..., top_k=...)` and `logits_processors=make_logits_processors(presence_penalty=...)` to `stream_generate`.
- **Ollama:** put the same keys in `options`.
- **No soft switch:** Qwen3.5 has no `/think` / `/nothink` switch. Use `enable_thinking` in the chat template or Ollama's `think`.

## Fine-tuning Qwen3.5 (research, late 2026; not yet run on the user's Mac)

- **Check which LoRA path uses the fast gated-delta backward pass before training.**
  - MLX core has the fast gated-delta backward pass from v0.32.4, but mlx-lm 0.32.x still trains Qwen3.5 through a slow per-token loop. Measured on a 9B-4bit LoRA at 1k tokens: stock mlx-lm 0.32.2 peaked at ~86 GB at ~0.11 steps/s.
  - Rapid-MLX ≥1.1.3 (`rapid-mlx finetune`) peaked at ~15 GB at ~0.45 steps/s.
  - Unsloth's MLX path (the default on Apple Silicon) also works.
  - Check whether mlx-lm has adopted the backward pass before using stock `mlx_lm lora`.
- **On a 16 GB Mac, train only the 4B.** A 4B LoRA with gradient checkpointing peaks at ~8–10.5 GB. Use:
  - stripped vision weights;
  - batch 1;
  - 1–2k max tokens;
  - a few trained layers;
  - no benchmark running at the same time.
- **mlx-lm's LoRA `scale` is alpha itself (default 20), so use lr ~1e-5.** A run with a 10× too-high effective learning rate collapsed.
- **Real 9B run: rent a GPU.**
  - Unsloth bf16 LoRA needs ~10 GB VRAM for the 4B and ~22 GB for the 9B. Unsloth advises against 4-bit QLoRA for Qwen3.5.
  - Managed fine-tuning runs ~$0.34 per 1M tokens for the 4B/9B. Rented L40S/A100 GPUs cost ~$1–2/h, so a run is cents to ~$15.
  - Export to MLX or GGUF, then re-quantise, ideally with DWQ calibrated on the user's own masked prompts.
- **Data:**
  - Public sets: SmolDataEnvs (MIT, verifiable data-analysis tasks), Jupyter Agent Dataset, hermes-function-calling-v1, xLAM-60k (execution-verified) and When2Call (when not to call a tool).
  - No public dataset covers local-vs-cloud routing.
  - **Build the core set from synthetic messy sheets generated locally** from masked profiles, with injected traps (subtotals, text numbers, monthly figures, duplicates).
  - The frontier teacher writes questions and pandas against the synthetic sheets only. Run the code locally and keep only execution-verified pairs.
  - Never put real rows in teacher prompts; tables an LLM generates from real rows leak those rows.
- **Evidence it works:**
  - A LoRA-tuned 4B matched an untuned 9B on a narrow decision task.
  - Qwen3-4B trained on ~2k verified examples rose from 64.5 to 86.2 on DAEval-Verified.
- **Routing:**
  - A fine-tuned ~150M encoder classifier beat zero-shot Qwen3.5-4B: 0.94–0.97 vs 0.92, at 33 ms on CPU vs 1.3 s.
  - Re-check accuracy after quantising any router; one fell to 0.33 at 8-bit.
- **Evaluation discipline:**
  - Write a held-out test set before generating training data.
  - Compare runs with paired tests (McNemar).
  - Re-run the eval after every adapter merge, quantisation or export.
- When a run on this hardware confirms or refutes any of the above, replace the numbers here with the measured ones.
