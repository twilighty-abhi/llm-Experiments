# Learning path: LLMs, privacy and safety

A study plan that uses this repo's own experiments as the case study. Each module pairs a concept with evidence we
already have (see [`../privacy-first-silo/HANDOFF.md`](../privacy-first-silo/HANDOFF.md) for the full numbers).
Hands-on exercises use **synthetic data only**; never open `privacy-first-silo/SENSITIVE_LOCAL_ONLY/` for learning.

File paths below (`HANDOFF.md`, `research/...`, scripts) are relative to [`../privacy-first-silo/`](../privacy-first-silo/).
Other learning material (notes, exercises, readings) goes in this `learning/` folder.

Suggested order: 1 → 8. Module 1 is the foundation for everything else.

| # | Module | Status |
|---|---|---|
| 1 | How an LLM actually works | not started |
| 2 | Running models locally | not started |
| 3 | Controlling the output | not started |
| 4 | Adapting a model | not started |
| 5 | Evaluation | not started |
| 6 | The privacy layer | not started |
| 7 | The security layer | not started |
| 8 | Model-level safety | not started |

---

## 1. How an LLM actually works

**Concepts:** tokens and tokenizers, next-token prediction, the context window, chat templates (system vs user
message), sampling (temperature, top-p, top-k, presence penalty), "thinking" modes.

**From our experiments:**
- Greedy decoding made Qwen loop; Qwen's non-thinking sampling (temp 0.7, top_p 0.8, top_k 20, presence 1.5) fixed it.
- Thinking ON made routing ~30× slower (HANDOFF §5).
- Prompt-rewrite features silently did nothing because idli puts the menu and `Request:` in the *user* message (HANDOFF §7.1, §13).

**Exercise:** run the 4B on the same prompt at temperature 0 and 0.7 and watch for loops; tokenize a few strings
(English, Hindi names, `\"`) and count tokens.

## 2. Running models locally

**Concepts:** parameters, quantization (4-bit), memory math (weights + KV cache), prompt processing vs generation
speed, mixture-of-experts (MoE), MLX vs Ollama vs llama.cpp, swap.

**From our experiments:**
- The 9B swaps on 16 GB, so the 4B beat it in idli's real pipeline (4B 21–23/28 at ~4–7 s; 9B 20–21/28 at 13–26 s).
- 9B 4-bit: ~270 tok/s prompt vs ~18 tok/s generation (public M5 numbers ~680 / ~26).
- OPF (OpenAI Privacy Filter) is a 1.5B MoE; `opf_fastmoe.py` made it ~10× faster on CPU.
- Reading: `research/A_local_inference.md`.

**Exercise:** estimate memory for 2B / 4B / 9B at 4-bit by hand, then compare with Activity Monitor while each runs.

## 3. Controlling the output

**Concepts:** structured output, JSON mode, grammar-constrained decoding (token masking), tool use / function
calling, typed actions with enums.

**From our experiments:**
- The grammar removed format errors (unterminated quotes, runaway `]}]}]}`).
- llguidance's JSON-schema `pattern` stopped constraining after an escaped `\"`; the Lark grammar is escape-safe (HANDOFF §7.4).
- The recommended product uses typed actions + per-store enums (HANDOFF §7.5).

**Exercise:** feed known-bad strings through the matcher (as `model_proxy.py --lark` was verified) and see where
the schema version lets them through.

## 4. Adapting a model

**Concepts:** prompting, few-shot, cleaning the data layer (views), fine-tuning, LoRA, distillation (teacher →
student), overfitting to the training distribution, why validation loss can mislead.

**From our experiments:**
- Few-shot examples from other worlds hurt small models (they copied foreign sheet names).
- Views (clean data written once by Claude) were the biggest measured lever: 9B 12 → 26/31 in the tools bench.
- LoRA made the 4B worse (21–23 → 14–18/28) but helped the 2B (12 → 16). Held-out teacher loss (0.17–0.22) did not predict transfer.
- Reading: `research/B_models_finetuning.md`.

**Exercise:** compare the step-100 and step-300 adapters on a handful of tasks and explain the difference.

## 5. Evaluation

**Concepts:** benchmarks with exact answers (oracles), LLM-as-judge, run-to-run variance, significance tests,
ambiguous questions, contamination (near-copies of test items in training data).

**From our experiments:**
- Claude repeats vary by ±2/28, so differences of 1–2 are noise.
- Verbs vs pandas: p ≈ 0.18 on 31 questions, not significant.
- Question E1 ("households enrolled") was read two ways; S01 and M05 are bench problems, not model problems.
- Reading: `research/ngo_sheet_bench_design.md`.

**Exercise:** rerun one arm three times and compute the spread before trusting any single score.

## 6. The privacy layer

**Concepts:** PII detection (regex, NER, OPF, GLiNER), masking vs pseudonymisation vs anonymisation, reversible
vaults, quasi-identifiers and re-identification (k-anonymity), synthetic profiles, "code, not data", what leaves
the machine, fail-open vs fail-closed, India's DPDP Act.

**From our experiments:**
- 52 of 72 households were unique on (Block, Group, Land_Acres) even after masking names.
- The strict synthetic profile lost nothing: Opus 31/31, Sonnet 31/31, Haiku 30/31.
- 0/184 leaks on the synthetic spike sheet; OPF F1 ≈ 0.27 on Hindi names.
- silo's scanner silently falls back to regex-only if unreachable (fail-open).
- Reading: `research/C_privacy.md`, HANDOFF §8.

**Exercise:** on a synthetic sheet, count how many rows are unique on different column combinations.

## 7. The security layer

**Concepts:** prompt injection (direct and indirect), data exfiltration, running model-generated code safely
(sandboxing, denylist bypasses), least privilege, previewing writes, filtering the return channel.

**From our experiments:**
- Injection planted in a Field_Notes cell (`inject_test.py`): 0 runs followed it; Claude flagged it only under the hardened prompt. Structural fix: free text never leaves the machine.
- CVEs in this class (Vanna.AI, PandasAI, Flowise) and the `import pandas as np, os as pandas` bypass.
- Restricted verbs are a security control as well as an accuracy one; M10 ("send now") must be refused or previewed.
- Reading: `research/D_code_execution_security.md`.

**Exercise:** write three injection variants into a synthetic sheet and see which pipeline stages stop them.

## 8. Model-level safety (not covered by our experiments)

**Concepts:** how labs train safety in (RLHF, constitutional methods), refusals and over-refusal, jailbreaks,
system prompts and their limits, alignment, interpretability, provider data-use and retention policies.

**Approach:** outside reading plus small probes against local vs frontier models on harmless test prompts.

---

## Notes

_Add questions, insights and links here as we go._
