# Lane A: Making the local model faster and more reliable on a 16 GB base-M5 Mac

*Research date: 9 December 2026. Web research only: nothing was downloaded, run or benchmarked on this Mac. Version numbers and dates come from the cited pages. Claims marked [unverified] have no source I could find. "My arithmetic" means I calculated it from your measurements, not from a source.*

Setup being assessed: base M5 with 16 GB and heavy swap, macOS 27, Ollama 0.40.18, mlx 0.32.5, mlx-lm 0.32.2, and Qwen3.5-9B-4bit or 4B as the local model.

---

## TL;DR: the 8 most useful findings

1. **Your 9B speeds are 2–3× below what other 16 GB base-M5 machines get, so fix that first.**
   - Public oMLX runs of `mlx-community/Qwen3.5-9B-4bit` on an 8-core-GPU M5 with 16 GB show about 670–693 prompt tok/s and 26–27 generation tok/s, with a 5.8–6.2 GB peak.[71]
   - A 10-core M5 with 16 GB on macOS 27.2 shows 909–1,028 prompt tok/s and about 25.6 generation tok/s. That run had oMLX's INT8 activation-prefill acceleration turned on.[72]
   - You measured about 250–295 prompt tok/s and about 18 generation tok/s. Likely causes are memory pressure and swap, or an MLX build without the Neural Accelerator kernels (finding 2). Both are cheaper to fix than anything below.

2. **The M5 Neural Accelerators ("NAX") are used automatically, but only by the right MLX build.**
   - MLX picks the NAX kernels by itself on macOS 26.2 or later. They mainly speed up prompt processing, which is about 4× faster than M4. Generation gains only about 1.2×, because it is limited by memory bandwidth.[17][70]
   - The NAX kernels are compiled only when the build targets macOS 26.2 or later.[64][65] A `macosx_15_0` wheel of mlx 0.32.4 on macOS 27.2.1 could not use them.[62]
   - mlx 0.32.5, which you have, adds `mx.metal.is_nax_available()` so you can check this in one line.[67][68]

3. **Speculative decoding via MTP is real but modest for a dense 9B on Apple Silicon: plan for about 1.1–1.3×, not 2–4×.**
   - Ollama's MLX engine has used Qwen3.5's built-in MTP head automatically since v0.32.6.[19]
   - Upstream mlx-lm still has no merged MTP. PR #990 is open.[4]
   - Measured 9B results: +11% on an M5 Max,[4] 1.20× on an M5 Pro,[7] and 1.32× greedy or 1.17× with Qwen's recommended sampler on an M4 Pro.[6]
   - DFlash's 3–4× figures used a bf16 target on a 64 GB M5 Max, so they don't apply to your setup.[8]

4. **Constrained JSON decoding is the fix for the router's invalid JSON, and Ollama 0.40.x has it on MLX.** Two traps can silently turn it off:
   - Homebrew builds of Ollama lack the XGrammar library. They return HTTP 501 "structured output is unavailable" for MLX models, still reported on 0.40.17.[47]
   - Earlier builds ignored `format` on MLX without any error.[16]
   - mlx-lm's own server has no `response_format`.[42] In-process, you pass an Outlines, llguidance or XGrammar logits processor instead.[44][86]

5. **Don't combine thinking with a grammar unless the engine handles the hand-off.**
   - Applying the JSON grammar from the first token puts the JSON inside the reasoning block.[50]
   - Forcing `</think>` through a thinking budget can break the grammar. mlx-vlm 0.6.0/0.6.1 returned HTTP 500 or ran away to the token limit; PR #1299 fixed it.[60][61]
   - Ollama says it applies structured output on thinking models "in a single pass" since v0.34.4.[21]

6. **Thinking pays off for code, not for routing, and its cost is mostly wasted tokens.**
   - On Qwen3.5-4B HumanEval, a 4,096-token thinking budget passed 150/164 versus 139/164 with thinking off, at 3.2× the tokens per solved problem.[88]
   - In the same study, thinking off matched or beat thinking on MATH-500.[88]
   - For Qwen3.5-9B, 54–64% of thinking tokens come after the answer is already fixed. Naive early stopping loses 1.5–9.2 points.[57]
   - Ollama has no numeric thinking budget yet: `think` takes booleans or named levels, and the PR to add one is still open.[55][56] mlx-vlm has `--thinking-budget`.[54]

7. **Prompt-cache reuse works for hybrid Qwen3.5 in `mlx_lm.server`, but only if the schema comes before the last user message.**
   - Qwen3.5's recurrent-layer cache can't be trimmed. mlx-lm therefore saves a checkpoint at the boundary before the last user message.[76]
   - On Qwen3.5-9B with a 2.7K-token system prompt, that gave a 98% cache hit and a 2.86× speedup.[76]
   - Anything that changes before the shared part, such as a date or ID, breaks reuse.[84]

8. **Better 4-bit quants exist at nearly the same size, but evidence that they improve tasks is weak.**
   - The stock `mlx-community` 4-bit 9B has a KL divergence from bf16 of about 0.08, and picks the same top token only about 88% of the time.[35][34]
   - Mixed-precision packs cut that KL to 0.024–0.030. Sizes range from +5% (nace-ai Q4) to +41% (OptiQ) in language-model bytes.[33][34][35]
   - GSM8K-100 scores were 95–96 for every pack.[35]
   - 6-bit (KL 0.008) costs about 7.3–8.2 GB,[34] which is risky on your machine.

---

## 0. Check the basics before adding tricks

Published numbers for a 16 GB base M5 are well above yours:

| Setup (public) | Prompt tok/s | Gen tok/s | Peak mem |
|---|---|---|---|
| mlx-community/Qwen3.5-9B-4bit, M5 8-core GPU, 16 GB, oMLX 0.8.2, 1k–4k context | 669.7–692.7 | 26.2–26.8 | 5.8–6.2 GB |
| Qwen3.5-9B-MLX-4bit, M5 10-core GPU, 16 GB, macOS 27.2, INT8 activation prefill on | 909.4–1,028 | 25.6–25.9 | 6.0–6.6 GB |
| Qwen3.5-4B-MLX-4bit, M5 8-core GPU, 16 GB, 4k–8k context | 441–566 | 43.0–44.9 | 3.7–3.8 GB |

Sources: 9B 8-core,[71] 9B 10-core,[72] 4B 8-core.[73]

Your measurements, for comparison:
- mlx-lm 9B-4bit: about 250–295 prompt tok/s and about 18 generation tok/s.
- Ollama `qwen3.5:4b-mlx`: about 30 tok/s generation.

The gap is too large to be noise. Generation on a base M5 is limited by its 153 GB/s memory bandwidth,[17] so the 30% generation shortfall points to memory contention. With 5–10 GB of swap in use, some of the model or KV cache may be paged out. The 2–3× prompt shortfall points to either contention or missing NAX kernels (§2). [unverified: the cause on your machine has not been measured]

Suggested check, after the current benchmark finishes:
- Run `python -c "import mlx.core as mx; print(mx.metal.is_nax_available())"`.[67]
- Run `mlx_lm.benchmark --model mlx-community/Qwen3.5-9B-4bit -p 512 -g 128 -n 5`, which uses no draft model.[12]
- Repeat both with most apps closed.

---

## 1. Speculative decoding: MTP, DFlash and draft models

### 1.1 What is available, December 2026

**Ollama, MLX engine**
- Qwen3.5 uses its own MTP head for speculative decoding automatically since v0.32.6 (4 Aug 2026).[19]
- PR #17454 loads the head as the draft and needs no configuration. On an M5 Max, the dense 27B went from 31 to 53 tok/s on code, and the 35B MoE gained about 24%.[2]
- The same PR fused the Gated DeltaNet step into Metal kernels, which also made plain decoding about 11% faster.[2]
- Later releases improved speculative-decoding reliability, including recurrent state after rollback (v0.40.4),[22] and added DFlash2 drafts on MLX (v0.40.12).[23]

**Ollama tags and sizes**
- MTP tags are separate tags.[11]
- `qwen3.5:9b-mtp-nvfp4` is 7.6 GB (MLX) versus 7.2 GB for `qwen3.5:9b-nvfp4`.[11] Its parameters set `draft_num_predict: 3`.[31]
- `qwen3.5:9b-mtp-q4_K_M` is 9.0 GB. It runs on llama.cpp, not MLX, and bundles a 2.28B-parameter Q8_0 draft component.[1][12]
- Tags ending in `-q4_K_M` or `-q8_0` run on llama.cpp. `-nvfp4`, `-mxfp8` and `-mlx` run on MLX.[12]
- Whether your `qwen3.5:4b-mlx` tag includes an MTP head is [unverified]. Checking `ollama show --verbose` for `mtp.*` tensors is one way to find out. [unverified]

**mlx-lm (upstream)**
- Native MTP is not merged in 0.32.2. The reference PR #990 is still open: created March 2026, last updated October 2026.[4] The 0.32.0 changelog (15 Oct 2026) lists Qwen3.5 items such as a "parallel head" and a Hadamard-rotated 2-bit variant, but no MTP entry.[30]
- A follow-up PR #1740, which added MTP with transactional prompt-cache reuse, was closed without merging.[5]
- The stock `--draft-model` path still has an open bug where Qwen3 speculative decoding skips tokens.[82]
- The experimental `mlx_lm.server_v2` does not support speculative decoding.[43]
- Third-party options exist: AirRunner's fork, OptiQ's `optiq serve --mtp` (the OptiQ 9B quant bundles a `mtp.safetensors` head),[32] and a runtime patch for mlx-lm 0.32.2 that keeps the prefix cache working.[81] The last one has 0 stars and was created in November 2026, so treat it as experimental.

**mlx-vlm**
- Supports DFlash, EAGLE-3 and MTP drafters (`--draft-model`, `--draft-kind`).[54]

### 1.2 Realistic speedups for your class of model

| Source | Hardware | Model | Speedup |
|---|---|---|---|
| mlx-lm PR #990 (sammcj) | M5 Max | Qwen3.5-9B 4-bit, greedy | +11.3% |
| Anionex reproduction | M5 Pro | Qwen3.5-9B 4-bit, greedy | 1.20× (54.9 → 65.9 tok/s), 45.5% acceptance |
| OptiQ 0.1.0 | M4 Pro 24 GB | Qwen3.5-9B, greedy / Qwen sampler | 1.32× / 1.17× |
| OptiQ 0.1.0 | M4 Pro 24 GB | Qwen3.5-4B, greedy / Qwen sampler | 1.20× / 1.09× |
| llamaperf user report (custom engine) | MacBook Air M5 16 GB | Qwen3.5-9B | about 25 → 33–37 tok/s |

Sources for the rows above:
- PR #990.[4]
- Anionex.[7]
- OptiQ, both rows.[6]
- llamaperf.[74]

Why speedups are small here:
- On Apple Silicon, drafting 1 token per round (K=1) beat K=2–4 for the 9B. K=3–4 was *slower* than no speculation (0.89× and 0.74×).[6]
- The reason is that verifying K tokens on Metal costs about K× a single-token verify, unlike CUDA.[6]
- Speedups at temperature > 0 collapse unless verification uses proper rejection sampling with the same top-k/top-p truncation on both sides. OptiQ's first version gave 0.87×, a regression.[6]
- Gains are larger for slow, bandwidth-bound dense models and smaller for fast ones.[4][2]
- Ollama tunes the draft length at runtime and falls back to plain decoding when proposals stop being accepted. That is described for Gemma 4; whether the same tuner covers Qwen3.5 is [unverified].[15]

Memory cost:
- The Qwen3.5-9B MTP head is only about 185 MB.[6]
- A naive integration loaded a second copy of the weights. Peak went from 6.5 GB to 16.7 GB until fixed, after which MTP peak was 6.7 GB.[6] On a 16 GB machine, check peak memory for any MTP setup.

A failure mode to watch: speculative decoding can quietly make things slower. In one Ollama release, MTP acceptance collapsed and throughput fell from about 75 tok/s (MTP off) to about 17 tok/s (MTP on). That report is on NVIDIA with llama.cpp.[3]

### 1.3 DFlash and other block drafters

- Headline DFlash numbers for Qwen3.5-9B are 3.06–4.37× on an M5 Max 64 GB.[8] They used the bf16 target (`Qwen/Qwen3.5-9B`, about 30 tok/s baseline), a roughly 1B-parameter draft, and a math prompt.[8]
- That setup doesn't fit 16 GB. The speedup also shrinks with length, from 4.37× at 1k tokens to 2.22× at 8k.[8]
- Another DFlash MLX port says its Qwen3.5 support is "functional but incomplete", with weaker long-generation acceptance.[9]
- On a base M4 with 32 GB, oMLX's native DFlash2 gave only +1.7% decode on a MoE. A different engine got about +49% with the same draft.[10]
- **Verdict:** don't pursue DFlash on this machine now.

### 1.4 Speculation and structured output conflict in several engines

- oMLX silently skips MTP when a request includes `response_format: json_schema`.[49]
- mlx-vlm rejects structured response formats on the speculative path.[52]
- Whether Ollama keeps MTP on when `format` is set is [unverified]. Measure tok/s with and without `format`.

---

## 2. M5 GPU Neural Accelerators (NAX)

**Basics**
- MLX added Neural Accelerator support in PR #2772, merged 19 Nov 2025 and released with mlx 0.30.0.[66]
- Apple says MLX needs macOS 26.2 or later to use it.[17]
- Prompt processing (time to first token) is compute-bound and gets up to about 4× over M4. Generation is bandwidth-bound and gets about 1.2×, from 120 to 153 GB/s.[17]
- Apple's WWDC26 session says no special arguments are needed: "MLX selects the best kernel for the available hardware".[70]
- On an M5 Max, about 98% of prefill matmul and attention time already runs on NAX kernels, and 4-bit matmuls run within 3–15% of fp16 speed.[18]
- The remaining headroom is in serving: prefix-cache restore, batching and speculative decoding.[18]

**Build requirements: the part that can quietly go wrong**
- Since mlx PR #3622 (June 2026), NAX kernels are compiled only when the deployment target is macOS 26.2 or later.[65]
- A plain `pip install .` source build may target macOS 11.0 and silently drop every NAX kernel. Prefill slows down, but generation smoke tests look fine.[64]
- mlx-metal 0.32.5 ships wheels tagged `macosx_14_0`, `macosx_15_0`, `macosx_26_0` and `macosx_27_0`.[69] The macOS 26 wheel is built for a 26.2 target; its NAX check only switches on for M5-class GPUs.[63]
- On a macOS 27.2.1 M5 Max, the `macosx_26_0` wheel of mlx 0.32.4 ran a NAX-only kernel. The `macosx_15_0` wheel raised an error.[62]
- mlx 0.32.5 adds `mx.metal.is_nax_available()` to check this from Python.[67][68]
- mlx 0.32.5 also adds NAX and small-row kernels relevant to speculative verification: `qmv_nax` for 6–16 rows, and SDPA split kernels for speculative decoding.[68]

**Ollama**
- "mlx: Improve M5 performance with NAX" shipped in v0.20.4 (April 2026).[25]
- Ollama says its MLX engine uses the M5 Neural Accelerators for both time to first token and generation.[14]
- The macOS app loads its Metal 4 MLX build only on macOS 26 or newer. On macOS 27 you should get it.[12]

**What to do**
- No flags are needed. Verify the wheel tag and `mx.metal.is_nax_available()`, and avoid source builds without `MACOSX_DEPLOYMENT_TARGET=26.2` or higher.
- Expect NAX to help prompt processing (schema and profile ingestion), not generation.[17]

---

## 3. Quantization quality for Qwen3.5-9B on MLX

All rows compare against bf16 Qwen3.5-9B. KL is in nats per token; "same-top" means the quant picks the same top token as bf16.

| Pack | Size | Mean KL vs bf16 | Same-top / top-1 | Notes |
|---|---|---|---|---|
| mlx-community 4-bit (your model) | 5.04 GB language model / 5.95 GB total | 0.081 | 88.4% | GSM8K-100: 95 |
| lmstudio-community 4-bit | 5.04 / 5.95 GB | 0.081 | 88.5% | GSM8K-100: 96 |
| nace-ai Q4 (4-bit + 5-bit down_proj/in_proj_z) | 5.29 GB language model, 6.2 GB download | 0.030 | — | Q5 variant: KL 0.010 at 7.1 GB |
| Xylolabs 4-bit | 5.70 GB | 0.024 (WikiText) | 92.2% | — |
| OptiQ 4-bit (mixed 4/8-bit) | 7.10 GB language model per kapitsa; 6.6 GB on disk per card | 0.029 | 93.4% | HumanEval 81.1 vs 78.7 uniform; BFCL −1.0 |
| UD-Q4_K_XL (MLX conversion) | 7.17 GB language model | 0.026 | 93.6% | — |
| mlx-community 6-bit | 8.19 GB (7.28 GB plain round-to-nearest) | 0.008 | 96.3% | — |
| mlx-community 8-bit | 9.51 GB | 0.002 | 97.6% | — |

Sources for the rows above:
- mlx-community and lmstudio-community 4-bit.[35]
- nace-ai.[33]
- Xylolabs and the 6/8-bit rows.[34]
- OptiQ.[32][35]
- UD-Q4_K_XL.[35]

Your current repo, `mlx-community/Qwen3.5-9B-4bit`, was converted with mlx-vlm 0.3.12.[39]

How to read this:
- **Stock MLX 4-bit is noticeably lossy for this model.** About 1 in 8 greedy tokens differs from bf16.[35][34] Nothing directly links that to the dropped closing quote in your router replies, but quantization noise plausibly adds to such errors. [unverified]
- **KL gains have not shown up as task gains so far.** All MLX packs scored 95–96 on GSM8K-100.[35] Unsloth warns that perplexity and KLD "can be very misleading" against real-world evals.[41] OptiQ's six-benchmark average beats uniform 4-bit by only 0.19 points.[32]
- **DWQ:** mlx-lm's DWQ tunes quantization scales and biases using the bf16 model as a teacher. It works best at 2–4 bits; distilling to 6 or 8 bits "often doesn't work well".[36] On Qwen3-4B, 4-bit DWQ raised MMLU-Pro from 60.43 to 63.23.[37] I found no published DWQ evaluation for Qwen3.5-9B. [unverified]
- **GGUF comparison:** unsloth Q4_K_M reaches KL 0.020 at 5.68 GB.[35] Qwen3.5-9B quantizes better than its larger siblings.[40] Attention tensors in hybrid models are especially sensitive to quantization.[41]
- **Ollama's NVFP4 tags:** Ollama reports that NVFP4 roughly halves 4-bit quality loss versus q4_K_M and generates about 20% faster. That was measured on Gemma 4 12B, not Qwen3.5.[13] The 9B NVFP4 tags are 7.2–7.6 GB, larger than the 5.95 GB mlx-community 4-bit pack.[11][35]
- **Memory:** your 9B-4bit uses 5.0 GB active and 6.6 GB peak. The realistic upgrades are packs at about 5.3–5.7 GB of language-model weights (nace-ai Q4, Xylolabs 4-bit). 6-bit, 8-bit and OptiQ add 1.5–4 GB, which is likely to bring back the swap thrash you saw with the 8.9 GB Ollama tag. [unverified]
- **Fine-tuning:** OptiQ's LoRA recipe for 9B peaks at 25.4 GB, so plan any 9B fine-tune elsewhere and quantize afterwards.[38]

---

## 4. Structured output so the router never emits invalid JSON

### 4.1 Options by runtime (December 2026)

**mlx-lm (in-process Python)** — recommended for a 9B on 16 GB
- `generate` and `stream_generate` accept `logits_processors`. Outlines wraps exactly this hook.[44]
- Outlines' MLXLM model supports JSON Schema, regex and context-free grammars with the outlines_core, llguidance or xgrammar backends.[86][85]
- llguidance ships a `llguidance.mlx` module with a Metal bitmask kernel.[87]
- Outlines' constrained generation is not supported in batch mode.[85]

**`mlx_lm.server`**
- Has no `response_format`. The documented request fields include `logit_bias` but no schema option.[42]
- An Ollama issue notes the installed mlx-lm server has no `response_format`, `json_schema` or `grammar` code at all.[16]

**mlx-vlm server**
- Supports `response_format: json_schema` through llguidance (PR #1047) and `json_object` (PR #1172).[51][52]
- Structured formats are rejected on the speculative-decoding path.[52]

**LM Studio**
- `/v1/chat/completions` accepts `response_format` with a JSON schema. MLX models use Outlines; GGUF models use llama.cpp grammars.[45][46]

**Ollama 0.40.x** — good default for the 4B
- The MLX runner gained structured output in v0.33.1.[20]
- v0.34.0 improved structured-output performance on Apple Silicon.[28]
- v0.34.4 applies structured output on thinking models in a single pass and updated XGrammar.[21]
- Two caveats:
  - On 0.32.15, `format` and `response_format` were silently ignored on MLX models, and invalid types returned HTTP 200.[16]
  - Homebrew-built Ollama lacks `libollama_xgrammar.dylib`, so MLX models return HTTP 501 "structured output is unavailable". This was reported up to 0.40.17. Workarounds are the official app or tarball, or copying the dylib from the matching release. In one report, exact JSON shape went from 4/16 to 15/16 with the grammar on.[47]

### 4.2 Pitfalls that still produce bad JSON

- **Grammar plus thinking.** If the grammar applies from the first generated token, the model cannot emit `</think>`. The JSON then ends up in `reasoning_content` and `content` is empty.[50]
- **Thinking budget plus grammar.** Forcing `</think>` can violate the grammar. mlx-vlm 0.6.0/0.6.1 returned HTTP 500 `ParserTooComplex` or ran away to `max_tokens` with invalid JSON; PR #1299 fixed it.[60][61]
- **Token limits.** A grammar guarantees valid prefixes, not completion. Under tight token limits only 3/90 outputs were valid without a completion-aware rule.[48]
- **Cost is small.** On an M2 Pro with Qwen3.5-2B, a decode step with an llguidance mask cost about 9.7 ms versus 8.3 ms in an engine that computes the mask on the GPU.[48]

### 4.3 Router design that makes invalid JSON impossible

These are engineering recommendations.
- Run the router with thinking off and temperature 0. Use a tiny schema whose route field is an `enum`, and a `max_tokens` well above the longest valid output.
- Validate the parsed object on your side anyway.
- For a pure label choice, you can skip JSON entirely: score each allowed label's first token with one forward pass and take the argmax. You can also restrict sampling to label tokens with `logit_bias`, which `mlx_lm.server` supports.[42]

---

## 5. Thinking controls for Qwen3.5

**Defaults and sampling**
- Qwen3.5 thinks by default. You turn it off with `chat_template_kwargs: {"enable_thinking": false}`.[53]
- Qwen's recommended sampling:[53]

| Mode | temperature | top_p | top_k | presence_penalty |
|---|---|---|---|---|
| Thinking, general | 1.0 | 0.95 | 20 | 1.5 |
| Thinking, precise coding | 0.6 | 0.95 | 20 | 0.0 |
| Non-thinking, general | 0.7 | 0.8 | 20 | 1.5 |

**Budget controls by runtime**
- **Ollama:** `think` takes `true`, `false`, `null` or a named level; numeric budgets are not supported.[55]
  - A PR to bound thinking with a token budget, per request or per model, is still open (updated 4 Dec 2026).[56]
  - Since v0.40.17, disabling thinking maps to the model's lowest supported level.[24]
  - v0.34.3 added a field to `/api/show` that lists the thinking levels a model supports.[26]
- **mlx-vlm:** `--thinking-budget N` on `generate` and `server`, overridable per request. When the budget runs out it forces `</think>` and moves to the answer.[54]
- **mlx-lm 0.32.2:** I found no built-in thinking budget. [unverified] You can implement one as a logits processor that forces the `</think>` token after N thinking tokens. This is the same mechanism mlx-vlm uses.[54]

**When thinking is worth it (evidence)**
- *Code:* Qwen3.5-4B on HumanEval, greedy, Q4_K_M:[88]
  - Thinking with a 4,096-token budget: 150/164.
  - Thinking off: 139/164 (p = 0.035).
  - The thinking run used 3.2× the tokens per solved problem.
  - Sampling 4 thinking-off answers and keeping the first that passed the docstring's own examples scored 145/164. That is not significantly different from either mode.
- *Math:* in the same study, thinking off matched or beat thinking on MATH-500.[88] A small Ollama test also found thinking fixed a missed bug but turned a correct math answer wrong. With a 2,048-token cap, thinking sometimes left the answer empty.[59]
- *Waste:* for Qwen3.5-9B, 54–64% of thinking tokens come after the answer is fixed. Stopping when three consecutive readouts agree loses 1.5–9.2 points.[57]
- *Hard caps hurt:* on competition math, capping s1-32B's thinking at 2,000 tokens cost 10.8 points. Forced "Wait" extensions added only about 0.7 points.[58]
- *Your cost:* at about 18 tok/s, 1,000 thinking tokens take about 55 s (my arithmetic). Your routing measurement (130–160 s, about 2k tokens) is consistent with that.

**Practical policy (recommendation)**

| Task | Thinking setting |
|---|---|
| Router, classification, masking decisions | Off. |
| pandas code generation, first try | Off. Run the code locally and retry with the traceback. Generate-and-test recovered much of the gap on HumanEval.[88] |
| Escalation, before sending to the frontier model | On, with a 1–2k token budget. Requires an engine that enforces budgets (mlx-vlm, a custom mlx-lm processor or oMLX). |

---

## 6. Prompt and KV cache reuse for the repeated masked schema

**Why hybrid models need special handling**
- Qwen3.5's Gated DeltaNet layers keep their state in an `ArraysCache`. That state can't be trimmed back to a shorter prefix.[76]
- Engines that rely on trimming therefore never reuse the prefix. LocalAI's MLX backend re-processed the whole prompt on every request.[75]
- mlx-lm fixed this for its server in PR #1006. It saves a checkpoint at the boundary before the last user message.[76]
- On Qwen3.5-9B with a 2.7K-token system prompt and 5 different user messages, PR #1006 gave a 98% cache hit and cut latency from 10.3 s to about 3–4 s (2.86×).[76] This closed issue #980.[83]
- The server's `LRUPromptCache` is multi-tier, so system-prompt entries can outlive per-turn entries.[77] mlx-lm v0.31.2 lists "Caching system prompt and user messages for non-trimmable caches".[29]
- In LocalAI's test, upstream `mlx_lm.server` served hybrid-model routing at about 160 ms TTFT when warm.[75]

**Python API**
- `make_prompt_cache`, `save_prompt_cache` and `load_prompt_cache` let you prefill once and reuse the cache across turns or processes.[79]
- `mlx_lm.cache_prompt --prompt-cache-file` does the same from the CLI.[78] In one example, 1,257 prefilled tokens dropped to 15 with a cached 40 MB file.[80]
- For many questions over the same prefix, you need a pristine copy of the prefix cache for each question, because generation mutates it. Deep-copying the cache list or reloading from disk should work. [unverified: not tested on Qwen3.5 hybrid caches in 0.32.2]

**Ollama**
- Ollama's MLX cache stores snapshots at "intelligent locations in the prompt" and reuses them across conversations.[14]
- v0.40.22-rc1 persists inactive conversation caches.[27]

**Rules for the schema prompt** (engine-independent)
- Keep the shared prefix byte-identical: same model, same template, same token prefix.[84]
- Put nothing variable (dates, request IDs, user names) before the schema.[84]
- Put the masked schema or profile in the system message, or in earlier turns, and the question last. mlx-lm's hybrid checkpoint sits at the last-user-message boundary, so a schema inside the same user message as the question will not be reused.[76]
- Serialize the profile deterministically: sorted keys and fixed number formatting.
- KV quantization (`--kv-bits`) saves memory on long contexts. It turns off batching and needs a smaller `--prefill-step-size`.[42] Only every fourth Qwen3.5 layer is full attention with a real KV cache.[38]

**What this saves (my arithmetic):** a 3,000-token schema at your measured 250–295 prompt tok/s costs about 10–12 s per question. With a warm cache you pay only for the question, about 100–300 tokens, or under 1–2 s.

---

## Recommendations for this setup

1. **Fix the baseline first** (after the benchmark ends):
   - Check `mx.metal.is_nax_available()` and the installed `mlx-metal` wheel tag (`pip show -f mlx-metal` or `pip debug --verbose`).
   - Rerun `mlx_lm.benchmark` with most apps closed.
   - Target about 650+ prompt tok/s and about 25 generation tok/s for the 9B-4bit.[71][72]
2. **Router on the 4B in Ollama, with grammar on:**
   - Use `format`/`response_format` with an enum schema, thinking off and temperature 0.
   - Confirm your Ollama is the official build: its log should show `Structured output initialized ... xgrammar`, not HTTP 501.[47]
   - Add a startup self-test that sends an invalid `response_format.type` and a schema request, and fails closed if the reply is not schema-valid.[16]
3. **9B code generation in-process with mlx-lm:**
   - Prefill the system message holding the masked schema once per file and reuse the cache for each question (§6).
   - Keep thinking off for the first attempt. Execute the code locally and retry once with the traceback.
   - Escalate to thinking with a 1–2k budget only on failure, then to the cloud.
4. **Speculative decoding:**
   - Take the free MTP gain in Ollama where you already use the MLX engine.[19]
   - For mlx-lm, wait for PR #990 to merge, or try OptiQ's `--mtp` with K=1 and measured peak memory.[4][6]
   - Expect about 1.1–1.3× on the 9B. Don't spend effort on DFlash at 16 GB.[8][10]
5. **Quantization:**
   - Stay with 4-bit-class packs. If the local 31-question benchmark shows the 9B is close but brittle, A/B a mixed 4/5-bit pack (nace-ai Q4 at about 6.2 GB, or Xylolabs 4-bit) against stock mlx-community 4-bit on that benchmark, not on KL.[33][34][35]
   - Avoid 6-bit, 8-bit and OptiQ-sized packs on this machine unless swap is under control.
6. **Fine-tuning plan:** fine-tune elsewhere (OptiQ's 9B LoRA recipe peaks at 25.4 GB),[38] then quantize with DWQ to 4-bit using your own calibration prompts.[36]

## Open questions

- Is your low prompt speed caused by swap, by a NAX-less wheel, or by short-prompt overhead? This needs one controlled run.
- Does Ollama 0.40.18 keep MTP on when `format` is set on a Qwen3.5 MLX model? Does `qwen3.5:4b-mlx` ship an MTP head?
- Does Ollama's cache-checkpoint placement give hits when the schema is in the system message and questions vary? Check `cached_tokens` or the prompt-eval counts.
- Does deep-copying a Qwen3.5 `ArraysCache` + `KVCache` list work reliably in mlx-lm 0.32.2, or is save/load safer?
- Do mixed-precision 4/5-bit packs improve the 31-question pandas benchmark, or only KL?
- Will mlx-lm merge native MTP (PR #990) and a `response_format`/thinking-budget path, or should the harness standardize on mlx-vlm's server, which has both?

## Sources

[1] https://ollama.com/library/qwen3.5:9b-mtp-q4_K_M — Ollama library: qwen3.5:9b-mtp-q4_K_M
[2] https://github.com/ollama/ollama/pull/17454 — ollama PR #17454: mlx: qwen3.5 MTP speculative decoding
[3] https://github.com/ollama/ollama/issues/18541 — ollama issue #18541: MTP regression with Qwen3.8 27B
[4] https://github.com/ml-explore/mlx-lm/pull/990 — mlx-lm PR #990: Native MTP speculative decoding (Qwen3.5/3.6)
[5] https://github.com/ml-explore/mlx-lm/pull/1740 — mlx-lm PR #1740: Native Qwen MTP with transactional prompt-cache reuse
[6] https://mlx-optiq.com/blog/mtp-on-apple-silicon — mlx-optiq: Getting MTP to actually work on Apple Silicon
[7] https://github.com/Anionex/qwen35-mtp-mlx — Anionex/qwen35-mtp-mlx
[8] https://github.com/hanxiao/dflash-mlx — hanxiao/dflash-mlx
[9] https://github.com/Aryagm/dflash-mlx — Aryagm/dflash-mlx
[10] https://github.com/jundot/omlx/issues/6215 — omlx issue #6215: DFlash2 almost no speedup on base M4
[11] https://ollama.com/library/qwen3.5/tags — Ollama library: qwen3.5 tags
[12] https://llmcheck.net/guides/ollama-mlx-mac — LLMCheck: Ollama on MLX (0.40+) guide
[13] https://ollama.com/blog/mlx-performance — Ollama blog: highest performance on Apple Silicon with MLX (NVFP4)
[14] https://ollama.com/blog/mlx — Ollama blog: Ollama is now powered by MLX (preview)
[15] https://ollama.com/blog/faster-gemma-4-mlx-mtp — Ollama blog: Faster Gemma 4 on MLX with MTP
[16] https://github.com/ollama/ollama/issues/17933 — ollama issue #17933: structured outputs silently ignored on MLX backend
[17] https://machinelearning.apple.com/research/exploring-llms-mlx-m5 — Apple ML Research: Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU
[18] https://al-engr.com/m5-nax-coverage-map.html — al-engr: M5 NAX coverage map
[19] https://github.com/ollama/ollama/releases/tag/v0.32.6 — Ollama v0.32.6 release notes
[20] https://github.com/ollama/ollama/releases/tag/v0.33.1 — Ollama v0.33.1 release notes
[21] https://github.com/ollama/ollama/releases/tag/v0.34.4 — Ollama v0.34.4 release notes
[22] https://github.com/ollama/ollama/releases/tag/v0.40.4 — Ollama v0.40.4 release notes
[23] https://github.com/ollama/ollama/releases/tag/v0.40.12 — Ollama v0.40.12 release notes
[24] https://github.com/ollama/ollama/releases/tag/v0.40.17 — Ollama v0.40.17 release notes
[25] https://github.com/ollama/ollama/releases/tag/v0.20.4 — Ollama v0.20.4 release notes
[26] https://github.com/ollama/ollama/releases/tag/v0.34.3 — Ollama v0.34.3 release notes
[27] https://github.com/ollama/ollama/releases/tag/v0.40.22-rc1 — Ollama v0.40.22-rc1 release notes
[28] https://github.com/ollama/ollama/releases/tag/v0.34.0 — Ollama v0.34.0 release notes
[29] https://github.com/ml-explore/mlx-lm/releases/tag/v0.31.2 — mlx-lm v0.31.2 release notes
[30] https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.0 — mlx-lm v0.32.0 release notes
[31] https://ollama.com/library/qwen3.5:9b-mtp-nvfp4 — Ollama library: qwen3.5:9b-mtp-nvfp4
[32] https://huggingface.co/mlx-community/Qwen3.5-9B-OptiQ-4bit — HF: mlx-community/Qwen3.5-9B-OptiQ-4bit model card
[33] https://huggingface.co/nace-ai/Qwen3.5-9B-MLX — HF: nace-ai/Qwen3.5-9B-MLX model card
[34] https://huggingface.co/api/resolve-cache/models/Xylolabs/Qwen3.5-9B-MLX-3bit/00c5ac012bf1d514ada3fc350e2a20b60cabb6d0/BENCHMARKS.md?download=true&etag=%22fbb8538c68386cfe57092622e9593f547763ae9f%22 — Xylolabs Qwen3.5-9B MLX BENCHMARKS.md (KL vs BF16)
[35] https://github.com/nace-ai/kapitsa/blob/main/bench/results/kquant-public-h2h-20261111.md — nace-ai/kapitsa: KQuant vs public Q4-class packs (11 Nov 2026)
[36] https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LEARNED_QUANTS.md — mlx-lm LEARNED_QUANTS.md (DWQ/AWQ/dynamic/GPTQ)
[37] https://krakowiak.eu/quantization/mlx-dwq — krakowiak.eu: MLX DWQ summary
[38] https://mlx-optiq.com/docs/qwen — mlx-optiq docs: Qwen on Apple Silicon
[39] https://huggingface.co/mlx-community/Qwen3.5-9B-4bit — HF: mlx-community/Qwen3.5-9B-4bit
[40] https://localbench.substack.com/p/qwen-3-5-9b-gguf-quality-benchmark — localbench: Qwen 3.5 9B GGUF quality benchmark
[41] https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks — Unsloth: Qwen3.5 GGUF benchmarks
[42] https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md — mlx-lm SERVER.md
[43] https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER_V2.md — mlx-lm SERVER_V2.md (experimental server)
[44] https://dottxt-ai.github.io/outlines/latest/api_reference/models/mlxlm — Outlines API reference: mlxlm model
[45] https://lmstudio.ai/docs/developer/openai-compat/structured-output?full=1 — LM Studio docs: Structured Output
[46] https://github.com/lmstudio-ai/mlx-engine — lmstudio-ai/mlx-engine README
[47] https://github.com/Homebrew/homebrew-core/issues/302645 — Homebrew issue #302645: ollama MLX structured output broken (xgrammar dylib missing)
[48] https://arxiv.org/html/2610.09139 — arXiv 2610.09139: Breaking the Space Barrier (constrained decoding on MLX)
[49] https://github.com/jundot/omlx/issues/5776 — oMLX issue #5776: MTP disabled with response_format json_schema
[50] https://github.com/ddalcu/mlx-serve/issues/331 — mlx-serve issue #331: JSON schema output returned as reasoning with Qwen thinking
[51] https://github.com/Neywa-Labs/mlx-vlm/pull/1047 — mlx-vlm PR #1047: server json_schema response_format (llguidance)
[52] https://github.com/Neywa-Labs/mlx-vlm/pull/1172 — mlx-vlm PR #1172: response_format json_object
[53] https://huggingface.co/Qwen/Qwen3.5-9B — HF: Qwen/Qwen3.5-9B model card
[54] https://github.com/Blaizzy/mlx-vlm — mlx-vlm README (Neywa-Labs)
[55] https://docs.ollama.com/capabilities/thinking — Ollama docs: Thinking
[56] https://github.com/ollama/ollama/pull/17566 — ollama PR #17566: bound thinking with a token budget
[57] https://arxiv.org/pdf/2611.02278 — arXiv 2611.02278: Concise-9B
[58] https://arxiv.org/html/2612.02436 — arXiv 2612.02436: When Budget Forcing Fails
[59] https://zenn.dev/seeda_yuto/articles/qwen35-small-benchmark — Zenn: Qwen3.5 Small 18-task comparison (thinking-mode trap)
[60] https://github.com/Neywa-Labs/mlx-vlm/issues/1294 — mlx-vlm issue #1294: json_schema + enable_thinking broken on 0.6.0/0.6.1
[61] https://github.com/Blaizzy/mlx-vlm/pull/1299/files — mlx-vlm PR #1299: Fix structured output with thinking enabled
[62] https://github.com/ml-explore/mlx/issues/4955 — mlx issue #4955: No way to check from Python whether MLX can use NAX kernels
[63] https://github.com/ml-explore/mlx/issues/4525 — mlx issue #4525: macOS 26 wheel built for 26.2 tagged macosx_26_0
[64] https://github.com/ml-explore/mlx/issues/3821 — mlx issue #3821: source builds silently drop NAX kernels when deployment target < 26.2
[65] https://github.com/ml-explore/mlx/pull/3622 — mlx PR #3622: NAX requires MACOSX_DEPLOYMENT_TARGET=26.2
[66] https://github.com/ml-explore/mlx/pull/2772 — mlx PR #2772: Add Neural Accelerator Support
[67] https://github.com/ml-explore/mlx/pull/4956 — mlx PR #4956: Expose NAX kernel availability to Python
[68] https://github.com/ml-explore/mlx/releases/tag/v0.32.5 — mlx v0.32.5 release notes
[69] https://pypi.org/project/mlx-metal/0.32.5 — PyPI: mlx-metal 0.32.5 wheels
[70] https://developer.apple.com/videos/play/wwdc2026/232 — WWDC26 session 232: Run local agentic AI on the Mac using MLX
[71] https://omlx.ai/benchmarks/performance/9rpfw1t9 — oMLX benchmark: mlx-community Qwen3.5-9B-4bit on M5 (8c) 16GB, 4k
[72] https://omlx.ai/benchmarks/performance/turrtgqi — oMLX benchmark: Qwen3.5-9B-MLX-4bit on M5 (10c) 16GB
[73] https://omlx.ai/benchmarks/performance/ywq7ye2n — oMLX benchmark: Qwen3.5-4B-MLX-4bit on M5 (8c) 16GB
[74] https://llamaperf.com/report/841f288d-9dec-4c72-943d-8df639b19239 — llamaperf report: Qwen3.5 9B on M5 16GB 33-37 t/s with MTP
[75] https://github.com/mudler/LocalAI/issues/12451 — LocalAI issue #12451: prompt cache never reused for hybrid models
[76] https://github.com/ml-explore/mlx-lm/pull/1006 — mlx-lm PR #1006: Enable prefix cache reuse for hybrid models
[77] https://github.com/ml-explore/mlx-lm/pull/1019 — mlx-lm PR #1019: Refactor LRUPromptCache
[78] https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/cache_prompt.py — mlx-lm cache_prompt.py
[79] https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/examples/chat.py — mlx-lm examples/chat.py (prompt cache save/load)
[80] https://brianpfeil.com/courses/mlx-lm/lessons/0006-chat-and-the-kv-cache.html — mlx-lm course lesson 6: Chat & the KV cache
[81] https://github.com/sch0tten/mlx-mtp — sch0tten/mlx-mtp: MTP + prefix cache patch for mlx-lm 0.32.2
[82] https://github.com/ml-explore/mlx-lm/issues/846 — mlx-lm issue #846: speculative decoding incorrect output with Qwen3 (open)
[83] https://github.com/ml-explore/mlx-lm/issues/980 — mlx-lm issue #980: prefix cache reuse broken for hybrid models
[84] https://localai.co.kr/en/guides/prompt-cache-prefix-cache — localai.co.kr: MLX-LM server cache guide
[85] https://dottxt-ai.github.io/outlines/latest/features/models/mlxlm — Outlines docs: mlx-lm integration
[86] https://dottxt-ai.github.io/outlines/latest/features/advanced/backends — Outlines docs: structured generation backends
[87] https://github.com/guidance-ai/llguidance/commit/c627a39689c9147fe7b072e5075960d16d43fc73 — llguidance commit: add llguidance.numpy and llguidance.mlx
[88] https://andrewroseit.com/posts/e23f-humaneval-thinking-vs-off-4b — Andrew Rose: HumanEval thinking vs off, Qwen3.5-4B (Nov 2026)
