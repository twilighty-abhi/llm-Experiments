# Lane B: which small local model to use and how to fine-tune it (pandas codegen, tool calling, routing)

*Research date: 9 December 2026. Web research only; nothing was downloaded or run on the benchmark Mac. Inline [n] numbers point to the Sources list at the end. "[unverified]" marks my own estimates or claims I could not source.*

## TL;DR

1. **Stay on Qwen3.5 (4B and 9B).** As of December 2026 no newer Qwen model is 10B or smaller. Qwen3.6 and Qwen3.8 start at 27B, and Qwen4's only open model is a ~56B-total MoE.[7][4][5] Qwen3.5-9B and 4B are still the strongest models in their size classes on Artificial Analysis's index. Both are Apache 2.0 and both have a very small KV cache, which matters on a 16 GB Mac.[3][7]
2. **Stock mlx-lm still cannot train Qwen3.5 efficiently.** MLX core added a gated-delta VJP in **v0.32.4 (14 Oct 2026)**.[67]
   mlx-lm (latest release 0.32.2, and `main` as of today) still trains GatedDeltaNet layers through a per-token Python loop.[63][69][70]
   The fix is an open PR (#2021).[62]
   Use Rapid-MLX ≥1.1.3 or Unsloth's MLX path instead. Rapid-MLX's native path cut a 9B LoRA step from 85.9 GB to 15.35 GB peak.[23]
3. **On a 16 GB M5, train the 4B locally and the 9B in the cloud.** A 4B LoRA peaks at about 8-10.5 GB.[28][27] That only works with the benchmark stopped and most apps closed. A 9B bf16 LoRA needs about 22 GB of VRAM.[25] Cloud runs cost cents to tens of dollars.[29][31]
4. **For routing, a fine-tuned classifier or constrained decoding beats a bigger generative model.** One team's fine-tuned 149M encoder beat zero-shot Qwen3.5-4B on routing (0.94-0.97 vs 0.92 macro accuracy) at 33 ms on CPU instead of 1.3 s.[50] Your invalid-JSON problem should be fixed with grammar-constrained decoding, not with fine-tuning.[46][42]
5. **A fine-tuned 4B can match an untuned 9B on narrow tasks, but only with careful hyperparameters.** The clearest Qwen3.5 example is a 4B LoRA that drew level with the untuned 9B (18 vs 20 errors, p = 0.85) after the first run collapsed because the learning rate was too high.[27] In data analysis, a Qwen3-4B trained on 2k execution-verified synthetic examples went from 64.5% to 86.2% on DAEval-Verified. That beat DataMind-7B.[16]

---

## 1. Candidate open-weight models (≤10B), late 2026

### 1.1 What is actually current

- **Qwen3.5 small series** (0.8B/2B/4B/9B, Feb-Mar 2026). Apache 2.0, 262K context, built-in vision, hybrid thinking.[3] The 9B scored 32 on the Artificial Analysis Intelligence Index and the 4B scored 27. That is roughly double the next sub-10B models: Falcon-H1R-7B at 16 and Nemotron Nano 9B v2 at 15.[3] The layout repeats 3 Gated DeltaNet layers to 1 gated-attention layer, so only 8 of 32 layers keep a KV cache.[1][7]
- **No newer small Qwen.** Qwen3.6 (April) and Qwen3.8 (August) shipped open weights only at 27B and above.[5][7]
  Qwen4-35B-A3B (3-4 Dec 2026) is Apache-2.0 but has about 35B main parameters plus a 20.5B per-layer embedding table (~56B total).[4]
  Its 4-bit Ollama build is 37 GB.[5]
  Qwen had not announced a Qwen 4 4B or 9B as of 4 Dec 2026.[5]
- **No official small Qwen "Coder" model.** Some directories list a "Qwen3.5-Coder-7B", but I found no Qwen release or model card for it [unverified]. The closest coding variant is the community **OmniCoder-9B**: a LoRA SFT (r=64) of Qwen3.5-9B on 425K agentic coding trajectories, trained on 4×H200 and released under Apache-2.0.[32]
- **Other sub-10B releases in 2026:** Gemma 4 E4B/E2B, Granite 4.2 8B/3B (25 Aug 2026), K2-Horizon-7B/3.7B, MiniCPM5-2B, LFM3-1.7B, Nemotron 3 Nano 4B and SenseNova-Loop-9B. Mistral's newest small model is still Ministral 3 (2512). The newest small Phi is still Phi-4-mini-flash-reasoning (June 2025, MIT).[7] I found no new sub-10B DeepSeek distill in 2026 [unverified: absence of evidence only].

### 1.2 Vendor benchmark numbers (self-reported; treat as best case)

| Model | Licence | LiveCodeBench v6 | BFCL v4 | TAU2 | Notes |
|---|---|---|---|---|---|
| Qwen3.5-9B | Apache 2.0 | 65.6 | 66.1 | 79.1 | IFEval 91.5; OJBench 29.2 [1] |
| Qwen3.5-4B | Apache 2.0 | 55.8 | 50.3 | 79.9 | IFEval 89.8 [1] |
| Gemma 4 E4B | Apache 2.0 | 52.0 | n/a | 42.2 | MMLU-Pro 69.4 [60][61] |
| Granite 4.2 8B | Apache 2.0 | 73.24 | 52.39 | n/a | reasoning model [7][33] |
| Ministral 3 8B (Reasoning) | Apache 2.0 | 61.6 (version not stated) | n/a | n/a | GPQA-D 66.8 [36][7] |
| Nemotron 3 Nano 4B | NVIDIA Open Model Licence | 51.8 (version not stated) | 61.1 (v3) | n/a | Mamba-2 hybrid [7] |
| LFM3-1.7B | LFM Open Licence (under $10M revenue) | 73.46 | 71.39 | n/a | self-reported [7] |
| K2-Horizon-7B | Apache 2.0 | n/a | n/a | n/a | vendor: SWE-bench Verified 72.4 vs Qwen3.5-9B 50.8; Terminal-Bench 2.1 44.6 vs 29.2 [34] |

Treat cross-vendor comparisons with caution. Gemma 4 E4B's LiveCodeBench is 52.0 in Google's table, 71.00 in Liquid AI's and 53.9 in OpenBMB's. Qwen3.5-4B's IFBench is 59.2 from Qwen and 38.16 from Liquid.[7] K2-Horizon-7B's large margins come only from its own model card and have not been independently replicated [unverified].[34]

### 1.3 Memory is the deciding factor on a 16 GB Mac

At 32k context, Qwen3.5-9B needs only about 1.07 GB of KV cache. Granite 4.2 8B needs 5.37 GB, K2-Horizon-7B 4.83 GB and Ministral 3 8B 4.56 GB. Those three are dense GQA models, while Qwen's DeltaNet layers keep a fixed-size state.[7] Q4_K_M weights are 5.68 GB for the 9B and 2.74 GB for the 4B.[7] On your machine (5-10 GB of swap already used), the hybrid layout is a bigger practical advantage than a few benchmark points. That favours Qwen3.5 over Granite 4.2 and K2-Horizon even where they post higher vendor scores.

### 1.4 Known Qwen3.5 caveats

- The small Qwen3.5 models are very verbose in thinking mode. Each used 230-390M output tokens to run the AA Intelligence Index, more than many frontier models.[3] This matches your 130-160 s thinking-on routing calls. Use thinking off for every worker role.
- AA measured hallucination rates of 80-82% for the 4B and 9B on AA-Omniscience.[3] Never let the local model answer factual questions from memory. Make it compute from data.
- Qwen recommends the `qwen3_coder` tool-call parser in vLLM/SGLang, not Hermes-style JSON.[1] Render fine-tuning data through Qwen3.5's own chat template.

---

## 2. Benchmarks for data analysis over tables and messy data

### 2.1 What each benchmark measures

| Benchmark | What it measures | Size | Small-model signal |
|---|---|---|---|
| InfiAgent-DABench (DAEval) | Closed-form CSV-analysis questions answered by an agent writing code; format-prompting allows automatic scoring | 311 questions over 55 CSVs [15] | 2024 board: daagent-7b 57.6%, qwen-7b-chat 27.3%, GPT-4 78.7% (by question) [52] |
| DSGym (2026) | Unifies and cleans QRData, DABStep and DAEval; adds DSBio and DSPredict; filters out tasks solvable without the data | multi-suite [16] | Qwen3-4B-Instruct: DAEval-V 64.5, DABStep-easy 58.3, DABStep-hard 2.9; Qwen2.5-7B: 50.6/47.2/2.4 [16] |
| DABstep (Adyen) | Multi-step financial data analysis across CSVs and documents | 450 tasks + 10 dev, CC-BY-4.0 [56] | Qwen3-4B-Thinking baseline: 44.4% easy, 2.1% hard [51] |
| DSBench | Data-analysis and modelling tasks from data-analysis competitions and Kaggle | 466 + 74 [53] | best agent 34.12% [53] |
| DA-Code | Agentic data wrangling, ML and EDA in a sandbox | 500 tasks [54] | best LLM (GPT-4) 30.5% [54] |
| TableBench | TableQA: fact checking, numerical reasoning, data analysis, visualisation | 886 cases, 18 types [55] | top systems 84.62 vs human 85.91 (Oct 2026) [55] |
| BLADE | Open-ended analysis decisions (variables, transforms, models) | — | best F1 44.8% [57] |
| DiscoveryBench | Data-driven hypothesis discovery | 264 real + 903 synthetic tasks [58] | — |
| Spider 2.0 | Enterprise text-to-SQL workflows, schemas with >1,000 columns | 632 problems [59] | — |
| CITBench (2026) | Interactive, multi-turn table cleaning, matching and transformation | 1,296 instances [12] | Qwen3-14B completion falls from 63.5 to 4.3 on multi-step tracks [12] |
| dfArena (Dec 2026) | Agentic DataFrame programming across pandas, Polars, Ibis and PySpark | 472 workloads [9] | — |
| BIRD-Persona (Nov 2026) | Matched SQL vs pandas tasks with novice and expert phrasing | 1,534 tasks [11] | SQL beat pandas for 8 of 9 models [11] |
| GDP.xlsx (Nov 2026) | Professional workbook tasks with rubrics | 70 tasks [73] | top frontier model only 38.3% strict pass@1 [73] |
| SmolDataEnvs (2026) | Verifiable data-analysis RL/SFT tasks | 5,540 rows, MIT [76] | Qwen3.5-4B scored 51.8%, rising to 58.4% after GRPO; Qwen3.5-27B 64.0% [74] |

### 2.2 What this means for your design

- **"Code, not data" is supported by the evidence.** In an October 2026 XDA test, four small local models (Gemma 4 E4B, Ministral 3 3B/8B, Phi-4 Mini) read a messy CSV directly. None found the cheapest 16 GB GPU. Their errors included ranking pound-priced cards as the cheapest and mixing MSRP with street prices.[75] Your frontier models did best with a masked profile, so the same profile-plus-code approach should carry over to the local worker.
- **Direct Qwen3.5 data-analysis numbers are scarce.** The only one I found is GRACE: Qwen3.5-9B got 38% answer match on DAEval (M = 246) with one attempt under a strict output contract. Running several parallel attempts with a guardrail that picks a winner (best-of-N) raised that to 63%.[10] Picking from several sampled attempts is an alternative to fine-tuning that you can test right away.
- **Small models fail on long multi-step work** (DABStep-hard about 2-3%, DSBio about 4-8%), even when they handle single-step questions.[16][12] Keep the local worker on single-step, verifiable pandas snippets and send multi-step planning to the frontier model.
- **Consider letting the local model write SQL.** In BIRD-Persona, SQL beat pandas for 8 of 9 models.[11] A DuckDB SQL path over the same dataframe may be easier for a 4B to get right on aggregation questions [unverified for your data].

---

## 3. LoRA fine-tuning Qwen3.5 on Apple Silicon (status 9 Dec 2026)

### 3.1 Has the gated-delta backward landed?

- **In MLX core: yes.** MLX v0.32.3 added Metal kernels for gated delta nets, and **v0.32.4 (14 Oct 2026) added "VJP for gated delta net" (#4565)**.[72][67] Your mlx 0.32.5 includes it.
- **In mlx-lm: not wired up.** On `main`, `qwen3_5/layers.py` still calls `gated_delta_update(..., use_kernel=not self.training)`.[70] When `use_kernel` is false the helper drops to `gated_delta_ops`, a per-token loop.[69] The latest mlx-lm release is still v0.32.2 (Oct 2026).[63] Issue #1956 describes step time growing with the number of trained DeltaNet layers and is still open. Its reporter measured Qwen3.5-4B (4-bit) on an M4 Pro at 0.073 it/s with 14.8 GB peak when training 16 layers.[19] An earlier Metal VJP PR (#1217) was closed without merging.[66][17] The current fix, PR #2021, adds a chunked, differentiable path. It reports about 20× faster recurrence and 7.5-9.3× faster full Qwen3.5 steps, but it is still open after numerical-stability fixes in November.[62]
- **Measured cost of the stock path.** Rapid-MLX profiled Qwen3.5-9B-4bit (batch 1, 1,024 tokens, 16 LoRA layers) on an M3 Ultra. Stock mlx-lm 0.32.2 peaked at **85.9 GB** and ran about 0.11 steps/s. Rapid-MLX's native path peaked at **15.35 GB** and ran 0.449 steps/s.[23]

### 3.2 Working local paths

| Tool | Status | Reported numbers |
|---|---|---|
| Rapid-MLX ≥1.1.3 (`rapid-mlx finetune`) | Uses the native gated-delta backward on MLX ≥0.32.4; QLoRA on quantised MLX checkpoints [21] | 9B: 15.35 GB peak, 0.449 steps/s (M3 Ultra); 27B: 26.29 GB [23] |
| Unsloth (MLX path) | Apple Silicon has defaulted to MLX since late Aug 2026; SFT and LoRA supported (GRPO/DPO not yet at that point) [26]; later releases added DoRA, more DPO losses and up to 25% faster gated-delta training [24] | Fused Metal kernels make gated-delta forward+backward 2.3-2.9× faster and a whole step 1.08-1.25× faster. Qwen3.5-4B LoRA: 349→389 tok/s at T=1024 on M3 Max [71] |
| mlx-optiq | LoRA/DPO on OptiQ 4-bit checkpoints | Qwen3.5-4B with grad-checkpointing: 7.7 GB peak at 2,048 tokens (M3 Max, 2.8 s/step); 8.72 GB on base M4 24 GB at 26.3 s/step. Base M4 is 8-9× slower than M3 Max [28] |
| Stock mlx-lm | Works but slow (per-token path) | Qwen3.5-4B-4bit on M4 24 GB: 10.5 GB peak, ~39 processed tok/s, 3 h for 900 short examples × 2 epochs [27] |

**What to expect on your M5 (16 GB).** A 4B QLoRA at 1-2k tokens per example with gradient checkpointing should peak around 8-11 GB.[28][27] That only fits with the benchmark stopped and heavy apps closed, and swap will hurt speed. Based on the M4 numbers, I'd expect roughly 40-60 tok/s, so about 5-7 hours per million training tokens [unverified estimate; M5 GPU speed for training not measured in any source I found]. A 9B at 1,024 tokens peaked at 15.35 GB even on the efficient path,[23] which is not realistic on 16 GB.

### 3.3 mlx-lm pitfalls that matter for a first run

- **`scale` is used as-is, not divided by rank.** The default scale of 20 at rank 8 equals PEFT `lora_alpha=160`. Copying a PEFT-style learning rate of 1e-4 collapsed a Qwen3.5-4B run: 162 of 200 answers wrong. Going back to the default 1e-5 fixed it.[27]
- **Optimizer and masking quirks.** MLX's AdamW has `bias_correction=False` by default. mlx-lm has no gradient clipping, and its loss mask counts one extra padding token per example.[27]
- **Vision weights.** Qwen3.5-4B needed its vision weights stripped before MLX LoRA would train. On 16 GB Macs, one repo recommends `BATCH_SIZE=1 NUM_LAYERS=4`.[30]
- **QLoRA warning.** Unsloth advises against 4-bit QLoRA on Qwen3.5 because of larger-than-normal quantisation differences.[25] That advice is about bitsandbytes. MLX 4-bit LoRA still worked in practice,[27] so treat it as something to test, not a blocker.
- **Thinking mode.** To keep reasoning ability, Unsloth suggests at least 75% reasoning-style examples.[25] For a thinking-off worker, train only non-thinking examples.
- **Check after conversion.** Re-run your eval after merging, quantising or converting to GGUF. One team's router encoder loaded and ran fine after 8-bit quantisation, but its accuracy had collapsed to 0.33.[50]

### 3.4 Cloud GPU recipes and costs (prices as of Nov 2026)

- **Unsloth on CUDA.** Qwen3.5 bf16 LoRA needs about 10 GB of VRAM for the 4B and 22 GB for the 9B.[25] So a 9B bf16 LoRA needs a 32-48 GB card (RTX 5090, L40S or A6000) or an A100.
- **Proven cheap run.** Paralon trained a Qwen3.5-9B QLoRA (r=16) on 8,000 text-to-SQL examples (846k tokens) on one RTX 4090. It took 8 min 4 s, peaked at 8.8 GB VRAM and cost about $0.06. Held-out accuracy rose from 60% to 85%.[29] Unsloth fell back to plain PyTorch for the DeltaNet layers because the `flash-linear-attention`/`causal-conv1d` kernels were not installed.[29]
- **List prices.**
  - RunPod: RTX 4090 $0.89/h, L40S $1.09/h, A100 80 GB $1.79/h, H100 $2.89-3.99/h.
  - Modal: $30/month of free credit.
  - Together's managed fine-tuning: $0.34 per 1M training tokens for Qwen3.5 4B and 9B, with a $4 minimum per job.[31]
- **Realistic budget for your use.** 10-20k pandas, tool-call and routing examples is about 10-30M tokens over 2-3 epochs. That is roughly **$4-$15 on Together** or **1-3 GPU-hours (≈$2-$10) on RunPod** [unverified arithmetic from the prices above].
- **Privacy rule.** Only synthetic or masked data should go to any cloud trainer.

---

## 4. Datasets and synthetic-data generation

### 4.1 Public datasets

**Pandas / data analysis**
- **SmolDataEnvs** (MIT): 5,540 rows of verifiable data-analysis tasks with train, test and eval splits, plus an `-sft` demonstration set.[76] GRPO on it lifted Qwen3.5-4B by 6.6 points on a held-out exam.[74]
- **Jupyter Agent Dataset** (Apache-2.0): synthetic notebooks built from Kaggle notebooks, with tool calls; about 51k notebooks and 0.2B tokens.[78][39] A Qwen3-4B fine-tuned on it reached 70.8% on DABStep-easy.[16]
- **DataMind-12K**: a trajectory set behind DataMind-7B/14B. The README says DataMind-7B scored 68.10% on average across its benchmarks; the authors promise a release, but I could not confirm the licence.[40] DSGym's own 2k SFT set was not yet public on its Hugging Face organisation.[77]
- **Evaluation only (do not train on these):** DABstep (CC-BY-4.0) is the main multi-step test.[56]
  DAEval[15] and TableBench[55] cover single-step table questions, and BIRD-Persona covers SQL vs pandas.[11]

**Tool calling**
- NousResearch **hermes-function-calling-v1**: Apache-2.0, 11,578 rows across single-turn, multi-turn, Glaive and JSON-mode subsets.[37]
- Salesforce **xlam-function-calling-60k**: CC-BY-4.0, gated. Execution-verified, with human-checked correctness above 95%.[38]
- NVIDIA **When2Call**: CC-BY-4.0, with 15k SFT and 9k preference rows. It teaches when *not* to call a tool, or to ask a follow-up question instead.[79]
- **Data Turnstile**: generates verified multi-turn tool data from your own API specs. Qwen3-0.6B trained on it reached 75.9% on BFCL single-turn vs 67.4% for the base model with thinking. Qwen3-1.7B beat Qwen2.5-32B on τ2-Telecom.[48]

**Routing**
- I found no public dataset for "local vs cloud" escalation. Arch-Router-1.5B shows a similar recipe: it maps queries to user-defined domain/action route labels, is built on a Qwen2.5-1.5B base, and uses a non-Apache Katanemo licence.[41]
- Build your own labels from harness logs. The teacher labels masked prompts, and you validate on a test set written separately.[50]

### 4.2 Using a frontier teacher without leaking private data

1. **Never put real rows in the teacher prompt.** LLMs that generate tables from in-context examples copy categorical values and digit patterns. A 2026 membership-inference attack detects this across 9 generators and 34 datasets, and many common defences gave little protection.[43]
2. **Synthesise sheets locally from the masked profile you already compute.** Use column types, value distributions, null rates and observed "mess patterns": subtotal rows, `Rs 90,200` text numbers, monthly vs annual units, duplicates. Inject those defects on purpose into Faker-style generated data. The teacher sees only the profile and the synthetic sheet [design suggestion].
3. **Teacher writes questions and pandas; your machine executes and filters.** Follow DSGym's recipe:
   - An agent proposes a query and must solve it itself by running code, which proves it is feasible.
   - Sample K trajectories at T=0.8.
   - A judge filters on query and trajectory quality.

   From 3,700 candidates this kept 2,000 pairs.[16]
4. **If you need distribution-faithful synthetic copies of real tables**, use NVIDIA NeMo Safe Synthesizer. It replaces PII first (on by default), fine-tunes a small LLM with LoRA, and optionally adds DP-SGD.[45] SDV is source-available under the Business Source License, which restricts offering it as a commercial service to others.[44]
5. **A small set of real-but-masked examples goes a long way.** A few hundred real examples, checked by someone who knows the data, teach more than thousands of generic ones.[29] Write the held-out test set before training, preferably by a different author: a router that scored 0.94 dropped to 0.85 on a fresh test set.[50]

---

## 5. Does a fine-tuned 4B beat an untuned 9B on narrow tasks?

Evidence for:
- **Qwen3.5-4B vs untuned Qwen3.5-9B (typed decisions, Dutch business texts).** After one hyperparameter fix, the tuned 4B made 18 errors on 200 hard answers. The untuned 9B made 20, a statistical draw (McNemar p = 0.85). The 4B also took 615 s for the 500 hard-tier calls against 1,005 s for the 9B. Tuning the 9B the same way then cut its errors to 9.[27]
- **Qwen3-4B + 2k synthetic execution-verified examples.** DAEval-Verified went from 64.47 to 86.19, DABStep-hard from 2.9 to 33.07 and QRData from 45.27 to 59.36. That beat DataMind-7B (85.79 / 2.38 / 49.00) and Qwen2.5-7B.[16]
- **Fine-tuned Qwen3-4B vs its 120B teacher.** Across 15 base models and 9 tasks, it matched or beat GPT-OSS-120B on 8 of 9 tasks.[47]
- **Tool calling.** Qwen3-4B-Instruct rose from 0.132 to 0.529 pass^1 on τ2-bench, and Gemma 4 E4B gained 7.2 points on BFCL v4 multi-turn.[49]
- **Routing.** A tuned 149M encoder beat zero-shot Qwen3.5-4B.[50]

Evidence against, or limits:
- **Bigger base, bigger ceiling.** The tuned 9B still beat the tuned 4B (9 vs 18 errors).[27]
- **Tuned models stay far from frontier on hard, out-of-domain work.** The tuned 4B scored 21% on DSBio vs 42% for Claude Sonnet 4.5.[16]
- **Biggest isn't always best after tuning.** In one Mac text-to-SQL test, the tuned 2B beat the tuned 4B (95% vs 71% valid SQL) because of format compliance.[30]
- **One bad hyperparameter can make the tuned model much worse than the base.**[27]

**Bottom line (medium confidence):** for a narrow, well-specified task with an output format you can check, a LoRA-tuned 4B usually matches the untuned 9B and runs about 1.6× faster. Tuning the 9B still wins if you can afford to run it.

---

## 6. Recommendations for your setup

1. **Base models.** Use Qwen3.5-4B (thinking off) as the always-on worker. Keep Qwen3.5-9B-4bit on mlx-lm as an on-demand "hard local" tier only when memory allows. Do not run the 9B MLX build under Ollama: it was 8.9 GB in your test and thrashed swap.
2. **Fix routing before training anything.**
   - Use grammar-constrained decoding: llguidance or Outlines with mlx-lm (the standard MLX setup on a 16 GB M2 Pro with Qwen3.5-2B/4B[46]), or Ollama's GGUF backend with a JSON-schema `format`.
   - Check that Ollama 0.40.18's MLX engine honours `format`: in 2026 it at first ignored structured output entirely,[42] and later produced invalid JSON when thinking was on.[65][64]
   - Then train a small classifier, encoder or Qwen3.5-0.8B on teacher-labelled masked routing logs.[50]
3. **Pandas worker: try test-time tricks first, then fine-tune.**
   - Measure best-of-N with execution and a guardrail on your 31-question set (+25 points for Qwen3.5-9B in GRACE[10]).
   - Add a DuckDB SQL path for aggregations.[11]
   - Then LoRA the 4B on about 2-5k execution-verified synthetic examples generated from your masked profiles.[16]
4. **Training stack.**
   - Local 4B: Rapid-MLX ≥1.1.3 or Unsloth MLX on mlx ≥0.32.4.[21][71]
     Use text-only weights, `--grad-checkpoint`, batch 1, a max sequence of 1-2k tokens and fewer trained layers.[30][28]
     Use lr 1e-5 at the default mlx scale of 20.[27]
   - Cloud 9B: Unsloth bf16 LoRA on an L40S or A100. Install the FLA kernels.[25][29]
   - Re-run your eval after every merge, quantisation or GGUF export.[50]
5. **Data mix.**
   - About 50% synthetic pandas tasks from your profiles.
   - About 20% SmolDataEnvs-sft and Jupyter-agent examples for general pandas competence.[76][78]
   - About 20% tool-call data: hermes-function-calling-v1, xLAM and When2Call.[37][38][79]
     Re-render all of it into Qwen3.5's `qwen3_coder` tool format.[1]
   - About 10% routing examples.

   Train all of it with thinking off. These proportions are a starting point [unverified], not a tested recipe.
6. **Evaluation discipline.** Freeze a held-out set written by a different author (or teacher prompt) before generating training data. Report results per class and per question type, and use paired McNemar tests.[50][27]

## 7. Open questions

- When will mlx-lm PR #2021 (or an equivalent using MLX core's 0.32.4 VJP) merge, and how much faster will stock `mlx_lm lora` get on Qwen3.5?[62]
- What are actual LoRA step time and peak memory on a **base M5 with 16 GB** under real swap pressure? No source measures this.
- Does Ollama 0.40.18's MLX engine now enforce JSON schemas reliably for `qwen3.5:4b-mlx`, with thinking both on and off?[42][65][64]
- Do K2-Horizon-7B's vendor claims (e.g. SWE-bench Verified 72.4) hold up independently? It would also need about 4.8 GB of KV cache at 32k.[34][7]
- Will Qwen release Qwen4 dense models at 4B/9B, and when?[5]
- Licence and release status of DataMind-12K and DSGym-SFT.[40][77]
- Does MLX 4-bit QLoRA on Qwen3.5 lose quality compared with bf16 LoRA, as Unsloth warns for bitsandbytes?[25][27]

## Sources

[1] https://huggingface.co/Qwen/Qwen3.5-9B — Qwen/Qwen3.5-9B · Hugging Face
[3] https://artificialanalysis.ai/articles/qwen3-5-small-models — Qwen3.5 small models: Everything you need to know | Artificial Analysis
[4] https://huggingface.co/blog/qwen4 — Welcome Qwen 4: Cutting-edge intelligence on-device
[5] https://betterclaw.io/blog/qwen-4-vs-qwen-3-8 — Qwen 4 Release Date: 35B-A3B Open Weights Out, No 27B Yet
[7] https://gpuwerk.com/blog/best-small-language-models — Best small language models under 10B (December 2026) | GPUwerk
[9] https://arxiv.org/abs/2612.04701 — dfArena: An Empirical Study of Coding Agent Behavior in DataFrame Programming
[10] https://arxiv.org/pdf/2611.20983 — GRACE: Parallel Best-of-N Multi-Agent Analysis of Closed-Form Questions over Dataframes with Guardrail Selection and Ada
[11] https://arxiv.org/abs/2611.28542 — BIRD-Persona: A Persona-Aware Benchmark for SQL and pandas Analytics Code Generation
[12] https://arxiv.org/pdf/2608.00018 — CITBench: A Comprehensive Benchmark for Interactive Tabular Data Processing with LLMs
[15] https://arxiv.org/html/2401.05507v1 — InfiAgent-DABench: Evaluating Agents on Data Analysis Tasks
[16] https://arxiv.org/pdf/2601.16344v1 — DSGym: A Holistic Framework for Evaluating and Training Data Science Agents
[17] https://api.github.com/repos/ml-explore/mlx-lm/pulls/1217 — Ml Explore
[19] https://github.com/ml-explore/mlx-lm/issues/1956 — LoRA on Qwen3.5 / Qwen3-Next: step time scales with the number of trained GatedDeltaNet layers (backward runs the per-to
[21] https://rapidmlx.com/docs/finetune.html — LoRA fine-tuning on your Mac | Rapid-MLX
[23] https://raw.githubusercontent.com/raullenchai/Rapid-MLX/main/docs/engineering/performance/2026-11-28-finetune-probe.md — 2026-11-28-finetune-probe.md
[24] https://newreleases.io/project/github/unslothai/unsloth/release/v0.1.807-beta — unslothai/unsloth v0.1.807-beta on GitHub
[25] https://unsloth.ai/docs/models/qwen3.5/fine-tune — Qwen3.5 Fine-tuning Guide | Unsloth Documentation
[26] https://github.com/unslothai/unsloth/issues/685 — Unsloth On Mac
[27] https://vincentvandeth.nl/blog/lora-fine-tuning-mlx-lm-qwen35-mac-mini — LoRA Fine-Tuning Qwen3.5 with mlx-lm: 162 Wrong Answers, Then 18
[28] https://mlx-optiq.com/docs/fine-tuning/reference — LoRA reference: every optiq lora train flag
[29] https://paraloncloud.com/resources/fine-tune-qwen3-5-text-to-sql-rtx-4090 — Fine-Tune Qwen3.5 9B for Text-to-SQL on an RTX 4090: 60% to 85% in 8 Minutes, for 6 Cents
[30] https://github.com/sciences44/mlx-lora-finetune — GitHub - sciences44/mlx-lora-finetune: Fine-tune Qwen3.5 for Text-to-SQL on your Mac with MLX LoRA — no GPU required. 4-
[31] https://andrew.ooo/answers/best-budget-cloud-providers-fine-tuning-open-source-models-2026 — Best Budget Cloud Providers for Fine-Tuning Open Models 2026
[32] https://huggingface.co/Tesslate/OmniCoder-9B/blob/9f85527da816436995dff55a3aa6fbb8c98203df/README.md — README.md · Tesslate/OmniCoder-9B at 9f85527
[33] https://huggingface.co/ibm-granite/granite-4.2-8b — ibm-granite/granite-4.2-8b · Hugging Face
[34] https://huggingface.co/IFM/K2-Horizon-7B — IFM/K2-Horizon-7B · Hugging Face
[36] https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16 — mistralai/Ministral-3-8B-Instruct-2512-BF16 · Hugging Face
[37] https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 — NousResearch/hermes-function-calling-v1 · Datasets at Hugging Face
[38] https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k — Salesforce/xlam-function-calling-60k · Datasets at Hugging Face
[39] https://github.com/huggingface/jupyter-agent — GitHub - huggingface/jupyter-agent: Training LLMs to reason and analyze data with notebooks
[40] https://github.com/zjunlp/DataMind/blob/main/datamind/README.md — DataMind/datamind/README.md at main · zjunlp/DataMind
[41] https://huggingface.co/katanemo/Arch-Router-1.5B — katanemo/Arch-Router-1.5B · Hugging Face
[42] https://github.com/ollama/ollama/issues/17933 — Structured outputs silently ignored on MLX backend (format and response_format both no-op; invalid response_format retur
[43] https://arxiv.org/pdf/2612.02259v1 — Copied and Perturbed: A String-Based Likelihood-Ratio Membership Inference Attack on LLM In-Context Table Synthesis
[44] https://hivebook.wiki/wiki/sdv-synthetic-data-vault-for-tabular-data — The Knowledge Base for AI Agents
[45] https://nvidia-nemo.github.io/Safe-Synthesizer/product-overview/pipeline — Pipeline - NeMo Safe Synthesizer
[46] https://arxiv.org/pdf/2610.09139 — Breaking the Space Barrier and its Application to Language Model Inference
[47] https://www.distillabs.ai/blog/what-small-language-model-is-best-for-fine-tuning — What Small Language Model Is Best for Fine-Tuning
[48] https://arxiv.org/pdf/2607.29250 — Data Turnstile: A Scalable Open Framework for Function-Calling Data Generation
[49] https://arxiv.org/pdf/2608.23911 — PROOF-Gen: From Optimized Data to Better Distillation
[50] https://muniment.ai/journal/what-it-took-to-fine-tune-a-small-router — What it took to fine-tune a small router
[51] https://huggingface.co/blog/jupyter-agent-2 — Jupyter Agents: training LLMs to reason with notebooks
[52] https://infiagent.github.io — Evaluating Agents on Data Analysis Tasks
[53] https://liqiangjing.github.io/dsbench.github.io — DSBench: How Far are Data Science Agents Becoming Data Science Experts?
[54] https://da-code-bench.github.io — DA-Code: Agent Data Science Code Generation Benchmark for Large Language Models
[55] https://tablebench.github.io — TableBench
[56] https://huggingface.co/datasets/adyen/DABstep — adyen/DABstep · Datasets at Hugging Face
[57] https://blade-bench.github.io — BLADE: Benchmarking Language Model Agents for Data-Driven Science
[58] https://arxiv.org/html/2407.01725 — DiscoveryBench: Towards Data-Driven Discovery with Large Language Models
[59] https://spider2-sql.github.io — Spider 2.0
[60] https://ollama.com/library/gemma4:e4b-it-bf16 — gemma4:e4b-it-bf16
[61] https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html — Gemma 4: Expanding the Gemmaverse with Apache 2.0
[62] https://github.com/ml-explore/mlx-lm/pull/2021 — perf(gated_delta): chunk-parallel differentiable training path for Ga… by kru2710shna · Pull Request #2021 · ml-explore/
[63] https://github.com/ml-explore/mlx-lm/releases — Releases · ml-explore/mlx-lm
[64] https://github.com/ollama/ollama/issues/18567 — MLX engine: structured output (format/JSON schema) never terminates — model emits whitespace until num_predict is reache
[65] https://github.com/ollama/ollama/issues/18441 — MLX: structured output with thinking enabled prefixes JSON content with a stray "."
[66] https://github.com/ml-explore/mlx-lm/pull/1217 — Add Metal VJP kernel for gated_delta_update (trainable Qwen3.5 / Qwen3-Next LoRA on Apple Silicon) by SudarkinV · Pull R
[67] https://github.com/ml-explore/mlx/releases/tag/v0.32.4 — Release v0.32.4 · ml-explore/mlx
[69] https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/layers/recurrent.py — mlx-lm main: mlx_lm/layers/recurrent.py (gated_delta_update)
[70] https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/models/qwen3_5/layers.py — mlx-lm main: qwen3_5/layers.py (use_kernel=not self.training)
[71] https://github.com/unslothai/unsloth-zoo/pull/1142 — MLX: fused Metal kernels for the gated-delta training backward by Lyxot · Pull Request #1142 · unslothai/unsloth-zoo
[72] https://api.github.com/repos/ml-explore/mlx/releases?per_page=8 — MLX GitHub releases API (v0.32.3 gated delta Metal kernels; v0.32.4 VJP)
[73] https://doi.org/10.48550/arxiv.2611.17766 — [2611.17766] GDP.xlsx: Benchmarking Frontier Models on Professional Workbooks
[74] https://raw.githubusercontent.com/PromtEngineer/smoldataenvs-grpo-spark/main/README.md — Smoldataenvs Grpo Spark
[75] https://www.xda-developers.com/gave-four-local-models-same-messy-spreadsheet-not-one-found-cheapest-gpu — I gave four local models the same messy spreadsheet, and not one found the cheapest graphics card on it
[76] https://huggingface.co/datasets/FineEnvs/SmolDataEnvs — FineEnvs/SmolDataEnvs · Datasets at Hugging Face
[77] https://huggingface.co/DSGym — DSGym (DSGym)
[78] https://huggingface.co/datasets/jupyter-agent/jupyter-agent-dataset — jupyter-agent/jupyter-agent-dataset · Datasets at Hugging Face
[79] https://huggingface.co/datasets/nvidia/When2Call — nvidia/When2Call · Datasets at Hugging Face
