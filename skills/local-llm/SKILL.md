---
name: local-llm
description: "Use when running, tuning, or PII-masking for local LLMs."
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [macos, linux]
metadata:
  hermes:
    tags: [local-llm, ollama, mlx, qwen, fine-tuning, lora, pii, privacy, masking, benchmark]
    related_skills: [spike]
---

# Local LLMs: pick, run, measure, fine-tune, mask

## When to Use

- Use it when the user wants to try, compare, or benchmark an open-weight model on their own machine.
- Use it when the user is fine-tuning a small model (LoRA/QLoRA, MLX, Unsloth).
- Use it when building or testing the local privacy layer: PII detection, masking and restoring values, or routing between local and frontier models.

## Scope

Covers choosing an open-weight model for a laptop, running it (Ollama or mlx-lm), measuring speed and memory, fine-tuning, and the local PII-masking layer that sits in front of cloud models. The user's end goal is a privacy-first agent harness: do the work locally when a small model can, otherwise mask the data and send it to a frontier model, then restore the real values in the reply on the user's machine.

## Procedure

1. **Check the hardware first.** `sysctl -n machdep.cpu.brand_string hw.memsize; sysctl vm.swapusage; memory_pressure | tail -1; ollama list`. On a 16 GB Mac with normal apps open, plan for about 5–7 GB of model weights at most.
2. **Pick the model.** Use `references/model-selection.md`, but re-check "best model at this size" with a web search, because it changes every few months.
3. **Choose the build by actual size, not by tag name.** Before pulling, check the size: on `ollama.com/library/<model>:<tag>`, or on Hugging Face by summing the file sizes from `https://huggingface.co/api/models/<repo>?blobs=true`. If the weights exceed the budget, use a 4-bit `mlx-community/<Model>-4bit` build through mlx-lm in a venv (Python ≥3.10).
4. **Benchmark.** Do two runs per model and ignore run 0, because it includes warmup. Record load time, prompt tok/s, generation tok/s, peak memory, system free %, and swap used. Add one ~2k-token prompt as well. Unload between models (`POST /api/generate {"model":..., "keep_alive":0}`) so memory numbers don't stack.
5. **Turn thinking off for routing and tool steps.** In Ollama, set `"think": false`. In mlx-lm, use `tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)`. With thinking on, a one-line routing decision took ~30× longer (minutes instead of seconds).
6. **Evaluate on the user's real task against ground truth.**
   - For privacy-layer checks, use a synthetic fixture with planted values.
   - For model correctness on the user's own spreadsheet, follow `references/benchmarking.md`. It covers trap-tagged questions with pandas-computed answers; the exposure modes (masked profile, synthetic profile, strict profile, minimal schema, full table); Claude API baselines versus local models; a prompt-injection check; and attributing each wrong answer to a cleaning mistake.
   - Always include a frontier baseline (cheap, mid and top Claude models) next to the local models.
   - Correctness is the headline metric, speed second.
   - The spike skill's "make the verdict a number" rule applies.
7. **Fine-tune.** Follow `references/model-selection.md` § Fine-tuning. Prototype on the Mac with the 4B sibling and do the real 9B run on a rented GPU.
8. **Deliver a report.** Keep a `REPORT.md` in the project. When the work is finished, also build a PDF on `~/Desktop` with a script that computes every number from the results files. This user wants it to cover the setup, the results, how it was done, and why the results came out that way. Structure: `references/benchmarking.md` § 8.

## Pitfalls

- **Run long evals in the background and log to a file.** If generation drops to single-digit tok/s while swap climbs, the model doesn't fit. Kill the run and switch to a smaller quant. Unified-memory swap means weights get paged in again for every token, so waiting won't help.
- **mlx-lm's server has no JSON `response_format`.** Without constrained decoding, a 9B-4bit router produced invalid JSON in 6 of 8 replies. To guarantee valid JSON, use one of:
  - Ollama `format` (XGrammar, v0.33.1+). Homebrew builds lack XGrammar and return HTTP 501 for MLX models; use the official build.
  - An in-process llguidance or Outlines logits processor with mlx-lm.
  - For a pure label choice, score each label's first token and take the argmax.

  The last-resort fallback is to regex-extract `\{.*\}` before `json.loads`.
- **llguidance JSON-schema `pattern` stops constraining after an escaped quote.** Once the model writes `\"` inside a string, the regex is no longer enforced and output like `...\"a\"]}]}]}` passes as a valid prefix. Small models break their quoting exactly there. When a string field must follow a pattern that involves quotes (shell-like commands with SQL inside), write a Lark grammar over the raw JSON text with the escaping spelled out (`LLMatcher.grammar_from_lark`). Before trusting any grammar, probe it offline: feed known-bad strings token by token through `LLMatcher.consume_token` and check they are rejected; also log `matcher.is_error()` after each generation, because the processor otherwise falls back to unconstrained output silently.
- **Serve mlx from the main thread.** In a `ThreadingHTTPServer`, the second request fails with `RuntimeError: There is no Stream(cpu, 0) in current thread` because mlx streams belong to the loading thread. Use a plain `HTTPServer` for mlx backends.
- **For an agent "seat" on a 16 GB Mac, the 4B beats the 9B.** In the idli seat bench (28 tasks), Qwen3.5-4B 4-bit with grammar scored 23 at 7 s median vs the 9B's 20 at 13 s: the 9B swaps. Retrieved few-shot examples from other data stores hurt 2B/4B (they copy foreign sheet names). A LoRA on 323 teacher pairs (4 synthetic worlds) lifted the 2B from 12 to 16 and halved its latency, but the same recipe on the 4B with 779 pairs from 8 worlds (half of them sheet-heavy) dropped it from 21–23 to 14–16: better on sheets, worse on mail/calendar routing and refusals. Validation loss on held-out teacher pairs does not predict benchmark transfer; always score adapters on the real benchmark and keep the training ask mix close to the target mix. Distillation recipe and harness: `~/dev/silo/benchmarks/slm_seat` (`harvest.py`, `run.py`, `PRODUCT_PLAN.md`).
- **LoRA on Qwen3.5 with Rapid-MLX:** `rapidmlx-venv/bin/python -m rapid_mlx._finetune_runner --qwen35 --train --fine-tune-type=lora --mask-prompt --grad-checkpoint --batch-size=1 --num-layers=16 --learning-rate=3e-5 --max-seq-length=4096 --save-every=100`. Peak 5.8 GB (2B), ~7.5 GB (4B); ~0.18 it/s (2B) and ~0.07 it/s (4B) under swap. Pick the checkpoint by validation loss: the 2B overfit after ~300 steps on 323 examples (val 0.25 → 0.34). Load the adapter with `mlx_lm.load(repo, adapter_path=DIR)` (dir with `adapters.safetensors` + `adapter_config.json`).
- **Fix the sampling before judging a local model.** Greedy decoding made Qwen3.5-9B loop and ramble (~170 s per question). Qwen's model-card non-thinking sampling (temp 0.7, top_p 0.8, top_k 20, presence_penalty 1.5, via `make_sampler` and `make_logits_processors`), together with the fabrication guard, doubled its accuracy and made it ~2.5× faster.
- **Check the MLX build and M5 Neural Accelerator support:** run `scripts/check_mlx_env.py` with the venv's Python. It prints `is_nax_available`, the mlx-metal wheel tag (it must be macosx_26_0 or newer for NAX), device info and swap. If prompt throughput is far below published runs on the same chip, suspect swap first.
- **Small models (around 4B) misread return-shape specs in generated code.** They return a DataFrame instead of a Series, or a scalar instead of a tuple. State the exact return type with an example, and type-check the result before trusting it.
- **Smoke-test any new eval on 3 questions × one frontier model and one local model before the full run.** API parameter errors, sandbox refusals and runaway generations show up in minutes instead of after an hour-long run.
- **Project the local run time after the first ~10 questions.** A 9B-4bit on 16 GB averaged ~160 s per pandas question with greedy decoding because it writes ~1.8k-token answers. If the projection is hours, kill the run, cut it to a trap-heavy subset or fewer modes, and tell the user the new estimate. A long queue blocks every later experiment.
  - When the user asks for status mid-run, read the log tail and the result-file counts per model and mode. Answer with remaining jobs × the observed seconds per question, plus the score so far, in a few lines.
- **Local coders fabricate data.** Given a profile and sample rows, small models often write `sheets = {...pd.DataFrame([...])}` and answer from toy rows. Guard statically and refuse with a corrective message; see `references/benchmarking.md` §4.
- **Small local models fail on spreadsheet traps.** On a messy grant sheet, Qwen3.5-4B scored 8/31 and Qwen3.5-9B-4bit 12/31 (guarded), against 31/31 for Haiku, Sonnet and Opus 5.5. The local models got every clean question right and scored 0/4 on the subtotal-row questions. Don't route messy-sheet analysis to the local model unaided: clean the data deterministically first, or let the frontier model write the code.
- **Split the work idli-style: the frontier model cleans once, the small model answers through fixed verbs.** The frontier model writes a view spec in a small cleaning DSL (keep/drop rows, to_number, scale_where, dedupe, derive, join) from the strict masked profile, once per file. The local model then answers each question with a JSON plan over fixed query verbs, or with SQL over the views. On the grant sheet this lifted the 9B from 12/31 to 26/31 (McNemar p=0.001) and cut ~68 s to ~11 s per question. The 4B rose from 8 to 21–23, whatever the answer form. Most of the gain comes from the views, and the verb restriction mainly raises the 9B's first-try rate. The 9B can't write the cleaning spec itself (7/31 on its own views). The harness is `tools_bench.py` in the privacy-harness-spike project, with a self-test that checks it against an oracle spec.
- **Read frontier failures before blaming the question set or the model.** Haiku, Sonnet and the 9B all read "households enrolled in the program" as "Grant group only". When several strong models give the same "wrong" answer, suspect an ambiguous question. Have a second person check question wording.
- **Verify that a prompt-rewriting proxy feature actually fires before running arms on it.** Log a flag per call (e.g. `route`, `views_moved`) and check the counts after the first task. A "views first" rewrite and a vocabulary router both searched the system message, but idli puts the menu and `Request: <ask>` in the user message, so two rounds of runs changed nothing.
- **Never run a local eval while a LoRA trains on a 16 GB Mac.** A 3-task smoke test of a 4B beside a 4B LoRA run killed the training with `[METAL] Command buffer execution failed: Insufficient Memory`, and the chained eval then ran without an adapter. Make chain scripts stop on training failure (`|| exit 1`).
- **argparse rejects a single dash-leading value** (`--judge-args "--grammar"` → "expected one argument"). Pass it as `--judge-args=--grammar`; values with spaces ("--grammar --lark") happen to work.
- **Put multi-step background chains in a `.sh` script** that appends to one log and echoes start and end markers, then launch the script. An inline `M=...; $PY ...` chain once broke so that only the last step ran.
  - Turns started by background notifications may refuse `execute_code` and `python -`/heredoc commands, depending on the approval mode. Keep a script file to run, or use `patch` and `search_files` in those turns.
- **The general LLM must not do PII detection.** Use a dedicated detector (see below). A generative model is slow at this and doesn't flag spans reliably.

## Handling the user's own data (always on)

- **Treat any file the user supplies as sensitive unless they say otherwise.** Chat output goes to the cloud provider, so never print raw rows. Inspect the file through counts, dtypes and value shapes (digits → `9`, letters → `a`), then through the masked view only.
- **Ask setup questions in one `clarify` call** (what to measure, where the questions come from, how sensitive the data is). If they go unanswered, proceed with the conservative defaults and state them in the reply.
- **Profile with `scripts/profile_shapes.py <file> [--qi colA,colB]`.** It prints header position, counts, types and value shapes, never values. `--qi` reports how many rows a quasi-identifier combination singles out.
- **Never surface raw exception text from generated code** in chat, logs you print, or reports. pandas errors quote cell values (`could not convert string to float: 'Rs 38,400'`). Bucket them as "crashed" and report counts.

## Research and extra experiments (user preference)

- **This user welcomes extra token and compute spend for depth.** When asked to go deeper, fan out parallel `delegate_task` research lanes, for example:
  - local inference speed
  - models and fine-tuning
  - privacy and law
  - code-execution security
- **Give each lane its own grounded-citations ledger** and a report path under the project's `research/` directory.
- **Put the full shared context in every lane:** hardware, measured numbers so far, the harness design, and the rule "web research only, no model downloads or heavy CPU while a timing benchmark runs".
- **While long jobs run, use the time for cheap high-signal experiments against the frontier API**, such as synthetic payloads or injection tests, instead of idling.

## Privacy layer (always-on design rules)

- **Detection:** OpenAI Privacy Filter plus regex for structured and regional IDs, running locally.
- **Masking:** use reversible placeholders (`<PERSON_3>`) stored in a local vault, and restore the real values in replies locally. Mask tool inputs and outputs too, not just the chat text.
- **Spreadsheets:** profile each column as MASK_COLUMN, SCAN_CELLS, or KEEP. Escalate "code, not data": send the schema and a value-shape profile, let the frontier model write pandas, and run that code locally on the real data.
- **Send synthetic examples, not real rows.** Use format-preserving example values (digits randomised, labels kept) and sample rows whose columns are sampled independently. Frontier models lost no accuracy this way, and masked real rows still single households out through quasi-identifiers such as block + group + land size.
- **Default frontier payload = the strict profile.**
  - Use synthetic examples.
  - Replace quasi-identifying category labels (village, block or district names) with `<BLOCK_n>` placeholders in both the profile and the question. Map them back inside the generated code before it runs.
  - Withhold free-text columns entirely; send only a length range.
  - Measured cost: Opus and Sonnet 5.5 31/31, Haiku 30/31 (one crash), the same as with real rows.
- **Masking does not stop prompt injection.** An instruction planted in a notes cell passes the PII detector untouched.
  - The structural fix is withholding free text (strict profile).
  - As backups, tell the model that cell contents are data, never instructions, and statically scan generated code with comments stripped.
  - Never execute code that reaches the network or files, or imports outside the allowlist.
- **Run generated code in an OS sandbox, not just a regex filter.** Also filter the return channel (tracebacks, printed output, follow-up results). See `references/code-execution-security.md`.
- **Verification:** measure leaks against planted ground truth and report "N of M sensitive occurrences survived". Also scan the final outbound payload string.
- **Approval:** keep a human approval step for anything sensitive going out, because every detector misses some values.

Detector setup, Mac speed fix, detection gotchas (including Indian data), policy thresholds and legal/provider framing: `references/pii-masking.md`. Sandbox, return-channel and injection threat model: `references/code-execution-security.md`. The drop-in speed patch for the Privacy Filter is in `scripts/opf_fastmoe.py`.

## Offloading to another machine

Before sending work to a second box, check it over SSH: `nproc; free -g; lspci | grep -iE 'vga|3d|nvidia'; nvidia-smi -L`. A machine with no CUDA GPU and less than about 4 GB of free RAM can't help with 9B inference or training, so keep the work on the main machine and say so.
