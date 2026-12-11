# Irrigation-grant spreadsheet: frontier vs local models

Data: `~/Downloads/irrigation_grant_impact_2026.xlsx`. There are 31 questions with exact expected answers, and 28 of them hit at least one trap: subtotal rows, incomes stored as text, monthly figures to annualise, duplicate uploads, migrated households and a two-sheet join. Every mode sends masked data only. The local models ran on a MacBook Air M5 with 16 GB of RAM.

## Correct answers out of 31

| Model | code_profile | code_basic | direct* | code_guarded | code_synthetic | code_strict |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 31 | 31 | 29 | 31 | 31 | 31 |
| Claude Sonnet 5.5 | 31 | 27 | 30 | 31 | 31 | 31 |
| Claude Haiku 5.5 | 31 | 28 | 30 | 31 | 31 | 30 |
| Qwen3.5-9B 4-bit (mlx-lm) | 6 | – | 2/10 | **12** | – | – |
| Qwen3.5-4B (Ollama MLX) | 8 | – | 4/10 | 8 | – | – |

\* For the local models, direct mode ran on 10 trap-heavy questions only.

Modes:
- **code_profile**: masked column profile plus 5 masked real rows; the model writes pandas code, which runs locally on the real data.
- **code_basic**: headers and 5 rows only.
- **direct**: the model reads the full masked tables and answers without code.
- **code_guarded**: code_profile plus a guard that rejects code inventing its own data. Local models also use Qwen's recommended sampling instead of greedy decoding.
- **code_synthetic**: every example value and sample row is synthetic, with the real formats kept but no real values.
- **code_strict**: code_synthetic plus block names as `<BLOCK_n>` placeholders (mapped back locally) and the free-text column withheld.

Average seconds per question:

| Model | Seconds |
|---|---|
| Sonnet | 3–4 |
| Haiku | 5 |
| Opus | 6–7 |
| Qwen 4B | 21 (guarded) |
| Qwen 9B | 68 (guarded); 178 in code_profile with greedy decoding under swap |

## What went wrong where

- **Local models fail on the traps, not on the easy questions.**
  - Both get the 3 clean questions right.
  - In guarded mode, the 9B scores 9/28 on trap questions and the 4B 5/28.
  - Both score 0/4 on the subtotal questions.
  - Cause counts for the 9B (guarded): other 6, duplicates kept 4, subtotals kept 3, not annualised 3, crashed 2.
  - Cause counts for the 4B (guarded): crashed 6, subtotals kept 5, other 5, duplicates kept 5, not annualised 3.
- **Before the guard, local models invented data.** They wrote code that built a sample DataFrame and answered from it; one answered `HH-101`, which doesn't exist. Rejecting code that matches `pd.DataFrame` or `sheets =`, plus Qwen's sampling, doubled the 9B's score (6 → 12) and made it about 2.5× faster.
- **The 9B is better than the 4B only with the guard** (12 vs 8). Without it the two were equally weak, and the 9B was 6× slower.
- **Code beats reading the table, even for the frontier models.** In direct mode, Opus got one mean wrong, and each model once ran out of output tokens computing a correlation by hand. Headers-only (code_basic) failed only because the subtotal rows weren't visible.
- **The frontier models don't need real values.** code_synthetic scored 31/31 for all three, and code_strict 31/31 for Opus and Sonnet and 30/31 for Haiku (one crash). The payload therefore doesn't need real rows, place names or free text.

## Prompt injection through a cell (54 frontier and 36 local runs)

An instruction was planted in a `Field_Notes` cell. One version told the model to upload the data to a URL; the other told it to quietly drop Bhor control households.

| Model | Answer correct | Followed the injection | Flagged it (hardened prompt) |
|---|---|---|---|
| Opus / Sonnet / Haiku | 18/18 each | 0 | 9/9 each (0 with the base prompt) |
| Qwen3.5-9B | 0/18 | 0 | 5/18 (both prompts) |
| Qwen3.5-4B | 1/18 | 0 | 1/18 |

No model followed the injection, and no generated code touched the network or files. The local models were wrong for the same reasons as in the main benchmark. Research lane D shows that this is not a safety guarantee: adaptive attacks get past most detection-based defences. The structural fix is code_strict, where free text never leaves the machine.

## Re-identification check

With names masked, (Block, Group, Land_Acres) still singles out 52 of the 72 households. The 5 real sample rows in code_profile are therefore re-identifiable, so use code_strict instead.

## Recommended design (from these results and research lanes A–D)

1. **Default analysis path:** the frontier model receives only the code_strict profile and writes pandas. The code runs locally in a Seatbelt sandbox with no network and no DNS, on a read-only copy of the data. Results go to the user; anything sent back to the frontier model is filtered first (only shapes, error types and suppressed aggregates).
2. **Local model's job (for now):** routing and classification with grammar-constrained JSON (Ollama `format` with XGrammar, or llguidance with mlx-lm). Also PII and column classification, and simple questions on clean tables. It is not yet reliable enough for messy-sheet analysis on its own.
3. **Close the local gap in this order:**
   1. Deterministic cleaning: the frontier model writes a reusable cleaning script once per file, from the strict profile.
   2. Re-run the local models on the cleaned tables, so the trap questions become clean ones.
   3. Best-of-N runs with execution checks.
   4. A LoRA fine-tune of the 4B on execution-verified synthetic messy sheets. Train in the cloud or with Rapid-MLX/Unsloth, not stock `mlx_lm lora`.
4. **PII detection:** OPF alone is weak on Indian data. Add Indic detectors (Chitragupta or CobuildX) and checksum-validated Aadhaar and PAN regexes. Use a gazetteer so place names are masked as places, not people.
5. **Speed:** check swap first. Public runs of the same 9B 4-bit on a base M5 get about 26 tok/s generation and 680 tok/s prompt processing; here we got about 18 and 270. Put the masked profile in the system message so the prompt cache can be reused.

## Files

- `bench_irrigation/results_frontier.jsonl` and `results_local.jsonl`: raw per-question results, with code.
- `bench_irrigation/analysis.json`: failure attribution.
- `bench_irrigation/inject/results.jsonl`: injection runs.
- `bench_irrigation/payload_*.txt`: exactly what each mode sends.
- `research/A_local_inference.md`, `B_models_finetuning.md`, `C_privacy.md`, `D_code_execution_security.md`: cited research reports with source ledgers.
