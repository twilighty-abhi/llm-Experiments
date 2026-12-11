# Design note: an O(100) NGO-sheet benchmark for "small model + harness"

Status: proposal, 10 Dec 2026. It builds on the irrigation-sheet experiments in `bench_irrigation/` and `tools_bench.py`.

## The question it should answer

For real social-sector data, **which work can a ~9B local model do reliably inside a harness, and which work needs a frontier model**? The benchmark should also show how much the harness design (tools, views, menus) moves that line.

## What the irrigation pilot already shows (1 workbook, 31 questions)

| Who builds the clean views | Who answers | How | Correct | s / question |
|---|---|---|---|---|
| nobody (raw sheets) | Qwen3.5-9B 4-bit | free pandas (guarded) | 12/31 | ~68 |
| frontier, once (strict masked profile) | Qwen3.5-9B 4-bit | free pandas over views | 20/31 | ~19 |
| frontier, once | Qwen3.5-9B 4-bit | DuckDB SQL | 25/31 | ~10 |
| frontier, once | Qwen3.5-9B 4-bit | fixed query verbs (JSON) | **26/31** (24 first try) | ~11 |
| Qwen3.5-9B itself | Qwen3.5-9B 4-bit | fixed query verbs | 7/31 | ~14 |
| nobody | Qwen3.5-4B | free pandas | 8/31 | ~21–28 |
| frontier, once | Qwen3.5-4B | pandas / SQL / verbs | 23 / 22 / 21 | 3–12 |
| frontier | Claude Haiku / Sonnet / Opus 5.5 | any of the above | 30–31/31 | 1–7 |

The pilot's lesson is that the expensive judgement, **cleaning a messy sheet into views**, happens once per file. That step needs the frontier model; the 9B wrote wrong cleaning specs. The per-question step (choosing filters, groups and aggregates over clean views) is within the 9B's reach once its outputs are restricted to fixed verbs. This is the same split idli uses: Sandbox Claude writes the views and definitions; the 9B fills in the values.

## Benchmark unit: a "sheet pack" contributed by a participant

Each pack contains:

1. **The file:** xlsx, csv or a Google Sheet export, as it is really used, mess included.
2. **5–15 questions** the contributor actually asks of this data, in their own words, plus 2–3 from a fixed template list (counts, group means, change over time, top-N, share/percentage).
3. **Answers**, written as a checking program (SQL or pandas) by us together with the contributor. The program is the ground truth, not a number typed by hand.
4. **Data card:** sector, whose data it is, consent scope, which columns are personal, and whether a synthetic twin may be published.

Target: about 100 packs × ~10 questions ≈ 1,000 questions, from at least 15 organisations, so no single NGO's format dominates.

## Taxonomy tags (each question gets one or more)

- **Data traps:** subtotal/total rows · numbers stored as text · mixed units (monthly/annual, acres/hectares, lakh/crore) · duplicates · attrition and status filters · multiple tables on one tab · merged headers · dates in mixed formats · free-text categories needing normalisation · joins across tabs or files.
- **Ask kind** (idli's chips): lookup · aggregate · comparison or change · judgement (needs reading free text) · workflow (multi-step).
- **Language:** English, Hindi, Marathi, romanised or mixed, for both questions and cell values.

## Arms to compare (same questions, same scorer)

| Arm | View builder | Answerer | Answer form |
|---|---|---|---|
| A0 | none | 9B | free pandas on raw sheets |
| A1 | frontier, once per file, from the strict masked profile | 9B | fixed verbs (JSON plan) |
| A2 | frontier, once per file | 9B | SQL over views |
| A3 | 9B | 9B | fixed verbs |
| A4 | frontier, once per file | 9B, fine-tuned on synthetic packs | fixed verbs |
| F | frontier | frontier | strict profile + code (ceiling) |

Also record the 4B and one other ≤10B family (e.g. Granite or Gemma) as controls.

## Metrics

- **Correct** (exact match with tolerance), first-try correct, and correct after one repair round.
- **Breakdowns:** by trap tag, ask kind and language.
- **Cost:** latency per question and per file (view building counted separately), and frontier tokens per file.
- **Privacy:** what crossed the line (bytes, and any real values found in outbound payloads by an automated leak check); re-identification risk of the profile (k-anonymity on the quasi-identifiers).
- **Struggle signals:** repair rounds and refusals, so the harness can learn when to escalate.

## Rules that keep it rigorous

- **Held-out split:** freeze 30% of packs (questions and answers) before any prompt or verb tuning. Report only on those. Question writers never see model outputs.
- **Two-person check on every answer program;** ambiguous questions are rewritten or dropped. The pilot's E1 ("households enrolled in the program") was read as "Grant group only" by Haiku, Sonnet and the 9B, so it is ambiguous, not wrong.
- **Paired tests** (McNemar) between arms on the same questions; per-tag confidence intervals.
- **Real data stays with the contributor's machine or ours, encrypted.** Only masked profiles go to frontier APIs, under API terms with zero retention where possible. Publish synthetic twins and the harness, not the sheets.

## The open question: the core verb set

Candidate core verbs, from the pilot:

- **Cleaning (once per file):** keep/drop rows by condition, to_number, scale_where (unit conversion with a flag), dedupe, derive, rename, join.
- **Questions (per ask):** filter, group_by, count / nunique / sum / mean / median / min / max / mode / corr / argmax, pick max/min, arithmetic over step results.

Missing for real NGO data:

- date parsing and bucketing (month, quarter, financial year);
- text normalisation (village-name variants, Hindi/English);
- multi-table tabs;
- percent-of-group and change-over-time shortcuts;
- top-N;
- a judge verb over free text (idli's `judge`).

The benchmark tells us when the verb set is "expressive enough": when the gap between A1 and F stops shrinking as verbs are added.
