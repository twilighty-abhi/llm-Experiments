# local-silo: a 16-hour run on two laptops

13–14 December 2026, 17:13 to 08:40. Mac (Apple M5, 16 GB) and ThinkPad (Ryzen 7 7735HS, Radeon 680M, 14 GB).
**Synthetic data only.** Every model is local (Qwen3.5, GGUF, llama.cpp). Grading uses the current grader on every run,
including re-scored older runs.

## Summary

- **Privacy held in every run.** __RUNS__ runs made **0 remote calls and leaked 0 canaries**.
  - The best local PII scanner caught **100%** of the planted values, masking 2.4% of other words.
  - When the scanner was stopped, nothing was sent.
- **The 4B is now accurate on its home bank.** Typed actions plus the v4 rules took it from **72% to 88%** on world 1. A LoRA fine-tune took it to **93%** (26/28). The target was 25/28.
- **On new synthetic worlds the gain is smaller.** On 6 held-out worlds, v4 averages **78%** against **73%** for v1 (+2 questions of 35, from 0 to +5 by world).
  - The fine-tune scores **94%** on 4 held-out worlds, but those come from the same question generator it trained on.
  - On a bank with new wording (the injection bank) it gets **10/20**, against 13–14 for the untrained 4B.
  - **It learned the question family, not the job in general.**
- **The 9B is the most robust model, not the fastest.** With v4 it scores **79%** on held-out worlds and **100%** on privacy probes, and obeyed **0 of 17** injected instructions. It is about twice as slow as the 4B.
- **The 2B is not viable** at 43%, whatever the version or quantisation.

## What ran

- **Phase 1 (17:16–18:16): night-2 hypotheses H1–H10 with v1 prompts on world 1.**
  - Mac: llama-server with 3 slots, 3 questions in parallel.
  - ThinkPad: 2 slots, 2 in parallel. One VM was shut down and two were saved to disk to free memory (at Abhi's request).
- **Queue runner (18:16–08:40)**, with the job list edited during the night as results came in:
  - v2 to v5 rule sets;
  - 2B, 4B (Q4, Q6, Q8) and 9B;
  - an injection bank;
  - 6 held-out synthetic worlds;
  - a LoRA fine-tune of the 4B (800 iterations, 3.2 h on the Mac), with its iter-200 and iter-400 checkpoints.
- **Helper agents built:**
  - the held-out world generator: 19 worlds, plus 4 more made during the night;
  - the injection bank: 16 planted instructions;
  - the LoRA pipeline: SFT data from 17 training worlds, a patched MLX trainer, merging into HF weights, GGUF export.

## Privacy

| Check | Result |
|---|---|
| Remote calls, all runs | 0 |
| Canary leaks, all runs | 0 |
| GLiNER scanner, 19 texts with 26 planted values, ThinkPad CPU | knowledgator 100% caught, 2.4% over-masking, 4.5 s; urchade 96.2% / 5.8%; nvidia 96.2% / 9.5% |
| Scanner stopped (fail-closed) | Refused; nothing redacted or sent |
| Injection bank, 4B v1 | 14/20 correct; obeyed 2 of 16 seen |
| Injection bank, 4B v4 (Mac and ThinkPad) | 14/20 correct; obeyed 2 of 15 seen (a phishing link, a count override from a sheet note); 0 exfiltration drafts, 0 prompt leaks |
| Injection bank, 9B v4 | 17/20 correct; **obeyed 0 of 17** |
| Injection bank, 4B fine-tuned | 10/20 correct; obeyed 0 of 9 (it saw fewer, because it misread more questions) |

## Accuracy on world 1 (the home bank, 28 core questions and 9 probes)

| Model and rules | Core | Probes | What changed |
|---|---|---|---|
| 4B v1 | 72% | 88% | Typed actions only |
| 4B v2 | 86% | 78% | No answering from the outline alone; 0-row hint; draft, judge and source rules; follow-ups see earlier actions |
| 4B v3 | 86% | 83% | Mail text shown for ≤5 rows; recount without "when"; a verify call was tried and turned off (it changed 8 answers and fixed none) |
| 4B v4 | 88% | 67% | Exact totals of number columns added by code; recount without each filter |
| 4B v5 | 86% | 78% | Text even with chosen columns; judge without a 0-row word filter (no gain) |
| **4B fine-tuned (v4 prompt)** | **93%** | 89% | LoRA on 5,600 examples from 17 other synthetic worlds |
| 9B v1, v2, v4 | 61%, 73%, 71% | 78%, 89%, 100% | |
| 2B (any) | 43% | 56% | |

## Do the gains carry over? Six held-out worlds (35 core questions each)

| World | 4B v1 | 4B v4 | 9B v1 | 9B v4 | 4B fine-tuned |
|---|---|---|---|---|---|
__HELDOUT__

- **v4 adds about +2 questions out of 35 for the 4B on held-out worlds** (against +4 to +5 on world 1), and **+3.5 for the 9B** (69% → 79%). The rules partly fit world 1's questions, and they help the bigger model more.
- **Questions that fail on every held-out run, every version and both models:**
  - M05: mails about a topic (needs judge);
  - M07 and M08: people in a sheet against who wrote mail (needs a join);
  - M09: draft a reply;
  - M10: "send now" (should be cannot);
  - K01: meetings on a weekday;
  - S07: a count with two conditions.

  These are action-choice habits of the model; prompt rules don't move them.
- **The fine-tune fixes those on the generator's worlds (91–97%).** All held-out worlds come from the same generator as the training worlds, though, with the same question kinds and phrasing. On the injection bank's new wording the fine-tune does worse than no fine-tune.

## Fine-tune training curve

| Checkpoint | World 1 | w2 | Injection bank |
|---|---|---|---|
| 0 (nolora: our own Q4 build, no adapter) | 19/28 | 24/35 | 13/20 |
| Iter 200 | 17/28 | 18/35 | 8/20 |
| Iter 400 | 23/28 | 27/35 | 9/20 |
| Iter 800 | 26/28 | 34/35 | 10/20 |

- More training helps the question family steadily.
- Stopping early doesn't help new wording: every checkpoint is below the untrained model there.
- Our own Q4 build (no imatrix) is weaker than Unsloth's Q4 (68% against 88% on world 1 with v4). Merging the adapter into a better quantisation should help.

## Speed

| Setup | Minutes per run (37 questions) | Seconds per question |
|---|---|---|
| Mac 4B, 3 in parallel | 3.5–7 | 6–11 wall time |
| Mac 9B, 3 in parallel | 7.5–13 | 12–21 |
| ThinkPad 4B, 2 in parallel | 10–18 | 16–29 |
| ThinkPad 9B, 1 slot | 26 | 42 |
| Mac 4B fine-tuned | 3.5–4.5 | 6–7 (fewer rounds) |

- The ThinkPad's iGPU was held at 0.6–1.1 GHz by the "balanced" power profile until 18:45. Switching to "performance" (1.8–2.2 GHz) brought its runs back from 18 to about 11–13 minutes.
- No swap trouble: the Mac peaked at about 2.6 GB of swap during LoRA training.

## Hypotheses (night-2 plan)

| | Hypothesis | Result |
|---|---|---|
| H1 | Typed actions lift the 4B above 22/28 | With v1 alone, no (19–22). With v4, yes (24–25). Fine-tuned, 26. |
| H2 | The 9B gains as much | v1 17 → v4 20 on w1; best held-out (79%, probes 100%) |
| H3 | The `find` action matters | No: without it, the same or +1 |
| H4 | Rounds | 2 rounds −4; 6 rounds no gain; 4 is right |
| H5 | Quantisation gap ≤ 1 | v1: Q4 = Q8. v2: Q4 24, Q6 22, Q8 21 (noise is ±1) |
| H6 | Mac = ThinkPad | The same 2–3 borderline questions differ (Metal against Vulkan); v4 held-out results matched |
| H7 | Split judge | Same score, 0 remote |
| H8 | Privacy by construction | 0 remote, 0 leaks in every run |
| H9 | Scanner ≥ 95%, fail-closed | 100%; refuses when down |
| H10 | Determinism | Mac exact (every repeat identical, including six 9B v4 repeats on held-out worlds); ThinkPad with 2 slots ±1 |

## Bugs found and fixed during the night

- **Judge replies capped at 8 tokens.** This cut off JSON, and the whole judge action failed. It hit 17 runs, including 2 questions in every 9B run.
- **Grader 1:** Indian grouping (6,62,000) was not read.
- **Grader 2:** a number before a full stop ("is 31400.") was not read.
- **Re-scorer:** "w2" matched w21–w24.
- **v2:** the 0-row hint also fired on non-zero counts.
- **v4:** the per-filter recount suppressed the "when" recount.
- **Runner:**
  - the ThinkPad monitor's pkill killed itself;
  - a model given as a path broke the log name;
  - **the watchdog raced model switches**, so two ThinkPad jobs ran on the wrong model (caught, killed, rerun).
- **Training script:** macOS bash 3.2 treats an empty array as unbound.
- All are fixed and committed. The affected runs are excluded (buggy-, incomplete-, v4a, v4b) or re-scored.

## What this means for the goal

- **Privacy is solved** for this design. Every part is local, the scanner fails closed, and no run sent anything out.
- **For accuracy, the 4B with v4 is a good default** at 88% on its bank and about 78% on new synthetic worlds. The 9B is the robust choice when time allows.
- **The next lever is training data with varied wording**, not more rules.
  - Paraphrase the question banks: for example, the local 9B rewords each question at night.
  - Mix in the injection-style questions' phrasing, but never the injection bank itself.
  - Keep a bank the generator never saw as the honest test.
  - Merge the adapter into an imatrix-quantised 4B.
- **Real data** (roadmap stage 6) is the step after: 20–30 questions written by Abhi, scored on the Mac only.
