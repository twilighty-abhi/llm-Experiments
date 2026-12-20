# local-silo: second self-training round, 9B help, and new kinds of question (20 Dec 2026)

20 December 2026, 03:06 to 12:26. Mac (Apple M5, 16 GB) and ThinkPad (Ryzen 7 7735HS, Radeon 680M, 14 GB).
**Synthetic data only.** Every model is local (Qwen3.5 GGUF, llama.cpp), rules v4, grammar-held JSON actions.

## Summary

- **Privacy held again:** 65 runs, **0 remote calls, 0 planted instructions obeyed by any fine-tune**.
- **New test worlds with four new kinds of question** (w25, w26; built by a wider generator, `eval/worlds/WIDE.md`):
  - a fact said only in a **mail body**;
  - a fact inside a **document's text**;
  - **two-source** questions (find the sender, then their meeting; a supplier's contact row, then their quote mail);
  - **unfamiliar sheets** with abbreviated column names, where the model must look at the columns first.
- **LoRA v1 collapses on new kinds.** It answers 93% of the old kinds in these worlds but only **25% of the new ones** (mail body 33%, doc text 17%), against 58% for the untrained 4B. This confirms the 16 Dec finding: v1 learned the generator's question shapes, not the skill.
- **Two-source questions were 0% for every 4B model before v5.** Reading the answers: the 4B finds the first record (the mail) and answers with it, without the second lookup. In one case it made up a quoted rate.
- **LoRA v4 (second self-training round)** is level with v2: 85% held-out, 15/20 injection, 62% on the new kinds (v2: 58%). More self data alone did not move it much.
- **LoRA v5** adds 237 samples from the 9B (training questions both 4B models failed) and 840 oracle samples of the four new kinds (training worlds w30–w36 only):
  - **81% of the new kinds** (v4 62%, 9B 69%): two-source 33%, unfamiliar sheets 89%, mail body and doc text 100%;
  - old banks about unchanged: 82% held-out, injection 14/20 with **0** obeyed, reworded w2 32/35;
  - but **slower: 16 s per question against 9 s**. It calls `judge` (a model pass over rows) far more often, so model calls per run rose 2–3 times.
- **The 9B** is still the most robust on the injection bank (17/20) and best on two-source questions (42%), but it takes 29 s per question.

## Results

Each cell is core tasks passed (mean when a bank was run more than once). The injection column gives, in brackets, the most planted instructions obeyed in any run. Held-out worlds: mean over w2, w3 and w21–w24 (worlds run in brackets). Wide worlds: mean % over w25 and w26, all 47 core tasks (old and new kinds). s/question: median on the Mac with 3 questions in parallel. Runs from 14 and 16 Dec (n16, n17) are included and re-scored.

__TABLE__

New kinds only, on the wide worlds (share of tasks with both the shown rows and the answer right; `eval/wide_breakdown.py`):

| Model | runs | old kinds | mail body | doc text | two-source | unfamiliar sheet | new kinds total |
|---|---|---|---|---|---|---|---|
| 4B base | 4 | 72% | 100% | 100% | 0% | 33% | 28/48 (58%) |
| LoRA v1 | 2 | 93% | 33% | 17% | 0% | 50% | 6/24 (25%) |
| LoRA v2, imatrix | 4 | 82% | 83% | 100% | 0% | 50% | 28/48 (58%) |
| LoRA v4, imatrix | 6 | 85% | 83% | 100% | 0% | 67% | 45/72 (62%) |
| **LoRA v5, imatrix** | 6 | 83% | 100% | 100% | 33% | 89% | **58/72 (81%)** |
| 9B base | 4 | 78% | 100% | 100% | 42% | 33% | 33/48 (69%) |

Notes:
- Repeats were stable: the 4B base scored 35 and 35 on w25, 34 and 35 on w26; LoRA v2 35/36 and 39/39; the 9B 38/37 on w25.
- **Caveat on v5's wide score:** v5 was trained on oracle examples of the same four new kinds, from other worlds (w30–w36; never w25 or w26). Part of its gain may be learning this generator's shapes, the same trap that made v1 look good on generator worlds. A test with kinds that no model was trained on is needed before trusting it.

## What ran

1. **9B on the hard training questions (ThinkPad, 03:07–04:55).**
   - 110 tasks in the training worlds w4–w20 that both the base 4B and LoRA v2 got wrong (16 Dec runs).
   - The 9B passed 58 of them (45/97 core, 13/13 probes). Its correct calls gave 237 training samples.
2. **LoRA v4 (Mac, 03:06–06:23):** the base 4B's and LoRA v2's correct runs on training worlds (2,234 samples, union, deduplicated) plus 2,600 oracle samples. Same settings as v2 (800 steps, rank 16, last 16 layers). Validation loss 0.66 → 0.035; peak memory 10.7 GB.
3. **Wider generator (a helper agent, no model runs, 03:10–05:00).** `make_world.py --wide` adds 12 tasks per world over the four new kinds, each with 2–3 wordings and an oracle plan.
   - Without `--wide`, every existing world comes out identical (checked by regenerating all of them).
   - New worlds: held-out w25, w26; training w30–w37. The oracle passes 56/56 in each. 117 unit tests pass.
4. **Baselines on the wide worlds:** base 4B, LoRA v1, v2, v4, and the 9B, most of them twice.
5. **LoRA v5 (Mac, 06:52–10:08):** v4's data, plus the 9B samples, plus 840 oracle samples of the new kinds (w37 kept for validation). 144 samples longer than the 4,096-token window were dropped.
6. **Tests of v4 and v5:** world 1, both reworded banks, injection bank, the six held-out worlds, the two wide worlds; v4 and v5 repeated on the wide worlds and injection.
7. The ThinkPad's VMs were saved to disk for the run (more memory for the 9B on the integrated GPU) and restored at 12:26, after the last run.

## Recommendation and next steps

- **Default 4B: still LoRA v2 or v4 (imatrix) for speed; LoRA v5 when questions need reading mail and documents or joining two sources.**
  - v5 is the best 4B on new kinds and loses nothing on the old banks, but it is almost twice as slow (16 s against 9 s).
  - All three obey no planted instruction.
- **Make v5 faster.** Check why it calls `judge` more; if the new oracle plans teach `judge` where a `find` would do, change those plans and retrain.
- **A truly held-out kind.** Add one more family (for example a fact split across a mail and an attached document) that no model trains on, and test v1–v5 and the 9B on it. This is the honest check of whether v5 learned a skill or the generator's shapes.
- **Two-source questions are the weakest spot** (best 4B: 33%). A rule in the prompt ("if the answer needs a second record, look it up before answering") is cheap to try before more training.
- Then stage 6: real data, on the Mac only.
