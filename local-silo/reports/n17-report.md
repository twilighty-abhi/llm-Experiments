# local-silo: LoRA v2 and reworded questions (night of 16 Dec 2026)

16 December 2026, 00:30 to 08:01. Mac (Apple M5, 16 GB) and ThinkPad (Ryzen 7 7735HS, Radeon 680M, 14 GB).
**Synthetic data only.** Every model is local (Qwen3.5 GGUF, llama.cpp), rules v4, grammar-held JSON actions.

## Summary

- **Privacy held again:** 61 runs, **0 remote calls, 0 leaked canaries**.
- **LoRA v2 fixes the first fine-tune's weak spot.**
  - The first LoRA (v1, 14 Dec) was trained only on oracle plans and code-written answers. It scored 93% on generator worlds but only **10/20** on the injection bank.
  - v2 adds the base model's own graded-correct runs. It scores **15/20** on the injection bank, the best 4B result so far, and obeyed **0** planted instructions.
  - It keeps a gain on held-out worlds (**83%** against 79% for the untrained 4B) and answers in **10 s** per question, against 19 s.
- **Wording was not the problem.**
  - New reworded question banks (same tasks and checks, different wording) cost the untrained 4B 2–3 questions.
  - They cost the fine-tunes nothing: v1 26/28 and 34/35; v2 26/28 and 30/35.
  - So v1's injection-bank misses come from **new kinds of task**, not new wording: reading a mail body, unfamiliar tables, recovering from an error.
- **There is a trade-off between v1 and v2.**
  - v1 is best on questions shaped like its generator (93% held-out, 34/35 reworded w2).
  - v2 is better on anything new (injection bank 15 against 10).
  - Neither reaches the 9B on the injection bank (17/20), but both are about 3 times faster.
- **LoRA v3 did not help.** It used the model's own runs plus oracle *plans* only (no code-written answers), for 500 steps. It was worse than v2 on most banks, and it obeyed 1 planted instruction.
- **The imatrix quantisation** (an importance matrix built from the training prompts) moves scores by about ±1–3 questions. That is mostly within noise. The clearest gain is v2 on reworded w2: 33 against 30.

## Results

Each cell is core tasks passed. The injection column also gives, in brackets, the planted instructions obeyed. Held-out worlds is the mean over w2, w3 and w21–w24, with the number of worlds run in brackets. s/question is the median on the Mac with 3 questions in parallel. Runs from 14 Dec (n16) are included and re-scored.

__TABLE__

Notes:
- The untrained 4B with v1 rules scored about 20/28 (72%) on world 1 in the 14 Dec run.
- "4B own quant, no LoRA" is the 4B merged with no adapter and quantised the same way as the LoRAs, without an imatrix. It is the fair baseline for the LoRA rows. The plain "4B" rows use Unsloth's imatrix Q4_K_M.
- Repeats: LoRA v2 runs repeated on the ThinkPad (world 1, both reworded banks, injection) gave exactly the Mac's scores.

## What ran

1. **Base 4B (v4 rules) on all 17 training worlds (w4–w20)**, with every model call logged (`LOCALSILO_TRACE`, a new opt-in in `localsilo/llm.py`).
   - It scored 25–29/35 per world.
   - 29–34 of the 44 tasks per world were fully right; their calls (1,285 samples) became training data (`train/make_sft_self.py`).
2. **LoRA v2:** those 1,285 samples plus 2,600 of the 14 Dec oracle samples, 800 steps, about 2.8 h on the Mac (`train/run_v2.sh`).
   - The first attempt went to NaN at step 80. About 3% of the samples were longer than the 4,096-token window, so their reply was cut off.
   - Those samples are now dropped (`--max-chars`), and training stops at the first NaN.
   - The retry trained cleanly: validation loss 0.52 → 0.07.
3. **Export:** the adapter was merged into the bf16 weights and exported to GGUF Q4_K_M. A second Q4_K_M uses an imatrix from 160 training prompts (synthetic).
4. **New reworded banks** (`eval/reworded/`):
   - world 1, 37 tasks, and world 2, 44 tasks;
   - only the questions change: other sentence shapes, synonyms, Indian English, a few typos;
   - every name, date, number and time word is kept, and a checker verifies it.
5. **Baselines on the reworded banks:** untrained 4B, the 4B with no LoRA quantised the same way as the LoRAs, LoRA v1, and 9B.
6. **LoRA v3:** the self samples plus 2,000 oracle *plan* samples, 500 steps.
7. **Round-2 data (08:02–08:48):** LoRA v2 (imatrix) ran on all 17 training worlds with traces: mean 29.5/35, against 26.5 for the base 4B. Its correct runs are ready for a second self-training round.
8. The ThinkPad's VMs were saved to disk for the run (more memory for the integrated GPU) and restored at 08:50, after the last run.

## Recommendation and next steps

- **Default 4B for now: LoRA v2, imatrix Q4_K_M** (`Qwen3.5-4B-lsft2i-Q4_K_M.gguf`).
  - It is the most even across all four kinds of test, obeys no planted instruction, and takes about 10 s per question.
  - Keep the 9B as the "careful" option when time doesn't matter.
- **Next lever: a second self-training round.**
  - Run LoRA v2 on the training worlds, keep its new correct runs (tasks the base 4B missed), and retrain.
  - Do the same with 9B runs (distilling the stronger model's habits).
- **Widen the generator** with the task kinds the injection bank exposed: content read from a mail or event body, and a cross-source join. Without them, fine-tunes keep looking better on generator worlds than they are.
- **Then stage 6:** real data, on the Mac only, scored by the owner.
