# A local "seat" for idli: overnight findings and product plan

Study of 2026-12-10. Full report (every number computed from `runs/`): `~/Desktop/Local-Seat-SLM-Report.pdf`, built by
`make_seat_report.py`. Bench: 28 tasks over a synthetic NGO ("Vanya Jeevi Trust"), real `idli ask`, judge fixed to Claude Haiku.

## Scores (out of 28)

| Seat | Setup | Score | Median s |
|---|---|---|---|
| Claude Sonnet 5.5 | raw data, 3 runs | 24–26 | 2.5 |
| Claude Haiku 5.5 | raw data, 3 runs | 25–26 | 2.6 |
| **Claude Sonnet 5.5** | **views data** (header fix + Claude-made views) | **27** | 2.4 |
| Qwen3.5-9B 4-bit | plain / grammar | 20–21 | 13–26 (swap) |
| **Qwen3.5-4B 4-bit** | **grammar, no training** | **21–23** | 4–7 |
| Qwen3.5-4B 4-bit | grammar + views first (views data) | 23 | 5.3 |
| Qwen3.5-4B 4-bit | grammar + vocabulary router | 23 | 4.3 |
| Qwen3.5-4B 4-bit | fully local (4B judge too), views data | 21 | 6.2 |
| Qwen3.5-4B + LoRA | fully trained, 2 data mixes | 14–18 | 6.5 |
| Qwen3.5-4B + LoRA | early checkpoint (step 100) | 22 | 5.5 |
| Qwen3.5-2B 4-bit | grammar → + LoRA | 12 → 16 | 7.8 → 3.5 |

Claude repeats vary by 2, so treat differences of 1–2 as noise. M05 and S01 fail for almost every seat on raw data
(bank/data problems, not model problems).

## What we learned

1. **4B, not 9B.** On a 16 GB Mac the 9B swaps; the 4B is as accurate and 2–4× faster.
2. **Grammar-constrained decoding works, if escape-safe.** llguidance's JSON-schema `pattern` stops constraining after the
   first `\"`; a Lark grammar over the raw JSON (`model_proxy.py --lark`) fixes it (verified token by token).
3. **The data layer is the biggest measured lever.** Real header rows plus views written once by Claude took the Claude
   seat to 27/28. The local 4B only benefits when the views are at the top of the menu (sheets 1/5 → 4/5), and that
   placement cost two files tasks.
4. **The local seat's sheet failures are one habit:** it answers row questions with `idli list sheets` (the list of
   spreadsheet files). A zero-shot 4B router was biased (picked "calendar" for 18 of 34 calls); a deterministic router
   over the store's vocabulary routes correctly but the total stays at 23.
5. **Naive distillation hurt the 4B.** Fully trained adapters learned the teacher's habits in the training worlds
   (calendar questions answered from mail, a Slack channel queried instead of "connector needed") and scored 14–18. An
   early checkpoint held level (22). Held-out teacher loss does not predict transfer; the benchmark must gate adapters.
6. **Few-shot retrieval from other worlds hurts small models** (they copy foreign sheet names).

## Product plan, in order

1. **Data layer:** header-row detection at sync; Sandbox Claude writes views per new sheet from the masked outline;
   views at the top of the menu.
2. **Seat server:** Qwen3.5-4B + escape-safe grammar (`model_proxy.py --grammar --strict-plan --lark`), judge on the same
   model (measured: fully local 21/28).
3. **Typed actions + per-store grammar:** the seat emits `{"verb": ..., "table": <enum>, "where": [...]}` with real table,
   view and column names enumerated; idli renders the command. This is the durable fix for the `list sheets` habit.
4. **Semantic asks → define + judge** as an explicit action (fixes M05 for every seat).
5. **Distil only after 1–4, gated:** 20–30 worlds with varied mail/calendar shapes, ~5k teacher turns with a realistic ask
   mix, keep an adapter only if it beats the base 4B on this bench and on a second evaluation organisation; then a
   rejection-sampling round against the grader.

"Build our own SLM?": not from scratch. The SLM is Qwen3.5-4B + per-store grammar + (later) a ~40 MB idli LoRA.

## Files

- `model_proxy.py`: seat/judge server. Flags `--grammar --strict-plan --lark --views-first --route-rules --route --adapter`.
- `run.py`: benchmark (`--seat`, `--seat-args`, `--judge`, `--judge-args=...`, `--pristine`, `--only`, `report`).
- `data_variants.py`: `hdr` (header fix) and `views` (Claude-made views) sandboxes.
- `harvest.py` (`questions --focus`, `teach`, `build`), `make_world.py` (seed ≥ 5 = messy sheets), `train/` (SFT data, adapters, logs).
- `night_chain*.sh`: the overnight run order. `make_seat_report.py`: the PDF.
