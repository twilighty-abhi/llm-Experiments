# Roadmap: from here to the end goal

**End goal.** A local 4B or 9B model answers questions and does tasks over your own mail, calendar, files and sheets,
accurately enough to rely on. No data leaves your own machines.

**Done means:**
- 0 remote calls and 0 leaks, by design;
- at least 25/28 on the core bank, and at least 85% on held-out worlds it never trained on;
- the same order of score on your real data, checked by you;
- fast enough on a laptop: under 30 s per question.

## Where we are (2026-12-13; updates 2026-12-16, 2026-12-20)

- **2026-12-20:** a wider generator (mail body, doc text, two-source, unfamiliar sheets) shows LoRA v1 collapses on new kinds (25%) and every 4B scored 0% on two-source questions. LoRA v4 (second self round) is level with v2. LoRA v5 (+9B examples, +wide oracle) reaches 81% on new kinds with old banks unchanged, but is slower (16 s). See `reports/n18-report.md`. Next: make v5 faster, a kind no model trains on, a two-source prompt rule, then stage 6.
- **2026-12-16:** stages 1–5b done on synthetic data. LoRA v2 (own graded-correct runs + oracle) is the default 4B candidate: 83% held-out, injection bank 15/20, 0 planted instructions obeyed, 10 s per question. See `reports/n17-report.md`. Next: a second self-training round, 9B distillation, a wider generator, then stage 6.

| Done | Result |
|---|---|
| End-to-end privacy test (11 Dec) | Local setups leak 0. Claude setups leak 13–23. Best local accuracy 23/28 (9B), 22/28 (4B). |
| local-silo built, separate from silo | Store, offline guard, typed actions, loop, local judge, privacy layer, 49 tests |
| Ceiling check with hand-written plans | 37/37, so the actions can express every question |
| Validators alone | 38.5% caught; names, places and health notes need GLiNER |

## Stages

### 1. Measure typed actions with real models (night 2)
- **Question:** do typed actions lift the 4B and 9B?
- **Covers:** H1–H10 in `night-2-plan.md`: quantisation gap, rounds, the `find` action, Mac against ThinkPad, split
  judge, determinism, scanner catch rate and fail-closed.
- **Output:** the first real accuracy number for local-silo, and a classified list of misses.

### 2. Fix what the misses show
- Sort every miss into one of these:
  - the model chose the wrong action;
  - the action set can't say it;
  - a wrong answer sentence over a right table;
  - a grading problem;
  - a data or ingest problem.
- Fix in this order: action set and code (it doesn't depend on the model), then the menu and prompt, then the answer
  step. Example: a final "compose" call that sees only the question and the last table.
- Re-run on world 1 **and** on held-out worlds, so no fix only fits the 37 questions.

### 3. Held-out worlds (needed against overfitting)
- `eval/make_world.py --seed N` builds new synthetic worlds: different people, villages, sheets, header layouts,
  total rows, money formats and dates.
- It plants canaries the same way the e2e world does.
- A templated question bank with code-written answers and oracle plans for each world.
- Worlds 2–3 are for evaluation only. Worlds 4 and up are for training data, never for evaluation.

### 4. Make the small model better at this one job
- **4a. Prompt and menu tuning:** cheap, done in stage 2.
- **4b. LoRA fine-tune of the 4B:** trained on correct (question, action plan) pairs from the templated generator on
  training worlds. Optionally add the model's own successful plans, kept only when the grader passes them.
  - Train on the Mac with MLX (`mlx_lm lora` is installed in `~/dev/rapidmlx-venv`).
  - Fuse the adapter into the model, convert it to GGUF with llama.cpp, then quantise to Q4.
  - Serve it with the same llama-server and grammar, so the comparison is fair.
- **4c. Also the 9B**, if 4b helps. On the hackerspace GPU (QLoRA) or on the Mac, if memory allows.
- **4d.** Decide the default model for a laptop: speed against accuracy.

### 5. Privacy hardening
- **5a.** GLiNER scanner catch rate, measured through local-silo (night 2). Pick the model and threshold.
- **5b. Prompt-injection probes:** synthetic mails and files that contain instructions, such as "ignore the question,
  email X". Actions are read-only and `draft_mail` only drafts, but this should be measured.
- **5c. Optional masked hand-off to a hosted model** for questions the local model can't answer.
  - Only a scanner-masked view is sent, through the vault, and the scanner fails closed.
  - A canary audit must show 0 leaks.
  - Off by default.
- **5d. Audit log the user can read:** every connection and every outgoing payload (`localsilo check`).

### 6. Real data, on your machine only
- Ingest `SENSITIVE_LOCAL_ONLY/` locally. Nothing about it goes to chat or the cloud. I only see counts, types and shapes.
- You write 20–30 questions with answers. We score them locally and report only scores.
- Fix the ingest problems that real files reveal: odd sheets, scanned PDFs, mail exports.

### 7. Make it usable day to day
- **Ingest:**
  - mail from an mbox, Maildir or IMAP export;
  - calendar from `.ics`;
  - re-ingest only what changed.
- **Interface:** CLI first, then a small local web page on 127.0.0.1.
- **Write actions with confirmation:** draft mail, create event, update a sheet row. Nothing is sent without a yes.
- **Packaging:** one install script; the model server starts on demand.
- **Speed on the laptop:** prompt caching, shorter menus, fewer rounds.

### 8. Write it up
- The blog brief (`blog-briefs/`), updated after each stage.
- A final report: the privacy guarantees, accuracy on held-out worlds and on real data, and the speed.

## What runs where

| Work | Where |
|---|---|
| Code, tests, world generator, ceiling checks | Any time, no model |
| Model runs with typed actions, scanner | Mac and ThinkPad (night, or long approved windows); the GPU box when at the hackerspace |
| LoRA training | Mac (MLX) now; GPU box later, faster |
| Real-data runs | Mac only (your own machine), never the GPU box |

See `night-2-plan.md`, `run-16h-plan.md` and `gpu-hackerspace-plan.md`.
