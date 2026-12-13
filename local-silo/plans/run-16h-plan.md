# Plan: a 15–16 hour window on the Mac and ThinkPad

Status: **planned, not started.** Abhi approved a window of about 15 hours with both laptops (2026-12-13). Nothing
starts until he says go.

Rules for the window:
- synthetic data only;
- 0 remote calls;
- delete nothing;
- my code changes happen while the models run;
- every phase ends with a gate that I check before going on.

## Machines (checked 2026-12-13, read-only)

| | Mac | ThinkPad |
|---|---|---|
| Hardware | Apple M5, 16 GB, 112 GB disk free | Ryzen 7 7735HS, Radeon 680M (Vulkan), 14 GB, 298 GB disk free |
| Load now | 3.5 GB of 5 GB swap in use | 3 VMs (about 6 GB) plus a Java process (1.4 GB); about 6 GB available, 2.9 GB swap in use |
| Role | 4B Q4 and Q8, 9B; later LoRA training | Scanner (CPU), then 4B Q4 only, one model process at a time |

## Step 0: preparation (about 15 min, needs Abhi's OK on what to close)

**Close on the Mac** (frees about 3.5 GB and stops swapping):

| App | Memory |
|---|---|
| Dia browser (all tabs) | about 2.5 GB |
| WhatsApp | 0.4 GB |
| Bambu Studio | 0.3 GB |
| The Java process (`jdk-17`) | 0.13 GB, if it isn't needed |

**Keep:** T3 Code, Claude, Tailscale.

**Keep both awake and on power:**
- Mac: `caffeinate -dimsu` for the whole window, lid open or on an external display.
- ThinkPad: check that it won't suspend on idle or on lid close (`systemctl` sleep targets, the logind lid setting).

**ThinkPad:**
- The 3 VMs and the Java process stay; they're not mine to stop. If memory runs short, I ask before touching them.
- The watchdog stops a run if available memory falls below 1.5 GB.

**Two small builds before the start** (code only, tested with the scripted model):
1. `run_eval.py --workers 2`, so the Mac's 2 server slots are both used. That nearly halves Mac run times.
2. `night2.py --hours 15 --phase <name>`, so the window can run in phases with my checks in between.

## Timeline

| Time | Mac lane | ThinkPad lane | What I do meanwhile |
|---|---|---|---|
| **0:00–0:20** Smoke | 5 questions, 4B | 5 questions, 4B; the scanner starts | Read `events.jsonl` |
| | **Gate:** the server accepts the schema (`grammar` not `off`), the split judge works, 0 remote calls, monitors are logging | | |
| **0:20–4:00** Phase 1: night-2 measurement (H1–H10) | `mac-4b` ×2, `rounds2`, `nofind`, `tpjudge`, `4b8`, `9b` ×2, `9b-rounds6` | Scanner tests (3 models, fail-closed, validators baseline), then `tp-4b` ×2, `tp-4b-nofind` | Build `make_world.py`, worlds 2–3 and a templated question bank with oracle plans (no model) |
| **4:00–5:00** Checkpoint 1 | Repeats of 4B and 9B (adds H10 data) | Repeats of `tp-4b` | Read every miss, sort it into the stage-2 categories, write the interim report and the list of v2 fixes |
| | **Gate:** decide the v2 fixes, and whether Phase 3 is LoRA or robustness | | |
| **5:00–10:00** Phase 2: fixes and held-out worlds | v1 and v2 for 4B and 9B on worlds 1, 2 and 3 | v1 and v2 for 4B on world 2 | Build the v2 fixes as they're chosen. If Phase 3 is LoRA, build the training-data generator on worlds 4–20. |
| **10:00–14:30** Phase 3, option A: LoRA (if the 4B is still below 25/28) | Generate about 2–5k training pairs, run `mlx_lm lora` on the 4B (about 1.5–2.5 h), fuse, convert to GGUF Q4, eval on worlds 1–3 | v2 4B repeats on worlds 1–3 | Watch the training loss, prepare the comparison |
| **10:00–14:30** Phase 3, option B: robustness (if the 4B is already at 25 or more) | 4B and 9B repeats ×3 on all worlds; prompt-injection probes; 9B Q8 if memory allows | Repeats, plus the split judge on held-out worlds | Write the analysis |
| **14:30–15:30** Wrap-up | Stop servers | Stop servers and scanner | Final report PDF, commit, update the blog brief and README; list leftovers for cleanup |

## What we'll know at the end

1. The real accuracy of typed actions for the 4B (Q4 and Q8) and the 9B, against last night's 22 and 23.
2. Whether the fixes help on worlds the questions weren't written for.
3. The scanner's catch rate through local-silo, and the fail-closed check on a real stopped server.
4. Mac against ThinkPad agreement, the split judge, and determinism at temperature 0.
5. If option A runs: whether a LoRA lifts the 4B. If option B runs: how stable the scores are, and how injection probes
   are handled.
6. 0 remote calls and 0 leaks across every run, or a clear account of any that happened.

## Stop conditions

| Condition | Action |
|---|---|
| Any remote call or canary leak | Stop that lane and report it |
| ThinkPad available memory below 1.5 GB, or llama-server killed twice | The ThinkPad lane stops; the Mac continues |
| Mac swap growing more than 2 GB above the starting level | Drop to 4B only on the Mac |
| Grammar `off` on a server | Runs continue but are marked; I report them separately |
| Training loss not falling after the first 25% of steps | Stop the LoRA and switch to option B |

## Outputs

- `runs/night2-smoke/`, `runs/night2/` (Phase 1), `runs/v2/` (Phase 2), `runs/lora/` or `runs/robust/` (Phase 3).
- The final report: `~/Desktop/local-silo-16h-report.pdf`, also copied to `local-silo/reports/`.
- `plans/run-16h-plan.md` updated with what actually ran.
- The blog brief updated in `blog-briefs/`.
