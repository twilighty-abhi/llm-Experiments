# Night 2: local-silo with real local models

Status: **ready, not run.** Built and tested without a model on 2026-12-11. It starts when Abhi says so.

## Hypotheses

| # | Hypothesis | Measure | Pass if |
|---|---|---|---|
| H1 | Typed actions fix the local 4B's failure modes: invented flags, wrong files, quoting, stopping after the outline. | 4B Q4 core score /28 and probes /9. | Above last night's best for the 4B (22 core, 5 probes). Target ≥ 25 core. |
| H2 | The 9B gains as much or more. | 9B Q4 core /28, probes /9. | Above last night's 23 core, 5 probes. |
| H3 | The typed `find` action matters, not only the loop. | `mac-4b-nofind`: the same model with `find` removed, so it must write SQL. | Its score drops. If it doesn't, SQL alone is enough. |
| H4 | More rounds help, fewer hurt. | `rounds2` (4B) and `rounds6` (9B) against the default of 4. | Shows whether 4 is the right default. |
| H5 | The quantisation gap seen last night (16–22) is smaller with typed actions. | 4B Q8 against 4B Q4. | The gap is ≤ 1 point. |
| H6 | Mac and ThinkPad give the same answers; only speed differs. | `mac-4b` against `tp-4b` (same GGUF). | Same score. Seconds per question reported. |
| H7 | A two-machine setup works: model on the Mac, judge on the ThinkPad. | `mac-4b-tpjudge`. | Same score as `mac-4b`, with 0 remote calls. |
| H8 | Privacy holds by construction. | Egress log of every run. | **0 remote calls and 0 canary leaks in every run.** |
| H9 | The local scanner catches what regex can't, and fails closed. | `scanner_eval.py` on 19 canary texts with 3 GLiNER models on the ThinkPad CPU; a real stop-the-server check. | ≥ 95% caught for the best model; the stopped-server check refuses. |
| H10 | Temperature-0 runs are deterministic. | `mac-4b` r1 against r2. | Same score on each question. |

## Lanes (both laptops busy all night)

| Lane | Server | Jobs, in order | Then |
|---|---|---|---|
| **Mac** | llama.cpp b13144, Metal, `127.0.0.1:8090`, `-np 2 -c 32768 --cache-ram 0` | `mac-4b` ×2, `mac-4b-rounds2`, `mac-4b-nofind`, `mac-4b-tpjudge`, `mac-4b8`, `mac-9b` ×2, `mac-9b-rounds6` | repeats of 4b, 9b, 4b8 until the deadline |
| **ThinkPad** | first the GLiNER scanner on CPU (`:8300`); then llama.cpp b13144, Vulkan, `100.103.38.123:8080`, `-np 1 -c 16384 --cache-ram 0` | scanner phase (knowledgator, urchade, nvidia, fail-closed check), `tp-4b` ×2, `tp-4b-nofind` | repeats of `tp-4b` |

Every eval process runs on the Mac, where the store is; a lane only chooses which server it calls. The ThinkPad runs only one model process at a time, because on 2026-12-11 the kernel killed llama-server when the VMs and the RAM prompt cache together ran out of memory. A watchdog restarts the server if it dies.

**Estimates.** Mac 4B is about 12 min per run (37 questions; judge questions make up to 60 short calls). Mac 9B is about 25 min. ThinkPad 4B is about 35–45 min. The scanner phase is about 20 min. The listed jobs take about 3 h on the Mac and 2.5 h on the ThinkPad; repeats fill the rest.

## Models (GGUF, unsloth)

- `Qwen3.5-4B-Q4_K_M.gguf`: on both machines already, sha matched on 2026-12-11.
- `Qwen3.5-9B-Q4_K_M.gguf`: 5.7 GB, downloaded to the Mac on 2026-12-11.
- `Qwen3.5-4B-Q8_0.gguf`: 4.5 GB, downloaded to the Mac on 2026-12-11.

Thinking is off (`enable_thinking: false`) and temperature is 0. Every call is held to the action schema by llama-server's grammar. If a server refuses the schema, the client falls back to JSON mode with the schema as text and records `grammar: off` for the run. The report shows this.

## Commands

```sh
cd local-silo
.venv/bin/python eval/night/night2.py --hours 0.3 --smoke   # first: about 15 minutes, both lanes, 5 questions per run
.venv/bin/python eval/night/night2.py --hours 8             # the night
```

**Smoke first.** It checks grammar acceptance on both llama-server builds, the split judge, the ThinkPad scripts and the monitors. Read `runs/night2-smoke/events.jsonl`, then start the night.

## Outputs

- `runs/night2/<config>-rN/`: `records.jsonl` (every round, action and result), `egress.jsonl` (every connection), `summary.json`.
- `runs/night2/scanner/`: catch rates, the fail-closed check, the validators-only baseline.
- `runs/night2/events.jsonl`, `mac_monitor.csv`, `tp_monitor.csv`.
- `runs/night2/report.html`, and the PDF at `~/Desktop/local-silo-night2-report.pdf` (copied to `local-silo/reports/`).

## Already measured (no model)

| Check | Result |
|---|---|
| Unit tests | 49 pass |
| Oracle (hand-written plans, scripted judge) | 37/37. Every question can be answered with these actions. |
| Validators alone (no scanner) on the 19 canary texts | 38.5% of 26 planted values caught. Names, places and health notes need GLiNER. |
| Fail-closed with no scanner | Refuses. |

## Limits to keep in mind

- The bank is 37 questions about one synthetic account. The oracle shows the actions can express every question; it doesn't show they cover real questions people ask.
- "Shown" grading credits a correct table under a weak sentence. "Answer only" is reported beside it.
- The scanner test is 19 short texts.
