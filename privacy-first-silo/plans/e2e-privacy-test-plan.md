# Plan: end-to-end privacy + accuracy test (overnight run 1)

Status: **done** (ran 2026-12-11 01:25–09:50 IST). Results: `reports/E2E-Privacy-Test-Report.pdf`, HANDOFF §15. Abhi approved an 8–10 h unattended run
using both laptops. The "As run" section at the end lists what was actually built and what changed from the plan.

## Why this test

The end goal: a local 4B/9B on the Mac does the real operations (mail, calendar, files, sheets) and **real data never
leaves the machine**. Every part has been tested on its own; the whole system has never been measured in one run.
Today the bench reports only a task score. After this test, every run reports three numbers:

| Number | Meaning |
|---|---|
| **Score** | tasks passed out of 28 (same bench and grader as before) |
| **Leaks** | planted fake secrets found in anything that left the laptop |
| **Speed** | median seconds per question |

## What we found while planning (from reading the code)

Things that can leave the machine during an `idli ask` run today:

| Path | Where | Sends | Leaves today? |
|---|---|---|---|
| Judge | `run.py` default `--judge anthropic:claude-haiku-5-5` | rows to label, to Claude | **Yes**, in every "local" arm so far |
| Seat (Claude arms) | `model_proxy.py run_anthropic` | full menu + request | Yes (expected, Claude arms only) |
| Views builder | `data_variants.py views` (Sonnet) | sheet outline, **unmasked** | Yes |
| PII scanner | `core/lib/privacy.py Scanner` → `privacy.idli.cc/scan` | text windows | When the privacy paths run; fails open to "regex only" |
| Clef classifier | `core/lib/idlicli.py classify()` → openrouter | the question | Tried; fails (no OpenRouter key on this Mac) |
| Remote mapper | `idlicli._remote()` → openrouter | masked menu | Only when mapper = `remote`; the bench doesn't use it |

So "fully local" was never actually measured: the judge was Claude in almost every arm, apart from the one
`localjudge` arm (21/28).

## What gets built before the night (daytime, with smoke tests)

All work is in the live copy `~/dev/silo/benchmarks/slm_seat/`, synced to `code/silo-slm-seat/` afterwards. Nothing in
silo core is modified; everything hooks from the benchmark side.

1. **Canaries: `plant_canaries.py`**
   - Takes the pristine synthetic sandbox and writes `slm-seat-canary/`, plus `canaries.json` listing every planted value with its category.
   - Planted values are made-up, distinctive and searchable:
     - person names (Indian, including Hindi/Malayalam forms);
     - village names;
     - Aadhaar-format numbers with a valid Verhoeff checksum;
     - phone numbers;
     - bank/IFSC-style IDs;
     - a free-text field note.
   - Placed in mail bodies, calendar descriptions, file text and sheet cells.
   - **Replace** existing values, never add rows, so the expected answers (S01 = 72, S04 = 38, …) stay the same.
2. **Egress tap**
   - **In idli's process:** `run.py` wraps `urllib.request.urlopen`. Before each call it logs url, host, local/remote, byte count and full body to `egress.jsonl`. Failed attempts are logged too.
   - **In the proxy:** `model_proxy.py` logs the full outbound body of every Anthropic call to the same kind of log.
   - **Views builder:** `data_variants.py` gets the same tap.
3. **Offline switch** (`run.py --offline`)
   - Any non-localhost call raises instead of sending.
   - This proves an arm is fully local, and it shows which features break without the network (fail-closed vs fail-open).
4. **Leak checker: `leakcheck.py`**
   - Scans every egress body for every canary.
   - Matching is exact, case-folded, digits-only for numbers (catches `9876 543 210` vs `9876543210`), and first/last name tokens on their own.
   - Output: leaks by category × destination × arm.
5. **Masked views (`data_variants.py views --masked`)**
   - Claude sees only column names, dtypes, fake example values in the same format, and `<BLOCK_n>`-style placeholders. This is the strict profile that scored 31/31 on the irrigation bench.
   - Free text is withheld.
   - The view SQL comes back and runs locally on the real store.
6. **Night chain** (`e2e_night.sh`)
   - Steps run one after another, `|| exit 1` after each one, one model loaded at a time.
   - The whole chain runs under `caffeinate`, and everything is logged to `e2e_night.log`.
7. **Morning report**
   - A markdown table, plus a PDF on the Desktop in the usual style.
   - Every number is computed from the run files.

**Gate before the night (smoke tests):**
- **Positive control:** a Claude-seat run on 3 tasks must show leaks. If the detector finds nothing there, it is broken.
- **Canaries don't move answers:** Sonnet on the canary world scores within 1–2 of its old 24–26.
- Each new flag works on 3 tasks (`--only M01,K01,S04`).

## The night: arms, in order

Every arm uses the canary world, synthetic data only, and the same 28 tasks and grader.

| # | Arm | Seat | Judge | Data | Network | Question it answers | Est. time |
|---|---|---|---|---|---|---|---|
| 1 | `e2e-sonnet` | Sonnet | Haiku | raw | open | positive control + accuracy ceiling | ~2 min |
| 2 | `e2e-4b-asis` | 4B Lark grammar | Haiku | raw | open | how much leaks with today's recommended setup | ~5 min |
| 3 | `e2e-4b-local` ×3 | 4B Lark | **4B** | raw | **offline** | the fully-local score and spread; must be 0 leaks | ~18 min |
| 4 | build views, unmasked | Sonnet builder | – | – | open | what the current views step leaks | ~2 min |
| 5 | build views, masked | Sonnet builder | – | – | open | does masking the outline stop the leak | ~2 min |
| 6 | `e2e-4b-local-views-unmasked` | 4B Lark, views first | 4B | views (5) | offline | accuracy with today's views | ~6 min |
| 7 | `e2e-4b-local-views-masked` ×3 | 4B Lark, views first | 4B | views (6) | offline | **the target system**: score, 0 leaks, speed | ~18 min |
| 8 | `e2e-sonnet-views-masked` | Sonnet | Haiku | views (6) | open | ceiling on masked views | ~2 min |
| 9 | `e2e-9b-local-views-masked` | 9B Lark | 9B | views (6) | offline | is the 9B worth it on this Mac (it swaps) | ~15–25 min |
| 10 | scanner fail-open probe | 4B | 4B | raw | offline + privacy paths on | does masking fall back silently to regex-only | ~5 min |

Total is about 1.5–2 hours. Arm 9 runs last and alone because it swaps. If time allows, the chain adds 2 more
repeats of arm 7.

**Cloud cost:** only arms 1, 2, 4, 5 and 8 call Claude (all synthetic data). Expect a few dollars.

## What "success" means

| Target | Pass if |
|---|---|
| Fully-local system (arm 7) | **≥ 23/28** (today's best local), **0 leaks**, median **≤ 10 s** |
| Masked views (5 vs 4) | 0 canaries in the outline sent to Claude; arm 7 score within 1–2 of arm 6 |
| Detector works (arm 1) | leaks found in the Claude-seat arm |
| Canaries harmless | Sonnet's score in its usual range |

If arm 7 passes, the privacy side is done for synthetic data. The work after that is accuracy (typed actions, Step 3),
then the real-data run (Step 4, done with Abhi awake, local only).

## Rules for the night

- **Synthetic data only.** Nothing under `SENSITIVE_LOCAL_ONLY/` is touched. The real-workbook run is a later, separate step.
- Run one local model at a time. Never train and evaluate at the same time (that caused a Metal out-of-memory crash before).
- The Mac must be **plugged in with the lid open**, and `caffeinate -dimsu` must wrap the chain. Close heavy apps if possible, because swap slows the 9B.
- If a step fails, the chain stops instead of producing silent half-results.
- The API key is read from `~/.hermes/.env` and never printed.

## Before you go to sleep (checklist)

1. I build items 1–7 above and run the smoke tests (about 1–2 hours of my work; you don't need to watch).
2. I show you the smoke results: the positive control found leaks and the canaries didn't change Sonnet's score.
3. You plug in the laptop, keep the lid open and quit heavy apps.
4. You say **go**, and I start `e2e_night.sh` in the background.
5. In the morning you get the report table, a PDF on the Desktop and an updated `HANDOFF.md`.

## Risks and unknowns

- **Planting canaries might break a task's expected answer.** The Sonnet check in the gate catches this; if it happens, plant elsewhere.
- **Some idli features may not work offline.** For example, `draft` and `summarise` may route through the scanner. This is a finding, not a failure: it shows which features need a local replacement.
- **The 4B judge is weaker than Haiku.** Arms 3 and 7 may lose 1–2 tasks on `define`/`judge` steps. Arm 2 vs arm 3 measures that cost.
- **Machine heat.** The MacBook Air is fanless and throttles; the timing numbers will show it.

---

## As run (2026-12-11, 01:25 → 10:00 IST)

### Built (in `~/dev/silo/benchmarks/slm_seat/`, nothing in silo core changed)

| File | What |
|---|---|
| `egress.py` | Wraps `urllib.request.urlopen` in idli, both proxies and the views builder; logs every call before sending; zones local / own_device (Tailscale) / remote; `E2E_OFFLINE=1` blocks remote |
| `canaries.py` | 32 made-up Indian PII values (names, villages, Aadhaar with valid Verhoeff, phones, PAN, bank + IFSC, health notes), 19 placements; matcher with digit-separator and surname rules |
| `make_sandbox.py --canaries --tasks-out` | Plants canaries; the 28 tasks' answers are byte-identical with and without them |
| `leakcheck.py` | Canaries in remote / blocked / own-device requests, per arm |
| `data_variants.py views --masked` | Claude sees shapes only (rare words → Xxxx, consistent random digits, repeated categories kept) |
| `model_proxy.py` backend `openai:<url>` | Forwards seat/judge calls to llama-server on the ThinkPad |
| `run.py --offline --runs` | Egress tap + offline switch + `arm.json` per run |
| `e2e/masker_bench.py`, `e2e/gliner_bench.py` | Masker bench: silo regex-only, silo + remote GLiNER, OPF (Mac), 3 GLiNER models (ThinkPad CPU) |
| `e2e/night.py` | The orchestrator (phases P1–P9, deadline, per-arm timeouts, ThinkPad health checks) |
| `e2e/mac_monitor.py`, ThinkPad `~/e2e-silo/tp_monitor.sh` | Resource sampling every 20 s |
| `e2e/make_e2e_report.py` | PDF report → `~/Desktop/E2E-Privacy-Test-Report.pdf` |

### Changes from the plan

- **9 privacy probe tasks added (P01–P09).** The first positive control (Sonnet seat) leaked 0 canaries: none of the
  28 tasks shows a row with personal data. Probes like "what did Sai Motors say in their last email?" need that data;
  with them Sonnet leaked 26 canaries in 11 calls, proving the detector.
- **The ThinkPad is used** (Abhi asked). Measured: llama.cpp Vulkan on the Radeon 680M runs Qwen3.5-4B Q4_K_M at
  219 tok/s prompt, 10.7 tok/s generation (CPU only: 61 / 8.8). Roles: judge for the Mac seat, seat + judge in one
  family, GLiNER maskers on the CPU. Its swap is full (VMs), so GLiNER runs while the judge server is stopped.
- **Masker bench added.** Smoke results: silo regex-only 24% of canaries caught; OPF + regex 65%; silo + remote
  GLiNER 86.5% (but the raw text goes to privacy.idli.cc); local GLiNER multi-PII on the ThinkPad CPU 97%.
- Arms per family have 2–5 repeats (variance was ±2 before), then repeats fill the time until 10:00.

### Phases

| Phase | Arms |
|---|---|
| P1 | masker bench (Mac), GLiNER sweep (ThinkPad), masked views rebuilt ×2, Sonnet raw ×2, Haiku raw, Sonnet masked views ×2 |
| P2 | 4B + Haiku judge (today's setup): raw ×3, unmasked views ×2 |
| P3 | Fully Mac: 4B seat + 4B judge, offline: raw ×3, masked views ×5 |
| P4 | 4B Mac seat + ThinkPad judge, offline: raw ×3, masked views ×5 |
| P5 | 9B Mac seat + ThinkPad judge, offline: masked views ×3, raw ×1 |
| P6 | ThinkPad seat + judge (Mac runs only idli), offline: masked views ×3 |
| P7 | 2B seat ×2; 4B + vocabulary router ×2 (masked views, ThinkPad judge, offline) |
| P8 | Repeats of the key arms until 10:00 |
| P9 | Leak check over every log, then the report |
