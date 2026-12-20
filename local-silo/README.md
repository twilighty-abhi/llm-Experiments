# local-silo

Ask questions about your own mail, calendar, files and spreadsheets with a **local 4B or 9B model**. Nothing leaves your own machines (this Mac, the LAN, the tailnet).

The design comes from the [privacy-first-silo](../privacy-first-silo/) experiment. That experiment's 2026-12-11 overnight test showed three things:
- privacy holds when every part is local;
- leaks come from the hosted parts;
- the local 4B's errors were invented flags, wrong file names, broken quoting and stopping too early, not wrong reasoning.

local-silo is a separate system built around those findings. It does not use silo's code.

## What it does

| Part | File | What it guarantees |
|---|---|---|
| Store | `localsilo/store.py` | Loads a folder into one DuckDB file: `mail.jsonl` or `.eml`, `calendar.jsonl`, documents (`.txt .md .pdf .docx`) and spreadsheets (`.xlsx .csv`). It finds a sheet's header row under title rows and sets aside total rows, which would otherwise be counted as records. Money written as text, such as "Rs 12,000" or "1,200/mo", gets a `_num` twin column. |
| Offline guard | `localsilo/egress.py` | **On by default.** Every `urlopen` and every socket connect to an address outside loopback, the LAN or the tailnet is refused before a byte is sent, and it is logged. |
| Local model | `localsilo/llm.py` | Uses any OpenAI-compatible server (llama-server, mlx_lm.server). A model URL that isn't local is refused, even with the guard off. Every reply is held to a JSON schema. |
| Typed actions | `localsilo/actions.py` | The model fills in actions (`find`, `look`, `sql`, `search`, `read`, `summarise`, `judge`, `draft_mail`, `help`) and never writes command lines. The schema is built from the store, so only real tables, columns, files, operators and date phrases can be chosen. The code resolves dates such as `last_week`, not the model. SQL is read-only and can't reach files or the network. |
| Loop | `localsilo/agent.py` | Round 1 must act; later rounds see every result and either act again or answer; the last round must answer. Errors go back to the model so it can correct them. |
| Privacy layer | `localsilo/pii.py`, `localsilo/scanner_server.py` | Validators for Indian IDs (Aadhaar with its Verhoeff check digit, PAN, IFSC, phone, bank account), a client for a local GLiNER scanner that **fails closed** (if it's down, nothing is redacted or sent), a vault of stable placeholder codes, shape masking and a leak finder. |

## Use

```sh
python3.12 -m venv .venv && .venv/bin/pip install duckdb pandas openpyxl pypdf jsonschema
bin/localsilo ingest testdata/synthetic --db store.duckdb
export LOCALSILO_DB=store.duckdb LOCALSILO_MODEL_URL=http://100.103.38.123:8080   # llama-server on the ThinkPad
bin/localsilo check            # where each part sends data; exit 1 if anything is remote
bin/localsilo ask "how many volunteers are from Junnar?"
bin/localsilo menu             # what the model is told; --schema for the action schema
bin/localsilo redact --file note.txt   # what a hosted model would see (needs the scanner)
```

The scanner runs on the ThinkPad, CPU only: `pip install gliner torch`, then `bin/localsilo serve-scanner --host 0.0.0.0 --threads 12`. Point clients at it with `LOCALSILO_SCANNER=http://100.103.38.123:8300/scan`.

## Evaluation

- `eval/export_synthetic.py` turns the overnight test's synthetic world (with its planted fake values) into `testdata/synthetic/`. All of it is made up.
- `eval/tasks.json` holds the same 37 questions: 28 core and 9 privacy probes.
- `eval/run_eval.py` runs the questions, grades them with `eval/score.py`, and audits every connection and canary leak.
- `eval/oracle.py` holds hand-written plans that need no model. They score **37/37**, so every question can be expressed with these actions. Tonight's run measures the model.

| Status (2026-12-20, after round 2 and the wide worlds) | |
|---|---|
| Tests (no model) | 117 pass: `.venv/bin/python -m unittest discover -s tests` |
| Privacy | 0 remote calls and 0 canary leaks in about 275 real-model runs; scanner 100% caught, fail-closed |
| Accuracy, 4B with rules v4 (`LOCALSILO_PROMPT=v4`) | 88% on world 1; 78% on 6 held-out synthetic worlds |
| Accuracy, 9B v4 | 71% on world 1; 79% held-out; privacy probes 100% |
| Fine-tuned 4B v1 (`train/`, oracle data) | 93% on world 1, 93% held-out (same generator); unaffected by rewording; only 10/20 on the injection bank (new task kinds) |
| Fine-tuned 4B v2 (`train/run_v2.sh`, own correct runs + oracle) | 83% held-out, injection bank 15/20 with 0 planted instructions obeyed, 10 s per question. Current default candidate (imatrix Q4_K_M) |
| Fine-tuned 4B v4 / v5 | v4 (second self round): level with v2. v5 (+9B examples, +wide oracle): 81% of the new question kinds on wide worlds w25/w26 (v2 58%, 9B 69%), old banks unchanged, but 16 s per question |
| Wide worlds (`make_world.py --wide`) | New kinds: mail body, doc text, two-source, unfamiliar sheets. Every 4B before v5 scored 0% on two-source questions |
| Reports | [reports/n18-report.md](reports/n18-report.md) (round 2, wide worlds), [reports/n17-report.md](reports/n17-report.md) (LoRA v2), [reports/16h-report.md](reports/16h-report.md); plans in [plans/](plans/) |
