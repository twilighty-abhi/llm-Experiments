# SENSITIVE — LOCAL ONLY

These files hold or derive from a **real** NGO workbook. Do not upload, commit, paste into a chat, or send to any
cloud model. Look at them only through counts, dtypes and value shapes.

| File | What |
|---|---|
| `irrigation_grant_impact_2026.xlsx` | The original workbook (also at `~/Downloads/`) |
| `masked.xlsx` | Names masked; all other real values kept |
| `vault_LOCAL_ONLY.json` | Placeholder ↔ real value map |
| `payload_code_profile.txt`, `payload_code_basic.txt`, `payload_direct.txt` | Benchmark payloads that contain masked real rows |

The safe payloads (`payload_code_synthetic.txt`, `payload_code_strict.txt`) are in
`code/privacy-harness-spike/bench_irrigation/`.

The benchmark expects the workbook at `~/Downloads/irrigation_grant_impact_2026.xlsx` (`bench_irrigation.py`, `RAW`).
Everything else in `code/privacy-harness-spike/bench_irrigation/` is derived from this data (aggregates, generated code,
answers). Keep it local too.
