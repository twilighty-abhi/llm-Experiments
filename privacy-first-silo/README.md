# privacy-first-silo

Privacy-first local-LLM harness experiments (Dec 2026): masking layer, a messy NGO spreadsheet benchmark (local Qwen
vs Claude), the idli-style restricted-tools split, and the idli "seat" study (grammar, routing, views, LoRA distillation).

**Start with [`HANDOFF.md`](HANDOFF.md).** Then read the two PDFs in `reports/`.

| Folder | What |
|---|---|
| `reports/` | Final PDFs and markdown reports |
| `research/` | Four cited research lanes + the io 100-sheet benchmark design |
| `code/privacy-harness-spike/` | Masking harness, irrigation benchmark, tools bench, PDF builder |
| `code/silo-slm-seat/` | idli seat benchmark (`silo/benchmarks/slm_seat`), training data, adapters, all run results |
| `data-synthetic/` | Synthetic idli stores for the evaluation world |
| `skills/local-llm/` | Hermes skill: procedures and pitfalls |
| `env/` | pip freezes of the venvs |
| `SENSITIVE_LOCAL_ONLY/` | **Real data. Local only.** Ignored by git. |

Bottom line: use **Qwen3.5-4B + escape-safe grammar-constrained decoding + typed actions over clean views**, with
Claude used offline on masked schemas. Fine-tune only behind a benchmark gate. Details in `HANDOFF.md` §2 and §7.5.

Recreate the working layout: `./setup.sh`. This is a local git repo with no remote; don't push `SENSITIVE_LOCAL_ONLY/`.
