# llm-experiments

Local LLM experiments, one folder per experiment.

| Folder | What |
|---|---|
| [`privacy-first-silo/`](privacy-first-silo/) | Privacy-first local-LLM harness and the idli/silo "seat" study (Dec 2026): masking layer, NGO spreadsheet benchmarks, grammar-constrained decoding, LoRA distillation, reports and research. Start with its `HANDOFF.md`. |
| [`local-silo/`](local-silo/) | A separate local-only assistant over your own mail, calendar, files and sheets, built from the end-to-end test's findings: offline guard on by default, local 4B/9B with typed actions, a fail-closed GLiNER scanner. Start with its `README.md`; tonight's test is `local-silo/plans/night-2-plan.md`. |
| [`learning/`](learning/) | Learning material on LLMs, privacy and safety. The study plan is [`learning/learning-path.md`](learning/learning-path.md). |

Real data lives only in `privacy-first-silo/SENSITIVE_LOCAL_ONLY/` and is git-ignored. Never push it.
