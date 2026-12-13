# llm-experiments

Local LLM experiments, one folder per experiment.

| Folder | What |
|---|---|
| [`privacy-first-silo/`](privacy-first-silo/) | Privacy-first local-LLM harness and the idli/silo "seat" study (Dec 2026): masking layer, NGO spreadsheet benchmarks, grammar-constrained decoding, LoRA distillation, reports and research. Start with its `HANDOFF.md`. |
| [`local-silo/`](local-silo/) | A separate local-only assistant over your own mail, calendar, files and sheets, built from the end-to-end test's findings: offline guard on by default, local 4B/9B with typed actions, a fail-closed GLiNER scanner. Start with its `README.md`; tonight's test is `local-silo/plans/night-2-plan.md`. |
| [`learning/`](learning/) | Learning material on LLMs, privacy and safety. The study plan is [`learning/learning-path.md`](learning/learning-path.md). |

## Data

All data in this repo is **synthetic**: made-up people, mail, calendars, files and spreadsheets, with fake ID numbers
planted as canaries to detect leaks. Names may coincide with real common Indian names; they are not real records.

One early experiment (`privacy-first-silo`, the irrigation benchmark) ran on a real NGO workbook. That workbook, the
masked copies and everything derived row by row from it stay on the author's machine (`SENSITIVE_LOCAL_ONLY/`, git
ignored). Only the code, scores and aggregate findings are published.

Licence: MIT (`LICENSE`). Code copied from [bprashanth/silo](https://github.com/bprashanth/silo) keeps its MIT licence;
see `privacy-first-silo/code/silo-slm-seat/NOTICE.md`.
