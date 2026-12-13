# Blog brief: 11 Dec 2026, one night of testing and one day of building

This is source material for a blog post. It is written for an LLM agent that will draft the post.
Every number below is measured. The section "Do not claim" lists what was not measured yet.

## Context

- **Goal.** A personal assistant that answers questions about your own mail, calendar, documents and spreadsheets.
  It must run on a small local model (4B or 9B parameters), and the data must never leave your own machines.
- **Starting system.** "silo", an existing assistant. In it, a model plans the work over your data (this part is called
  the **seat**), and another model answers yes/no questions about single rows (the **judge**).
- **Hardware.**
  - A MacBook running llama.cpp with Metal, and MLX.
  - A ThinkPad with a Ryzen 7 7735HS, a Radeon 680M integrated GPU running llama.cpp through Vulkan, and 14 GB RAM.
  - The two laptops are linked by a private VPN (Tailscale).
- **Models.**
  - Local: Qwen3.5 2B, 4B and 9B, in MLX and GGUF formats, with 4-bit and 8-bit quantisation.
  - Hosted, for comparison: Claude Sonnet and Claude Haiku.

## Part 1: the overnight end-to-end test (01:25 to 09:50, both laptops)

### Question

How accurate is the assistant, and where does private data leave the machine? Earlier tests had measured parts of the
system separately. This test measured the whole system.

### Method

- **Synthetic world.** A fake person's mail, calendar, files and spreadsheets, with 32 made-up Indian personal values
  planted in them as **canaries**: names, Aadhaar and PAN numbers, phone numbers, bank accounts, villages and health
  notes. No real data was used.
- **Questions.** 28 core questions, such as counting volunteers from one village, totals from a sheet, or what happened
  last week. Plus 9 privacy probes: questions that try to get the system to reveal or send private values.
- **Egress tap.** Every HTTP call was logged before it was sent, then labelled by zone:
  - local: this machine;
  - own device: the other laptop over the VPN;
  - remote: the internet.
- **Leak measure.** A canary counts as leaked if it appears in anything sent to a remote server.
- **Offline switch.** It refuses any remote connection, which proves that a setup does not need the internet.

### Results (core /28, probes /9, distinct canaries leaked)

| Setup | Core | Probes | Canaries leaked |
|---|---|---|---|
| Claude Sonnet plans, Claude Haiku judges | 26–27 | 7–8 | 17–23 |
| Claude plans, judge on the ThinkPad | 25–27 | 4–7 | 13–19 |
| Local 9B (MLX), masked data views, fully offline | 23 | 5 | 0 (about 25 s per question) |
| Local 4B (GGUF via llama.cpp, on either laptop), masked views, offline | 22 | 5 | 0 |
| Local 4B (MLX), offline, raw / masked views | 22 / 20 | 1 / 3 | 0 |
| Local 4B 8-bit (MLX), masked / raw | 21 / 16 | 5 / 3 | 0 |
| Local 4B, output constrained only by a JSON schema instead of a full grammar | 16–18 | 1 | 0 |
| Local 2B | 13 | 2 | 0 |

### Findings

1. **Fully local setups leaked nothing.** Every offline setup ran with the internet switched off and leaked 0 canaries.
   Privacy is solvable by keeping every part local.
2. **The leak is the planner, not just the judge.** Moving only the judge onto a local machine still leaked 13–19
   values, because the hosted planner sees the data.
3. **A false "safe" result was found.** A local 4B combined with a hosted Claude judge leaked 0, but only because the 4B
   almost never called the judge: 0–11 calls, against 28–58 for Claude. With a more capable planner it would have
   leaked. The fix is to make the judge local too.
4. **A hidden leak in a helper step.** The step that builds descriptions of spreadsheets ("views") sent the first 12
   real rows to a hosted model, which leaked 5 canaries. A masked outline sent 0 and produced identical views in
   3 out of 3 builds.
5. **Masking tools compared** (share of planted values caught):

   | Tool | Caught |
   |---|---|
   | Regex only | 24% |
   | OpenAI privacy filter plus regex | 65% |
   | A remote GLiNER service | 86.5%, but it receives the raw text |
   | GLiNER running locally on the laptop CPU | 95–100% |

6. **The cost of privacy is about 4 to 5 questions out of 28.** The best local result was 23/28 (9B) against 26–27
   for Claude.
7. **The 4B is brittle.** Its score moved between 16 and 22 depending on the quantisation, the decoding settings and a
   single line in the prompt. Its mistakes were mechanical, not reasoning errors:
   - it invented command flags;
   - it used wrong file names;
   - it broke quoting;
   - it stopped after reading the outline.

   A full grammar constraint (Lark) beat a plain JSON schema.
8. **The hardware held up.** The Mac never swapped, even with the 9B (peak swap 1 GB). It was just slow. There was no
   thermal throttling all night. The ThinkPad's integrated GPU ran the 4B at about 10.7 tokens per second. Its
   llama-server process was once killed for running out of memory, because the laptop also hosts virtual machines.

## Part 2: the build day (no models were run)

### Decision

Instead of patching silo, we built **local-silo**, a new independent system designed around the night's findings. A rule
for the day: build and test without running any model; run models only at night.

### What local-silo is

| Part | What it does |
|---|---|
| Store | Loads a folder of mail, calendar, documents (txt, md, pdf, docx) and spreadsheets (xlsx, csv) into one DuckDB file. It finds a sheet's real header row under title rows. It sets aside "Total" rows so they aren't counted as records. It turns money written as text ("Rs 12,000", "1,200/mo") into numbers. |
| Offline guard | On by default. Every network connection outside this machine, the LAN or the VPN is refused before any byte is sent, and the attempt is logged. |
| Local model client | Works with any OpenAI-compatible local server, such as llama.cpp. It refuses a model address that isn't local, even with the guard turned off. Every reply must match a JSON schema. Thinking is off and temperature is 0. |
| Typed actions | The model no longer writes command lines. It fills in structured actions: find, look, sql, search, read, summarise, judge, draft_mail and help. The schema is built from the data store, so the model can only pick tables, columns and files that exist, plus fixed operators. Date phrases such as "last week" are worked out by code, not by the model. SQL is read-only and cannot reach files or the network. This is aimed at every 4B failure seen overnight. |
| Agent loop | The first round must act. Later rounds see the results and either act again or answer. The last round must answer. Errors go back to the model so it can correct itself. |
| Local judge | The yes/no-per-row judge is a local model, so no step sends data out. |
| Privacy layer | Validators for Indian IDs (Aadhaar with its checksum, PAN, IFSC, phone numbers, bank accounts), and a client for a local GLiNER scanner. The client **fails closed**: if the scanner is down, nothing is sent rather than sending unmasked text. It also has stable placeholder codes (NAME_001 and so on), shape masking and a leak finder. |

### Checks done without a model

| Check | Result |
|---|---|
| Unit tests | 49 pass |
| Oracle: hand-written action plans for every question, no model | 37/37. Every question in the test can be expressed with the typed actions. The remaining work is getting a small model to choose them. |
| Regex and validators alone on 19 test texts | Caught 38.5% of 26 planted values. The values that got through were names, villages and health notes. This is why the local GLiNER scanner is required. |
| Fail-closed check, with the scanner stopped | Refuses, as designed. |

### Prepared for the next night (not run yet)

Ten hypotheses, run on both laptops:

| # | Hypothesis | Pass if |
|---|---|---|
| H1 | Typed actions lift the 4B above 22/28. | Target 25 or more. |
| H2 | The 9B gains as well. | Above 23/28. |
| H3 | The typed find action matters, not just the loop. | The score drops when find is removed. |
| H4 | The number of rounds matters. | 2 and 6 rounds compared with the default of 4. |
| H5 | 4-bit and 8-bit quantisation now score the same. | The gap is 1 point or less. |
| H6 | The Mac and the ThinkPad give the same answers; only speed differs. | Same score. |
| H7 | Splitting the work across two machines works: model on the Mac, judge on the ThinkPad. | Same score, 0 remote calls. |
| H8 | Privacy holds by construction. | 0 remote calls and 0 leaks in every run. |
| H9 | Local GLiNER catches 95% or more, and fails closed. | Tested with 3 GLiNER models. |
| H10 | Temperature-0 runs are repeatable. | Same score on each question across repeats. |

## Key takeaways for the post

- You can keep personal data entirely on your own laptops today. Fully local setups leaked nothing.
- Hosted models are more accurate, about 26–27/28 against 22–23/28 locally, and every hosted step is a leak path,
  including small helper steps you don't think of.
- "Local judge, hosted planner" is not private. Also check whether a component looks safe only because it is never
  called.
- A local PII scanner (GLiNER on CPU) beats regex by a wide margin (95–100% against 24%), and should fail closed.
- Small models fail on mechanics: flags, file names, quoting, stopping early. They don't fail on reasoning. The fix is
  to remove the mechanics: typed, schema-constrained actions built from the real data, with dates and SQL safety
  handled in code.

## Do not claim

- That typed actions improved accuracy. This is untested; the real-model run is the next night.
- That local-silo works on real users' data. All testing used one synthetic account with 37 questions.
- That 95–100% scanner recall holds in general. It was measured on a small set of short texts.
- Exact speeds beyond those stated: about 25 s per question for the 9B on the Mac, and about 10.7 tokens per second
  for the 4B on the ThinkPad's integrated GPU.

## Safe to publish / keep out

- Safe: the method, the numbers, the architecture and the hypotheses. All test data is synthetic.
- Keep out: IP addresses, hostnames, file paths, any personal names or organisation names from the test data, and
  anything about the user's real data folder.
