# Spike: privacy-first harness on a 16 GB M5 Mac

**Question:** Can a Mac with 16 GB of memory run (a) a local PII masking layer and (b) a ~9B model that routes requests, works on the data locally, and safely escalates masked requests to a frontier model?

Everything here runs locally. No cloud model was called. The "frontier" step is stood in for by the local model, which sees only the masked payload.

## Files
| File | What it is |
|---|---|
| `make_sample.py` | Builds a synthetic 30-row transactions sheet (names, emails, phones, PAN, UPI, free-text notes with Aadhaar, DOB, address, etc.) plus a ground-truth list of 47 sensitive values |
| `harness.py` | Detection → column policy → vault masking → leak check → router → code-from-masked-schema → rehydration → local summary, with speed and memory logging |
| `opf_fastmoe.py` | Drop-in patch: OpenAI Privacy Filter MoE grouped by expert. ~10× faster on CPU, identical spans (`test_fastmoe.py`) |
| `results/log_final.txt` | Final run log (4B via Ollama and 9B 4-bit via mlx-lm) |
| `results/masked_transactions.xlsx` | What the masked sheet looks like |
| `results/frontier_payload_example.json` | Exactly what would leave the machine |
| `results/vault_LOCAL_ONLY.json` | Placeholder → real value map (never sent anywhere) |

Run it: `.venv/bin/python harness.py --models qwen3.5:4b-mlx,mlx:mlx-community/Qwen3.5-9B-4bit`

## Results

### Masking layer (OpenAI Privacy Filter + regex + vault)
- **Leaks:** 0 of 184 sensitive occurrences survived. Without the first-name alias rule, 4 of 184 got through: "Rahul's wife…" in a note. The outbound payload contains 0 ground-truth values.
- **Column policy picked automatically:** name, email, phone, PAN and UPI columns are masked whole, `notes` is scanned per cell, and dates, cities, categories and amounts are kept.
- **False positives fixed with policy rules:**
  - The model labelled bare amounts (`27751.69`) as phone numbers, so numeric columns now use regex only.
  - Transaction dates were labelled `private_date`, so date columns are kept unless they look like DOB.
- **Speed:** with the stock code the Privacy Filter took 37 s for 3k characters on CPU. With `opf_fastmoe.py` it takes 3.4 s, with identical spans. A whole-sheet profile plus mask takes about 2–6 s. Loading takes 3–10 s. Memory use is about 2.5–3.5 GB.

### Local model (M5, 16 GB, normal apps open, 5–10 GB of swap already in use)
| | Ollama `qwen3.5:4b-mlx` | Ollama `qwen3.5:9b-mlx` | mlx-lm `Qwen3.5-9B-4bit` |
|---|---|---|---|
| Weights in memory | 4.1–5.2 GB | 8.9 GB | 5.0 GB (6.6 GB peak) |
| Generation speed | ~30 tok/s | 3–4 tok/s, then stalled (swap thrash) | ~18 tok/s |
| Prompt processing speed | ~530 tok/s | n/a | ~250–295 tok/s |
| Router (8 requests) | 8/8 | killed | 8/8 routes, 6/8 invalid JSON |
| pandas from the masked schema, first try | 2/5 | n/a | 3/5 |
| after one self-repair retry | 5/5 | n/a | 3/5 |
| Thinking ON, one routing call | 162 s / 2.1k tok | n/a | 129 s / 2.0k tok |

The round trip worked. The model wrote a reply using `<PERSON_5>`, `<PERSON_8>` and `<PHONE_9>`, and those were restored to the real values locally.

## Verdict: PARTIAL

### What worked
- The masking layer is fast enough and caught everything on this test set once the policy rules were added.
- "Code, not data": a model that only ever saw masked rows wrote pandas code that ran correctly on the real sheet locally.
- A 9B runs on this Mac only as a 4-bit build through mlx-lm (about 5 GB). Use that build, not Ollama's 8.9 GB tag.

### What didn't
- Ollama's default `9b-mlx` doesn't fit next to everyday apps on 16 GB.
- Without constrained decoding, the 9B-4bit often produced invalid JSON (it dropped a closing quote).
- On these 5 coding tasks the 9B-4bit was no better than the 4B. It failed two of them even with a retry: once it wrote masking code instead of the query, and once it had a `df[mask] & (...)` precedence bug.

### Caveats
- The sheet is synthetic and small, and n=5 coding tasks is too few to rank the models. These are smoke-test numbers.
- The same phone written in two formats got two different placeholders. Normalise values before the vault lookup.

### Recommendation for the real build
1. Keep the Privacy Filter with the fastmoe patch and the regex/policy layer. Normalise phones and IDs before the vault lookup. Keep a human approval step on outbound payloads.
2. Use the 4B for routing and tool steps: it's twice as fast, Ollama can constrain its JSON output, and it scored 5/5 with a retry. Use the 9B-4bit (mlx-lm) for heavier local work. Keep thinking off except where accuracy matters.
3. Build a 50–100 question eval from your own sheets. It decides 4B vs 9B, and it becomes the fine-tuning dataset: router labels, tool calls, and pandas-from-schema.
4. Fine-tune by prototyping LoRA on the 4B locally and doing the real 9B run on a rented ≥24 GB GPU with Unsloth (bf16 LoRA).
