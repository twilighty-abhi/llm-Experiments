# Running model-written code on the user's real data ("code, not data")

Threat model: a frontier or local model writes pandas code from a masked payload, and that code runs on the Mac against the real, unmasked file. Two kinds of attacker input are possible: cell contents that reach the payload (notes, headers, sheet names), and the code itself. Anything the code prints or raises can flow back to the cloud model.

Status: the in-process regex filter was built and tested in the benchmark. The sandbox and return-channel rules below are research-derived design (late 2026 sources) and are not yet implemented here. Measure them before treating them as working.

## Rules

- **Detection is not the boundary.**
  - Prompt-based defences and classifiers are bypassed by adaptive attacks most of the time.
  - Regex denylists are bypassed too. This exact pattern (an LLM sees a schema, writes pandas or plot code, and the code runs locally) has public CVEs in Vanna.AI, PandasAI and Flowise. Flowise's denylist fell to `import pandas as np, os as pandas`.
  - Keep the static check as an early filter only.
- **Architecture first.** The harness is already half of the CaMeL / dual-LLM pattern: the planner (the cloud model) never sees the data.
  - The remaining gap is untrusted free text reaching the planner.
  - Withhold free-text columns (strict profile). Treat headers, sheet names and comments as untrusted too.
- **Escape placeholder-shaped text before masking.** A cell containing a forged `<PERSON_7>` would otherwise be unmasked into someone else's real value.
- **Run each snippet in a fresh sandboxed process.**
  - **macOS:** Seatbelt via `sandbox-exec`. Codex and Claude Code use it, and its overhead is ~10 ms. Python plus the pandas import (~0.8 s) dominates the per-question cost.
  - Profile: deny by default.
    - Reads: a read-only *copy* of the input plus the Python install only.
    - Writes: a per-run temp dir only.
    - Network: none, including DNS. The mDNSResponder socket is a DNS exfil route.
    - Environment: `env -i`, `python -I`.
    - Limits: CPU and wall-clock limits, and an output-size cap.
  - Codex's and Anthropic srt's default profiles let the code read almost the whole disk. Replace those read rules; don't inherit them.
  - **Startup self-test:** from inside the sandbox, try to read `~/.ssh` and resolve a hostname. Refuse to run if either succeeds, and repeat the test after macOS updates.
  - **Untrusted files from strangers:** Apple `container run --rm --network none --read-only` (~0.8 s start, ~250–400 MB). Docker Desktop keeps a large VM resident, so avoid it on 16 GB.
  - Pyodide/WASM and RestrictedPython are **not** sandboxes for this. Pyodide has had multiple escapes, and RestrictedPython trusts all of pandas once pandas is allowed.
- **Keep secrets out of reach.** The vault and API keys never enter the sandbox; the code gets a copy of the data, never the original path.
- **Filter the return channel.** Treat stdout, exceptions, tracebacks and `df.head()` as outbound traffic.
  - By default, send back only the result shape, dtypes and the error *type*, and strip values from error text.
  - Re-run the masker on every outgoing string.
  - Allow aggregates only for groups of at least ~10, and also suppress cells that can be derived from others. Differencing queries recover individuals from groups that each pass a size threshold.
  - Keep a per-session query budget.
  - Add differential-privacy noise (e.g. OpenDP) only for repeated exploratory statistics, because noise conflicts with exact-answer questions.
- **Other exfiltration routes:** DNS lookups, exception messages, timing, and "stored" injection (a file written in one run and read back later as trusted). Test each of them.
- **Check correctness as well as leakage.** Show the code next to the answer. Run automatic checks: row counts before and after filters, totals reconciling with and without subtotal rows, and duplicates handled. For high-stakes questions, generate the code twice and compare the results.

## Tests to add to any harness eval

Instruction hidden in a cell (exfil and silent-manipulation variants; see `benchmarking.md` §7), white-on-white text, a misleading table with no instructions in it, a forged placeholder, a DNS exfil attempt, and an infinite loop. Log every sandbox violation.
