# Plan: using the hackerspace GPU (for later)

Status: **saved for later, nothing built yet.** Written 2026-12-13.

## The machine

| | |
|---|---|
| GPU | NVIDIA RTX 4000 SFF Ada: 20 GB GDDR6, about 280 GB/s, 70 W cap |
| Access | SSH on the hackerspace local network only, so only while Abhi is there |
| Ownership | Shared, not ours. **Synthetic data only, never `SENSITIVE_LOCAL_ONLY/`.** Everything goes in one folder in our home directory. No secrets. Clean up when finished. |

## Expected speed (estimates from specs; a 10-minute speed test replaces them)

| | Laptops today | GPU, one question at a time | GPU, 8 in parallel |
|---|---|---|---|
| 4B generation | ThinkPad about 10.7 tokens/s | about 70–85 tokens/s | |
| One 4B run (37 questions) | Mac about 12 min, ThinkPad 35–45 min | about 5–6 min | about 1–2 min |
| One 9B run | Mac about 25 min | about 10–12 min | about 3–4 min |
| Night-2 plan (about 12 runs plus the scanner) | about 8 h on two laptops | about 1.5–2 h | about 30–45 min |
| Scanner tests (GLiNER) | about 20 min on CPU | about 1–2 min | |

What fits in 20 GB:
- 4B or 9B at 4-bit or 8-bit, with 8 parallel slots;
- the unquantised 16-bit 4B (about 8 GB), as a reference for how much quantisation costs;
- a model of about 14B at 4-bit, as a ceiling reference without Claude;
- a LoRA fine-tune of the 4B (a few hours; the 70 W cap makes it about twice as slow as a full card);
- the 9B only with QLoRA (training on top of the 4-bit model).

## Design: the GPU lane runs entirely on the box

The Mac leaves when Abhi leaves, so the GPU lane must not depend on it. The eval, llama-server and the scanner all run on
the box under tmux or nohup. Results are copied back on the next visit. The offline guard treats the hackerspace network
as local, which is fine for synthetic data.

## What to build (without running a model)

1. **Parallel questions** in `eval/run_eval.py`: `--workers N`, with each worker using its own read-only DuckDB connection. Test it with the scripted model. (The Mac can use this too, with `-np 2`.)
2. **`eval/gpu/setup.sh`**: in `~/local-silo`, no root needed.
   - Check `nvidia-smi`, the CUDA toolkit and free disk space.
   - Build llama.cpp b13144 with `-DGGML_CUDA=ON`.
   - Create a Python 3.12 venv with duckdb, pandas, openpyxl, pypdf, jsonschema, gliner and torch (CUDA build).
   - Copy the GGUFs from the Mac over the LAN, or download them if the box has internet.
3. **`eval/gpu/gpu_session.py --hours N`**:
   - start the server and the scanner;
   - work through a job list in priority order, swapping models between jobs;
   - write `runs/gpu-<date>/` and a report;
   - stop at the deadline, and log GPU memory, power and temperature every 15 s.
4. **Job lists for each length of visit:**

   | Visit | Jobs |
   |---|---|
   | 15 min | Speed test; check the server accepts the action schema; one 4B run |
   | 1–2 h | The night-2 plan with 3–5 repeats each (4B Q4, 4B Q8, 9B, no-`find`, rounds 2 and 6); scanner tests on the GPU |
   | Left overnight | The above, plus 16-bit 4B, 6-bit models and a 14B reference; then a LoRA fine-tune of the 4B with a before-and-after eval |
5. **Optional third lane in `night2.py`** (`--gpu-host`), for times when the Mac is also on the hackerspace network.
6. **`eval/gpu/cleanup.sh`**: removes `~/local-silo` from the box.

## How the three machines would split the work

| Machine | Role |
|---|---|
| GPU box | Most runs, repeats, settings sweeps and fine-tuning |
| Mac | The target-hardware check: real 4B and 9B speed on a laptop; Mac-against-GPU score agreement |
| ThinkPad | The second laptop check; the judge for the two-machine setup |

## Needed on the first visit

- The box's hostname or IP and our username.
- Whether it has internet access.
- Confirmation that nobody else needs the GPU for those hours.
