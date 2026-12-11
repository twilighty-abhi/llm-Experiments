"""Privacy-first harness spike.

Pipeline on a synthetic spreadsheet:
  1. Detect PII locally (OpenAI Privacy Filter + regex for Indian IDs) and pick a per-column policy.
  2. Mask into reversible placeholders kept in a local vault; measure leaks against ground truth.
  3. Local Qwen routes each request LOCAL vs FRONTIER.
  4. "Code, not data": a model that sees ONLY the masked payload writes pandas code,
     which runs locally on the real sheet. Answers checked against ground truth.
  5. Round trip: a reply full of placeholders is rehydrated locally.
Speed and memory are recorded throughout. Nothing here calls a cloud model.
"""
import argparse, json, os, re, subprocess, time, resource
from collections import Counter

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
OLLAMA = "http://localhost:11434"
os.makedirs(OUT, exist_ok=True)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


def sys_free_pct():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage: (\d+)%", out)
    return int(m.group(1)) if m else None


def swap_used_gb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return round(float(m.group(1)) / 1024, 2) if m else None


# ------------------------------------------------------------------ detection
OPF_MAP = {"private_person": "PERSON", "private_email": "EMAIL", "private_phone": "PHONE",
           "private_address": "ADDRESS", "private_url": "URL", "private_date": "DATE",
           "account_number": "ACCOUNT", "secret": "SECRET"}
REGEXES = [  # structured formats the model may not know (Indian IDs, UPI)
    ("EMAIL", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ("UPI", r"\b[\w.-]{2,}@[A-Za-z]{2,}\b(?!\.)"),
    ("GOVT_ID", r"\b[A-Z]{5}\d{4}[A-Z]\b"),                      # PAN
    ("GOVT_ID", r"(?<!\d)\d{4}[ -]\d{4}[ -]\d{4}(?!\d)"),         # Aadhaar
    ("PHONE", r"(?<![\w])(?:\+91[\s-]?)?(?:0\d{2,4}[\s-]?\d{3,4}[\s-]?\d{4}|[6-9]\d{4}[\s-]?\d{5})(?!\d)"),
    ("ACCOUNT", r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),              # card / account numbers
]
LABEL_PRIORITY = {"regex": 1, "opf": 0, "vault": 2}


def resolve(spans):
    """Keep non-overlapping spans: longest first, ties -> vault > regex > opf."""
    spans = sorted(spans, key=lambda s: (-(s[1] - s[0]), -LABEL_PRIORITY[s[3]], s[0]))
    taken, out = [], []
    for s in spans:
        if all(s[1] <= t[0] or s[0] >= t[1] for t in taken):
            taken.append(s); out.append(s)
    return sorted(out)


class Detector:
    def __init__(self, device="cpu"):
        if device != "cpu":
            os.environ["OPF_MOE_TRITON"] = "0"  # triton is CUDA-only
        import opf_fastmoe  # noqa: F401  grouped-expert MoE, ~10x faster on CPU, same spans
        from opf._api import OPF
        self.opf = OPF(device=device)
        self.calls, self.seconds, self.chars = 0, 0.0, 0

    def detect(self, text, use_model=True):
        spans = []
        if use_model and text.strip():
            t = time.time()
            r = self.opf.redact(text)
            self.calls += 1; self.seconds += time.time() - t; self.chars += len(text)
            for s in r.detected_spans:
                assert text[s.start:s.end] == s.text, (s, text[s.start:s.end])
                spans.append((s.start, s.end, OPF_MAP.get(s.label, s.label.upper()), "opf"))
        for label, pat in REGEXES:
            spans += [(m.start(), m.end(), label, "regex") for m in re.finditer(pat, text)]
        return resolve(spans)

    def detect_lines(self, lines, prefix="", use_model=True):
        """Run one forward pass over many short values; return spans per line (value offsets)."""
        doc, offs = "", []
        for ln in lines:
            start = len(doc) + len(prefix)
            doc += prefix + ln + "\n"
            offs.append((start, start + len(ln)))
        spans = self.detect(doc, use_model=use_model)
        per = [[] for _ in lines]
        for s in spans:
            for i, (a, b) in enumerate(offs):
                if s[0] >= a and s[1] <= b:
                    per[i].append((s[0] - a, s[1] - a, s[2], s[3]))
                    break
                if s[0] < b and s[1] > a:  # span bleeds over the column prefix/newline: clip it
                    per[i].append((max(s[0], a) - a, min(s[1], b) - a, s[2], s[3]))
                    break
        return per


# ------------------------------------------------------------------ vault
class Vault:
    def __init__(self):
        self.fwd, self.rev, self.n = {}, {}, Counter()

    def ph(self, value, label):
        key = value.strip()
        if key not in self.fwd:
            self.n[label] += 1
            p = f"<{label}_{self.n[label]}>"
            self.fwd[key], self.rev[p] = p, key
        return self.fwd[key]

    def rehydrate(self, text):
        return re.sub(r"<[A-Z_]+_\d+>", lambda m: self.rev.get(m.group(0), m.group(0)), text)


# ------------------------------------------------------------------ policy + masking
DOB_HINT = re.compile(r"dob|birth", re.I)
COLUMN_KEEP_LABELS = {"DATE"}  # transaction dates are business data; only DOB-like columns get masked


def profile_columns(df, det, sample=20):
    policies = {}
    for col in df.columns:
        vals = [str(v) for v in df[col].dropna().astype(str).unique() if str(v).strip()][:sample]
        if not vals:
            policies[col] = {"policy": "KEEP", "coverage": 0}; continue
        # Numeric columns: regex only. In a bare list the model labels amounts like 27751.69 as phones.
        numeric = pd.api.types.is_numeric_dtype(df[col])
        per = det.detect_lines(vals, prefix=f"{col}: ", use_model=not numeric)
        covered, labels = 0, Counter()
        for v, sp in zip(vals, per):
            chars = sum(e - s for s, e, *_ in sp)
            if chars >= 0.8 * len(v):
                covered += 1
            labels.update(l for *_, l, _src in [(s[0], s[1], s[2], s[3]) for s in sp])
        cov = covered / len(vals)
        label = labels.most_common(1)[0][0] if labels else None
        avg_len = float(np.mean([len(v) for v in vals]))
        if cov >= 0.6 and label in COLUMN_KEEP_LABELS and not DOB_HINT.search(col):
            pol = "KEEP"; why = f"{label} column kept by policy"
        elif cov >= 0.6:
            pol = "MASK_COLUMN"; why = f"{cov:.0%} of values are {label}"
        elif pd.api.types.is_string_dtype(df[col]) and (labels or avg_len > 20):
            pol = "SCAN_CELLS"; why = f"free text, {sum(1 for s in per if s)} of {len(vals)} sampled values contain PII"
        else:
            pol = "KEEP"; why = "no PII detected"
        policies[col] = {"policy": pol, "label": label, "coverage": round(cov, 2),
                         "avg_len": round(avg_len, 1), "why": why}
    return policies


def mask_frame(df, policies, det, vault, first_name_alias=True):
    m = df.copy().astype(object)
    # 1) whole-column masking first, so the vault knows these identities
    for col, p in policies.items():
        if p["policy"] == "MASK_COLUMN":
            m[col] = [vault.ph(str(v), p["label"]) if pd.notna(v) and str(v).strip() else v for v in df[col]]
    # 1b) known-entity aliases: a customer's unique first name maps to the same placeholder
    if first_name_alias:
        persons = [k for k, v in vault.fwd.items() if v.startswith("<PERSON_") and " " in k]
        firsts = Counter(k.split()[0] for k in persons)
        for k in persons:
            f = k.split()[0]
            if firsts[f] == 1 and len(f) >= 3 and f not in vault.fwd:
                vault.fwd[f] = vault.fwd[k]
    # 2) free-text cells: model + regex spans, plus exact matches of anything already in the vault
    known = sorted(vault.fwd, key=len, reverse=True)
    for col, p in policies.items():
        if p["policy"] != "SCAN_CELLS":
            continue
        uniq = [v for v in df[col].dropna().astype(str).unique() if v.strip()]
        per = det.detect_lines(uniq)
        repl = {}
        for v, spans in zip(uniq, per):
            spans = list(spans)
            for k in known:
                if len(k) >= 3:
                    for mm in re.finditer(r"(?<!\w)" + re.escape(k) + r"(?!\w)", v):
                        lab = vault.fwd[k].strip("<>").rsplit("_", 1)[0]
                        spans.append((mm.start(), mm.end(), lab, "vault"))
            out = v
            for s, e, lab, _ in sorted(resolve(spans), reverse=True):
                out = out[:s] + vault.ph(v[s:e], lab) + out[e:]
            repl[v] = out
        m[col] = [repl.get(str(v), v) if pd.notna(v) else v for v in df[col]]
    return m


def leak_check(df, masked, truth):
    pairs, leaks = 0, []
    for col in df.columns:
        S = lambda s: s.map(lambda v: "" if pd.isna(v) else str(v))  # pandas 3 keeps NaN under astype(str)
        for orig, msk in zip(S(df[col]), S(masked[col])):
            for t in truth:
                if t in orig:
                    pairs += 1
                    if t in msk:
                        leaks.append({"column": col, "value": t, "masked_cell": msk})
    return pairs, leaks


# ------------------------------------------------------------------ LLM backends
_MLX = {}


def chat_mlx(repo, messages, think=False, max_tokens=2048, sampling=None):
    """In-process mlx-lm backend (model id prefixed with 'mlx:')."""
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler, make_logits_processors
    t0, load_s = time.time(), 0.0
    if repo not in _MLX:
        _MLX.clear(); mx.clear_cache()
        _MLX[repo] = load(repo); load_s = time.time() - t0
    model, tok = _MLX[repo]
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=think)
    text, last = "", None
    if sampling:   # e.g. Qwen's recommended non-thinking settings instead of greedy decoding
        sampler = make_sampler(temp=sampling["temperature"], top_p=sampling["top_p"], top_k=sampling["top_k"])
        procs = make_logits_processors(presence_penalty=sampling.get("presence_penalty"))
    else:
        sampler, procs = make_sampler(temp=0.0), None
    for r in stream_generate(model, tok, prompt, max_tokens=6000 if think else max_tokens,
                             sampler=sampler, logits_processors=procs):
        text += r.text; last = r
    thinking = None
    if "</think>" in text:
        thinking, text = text.split("</think>", 1)
    st = {"wall_s": round(time.time() - t0, 2), "load_s": round(load_s, 2),
          "prompt_tokens": last.prompt_tokens, "prompt_tok_s": round(last.prompt_tps, 1),
          "gen_tokens": last.generation_tokens, "gen_tok_s": round(last.generation_tps, 1),
          "mlx_peak_gb": round(last.peak_memory, 2)}
    return text.strip(), thinking, st


def chat(model, messages, think=False, fmt=None, num_ctx=8192, num_predict=-1, sampling=None):
    if model.startswith("mlx:"):
        return chat_mlx(model[4:], messages, think, max_tokens=num_predict if num_predict > 0 else 2048, sampling=sampling)
    body = {"model": model, "messages": messages, "stream": False, "think": think,
            "keep_alive": "15m", "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict, **(sampling or {})}}
    if fmt:
        body["format"] = fmt
    t = time.time()
    r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=900)
    r.raise_for_status(); r = r.json()
    wall = time.time() - t
    ec, ed = r.get("eval_count") or 0, (r.get("eval_duration") or 0) / 1e9
    pc, pd_ = r.get("prompt_eval_count") or 0, (r.get("prompt_eval_duration") or 0) / 1e9
    st = {"wall_s": round(wall, 2), "load_s": round((r.get("load_duration") or 0) / 1e9, 2),
          "prompt_tokens": pc, "prompt_tok_s": round(pc / pd_, 1) if pd_ else None,
          "gen_tokens": ec, "gen_tok_s": round(ec / ed, 1) if ed else None}
    return r["message"].get("content", ""), r["message"].get("thinking"), st


def ollama_ps(model=""):
    if model.startswith("mlx:"):
        import mlx.core as mx
        return f"mlx-lm in-process: active {mx.get_active_memory()/1e9:.2f} GB, peak {mx.get_peak_memory()/1e9:.2f} GB"
    return subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout.strip()


def unload(model):
    if model.startswith("mlx:"):
        import mlx.core as mx
        _MLX.clear(); mx.clear_cache(); return
    requests.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    time.sleep(2)


ROUTER_SYS = """You are the router inside a privacy-first assistant that runs on a 16 GB laptop.
Decide whether a request about the user's spreadsheet can be handled LOCAL (by a small 9B model that
can write pandas code and read the data) or needs a FRONTIER model (which only ever sees masked data).
LOCAL: lookups, filters, counts, aggregations, simple summaries of the data, short drafting (messages, emails).
FRONTIER: deep multi-step analysis or strategy, long expert reports, production-grade software engineering,
specialised domain knowledge (tax, legal, medical), or anything a small model would likely get wrong.
Reply with JSON only, exactly: {"route": "LOCAL" or "FRONTIER", "reason": "<one sentence>"}"""
ROUTER_FMT = {"type": "object", "properties": {"route": {"type": "string", "enum": ["LOCAL", "FRONTIER"]},
                                               "reason": {"type": "string"}}, "required": ["route", "reason"]}
ROUTE_CASES = [
    ("What's the total amount spent per category?", "LOCAL"),
    ("Which customer spent the most this month?", "LOCAL"),
    ("Summarise the complaints mentioned in the notes column.", "LOCAL"),
    ("Draft a short apology message for the customer whose item arrived damaged.", "LOCAL"),
    ("How many orders were paid by UPI from Bengaluru?", "LOCAL"),
    ("Design a customer-segmentation and retention strategy from this data, with cohort analysis, "
     "a 90-day experiment plan and expected ROI.", "FRONTIER"),
    ("Explain the GST and TDS implications of refunding these orders under current Indian tax rules.", "FRONTIER"),
    ("Write a production-grade Python service with tests that reconciles these transactions against "
     "our bank's MT940 statement files.", "FRONTIER"),
]

CODE_SYS = """You write pandas code. A DataFrame `df` matching the schema below is already loaded.
Values like <PERSON_3> or <EMAIL_2> are privacy placeholders: the real `df` holds the real values,
so never hard-code placeholders. Assign the final answer to a variable named `result`.
Reply with one ```python code block and nothing else. No imports other than pandas/numpy, no I/O."""
CODE_CASES = [
    ("Total amount_inr per category, sorted descending. result = pandas Series indexed by category.",
     lambda d: d.groupby("category")["amount_inr"].sum().sort_values(ascending=False)),
    ("Which customer has the highest total spend? result = (customer_name, total_amount) tuple.",
     lambda d: (lambda s: (s.idxmax(), s.max()))(d.groupby("customer_name")["amount_inr"].sum())),
    ("How many transactions were paid via UPI by customers in Bengaluru? result = int.",
     lambda d: int(((d.payment_method == "UPI") & (d.city == "Bengaluru")).sum())),
    ("Average amount_inr per payment_method, rounded to 2 decimals. result = dict {payment_method: average}.",
     lambda d: d.groupby("payment_method")["amount_inr"].mean().round(2).to_dict()),
    ("txn_ids whose notes mention a complaint (case-insensitive). result = sorted list of txn_id strings.",
     lambda d: sorted(d[d.notes.fillna("").str.contains("complaint", case=False)].txn_id.tolist())),
]


def same(a, b):
    try:
        if isinstance(b, pd.Series):
            a = pd.Series(a) if isinstance(a, dict) else a
            return list(a.index) == list(b.index) and np.allclose(a.values.astype(float), b.values.astype(float))
        if isinstance(b, dict):
            a = a.to_dict() if isinstance(a, pd.Series) else dict(a)
            return set(a) == set(b) and all(abs(float(a[k]) - float(b[k])) < 0.011 for k in b)
        if isinstance(b, tuple):
            return a[0] == b[0] and abs(float(a[1]) - float(b[1])) < 0.01
        if isinstance(b, list):
            return sorted(list(a)) == b
        return int(a) == b
    except Exception:
        return False


def run_code(code, df):
    if re.search(r"\b(os|sys|subprocess|socket|requests|open|eval|exec|__import__)\b", code):
        return None, "refused: unsafe token in generated code"
    ns = {"pd": pd, "np": np, "df": df.copy()}
    try:
        exec(code, ns)
        return ns.get("result"), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3.5:9b-mlx,qwen3.5:4b-mlx")
    ap.add_argument("--opf-device", default="cpu")
    ap.add_argument("--think-models", default="", help="comma list of models to run the thinking-ON latency test on")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    R = {"models": {}, "free_mem_pct_start": sys_free_pct(), "swap_gb_start": swap_used_gb()}

    df = pd.read_excel(os.path.join(HERE, "sample_transactions.xlsx"))
    truth = json.load(open(os.path.join(HERE, "ground_truth_sensitive.json")))
    log(f"Loaded sheet: {df.shape[0]} rows x {df.shape[1]} cols; {len(truth)} known sensitive values")

    # ---- 1+2: detection, policy, masking
    t = time.time(); det = Detector(args.opf_device); det.detect("warm up: Alice Smith"); load = time.time() - t
    t = time.time(); policies = profile_columns(df, det); t_prof = time.time() - t
    # baseline: detector + vault exact matches only (no first-name aliases)
    base = mask_frame(df, policies, det, Vault(), first_name_alias=False)
    base_pairs, base_leaks = leak_check(df, base, truth)
    vault = Vault()
    t = time.time(); masked = mask_frame(df, policies, det, vault); t_mask = time.time() - t
    pairs, leaks = leak_check(df, masked, truth)
    R["masking"] = {"opf_device": args.opf_device, "opf_load_s": round(load, 1), "profile_s": round(t_prof, 1),
                    "mask_s": round(t_mask, 1), "opf_calls": det.calls, "opf_seconds": round(det.seconds, 1),
                    "opf_chars": det.chars, "peak_rss_gb_after_opf": round(peak_rss_gb(), 2),
                    "policies": policies, "sensitive_occurrences": pairs, "leaks": leaks,
                    "leaks_without_alias": base_leaks,
                    "vault_size": len(vault.fwd)}
    log(f"\nOPF load {load:.1f}s | profiling {t_prof:.1f}s | masking {t_mask:.1f}s | peak RSS {peak_rss_gb():.2f} GB")
    for c, p in policies.items():
        log(f"  {c:15s} {p['policy']:12s} {p.get('why','')}")
    log(f"Leak check without first-name aliases: {len(base_leaks)} of {base_pairs} survived "
        f"{sorted(set(l['value'] for l in base_leaks))}")
    log(f"Leak check: {len(leaks)} of {pairs} sensitive occurrences survived masking")
    for lk in leaks:
        log(f"  LEAK [{lk['column']}] {lk['value']!r} in {lk['masked_cell']!r}")
    masked.to_excel(os.path.join(OUT, "masked_transactions.xlsx"), index=False)
    json.dump(vault.fwd, open(os.path.join(OUT, "vault_LOCAL_ONLY.json"), "w"), indent=1)

    schema = [{"column": c, "dtype": str(df[c].dtype), "privacy": policies[c]["policy"]} for c in df.columns]
    payload = {"n_rows": len(df), "schema": schema,
               "sample_rows_masked": json.loads(masked.head(6).to_json(orient="records"))}
    payload_s = json.dumps(payload, indent=1, ensure_ascii=False)
    open(os.path.join(OUT, "frontier_payload_example.json"), "w").write(payload_s)
    payload_leaks = [v for v in truth if v in payload_s]
    R["payload_leaks"] = payload_leaks
    log(f"Frontier payload: {len(payload_s)} chars, sensitive values present: {payload_leaks or 'none'}")

    # ---- 3/4/5 per model
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        log(f"\n=========== {model} ===========")
        M = R["models"][model] = {}
        _, _, st = chat(model, [{"role": "user", "content": "Say OK."}])
        M["cold_load"] = st
        M["ollama_ps"] = ollama_ps(model); M["free_mem_pct_loaded"] = sys_free_pct(); M["swap_gb_loaded"] = swap_used_gb()
        log(f"cold load: {st}\n{M['ollama_ps']}\nsystem free memory: {M['free_mem_pct_loaded']}%")

        # router
        M["router"] = []
        for q, exp in ROUTE_CASES:
            out, _, st = chat(model, [{"role": "system", "content": ROUTER_SYS}, {"role": "user", "content": q}],
                              fmt=ROUTER_FMT)
            try:
                route = re.search(r'"route"\s*:\s*"(LOCAL|FRONTIER)"', out).group(1)
            except Exception:
                route = "PARSE_ERROR"
            try:
                json.loads(re.search(r"\{.*\}", out, re.S).group(0)); strict = True
            except Exception:
                strict = False
            M["router"].append({"q": q, "expected": exp, "got": route, "ok": route == exp, "strict_json": strict,
                                "raw": out, **st})
            log(f"  route {'OK ' if route == exp else 'XX '} {route:8s} ({st['wall_s']}s){'' if strict else ' [invalid JSON]'} {q[:60]}")
        # thinking on, for latency comparison
        if model not in args.think_models.split(","):
            log("  (thinking-ON test skipped)")
        else:
            out, thinking, st = chat(model, [{"role": "system", "content": ROUTER_SYS},
                                             {"role": "user", "content": ROUTE_CASES[6][0]}], think=True, fmt=ROUTER_FMT)
            M["router_think_on"] = {"out": out, "thinking_chars": len(thinking or ""), **st}
            log(f"  same request with thinking ON: {st['wall_s']}s, {st['gen_tokens']} tokens -> {out[:80]}")

        # code from masked payload, executed on real data; one self-repair retry driven only by
        # what a real harness can see (exception, or result type != the type the task asked for)
        M["codegen"] = []
        for q, gt in CODE_CASES:
            expected = gt(df)
            msgs = [{"role": "system", "content": CODE_SYS},
                    {"role": "user", "content": f"Data (masked):\n{payload_s}\n\nTask: {q}"}]
            attempts, t_total = [], 0.0
            for attempt in range(2):
                out, _, st = chat(model, msgs)
                t_total += st["wall_s"]
                code = extract_code(out)
                res, err = run_code(code, df)
                if err is None and not isinstance(res, type(expected)) and not (
                        isinstance(expected, int) and isinstance(res, (int, np.integer))):
                    err = f"result has type {type(res).__name__}, but the task asked for {type(expected).__name__}"
                attempts.append({"code": code, "error": err, "result": repr(res)[:300],
                                 "ok": err is None and same(res, expected), **st})
                if err is None:
                    break
                msgs = msgs + [{"role": "assistant", "content": out},
                               {"role": "user", "content": f"That failed: {err}. Reply with the corrected code only."}]
            first_ok, final_ok = attempts[0]["ok"], attempts[-1]["ok"]
            M["codegen"].append({"q": q, "first_ok": first_ok, "ok": final_ok, "attempts": attempts,
                                 "expected": repr(expected)[:300], "wall_s": round(t_total, 2),
                                 "gen_tok_s": attempts[0]["gen_tok_s"]})
            last = attempts[-1]
            log(f"  code first:{'OK' if first_ok else 'XX'} final:{'OK' if final_ok else 'XX'} "
                f"({len(attempts)} try, {t_total:.1f}s, {attempts[0]['gen_tok_s']} tok/s) {q[:55]}"
                + "".join(f"\n     try{i+1} error: {a['error']}" for i, a in enumerate(attempts) if a["error"])
                + ("" if final_ok else f"\n     got {last['result'][:120]}\n     exp {repr(expected)[:120]}"))

        # round trip: reply written from masked data only, rehydrated locally
        row = masked[masked.notes.astype(str).str.contains("Refund", na=False)].iloc[0]
        ctx = json.dumps(row.to_dict(), default=str, ensure_ascii=False)
        msgs = [{"role": "system", "content": "Placeholders like <PERSON_2> stand for real values. Copy them "
                                              "verbatim where needed; never invent real names or numbers."},
                {"role": "user", "content": f"Transaction record: {ctx}\nWrite a 3-sentence WhatsApp message to the "
                                            "person who requested the refund, confirming we will call them on the "
                                            "number in the notes. Mention the transaction id and amount."}]
        out, _, st = chat(model, msgs)
        M["roundtrip"] = {"record_masked": ctx, "reply_masked": out, "reply_rehydrated": vault.rehydrate(out), **st}
        log(f"  round trip ({st['wall_s']}s)\n    masked reply : {out}\n    rehydrated   : {vault.rehydrate(out)}")

        # local-only summary over the REAL notes (never leaves the machine)
        notes = "\n".join(f"{r.txn_id}: {r.notes}" for r in df.itertuples() if isinstance(r.notes, str) and r.notes)
        out, _, st = chat(model, [{"role": "user", "content": "These are order notes. List the transactions that "
                                   f"need a follow-up action and what the action is, one line each.\n\n{notes}"}])
        M["local_summary"] = {"output": out, **st}
        log(f"  local notes summary ({st['wall_s']}s, {st['gen_tok_s']} tok/s, prompt {st['prompt_tok_s']} tok/s)")

        M["peak_rss_gb_harness"] = round(peak_rss_gb(), 2)
        M["free_mem_pct_end"] = sys_free_pct(); M["swap_gb_end"] = swap_used_gb()
        M["mem_after"] = ollama_ps(model)
        log(f"  memory: {M['mem_after'].splitlines()[-1]} | sys free {M['free_mem_pct_end']}% | swap used {M['swap_gb_end']} GB")
        unload(model)

    R["log"] = LOG
    json.dump(R, open(os.path.join(OUT, args.out), "w"), indent=1, default=str)
    log(f"\nwrote results/{args.out}")


if __name__ == "__main__":
    main()
