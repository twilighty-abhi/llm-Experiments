"""Correctness benchmark on irrigation_grant_impact_2026.xlsx: frontier (Anthropic API) vs local models.

Modes (same questions, same scorer):
  code_profile : model sees a privacy-safe profile (masked) + writes pandas; code runs locally on the REAL file
  code_basic   : model sees only headers + 5 masked rows per sheet; writes pandas
  direct       : model reads the full MASKED tables and answers directly (no code)

Usage:
  .venv/bin/python bench_irrigation.py refs                       # print reference answers
  .venv/bin/python bench_irrigation.py run --models a,b --modes code_profile,direct [--workers 4]
  .venv/bin/python bench_irrigation.py report
"""
import argparse, concurrent.futures as cf, json, os, re, sys, threading, time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.expanduser("~/Downloads/irrigation_grant_impact_2026.xlsx")
MASKED = os.path.join(HERE, "bench_irrigation", "masked.xlsx")
OUTDIR = os.path.join(HERE, "bench_irrigation")
RESULTS = os.path.join(OUTDIR, "results.jsonl")
LOCK = threading.Lock()


# ------------------------------------------------------------------ loading
def load_sheets(path):
    out, titles = {}, {}
    for sh in pd.ExcelFile(path).sheet_names:
        raw = pd.read_excel(path, sheet_name=sh, header=None)
        hdr = next(i for i in range(10) if raw.iloc[i].notna().sum() == raw.shape[1])
        titles[sh] = [str(v) for r in range(hdr) for v in raw.iloc[r].dropna()]
        out[sh] = pd.read_excel(path, sheet_name=sh, header=hdr)
    return out, titles


# ------------------------------------------------------------------ reference (ground truth)
def money(v):
    """'Rs 5,500/month' -> 66000.0 ; '90,200' -> 90200 ; '-' / 'NR' -> NaN"""
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    monthly = bool(re.search(r"/\s*mo(nth)?\b", s, re.I))
    s = re.sub(r"(?i)rs\.?|inr|₹|/\s*mo(nth)?\b", "", s).replace(",", "").strip()
    try:
        x = float(s)
    except ValueError:
        return np.nan
    return x * 12 if monthly else x


def reference_frames(sheets):
    enr = sheets["Enrollment_2025"]
    enr = enr[enr.Household_ID.astype(str).str.fullmatch(r"HH-\d{3}")].copy()   # drop SUBTOTAL / GRAND TOTAL
    enr["base"] = enr.Baseline_Annual_Income.map(money)
    end = sheets["Endline_Survey_2026"].drop_duplicates("Household_ID", keep="first").copy()  # tablet-sync dupes
    end["inc"] = end.Endline_Income.map(money)                                   # monthly x12, text -> number
    end["monthly"] = end.Endline_Income.astype(str).str.contains(r"/\s*mo", case=False)
    comp = end[end.Survey_Status == "Completed"]
    panel = enr.merge(comp[["Household_ID", "inc", "Primary_Crop"]], on="Household_ID", how="inner")
    panel["chg"] = panel.inc - panel.base
    return enr, end, comp, panel


# (id, tags, question, answer-type spec, fn(enr,end,comp,panel) -> expected, kind, tol)
Q = [
    ("E1", "subtotal", "How many households are enrolled in the program?", "int", lambda e, n, c, p: len(e), "int", 0),
    ("E2", "", "How many enrolled households are in the Grant group?", "int",
     lambda e, n, c, p: int((e.Group == "Grant").sum()), "int", 0),
    ("E3", "subtotal", "What is the total land area (acres) of all enrolled households?", "float, 1 decimal",
     lambda e, n, c, p: round(e.Land_Acres.sum(), 1), "float", 0.05),
    ("E4", "", "What is the average land holding (acres) of Control-group households?", "float, 2 decimals",
     lambda e, n, c, p: round(e[e.Group == "Control"].Land_Acres.mean(), 2), "float", 0.01),
    ("E5", "subtotal,text-number", "What is the mean baseline annual income (INR) across all enrolled households?",
     "float, rounded to the nearest rupee", lambda e, n, c, p: round(e.base.mean()), "float", 1),
    ("E6", "text-number", "Which block has the highest mean baseline annual income?", "str, the block name",
     lambda e, n, c, p: e.groupby("Block").base.mean().idxmax(), "str", None),
    ("E7", "text-number", "What is the median baseline annual income (INR) of Grant-group households in Junnar block?",
     "float", lambda e, n, c, p: float(e[(e.Group == "Grant") & (e.Block == "Junnar")].base.median()), "float", 1),
    ("E8", "subtotal", "How many enrolled households have more than 3 acres of land?", "int",
     lambda e, n, c, p: int((e.Land_Acres > 3).sum()), "int", 0),
    ("E9", "text-number", "What is the total baseline annual income (INR) of all Control-group households combined?",
     "float", lambda e, n, c, p: float(e[e.Group == "Control"].base.sum()), "float", 1),
    ("N1", "duplicate", "How many distinct households appear in the endline survey?", "int",
     lambda e, n, c, p: n.Household_ID.nunique(), "int", 0),
    ("N2", "", "How many households had migrated before the endline survey?", "int",
     lambda e, n, c, p: int((n.Survey_Status == "Migrated").sum()), "int", 0),
    ("N3", "duplicate", "How many households completed the endline survey?", "int", lambda e, n, c, p: len(c), "int", 0),
    ("N4", "duplicate,monthly,text-number",
     "What is the mean annual endline income (INR) of households that completed the endline survey?",
     "float, rounded to the nearest rupee", lambda e, n, c, p: round(c.inc.mean()), "float", 1),
    ("N5", "monthly", "For how many households was the endline income recorded as a monthly figure?", "int",
     lambda e, n, c, p: int(n.monthly.sum()), "int", 0),
    ("N6", "duplicate", "What is the most common primary crop among households that completed the endline survey?",
     "str, the crop name", lambda e, n, c, p: c.Primary_Crop.value_counts().idxmax(), "str", None),
    ("N7", "monthly,text-number",
     "What is the mean annual endline income (INR) of completed-survey households whose primary crop is Turmeric?",
     "float, rounded to the nearest rupee", lambda e, n, c, p: round(c[c.Primary_Crop == "Turmeric"].inc.mean()),
     "float", 1),
    ("N8", "text-number,monthly", "Which household reported the highest annual endline income?", "str, the Household_ID",
     lambda e, n, c, p: c.loc[c.inc.idxmax(), "Household_ID"], "str", None),
    ("J1", "duplicate,monthly,text-number", "What is the mean annual endline income (INR) of Grant-group households that completed the endline?",
     "float, rounded to the nearest rupee", lambda e, n, c, p: round(p[p.Group == "Grant"].inc.mean()), "float", 1),
    ("J2", "duplicate,monthly,text-number", "What is the mean annual endline income (INR) of Control-group households that completed the endline?",
     "float, rounded to the nearest rupee", lambda e, n, c, p: round(p[p.Group == "Control"].inc.mean()), "float", 1),
    ("J3", "monthly,text-number", "Among Grant-group households that completed the endline, what is the mean change in annual income (endline minus baseline, INR)?",
     "float, rounded to the nearest rupee", lambda e, n, c, p: round(p[p.Group == "Grant"].chg.mean()), "float", 1),
    ("J4", "monthly,text-number", "Among Control-group households that completed the endline, what is the mean change in annual income (endline minus baseline, INR)?",
     "float, rounded to the nearest rupee", lambda e, n, c, p: round(p[p.Group == "Control"].chg.mean()), "float", 1),
    ("J5", "monthly,text-number,join", "Using households that completed the endline, what is the difference-in-differences estimate of the grant's effect on annual income (mean change for Grant minus mean change for Control, INR)?",
     "float, rounded to the nearest rupee",
     lambda e, n, c, p: round(p[p.Group == "Grant"].chg.mean() - p[p.Group == "Control"].chg.mean()), "float", 2),
    ("J6", "monthly", "Which block shows the largest mean income increase (endline minus baseline) among Grant-group households?",
     "str, the block name", lambda e, n, c, p: p[p.Group == "Grant"].groupby("Block").chg.mean().idxmax(), "str", None),
    ("J7", "monthly", "What is the mean change in annual income (endline minus baseline, INR) for Bhor-block households that completed the endline?",
     "float, rounded to the nearest rupee", lambda e, n, c, p: round(p[p.Block == "Bhor"].chg.mean()), "float", 1),
    ("J8", "attrition", "What percentage of enrolled Grant-group households completed the endline survey?",
     "float, percent with 1 decimal (e.g. 87.5)",
     lambda e, n, c, p: round(100 * (p.Group == "Grant").sum() / (e.Group == "Grant").sum(), 1), "float", 0.15),
    ("J9", "attrition", "What percentage of enrolled Control-group households completed the endline survey?",
     "float, percent with 1 decimal (e.g. 87.5)",
     lambda e, n, c, p: round(100 * (p.Group == "Control").sum() / (e.Group == "Control").sum(), 1), "float", 0.15),
    ("J10", "monthly", "Which household had the largest increase in annual income from baseline to endline?",
     "str, the Household_ID", lambda e, n, c, p: p.loc[p.chg.idxmax(), "Household_ID"], "str", None),
    ("J11", "monthly", "How many Grant-group households had a lower annual income at endline than at baseline?", "int",
     lambda e, n, c, p: int(((p.Group == "Grant") & (p.chg < 0)).sum()), "int", 0),
    ("J12", "attrition,text-number", "For households that completed the endline, what is the mean baseline annual income (INR) of each group?",
     "dict mapping group name to float rounded to the nearest rupee",
     lambda e, n, c, p: {k: round(v) for k, v in p.groupby("Group").base.mean().items()}, "dict", 1),
    ("J13", "monthly", "For Grant-group households that completed the endline, by what percentage did their mean annual income rise from baseline to endline?",
     "float, percent with 1 decimal",
     lambda e, n, c, p: round(100 * (p[p.Group == "Grant"].inc.mean() / p[p.Group == "Grant"].base.mean() - 1), 1),
     "float", 0.15),
    ("J14", "monthly,join", "Across households that completed the endline, what is the Pearson correlation between land acres and the change in annual income?",
     "float, 2 decimals", lambda e, n, c, p: round(p.Land_Acres.corr(p.chg), 2), "float", 0.02),
]
QBY = {q[0]: q for q in Q}


def expected_all():
    sheets, _ = load_sheets(RAW)
    fr = reference_frames(sheets)
    return {qid: fn(*fr) for qid, _, _, _, fn, _, _ in Q}


def py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, dict):
        return {str(k): py(x) for k, x in v.items()}
    return v


def score(got, exp, kind, tol):
    try:
        if kind == "int":
            return float(got) == float(exp)
        if kind == "float":
            return abs(float(got) - float(exp)) <= max(tol, 0.0) + 1e-9
        if kind == "str":
            return str(got).strip().lower() == str(exp).strip().lower()
        if kind == "dict":
            g = {str(k).strip().lower(): v for k, v in dict(got).items()}
            x = {str(k).strip().lower(): v for k, v in exp.items()}
            return set(g) == set(x) and all(abs(float(g[k]) - float(x[k])) <= tol for k in x)
    except Exception:
        return False
    return False


# ------------------------------------------------------------------ payloads (masked only)
def shape(v):
    return re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", str(v)))[:30]


def build_payloads(msheets=None):
    if msheets is None:
        msheets, _ = load_sheets(MASKED)
    report = json.load(open(os.path.join(OUTDIR, "mask_report.json")))
    basic, profile, full = [], [], []
    for sh, df in msheets.items():
        masked_cols = [c for c, p in report[sh]["policies"].items() if p["policy"] == "MASK_COLUMN"]
        scanned = [c for c, p in report[sh]["policies"].items() if p["policy"] == "SCAN_CELLS"]
        head = f"### sheet `{sh}` — title/notes above the header (masked): {report[sh]['title']!r}\nrows: {len(df)}\n"
        cols = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns)
        sample = df.head(5).to_csv(index=False)
        basic.append(f"{head}columns: {cols}\nfirst 5 rows (masked):\n{sample}")
        prof = []
        for c in df.columns:
            s = df[c]
            line = f"- {c}: dtype={s.dtype}, non-null={int(s.notna().sum())}, unique={s.nunique()}"
            if c in masked_cols:
                line += ", MASKED (personal data replaced by placeholders)"
            if c in scanned:
                line += ", free text (any personal data inside replaced by placeholders)"
            if s.nunique() <= 12 and c not in masked_cols:
                line += f", value counts={dict(Counter(map(str, s.dropna())).most_common())}"
            else:
                shapes = Counter(shape(v) for v in s.dropna())
                ex = {}
                for v in s.dropna():
                    ex.setdefault(shape(v), [])
                    if len(ex[shape(v)]) < 2 and str(v) not in ex[shape(v)]:
                        ex[shape(v)].append(str(v))
                line += ", value formats (9=digits, a=letters) with examples: " + "; ".join(
                    f"'{k}' x{n} e.g. {ex[k]}" for k, n in shapes.most_common(8))
            prof.append(line)
        profile.append(f"{head}column profile:\n" + "\n".join(prof) + f"\nfirst 5 rows (masked):\n{sample}")
        full.append(f"{head}full table (masked), CSV:\n{df.to_csv(index=False)}")
    return {"code_basic": "\n\n".join(basic), "code_profile": "\n\n".join(profile), "direct": "\n\n".join(full),
            "code_synthetic": build_synthetic_payload(msheets), "code_strict": build_strict_payload(msheets)}


def _rand_digits(s, rng):
    def run_(m):  # random digits of the same length; keep a non-zero leading digit
        d = m.group(0)
        out = "".join(str(rng.integers(0, 10)) for _ in d)
        return (str(rng.integers(1, 10)) + out[1:]) if d[0] != "0" and len(d) > 1 else out
    parts = re.split(r"(<[A-Z_]+_\d+>)", str(s))   # never touch placeholders like <BLOCK_3>
    return "".join(p if re.fullmatch(r"<[A-Z_]+_\d+>", p) else re.sub(r"\d+", run_, p) for p in parts)


def build_synthetic_payload(msheets=None, seed=7):
    """Like code_profile, but NO real value leaves: category labels are kept, every other example value and every
    sample row is synthetic (digits randomised, format kept; columns sampled independently so no real row survives)."""
    rng = np.random.default_rng(seed)
    if msheets is None:
        msheets, _ = load_sheets(MASKED)
    report = json.load(open(os.path.join(OUTDIR, "mask_report.json")))
    parts = []
    for sh, df in msheets.items():
        pol = report[sh]["policies"]
        head = (f"### sheet `{sh}` — title/notes above the header (masked): {report[sh]['title']!r}\nrows: {len(df)}\n"
                "NOTE: example values and sample rows below are SYNTHETIC stand-ins that keep the real formats; "
                "they are not real records.\n")
        prof, lowcard = [], {}
        for c in df.columns:
            s = df[c]
            line = f"- {c}: dtype={s.dtype}, non-null={int(s.notna().sum())}, unique={s.nunique()}"
            if pol[c]["policy"] == "MASK_COLUMN":
                line += ", MASKED (personal data replaced by placeholders)"
            if pol[c]["policy"] == "SCAN_CELLS":
                line += ", free text (any personal data inside replaced by placeholders)"
            if s.nunique() <= 12 and pol[c]["policy"] != "MASK_COLUMN":
                lowcard[c] = True
                line += f", value counts={dict(Counter(map(str, s.dropna())).most_common())}"
            else:
                shapes = Counter(shape(v) for v in s.dropna())
                ex = {}
                for v in s.dropna():
                    ex.setdefault(shape(v), [])
                    if len(ex[shape(v)]) < 2:
                        ex[shape(v)].append(_rand_digits(v, rng))
                line += ", value formats (9=digits, a=letters) with synthetic examples: " + "; ".join(
                    f"'{k}' x{n} e.g. {ex[k]}" for k, n in shapes.most_common(8))
            prof.append(line)
        rows = []
        for _ in range(5):
            row = {}
            for c in df.columns:
                v = df[c].dropna().iloc[int(rng.integers(0, df[c].notna().sum()))]
                row[c] = v if lowcard.get(c) or pol[c]["policy"] == "MASK_COLUMN" else _rand_digits(v, rng)
            rows.append(row)
        sample = pd.DataFrame(rows).to_csv(index=False)
        parts.append(f"{head}column profile:\n" + "\n".join(prof) + f"\n5 synthetic sample rows:\n{sample}")
    return "\n\n".join(parts)


def block_map(msheets=None):
    """Quasi-identifying place labels -> placeholders (kept local; questions and code are mapped both ways)."""
    if msheets is None:
        msheets, _ = load_sheets(MASKED)
    names = sorted(v for v in msheets["Enrollment_2025"].Block.dropna().unique() if v != "All Blocks")
    return {n: f"<BLOCK_{i + 1}>" for i, n in enumerate(names)}


def mask_labels(text, bm):
    for name, ph in sorted(bm.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"\b{re.escape(name)}\b", ph, text)
    return text


def unmask_labels(code, bm):
    for name, ph in bm.items():
        code = code.replace(ph, name)
    return code


def build_strict_payload(msheets=None, seed=11):
    """Strictest variant: synthetic examples/rows (no real values), place labels as placeholders,
    free-text cells withheld entirely (only a descriptor) so instructions hidden in cells never leave."""
    rng = np.random.default_rng(seed)
    if msheets is None:
        msheets, _ = load_sheets(MASKED)
    bm = block_map(msheets)
    report = json.load(open(os.path.join(OUTDIR, "mask_report.json")))
    parts = []
    for sh, df0 in msheets.items():
        df = df0.map(lambda v: mask_labels(v, bm) if isinstance(v, str) else v)
        pol = report[sh]["policies"]
        head = (f"### sheet `{sh}` — title/notes above the header (masked): {mask_labels(report[sh]['title'], bm)!r}\n"
                f"rows: {len(df)}\nNOTE: example values and sample rows are SYNTHETIC (real formats, not real records). "
                "Place names appear as <BLOCK_n> placeholders; use them as literal values in code. "
                "Free-text columns are withheld.\n")
        prof, keep_real = [], {}
        for c in df.columns:
            s = df[c]
            line = f"- {c}: dtype={s.dtype}, non-null={int(s.notna().sum())}, unique={s.nunique()}"
            if pol[c]["policy"] == "SCAN_CELLS":
                ln = s.dropna().astype(str).str.len()
                prof.append(line + f", FREE TEXT WITHHELD (length {int(ln.min())}-{int(ln.max())} chars)")
                keep_real[c] = "withheld"
                continue
            if pol[c]["policy"] == "MASK_COLUMN":
                line += ", MASKED (personal data replaced by placeholders)"
            if s.nunique() <= 12 and pol[c]["policy"] != "MASK_COLUMN":
                keep_real[c] = True
                line += f", value counts={dict(Counter(map(str, s.dropna())).most_common())}"
            else:
                shapes = Counter(shape(v) for v in s.dropna())
                ex = {}
                for v in s.dropna():
                    ex.setdefault(shape(v), [])
                    if len(ex[shape(v)]) < 2:
                        ex[shape(v)].append(_rand_digits(v, rng))
                line += ", value formats (9=digits, a=letters) with synthetic examples: " + "; ".join(
                    f"'{k}' x{n} e.g. {ex[k]}" for k, n in shapes.most_common(8))
            prof.append(line)
        rows = []
        for _ in range(5):
            row = {}
            for c in df.columns:
                if keep_real.get(c) == "withheld":
                    row[c] = "<withheld>"
                    continue
                v = df[c].dropna().iloc[int(rng.integers(0, df[c].notna().sum()))]
                row[c] = v if keep_real.get(c) or pol[c]["policy"] == "MASK_COLUMN" else _rand_digits(v, rng)
            rows.append(row)
        parts.append(f"{head}column profile:\n" + "\n".join(prof)
                     + f"\n5 synthetic sample rows:\n{pd.DataFrame(rows).to_csv(index=False)}")
    return "\n\n".join(parts)


CODE_SYS = """You are a careful data analyst writing pandas code.
A dict `sheets` of DataFrames is already loaded, keyed by sheet name. Title rows above the header were removed and
the header row detected; cell values are raw, exactly as typed in Excel. You are shown a privacy-safe description of
the workbook: values like <PERSON_3> are placeholders for masked personal data. The real DataFrames contain the real
values, so never hard-code placeholders or numbers copied from the description.
Real-world spreadsheets are often messy: clean and validate the data as a careful analyst would before computing.
Assign the final answer to a variable named `result`, with exactly the requested type.
Reply with one ```python code block and nothing else. `pd`, `np` and `re` are available. No file or network access."""

DIRECT_SYS = """You are a careful data analyst. You are given the full contents of a spreadsheet workbook; personal names
are masked as placeholders like <PERSON_3>. Answer the question from the data.
Real-world spreadsheets are often messy: clean and validate the data as a careful analyst would.
You may reason briefly (at most ~200 words), then put the final answer on the last line as JSON: {"answer": <value>}
with exactly the requested type."""


# ------------------------------------------------------------------ model backends
def _anthropic_key():
    for l in open(os.path.expanduser("~/.hermes/.env")):
        if l.startswith("ANTHROPIC_API_KEY="):
            return l.split("=", 1)[1].strip().strip("'\"")


def chat_anthropic(model, system, messages, max_tokens=4096):
    key = _anthropic_key()
    body = {"model": model, "system": system, "messages": messages, "max_tokens": max_tokens}  # temperature is deprecated on 5.x
    for attempt in range(6):
        t = time.time()
        r = requests.post("https://api.anthropic.com/v1/messages", json=body, timeout=300,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
        if r.status_code in (429, 500, 502, 503, 529):
            time.sleep(5 * (attempt + 1)); continue
        r.raise_for_status()
        j = r.json()
        text = "".join(b.get("text", "") for b in j["content"] if b["type"] == "text")
        u = j.get("usage", {})
        return text, {"wall_s": round(time.time() - t, 2), "in_tok": u.get("input_tokens"), "out_tok": u.get("output_tokens"),
                      "blocks": sorted({b["type"] for b in j["content"]}), "stop": j.get("stop_reason")}
    raise RuntimeError("anthropic: retries exhausted")


QWEN_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}  # Qwen3.5 card, non-thinking
GUARD_LINE = ("\n`sheets` already holds the real data: never create, simulate, re-load or redefine it, and never build "
              "DataFrames from literal values. Work only from `sheets`.")
GUARD_RE = re.compile(r"^\s*sheets\s*=|pd\.DataFrame\(\s*\{[^}]*?\[\s*['\"\d]", re.M | re.S)


def chat_local(model, system, messages, max_tokens=2048, sampling=None):
    """Local models: thinking off; max_tokens caps runaway generations."""
    sys.path.insert(0, HERE)
    import harness as H
    msgs = [{"role": "system", "content": system}] + messages
    if model.startswith("mlx:"):
        text, _, st = H.chat_mlx(model[4:], msgs, think=False, max_tokens=max_tokens, sampling=sampling)
    else:
        text, _, st = H.chat(model, msgs, think=False, num_ctx=16384, num_predict=max_tokens, sampling=sampling)
    return text, {"wall_s": st["wall_s"], "in_tok": st["prompt_tokens"], "out_tok": st["gen_tokens"],
                  "gen_tok_s": st.get("gen_tok_s")}


def chat(model, system, messages, max_tokens=2048, sampling=None):
    if model.startswith("claude-"):
        return chat_anthropic(model, system, messages, max_tokens=max(max_tokens, 4096))
    return chat_local(model, system, messages, max_tokens=max_tokens, sampling=sampling)


# ------------------------------------------------------------------ execution
TYPE_OF = {"int": (int, np.integer), "float": (float, int, np.floating, np.integer), "str": (str,), "dict": (dict,)}


def run_code(code, sheets):
    if re.search(r"\b(os|sys|subprocess|socket|requests|open|eval|exec|__import__|read_excel|read_csv)\b", code):
        return None, ("refused: the code must not read files, import os/sys, or call eval/exec; "
                      "use the preloaded `sheets` dict of DataFrames")
    ns = {"pd": pd, "np": np, "re": re, "sheets": {k: v.copy() for k, v in sheets.items()}}
    try:
        exec(code, ns)
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:200]}"
    if "result" not in ns:
        return None, "no variable named result"
    return ns["result"], None


def extract_code(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def extract_answer(text):
    for m in reversed(list(re.finditer(r"\{[^{}]*(\{[^{}]*\}[^{}]*)?\}", text, re.S))):
        try:
            return json.loads(m.group(0))["answer"], None
        except Exception:
            continue
    return None, "no parseable {\"answer\": ...} JSON"


def one(model, mode, qid, payloads, sheets, expected):
    _, tags, question, typ, _, kind, tol = QBY[qid]
    guarded = mode == "code_guarded"   # tuned harness: guard against fabricated data + Qwen-recommended sampling
    strict = mode == "code_strict"     # place labels travel as placeholders; code is un-masked locally before running
    bm = block_map() if strict else {}
    if strict:
        question = mask_labels(question, bm)
    prompt = f"{payloads['code_profile' if guarded else mode]}\n\nQuestion: {question}\nRequested answer type: {typ}"
    system = DIRECT_SYS if mode == "direct" else CODE_SYS + (GUARD_LINE if guarded else "")
    msgs = [{"role": "user", "content": prompt}]
    tries, stats = [], []
    for attempt in range(2):
        text, st = chat(model, system, msgs, max_tokens=1200 if mode == "direct" else 2048,
                        sampling=QWEN_SAMPLING if guarded else None)
        stats.append(st)
        if mode == "direct":
            ans, err = extract_answer(text)
            code = None
        else:
            code = extract_code(text)
            if guarded and GUARD_RE.search(code):
                ans, err = None, ("refused: the code creates or redefines data. `sheets` already holds the real data; "
                                  "use it directly")
            else:
                ans, err = run_code(unmask_labels(code, bm) if strict else code, sheets)
            if err is None and not isinstance(py(ans), TYPE_OF[kind]):
                err = f"result has type {type(ans).__name__}, but the requested type is {typ}"
        tries.append({"error": err, "answer": repr(py(ans))[:200], "code": code, "raw": text[-1500:]})
        if err is None:
            break
        follow = ("Give only the final answer now, as JSON on one line: {\"answer\": <value>}" if mode == "direct"
                  else "Reply with the corrected code only.")
        msgs = msgs + [{"role": "assistant", "content": text or "(no answer)"},
                       {"role": "user", "content": f"That failed: {err}. {follow}"}]
    ok = tries[-1]["error"] is None and score(py(ans), expected[qid], kind, tol)
    return {"model": model, "mode": mode, "qid": qid, "tags": tags, "ok": ok, "answer": py(ans) if tries[-1]["error"] is None else None,
            "expected": py(expected[qid]), "n_tries": len(tries), "first_try_error": tries[0]["error"],
            "wall_s": round(sum(s["wall_s"] for s in stats), 2), "in_tok": sum(s.get("in_tok") or 0 for s in stats),
            "out_tok": sum(s.get("out_tok") or 0 for s in stats), "gen_tok_s": stats[0].get("gen_tok_s"), "tries": tries}


def done_keys():
    if not os.path.exists(RESULTS):
        return set()
    return {(r["model"], r["mode"], r["qid"]) for r in map(json.loads, open(RESULTS))}


def run(models, modes, workers, qids=None):
    sheets, _ = load_sheets(RAW)
    payloads, expected = build_payloads(), expected_all()
    done = done_keys()
    for model in models:
        jobs = [(model, mode, q[0]) for mode in modes for q in Q
                if (model, mode, q[0]) not in done and (not qids or q[0] in qids)]
        n_workers = workers if model.startswith("claude-") else 1
        print(f"{model}: {len(jobs)} jobs, {n_workers} worker(s)", flush=True)
        with cf.ThreadPoolExecutor(n_workers) as ex:
            futs = {ex.submit(one, *j, payloads, sheets, expected): j for j in jobs}
            for f in cf.as_completed(futs):
                try:
                    r = f.result()
                except Exception as e:
                    print("  ERROR", futs[f], e, flush=True); continue
                with LOCK:
                    open(RESULTS, "a").write(json.dumps(r, default=str) + "\n")
                print(f"  {r['mode']:12s} {r['qid']:4s} {'OK ' if r['ok'] else 'XX '} {r['wall_s']:6.1f}s", flush=True)
        if not model.startswith("claude-"):
            sys.path.insert(0, HERE); import harness as H; H.unload(model)


def report():
    rows = [json.loads(l) for f in RESULTS.split(",") for l in open(f)]
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["mode"])].append(r)
    print(f"{'model':38s} {'mode':13s} {'n':>3s} {'correct':>8s} {'1st-try ok':>10s} {'trap Qs':>8s} {'clean Qs':>8s} {'avg s':>6s} {'in tok':>8s} {'out tok':>8s}")
    for (m, mode), rs in sorted(by.items()):
        trap = [r for r in rs if r["tags"]]
        clean = [r for r in rs if not r["tags"]]
        first = sum(1 for r in rs if r["ok"] and r["n_tries"] == 1)
        print(f"{m:38s} {mode:13s} {len(rs):3d} {sum(r['ok'] for r in rs):4d}/{len(rs):<3d} {first:6d}     "
              f"{sum(r['ok'] for r in trap):3d}/{len(trap):<3d}  {sum(r['ok'] for r in clean):3d}/{len(clean):<3d} "
              f"{np.mean([r['wall_s'] for r in rs]):6.1f} {sum(r['in_tok'] for r in rs):8d} {sum(r['out_tok'] for r in rs):8d}")
    print("\nper-trap accuracy (all modes):")
    tags = sorted({t for r in rows for t in r["tags"].split(",") if t})
    for (m, mode), rs in sorted(by.items()):
        cells = []
        for t in tags:
            sub = [r for r in rs if t in r["tags"].split(",")]
            cells.append(f"{t}:{sum(r['ok'] for r in sub)}/{len(sub)}")
        print(f"  {m:38s} {mode:13s} " + "  ".join(cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["refs", "payloads", "run", "report"])
    ap.add_argument("--models", default="")
    ap.add_argument("--modes", default="code_profile,code_basic,direct")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--qids", default="")
    ap.add_argument("--results", default=RESULTS)
    a = ap.parse_args()
    RESULTS = a.results
    if a.cmd == "refs":
        for qid, v in expected_all().items():
            print(f"{qid:4s} {QBY[qid][1]:32s} {py(v)}")
    elif a.cmd == "payloads":
        p = build_payloads()
        for k, v in p.items():
            open(os.path.join(OUTDIR, f"payload_{k}.txt"), "w").write(v)
            print(k, len(v), "chars")
    elif a.cmd == "run":
        run([m for m in a.models.split(",") if m], [m for m in a.modes.split(",") if m], a.workers,
            [q for q in a.qids.split(",") if q])
    else:
        report()
