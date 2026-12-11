"""Analyse benchmark results: summary, per-question matrix, and which data trap explains each wrong answer.
Usage: .venv/bin/python analyze.py bench_irrigation/results_frontier.jsonl,bench_irrigation/results_local.jsonl"""
import itertools, json, os, re, sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import bench_irrigation as B

FLAGS = ["keep_subtotals", "no_annualize", "no_dedupe", "drop_text_numbers", "drop_monthly"]


def money_variant(v, annualize=True, parse_text=True, drop_monthly=False):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if not parse_text:
        return np.nan
    s = str(v).strip()
    monthly = bool(re.search(r"/\s*mo(nth)?\b", s, re.I))
    if monthly and drop_monthly:
        return np.nan
    s = re.sub(r"(?i)rs\.?|inr|₹|/\s*mo(nth)?\b", "", s).replace(",", "").strip()
    try:
        x = float(s)
    except ValueError:
        return np.nan
    return x * 12 if (monthly and annualize) else x


def frames(sheets, keep_subtotals=False, no_annualize=False, no_dedupe=False, drop_text_numbers=False, drop_monthly=False):
    kw = dict(annualize=not no_annualize, parse_text=not drop_text_numbers, drop_monthly=drop_monthly)
    enr = sheets["Enrollment_2025"].copy()
    if not keep_subtotals:
        enr = enr[enr.Household_ID.astype(str).str.fullmatch(r"HH-\d{3}")]
    enr["base"] = enr.Baseline_Annual_Income.map(lambda v: money_variant(v, **kw))
    end = sheets["Endline_Survey_2026"].copy()
    if not no_dedupe:
        end = end.drop_duplicates("Household_ID", keep="first")
    end["inc"] = end.Endline_Income.map(lambda v: money_variant(v, **kw))
    end["monthly"] = end.Endline_Income.astype(str).str.contains(r"/\s*mo", case=False)
    comp = end[end.Survey_Status == "Completed"]
    panel = enr.merge(comp[["Household_ID", "inc", "Primary_Crop"]], on="Household_ID", how="inner")
    panel["chg"] = panel.inc - panel.base
    return enr, end, comp, panel


def explain(qid, answer, sheets, cache):
    """Smallest set of analyst mistakes that reproduces a wrong answer."""
    _, _, _, _, fn, kind, tol = B.QBY[qid]
    for k in range(1, 4):
        hits = []
        for combo in itertools.combinations(FLAGS, k):
            key = combo
            if key not in cache:
                try:
                    cache[key] = frames(sheets, **{f: True for f in combo})
                except Exception:
                    cache[key] = None
            if cache[key] is None:
                continue
            try:
                alt = fn(*cache[key])
            except Exception:
                continue
            if B.score(answer, B.py(alt), kind, tol):
                hits.append("+".join(combo))
        if hits:
            return " | ".join(hits)
    return "other"


def main(paths):
    rows = [json.loads(l) for p in paths.split(",") for l in open(p)]
    sheets, _ = B.load_sheets(B.RAW)
    cache = {}
    models = sorted({r["model"] for r in rows}, key=lambda m: (not m.startswith("claude"), m))
    modes = ["code_profile", "code_basic", "direct", "code_guarded", "code_synthetic", "code_strict"]
    by = {(r["model"], r["mode"], r["qid"]): r for r in rows}
    out = {"summary": [], "matrix": [], "failures": []}
    for m in models:
        for mode in modes:
            rs = [by[(m, mode, q[0])] for q in B.Q if (m, mode, q[0]) in by]
            if not rs:
                continue
            out["summary"].append({
                "model": m, "mode": mode, "n": len(rs), "correct": sum(r["ok"] for r in rs),
                "first_try": sum(r["ok"] and r["n_tries"] == 1 for r in rs),
                "trap_correct": sum(r["ok"] for r in rs if r["tags"]), "trap_n": sum(1 for r in rs if r["tags"]),
                "avg_s": round(float(np.mean([r["wall_s"] for r in rs])), 1),
                "p90_s": round(float(np.percentile([r["wall_s"] for r in rs], 90)), 1),
                "in_tok": sum(r["in_tok"] for r in rs), "out_tok": sum(r["out_tok"] for r in rs)})
    for q in B.Q:
        row = {"qid": q[0], "tags": q[1], "question": q[2]}
        for m in models:
            for mode in modes:
                r = by.get((m, mode, q[0]))
                if r:
                    row[f"{m}|{mode}"] = r["ok"]
                    if not r["ok"]:
                        why = ("no answer: " + str(r["tries"][-1]["error"])[:80]) if r["answer"] is None else \
                            explain(q[0], r["answer"], sheets, cache)
                        out["failures"].append({"model": m, "mode": mode, "qid": q[0], "tags": q[1],
                                                "answer": r["answer"], "expected": r["expected"], "explained_by": why})
        out["matrix"].append(row)
    json.dump(out, open(os.path.join(B.OUTDIR, "analysis.json"), "w"), indent=1, default=str)

    print(f"{'model':34s} {'mode':13s} {'correct':>8s} {'1st try':>7s} {'trap Qs':>8s} {'avg s':>6s} {'p90 s':>6s} {'in tok':>8s} {'out tok':>8s}")
    for s in out["summary"]:
        print(f"{s['model']:34s} {s['mode']:13s} {s['correct']:4d}/{s['n']:<3d} {s['first_try']:5d}   "
              f"{s['trap_correct']:3d}/{s['trap_n']:<3d} {s['avg_s']:6.1f} {s['p90_s']:6.1f} {s['in_tok']:8d} {s['out_tok']:8d}")
    print("\nwrong answers explained by (model, mode -> cause counts):")
    agg = defaultdict(Counter)
    for f in out["failures"]:
        cause = f["explained_by"].split(" | ")[0] if not f["explained_by"].startswith("no answer") else "no answer / crashed"
        agg[(f["model"], f["mode"])][cause] += 1
    for k, c in agg.items():
        print(f"  {k[0]:34s} {k[1]:13s} {dict(c.most_common())}")
    print("\nper-question correct count across all model-mode runs:")
    for row in out["matrix"]:
        vals = [v for k, v in row.items() if "|" in k]
        print(f"  {row['qid']:4s} {sum(vals):2d}/{len(vals):<2d} {row['tags']:30s} {row['question'][:70]}")


if __name__ == "__main__":
    main(sys.argv[1])
