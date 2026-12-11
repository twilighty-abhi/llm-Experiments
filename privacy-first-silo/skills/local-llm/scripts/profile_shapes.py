#!/usr/bin/env python3
"""Privacy-safe profile of a spreadsheet: never prints raw cell values.

For each sheet: detects the header row (first fully non-null row), counts the title/note rows above it, and prints
per-column non-null/unique counts, Python value types, numeric-parsable count, and value SHAPES
(digits -> 9, letters -> a) with frequencies. Shapes expose messy-data traps: 'a 9,9' (Rs 90,200), '9,9/a' (monthly),
'a - a' (SUBTOTAL rows), '-' / 'a' (placeholders like NR).

Optional --qi reports re-identification risk for a quasi-identifier combination (rows singled out, k<5, min k).
Totals/subtotal rows inflate the k=1 count; read the shapes first.

Usage: python profile_shapes.py <file.xlsx|file.csv> [--qi Block,Group,Land_Acres]
Run it with the project venv's python (needs pandas + openpyxl).
"""
import argparse
import re
from collections import Counter

import pandas as pd


def shape(v):
    return re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", str(v)))[:30]


def sheets(path):
    if path.lower().endswith(".csv"):
        yield "csv", pd.read_csv(path, header=None, dtype=object)
        return
    for name in pd.ExcelFile(path).sheet_names:
        yield name, pd.read_excel(path, sheet_name=name, header=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--qi", default="", help="comma-separated quasi-identifier columns")
    a = ap.parse_args()
    for name, raw in sheets(a.path):
        full = (raw.notna().sum(axis=1) == raw.shape[1]).to_numpy()
        hdr = int(full.argmax()) if full.any() else 0
        df = raw.iloc[hdr + 1:].reset_index(drop=True)
        df.columns = [str(c) for c in raw.iloc[hdr]]
        print(f"== {name}: {hdr} title/note row(s) above header, {len(df)} data rows, {df.shape[1]} columns")
        for c in df.columns:
            s = df[c].dropna()
            num = int(pd.to_numeric(s, errors="coerce").notna().sum())
            types = dict(Counter(type(v).__name__ for v in s))
            shapes = Counter(shape(v) for v in s).most_common(6)
            print(f"  {c[:28]:28s} non-null={len(s):4d} unique={s.nunique():4d} numeric={num}/{len(s)} "
                  f"types={types} shapes={shapes}")
        qi = [q for q in a.qi.split(",") if q]
        missing = [q for q in qi if q not in df.columns]
        if qi and not missing:
            k = df.groupby(qi, dropna=False)[qi[0]].transform("size")
            print(f"  quasi-identifiers {'+'.join(qi)}: rows singled out (k=1) {int((k == 1).sum())}/{len(df)}, "
                  f"k<5 {int((k < 5).sum())}/{len(df)}, min k={int(k.min())}")
        elif missing:
            print(f"  (--qi columns not in this sheet: {missing})")


if __name__ == "__main__":
    main()
