"""Privacy-preserving profile: header names + value *shapes* (digits->9, letters->a), never raw values."""
import pandas as pd, re, sys
from collections import Counter
def shape(v):
    s = re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", str(v)))
    return s[:24]
for sh in pd.ExcelFile(sys.argv[1]).sheet_names:
    raw = pd.read_excel(sys.argv[1], sheet_name=sh, header=None)
    hdr = next(i for i in range(6) if raw.iloc[i].notna().sum() == raw.shape[1])
    df = pd.read_excel(sys.argv[1], sheet_name=sh, header=hdr)
    print(f"== {sh}: title rows={hdr}, data rows={len(df)}, header={list(df.columns)}")
    for c in df.columns:
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")
        kinds = Counter(type(v).__name__ for v in s)
        print(f"  {c!r:28s} types={dict(kinds)} numeric_parsable={int(num.notna().sum())}/{len(s)} unique={s.nunique()} top_shapes={Counter(shape(v) for v in s.dropna()).most_common(5)}")
