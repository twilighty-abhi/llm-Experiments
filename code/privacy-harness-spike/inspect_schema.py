import pandas as pd, sys
x = pd.ExcelFile(sys.argv[1])
for sh in x.sheet_names:
    df = x.parse(sh)
    print(f"== sheet {sh!r}: {df.shape[0]} rows x {df.shape[1]} cols")
    for c in df.columns:
        s = df[c]
        print(f"  {str(c)[:40]:40s} dtype={str(s.dtype):10s} nulls={int(s.isna().sum()):3d} unique={s.nunique():4d} avg_len={s.dropna().astype(str).str.len().mean():.1f}")
