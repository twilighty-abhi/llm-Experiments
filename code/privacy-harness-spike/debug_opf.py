import sys, time, pandas as pd
sys.argv=[sys.argv[0]]
import harness as H
dev = __import__("os").environ.get("DEV","cpu")
det = H.Detector(dev); det.detect("warm up Alice")
df = pd.read_excel("sample_transactions.xlsx")
vals=[str(v) for v in df.amount_inr.unique()][:20]
doc="".join(f"amount_inr: {v}\n" for v in vals)
t=time.time(); r=det.opf.redact(doc); dt=time.time()-t
print(dev, f"{len(doc)} chars in {dt:.2f}s")
for s in r.detected_spans[:6]: print("  OPF", s.label, repr(s.text))
for col in ["customer_name","notes"]:
    vals=[str(v) for v in df[col].dropna().unique()][:20]
    doc="".join(f"{col}: {v}\n" for v in vals)
    t=time.time(); det.opf.redact(doc); print(dev, col, f"{len(doc)} chars {time.time()-t:.2f}s")
