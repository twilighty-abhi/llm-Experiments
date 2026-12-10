"""Parity + speed check: reference OPF MoE path vs grouped-expert path, CPU and MPS."""
import os, sys, time
import pandas as pd

os.environ["OPF_MOE_TRITON"] = "0"
import opf_fastmoe as FM
from opf._api import OPF

df = pd.read_excel("sample_transactions.xlsx")
docs = {
    "names(20 lines)": "".join(f"customer_name: {v}\n" for v in df.customer_name.unique()),
    "notes(10 lines)": "\n".join(str(v) for v in df.notes.dropna().unique()),
    "probe": "Hi, I'm Priya Raghavan (priya.r@acmecorp.in, +91 98450 12345). My HDFC account 50100234567812 "
             "was debited on 14/03/2026. Ship to 221B Indiranagar 2nd Stage, Bengaluru 560038.",
    "long(~3k chars)": "\n".join(f"{r.txn_id} {r.customer_name} {r.email} {r.phone} {r.notes}" for r in df.itertuples()),
}
devices = sys.argv[1:] or ["cpu", "mps"]
for dev in devices:
    o = OPF(device=dev)
    for mode in ["reference", "fast"]:
        FM.enable() if mode == "fast" else FM.disable()
        o.redact("warm up Alice Smith")
        for name, d in docs.items():
            o.redact(d[:50])  # warm shapes a bit
            t = time.time(); r = o.redact(d); dt = time.time() - t
            spans = [(s.label, s.text) for s in r.detected_spans]
            print(f"{dev:4s} {mode:9s} {name:16s} {len(d):5d} chars {dt*1000:7.0f} ms  {len(spans)} spans  hash={hash(tuple(spans)) & 0xffff:04x}", flush=True)
