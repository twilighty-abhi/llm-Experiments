import time, sys, torch
from opf._api import OPF
dev = sys.argv[1]
t=time.time(); o = OPF(device=dev); r = o.redact("warmup: Alice Smith lives at 12 MG Road."); print(f"[{dev}] load+first: {time.time()-t:.1f}s")
s = "Hi, I'm Priya Raghavan (priya.r@acmecorp.in, +91 98450 12345). My HDFC account 50100234567812 was debited on 14/03/2026. Ship to 221B Indiranagar 2nd Stage, Bengaluru 560038. API key sk-live-9fA2kQ7xZ."
t=time.time(); r = o.redact(s); dt=time.time()-t
print(f"[{dev}] infer: {dt*1000:.0f} ms"); print(r.redacted_text)
for sp in r.detected_spans: print("  ", sp.label, "|", sp.text)
