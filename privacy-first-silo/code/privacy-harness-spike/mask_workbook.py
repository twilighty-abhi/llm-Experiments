"""Mask every sheet of a workbook with one shared vault and show ONLY the masked view.
Usage: .venv/bin/python mask_workbook.py <xlsx> <out_dir>"""
import json, os, sys
import pandas as pd
import harness as H


def load_sheets(path):
    out = {}
    for sh in pd.ExcelFile(path).sheet_names:
        raw = pd.read_excel(path, sheet_name=sh, header=None)
        hdr = next(i for i in range(10) if raw.iloc[i].notna().sum() == raw.shape[1])
        title = " | ".join(str(v) for r in range(hdr) for v in raw.iloc[r].dropna())
        out[sh] = (pd.read_excel(path, sheet_name=sh, header=hdr), title)
    return out


def main(path, out_dir, keep=()):
    os.makedirs(out_dir, exist_ok=True)
    det, vault = H.Detector("cpu"), H.Vault()
    det.detect("warm up Alice Smith")
    report = {}
    with pd.ExcelWriter(os.path.join(out_dir, "masked.xlsx")) as xw:
        for sh, (df, title) in load_sheets(path).items():
            pol = H.profile_columns(df, det)
            for c in keep:  # user-reviewed override, e.g. place names the detector mistook for people
                if c in pol:
                    pol[c] = {**pol[c], "policy": "KEEP", "why": "user override after reviewing mask report"}
            m = H.mask_frame(df, pol, det, vault)
            for s, e, lab, _ in sorted(det.detect(title), reverse=True):  # titles/notes can hold PII too
                title = title[:s] + vault.ph(title[s:e], lab) + title[e:]
            m.to_excel(xw, sheet_name=sh, index=False)
            report[sh] = {"title": title, "rows": len(df), "policies": pol}
            print(f"\n== {sh} ({len(df)} rows) title: {title!r}")
            for c, p in pol.items():
                print(f"  {c:24s} {p['policy']:12s} {p.get('why', '')}")
            print(m.to_string(max_colwidth=60))
    json.dump(report, open(os.path.join(out_dir, "mask_report.json"), "w"), indent=1, default=str)
    json.dump(vault.fwd, open(os.path.join(out_dir, "vault_LOCAL_ONLY.json"), "w"), indent=1)
    print(f"\nvault entries: {len(vault.fwd)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], keep=[k for k in (sys.argv[3].split(",") if len(sys.argv) > 3 else []) if k])
