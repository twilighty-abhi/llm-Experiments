"""Render the 16-hour window's write-up (markdown) plus the full results table to HTML and PDF.

    .venv/bin/python eval/final_report.py reports/16h-report.md --pdf ~/Desktop/local-silo-16h-report.pdf
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
CSS = """body{font:14px/1.5 -apple-system,Helvetica,Arial,sans-serif;max-width:900px;margin:32px auto;color:#1d1d1f}
h1{font-size:26px;margin-bottom:4px}h2{font-size:19px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}
h3{font-size:15px}table{border-collapse:collapse;margin:10px 0;font-size:12px}th,td{border:1px solid #d0d0d0;
padding:3px 7px;text-align:left}th{background:#f2f2f2}code{background:#f4f4f4;padding:1px 4px;border-radius:3px}
.small{font-size:11px;color:#555}@media print{body{margin:12mm}h2{page-break-after:avoid}table{page-break-inside:auto}}"""


def results_table():
    out = subprocess.run([sys.executable, str(ROOT / 'eval' / 'summary16.py'), str(ROOT / 'runs' / 'night2'),
                          str(ROOT / 'runs' / 'n16')], capture_output=True, text=True).stdout
    return '\n## Appendix: every configuration (averaged over repeats, current grader)\n\n' + out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('md')
    ap.add_argument('--pdf', default=str(Path.home() / 'Desktop' / 'local-silo-16h-report.pdf'))
    a = ap.parse_args()
    src = Path(a.md).read_text() + results_table()
    html = markdown.markdown(src, extensions=['tables', 'fenced_code'])
    page = f'<!doctype html><html><head><meta charset="utf-8"><title>local-silo 16-hour run</title><style>{CSS}</style>' \
           f'</head><body>{html}</body></html>'
    out = Path(a.md).with_suffix('.html')
    out.write_text(page)
    chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
    subprocess.run([chrome, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={a.pdf}',
                    out.resolve().as_uri()], capture_output=True, timeout=120)
    if Path(a.pdf).exists():
        shutil.copy(a.pdf, ROOT / 'reports' / Path(a.pdf).name)
    print(json.dumps({'html': str(out), 'pdf': a.pdf, 'exists': Path(a.pdf).exists()}))


if __name__ == '__main__':
    main()
