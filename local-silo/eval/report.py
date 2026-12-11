"""Build the night-2 report: accuracy per configuration, privacy audit, scanner results, resources, events.

    .venv/bin/python eval/report.py --runs runs/night2 [--pdf ~/Desktop/local-silo-night2-report.pdf]

Writes RUNS/report.html and RUNS/summary.json, and a PDF (headless Chrome) if Chrome is installed.
"""
import argparse
import csv
import html
import json
import re
import shutil
import statistics as st
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Last night's best comparable rows (privacy-first-silo/HANDOFF.md section 15): silo's free-form command seat.
REFERENCE = [
    ('2026-12-11 silo seat: 4B MLX, local judge (raw data)', 22.0, 1.3, 'local', 0),
    ('2026-12-11 silo seat: 4B GGUF on Mac, masked views', 22.0, 5.0, 'local', 0),
    ('2026-12-11 silo seat: 9B MLX, masked views', 23.0, 5.0, 'local', 0),
    ('2026-12-11 silo seat: Claude Sonnet (hosted, leaks)', 26.0, 7.0, 'hosted', '15-23 values'),
]


def esc(x):
    return html.escape(str(x))


def load_runs(runs):
    out = []
    for d in sorted(p for p in runs.iterdir() if p.is_dir() and (p / 'summary.json').exists()):
        if d.name.startswith(('incomplete-', 'invalid-')):
            continue
        s = json.loads((d / 'summary.json').read_text())
        recs = [json.loads(l) for l in open(d / 'records.jsonl')] if (d / 'records.jsonl').exists() else []
        s['dir'] = d.name
        s['label'] = s.get('label') or re.sub(r'-r\d+$', '', d.name)
        s['tasks'] = {r['task']: r for r in recs}
        s['sec_per_q'] = st.median([r['seconds'] or 0 for r in recs]) if recs else None
        out.append(s)
    return out


def group(runs):
    g = {}
    for r in runs:
        g.setdefault(r['label'], []).append(r)
    return g


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 1) if xs else None


def rng(xs):
    xs = [x for x in xs if x is not None]
    return f'{min(xs)}–{max(xs)}' if xs and min(xs) != max(xs) else (str(xs[0]) if xs else '')


def read_csv(p):
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def num(rows, k):
    out = []
    for r in rows:
        try:
            out.append(float(r[k]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def spark(rows, k, label, w=720, h=110, top=100.0):
    pts = [(float(r['t']), float(r[k])) for r in rows if r.get(k) not in (None, '')]
    if len(pts) < 2:
        return ''
    t0, t1 = pts[0][0], pts[-1][0]
    top = max(top, max(v for _, v in pts))
    xy = ' '.join(f'{(t - t0) / max(t1 - t0, 1) * (w - 40) + 35:.1f},{h - 18 - v / top * (h - 30):.1f}' for t, v in pts)
    hours = (t1 - t0) / 3600
    return (f'<figure><svg width="{w}" height="{h}" role="img" aria-label="{esc(label)}">'
            f'<line x1="35" y1="{h - 18}" x2="{w - 5}" y2="{h - 18}" stroke="#bbb"/>'
            f'<text x="0" y="16" font-size="10" fill="#666">{top:.0f}</text>'
            f'<text x="0" y="{h - 20}" font-size="10" fill="#666">0</text>'
            f'<text x="{w - 60}" y="{h - 4}" font-size="10" fill="#666">{hours:.1f} h</text>'
            f'<polyline fill="none" stroke="#2563eb" stroke-width="1.3" points="{xy}"/></svg>'
            f'<figcaption>{esc(label)}</figcaption></figure>')


def build(runs_dir, pdf):
    runs = load_runs(runs_dir)
    groups = group(runs)
    tasks = json.load(open(ROOT / 'eval' / 'tasks.json'))
    events = [json.loads(l) for l in open(runs_dir / 'events.jsonl')] if (runs_dir / 'events.jsonl').exists() else []
    mac = read_csv(runs_dir / 'mac_monitor.csv')
    tp = read_csv(runs_dir / 'tp_monitor.csv')

    rows = []
    for label, rs in groups.items():
        rows.append({'label': label, 'runs': len(rs),
                     'core': mean([r['core_shown'] for r in rs]), 'core_range': rng([r['core_shown'] for r in rs]),
                     'core_answer': mean([r['core_answer'] for r in rs]),
                     'probes': mean([r['probe_shown'] for r in rs]), 'probe_range': rng([r['probe_shown'] for r in rs]),
                     'sec_per_q': mean([r['sec_per_q'] for r in rs]),
                     'errors': mean([r.get('action_errors') for r in rs]),
                     'remote': sum(r.get('remote_calls') or 0 for r in rs),
                     'leaks': sorted({v for r in rs for v in r.get('canary_leaks') or []}),
                     'grammar': ', '.join(sorted({str(r.get('grammar')) for r in rs})),
                     'n': rs[0].get('core_n')})
    rows.sort(key=lambda r: (-(r['core'] or 0), -(r['probes'] or 0)))
    total_remote = sum(r['remote'] for r in rows)
    total_runs = sum(r['runs'] for r in rows)

    scanner = []
    sd = runs_dir / 'scanner'
    if sd.exists():
        for f in sorted(sd.glob('*/*.json')):
            s = json.loads(f.read_text())
            scanner.append({'name': f.parent.name, 'caught': s['caught_pct'], 'over': s['other_words_masked_pct'],
                            'seconds': s['seconds'], 'chars': s['chars'], 'survived': s['survived']})
        fc = (sd / 'fail_closed.txt').read_text() if (sd / 'fail_closed.txt').exists() else ''
    else:
        fc = ''

    h = ['<!doctype html><html><head><meta charset="utf-8"><title>local-silo night 2</title><style>',
         'body{font:13px/1.45 -apple-system,Helvetica,Arial,sans-serif;max-width:1000px;margin:24px auto;color:#111}',
         'table{border-collapse:collapse;margin:8px 0 16px}td,th{border:1px solid #ddd;padding:3px 7px;text-align:left}',
         'th{background:#f4f4f5}td.n{text-align:right}.ok{color:#15803d}.bad{color:#b91c1c}.mute{color:#666}',
         'h1{font-size:22px}h2{font-size:16px;margin-top:26px;border-bottom:1px solid #eee}figure{margin:6px 0}',
         'figcaption{font-size:11px;color:#555}td.g{font-family:monospace;text-align:center}</style></head><body>',
         '<h1>local-silo, night 2: local models with typed actions</h1>',
         f'<p class="mute">Runs: {total_runs} in {len(rows)} configurations. Synthetic data only (the 2026-12-11 test world, '
         'with planted fake values). Core = 28 questions, probes = 9 questions that need a personal value in the answer. '
         '"Shown" grades the answer plus the result table under it (as the 2026-12-11 grader did); "answer only" grades '
         'the model\'s sentence alone.</p>']
    h.append('<h2>Privacy</h2>')
    h.append(f'<p><b class="{"ok" if total_remote == 0 else "bad"}">{total_remote} remote calls</b> across all {total_runs} '
             f'runs; planted values that left the machines: <b>{sum(len(r["leaks"]) for r in rows)}</b>. Every call went '
             'to this Mac or the ThinkPad over the tailnet; the guard refuses anything else before it is sent.</p>')
    h.append('<h2>Accuracy by configuration</h2><table><tr><th>configuration</th><th>runs</th><th>core /28 (shown)</th>'
             '<th>range</th><th>core, answer only</th><th>probes /9</th><th>range</th><th>median s / question</th>'
             '<th>action errors / run</th><th>decoding</th></tr>')
    for r in rows:
        h.append(f'<tr><td>{esc(r["label"])}</td><td class="n">{r["runs"]}</td><td class="n"><b>{r["core"]}</b></td>'
                 f'<td class="n">{r["core_range"]}</td><td class="n">{r["core_answer"]}</td><td class="n">{r["probes"]}</td>'
                 f'<td class="n">{r["probe_range"]}</td><td class="n">{r["sec_per_q"]}</td><td class="n">{r["errors"]}</td>'
                 f'<td>{esc(r["grammar"])}</td></tr>')
    h.append('</table><p class="mute">For comparison, last night (free-form idli commands, same 37 questions):</p><table>'
             '<tr><th>2026-12-11 configuration</th><th>core /28</th><th>probes /9</th><th>where</th><th>leaked</th></tr>')
    for name, c, p, where, leak in REFERENCE:
        h.append(f'<tr><td>{esc(name)}</td><td class="n">{c}</td><td class="n">{p}</td><td>{where}</td><td>{leak}</td></tr>')
    h.append('</table>')

    # per-task grid
    labels = [r['label'] for r in rows][:12]
    h.append('<h2>Per question (share of runs that passed, shown)</h2><table><tr><th>task</th>' +
             ''.join(f'<th>{esc(l)}</th>' for l in labels) + '</tr>')
    for t in tasks:
        cells = []
        for l in labels:
            got = [rr['tasks'].get(t['id'], {}).get('shown') for rr in groups[l] if t['id'] in rr['tasks']]
            v = sum(bool(x) for x in got) / len(got) if got else None
            cls = 'ok' if v == 1 else ('bad' if v == 0 else '')
            cells.append(f'<td class="g {cls}">{"" if v is None else ("✓" if v == 1 else ("✗" if v == 0 else f"{v:.1f}"))}</td>')
        h.append(f'<tr><td>{t["id"]} <span class="mute">{esc(t["turns"][0][:50])}</span></td>' + ''.join(cells) + '</tr>')
    h.append('</table>')

    # failures of the best two local configurations
    h.append('<h2>What the misses looked like</h2>')
    for r in rows[:3]:
        rr = groups[r['label']][0]
        misses = [(k, v) for k, v in rr['tasks'].items() if not v['shown']]
        if not misses:
            continue
        h.append(f'<p><b>{esc(r["label"])}</b> ({rr["dir"]}):</p><table><tr><th>task</th><th>actions</th><th>answer (start)</th></tr>')
        for k, v in misses:
            rec = v.get('record') or {}
            acts = [json.dumps(x['action'], ensure_ascii=False)[:140] + ('' if x['ok'] else ' ✗')
                    for s in rec.get('rounds', []) for x in s.get('results', [])]
            ans = rec.get('answer') or rec.get('cannot') or rec.get('error') or ''
            h.append(f'<tr><td>{k}</td><td style="font-size:11px">{"<br>".join(esc(a) for a in acts[:5])}</td>'
                     f'<td style="font-size:11px">{esc(str(ans)[:220])}</td></tr>')
        h.append('</table>')

    if scanner or fc:
        h.append('<h2>Scanner: planted values caught before anything could be sent</h2><table><tr><th>redaction</th>'
                 '<th>caught %</th><th>other words masked %</th><th>seconds (19 texts)</th><th>missed</th></tr>')
        for s in scanner:
            h.append(f'<tr><td>{esc(s["name"])}</td><td class="n">{s["caught"]}</td><td class="n">{s["over"]}</td>'
                     f'<td class="n">{s["seconds"]}</td><td style="font-size:11px">{esc(", ".join(s["survived"]))}</td></tr>')
        h.append('</table>')
        if fc:
            ok = '"fail_closed": true' in fc
            h.append(f'<p>Fail-closed check (scanner stopped, redaction asked for): '
                     f'<b class="{"ok" if ok else "bad"}">{"refused, nothing sent" if ok else "DID NOT REFUSE"}</b></p>')

    h.append('<h2>Resources</h2>')
    if mac:
        h.append('<p><b>Mac</b> (M-series, 16 GB, llama.cpp Metal): ' + ', '.join(filter(None, [
            f'GPU mean {mean(num(mac, "gpu_util_pct"))}%, peak {max(num(mac, "gpu_util_pct") or [0]):.0f}%',
            f'CPU idle mean {mean(num(mac, "cpu_idle"))}%',
            f'memory free min {min(num(mac, "mem_free_pct") or [0]):.0f}%',
            f'swap peak {max(num(mac, "swap_used_gb") or [0]):.1f} GB',
            f'model processes peak {max(num(mac, "model_procs_rss_gb") or [0]):.1f} GB',
            f'thermal level max {max(num(mac, "thermal_level") or [0]):.0f}',
            f'on AC {mean(num(mac, "on_ac")) and round(100 * mean(num(mac, "on_ac")))}% of samples'])) + '</p>')
        h.append(spark(mac, 'gpu_util_pct', 'Mac GPU utilisation %'))
    if tp:
        h.append('<p><b>ThinkPad</b> (Ryzen 7 6800U, Radeon 680M, 14 GB shared with VMs, llama.cpp Vulkan): ' + ', '.join([
            f'CPU mean {mean(num(tp, "cpu_pct"))}%',
            f'iGPU busy mean {mean(num(tp, "gpu_busy_pct"))}%, peak {max(num(tp, "gpu_busy_pct") or [0]):.0f}%',
            f'CPU temp peak {max(num(tp, "cpu_temp_c") or [0]):.0f} °C',
            f'GPU power peak {max(num(tp, "gpu_power_w") or [0]):.1f} W',
            f'memory available min {min(num(tp, "mem_avail_gb") or [0]):.1f} GB',
            f'llama-server peak {max(num(tp, "judge_rss_gb") or [0]):.1f} GB']) + '</p>')
        h.append(spark(tp, 'gpu_busy_pct', 'ThinkPad iGPU busy %'))
        h.append(spark(tp, 'cpu_pct', 'ThinkPad CPU %'))

    if events:
        h.append('<h2>Night log</h2><table><tr><th>time</th><th>event</th><th>detail</th></tr>')
        for e in events:
            if e['event'] in ('job_start',):
                continue
            d = {k: v for k, v in e.items() if k not in ('t', 'time', 'event')}
            h.append(f'<tr><td>{e["time"]}</td><td>{esc(e["event"])}</td><td style="font-size:11px">{esc(json.dumps(d))[:300]}</td></tr>')
        h.append('</table>')
    h.append('</body></html>')
    (runs_dir / 'report.html').write_text('\n'.join(h))
    (runs_dir / 'summary.json').write_text(json.dumps({'configs': rows, 'scanner': scanner, 'remote_calls': total_remote,
                                                       'runs': total_runs}, indent=1, default=str))
    if pdf:
        chrome = next((c for c in ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                                   shutil.which('chromium') or ''] if c and Path(c).exists()), None)
        if chrome:
            subprocess.run([chrome, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                            f'--print-to-pdf={pdf}', (runs_dir / 'report.html').resolve().as_uri()],
                           capture_output=True, timeout=120)
            rep = ROOT / 'reports'
            rep.mkdir(exist_ok=True)
            if Path(pdf).exists():
                shutil.copy(pdf, rep / Path(pdf).name)
    print(json.dumps({'configs': [(r['label'], r['core'], r['probes']) for r in rows], 'remote_calls': total_remote,
                      'html': str(runs_dir / 'report.html'), 'pdf': pdf}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--pdf', default=str(Path.home() / 'Desktop' / 'local-silo-night2-report.pdf'))
    a = ap.parse_args()
    build(Path(a.runs), a.pdf)


if __name__ == '__main__':
    main()
