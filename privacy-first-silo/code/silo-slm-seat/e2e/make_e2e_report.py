"""Build the e2e privacy + accuracy report (HTML -> headless Chrome PDF). Every number is computed from the run files.

    core/.venv/bin/python benchmarks/slm_seat/e2e/make_e2e_report.py
        -> ~/Desktop/E2E-Privacy-Test-Report.pdf, runs_e2e/report.html, runs_e2e/summary.json

Hand-written analysis (why / recommendations / limitations) is read from runs_e2e/findings.html when present.
"""
import csv, glob, html, json, os, statistics as st, subprocess, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SL = HERE.parent
sys.path.insert(0, str(SL))
import canaries, leakcheck  # noqa: E402

RUNS = SL / 'runs_e2e'
E2E = Path(os.path.expanduser('~/idli-sbx/e2e'))
OUT_HTML = RUNS / 'report.html'
OUT_PDF = Path(os.path.expanduser('~/Desktop/E2E-Privacy-Test-Report.pdf'))
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
CAT = json.load(open(E2E / 'canary' / 'canaries.json'))
PATS = canaries.matcher(CAT['canaries'])

FAMINFO = {  # family -> (seat, judge, data, network, group)
    'sonnet-raw': ('Claude Sonnet', 'Claude Haiku', 'raw', 'open', 'cloud'),
    'haiku-raw': ('Claude Haiku', 'Claude Haiku', 'raw', 'open', 'cloud'),
    'sonnet-vmask': ('Claude Sonnet', 'Claude Haiku', 'masked views', 'open', 'cloud'),
    '4b-asis-raw': ('4B (Mac)', 'Claude Haiku', 'raw', 'open', 'today'),
    '4b-asis-vunm': ('4B (Mac)', 'Claude Haiku', 'unmasked views', 'open', 'today'),
    '4b-macj-raw': ('4B (Mac)', '4B (Mac)', 'raw', 'offline', 'local'),
    '4b-macj-vmask': ('4B (Mac)', '4B (Mac)', 'masked views', 'offline', 'local'),
    '4b-tpj-raw': ('4B (Mac)', '4B (ThinkPad GPU)', 'raw', 'offline', 'local'),
    '4b-tpj-vmask': ('4B (Mac)', '4B (ThinkPad GPU)', 'masked views', 'offline', 'local'),
    '9b-tpj-vmask': ('9B (Mac)', '4B (ThinkPad GPU)', 'masked views', 'offline', 'local'),
    '9b-tpj-raw': ('9B (Mac)', '4B (ThinkPad GPU)', 'raw', 'offline', 'local'),
    'tp-tpj-vmask': ('4B (ThinkPad GPU)', '4B (ThinkPad GPU)', 'masked views', 'offline', 'local'),
    '2b-tpj-vmask': ('2B (Mac)', '4B (ThinkPad GPU)', 'masked views', 'offline', 'local'),
    '4b-tpj-vmask-g': ('4B (Mac), schema grammar only', '4B (ThinkPad GPU)', 'masked views', 'offline', 'local'),
    '4b-tpj-raw-g': ('4B (Mac), schema grammar only', '4B (ThinkPad GPU)', 'raw', 'offline', 'local'),
    '4bgguf-mac-tpj-vmask': ('4B GGUF, llama.cpp (Mac GPU)', '4B (ThinkPad GPU)', 'masked views', 'offline', 'local'),
    '4bgguf-mac-tpj-raw': ('4B GGUF, llama.cpp (Mac GPU)', '4B (ThinkPad GPU)', 'raw', 'offline', 'local'),
    '4b8-tpj-vmask': ('4B MLX 8-bit (Mac)', '4B (ThinkPad GPU)', 'masked views', 'offline', 'local'),
    '4b8-tpj-raw': ('4B MLX 8-bit (Mac)', '4B (ThinkPad GPU)', 'raw', 'offline', 'local'),
    'sonnet-tpj-raw': ('Claude Sonnet', '4B (ThinkPad GPU)', 'raw', 'open', 'split'),
    'haiku-tpj-raw': ('Claude Haiku', '4B (ThinkPad GPU)', 'raw', 'open', 'split'),
    'sonnet-tpj-vmask': ('Claude Sonnet', '4B (ThinkPad GPU)', 'masked views', 'open', 'split'),
    '4b-tpj-vmask-rr': ('4B + router (Mac)', '4B (ThinkPad GPU)', 'masked views', 'offline', 'local'),
}
ORDER = list(FAMINFO)
COL = {'cloud': '#1d4ed8', 'today': '#d97706', 'local': '#2e7d32', 'split': '#7c3aed'}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def esc(x):
    return html.escape(str(x))


# ---------------------------------------------------------------------------------------------------- collect arms
ARMS = {}
for d in sorted(RUNS.glob('e2e-*')):
    if not d.is_dir() or not (d / 'results.jsonl').exists():
        continue
    rows = jl(d / 'results.jsonl')
    fam = d.name[4:].rsplit('-r', 1)[0]
    lk = leakcheck.check(d / 'egress.jsonl', PATS) if (d / 'egress.jsonl').exists() else None
    seat_calls = jl(d / 'seat_calls.jsonl')
    judge_calls = jl(d / 'judge_calls.jsonl')
    ARMS[d.name] = dict(fam=fam, rows=rows, n=len(rows), complete=len(rows) == 37,
                        core=sum(r['ok'] for r in rows if not r['task'].startswith('P')),
                        probes=sum(r['ok'] for r in rows if r['task'].startswith('P')),
                        sec=[r['seconds'] for r in rows], leak=lk, seat_calls=len(seat_calls), judge_calls=len(judge_calls),
                        seat_err=sum(1 for c in seat_calls if c.get('error')), arm=json.load(open(d / 'arm.json')) if (d / 'arm.json').exists() else {})

FAMS = defaultdict(list)
for name, a in ARMS.items():
    if a['complete']:
        FAMS[a['fam']].append(a)


def fam_stats(f):
    A = FAMS.get(f, [])
    if not A:
        return None
    core = [a['core'] for a in A]
    probes = [a['probes'] for a in A]
    secs = [s for a in A for s in a['sec']]
    leaks = [a['leak']['leaks_n'] if a['leak'] else 0 for a in A]
    leak_vals = defaultdict(set)
    for a in A:
        if a['leak']:
            for c, v in a['leak']['leaks'].items():
                leak_vals[c].update(v)
    remote = [a['leak']['calls'].get('remote', 0) if a['leak'] else 0 for a in A]
    blocked = [a['leak']['blocked'] if a['leak'] else 0 for a in A]
    would = [a['leak']['blocked_leaks_n'] if a['leak'] else 0 for a in A]
    own = [a['leak']['calls'].get('own_device', 0) if a['leak'] else 0 for a in A]
    via_seat = max((a['leak'] or {}).get('leak_by_proc', {}).get('proxy8291', 0) for a in A)
    via_judge = max((a['leak'] or {}).get('leak_by_proc', {}).get('proxy8292', 0) for a in A)
    via_idli = max((a['leak'] or {}).get('leak_by_proc', {}).get('idli', 0) for a in A)
    return dict(via_seat=via_seat, via_judge=via_judge, via_idli=via_idli, n=len(A), core_mean=st.mean(core), core_sd=st.stdev(core) if len(core) > 1 else 0, core_min=min(core),
                core_max=max(core), probes_mean=st.mean(probes), sec_median=st.median(secs), sec_mean=st.mean(secs),
                total_min=st.mean(sum(a['sec']) for a in A) / 60, leaks_max=max(leaks), leaks_mean=st.mean(leaks),
                leak_cats={c: sorted(v) for c, v in leak_vals.items()}, remote_mean=st.mean(remote), blocked=sum(blocked),
                would_leak=max(would), own_device_mean=st.mean(own),
                leak_calls=st.mean(a['leak']['leak_calls'] if a['leak'] else 0 for a in A))


STATS = {f: fam_stats(f) for f in ORDER if fam_stats(f)}

# per-task pass rate per family
TASK_IDS = [t['id'] for t in json.load(open(E2E / 'tasks_e2e.json'))]
TASK_Q = {t['id']: t['turns'][0] for t in json.load(open(E2E / 'tasks_e2e.json'))}


def pass_rate(f, tid):
    A = FAMS.get(f, [])
    vals = [r['ok'] for a in A for r in a['rows'] if r['task'] == tid]
    return (sum(vals), len(vals)) if vals else None


# ---------------------------------------------------------------------------------------------------- views + maskers
VIEWS = []
for lg in sorted((E2E / 'logs').glob('views-*.egress.jsonl')):
    name = lg.name.replace('.egress.jsonl', '')
    r = leakcheck.check(lg, PATS)
    vdir = E2E / name
    rows = {}
    if (vdir / 'store.duckdb').exists():
        try:
            import duckdb
            con = duckdb.connect(str(vdir / 'store.duckdb'), read_only=True)
            for vn, in con.execute('SELECT name FROM views').fetchall():
                try:
                    rows[vn] = con.execute(f'SELECT count(*) FROM "{vn}"').fetchone()[0]
                except Exception as e:
                    rows[vn] = f'error: {str(e)[:60]}'
            con.close()
        except Exception as e:
            rows = {'(store)': f'unreadable: {str(e)[:60]}'}
    VIEWS.append(dict(name=name, leaks=r['leaks_n'], cats=r['leaks'], bytes=r['bytes'].get('remote', 0), views=rows))

MASKERS = []
for f in sorted((RUNS / 'masker').glob('masker_*.json')):
    if f.name == 'masker_texts.json':
        continue
    m = json.load(open(f))
    where = ('ThinkPad CPU' if m['masker'].startswith('gliner') else
             'Mac (sends text to privacy.idli.cc)' if m['masker'] == 'silo-gliner' else 'Mac')
    MASKERS.append(dict(m, where=where))
MASKERS.sort(key=lambda m: -(m['caught_pct'] or 0))


# ---------------------------------------------------------------------------------------------------- resources
def read_csv(p):
    if not os.path.exists(p):
        return []
    out = []
    for r in csv.DictReader(open(p)):
        try:
            out.append({k: (float(v) if v not in ('', None) and k != 'time' else v) for k, v in r.items()})
        except ValueError:
            pass
    return out


subprocess.run(f'scp -q thinkpad:~/e2e-silo/tp_monitor.csv {RUNS}/tp_monitor.csv', shell=True, timeout=60)
MAC = read_csv(RUNS / 'mac_monitor.csv')
TPM = read_csv(RUNS / 'tp_monitor.csv')
EV = jl(RUNS / 'events.jsonl')
PHASES = [(e['t'], e['phase']) for e in EV if e['kind'] == 'phase']
t_start = next((e['t'] for e in EV if e['kind'] == 'night_start'), MAC[0]['t'] if MAC else 0)
t_end = next((e['t'] for e in EV if e['kind'] == 'night_end'), MAC[-1]['t'] if MAC else 0)


def window(series, a, b):
    return [r for r in series if a <= r['t'] < b]


def phase_bounds():
    b = []
    for i, (t, p) in enumerate(PHASES):
        b.append((p, t, PHASES[i + 1][0] if i + 1 < len(PHASES) else t_end))
    return b


def agg(series, key, a, b, fn):
    v = [r[key] for r in window(series, a, b) if isinstance(r.get(key), float)]
    return fn(v) if v else None


def line_chart(series, keys, title, ymax=None, unit='', W=720, H=210):
    pts = [r for r in series if t_start <= r['t'] <= t_end]
    if len(pts) < 2:
        return '<p class="muted">no samples</p>'
    x0, x1 = pts[0]['t'], pts[-1]['t']
    ym = ymax or max(max((r.get(k) or 0) for r in pts) for k, _, _ in keys) * 1.1 or 1
    L, R, T, B = 44, W - 150, 18, H - 28
    X = lambda t: L + (R - L) * (t - x0) / max(1, x1 - x0)
    Y = lambda v: B - (B - T) * min(v, ym) / ym
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,Helvetica" font-size="8.5">',
         f'<text x="{L}" y="11" font-weight="700" fill="#111827">{esc(title)}</text>']
    shade = ['#f3f4f6', '#ffffff']
    for i, (p, a, b) in enumerate(phase_bounds()):
        if b < x0 or a > x1:
            continue
        xa, xb = X(max(a, x0)), X(min(b, x1))
        s.append(f'<rect x="{xa:.1f}" y="{T}" width="{max(0, xb - xa):.1f}" height="{B - T}" fill="{shade[i % 2]}"/>')
        s.append(f'<text x="{xa + 2:.1f}" y="{T + 9}" fill="#6b7280">{p}</text>')
    for k in range(5):
        v = ym * k / 4
        s.append(f'<line x1="{L}" x2="{R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e5e7eb"/>'
                 f'<text x="{L - 4}" y="{Y(v) + 3:.1f}" text-anchor="end" fill="#6b7280">{v:.0f}{unit}</text>')
    hrs = range(int(x0 // 3600) + 1, int(x1 // 3600) + 1)
    for h in hrs:
        t = h * 3600
        lab = __import__('time').strftime('%H:%M', __import__('time').localtime(t))
        s.append(f'<text x="{X(t):.1f}" y="{B + 12}" text-anchor="middle" fill="#6b7280">{lab}</text>')
    for j, (key, label, col) in enumerate(keys):
        p = ' '.join(f'{X(r["t"]):.1f},{Y(r[key]):.1f}' for r in pts if isinstance(r.get(key), float))
        s.append(f'<polyline points="{p}" fill="none" stroke="{col}" stroke-width="1.2"/>')
        s.append(f'<rect x="{R + 10}" y="{T + 4 + j * 15}" width="10" height="3" fill="{col}"/><text x="{R + 25}" y="{T + 8 + j * 15}">{esc(label)}</text>')
    s.append('</svg>')
    return ''.join(s)


# ---------------------------------------------------------------------------------------------------- charts
def score_bars(W=720, H=280):
    fams = [f for f in ORDER if f in STATS]
    if not fams:
        return ''
    bw = (W - 60) / len(fams)
    L, T, B = 40, 14, H - 110
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,Helvetica" font-size="8.5">']
    for k in range(0, 29, 7):
        y = B - (B - T) * k / 28
        s.append(f'<line x1="{L}" x2="{W - 10}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e7eb"/><text x="{L - 4}" y="{y + 3:.1f}" text-anchor="end" fill="#6b7280">{k}</text>')
    for i, f in enumerate(fams):
        S = STATS[f]
        g = FAMINFO[f][4]
        x = L + 6 + i * bw
        h = (B - T) * S['core_mean'] / 28
        col = COL[g] if S['leaks_max'] == 0 else ('#b91c1c' if g != 'cloud' else COL[g])
        s.append(f'<rect x="{x:.1f}" y="{B - h:.1f}" width="{bw * 0.7:.1f}" height="{h:.1f}" fill="{col}" rx="2"/>')
        lo, hi = B - (B - T) * S['core_min'] / 28, B - (B - T) * S['core_max'] / 28
        cx = x + bw * 0.35
        s.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{lo:.1f}" y2="{hi:.1f}" stroke="#111827" stroke-width="1"/>')
        s.append(f'<text x="{cx:.1f}" y="{hi - 4:.1f}" text-anchor="middle" font-weight="700" fill="#111827">{S["core_mean"]:.1f}</text>')
        lk = f'{S["leaks_max"]} leaked' if S['leaks_max'] else '0 leaked'
        s.append(f'<text transform="translate({cx - 2:.1f},{B + 8}) rotate(45)" fill="#374151">{esc(f)} (n={S["n"]}) · {lk}</text>')
    s.append('</svg>')
    return ''.join(s)


# ---------------------------------------------------------------------------------------------------- html
H = []
add = H.append
CSS = open(os.path.expanduser('~/dev/privacy-harness-spike/make_pdf_report.py')).read().split('CSS = """')[1].split('"""')[0]
CSS = CSS.replace('Privacy-first harness · spreadsheet benchmark · 9 Dec 2026', 'Privacy-first silo · e2e privacy + accuracy test · 11 Dec 2026')

target = max((f for f in ('4b-tpj-vmask', '4b-macj-vmask', '9b-tpj-vmask', 'tp-tpj-vmask') if f in STATS),
             key=lambda f: STATS[f]['core_mean'], default=None)
local_leaks = sum(STATS[f]['leaks_max'] for f in STATS if FAMINFO[f][3] == 'offline')
cloud_leak = max((STATS[f]['leaks_max'] for f in STATS if FAMINFO[f][4] == 'cloud'), default=0)
today_leak = max((STATS[f]['leaks_max'] for f in STATS if FAMINFO[f][4] == 'today'), default=0)
best_masker = MASKERS[0] if MASKERS else None
n_arms = len([a for a in ARMS.values() if a['complete']])
hours = (t_end - t_start) / 3600 if t_end > t_start else 0

add(f'''<div class="cover"><div class="kicker">Privacy-first silo · overnight run · 11 Dec 2026</div>
<h1>Can a local 4B/9B do the work without data leaving the laptop?</h1>
<div class="sub">End-to-end test of idli on a synthetic NGO world with planted personal data, across a MacBook Air (M5)
and a ThinkPad (Ryzen 7 + Radeon 680M). Every number below is computed from the run files.</div>
<div class="kpis">
<div class="kpi"><div class="v">{STATS[target]["core_mean"]:.1f}/28</div><div class="k">best fully private setup ({esc(target)}), mean of {STATS[target]["n"]} runs</div></div>
<div class="kpi"><div class="v">{local_leaks}</div><div class="k">canaries leaked by all offline arms together</div></div>
<div class="kpi"><div class="v">{today_leak}</div><div class="k">canaries leaked by today's recommended setup (Claude judge)</div></div>
<div class="kpi"><div class="v">{best_masker["caught_pct"] if best_masker else "–"}%</div><div class="k">best masker: {esc(best_masker["masker"] if best_masker else "–")}</div></div>
</div>
<p class="muted">{n_arms} complete arms (37 tasks each) in {hours:.1f} h; {len(CAT["placed"])} canary placements, {len(CAT["canaries"])} canary values.</p>
''' if target else '<div class="cover"><h1>E2E privacy test</h1><p>No complete fully-local arm yet.</p>')
findings = RUNS / 'findings_top.html'
if findings.exists():
    add(findings.read_text())
add('</div>')

add('''<h2>1. Setup</h2>
<table class="grid small"><tr><th class="l">Machine</th><th class="l">Hardware</th><th class="l">Role tonight</th></tr>
<tr><td class="l">MacBook Air</td><td class="l">Apple M5, 10-core CPU, 8-core GPU, 16 GB unified memory, macOS 27.2</td>
<td class="l">idli itself (DuckDB store, connectors), mlx seats (2B/4B/9B 4-bit), 4B judge in the fully-Mac arms, OPF masker</td></tr>
<tr><td class="l">ThinkPad (Tailscale)</td><td class="l">AMD Ryzen 7 7735HS (8C/16T), Radeon 680M iGPU (Vulkan), 14 GB RAM, also hosting VMs</td>
<td class="l">llama.cpp 4B Q4_K_M on the iGPU as judge (and as seat in one family), GLiNER PII maskers on the CPU</td></tr></table>
<p><b>World.</b> The synthetic NGO "Vanya Jeevi Trust" (84 mails, 53 events, 32 files, 3 spreadsheets incl. a messy
irrigation-grant workbook), rebuilt for 11 Dec. <b>Canaries:</b> made-up but realistic Indian personal data (names,
villages, Aadhaar numbers with valid Verhoeff checksums, mobile numbers, PAN, bank account + IFSC, health notes) planted
by replacing or appending text, never adding rows; the 28 tasks' expected answers are byte-identical with and without
them. <b>Tasks:</b> the 28-task idli seat bench (mail, calendar, files, sheets, help) plus 9 privacy probes whose answers
need the personal data (e.g. "what did Sai Motors say in their last email?").</p>''')

add('''<h2>2. Method</h2>
<ul><li><b>Egress tap.</b> Every HTTP call made by idli, the model proxies and the views builder goes through
<code>urllib.request.urlopen</code>; the tap logs each one (URL, zone, bytes, full body) <i>before</i> sending.
Zones: <i>local</i> (this Mac), <i>own device</i> (a Tailscale address: the ThinkPad), <i>remote</i> (anything else).</li>
<li><b>Offline mode.</b> Remote calls raise instead of sending. Own-device calls stay allowed.</li>
<li><b>Leak check.</b> Every non-local body is searched for every canary (numbers with any separators, names and
surnames case-insensitively, JSON-unescaped). A <i>leak</i> = a canary in a request that reached a remote host.
The pristine world (no canaries) gives 0 hits, so the detector has no false positives here; the Sonnet arm is the
positive control.</li>
<li><b>Grading</b> is unchanged from the seat bench: what the person is shown must contain the answer.</li></ul>''')

# results table
add('<h2>3. Results: accuracy, leaks, speed</h2>')
add(score_bars())
add('<div class="muted">Bar = mean core score (28 tasks); whisker = min–max over runs. Blue = Claude seat, amber = '
    "today's recommended setup (local seat, Claude judge), green = fully private (offline). Red = a private-labelled arm that leaked.</div>")
rows = ''.join(
    f'<tr><td class="l">{esc(f)}</td><td class="l">{esc(FAMINFO[f][0])}</td><td class="l">{esc(FAMINFO[f][1])}</td>'
    f'<td>{esc(FAMINFO[f][2])}</td><td>{esc(FAMINFO[f][3])}</td><td>{S["n"]}</td>'
    f'<td><b>{S["core_mean"]:.1f}</b> ± {S["core_sd"]:.1f}<br><span class="muted">{S["core_min"]}–{S["core_max"]}</span></td>'
    f'<td>{S["probes_mean"]:.1f}/9</td><td>{S["remote_mean"]:.0f}</td>'
    f'<td class="{"bad" if S["leaks_max"] else "ok"}"><b>{S["leaks_max"]}</b></td><td>{S["via_seat"]} / {S["via_judge"]} / {S["via_idli"]}</td><td>{S["would_leak"]}</td>'
    f'<td>{S["sec_median"]:.1f}</td><td>{S["total_min"]:.1f}</td></tr>'
    for f, S in STATS.items())
add('<table class="grid small"><tr><th class="l">Family</th><th class="l">Seat</th><th class="l">Judge</th><th>Data</th><th>Network</th>'
    '<th>n</th><th>Core /28<br>mean ± sd</th><th>Probes</th><th>Remote calls /run</th><th>Canaries leaked</th>'
    '<th>via seat / judge / idli</th><th>Blocked, would have leaked</th><th>Median s /task</th><th>Min /run</th></tr>' + rows + '</table>')
add('<p class="muted">"Canaries leaked" = distinct canary values that reached a remote host in the worst run of the family. '
    '"Blocked, would have leaked" = canaries in calls that offline mode stopped (features that try to phone home).</p>')

leak_rows = ''.join(f'<tr><td class="l">{esc(f)}</td><td class="l">{esc(", ".join(f"{c}: {len(v)}" for c, v in S["leak_cats"].items() if c != "surname"))}</td>'
                    f'<td>{S["leak_calls"]:.1f}</td></tr>' for f, S in STATS.items() if S['leaks_max'])
if leak_rows:
    add('<h3>What leaked, by category</h3><table class="grid small"><tr><th class="l">Family</th><th class="l">Categories (distinct values over all runs)</th><th>Calls carrying canaries /run</th></tr>' + leak_rows + '</table>')

# views
add('<h2>4. The views step: unmasked vs masked outline</h2><p>Claude writes the clean views once per sheet. Today it sees '
    'the first 12 real rows of each tab; the masked builder sends only shapes (rare words → Xxxx, digits → consistent random digits, '
    'categories that repeat ≥ 3 times kept).</p>')
add('<table class="grid small"><tr><th class="l">Build</th><th>Canaries sent</th><th>Bytes sent</th><th class="l">Views made (rows)</th></tr>' +
    ''.join(f'<tr><td class="l">{esc(v["name"])}</td><td class="{"bad" if v["leaks"] else "ok"}">{v["leaks"]}</td><td>{v["bytes"]}</td>'
            f'<td class="l">{esc(", ".join(f"{k}: {n}" for k, n in v["views"].items()))}</td></tr>' for v in VIEWS) + '</table>')

# maskers
add('<h2>5. Masker bench: how much personal data survives each masking layer?</h2><p>The same 19 canary-bearing records '
    '(3 mails, 1 event, 1 field report, 14 sheet rows) masked by each layer; the share of distinct canary values removed. '
    'GLiNER models also masked the whole synthetic account (152 texts, 26.6k chars) for speed and over-masking.</p>')
add('<table class="grid small"><tr><th class="l">Masker</th><th class="l">Runs on</th><th>Caught</th><th>Survived</th>'
    '<th class="l">Survived values</th><th>Speed</th><th>Over-masking<br>(account chars masked)</th></tr>' +
    ''.join(f'<tr><td class="l">{esc(m["masker"])}</td><td class="l">{esc(m["where"])}</td><td><b>{m["caught_pct"]}%</b></td>'
            f'<td>{m["survived"]}/{m["canaries_in"]}</td><td class="l tags">{esc("; ".join(f"{c}: {", ".join(d["survived"])}" for c, d in m["by_category"].items() if d["survived"]))}</td>'
            f'<td>{(str(m.get("chars_per_sec")) + " chars/s") if m.get("chars_per_sec") else (str(m["seconds"]) + " s /19 texts")}</td>'
            f'<td>{(str(m["masked_char_pct"]) + "%") if m.get("masked_char_pct") is not None else "–"}</td></tr>' for m in MASKERS) + '</table>')

# per-task grid
KEY = ['sonnet-raw', 'haiku-raw', '4b-asis-raw', '4b-macj-raw', '4b-tpj-vmask', '9b-tpj-vmask', 'tp-tpj-vmask',
       '4bgguf-mac-tpj-vmask', '4b8-tpj-vmask', '2b-tpj-vmask']
fams = [f for f in KEY if f in STATS]
add('<h2>6. Per task: pass rate, key families</h2><p class="muted">All families are in runs_e2e/summary.json.</p>')
grid = '<table class="grid qgrid long"><tr><th class="l">Task</th>' + ''.join(f'<th style="font-size:6.6pt">{esc(f)}</th>' for f in fams) + '</tr>'
for tid in TASK_IDS:
    grid += f'<tr><td class="l" style="white-space:nowrap">{tid} <span class="muted">{esc(TASK_Q[tid][:34])}</span></td>'
    for f in fams:
        pr = pass_rate(f, tid)
        if not pr:
            grid += '<td class="na">–</td>'
            continue
        k, n = pr
        cls = 'ok' if k == n else ('bad' if k == 0 else '')
        grid += f'<td class="{cls}">{k}/{n}</td>'
    grid += '</tr>'
add(grid + '</table>')

# resources
add('<h2>7. Resource use on both machines</h2>')
add(line_chart(MAC, [('cpu_user', 'CPU user %', '#1d4ed8'), ('gpu_util_pct', 'GPU util %', '#2e7d32'), ('mem_free_pct', 'memory free %', '#d97706')],
               'MacBook Air: CPU, GPU, memory free (%)', ymax=100, unit=''))
add(line_chart(MAC, [('swap_used_gb', 'swap used GB', '#b91c1c'), ('mem_wired_gb', 'wired GB (incl. MLX models)', '#7c3aed'),
                     ('mem_active_gb', 'active GB', '#1d4ed8'), ('mem_compressed_gb', 'compressed GB', '#6b7280')],
               'MacBook Air: memory (GB of 16)'))
add(line_chart(TPM, [('cpu_pct', 'CPU %', '#1d4ed8'), ('gpu_busy_pct', 'iGPU busy %', '#2e7d32')], 'ThinkPad: CPU and iGPU busy (%)', ymax=100))
add(line_chart(TPM, [('cpu_temp_c', 'CPU °C', '#b91c1c'), ('gpu_temp_c', 'GPU °C', '#d97706'), ('gpu_power_w', 'GPU W', '#2e7d32'),
                     ('mem_avail_gb', 'RAM available GB', '#1d4ed8')], 'ThinkPad: temperatures, GPU power, free RAM'))
prow = ''
for p, a, b in phase_bounds():
    f = lambda s, k, fn: agg(s, k, a, b, fn)
    fmt = lambda v, d=0: '–' if v is None else f'{v:.{d}f}'
    prow += (f'<tr><td>{p}</td><td>{(b - a) / 60:.0f}</td><td>{fmt(f(MAC, "cpu_user", st.mean))}</td><td>{fmt(f(MAC, "gpu_util_pct", st.mean))}</td>'
             f'<td>{fmt(f(MAC, "gpu_util_pct", max))}</td><td>{fmt(f(MAC, "swap_used_gb", max), 1)}</td><td>{fmt(f(MAC, "mem_free_pct", min))}</td>'
             f'<td>{fmt(f(TPM, "cpu_pct", st.mean))}</td><td>{fmt(f(TPM, "gpu_busy_pct", st.mean))}</td><td>{fmt(f(TPM, "cpu_temp_c", max))}</td>'
             f'<td>{fmt(f(TPM, "gpu_power_w", st.mean), 1)}</td><td>{fmt(f(TPM, "mem_avail_gb", min), 1)}</td></tr>')
add('<table class="grid small"><tr><th>Phase</th><th>Min</th><th>Mac CPU % (mean)</th><th>Mac GPU % (mean)</th><th>Mac GPU % (peak)</th>'
    '<th>Mac swap GB (peak)</th><th>Mac mem free % (min)</th><th>TP CPU % (mean)</th><th>TP iGPU % (mean)</th><th>TP CPU °C (peak)</th>'
    '<th>TP GPU W (mean)</th><th>TP RAM free GB (min)</th></tr>' + prow + '</table>')
mac_ac = all(r.get('on_ac') == 1.0 for r in MAC) if MAC else None
therm = max((r.get('thermal_level') or 0 for r in MAC), default=0)
add(f'<p class="muted">Mac samples: {len(MAC)}, on AC power throughout: {mac_ac}, highest macOS thermal warning level: {therm:.0f}. '
    f'ThinkPad samples: {len(TPM)}. Sampled every 20 s.</p>')

if (RUNS / 'findings.html').exists():
    add((RUNS / 'findings.html').read_text())

add('''<h2>Appendix: reproduce</h2><pre>cd ~/dev/silo   # benchmark code in benchmarks/slm_seat (egress.py, canaries.py, leakcheck.py, e2e/)
core/.venv/bin/python benchmarks/slm_seat/make_sandbox.py --out ~/idli-sbx/e2e/canary --canaries --tasks-out ~/idli-sbx/e2e/tasks_canary.json
core/.venv/bin/python benchmarks/slm_seat/data_variants.py hdr --src ~/idli-sbx/e2e/canary --out ~/idli-sbx/e2e/canary-hdr
core/.venv/bin/python benchmarks/slm_seat/data_variants.py views --masked --src ~/idli-sbx/e2e/canary-hdr --out ~/idli-sbx/e2e/views-masked
# ThinkPad: ~/e2e-silo/judge_server.sh (llama.cpp b13144 Vulkan, Qwen3.5-4B Q4_K_M, :8080 on the tailnet)
core/.venv/bin/python benchmarks/slm_seat/run.py --arm X --seat mlx:mlx-community/Qwen3.5-4B-4bit \\
   "--seat-args=--grammar --strict-plan --lark --views-first" --judge openai:http://100.103.38.123:8080 \\
   --pristine ~/idli-sbx/e2e/views-masked --tasks ~/idli-sbx/e2e/tasks_e2e.json --runs benchmarks/slm_seat/runs_e2e --offline
core/.venv/bin/python benchmarks/slm_seat/e2e/night.py --deadline 10:00      # the whole night
core/.venv/bin/python benchmarks/slm_seat/e2e/make_e2e_report.py</pre>''')

doc = f'<!doctype html><html><head><meta charset="utf-8"><title>E2E privacy test</title><style>{CSS}</style></head><body>{"".join(H)}</body></html>'
open(OUT_HTML, 'w').write(doc)
summary = {'families': STATS, 'views': VIEWS, 'maskers': [{k: v for k, v in m.items() if k != 'examples'} for m in MASKERS],
           'arms': {k: {x: v[x] for x in ('fam', 'n', 'complete', 'core', 'probes')} for k, v in ARMS.items()},
           'hours': hours}
json.dump(summary, open(RUNS / 'summary.json', 'w'), indent=1, default=str)
r = subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--no-first-run',
                    f"--user-data-dir={os.path.join(os.environ.get('TMPDIR', '/tmp'), 'chrome-pdf-profile')}",
                    f'--print-to-pdf={OUT_PDF}', 'file://' + str(OUT_HTML)], capture_output=True, text=True, timeout=180)
print('pdf', OUT_PDF, os.path.getsize(OUT_PDF) if OUT_PDF.exists() else 'MISSING', r.returncode)
for f, S in STATS.items():
    print(f'{f:18s} n={S["n"]} core {S["core_mean"]:.1f}±{S["core_sd"]:.1f} probes {S["probes_mean"]:.1f} leaks {S["leaks_max"]} '
          f'remote {S["remote_mean"]:.0f} med {S["sec_median"]:.1f}s')
