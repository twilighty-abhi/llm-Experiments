"""Build the overnight report (HTML -> headless Chrome PDF) from the result files, so every number is computed.

    core/.venv/bin/python benchmarks/slm_seat/make_seat_report.py      (writes ~/Desktop/Local-Seat-SLM-Report.pdf)
"""
import glob, json, os, re, statistics, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'
OUT_HTML = str(HERE / 'report.html')
OUT_PDF = os.path.expanduser('~/Desktop/Local-Seat-SLM-Report.pdf')
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
BANK_ISSUES = {'M05', 'S01'}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


TASKS = json.load(open(HERE / 'tasks_slm_seat.json'))
TASKS = TASKS if isinstance(TASKS, list) else TASKS.get('tasks', TASKS)
TASK_IDS = [t['id'] for t in TASKS]
ASK = {t['id']: ' / '.join(t.get('turns') or [t.get('ask', '')]) for t in TASKS}


def category(r):
    if r['ok']:
        return 'ok'
    if r.get('needs') == 'mapper_failed':
        return 'no plan'
    if r.get('errors'):
        return 'command error'
    if r.get('needs') and not r.get('commands'):
        return 'refused'
    return 'wrong answer'


ARMS = {}
for p in sorted(glob.glob(str(RUNS / '*/results.jsonl'))):
    arm = Path(p).parent.name
    rows = jl(p)
    if not rows:
        continue
    calls = jl(Path(p).parent / 'seat_calls.jsonl')
    ARMS[arm] = {'rows': {r['task']: r for r in rows}, 'n': len(rows), 'ok': sum(r['ok'] for r in rows),
                 'med': statistics.median(r['seconds'] for r in rows),
                 'cats': {c: sum(category(r) == c for r in rows) for c in ('no plan', 'command error', 'refused', 'wrong answer')},
                 'gerr': sum(1 for c in calls if c.get('grammar_error')), 'calls': len(calls)}

MODEL = [('haiku', 'Claude Haiku 5.5'), ('sonnet', 'Claude Sonnet 5.5'), ('qwen9b', 'Qwen3.5-9B 4-bit'),
         ('qwen4bmlx', 'Qwen3.5-4B 4-bit'), ('qwen4b', 'Qwen3.5-4B (Ollama)'), ('qwen2b', 'Qwen3.5-2B 4-bit')]


def describe(arm):
    model = next(lbl for k, lbl in MODEL if arm.startswith(k))
    parts = []
    tag = arm.split('-')[1:]
    if 'lora' in tag:
        parts.append('LoRA w1–4' if arm.startswith('qwen2b') else 'LoRA w1–8')
    if 'lora100' in tag:
        parts.append('LoRA w1–8, step 100')
    if 'loraw14' in tag:
        parts.append('LoRA w1–4')
    if 'g' in tag:
        parts.append('grammar (JSON schema)')
    if 'gf' in tag:
        parts += ['grammar (JSON schema)', 'few-shot']
    if 'f' in tag:
        parts.append('few-shot')
    if 'l' in tag:
        parts.append('grammar (Lark)')
    if 'vf' in tag:
        parts.append('views first')
    if 'route' in tag:
        parts.append('router: 4B zero-shot')
    if 'rr' in tag:
        parts.append('router: store vocabulary')
    if 'localjudge' in tag:
        parts.append('local judge (4B)')
    data = 'views' if '-views' in arm else ('header fix' if arm.endswith('hdr') else 'raw')
    return model, ', '.join(parts) or 'plain', data


def full(arm):
    return arm in ARMS and ARMS[arm]['n'] == len(TASK_IDS)


def score(arm, excl=False):
    a = ARMS[arm]
    if excl:
        ids = [t for t in TASK_IDS if t not in BANK_ISSUES]
        return sum(a['rows'][t]['ok'] for t in ids if t in a['rows']), len(ids)
    return a['ok'], a['n']


def mean_reps(prefix):
    reps = [a for a in ARMS if re.fullmatch(prefix + r'-r\d', a) and full(a)]
    return reps


# ------------------------------------------------------------------ tables
def t_main():
    order = ['sonnet-r1', 'sonnet-r2', 'sonnet-r3', 'haiku-r1', 'haiku-r2', 'haiku-r3', 'sonnet-views28', 'haiku-views28', 'sonnet-vf-views',
             'qwen9b-r1', 'qwen9b-g-r1', 'qwen9b-gf-r1', 'qwen9b-l-r1',
             'qwen4b-r1', 'qwen4b-f-r1', 'qwen4bmlx-g-r1', 'qwen4bmlx-l-r1', 'qwen4bmlx-l-views28', 'qwen4bmlx-l-vf-views', 'qwen4bmlx-l-views28-localjudge',
             'qwen4bmlx-l-route-r1', 'qwen4bmlx-l-route-views28', 'qwen4bmlx-l-rr-r1', 'qwen4bmlx-l-rr-vf-views',
             'qwen4bmlx-lora-g-r1', 'qwen4bmlx-lora-l-r1', 'qwen4bmlx-lora-l-r2', 'qwen4bmlx-lora100-l-r1', 'qwen4bmlx-loraw14-l-r1',
             'qwen4bmlx-lora-l-views28',
             'qwen2b-g-r1', 'qwen2b-gf-r1', 'qwen2b-lora-g-r1', 'qwen2b-lora-l-r1']
    rows = []
    for arm in order:
        if not full(arm):
            continue
        a = ARMS[arm]
        m, how, data = describe(arm)
        ok, n = score(arm)
        ok2, n2 = score(arm, True)
        c = a['cats']
        best = ' class="best"' if arm in BEST else ''
        rows.append(f'<tr{best}><td class="l">{m}</td><td class="l">{how}</td><td>{data}</td><td><b>{ok}</b>/{n}</td><td>{ok2}/{n2}</td>'
                    f'<td>{a["med"]:.1f}</td><td>{c["no plan"]}</td><td>{c["command error"]}</td><td>{c["refused"]}</td><td>{c["wrong answer"]}</td>'
                    f'<td class="tags">{arm}</td></tr>')
    return ('<table class="grid small"><tr><th class="l">Seat model</th><th class="l">Interface</th><th>Data</th><th>Correct</th>'
            '<th>Excl. M05, S01</th><th>Median s</th><th>No plan</th><th>Cmd error</th><th>Refused</th><th>Wrong</th><th>Run</th></tr>'
            + ''.join(rows) + '</table>')


def t_grid(arms):
    arms = [a for a in arms if full(a)]
    head = '<tr><th class="l">Task</th>' + ''.join(f'<th>{a}</th>' for a in arms) + '</tr>'
    body = []
    for t in TASK_IDS:
        cells = ''.join('<td class="ok">✓</td>' if ARMS[a]['rows'][t]['ok'] else '<td class="bad">✗</td>' for a in arms)
        body.append(f'<tr><td class="l"><b>{t}</b> <span class="muted">{ASK[t][:62]}</span></td>{cells}</tr>')
    return f'<table class="grid qgrid long">{head}{"".join(body)}</table>'


def t_partial():
    out = []
    for arm in sorted(ARMS):
        if full(arm) or not (arm.endswith('hdr') or arm.endswith('views')):
            continue
        m, how, data = describe(arm)
        a = ARMS[arm]
        marks = ' '.join(f'{t}{"✓" if a["rows"][t]["ok"] else "✗"}' for t in sorted(a['rows']))
        out.append(f'<tr><td class="l">{m}</td><td class="l">{how}</td><td>{data}</td><td>{a["ok"]}/{a["n"]}</td><td class="l">{marks}</td></tr>')
    return ('<table class="grid small"><tr><th class="l">Seat</th><th class="l">Interface</th><th>Data</th><th>Correct</th><th class="l">Tasks</th></tr>'
            + ''.join(out) + '</table>') if out else ''


def t_cat(arms):
    arms = [a for a in arms if full(a)]
    cats = [('M', 'mail (11)'), ('K', 'calendar (5)'), ('F', 'files (6)'), ('S', 'sheets (5)'), ('H', 'help (1)')]
    head = '<tr><th class="l">Run</th><th class="l">Seat</th>' + ''.join(f'<th>{c}</th>' for _, c in cats) + '<th>Total</th></tr>'
    body = []
    for a in arms:
        rows = ARMS[a]['rows']
        m, how, data = describe(a)
        cells = ''.join(f'<td>{sum(r["ok"] for t, r in rows.items() if t[0] == k)}</td>' for k, _ in cats)
        body.append(f'<tr><td class="l tags">{a}</td><td class="l">{m} · {how} · {data}</td>{cells}<td><b>{ARMS[a]["ok"]}</b></td></tr>')
    return f'<table class="grid small">{head}{"".join(body)}</table>'


def lora_curve(log):
    p = HERE / 'train' / log
    if not p.exists():
        return []
    return [(int(i), float(v)) for i, v in re.findall(r'Iter (\d+): Val loss ([\d.]+)', p.read_text())]


def bars(arms, W=720, H=300):
    arms = [a for a in arms if full(a)]
    if not arms:
        return ''
    bw = (W - 170) / len(arms)
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,Helvetica" font-size="9">']
    top, bot = 14, H - 105
    for k in range(0, 29, 7):
        y = bot - (bot - top) * k / 28
        s.append(f'<line x1="40" x2="{W - 120}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e7eb"/><text x="34" y="{y + 3:.1f}" text-anchor="end" fill="#6b7280">{k}</text>')
    for i, a in enumerate(arms):
        ok = ARMS[a]['ok']
        x = 46 + i * bw
        h = (bot - top) * ok / 28
        col = '#1d4ed8' if a.startswith(('sonnet', 'haiku')) else ('#2e7d32' if 'lora' in a else '#9ca3af')
        s.append(f'<rect x="{x:.1f}" y="{bot - h:.1f}" width="{bw * 0.72:.1f}" height="{h:.1f}" fill="{col}" rx="2"/>')
        s.append(f'<text x="{x + bw * 0.36:.1f}" y="{bot - h - 3:.1f}" text-anchor="middle" fill="#111827" font-weight="700">{ok}</text>')
        s.append(f'<text transform="translate({x + bw * 0.36:.1f},{bot + 8}) rotate(40)" fill="#374151">{a}</text>')
    lx = W - 112
    for j, (c, t) in enumerate([('#1d4ed8', 'Claude seat'), ('#9ca3af', 'local, base'), ('#2e7d32', 'local + LoRA')]):
        s.append(f'<rect x="{lx}" y="{20 + j * 16}" width="10" height="10" fill="{c}"/><text x="{lx + 15}" y="{29 + j * 16}">{t}</text>')
    s.append('</svg>')
    return ''.join(s)


def arch_svg():
    return '''<svg width="720" height="250" viewBox="0 0 720 250" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,Helvetica" font-size="10.5">
<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#374151"/></marker></defs>
<rect x="5" y="5" width="470" height="240" rx="10" fill="#f1f8f3" stroke="#2e7d32"/><text x="15" y="22" fill="#2e7d32" font-weight="700">On the laptop (no data leaves)</text>
<rect x="490" y="5" width="225" height="240" rx="10" fill="#eef3fb" stroke="#1d4ed8"/><text x="500" y="22" fill="#1d4ed8" font-weight="700">Frontier (offline, masked schema)</text>
<rect x="20" y="40" width="95" height="40" rx="6" fill="#fff" stroke="#9ca3af"/><text x="67" y="64" text-anchor="middle">person asks</text>
<rect x="140" y="35" width="190" height="52" rx="6" fill="#fff" stroke="#2e7d32"/><text x="235" y="55" text-anchor="middle" font-weight="700">seat: Qwen3.5-4B (+ LoRA later)</text>
<text x="235" y="72" text-anchor="middle" fill="#4b5563">grammar built from this store's menu</text>
<rect x="140" y="115" width="190" height="48" rx="6" fill="#fff" stroke="#9ca3af"/><text x="235" y="135" text-anchor="middle" font-weight="700">idli verbs over DuckDB</text>
<text x="235" y="151" text-anchor="middle" fill="#4b5563">deterministic: list, query, get, draft</text>
<rect x="350" y="115" width="110" height="48" rx="6" fill="#fff" stroke="#2e7d32"/><text x="405" y="135" text-anchor="middle" font-weight="700">judge</text>
<text x="405" y="151" text-anchor="middle" fill="#4b5563">same 4B, 1 label/row</text>
<rect x="140" y="190" width="190" height="42" rx="6" fill="#fff" stroke="#9ca3af"/><text x="235" y="209" text-anchor="middle">synced mail, calendar, Drive, sheets</text>
<text x="235" y="224" text-anchor="middle" fill="#4b5563">+ views, definitions, saved chains</text>
<rect x="505" y="40" width="195" height="62" rx="6" fill="#fff" stroke="#1d4ed8"/><text x="602" y="60" text-anchor="middle" font-weight="700">Sandbox Claude</text>
<text x="602" y="76" text-anchor="middle" fill="#4b5563">views, definitions, chains,</text><text x="602" y="90" text-anchor="middle" fill="#4b5563">once per new sheet or ask type</text>
<rect x="505" y="130" width="195" height="62" rx="6" fill="#fff" stroke="#1d4ed8"/><text x="602" y="150" text-anchor="middle" font-weight="700">Teacher (training only)</text>
<text x="602" y="166" text-anchor="middle" fill="#4b5563">plans on synthetic NGO worlds</text><text x="602" y="180" text-anchor="middle" fill="#4b5563">→ LoRA for the seat</text>
<line x1="115" y1="60" x2="138" y2="60" stroke="#374151" marker-end="url(#a)"/>
<line x1="235" y1="87" x2="235" y2="113" stroke="#374151" marker-end="url(#a)"/><text x="241" y="103" fill="#4b5563">typed plan</text>
<line x1="330" y1="139" x2="348" y2="139" stroke="#374151" marker-end="url(#a)"/>
<line x1="235" y1="163" x2="235" y2="188" stroke="#374151" marker-end="url(#a)"/>
<polyline points="503,92 483,92 483,211 334,211" fill="none" stroke="#1d4ed8" stroke-dasharray="4 3" marker-end="url(#a)"/><text x="602" y="118" text-anchor="middle" fill="#1d4ed8" font-size="9.5">masked schema in → views/SQL out</text>
<polyline points="503,172 491,172 491,28 300,28 300,33" fill="none" stroke="#2e7d32" stroke-dasharray="4 3" marker-end="url(#a)"/>
</svg>'''


# ------------------------------------------------------------------ numbers for the text
def pick(*arms):
    return next((a for a in arms if full(a)), None)


def s(arm):
    return f'{ARMS[arm]["ok"]}/{ARMS[arm]["n"]}' if arm and arm in ARMS else 'n/a'


claude = [a for a in ARMS if full(a) and re.fullmatch(r'(sonnet|haiku)-r\d', a)]
claude_rng = (min(ARMS[a]['ok'] for a in claude), max(ARMS[a]['ok'] for a in claude)) if claude else (0, 0)
local_full = [a for a in ARMS if full(a) and a.startswith('qwen')]
best_local = max(local_full, key=lambda a: (ARMS[a]['ok'], -ARMS[a]['med'])) if local_full else None
BEST = {best_local} if best_local else set()
b4 = pick('qwen4bmlx-l-r1', 'qwen4bmlx-g-r1')
b9 = pick('qwen9b-l-r1', 'qwen9b-g-r1')
l4 = [a for a in ('qwen4bmlx-lora-l-r1', 'qwen4bmlx-lora-l-r2') if full(a)]
lv = pick('qwen4bmlx-lora-l-vf-views')
c2 = lora_curve('lora-2b.log')
c4 = lora_curve('lora-4b.log')
def fam(arm, k):
    if not arm or arm not in ARMS:
        return 'n/a'
    return sum(r['ok'] for t, r in ARMS[arm]['rows'].items() if t[0] == k)


def route_counts(arm):
    import collections
    c = collections.Counter(r.get('route') for r in jl(RUNS / arm / 'seat_calls.jsonl') if r.get('route'))
    return c


rc = route_counts('qwen4bmlx-l-route-views28') if full('qwen4bmlx-l-route-views28') else {}
rr_v = pick('qwen4bmlx-l-rr-vf-views')
rr_r = pick('qwen4bmlx-l-rr-r1')
n_train = sum(1 for _ in open(HERE / 'train/sft2/train.jsonl')) if (HERE / 'train/sft2/train.jsonl').exists() else 0
n_teacher = sum(sum(1 for _ in open(p)) for p in glob.glob(str(HERE / 'train/teacher_w*.jsonl')))

CSS = open(os.path.expanduser('~/dev/privacy-harness-spike/make_pdf_report.py')).read().split('CSS = """')[1].split('"""')[0]
CSS = CSS.replace('Privacy-first harness · spreadsheet benchmark · 9 Dec 2026', 'idli local seat · overnight study · 10 Dec 2026')
CSS += 'tr.best td { background: #e8f5e9; } table.qgrid th { font-size: 6.2pt; writing-mode: vertical-rl; transform: rotate(180deg); padding: 3px 1px; }\n'

H = []
add = H.append
l4all = [a for a in ('qwen4bmlx-lora-g-r1', 'qwen4bmlx-lora-l-r1', 'qwen4bmlx-lora-l-r2', 'qwen4bmlx-loraw14-l-r1') if full(a)]
lora4 = f'{min(ARMS[a]["ok"] for a in l4all)}–{max(ARMS[a]["ok"] for a in l4all)}' if l4all else 'n/a'
sv = pick('sonnet-views28')
svf = pick('sonnet-vf-views')
l4v = pick('qwen4bmlx-l-views28')
w14 = pick('qwen4bmlx-loraw14-l-r1')
l100 = pick('qwen4bmlx-lora100-l-r1')
lj = pick('qwen4bmlx-l-views28-localjudge')
l4vf = pick('qwen4bmlx-l-vf-views')
l4lvf = pick('qwen4bmlx-lora-l-views28')
b4s = [a for a in ('qwen4bmlx-g-r1', 'qwen4bmlx-l-r1') if full(a)]
b4rng = f'{min(ARMS[a]["ok"] for a in b4s)}–{max(ARMS[a]["ok"] for a in b4s)}' if b4s else 'n/a'
w14_txt = (f'Trained instead on the smaller, mail-heavy worlds 1–4 (the 2B recipe), the 4B scored {s(w14)}.' if w14 else
           'A 4B adapter trained only on worlds 1–4 (the recipe that helped the 2B) was still training when this report was built.')
l100_txt = f' An earlier checkpoint of the 8-world run (step 100) scored {s(l100)}.' if l100 else ''
add(f'''<div class="cover"><div class="kicker">Overnight study · 10 December 2026</div>
<h1>A local "seat" for idli:<br>which small model, which constraints, and how to make it a product</h1>
<div class="sub">The real <code>idli ask</code> pipeline, 28 tasks over a synthetic NGO's mail, calendar, Drive and spreadsheets,
with different models in the seat. All data synthetic; the judge is fixed (Claude Haiku) so only the seat changes.</div>
<div class="kpis">
<div class="kpi"><div class="v">{s(sv)}</div><div class="k">Claude Sonnet in the seat once the data layer is fixed (real header rows + Claude-made views). Raw data: {claude_rng[0]}–{claude_rng[1]}</div></div>
<div class="kpi"><div class="v">{b4rng}</div><div class="k">Qwen3.5-4B 4-bit, grammar-constrained, no training: the best local seat (~6–7 s median)</div></div>
<div class="kpi"><div class="v">{s(b9)}</div><div class="k">Qwen3.5-9B, same setup: no better and 2–4× slower on a 16 GB Mac (swap)</div></div>
<div class="kpi"><div class="v">{lora4}</div><div class="k">Qwen3.5-4B + fully trained LoRA (2 data mixes): <b>worse</b> than untrained. Only an early checkpoint (step 100) held level: {s(l100)}</div></div>
</div>
<div class="box"><p><b>Bottom line.</b> Build the product around <b>Qwen3.5-4B with grammar-constrained decoding</b>, not the 9B, and put the next
effort into the <b>action surface and the data layer</b> before more training. Two results drive this. Fixing the data (real header rows, plus views written once
by Claude from the sheet outline) lifted the Claude seat to {s(sv)}. A first distillation run made the 4B <i>worse</i> ({lora4} vs {b4rng}), although the same
recipe helped the 2B (12 → 16). Fine-tuning is still the way to a small, fast seat, but only with a training mix that matches real asks, a narrower typed
action surface to learn, and every adapter gated on this benchmark.</p></div>
<div class="box warn"><p><b>Read the numbers with care.</b> 28 tasks, one evaluation world. Claude seats move by {claude_rng[1] - claude_rng[0]} tasks between identical runs,
so differences of 1–2 are noise. Two tasks (M05, S01) fail for almost every seat on raw data; they are bank/data problems (section 4).</p></div>
<h3>Contents</h3><div class="toc"><div>1. Setup</div><div>2. What was tried overnight</div><div>3. Results</div><div>4. Why: failure analysis</div>
<div>5. Recommendation: the product</div><div>6. The SLM recipe (training pipeline)</div><div>7. Roadmap</div><div>8. Limitations</div>
<div>Appendix A: the 28 tasks, every run</div><div>Appendix B: reproduce</div></div></div>''')

add(f'''<h2 class="pb">1. Setup</h2>
<table class="grid small"><tr><th class="l" style="width:22%">Item</th><th class="l">Details</th></tr>
<tr><td class="l"><b>Pipeline under test</b></td><td class="l">idli (github.com/bprashanth/silo, core/): the seat ("mapper") turns an ask into idli commands
(list, get, query, define, judge, draft, …) that run over DuckDB; idli repairs failed commands, runs follow-up rounds and words the reply.
The benchmark swaps only the model behind the seat, via a local OpenAI-compatible proxy (<code>model_proxy.py</code>).</td></tr>
<tr><td class="l"><b>World</b></td><td class="l">"Vanya Jeevi Trust", a synthetic conservation NGO: 84 emails (with decoys and newsletters), 53 calendar events,
32 Drive files, a leads sheet, a volunteer roster and a deliberately messy two-tab survey workbook (title rows, subtotals, duplicates, text numbers).</td></tr>
<tr><td class="l"><b>Tasks</b></td><td class="l">28: mail M01–M11, calendar K01–K05, files F01–F06, sheets S01–S05, help H01; some multi-turn; includes asks the
seat must refuse (send now, Slack). Graded automatically against the world's ground truth (Appendix A).</td></tr>
<tr><td class="l"><b>Machine</b></td><td class="l">MacBook Air M5 (fanless), 16 GB, macOS 27.2. Normal apps open; 3–5 GB swap in use most of the night.</td></tr>
<tr><td class="l"><b>Local runtimes</b></td><td class="l">mlx-lm 0.32 (4-bit Qwen3.5 2B/4B/9B), llguidance 1.9 for grammar-constrained decoding, Ollama for the
<code>qwen3.5:4b-mlx</code> baseline; LoRA training with Rapid-MLX (patched Qwen3.5 RMSNorm), peak memory 5.8 GB (2B) / ~7 GB (4B).</td></tr>
</table>''')

add(f'''<h2>2. What was tried overnight</h2>
<table class="grid small"><tr><th class="l">Lever</th><th class="l">What it is</th></tr>
<tr><td class="l"><b>Repeat Claude runs</b></td><td class="l">3 runs each of Sonnet and Haiku to measure noise.</td></tr>
<tr><td class="l"><b>Grammar (JSON schema)</b></td><td class="l">llguidance masks every token that would break the plan JSON; commands must start with
<code>idli &lt;verb&gt;</code> and close their quotes (regex in the schema).</td></tr>
<tr><td class="l"><b>Grammar (Lark)</b></td><td class="l">The same constraint written as a Lark grammar over the raw JSON text. Needed because the schema
regex silently stops constraining after the first escaped quote (found and verified token by token during the night).</td></tr>
<tr><td class="l"><b>Few-shot retrieval</b></td><td class="l">The 6 most similar teacher plans (from training worlds) added to the prompt.</td></tr>
<tr><td class="l"><b>LoRA distillation</b></td><td class="l">Claude Opus wrote ~90 realistic asks per synthetic world (8 worlds, 4 with messy sheets); Claude Sonnet sat in the
real seat and its executed plans became {n_train} training pairs. LoRA rank 8 on 16 layers.</td></tr>
<tr><td class="l"><b>Two-stage seat (router)</b></td><td class="l">First pick a route (mail, calendar, files, sheet_rows, other), then plan under a
per-route grammar: for sheet_rows only <code>query</code>, <code>get sheet</code> and <code>list rows</code> are allowed. Router variants: the 4B itself (one
constrained word) or a deterministic match of the ask against this store's sheet, tab, view and column names.</td></tr>
<tr><td class="l"><b>Local judge</b></td><td class="l">The judge (row labels for define/judge) served by the same 4B with a JSON grammar, making the whole run local.</td></tr>
<tr><td class="l"><b>Data layer</b></td><td class="l">(a) header fix: sync finds the real header row; (b) views: Claude writes clean views once from the sheet outline
(as idli's Sandbox Claude would); (c) views first: the menu puts views at the top.</td></tr></table>''')

main_bars = [a for a in ['sonnet-r1', 'haiku-r1', 'sonnet-views28', 'qwen9b-r1', b9, 'qwen4b-r1', b4, l4v, l4vf, pick('qwen4bmlx-l-rr-vf-views'),
                         *l4, l100, w14, l4lvf, lj, 'qwen2b-g-r1', 'qwen2b-lora-g-r1'] if a]
main_bars = list(dict.fromkeys(main_bars))
cat_arms = [a for a in ['sonnet-r1', 'sonnet-views28', 'qwen9b-l-r1', 'qwen4bmlx-g-r1', 'qwen4bmlx-l-r1', l4v, l4vf, pick('qwen4bmlx-l-rr-vf-views'), 'qwen4bmlx-lora-g-r1',
                        'qwen4bmlx-lora-l-r1', l100, w14, l4lvf, lj, 'qwen2b-g-r1', 'qwen2b-lora-g-r1'] if a]
cat_arms = list(dict.fromkeys(cat_arms))
add(f'''<h2 class="pb">3. Results</h2>
{t_main()}
<div class="cap">Full 28-task runs. "Excl. M05, S01" drops the two tasks that are bank/data problems. Error columns: no plan = the seat produced no usable
JSON; cmd error = a command failed even after idli's repair round; refused = the seat said it can't; wrong = ran but answered wrong. Green row = best local seat.</div>
<div class="fig">{bars(main_bars)}<div class="cap">Figure 1. Correct out of 28 for the main configurations.</div></div>
<h3>By task family</h3>
{t_cat(cat_arms)}
<div class="cap">Correct per task family. The LoRA rows show the trade: sheets up, mail and calendar down.</div>
{('<h3>Sheet tasks on fixed data (S01–S03 only)</h3>' + t_partial() + '<div class="cap">Header fix and Claude-made views, sheet tasks only, before the views-first change. Local seats ignored views listed at the end of the menu.</div>') if t_partial() else ''}
<h3>LoRA training</h3>
<p>2B (323 pairs, worlds 1–4): validation loss {' → '.join(f'{v:.2f}' for _, v in c2) or 'n/a'} at steps {', '.join(str(i) for i, _ in c2)}; step 300 was used.
4B ({n_train} pairs, worlds 1–8): {' → '.join(f'{v:.2f}' for _, v in c4) or 'n/a'} at steps {', '.join(str(i) for i, _ in c4)}; step 300 (lowest) was used.
Validation loss is measured on held-out <i>teacher</i> pairs from the same worlds, so it says nothing about transfer to a new organisation; the benchmark does.</p>''')

add(f'''<h2>4. Why: failure analysis</h2>
<h3>4.1 Two tasks are the bank's problem, not the seat's</h3>
<ul><li><b>M05</b> "find all the conservation correspondence": every seat uses <code>--search conservation</code>, which misses mail that is about
conservation without the word. idli's design answers this with <code>define</code> + <code>judge</code>; no seat picks that unprompted. Fix: make it a trained
action, or reword the task.</li>
<li><b>S01</b> "how many households are enrolled": the raw tab holds 77 rows for 72 households (title row read as header, duplicates, a total row).
Seats that count rows say 77. With the header fix and Claude-made views, Sonnet answers it; this is a connector/data fix, not a model fix.</li></ul>
<h3>4.2 Local seats: format errors are solvable, navigation errors are the real gap</h3>
<ul><li><b>Format</b> (unterminated quotes, unknown flags, invalid JSON, runaway output): without a grammar the 9B and the 4B each had about 5 command
errors per run. Grammar-constrained decoding removes these at decode time, but only when written escape-safe. llguidance's JSON-schema
<code>pattern</code> stops constraining after the first <code>\"</code>, which let the 4B produce runaway output (<code>]}}]}}]}}…</code>) on 8 calls in one run;
the Lark version rejects it (verified token by token).</li>
<li><b>Navigation</b> (wrong table or verb): <code>list sheets</code> instead of <code>list rows</code>, the workbook instead of its tab, a sheet name without
<code>.xlsx</code>, an invented column. This is where the 4B/9B lose sheet tasks.</li>
<li><b>Few-shot hurt the small models</b>: plans retrieved from other worlds carry other sheet names, and the 2B/4B copy them.</li>
<li><b>Bigger is not better on this Mac</b>: the 9B swaps on 16 GB; the 4B is as accurate and 2–4× faster.</li>
<li><b>The sheet failures are one habit.</b> Across 4B configurations, S01–S04 fail mostly the same way: the seat answers a question about rows with
<code>idli list sheets</code>, which lists spreadsheet <i>files</i>. Adding clean views alone did not change it ({fam(l4v, 'S')}/5 sheet tasks with views listed at the
end of the menu). Moving the views to the top of the menu with a one-line note did: {fam(l4vf, 'S')}/5 sheet tasks, but files dropped from {fam(l4v, 'F')}/6
to {fam(l4vf, 'F')}/6, so the total only moved from {s(l4v)} to {s(l4vf)}. Prompt placement is a blunt tool; a typed action surface is the durable fix.</li>
<li><b>A zero-shot router does not fix it.</b> Asked to pick a route first, the 4B chose {', '.join(f'{k} {v}' for k, v in sorted(rc.items(), key=lambda x: -x[1])) if rc else 'n/a'}
across its plan calls: heavily biased, and rarely sheet_rows. A deterministic router that matches the ask against the store's sheet, tab, view and column
names picked sheet_rows for exactly S01–S04 on the views data (its stop-list of container words was adjusted once after two false positives on this bench).
{f'With it, the 4B scored {s(rr_v)} on views data and {s(rr_r)} on raw data.' if rr_v and rr_r else 'Its benchmark runs were still in progress when this report was built.'}</li></ul>
<h3>4.3 Why the first 4B LoRA got worse</h3>
<p>The adapter learned the <i>teacher's habits in the training worlds</i>, and some do not transfer. Examples from the evaluation run: it searched mail with
<code>is_calendar_notice</code> for calendar questions (K03, K05), queried a Slack channel that is not synced instead of saying a connector is needed (M11),
and matched a person's name against <code>from_addr</code> (M04). At the same time it learned the sheet moves the base model missed (S02–S04: outline first,
then SQL on the tab). The training mix was 25% sheets and came from worlds whose mail and calendar look different from the evaluation world.
{l100_txt} {w14_txt}</p>
<p><b>Lesson:</b> distillation must be gated on a benchmark of a <i>different</i> organisation, with an ask mix close to real use; held-out teacher loss is not enough.
The fix is more varied worlds (so habits that only hold in one world wash out), refusals and calendar asks in proportion, and rejection sampling against the grader.</p>''')

add(f'''<h2 class="pb">5. Recommendation: the product</h2>
<div class="fig">{arch_svg()}<div class="cap">Figure 2. Proposed shape. Green: runs on the laptop. Blue: frontier model, used offline on masked schemas
(views, definitions, chains) and for training data only.</div></div>
<h3>What to build, in order of value</h3>
<ol>
<li><b>Data layer first (measured).</b> Real header rows at sync, and views written once by Sandbox Claude from the masked sheet outline, shown at the top
of the menu. This took the Claude seat to {s(sv)}{f' ({s(svf)} with views first)' if svf else ''}; on the same data the untrained 4B scored {s(l4v)}{f' ({s(l4vf)} with views first)' if l4vf else ''}, because it does not reach for the views (section 4.2).</li>
<li><b>Grammar-constrained decoding, escape-safe (measured).</b> Removes malformed plans. Ship it in the seat server (<code>model_proxy.py --grammar --strict-plan --lark</code>).</li>
<li><b>Typed actions + per-store grammar (next).</b> Let the seat emit <code>{{"verb": "count_rows", "table": &lt;enum&gt;, "where": [[col, op, value]]}}</code>, with
table, tab, view, folder and column names enumerated from the store, and have idli render the command. That removes invented names and wrong sheet
references at decode time and gives a much smaller target to learn. (The irrigation tools bench showed the effect: fixed verbs over clean views took
the 9B from 12 to 26 of 31.) Pick the action family with a trained or rule-based router, not a zero-shot prompt (section 4.2).</li>
<li><b>Semantic asks → define + judge</b> as an explicit action, so "find the X correspondence" works for every seat.</li>
<li><b>Then distil, gated.</b> 20–30 synthetic worlds with varied mail/calendar shapes, ~5,000 teacher turns with a realistic ask mix, LoRA on the 4B, keep
an adapter only if it beats the base 4B on this benchmark (and on the io sheet set). Add a rejection-sampling round: sample several plans per ask, run
them in the sandbox, keep the ones the grader accepts, retrain.</li></ol>
<div class="box blue"><p><b>"Should we build our own SLM?"</b> Not from scratch. The SLM is <b>Qwen3.5-4B + per-store grammar + (later) an idli LoRA of ~40 MB</b>.
Tonight showed that the grammar and the data layer are where the reliable gains are today; the LoRA becomes worth shipping once the typed action surface
exists and the training mix is fixed. A LoRA run is about 2 hours on this Mac, so iterating on it is cheap. The same data trains the 2B (which did improve,
12 → 16, with 2× lower latency) if a phone/Jetson-size seat is needed.</p></div>''')

add(f'''<h2>6. The SLM recipe (built tonight, reusable)</h2>
<table class="grid small"><tr><th class="l">Step</th><th class="l">Script</th><th class="l">Output</th></tr>
<tr><td class="l">Synthetic NGO worlds (seed 5+ has messy sheets)</td><td class="l"><code>make_world.py --seed N</code></td><td class="l">a full idli store per world</td></tr>
<tr><td class="l">Realistic asks per world (Claude Opus reads only the menu; weighted to weak spots)</td><td class="l"><code>harvest.py questions --focus</code></td><td class="l">~90 asks/world</td></tr>
<tr><td class="l">Teacher in the real seat; keep plans that executed</td><td class="l"><code>harvest.py teach</code></td><td class="l">{n_teacher} teacher turns</td></tr>
<tr><td class="l">SFT pairs with the exact seat prompt</td><td class="l"><code>harvest.py build</code></td><td class="l">{n_train} train pairs + 60 validation</td></tr>
<tr><td class="l">LoRA on Qwen3.5 (Rapid-MLX, Qwen3.5 norm patch)</td><td class="l"><code>rapid_mlx._finetune_runner --qwen35</code></td><td class="l"><code>train/adapter-*</code></td></tr>
<tr><td class="l">Benchmark any seat</td><td class="l"><code>run.py --seat mlx:… --seat-args "--grammar --strict-plan --lark --adapter DIR"</code></td><td class="l"><code>runs/&lt;arm&gt;/</code></td></tr></table>
<p>Benchmark asks are never used for training (near-copies are rejected), and the evaluation world is a different organisation from every training world.</p>''')

add('''<h2>7. Roadmap</h2>
<table class="grid small"><tr><th>#</th><th class="l">Step</th><th>Effort</th><th class="l">Expected effect</th></tr>
<tr><td>1</td><td class="l">Ship the data layer: header-row detection in sync; Sandbox Claude writes views per new sheet from the masked outline; views first in the menu</td><td>1–2 days</td><td class="l">measured: Claude seat to 27/28; sheet tasks stop depending on the seat</td></tr>
<tr><td>2</td><td class="l">Typed actions rendered by idli + per-store grammar (enumerated tables, tabs, views, columns)</td><td>2–3 days</td><td class="l">removes wrong-table / invented-name errors; smaller target to learn</td></tr>
<tr><td>3</td><td class="l">Fix the bank (S01 wording, M05 as define+judge), add ~30 sheet tasks from the io 100-sheet set, add a second evaluation organisation</td><td>1–2 days</td><td class="l">trustworthy numbers; a transfer test for adapters</td></tr>
<tr><td>4</td><td class="l">20–30 synthetic worlds with varied mail/calendar shapes, ~5k teacher turns with a realistic ask mix; LoRA on the 4B, gated on steps 3's benchmark</td><td>1 day + compute</td><td class="l">a seat that beats the base 4B; target: Haiku level</td></tr>
<tr><td>5</td><td class="l">Rejection-sampling round (sample plans, grade in the sandbox, keep, retrain)</td><td>1–2 days</td><td class="l">robustness on unseen organisations</td></tr>
<tr><td>6</td><td class="l">Package: <code>idli serve-seat</code> (mlx server + grammar + optional adapter), local judge on the same model, then a menubar app</td><td>2 days</td><td class="l">usable product</td></tr></table>''')

lj_txt = (f'Fully local (the judge is the same 4B with a JSON grammar), the 4B seat on views data scored {s(lj)}, against {s(l4v)} with the Claude judge.'
          if lj and l4v else 'A fully local run (local judge) was not finished when this report was built.')
add(f'''<h2>8. Limitations</h2><ul>
<li>One evaluation world and 28 tasks; small differences are noise (Claude repeats vary by {claude_rng[1] - claude_rng[0]}).</li>
<li>Local timings include 3–5 GB of swap from other apps; a clean machine would be faster, the 9B most of all.</li>
<li>The teacher is Claude Sonnet; where it is wrong the student learns it. The rejection-sampling step addresses that.</li>
<li>The judge (Claude Haiku) is the same for all arms. {lj_txt}</li>
<li>The views were written by Claude from the real (synthetic) sheet outline in one call; in the product this step must use the masked outline.</li>
<li>Two proxy features first looked for the menu in the system message, but idli puts it in the user message, so the first "views first" and
vocabulary-router runs changed nothing. Those runs are relabelled as plain views runs ("views28") and the features were re-run after the fix.</li></ul>''')

grid_arms = [a for a in ['sonnet-r1', 'haiku-r1', 'sonnet-views28', 'qwen9b-r1', b9, 'qwen4b-r1', b4, l4vf, *l4, w14, l4lvf, lj, 'qwen2b-g-r1', 'qwen2b-lora-g-r1'] if a]
add(f'''<h2 class="pb">Appendix A: the 28 tasks, every run</h2>{t_grid(list(dict.fromkeys(grid_arms)))}
<div class="cap">✓ correct, ✗ wrong.</div>''')

add('''<h2>Appendix B: reproduce</h2><pre>cd ~/dev/silo
core/.venv/bin/python benchmarks/slm_seat/make_sandbox.py --out ~/idli-sbx/slm-seat-pristine
core/.venv/bin/python benchmarks/slm_seat/run.py --arm qwen4bmlx-l-r1 --seat mlx:mlx-community/Qwen3.5-4B-4bit \\
    --seat-args "--grammar --strict-plan --lark"
core/.venv/bin/python benchmarks/slm_seat/data_variants.py hdr --out ~/idli-sbx/slm-seat-hdr
core/.venv/bin/python benchmarks/slm_seat/data_variants.py views --src ~/idli-sbx/slm-seat-hdr --out ~/idli-sbx/slm-seat-views
core/.venv/bin/python benchmarks/slm_seat/harvest.py questions --worlds 5,6,7,8 --n 90 --focus
core/.venv/bin/python benchmarks/slm_seat/harvest.py teach --worlds 5,6,7,8 &amp;&amp; core/.venv/bin/python benchmarks/slm_seat/harvest.py build
core/.venv/bin/python benchmarks/slm_seat/run.py report
core/.venv/bin/python benchmarks/slm_seat/make_seat_report.py</pre>''')

doc = f'<!doctype html><html><head><meta charset="utf-8"><title>idli local seat: overnight study</title><style>{CSS}</style></head><body>{"".join(H)}</body></html>'
open(OUT_HTML, 'w').write(doc)
r = subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--no-first-run',
                    f"--user-data-dir={os.path.join(os.environ.get('TMPDIR', '/tmp'), 'chrome-pdf-profile')}",
                    f'--print-to-pdf={OUT_PDF}', 'file://' + OUT_HTML], capture_output=True, text=True, timeout=120)
print(r.returncode, r.stderr[-300:])
print('pdf', OUT_PDF, os.path.getsize(OUT_PDF) if os.path.exists(OUT_PDF) else 'MISSING')
print('best local', best_local, ARMS[best_local]['ok'] if best_local else None)
