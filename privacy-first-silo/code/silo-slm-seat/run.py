"""Run the slm_seat bank through the real `idli ask`, with any model in the 9B's seat, and grade it automatically.

The seat (mapper + reply wording) is served by model_proxy.py on :8291; the judge (labels for define/judge steps) is
served on :8292 and is the same for every arm, so arms differ only in who maps the question to idli commands.

    core/.venv/bin/python benchmarks/slm_seat/run.py --arm qwen9b --seat mlx:mlx-community/Qwen3.5-9B-4bit
    core/.venv/bin/python benchmarks/slm_seat/run.py --arm sonnet --seat anthropic:claude-sonnet-5-5
    core/.venv/bin/python benchmarks/slm_seat/run.py report
"""
import argparse, json, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ROOT / 'core'
ME = 'asha@vanyajeevi.org'
PRISTINE = Path(os.path.expanduser('~/idli-sbx/slm-seat-pristine'))
RUNS = HERE / 'runs'
MLX_PY = os.path.expanduser('~/dev/privacy-harness-spike/.venv/bin/python')  # has mlx-lm


def numbers(text):
    body = re.sub(r'(?m)^\s*\d+\.\s', '', text)  # list numbering is not an answer
    return {n.replace(',', '') for n in re.findall(r'(?<![\w.:-])\d[\d,]*(?![\w.:-]|\.\d)', body)}


def grade(check, rec):
    """Graded on what the person is shown: the final rows idli displays (and words), not every intermediate step."""
    shown, words = rec.get('display') or rec.get('shown') or '', rec.get('words') or ''
    text = (shown + '\n' + words).lower()
    cmds = ' ; '.join(rec.get('commands') or [])
    why = []
    if 'any' in check:
        oks = [grade(c, rec)[0] for c in check['any']]
        return any(oks), ([] if any(oks) else ['none of the accepted outcomes'])
    if 'count' in check:
        got = numbers(shown) | numbers(words)
        if not any(str(n) in got for n in check['count']):
            why.append(f'count: wanted one of {check["count"]}')
    for group in check.get('includes', []):
        if not any(str(alt).lower() in text for alt in group):
            why.append(f'missing {group[0]!r}')
    for bad in check.get('excludes', []):
        if bad.lower() in shown.lower():
            why.append(f'should not list {bad!r}')
    if 'needs' in check and rec.get('needs') not in check['needs']:
        why.append(f'needs={rec.get("needs")!r}, wanted {check["needs"]}')
    if 'command' in check and not re.search(check['command'], cmds):
        why.append(f'no command matching {check["command"]}')
    return not why, why


TOK = re.compile(r'[a-z0-9]+')
STOPW = {'the', 'a', 'an', 'of', 'to', 'in', 'on', 'for', 'me', 'my', 'i', 'is', 'are', 'what', 'which', 'do', 'did', 'and',
         'or', 'from', 'with', 'all', 'any', 'show', 'about', 'how', 'many', 'much', 'have', 'has', 'that', 'this', 'it', 'be'}


def _toks(s):
    return {w for w in TOK.findall(s.lower()) if w not in STOPW}


def install_fewshot(idlicli, path, k):
    """Retrieved worked examples: for each request, the k most similar solved requests from OTHER worlds (verified
    teacher plans) are appended to the mapper's instructions. Same prompt for every arm that uses it."""
    lib = [json.loads(l) for l in open(path)]
    cur = {}
    _map, _grammar = idlicli.map_question, idlicli.grammar

    def pick(q):
        qt = _toks(q)
        scored = sorted(lib, key=lambda e: -len(qt & _toks(e['q'])) / (len(qt | _toks(e['q'])) or 1))
        out, seen = [], set()
        for e in scored:
            sig = ' '.join(c.split(' --')[0] for c in e['plan'].get('commands', [])) or e['plan'].get('needs', '')
            if sig in seen and len(out) >= k // 2:
                continue
            seen.add(sig)
            out.append(e)
            if len(out) == k:
                break
        return out

    def grammar():
        ex = pick(cur.get('q', ''))
        if not ex:
            return _grammar()
        return _grammar() + '\nWorked examples from other people\'s data (copy the patterns, never their names or values):\n' + \
            '\n'.join(f'  "{e["q"]}" -> {json.dumps(e["plan"], ensure_ascii=False)}' for e in ex) + '\n'

    def map_question(con, question, history, *args, **kw):
        cur['q'] = question
        return _map(con, question, history, *args, **kw)
    idlicli.grammar, idlicli.map_question = grammar, map_question


def wait_ready(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'proxy on {port} exited')
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f'proxy on {port} not ready')


def start_proxy(port, backend, log, extra=()):
    py = MLX_PY if backend.startswith('mlx:') else sys.executable
    p = subprocess.Popen([py, str(HERE / 'model_proxy.py'), '--port', str(port), '--backend', backend, '--log', str(log),
                          *extra], stdout=subprocess.DEVNULL, stderr=open(str(log) + '.err', 'a'),
                         env={**os.environ, 'E2E_PROC': f'proxy{port}'})
    wait_ready(port, p)
    return p


def run(a):
    out_dir = RUNS / a.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    sbx = out_dir / 'sandbox'
    if sbx.exists():
        shutil.rmtree(sbx)
    shutil.copytree(a.pristine, sbx)  # every arm starts from the same store: no definitions, labels or views
    for f in ('seat_calls.jsonl', 'judge_calls.jsonl', 'results.jsonl', 'egress.jsonl'):
        (out_dir / f).unlink(missing_ok=True)
    # egress tap (e2e privacy test): every HTTP call from idli and from both proxies is logged before it is sent
    os.environ.update(E2E_EGRESS_LOG=str(out_dir / 'egress.jsonl'), E2E_ARM=a.arm, E2E_PROC='idli',
                      E2E_OFFLINE='1' if a.offline else '0')
    sys.path.insert(0, str(HERE))
    import egress
    egress.install()
    json.dump({'arm': a.arm, 'seat': a.seat, 'seat_args': a.seat_args, 'judge': a.judge, 'judge_args': a.judge_args,
               'pristine': a.pristine, 'offline': a.offline, 'started': time.strftime('%Y-%m-%d %H:%M:%S')},
              open(out_dir / 'arm.json', 'w'), indent=1)
    procs = [start_proxy(8291, a.seat, out_dir / 'seat_calls.jsonl', a.seat_args.split()),
             start_proxy(8292, a.judge, out_dir / 'judge_calls.jsonl', a.judge_args.split())]
    try:
        os.environ.update(IDLI_SANDBOX=str(sbx), IDLI_GOOGLE_ACCOUNT=ME, IDLI_9B_BF16_URL='http://127.0.0.1:8292',
                          IDLI_HOME=str(out_dir / 'no-home'))
        os.environ.pop('IDLI_9B_URL', None)
        sys.path.insert(0, str(CORE))
        os.chdir(CORE)
        from lib import recstore as rs, idlicli
        con = rs.connect(str(sbx))
        idlicli.use_models('nine_compressed', 'nine')  # seat = :8291 (stackwall default), judge 'nine' = :8292
        CAP = {}
        _compose = idlicli.compose

        def compose(question, shown, history, plan_note=''):  # what idli displays: the final rows it words
            CAP['display'] = shown
            return _compose(question, shown, history, plan_note)
        idlicli.compose = compose
        if a.fewshot:
            install_fewshot(idlicli, a.fewshot, a.k)
        tasks = json.load(open(a.tasks))
        only = set(filter(None, a.only.split(',')))
        res = open(out_dir / 'results.jsonl', 'a')
        for t in tasks:
            if only and t['id'] not in only:
                continue
            hist, t0 = [], time.time()
            for i, q in enumerate(t['turns']):
                CAP.clear()
                try:
                    rec = idlicli.ask(con, q, hist, 'nine_compressed', data_dir=str(sbx), show_commands=False)
                    if rec.get('pending'):  # the yes card: the bench says yes, as benchmarks/bench.py does
                        card = rec['pending']['card']
                        idlicli.CONFIRM = lambda c: True
                        rec = idlicli.ask(con, q, hist, 'nine_compressed', data_dir=str(sbx), resume=rec['pending'],
                                          show_commands=False)
                        idlicli.CONFIRM = None
                        rec['card_accepted'] = card
                except Exception as e:
                    rec = {'q': q, 'crash': f'{type(e).__name__}: {e}', 'commands': []}
                hist.append({k: rec.get(k) for k in ('q', 'commands', 'shown', 'reply', 'clarify_recipient')})
            rec['display'] = CAP.get('display') or rec.get('shown') or ''
            ok, why = grade(t['check'], rec)
            row = {'arm': a.arm, 'seat': a.seat, 'task': t['id'], 'kind': t['kind'], 'site': t['site'], 'ok': ok, 'why': why,
                   'seconds': round(time.time() - t0, 1), 'commands': rec.get('commands'), 'needs': rec.get('needs'),
                   'errors': rec.get('errors'), 'repaired': bool(rec.get('repaired')), 'rounds': rec.get('rounds'),
                   'words': rec.get('words'), 'compose_fallback': rec.get('compose_fallback'), 'crash': rec.get('crash'),
                   'shown': rec.get('shown') or '', 'display': rec['display'], 'plan': rec.get('plan'),
                   'turn_commands': [h.get('commands') for h in hist]}
            res.write(json.dumps(row, default=str) + '\n')
            res.flush()
            print(f"{t['id']:4s} {'OK ' if ok else 'XX '} {row['seconds']:6.1f}s  {' ; '.join(row['commands'] or [])[:150]}"
                  + (f"  <- {'; '.join(why)}" if why else ''), flush=True)
    finally:
        for p in procs:
            p.terminate()


def report(a):
    import statistics as st
    rows = [json.loads(l) for d in sorted(RUNS.glob('*/results.jsonl')) for l in open(d)]
    arms = sorted({r['arm'] for r in rows}, key=lambda x: [r['arm'] for r in rows].index(x))
    tasks = [t['id'] for t in json.load(open(a.tasks))]
    print(f"{'arm':10s} {'correct':>8s} {'repaired':>8s} {'errors':>6s} {'med s':>6s}  seat calls (s)")
    for arm in arms:
        rs_ = [r for r in rows if r['arm'] == arm]
        calls = [json.loads(l) for l in open(RUNS / arm / 'seat_calls.jsonl')]
        print(f"{arm:10s} {sum(r['ok'] for r in rs_):3d}/{len(rs_):<4d} {sum(r['repaired'] for r in rs_):8d} "
              f"{sum(1 for r in rs_ if r['errors']):6d} {st.median(r['seconds'] for r in rs_):6.1f}  "
              f"{len(calls)} ({sum(c['seconds'] for c in calls):.0f})")
    print('\n' + 'task  ' + ' '.join(f'{x[:7]:>7s}' for x in arms))
    by = {(r['arm'], r['task']): r for r in rows}
    for t in tasks:
        print(f'{t:5s} ' + ' '.join(f"{('ok' if by[(x, t)]['ok'] else 'XX') if (x, t) in by else '-':>7s}" for x in arms))


def regrade(a):
    tasks = {t['id']: t for t in json.load(open(a.tasks))}
    for d in sorted(RUNS.glob('*/results.jsonl')):
        rows = [json.loads(l) for l in open(d)]
        for r in rows:
            r['ok'], r['why'] = grade(tasks[r['task']]['check'], r)
        open(d, 'w').write(''.join(json.dumps(r, default=str) + '\n' for r in rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', default='run', choices=['run', 'report', 'regrade'])
    ap.add_argument('--arm')
    ap.add_argument('--seat')
    ap.add_argument('--judge', default='anthropic:claude-haiku-5-5')
    ap.add_argument('--judge-args', default='', help='extra model_proxy flags for the judge, e.g. "--grammar"')
    ap.add_argument('--tasks', default=str(HERE / 'tasks_slm_seat.json'))
    ap.add_argument('--only', default='')
    ap.add_argument('--fewshot', help='jsonl library of {"q", "plan"} from training worlds')
    ap.add_argument('--k', type=int, default=6)
    ap.add_argument('--seat-args', default='', help='extra model_proxy flags, e.g. "--grammar --strict-plan" or "--adapter DIR"')
    ap.add_argument('--pristine', default=str(PRISTINE), help='the sandbox every run copies')
    ap.add_argument('--offline', action='store_true', help='block every call that leaves your own devices (e2e test)')
    ap.add_argument('--runs', default=str(RUNS), help='where run directories go')
    a = ap.parse_args()
    RUNS = Path(os.path.abspath(os.path.expanduser(a.runs)))
    if a.fewshot:
        a.fewshot = os.path.abspath(a.fewshot)
    a.tasks = os.path.abspath(a.tasks)
    {'run': run, 'report': report, 'regrade': regrade}[a.cmd](a)
