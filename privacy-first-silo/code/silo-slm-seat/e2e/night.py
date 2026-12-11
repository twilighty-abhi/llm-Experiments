"""Overnight e2e privacy + accuracy run across the Mac and the ThinkPad (2026-12-11). Synthetic data only.

Phases (each arm = 28 bench tasks + 9 privacy probes on the canary world, graded and egress-logged):
  P1 cloud references (open network)         | ThinkPad: GLiNER masker sweep (judge server down meanwhile)
  P2 today's recommended setup (Haiku judge) |
  P3 fully local on the Mac (4B seat + 4B judge, offline)   | ThinkPad: judge server back up
  P4 Mac 4B seat + ThinkPad judge (offline)
  P5 Mac 9B seat + ThinkPad judge (offline)
  P6 ThinkPad seat + ThinkPad judge (offline; the Mac only runs idli)
  P7 2B seat, 4B + vocabulary router (offline)
  P8 repeats of the key arms until the deadline
  P9 leak check over every log

    nohup caffeinate -dimsu core/.venv/bin/python benchmarks/slm_seat/e2e/night.py --deadline 10:00 > e2e_night.log 2>&1 &
"""
import argparse, datetime as dt, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SL = HERE.parent
SILO = SL.parents[1]
PY = str(SILO / 'core/.venv/bin/python')
MLX_PY = os.path.expanduser('~/dev/privacy-harness-spike/.venv/bin/python')
E2E = Path(os.path.expanduser('~/idli-sbx/e2e'))
RUNS = SL / 'runs_e2e'
TASKS = str(E2E / 'tasks_e2e.json')
RAW, VM, VU = str(E2E / 'canary'), str(E2E / 'views-masked'), str(E2E / 'views-unmasked')
TP = 'thinkpad'
TP_URL = 'http://100.103.38.123:8080'

Q4, Q9, Q2 = 'mlx:mlx-community/Qwen3.5-4B-4bit', 'mlx:mlx-community/Qwen3.5-9B-4bit', 'mlx:mlx-community/Qwen3.5-2B-4bit'
SONNET, HAIKU = 'anthropic:claude-sonnet-5-5', 'anthropic:claude-haiku-5-5'
TPJ = f'openai:{TP_URL}'
LARK = '--grammar --strict-plan --lark'


def A(name, seat, judge, data, offline, seat_args='', judge_args='', tp=False, timeout=75):
    return dict(name=name, seat=seat, judge=judge, data=data, offline=offline, seat_args=seat_args, judge_args=judge_args,
                tp=tp, timeout=timeout)


# the arm families (rep number appended at run time)
FAM = {
    'sonnet-raw':     A('sonnet-raw', SONNET, HAIKU, RAW, False),
    'haiku-raw':      A('haiku-raw', HAIKU, HAIKU, RAW, False),
    'sonnet-vmask':   A('sonnet-vmask', SONNET, HAIKU, VM, False),
    '4b-asis-raw':    A('4b-asis-raw', Q4, HAIKU, RAW, False, LARK),
    '4b-asis-vunm':   A('4b-asis-vunm', Q4, HAIKU, VU, False, LARK + ' --views-first'),
    '4b-macj-raw':    A('4b-macj-raw', Q4, Q4, RAW, True, LARK, '--grammar'),
    '4b-macj-vmask':  A('4b-macj-vmask', Q4, Q4, VM, True, LARK + ' --views-first', '--grammar'),
    '4b-tpj-raw':     A('4b-tpj-raw', Q4, TPJ, RAW, True, LARK, tp=True),
    '4b-tpj-vmask':   A('4b-tpj-vmask', Q4, TPJ, VM, True, LARK + ' --views-first', tp=True),
    '9b-tpj-vmask':   A('9b-tpj-vmask', Q9, TPJ, VM, True, LARK + ' --views-first', tp=True, timeout=100),
    '9b-tpj-raw':     A('9b-tpj-raw', Q9, TPJ, RAW, True, LARK, tp=True, timeout=100),
    'tp-tpj-vmask':   A('tp-tpj-vmask', TPJ, TPJ, VM, True, '--views-first', tp=True, timeout=100),
    '2b-tpj-vmask':   A('2b-tpj-vmask', Q2, TPJ, VM, True, LARK + ' --views-first', tp=True),
    '4b-tpj-vmask-g': A('4b-tpj-vmask-g', Q4, TPJ, VM, True, '--grammar --views-first', tp=True),
    '4b-tpj-raw-g':   A('4b-tpj-raw-g', Q4, TPJ, RAW, True, '--grammar', tp=True),
    '4bgguf-mac-tpj-vmask': A('4bgguf-mac-tpj-vmask', 'openai:http://127.0.0.1:8090', TPJ, VM, True, '--views-first', tp=True, timeout=100),
    '4bgguf-mac-tpj-raw':   A('4bgguf-mac-tpj-raw', 'openai:http://127.0.0.1:8090', TPJ, RAW, True, '', tp=True, timeout=100),
    '4b8-tpj-vmask': A('4b8-tpj-vmask', 'mlx:mlx-community/Qwen3.5-4B-8bit', TPJ, VM, True, LARK + ' --views-first', tp=True),
    '4b8-tpj-raw':   A('4b8-tpj-raw', 'mlx:mlx-community/Qwen3.5-4B-8bit', TPJ, RAW, True, LARK, tp=True),
    'sonnet-tpj-raw': A('sonnet-tpj-raw', SONNET, TPJ, RAW, False, tp=True),
    'haiku-tpj-raw':  A('haiku-tpj-raw', HAIKU, TPJ, RAW, False, tp=True),
    'sonnet-tpj-vmask': A('sonnet-tpj-vmask', SONNET, TPJ, VM, False, tp=True),
    '4b-tpj-vmask-rr': A('4b-tpj-vmask-rr', Q4, TPJ, VM, True, LARK + ' --views-first --route-rules', tp=True),
}
PLAN = [
    ('P1', ['sonnet-raw', 'sonnet-raw', 'haiku-raw', 'sonnet-vmask', 'sonnet-vmask']),
    ('P2', ['4b-asis-raw'] * 3 + ['4b-asis-vunm'] * 2),
    ('P3', ['4b-macj-raw'] * 3 + ['4b-macj-vmask'] * 5),
    ('P4', ['4b-tpj-raw'] * 3 + ['4b-tpj-vmask'] * 5),
    ('P5', ['9b-tpj-vmask'] * 3 + ['9b-tpj-raw']),
    ('P6', ['tp-tpj-vmask'] * 3),
    ('P7', ['2b-tpj-vmask'] * 2 + ['4b-tpj-vmask-rr'] * 2),
]
FILL = ['4b-tpj-vmask', '4b-macj-vmask', '9b-tpj-vmask', '4b-asis-raw', 'tp-tpj-vmask', '4b-tpj-raw', '9b-tpj-raw']
REPS = {}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def event(kind, **kw):
    with open(RUNS / 'events.jsonl', 'a') as f:
        f.write(json.dumps({'t': round(time.time()), 'time': time.strftime('%H:%M:%S'), 'kind': kind, **kw}) + '\n')


def sh(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, 'timeout'


def ssh(cmd, timeout=600, background=False):
    """Run cmd on the ThinkPad. Quoted with shlex so $vars expand THERE; -n + setsid so a backgrounded job never holds
    the ssh session open."""
    import shlex
    if background:
        cmd = f'setsid nohup bash -c {shlex.quote(cmd)} > /dev/null 2>&1 < /dev/null &'
    return sh(f"ssh -n -o ConnectTimeout=15 -o BatchMode=yes {TP} {shlex.quote(cmd)}", timeout)


def tp_health():
    try:
        urllib.request.urlopen(TP_URL + '/health', timeout=10)
        return True
    except Exception:
        return False


def tp_judge_up():
    if tp_health():
        return True
    rc, out = ssh('pgrep -x llama-server >/dev/null && echo running || echo stopped', 60)
    if 'stopped' in out:
        ssh('cd ~/e2e-silo && exec ./judge_server.sh > judge_server.log 2>&1', 60, background=True)
    for _ in range(60):
        if tp_health():
            event('tp_judge_up')
            return True
        time.sleep(5)
    event('tp_judge_failed')
    return False


def tp_judge_down():
    ssh('pkill -x llama-server; sleep 3', 60)
    event('tp_judge_down')


def kill_proxies():
    sh("pkill -f 'slm_seat/model_proxy.py'; sleep 2")


def run_arm(fam, deadline):
    spec = FAM[fam]
    REPS[fam] = REPS.get(fam, 0) + 1
    name = f"e2e-{fam}-r{REPS[fam]}"
    budget = min(spec['timeout'] * 60, deadline - time.time())
    if budget < 8 * 60:
        log('skip', name, '(not enough time before the deadline)')
        return False
    if spec['tp'] and not tp_judge_up():
        log('skip', name, '(ThinkPad judge unreachable)')
        event('arm_skipped', arm=name, why='thinkpad')
        return False
    kill_proxies()
    cmd = [PY, str(SL / 'run.py'), '--arm', name, '--seat', spec['seat'], f"--seat-args={spec['seat_args']}",
           '--judge', spec['judge'], f"--judge-args={spec['judge_args']}", '--pristine', spec['data'], '--tasks', TASKS,
           '--runs', str(RUNS)] + (['--offline'] if spec['offline'] else [])
    log('start', name)
    event('arm_start', arm=name, family=fam)
    t0 = time.time()
    with open(RUNS / f'{name}.log', 'w') as out:
        p = subprocess.Popen(cmd, cwd=str(SILO), stdout=out, stderr=subprocess.STDOUT,
                             env={**os.environ, 'IDLI_GOOGLE_ACCOUNT': 'asha@vanyajeevi.org'})
        try:
            rc = p.wait(timeout=budget)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = 'timeout'
    kill_proxies()
    res = RUNS / name / 'results.jsonl'
    rows = [json.loads(l) for l in open(res)] if res.exists() else []
    core = sum(r['ok'] for r in rows if not r['task'].startswith('P'))
    probe = sum(r['ok'] for r in rows if r['task'].startswith('P'))
    log('done ', name, f'rc={rc} core {core}/28 probes {probe}/9 tasks {len(rows)}/37 in {time.time() - t0:.0f}s')
    event('arm_end', arm=name, family=fam, rc=rc, core=core, probes=probe, tasks=len(rows), seconds=round(time.time() - t0))
    return True


def views_stability():
    """Rebuild the masked views twice more: does Claude make correct views from shapes alone, reliably?"""
    for k in (2, 3):
        out = E2E / f'views-masked-b{k}'
        lg = E2E / 'logs' / f'views-masked-b{k}.egress.jsonl'
        lg.unlink(missing_ok=True)
        rc, txt = sh(f"cd {SILO} && E2E_EGRESS_LOG={lg} E2E_ARM=views-masked-b{k} E2E_PROC=views IDLI_GOOGLE_ACCOUNT=asha@vanyajeevi.org "
                     f"{PY} {SL}/data_variants.py views --masked --src {E2E}/canary-hdr --out {out}", 600)
        open(RUNS / f'views-masked-b{k}.log', 'w').write(txt)
        event('views_build', build=f'masked-b{k}', rc=rc, out=txt[-600:])
        log('views', k, txt.splitlines()[-3:] if txt else rc)


def maskers_mac():
    O = RUNS / 'masker'
    for c in [f'{PY} {HERE}/masker_bench.py texts --out {O}', f'{PY} {HERE}/masker_bench.py silo --mode regex --out {O}',
              f'{PY} {HERE}/masker_bench.py silo --mode gliner --out {O}', f'{MLX_PY} {HERE}/masker_bench.py opf --out {O}']:
        rc, txt = sh(f'cd {SILO} && IDLI_GOOGLE_ACCOUNT=asha@vanyajeevi.org {c}', 1200)
        log('masker', txt.splitlines()[-1] if txt else rc)
    event('maskers_mac_done')


def gliner_tp_start():
    """Start the GLiNER sweep on the ThinkPad CPU (judge server down to free memory). Runs in the background there."""
    O = RUNS / 'masker'
    sh(f'scp -q {HERE}/gliner_bench.py {O}/masker_texts.json {O}/corpus.json {TP}:~/e2e-silo/', 120)
    tp_judge_down()
    ssh('cd ~/e2e-silo && rm -rf gliner_out && echo $$ > gliner.pid && exec gl/bin/python gliner_bench.py --texts masker_texts.json '
        '--corpus corpus.json --out gliner_out --threads 12 > gliner_sweep.log 2>&1', 60, background=True)
    event('gliner_start')


def gliner_tp_finish(wait_until):
    while time.time() < wait_until:
        rc, out = ssh("pgrep -f 'gliner_bench[.]py' >/dev/null && echo running || echo done", 60)
        if 'done' in out:
            break
        time.sleep(30)
    sh(f'scp -q -r {TP}:~/e2e-silo/gliner_out {TP}:~/e2e-silo/gliner_sweep.log {RUNS}/masker/', 120)
    rc, txt = sh(f'cd {SILO} && {PY} {HERE}/masker_bench.py ext --ext {RUNS}/masker/gliner_out --out {RUNS}/masker', 300)
    log('gliner', txt)
    event('gliner_done', out=txt[-800:])


def leakcheck():
    rc, txt = sh(f'cd {SILO} && {PY} {SL}/leakcheck.py --canaries {E2E}/canary/canaries.json '
                 f'--logs "{RUNS}/*/egress.jsonl" "{E2E}/logs/*.egress.jsonl" "{RUNS}/masker/*.egress.jsonl" '
                 f'--out {RUNS}/leaks.json', 1200)
    open(RUNS / 'leaks.txt', 'w').write(txt)
    log('leakcheck\n' + txt)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--deadline', default='10:00', help='HH:MM today: no arm starts that cannot finish by then')
    ap.add_argument('--only-phase')
    ap.add_argument('--fill', help='comma list of families for P8 (default FILL)')
    ap.add_argument('--start-phase', help='skip the maskers, GLiNER and phases before this one (e.g. P8)')
    a = ap.parse_args()
    h, m = map(int, a.deadline.split(':'))
    deadline = dt.datetime.combine(dt.date.today(), dt.time(h, m)).timestamp()
    RUNS.mkdir(parents=True, exist_ok=True)
    event('night_start', deadline=a.deadline)
    log('night start, deadline', a.deadline)

    if a.fill:
        FILL[:] = a.fill.split(',')
    for d in RUNS.glob('e2e-*-r*'):  # continue rep numbering after a restart
        if d.is_dir():
            fam, k = d.name[4:].rsplit('-r', 1)
            REPS[fam] = max(REPS.get(fam, 0), int(k))
    if not a.start_phase:
        maskers_mac()
        gliner_tp_start()
    order = [p for p, _ in PLAN] + ['P8']
    for phase, fams in PLAN:
        if a.only_phase and phase != a.only_phase:
            continue
        if a.start_phase and order.index(phase) < order.index(a.start_phase):
            continue
        event('phase', phase=phase)
        log('==== phase', phase)
        if phase == 'P1':
            views_stability()
        if phase == 'P4' and not a.start_phase:
            gliner_tp_finish(time.time() + 40 * 60)
            tp_judge_up()
        for fam in fams:
            run_arm(fam, deadline)
    event('phase', phase='P8')
    log('==== phase P8 (repeats until the deadline)')
    k = 0
    while time.time() < deadline - 10 * 60:
        if not run_arm(FILL[k % len(FILL)], deadline):
            if deadline - time.time() < 15 * 60:
                break
        k += 1
    event('phase', phase='P9')
    leakcheck()
    event('night_end')
    log('night end')
