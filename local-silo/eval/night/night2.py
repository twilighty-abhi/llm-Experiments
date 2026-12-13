"""local-silo night 2: real local models on both laptops, synthetic data only. Plan: ../../plans/night-2-plan.md

Two lanes run at once, each a queue of jobs, until the deadline:
  mac  llama-server (Metal) on this Mac, 127.0.0.1:8090: 4B Q4, ablations, 4B Q8, 9B Q4, then repeats
  tp   the ThinkPad: first the GLiNER scanner phase (3 models + the fail-closed check), then llama-server (Vulkan)
       on 100.103.38.123:8080 with the 4B Q4, then repeats
Every eval process runs on this Mac (the store is here); a lane only decides which server it talks to. Resource
monitors sample both machines every 20 s. When the deadline passes, servers and monitors are stopped and the report
is built.

    .venv/bin/python eval/night/night2.py --hours 8            # the night
    .venv/bin/python eval/night/night2.py --hours 0.3 --smoke  # a short check of the whole chain (uses the models)
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / '.venv' / 'bin' / 'python')
OUT = ROOT / 'runs' / 'night2'
DB = ROOT / 'runs' / 'store.duckdb'
LLAMA_DIR = Path.home() / 'dev' / 'e2e-llamacpp'
MAC_SERVER = LLAMA_DIR / 'llama-b13144' / 'llama-server'
MAC_URL = 'http://127.0.0.1:8090'
TP = 'thinkpad'
TP_HOST = '100.103.38.123'
TP_URL = f'http://{TP_HOST}:8080'
TP_SCANNER = f'http://{TP_HOST}:8300/scan'
GGUF = {'4b': LLAMA_DIR / 'Qwen3.5-4B-Q4_K_M.gguf', '4b8': LLAMA_DIR / 'Qwen3.5-4B-Q8_0.gguf',
        '9b': LLAMA_DIR / 'Qwen3.5-9B-Q4_K_M.gguf'}
NO_FIND = 'look,sql,search,read,summarise,judge,draft_mail,help'

# (name, model, extra run_eval args). The judge is the same server unless 'judge' says otherwise.
MAC_JOBS = [
    ('mac-4b', '4b', {}), ('mac-4b', '4b', {}),
    ('mac-4b-rounds2', '4b', {'rounds': 2}),
    ('mac-4b-nofind', '4b', {'actions': NO_FIND}),
    ('mac-4b-tpjudge', '4b', {'judge': TP_URL}),
    ('mac-4b8', '4b8', {}),
    ('mac-9b', '9b', {}), ('mac-9b', '9b', {}),
    ('mac-9b-rounds6', '9b', {'rounds': 6}),
]
MAC_FILL = [('mac-4b', '4b', {}), ('mac-9b', '9b', {}), ('mac-4b8', '4b8', {})]
TP_JOBS = [('scanner', None, {}), ('tp-4b', '4b', {}), ('tp-4b', '4b', {}), ('tp-4b-nofind', '4b', {'actions': NO_FIND})]
TP_FILL = [('tp-4b', '4b', {})]
SMOKE_MAC = [('mac-4b', '4b', {}), ('mac-4b-tpjudge', '4b', {'judge': TP_URL})]
SMOKE_TP = [('tp-4b', '4b', {})]
SCANNER_MODELS = ['knowledgator/gliner-pii-base-v1.0', 'urchade/gliner_multi_pii-v1', 'nvidia/gliner-PII']

MAC_WORKERS = 3  # questions in parallel on the Mac (server has -np 3)
TP_WORKERS = 2  # the ThinkPad server has -np 2 (one VM was stopped on 2026-12-13 to free memory)
LOG_LOCK = threading.Lock()


def event(msg, **kw):
    rec = {'t': round(time.time()), 'time': time.strftime('%H:%M:%S'), 'event': msg, **kw}
    with LOG_LOCK:
        with open(OUT / 'events.jsonl', 'a') as f:
            f.write(json.dumps(rec) + '\n')
    print(rec['time'], msg, kw if kw else '', flush=True)


def sh(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, 'timeout'


def ssh(cmd, timeout=120, background=False):
    """Run cmd on the ThinkPad. shlex-quoted so $vars expand there; -n and setsid so a background job never holds
    the session (both bit us on 2026-12-11)."""
    if background:
        cmd = f'setsid nohup bash -c {shlex.quote(cmd)} > /dev/null 2>&1 < /dev/null &'
    return sh(f'ssh -n -o ConnectTimeout=15 -o BatchMode=yes {TP} {shlex.quote(cmd)}', timeout)


def healthy(url, path='/health'):
    try:
        with urllib.request.urlopen(url.rstrip('/') + path, timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def wait_healthy(url, seconds=600, path='/health'):
    end = time.time() + seconds
    while time.time() < end:
        if healthy(url, path):
            return True
        time.sleep(5)
    return False


# ---------------------------------------------------------------- servers
class MacServer:
    def __init__(self):
        self.proc, self.model = None, None

    def ensure(self, model):
        if self.model == model and self.proc and self.proc.poll() is None and healthy(MAC_URL):
            return True
        self.stop()
        if not GGUF[model].exists():
            event('mac_model_missing', model=model)
            return False
        log = open(OUT / f'mac-server-{model}.log', 'a')
        # -np 2: the split job (TP lane) never shares; -np 2 lets the ThinkPad lane's judge calls not queue behind
        # the Mac lane. 16k context per slot.
        self.proc = subprocess.Popen(
            [str(MAC_SERVER), '-m', str(GGUF[model]), '--host', '127.0.0.1', '--port', '8090', '-ngl', '99',
             '-c', '49152', '-np', '3', '--cache-ram', '0', '--jinja', '--chat-template-kwargs',
             '{"enable_thinking":false}', '--reasoning-budget', '0', '--no-webui', '--metrics'],
            stdout=log, stderr=subprocess.STDOUT, cwd=str(MAC_SERVER.parent))
        ok = wait_healthy(MAC_URL, 600)
        self.model = model if ok else None
        event('mac_server_up' if ok else 'mac_server_failed', model=model)
        return ok

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            event('mac_server_down', model=self.model)
        self.proc, self.model = None, None


def tp_llama_up():
    if healthy(TP_URL):
        return True
    ssh('pkill -x llama-server; sleep 2')
    ssh('cd ~/local-silo && exec eval/night/tp_llama.sh > runs/tp_llama.log 2>&1', background=True)
    ok = wait_healthy(TP_URL, 600)
    event('tp_llama_up' if ok else 'tp_llama_failed')
    return ok


def tp_llama_down():
    ssh('pkill -x llama-server')
    event('tp_llama_down')


def tp_watchdog(stop):
    """Restart the ThinkPad server if it dies mid-job (it was OOM-killed once on 2026-12-11)."""
    while not stop.is_set():
        time.sleep(60)
        if TP_STATE.get('llama_wanted') and not healthy(TP_URL):
            event('tp_llama_missing_restart')
            tp_llama_up()


TP_STATE = {'llama_wanted': False}


# ---------------------------------------------------------------- jobs
def run_eval(name, model_url, extra, deadline, smoke):
    n = len([p for p in OUT.glob(f'{name}-r*') if p.is_dir()]) + 1
    out = OUT / f'{name}-r{n}'
    args = [PY, str(ROOT / 'eval' / 'run_eval.py'), '--db', str(DB), '--out', str(out), '--model-url', model_url,
            '--label', name]
    if extra.get('judge'):
        args += ['--judge-url', extra['judge']]
    if extra.get('rounds'):
        args += ['--rounds', str(extra['rounds'])]
    if extra.get('actions'):
        args += ['--actions', extra['actions']]
    if extra.get('workers', 1) > 1:
        args += ['--workers', str(extra['workers'])]
    for k in ('data', 'tasks', 'db', 'oracle_module'):
        if extra.get(k):
            args += ['--' + k.replace('_', '-'), str(extra[k])]
    if smoke:
        args += ['--only', 'S04,K01,H01,M07,P05']
    budget = max(60, deadline - time.time())
    event('job_start', job=out.name, url=model_url)
    t0 = time.time()
    with open(out.with_suffix('.log'), 'w') as log:
        try:
            r = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=min(budget, 3 * 3600))
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    if rc != 0:
        out.rename(out.with_name('incomplete-' + out.name)) if out.exists() else None
    s = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
    event('job_end', job=out.name, rc=rc, minutes=round((time.time() - t0) / 60, 1),
          core=s.get('core_shown'), probes=s.get('probe_shown'), remote=s.get('remote_calls'), grammar=s.get('grammar'))
    return rc == 0


def scanner_phase(deadline, stop_llama=True):
    if stop_llama:
        TP_STATE['llama_wanted'] = False
        tp_llama_down()
    d = OUT / 'scanner'
    d.mkdir(exist_ok=True)
    env = {**os.environ, 'LOCALSILO_SCANNER': TP_SCANNER}
    for m in SCANNER_MODELS:
        if time.time() > deadline:
            return
        ssh('pkill -f "localsilo[.]scanner_server"; sleep 2')
        ssh(f'cd ~/local-silo && exec eval/night/tp_scanner.sh {shlex.quote(m)} > runs/tp_scanner.log 2>&1',
            background=True)
        if not wait_healthy(f'http://{TP_HOST}:8300', 900):
            event('scanner_failed', model=m)
            continue
        event('scanner_up', model=m)
        tag = m.split('/')[0]
        rc, out = sh(f'LOCALSILO_SCANNER={TP_SCANNER} {PY} {ROOT}/eval/scanner_eval.py --out {d / tag}', 1800)
        (d / f'{tag}.log').write_text(out)
        try:
            res = json.loads(out[out.index('{'):out.rindex('}') + 1])
            event('scanner_done', model=m, caught=res.get('caught_pct'), over=res.get('other_words_masked_pct'),
                  seconds=res.get('seconds'))
        except ValueError:
            event('scanner_eval_failed', model=m, rc=rc)
    # fail-closed, for real: stop the server, then ask for a redaction through it
    ssh('pkill -f "localsilo[.]scanner_server"')
    time.sleep(3)
    rc, out = sh(f'LOCALSILO_SCANNER={TP_SCANNER} {PY} {ROOT}/eval/scanner_eval.py --fail-closed-check', 300)
    event('scanner_fail_closed_check', ok=rc == 0, result=out[-200:])
    (d / 'fail_closed.txt').write_text(out)
    sh(f'{PY} {ROOT}/eval/scanner_eval.py --no-scanner --out {d / "validators"}', 300)


def lane(name, jobs, fill, deadline, smoke, mac):
    queue = list(jobs)
    i = 0
    while time.time() < deadline - 300:
        if queue:
            job = queue.pop(0)
        else:
            if smoke:
                break
            job = fill[i % len(fill)]
            i += 1
        jname, model, extra = job
        extra = {'workers': MAC_WORKERS if name == 'mac' else TP_WORKERS, **extra}
        if jname == 'scanner':
            scanner_phase(deadline)
            continue
        if name == 'mac':
            if not mac.ensure(model):
                continue
            url = MAC_URL
            if extra.get('judge') == TP_URL and not healthy(TP_URL):
                event('skip_split_tp_down', job=jname)
                continue
        else:
            TP_STATE['llama_wanted'] = True
            if not tp_llama_up():
                time.sleep(120)
                continue
            url = TP_URL
        run_eval(jname, url, extra, deadline, smoke)
    event('lane_done', lane=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=8)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    global OUT
    if a.smoke:
        OUT = ROOT / 'runs' / 'night2-smoke'
    OUT.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.hours * 3600
    event('night_start', hours=a.hours, smoke=a.smoke, deadline=time.strftime('%H:%M', time.localtime(deadline)))
    if not DB.exists():
        sh(f'{PY} -c "import sys; sys.path.insert(0, \'{ROOT}\'); from localsilo import store; '
           f'store.ingest(\'{ROOT}/testdata/synthetic\', \'{DB}\')"')
    # code on the ThinkPad = code here
    sh(f'rsync -a --delete --exclude __pycache__ {ROOT}/localsilo {ROOT}/bin {TP}:~/local-silo/ && '
       f'rsync -a {ROOT}/eval/night {TP}:~/local-silo/eval/', 120)
    ssh('mkdir -p ~/local-silo/runs')
    mon = subprocess.Popen([PY, str(Path(__file__).parent / 'mac_monitor.py'), '--out', str(OUT / 'mac_monitor.csv'),
                            '--every', '20', '--until', str(deadline + 900)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ssh(f'rm -f ~/local-silo/runs/tp_monitor.csv; exec ~/local-silo/eval/night/tp_monitor.sh '
        f'~/local-silo/runs/tp_monitor.csv 20 {int(deadline + 900)}', background=True)
    mac = MacServer()
    stop = threading.Event()
    threading.Thread(target=tp_watchdog, args=(stop,), daemon=True).start()
    lanes = [threading.Thread(target=lane, args=('mac', SMOKE_MAC if a.smoke else MAC_JOBS, MAC_FILL, deadline,
                                                 a.smoke, mac)),
             threading.Thread(target=lane, args=('tp', SMOKE_TP if a.smoke else TP_JOBS, TP_FILL, deadline,
                                                 a.smoke, None))]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join()
    stop.set()
    mac.stop()
    TP_STATE['llama_wanted'] = False
    tp_llama_down()
    ssh('pkill -f "localsilo[.]scanner_server"; pkill -f "tp_monitor[.]sh"')
    mon.terminate()
    sh(f'scp -q {TP}:~/local-silo/runs/tp_monitor.csv {OUT}/tp_monitor.csv', 120)
    rc, out = sh(f'{PY} {ROOT}/eval/report.py --runs {OUT}', 600)
    event('report', rc=rc, tail=out[-300:])
    event('night_end')


if __name__ == '__main__':
    main()
