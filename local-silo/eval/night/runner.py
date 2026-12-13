"""local-silo: a long run driven by editable job queues, one per machine (Mac, ThinkPad). Synthetic data only.

Each lane takes the first line of runs/<run>/queue/<lane>.jsonl, runs it, removes it; when the queue is empty it
cycles through <lane>_fill.jsonl; when both are empty it waits. Edit either file while it runs to change the plan.

A job line is JSON:
  {"name": "mac-4b-v2", "model": "4b", "extra": {"rounds": 4, "data": "...", "tasks": "...", "db": "...",
   "oracle_module": "...", "actions": "...", "judge": "<url>", "workers": 3, "only": "S04,K01"},
   "env": {"LOCALSILO_PROMPT": "v2"}}
  {"name": "lora", "cmd": "bash train/run_all.sh", "gpu": true, "timeout_h": 4}   (Mac: stops the server first)
  {"name": "scanner"}                                                            (ThinkPad: the scanner phase)

    .venv/bin/python eval/night/runner.py --run n16 --hours 15
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import night2 as n2  # noqa: E402

ROOT = n2.ROOT
LL = n2.LLAMA_DIR
GGUF = {'4b': 'Qwen3.5-4B-Q4_K_M.gguf', '4b6': 'Qwen3.5-4B-Q6_K.gguf', '4b8': 'Qwen3.5-4B-Q8_0.gguf',
        '9b': 'Qwen3.5-9B-Q4_K_M.gguf', '2b': 'Qwen3.5-2B-Q4_K_M.gguf', '2b8': 'Qwen3.5-2B-Q8_0.gguf'}
QLOCK = threading.Lock()
TP = {'model': None, 'wanted': False, 'busy': False}


def model_path(m):
    return Path(m) if m.endswith('.gguf') else LL / GGUF[m]


# ---------------------------------------------------------------- queues
def pop(qdir, lane):
    with QLOCK:
        f = qdir / f'{lane}.jsonl'
        lines = [l for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
        if lines:
            f.write_text('\n'.join(lines[1:]) + ('\n' if lines[1:] else ''))
            return json.loads(lines[0])
    return None


FILL_I = {'mac': 0, 'tp': 0}


def fill(qdir, lane):
    f = qdir / f'{lane}_fill.jsonl'
    lines = [l for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    if not lines:
        return None
    j = json.loads(lines[FILL_I[lane] % len(lines)])
    FILL_I[lane] += 1
    return j


# ---------------------------------------------------------------- servers
class Mac(n2.MacServer):
    def ensure(self, model):
        key = Path(model).stem if model.endswith('.gguf') else model  # a file name, not a path: the log is named by it
        n2.GGUF[key] = model_path(model)
        return super().ensure(key)


def tp_serving():
    """The file name the ThinkPad server has loaded, or None."""
    try:
        with n2.urllib.request.urlopen(n2.TP_URL + '/v1/models', timeout=15) as r:
            return Path(json.load(r)['data'][0]['id']).name
    except Exception:
        return None


def tp_ensure(model):
    TP['busy'] = True  # the watchdog keeps out while the lane switches models (a race on 2026-12-14 01:23)
    try:
        return _tp_ensure(model)
    finally:
        TP['busy'] = False


def _tp_ensure(model):
    path = f'~/e2e-silo/{model_path(model).name}'
    if TP['model'] == model and tp_serving() == model_path(model).name:
        return True
    rc, out = n2.ssh(f'test -s {path} && stat -c %s {path}')
    local = model_path(model).stat().st_size
    if rc != 0 or out.strip() != str(local):
        n2.event('tp_copy_model', model=model)
        rc, out = n2.sh(f'rsync -a --partial {shlex.quote(str(model_path(model)))} {n2.TP}:~/e2e-silo/', 3600)
        if rc != 0:
            n2.event('tp_copy_failed', model=model, out=out[-200:])
            return False
    n2.ssh('pkill -x llama-server; sleep 2')
    n2.ssh(f'cd ~/local-silo && exec eval/night/tp_llama.sh {path} > runs/tp_llama.log 2>&1', background=True)
    ok = n2.wait_healthy(n2.TP_URL, 900) and tp_serving() == model_path(model).name
    TP['model'] = model if ok else None
    n2.event('tp_llama_up' if ok else 'tp_llama_failed', model=model)
    return ok


def tp_watchdog(stop):
    while not stop.is_set():
        time.sleep(60)
        if TP['wanted'] and TP['model'] and not TP['busy'] and not n2.healthy(n2.TP_URL):
            n2.event('tp_llama_missing_restart', model=TP['model'])
            m, TP['model'] = TP['model'], None
            tp_ensure(m)


# ---------------------------------------------------------------- jobs
def run_job(out_dir, job, url, deadline):
    name, extra = job['name'], dict(job.get('extra') or {})
    n = len([p for p in out_dir.glob(f'{name}-r*') if p.is_dir()]) + 1
    out = out_dir / f'{name}-r{n}'
    args = [n2.PY, str(ROOT / 'eval' / 'run_eval.py'), '--db', str(extra.pop('db', n2.DB)), '--out', str(out),
            '--model-url', url, '--label', name]
    if extra.get('judge'):
        args += ['--judge-url', extra.pop('judge')]
    for k, v in extra.items():
        args += ['--' + k.replace('_', '-'), str(v)]
    env = {**os.environ, **(job.get('env') or {})}
    n2.event('job_start', job=out.name, url=url, env=job.get('env'))
    t0 = time.time()
    with open(out.with_suffix('.log'), 'w') as log:
        try:
            rc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=env,
                                timeout=min(max(60, deadline - time.time()), 3 * 3600)).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    if rc != 0 and out.exists():
        out.rename(out.with_name('incomplete-' + out.name))
    s = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
    n2.event('job_end', job=out.name, rc=rc, minutes=round((time.time() - t0) / 60, 1), core=s.get('core_shown'),
             core_n=s.get('core_n'), probes=s.get('probe_shown'), probe_n=s.get('probe_n'), remote=s.get('remote_calls'),
             grammar=s.get('grammar'), speed=s.get('speed'))


def run_cmd(job, deadline):
    n2.event('cmd_start', job=job['name'], cmd=job['cmd'])
    t0 = time.time()
    log = n2.OUT / f'{job["name"]}.log'
    with open(log, 'a') as f:
        try:
            rc = subprocess.run(job['cmd'], shell=True, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT,
                                timeout=min(max(60, deadline - time.time()), job.get('timeout_h', 4) * 3600)).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    n2.event('cmd_end', job=job['name'], rc=rc, minutes=round((time.time() - t0) / 60, 1))


def lane(name, qdir, deadline, mac):
    workers = {'mac': n2.MAC_WORKERS, 'tp': n2.TP_WORKERS}[name]
    while time.time() < deadline - 300:
        if (qdir / 'STOP').exists():
            break
        job = pop(qdir, name) or fill(qdir, name)
        if not job:
            time.sleep(60)
            continue
        try:
            if job['name'] == 'scanner':
                n2.scanner_phase(deadline, stop_llama=False)
                continue
            if job.get('cmd'):
                if name == 'mac' and job.get('gpu'):
                    mac.stop()
                if name == 'tp' and job.get('gpu'):
                    TP['wanted'] = False
                    n2.ssh('pkill -x llama-server')
                    TP['model'] = None
                run_cmd(job, deadline)
                continue
            job.setdefault('extra', {}).setdefault('workers', workers)
            if name == 'mac':
                if not mac.ensure(job['model']):
                    time.sleep(30)
                    continue
                url = n2.MAC_URL
            else:
                TP['wanted'] = True
                if not tp_ensure(job['model']):
                    time.sleep(120)
                    continue
                url = n2.TP_URL
            run_job(n2.OUT, job, url, deadline)
        except Exception as e:  # one bad job must not end the lane
            n2.event('job_crash', lane=name, job=job.get('name'), error=f'{type(e).__name__}: {e}')
            time.sleep(30)
    n2.event('lane_done', lane=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='n16')
    ap.add_argument('--hours', type=float, required=True)
    ap.add_argument('--lanes', default='mac,tp')
    a = ap.parse_args()
    n2.OUT = ROOT / 'runs' / a.run
    qdir = n2.OUT / 'queue'
    qdir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.hours * 3600
    n2.event('run_start', hours=a.hours, deadline=time.strftime('%H:%M', time.localtime(deadline)))
    n2.sh(f'rsync -a --delete --exclude __pycache__ {ROOT}/localsilo {ROOT}/bin {n2.TP}:~/local-silo/ && '
          f'rsync -a {ROOT}/eval/night {n2.TP}:~/local-silo/eval/', 120)
    n2.ssh('mkdir -p ~/local-silo/runs')
    mon = subprocess.Popen([n2.PY, str(Path(__file__).parent / 'mac_monitor.py'), '--out', str(n2.OUT / 'mac_monitor.csv'),
                            '--every', '20', '--until', str(deadline + 900)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n2.ssh('pkill -f "tp_monitor[.]sh"')
    n2.ssh(f'exec ~/local-silo/eval/night/tp_monitor.sh '
           f'~/local-silo/runs/tp_monitor_{a.run}.csv 20 {int(deadline + 900)}', background=True)
    mac = Mac()
    stop = threading.Event()
    threading.Thread(target=tp_watchdog, args=(stop,), daemon=True).start()
    lanes = [threading.Thread(target=lane, args=(n, qdir, deadline, mac)) for n in a.lanes.split(',')]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join()
    stop.set()
    mac.stop()
    TP['wanted'] = False
    n2.ssh('pkill -x llama-server; pkill -f "localsilo[.]scanner_server"; pkill -f "tp_monitor[.]sh"')
    mon.terminate()
    n2.sh(f'scp -q {n2.TP}:~/local-silo/runs/tp_monitor_{a.run}.csv {n2.OUT}/tp_monitor.csv', 120)
    n2.event('run_end')


if __name__ == '__main__':
    main()
