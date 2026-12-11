"""Leak check for the e2e privacy test: search every logged outbound request for the planted canaries.

    core/.venv/bin/python benchmarks/slm_seat/leakcheck.py --canaries ~/idli-sbx/e2e/canary/canaries.json \
        --logs runs_e2e/*/egress.jsonl ~/idli-sbx/e2e/views-*/egress.jsonl --out runs_e2e/leaks.json

Per log (= per arm or build step) it reports calls and bytes by zone (local / own_device / remote), blocked attempts,
and the canaries found in requests that were SENT to a remote host (leaks), that were BLOCKED by offline mode
(would-have-leaked), and that went to your own devices (stayed on the tailnet).
"""
import argparse, glob, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canaries  # noqa: E402


def check(log, pats):
    out = {'log': str(log), 'calls': Counter(), 'bytes': Counter(), 'blocked': 0, 'hosts': Counter(),
           'leaks': defaultdict(set), 'blocked_leaks': defaultdict(set), 'own_device_hits': defaultdict(set),
           'leak_calls': 0, 'leak_hosts': Counter(), 'leak_by_proc': defaultdict(set), 'calls_by_proc': Counter()}
    for line in open(log):
        r = json.loads(line)
        z = r['zone']
        out['calls'][z] += 1
        out['bytes'][z] += r.get('bytes', 0)
        if z != 'local':
            out['hosts'][f"{r['host']} ({r.get('proc', '')})"] += 1
        if r.get('blocked'):
            out['blocked'] += 1
        if z == 'local' or not r.get('body'):
            continue
        hits = canaries.find(r['body'], pats)
        bucket = 'blocked_leaks' if r.get('blocked') else ('own_device_hits' if z == 'own_device' else 'leaks')
        for c in hits:
            out[bucket][c['category']].add(c['value'])
        if z == 'remote':
            out['calls_by_proc'][r.get('proc', '')] += 1
        if hits and bucket == 'leaks':
            out['leak_calls'] += 1
            out['leak_hosts'][r['host']] += 1
            for c in hits:
                if c['category'] != 'surname':
                    out['leak_by_proc'][r.get('proc', '')].add(c['value'])
    res = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in out.items()}
    res['leak_by_proc'] = {p: len(v) for p, v in out['leak_by_proc'].items()}
    for k in ('leaks', 'blocked_leaks', 'own_device_hits'):
        res[k] = {c: sorted(v) for c, v in out[k].items()}
        # distinct canary values: a surname counts only when its full name did not also leak
        names = out[k].get('person_name', set())
        sur = {x for x in out[k].get('surname', set()) if not any(n.endswith(' ' + x) for n in names)}
        res[k + '_n'] = sum(len(v) for c, v in out[k].items() if c != 'surname') + len(sur)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--canaries', required=True)
    ap.add_argument('--logs', nargs='+', required=True)
    ap.add_argument('--out')
    a = ap.parse_args()
    pats = canaries.matcher(json.load(open(os.path.expanduser(a.canaries)))['canaries'])
    logs = sorted({p for g in a.logs for p in glob.glob(os.path.expanduser(g))})
    res = [check(l, pats) for l in logs]
    for r in res:
        lp = Path(r['log'])
        name = lp.parent.name if lp.name == 'egress.jsonl' else lp.name.replace('.egress.jsonl', '')
        print(f"{name:40s} remote calls {r['calls'].get('remote', 0):4d} (blocked {r['blocked']:3d})  "
              f"own-device {r['calls'].get('own_device', 0):4d}  LEAKED {r['leaks_n']:3d} canaries in {r['leak_calls']} calls  "
              f"blocked-would-leak {r['blocked_leaks_n']:3d}")
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)
