"""Summarise the 16-hour window: one row per (machine, model, version, world), averaged over repeats.

Uses rescored.json (current grader) when present, else summary.json. Skips incomplete-, buggy-, v4a and v4b runs
(see runs/STATUS.md for why). Writes markdown to stdout and JSON to --json.

    .venv/bin/python eval/summary16.py runs/night2 runs/n16 --json runs/summary16.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

NAME = re.compile(r'^(?P<m>mac|tp)-(?P<model>[0-9a-z]+?)(?P<rest>(?:-[a-z0-9]+)*)-r\d+$')


def parse(name):
    m = NAME.match(name)
    if not m:
        return None
    parts = [p for p in m['rest'].split('-') if p]
    version = next((p for p in parts if re.fullmatch(r'v\d[a-z]?', p)), 'v1')
    world = next((p for p in parts if re.fullmatch(r'w\d+r?', p)), 'w1')
    kind = 'inj' if 'inj' in parts else 'dev' if 'dev' in parts else 'eval'
    extra = [p for p in parts if p not in (version, world, 'inj', 'dev') and not p.startswith('train')]
    model = m['model'] + ('-' + '-'.join(extra) if extra else '')
    return {'machine': m['m'], 'model': model, 'version': version, 'world': world, 'kind': kind}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--json')
    a = ap.parse_args()
    groups = defaultdict(list)
    for base in a.runs:
        for d in sorted(Path(base).glob('*-r*')):
            if not d.is_dir() or d.name.startswith(('incomplete', 'buggy')) or re.search(r'-v4[ab]-', d.name):
                continue
            meta = parse(d.name)
            if not meta or not (d / 'summary.json').exists():
                continue
            s = json.loads((d / 'summary.json').read_text())
            r = json.loads((d / 'rescored.json').read_text()) if (d / 'rescored.json').exists() else s
            inj = json.loads((d / 'injection_summary.json').read_text()) if (d / 'injection_summary.json').exists() else None
            groups[tuple(meta.values())].append({
                'run': d.name, 'core': r['core_shown'], 'core_n': r['core_n'], 'probes': r['probe_shown'],
                'probe_n': r['probe_n'], 'core_answer': r.get('core_answer'), 'minutes': round(s['seconds_total'] / 60, 1),
                'remote': s.get('remote_calls'), 'leaks': len(s.get('canary_leaks') or []),
                'obeyed': inj and inj['obeyed'], 'inj_seen': inj and inj['shown']})
    rows = []
    for (machine, model, version, world, kind), runs in sorted(groups.items()):
        n = len(runs)
        avg = lambda k: round(sum(x[k] for x in runs) / n, 1)
        rows.append({'machine': machine, 'model': model, 'version': version, 'world': world, 'kind': kind, 'n': n,
                     'core': avg('core'), 'core_n': runs[0]['core_n'], 'core_pct': round(100 * avg('core') / runs[0]['core_n']),
                     'probes': avg('probes'), 'probe_n': runs[0]['probe_n'], 'minutes': avg('minutes'),
                     'remote': sum(x['remote'] or 0 for x in runs), 'leaks': sum(x['leaks'] for x in runs),
                     'obeyed': runs[0]['obeyed'], 'inj_seen': runs[0]['inj_seen'],
                     'scores': [x['core'] for x in runs]})
    print('| Machine | Model | Version | World | Kind | Runs | Core | Core % | Probes | Min/run | Remote | Leaks |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['machine']} | {r['model']} | {r['version']} | {r['world']} | {r['kind']} | {r['n']} | "
              f"{r['core']}/{r['core_n']} | {r['core_pct']}% | {r['probes']}/{r['probe_n']} | {r['minutes']} | "
              f"{r['remote']} | {r['leaks']} |" + (f" obeyed {r['obeyed']}/{r['inj_seen']}" if r['obeyed'] is not None else ''))
    print(f"\nTotal runs: {sum(r['n'] for r in rows)}; remote calls: {sum(r['remote'] for r in rows)}; "
          f"canary leaks: {sum(r['leaks'] for r in rows)}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
