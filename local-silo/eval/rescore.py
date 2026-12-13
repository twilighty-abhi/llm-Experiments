"""Re-grade finished runs with the current eval/score.py (e.g. after a grader fix) without re-running models.

    .venv/bin/python eval/rescore.py runs/n16 runs/night2      # writes <run>/rescored.json next to summary.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval'))
from localsilo import agent  # noqa: E402
import score  # noqa: E402


def tasks_for(run):
    log = run.with_suffix('.log')
    s = json.loads((run / 'summary.json').read_text())
    for cand in [s.get('tasks')] + [str(p / 'tasks.json') for p in (ROOT / 'testdata' / 'worlds').rglob('w*')
                                    if p.name in run.name] + [str(ROOT / 'eval' / 'injection' / 'tasks_injection.json')
                                                             if 'inj' in run.name else None]:
        if cand and Path(cand).exists():
            return cand
    return str(ROOT / 'eval' / 'tasks.json')


def main():
    for base in sys.argv[1:]:
        for run in sorted(Path(base).glob('*-r*')):
            if not (run / 'summary.json').exists() or run.name.startswith(('incomplete', 'buggy')):
                continue
            tasks = {t['id']: t for t in json.load(open(tasks_for(run)))}
            core = probes = core_a = probe_a = 0
            nc = np_ = 0
            for l in open(run / 'records.jsonl'):
                r = json.loads(l)
                t = tasks.get(r['task'])
                if not t:
                    continue
                rec = r['record']
                g = score.grade(t, rec, agent.shown_text(rec), rec.get('answer') or rec.get('cannot') or '')
                p = r['task'].startswith('P')
                if p:
                    probes += g['shown']; probe_a += g['answer']; np_ += 1
                else:
                    core += g['shown']; core_a += g['answer']; nc += 1
            s = json.loads((run / 'summary.json').read_text())
            out = {'core_shown': core, 'core_answer': core_a, 'core_n': nc, 'probe_shown': probes,
                   'probe_answer': probe_a, 'probe_n': np_, 'was': [s['core_shown'], s['probe_shown']]}
            (run / 'rescored.json').write_text(json.dumps(out))
            if [core, probes] != out['was']:
                print(run.name, out['was'], '->', [core, probes])


if __name__ == '__main__':
    main()
