"""Run a world's oracle plans through local-silo and grade them: proof that every question in the world's tasks.json
can be answered with the typed actions, and that the computed answers match what the store holds. No model.

    .venv/bin/python eval/worlds/check_oracle.py testdata/worlds/w2 testdata/worlds/w3
    .venv/bin/python eval/worlds/check_oracle.py --eval --train 3     # w2, w3 and the first 3 training worlds

Each world is ingested into runs/worlds/<name>.duckdb (rebuilt every time) and graded with eval/score.py, the same
loop as eval/run_eval.py --oracle. Exit code 1 if any task fails. Writes runs/worlds/<name>-oracle.json.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval'))

from localsilo import agent, egress, store  # noqa: E402
import score  # noqa: E402


def load_module(path):
    spec = importlib.util.spec_from_file_location(f'oracle_{Path(path).parent.name}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_world(world, db=None, quiet=False):
    world = Path(world)
    db = Path(db or ROOT / 'runs' / 'worlds' / f'{world.name}.duckdb')
    db.parent.mkdir(parents=True, exist_ok=True)
    store.ingest(world, db)
    con = store.connect(db)
    oracle = load_module(world / 'oracle_plans.py')
    tasks = json.loads((world / 'tasks.json').read_text())
    rows = []
    for t in tasks:
        history, rec = [], None
        for qn in t['turns']:
            m, j = oracle.models(t['id'], qn)
            try:
                rec = agent.ask(con, m, qn, history=history, judge_model=j)
            except Exception as e:
                rec = {'question': qn, 'rounds': [], 'answer': None, 'error': f'{type(e).__name__}: {e}'}
            history.append({'q': qn, 'a': rec.get('answer') or rec.get('cannot') or ''})
        shown = agent.shown_text(rec)
        g = score.grade(t, rec, shown, rec.get('answer') or rec.get('cannot') or '')
        errs = [r['text'] for s in rec['rounds'] for r in s['results'] if not r['ok']]
        rows.append({'id': t['id'], **g, 'errors': errs, 'error': rec.get('error')})
        if not quiet and not (g['shown'] and g['answer']):
            print(f"  {world.name} {t['id']} FAIL shown={g['shown']} answer={g['answer']} {errs or rec.get('error') or ''}")
            print('   ', shown[:600].replace('\n', '\n    '))
    con.close()
    ok = sum(r['shown'] and r['answer'] for r in rows)
    out = {'world': world.name, 'tasks': len(rows), 'pass': ok, 'failed': [r['id'] for r in rows if not (r['shown'] and r['answer'])],
           'shown': sum(r['shown'] for r in rows), 'answer': sum(r['answer'] for r in rows)}
    (db.parent / f'{world.name}-oracle.json').write_text(json.dumps({**out, 'rows': rows}, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('worlds', nargs='*')
    ap.add_argument('--eval', action='store_true', help='testdata/worlds/w2 and w3')
    ap.add_argument('--train', type=int, default=0, help='also the first N training worlds')
    ap.add_argument('--all-train', action='store_true')
    a = ap.parse_args()
    worlds = [Path(w) for w in a.worlds]
    base = ROOT / 'testdata' / 'worlds'
    if a.eval:
        worlds += [base / 'w2', base / 'w3']
    train = sorted((base / 'train').glob('w*'), key=lambda p: int(p.name[1:])) if (base / 'train').exists() else []
    worlds += train if a.all_train else train[:a.train]
    egress.install()   # same as run_eval: nothing may leave
    bad = 0
    for w in worlds:
        r = check_world(w)
        print(f"{r['world']}: {r['pass']}/{r['tasks']}  (shown {r['shown']}, answer {r['answer']})"
              + (f"  failed: {', '.join(r['failed'])}" if r['failed'] else ''))
        bad += len(r['failed'])
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
