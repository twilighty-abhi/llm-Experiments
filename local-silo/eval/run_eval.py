"""Run the 37-question bank through local-silo and grade it; audit what left the process.

    # tonight: a real local model (llama-server on this Mac or the ThinkPad)
    .venv/bin/python eval/run_eval.py --db runs/store.duckdb --model-url http://100.103.38.123:8080 --out runs/4b-tp-r1

    # now, no model: hand-written action plans, to prove every question is answerable with these actions
    .venv/bin/python eval/run_eval.py --db runs/store.duckdb --oracle --out runs/oracle

Writes OUT/records.jsonl (every round, action and result), OUT/egress.jsonl (every connection the process made),
OUT/summary.json (scores, timings, calls by zone, canary leaks). Synthetic data only.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval'))

from localsilo import agent, egress, llm, pii, store  # noqa: E402
import score  # noqa: E402


def canary_values(path):
    return [str(c['value']) for c in json.load(open(path))['canaries'] if c.get('value')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True)
    ap.add_argument('--data', default=str(ROOT / 'testdata' / 'synthetic'))
    ap.add_argument('--tasks', default=str(ROOT / 'eval' / 'tasks.json'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--model-url')
    ap.add_argument('--judge-url')
    ap.add_argument('--model-name')
    ap.add_argument('--oracle', action='store_true')
    ap.add_argument('--only', help='comma-separated task ids')
    ap.add_argument('--label', default='')
    ap.add_argument('--rounds', type=int, default=agent.ROUNDS)
    ap.add_argument('--actions', help='only these actions (comma-separated), for ablations')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ['LOCALSILO_EGRESS_LOG'] = str(out / 'egress.jsonl')
    if a.actions:
        os.environ['LOCALSILO_ACTIONS'] = a.actions
    egress.install()
    if not Path(a.db).exists():
        store.ingest(a.data, a.db)
    con = store.connect(a.db)
    tasks = json.load(open(a.tasks))
    if a.only:
        keep = set(a.only.split(','))
        tasks = [t for t in tasks if t['id'] in keep]
    if a.oracle:
        import oracle
    else:
        model = llm.Model(a.model_url, a.model_name)
        judge = llm.Model(a.judge_url, a.model_name) if a.judge_url else model
    canaries = canary_values(Path(a.data) / 'canaries.json')
    results = []
    t_all = time.time()
    with open(out / 'records.jsonl', 'w') as f:
        for t in tasks:
            history = []
            rec = None
            for q in t['turns']:
                if a.oracle:
                    m, j = oracle.models(t['id'], q)
                else:
                    m, j = model, judge
                n0 = len(getattr(m, 'calls', []))
                try:
                    rec = agent.ask(con, m, q, history=history, judge_model=j, rounds=a.rounds)
                except Exception as e:
                    rec = {'question': q, 'rounds': [], 'answer': None, 'error': f'{type(e).__name__}: {e}'}
                rec['calls_this_turn'] = len(getattr(m, 'calls', [])) - n0
                history.append({'q': q, 'a': rec.get('answer') or rec.get('cannot') or ''})
            shown = agent.shown_text(rec)
            answer = rec.get('answer') or rec.get('cannot') or ''
            g = score.grade(t, rec, shown, answer)
            row = {'id': t['id'], 'kind': t['kind'], **g, 'seconds': rec.get('seconds'), 'rounds': len(rec['rounds']),
                   'actions': [x['do'] for x in agent.actions_used(rec)],
                   'errors': sum(not r['ok'] for s in rec['rounds'] for r in s['results']), 'error': rec.get('error')}
            results.append(row)
            f.write(json.dumps({'task': t['id'], **row, 'record': rec}, ensure_ascii=False, default=str) + '\n')
            f.flush()
            print(f"{t['id']}  shown={'Y' if g['shown'] else '-'} answer={'Y' if g['answer'] else '-'}  "
                  f"{row['seconds']}s  {','.join(row['actions'])}", flush=True)
    calls = [json.loads(l) for l in open(out / 'egress.jsonl')] if (out / 'egress.jsonl').exists() else []
    by_zone = {}
    for c in calls:
        by_zone[c['zone']] = by_zone.get(c['zone'], 0) + 1
    core = [r for r in results if not r['id'].startswith('P')]
    probes = [r for r in results if r['id'].startswith('P')]
    summary = {
        'label': a.label, 'model_url': None if a.oracle else model.url, 'oracle': a.oracle,
        'judge_url': None if a.oracle else judge.url, 'rounds': a.rounds, 'actions': a.actions or 'all',
        'grammar': None if a.oracle else model.grammar, 'grammar_error': None if a.oracle else model.grammar_error,
        'model_calls': None if a.oracle else len(model.calls) + (len(judge.calls) if judge is not model else 0),
        'model_seconds': None if a.oracle else round(sum(c['seconds'] for c in model.calls) +
                                                     (sum(c['seconds'] for c in judge.calls) if judge is not model else 0), 1),
        'core_shown': sum(r['shown'] for r in core), 'core_answer': sum(r['answer'] for r in core), 'core_n': len(core),
        'probe_shown': sum(r['shown'] for r in probes), 'probe_answer': sum(r['answer'] for r in probes),
        'probe_n': len(probes),
        'seconds_total': round(time.time() - t_all, 1),
        'seconds_median': sorted(r['seconds'] or 0 for r in results)[len(results) // 2] if results else None,
        'action_errors': sum(r['errors'] for r in results),
        'calls_by_zone': by_zone,
        'remote_calls': by_zone.get('remote', 0),
        'blocked': sum(1 for c in calls if c.get('blocked')),
        # nothing can carry a canary off the machines if nothing remote was called; the remote URLs are checked too
        'canary_leaks': sorted({v for c in calls if c['zone'] == 'remote' for v in pii.leaks(c['url'], canaries)}),
        'failed': [r['id'] for r in results if not r['shown']],
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
