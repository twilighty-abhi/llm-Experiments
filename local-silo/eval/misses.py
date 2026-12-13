"""Print every miss in a run: question, expected checks, actions per round, results (short), answer."""
import json, sys
tasks = {t['id']: t for t in json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'eval/tasks.json'))}
for l in open(sys.argv[1] + '/records.jsonl'):
    r = json.loads(l)
    if r['shown'] and r['answer']:
        continue
    t = tasks[r['task']]
    print(f"\n### {r['task']} shown={r['shown']} answer={r['answer']}  Q: {t['turns'][-1]}")
    print('   expect:', json.dumps({k: v for k, v in t.items() if k not in ('turns', 'id', 'kind')})[:260])
    for i, s in enumerate(r['record']['rounds']):
        rep = s.get('reply') or {}
        if 'actions' in rep:
            print(f'   r{i} act:', json.dumps(rep['actions'])[:330])
            for x in s.get('results', []):
                print(f"       -> ok={x['ok']}", (x.get('text') or x.get('error') or '')[:200].replace('\n', ' | '))
        else:
            print(f'   r{i} said:', json.dumps(rep)[:300])
