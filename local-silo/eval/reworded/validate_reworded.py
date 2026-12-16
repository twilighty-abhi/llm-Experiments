import json, re, pathlib
ROOT = pathlib.Path('/Users/abhi/Documents/Projects/llm-experiments/local-silo')
PAIRS = [('eval/tasks.json', 'eval/reworded/w1_tasks.json'),
         ('testdata/worlds/w2/tasks.json', 'eval/reworded/w2_tasks.json')]
KEEP = ['last week', 'this month', 'next monday', 'next week', 'last month', 'only', 'most', 'how many', 'unread',
        'right now', 'so far', 'in november']
bad = 0
for src, dst in PAIRS:
    a = json.loads((ROOT / src).read_text(encoding='utf-8'))
    b = json.loads((ROOT / dst).read_text(encoding='utf-8'))  # valid JSON or this raises
    assert [t['id'] for t in a] == [t['id'] for t in b], 'ids/order differ'
    for x, y in zip(a, b):
        assert list(x) == list(y), (x['id'], 'key set/order differs')
        for k in x:
            if k != 'turns':
                assert x[k] == y[k], (x['id'], k)
        assert len(x['turns']) == len(y['turns']), (x['id'], 'turn count')
        for o, r in zip(x['turns'], y['turns']):
            assert o.strip().lower() != r.strip().lower(), (x['id'], 'unchanged')
            lo, lr = o.lower(), r.lower()
            for w in KEEP:
                if re.search(rf'\b{w}\b', lo) and not re.search(rf'\b{w}\b', lr):
                    print('LOST time/constraint word', dst, x['id'], repr(w)); bad += 1
            # names, numbers, quoted values: capitalised or digit-bearing tokens past the first word
            for tok in re.findall(r"[\w\-:\"']+", o)[1:]:
                tok = tok.strip('"\'?')
                if tok and tok != 'I' and (tok[0].isupper() or any(c.isdigit() for c in tok)) and tok not in r:
                    print('LOST token', dst, x['id'], repr(tok)); bad += 1
    print(dst, 'tasks', len(b), 'turns', sum(len(t['turns']) for t in b))
print('OK' if not bad else f'{bad} problems')
