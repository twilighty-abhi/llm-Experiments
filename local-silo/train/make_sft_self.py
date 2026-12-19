"""Build LoRA data v2: the base model's own graded-correct runs on TRAINING worlds, mixed with the oracle data.

Why: the first LoRA (lsft, 2026-12-13) was trained only on oracle plans and code-composed answers. It learned the
generator's question shapes and lost habits the base model had: look before sql, recover from an error, read a mail
body, answer with the one fact asked instead of dumping the rows. It scored 94% on generator worlds but 10/20 on
the injection bank (base 13-14).

This keeps every agent call (plan, middle and final rounds) of each task the base model got right ("shown" and
"answer" both pass) when it ran on a training world with LOCALSILO_TRACE set (see eval/night/runner.py jobs in
runs/n17). Judge and summarise calls are not trained. Then it adds a sample of the oracle data (train/data).

    .venv/bin/python train/make_sft_self.py --runs runs/n17 --oracle train/data --out train/data_self --oracle-n 2600

Synthetic data only: it refuses any run whose data folder is not under testdata/worlds/train/.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QLINE = re.compile(r'(?m)^Question: (.*)$')


def agent_call(schema):
    keys = {k for b in schema.get('anyOf', [schema]) for k in b.get('properties', {})}
    if not keys & {'actions', 'answer', 'cannot'}:
        return None  # judge / summarise
    if 'answer' not in keys:
        return 'plan'
    return 'final' if 'actions' not in keys else 'answer'


def clean(reply):
    txt = re.sub(r'^\s*<think>.*?</think>', '', reply, flags=re.S).strip()
    try:
        return json.dumps(json.loads(txt), ensure_ascii=False)  # key order kept (the grammar's order)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=str(ROOT / 'runs' / 'n17'), help='run folder(s), comma-separated')
    ap.add_argument('--match', default='', help='only trace names containing one of these (comma-separated)')
    ap.add_argument('--oracle', default=str(ROOT / 'train' / 'data'))
    ap.add_argument('--oracle-n', type=int, default=2600, help='oracle train samples to add (0 = none)')
    ap.add_argument('--oracle-kinds', default='plan,answer,final',
                    help='which oracle samples to add (meta.jsonl kind); "plan" leaves out the code-composed answers')
    ap.add_argument('--self-repeat', type=int, default=1, help='copies of each self sample')
    ap.add_argument('--wide-oracle', default='',
                    help='also add every oracle sample of the wide task families (B, D, X, U) from this make_sft.py '
                         '--wide output, e.g. train/data_wide (2026-12-20)')
    ap.add_argument('--valid-world', default='w20')
    ap.add_argument('--out', default=str(ROOT / 'train' / 'data_self'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-chars', type=int, default=10500,
                    help='drop samples longer than this (~3.5k tokens): past max_seq_length 4096 the reply is cut '
                         'off, which gave NaN loss on 2026-12-16')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {'train': [], 'valid': []}
    rep = {'runs': {}, 'skipped': {}}
    seen = set()

    pats = [x for x in a.match.split(',') if x]
    traces = [t for r in a.runs.split(',') for t in sorted((Path(r) / 'traces').glob('*.jsonl'))]
    for trace in traces:
        name, runs = trace.stem, trace.parent.parent
        if pats and not any(x in name for x in pats):
            continue
        rdirs = sorted(p for p in runs.glob(f'{name}-r*') if p.is_dir() and (p / 'records.jsonl').exists())
        if not rdirs:
            rep['skipped'][name] = 'no finished run'
            continue
        summ = json.loads((rdirs[0] / 'summary.json').read_text()) if (rdirs[0] / 'summary.json').exists() else {}
        m = re.search(r'train(w\d+)$', name)
        if not m:
            rep['skipped'][name] = 'not a training-world run'
            continue
        world = m.group(1)
        tasks = json.load(open(ROOT / 'testdata' / 'worlds' / 'train' / world / 'tasks.json'))
        q2task = {}
        for t in tasks:
            for q in t['turns']:
                q2task.setdefault(q, set()).add(t['id'])
        verdict = {}
        for l in open(rdirs[0] / 'records.jsonl'):
            r = json.loads(l)
            verdict[r['task']] = bool(r.get('shown') and r.get('answer'))
        split = 'valid' if world == a.valid_world else 'train'
        st = {'calls': 0, 'kept': 0, 'tasks_ok': sum(verdict.values()), 'tasks': len(verdict),
              'core': summ.get('core_shown'), 'by_kind': {}}
        for l in open(trace):
            c = json.loads(l)
            st['calls'] += 1
            kind = agent_call(c['schema'])
            if not kind:
                continue
            user = next((x['content'] for x in c['messages'] if x['role'] == 'user'), '')
            qs = QLINE.findall(user)
            ids = q2task.get(qs[-1].strip(), set()) if qs else set()
            if len(ids) != 1 or not verdict.get(next(iter(ids))):
                continue
            reply = clean(c['reply'])
            if not reply:
                continue
            msgs = [{'role': x['role'], 'content': x['content']} for x in c['messages']]
            msgs.append({'role': 'assistant', 'content': reply})
            key = hashlib.sha1(json.dumps(msgs).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            for _ in range(a.self_repeat if split == 'train' else 1):
                rows[split].append({'messages': msgs})
            st['kept'] += 1
            st['by_kind'][kind] = st['by_kind'].get(kind, 0) + 1
        rep['runs'][name] = st
        print(name, st, flush=True)

    rng = random.Random(a.seed)
    n_self = {k: len(v) for k, v in rows.items()}
    if a.oracle_n:
        kinds = set(a.oracle_kinds.split(','))
        meta = [json.loads(l) for l in open(Path(a.oracle) / 'meta.jsonl')]
        orc = [json.loads(l) for l in open(Path(a.oracle) / 'train.jsonl')]
        orc = [o for o, m in zip(orc, meta[:len(orc)]) if m['kind'] in kinds]
        rng.shuffle(orc)
        rows['train'] += orc[:a.oracle_n]
        ov = [json.loads(l) for l in open(Path(a.oracle) / 'valid.jsonl')]
        rng.shuffle(ov)
        rows['valid'] += ov[:max(20, len(rows['valid']))]
    if a.wide_oracle:
        wd = Path(a.wide_oracle)
        meta = [json.loads(l) for l in open(wd / 'meta.jsonl')]
        for split in ('train', 'valid'):
            ms = [m for m in meta if m['split'] == split]
            got = [o for o, m in zip((json.loads(l) for l in open(wd / f'{split}.jsonl')), ms) if m['task'][0] in 'BDXU']
            rows[split] += got
            rep[f'wide_{split}'] = len(got)
    long = lambda s: sum(len(m['content']) for m in s['messages']) > a.max_chars  # noqa: E731
    rep['dropped_long'] = {k: sum(map(long, v)) for k, v in rows.items()}
    rows = {k: [s for s in v if not long(s)] for k, v in rows.items()}
    for k in rows:
        rng.shuffle(rows[k])
        with open(out / f'{k}.jsonl', 'w') as f:
            for s in rows[k]:
                f.write(json.dumps(s, ensure_ascii=False) + '\n')
    rep['n_self'] = n_self
    rep['n_total'] = {k: len(v) for k, v in rows.items()}
    rep['oracle_n'] = a.oracle_n
    (out / 'report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('n_self', 'n_total', 'skipped')}, indent=1))


if __name__ == '__main__':
    main()
