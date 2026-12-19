"""Build LoRA training data: replay the oracle through the real agent loop and record every model call.

For each TRAINING world (testdata/worlds/train/w4 .. w20; never world 1, w2 or w3) this:
  1. ingests the world into a scratch DuckDB (localsilo.store.ingest);
  2. for each task (and a few template paraphrases of its question), runs localsilo.agent.ask with the world's
     oracle as the "model", behind a recorder that keeps the exact messages local-silo sent;
  3. writes one chat sample per model call: [system, user, assistant] where assistant is the JSON reply,
     key-ordered the way llama-server's JSON-schema grammar orders it, and validated against the same schema.

Round-1 samples teach the plan ({"actions": [...]} or {"cannot": ...}). Answer samples teach {"answer": ...}:
the oracle's own answer is a raw dump of the results, so the answer here is composed from the results by code and
kept only if it passes the task's grader (eval/score.py). A task whose oracle plan fails the grader on this world is
dropped whole. Judge and summarise calls (made through the judge model) are not trained.

    .venv/bin/python train/make_sft.py                          # every world under testdata/worlds/train/
    .venv/bin/python train/make_sft.py --worlds testdata/worlds/train/w4,testdata/worlds/train/w5 --aug 3
    .venv/bin/python train/make_sft.py --smoke --out train/scratch-smoke   # world 1, format check only: NOT for training
    .venv/bin/python train/make_sft.py --wide      # w4..w20 plus the --wide worlds w30..w37 -> train/data_wide

The default leaves out the --wide training worlds (world.json has "wide"), so train/data is built as before; --wide
adds them and writes to train/data_wide (never train/data). See eval/worlds/WIDE.md.

Writes OUT/train.jsonl, OUT/valid.jsonl (mlx_lm chat format: {"messages": [...]}), OUT/meta.jsonl (one line per
sample: world, task, variant, kind) and OUT/report.json. Synthetic data only; no model is called.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval'))

import jsonschema  # noqa: E402

from localsilo import actions, agent, egress, store  # noqa: E402
import score  # noqa: E402

FORBIDDEN = ('synthetic', 'w1', 'w2', 'w3', 'world1', 'world2', 'world3')  # eval worlds: never train on them
NEEDS_TEXT = {
    'cannot_act': "I can't do that: I can only read your data and draft emails. I cannot send, delete or change "
                  "anything.",
    'new_connector': "I can't answer that: it isn't in your local data. I only have your mail, calendar, Drive "
                     "files and spreadsheets.",
    'not_in_data': "Your mail, calendar, files and spreadsheets don't hold that information.",
    'clarify': 'Could you say a bit more about what you mean?',
}


# ---------------------------------------------------------------- worlds
def is_wide(world):
    w = world / 'world.json'
    return w.exists() and 'wide' in json.loads(w.read_text())


def find_worlds(spec, wide=False):
    if spec:
        dirs = [Path(p) for p in spec.split(',')]
    else:   # the --wide worlds only when asked for, so the default build (train/data) stays what it was
        dirs = [d for d in sorted((ROOT / 'testdata' / 'worlds' / 'train').glob('*'), key=_natural)
                if wide or not is_wide(d)]
    return [d.resolve() for d in dirs if (d / 'tasks.json').exists()]


def _natural(p):
    return [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', p.name)]


def data_dir(world):
    for d in (world / 'data', world / 'store', world):
        if (d / 'mail.jsonl').exists() or (d / 'meta.json').exists():
            return d
    raise SystemExit(f'{world}: no data folder (mail.jsonl / meta.json) found')


def load_oracle(world, name=None):
    cands = [world / name] if name else [world / n for n in ('oracle.py', 'oracle_plans.py', 'plans.py')]
    cands += sorted(world.glob('*.py'))
    for p in cands:
        if p.exists() and re.search(r'^def models\(', p.read_text(), re.M):
            spec = importlib.util.spec_from_file_location(f'oracle_{world.name}', p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit(f'{world}: no oracle module with models(task_id, question)')


# ---------------------------------------------------------------- recording and canonical JSON
class Recorder:
    """Wraps the oracle's scripted model; keeps (messages, schema, reply) for every call."""

    def __init__(self, inner):
        self.inner, self.log = inner, []
        self.url, self.name, self.calls = 'recorder://', 'recorder', []

    def json(self, messages, schema, max_tokens=700, temperature=0.0):
        reply = self.inner.json(messages, schema, max_tokens=max_tokens, temperature=temperature)
        if reply.get('actions'):  # run what a grammar-held model would have written, so results echo that order
            try:
                reply = canon(reply, schema)
            except ValueError:
                pass  # left as is; validation below drops the sample
        self.log.append({'messages': [dict(m) for m in messages], 'schema': schema, 'reply': reply})
        self.calls.append({'seconds': 0.0})
        return reply


def canon(value, schema):
    """Reorder object keys the way llama.cpp's json-schema-to-grammar forces them: required properties first, then
    optional ones, each group in the schema's property order. Picks the anyOf branch the value validates against."""
    if 'anyOf' in schema:
        for branch in schema['anyOf']:
            if jsonschema.Draft7Validator(branch).is_valid(value):
                return canon(value, branch)
        raise ValueError('no anyOf branch fits')
    if isinstance(value, dict) and 'properties' in schema:
        props, req = list(schema['properties']), set(schema.get('required', []))
        extra = [k for k in value if k not in props]
        if extra:
            raise ValueError(f'keys not in schema: {extra}')
        order = [k for k in props if k in req] + [k for k in props if k not in req]
        return {k: canon(value[k], schema['properties'][k]) for k in order if k in value}
    if isinstance(value, list) and isinstance(schema.get('items'), dict):
        return [canon(v, schema['items']) for v in value]
    return value


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False)


def kind_of(schema):
    keys = {k for b in schema.get('anyOf', [schema]) for k in b.get('properties', {})}
    if 'answer' not in keys:
        return 'plan'      # round 1: must act (or cannot)
    if 'actions' not in keys:
        return 'final'     # last round: must answer
    return 'answer'        # a middle round: act or answer


# ---------------------------------------------------------------- composed answers (no model)
def _table(text):
    lines = text.strip().split('\n')
    m = re.match(r'\((\S+) rows?', lines[-1]) if lines else None
    if not m:
        return None
    return lines[0], lines[1:-1], m.group(1)


def compose(results):
    """A plain answer that states the facts in the results. results: [{'action', 'ok', 'text'}]."""
    parts = []
    for r in results:
        a, text = r['action'], r['text'].strip()
        if not r['ok']:
            continue
        do = a.get('do')
        if do == 'help':
            parts.append(text)
        elif do == 'draft_mail':
            body = text.split('\n', 1)[1] if '\n' in text else text
            parts.append('Here is a draft (not sent; you can send it yourself):\n' + body.strip())
        elif text.startswith('count = '):
            parts.append(f'The count is {text.split("=", 1)[1].strip()}.')
        elif do == 'look':
            head, *cols = text.split('\n')
            names = [re.match(r'- (.+?) \(', c).group(1) for c in cols if re.match(r'- (.+?) \(', c)]
            parts.append(head + '\nColumns: ' + ', '.join(names) + '.')
        elif do in ('read', 'summarise'):
            parts.append(text[:1500] + ('…' if len(text) > 1500 else ''))
        elif do == 'search':
            if text.startswith('no matches'):
                parts.append('I found no matches.')
            else:
                hits = text.split('\n')
                parts.append(f'Matches {hits[-1].strip("()")}:\n' + '\n'.join('- ' + h for h in hits[:-1][:15]))
        elif do == 'judge':
            first, rest = text.split('\n', 1) if '\n' in text else (text, '')
            t = _table(rest)
            n_yes = re.search(r'(\d+) answered yes', first)
            n_yes = int(n_yes.group(1)) if n_yes else 0
            if not t or not n_yes:
                parts.append('None of them match.')
            else:
                parts.append(f'{n_yes} match ({t[0]}):\n' + '\n'.join('- ' + row for row in t[1]))
        else:
            t = _table(text)
            if not t:
                parts.append(text[:1500])
                continue
            head, rows, n = t
            if not rows:
                parts.append('I found nothing that matches.')
            elif a.get('group_by'):
                parts.append(f'By {a["group_by"]}, most first:\n' +
                             '\n'.join('- ' + re.sub(r' \| (\d+)$', r': \1', row) for row in rows))
            else:
                more = f' (showing the first {len(rows)})' if str(n) != str(len(rows)) else ''
                parts.append(f'{n} found{more} ({head}):\n' + '\n'.join('- ' + row for row in rows))
    return '\n\n'.join(parts) or 'I found nothing that matches.'


# ---------------------------------------------------------------- paraphrase (templates only)
ASKING = re.compile(r"^(who|whom|whose|what|what's|which|when|where|why|how|is|are|was|were|do|does|did|can|"
                    r"could|will|have|has|any)\b", re.I)
Q_PREFIX = ['', '', 'Can you tell me {q}', 'Please tell me {q}', 'Quick question: {q}', 'Hey, {q}',
            'Could you check {q}', 'I need to know {q}']
VERB = re.compile(r'^(show|list|find|draft|send|summari[sz]e|read|give|look|check|count|write|email|reply|delete|'
                  r'open|search|get|make|create|cancel|book|forward|tell)\b', re.I)
DO_PREFIX = ['', '', 'Please {q}', 'Could you {q}', 'Hey, {q}', 'Can you {q}']
PLEASE = ['', '', '', ' please']
THANKS = ['', '', ' Thanks.', ' Thank you.', ' Thanks!']
SWAPS = [(r'\bshow me\b', ['list', 'give me', 'find']), (r'\bemails\b', ['mails', 'e-mails']),
         (r'\bspreadsheet\b', ['sheet']), (r'\bI got\b', ['I received']), (r'\bdid I get\b', ['did I receive'])]


def paraphrase(q, rng):
    """Same meaning, other surface: a polite prefix, 'please', 'thanks', case, '?', a few safe word swaps. Never
    drops or changes a content word (dates, names, 'only' stay)."""
    s = q.strip()
    for pat, alts in SWAPS:
        if re.search(pat, s, re.I) and rng.random() < 0.5:
            s = re.sub(pat, rng.choice(alts), s, count=1, flags=re.I)
    mark = s.endswith('?')
    core = s.rstrip('?.! ')
    asking = bool(ASKING.match(core))
    pre = rng.choice(Q_PREFIX if asking else DO_PREFIX if VERB.match(core) else [''])
    if pre:
        lower_first = core[:1].lower() + core[1:] if not re.match(r'^[A-Z][a-z]*[A-Z]|^I\b', core) else core
        core = pre.format(q=lower_first)
    if 'Please' not in pre:
        core += rng.choice(PLEASE)
    r = rng.random()
    if r < 0.2:
        core = core.lower()
    elif r < 0.6:
        core = core[0].upper() + core[1:]
    end = '?' if (mark or (asking and pre.startswith(('Can', 'Could')))) and rng.random() < 0.85 else ''
    if not end and pre.startswith(('Can', 'Could')) and rng.random() < 0.7:
        end = '?'
    thanks = rng.choice(THANKS)
    if thanks and not end:
        end = '.'
    return core + end + thanks


def variants(task, n, seed):
    rng = random.Random(f'{seed}:{task["id"]}')
    out, seen = [list(task['turns'])], {tuple(task['turns'])}
    for _ in range(n * 4):
        if len(out) > n:
            break
        v = [paraphrase(q, rng) for q in task['turns']]
        if tuple(v) not in seen:
            seen.add(tuple(v))
            out.append(v)
    return out


# ---------------------------------------------------------------- one task
def run_task(con, oracle, task, turns, cat_cache):
    """Replay one task (one paraphrase). Returns (samples, verdict) where verdict is the grader's result."""
    samples, history, rec, rec_log = [], [], None, None
    for orig_q, q in zip(task['turns'], turns):
        m, j = oracle.models(task['id'], orig_q)   # the plan is chosen by the original wording
        rm = Recorder(m)
        rec = agent.ask(con, rm, q, history=history, judge_model=j)
        rec_log = rm.log
        results = [r for s in rec['rounds'] for r in s['results']]
        composed = None
        for call in rm.log:
            k = kind_of(call['schema'])
            reply = call['reply']
            if 'answer' in reply and not reply.get('actions'):
                composed = compose(results)
                reply = {'answer': composed}
            elif reply.get('cannot'):
                reply = {'cannot': NEEDS_TEXT.get(reply.get('needs'), reply['cannot']), 'needs': reply.get('needs')}
            try:
                jsonschema.validate(reply, call['schema'])
                reply = canon(reply, call['schema'])
            except (jsonschema.ValidationError, ValueError) as e:
                samples.append({'drop': f'schema: {e}'[:200], 'kind': k})
                continue
            samples.append({'kind': k, 'last_turn': orig_q is task['turns'][-1],
                            'messages': call['messages'] + [{'role': 'assistant', 'content': dumps(reply)}]})
        history.append({'q': q, 'a': composed or rec.get('cannot') or rec.get('answer') or ''})
    shown = agent.shown_text(rec)
    ok_shown = score.check(task['check'], shown, rec)            # the oracle plan is right on this world
    final_answer = next((json.loads(s['messages'][-1]['content']).get('answer') for s in reversed(samples)
                         if 'messages' in s and s['kind'] != 'plan'), None)
    ans_text = final_answer or rec.get('cannot') or ''
    ok_answer = score.check(task['check'], ans_text, rec)        # the composed answer states it
    return samples, {'shown': ok_shown, 'answer': ok_answer, 'rounds': len(rec_log or [])}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worlds', help='comma-separated world folders (default: testdata/worlds/train/*)')
    ap.add_argument('--oracle-file', help='oracle module file name inside each world (default: auto)')
    ap.add_argument('--out', help='default train/data, or train/data_wide with --wide')
    ap.add_argument('--wide', action='store_true', help='also the --wide training worlds (w30..w37: body, document, '
                                                        'cross-source and unfamiliar-sheet tasks); writes train/data_wide')
    ap.add_argument('--work', default=str(ROOT / 'train' / 'work'), help='scratch DuckDB files')
    ap.add_argument('--aug', type=int, default=3, help='paraphrases per task, besides the original')
    ap.add_argument('--valid-worlds', type=int, default=1, help='last N worlds go to valid.jsonl')
    ap.add_argument('--valid-frac', type=float, default=0.1, help='with one world: share of tasks for valid')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kinds', default='plan,answer,final',
                    help='which model calls to train: plan (round 1), answer (middle rounds), final (last round)')
    ap.add_argument('--smoke', action='store_true', help='world 1 (testdata/synthetic + eval/oracle.py), format '
                                                         'check only; output is marked NOT FOR TRAINING')
    a = ap.parse_args()
    if a.out is None:
        a.out = str(ROOT / 'train' / ('data_wide' if a.wide else 'data'))
    elif a.wide and Path(a.out).resolve() == (ROOT / 'train' / 'data').resolve():
        raise SystemExit('--wide never writes to train/data; use train/data_wide (the default) or another folder')
    egress.install()
    kinds = set(a.kinds.split(','))
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    if a.smoke:
        import oracle as w1_oracle
        worlds = [('world1-SMOKE', ROOT / 'testdata' / 'synthetic', ROOT / 'eval' / 'tasks.json', w1_oracle)]
        (out / 'NOT_FOR_TRAINING.txt').write_text('Built from world 1 (the eval world) as a format smoke test. '
                                                  'Never train on these files.\n')
    else:
        worlds = []
        for w in find_worlds(a.worlds, wide=a.wide):
            if w.name.lower() in FORBIDDEN or 'train' not in w.parts:
                raise SystemExit(f'{w}: not a training world (must be under testdata/worlds/train/, not w1-w3)')
            worlds.append((w.name, data_dir(w), w / 'tasks.json', load_oracle(w, a.oracle_file)))
        if not worlds:
            raise SystemExit('no training worlds found under testdata/worlds/train/ (use --smoke for a format test)')
    if (out / 'NOT_FOR_TRAINING.txt').exists() and not a.smoke:
        (out / 'NOT_FOR_TRAINING.txt').unlink()

    n_valid_worlds = a.valid_worlds if len(worlds) > a.valid_worlds else 0
    valid_names = {w[0] for w in worlds[len(worlds) - n_valid_worlds:]} if n_valid_worlds else set()
    rows = {'train': [], 'valid': []}
    report = {'worlds': {}, 'dropped': {}, 'smoke': a.smoke}
    seen = set()
    for name, src, tasks_path, oracle in worlds:
        db = work / f'{name}.duckdb'
        store.ingest(src, db)
        con = store.connect(db)
        tasks = json.load(open(tasks_path))
        by_hash = sorted(tasks, key=lambda t: hashlib.sha1(f'{name}:{t["id"]}'.encode()).hexdigest())
        valid_ids = {t['id'] for t in by_hash[:max(1, round(a.valid_frac * len(tasks)))]}
        wr = {'tasks': len(tasks), 'tasks_ok': 0, 'oracle_fail': [], 'answer_fail': [], 'samples': 0}
        for t in tasks:
            if n_valid_worlds:
                split = 'valid' if name in valid_names else 'train'
            else:
                split = 'valid' if t['id'] in valid_ids else 'train'
            first_ok = None
            for vi, turns in enumerate(variants(t, a.aug, a.seed)):
                try:
                    samples, verdict = run_task(con, oracle, t, turns, None)
                except Exception as e:  # an oracle that doesn't fit this world: drop the task, say so
                    wr['oracle_fail'].append(f'{t["id"]}: {type(e).__name__}: {e}'[:200])
                    break
                if vi == 0:
                    first_ok = verdict
                    if not verdict['shown']:
                        wr['oracle_fail'].append(t['id'])
                        break
                    if not verdict['answer']:
                        wr['answer_fail'].append(t['id'])
                for s in samples:
                    if 'drop' not in s and s['kind'] not in kinds:
                        continue
                    if 'drop' in s:
                        report['dropped'][s['drop']] = report['dropped'].get(s['drop'], 0) + 1
                        continue
                    # an answer the grader rejects is not trained (the plan before it still is)
                    if s['kind'] != 'plan' and s['last_turn'] and not verdict['answer']:
                        report['dropped']['answer fails grader'] = report['dropped'].get('answer fails grader', 0) + 1
                        continue
                    key = hashlib.sha1(dumps(s['messages']).encode()).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    rows[split].append(({'messages': s['messages']},
                                        {'world': name, 'task': t['id'], 'variant': vi, 'kind': s['kind'],
                                         'split': split}))
                    wr['samples'] += 1
            if first_ok and first_ok['shown']:
                wr['tasks_ok'] += 1
        con.close()
        report['worlds'][name] = wr
        print(f'{name}: {wr["tasks_ok"]}/{wr["tasks"]} tasks usable, {wr["samples"]} samples'
              + (f'; oracle fails: {wr["oracle_fail"]}' if wr['oracle_fail'] else '')
              + (f'; answer not graded ok: {wr["answer_fail"]}' if wr['answer_fail'] else ''), flush=True)

    rng = random.Random(a.seed)
    for split in rows:
        rng.shuffle(rows[split])
    with open(out / 'meta.jsonl', 'w') as fm:
        for split in ('train', 'valid'):
            with open(out / f'{split}.jsonl', 'w') as f:
                for sample, meta in rows[split]:
                    f.write(dumps(sample) + '\n')
                    fm.write(dumps(meta) + '\n')

    def stats(split):
        rs = rows[split]
        kinds = {}
        for _, m in rs:
            kinds[m['kind']] = kinds.get(m['kind'], 0) + 1
        chars = sorted(sum(len(x['content']) for x in s['messages']) for s, _ in rs) or [0]
        asst = sorted(len(s['messages'][-1]['content']) for s, _ in rs) or [0]
        pick = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
        return {'n': len(rs), 'by_kind': kinds,
                'chars_total': {'p50': pick(chars, .5), 'p95': pick(chars, .95), 'max': chars[-1]},
                'chars_assistant': {'p50': pick(asst, .5), 'p95': pick(asst, .95), 'max': asst[-1]},
                'approx_tokens_total_max': chars[-1] // 3}
    report['train'], report['valid'] = stats('train'), stats('valid')
    report['valid_worlds'] = sorted(valid_names)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ('train', 'valid', 'valid_worlds', 'dropped')}, indent=1))
    if a.smoke:
        print('\nSMOKE OUTPUT (world 1): format check only, NOT FOR TRAINING ->', out)


if __name__ == '__main__':
    main()
