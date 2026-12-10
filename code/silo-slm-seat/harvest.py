"""Training data for the 9B's seat, from worlds the benchmark never uses.

  questions : Claude Opus reads a training world's menu (what the mapper sees) and writes realistic requests.
  teach     : Claude Sonnet sits in the 9B's seat and answers them through the real `idli ask`; every mapper call
              (system prompt, user message, returned plan) is captured with the run's outcome.
  build     : keep plans that ran cleanly -> fewshot_library.jsonl ({q, plan}) and sft.jsonl (chat messages for LoRA).

    core/.venv/bin/python benchmarks/slm_seat/harvest.py questions --worlds 1,2,3,4 --n 80
    core/.venv/bin/python benchmarks/slm_seat/harvest.py teach --worlds 1,2,3,4
    core/.venv/bin/python benchmarks/slm_seat/harvest.py build
"""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'core'
TRAIN = HERE / 'train'
TRAIN.mkdir(exist_ok=True)
SBX = Path(os.path.expanduser('~/idli-sbx'))
PORT = 8391


def anthropic(model, system, user, max_tokens=8000):
    key = next(l.split('=', 1)[1].strip().strip('\'"') for l in open(os.path.expanduser('~/.hermes/.env'))
               if l.startswith('ANTHROPIC_API_KEY='))
    body = {'model': model, 'max_tokens': max_tokens, 'system': system, 'messages': [{'role': 'user', 'content': user}]}
    for attempt in range(5):
        try:
            r = urllib.request.urlopen(urllib.request.Request('https://api.anthropic.com/v1/messages', json.dumps(body).encode(),
                                       {'Content-Type': 'application/json', 'x-api-key': key, 'anthropic-version': '2023-06-01'}),
                                       timeout=600)
            return ''.join(b.get('text', '') for b in json.load(r)['content'] if b['type'] == 'text')
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 529):
                time.sleep(10 * (attempt + 1))
                continue
            raise


def world_env(w):
    sbx = SBX / f'train-w{w}'
    me = json.load(open(sbx / 'world.json'))['me']
    return sbx, me


QSYS = """You write realistic requests that staff at a small Indian NGO would type to their private assistant, which can
read their synced email, calendar, Drive files and spreadsheets (the menu below is exactly what it can see).
Write short, natural requests in the staff member's own words (some terse, some chatty, a few with typos or
Hinglish), about THIS person's data: use names, folders, sheets, topics and values that really appear in the menu."""

QUSER = """Menu the assistant sees:
{menu}

Write {n} requests as a JSON list of objects: {{"turns": ["first request", "optional follow-up"], "kind": "<kind>"}}.
Mix of kinds (roughly): 30% lookup (counts, lists, filters on fields, top-N, by-group breakdowns, date phrases like
yesterday / last week / next monday / this month / 7d), 12% search or summarise documents and emails on a topic,
8% file facts (owner, folder, kind, size), 15% spreadsheet questions (count rows matching a value, most common value,
show a sheet's columns, a total), 8% joins between a sheet of people (donors, partners, contacts) and email,
8% judgement (a category the person has in mind that no field captures: needs a reply, urgent, complaints...),
7% follow-ups (two turns: the second narrows or asks about the first answer), 4% drafting a reply (preview),
4% impossible here (send, delete, book, another app like Slack or Tally, or data that isn't synced), 4% greetings
or "what can you do". Reply with the JSON list only."""

QUSER_FOCUS = """Menu the assistant sees:
{menu}

Write {n} requests as a JSON list of objects: {{"turns": ["first request", "optional follow-up"], "kind": "<kind>"}}.
Mix of kinds (roughly): 25% spreadsheet questions (count rows matching a value, most common value, totals, show a
sheet; note some sheets have a title row so their real header is the first data row and there may be SUBTOTAL or
TOTAL rows), 15% lookup on mail/calendar/files with fields and date phrases, 10% drafting a reply to a specific
email (preview only), 10% impossible here (send/forward/delete/book/pay, another app like Slack, Tally, WhatsApp
when it isn't synced, or data that isn't in the menu), 10% follow-ups (two turns: the second narrows or asks about
the first answer), 10% judgement (a category the person has in mind that no field captures), 8% joins between a
sheet of people and email, 7% search or summarise documents on a topic, 5% greetings or "what can you do".
Reply with the JSON list only."""


def cmd_questions(a):
    sys.path.insert(0, str(CORE))
    os.chdir(CORE)
    bank = [q for t in json.load(open(HERE / 'tasks_slm_seat.json')) for q in t['turns']]
    tok = lambda s: set(re.findall(r'[a-z0-9]+', s.lower()))
    for w in a.worlds.split(','):
        sbx, me = world_env(w)
        out = subprocess.run([str(CORE / '.venv/bin/python'), '-c',
                              'import os,sys; from lib import recstore as rs, idlicli; '
                              'print(idlicli.menu(rs.connect(os.environ["IDLI_SANDBOX"])))'],
                             capture_output=True, text=True, cwd=CORE,
                             env={**os.environ, 'IDLI_SANDBOX': str(sbx), 'IDLI_GOOGLE_ACCOUNT': me})
        menu = out.stdout
        txt = anthropic('claude-opus-5-5', QSYS, (QUSER_FOCUS if a.focus else QUSER).format(menu=menu, n=a.n), max_tokens=16000)
        items = json.loads(re.search(r'\[.*\]', txt, re.S).group(0))
        keep = []
        for it in items:  # never near-copies of benchmark questions
            if any(len(tok(q) & tok(b)) / (len(tok(q) | tok(b)) or 1) > 0.5 for q in it['turns'] for b in bank):
                continue
            keep.append(it)
        json.dump({'world': w, 'menu': menu, 'items': keep}, open(TRAIN / f'questions_w{w}.json', 'w'), indent=1)
        print(f'world {w}: {len(items)} written, {len(keep)} kept', flush=True)


def cmd_teach(a):
    """Runs in core's venv. Sonnet serves both the seat and the judge on PORT (via IDLI_9B_URL)."""
    log = TRAIN / 'teacher_calls.jsonl'
    proxy = subprocess.Popen([sys.executable, str(HERE / 'model_proxy.py'), '--port', str(PORT), '--backend',
                              f'anthropic:{a.teacher}', '--log', str(log)], stdout=subprocess.DEVNULL,
                             stderr=open(str(log) + '.err', 'a'))
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models', timeout=2)
                break
            except Exception:
                time.sleep(1)
        procs = [subprocess.Popen([sys.executable, __file__, '_teach_world', '--world', w, '--teacher', a.teacher])
                 for w in a.worlds.split(',')]  # worlds in parallel: each has its own store
        for p in procs:
            p.wait()
    finally:
        proxy.terminate()


def cmd_teach_world(a):
    import shutil
    sbx0, me = world_env(a.world)
    sbx = SBX / f'teach-w{a.world}'
    if sbx.exists():
        shutil.rmtree(sbx)
    shutil.copytree(sbx0, sbx)
    os.environ.update(IDLI_SANDBOX=str(sbx), IDLI_GOOGLE_ACCOUNT=me, IDLI_9B_URL=f'http://127.0.0.1:{PORT}',
                      IDLI_HOME=str(sbx / 'no-home'))
    sys.path.insert(0, str(CORE))
    os.chdir(CORE)
    from lib import recstore as rs, idlicli
    con = rs.connect(str(sbx))
    idlicli.use_models('nine_compressed', 'nine')
    qs = json.load(open(TRAIN / f'questions_w{a.world}.json'))['items']
    out = open(TRAIN / f'teacher_w{a.world}.jsonl', 'a')
    for i, it in enumerate(qs):
        hist = []
        for j, q in enumerate(it['turns']):
            idlicli.MAPPER_CALLS.clear()
            try:
                rec = idlicli.ask(con, q, hist, 'nine_compressed', data_dir=str(sbx), show_commands=False)
                if rec.get('pending'):
                    idlicli.CONFIRM = lambda c: True
                    calls = list(idlicli.MAPPER_CALLS)
                    rec = idlicli.ask(con, q, hist, 'nine_compressed', data_dir=str(sbx), resume=rec['pending'], show_commands=False)
                    idlicli.CONFIRM = None
                    idlicli.MAPPER_CALLS[:0] = calls
            except Exception as e:
                rec = {'crash': f'{type(e).__name__}: {e}', 'commands': []}
            row = {'world': a.world, 'item': i, 'turn': j, 'kind': it.get('kind'), 'q': q, 'system': idlicli.grammar(),
                   'calls': [{k: c.get(k) for k in ('kind', 'sent', 'returned')} for c in idlicli.MAPPER_CALLS],
                   'commands': rec.get('commands'), 'needs': rec.get('needs'), 'errors': rec.get('errors'),
                   'repaired': bool(rec.get('repaired')), 'crash': rec.get('crash'),
                   'shown_head': (rec.get('shown') or '')[:600], 'words': rec.get('words')}
            out.write(json.dumps(row, default=str) + '\n')
            out.flush()
            hist.append({k: rec.get(k) for k in ('q', 'commands', 'shown', 'reply', 'clarify_recipient')})
        print(f'w{a.world} {i + 1}/{len(qs)}', flush=True)


GOOD_NEEDS = {'new_write_action', 'new_connector', 'not_in_data', 'clarify'}


def usable(r):
    if r.get('crash') or r.get('errors'):
        return False
    if not r.get('commands'):
        return r.get('needs') in GOOD_NEEDS
    return 'That step failed' not in (r.get('shown_head') or '')


def cmd_build(a):
    rows = [json.loads(l) for f in sorted(TRAIN.glob('teacher_w*.jsonl')) for l in open(f)]
    lib, sft, dropped = [], [], 0
    for r in rows:
        if not usable(r):
            dropped += 1
            continue
        calls = r['calls']
        firsts = [c for c in calls if c['kind'] == 'first']
        repairs = [c for c in calls if c['kind'] == 'repair']
        if firsts:
            target = repairs[-1]['returned'] if repairs else firsts[0]['returned']  # the plan that worked
            if r['turn'] == 0:
                lib.append({'q': r['q'], 'plan': target, 'world': r['world']})
            sft.append({'messages': [{'role': 'system', 'content': r['system']}, {'role': 'user', 'content': firsts[0]['sent']},
                                     {'role': 'assistant', 'content': json.dumps(target, ensure_ascii=False)}]})
        for c in calls:
            if c['kind'] == 'continue':
                sft.append({'messages': [{'role': 'system', 'content': r['system']}, {'role': 'user', 'content': c['sent']},
                                         {'role': 'assistant', 'content': json.dumps(c['returned'], ensure_ascii=False)}]})
    with open(TRAIN / 'fewshot_library.jsonl', 'w') as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + '\n' for e in lib)
    with open(TRAIN / 'sft.jsonl', 'w') as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + '\n' for e in sft)
    print(f'{len(rows)} teacher turns, {dropped} dropped, {len(lib)} library examples, {len(sft)} training pairs')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['questions', 'teach', '_teach_world', 'build'])
    ap.add_argument('--worlds', default='1,2,3,4')
    ap.add_argument('--world')
    ap.add_argument('--n', type=int, default=80)
    ap.add_argument('--teacher', default='claude-sonnet-5-5')
    ap.add_argument('--focus', action='store_true', help='question mix weighted to the 9B seat\'s weak spots')
    a = ap.parse_args()
    {'questions': cmd_questions, 'teach': cmd_teach, '_teach_world': cmd_teach_world, 'build': cmd_build}[a.cmd](a)
