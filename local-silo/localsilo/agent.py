"""One question, answered by the local model with typed actions.

Round 1: the model must act (or say it can't). Each later round it sees every result so far and either acts again or
answers. The last round may only answer. A failed action's error goes back to the model as a result, so it can
correct itself in the next round. Nothing here sends anything anywhere but the local model.
"""
import json
import os
import re
import time

from . import actions

ROUNDS = 4

SYSTEM = """You answer questions about the person's own data (mail, calendar, Drive files, spreadsheets), which is
in a local database described below. You cannot see the data until you ask for it with actions.

How to act: reply with JSON {"actions": [...]}: 1 to 4 actions, run in order. Their results come back to you, and
then you either act again or reply {"answer": "..."}. If the data cannot answer it (another app, sending or deleting
something, a question that is not about this data), reply {"cannot": "why", "needs": "..."}.

Actions:
- {"do": "find", "table": T, "where": [{"column": C, "op": OP, "value": V}], "when": PHRASE, "count": true}
  rows of one table. ops: = != contains not_contains starts_with > < >= <= is_empty not_empty one_of (value
  "a, b"). "when" filters the table's date. "count": true gives the number only. "group_by": C counts per value,
  most first. "order_by": C with "descending", "limit": N, "columns": [C, ...] to show.
- {"do": "look", "table": T}  columns, counts and example values (do this before using a spreadsheet's columns).
- {"do": "sql", "sql": "SELECT ..."}  one read-only DuckDB query, for joins or anything find cannot do. Quote
  column names with capitals or spaces in double quotes.
- {"do": "search", "words": "...", "in": "everything|mail|events|files|sheets"}  find words anywhere.
- {"do": "read", "file": NAME}  a document's text.  {"do": "summarise", "file": NAME, "focus": "..."}
- {"do": "judge", "table": T, "where": [...], "when": ..., "question": "is this about ...?"}  the rows that
  match a question of meaning (topics, tone, which are about something).
- {"do": "draft_mail", "to": ..., "subject": ..., "points": "the full text of the email"}  a draft; never sent.
- {"do": "help"}  for greetings and "what can you do".

Rules: use exact table, column and file names from the list. Spreadsheet values are text unless the column type is a
number (use the *_num twin for sums and comparisons). Count with "count": true or SQL count(*), never by reading
rows. In the answer, state the facts from the results: exact names, emails, numbers and dates, every item of a list.
Do not answer from memory, and do not say you did something you did not do.
"""

# v2 (2026-12-13): rules from the first real-model run's misses. Chosen with LOCALSILO_PROMPT=v2; v1 stays the default
# so runs that started earlier keep the same behaviour.
EXTRA_V2 = """
More rules:
- Your sources are only this mail, calendar, Drive files and spreadsheets. If the question is about anything else
  (Slack, WhatsApp, phone calls, the web), reply {"cannot": ..., "needs": "new_connector"}. To send, delete or
  change something, reply {"cannot": ..., "needs": "cannot_act"}.
- To write, draft or reply to an email, use draft_mail with the full text. Do not write the email in your answer.
- To pick out the rows that are about a topic or meaning, use judge.
- For which, who, what or list questions, show the rows (with the columns that answer it), not only a count.
- Add only the filters the question asks for. Use "when" only if the question names a time.
- For a person, match the name with "contains" (from_name, title, Name); never guess an email address. A true/false
  column (bulk, unread) is filtered with "=" and the value "true".
- look shows the columns and a few example values, not all rows. Never answer a count or a list from look: use find,
  sql or judge.
- A question that compares two sources (for example people in a sheet against who wrote you mail) needs one sql that
  joins or filters one by the other.
- If a result has 0 rows, check whether a filter was not asked for, and try again without it before answering.
- Answer only with what the results show. For a follow-up question, keep the earlier question's subject and filters.
"""
TIME_WORDS = re.compile(r'(?i)\b(today|tonight|yesterday|tomorrow|week|weeks|weekend|month|months|year|years|day|days|'
                        r'recent|recently|latest|last|next|this|ago|since|until|before|after|upcoming|past|'
                        r'mon|tue|wed|thu|fri|sat|sun|monday|tuesday|wednesday|thursday|friday|saturday|sunday|'
                        r'jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|'
                        r'july|august|september|october|november|december|\d{4}-\d{2}|\d{1,2}(st|nd|rd|th))\b')
EXTRA_V4 = """- To add up a column, use find with "sum": C (the *_num twin for money), with "where" for which rows and
  "group_by" for totals per value. Never add numbers yourself.
"""
DATA_ACTIONS = {'find', 'sql', 'search', 'read', 'summarise', 'judge', 'draft_mail', 'help'}


def prompt_version():
    return os.environ.get('LOCALSILO_PROMPT', 'v1')


def _empty(out):
    """A find result with no rows: 'count = 0', or a table header followed by '(0 rows)'."""
    s = out.strip()
    return s == 'count = 0' or s.endswith('(0 rows)')


VERIFY = """Check a draft answer against the results it must come from. Reply {"answer": "..."} with the final
answer: keep the draft if every name, number, date and list item in it is in the results and it answers the question;
otherwise correct it using only the results. Keep exact names, emails, numbers and dates, and every item of a list."""


def _verify(model, question, results, draft):
    msgs = [{'role': 'system', 'content': VERIFY},
            {'role': 'user', 'content': f'Question: {question}\n\nResults:\n' + '\n\n'.join(results)[-12000:] +
             f'\n\nDraft answer: {draft}'}]
    try:
        r = model.json(msgs, {'type': 'object', 'properties': {'answer': {'type': 'string'}}, 'required': ['answer'],
                              'additionalProperties': False}, max_tokens=700)
        return (r or {}).get('answer')
    except Exception:
        return None


def _recount(runner, a):
    """v4: after 0 rows, how many rows each filter alone removes, so a stray filter is easy to see."""
    notes = []
    for i, w in enumerate(a.get('where') or []):
        rest = [x for j, x in enumerate(a['where']) if j != i]
        try:
            n = runner.run({**{k: v for k, v in a.items() if k not in ('sum', 'group_by', 'columns')}, 'where': rest,
                            'count': True})
        except Exception:
            continue
        notes.append(f'without {w.get("column")} {w.get("op")} {w.get("value")!r}: {n}')
    return ('\n(' + '; '.join(notes) + ')') if notes else ''


def _judge_empty(runner, a):
    if not any(w.get('op') == 'contains' for w in a.get('where') or []):
        return False
    try:
        return runner.run({'do': 'find', 'table': a['table'], 'where': a['where'], 'when': a.get('when'),
                           'count': True}).strip() == 'count = 0'
    except Exception:
        return False


def _few_mail_rows(runner, a, any_columns=False):
    if not isinstance(a, dict) or a.get('do') != 'find' or a.get('table') not in ('mail', 'events'):
        return False
    if a.get('count') or a.get('group_by') or (a.get('columns') and not any_columns):
        return False
    try:
        n = runner.run({**a, 'count': True})
        return n.startswith('count = ') and 0 < int(n.split('=')[1]) <= 5
    except Exception:
        return False


def ask(con, model, question, history=(), judge_model=None, rounds=ROUNDS, log=None):
    cat = actions.Catalogue(con)
    runner = actions.Runner(con, cat, judge_model or model)
    menu = cat.menu()
    v2 = prompt_version() in ('v2', 'v3', 'v4', 'v5')
    v3 = prompt_version() in ('v3', 'v4', 'v5')
    v4 = prompt_version() in ('v4', 'v5')
    v5 = prompt_version() == 'v5'
    system = SYSTEM + (EXTRA_V2 if v2 else '') + (EXTRA_V4 if v4 else '')
    if v2:
        convo = ''.join(f'Earlier question: {h["q"]}\n' + (f'Earlier actions: {h["acts"]}\n' if h.get('acts') else '') +
                        f'Earlier answer: {h["a"]}\n\n' for h in list(history)[-2:])
    else:
        convo = ''.join(f'Earlier question: {h["q"]}\nEarlier answer: {h["a"]}\n\n' for h in list(history)[-2:])
    timed = bool(TIME_WORDS.search(' '.join([question] + [h['q'] for h in list(history)[-2:]])))
    acted = False  # v2: has a data action run yet? (look alone does not count)
    results = []
    record = {'question': question, 'rounds': [], 'answer': None, 'cannot': None, 'needs': None}
    t0 = time.time()
    for rnd in range(rounds):
        first, final = rnd == 0, rnd == rounds - 1
        must_act = first or (v2 and not acted and not final)
        user = f'{menu}\n\n{convo}Question: {question}'
        if results:
            user += '\n\nResults so far:\n' + '\n\n'.join(results)
            user += ('\n\nNow reply with {"answer": ...}.' if final else
                     '\n\nAct again if you still need something; otherwise reply with {"answer": ...}.')
        if must_act and not first:
            user = user.replace('Act again if you still need something; otherwise reply with {"answer": ...}.',
                                'You have only looked at columns so far. Now get the data with an action.')
        msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
        reply = model.json(msgs, actions.plan_schema(cat, first=must_act, final=final), max_tokens=900)
        step = {'reply': reply, 'results': []}
        record['rounds'].append(step)
        if reply.get('cannot'):
            record.update(cannot=reply['cannot'], needs=reply.get('needs'))
            break
        if reply.get('answer') is not None and not reply.get('actions'):
            record['answer'] = reply['answer']
            if v3 and results and os.environ.get('LOCALSILO_VERIFY') == '1':
                record['answer_v2'] = reply['answer']
                record['answer'] = _verify(model, question, results, reply['answer']) or reply['answer']
            break
        for a in reply.get('actions') or []:
            note = ''
            if v2 and not timed and isinstance(a, dict) and a.get('when'):
                a = {k: v for k, v in a.items() if k != 'when'}
                note = '\n(ignored "when": the question names no time.)'
            try:
                if v3 and _few_mail_rows(runner, a, any_columns=v5):
                    text = [c for c in ('body', 'description') if c in cat.columns(a['table'])]
                    a = {**a, 'columns': (list(dict.fromkeys((a.get('columns') or []) + text))[:8] if v5 and a.get('columns')
                                          else cat.columns(a['table']))}  # a handful of mails/events: show their text
                if v5 and isinstance(a, dict) and a.get('do') == 'judge' and _judge_empty(runner, a):
                    keep = [w for w in a.get('where') or [] if w.get('op') != 'contains']
                    a = {**a, 'where': keep}
                    note += '\n(judged without the word filter, which matched no rows.)'
                out = runner.run(a)
                ok = True
                empty = a.get('do') == 'find' and _empty(out)
                if v4 and empty and a.get('where'):
                    out += _recount(runner, a)
                if v3 and empty and a.get('when'):
                    n = runner.run({**{k: v for k, v in a.items() if k != 'when'}, 'count': True, 'group_by': None})
                    out += f'\n(Without the "when" filter: {n}.)'
                if v4 and empty and any(w.get('op') == 'contains' for w in a.get('where') or []):
                    out += '\n(No row has those exact words. To find rows by meaning (an illness, a topic), use judge.)'
            except actions.ActionError as e:
                out, ok = f'ERROR: {e}', False
            except Exception as e:  # a bug here must not end the conversation silently
                out, ok = f'ERROR: {type(e).__name__}: {e}', False
            if ok and isinstance(a, dict) and a.get('do') in DATA_ACTIONS:
                acted = True
            if v2 and ok and isinstance(a, dict) and a.get('do') == 'find' and _empty(out) and (a.get('where') or a.get('when')):
                out += ('\n(0 rows. If a filter or "when" here was not asked for in the question, try again without '
                        'it. For names and words use "contains", not "=". Do not guess email addresses.)')
            out += note
            step['results'].append({'action': a, 'ok': ok, 'text': out})
            results.append(f'$ {json.dumps(a, ensure_ascii=False)}\n{out}')
    record['prompt'] = prompt_version()
    record['seconds'] = round(time.time() - t0, 2)
    record['model_calls'] = len(getattr(model, 'calls', []))
    if log:
        with open(log, 'a') as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
    return record


def actions_used(record):
    return [r['action'] for s in record['rounds'] for r in s['results']]


def shown_text(record):
    """What the person would see: the answer, or the refusal, plus the last result (the table the answer is from)."""
    parts = [record.get('answer') or record.get('cannot') or '']
    last = [r['text'] for s in record['rounds'] for r in s['results'] if r['ok']]
    if last:
        parts.append(last[-1])
    return '\n'.join(parts)
