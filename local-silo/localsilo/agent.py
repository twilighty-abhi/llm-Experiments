"""One question, answered by the local model with typed actions.

Round 1: the model must act (or say it can't). Each later round it sees every result so far and either acts again or
answers. The last round may only answer. A failed action's error goes back to the model as a result, so it can
correct itself in the next round. Nothing here sends anything anywhere but the local model.
"""
import json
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


def ask(con, model, question, history=(), judge_model=None, rounds=ROUNDS, log=None):
    cat = actions.Catalogue(con)
    runner = actions.Runner(con, cat, judge_model or model)
    menu = cat.menu()
    convo = ''.join(f'Earlier question: {h["q"]}\nEarlier answer: {h["a"]}\n\n' for h in list(history)[-2:])
    results = []
    record = {'question': question, 'rounds': [], 'answer': None, 'cannot': None, 'needs': None}
    t0 = time.time()
    for rnd in range(rounds):
        first, final = rnd == 0, rnd == rounds - 1
        user = f'{menu}\n\n{convo}Question: {question}'
        if results:
            user += '\n\nResults so far:\n' + '\n\n'.join(results)
            user += ('\n\nNow reply with {"answer": ...}.' if final else
                     '\n\nAct again if you still need something; otherwise reply with {"answer": ...}.')
        msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
        reply = model.json(msgs, actions.plan_schema(cat, first=first, final=final), max_tokens=900)
        step = {'reply': reply, 'results': []}
        record['rounds'].append(step)
        if reply.get('cannot'):
            record.update(cannot=reply['cannot'], needs=reply.get('needs'))
            break
        if reply.get('answer') is not None and not reply.get('actions'):
            record['answer'] = reply['answer']
            break
        for a in reply.get('actions') or []:
            try:
                out = runner.run(a)
                ok = True
            except actions.ActionError as e:
                out, ok = f'ERROR: {e}', False
            except Exception as e:  # a bug here must not end the conversation silently
                out, ok = f'ERROR: {type(e).__name__}: {e}', False
            step['results'].append({'action': a, 'ok': ok, 'text': out})
            results.append(f'$ {json.dumps(a, ensure_ascii=False)}\n{out}')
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
