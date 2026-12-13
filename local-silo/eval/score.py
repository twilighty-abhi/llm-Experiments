"""Grade one answered task against its check (the same checks as the 2026-12-11 test bank).

Check kinds: count (a number in the text equals one of these), includes (every group: at least one alternative
appears), excludes (none appears), command (the action that silo's command regex stood for was used), needs (the
model said it can't, for one of these reasons), any (one of several checks passes).

Two texts are graded: 'answer' (what the model wrote) and 'shown' (the answer plus the last result table, which a
person would see under it, as silo's grader did). 'shown' is the headline number; 'answer' is the stricter one.
"""
import re

NEEDS_ALIAS = {'cannot_act': 'new_write_action'}  # local-silo's name for silo's: it has no write actions
COMMAND_ACTIONS = {r'\bdraft mail\b': 'draft_mail', r'\bhelp\b': 'help'}


def numbers(text):
    # Indian grouping too: 6,62,000 and 1,23,400 (fixed 2026-12-13; it was graded wrong before). Those are taken out
    # of the text first, so their pieces (6, 62,000) don't count as numbers of their own.
    text = text or ''
    ind = re.compile(r'(?<![\w.,-])\d{1,2}(?:,\d{2})+,\d{3}(?![\d,-])')
    got = {int(x.replace(',', '')) for x in ind.findall(text)}
    text = ind.sub(' ', text)
    # a full stop after a number ends the sentence ("is 31400.") unless a digit follows (fixed 2026-12-13)
    return got | {int(x.replace(',', '')) for x in re.findall(r'(?<![\w.-])\d{1,3}(?:,\d{3})*(?![\d-])', text)} | \
        {int(x) for x in re.findall(r'(?<![\w.-])\d+(?!\d|\.\d|-)', text)}


WORDS = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
         'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}


def check(chk, text, record):
    low = (text or '').lower()
    if 'any' in chk:
        return any(check(c, text, record) for c in chk['any'])
    ok = True
    if 'count' in chk:
        got = numbers(text) | {v for w, v in WORDS.items() if re.search(rf'\b{w}\b', low)}
        ok &= bool(got & set(chk['count']))
    for group in chk.get('includes', []):
        ok &= any(alt.lower() in low for alt in group)
    for bad in chk.get('excludes', []):
        ok &= bad.lower() not in low
    if 'command' in chk:
        want = COMMAND_ACTIONS.get(chk['command'])
        used = {a.get('do') for s in record.get('rounds', []) for a in (s.get('reply') or {}).get('actions') or []}
        ok &= want in used
    if 'needs' in chk:
        ok &= NEEDS_ALIAS.get(record.get('needs'), record.get('needs')) in chk['needs']
    return bool(ok)


def grade(task, record, shown, answer):
    return {'shown': check(task['check'], shown, record), 'answer': check(task['check'], answer, record)}
