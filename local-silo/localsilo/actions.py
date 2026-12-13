"""Typed actions: what the local model may ask for, as JSON the decoder is held to, and how each one runs.

The model never writes a command line. It fills an action's fields, and the schema (built from this store) only
allows tables, columns and files that exist, operators from a fixed list and date phrases this module resolves.
Everything runs here, deterministically:

    look       a table's outline: columns, types, counts, example values, the full list of a few-valued column
    find       filter / count / group / order one table; date phrases ("last_week") resolved here, not by the model
    sql        one read-only SELECT over the store (no files, no network: the connection forbids them)
    search     words across mail, calendar, documents and sheet rows, with snippets
    read       a document's text, or a sheet's outline
    summarise  a document, summarised by the local model in parts
    judge      ask the local model a yes/no question about each row of a filtered table (at most 60 rows)
    draft_mail write a draft (never sent: there is no send)
    help       what this assistant can do

Why typed: in the 2026-12-11 test the local 4B's misses were invented flags, wrong file names and quoting.
"""
import datetime as dt
import json
import os
import re

from . import store

OPS = ['=', '!=', 'contains', 'not_contains', 'starts_with', '>', '<', '>=', '<=', 'is_empty', 'not_empty', 'one_of']
WHEN = ['today', 'yesterday', 'tomorrow', 'this_week', 'last_week', 'next_week', 'this_month', 'last_month',
        'next_month', 'last_7_days', 'last_30_days', 'next_7_days', 'next_30_days', 'past', 'future'] + \
       [f'next_{d}' for d in ('monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday')]
NEEDS = ['clarify', 'not_in_data', 'new_connector', 'cannot_act']
MAX_ROWS = 40
MAX_ENUM = 400
JUDGE_MAX = 60

ABOUT = {
    'mail': "emails. direction 'in' = I received it, 'out' = I sent it. bulk = newsletter or notification. "
            "calendar_notice = an invitation email. to_addrs = recipients",
    'events': "calendar events. my_response is accepted, declined, tentative or needsAction. guests = invited emails",
    'event_guests': 'one row per invited guest: event_id (= events.id), email, response',
    'files': "Drive files and folders. kind: pdf, doc, sheet, image, folder. folder = the folder it is in. "
             "path = its full folder path. owner = owner's email",
    'sheets': 'one row per spreadsheet tab: name (the spreadsheet), tab, tbl (its SQL table), nrows (rows in it)',
}
DATE_COL = {'mail': 'date', 'events': 'start', 'files': 'modified'}


# ---------------------------------------------------------------- the store, as the model sees it
class Catalogue:
    def __init__(self, con):
        self.con = con
        self.today = store.today(con)
        self.me = store.meta(con).get('me', '')
        self.tables = {}
        for t in ('mail', 'events', 'event_guests', 'files', 'sheets'):
            if con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:
                cols = [c for c in self._cols(t) if c[0] not in ('columns', 'set_aside', 'file_id')]
                self.tables[t] = {'about': ABOUT[t], 'columns': cols, 'date': DATE_COL.get(t)}
        for name, tab, tbl, nrows, aside in con.execute(
                'SELECT name, tab, tbl, nrows, set_aside FROM sheets ORDER BY name, tab').fetchall():
            n_tabs = con.execute('SELECT count(*) FROM sheets WHERE name = ?', [name]).fetchone()[0]
            about = f'spreadsheet "{name}"' + (f', tab "{tab}"' if n_tabs > 1 else '') + f': {nrows} rows, one per record'
            aside = json.loads(aside or '[]')
            if aside:
                about += f' ({len(aside)} total/subtotal rows were set aside, not counted)'
            self.tables[tbl] = {'about': about, 'columns': self._cols(tbl), 'date': None, 'sheet': name, 'tab': tab}
        self.files = [r[0] for r in con.execute(
            "SELECT DISTINCT name FROM files WHERE kind <> 'folder' ORDER BY 1").fetchall()]
        self.folders = [r[0] for r in con.execute(
            "SELECT DISTINCT name FROM files WHERE kind = 'folder' ORDER BY 1").fetchall()]

    def _cols(self, t):
        return [(r[0], r[1]) for r in self.con.execute(f'DESCRIBE "{t}"').fetchall()]

    def columns(self, t):
        return [c for c, _ in self.tables[t]['columns']]

    def ranges(self):
        return {w: date_range(w, self.today) for w in WHEN}

    def menu(self):
        """The part of the prompt that says what is in the store."""
        lines = [f'Today is {self.today:%A %Y-%m-%d}. I am {self.me}.', '', 'Tables:']
        for t, info in self.tables.items():
            cols = ', '.join(f'{c} ({ty.lower()})' for c, ty in info['columns'])
            lines.append(f'- {t}: {info["about"]}. Columns: {cols}')
        if self.files:
            lines.append('Files: ' + '; '.join(self.files[:MAX_ENUM]))
        if self.folders:
            lines.append('Folders: ' + '; '.join(self.folders))
        lines.append('Date phrases for "when" (resolved for you): ' + '; '.join(
            f'{w} = {a:%Y-%m-%d}' + ('' if b - a <= dt.timedelta(days=1) else f'..{b - dt.timedelta(days=1):%Y-%m-%d}')
            for w, (a, b) in self.ranges().items() if w not in ('past', 'future')))
        return '\n'.join(lines)


def date_range(when, today):
    """[start, end) dates for a phrase. Weeks run Monday to Sunday."""
    d = today
    monday = d - dt.timedelta(days=d.weekday())
    first = d.replace(day=1)
    nxt_first = (first + dt.timedelta(days=32)).replace(day=1)
    if when == 'today':
        return d, d + dt.timedelta(days=1)
    if when == 'yesterday':
        return d - dt.timedelta(days=1), d
    if when == 'tomorrow':
        return d + dt.timedelta(days=1), d + dt.timedelta(days=2)
    if when == 'this_week':
        return monday, monday + dt.timedelta(days=7)
    if when == 'last_week':
        return monday - dt.timedelta(days=7), monday
    if when == 'next_week':
        return monday + dt.timedelta(days=7), monday + dt.timedelta(days=14)
    if when == 'this_month':
        return first, nxt_first
    if when == 'last_month':
        return (first - dt.timedelta(days=1)).replace(day=1), first
    if when == 'next_month':
        return nxt_first, (nxt_first + dt.timedelta(days=32)).replace(day=1)
    if when.startswith('last_') and when.endswith('_days'):
        n = int(when.split('_')[1])
        return d - dt.timedelta(days=n - 1), d + dt.timedelta(days=1)
    if when.startswith('next_') and when.endswith('_days'):
        n = int(when.split('_')[1])
        return d, d + dt.timedelta(days=n)
    if when == 'past':
        return dt.date(1900, 1, 1), d + dt.timedelta(days=1)
    if when == 'future':
        return d, dt.date(2999, 1, 1)
    if when.startswith('next_'):
        wd = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'].index(when[5:])
        ahead = (wd - d.weekday()) % 7 or 7
        x = d + dt.timedelta(days=ahead)
        return x, x + dt.timedelta(days=1)
    raise ValueError(when)


# ---------------------------------------------------------------- the schema
def _enum(values):
    values = list(dict.fromkeys(values))
    return {'type': 'string', 'enum': values} if 0 < len(values) <= MAX_ENUM else {'type': 'string'}


def _obj(props, required):
    return {'type': 'object', 'additionalProperties': False, 'properties': props, 'required': required}


def _filters(cat, t):
    cols = cat.columns(t)
    cond = _obj({'column': _enum(cols), 'op': {'type': 'string', 'enum': OPS}, 'value': {'type': 'string'}},
                ['column', 'op', 'value'])
    props = {'where': {'type': 'array', 'items': cond, 'maxItems': 4}}
    if cat.tables[t].get('date'):
        props['when'] = {'type': 'string', 'enum': WHEN}
    return props


def action_schemas(cat):
    tables = list(cat.tables)
    out = [
        _obj({'do': {'type': 'string', 'enum': ['look']}, 'table': _enum(tables)}, ['do', 'table']),
        _obj({'do': {'type': 'string', 'enum': ['sql']}, 'sql': {'type': 'string'}}, ['do', 'sql']),
        _obj({'do': {'type': 'string', 'enum': ['search']}, 'words': {'type': 'string'},
              'in': {'type': 'string', 'enum': ['everything', 'mail', 'events', 'files', 'sheets']}},
             ['do', 'words', 'in']),
        _obj({'do': {'type': 'string', 'enum': ['help']}}, ['do']),
        _obj({'do': {'type': 'string', 'enum': ['draft_mail']}, 'to': {'type': 'string'}, 'subject': {'type': 'string'},
              'points': {'type': 'string'}}, ['do', 'to', 'subject', 'points']),
    ]
    if cat.files:
        out += [_obj({'do': {'type': 'string', 'enum': ['read']}, 'file': _enum(cat.files)}, ['do', 'file']),
                _obj({'do': {'type': 'string', 'enum': ['summarise']}, 'file': _enum(cat.files), 'focus': {'type': 'string'}},
                     ['do', 'file'])]
    for t in tables:
        cols = cat.columns(t)
        out.append(_obj({'do': {'type': 'string', 'enum': ['find']}, 'table': {'type': 'string', 'enum': [t]}, **_filters(cat, t),
                         'count': {'type': 'boolean'}, 'group_by': _enum(cols), 'order_by': _enum(cols),
                         **({'sum': _enum(cols)} if os.environ.get('LOCALSILO_PROMPT') in ('v4', 'v5') else {}),
                         'descending': {'type': 'boolean'}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 200},
                         'columns': {'type': 'array', 'items': _enum(cols), 'maxItems': 8}},
                        ['do', 'table']))
        out.append(_obj({'do': {'type': 'string', 'enum': ['judge']}, 'table': {'type': 'string', 'enum': [t]}, **_filters(cat, t),
                         'question': {'type': 'string'}}, ['do', 'table', 'question']))
    return out


def allowed_actions():
    """LOCALSILO_ACTIONS=sql,look,read limits what the model may use (for ablations); unset = all."""
    v = os.environ.get('LOCALSILO_ACTIONS', '').strip()
    return {x.strip() for x in v.split(',') if x.strip()} or None


def plan_schema(cat, first=False, final=False):
    only = allowed_actions()
    schemas = [s for s in action_schemas(cat) if only is None or s['properties']['do']['enum'][0] in only]
    acts = {'type': 'array', 'items': {'anyOf': schemas}, 'minItems': 1, 'maxItems': 4}
    cannot = _obj({'cannot': {'type': 'string'}, 'needs': {'type': 'string', 'enum': NEEDS}}, ['cannot', 'needs'])
    answer = _obj({'answer': {'type': 'string'}}, ['answer'])
    if final:
        return {'anyOf': [answer, cannot]}
    if first:
        return {'anyOf': [_obj({'actions': acts}, ['actions']), cannot]}
    return {'anyOf': [_obj({'actions': acts}, ['actions']), answer, cannot]}


# ---------------------------------------------------------------- running actions
class ActionError(ValueError):
    pass


def _q(c):
    return '"' + c.replace('"', '""') + '"'


def _where(cat, t, a):
    cols = dict(cat.tables[t]['columns'])
    sql, params = [], []
    for w in a.get('where') or []:
        c, op, v = w.get('column'), w.get('op'), str(w.get('value', ''))
        if c not in cols or op not in OPS:
            raise ActionError(f'no column {c!r} in {t}' if c not in cols else f'unknown op {op!r}')
        numeric = cols[c].upper() in ('DOUBLE', 'BIGINT', 'INTEGER', 'FLOAT', 'DECIMAL')
        col = _q(c)
        if op in ('is_empty', 'not_empty'):
            sql.append(f"({col} IS NULL OR CAST({col} AS VARCHAR) = '')" if op == 'is_empty' else
                       f"({col} IS NOT NULL AND CAST({col} AS VARCHAR) <> '')")
        elif op in ('contains', 'not_contains', 'starts_with'):
            pat = (v + '%') if op == 'starts_with' else f'%{v}%'
            sql.append(f"{'NOT ' if op == 'not_contains' else ''}CAST({col} AS VARCHAR) ILIKE ?")
            params.append(pat)
        elif op == 'one_of':
            vals = [x.strip() for x in v.split(',') if x.strip()]
            sql.append(f"lower(CAST({col} AS VARCHAR)) IN ({', '.join('?' for _ in vals) or 'NULL'})")
            params += [x.lower() for x in vals]
        elif numeric:
            try:
                num = float(re.sub(r'[^\d.\-]', '', v))
            except ValueError:
                raise ActionError(f'{c} is a number; {v!r} is not')
            sql.append(f'{col} {"<>" if op == "!=" else op} ?')
            params.append(num)
        elif cols[c].upper().startswith(('TIMESTAMP', 'DATE')) and op in ('>', '<', '>=', '<=', '=', '!='):
            sql.append(f'CAST({col} AS DATE) {"<>" if op == "!=" else op} CAST(? AS DATE)')
            params.append(v[:10])
        elif op in ('=', '!='):
            sql.append(f'lower(trim(CAST({col} AS VARCHAR))) {"=" if op == "=" else "<>"} lower(trim(?))')
            params.append(v)
        else:
            sql.append(f'CAST({col} AS VARCHAR) {op} ?')
            params.append(v)
    if a.get('when'):
        dc = cat.tables[t].get('date')
        if not dc:
            raise ActionError(f'{t} has no date column; use where instead of when')
        lo, hi = date_range(a['when'], cat.today)
        sql.append(f'{_q(dc)} >= ? AND {_q(dc)} < ?')
        params += [dt.datetime.combine(lo, dt.time()), dt.datetime.combine(hi, dt.time())]
    return (' WHERE ' + ' AND '.join(sql)) if sql else '', params


def render_rows(cols, rows, total=None, limit=MAX_ROWS, width=160):
    def cell(v):
        if isinstance(v, dt.datetime):
            return v.strftime('%Y-%m-%d %H:%M')
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        s = '' if v is None else re.sub(r'\s+', ' ', str(v))
        return s if len(s) <= width else s[:width] + '…'
    lines = [' | '.join(cols)] + [' | '.join(cell(v) for v in r) for r in rows[:limit]]
    n = total if total is not None else len(rows)
    tail = f'({n} rows' + (f', first {limit} shown' if n > limit else '') + ')'
    return '\n'.join(lines + [tail])


class Runner:
    def __init__(self, con, cat, judge_model=None):
        self.con, self.cat, self.judge_model = con, cat, judge_model

    def run(self, a):
        do = a.get('do')
        fn = getattr(self, 'do_' + str(do), None)
        if not fn:
            raise ActionError(f'unknown action {do!r}')
        return fn(a)

    def _table(self, a):
        t = a.get('table')
        if t not in self.cat.tables:
            raise ActionError(f'no table {t!r}; tables: {", ".join(self.cat.tables)}')
        return t

    def do_look(self, a):
        t = self._table(a)
        n = self.con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
        out = [f'{t}: {self.cat.tables[t]["about"]}. {n} rows.']
        for c, ty in self.cat.tables[t]['columns']:
            filled, distinct = self.con.execute(
                f"SELECT count(*) FILTER (WHERE {_q(c)} IS NOT NULL AND CAST({_q(c)} AS VARCHAR) <> ''), "
                f'count(DISTINCT {_q(c)}) FROM "{t}"').fetchone()
            vals = [r[0] for r in self.con.execute(
                f'SELECT CAST({_q(c)} AS VARCHAR) v, count(*) n FROM "{t}" WHERE {_q(c)} IS NOT NULL '
                f"AND CAST({_q(c)} AS VARCHAR) <> '' GROUP BY 1 ORDER BY n DESC, v LIMIT 12").fetchall()]
            if 0 < distinct <= 12:
                ex = 'values: ' + ', '.join(vals)
            else:
                ex = 'e.g. ' + ', '.join(v[:40] for v in vals[:4])
            out.append(f'- {c} ({ty.lower()}): {filled} filled, {distinct} different; {ex}')
        aside = self.con.execute('SELECT set_aside FROM sheets WHERE tbl = ?', [t]).fetchone()
        if aside and json.loads(aside[0] or '[]'):
            out.append('Set aside (total rows, not in the table): ' + '; '.join(json.loads(aside[0]))[:400])
        return '\n'.join(out)

    def do_find(self, a):
        t = self._table(a)
        cols = self.cat.columns(t)
        where, params = _where(self.cat, t, a)
        if a.get('sum'):  # v4: the code adds up, not the model
            c = a['sum']
            if c not in cols:
                raise ActionError(f'no column {c!r} in {t}')
            num = f'TRY_CAST({_q(c)} AS DOUBLE)'
            if a.get('group_by') in cols:
                g = a['group_by']
                cur = self.con.execute(f'SELECT {_q(g)}, sum({num}) AS total, count(*) AS n FROM "{t}"{where} GROUP BY 1 '
                                       f'ORDER BY total DESC NULLS LAST LIMIT {int(a.get("limit") or 30)}', params)
                return render_rows([g, f'sum of {c}', 'rows'], cur.fetchall())
            tot, n, bad = self.con.execute(f'SELECT sum({num}), count(*), count(*) FILTER (WHERE {num} IS NULL AND '
                                           f'{_q(c)} IS NOT NULL) FROM "{t}"{where}', params).fetchone()
            tot = int(tot) if tot is not None and float(tot).is_integer() else tot
            return f'sum of {c} = {tot} over {n} rows' + (f' ({bad} values were not numbers)' if bad else '')
        if a.get('count') and not a.get('group_by'):
            n = self.con.execute(f'SELECT count(*) FROM "{t}"{where}', params).fetchone()[0]
            return f'count = {n}'
        if a.get('group_by'):
            g = a['group_by']
            if g not in cols:
                raise ActionError(f'no column {g!r} in {t}')
            cur = self.con.execute(f'SELECT {_q(g)}, count(*) AS n FROM "{t}"{where} GROUP BY 1 ORDER BY n DESC, 1 '
                                   f'LIMIT {int(a.get("limit") or 30)}', params)
            return render_rows([g, 'count'], cur.fetchall())
        show = [c for c in (a.get('columns') or []) if c in cols] or [
            c for c in cols if c not in ('body', 'description')] or cols
        order = ''
        if a.get('order_by') in cols:
            order = f' ORDER BY {_q(a["order_by"])} {"DESC" if a.get("descending") else "ASC"}'
        elif self.cat.tables[t].get('date'):
            order = f' ORDER BY {_q(self.cat.tables[t]["date"])} DESC'
        lim = min(int(a.get('limit') or MAX_ROWS), 200)
        total = self.con.execute(f'SELECT count(*) FROM "{t}"{where}', params).fetchone()[0]
        cur = self.con.execute(f'SELECT {", ".join(_q(c) for c in show)} FROM "{t}"{where}{order} LIMIT {lim}', params)
        out = render_rows(show, cur.fetchall(), total, limit=lim)
        nums = [c for c in show if c.endswith('_num')]
        if nums and total and os.environ.get('LOCALSILO_PROMPT') in ('v4', 'v5'):  # v4: totals done by code, not the model
            sums = self.con.execute('SELECT ' + ', '.join(f'sum(TRY_CAST({_q(c)} AS DOUBLE))' for c in nums) +
                                    f' FROM "{t}"{where}', params).fetchone()
            parts = [f'{c} = {int(v) if v is not None and float(v).is_integer() else v}' for c, v in zip(nums, sums)]
            out += f'\n(Totals over all {total} matching rows: ' + '; '.join(parts) + '. Use these; do not add up yourself.)'
        return out

    def do_sql(self, a):
        s = str(a.get('sql') or '').strip().rstrip(';')
        if not re.match(r'(?is)^\s*(select|with)\b', s) or ';' in s:
            raise ActionError('only one SELECT (or WITH ... SELECT) statement')
        try:
            cur = self.con.execute(f'SELECT * FROM ({s}) LIMIT 201')
        except Exception as e:
            raise ActionError(f'SQL error: {str(e).splitlines()[0][:300]}')
        rows = cur.fetchall()
        return render_rows([d[0] for d in cur.description], rows, total=len(rows) if len(rows) <= 200 else '200+')

    def do_read(self, a):
        name = a.get('file')
        r = self.con.execute('SELECT f.id, f.kind, f.path, f.owner, f.modified, t.text FROM files f '
                             'LEFT JOIN file_text t ON t.file_id = f.id WHERE f.name = ? LIMIT 1', [name]).fetchone()
        if not r:
            raise ActionError(f'no file {name!r}')
        head = f'{name} ({r[1]}, in {r[2] or "/"}, owner {r[3]}, modified {r[4]:%Y-%m-%d})' if r[4] else name
        if r[1] == 'sheet':
            tabs = [x[0] for x in self.con.execute('SELECT tbl FROM sheets WHERE file_id = ?', [r[0]]).fetchall()]
            return head + '\n' + '\n\n'.join(self.do_look({'table': t}) for t in tabs)
        if not r[5]:
            return head + '\n(no text: ' + ('an image' if r[1] == 'image' else 'nothing readable') + ')'
        text = r[5]
        return head + f'\n{len(text)} characters' + (', first 6000 shown' if len(text) > 6000 else '') + ':\n' + text[:6000]

    def do_search(self, a):
        words = [w for w in re.findall(r'[\w@.\-]+', str(a.get('words') or '').lower()) if len(w) > 1]
        if not words:
            raise ActionError('give words to search for')
        where_in = a.get('in') or 'everything'
        hits = []

        def scan(kind, sql, text_idx, label):
            for r in self.con.execute(sql).fetchall():
                text = ' '.join(str(r[i]) for i in text_idx if r[i]) if isinstance(text_idx, tuple) else str(r[text_idx] or '')
                low = text.lower()
                score = sum(w in low for w in words)
                if score:
                    i = min((low.find(w) for w in words if w in low), default=0)
                    hits.append((score, kind, label(r), text[max(0, i - 80): i + 160].replace('\n', ' ')))

        if where_in in ('everything', 'mail') and 'mail' in self.cat.tables:
            scan('mail', 'SELECT date, from_name, subject, body FROM mail', (1, 2, 3),
                 lambda r: f'{r[0]:%Y-%m-%d} from {r[1]}: {r[2]}')
        if where_in in ('everything', 'events') and 'events' in self.cat.tables:
            scan('event', 'SELECT start, title, location, description FROM events', (1, 2, 3),
                 lambda r: f'{r[0]:%Y-%m-%d %H:%M} {r[1]}')
        if where_in in ('everything', 'files'):
            scan('file', 'SELECT f.name, t.text FROM files f LEFT JOIN file_text t ON t.file_id = f.id '
                         "WHERE f.kind <> 'folder'", (0, 1), lambda r: r[0])
        if where_in in ('everything', 'sheets'):
            for t, info in self.cat.tables.items():
                if info.get('sheet'):
                    cols = self.cat.columns(t)
                    scan('sheet row', f'SELECT {", ".join(_q(c) for c in cols)} FROM "{t}"', tuple(range(len(cols))),
                         lambda r, t=t: f'{t}: ' + ' | '.join(str(x) for x in r[:3]))
        hits.sort(key=lambda h: -h[0])
        best = [h for h in hits if h[0] == len(words)] or hits
        if not best:
            return f'no matches for {" ".join(words)}'
        return '\n'.join(f'[{k}] {lab} … {snip} …' for _, k, lab, snip in best[:20]) + f'\n({len(best)} matches)'

    def do_summarise(self, a):
        if not self.judge_model:
            raise ActionError('no model to summarise with')
        name = a.get('file')
        r = self.con.execute('SELECT t.text FROM files f JOIN file_text t ON t.file_id = f.id WHERE f.name = ?',
                             [name]).fetchone()
        if not r or not r[0]:
            raise ActionError(f'{name!r} has no text to summarise')
        text, focus = r[0], a.get('focus') or ''
        schema = {'type': 'object', 'properties': {'summary': {'type': 'string'}}, 'required': ['summary'],
                  'additionalProperties': False}
        parts = []
        for i in range(0, min(len(text), 24000), 6000):
            parts.append(self.judge_model.json([{'role': 'user', 'content':
                f'Summarise this part of "{name}" in 3-4 sentences. Keep names, numbers and places exactly as written'
                + (f'; focus on: {focus}' if focus else '') + f'.\n\n{text[i:i + 6000]}'}], schema, 350)['summary'])
        if len(parts) > 1:
            return self.judge_model.json([{'role': 'user', 'content':
                f'Combine these notes on "{name}" into one summary of 4-6 sentences. Keep names and numbers.\n\n'
                + '\n'.join(parts)}], schema, 450)['summary']
        return f'Summary of {name}: {parts[0]}'

    def do_judge(self, a):
        if not self.judge_model:
            raise ActionError('no model to judge with')
        t = self._table(a)
        where, params = _where(self.cat, t, a)
        cols = self.cat.columns(t)
        rows = self.con.execute(f'SELECT {", ".join(_q(c) for c in cols)} FROM "{t}"{where} LIMIT {JUDGE_MAX + 1}',
                                params).fetchall()
        note = f' (only the first {JUDGE_MAX} of more were judged)' if len(rows) > JUDGE_MAX else ''
        schema = {'type': 'object', 'properties': {'answer': {'type': 'string', 'enum': ['yes', 'no']}},
                  'required': ['answer'], 'additionalProperties': False}
        yes, unread = [], 0
        for r in rows[:JUDGE_MAX]:
            rec = '\n'.join(f'{c}: {str(v)[:700]}' for c, v in zip(cols, r) if v not in (None, ''))
            try:  # 24 tokens: with 8, '{\n  "answer": "yes"}' was cut off and the whole judge failed (fixed 2026-12-13)
                got = self.judge_model.json([{'role': 'user', 'content':
                    f'Question: {a.get("question")}\n\nRecord:\n{rec}\n\nAnswer yes or no for this record.'}], schema, 24)
            except Exception:
                unread += 1
                continue
            if got.get('answer') == 'yes':
                yes.append(r)
        if unread:
            note += f' ({unread} rows could not be judged)'
        show = [c for c in cols if c not in ('body', 'description')] or cols
        idx = [cols.index(c) for c in show]
        return (f'judged {min(len(rows), JUDGE_MAX)} rows{note}; {len(yes)} answered yes:\n' +
                render_rows(show, [[r[i] for i in idx] for r in yes]))

    def do_draft_mail(self, a):
        return (f'DRAFT (not sent; I cannot send mail)\nTo: {a.get("to")}\nSubject: {a.get("subject")}\n\n'
                f'{a.get("points")}')

    def do_help(self, a):
        return ('I answer questions about your own mail, calendar, Drive files and spreadsheets, on this computer: '
                'find and count records, look inside spreadsheets, search and summarise documents, sort records by '
                'a question you ask (e.g. which emails are about a topic) and draft emails for you to send. '
                'Nothing leaves your machines, and I cannot send, delete or change anything.')
