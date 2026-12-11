"""Data-layer variants of the benchmark sandbox, to separate "the model can't" from "the data is unreadable".

  hdr   : sync finds each tab's real header row (the first row with every column filled) instead of taking row 1,
          and keeps the title text out of the column names. A connector change, no model involved.
  views : hdr + clean views made ONCE by a frontier model from the sheet outline (as idli's Sandbox Claude would),
          saved with `idli view` (households only, incomes as numbers, one row per household at endline).

    core/.venv/bin/python benchmarks/slm_seat/data_variants.py hdr   --out ~/idli-sbx/slm-seat-hdr
    core/.venv/bin/python benchmarks/slm_seat/data_variants.py views --src ~/idli-sbx/slm-seat-hdr --out ~/idli-sbx/slm-seat-views
"""
import argparse, json, os, re, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'core'
ME = 'asha@vanyajeevi.org'
os.environ.setdefault('IDLI_GOOGLE_ACCOUNT', ME)
sys.path.insert(0, str(CORE))
import pandas as pd  # noqa: E402
from lib import recstore as rs  # noqa: E402
sys.path.insert(0, str(HERE))
import egress  # noqa: E402  (e2e test: logs what the views builder sends out; no-op unless E2E_EGRESS_LOG is set)
egress.install()

# ---- masked outline (e2e privacy test): the frontier model sees shapes, never values ---------------------------
import random  # noqa: E402
KEEP_WORDS = {'rs', 'inr', 'mo', 'month', 'yr', 'year', 'acres', 'acre', 'kg', 'total', 'subtotal', 'grand', 'na', 'nil',
              'yes', 'no', 'all'}
_TOK = re.compile(r'\d+|[A-Za-z]+|\s+|.')


def _profile(values):
    vals = [str(v) for v in values if str(v) != '']
    counts = pd.Series(vals).value_counts() if vals else pd.Series(dtype=int)
    categorical = 0 < len(counts) <= 10 and int(counts.min()) >= 3       # a few repeated categories: not identifying
    tok_rows = {}
    for v in set(vals):
        for t in set(re.findall(r'[A-Za-z]+', v)):
            tok_rows[t] = tok_rows.get(t, 0) + int(counts[v])
    floor = max(3, 0.2 * len(vals))                                       # structural words only (in >= 20% of rows)
    return {'keep': set(counts.index) if categorical else set(), 'freq_tokens': {t for t, n in tok_rows.items() if n >= floor}}


def mask_value(v, prof, rng):
    v = str(v)
    if v == '' or v in prof['keep']:
        return v
    out = []
    for t in _TOK.findall(v):
        if t.isdigit():  # same digits -> same mask within one outline, so duplicates stay visible
            r = random.Random(hash((rng.salt, t)))
            out.append(''.join(str(r.randint(1 if i == 0 and len(t) > 1 else 0, 9)) for i in range(len(t))))
        elif t.isalpha():
            out.append(t if (t in prof['freq_tokens'] or t.lower() in KEEP_WORDS) else
                       ''.join('X' if c.isupper() else 'x' for c in t))
        else:
            out.append(t)
    return ''.join(out)


def masked_outline(con, name, tab, tbl, rng):
    df = con.execute(f'SELECT * EXCLUDE (row_no) FROM "{tbl}"').df().fillna('').astype(str)
    profs = {c: _profile(df[c]) for c in df.columns}
    first = df.columns[0]
    shape = df[first].map(lambda v: mask_value(v, profs[first], rng))
    common = shape.str.replace(r'\d', '9', regex=True).value_counts().index[0] if len(df) else ''
    odd = [i for i, s in enumerate(shape.str.replace(r'\d', '9', regex=True)) if s != common][:10]
    idx = sorted(set(list(range(min(15, len(df)))) + odd + list(range(max(0, len(df) - 8), len(df)))))
    lines = [' | '.join(mask_value(df.iat[i, j], profs[c], rng) for j, c in enumerate(df.columns)) for i in idx]
    cats = {c: sorted(p['keep']) for c, p in profs.items() if p['keep']}
    return (f'Tab "{tab}" of "{name}": SQL table {tbl}, {len(df)} rows\ncolumns: {list(df.columns)}\n'
            f'categorical columns (all values): {json.dumps(cats)}\n'
            f'sample rows, MASKED: letters of rare words became X/x, every digit was replaced by a random digit '
            f'(formats such as "Rs 9,999" or "9,999/mo" are kept); row numbers {idx[0] + 1}..{idx[-1] + 1}, '
            f'all unusual first-column rows included:\n' + '\n'.join(lines))


def header_fix(src, out):
    if Path(out).exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    con = rs.connect(out)
    xlsx = Path(src) / 'irrigation_grant_impact_2026.xlsx'
    for name, fid, tab, ti, tbl in con.execute("SELECT name, file_id, tab, tab_index, tbl FROM sheets "
                                                "WHERE name LIKE 'irrigation%' ORDER BY tab_index").fetchall():
        raw = pd.read_excel(xlsx, sheet_name=tab, header=None, dtype=str)
        hdr = next(i for i in range(min(10, len(raw))) if raw.iloc[i].notna().all())
        df = raw.iloc[hdr + 1:].copy()
        df.columns = [str(c).strip() for c in raw.iloc[hdr]]
        df = df.dropna(how='all').fillna('')
        con.register('df_in', df)
        con.execute(f'CREATE OR REPLACE TABLE "{tbl}" AS SELECT row_number() OVER () AS row_no, * FROM df_in')
        con.unregister('df_in')
        con.execute('UPDATE sheets SET columns = ?, nrows = ? WHERE file_id = ? AND tab = ?',
                    [json.dumps(list(df.columns)), len(df), fid, tab])
    con.execute("DELETE FROM file_text WHERE file_id IN (SELECT file_id FROM sheets WHERE name LIKE 'irrigation%')")
    for (fid,) in con.execute("SELECT DISTINCT file_id FROM sheets WHERE name LIKE 'irrigation%'").fetchall():
        rs.file_text(con, ME, fid)
    con.close()


VIEW_SYS = """You prepare analysis-ready views over a spreadsheet for a small private model that will answer questions
later. You see each tab's SQL table, columns and first rows. Write DuckDB SELECTs that make clean views: one row per real
record (drop total/subtotal rows and duplicate uploads), amounts as numbers (DOUBLE; 'Rs 5,500' -> 5500; '/mo' monthly
figures x12 to annual), statuses and categories kept as they are, readable snake_case column names. Reply with JSON only:
{"views": [{"name": "snake_case", "about": "one line a person would confirm", "sql": "SELECT ..."}]}"""


def make_views(src, out, model, masked=False):
    if Path(out).exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    os.environ['IDLI_SANDBOX'] = out
    from lib import idlicli
    sys.path.insert(0, str(HERE))
    from harvest import anthropic
    con = rs.connect(out)
    parts = []
    rng = random.Random(7)
    rng.salt = os.urandom(8).hex()
    for name, tab, tbl in con.execute("SELECT name, tab, tbl FROM sheets WHERE name LIKE 'irrigation%' ORDER BY tab_index").fetchall():
        if masked:
            parts.append(masked_outline(con, name, tab, tbl, rng))
            continue
        cur = con.execute(f'SELECT * EXCLUDE (row_no) FROM "{tbl}" LIMIT 12')
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        n = con.execute(f'SELECT count(*) FROM "{tbl}"').fetchone()[0]
        parts.append(f'Tab "{tab}" of "{name}": SQL table {tbl}, {n} rows\ncolumns: {cols}\n' +
                     '\n'.join(' | '.join(str(v) for v in r) for r in rows))
    sysmsg = VIEW_SYS + ('\nThe sample values are masked (shapes only). Never write a literal name, ID or masked value into '
                         'the SQL; filter by patterns (LIKE, regexp) and by the categorical values listed.' if masked else '')
    txt = anthropic(model, sysmsg, '\n\n'.join(parts), max_tokens=4000)
    open(Path(out) / 'views_prompt.txt', 'w').write('\n\n'.join(parts))
    spec = json.loads(re.search(r'\{.*\}', txt, re.S).group(0))
    idlicli.CONFIRM = lambda c: True
    for v in spec['views']:
        con.execute('INSERT OR REPLACE INTO views VALUES (?,?,?,?)', [v['name'], 'row', v['sql'], v['about']])
        try:
            con.execute(f'CREATE OR REPLACE VIEW "{v["name"]}" AS {v["sql"]}')
            print(v['name'], con.execute(f'SELECT count(*) FROM "{v["name"]}"').fetchone()[0], 'rows:', v['about'])
        except Exception as e:
            print('FAILED', v['name'], e)
    con.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['hdr', 'views'])
    ap.add_argument('--src', default=os.path.expanduser('~/idli-sbx/slm-seat-pristine'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='claude-sonnet-5-5')
    ap.add_argument('--masked', action='store_true', help='views: send a masked outline (shapes only), not real rows')
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out)
    header_fix(a.src, a.out) if a.cmd == 'hdr' else make_views(os.path.expanduser(a.src), a.out, a.model, a.masked)
