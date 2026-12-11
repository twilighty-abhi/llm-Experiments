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


def make_views(src, out, model):
    if Path(out).exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    os.environ['IDLI_SANDBOX'] = out
    from lib import idlicli
    sys.path.insert(0, str(HERE))
    from harvest import anthropic
    con = rs.connect(out)
    parts = []
    for name, tab, tbl in con.execute("SELECT name, tab, tbl FROM sheets WHERE name LIKE 'irrigation%' ORDER BY tab_index").fetchall():
        cur = con.execute(f'SELECT * EXCLUDE (row_no) FROM "{tbl}" LIMIT 12')
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        n = con.execute(f'SELECT count(*) FROM "{tbl}"').fetchone()[0]
        parts.append(f'Tab "{tab}" of "{name}": SQL table {tbl}, {n} rows\ncolumns: {cols}\n' +
                     '\n'.join(' | '.join(str(v) for v in r) for r in rows))
    txt = anthropic(model, VIEW_SYS, '\n\n'.join(parts), max_tokens=4000)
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
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out)
    header_fix(a.src, a.out) if a.cmd == 'hdr' else make_views(os.path.expanduser(a.src), a.out, a.model)
