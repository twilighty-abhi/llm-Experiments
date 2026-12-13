"""The local store: a folder of the person's data loaded into one DuckDB file. Nothing here touches the network.

Input folder (any part may be missing):
    meta.json         {"today": "YYYY-MM-DD", "me": "you@example.org", "tz": "Asia/Kolkata"}  (optional)
    mail.jsonl        one mail per line: id, thread, date, direction (in/out), from_name, from_addr, to, subject,
                      body, labels, unread, bulk, calendar_notice
    *.eml             mail files, anywhere in the folder
    calendar.jsonl    one event per line: id, start, end, all_day, title, location, organizer, my_response,
                      description, guests [{email, response}]
    files.jsonl       Drive-style metadata (path, name, kind, owner, modified, size, file); without it every file under
                      the folder is listed from the file system
    documents         .txt .md .pdf .docx: text is extracted
    spreadsheets      .xlsx .xls .csv: every tab becomes a SQL table (header row found, total rows set aside)

Tables: mail, events, event_guests, files, file_text, sheets (one row per tab) and one table per tab (s_<name>).
"""
import datetime as dt
import email
import email.policy
import json
import re
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

DOC_EXT = {'.txt': 'doc', '.md': 'doc', '.pdf': 'pdf', '.docx': 'doc'}
SHEET_EXT = {'.xlsx', '.xls', '.csv'}
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.heic', '.gif', '.webp'}
TOTAL_ROW = re.compile(r'\b(sub\s*-?\s*total|grand\s+total|total)\b', re.I)

SCHEMA = """
CREATE TABLE meta (key VARCHAR PRIMARY KEY, value VARCHAR);
CREATE TABLE mail (id VARCHAR, thread VARCHAR, date TIMESTAMP, direction VARCHAR, from_name VARCHAR, from_addr VARCHAR,
                   to_addrs VARCHAR, subject VARCHAR, body VARCHAR, labels VARCHAR, unread BOOLEAN, bulk BOOLEAN,
                   calendar_notice BOOLEAN);
CREATE TABLE events (id VARCHAR, start TIMESTAMP, "end" TIMESTAMP, all_day BOOLEAN, title VARCHAR, location VARCHAR,
                     organizer VARCHAR, my_response VARCHAR, description VARCHAR, guests VARCHAR);
CREATE TABLE event_guests (event_id VARCHAR, email VARCHAR, response VARCHAR);
CREATE TABLE files (id VARCHAR, name VARCHAR, kind VARCHAR, folder VARCHAR, path VARCHAR, owner VARCHAR,
                    modified TIMESTAMP, size BIGINT, has_text BOOLEAN);
CREATE TABLE file_text (file_id VARCHAR, name VARCHAR, text VARCHAR);
CREATE TABLE sheets (name VARCHAR, tab VARCHAR, tbl VARCHAR, file_id VARCHAR, nrows INTEGER, columns VARCHAR,
                     set_aside VARCHAR);
"""


def connect(db, read_only=True):
    con = duckdb.connect(str(db), read_only=read_only)
    if read_only:
        # SQL from a model can read this store and nothing else: no files, no URLs, no extensions.
        # (A second connection to the same file in this process shares the first one's locked settings.)
        if con.execute("SELECT current_setting('enable_external_access')").fetchone()[0]:
            con.execute("SET enable_external_access = false")
            con.execute("SET lock_configuration = true")
    return con


def meta(con):
    return dict(con.execute('SELECT key, value FROM meta').fetchall())


def today(con):
    m = meta(con)
    return dt.date.fromisoformat(m['today']) if m.get('today') else dt.date.today()


# ---------------------------------------------------------------- text extraction
def pdf_text(path):
    from pypdf import PdfReader
    return '\n\n'.join((p.extract_text() or '') for p in PdfReader(str(path)).pages)


def docx_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read('word/document.xml').decode('utf8', 'replace')
    xml = re.sub(r'</w:p>', '\n', xml)
    return re.sub(r'<[^>]+>', '', xml)


def file_text(path):
    ext = path.suffix.lower()
    if ext == '.pdf':
        return pdf_text(path)
    if ext == '.docx':
        return docx_text(path)
    return path.read_text(errors='replace')


# ---------------------------------------------------------------- sheets
def slug(s, n=40):
    return re.sub(r'_+', '_', re.sub(r'[^a-z0-9]+', '_', str(s).lower())).strip('_')[:n] or 'x'


def _blank(v):
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == ''


def header_row(raw):
    """The first row, among the first 15, that is as wide as the table and is all text (no numbers): titles above
    it ("Baseline Enrollment (2025)") and blank lines are skipped."""
    top = raw.head(15)
    width = max((sum(not _blank(v) for v in row) for row in top.itertuples(index=False)), default=0)
    for i, row in enumerate(top.itertuples(index=False)):
        vals = [v for v in row if not _blank(v)]
        if len(vals) == width and all(not re.fullmatch(r'[\d.,\s₹-]+', str(v)) for v in vals):
            return i
    return 0


def tidy_tab(raw):
    """(frame, set_aside): header found, empty rows and columns dropped, total rows set aside (they are sums of the
    rows above; counted as rows they make every count wrong)."""
    h = header_row(raw)
    cols, seen = [], {}
    for j, v in enumerate(raw.iloc[h]):
        name = re.sub(r'\s+', ' ', str(v)).strip() if not _blank(v) else f'column_{j + 1}'
        seen[name] = seen.get(name, 0) + 1
        cols.append(name if seen[name] == 1 else f'{name}_{seen[name]}')
    df = raw.iloc[h + 1:].copy()
    df.columns = cols
    df = df.dropna(how='all')
    df = df[[c for c in df.columns if not df[c].map(_blank).all()]]
    df = df.map(lambda v: '' if _blank(v) else str(v).strip())
    first = df.columns[0] if len(df.columns) else None
    is_total = df.apply(lambda r: bool(TOTAL_ROW.search(str(r.iloc[0]))) or
                        (sum(v != '' for v in r) <= 2 and any(TOTAL_ROW.search(v) for v in r)), axis=1) \
        if first else pd.Series([], dtype=bool)
    return df[~is_total].reset_index(drop=True), df[is_total].reset_index(drop=True)


NUM = re.compile(r'^(?:rs\.?|inr|₹)?\s*(-?[\d,]*\.?\d+)\s*(?:/-|/\s*(mo|month|yr|year))?$', re.I)


def typed(df):
    """Columns that are numbers (or money written as "Rs 12,000", "1,200/mo") get a numeric twin <col>_num, so SQL
    can sum and compare. The text column stays as written."""
    out = df.copy()
    for c in list(df.columns):
        vals = [v for v in df[c] if v != '']
        if not vals:
            continue
        parsed = [NUM.match(v.replace(' ', ' ')) for v in vals]
        if sum(bool(p) for p in parsed) >= 0.9 * len(vals) and not all(re.fullmatch(r'\d{6,}', v) for v in vals):
            nums = []
            for v in df[c]:
                m = NUM.match(v) if v != '' else None
                nums.append(float(m.group(1).replace(',', '')) if m else None)
            if all(re.fullmatch(r'-?\d+(\.0+)?', v.replace(',', '')) for v in vals) and not any(',' in v for v in vals):
                out[c] = pd.Series(nums, dtype='Float64')
            else:
                out[c + '_num'] = pd.Series(nums, dtype='Float64')
    return out


def read_tabs(path):
    if path.suffix.lower() == '.csv':
        return {'Sheet1': pd.read_csv(path, header=None, dtype=str, keep_default_na=False)}
    return pd.read_excel(path, sheet_name=None, header=None, dtype=str)


# ---------------------------------------------------------------- ingest
def _ts(v):
    if not v:
        return None
    try:
        t = dt.datetime.fromisoformat(str(v).replace('Z', '+00:00'))
        return t.replace(tzinfo=None) if t.tzinfo else t
    except ValueError:
        return None


def _jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def _eml(path, me):
    msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
    frm = email.utils.parseaddr(msg.get('From', ''))
    body = msg.get_body(preferencelist=('plain', 'html'))
    text = body.get_content() if body else ''
    when = email.utils.parsedate_to_datetime(msg['Date']) if msg.get('Date') else None
    return {'id': path.stem, 'thread': msg.get('Thread-Index') or msg.get('Message-ID') or path.stem,
            'date': when.isoformat() if when else None,
            'direction': 'out' if me and frm[1].lower() == me.lower() else 'in',
            'from_name': frm[0], 'from_addr': frm[1], 'to': msg.get('To', ''), 'subject': msg.get('Subject', ''),
            'body': text, 'labels': '', 'unread': False, 'bulk': bool(msg.get('List-Unsubscribe')),
            'calendar_notice': False}


def ingest(src, db):
    src, db = Path(src), Path(db)
    if db.exists():
        db.unlink()
    con = duckdb.connect(str(db))
    con.execute(SCHEMA)
    m = json.loads((src / 'meta.json').read_text()) if (src / 'meta.json').exists() else {}
    for k, v in m.items():
        con.execute('INSERT INTO meta VALUES (?, ?)', [k, str(v)])
    me = m.get('me', '')

    mails = _jsonl(src / 'mail.jsonl') + [_eml(p, me) for p in sorted(src.rglob('*.eml'))]
    con.executemany('INSERT INTO mail VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', [
        [r.get('id'), r.get('thread'), _ts(r.get('date')), r.get('direction'), r.get('from_name'), r.get('from_addr'),
         r.get('to'), r.get('subject'), r.get('body'), r.get('labels'), bool(r.get('unread')), bool(r.get('bulk')),
         bool(r.get('calendar_notice'))] for r in mails])

    for r in _jsonl(src / 'calendar.jsonl'):
        g = r.get('guests') or []
        con.execute('INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)',
                    [r.get('id'), _ts(r.get('start')), _ts(r.get('end')), bool(r.get('all_day')), r.get('title'),
                     r.get('location'), r.get('organizer'), r.get('my_response'), r.get('description'),
                     ', '.join(x['email'] for x in g)])
        if g:  # DuckDB's executemany refuses an empty list
            con.executemany('INSERT INTO event_guests VALUES (?,?,?)', [[r.get('id'), x['email'], x.get('response')] for x in g])

    if (src / 'files.jsonl').exists():
        entries = _jsonl(src / 'files.jsonl')
    else:
        root = src / 'files' if (src / 'files').is_dir() else src
        entries = []
        for p in sorted(root.rglob('*')):
            if p.name.startswith('.') or p.suffix.lower() in ('.jsonl', '.eml') or p.name == 'meta.json':
                continue
            rel = p.relative_to(src)
            parent = str(p.parent.relative_to(root)) if p.parent != root else ''
            ext = p.suffix.lower()
            kind = ('folder' if p.is_dir() else 'sheet' if ext in SHEET_EXT else DOC_EXT.get(ext) or
                    ('image' if ext in IMAGE_EXT else 'other'))
            entries.append({'path': parent, 'name': p.name, 'kind': kind, 'owner': me,
                            'modified': dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec='minutes'),
                            'size': p.stat().st_size if p.is_file() else None, 'file': None if p.is_dir() else str(rel)})
    used = set()
    for i, e in enumerate(entries):
        fid = f'f{i + 1:04d}'
        content = src / e['file'] if e.get('file') else None
        folder = Path(e['path']).name if e.get('path') else ''
        has_text = False
        if content and content.exists() and e['kind'] != 'sheet' and content.suffix.lower() in DOC_EXT:
            con.execute('INSERT INTO file_text VALUES (?,?,?)', [fid, e['name'], file_text(content)])
            has_text = True
        if content and content.exists() and e['kind'] == 'sheet':
            tabs = read_tabs(content)
            for tab, raw in tabs.items():
                df, aside = tidy_tab(raw)
                df = typed(df)
                base = 's_' + slug(Path(e['name']).stem) + ('' if len(tabs) == 1 else '_' + slug(tab, 20))
                tbl, k = base, 2
                while tbl in used:
                    tbl, k = f'{base}_{k}', k + 1
                used.add(tbl)
                con.register('frame', df)
                con.execute(f'CREATE TABLE "{tbl}" AS SELECT * FROM frame')
                con.unregister('frame')
                con.execute('INSERT INTO sheets VALUES (?,?,?,?,?,?,?)',
                            [e['name'], tab, tbl, fid, len(df), json.dumps(list(df.columns)),
                             json.dumps([' | '.join(v for v in r if v) for r in aside.astype(str).values.tolist()])])
        con.execute('INSERT INTO files VALUES (?,?,?,?,?,?,?,?,?)',
                    [fid, e['name'], e['kind'], folder, e.get('path') or '', e.get('owner'), _ts(e.get('modified')),
                     e.get('size'), has_text])
    con.close()
    return summary(db)


def summary(db):
    con = connect(db)
    out = {t: con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]
           for t in ('mail', 'events', 'files', 'file_text', 'sheets')}
    con.close()
    return out
