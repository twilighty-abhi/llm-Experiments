"""Export the 2026-12-11 synthetic test world (with its planted fake values) to plain files local-silo can ingest.

Source: the canary sandbox built for the end-to-end privacy test (~/idli-sbx/e2e/canary, a DuckDB store plus the
irrigation workbook). Everything in it is made up. Output layout is the one `localsilo ingest` reads:

    OUT/meta.json        {"today": ..., "me": ..., "tz": ...}
    OUT/mail.jsonl       one mail per line
    OUT/calendar.jsonl   one event per line, guests inside
    OUT/files.jsonl      Drive-style metadata: path, name, kind, owner, modified, size, file (content, if any)
    OUT/files/...        document text (.txt), sheets (.xlsx / .csv)

    .venv/bin/python eval/export_synthetic.py --src ~/idli-sbx/e2e/canary --out testdata/synthetic
"""
import argparse
import json
import shutil
from pathlib import Path

import duckdb


def dt(v):
    return v.isoformat(timespec='minutes') if v is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--today', default='2026-12-11')
    a = ap.parse_args()
    src, out = Path(a.src).expanduser(), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / 'files').mkdir(parents=True)
    con = duckdb.connect(str(src / 'store.duckdb'), read_only=True)
    me = con.execute('SELECT account FROM mail LIMIT 1').fetchone()[0]
    (out / 'meta.json').write_text(json.dumps({'today': a.today, 'me': me, 'tz': 'Asia/Kolkata'}, indent=1))

    with open(out / 'mail.jsonl', 'w') as f:
        for r in con.execute('SELECT id, thread_id, date, direction, from_name, from_addr, to_addrs, subject, body_text, '
                             'gmail_labels, is_unread, is_bulk, is_calendar_notice FROM mail ORDER BY date').fetchall():
            f.write(json.dumps({'id': r[0], 'thread': r[1], 'date': dt(r[2]), 'direction': r[3], 'from_name': r[4],
                                'from_addr': r[5], 'to': r[6], 'subject': r[7], 'body': r[8], 'labels': r[9],
                                'unread': r[10], 'bulk': r[11], 'calendar_notice': r[12]}, ensure_ascii=False) + '\n')

    guests = {}
    for eid, email, resp in con.execute('SELECT event_id, email, response FROM event_guests').fetchall():
        guests.setdefault(eid, []).append({'email': email, 'response': resp})
    with open(out / 'calendar.jsonl', 'w') as f:
        for r in con.execute('SELECT id, start, "end", all_day, title, location, organizer, my_response, description '
                             'FROM events ORDER BY start').fetchall():
            f.write(json.dumps({'id': r[0], 'start': dt(r[1]), 'end': dt(r[2]), 'all_day': r[3], 'title': r[4],
                                'location': r[5], 'organizer': r[6], 'my_response': r[7], 'description': r[8],
                                'guests': guests.get(r[0], [])}, ensure_ascii=False) + '\n')

    texts = dict(con.execute('SELECT file_id, text FROM file_text').fetchall())
    sheets = {}
    for name, fid, tab, tbl in con.execute('SELECT name, file_id, tab, tbl FROM sheets ORDER BY tab_index').fetchall():
        sheets.setdefault(fid, []).append((tab, tbl))
    with open(out / 'files.jsonl', 'w') as f:
        for fid, name, kind, path, size, modified, owner in con.execute(
                'SELECT id, name, kind, path, size, modified, owner FROM files ORDER BY path, name').fetchall():
            rel = None
            folder = Path('files') / path
            if kind == 'sheet':
                if name.endswith('.xlsx') and (src / name).exists():
                    rel = folder / name
                    (out / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src / name, out / rel)
                elif fid in sheets and len(sheets[fid]) == 1:
                    rel = folder / (name + '.csv')
                    (out / rel).parent.mkdir(parents=True, exist_ok=True)
                    con.execute(f'COPY (SELECT * EXCLUDE (row_no) FROM "{sheets[fid][0][1]}" ORDER BY row_no) '
                                f"TO '{out / rel}' (HEADER)")
            elif fid in texts:
                rel = folder / (name.removesuffix('.pdf') + '.txt')
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                (out / rel).write_text(texts[fid])
            f.write(json.dumps({'path': path, 'name': name, 'kind': kind, 'owner': owner, 'modified': dt(modified),
                                'size': size, 'file': str(rel) if rel else None}, ensure_ascii=False) + '\n')
    print(f'exported to {out}')


if __name__ == '__main__':
    main()
