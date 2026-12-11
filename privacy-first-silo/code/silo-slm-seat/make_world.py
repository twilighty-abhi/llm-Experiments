"""Random synthetic NGO worlds for TRAINING data (never the benchmark's world).

Each seed gives a different organisation, people, topics, folders, files, calendar and spreadsheets, so a model
trained or prompted with plans from these worlds is tested on the benchmark world it has never seen.

    core/.venv/bin/python benchmarks/slm_seat/make_world.py --seed 1 --out ~/idli-sbx/train-w1
"""
import argparse, datetime as dt, json, os, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'core'
sys.path.insert(0, str(CORE))
import pandas as pd  # noqa: E402
from lib import recstore as rs  # noqa: E402

FIRST = ['Aarti', 'Bhavesh', 'Chitra', 'Dinesh', 'Esha', 'Farhan', 'Gauri', 'Harish', 'Indu', 'Jatin', 'Kamala', 'Lokesh',
         'Madhu', 'Naveen', 'Omkar', 'Pallavi', 'Qadir', 'Radha', 'Sameer', 'Tanvi', 'Uday', 'Varsha', 'Yusuf', 'Zoya']
LAST = ['Agarwal', 'Bose', 'Chavan', 'Dutta', 'Fernandes', 'Ghosh', 'Hegde', 'Iyengar', 'Jain', 'Khanna', 'Lal', 'Mishra',
        'Naidu', 'Ojha', 'Pillai', 'Reddy', 'Sen', 'Thakur', 'Verma', 'Yadav']
ORGS = [('Jal Sanchay Foundation', 'water'), ('Shiksha Setu', 'education'), ('Arogya Mitra', 'health'),
        ('Van Raksha Trust', 'forests'), ('Krishi Saathi', 'agriculture'), ('Nari Shakti Collective', 'women'),
        ('Saaf Hawa Initiative', 'air quality'), ('Bal Vikas Kendra', 'child nutrition')]
TOPICS = {  # topic -> subjects of real correspondence about it, and its key word
    'water': ['Check dam desilting plan', 'Borewell water quality results', 'Village water committee meeting', 'Rainwater harvesting tanks: site list'],
    'education': ['Teacher training workshop agenda', 'Library books for Class 5', 'Learning outcomes baseline', 'Scholarship shortlist'],
    'health': ['Anaemia screening camp', 'ASHA worker refresher training', 'TB patient follow-up list', 'Mobile clinic route'],
    'forests': ['Sapling survival count', 'Fire line clearing before summer', 'Forest rights claims status', 'Nursery seed collection'],
    'agriculture': ['Soil testing results', 'Seed distribution for rabi', 'Farmer field school schedule', 'Crop insurance claims'],
    'women': ['SHG loan repayment status', 'Tailoring course batch', 'Women leaders meeting', 'Legal aid camp'],
    'air quality': ['Sensor calibration visit', 'Crop burning awareness drive', 'Monthly AQI report', 'School clean air pledge'],
    'child nutrition': ['Anganwadi growth monitoring data', 'Take-home ration audit', 'Mid-day meal menu review', 'Stunting survey plan'],
}
ROUTINE = ['Travel reimbursement', 'Office rent', 'Laptop repair', 'Leave application', 'Team lunch', 'Payroll query',
           'Courier pickup', 'Printer toner', 'Insurance renewal', 'Visitor passes']
BULK = [('Devex', 'newsletter@devex.example', 'Devex Newswire'), ('LinkedIn', 'notifications@linkedin.example', 'New connections'),
        ('Canva', 'no-reply@canva.example', 'Your designs this week'), ('IDR', 'hello@idronline.example', 'India Development Review weekly'),
        ('Google Groups', 'digest@googlegroups.example', 'Partner network digest')]
FOLDERS = ['Reports', 'Proposals', 'Admin', 'Field photos', 'Board', 'Research', 'Finance', 'Training material']
SHEET_KINDS = ['attendance', 'distribution', 'beneficiaries', 'budget', 'donors', 'partners', 'inventory']
VILLAGES = ['Ambegaon', 'Bhimashankar', 'Chakan', 'Daund', 'Indapur', 'Jejuri', 'Lonavala', 'Manchar', 'Narayangaon', 'Saswad']


def make_messy(df, R, title, kind):
    """What sync makes of a sheet with a title row, a blank row, the real header as data, and subtotal rows:
    columns become the title and 'Unnamed: n', exactly as pandas reads it with the first row as header."""
    import io
    rows = df.astype(str).values.tolist()
    if kind == 'budget':  # some amounts as text with Rs and commas, and a total row
        for r in rows:
            if R.random() < 0.3 and r[2].isdigit():
                r[2] = f'Rs {int(r[2]):,}'
        rows.append(['TOTAL', '', '', ''])
    else:  # subtotal rows per village
        out = []
        for v in sorted({r[1] for r in rows}):
            grp = [r for r in rows if r[1] == v]
            out += grp + [[f'SUBTOTAL - {v}', v, '', str(len(grp))] + [''] * (len(df.columns) - 4)]
        rows = out
    grid = [[title] + [''] * (len(df.columns) - 1), [''] * len(df.columns), list(df.columns)] + rows
    buf = io.BytesIO()
    pd.DataFrame(grid).to_excel(buf, header=False, index=False)
    buf.seek(0)
    got = pd.read_excel(buf, dtype=str).dropna(how='all').fillna('')
    got.columns = [re.sub(r'\s+', ' ', str(c)).strip() for c in got.columns]
    return got


def build(seed, out):
    R = random.Random(seed)
    today = rs.now().date()
    org, focus = ORGS[seed % len(ORGS)]
    dom = re.sub(r'[^a-z]', '', org.lower())[:12] + '.org'
    me_first = R.choice(FIRST)
    me = f'{me_first.lower()}@{dom}'
    people = []
    for k in range(14):
        f, l = R.choice(FIRST), R.choice(LAST)
        internal = k < 5
        people.append((f'{f} {l}', f'{f.lower()}.{l.lower()}@{dom if internal else R.choice(["gov.example", "partner.example", "funder.example", "mail.example", "univ.example"])}', internal))
    at = lambda d, h=10: dt.datetime.combine(d, dt.time(h, R.randint(0, 59)))
    mail, ev, guests, files, texts = [], [], [], [], {}

    def m(day, who, subject, body, direction='in', thread=None, bulk=False, cal=False):
        mid = f'm{len(mail) + 1:04d}'
        frm = ('Me', me) if direction == 'out' else who
        mail.append(dict(id=mid, thread_id=thread or f't{mid}', account=me, date=at(day, R.randint(8, 19)), direction=direction,
                         from_addr=frm[1], from_name=frm[0], to_addrs=who[1] if direction == 'out' else me, subject=subject,
                         snippet=body[:140], body_text=body, gmail_labels='SENT' if direction == 'out' else 'INBOX',
                         is_unread=R.random() < 0.2, is_bulk=bulk, is_calendar_notice=cal, fetched_at=rs.local(rs.now())))
        return mail[-1]['thread_id']
    topics = [focus] + R.sample([t for t in TOPICS if t != focus], 2)
    for k in range(70):
        day = today - dt.timedelta(days=R.randint(0, 50))
        who = R.choice(people)
        r = R.random()
        if r < 0.45:
            tp = R.choice(topics)
            subj = R.choice(TOPICS[tp])
            t = m(day, who[:2], subj, f'About {subj.lower()}: please see the details and let me know by next week.')
            if R.random() < 0.4:
                m(day + dt.timedelta(days=1), who[:2], 'Re: ' + subj, 'Thanks, noted. Will do.', 'out', thread=t)
        else:
            m(day, who[:2], R.choice(ROUTINE), 'Routine admin message.')
    for k in range(25):
        n, a, s = R.choice(BULK)
        m(today - dt.timedelta(days=R.randint(0, 50)), (n, a), s, 'Unsubscribe any time.', bulk=True)
    for k in range(5):
        m(today - dt.timedelta(days=R.randint(0, 30)), ('Google Calendar', 'calendar@google.example'),
          R.choice(['Accepted: ', 'Declined: ', 'Invitation: ']) + R.choice(['Review meeting', 'Partner call', 'Field visit']), 'Notice.', cal=True)
    # calendar
    titles = ['Partner call', 'Field visit', 'Donor meeting', 'Review meeting', 'Training session', 'Board meeting',
              'Community meeting', 'Workshop'] + [s for tp in topics for s in TOPICS[tp][:1]]
    for k in range(30):
        d = today + dt.timedelta(days=R.randint(-30, 30))
        gs = [p[1] for p in R.sample(people, R.randint(0, 4))]
        eid = f'e{len(ev) + 1:04d}'
        ev.append(dict(id=eid, account=me, start=at(d, R.randint(9, 17)), end=None, all_day=False, title=R.choice(titles),
                       location=R.choice(VILLAGES + ['Office', 'Zoom']), organizer=R.choice([me, me, gs[0] if gs else me]),
                       my_response=R.choice(['accepted', 'accepted', 'accepted', 'declined', 'tentative', 'needsAction']),
                       guests=', '.join(gs), description='', fetched_at=rs.local(rs.now())))
        ev[-1]['end'] = ev[-1]['start'] + dt.timedelta(minutes=R.choice([30, 60, 120]))
        guests += [dict(event_id=eid, account=me, email=g, response=R.choice(['accepted', 'needsAction'])) for g in gs]
    d = today - dt.timedelta(days=21)
    while d < today + dt.timedelta(days=14):
        if d.weekday() == 0:
            ev.append(dict(id=f'e{len(ev) + 1:04d}', account=me, start=at(d, 10), end=at(d, 11), all_day=False, title='Weekly team meeting',
                           location='Office', organizer=me, my_response='accepted', guests='', description='', fetched_at=rs.local(rs.now())))
        d += dt.timedelta(days=1)
    # drive
    fold = R.sample(FOLDERS, 5)

    def f(name, kind, mime, path, text=None, owner=None):
        fid = f'f{len(files) + 1:04d}'
        files.append(dict(id=fid, account=me, name=name, kind=kind, mime=mime, folder=path.split('/')[-1], path=path,
                          size=0 if kind in ('folder', 'doc', 'sheet') else R.randint(20000, 3000000),
                          modified=at(today - dt.timedelta(days=R.randint(1, 90))), owner=owner or R.choice([me, me, people[0][1], people[1][1]]),
                          shared=False, taken_at='', width=None, height=None, fetched_at=rs.local(rs.now())))
        if text:
            texts[fid] = text
        return fid
    for fo in fold:
        f(fo, 'folder', 'application/vnd.google-apps.folder', 'My Drive', owner=me)
    for k in range(22):
        tp = R.choice(topics)
        subj = R.choice(TOPICS[tp])
        kind = R.choice(['pdf', 'doc', 'doc', 'pdf', 'slides'])
        name = f'{subj} {R.choice(["2025", "2026", "draft", "final", "v2"])}' + ('.pdf' if kind == 'pdf' else '')
        f(name, kind, {'pdf': 'application/pdf', 'doc': 'application/vnd.google-apps.document',
                       'slides': 'application/vnd.google-apps.presentation'}[kind], f'My Drive/{R.choice(fold)}',
          text=f'{subj}. This document covers {tp}: {R.choice(VILLAGES)} and {R.choice(VILLAGES)}, '
               f'{R.randint(20, 400)} families, a budget of Rs {R.randint(2, 90)} lakh and next steps for the {R.choice(["monsoon", "winter", "summer"])}.')
    photo_folder = 'Field photos' if 'Field photos' in fold else fold[-1]
    for k in range(R.randint(5, 15)):
        f(f'IMG_{R.randint(1000, 9999)}.jpg', 'image', 'image/jpeg', f'My Drive/{photo_folder}')
    sheets = []
    messy = seed >= 5  # later worlds: spreadsheets as people really make them (title rows, subtotals, text numbers)
    for sk in R.sample(SHEET_KINDS, 3):
        n = R.randint(15, 150)
        if sk in ('attendance', 'beneficiaries', 'distribution'):
            df = pd.DataFrame([{'Name': f'{R.choice(FIRST)} {R.choice(LAST)}', 'Village': R.choice(VILLAGES),
                                'Gender': R.choice(['F', 'M']), 'Age': str(R.randint(12, 70)),
                                ('Sessions' if sk == 'attendance' else 'Items' if sk == 'distribution' else 'Scheme'):
                                    str(R.randint(1, 12)) if sk != 'beneficiaries' else R.choice(['PMAY', 'MGNREGA', 'PM-KISAN', 'None'])}
                               for _ in range(n)])
        elif sk == 'budget':
            df = pd.DataFrame([{'Line item': R.choice(['Salaries', 'Travel', 'Materials', 'Training', 'Rent', 'Events']),
                                'Month': f'2026-{R.randint(1, 11):02d}', 'Planned': str(R.randrange(10000, 200000, 500)),
                                'Spent': R.choice([str(R.randrange(10000, 200000, 500)), f'Rs {R.randrange(10000, 200000, 500):,}', ''])} for _ in range(n)])
        else:
            df = pd.DataFrame([{'Name': f'{R.choice(FIRST)} {R.choice(LAST)}', 'Email': f'contact{k}@{R.choice(["csr", "trust", "fund"])}.example',
                                'Organisation': R.choice(['Trust', 'Foundation', 'CSR', 'Agency']) + f' {k}',
                                'Status': R.choice(['Active', 'Lapsed', 'Prospect'])} for k in range(min(n, 40))])
        name = f'{sk.title()} {R.choice(["2026", "tracker", "list", "register"])}'
        if messy and sk in ('attendance', 'beneficiaries', 'distribution', 'budget'):
            df = make_messy(df, R, f'{org} - {name}', sk)
        sheets.append((name, df, f(name, 'sheet', 'application/vnd.google-apps.spreadsheet', f'My Drive/{R.choice(fold)}')))
    # write
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'store.duckdb').unlink(missing_ok=True)
    con = rs.connect(str(out))
    for tbl, rows in [('mail', mail), ('events', ev), ('event_guests', guests), ('files', files)]:
        if rows:
            con.register('df_in', pd.DataFrame(rows))
            con.execute(f'INSERT INTO {tbl} BY NAME SELECT * FROM df_in')
            con.unregister('df_in')
    taken = set()
    for name, df, fid in sheets:
        tbl = rs._slug(name, taken)
        taken.add(tbl)
        con.register('df_in', df.astype(str))
        con.execute(f'CREATE OR REPLACE TABLE "{tbl}" AS SELECT row_number() OVER () AS row_no, * FROM df_in')
        con.unregister('df_in')
        con.execute('INSERT OR REPLACE INTO sheets VALUES (?,?,?,?,?,?,?,?)',
                    [name, fid, 'Sheet1', 0, tbl, json.dumps(list(df.columns)), len(df), rs.local(rs.now())])
    for fid, text in texts.items():
        mod, kind = con.execute('SELECT modified, kind FROM files WHERE id = ?', [fid]).fetchone()
        con.execute('INSERT OR REPLACE INTO file_text VALUES (?,?,?,?)', [fid, mod, 1 if kind == 'pdf' else None, text])
        con.execute('INSERT OR REPLACE INTO file_pages VALUES (?,?,?)', [fid, 1, text])
    for _, _, fid in sheets:
        rs.file_text(con, me, fid)
    con.close()
    json.dump({'seed': seed, 'org': org, 'me': me, 'focus': focus, 'topics': topics}, open(out / 'world.json', 'w'))
    return me


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(build(a.seed, os.path.expanduser(a.out)))
