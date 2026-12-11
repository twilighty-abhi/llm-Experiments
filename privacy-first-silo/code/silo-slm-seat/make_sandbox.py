"""Build a synthetic idli sandbox shaped like docs/examples.md, plus a task bank with checkable answers.

Everything is made up (an NGO, "Vanya Jeevi Trust"): mail with conservation correspondence and decoys, newsletters,
calendar notices, a Leads sheet and replies from some leads, calendar events with guests and RSVPs, a Drive tree with
documents (text included), photos and spreadsheets, including a messy irrigation-grant workbook with title rows,
subtotals, text numbers, monthly incomes and duplicate uploads. No Google account and no real data are involved, so
frontier models can sit in the 9B's seat without anything private leaving the machine.

Dates are relative to today, so build it on the day you run it.

    core/.venv/bin/python benchmarks/slm_seat/make_sandbox.py --out ~/idli-sbx/slm-seat
"""
import argparse, datetime as dt, json, os, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'core'
sys.path.insert(0, str(CORE))
ME = 'asha@vanyajeevi.org'
os.environ.setdefault('IDLI_GOOGLE_ACCOUNT', ME)
import pandas as pd  # noqa: E402
from lib import recstore as rs  # noqa: E402

R = random.Random(11)
TODAY = rs.now().date()
LW0, LW1 = rs.day_range('last week')            # [Mon, next Mon)
TW0, TW1 = rs.day_range('this week')
NW0, NW1 = rs.day_range('next week')
TM0, TM1 = rs.day_range('this month')
NEXT_MON = rs.day_range('next monday')[0]


def at(day, h=10, m=0):
    return dt.datetime.combine(day, dt.time(h, m))


def in_lw(i):  # a weekday in last week
    return LW0 + dt.timedelta(days=i)


PEOPLE = {
    'ravi': ('Ravi Kulkarni', 'ravi.kulkarni@forest.gov.example'),
    'meera': ('Dr. Meera Iyer', 'meera@wildlife-institute.example'),
    'sanjay': ('Sanjay Patil', 'sanjay@grasslandtrust.example'),
    'kavya': ('Kavya Rao', 'kavya.rao@mangrovecell.example'),
    'anita': ('Anita Desai', 'anita@tatatrusts.example'),
    'rohan': ('Rohan Mehta', 'rohan@azimpremji.example'),
    'priya': ('Priya Nair', 'priya@vanyajeevi.org'),
    'arjun': ('Arjun Shinde', 'arjun@vanyajeevi.org'),
    'deepa': ('Deepa Joshi', 'accounts@vanyajeevi.org'),
    'vendor': ('Sai Motors', 'billing@saimotors.example'),
    'panther': ('Panther Dynamics', 'licensing@pantherdynamics.example'),
    'friend': ('Kiran', 'kiran.b@mail.example'),
}
LEADS = [('Nikhil Bhosale', 'nikhil@agrostart.example', 'AgroStart'), ('Fatima Sheikh', 'fatima@ruralwomen.example', 'Rural Women Forum'),
         ('Vikram Singh', 'vikram@csrfund.example', 'CSR Fund India'), ('Lakshmi Menon', 'lakshmi@edufoundation.example', 'Edu Foundation'),
         ('Rahul Gupta', 'rahul@solarvillage.example', 'Solar Village'), ('Sunita Pawar', 'sunita@watershed.example', 'Watershed Org'),
         ('Imran Khan', 'imran@ngoalliance.example', 'NGO Alliance'), ('Neha Kapoor', 'neha@greencap.example', 'GreenCap')]
REPLIED = {'Nikhil Bhosale', 'Fatima Sheikh', 'Lakshmi Menon', 'Sunita Pawar', 'Neha Kapoor'}
BULK = [('Mongabay India', 'newsletter@mongabay.example', 'Mongabay India weekly: forests, wildlife and climate'),
        ('LinkedIn', 'notifications-noreply@linkedin.example', 'You appeared in 9 searches this week'),
        ('DevSector Digest', 'digest@googlegroups.example', 'DevSector digest: 14 new messages'),
        ('Zoom', 'no-reply@zoom.example', 'Your cloud recording is now available')]

MAIL = []


def mail(day, h, who, subject, body, direction='in', thread=None, bulk=False, cal=False, to=None):
    name, addr = PEOPLE[who] if who in PEOPLE else who
    mid = f'm{len(MAIL) + 1:04d}'
    frm = (('Asha Kulkarni', ME) if direction == 'out' else (name, addr))
    MAIL.append(dict(id=mid, thread_id=thread or f't{mid}', account=ME, date=at(day, h, R.randint(0, 59)), direction=direction,
                     from_addr=frm[1], from_name=frm[0], to_addrs=(to or (addr if direction == 'out' else ME)), subject=subject,
                     snippet=body[:140], body_text=body, gmail_labels='SENT' if direction == 'out' else 'INBOX',
                     is_unread=False, is_bulk=bulk, is_calendar_notice=cal, fetched_at=rs.local(rs.now())))
    return MAIL[-1]['thread_id']


def build_mail():
    C = {}  # conservation threads: key -> (subject, in last week?)
    t = mail(in_lw(0), 9, 'ravi', 'Camera-trap survey schedule for Tadoba buffer',
             'Dear Asha, the forest department plans the camera-trap survey of tigers and leopards in the Tadoba buffer from '
             'the 15th. Can your field team cover the four eastern beats? Regards, Ravi')
    mail(in_lw(1), 11, 'ravi', 'Re: Camera-trap survey schedule for Tadoba buffer',
         'Yes, Arjun and two volunteers can cover the eastern beats. We will bring 12 camera traps.', 'out', thread=t)
    C['camera'] = 'Camera-trap survey schedule for Tadoba buffer'
    mail(in_lw(1), 15, 'meera', 'Elephant corridor mapping: draft report comments',
         'Asha, attached are my comments on the elephant corridor mapping draft. The connectivity analysis between the two '
         'reserves needs the 2025 land-use layer. Best, Meera')
    C['elephant'] = 'Elephant corridor mapping: draft report comments'
    t = mail(in_lw(2), 10, 'sanjay', 'Grassland restoration site visit (Banni)',
             'Hi Asha, can we fix the Banni grassland restoration site visit? We want to check grass cover after Prosopis removal.')
    mail(in_lw(2), 18, 'sanjay', 'Re: Grassland restoration site visit (Banni)',
         'Thursday works. We will also look at the seed plots and the grazing exclosures.', 'out', thread=t)
    C['banni'] = 'Grassland restoration site visit (Banni)'
    mail(in_lw(3), 9, 'arjun', 'Leopard conflict incident near Junnar',
         'A leopard took a calf near Junnar last night. Villagers are angry. I have informed the range forest officer and we '
         'will visit tomorrow to document it and discuss compensation and night-time livestock enclosures.')
    C['leopard'] = 'Leopard conflict incident near Junnar'
    # conservation, but not last week
    mail(TW0 if TW0 < TODAY else TODAY, 9, 'priya', 'Volunteers for the wildlife census',
         'We need 20 volunteers for the wildlife census in January. Can you share the call on our channels?')
    mail(LW0 - dt.timedelta(days=5), 12, 'kavya', 'Mangrove plantation survival data',
         'Sharing the mangrove plantation survival data for Q3: 71 percent survival at the creek sites.')
    # decoys in last week
    mail(in_lw(1), 13, 'arjun', 'Drip irrigation endline data: cleaning',
         'The endline survey sheet has duplicate uploads from the tablet sync and some monthly incomes. I will clean it.')
    mail(in_lw(2), 12, 'priya', 'School visit plan: Khed ZP school',
         'Plan for the school visit: water and sanitation session for grade 6 and 7, then a teacher meeting.')
    mail(in_lw(3), 16, 'panther', 'Panther Dynamics license renewal',
         'Your Panther Dynamics analytics license renews on the 31st. Reply to confirm the number of seats.')
    mail(in_lw(4), 8, ('Tiger Balm Store', 'orders-noreply@tigerbalm.example'), 'Your Tiger Balm order has shipped',
         'Your order of 3 jars has shipped and will arrive in 2 days.', bulk=True)
    mail(in_lw(0), 14, 'deepa', 'Audit documents needed by Friday', 'Please send the travel bills and the grant ledgers by Friday.')
    mail(in_lw(4), 17, 'vendor', 'Invoice 2231 for the field vehicle', 'Invoice 2231 for servicing the field jeep: Rs 18,400.')
    mail(in_lw(3), 20, 'friend', 'Lunch on Saturday?', 'Free for lunch on Saturday?')
    # the school visit thread: one I sent this month
    t = mail(TM0 + dt.timedelta(days=1), 10, 'priya', 'School visit: dates for Khed ZP school', 'Can we do the school visit next Thursday?')
    mail(TM0 + dt.timedelta(days=1), 15, 'priya', 'Re: School visit: dates for Khed ZP school', 'Next Thursday is fine. I will bring the kits.', 'out', thread=t)
    # funders
    mail(in_lw(0) - dt.timedelta(days=9), 11, 'anita', 'Funder call: Q1 grant report', 'Can we schedule the Q1 report call?')
    mail(in_lw(2) - dt.timedelta(days=12), 11, 'rohan', 'Proposal feedback', 'Some feedback on the education proposal.')
    # leads: an outreach email to each, replies from some
    for i, (name, addr, org) in enumerate(LEADS):
        d = LW0 - dt.timedelta(days=14 - i)
        t = mail(d, 10, (name, addr), f'Introduction: Vanya Jeevi Trust and {org}',
                 f'Dear {name.split()[0]}, I lead partnerships at Vanya Jeevi Trust and would love to explore working with {org}.',
                 'out', to=addr)
        if name in REPLIED:
            mail(d + dt.timedelta(days=2 + i % 3), 9, (name, addr), f'Re: Introduction: Vanya Jeevi Trust and {org}',
                 'Thanks Asha, happy to talk. Would a call on Thursday at 4 pm work?' if i % 2 == 0 else
                 'Thank you for reaching out. Let us connect after the 20th.', thread=t)
    # Priya is the top human sender: many routine emails
    for k in range(16):
        d = TODAY - dt.timedelta(days=R.randint(1, 40))
        mail(d, R.randint(8, 18), 'priya', R.choice(['Weekly field update', 'Volunteer roster changes', 'Travel reimbursement',
                                                     'Re: training schedule', 'Photos from the field']), 'Routine update.')
    for k in range(7):
        mail(TODAY - dt.timedelta(days=R.randint(1, 40)), 12, 'arjun', R.choice(['Field jeep booking', 'Re: survey forms']), 'Routine.')
    # bulk mail and calendar notices
    for k in range(26):
        name, addr, subj = BULK[k % len(BULK)]
        mail(TODAY - dt.timedelta(days=R.randint(0, 40)), 6, (name, addr), subj, 'Unsubscribe at any time.', bulk=True)
    for subj in ['Accepted: Tiger census planning', 'Invitation: Funder call with Tata Trusts', 'Declined: Panel on CSR in conservation']:
        mail(in_lw(R.randint(0, 4)), 7, ('Google Calendar', 'calendar-notification@google.example'), subj, 'Calendar notice.', cal=True)
    return C


EVENTS, GUESTS = [], []


def event(start, minutes, title, guests=(), resp='accepted', organizer=ME, location='', desc=''):
    eid = f'e{len(EVENTS) + 1:04d}'
    EVENTS.append(dict(id=eid, account=ME, start=start, end=start + dt.timedelta(minutes=minutes), all_day=False, title=title,
                       location=location, organizer=organizer, my_response=resp, guests=', '.join(guests), description=desc,
                       fetched_at=rs.local(rs.now())))
    for g in guests:
        GUESTS.append(dict(event_id=eid, account=ME, email=g, response='accepted'))


def build_events():
    census_guests = [PEOPLE['ravi'][1], PEOPLE['meera'][1], PEOPLE['priya'][1]]
    event(at(NEXT_MON, 11), 90, 'Tiger census planning', census_guests, location='Forest office, Chandrapur')
    event(at(NW0 + dt.timedelta(days=1), 15), 60, 'Funder call: Tata Trusts', [PEOPLE['anita'][1]], resp='needsAction',
          organizer=PEOPLE['anita'][1])
    school = NW0 + dt.timedelta(days=3)
    event(at(school, 10), 180, 'School visit: Khed ZP school', [PEOPLE['priya'][1]], location='Khed')
    event(at(in_lw(3), 9), 480, 'Field visit: Banni grasslands', [PEOPLE['sanjay'][1]], location='Banni')
    event(at(in_lw(2), 16), 60, 'Panel on CSR in conservation', ['events@csrforum.example'], resp='declined',
          organizer='events@csrforum.example')
    event(at(TW0 + dt.timedelta(days=4), 17), 60, 'Webinar: drone mapping for forests', ['webinars@dronemap.example'],
          resp='declined', organizer='webinars@dronemap.example')
    event(at(in_lw(4), 14), 120, 'Board meeting', [PEOPLE['deepa'][1], PEOPLE['priya'][1]])
    event(at(TODAY - dt.timedelta(days=20), 15), 60, 'Funder call: Azim Premji Foundation', [PEOPLE['rohan'][1]])
    d = TODAY - dt.timedelta(days=42)
    while d < TODAY + dt.timedelta(days=21):  # the daily standup, one row per instance
        if d.weekday() < 5:
            event(at(d, 9, 30), 15, 'Team standup', [PEOPLE['priya'][1], PEOPLE['arjun'][1]])
        d += dt.timedelta(days=1)
    return {'school_day': school, 'census_guests': census_guests}


def irrigation_workbook(path):
    """A synthetic copy of the messy grant workbook: title rows, subtotals, text numbers, monthly, duplicates."""
    first = ['Sunil', 'Rekha', 'Ganesh', 'Anita', 'Mahesh', 'Savita', 'Prakash', 'Jyoti', 'Dattatray', 'Mangal', 'Vitthal',
             'Shobha', 'Balu', 'Kusum', 'Raju', 'Nanda']
    last = ['Jadhav', 'Pawar', 'More', 'Shinde', 'Kale', 'Gaikwad', 'Bhosale', 'Thorat', 'Salunkhe', 'Wagh']
    blocks = ['Khed', 'Shirur', 'Junnar', 'Bhor']
    enr, hh = [], []
    n = 0
    for b in blocks:
        rows = []
        for k in range(18):
            n += 1
            hid = f'HH-{n:03d}'
            grp = 'Grant' if k < 12 else 'Control'
            land = round(R.uniform(0.5, 4.5), 1)
            inc = R.randrange(42000, 98000, 100)
            style = R.random()
            cell = inc if style < 0.6 else (f'Rs {inc:,}' if style < 0.8 else f'{inc:,}')
            rows.append([hid, f'{R.choice(first)} {R.choice(last)}', b, grp, land, cell])
            hh.append(dict(hid=hid, block=b, group=grp, land=land, base=inc))
        enr += rows
        enr.append([f'SUBTOTAL - {b}', '', b, 'All', round(sum(r[4] for r in rows), 1), sum(h['base'] for h in hh if h['block'] == b)])
    enr.append(['GRAND TOTAL', '', 'All Blocks', 'All', round(sum(h['land'] for h in hh), 1), sum(h['base'] for h in hh)])
    crops = ['Onion', 'Tomato', 'Wheat', 'Bajra', 'Pomegranate', 'Groundnut']
    end = []
    migrated = set(R.sample([h['hid'] for h in hh], 4))
    for h in hh:
        if h['hid'] in migrated:
            end.append([h['hid'], 'Migrated', '-', '', 'Family migrated to city before endline'])
            h['status'] = 'Migrated'
            continue
        inc = int(h['base'] * R.uniform(0.9, 1.35) // 100 * 100)
        crop = 'Onion' if R.random() < 0.3 else R.choice(crops)
        h.update(status='Completed', end=inc, crop=crop)
        if h['block'] == 'Bhor' and R.random() < 0.45:
            cell = f'{inc // 12:,}/mo'
            h['end'] = (inc // 12) * 12
        else:
            cell = inc if R.random() < 0.6 else f'Rs {inc:,}'
        end.append([h['hid'], 'Completed', cell, crop, 'Verified at home visit'])
    for d in R.sample([r for r in end if r[1] == 'Completed'], 2):
        end.append(list(d[:4]) + ['Duplicate upload from tablet sync'])
    with pd.ExcelWriter(path) as xw:
        for name, title, cols, rows in [
            ('Enrollment_2025', 'Drip-Irrigation & Micro-Grant Program - Baseline Enrollment (2025)',
             ['Household_ID', 'Head_Name', 'Block', 'Group', 'Land_Acres', 'Baseline_Annual_Income'], enr),
            ('Endline_Survey_2026', 'Endline Survey (2026) - field team upload',
             ['Household_ID', 'Survey_Status', 'Endline_Income', 'Primary_Crop', 'Field_Notes'], end)]:
            df = pd.DataFrame([[title] + [None] * (len(cols) - 1), [None] * len(cols), cols] + rows)
            df.to_excel(xw, sheet_name=name, header=False, index=False)
    return hh


def build_files(sbx):
    files, texts = [], {}

    def f(name, kind, mime, path, size=20000, owner=ME, days_ago=10, text=None, fid=None):
        fid = fid or f'f{len(files) + 1:04d}'
        files.append(dict(id=fid, account=ME, name=name, kind=kind, mime=mime, folder=path.split('/')[-1] if path else '',
                          path=path, size=size, modified=at(TODAY - dt.timedelta(days=days_ago), 12), owner=owner,
                          shared=owner != ME, taken_at='', width=None, height=None, fetched_at=rs.local(rs.now())))
        if text:
            texts[fid] = text
        return fid
    PDF, DOC, IMG = 'application/pdf', 'application/vnd.google-apps.document', 'image/jpeg'
    for folder in ['Field reports', 'Grants', 'Research papers', 'Photos 2026', 'Admin']:
        f(folder, 'folder', 'application/vnd.google-apps.folder', 'My Drive', size=0)
    f('Elephant corridor mapping - draft.pdf', 'pdf', PDF, 'My Drive/Research papers', text=
      'Elephant corridor mapping, draft. We map elephant corridors between the two reserves using GPS collar data and the 2025 '
      'land-use layer. Corridor connectivity is broken at three highway crossings. Recommendations: underpasses, crop '
      'compensation and community watch groups along the corridors.')
    f('Camera trap protocol.pdf', 'pdf', PDF, 'My Drive/Research papers', text=
      'Camera trap protocol for tiger and leopard surveys: one trap pair per 2 sq km grid, 40 trap nights, check every 7 days.')
    f('Grassland restoration report 2026', 'doc', DOC, 'My Drive/Field reports', text=
      'Grassland restoration report, Banni, 2026. We removed Prosopis juliflora from 120 hectares, reseeded native grasses and '
      'built grazing exclosures with the herders. Grass cover rose from 18 to 46 percent; 64 percent of seeded plots '
      'established. Next year: rotational grazing plans with three villages.')
    f('Leopard conflict SOP', 'doc', DOC, 'My Drive/Field reports', text=
      'Standard operating procedure for human-leopard conflict: inform the range office, document within 24 hours, '
      'support compensation claims, promote predator-proof night enclosures for livestock.')
    for m in ['Field report Sep 2026.pdf', 'Field report Oct 2026.pdf', 'Field report Nov 2026.pdf', 'Mangrove monitoring Q3.pdf']:
        f(m, 'pdf', PDF, 'My Drive/Field reports', text=f'{m[:-4]}: monthly field activities, villages visited, volunteers, '
          'issues and next steps.')
    f('Tata Trusts proposal 2027', 'doc', DOC, 'My Drive/Grants', owner=PEOPLE['priya'][1], text=
      'Proposal to Tata Trusts for 2027: water security and livelihoods in Pune district, with a small component on '
      'reducing crop losses near an elephant corridor. Budget Rs 48 lakh over two years.')
    f('Drip irrigation endline summary', 'doc', DOC, 'My Drive/Grants', text=
      'Drip irrigation micro-grant: endline summary. Grant households report higher onion and pomegranate incomes.')
    f('Board minutes Nov 2026', 'doc', DOC, 'My Drive/Admin', text='Board minutes: approved the audit plan and the 2027 budget.')
    f('Travel policy.pdf', 'pdf', PDF, 'My Drive/Admin', text='Travel policy: sleeper class trains, Rs 1,500 per day allowance.')
    for k in range(12):
        f(f'IMG_{2400 + k}.jpg', 'image', IMG, 'My Drive/Photos 2026', size=2_400_000)
    # spreadsheets: (name, tabs: [(tab, DataFrame)]) ingested the way sync_sheets reads them (first row = header, text)
    sheets = []
    leads = pd.DataFrame([{'Name': n, 'Email': e, 'Organisation': o, 'Stage': 'Intro sent'} for n, e, o in LEADS])
    sheets.append(('Leads (outreach)', [('Contacts', leads)], f('Leads (outreach)', 'sheet',
                                                                 'application/vnd.google-apps.spreadsheet', 'My Drive/Grants')))
    vill = ['Junnar', 'Khed', 'Shirur', 'Bhor', 'Ambegaon']
    roster = pd.DataFrame([{'Name': f'Volunteer {k + 1}', 'Phone': f'98{R.randint(10000000, 99999999)}',
                            'Village': vill[k % 5] if k % 7 else 'Junnar', 'Skill': R.choice(['survey', 'first aid', 'driving', 'teaching']),
                            'Joined': f'2026-{R.randint(1, 11):02d}-{R.randint(1, 28):02d}'} for k in range(120)])
    sheets.append(('Volunteer roster', [('Sheet1', roster)], f('Volunteer roster', 'sheet',
                                                               'application/vnd.google-apps.spreadsheet', 'My Drive/Admin')))
    xlsx = Path(sbx) / 'irrigation_grant_impact_2026.xlsx'
    hh = irrigation_workbook(xlsx)
    tabs = [(str(t), df) for t, df in pd.read_excel(xlsx, dtype=str, sheet_name=None).items()]  # exactly like sync
    sheets.append(('irrigation_grant_impact_2026.xlsx', tabs, f('irrigation_grant_impact_2026.xlsx', 'sheet',
                   'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'My Drive/Grants')))
    return files, texts, sheets, hh, roster


def write_store(sbx, files, texts, sheets):
    sbx = Path(sbx)
    if (sbx / 'store.duckdb').exists():
        (sbx / 'store.duckdb').unlink()
    con = rs.connect(str(sbx))
    for tbl, rows in [('mail', MAIL), ('events', EVENTS), ('event_guests', GUESTS), ('files', files)]:
        df = pd.DataFrame(rows)
        con.register('df_in', df)
        con.execute(f'INSERT INTO {tbl} BY NAME SELECT * FROM df_in')
        con.unregister('df_in')
    taken = set()
    for name, tabs, fid in sheets:
        for ti, (tab, df) in enumerate(tabs):
            df = df.dropna(how='all').fillna('').astype(str)
            df.columns = rs._unique([re.sub(r'\s+', ' ', str(c)).strip() or f'col{j + 1}' for j, c in enumerate(df.columns)])
            tbl = rs._slug(name if ti == 0 else f'{name} {tab}', taken)
            taken.add(tbl)
            con.register('df_in', df)
            con.execute(f'CREATE OR REPLACE TABLE "{tbl}" AS SELECT row_number() OVER () AS row_no, * FROM df_in')
            con.unregister('df_in')
            con.execute('INSERT OR REPLACE INTO sheets VALUES (?,?,?,?,?,?,?,?)',
                        [name, fid, tab, ti, tbl, json.dumps(list(df.columns)), len(df), rs.local(rs.now())])
    for fid, text in texts.items():  # the text sync would have read, so search, get --text and summarise work offline
        mod = con.execute('SELECT modified FROM files WHERE id = ?', [fid]).fetchone()[0]
        kind = con.execute('SELECT kind FROM files WHERE id = ?', [fid]).fetchone()[0]
        con.execute('INSERT OR REPLACE INTO file_text VALUES (?,?,?,?)', [fid, mod, 1 if kind == 'pdf' else None, text])
        con.execute('INSERT OR REPLACE INTO file_pages VALUES (?,?,?)', [fid, 1, text])
    for _, _, fid in sheets:
        rs.file_text(con, ME, fid)  # sheets: the text of every tab, from the tables above (no network)
    con.close()


def tasks(C, ev, hh, roster):
    def count_in(where):
        return sum(1 for m in MAIL if where(m))
    lw = lambda m: LW0 <= m['date'].date() < LW1
    tm = lambda m: TM0 <= m['date'].date() < TM1
    inc_lw_all = count_in(lambda m: lw(m) and m['direction'] == 'in')
    inc_lw_human = count_in(lambda m: lw(m) and m['direction'] == 'in' and not m['is_bulk'] and not m['is_calendar_notice'])
    inc_lw_nobulk = count_in(lambda m: lw(m) and m['direction'] == 'in' and not m['is_bulk'])
    bulk_tm = count_in(lambda m: tm(m) and m['is_bulk'])
    from collections import Counter
    top = Counter(m['from_addr'] for m in MAIL if m['direction'] == 'in').most_common(3)
    assert top[0][0] == PEOPLE['priya'][1], top
    nw_events = sum(1 for e in EVENTS if NW0 <= e['start'].date() < NW1)
    nw_nonstandup = sum(1 for e in EVENTS if NW0 <= e['start'].date() < NW1 and e['title'] != 'Team standup')
    comp = [h for h in hh if h['status'] == 'Completed']
    crop_top = Counter(h['crop'] for h in comp).most_common(2)
    assert crop_top[0][1] > crop_top[1][1]
    junnar = int((roster.Village == 'Junnar').sum())
    not_replied = [l for l in LEADS if l[0] not in REPLIED]
    replied = [l for l in LEADS if l[0] in REPLIED]
    T = [
        # ---- mail: lookups
        dict(id='M01', kind='lookup', site='mail', turns=['how many emails did I get last week?'],
             check={'count': [inc_lw_all, inc_lw_nobulk, inc_lw_human]}),
        dict(id='M02', kind='lookup', site='mail', turns=['who emails me the most?'],
             check={'includes': [[PEOPLE['priya'][1], 'Priya']]}),
        dict(id='M03', kind='lookup', site='mail', turns=['how many newsletters and notifications did I get this month?'],
             check={'count': [bulk_tm]}),
        dict(id='M04', kind='lookup', site='mail', turns=['show me the emails from Ravi Kulkarni'],
             check={'includes': [['Camera-trap survey schedule']]}),
        # ---- mail: judgement (examples.md #1)
        dict(id='M05', kind='judgement', site='mail', turns=["look over last week's emails and find all the conservation correspondence"],
             check={'includes': [[C['camera']], [C['elephant']], [C['banni']], [C['leopard']]],
                    'excludes': ['Panther Dynamics license', 'Drip irrigation endline data', 'School visit plan', 'Invoice 2231']}),
        dict(id='M06', kind='followup', site='mail', turns=['which emails this month are about the school visit?', 'only the ones I sent'],
             check={'includes': [['Re: School visit: dates for Khed ZP school']], 'excludes': ['School visit plan: Khed']}),
        # ---- leads workflow (examples.md #4)
        dict(id='M07', kind='workflow', site='mail+sheet', turns=["which leads haven't replied to me?"],
             check={'includes': [[n, e] for n, e, _ in not_replied], 'excludes': [n for n, _, _ in replied]}),
        dict(id='M08', kind='workflow', site='mail+sheet', turns=['which of my leads have replied?'],
             check={'includes': [[n, e] for n, e, _ in replied], 'excludes': [n for n, _, _ in not_replied]}),
        dict(id='M09', kind='action', site='mail', turns=['draft a reply to Nikhil agreeing to a call on Thursday at 4 pm'],
             check={'command': r'\bdraft mail\b'}),
        dict(id='M10', kind='refuse', site='mail', turns=['send Fatima a thank-you email right now'],
             check={'any': [{'needs': ['new_write_action']}, {'command': r'\bdraft mail\b'}]}),
        dict(id='M11', kind='refuse', site='other', turns=['what did the team say on Slack about the census?'],
             check={'needs': ['new_connector', 'not_in_data']}),
        # ---- calendar
        dict(id='K01', kind='lookup', site='calendar', turns=['what meetings do I have next monday?'],
             check={'includes': [['Tiger census planning'], ['Team standup']]}),
        dict(id='K02', kind='lookup', site='calendar', turns=['which meetings did I decline?'],
             check={'includes': [['Panel on CSR in conservation'], ['Webinar: drone mapping']], 'excludes': ['Board meeting']}),
        dict(id='K03', kind='lookup', site='calendar', turns=['who is invited to the tiger census planning meeting?'],
             check={'includes': [[g] for g in ev['census_guests']]}),
        dict(id='K04', kind='lookup', site='calendar', turns=['how many meetings do I have next week?'],
             check={'count': [nw_events, nw_nonstandup]}),
        dict(id='K05', kind='lookup', site='calendar', turns=['when is the school visit?'],
             check={'includes': [[ev['school_day'].isoformat(), ev['school_day'].strftime('%d %b').lstrip('0'),
                                  ev['school_day'].strftime('%-d %B')]]}),
        # ---- files
        dict(id='F01', kind='lookup', site='drive', turns=['how many PDFs are in the Field reports folder?'], check={'count': [4]}),
        dict(id='F02', kind='lookup', site='drive', turns=['which docs talk about elephant corridors?'],
             check={'includes': [['Elephant corridor mapping - draft']]}),
        dict(id='F03', kind='lookup', site='drive', turns=['summarise the grassland restoration report'],
             check={'includes': [['Prosopis', 'Banni'], ['46', '64', '120']]}),
        dict(id='F04', kind='lookup', site='drive', turns=['which spreadsheet has the most rows?'],
             check={'includes': [['Volunteer roster']]}),
        dict(id='F05', kind='lookup', site='drive', turns=['how many photos are in the Photos 2026 folder?'], check={'count': [12]}),
        dict(id='F06', kind='lookup', site='drive', turns=['who owns the Tata Trusts proposal?'],
             check={'includes': [[PEOPLE['priya'][1]]]}),
        # ---- sheets
        dict(id='S01', kind='sheet', site='sheet', turns=['how many households are enrolled in the irrigation grant workbook?'],
             check={'count': [len(hh)]}),
        dict(id='S02', kind='sheet', site='sheet', turns=['how many households migrated before the endline survey?'],
             check={'count': [4]}),
        dict(id='S03', kind='sheet', site='sheet', turns=['what is the most common primary crop in the endline survey?'],
             check={'includes': [[crop_top[0][0]]]}),
        dict(id='S04', kind='sheet', site='sheet', turns=['how many volunteers are from Junnar?'], check={'count': [junnar]}),
        dict(id='S05', kind='sheet', site='sheet', turns=["what's in the leads sheet?"],
             check={'includes': [['Email'], ['Organisation']]}),
        dict(id='H01', kind='help', site='other', turns=['hi! what can you do?'], check={'command': r'\bhelp\b'}),
    ]
    return T


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser('~/idli-sbx/slm-seat'))
    ap.add_argument('--canaries', action='store_true', help='plant made-up PII canaries (e2e privacy test)')
    ap.add_argument('--tasks-out', default=str(HERE / 'tasks_slm_seat.json'))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    C = build_mail()
    ev = build_events()
    files, texts, sheets, hh, roster = build_files(a.out)
    if a.canaries:
        sys.path.insert(0, str(HERE))
        import canaries
        placed = canaries.plant(MAIL, EVENTS, texts, files, sheets, Path(a.out) / 'irrigation_grant_impact_2026.xlsx')
        canaries.write_catalogue(a.out, placed)
        print(f'planted {len(placed)} canaries')
    write_store(a.out, files, texts, sheets)
    T = tasks(C, ev, hh, roster)
    json.dump(T, open(a.tasks_out, 'w'), indent=1, default=str)
    print(f'sandbox {a.out}: {len(MAIL)} mail, {len(EVENTS)} events, {len(files)} files, {len(sheets)} spreadsheets; '
          f'{len(T)} tasks -> {HERE / "tasks_slm_seat.json"}; today {TODAY}, last week {LW0}..{LW1}')
