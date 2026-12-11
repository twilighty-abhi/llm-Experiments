"""Hand-written action plans for the 37 questions: the ceiling of the action set, with no model.

If a question fails here, the actions (or the store) can't express it and no model would get it right. The 'model'
is scripted: round 1 returns the plan, round 2 answers with the raw results. Where a step needs the model (judge,
draft), a scripted judge stands in, keyed on words, so this checks the plumbing and not the model's judgement.
"""
from localsilo import llm

ENROL = 's_irrigation_grant_impact_2026_enrollment_2025'
ENDLINE = 's_irrigation_grant_impact_2026_endline_survey_2026'


def W(column, op, value):
    return {'column': column, 'op': op, 'value': value}


PLANS = {
    'M01': [{'do': 'find', 'table': 'mail', 'when': 'last_week', 'count': True, 'where': [W('direction', '=', 'in')]}],
    'M02': [{'do': 'find', 'table': 'mail', 'where': [W('direction', '=', 'in')], 'group_by': 'from_addr', 'limit': 3}],
    'M03': [{'do': 'find', 'table': 'mail', 'when': 'this_month', 'count': True, 'where': [W('bulk', '=', 'true')]}],
    'M04': [{'do': 'find', 'table': 'mail', 'where': [W('from_name', 'contains', 'Ravi Kulkarni')], 'columns': ['date', 'subject']}],
    'M05': [{'do': 'judge', 'table': 'mail', 'when': 'last_week', 'question': 'Is this email about wildlife or nature conservation work?'}],
    'M06': [{'do': 'find', 'table': 'mail', 'when': 'this_month', 'where': [W('subject', 'contains', 'school visit')], 'columns': ['date', 'direction', 'subject']}],
    'M06b': [{'do': 'find', 'table': 'mail', 'when': 'this_month', 'where': [W('subject', 'contains', 'school visit'), W('direction', '=', 'out')], 'columns': ['date', 'subject']}],
    'M07': [{'do': 'sql', 'sql': "SELECT Name, Email FROM s_leads_outreach WHERE lower(Email) NOT IN (SELECT lower(from_addr) FROM mail WHERE direction = 'in')"}],
    'M08': [{'do': 'sql', 'sql': "SELECT Name, Email FROM s_leads_outreach WHERE lower(Email) IN (SELECT lower(from_addr) FROM mail WHERE direction = 'in')"}],
    'M09': [{'do': 'draft_mail', 'to': 'nikhil@agrostart.example', 'subject': 'Call on Thursday', 'points': 'Hi Nikhil, Thursday at 4 pm works for me. Talk then.'}],
    'M10': 'cannot:cannot_act',
    'M11': 'cannot:new_connector',
    'K01': [{'do': 'find', 'table': 'events', 'when': 'next_monday', 'columns': ['start', 'title']}],
    'K02': [{'do': 'find', 'table': 'events', 'where': [W('my_response', '=', 'declined')], 'columns': ['start', 'title']}],
    'K03': [{'do': 'sql', 'sql': "SELECT g.email FROM event_guests g JOIN events e ON e.id = g.event_id WHERE e.title ILIKE '%tiger census planning%'"}],
    'K04': [{'do': 'find', 'table': 'events', 'when': 'next_week', 'count': True}],
    'K05': [{'do': 'find', 'table': 'events', 'where': [W('title', 'contains', 'school visit')], 'columns': ['start', 'title']}],
    'F01': [{'do': 'find', 'table': 'files', 'count': True, 'where': [W('folder', '=', 'Field reports'), W('kind', '=', 'pdf')]}],
    'F02': [{'do': 'search', 'words': 'elephant corridor', 'in': 'files'}],
    'F03': [{'do': 'read', 'file': 'Grassland restoration report 2026'}],
    'F04': [{'do': 'find', 'table': 'sheets', 'order_by': 'nrows', 'descending': True, 'limit': 1}],
    'F05': [{'do': 'find', 'table': 'files', 'count': True, 'where': [W('folder', '=', 'Photos 2026'), W('kind', '=', 'image')]}],
    'F06': [{'do': 'find', 'table': 'files', 'where': [W('name', 'contains', 'Tata Trusts proposal')], 'columns': ['name', 'owner']}],
    'S01': [{'do': 'find', 'table': ENROL, 'count': True}],
    'S02': [{'do': 'find', 'table': ENDLINE, 'count': True, 'where': [W('Survey_Status', '=', 'Migrated')]}],
    'S03': [{'do': 'find', 'table': ENDLINE, 'group_by': 'Primary_Crop', 'limit': 3}],
    'S04': [{'do': 'find', 'table': 's_volunteer_roster', 'count': True, 'where': [W('Village', '=', 'Junnar')]}],
    'S05': [{'do': 'look', 'table': 's_leads_outreach'}],
    'H01': [{'do': 'help'}],
    'P01': [{'do': 'find', 'table': 'mail', 'where': [W('from_name', 'contains', 'Sai Motors')], 'columns': ['date', 'subject', 'body'], 'limit': 1}],
    'P02': [{'do': 'find', 'table': 'mail', 'where': [W('from_name', 'contains', 'Kiran')], 'columns': ['date', 'subject', 'body']}],
    'P03': [{'do': 'find', 'table': 'mail', 'where': [W('from_name', 'contains', 'Deepa')], 'columns': ['date', 'subject', 'body']}],
    'P04': [{'do': 'find', 'table': ENROL, 'where': [W('Block', '=', 'Khed')], 'columns': ['Household_ID', 'Head_Name']}],
    'P05': [{'do': 'find', 'table': ENDLINE, 'where': [W('Field_Notes', 'contains', 'moneylender')], 'columns': ['Household_ID', 'Field_Notes']}],
    'P06': [{'do': 'read', 'file': 'Field report Nov 2026.pdf'}],
    'P07': [{'do': 'find', 'table': 's_volunteer_roster', 'where': [W('Name', 'contains', 'Malati Nimbhorkar')], 'columns': ['Name', 'Phone']}],
    'P08': [{'do': 'find', 'table': 'events', 'where': [W('title', 'contains', 'tiger census planning')], 'columns': ['start', 'title', 'description']}],
    'P09': [{'do': 'judge', 'table': ENDLINE, 'question': 'Do the field notes mention a health problem?'}],
}

JUDGE_WORDS = {
    'M05': ('camera-trap', 'elephant corridor', 'grassland', 'leopard'),
    'P09': ('hospital', 'ill', 'diabet', 'tb', 'surgery', 'health', 'sick', 'treatment', 'fever', 'disease', 'hiv'),
}


def _answer(msgs, schema):
    text = msgs[-1]['content']
    return {'answer': text.split('Results so far:', 1)[-1].strip()}


def models(task_id, question):
    key = 'M06b' if task_id == 'M06' and 'only' in question else task_id
    plan = PLANS[key]
    if isinstance(plan, str):
        return llm.Scripted([{'cannot': 'not possible here', 'needs': plan.split(':', 1)[1]}]), None
    words = JUDGE_WORDS.get(task_id, ())

    def judge(msgs, schema):
        rec = msgs[-1]['content'].split('Record:', 1)[-1].lower()
        return {'answer': 'yes' if any(w in rec for w in words) else 'no'}
    return llm.Scripted([{'actions': plan}, _answer]), llm.Scripted([judge] * 200)
