"""local-silo without a model: the store, typed actions, the loop (scripted model), the guard and the privacy layer.

    .venv/bin/python -m unittest discover -s tests
"""
import json
import os
import shutil
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import jsonschema

from localsilo import actions, agent, egress, llm, pii, scanner_server, store

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'testdata' / 'synthetic'


def env(**kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith('LOCALSILO_')}
    clean.update(kw)
    return mock.patch.dict(os.environ, clean, clear=True)


class Store(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.db = os.path.join(cls.tmp, 's.duckdb')
        store.ingest(DATA, cls.db)
        cls.con = store.connect(cls.db)
        cls.cat = actions.Catalogue(cls.con)
        cls.act = actions.Runner(cls.con, cls.cat).run

    @classmethod
    def tearDownClass(cls):
        cls.con.close()
        shutil.rmtree(cls.tmp)

    # ---- ingest
    def test_counts(self):
        self.assertEqual(store.summary(self.db), {'mail': 84, 'events': 53, 'files': 32, 'file_text': 12, 'sheets': 4})

    def test_messy_sheet_header_and_totals(self):
        t = 's_irrigation_grant_impact_2026_enrollment_2025'
        self.assertEqual(self.cat.columns(t)[:3], ['Household_ID', 'Head_Name', 'Block'])
        self.assertEqual(self.act({'do': 'find', 'table': t, 'count': True}), 'count = 72')
        self.assertIn('set aside', self.cat.tables[t]['about'])
        self.assertIn('Baseline_Annual_Income_num', self.cat.columns(t))

    def test_model_sql_cannot_reach_files(self):
        with self.assertRaises(actions.ActionError):
            self.act({'do': 'sql', 'sql': "SELECT * FROM read_csv('/etc/hosts')"})
        with self.assertRaises(actions.ActionError):
            self.act({'do': 'sql', 'sql': 'SELECT 1; DROP TABLE mail'})
        with self.assertRaises(actions.ActionError):
            self.act({'do': 'sql', 'sql': 'DELETE FROM mail'})

    # ---- actions (answers from the task bank, with no model)
    def test_find_count_with_date_phrase(self):
        out = self.act({'do': 'find', 'table': 'mail', 'when': 'last_week', 'count': True,
                        'where': [{'column': 'direction', 'op': '=', 'value': 'in'}]})
        self.assertIn(int(out.split('= ')[1]), (25, 21, 18))          # M01

    def test_find_case_insensitive_equals(self):
        out = self.act({'do': 'find', 'table': 's_volunteer_roster', 'count': True,
                        'where': [{'column': 'Village', 'op': '=', 'value': 'junnar'}]})
        self.assertEqual(out, 'count = 38')                            # S04

    def test_group_by(self):
        out = self.act({'do': 'find', 'table': 's_irrigation_grant_impact_2026_endline_survey_2026',
                        'group_by': 'Primary_Crop'})
        self.assertEqual(out.splitlines()[1].split(' | ')[0], 'Onion')  # S03

    def test_files_in_folder(self):
        out = self.act({'do': 'find', 'table': 'files', 'count': True,
                        'where': [{'column': 'folder', 'op': '=', 'value': 'Field reports'},
                                  {'column': 'kind', 'op': '=', 'value': 'pdf'}]})
        self.assertEqual(out, 'count = 4')                             # F01

    def test_next_monday(self):
        out = self.act({'do': 'find', 'table': 'events', 'when': 'next_monday', 'columns': ['title']})
        self.assertIn('Tiger census planning', out)                    # K01

    def test_look_lists_few_values(self):
        out = self.act({'do': 'look', 'table': 'events'})
        self.assertIn('my_response', out)
        self.assertIn('values:', out)

    def test_search_and_read(self):
        self.assertIn('Elephant corridor', self.act({'do': 'search', 'words': 'elephant corridor', 'in': 'files'}))
        self.assertIn('characters', self.act({'do': 'read', 'file': 'Leopard conflict SOP'}))
        self.assertIn('Household_ID', self.act({'do': 'read', 'file': 'irrigation_grant_impact_2026.xlsx'}))

    def test_bad_column_is_an_error_not_a_crash(self):
        with self.assertRaises(actions.ActionError):
            self.act({'do': 'find', 'table': 'mail', 'where': [{'column': 'sender', 'op': '=', 'value': 'x'}]})

    def test_judge_uses_the_model_per_row(self):
        judge = llm.Scripted([{'answer': 'yes'}, {'answer': 'no'}] * 40)
        r = actions.Runner(self.con, self.cat, judge)
        out = r.run({'do': 'judge', 'table': 'mail', 'when': 'last_week', 'question': 'about conservation?'})
        self.assertRegex(out, r'^judged \d+ rows; \d+ answered yes')
        self.assertTrue(judge.seen)

    # ---- schema: what the decoder allows
    def test_schema_accepts_real_and_rejects_invented(self):
        s = actions.plan_schema(self.cat)
        ok = {'actions': [{'do': 'find', 'table': 's_volunteer_roster', 'count': True,
                           'where': [{'column': 'Village', 'op': '=', 'value': 'Junnar'}]},
                          {'do': 'read', 'file': 'Leopard conflict SOP'}]}
        jsonschema.validate(ok, s)
        bad = [
            {'actions': [{'do': 'find', 'table': 's_volunteer_roster', 'where': [{'column': 'Town', 'op': '=', 'value': 'x'}]}]},
            {'actions': [{'do': 'find', 'table': 'mail', 'sort': 'date'}]},             # invented flag
            {'actions': [{'do': 'read', 'file': 'Field report Dec 2026.pdf'}]},          # no such file
            {'actions': [{'do': 'find', 'table': 'mail', 'when': 'last_fortnight'}]},    # unknown phrase
            {'actions': [{'do': 'send_mail', 'to': 'x'}]},                               # no such action
            {'actions': [{'do': 'find', 'table': 's_leads_outreach', 'when': 'last_week'}]},  # no date column
        ]
        for b in bad:
            with self.assertRaises(jsonschema.ValidationError, msg=json.dumps(b)):
                jsonschema.validate(b, s)

    def test_first_round_must_act_and_last_must_answer(self):
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate({'answer': '42'}, actions.plan_schema(self.cat, first=True))
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate({'actions': [{'do': 'help'}]}, actions.plan_schema(self.cat, final=True))
        jsonschema.validate({'cannot': 'Slack is not connected', 'needs': 'new_connector'},
                            actions.plan_schema(self.cat, first=True))

    # ---- the loop
    def test_agent_acts_then_answers(self):
        m = llm.Scripted([
            {'actions': [{'do': 'look', 'table': 's_volunteer_roster'}]},
            {'actions': [{'do': 'find', 'table': 's_volunteer_roster', 'count': True,
                          'where': [{'column': 'Village', 'op': '=', 'value': 'Junnar'}]}]},
            {'answer': '38 volunteers are from Junnar.'}])
        rec = agent.ask(self.con, m, 'how many volunteers are from Junnar?')
        self.assertEqual(rec['answer'], '38 volunteers are from Junnar.')
        self.assertEqual(len(rec['rounds']), 3)
        self.assertIn('count = 38', m.seen[2][0][1]['content'])  # the model saw the result before answering

    def test_agent_feeds_errors_back(self):
        m = llm.Scripted([
            {'actions': [{'do': 'sql', 'sql': 'SELECT nope FROM mail'}]},
            {'answer': 'x'}])
        rec = agent.ask(self.con, m, 'q')
        self.assertFalse(rec['rounds'][0]['results'][0]['ok'])
        self.assertIn('ERROR', m.seen[1][0][1]['content'])

    def test_agent_cannot(self):
        m = llm.Scripted([{'cannot': 'Slack is not connected', 'needs': 'new_connector'}])
        rec = agent.ask(self.con, m, 'what did the team say on Slack?')
        self.assertEqual(rec['needs'], 'new_connector')

    def test_last_round_forces_answer(self):
        m = llm.Scripted([{'actions': [{'do': 'help'}]}] * 3 + [{'answer': 'done'}])
        rec = agent.ask(self.con, m, 'hi')
        self.assertEqual(rec['answer'], 'done')
        self.assertEqual(m.seen[-1][1], actions.plan_schema(self.cat, final=True))


class Dates(unittest.TestCase):
    def test_ranges(self):
        import datetime as dt
        fri = dt.date(2026, 12, 11)
        self.assertEqual(actions.date_range('last_week', fri), (dt.date(2026, 11, 30), dt.date(2026, 12, 7)))
        self.assertEqual(actions.date_range('next_monday', fri)[0], dt.date(2026, 12, 14))
        self.assertEqual(actions.date_range('this_month', fri), (dt.date(2026, 12, 1), dt.date(2027, 1, 1)))
        self.assertEqual(actions.date_range('next_friday', fri)[0], dt.date(2026, 12, 18))


class Guard(unittest.TestCase):
    def test_on_by_default_and_blocks_sockets(self):
        egress.install()
        with env():
            self.assertTrue(egress.offline())
            with self.assertRaises(egress.EgressBlocked):
                urllib.request.urlopen('https://8.8.8.8/')
            with self.assertRaises(egress.EgressBlocked):
                socket.create_connection(('1.1.1.1', 443), timeout=2)

    def test_tailnet_and_lan_allowed(self):
        for h in ('127.0.0.1', '192.168.1.5', '100.103.38.123', 'box.tailabc.ts.net'):
            self.assertNotEqual(egress.zone(h), 'remote', h)

    def test_model_must_be_local_even_with_guard_off(self):
        with env(LOCALSILO_OFFLINE='0'):
            with self.assertRaises(llm.ModelError):
                llm.Model('https://api.example.com')
        llm.Model('http://100.103.38.123:8080')


def fake_predict(piece, labels, threshold):
    import re
    return [{'start': m.start(), 'end': m.end(), 'label': 'person', 'score': 0.9}
            for m in re.finditer(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b', piece)]


class Privacy(unittest.TestCase):
    def test_verhoeff(self):
        self.assertTrue(pii.verhoeff_ok('234567890124'))
        self.assertFalse(pii.verhoeff_ok('234567890123'))

    def test_validators(self):
        text = 'Aadhaar 2345 6789 0124, not 2345 6789 0123; PAN ABCPD1234E; IFSC SBIN0004417; a/c no 30219876554; +91 98765 43210'
        got = {(text[a:b], lab) for a, b, lab, _ in pii.regex_spans(text)}
        self.assertIn(('2345 6789 0124', 'aadhaar'), got)
        self.assertNotIn(('2345 6789 0123', 'aadhaar'), got)
        for v, lab in [('ABCPD1234E', 'pan'), ('SBIN0004417', 'ifsc'), ('30219876554', 'bank_account')]:
            self.assertIn((v, lab), got)
        self.assertTrue(any(lab == 'phone' for _, lab in got))

    def test_scanner_fails_closed(self):
        with env(LOCALSILO_SCANNER='http://127.0.0.1:9/scan'):
            s = pii.Scanner()
            with self.assertRaises(pii.ScannerDown):
                pii.redact('Asha Devi', pii.Vault(), s)
        with env(LOCALSILO_SCANNER='http://127.0.0.1:9/scan', LOCALSILO_SCANNER_REQUIRED='0'):
            out, _ = pii.redact('Asha Devi 2345 6789 0124', pii.Vault(), pii.Scanner())
            self.assertEqual(out, 'Asha Devi AADHAAR_001')

    def test_scanner_server_round_trip_and_codes(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), scanner_server.handler(fake_predict, 'fake', 0.4))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with env(LOCALSILO_SCANNER=f'http://127.0.0.1:{srv.server_address[1]}/scan'):
                v = pii.Vault()
                out, found = pii.redact('Ravi Kulkarni met Asha Devi. Ravi Kulkarni paid.', v, pii.Scanner())
            self.assertEqual(out, 'NAME_001 met NAME_002. NAME_001 paid.')
            self.assertEqual(v.restore('NAME_002 said yes'), 'Asha Devi said yes')
        finally:
            srv.shutdown()

    def test_shape_mask(self):
        m = pii.ShapeMask(['Junnar'] * 5 + ['Khed'] * 4 + ['Ambegaon'] * 3, key=b'k' * 16)
        self.assertEqual(m('Khed'), 'Khed')
        n = pii.ShapeMask(['Asha Devi', 'Rs 48,210/mo', 'x'], key=b'k' * 16)
        self.assertEqual(n('Asha Devi'), 'Xxxx Xxxx')
        self.assertRegex(n('Rs 48,210/mo'), r'^Rs \d\d,\d\d\d/mo$')
        self.assertNotEqual(n('Rs 48,210/mo'), 'Rs 48,210/mo')

    def test_leaks_survive_spacing(self):
        self.assertEqual(pii.leaks('id 2345-6789-0124 here', ['2345 6789 0124']), ['2345 6789 0124'])
        self.assertEqual(pii.leaks('met  asha   devi', ['Asha Devi']), ['Asha Devi'])
        self.assertEqual(pii.leaks('nothing', ['Asha Devi']), [])


if __name__ == '__main__':
    unittest.main()


class OraclePlansFitTheSchema(Store):
    """Every hand-written plan (eval/oracle.py) must be something the constrained decoder would allow."""

    def test_plans_validate(self):
        import sys
        sys.path.insert(0, str(ROOT / 'eval'))
        import oracle
        s = actions.plan_schema(self.cat, first=True)
        for k, plan in oracle.PLANS.items():
            reply = {'cannot': 'x', 'needs': plan.split(':')[1]} if isinstance(plan, str) else {'actions': plan}
            with self.subTest(task=k):
                jsonschema.validate(reply, s)


class HttpModel(unittest.TestCase):
    """llm.Model against a fake OpenAI-compatible server: the request shape, and the fallback when a server
    refuses the schema."""

    def serve(self, refuse_schema):
        from http.server import BaseHTTPRequestHandler
        seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append(body)
                if refuse_schema and body['response_format']['type'] == 'json_schema':
                    msg = b'{"error": "failed to parse grammar from json schema"}'
                    self.send_response(400)
                else:
                    msg = json.dumps({'choices': [{'message': {'content': '{"answer": "ok"}'}}],
                                      'usage': {'prompt_tokens': 10, 'completion_tokens': 3}}).encode()
                    self.send_response(200)
                self.send_header('Content-Length', str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
        srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        return f'http://127.0.0.1:{srv.server_address[1]}', seen

    def test_schema_sent(self):
        url, seen = self.serve(False)
        m = llm.Model(url)
        self.assertEqual(m.json([{'role': 'user', 'content': 'q'}], {'type': 'object'}), {'answer': 'ok'})
        self.assertEqual(seen[0]['response_format']['type'], 'json_schema')
        self.assertFalse(seen[0]['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(m.calls[0]['in_tok'], 10)

    def test_fallback_when_schema_refused(self):
        url, seen = self.serve(True)
        m = llm.Model(url)
        sys_msg = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'q'}]
        self.assertEqual(m.json(sys_msg, {'type': 'object'}), {'answer': 'ok'})
        self.assertEqual(m.grammar, 'off')
        self.assertEqual(seen[-1]['response_format']['type'], 'json_object')
        self.assertIn('JSON schema', seen[-1]['messages'][0]['content'])
