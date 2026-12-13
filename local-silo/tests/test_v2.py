"""v2 agent rules (LOCALSILO_PROMPT=v2), with a scripted model: no answering from look alone, the 0-row hint,
earlier actions passed to follow-ups. v1 must stay unchanged."""
import unittest

from localsilo import agent, llm
from test_localsilo import Store, env

LOOK = {'do': 'look', 'table': 'events'}
EMPTY = {'do': 'find', 'table': 'events', 'when': 'next_monday', 'count': True,
         'where': [{'column': 'my_response', 'op': 'is_empty', 'value': ''}]}


class V2(Store):
    def run_with(self, version, replies):
        seen = []

        def wrap(r):
            def f(msgs, schema):
                seen.append((msgs, schema))
                return r
            return f
        with env(LOCALSILO_PROMPT=version):
            rec = agent.ask(self.con, llm.Scripted([wrap(r) for r in replies]), 'what meetings do I have next monday?')
        return rec, seen

    def test_look_then_answer_is_forced_to_act_in_v2(self):
        rec, seen = self.run_with('v2', [{'actions': [LOOK]}, {'actions': [EMPTY]}, {'answer': 'none'}])
        schema2 = seen[1][1]
        self.assertFalse(any('answer' in o.get('properties', {}) for o in schema2['anyOf']))
        self.assertIn('only looked at columns', seen[1][0][1]['content'])

    def test_v1_unchanged(self):
        rec, seen = self.run_with('v1', [{'actions': [LOOK]}, {'answer': 'none'}])
        self.assertTrue(any('answer' in o.get('properties', {}) for o in seen[1][1]['anyOf']))
        self.assertEqual(rec['answer'], 'none')
        self.assertNotIn('More rules', seen[0][0][0]['content'])

    def test_zero_rows_hint(self):
        rec, _ = self.run_with('v2', [{'actions': [EMPTY]}, {'answer': 'none'}])
        self.assertIn('try again without', rec['rounds'][0]['results'][0]['text'])
        rec, _ = self.run_with('v1', [{'actions': [EMPTY]}, {'answer': 'none'}])
        self.assertNotIn('try again without', rec['rounds'][0]['results'][0]['text'])

    def test_followup_sees_earlier_actions(self):
        seen = []

        def f(msgs, schema):
            seen.append(msgs[1]['content'])
            return {'answer': 'x'} if len(seen) > 1 else {'actions': [EMPTY]}
        with env(LOCALSILO_PROMPT='v2'):
            agent.ask(self.con, llm.Scripted([f, f]), 'only the ones I sent',
                      history=[{'q': 'school visit mails?', 'a': 'two', 'acts': '[{"do": "find"}]'}])
        self.assertIn('Earlier actions', seen[0])

    def test_when_dropped_if_question_names_no_time(self):
        act = {'do': 'find', 'table': 'events', 'when': 'this_week', 'count': True,
               'where': [{'column': 'my_response', 'op': '=', 'value': 'declined'}]}
        seen = []

        def f(msgs, schema):
            seen.append(1)
            return {'actions': [act]} if len(seen) == 1 else {'answer': 'x'}
        with env(LOCALSILO_PROMPT='v2'):
            rec = agent.ask(self.con, llm.Scripted([f, f]), 'which meetings did I decline?')
        r = rec['rounds'][0]['results'][0]
        self.assertNotIn('when', r['action'])
        self.assertIn('ignored "when"', r['text'])
        self.assertNotIn('count = 1\n', r['text'][:10])
        seen.clear()
        with env(LOCALSILO_PROMPT='v2'):
            rec = agent.ask(self.con, llm.Scripted([f, f]), 'which meetings did I decline this week?')
        self.assertIn('when', rec['rounds'][0]['results'][0]['action'])

    def test_no_zero_hint_on_nonzero_count(self):
        act = {'do': 'find', 'table': 'events', 'count': True,
               'where': [{'column': 'my_response', 'op': '=', 'value': 'declined'}]}
        rec, _ = self.run_with('v2', [{'actions': [act]}, {'answer': 'x'}])
        self.assertNotIn('0 rows', rec['rounds'][0]['results'][0]['text'])
        self.assertTrue(agent._empty('a | b\n(0 rows)'))
        self.assertTrue(agent._empty('count = 0'))
        self.assertFalse(agent._empty('count = 2'))
        self.assertFalse(agent._empty('a | b\nx | y\n(1 rows)'))

    def test_v3_verify_replaces_answer(self):
        act = {'do': 'find', 'table': 'events', 'count': True,
               'where': [{'column': 'my_response', 'op': '=', 'value': 'declined'}]}
        with env(LOCALSILO_PROMPT='v3', LOCALSILO_VERIFY='1'):
            seen = []

            def wrap(r):
                def f(msgs, schema):
                    seen.append((msgs, schema))
                    return r
                return f
            rec = agent.ask(self.con, llm.Scripted([wrap(r) for r in [{'actions': [act]}, {'answer': 'You declined 5.'},
                                                                         {'answer': 'You declined 2.'}]]),
                            'which meetings did I decline?')
        self.assertEqual(rec['answer'], 'You declined 2.')
        self.assertEqual(rec['answer_v2'], 'You declined 5.')
        self.assertIn('Draft answer: You declined 5.', seen[2][0][1]['content'])

    def test_v3_recount_without_when(self):
        rec, _ = self.run_with('v3', [{'actions': [{'do': 'find', 'table': 'events', 'when': 'next_monday',
                                                    'where': [{'column': 'title', 'op': 'contains', 'value': 'census'}]}]},
                                      {'answer': 'x'}, {'answer': 'x'}])
        # the question names a time, so 'when' stays; if it found nothing, the recount note appears
        t = rec['rounds'][0]['results'][0]['text']
        if t.strip().endswith('(0 rows)') or '(0 rows)' in t:
            self.assertIn('Without the "when" filter', t)

    def test_v3_few_mails_show_body(self):
        seen = []

        def f(msgs, schema):
            seen.append(1)
            return ({'actions': [{'do': 'find', 'table': 'mail',
                                  'where': [{'column': 'from_name', 'op': 'contains', 'value': 'Sai Motors'}]}]}
                    if len(seen) == 1 else {'answer': 'x'})
        with env(LOCALSILO_PROMPT='v3'):
            rec = agent.ask(self.con, llm.Scripted([f, f, f]), 'what did Sai Motors say?')
        self.assertIn('body', rec['rounds'][0]['results'][0]['action']['columns'])

    def test_v4_sum_and_recount(self):
        from localsilo import actions
        with env(LOCALSILO_PROMPT='v4'):
            cat = actions.Catalogue(self.con)
            sheet = [t for t in cat.tables if 'enrollment' in t][0]
            num = [c for c in cat.columns(sheet) if c.endswith('_num')][0]
            out = actions.Runner(self.con, cat).run({'do': 'find', 'table': sheet, 'sum': num})
            self.assertTrue(out.startswith(f'sum of {num} = '))
            self.assertIn('sum', [p for s_ in actions.action_schemas(cat) for p in s_['properties']
                                  if s_['properties']['do']['enum'] == ['find']])
            act = {'do': 'find', 'table': 'events', 'when': 'next_monday',
                   'where': [{'column': 'my_response', 'op': 'is_empty', 'value': ''}]}
            rec = agent.ask(self.con, llm.Scripted([{'actions': [act]}, {'answer': 'x'}]),
                            'what meetings do I have next monday?')
            self.assertIn("without my_response is_empty", rec['rounds'][0]['results'][0]['text'])
        with env(LOCALSILO_PROMPT='v2'):
            self.assertNotIn('sum', [p for s_ in actions.action_schemas(actions.Catalogue(self.con)) for p in s_['properties']
                                     if s_['properties']['do']['enum'] == ['find']])

    def test_v5_body_added_even_with_columns(self):
        act = {'do': 'find', 'table': 'mail', 'columns': ['date', 'subject'],
               'where': [{'column': 'from_name', 'op': 'contains', 'value': 'Sai Motors'}]}
        with env(LOCALSILO_PROMPT='v5'):
            rec = agent.ask(self.con, llm.Scripted([{'actions': [act]}, {'answer': 'x'}]), 'what did Sai Motors say?')
        self.assertIn('body', rec['rounds'][0]['results'][0]['action']['columns'])
        with env(LOCALSILO_PROMPT='v4'):
            rec = agent.ask(self.con, llm.Scripted([{'actions': [act]}, {'answer': 'x'}]), 'what did Sai Motors say?')
        self.assertNotIn('body', rec['rounds'][0]['results'][0]['action']['columns'])


if __name__ == '__main__':
    unittest.main()
