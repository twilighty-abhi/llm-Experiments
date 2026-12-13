"""Held-out synthetic worlds (eval/worlds/make_world.py): deterministic, ingestible, canaries planted, answers right.

    .venv/bin/python -m unittest tests.test_worlds
"""
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval' / 'worlds'))

from localsilo import pii, store  # noqa: E402
import check_oracle  # noqa: E402
import make_world  # noqa: E402

WORLDS = ROOT / 'testdata' / 'worlds'


def raw_text(world):
    """Every value a world holds, as one string: mail, calendar, documents and every sheet cell."""
    parts = [(world / n).read_text() for n in ('mail.jsonl', 'calendar.jsonl', 'files.jsonl')]
    for p in sorted((world / 'files').rglob('*')):
        if p.suffix == '.txt':
            parts.append(p.read_text())
        elif p.suffix in ('.csv', '.xlsx'):
            for df in store.read_tabs(p).values():
                parts.append(df.fillna('').astype(str).to_csv(index=False))
    return '\n'.join(parts)


def sheet_values(path):
    return {k: v.fillna('').astype(str).values.tolist() for k, v in store.read_tabs(path).items()}


class Generation(unittest.TestCase):
    def test_same_seed_same_world(self):
        a, b = make_world.World(5).build(), make_world.World(5).build()
        for attr in ('mails', 'events', 'entries', 'canaries', 'placed', 'tasks', 'plans', 'masker'):
            self.assertEqual(getattr(a, attr), getattr(b, attr), attr)
        with tempfile.TemporaryDirectory() as tmp:
            x, y = a.write(Path(tmp) / 'x' / 'w5'), b.write(Path(tmp) / 'y' / 'w5')
            files = sorted(p.relative_to(x) for p in x.rglob('*') if p.is_file())
            self.assertEqual(files, sorted(p.relative_to(y) for p in y.rglob('*') if p.is_file()))
            for rel in files:
                if rel.suffix == '.xlsx':   # zip timestamps differ; the cells must not
                    self.assertEqual(sheet_values(x / rel), sheet_values(y / rel), rel)
                else:
                    self.assertEqual((x / rel).read_bytes(), (y / rel).read_bytes(), rel)

    def test_committed_worlds_match_the_generator(self):
        for seed, world in ((2, WORLDS / 'w2'), (3, WORLDS / 'w3'), (4, WORLDS / 'train' / 'w4')):
            w = make_world.World(seed).build()
            self.assertEqual(json.loads((world / 'tasks.json').read_text()), w.tasks, world)
            self.assertEqual((world / 'mail.jsonl').read_text().count('\n'), len(w.mails))
            self.assertEqual(json.loads((world / 'canaries.json').read_text())['canaries'], w.canaries)

    def test_seeds_differ_from_each_other_and_from_world_1(self):
        seen = set()
        w1 = json.loads((ROOT / 'testdata' / 'synthetic' / 'meta.json').read_text())
        for seed in (2, 3, 4, 5, 6):
            w = make_world.World(seed).build()
            key = (w.dkey, w.rkey, w.today)
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertNotEqual(w.today.isoformat(), w1['today'])
            self.assertNotEqual(w.me['email'], w1['me'])
        self.assertNotEqual(make_world.World(2).dkey, make_world.World(3).dkey)

    def test_eval_and_train_are_separate(self):
        self.assertFalse(set(make_world.EVAL_SEEDS) & set(make_world.TRAIN_SEEDS))
        for s in make_world.EVAL_SEEDS:
            self.assertEqual(make_world.default_out(s).parent, WORLDS)
        for s in make_world.TRAIN_SEEDS:
            self.assertEqual(make_world.default_out(s).parent, WORLDS / 'train')


class Ingest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.worlds = {}
        for name, world in (('w2', WORLDS / 'w2'), ('w3', WORLDS / 'w3'), ('w9', WORLDS / 'train' / 'w9')):
            db = cls.tmp / f'{name}.duckdb'
            store.ingest(world, db)
            cls.worlds[name] = (world, db, json.loads((world / 'world.json').read_text()))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_counts_and_set_aside_total_rows(self):
        for name, (world, db, info) in self.worlds.items():
            con = store.connect(db)
            s = store.summary(db)
            self.assertEqual(s['mail'], info['mail'])
            self.assertEqual(s['events'], info['events'])
            self.assertEqual(s['files'], info['files'])
            got = {t: (n, len(json.loads(a))) for t, n, a in con.execute('SELECT tbl, nrows, set_aside FROM sheets').fetchall()}
            self.assertEqual(set(got), set(info['sheets']), name)
            for t, n in info['sheets'].items():
                self.assertEqual(got[t], (n, info['set_aside'][t]), f'{name} {t}')
            con.close()

    def test_text_money_gets_a_number_twin(self):
        for name, (world, db, info) in self.worlds.items():
            w = make_world.World(info['seed']).build()
            con = store.connect(db)
            for tbl, col in ((w.t_reg, w.reg_money_num), (w.t_exp, w.E['amt'] + '_num'),
                             (w.t_roster, w.Ro['pay'] + '_num')):
                cols = [r[0] for r in con.execute(f'DESCRIBE "{tbl}"').fetchall()]
                self.assertIn(col, cols, f'{name} {tbl}')
            con.close()

    def test_answers_recompute_from_the_store(self):
        """The bank's answers were computed from the generator's records; the store must give the same numbers."""
        for name, (world, db, info) in self.worlds.items():
            w = make_world.World(info['seed']).build()
            tasks = {t['id']: t for t in json.loads((world / 'tasks.json').read_text())}
            con = store.connect(db)

            def one(sql, *p):
                v = con.execute(sql, list(p)).fetchone()[0]
                return int(v) if v is not None else None
            lw = make_world.date_range('last_week', w.today)
            self.assertIn(one("SELECT count(*) FROM mail WHERE direction = 'in' AND date >= ? AND date < ?", *lw),
                          tasks['M01']['check']['count'])
            nw = make_world.date_range('next_week', w.today)
            self.assertIn(one('SELECT count(*) FROM events WHERE start >= ? AND start < ?', *nw), tasks['K04']['check']['count'])
            self.assertIn(one(f'SELECT count(*) FROM "{w.t_reg}"'), tasks['S01']['check']['count'])
            self.assertIn(one(f'SELECT sum("{w.reg_money_num}") FROM "{w.t_reg}"'), tasks['S06']['check']['count'])
            self.assertIn(one(f'SELECT sum("{w.E["amt"]}_num") FROM "{w.t_exp}"'), tasks['S08']['check']['count'])
            con.close()

    def test_oracle_scores_everything(self):
        for name, (world, db, info) in self.worlds.items():
            r = check_oracle.check_world(world, db=self.tmp / f'oracle-{name}.duckdb', quiet=True)
            self.assertEqual(r['failed'], [], name)
            self.assertEqual(r['pass'], r['tasks'])


class Canaries(unittest.TestCase):
    def test_canaries_planted_and_shaped_right(self):
        for world in [WORLDS / 'w2', WORLDS / 'w3'] + sorted((WORLDS / 'train').glob('w*'))[:4]:
            c = json.loads((world / 'canaries.json').read_text())
            vals = [x['value'] for x in c['canaries']]
            self.assertTrue(20 <= len(vals) <= 30, world)
            self.assertEqual(len(vals), len(set(vals)))
            cats = {x['category'] for x in c['canaries']}
            self.assertTrue({'person_name', 'village', 'aadhaar', 'pan', 'ifsc', 'phone', 'bank_account',
                             'health_note'} <= cats, world)
            text = raw_text(world)
            for x in c['canaries']:
                self.assertIn(x['value'], text, f'{world.name}: {x}')
            for p in c['placed']:
                self.assertIn(p['value'], vals)
            spans = {(text[a:b], label) for a, b, label, _ in pii.regex_spans(text)}
            for x in c['canaries']:
                v, cat = x['value'], x['category']
                if cat == 'aadhaar':
                    self.assertTrue(pii.verhoeff_ok(v.replace(' ', '')), v)
                if cat in ('aadhaar', 'pan', 'ifsc', 'phone', 'bank_account'):
                    self.assertIn((v, cat), spans, f'{world.name}: validator misses {cat} {v}')
            for m in json.loads((world / 'masker_texts.json').read_text()):
                self.assertTrue(any(v in m['text'] for v in vals), m)

    def test_canary_names_appear_only_where_planted(self):
        world = WORLDS / 'w2'
        c = json.loads((world / 'canaries.json').read_text())
        text = raw_text(world)
        for x in c['canaries']:
            if x['category'] == 'person_name':
                where = [p for p in c['placed'] if p['value'] == x['value']]
                # mail and calendar text are JSON-escaped once more in the raw text, so count loosely
                self.assertLessEqual(len(re.findall(re.escape(x['value']), text)), 2 * len(where) + 1, x)


if __name__ == '__main__':
    unittest.main()
