"""The --wide task families of eval/worlds/make_world.py (body facts, document text, cross-source, unfamiliar sheets).

    .venv/bin/python -m unittest tests.test_wide

Off, --wide changes nothing (same draws, same files as the committed worlds). On, it is deterministic, adds 12
B/D/X/U tasks whose answers are only in the planted records (never in a subject or a file name), and the oracle
answers every task of the world.
"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval' / 'worlds'))

from localsilo import pii, store  # noqa: E402
import check_oracle  # noqa: E402
import make_world  # noqa: E402

WORLDS = ROOT / 'testdata' / 'worlds'
WIDE_IDS = re.compile(r'^[BDXU]\d\d$')


def cells(path):
    return {k: v.fillna('').astype(str).values.tolist() for k, v in store.read_tabs(path).items()}


def same_folder(test, ref, out):
    """Every file in out equals the one in ref: bytes, or cells for .xlsx (its zip timestamps differ run to run)."""
    a = sorted(p.relative_to(ref) for p in ref.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    b = sorted(p.relative_to(out) for p in out.rglob('*') if p.is_file())
    test.assertEqual(a, b)
    for rel in a:
        if rel.suffix == '.xlsx':
            test.assertEqual(cells(ref / rel), cells(out / rel), rel)
        else:
            test.assertEqual((ref / rel).read_bytes(), (out / rel).read_bytes(), rel)


class WideOff(unittest.TestCase):
    def test_off_writes_the_committed_worlds(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed, ref in ((2, WORLDS / 'w2'), (4, WORLDS / 'train' / 'w4')):
                out = make_world.World(seed, wide=False).build().write(Path(tmp) / f'w{seed}')
                same_folder(self, ref, out)

    def test_wide_does_not_move_the_base_draws(self):
        for seed in (2, 7, 30):
            a, b = make_world.World(seed).build(), make_world.World(seed, wide=True).build()
            self.assertEqual((a.today, a.me, a.org, a.reg, a.surv, a.roster, a.exp, a.leads),
                             (b.today, b.me, b.org, b.reg, b.surv, b.roster, b.exp, b.leads))
            self.assertEqual([t['id'] for t in a.tasks], [t['id'] for t in b.tasks if not WIDE_IDS.match(t['id'])])
            # base turns and plans are the same; counts may move (the wide records are real records)
            self.assertEqual({t['id']: t['turns'] for t in a.tasks},
                             {t['id']: t['turns'] for t in b.tasks if not WIDE_IDS.match(t['id'])})
            self.assertEqual(a.entries, b.entries[:len(a.entries)])      # file ids of the base files do not move
            self.assertEqual(a.events, b.events[:len(a.events)])         # nor event ids

    def test_seeds_do_not_collide(self):
        wide = set(make_world.WIDE_EVAL_SEEDS + make_world.WIDE_TRAIN_SEEDS)
        self.assertFalse(wide & set(make_world.EVAL_SEEDS + make_world.TRAIN_SEEDS + tuple(range(21, 25))))
        for s in make_world.WIDE_EVAL_SEEDS:
            self.assertEqual(make_world.default_out(s).parent, WORLDS)
        for s in make_world.WIDE_TRAIN_SEEDS:
            self.assertEqual(make_world.default_out(s).parent, WORLDS / 'train')


class WideOn(unittest.TestCase):
    def test_deterministic(self):
        a, b = make_world.World(31, wide=True).build(), make_world.World(31, wide=True).build()
        for attr in ('mails', 'events', 'entries', 'tasks', 'plans', 'texts', 'canaries'):
            self.assertEqual(getattr(a, attr), getattr(b, attr), attr)
        with tempfile.TemporaryDirectory() as tmp:
            same_folder(self, a.write(Path(tmp) / 'x' / 'w31'), b.write(Path(tmp) / 'y' / 'w31'))

    def test_committed_wide_worlds_match_the_generator(self):
        for seed, world in ((25, WORLDS / 'w25'), (26, WORLDS / 'w26'), (30, WORLDS / 'train' / 'w30'),
                            (37, WORLDS / 'train' / 'w37')):
            w = make_world.World(seed, wide=True).build()
            self.assertEqual(json.loads((world / 'tasks.json').read_text()), w.tasks, world)
            self.assertEqual((world / 'mail.jsonl').read_text().count('\n'), len(w.mails))
            self.assertIn('wide', json.loads((world / 'world.json').read_text()))

    def test_families_counts_and_plans(self):
        for seed in list(make_world.WIDE_EVAL_SEEDS + make_world.WIDE_TRAIN_SEEDS) + [41, 52]:
            w = make_world.World(seed, wide=True).build()
            wide = [t for t in w.tasks if WIDE_IDS.match(t['id'])]
            self.assertEqual(sorted(t['id'] for t in wide),
                             ['B01', 'B02', 'B03', 'D01', 'D02', 'D03', 'U01', 'U02', 'U03', 'X01', 'X02', 'X03'])
            self.assertEqual(len(w.tasks), 44 + 12)
            for t in wide:
                self.assertEqual(len(t['turns']), 1)
                self.assertTrue(t['check'].get('count') or t['check'].get('includes'), t)
                plan = w.plans[t['id']][t['turns'][0]]
                if t['id'][0] in 'XU':   # two sources / look first: two rounds, the second after the first's results
                    self.assertEqual(len(plan['rounds']), 2, t['id'])
                if t['id'][0] == 'U':
                    self.assertEqual([a['do'] for a in plan['rounds'][0]], ['look'])

    def test_wordings_vary(self):
        seen = {}
        for seed in range(30, 38):
            for t in make_world.World(seed, wide=True).build().tasks:
                if WIDE_IDS.match(t['id']):
                    stem = re.sub(r'[A-Z][a-z]+|\d+', '', t['turns'][0])[:25]
                    seen.setdefault(t['id'][0], set()).add(stem)
        for fam, stems in seen.items():
            self.assertGreaterEqual(len(stems), 4, fam)

    def test_answers_are_not_in_subjects_or_file_names(self):
        for seed in (25, 26, 30, 33, 36):
            base, w = make_world.World(seed).build(), make_world.World(seed, wide=True).build()
            subjects = [m['subject'] for m in w.mails if m['subject'] not in {x['subject'] for x in base.mails}]
            names = [e['name'] for e in w.entries[len(base.entries):]]
            self.assertTrue(subjects and names)
            for t in w.tasks:
                if not WIDE_IDS.match(t['id']):
                    continue
                vals = [a for g in t['check'].get('includes', []) for a in g] + [str(n) for n in t['check'].get('count', [])]
                for v in vals:
                    pat = re.compile((r'(?<![\d,])' + re.escape(v) + r'(?![\d,])') if v.isdigit() else re.escape(v), re.I)
                    for s in subjects + names:
                        self.assertIsNone(pat.search(s), f'w{seed} {t["id"]}: {v!r} in {s!r}')

    def test_wide_records_carry_no_pii_shapes(self):
        """The planted wide records hold no Aadhaar, PAN, phone or account-number shapes (canaries stay as they were)."""
        for seed in (25, 26, 34):
            base, w = make_world.World(seed).build(), make_world.World(seed, wide=True).build()
            self.assertEqual(base.canaries, w.canaries)
            old = {m['body'] for m in base.mails}
            text = '\n'.join([m['body'] for m in w.mails if m['body'] not in old] +
                             [str(c) for rel, c in w.texts.items() if rel not in base.texts])
            # contact emails are expected (the supplier sheet, like the base leads sheet); nothing else
            self.assertEqual([x[2] for x in pii.regex_spans(text) if x[2] != 'email'], [], f'w{seed}')

    def test_oracle_answers_every_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (26, 44):
                world = make_world.World(seed, wide=True).build().write(Path(tmp) / f'w{seed}')
                r = check_oracle.check_world(world, db=Path(tmp) / f'w{seed}.duckdb', quiet=True)
                self.assertEqual(r['failed'], [], seed)
                self.assertEqual(r['pass'], 56)

    def test_unfamiliar_sheets_need_a_look(self):
        """The U questions use none of the sheet's abbreviated column names, and the sheet has more than 12 rows, so
        look shows examples of a column, not its every value (the look alone does not answer)."""
        plain = {'Unit', 'Supplier', 'Payee'}   # ordinary words, not the abbreviations the questions avoid
        for seed in range(30, 38):
            w = make_world.World(seed, wide=True).build()
            u = w.wide_facts['U']
            self.assertGreater(len(u['rows']), 12)
            for t in w.tasks:
                if t['id'].startswith('U'):
                    for c in set(u['C'].values()) - plain:
                        self.assertNotIn(c.lower(), t['turns'][0].lower(), (seed, t['id'], c))


if __name__ == '__main__':
    unittest.main()
