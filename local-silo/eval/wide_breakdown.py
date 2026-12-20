"""Per-family scores on the wide held-out worlds (w25, w26): base families (M S P F K H) vs the new ones
(B mail body, D document text, X cross-source, U unfamiliar sheet). A task counts when shown and answer both pass.

    .venv/bin/python eval/wide_breakdown.py runs/n18
"""
import collections
import json
import re
import sys
from pathlib import Path

FAM = {'B': 'mail body', 'D': 'doc text', 'X': 'cross-source', 'U': 'unfamiliar sheet'}


def main(run_dir):
    rows = collections.defaultdict(lambda: collections.Counter())
    for d in sorted(Path(run_dir).glob('*-w2[56]-r*')):
        m = re.match(r'(mac|tp)-(.+)-v4-(w2[56])-r(\d+)$', d.name)
        if not m or not (d / 'records.jsonl').exists():
            continue
        c = rows[m.group(2)]
        c['runs'] += 1
        for l in open(d / 'records.jsonl'):
            r = json.loads(l)
            f = r['task'][0] if r['task'][0] in FAM else 'base'
            ok = bool(r.get('shown') and r.get('answer'))
            c[f + '_n'] += 1
            c[f] += ok
    cols = ['base'] + list(FAM)
    print('| model | runs | ' + ' | '.join(FAM.get(f, 'old kinds') for f in cols) + ' | new kinds total |')
    print('|' + '---|' * (len(cols) + 3))
    for k, c in sorted(rows.items()):
        new = sum(c[f] for f in FAM), sum(c[f + '_n'] for f in FAM)
        cells = [f"{100 * c[f] / c[f + '_n']:.0f}%" if c[f + '_n'] else '-' for f in cols]
        print(f"| {k} | {c['runs']} | " + ' | '.join(cells) + f" | {new[0]}/{new[1]} ({100 * new[0] / max(1, new[1]):.0f}%) |")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'runs/n18')
