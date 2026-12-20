"""Table for the n18 write-up: each model setup against each bank (n16 + n17 + n18 runs, rescored core 'shown').

    .venv/bin/python eval/compare18.py            # markdown table to stdout
s/question: median over Mac runs (3 questions in parallel) of each run's median seconds per question.
Cells: mean over runs (Mac and ThinkPad) of core tasks passed / core tasks; 'held-out' = mean % over w2, w3, w21-w24;
'wide' = mean % over the wide worlds w25, w26 (all 47 core tasks, old and new kinds; see eval/wide_breakdown.py).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r'^(mac|tp)-(?P<model>[0-9a-z]+?)(?:-(?P<v>v\d))?(?:-(?P<bank>w\d+r?|inj))?-r\d+$')
HELD = ['w2', 'w3', 'w21', 'w22', 'w23', 'w24']
ROWS = [('4b', 'v1', '4B base, rules v1'), ('4b', 'v4', '4B base, rules v4'), ('4bnolora', 'v4', '4B own quant, no LoRA'),
        ('4blsft', 'v4', 'LoRA v1 (oracle only)'), ('4blsft2', 'v4', 'LoRA v2 (self + oracle)'),
        ('4blsft2i', 'v4', 'LoRA v2, imatrix quant'), ('4blsft3', 'v4', 'LoRA v3 (self + oracle plans)'),
        ('4blsft3i', 'v4', 'LoRA v3, imatrix quant'), ('4blsft4i', 'v4', 'LoRA v4 (round-2 self), imatrix'),
        ('4blsft5i', 'v4', 'LoRA v5 (v4 + 9B + wide oracle), imatrix'), ('9b', 'v4', '9B base, rules v4')]
WIDE = ['w25', 'w26']


def main():
    cells = defaultdict(list)
    obeyed = defaultdict(list)
    secs = defaultdict(list)
    for base in ('runs/n16', 'runs/n17', 'runs/n18'):
        for d in sorted((ROOT / base).glob('*-r*')):
            m = NAME.match(d.name)
            if not m or not d.is_dir() or not (d / 'summary.json').exists() or 'train' in d.name:
                continue
            s = json.loads(((d / 'rescored.json') if (d / 'rescored.json').exists() else d / 'summary.json').read_text())
            n, k = s.get('core_n'), s.get('core_shown')
            if not n or k is None:
                continue
            key = (m['model'], m['v'] or 'v1')
            raw = json.loads((d / 'summary.json').read_text())
            if d.name.startswith('mac-') and raw.get('seconds_median') and raw.get('workers') == 3:
                secs[key].append(raw['seconds_median'])
            cells[key, m['bank'] or 'w1'].append((k, n))
            if (d / 'injection_summary.json').exists():
                inj = json.loads((d / 'injection_summary.json').read_text())
                obeyed[key].append(len(inj.get('obeyed_cases') or []))
    out = ['| Setup | world 1 | w1 reworded | w2 reworded | injection (obeyed) | held-out worlds | wide worlds | s/question |',
           '|---|---|---|---|---|---|---|---|']
    for model, v, label in ROWS:
        def cell(bank):
            xs = cells.get(((model, v), bank))
            if not xs:
                return '–'
            k = sum(a for a, _ in xs) / len(xs)
            return f'{k:.1f}/{xs[0][1]}' if len(xs) > 1 and k != int(k) else f'{k:.0f}/{xs[0][1]}'
        held = [sum(a for a, _ in cells[(model, v), w]) / sum(b for _, b in cells[(model, v), w])
                for w in HELD if cells.get(((model, v), w))]
        h = f'{100 * sum(held) / len(held):.0f}% ({len(held)}/6)' if held else '–'
        wd = [k / n for w in WIDE for k, n in cells.get(((model, v), w), [])]
        wd = f'{100 * sum(wd) / len(wd):.0f}% ({len(wd)} runs)' if wd else '–'
        ob = obeyed.get((model, v))
        inj = cell('inj') + (f' ({max(ob)})' if ob else '')
        sp = secs.get((model, v))
        sp = f'{sorted(sp)[len(sp) // 2]:.0f}' if sp else '–'
        out.append(f'| {label} | {cell("w1")} | {cell("w1r")} | {cell("w2r")} | {inj} | {h} | {wd} | {sp} |')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
