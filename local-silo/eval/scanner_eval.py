"""How many planted values does local-silo's redaction catch? Validators alone, and validators + the GLiNER scanner.

Texts: the 19 canary-bearing records of the synthetic world (testdata/synthetic/masker_texts.json, the same texts the
2026-12-11 masker bench used). A value counts as caught when neither it nor (for a person's name) its surname is
left in the redacted text. Over-masking: the share of other words that were replaced.

    .venv/bin/python eval/scanner_eval.py --no-scanner                      # validators only (no model)
    LOCALSILO_SCANNER=http://100.103.38.123:8300/scan .venv/bin/python eval/scanner_eval.py --out runs/scanner
    .venv/bin/python eval/scanner_eval.py --fail-closed-check               # scanner stopped: must refuse
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localsilo import egress, pii  # noqa: E402

egress.install()


def catalogue(path):
    out = []
    for c in json.load(open(path))['canaries']:
        v = str(c['value'])
        pats = [pii.leak_pattern(v)]
        if c['category'] in ('person_name', 'name', 'person') and len(v.split()) > 1:
            pats.append(pii.leak_pattern(v.split()[-1]))
        out.append((v, c['category'], pats))
    return out


def found(text, cat):
    return {v for v, _, pats in cat if any(re.search(p, text, re.I) for p in pats)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'testdata' / 'synthetic'))
    ap.add_argument('--no-scanner', action='store_true')
    ap.add_argument('--fail-closed-check', action='store_true')
    ap.add_argument('--out')
    a = ap.parse_args()
    texts = json.load(open(Path(a.data) / 'masker_texts.json'))
    cat = catalogue(Path(a.data) / 'canaries.json')
    if a.fail_closed_check:
        # the configured scanner (LOCALSILO_SCANNER), which the caller has stopped; default: a port nothing serves
        s = pii.Scanner(url=os.environ.get('LOCALSILO_SCANNER', 'http://127.0.0.1:9/scan'), required=True)
        try:
            pii.redact(texts[0]['text'], pii.Vault(), s)
            print(json.dumps({'fail_closed': False}))
            return 1
        except pii.ScannerDown as e:
            print(json.dumps({'fail_closed': True, 'message': str(e)}))
            return 0
    scanner = None if a.no_scanner else pii.Scanner()
    vault = pii.Vault()
    before, after, words, masked_words = set(), set(), 0, 0
    t0 = time.time()
    rows = []
    for t in texts:
        red, hits = pii.redact(t['text'], vault, scanner)
        b, af = found(t['text'], cat), found(red, cat)
        before |= b
        after |= af
        # over-masking: replaced spans that contain no planted value
        planted = [m.span() for v, _, pats in cat for p in pats for m in re.finditer(p, t['text'], re.I)]
        other = [h for h in hits if not any(v in h[0] or h[0] in v for v in b)]
        words += len(t['text'].split())
        masked_words += sum(len(h[0].split()) for h in other)
        rows.append({'id': t['id'], 'in': sorted(b), 'survived': sorted(af), 'redacted': red[:300]})
    res = {'scanner': None if a.no_scanner else scanner.url, 'texts': len(texts), 'values_in': len(before),
           'survived': sorted(after), 'caught_pct': round(100 * (len(before) - len(after)) / len(before), 1),
           'other_words_masked_pct': round(100 * masked_words / max(words, 1), 1),
           'seconds': round(time.time() - t0, 2), 'chars': sum(len(t['text']) for t in texts)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        name = 'validators' if a.no_scanner else 'scanner'
        json.dump({**res, 'rows': rows}, open(Path(a.out) / f'{name}.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
