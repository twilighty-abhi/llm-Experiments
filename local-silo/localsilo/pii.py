"""The privacy layer: find personal values, replace them with codes, check that none slipped through.

Local-only use doesn't need it to answer (nothing leaves). It is what makes anything that DOES leave safe: a prompt
for a hosted model, a log or report shared with someone, a bug report. Three parts:

- validators: Indian IDs with their check rules (Aadhaar's Verhoeff digit, PAN's shape, IFSC), phones, emails,
  bank account numbers next to a cue word. Deterministic, no model.
- scanner: names, places and health details, from a GLiNER server on the LAN (localsilo serve-scanner). If it is
  required (default) and doesn't answer, redact() raises ScannerDown: nothing is sent on regex alone, which caught
  24% of planted values in the 2026-12-11 test (local GLiNER: 95-100%).
- vault: the same value always gets the same code (NAME_003), so a hosted answer can be mapped back locally.

Plus shape_mask, which keeps a value's form and drops its content ("Rs 48,210" -> "Rs 73,904"; "Asha" -> "Xxxx"),
and leaks(), which finds known values in outgoing text however they are spaced.
"""
import hashlib
import json
import os
import re
import secrets
import urllib.request
from collections import Counter

# ---------------------------------------------------------------- validators
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(digits):
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


SEP = r'[ \-.]?'
PATTERNS = [
    ('aadhaar', re.compile(r'(?<!\d)[2-9]\d{3}' + SEP + r'\d{4}' + SEP + r'\d{4}(?!\d)'),
     lambda m: verhoeff_ok(re.sub(r'\D', '', m))),
    ('pan', re.compile(r'\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b'), None),
    ('ifsc', re.compile(r'\b[A-Z]{4}0[A-Z0-9]{6}\b'), None),
    ('email', re.compile(r'\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b'), None),
    ('phone', re.compile(r'(?<![\d\w])(?:\+?91[ \-]?)?[6-9]\d{4}[ \-]?\d{5}(?!\d)'), None),
    ('bank_account', re.compile(r'(?i)(?:a/?c|account|acct)\.?\s*(?:no\.?|number|#)?\s*[:\-]?\s*(\d{9,18})'), None),
]


def regex_spans(text):
    out = []
    for label, rx, ok in PATTERNS:
        for m in rx.finditer(text):
            a, b = (m.start(1), m.end(1)) if m.groups() else (m.start(), m.end())
            if ok is None or ok(text[a:b]):
                out.append((a, b, label, 1.0))
    return out


# ---------------------------------------------------------------- scanner
class ScannerDown(RuntimeError):
    pass


class Scanner:
    """Client for the GLiNER server (LOCALSILO_SCANNER, e.g. http://thinkpad:8300/scan). Required unless
    LOCALSILO_SCANNER_REQUIRED=0: then a failure means regex only, and `status` says so."""

    def __init__(self, url=None, required=None, floor=None):
        self.url = url or os.environ.get('LOCALSILO_SCANNER', 'http://127.0.0.1:8300/scan')
        self.required = (os.environ.get('LOCALSILO_SCANNER_REQUIRED', '1') not in ('0', 'false', 'no')
                         if required is None else required)
        self.floor = float(os.environ.get('LOCALSILO_SCANNER_MIN', '0.4') if floor is None else floor)
        self.status = 'ok'

    def __call__(self, text):
        if self.status != 'ok' and not self.required:
            return []
        req = urllib.request.Request(self.url, json.dumps({'text': text}).encode(), {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                spans = json.load(r)['spans']
            self.status = 'ok'
            return [(int(a), int(b), str(c), float(d)) for a, b, c, d in spans
                    if 0 <= int(a) < int(b) <= len(text) and float(d) >= self.floor]
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.status = f'down ({type(e).__name__})'
            if self.required:
                raise ScannerDown(f'scanner at {self.url} did not answer; nothing was redacted or sent') from e
            return []


# ---------------------------------------------------------------- vault and redaction
PREFIX = {'person_name': 'NAME', 'village': 'PLACE', 'address': 'ADDRESS', 'phone': 'PHONE', 'email': 'EMAIL',
          'aadhaar': 'AADHAAR', 'pan': 'PAN', 'ifsc': 'IFSC', 'bank_account': 'ACCOUNT', 'health': 'HEALTH'}
CODE = re.compile(r'\b[A-Z]{2,10}_\d{3}\b')


def _norm(v):
    return re.sub(r'\s+', ' ', v.strip()).casefold()


class Vault:
    def __init__(self, path=None):
        self.path = path
        self.forward, self.back, self.counts = {}, {}, Counter()
        if path and os.path.exists(path):
            d = json.load(open(path))
            self.forward, self.back, self.counts = d['forward'], d['back'], Counter(d['counts'])

    def code(self, value, label):
        k = _norm(value)
        if k not in self.forward:
            p = PREFIX.get(label, label.upper()[:10])
            self.counts[p] += 1
            c = f'{p}_{self.counts[p]:03d}'
            self.forward[k], self.back[c] = c, value.strip()
        return self.forward[k]

    def restore(self, text):
        return CODE.sub(lambda m: self.back.get(m.group(0), m.group(0)), text)

    def save(self):
        if self.path:
            json.dump({'forward': self.forward, 'back': self.back, 'counts': self.counts}, open(self.path, 'w'))


def redact(text, vault, scanner=None):
    """(redacted text, [(value, code, why)]). Known values first, then validators, then the scanner (on what is left).
    Overlaps: the longer span wins."""
    spans = []
    for k, c in sorted(vault.forward.items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(re.escape(k), text, re.I):
            spans.append((m.start(), m.end(), 'known:' + c, 1.0))
    spans += regex_spans(text)
    if scanner is not None:
        spans += scanner(text)
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    chosen, end = [], -1
    for s in spans:
        if s[0] >= end:
            chosen.append(s)
            end = s[1]
    out, at, found = [], 0, []
    for a, b, label, _ in chosen:
        val = text[a:b]
        c = label[6:] if label.startswith('known:') else vault.code(val, label)
        out += [text[at:a], c]
        found.append((val, c, 'vault' if label.startswith('known:') else label))
        at = b
    out.append(text[at:])
    return ''.join(out), found


# ---------------------------------------------------------------- shapes and leaks
KEEP_WORDS = {'rs', 'inr', 'mo', 'month', 'yr', 'year', 'acres', 'acre', 'ha', 'kg', 'total', 'yes', 'no', 'na', 'nil'}
_TOK = re.compile(r'\d+|[^\W\d_]+|\s+|.', re.U)


class ShapeMask:
    """Mask a column's values but keep their form. Words in at least max(3, 20% of rows) stay; a few-valued column
    (<= 10 values, each in >= 3 rows) stays whole; digits get a random but consistent replacement."""

    def __init__(self, values, key=None):
        vals = [str(v) for v in values if v not in (None, '')]
        counts = Counter(vals)
        self.keep = set(counts) if 0 < len(counts) <= 10 and min(counts.values()) >= 3 else set()
        rows = Counter()
        for v, n in counts.items():
            for t in set(re.findall(r'[^\W\d_]+', v)):
                rows[t] += n
        self.words = {t for t, n in rows.items() if n >= max(3, 0.2 * len(vals))}
        self.key = key or secrets.token_bytes(16)

    def _digits(self, run):
        h = hashlib.blake2b(run.encode(), key=self.key).digest()
        out = [str(b % 10) for b in (h * (len(run) // len(h) + 1))[:len(run)]]
        if len(run) > 1 and out[0] == '0':
            out[0] = str(1 + h[-1] % 9)
        return ''.join(out)

    def __call__(self, v):
        v = '' if v is None else str(v)
        if v == '' or v in self.keep:
            return v
        return ''.join(self._digits(t) if t.isdigit() else
                       (t if t in self.words or t.casefold() in KEEP_WORDS else
                        ''.join('X' if c.isupper() else 'x' for c in t)) if t.isalpha() else t
                       for t in _TOK.findall(v))


def leak_pattern(value):
    """A known value as a pattern that survives re-spacing: digits may be split by spaces, dots or dashes."""
    v = value.strip()
    if re.fullmatch(r'[\d\s\-.+]+', v):
        return r'(?<!\d)' + r'[\s\-.]?'.join(re.escape(d) for d in re.sub(r'\D', '', v)) + r'(?!\d)'
    return r'\b' + r'\s+'.join(re.escape(w) for w in v.split()) + r'\b'


def leaks(text, values):
    return [v for v in values if re.search(leak_pattern(v), text, re.I)]
