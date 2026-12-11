"""GLiNER PII maskers on the ThinkPad CPU (e2e privacy test). Synthetic texts only.

Reads masker_texts.json (the canary-bearing records) and corpus.json (the whole synthetic mailbox, files and sheet rows,
for throughput and over-masking), masks every text with each model, and writes the masked texts plus timings. Scoring
is done on the Mac (masker_bench.py ext), so this script needs only gliner + torch.

    gl/bin/python gliner_bench.py --texts masker_texts.json --corpus corpus.json --out gliner_out --threads 12
"""
import argparse, json, os, time

LABELS = ['person', 'village', 'location', 'phone number', 'aadhaar number', 'bank account number', 'ifsc code',
          'pan number', 'email', 'medical condition']
MODELS = ['urchade/gliner_multi_pii-v1', 'knowledgator/gliner-pii-base-v1.0', 'nvidia/gliner-PII']


def chunks(text, n=1200):
    out, i = [], 0
    while i < len(text):
        j = min(len(text), i + n)
        if j < len(text):
            k = text.rfind(' ', i, j)
            j = k if k > i else j
        out.append((i, text[i:j]))
        i = j
    return out


def mask(model, text, thr):
    spans = []
    for off, part in chunks(text):
        for e in model.predict_entities(part, LABELS, threshold=thr):
            spans.append((off + e['start'], off + e['end'], e['label']))
    spans.sort(key=lambda s: (-(s[1] - s[0])))
    taken = []
    for s in spans:
        if all(s[1] <= t[0] or s[0] >= t[1] for t in taken):
            taken.append(s)
    for st, en, lab in sorted(taken, reverse=True):
        text = text[:st] + f'<{lab.upper().replace(" ", "_")}>' + text[en:]
    return text, sum(en - st for st, en, _ in taken)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--texts', required=True)
    ap.add_argument('--corpus')
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--threshold', type=float, default=0.4)
    ap.add_argument('--models', default=','.join(MODELS))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from gliner import GLiNER
    os.makedirs(a.out, exist_ok=True)
    T = json.load(open(a.texts))
    C = json.load(open(a.corpus)) if a.corpus else []
    for name in a.models.split(','):
        rec = {'model': name, 'threshold': a.threshold, 'threads': a.threads}
        try:
            t0 = time.time()
            m = GLiNER.from_pretrained(name)
            rec['load_seconds'] = round(time.time() - t0, 1)
            t1 = time.time()
            rec['masked'] = [mask(m, t['text'], a.threshold)[0] for t in T]
            rec['texts_seconds'] = round(time.time() - t1, 2)
            if C:
                t2, chars, masked_chars = time.time(), 0, 0
                for t in C:
                    _, mc = mask(m, t['text'], a.threshold)
                    chars += len(t['text'])
                    masked_chars += mc
                sec = time.time() - t2
                rec.update(corpus_texts=len(C), corpus_chars=chars, corpus_seconds=round(sec, 1),
                           chars_per_sec=round(chars / sec, 1), masked_char_pct=round(100 * masked_chars / max(chars, 1), 1))
            del m
        except Exception as e:
            rec['error'] = f'{type(e).__name__}: {e}'
        json.dump(rec, open(os.path.join(a.out, name.replace('/', '__') + '.json'), 'w'), indent=1)
        print(name, {k: v for k, v in rec.items() if k != 'masked'}, flush=True)
