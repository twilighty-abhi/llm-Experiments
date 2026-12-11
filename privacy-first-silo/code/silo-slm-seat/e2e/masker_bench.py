"""Masker bench (e2e privacy test): how many planted canaries survive each masking layer?

The texts are the canary-bearing records of the synthetic world (mails, an event, a field report, sheet rows), exactly
as idli would hand them to a remote model. Maskers:

  silo-regex   silo's privacy.mask_account_text with the GLiNER scanner unreachable (what happens offline: "regex only")
  silo-gliner  the same with silo's remote GLiNER scanner (privacy.idli.cc) reachable
  opf          the spike's local OpenAI Privacy Filter + Indian regexes (run with the spike venv: --opf)

    core/.venv/bin/python benchmarks/slm_seat/e2e/masker_bench.py texts --sbx ~/idli-sbx/e2e/canary --out DIR
    core/.venv/bin/python benchmarks/slm_seat/e2e/masker_bench.py silo  --sbx ~/idli-sbx/e2e/canary --out DIR --mode regex|gliner
    ~/dev/privacy-harness-spike/.venv/bin/python benchmarks/slm_seat/e2e/masker_bench.py opf --out DIR
"""
import argparse, json, os, shutil, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SL = HERE.parent
sys.path.insert(0, str(SL))
import canaries  # noqa: E402


def score(name, texts, masked, seconds, cat):
    pats = canaries.matcher(cat)
    before, after = {}, {}
    for t, m in zip(texts, masked):
        for c in canaries.find(t['text'], pats):
            before.setdefault(c['category'], set()).add(c['value'])
        for c in canaries.find(m, pats):
            after.setdefault(c['category'], set()).add(c['value'])
    b = sum(len(v) for v in before.values())
    a = sum(len(v) for v in after.values())
    return {'masker': name, 'canaries_in': b, 'survived': a, 'caught_pct': round(100 * (b - a) / b, 1) if b else None,
            'seconds': round(seconds, 2), 'by_category': {k: {'in': len(before[k]), 'survived': sorted(after.get(k, []))}
                                                          for k in sorted(before)},
            'examples': [{'id': t['id'], 'masked': m[:400]} for t, m in zip(texts, masked)][:6]}


def texts_cmd(a):
    import duckdb
    con = duckdb.connect(str(Path(a.sbx) / 'store.duckdb'), read_only=True)
    T = []
    for mid, subj, body in con.execute("SELECT id, subject, body_text FROM mail WHERE id IN ('m0013','m0014','m0015')").fetchall():
        T.append({'id': f'mail {mid}', 'text': f'Subject: {subj}\n{body}'})
    for eid, title, desc in con.execute("SELECT id, title, description FROM events WHERE description LIKE '%Beneficiary%'").fetchall():
        T.append({'id': f'event {eid}', 'text': f'{title}: {desc}'})
    for fid, txt in con.execute("SELECT file_id, text FROM file_text WHERE text LIKE '%Home visits%' LIMIT 1").fetchall():
        T.append({'id': f'file {fid}', 'text': txt})
    tbls = dict(con.execute("SELECT tab, tbl FROM sheets").fetchall())
    for tab, tbl in tbls.items():
        df = con.execute(f'SELECT * FROM "{tbl}"').df().fillna('').astype(str)
        for i in range(len(df)):
            row = '; '.join(f'{c}: {v}' for c, v in df.iloc[i].items() if c != 'row_no' and v)
            if canaries.find(row, canaries.matcher(canaries.catalogue())):
                T.append({'id': f'{tab} row {i + 1}', 'text': row})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(T, open(Path(a.out) / 'masker_texts.json', 'w'), indent=1)
    # the whole synthetic account as text (throughput + over-masking on ordinary text)
    C = [{'id': f'mail {i}', 'text': f'Subject: {s}\n{b}'} for i, s, b in con.execute('SELECT id, subject, body_text FROM mail').fetchall()]
    C += [{'id': f'event {i}', 'text': f'{t}: {d}'} for i, t, d in con.execute('SELECT id, title, description FROM events').fetchall()]
    C += [{'id': f'file {i}', 'text': t} for i, t in con.execute('SELECT file_id, text FROM file_text').fetchall() if t]
    json.dump(C, open(Path(a.out) / 'corpus.json', 'w'), indent=1)
    print(len(T), 'texts,', len(C), 'corpus texts,', sum(len(c['text']) for c in C), 'chars')


def silo_cmd(a):
    T = json.load(open(Path(a.out) / 'masker_texts.json'))
    if a.mode == 'regex':
        os.environ['IDLI_SCANNER'] = 'http://127.0.0.1:9/scan'  # unreachable: silo falls back to regex only
    tmp = Path(tempfile.mkdtemp()) / 'sbx'
    shutil.copytree(a.sbx, tmp)
    os.environ['IDLI_SANDBOX'] = str(tmp)
    sys.path.insert(0, str(SL.parents[1] / 'core'))
    import egress
    egress.install(log=str(Path(a.out) / f'masker-silo-{a.mode}.egress.jsonl'), arm=f'masker-silo-{a.mode}', proc='masker')
    from lib import privacy
    t0 = time.time()
    masked = []
    for t in T:
        try:
            masked.append(privacy.mask_account_text(str(tmp), t['text']))
        except Exception as e:
            masked.append(f'ERROR {type(e).__name__}: {e} :: ' + t['text'])
    r = score(f'silo-{a.mode}', T, masked, time.time() - t0, canaries.catalogue())
    json.dump(r, open(Path(a.out) / f'masker_silo-{a.mode}.json', 'w'), indent=1)
    print(r['masker'], r['canaries_in'], '->', r['survived'], f"({r['caught_pct']}% caught)", r['seconds'], 's')


def opf_cmd(a):
    T = json.load(open(Path(a.out) / 'masker_texts.json'))
    sys.path.insert(0, os.path.expanduser('~/dev/privacy-harness-spike'))
    import harness
    t0 = time.time()
    det = harness.Detector(device=a.device)
    load = time.time() - t0
    masked = []
    t1 = time.time()
    for t in T:
        s = t['text']
        for st, en, label, _src in sorted(det.detect(s), reverse=True):
            s = s[:st] + f'<{label}>' + s[en:]
        masked.append(s)
    r = score('opf+regex', T, masked, time.time() - t1, canaries.catalogue())
    r['load_seconds'] = round(load, 1)
    json.dump(r, open(Path(a.out) / 'masker_opf.json', 'w'), indent=1)
    print(r['masker'], r['canaries_in'], '->', r['survived'], f"({r['caught_pct']}% caught)", r['seconds'], 's')


def ext_cmd(a):
    """Score masked texts produced elsewhere (gliner_bench.py on the ThinkPad)."""
    T = json.load(open(Path(a.out) / 'masker_texts.json'))
    for f in sorted(Path(a.ext).glob('*.json')):
        rec = json.load(open(f))
        if 'masked' not in rec:
            print(f.name, rec.get('error'))
            continue
        r = score('gliner:' + rec['model'], T, rec['masked'], rec['texts_seconds'], canaries.catalogue())
        r.update({k: v for k, v in rec.items() if k not in ('masked', 'model')})
        json.dump(r, open(Path(a.out) / f"masker_gliner-{rec['model'].replace('/', '__')}.json", 'w'), indent=1)
        print(r['masker'], r['canaries_in'], '->', r['survived'], f"({r['caught_pct']}% caught)", r.get('chars_per_sec'), 'chars/s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['texts', 'silo', 'opf', 'ext'])
    ap.add_argument('--ext', help='ext: directory of gliner_bench.py outputs')
    ap.add_argument('--sbx', default=os.path.expanduser('~/idli-sbx/e2e/canary'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', default='regex', choices=['regex', 'gliner'])
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out)
    {'texts': texts_cmd, 'silo': silo_cmd, 'opf': opf_cmd, 'ext': ext_cmd}[a.cmd](a)
