"""local-silo: ask questions about your own data with a local model; nothing leaves your machines.

    localsilo ingest DIR [--db store.duckdb]      load a folder of mail, calendar, files and sheets
    localsilo ask "question" [--db ...]           answer with the local model (LOCALSILO_MODEL_URL)
    localsilo check [--ping]                      where each part sends data, and whether that is private
    localsilo menu [--schema]                     what the model is told about the store (and its action schema)
    localsilo redact "text" | --file F            what a hosted model would see (scanner + validators + codes)
    localsilo serve-scanner [...]                 run the GLiNER scanner (on the ThinkPad)

The store defaults to $LOCALSILO_DB or ./store.duckdb.
"""
import argparse
import json
import os
import sys

from . import egress

egress.install()  # before anything else can open a connection


def _db(a):
    return a.db or os.environ.get('LOCALSILO_DB') or 'store.duckdb'


def check(ping=False):
    import urllib.parse
    from . import pii
    parts = []
    for name, env, default in (('model', 'LOCALSILO_MODEL_URL', 'http://127.0.0.1:8080'),
                               ('judge', 'LOCALSILO_JUDGE_URL', None),
                               ('scanner', 'LOCALSILO_SCANNER', 'http://127.0.0.1:8300/scan')):
        url = os.environ.get(env) or default or os.environ.get('LOCALSILO_MODEL_URL') or 'http://127.0.0.1:8080'
        host = urllib.parse.urlsplit(url).hostname or ''
        row = {'part': name, 'url': url, 'zone': egress.zone(host), 'note': ''}
        if name == 'scanner':
            row['note'] = 'required: redaction fails closed' if pii.Scanner().required else 'optional: regex only if down'
        if ping:
            probe = url.rsplit('/', 1)[0] + '/health' if name == 'scanner' else url.rstrip('/') + '/health'
            try:
                egress.check(probe)
                import urllib.request
                with urllib.request.urlopen(probe, timeout=5) as r:
                    row['note'] += f' answers ({r.status})'
            except Exception as e:
                row['note'] += f' no answer ({type(e).__name__})'
        parts.append(row)
    problems = [f"{p['part']} is at {p['url']} ({p['zone']})" for p in parts if p['zone'] == 'remote']
    return {'offline_guard': egress.offline(), 'ok': not problems and egress.offline(), 'problems': problems,
            'parts': parts}


def main(argv=None):
    p = argparse.ArgumentParser(prog='localsilo', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('ingest')
    i.add_argument('dir')
    i.add_argument('--db')
    q = sub.add_parser('ask')
    q.add_argument('question', nargs='+')
    q.add_argument('--db')
    q.add_argument('--json', action='store_true', help='the whole record: actions, results, timings')
    c = sub.add_parser('check')
    c.add_argument('--ping', action='store_true')
    m = sub.add_parser('menu')
    m.add_argument('--db')
    m.add_argument('--schema', action='store_true')
    r = sub.add_parser('redact')
    r.add_argument('text', nargs='*')
    r.add_argument('--file')
    r.add_argument('--no-scanner', action='store_true', help='validators only (shows what regex alone misses)')
    s = sub.add_parser('serve-scanner', add_help=False)
    a, rest = p.parse_known_args(argv)

    if a.cmd == 'serve-scanner':
        from . import scanner_server
        return scanner_server.main(rest)
    if rest:
        p.error('unrecognised arguments: ' + ' '.join(rest))
    if a.cmd == 'ingest':
        from . import store
        print(json.dumps(store.ingest(a.dir, _db(a))))
        return 0
    if a.cmd == 'check':
        rep = check(a.ping)
        print('offline guard: ' + ('on (remote sends are refused)' if rep['offline_guard'] else 'OFF'))
        for x in rep['parts']:
            print(f"  {x['part']:<8} {x['zone']:<11} {x['url']}  {x['note']}")
        print('private: nothing configured leaves your machines' if rep['ok'] else
              'NOT PRIVATE: ' + ('; '.join(rep['problems']) or 'the offline guard is off'))
        return 0 if rep['ok'] else 1
    if a.cmd == 'redact':
        from . import pii
        text = open(a.file).read() if a.file else ' '.join(a.text)
        out, found = pii.redact(text, pii.Vault(), None if a.no_scanner else pii.Scanner())
        print(out)
        print(f'\n({len(found)} values replaced)', file=sys.stderr)
        return 0
    from . import store
    con = store.connect(_db(a))
    if a.cmd == 'menu':
        from . import actions
        cat = actions.Catalogue(con)
        print(json.dumps(actions.plan_schema(cat), indent=1) if a.schema else cat.menu())
        return 0
    if a.cmd == 'ask':
        from . import agent, llm
        model = llm.Model()
        judge = llm.Model(os.environ['LOCALSILO_JUDGE_URL']) if os.environ.get('LOCALSILO_JUDGE_URL') else model
        rec = agent.ask(con, model, ' '.join(a.question), judge_model=judge)
        if a.json:
            print(json.dumps(rec, indent=1, ensure_ascii=False, default=str))
        else:
            for s_ in rec['rounds']:
                for x in s_['results']:
                    print('$ ' + json.dumps(x['action'], ensure_ascii=False), file=sys.stderr)
            print(rec.get('answer') or rec.get('cannot') or '(no answer)')
        return 0


if __name__ == '__main__':
    sys.exit(main())
