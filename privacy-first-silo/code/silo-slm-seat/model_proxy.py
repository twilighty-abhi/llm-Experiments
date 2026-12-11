"""A tiny OpenAI-compatible endpoint that puts any model in idli's 9B seat.

idli calls the private 9B at  POST /v1/chat/completions  (rs._nine: temperature 0, response_format json_schema,
chat_template_kwargs.enable_thinking=false). This proxy answers that call with one of:

  mlx:<hf repo>          a local MLX model, in this process (one request at a time)
  ollama:<tag>           a local Ollama model (native /api/chat, think off, format = the JSON schema)
  anthropic:<model>      a Claude model through the Messages API (an LLM sitting in the SLM's seat)

Every backend gets the same request: the same system prompt, menu, rules and token cap that idli gives its 9B.
The JSON schema is added to the system prompt as text for every backend (mlx has no grammar here; Ollama also
gets it as `format`). Each call is logged (seconds, tokens) to --log.

    python model_proxy.py --port 8291 --backend mlx:mlx-community/Qwen3.5-9B-4bit --log calls.jsonl
"""
import argparse, json, os, re, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import egress  # noqa: E402  (e2e test: logs every outbound call this proxy makes; no-op unless E2E_EGRESS_LOG is set)
egress.install()

LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
ARGS = None
STATE = {}


def schema_hint(body):
    rf = body.get('response_format') or {}
    sch = (rf.get('json_schema') or {}).get('schema') if rf.get('type') == 'json_schema' else None
    if not sch:
        return None, ''
    return sch, ('\n\nReply with one JSON object only, no prose and no code fences, matching this JSON schema: '
                 + json.dumps(sch, separators=(',', ':')))


def text_of(content):
    if isinstance(content, str):
        return content
    return '\n'.join(p.get('text', '') for p in content or [] if isinstance(p, dict) and p.get('type') == 'text')


def views_first(msgs):
    """Move the menu's 'Views (...)' line to the top of the menu, with a note: small seats read the top of the menu.
    idli puts the menu in the USER message (system = grammar), so look in every message."""
    out = []
    for m in msgs:
        lines = m['content'].split('\n')
        v = [l for l in lines if l.startswith('Views (the person confirmed')]
        if not v:
            out.append(m)
            continue
        rest = [l for l in lines if l not in v]
        i = next((k for k, l in enumerate(rest) if l.startswith('Resources and fields:')), 0)
        note = ('USE THESE VIEWS FIRST: they are clean, confirmed tables (one row per record, numbers as numbers). '
                'Query them with idli query "SELECT ... FROM <view>"; use raw sheet tables only for columns the views lack.')
        rest[i:i] = [note, v[0], '']
        out.append({'role': m['role'], 'content': '\n'.join(rest)})
    return out


def with_hint(messages, hint):
    msgs = [{'role': m['role'], 'content': text_of(m.get('content'))} for m in messages]
    if ARGS is not None and getattr(ARGS, 'views_first', False):
        msgs = views_first(msgs)
    if not hint:
        return msgs
    if msgs and msgs[0]['role'] == 'system':
        msgs[0] = {'role': 'system', 'content': msgs[0]['content'] + hint}
    else:
        msgs.insert(0, {'role': 'system', 'content': hint.strip()})
    return msgs


# ---------------------------------------------------------------- constrained decoding (mlx)
STRICT_PLAN = False
Q_IN_DQ = r'"(?:[^"\'\\]|\'[^\'\\]*\')*"'          # "..." with balanced '...' inside (SQL literals)
Q_IN_SQ = r"'(?:[^'\"\\]|\"[^\"\\]*\")*'"          # '...' with balanced "..." inside (quoted phrases)
CMD_RE = (r'idli (list|get|summarise|define|judge|query|view|draft|date|help)'
          r'( ([^\'"\s]+|' + Q_IN_DQ + '|' + Q_IN_SQ + r'))*')


def strict_plan_lark(verbs='list|get|summarise|define|judge|query|view|draft|date|help'):
    """The same plan as a Lark grammar over the RAW JSON text. llguidance's JSON-schema `pattern` stops constraining
    after the first escaped quote (\\" inside a string), which is exactly where the 9B/4B break their quoting, so the
    command strings are spelled out here with the JSON escaping made explicit."""
    dq = r'\\"([^"\\\']|\'[^\'"\\]*\')*\\"'      # \"...\" : no raw " or \ inside; '...' SQL literals allowed
    sq = r"'([^'\"\\]|\\\")*'"                   # '...' : \" pairs allowed (quoted identifiers)
    bare = r"[^'\"\\ \t\n]+"
    return f'''
start: "{{" body "}}"
body: "\\"commands\\":[" CMD ("," CMD)~0..5 "]" ("," "\\"continue\\":" BOOL)?
    | "\\"cannot\\":" STR "," "\\"needs\\":" NEEDS
CMD: /"idli ({verbs})( ({bare}|{dq}|{sq}))*"/
STR: /"([^"\\\\\\n]|\\\\["\\\\\\/nt])*"/
BOOL: "true" | "false"
NEEDS: "\\"clarify\\"" | "\\"new_connector\\"" | "\\"new_write_action\\"" | "\\"not_in_data\\""
'''


def strict_plan(schema):
    """idli's plan schema, tightened: every command is `idli VERB ...` and every quote is closed, SQL quotes too;
    `needs` is one of idli's kinds. Applied only to the mapper's plan schema."""
    props = schema.get('properties', {})
    if 'commands' not in props:
        return schema
    return {'type': 'object', 'additionalProperties': False, 'properties': {
        'commands': {'type': 'array', 'maxItems': 6, 'items': {'type': 'string', 'pattern': '^' + CMD_RE + '$'}},
        'continue': {'type': 'boolean'},
        'cannot': {'type': 'string'},
        'needs': {'type': 'string', 'enum': ['clarify', 'new_connector', 'new_write_action', 'not_in_data']}}}


def grammar_processor(tok, vocab, schema, lark=None):
    import llguidance, llguidance.hf, llguidance.mlx as llmx
    from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask
    key = ('lltok', vocab)
    if key not in STATE:
        hf = tok._tokenizer
        eos = sorted({i for i in [hf.convert_tokens_to_ids('<|im_end|>'), hf.eos_token_id] if isinstance(i, int)})
        STATE[key] = llguidance.hf.from_tokenizer(hf, n_vocab=vocab, eos_token=eos)
    lltok = STATE[key]
    grammar = (llguidance.LLMatcher.grammar_from_lark(lark) if lark else
               llguidance.LLMatcher.grammar_from_json_schema(schema, defaults={'whitespace_flexible': False}))
    matcher = llguidance.LLMatcher(lltok, grammar)
    mask = allocate_token_bitmask(1, lltok.vocab_size)
    seen = {}

    def proc(tokens, logits):
        n = int(tokens.shape[-1])
        if 'n' in seen and n > seen['n']:
            matcher.consume_token(int(tokens[-1].item()))
        seen['n'] = n
        if matcher.is_error():
            return logits
        fill_next_token_bitmask(matcher, mask, 0)
        return llmx.apply_token_bitmask(logits, mask)
    return proc, matcher



ROUTES = ['mail', 'calendar', 'files', 'sheet_rows', 'other']
ROUTE_Q = ('\n\nBefore planning: which data does this ask need? Answer with one word: mail; calendar; files (Drive files, '
           'folders, photos, docs, or which spreadsheet exists / is biggest); sheet_rows (values, counts or totals INSIDE a '
           'spreadsheet\'s rows, e.g. how many households, most common crop, volunteers from a village); other (greetings, '
           'help, apps or data that are not synced, sending or deleting).')
SHEET_HINT = ('\n\nThis ask is about values inside spreadsheet rows. Do NOT use `idli list sheets` (that lists spreadsheet files). '
              'Use idli query "SELECT ... FROM <view or SQL table>" (views first when they exist), or idli list rows --sheet "NAME" '
              '--where ... --count, or idli get sheet "NAME" --outline to see the real columns first.')


GENERIC = {'name', 'names', 'email', 'emails', 'date', 'dates', 'status', 'note', 'notes', 'type', 'phone', 'owner', 'title', 'stage',
           'organisation', 'amount', 'from', 'with', 'this', 'that', 'what', 'which', 'many', 'much', 'list', 'show', 'sheet',
           'tracker', 'register', '2025', '2026', 'xlsx', 'sheet1', 'unnamed', 'leads', 'lead', 'reply', 'replied', 'outreach',
           'field', 'fields', 'report', 'reports', 'spreadsheet', 'spreadsheets', 'rows', 'file', 'files', 'folder', 'photo', 'photos',
           'document', 'meeting', 'meetings'}


def _stems(text):
    out = set()
    for w in re.findall(r'[a-z0-9]{4,}', text.lower().replace('_', ' ')):
        out.add(w[:-1] if w.endswith('s') and len(w) > 4 else w)
    return out - {g[:-1] if g.endswith('s') and len(g) > 4 else g for g in GENERIC}


def route_rules(msgs):
    """Deterministic router: an ask is about sheet rows when it names a sheet, tab, view or a distinctive column of THIS store.
    idli's mapper puts the menu and 'Request: <ask>' in the user message."""
    vocab = set()
    ask = ''
    for m in msgs:
        for line in m['content'].split('\n'):
            if line.startswith('- rows --sheet') or line.startswith('Views ('):
                vocab |= _stems(re.sub(r'SQL table \w+|\d+ rows', ' ', line.split(':', 1)[-1]))
            if line.startswith('Request: '):
                ask = line[len('Request: '):]
    return 'sheet_rows' if _stems(ask) & vocab else 'other'


def route_of(model, tok, msgs, vocab):
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    q = [dict(m) for m in msgs]
    q[-1] = {'role': q[-1]['role'], 'content': q[-1]['content'] + ROUTE_Q}
    prompt = tok.apply_chat_template(q, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    lark = 'start: ' + ' | '.join(f'"{r}"' for r in ROUTES)
    proc, _ = grammar_processor(tok, vocab, None, lark)
    out = generate(model, tok, prompt, max_tokens=6, sampler=make_sampler(temp=0.0), logits_processors=[proc])
    return out.strip()

# ---------------------------------------------------------------- backends
def run_mlx(repo, body, msgs, schema=None):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    if repo not in STATE:
        STATE[repo] = load(repo, adapter_path=ARGS.adapter) if ARGS.adapter else load(repo)
    model, tok = STATE[repo]
    vocab = model.args.vocab_size if hasattr(model, 'args') and hasattr(model.args, 'vocab_size') else None
    vocab = vocab or model.language_model.args.vocab_size
    is_plan = schema is not None and 'commands' in schema.get('properties', {})
    route = None
    if is_plan and ARGS.route_rules:
        route = route_rules(msgs)
    elif is_plan and ARGS.route:
        with LOCK:
            route = route_of(model, tok, msgs, vocab)
        if route == 'sheet_rows' and msgs and msgs[0]['role'] == 'system':
            msgs = [{'role': 'system', 'content': msgs[0]['content'] + SHEET_HINT}] + msgs[1:]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    rp = body.get('repeat_penalty')
    procs = make_logits_processors(repetition_penalty=rp) if rp else []
    gerr = None
    if schema is not None and ARGS.grammar:
        try:
            verbs = 'query|get sheet|list rows' if route == 'sheet_rows' else None
            lark = ((strict_plan_lark(verbs) if verbs else strict_plan_lark())
                    if ARGS.lark and is_plan else None)
            proc, matcher = grammar_processor(tok, vocab, strict_plan(schema) if STRICT_PLAN else schema, lark)
            procs = list(procs) + [proc]
        except Exception as e:
            gerr = f'{type(e).__name__}: {e}'
    with LOCK:
        t0 = time.time()
        out = generate(model, tok, prompt, max_tokens=int(body.get('max_tokens') or 512),
                       sampler=make_sampler(temp=float(body.get('temperature') or 0.0)),
                       logits_processors=procs or None)
    if gerr is None and schema is not None and ARGS.grammar and matcher.is_error():
        gerr = 'matcher: ' + (matcher.get_error() or '')[:200]
    return out, {'in_tok': len(tok.encode(prompt)), 'out_tok': len(tok.encode(out)), 'gen_s': round(time.time() - t0, 2),
                 'grammar_error': gerr, 'route': route}


def run_ollama(tag, body, msgs, schema):
    req = {'model': tag, 'messages': msgs, 'stream': False, 'think': False,
           'options': {'temperature': float(body.get('temperature') or 0.0), 'num_predict': int(body.get('max_tokens') or 512),
                       'num_ctx': 16384}}
    if schema:
        req['format'] = schema
    if body.get('repeat_penalty'):
        req['options']['repeat_penalty'] = body['repeat_penalty']
    r = urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11434/api/chat', json.dumps(req).encode(),
                                                      {'Content-Type': 'application/json'}), timeout=600)
    j = json.load(r)
    return j['message']['content'], {'in_tok': j.get('prompt_eval_count'), 'out_tok': j.get('eval_count')}


def run_openai(base, body, msgs):
    """Forward to another OpenAI-compatible server (llama-server on the ThinkPad): same messages, same JSON schema
    (llama-server turns response_format json_schema into a grammar), thinking off."""
    req = {k: v for k, v in body.items() if k in ('temperature', 'max_tokens', 'response_format', 'repeat_penalty')}
    req.update(model='local', messages=msgs, stream=False, chat_template_kwargs={'enable_thinking': False})
    for attempt in range(3):
        try:
            r = urllib.request.urlopen(urllib.request.Request(base.rstrip('/') + '/v1/chat/completions', json.dumps(req).encode(),
                                                              {'Content-Type': 'application/json'}), timeout=900)
            j = json.load(r)
            u = j.get('usage') or {}
            return j['choices'][0]['message']['content'] or '', {'in_tok': u.get('prompt_tokens'), 'out_tok': u.get('completion_tokens')}
        except urllib.error.URLError:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def _anthropic_key():
    for l in open(os.path.expanduser('~/.hermes/.env')):
        if l.startswith('ANTHROPIC_API_KEY='):
            return l.split('=', 1)[1].strip().strip('\'"')


def run_anthropic(model, body, msgs):
    system = '\n\n'.join(m['content'] for m in msgs if m['role'] == 'system')
    conv = [m for m in msgs if m['role'] != 'system']
    req = {'model': model, 'max_tokens': int(body.get('max_tokens') or 512), 'messages': conv}
    if system:
        req['system'] = system
    for attempt in range(6):
        try:
            r = urllib.request.urlopen(urllib.request.Request(
                'https://api.anthropic.com/v1/messages', json.dumps(req).encode(),
                {'Content-Type': 'application/json', 'x-api-key': _anthropic_key(), 'anthropic-version': '2023-06-01'}),
                timeout=300)
            j = json.load(r)
            txt = ''.join(b.get('text', '') for b in j['content'] if b['type'] == 'text')
            u = j.get('usage', {})
            return txt, {'in_tok': u.get('input_tokens'), 'out_tok': u.get('output_tokens')}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529):
                time.sleep(4 * (attempt + 1))
                continue
            raise
    raise RuntimeError('anthropic: retries exhausted')


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.endswith('/props'):
            return self._send(200, {'modalities': {'vision': False}})
        if self.path.endswith('/v1/models') or self.path.endswith('/health'):
            return self._send(200, {'data': [{'id': ARGS.backend}]})
        self._send(404, {'error': 'not found'})

    def do_POST(self):
        if not self.path.endswith('/chat/completions'):
            return self._send(404, {'error': 'only /v1/chat/completions'})
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        schema, hint = schema_hint(body)
        msgs = with_hint(body.get('messages') or [], hint)
        kind, _, name = ARGS.backend.partition(':')
        t0 = time.time()
        try:
            if kind == 'mlx':
                txt, st = run_mlx(name, body, msgs, schema)
            elif kind == 'ollama':
                txt, st = run_ollama(name, body, msgs, schema)
            elif kind == 'anthropic':
                txt, st = run_anthropic(name, body, msgs)
            elif kind == 'openai':
                txt, st = run_openai(name, body, msgs)
            else:
                raise ValueError(f'unknown backend {ARGS.backend}')
            err = None
        except Exception as e:
            txt, st, err = '', {}, f'{type(e).__name__}: {e}'
        rec = {'t': round(time.time(), 2), 'backend': ARGS.backend, 'seconds': round(time.time() - t0, 2),
               'max_tokens': body.get('max_tokens'), 'schema': bool(schema), 'error': err, **st,
               'system_head': (msgs[0]['content'][:80] if msgs else ''), 'reply_head': txt[:120]}
        if ARGS.log:
            with LOG_LOCK:
                open(ARGS.log, 'a').write(json.dumps(rec) + '\n')
        if err:
            return self._send(502, {'error': err})
        self._send(200, {'id': 'proxy', 'object': 'chat.completion', 'model': ARGS.backend,
                         'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': txt}}],
                         'usage': {'prompt_tokens': st.get('in_tok'), 'completion_tokens': st.get('out_tok')}})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--backend', required=True)
    ap.add_argument('--log')
    ap.add_argument('--grammar', action='store_true', help='mlx: constrain output to the JSON schema (llguidance)')
    ap.add_argument('--strict-plan', action='store_true', help='with --grammar: also constrain idli commands (verbs, quotes)')
    ap.add_argument('--lark', action='store_true', help='with --grammar: plan as a Lark grammar over raw JSON (escape-safe)')
    ap.add_argument('--route-rules', action='store_true', help='mlx plan calls: deterministic route from the store vocabulary')
    ap.add_argument('--route', action='store_true', help='mlx plan calls: first pick a route (one constrained word), then a per-route grammar')
    ap.add_argument('--views-first', action='store_true', help='move the menu\'s views line to the top, with a note')
    ap.add_argument('--adapter', help='mlx: LoRA adapter directory')
    ARGS = ap.parse_args()
    STRICT_PLAN = ARGS.strict_plan
    if ARGS.backend.startswith('mlx:'):  # load before serving, so the first timed call isn't the load
        from mlx_lm import load
        repo = ARGS.backend[4:]
        STATE[repo] = load(repo, adapter_path=ARGS.adapter) if ARGS.adapter else load(repo)
    print(f'ready {ARGS.backend} on {ARGS.port}', flush=True)
    # mlx arrays and streams belong to the thread that made them: serve mlx in the main thread, one call at a time
    server = HTTPServer if ARGS.backend.startswith('mlx:') else ThreadingHTTPServer
    server(('127.0.0.1', ARGS.port), H).serve_forever()
