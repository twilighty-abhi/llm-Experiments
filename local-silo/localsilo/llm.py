"""The local model: any OpenAI-compatible server on this machine or the tailnet (llama-server, mlx_lm.server).

LOCALSILO_MODEL_URL  base URL, default http://127.0.0.1:8080 (llama-server's default port)
LOCALSILO_MODEL      model name to send (llama-server ignores it; mlx_lm.server needs the repo id)
LOCALSILO_JUDGE_URL  a second server for yes/no judging and summaries (default: the same one)

Every call is held to a JSON schema (response_format json_schema): llama-server turns it into a grammar, so the
reply always parses. A model URL outside this machine, the LAN or the tailnet is refused even when the egress guard
is off: the store's content goes into every prompt.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import egress


_TRACE_LOCK = threading.Lock()


def _trace(messages, schema, txt):
    """LOCALSILO_TRACE=<file>: append every call (messages, schema, raw reply) as one JSON line. Used to turn a
    model's own graded-correct runs on synthetic training worlds into fine-tuning samples. Never set it on real data."""
    path = os.environ.get('LOCALSILO_TRACE')
    if not path:
        return
    line = json.dumps({'messages': messages, 'schema': schema, 'reply': txt}, ensure_ascii=False)
    with _TRACE_LOCK, open(path, 'a') as f:
        f.write(line + '\n')


class ModelError(RuntimeError):
    pass


def _local_only(url):
    host = urllib.parse.urlsplit(url).hostname or ''
    if host.lower() in egress._allowed_names():
        return
    if egress.zone(host) == 'remote':
        raise ModelError(f'{url} is not on this machine, the LAN or the tailnet; local-silo only uses local models')


class Model:
    def __init__(self, url=None, name=None, timeout=600):
        self.url = (url or os.environ.get('LOCALSILO_MODEL_URL') or 'http://127.0.0.1:8080').rstrip('/')
        self.name = name or os.environ.get('LOCALSILO_MODEL') or 'local'
        self.timeout = timeout
        self.calls = []
        self.grammar, self.grammar_error = 'schema', None
        _local_only(self.url)

    def json(self, messages, schema, max_tokens=700, temperature=0.0):
        body = {'model': self.name, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens,
                'stream': False, 'chat_template_kwargs': {'enable_thinking': False},
                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'reply', 'strict': True,
                                                                           'schema': schema}}}
        if self.grammar == 'off':  # the server refused the schema once: JSON mode, schema as text
            body['response_format'] = {'type': 'json_object'}
            body['messages'] = _with_schema_text(messages, schema)
        t0 = time.time()
        last = None
        for attempt in range(3):
            req = urllib.request.Request(self.url + '/v1/chat/completions', json.dumps(body).encode(),
                                         {'Content-Type': 'application/json'})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.load(r)
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors='replace')[:300]
                if e.code == 400 and self.grammar != 'off' and re.search(r'schema|grammar', detail, re.I):
                    # e.g. an older llama-server that can't turn this schema into a grammar
                    self.grammar = 'off'
                    self.grammar_error = detail
                    body['response_format'] = {'type': 'json_object'}
                    body['messages'] = _with_schema_text(messages, schema)
                    continue
                last = f'HTTP {e.code}: {detail}'
                time.sleep(3 * (attempt + 1))
            except (OSError, ValueError) as e:
                if isinstance(e, egress.EgressBlocked):
                    raise
                last = e
                time.sleep(3 * (attempt + 1))
        else:
            raise ModelError(f'model at {self.url} did not answer: {last}')
        txt = out['choices'][0]['message'].get('content') or ''
        usage = out.get('usage') or {}
        tm = out.get('timings') or {}  # llama-server: prompt_ms (reading), predicted_ms (generating), cache_n
        self.calls.append({'seconds': round(time.time() - t0, 2), 'in_tok': usage.get('prompt_tokens'),
                           'out_tok': usage.get('completion_tokens'), 'prompt_ms': tm.get('prompt_ms'),
                           'gen_ms': tm.get('predicted_ms'), 'cached_tok': tm.get('cache_n')})
        _trace(messages, schema, txt)
        return parse(txt)


def _with_schema_text(messages, schema):
    note = '\n\nReply with one JSON object matching this JSON schema, nothing else:\n' + json.dumps(schema)
    msgs = [dict(m) for m in messages]
    msgs[0] = {**msgs[0], 'content': msgs[0]['content'] + note}
    return msgs


def parse(txt):
    txt = re.sub(r'^\s*<think>.*?</think>', '', txt, flags=re.S).strip()
    try:
        return json.loads(txt)
    except ValueError:
        m = re.search(r'\{.*\}', txt, re.S)
        if m:
            return json.loads(m.group(0))
        raise ModelError(f'not JSON: {txt[:200]}')


class Scripted:
    """A fake model for tests: returns the given replies in order (callables get (messages, schema))."""

    def __init__(self, replies):
        self.replies, self.seen, self.calls = list(replies), [], []
        self.url, self.name = 'scripted://', 'scripted'

    def json(self, messages, schema, max_tokens=700, temperature=0.0):
        self.seen.append((messages, schema))
        self.calls.append({'seconds': 0.0})
        r = self.replies.pop(0)
        return r(messages, schema) if callable(r) else r
