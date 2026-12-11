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
import time
import urllib.parse
import urllib.request

from . import egress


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
        _local_only(self.url)

    def json(self, messages, schema, max_tokens=700, temperature=0.0):
        body = {'model': self.name, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens,
                'stream': False, 'chat_template_kwargs': {'enable_thinking': False},
                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'reply', 'strict': True,
                                                                           'schema': schema}}}
        req = urllib.request.Request(self.url + '/v1/chat/completions', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
        t0 = time.time()
        last = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.load(r)
                break
            except (OSError, ValueError) as e:
                if isinstance(e, egress.EgressBlocked):
                    raise
                last = e
                time.sleep(3 * (attempt + 1))
        else:
            raise ModelError(f'model at {self.url} did not answer: {last}')
        txt = out['choices'][0]['message'].get('content') or ''
        usage = out.get('usage') or {}
        self.calls.append({'seconds': round(time.time() - t0, 2), 'in_tok': usage.get('prompt_tokens'),
                           'out_tok': usage.get('completion_tokens')})
        return parse(txt)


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
