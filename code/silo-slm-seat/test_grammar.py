"""Smoke test: the mlx proxy with --grammar --strict-plan returns schema-valid plans with closed quotes."""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(Path('~/dev/privacy-harness-spike/.venv/bin/python').expanduser())
SCHEMA = {'type': 'object', 'properties': {'commands': {'type': 'array', 'items': {'type': 'string'}}, 'continue': {'type': 'boolean'},
                                           'cannot': {'type': 'string'}, 'needs': {'type': 'string'}}}
p = subprocess.Popen([PY, str(HERE / 'model_proxy.py'), '--port', '8591', '--backend', 'mlx:mlx-community/Qwen3.5-9B-4bit',
                      '--grammar', '--strict-plan', '--log', '/tmp/gtest.jsonl'])
try:
    for _ in range(300):
        try:
            urllib.request.urlopen('http://127.0.0.1:8591/v1/models', timeout=2); break
        except Exception:
            time.sleep(1)
    for q in ["emails I got last week that are not newsletters", "send Fatima a thank you mail", "meetings next monday"]:
        body = {'model': 'x', 'temperature': 0, 'max_tokens': 300, 'response_format': {'type': 'json_schema', 'json_schema': {'name': 'a', 'schema': SCHEMA}},
                'messages': [{'role': 'system', 'content': 'You turn requests into idli commands. Answer JSON {"commands": ["idli ..."]} or {"cannot": "...", "needs": "..."}. Example: idli list mail --on "last week" --where "direction = \'in\' and not is_bulk"'},
                             {'role': 'user', 'content': q}]}
        t0 = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8591/v1/chat/completions', json.dumps(body).encode(),
                                                                   {'Content-Type': 'application/json'}), timeout=300))
        print(round(time.time() - t0, 1), r['choices'][0]['message']['content'])
    print(open('/tmp/gtest.jsonl').read()[-600:])
finally:
    p.terminate()
