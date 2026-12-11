"""A local GLiNER scanner: names, places, IDs and health details, found on this machine (CPU is enough).

    POST /scan  {"text": "..."}  ->  {"spans": [[start, end, label, score], ...]}
    GET  /health                 ->  {"ok": true, "model": "..."}

Clients: localsilo.pii.Scanner (LOCALSILO_SCANNER=http://HOST:8300/scan). On the ThinkPad's Ryzen 7 6800U CPU
(12 threads) knowledgator/gliner-pii-base-v1.0 read about 1,400 characters a second and found all 37 planted values
in the 2026-12-11 test, over-masking 8.4% of other words.

Needs: pip install gliner torch (CPU wheels). Only the machine that serves the scanner needs them.

    python -m localsilo.scanner_server --host 0.0.0.0 --port 8300 --threads 12
"""
import argparse
import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_MODEL = 'knowledgator/gliner-pii-base-v1.0'

# What GLiNER is asked to find, and the code prefix it gets (localsilo.pii.PREFIX).
LABELS = {
    'person': 'person_name',
    'village': 'village',
    'location': 'village',
    'address': 'address',
    'phone number': 'phone',
    'email': 'email',
    'aadhaar number': 'aadhaar',
    'pan number': 'pan',
    'bank account number': 'bank_account',
    'ifsc code': 'ifsc',
    'medical condition': 'health',
}
CHUNK = 1200        # characters per model call; GLiNER's window is about 384 words, and long pieces lose recall
MAX_TEXT = 200_000  # refuse larger bodies rather than block the server


def chunks(text, n=CHUNK):
    """(offset, piece) pieces of at most n characters, cut at a space when there is one."""
    out, i = [], 0
    while i < len(text):
        j = min(len(text), i + n)
        if j < len(text):
            k = text.rfind(' ', i, j)
            j = k if k > i else j
        out.append((i, text[i:j]))
        i = j
    return out


def scan(predict, text, threshold):
    """Spans over the whole text from `predict(piece, labels, threshold) -> [{start, end, label, score}]`.
    Overlaps resolve longest first, as the vault does."""
    found = []
    for off, piece in chunks(text):
        for e in predict(piece, list(LABELS), threshold):
            cls = LABELS.get(str(e['label']).lower())
            if cls and 0 <= e['start'] < e['end'] <= len(piece):
                found.append((off + e['start'], off + e['end'], cls, round(float(e['score']), 4)))
    found.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    taken = []
    for s in found:
        if all(s[1] <= t[0] or s[0] >= t[1] for t in taken):
            taken.append(s)
    return sorted(taken)


def handler(predict, model_name, threshold, token=None):
    lock = threading.Lock()  # one model call at a time: torch already uses every thread it was given

    class Scan(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self):
            if not token:
                return True
            got = self.headers.get('Authorization', '')
            return hmac.compare_digest(got.encode(), ('Bearer ' + token).encode())

        def do_GET(self):
            if self.path == '/health':
                return self._send(200, {'ok': True, 'model': model_name})
            self._send(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/scan':
                return self._send(404, {'error': 'not found'})
            if not self._authorised():
                return self._send(401, {'error': 'unauthorised'})
            try:
                n = int(self.headers.get('Content-Length') or 0)
                if n > MAX_TEXT * 4:
                    return self._send(413, {'error': 'too large'})
                text = json.loads(self.rfile.read(n))['text']
                if not isinstance(text, str) or len(text) > MAX_TEXT:
                    return self._send(413 if isinstance(text, str) else 400, {'error': 'text must be a string'})
            except (ValueError, KeyError, TypeError):
                return self._send(400, {'error': 'send {"text": "..."}'})
            with lock:
                spans = scan(predict, text, threshold)
            self._send(200, {'spans': [list(s) for s in spans]})

        def log_message(self, *args):  # never log request bodies or paths with text in them
            pass

    return Scan


def main(argv=None):
    ap = argparse.ArgumentParser(description='Local GLiNER scanner for local-silo (LOCALSILO_SCANNER).')
    ap.add_argument('--host', default='127.0.0.1', help='0.0.0.0 to serve the LAN or tailnet')
    ap.add_argument('--port', type=int, default=8300)
    ap.add_argument('--model', default=os.environ.get('LOCALSILO_GLINER_MODEL', DEFAULT_MODEL))
    ap.add_argument('--threshold', type=float, default=0.4,
                    help='GLiNER confidence floor; the client drops spans under LOCALSILO_SCANNER_MIN')
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 4)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    from gliner import GLiNER
    model = GLiNER.from_pretrained(a.model)
    model.eval()

    def predict(piece, labels, threshold):
        with torch.inference_mode():
            return model.predict_entities(piece, labels, threshold=threshold)

    token = os.environ.get('LOCALSILO_SCANNER_TOKEN')
    srv = ThreadingHTTPServer((a.host, a.port), handler(predict, a.model, a.threshold, token))
    print(f'scanner {a.model} on http://{a.host}:{a.port}/scan (threshold {a.threshold}, {a.threads} threads'
          + (', token required' if token else '') + ')', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
