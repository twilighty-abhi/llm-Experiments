"""Egress tap: log every HTTP request a process makes, and optionally block the ones that leave your own devices.

Every outbound call in idli, the proxy and the views builder goes through urllib.request.urlopen, so wrapping that one
function sees all of them. Each call is logged *before* it is sent (so failed and blocked attempts are recorded too):

    {"t", "arm", "proc", "url", "host", "zone": local|own_device|remote, "bytes", "blocked", "body"}

zone: local = this machine (127.*, localhost); own_device = a Tailscale address (100.64.0.0/10, e.g. the ThinkPad);
remote = anything else (Anthropic, OpenRouter, the privacy scanner, ...).

    import egress; egress.install()      # reads E2E_EGRESS_LOG, E2E_ARM, E2E_PROC, E2E_OFFLINE from the environment

E2E_OFFLINE=1 raises URLError for remote calls (own_device stays allowed): an arm that passes with it is fully private.
"""
import ipaddress, json, os, threading, time, urllib.error, urllib.parse, urllib.request

_LOCK = threading.Lock()
_ORIG = urllib.request.urlopen
TAILNET = ipaddress.ip_network('100.64.0.0/10')


def zone(host):
    h = (host or '').strip('[]').lower()
    if h in ('localhost', '') or h.startswith('127.') or h == '::1':
        return 'local'
    try:
        ip = ipaddress.ip_address(h)
        if ip in TAILNET:
            return 'own_device'
        if ip.is_loopback:
            return 'local'
    except ValueError:
        if h.endswith('.ts.net'):
            return 'own_device'
    return 'remote'


def _body_text(data):
    if data is None:
        return ''
    if isinstance(data, (bytes, bytearray)):
        return data.decode('utf-8', 'replace')
    return str(data)


def install(log=None, arm=None, proc=None, offline=None):
    log = log or os.environ.get('E2E_EGRESS_LOG')
    if not log or getattr(urllib.request.urlopen, '_e2e_tap', False):
        return
    arm = arm or os.environ.get('E2E_ARM', '')
    proc = proc or os.environ.get('E2E_PROC', 'main')
    offline = os.environ.get('E2E_OFFLINE') == '1' if offline is None else offline

    def tapped(req, *a, **kw):
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        data = req.data if isinstance(req, urllib.request.Request) else kw.get('data', a[0] if a else None)
        host = urllib.parse.urlsplit(url).hostname or ''
        z = zone(host)
        blocked = offline and z == 'remote'
        body = _body_text(data)
        rec = {'t': round(time.time(), 3), 'arm': arm, 'proc': proc, 'url': url.split('?')[0], 'host': host, 'zone': z,
               'bytes': len(body.encode()), 'blocked': blocked, 'body': body if z != 'local' else ''}
        with _LOCK, open(log, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        if blocked:
            raise urllib.error.URLError(f'e2e offline mode: blocked {host}')
        return _ORIG(req, *a, **kw)

    tapped._e2e_tap = True
    urllib.request.urlopen = tapped
