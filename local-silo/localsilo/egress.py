"""Offline by default: nothing this process sends may leave the person's own machines.

Allowed: loopback, private LAN ranges, link-local, the Tailscale range (100.64/10, *.ts.net) and hosts named in
LOCALSILO_ALLOW_HOSTS. Every other urlopen is refused before a byte is sent (EgressBlocked) and logged to
LOCALSILO_EGRESS_LOG. LOCALSILO_OFFLINE=0 turns the guard off (it is on unless set to 0).

Why a guard and not a setting per model: in the 2026-12-11 end-to-end test, runs whose every part was local sent
0 of 32 planted values out; every run with a hosted part leaked some. A guard makes "every part is local" checkable.
"""
import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

TAILNET = ipaddress.ip_network('100.64.0.0/10')


class EgressBlocked(urllib.error.URLError):
    pass


def offline():
    return os.environ.get('LOCALSILO_OFFLINE', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def _allowed_names():
    return {h.strip().lower() for h in os.environ.get('LOCALSILO_ALLOW_HOSTS', '').split(',') if h.strip()}


def zone(host):
    """'local' (this machine or the LAN), 'own_device' (the tailnet) or 'remote'. A name is resolved once: a name
    that resolves to a private address (a LAN printer, a tailnet machine by MagicDNS) is not remote."""
    host = (host or '').strip('[]').lower()
    if not host:
        return 'remote'
    if host == 'localhost' or host.endswith('.localhost'):
        return 'local'
    if host.endswith('.ts.net'):
        return 'own_device'
    try:
        addrs = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            addrs = [ipaddress.ip_address(i[4][0].split('%')[0]) for i in socket.getaddrinfo(host, None)]
        except (OSError, ValueError):
            return 'remote'
    zones = set()
    for ip in addrs:
        if ip.version == 4 and ip in TAILNET:
            zones.add('own_device')
        elif ip.is_loopback or ip.is_private or ip.is_link_local:
            zones.add('local')
        else:
            zones.add('remote')
    # One public address among several (a split-horizon name) makes the whole name remote.
    return 'remote' if 'remote' in zones else ('own_device' if 'own_device' in zones else 'local')


def check(url):
    """Raise EgressBlocked when offline and `url` would leave the person's machines."""
    if not offline():
        return
    host = urllib.parse.urlsplit(url).hostname or ''
    if host.lower() in _allowed_names():
        return
    if zone(host) == 'remote':
        _log(url, host, blocked=True)
        raise EgressBlocked(f'offline: refused to send to {host}')


def _log(url, host, blocked):
    path = os.environ.get('LOCALSILO_EGRESS_LOG')
    if not path:
        return
    try:
        with open(path, 'a') as f:
            f.write(json.dumps({'t': round(time.time(), 3), 'url': url.split('?')[0], 'host': host,
                                'zone': zone(host), 'blocked': blocked}) + '\n')
    except OSError:
        pass


_ORIGINAL = urllib.request.urlopen


def _guarded(url, *args, **kwargs):
    full = url.full_url if isinstance(url, urllib.request.Request) else str(url)
    check(full)
    if os.environ.get('LOCALSILO_EGRESS_LOG'):
        _log(full, urllib.parse.urlsplit(full).hostname or '', blocked=False)
    return _ORIGINAL(url, *args, **kwargs)


_SOCK_CONNECT = socket.socket.connect
_SOCK_CONNECT_EX = socket.socket.connect_ex


def _sock_check(addr):
    if offline() and isinstance(addr, tuple) and addr and isinstance(addr[0], str):
        host = addr[0]
        if host.lower() not in _allowed_names() and zone(host) == 'remote':
            _log(f'socket://{host}:{addr[1] if len(addr) > 1 else ""}', host, blocked=True)
            raise EgressBlocked(f'offline: refused a connection to {host}')


def _connect(self, addr):
    _sock_check(addr)
    return _SOCK_CONNECT(self, addr)


def _connect_ex(self, addr):
    _sock_check(addr)
    return _SOCK_CONNECT_EX(self, addr)


def install():
    """Guard this process: urllib.request.urlopen (checked by URL, logged) and, underneath every library, socket
    connects (checked by address: catches requests, httpx and anything else). Idempotent."""
    if urllib.request.urlopen is not _guarded:
        urllib.request.urlopen = _guarded
    if socket.socket.connect is not _connect:
        socket.socket.connect = _connect
        socket.socket.connect_ex = _connect_ex
