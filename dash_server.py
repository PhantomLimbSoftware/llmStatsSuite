#!/usr/bin/env python3
"""LLM Dash server — launcher + llama.cpp & Ollama telemetry dashboards.

BasaltGraph (~/basalt-eq, :8452) is intentionally NOT touched by this suite.
This stdlib server binds 127.0.0.1:8455 and provides:
  /                     launcher page (links all three dashboards)
  /llamacpp             llama.cpp dashboard page
  /ollama               Ollama dashboard page
  /gpu                  nvidia-smi snapshot (JSON, 2s cache)
  /status?base=...      live probes of all three backends
  /ollama-proxy/ps|tags|version|show   passthrough to Ollama
  /ollama-proxy/chat|generate          streaming passthrough that harvests
                                       per-request telemetry (eval/prompt
                                       counts + durations) into a ring buffer
  /ollama-proxy/stats   harvested ring buffer + totals
  /llamacpp-proxy/props|slots|metrics  passthrough to llama-server
                        (loopback-only ?base= URL; /metrics parsed to JSON)
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8455
HERE = os.path.dirname(os.path.abspath(__file__))
OLLAMA = 'http://127.0.0.1:11434'
BASALT = 'http://127.0.0.1:11436'
LLAMA_DEFAULT = 'http://127.0.0.1:8080'
LOOPBACK = {'127.0.0.1', 'localhost', '::1'}

PAGES = {'/': 'launcher.html', '/llamacpp': 'llamacpp.html', '/ollama': 'ollama.html'}

# ---------- nvidia-smi ----------
_gpu_lock = threading.Lock()
_gpu_cache = (0.0, None)


def gpu_snapshot():
    global _gpu_cache
    with _gpu_lock:
        ts, data = _gpu_cache
        if data is not None and time.time() - ts < 2.0:
            return data
        q = ('--query-gpu=index,name,temperature.gpu,power.draw,'
             'utilization.gpu,memory.used,memory.total,clocks.sm')
        try:
            out = subprocess.run(['nvidia-smi', q, '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=6)
            gpus = []
            for line in out.stdout.strip().splitlines():
                p = [x.strip() for x in line.split(',')]
                if len(p) >= 8:
                    gpus.append({'index': int(p[0]), 'name': p[1],
                                 'temp_c': float(p[2]), 'power_w': float(p[3]),
                                 'util_pct': float(p[4]), 'mem_used_mib': float(p[5]),
                                 'mem_total_mib': float(p[6]), 'clock_mhz': float(p[7])})
            data = {'gpus': gpus, 'error': None if gpus else (out.stderr.strip() or 'no gpus')}
        except Exception as e:
            data = {'gpus': [], 'error': str(e)}
        _gpu_cache = (time.time(), data)
        return data


# ---------- ollama telemetry harvesting ----------
_stats_lock = threading.Lock()
_recent = deque(maxlen=60)
_totals = {'requests': 0, 'eval_tokens': 0, 'eval_ns': 0,
           'prompt_tokens': 0, 'prompt_ns': 0}


def harvest(req_body, resp_tail):
    """Parse the final JSON line of an Ollama response for timing telemetry."""
    model = ''
    try:
        model = json.loads(req_body or b'{}').get('model', '') or ''
    except Exception:
        pass
    entry = None
    try:
        text = resp_tail.decode('utf-8', 'replace')
        for line in reversed(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except Exception:
                continue
            if isinstance(j, dict) and 'eval_count' in j:
                entry = j
                break
    except Exception:
        pass
    if entry is None:
        return
    ev_n = entry.get('eval_count') or 0
    ev_d = entry.get('eval_duration') or 0
    pr_n = entry.get('prompt_eval_count') or 0
    pr_d = entry.get('prompt_eval_duration') or 0
    rec = {'ts': time.time(),
           'model': model or entry.get('model', '') or '?',
           'gen_tok_s': round(ev_n / (ev_d / 1e9), 2) if ev_d else None,
           'prompt_tok_s': round(pr_n / (pr_d / 1e9), 2) if pr_d else None,
           'eval_count': ev_n, 'prompt_eval_count': pr_n,
           'total_ms': round((entry.get('total_duration') or 0) / 1e6, 1),
           'load_ms': round((entry.get('load_duration') or 0) / 1e6, 1),
           'done_reason': entry.get('done_reason', '') or ''}
    with _stats_lock:
        _recent.append(rec)
        _totals['requests'] += 1
        _totals['eval_tokens'] += ev_n
        _totals['eval_ns'] += ev_d
        _totals['prompt_tokens'] += pr_n
        _totals['prompt_ns'] += pr_d


# ---------- status probes ----------
def _probe(url, timeout=2.0, want_body=False):
    t0 = time.time()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read(400) if want_body else None
            return {'up': r.status == 200,
                    'latency_ms': round((time.time() - t0) * 1000),
                    'body': body}
    except Exception:
        return {'up': False, 'latency_ms': None, 'body': None}


def loopback_base(raw):
    """Validate a user-supplied llama-server URL: loopback hosts only."""
    if not raw:
        return LLAMA_DEFAULT, None
    try:
        u = urllib.parse.urlsplit(raw if '://' in raw else 'http://' + raw)
        if u.scheme not in ('http', 'https'):
            raise ValueError('scheme must be http(s)')
        host = u.hostname or ''
        if host not in LOOPBACK:
            raise ValueError('loopback addresses only (got %r)' % host)
        return u.scheme + '://' + u.netloc, None
    except Exception as e:
        return None, str(e)


def backend_status(base):
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        fb = ex.submit(_probe, BASALT + '/metrics')
        fo = ex.submit(_probe, OLLAMA + '/api/version', 2.0, True)
        fl = ex.submit(_probe, base + '/health')
        b, o, l = fb.result(), fo.result(), fl.result()
    version = None
    if o.get('body'):
        try:
            version = json.loads(o['body']).get('version')
        except Exception:
            pass
    b.pop('body', None)
    o.pop('body', None)
    l.pop('body', None)
    ollama_out = dict(o)
    ollama_out['version'] = version
    return {'basalt': b, 'ollama': ollama_out, 'llamacpp': dict(l, url=base)}


# ---------- prometheus text -> json ----------
_PROM_RE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEnaifNI]+)\s*$')


def parse_prom(text):
    series = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        m = _PROM_RE.match(line)
        if not m:
            continue
        name, val = m.group(1), m.group(3)
        try:
            series[name] = float(val)
        except ValueError:
            series[name] = val  # NaN / +Inf kept as strings
    return series


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def _send(self, code, ctype, body, extra=None):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        if extra is None:
            self.send_header('Content-Length', str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, 'application/json', json.dumps(obj).encode())

    # ---------- GET ----------
    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        path = u.path
        qs = urllib.parse.parse_qs(u.query)
        if path == '/favicon.ico':
            self._send(204, 'text/plain', b'')
            return
        if path in PAGES:
            try:
                with open(os.path.join(HERE, PAGES[path]), 'rb') as f:
                    self._send(200, 'text/html; charset=utf-8', f.read())
            except FileNotFoundError:
                self.send_error(404)
            return
        if path == '/gpu':
            self._json(200, gpu_snapshot())
            return
        if path == '/status':
            base, err = loopback_base((qs.get('base') or [''])[0])
            if err:
                self._json(400, {'error': err})
                return
            self._json(200, backend_status(base))
            return
        if path == '/ollama-proxy/stats':
            with _stats_lock:
                recent = list(_recent)
                tot = dict(_totals)
            tot['avg_gen_tok_s'] = (round(tot['eval_tokens'] / (tot['eval_ns'] / 1e9), 2)
                                    if tot['eval_ns'] else None)
            tot['avg_prompt_tok_s'] = (round(tot['prompt_tokens'] / (tot['prompt_ns'] / 1e9), 2)
                                       if tot['prompt_ns'] else None)
            self._json(200, {'recent': recent, 'totals': tot})
            return
        if path in ('/ollama-proxy/ps', '/ollama-proxy/tags', '/ollama-proxy/version'):
            self._passthrough('GET', OLLAMA + '/api' + path[len('/ollama-proxy'):])
            return
        if path.startswith('/llamacpp-proxy/'):
            self._llamacpp_get(path, qs)
            return
        self.send_error(404)

    # ---------- POST ----------
    def do_POST(self):
        u = urllib.parse.urlsplit(self.path)
        path = u.path
        length = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(length) if length else b''
        if path == '/ollama-proxy/show':
            self._passthrough('POST', OLLAMA + '/api' + path[len('/ollama-proxy'):], body)
            return
        if path in ('/ollama-proxy/chat', '/ollama-proxy/generate'):
            self._stream_proxy(path, body)
            return
        self.send_error(404)

    # ---------- helpers ----------
    def _passthrough(self, method, url, body=None):
        try:
            req = urllib.request.Request(url, data=body, method=method,
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as r:
                self._send(r.status, r.headers.get('Content-Type', 'application/json'), r.read())
        except urllib.error.HTTPError as e:
            detail = b''
            try:
                detail = e.read()
            except Exception:
                pass
            self._json(e.code, {'error': 'upstream %d' % e.code,
                                'detail': detail.decode('utf-8', 'replace')[:400]})
        except Exception as e:
            self._json(502, {'error': str(e)})

    def _stream_proxy(self, path, body):
        """Forward /api/chat|/api/generate to Ollama, stream the response
        through chunked encoding, and harvest the final telemetry line."""
        url = OLLAMA + '/api' + path[len('/ollama-proxy'):]
        req = urllib.request.Request(url, data=body, method='POST',
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                self.send_response(r.status)
                self.send_header('Content-Type',
                                 r.headers.get('Content-Type', 'application/x-ndjson'))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                tail = b''
                while True:
                    chunk = r.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(b'%x\r\n' % len(chunk) + chunk + b'\r\n')
                    self.wfile.flush()
                    tail += chunk
                    if len(tail) > 600000:
                        tail = tail[-300000:]
                self.wfile.write(b'0\r\n\r\n')
                self.wfile.flush()
                harvest(body, tail)
        except urllib.error.HTTPError as e:
            detail = b''
            try:
                detail = e.read()
            except Exception:
                pass
            self._json(e.code, {'error': 'ollama %d' % e.code,
                                'detail': detail.decode('utf-8', 'replace')[:400]})
        except Exception as e:
            try:
                self._json(502, {'error': str(e)})
            except Exception:
                pass

    def _llamacpp_get(self, path, qs):
        name = path.rsplit('/', 1)[-1]
        base, err = loopback_base((qs.get('base') or [''])[0])
        if err:
            self._json(400, {'error': err})
            return
        if name not in ('props', 'slots', 'metrics'):
            self._json(404, {'error': 'unknown endpoint'})
            return
        try:
            with urllib.request.urlopen(base + '/' + name, timeout=5) as r:
                body = r.read()
            if name == 'metrics':
                self._json(200, {'series': parse_prom(body.decode('utf-8', 'replace'))})
            else:
                self._send(200, 'application/json', body)
        except urllib.error.HTTPError as e:
            self._json(e.code, {'error': 'llama-server %d' % e.code, 'url': base})
        except Exception as e:
            self._json(502, {'error': str(e), 'url': base})


if __name__ == '__main__':
    ThreadingHTTPServer.daemon_threads = True
    srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    print('LLM Dash on http://127.0.0.1:%d/' % PORT)
    srv.serve_forever()