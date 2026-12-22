"""Chrome inside the recorded desktop, driven over DevTools for what a camera cannot see (where a button is)."""
import json, os, subprocess, time, urllib.request, base64, socket, struct, itertools

FLAGS = ['--ozone-platform=x11', '--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface', '--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check',
         '--test-type', '--simulate-outdated-no-au=Tue, 31 Dec 2099 23:59:59 GMT', '--disable-component-update', '--password-store=basic', '--disable-features=Translate,MediaRouter', '--hide-crash-restore-bubble', '--disable-session-crashed-bubble', '--remote-allow-origins=*']


class WS:
    """A small WebSocket client (text frames), enough for DevTools."""
    def __init__(self, url):
        host, path = url[5:].split('/', 1); h, p = host.split(':')
        self.s = socket.create_connection((h, int(p)), 30)
        self.s.sendall(f'GET /{path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode())
        buf = b''
        while b'\r\n\r\n' not in buf: buf += self.s.recv(1)

    def send(self, t):
        b = t.encode(); m = os.urandom(4); n = len(b)
        head = b'\x81' + (bytes([128 | n]) if n < 126 else bytes([254]) + struct.pack('>H', n) if n < 65536 else bytes([255]) + struct.pack('>Q', n)) + m
        self.s.sendall(head + bytes(c ^ m[i % 4] for i, c in enumerate(b)))

    def _n(self, n):
        out = b''
        while len(out) < n:
            c = self.s.recv(min(65536, n - len(out)))
            if not c: raise ConnectionError('closed')
            out += c
        return out

    def recv(self):
        out = b''
        while True:
            a, b = self._n(2); n = b & 127
            if n == 126: n = struct.unpack('>H', self._n(2))[0]
            elif n == 127: n = struct.unpack('>Q', self._n(8))[0]
            d = self._n(n); op = a & 15
            if op in (0, 1, 2):
                out += d
                if a & 128: return out.decode('utf8', 'replace')
            elif op == 8: raise ConnectionError('closed')


class Chrome:
    def __init__(self, url, scale=1.5, kiosk=True, extra=(), port=9377, size=None):
        self.scale, self.port = scale, port
        args = ['google-chrome', *FLAGS, f'--force-device-scale-factor={scale}', f'--user-data-dir={os.environ["FILM_TMP"]}/chrome', f'--remote-debugging-port={port}', *(['--kiosk'] if kiosk else ['--start-maximized']), *extra, url]
        self.p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=open('/tmp/film_chrome.log', 'w'))
        self.ids = itertools.count(1)
        self.attach()

    def attach(self):
        for _ in range(80):
            try:
                pages = [t for t in json.load(urllib.request.urlopen(f'http://127.0.0.1:{self.port}/json', timeout=2)) if t['type'] == 'page' and not t['url'].startswith('chrome-extension')]
                if pages: self.ws = WS(pages[0]['webSocketDebuggerUrl']); return
            except Exception: pass
            time.sleep(0.25)
        raise RuntimeError('Chrome did not start')

    def cmd(self, method, **params):
        i = next(self.ids); self.ws.send(json.dumps({'id': i, 'method': method, 'params': params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get('id') == i:
                if 'error' in m: raise RuntimeError(f'{method}: {m["error"]}')
                return m['result']

    def js(self, expr):
        r = self.cmd('Runtime.evaluate', expression=expr, returnByValue=True, awaitPromise=True)
        if 'exceptionDetails' in r: raise RuntimeError(r['exceptionDetails'].get('exception', {}).get('description', 'js error')[:400])
        return r['result'].get('value')

    def wait(self, expr, timeout=30, what=None):
        t = time.monotonic()
        while time.monotonic() - t < timeout:
            try:
                if self.js(expr): return time.monotonic() - t
            except Exception: pass
            time.sleep(0.1)
        raise TimeoutError(what or expr[:120])

    def at(self, find, dx=.5, dy=.5):
        """Screen position of an element; find is a JS expression that gives it. dx, dy: where in it."""
        r = self.js(f'(() => {{ const e = ({find}); if (!e) return null; const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height, window.screenX, window.screenY + (window.outerHeight - window.innerHeight)]; }})()')
        if not r: raise RuntimeError(f'not on the page: {find[:140]}')
        return ((r[4] + r[0] + r[2] * dx) * self.scale, (r[5] + r[1] + r[3] * dy) * self.scale)

    def quit(self):
        self.p.terminate()
        try: self.p.wait(10)
        except subprocess.TimeoutExpired: self.p.kill()


def button(text, exact=False, tag='button'):
    t = json.dumps(text)
    return f'[...document.querySelectorAll("{tag}")].find((b) => b.offsetParent && ' + (f'b.textContent.trim() === {t}' if exact else f'(b.textContent.trim().startsWith({t}) || b.getAttribute("aria-label") === {t} || b.title === {t})') + ')'
