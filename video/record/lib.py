# helpers for takes (exec'd in the live session)
import re, json, base64
J = json.dumps
def nav(q, t=2.0): c.cmd('Page.navigate', url=SITE + q); time.sleep(t)
def insert(text): c.cmd('Input.insertText', text=text)
def cell_box(n): return f'document.querySelector(\'textarea[aria-label="Cell {n} input"], textarea[aria-label="Cell {n} text"]\')'
def by_label(l): return f'document.querySelector(\'[aria-label={J(l)}]\')'
def cells_of(path):
    s = open(path).read(); parts = re.split(r'(?m)^# ---- cell \d+: .*\n', s); return [p.strip('\n') for p in parts if p.strip()]
def see(find, margin=90, tries=14):
    'scroll with the wheel, the pointer over the scrolling column, until the element is comfortably on screen'
    q = f'''(() => {{ const e = ({find}); if (!e) return null; let p = e.parentElement; while (p && !(p.scrollHeight > p.clientHeight + 4 && /auto|scroll/.test(getComputedStyle(p).overflowY))) p = p.parentElement;
      const v = p ? p.getBoundingClientRect() : {{ top: 0, bottom: innerHeight, left: 0, right: innerWidth }}; const r = e.getBoundingClientRect(); const top = Math.max(0, v.top), bottom = Math.min(innerHeight, v.bottom);
      const m = Math.min({margin}, Math.max(4, (bottom - top - r.height) / 2)); let by = 0; if (r.bottom > bottom - m) by = r.bottom - bottom + m; if (r.top - by < top + m) by = r.top - top - m;
      return [by, (Math.max(0, v.left) + Math.min(innerWidth, v.right)) / 2, (top + bottom) / 2, v.left, v.right, top, bottom]; }})()'''
    last, stuck = None, 0
    for _ in range(tries):
        r = c.js(q)
        if r is None: raise RuntimeError('not on the page: ' + find[:120])
        stuck = stuck + 1 if last is not None and abs(r[0] - last) < 1 else 0
        if abs(r[0]) < 6 or stuck > 2: return
        last = r[0]; off = c.js('window.outerHeight - window.innerHeight')
        x, y = d.x / c.scale, d.y / c.scale - off
        if not (r[3] < x < r[4] and r[5] < y < r[6]): d.move(r[1] * c.scale, (r[2] + off) * c.scale)
        d.scroll(max(-900, min(900, r[0])) * WHEEL); time.sleep(.25)
WHEEL = 0.1424   # wheel units per CSS pixel (measured)
def tap(find, **k): see(find); d.click(*c.at(find), **k)
def still(name, w=1000):
    b = c.cmd('Page.captureScreenshot', format='png')['data']; p = f'{FILM}/footage/still_{name}.png'
    open(p, 'wb').write(base64.b64decode(b)); subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', p, '-vf', f'scale={w}:-1', p + '.s.png'], check=True); os.replace(p + '.s.png', p)
