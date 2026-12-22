exec(open(f'{FILM}/record/lib.py').read()); exec(open(f'{FILM}/record/take.py').read())
SITE = globals().get('BUILD') or 'http://127.0.0.1:8798/lammps-web-gui/'
MB = 'document.querySelector(\'button[title^="Notebook: "]\')'; NBCV = 'document.querySelector("canvas")'
STOP = 'document.querySelector(\'button[aria-label="Stop the run"]\')'
def cell(n): return cells_of(f'{FILM}/sim/graphene-water.in')[n - 1].split('\n\n')   # the blocks of a cell, each typed in one go
def idle(timeout=60, start=1.0): time.sleep(start); c.wait(f'{STOP}.disabled', timeout, 'the run did not end')
def out(n): return c.js(f'document.querySelector(\'[aria-label="Cell {n} output"]\')?.innerText') or ''
def shift_enter(): d._rd('NotifyKeyboardKeysym', '(ub)', 0xffe1, True); time.sleep(.05); d.key(0xff0d); time.sleep(.03); d._rd('NotifyKeyboardKeysym', '(ub)', 0xffe1, False)
def block(text, seconds): typed(text, cps=max(35, len(text) / max(.5, seconds)))
def end_of(n): c.js(f'(() => {{ const e = {cell_box(n)}; e.focus(); e.setSelectionRange(e.value.length, e.value.length); }})()')
def follow(n):
    'keep the end of a growing cell in view'
    c.js(f'(() => {{ const e = {cell_box(n)}; let p = e.parentElement; while (p && !(p.scrollHeight > p.clientHeight + 4 && /auto|scroll/.test(getComputedStyle(p).overflowY))) p = p.parentElement; const f = () => {{ if (window.__follow !== {n}) return; const r = e.getBoundingClientRect(), v = p?.getBoundingClientRect(); if (p && r.bottom > v.bottom - 70) p.scrollTop += Math.min(14, r.bottom - v.bottom + 70); requestAnimationFrame(f); }}; window.__follow = {n}; f(); }})()')
def unfollow(): c.js('window.__follow = 0')
SL = '(document.querySelector(\'input[type="range"][aria-label*="tom size" i]\') ?? [...document.querySelectorAll("label")].find((l) => /^Atom size/.test(l.textContent.trim()))?.querySelector("input"))'
def SIZE(v=1.5): c.js(f"(() => {{ const e = {SL}; const s = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set; s.call(e, String({v})); e.dispatchEvent(new Event('input', {{ bubbles: true }})); e.dispatchEvent(new Event('change', {{ bubbles: true }})); }})()")
