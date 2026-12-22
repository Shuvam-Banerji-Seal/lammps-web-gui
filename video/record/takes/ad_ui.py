# the advert's builder and viewer footage, dark
exec(open(f'{FILM}/record/lib.py').read()); exec(open(f'{FILM}/record/take.py').read()); SITE = 'http://127.0.0.1:8798/lammps-web-gui/'
THEME = by_label('Color theme')
def theme(v): c.js(f"(() => {{ const e = {THEME}; const s = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set; s.call(e, '{v}'); e.dispatchEvent(new Event('change', {{ bubbles: true }})); }})()"); time.sleep(.5)
CV = 'document.querySelector("canvas")'; T = 'document.querySelector(\'button[title="Start from a ready-made pipeline"]\')'; step = lambda n: f'document.querySelector(\'[aria-label="{n} step"]\')'
def loaded(n): c.wait(f'[...document.querySelectorAll("div.font-mono")].some((e) => e.textContent.startsWith("{n} atoms"))', 15)
nav('?module=builder', 2.5); theme('midnight'); cl = '[...document.querySelectorAll("button")].find((b) => b.textContent.trim() === "Clear")'
if c.js(f'!{cl}?.disabled'): c.js(cl + '.click()'); time.sleep(.6)
c.js(T + '.click()'); time.sleep(.5); c.js(button('Lennard-Jones fluid') + '.click()'); time.sleep(.8)
def pan(find, to=.45, gap=.9):
    for _ in range(5):
        y = c.at(find)[1]; dy = to * H - y
        if abs(dy) < 40: return
        dy = max(-.52 * H, min(.52 * H, dy)); x0 = .205 * W + 60; y0 = .80 * H if dy < 0 else .28 * H; d.move(x0, y0, .45); d.drag(x0, y0 + dy, gap)
d.warp(W * .24, H * .8)
k = Take('ad_builder'); time.sleep(.4); k.mark('flow'); d.drag(W * .24, H * .30, 1.8); d.move(W * .24, H * .82, .5); d.drag(W * .24, H * .34, 1.6); k.mark('fork0'); v = step('velocity'); pan(v, .38, .6); d.click(*c.at(v, dx=.3)); time.sleep(.3); k.mark('fork'); d.click(*c.at(v + '.querySelector(\'[aria-label="Fork a concept here"]\')')); time.sleep(1.4)
m = step('mass'); pan(m, .55, .5); d.click(*c.at(m, dx=.3)); time.sleep(.2); d.click(*c.at(m + '.querySelector(\'[title="Remove"]\')')); time.sleep(.3); k.mark('check'); d.click(*c.at('document.querySelector(\'[aria-label^="Script check"]\')')); time.sleep(2.2); k.end(.3); still('adb', 1100)
for ex, n in (('crack', '4,423'), ('nanoparticle', '807'), ('rhodopsin', '32,000'), ('micelle', '1,200'), ('dna', '566')):
    nav(f'?module=viewer&example={ex}', 1.5); theme('midnight'); loaded(n); x, y = c.at(CV); d.warp(x + 200, y + 330); time.sleep(1.0)
    k = Take('ad_' + ex); time.sleep(.3)
    if ex in ('rhodopsin', 'dna', 'nanoparticle'): d.move(x - 200, y + 60, .4); d.drag(x + 330, y + 10, 3.6)
    else: time.sleep(4.2)
    k.end(.2)
still('adv', 1100)
