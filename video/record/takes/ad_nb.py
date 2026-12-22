# the advert's notebook footage, dark: typing, pressing run, the device panel, the lid falling full screen
exec(open(f'{FILM}/record/takes/nblib.py').read())
THEME = by_label('Color theme')
def theme(v): c.js(f"(() => {{ const e = {THEME}; const s = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set; s.call(e, '{v}'); e.dispatchEvent(new Event('change', {{ bubbles: true }})); }})()"); time.sleep(.6)
nav('?module=notebook', 4); theme('midnight'); time.sleep(.5); SIZE(); 
if len(c.js('[...document.querySelectorAll("textarea")].map((t) => t.value.length)')) < 4:   # a fresh profile: put the cells in
    for n in range(1, 5):
        if not c.js(f'!!{cell_box(n)}'): c.js(by_label(f'Add a code cell below cell {n - 1}') + '.click()'); time.sleep(.4)
        c.js(f'{cell_box(n)}.focus(); {cell_box(n)}.select()'); insert('\n\n'.join(cell(n))); time.sleep(.3)
print(c.js(THEME + '.value'), c.js('[...document.querySelectorAll("textarea")].map((t) => t.value.length)'))
for n in (1, 2, 3): c.js(f'{by_label(f"Run cell {n}")}.click()'); idle(60, .8); time.sleep(.5)
x, y = c.at(NBCV)
for a, b in (((-70, 30), (60, -22)), ((-60, 10), (40, 16))): d.move(x + a[0], y + a[1], .4); d.drag(x + b[0], y + b[1], .8)
see(cell_box(4), 40); d.click(*c.at(cell_box(4))); c.js(f'{cell_box(4)}.select()'); c.cmd('Input.dispatchKeyEvent', type='keyDown', key='Backspace', code='Backspace', windowsVirtualKeyCode=8); time.sleep(.5); see(cell_box(4), 60); d.move(W * .42, H * .9)
k = Take('ad_nb'); time.sleep(.5); k.mark('type'); block('\n\n'.join(cell(4)), 7.0); time.sleep(.6)
rb = by_label('Run cell 4'); see(rb, 60); k.mark('torun'); d.click(*c.at(rb), seconds=.7); k.mark('run'); time.sleep(2.2)
FULL = 'document.querySelector(\'button[aria-label="Full screen view"], button[aria-label="Exit full screen"]\')'
P = '[...document.querySelectorAll("*")].filter((e) => /^Device and performance/.test(e.textContent)).at(-1).parentElement'; r = c.at(P, 0, 0) + c.at(P, 1, 1); k.mark('panel', rect=[r[0] / W, r[1] / H, r[2] / W, r[3] / H]); d.move(*c.at(P, .3, .6)); time.sleep(3.5)
k.mark('full'); d.click(*c.at(FULL)); time.sleep(.6); d.move(W * .6, H * .84, .4)
STEP = '(() => { const m = /step (\\d+) of (\\d+)/.exec([...document.querySelectorAll("span, div")].map((e) => e.childElementCount ? "" : e.textContent).join("|")); return m ? Number(m[1]) : -1; })()'
while True:
    s = c.js(STEP); k.mark('step', step=s)
    if s < 0 or s > 2600: break
    time.sleep(.5)
still('adf', 1100); c.js(FULL + '.click()'); time.sleep(1); k.end(.3)
