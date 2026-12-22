exec(open(f'{FILM}/record/takes/nblib.py').read())
import threading
D4 = cell(4); FULL = 'document.querySelector(\'button[aria-label="Full screen view"], button[aria-label="Exit full screen"]\')'
for n in (4,):
    if c.js(f'!!{cell_box(n)}'): c.js(by_label(f'Delete cell {n}') + '.click()'); time.sleep(.5); c.js(by_label('Dismiss') + '?.click()')
nav('?module=notebook', 4); SIZE()
for n in (1, 2, 3): c.js(f'{by_label(f"Run cell {n}")}.click()'); idle(60, .8); time.sleep(.5)
print(out(3)[-80:].replace('\n', ' ')); x, y = c.at(NBCV)
for a, b in (((-70, 30), (60, -22)), ((-60, 10), (40, 12))): d.move(x + a[0], y + a[1], .4); d.drag(x + b[0], y + b[1], .8)
time.sleep(.4); still('p1', 900); see(by_label('Add a code cell below cell 3')); time.sleep(.6); d.move(*c.at(by_label('Add a code cell below cell 3'))); time.sleep(.3)
k = Take('nb3'); k.cam(); time.sleep(.3); d.click(); time.sleep(.5); see(cell_box(4)); d.click(*c.at(cell_box(4))); follow(4); k.cam(rect=(.29, .55), zoom=1.55)
k.say('n11'); block(D4[0] + '\n\n', 7); k.hush(); k.say('n12'); block(D4[1] + '\n\n', 8.5); k.hush(); k.say('n13'); block(D4[2], 3.6); k.at(.92); shift_enter(); k.mark('run'); time.sleep(.6); unfollow()
STEP = '(() => { const m = /step (\\d+) of (\\d+)/.exec([...document.querySelectorAll("span, div")].map((e) => e.childElementCount ? "" : e.textContent).join("|")); return m ? Number(m[1]) : -1; })()'
def steps(until):
    while True:
        s = c.js(STEP); k.mark('step', step=s)
        if s >= until or (s < 0 and c.js(f'{STOP}.disabled')): return
        time.sleep(.5)
P = '[...document.querySelectorAll("*")].filter((e) => /^Device and performance/.test(e.textContent)).at(-1).parentElement'
k.cam(P, 1.75); k.say('n14'); time.sleep(.4); d.move(*c.at(P, dx=.3, dy=.55)); k.hush(.2); k.mark('step', step=c.js(STEP))
k.cam(); d.click(*c.at(FULL)); time.sleep(.8); k.say('n15'); d.move(W * .60, H * .84, .7); steps(1500); still('fs1', 1100)
k.say('n16'); steps(2700); still('fs2', 1100); d.move(*c.at(FULL)); d.click(); time.sleep(.8)
R = by_label('Thermo run'); see(R, 60); time.sleep(.3); k.cam(rect=(.79, .72), zoom=1.7); k.say('n17'); d.click(*c.at(R)); time.sleep(.35); d.key(0xff54); time.sleep(.12); d.key(0xff54); time.sleep(.12); d.key(0xff0d); time.sleep(.4)
A = by_label('Add a column to temp'); d.click(*c.at(A)); time.sleep(.4); d.key(0x76); time.sleep(.2); d.key(0xff0d); time.sleep(.5); ch = f'{A}.closest("section, article, div.rounded, div.border") ?? {A}.parentElement.parentElement'; see(ch, 20); k.hush(1.5); still('ch', 1100); steps(5000); k.end(1.0); print(out(4)[-420:])
