exec(open(f'{FILM}/record/lib.py').read()); exec(open(f'{FILM}/record/take.py').read())
T = 'document.querySelector(\'button[title="Start from a ready-made pipeline"]\')'
step = lambda n: f'document.querySelector(\'[aria-label="{n} step"]\')'
nav('?module=builder', 2)
cl = '[...document.querySelectorAll("button")].find((b) => b.textContent.trim() === "Clear")'
if c.js(f'!{cl}?.disabled'): c.js(cl + '.click()'); time.sleep(.6)
nav('?module=viewer&example=c60', 2.5); d.warp(W * .6, H * .5)
EMPTY = 'document.querySelector(\'[aria-label="Fit pipeline to view"]\')'
def pan(find, to=.45, gap=.9):
    'drag the empty side of the flowchart until the step sits at this height'
    for _ in range(5):
        y = c.at(find)[1]; dy = to * H - y
        if abs(dy) < 40: return
        dy = max(-.52 * H, min(.52 * H, dy)); x0 = .205 * W + 60; y0 = .80 * H if dy < 0 else .28 * H; d.move(x0, y0, .45); d.drag(x0, y0 + dy, gap)
k = Take('tour_builder'); k.cam(); time.sleep(.3)
k.say('b01'); k.at(.08); d.click(*c.at(button('Script Builder'))); k.hush(.2)
k.say('b02'); d.click(*c.at(T)); time.sleep(.5); k.cam(T, 1.4); k.at(.2); d.click(*c.at(button('Lennard-Jones fluid'))); time.sleep(.5); k.cam(); k.at(.6); d.click(*c.at(step('boundary'))); time.sleep(.3); k.at(.7); pan(step('lattice'), .5, .5); d.click(*c.at(step('lattice'), dx=.3)); k.cam(rect=(.72, .42), zoom=1.45); k.hush(.5)
k.cam(); k.say('b03'); s = by_label('Search commands'); d.click(*c.at(s)); k.cam(s, 1.6); typed('msd', cps=7, chunk=1); time.sleep(.7); still('bs1', 900)
add = '[...document.querySelectorAll("button")].find((b) => b.offsetParent && /msd/i.test(b.title + b.textContent) && b.getBoundingClientRect().left < 340)'; k.at(.66); d.click(*c.at(add)); k.hush(.5); k.cam()
d.click(*c.at(s)); c.js(f'{s}.select()'); insert(''); c.cmd('Input.dispatchKeyEvent', type='keyDown', key='Backspace', code='Backspace', windowsVirtualKeyCode=8); time.sleep(.3)
k.say('b04'); pan(step('velocity'), .36, .55); v = step('velocity'); d.click(*c.at(v, dx=.3)); time.sleep(.3); k.at(.5); d.click(*c.at(v + '.querySelector(\'[aria-label="Fork a concept here"]\')')); time.sleep(.5); k.cam(v, 1.3)
main = '[...document.querySelectorAll("button")].find((b) => b.offsetParent && b.textContent.trim().startsWith("Main line"))'; con = '[...document.querySelectorAll("button")].filter((b) => b.offsetParent && b.textContent.trim().startsWith("Concept A")).at(-1)'
k.at(.8); d.click(*c.at(main)); time.sleep(.9); d.click(*c.at(con)); k.hush(.7); still('bs2', 900); k.cam()
m = step('mass'); pan(m, .55, .5); d.click(*c.at(m, dx=.3)); time.sleep(.2); d.click(*c.at(m + '.querySelector(\'[title="Remove"]\')')); time.sleep(.3)
k.say('b05'); d.click(*c.at('document.querySelector(\'[aria-label^="Script check"]\')')); time.sleep(.5); k.cam(rect=(.42, .28), zoom=1.45); k.hush(.8); still('bs3', 900); k.cam(); d.key(0xff1b); d.click(*c.at('document.querySelector(\'[aria-label="Undo"]\')')); time.sleep(.5)
k.say('b06'); d.click(*c.at('document.querySelector(\'button[title="View the generated script"]\')')); k.at(.35); d.move(*c.at('document.querySelector(\'button[title="Copy script to clipboard"]\')')); k.at(.62); d.move(*c.at(by_label('Run this script in the MD Notebook'))); k.end(.8); still('bs4', 900)
