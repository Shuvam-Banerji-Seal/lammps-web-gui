exec(open(f'{FILM}/record/take.py').read())
exec(open(f'{FILM}/record/lib.py').read()); SITE = 'https://shuvam-banerji-seal.github.io/lammps-web-gui/'
def key_text(t, cps=16):
    M = {'-': 0x2d, '.': 0x2e, '/': 0x2f, ':': 0x3a}
    for ch in t: d.key(M.get(ch, ord(ch)), .012); time.sleep(1 / cps - .012)
nav('', 5); c.js('localStorage.clear()'); c.cmd('Page.navigate', url='about:blank'); time.sleep(1.0); d.warp(W * .55, H * .55)
k = Take('opening'); k.cam(rect=(.36, .08), zoom=1.7); time.sleep(.5); d.click(W * .30, 61 / 787 * H, .8); time.sleep(.3); k.mark('type'); key_text('shuvam-banerji-seal.github.io/lammps-web-gui'); time.sleep(.35); d.key(0xff0d); k.mark('enter'); k.cam(); c.wait('document.readyState === "complete" && /Script Builder/.test(document.body.innerText)', 20); time.sleep(.8)
k.say('t03'); k.hush(.1)
k.say('t04'); 
for q, b in ((.22, 'Script Builder'), (.33, 'Compiler Helper'), (.46, 'Structure Viewer'), (.57, 'MD Notebook'), (.76, 'Native Tests')): k.at(q); d.move(*c.at(button(b)), .35)
k.hush(.3); TH = by_label('Color theme'); k.say('t05'); d.click(*c.at(TH)); time.sleep(.4); d.key(0xff54); time.sleep(.15); d.key(0xff0d); time.sleep(.9); d.click(*c.at(TH)); time.sleep(.35); d.key(0xff52); time.sleep(.12); d.key(0xff52); time.sleep(.12); d.key(0xff0d); time.sleep(.9); d.click(*c.at(TH)); time.sleep(.35); d.key(0xff54); time.sleep(.12); d.key(0xff0d); k.end(1.0); print(c.js(TH + '.value')); still('opn', 1100)
