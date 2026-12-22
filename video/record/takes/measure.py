exec(open(f'{FILM}/record/lib.py').read()); exec(open(f'{FILM}/record/take.py').read())
CV = 'document.querySelector("canvas")'
nav('?module=viewer&example=c60', 3); d.key(0x20); time.sleep(.3); d.key(0x37); time.sleep(1.2); x, y = c.at(CV); d.move(x, y); d.scroll(-90, steps=20, gap=.02); time.sleep(.8); d.warp(x + 420, y + 300)
k = Take('tour_measure'); k.cam(); time.sleep(.4); k.say('v05'); k.cam(CV, 1.5); k.at(.1); d.click(x + 120, y - 200); k.at(.36); d.click(x - 120, y - 200); k.at(.74); d.click(x - 200, y); time.sleep(.5); d.move(x - 330, y + 210, 1.0); k.end(1.6)
print(c.js('[...document.querySelectorAll("div")].map((e) => e.innerText).filter((t) => /Measurement/.test(t)).sort((a, b) => a.length - b.length)[1]'))
