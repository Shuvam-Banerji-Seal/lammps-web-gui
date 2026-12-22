exec(open(f'{FILM}/record/takes/nblib.py').read())
idle(240, .2); print(out(5)[-120:]); c.js(by_label('Delete cell 6') + '?.click()'); time.sleep(.6); c.js(by_label('Dismiss') + '?.click()'); time.sleep(.3)
RV = by_label('Render video from oxygen.lammpstrj'); see(RV, 60); time.sleep(.6); d.move(c.at(RV)[0] - 260, c.at(RV)[1] + 60)
k = Take('nb5'); k.cam(rect=(.79, .7), zoom=1.6); time.sleep(.5)
k.say('n19'); k.at(.25); d.click(*c.at(RV)); time.sleep(1.0); k.cam(); CL = by_label('Close render panel'); k.at(.7); d.click(*c.at(CL)); time.sleep(.4); PL = '[...document.querySelectorAll("button")].find((b) => b.offsetParent && /^(Play|Pause)$/.test(b.textContent.trim()))'; see(PL); d.click(*c.at(PL)); k.hush(1.6)
TA = '[...document.querySelectorAll("button")].find((b) => b.textContent.trim() === "Trajectory analysis")'
k.say('n20'); see(TA, 90); d.click(*c.at(TA)); time.sleep(1.4); S = by_label('Density axis'); see(S, 60); k.cam(rect=(.79, .72), zoom=1.65); k.at(.3); d.click(*c.at(S)); time.sleep(.35); d.key(0xff57); time.sleep(.3); d.key(0xff0d); time.sleep(1.0); see(S, 40); k.mark('layers'); d.move(c.at(S)[0] - 330, c.at(S)[1] + 260, .8); k.hush(2.2); still('lay', 1100)
PV = by_label('Preview profile.dat'); see(PV, 60); k.say('n21'); d.click(*c.at(PV)); time.sleep(.6); see(by_label('Preview of profile.dat'), 30); k.hush(1.5); still('pro', 1100)
k.end(.6)
