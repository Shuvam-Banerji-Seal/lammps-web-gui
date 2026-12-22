exec(open(f'{FILM}/record/lib.py').read()); exec(open(f'{FILM}/record/take.py').read()); SITE = 'http://127.0.0.1:8798/lammps-web-gui/'
AD_TAKE = globals().get('AD_TAKE', False)
nav('?module=viewer&example=c60', 2.5); c.js(button('Native Tests') + '.click()'); time.sleep(1.2)
for t in ('atom (', 'bonded (', 'commands (', 'compute (', 'fix (', 'flags (', 'io (', 'kspace (', 'pair (', 'MPI ×2', 'MPI ×4', 'OPENMP ×2', 'OPT', 'GPU', 'KOKKOS GPU'): c.js(f'[...document.querySelectorAll("button")].find((b) => b.offsetParent && b.textContent.trim().startsWith({J(t)}) && b.getAttribute("aria-pressed") !== "false")?.click()'); time.sleep(.15)
time.sleep(.5); c.cmd('Page.enable'); c.cmd('Page.setInterceptFileChooserDialog', enabled=True); d.warp(W * .62, H * .5)
k = Take('tests'); k.cam(); time.sleep(.3); k.say('x01'); k.at(.2); d.move(*c.at(button('Native Tests'))); L = '[...document.querySelectorAll("button, label")].find((b) => b.offsetParent && b.textContent.trim() === "Load results file")'
k.at(.36); d.click(*c.at(L)); r = c.cmd('Runtime.evaluate', expression='[...document.querySelectorAll("input[type=file]")].at(-1)')['result']; c.cmd('DOM.setFileInputFiles', files=[f'{FILM}/record/native_results.json'], objectId=r['objectId']); k.mark('ticks')
time.sleep(1.2); d.move(W * .42, H * .80, .8); k.cam(rect=(.30, .66), zoom=1.55)
for _ in range(9): time.sleep(.9); d.scroll(6.5, steps=16, gap=.03)
k.cam(); time.sleep(3); b = '[...document.querySelectorAll("button")].find((b) => /^units.lj_melt/.test(b.getAttribute("aria-label") ?? ""))'; see(b, 120); d.click(*c.at(b)); time.sleep(.6); h = '[...document.querySelectorAll("h2, h3")].find((e) => /units.lj_melt/.test(e.textContent))'; d.scroll(120, steps=30, gap=.02); time.sleep(.5); k.cam(rect=(.42, .55), zoom=1.35); k.end(3.0); still('tst', 1100)
c.cmd('Page.setInterceptFileChooserDialog', enabled=False)
c.cmd('Page.navigate', url=SITE + 'mcp/'); time.sleep(1.5); c.js('[...document.querySelectorAll("h2")].find((e) => /Connect/.test(e.textContent)).scrollIntoView()'); time.sleep(.6); d.warp(W * .7, H * .7)
k = Take('agents'); k.cam(); time.sleep(.3); k.say('x02'); cp = '[...document.querySelectorAll("button")].find((b) => b.textContent.trim() === "Copy")'; k.at(.4); k.cam(cp + '.parentElement', 1.6); d.click(*c.at(cp)); k.end(1.2); still('mcp', 1100)
