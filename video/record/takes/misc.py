# compiler helper, native tests, the page for coding agents
exec(open(f'{FILM}/record/lib.py').read()); exec(open(f'{FILM}/record/take.py').read()); SITE = 'http://127.0.0.1:8798/lammps-web-gui/'
nav('?module=viewer&example=c60', 2.5); d.warp(W * .6, H * .5)
k = Take('compiler'); k.cam(); time.sleep(.3); k.say('c01'); k.at(.05); d.click(*c.at(button('Compiler Helper'))); k.at(.33); d.move(*c.at('[...document.querySelectorAll("button")].find((b) => /Windows \\(PS/.test(b.textContent))')); k.at(.5); d.click(*c.at(button('Biomolecular'))); k.at(.72); see(button('NVIDIA GPU — KOKKOS/CUDA')); d.click(*c.at(button('NVIDIA GPU — KOKKOS/CUDA'))); k.hush(.5)
F = '[...document.querySelectorAll("button")].find((b) => b.offsetParent && /^PKG_KSPACE/.test(b.textContent.trim())) ?? [...document.querySelectorAll("button")].find((b) => b.offsetParent && /^PKG_/.test(b.textContent.trim()))'
k.cam(rect=(.62, .3), zoom=1.45); k.say('c02'); d.click(*c.at(F)); k.at(.55); k.cam(); d.move(*c.at('[...document.querySelectorAll("button")].filter((b) => b.offsetParent && b.textContent.trim() === "Copy").at(-1)')); k.at(.8); d.click(); k.end(1.0); still('cmp', 1100)
