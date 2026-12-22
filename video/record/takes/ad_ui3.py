# the advert's builder and viewer footage, dark
exec(open(f'{FILM}/record/lib.py').read()); exec(open(f'{FILM}/record/take.py').read()); SITE = 'http://127.0.0.1:8798/lammps-web-gui/'
THEME = by_label('Color theme')
def theme(v): c.js(f"(() => {{ const e = {THEME}; const s = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set; s.call(e, '{v}'); e.dispatchEvent(new Event('change', {{ bubbles: true }})); }})()"); time.sleep(.5)
CV = 'document.querySelector("canvas")'; T = 'document.querySelector(\'button[title="Start from a ready-made pipeline"]\')'; step = lambda n: f'document.querySelector(\'[aria-label="{n} step"]\')'
def loaded(n): c.wait(f'[...document.querySelectorAll("div.font-mono")].some((e) => e.textContent.startsWith("{n} atoms"))', 15)

import base64 as b64
# compiler and tests, dark
nav('?module=compiler', 2); theme('midnight'); c.js(button('Biomolecular') + '.click()'); time.sleep(.3); d.warp(W * .5, H * .7)
k = Take('ad2_compiler'); time.sleep(.3); B = button('NVIDIA GPU — KOKKOS/CUDA'); see(B); d.click(*c.at(B)); time.sleep(.4); d.move(W * .62, H * .55, .5); d.scroll(26, steps=60, gap=.03); k.end(.6)
nav('?module=viewer&example=c60', 2); c.js(button('Native Tests') + '.click()'); time.sleep(1.2)
for t in ('atom (', 'bonded (', 'commands (', 'compute (', 'fix (', 'flags (', 'io (', 'kspace (', 'pair (', 'MPI ×2', 'MPI ×4', 'OPENMP ×2', 'OPT', 'GPU', 'KOKKOS GPU'): c.js(f'[...document.querySelectorAll("button")].find((b) => b.offsetParent && b.textContent.trim().startsWith({J(t)}) && b.getAttribute("aria-pressed") !== "false")?.click()'); time.sleep(.15)
r = c.cmd('Runtime.evaluate', expression='[...document.querySelectorAll("input[type=file]")].at(-1)')['result']; d.warp(W * .6, H * .8)
k = Take('ad2_tests'); time.sleep(.3); c.cmd('DOM.setFileInputFiles', files=[f'{FILM}/record/native_results.json'], objectId=r['objectId']); time.sleep(1.2)
for _ in range(11): time.sleep(.9); d.scroll(6.5, steps=16, gap=.03)
k.end(.5); still('adt', 1100)
