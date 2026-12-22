SITE = 'https://shuvam-banerji-seal.github.io/lammps-web-gui/'
c = Chrome(SITE + '?module=viewer&example=peapod', kiosk=False, extra=['--window-position=0,0', '--window-size=1707,960'])
time.sleep(2.5); d.key(0xff1b); time.sleep(.6); d.key(0xff1b); time.sleep(1)
d.chord(0xffe3, 0xffe9, 0x66); time.sleep(1.5)
print(c.js('location.href'), 'gpu', c.js('(async () => { const a = await navigator.gpu?.requestAdapter(); return a?.info?.vendor + " " + a?.info?.architecture; })()'), c.js('[innerWidth, innerHeight, devicePixelRatio, outerWidth, outerHeight]'))
def shot(path, w=1280):
    'a still of the whole desktop, as the film sees it'
    p = f'{FILM}/footage/_shot.mkv'; d.record(p, crf=8); time.sleep(.6); d.stop()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-sseof', '-0.2', '-i', p, '-frames:v', '1', '-vf', f'scale={w}:-1', path], check=True)
shot(f'{FILM}/footage/desktop.png')
