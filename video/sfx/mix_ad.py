"""The advert's soundtrack: out/ad_mix.wav (48 kHz stereo). Times are seconds of the film."""
import numpy as np, soundfile as sf, soxr, pyloudnorm as pl, sys
import os; R = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SR = 48000; T = 85.6; N = int(T * SR)
def load(p):
    x, sr = sf.read(p, always_2d=True); x = x if x.shape[1] == 2 else np.repeat(x, 2, 1); return soxr.resample(x, sr, SR) if sr != SR else x
bus = {k: np.zeros((N + SR * 8, 2)) for k in ('voice', 'music', 'fx')}
def put(b, x, at, g=1.): i = int(at * SR); x = x[-min(0, i):] if i < 0 else x; i = max(0, i); n = min(len(x), len(bus[b]) - i); bus[b][i:i + n] += g * x[:n]
def fade(x, a=0., b=0.): x = x.copy(); n = int(a * SR); m = int(b * SR); x[:n] *= np.linspace(0, 1, n)[:, None] ** 1.5 if n else 1; x[len(x) - m:] *= np.linspace(1, 0, m)[:, None] ** 1.5 if m else 1; return x
S = lambda x, a, b: x[int(a * SR):int(b * SR)]
db = lambda v: 10 ** (v / 20)
# voice: start times so that the words land on the pictures (voice/phrases.py)
VO = dict(a01=1.14, a02=4.58, a03=10.9, a04=13.66, a05=17.7, a06=23.26, a07=25.44, a08=27.4, a09=30.32, a10=36.14, a11=42.64, a12=48.04, a13=61.08, a14=64.9, a15=72.88, a16=79.2)
for k, t in VO.items():
    x = load(f'{R}/voice/out/{k}.wav'); l = pl.Meter(SR).integrated_loudness(np.concatenate([x, x, x])[:max(len(x), SR)]) if len(x) > SR * .5 else -23; put('voice', x * db(-13.5 - l + {'a04': 2.5}.get(k, 0)), t)
# music
m = load(f'{R}/music/ad_tension_2_00001.flac'); put('music', fade(S(m, 10.2, 27.6), 2.2, .03), 0.0, db(-5))
m = load(f'{R}/music/ad_drive_2_00001.flac'); put('music', fade(S(m, .12, 40.14), 0, .02), 20.6, db(-5.5))
m = load(f'{R}/music/ad_reveal_1_00001.flac'); put('music', fade(S(m, 3.4, 28.0), .8, 3.0), 61.0, db(-7.5))
f = lambda n: load(f'{R}/sfx/{n}.wav')
put('fx', f('subdrop'), 0.5, db(-10)); put('fx', f('heart'), 2.6, db(-6)); put('fx', f('heart'), 6.6, db(-7)); put('fx', f('heart'), 9.4, db(-5)); put('fx', f('whoosh_low'), 7.6, db(-12)); put('fx', f('impact'), 11.0, db(-7)); put('fx', f('grind'), 11.9, db(-11)); put('fx', f('grind'), 14.3, db(-13)); put('fx', f('riser'), 12.42, db(-11))
rng = np.random.default_rng(2)
for k in range(43): put('fx', f(f'key{rng.integers(4)}'), 18.1 + 1.8 * k / 43 + rng.uniform(-.012, .012), db(-17 + rng.uniform(-2, 2)))
put('fx', f('click'), 20.3, db(-6)); put('fx', f('impact'), 20.6, db(-1)); put('fx', f('braam'), 20.6, db(-5)); put('fx', f('subdrop'), 20.6, db(-5)); put('fx', f('impact'), 21.58, db(-9))
for t, n, g in ((22.42, 'whoosh', -9), (23.4, 'whoosh_fast', -9), (25.45, 'whoosh_fast', -8), (27.4, 'whoosh', -8), (30.42, 'whoosh_fast', -8), (33.55, 'whoosh_fast', -12), (36.42, 'whoosh_fast', -8), (39.45, 'whoosh_fast', -9), (42.9, 'whoosh', -9), (44.42, 'whoosh_fast', -8), (45.92, 'whoosh_fast', -8), (48.3, 'whoosh_low', -10), (50.42, 'whoosh_fast', -8), (52.92, 'whoosh_fast', -8)): put('fx', f(n), t, db(g))
for k in range(30): put('fx', f(f'key{rng.integers(4)}'), 23.7 + 1.7 * k / 30 + rng.uniform(-.015, .015), db(-20))
put('fx', f('click'), 26.45, db(-4)); put('fx', f('impact'), 27.6, db(-10)); put('fx', f('impact'), 35.1, db(-11)); put('fx', f('impact'), 43.1, db(-10)); put('fx', f('impact'), 55.1, db(-10))
for k in range(9): put('fx', f('click'), 53.3 + .19 * k, db(-16))
for k in range(8): put('fx', f('whoosh_fast'), 56.5 + .5 * k, db(-14))
put('fx', f('impact'), 60.6, db(-3)); put('fx', f('subdrop'), 60.62, db(-6)); put('fx', f('heart'), 62.1, db(-8))
for k, t in enumerate((67.1, 67.53, 68.0)): put('fx', f(f'glass{k}'), t, db(-13))
put('fx', f('whoosh_low'), 68.3, db(-14)); put('fx', f('impact'), 72.9, db(-11)); put('fx', f('impact'), 82.25, db(-6)); put('fx', f('subdrop'), 82.3, db(-9))
# the music steps back under the voice
v = np.abs(bus['voice']).max(1); w = int(.03 * SR); e = np.sqrt(np.convolve(v ** 2, np.ones(w) / w, 'same')); gate = (e > .02).astype(float); a, r = np.exp(-1 / (.06 * SR)), np.exp(-1 / (.45 * SR)); g = np.zeros(len(gate)); y = 0.
for i in range(0, len(gate), 48):   # 1 ms steps
    c = gate[i:i + 48].max(); k = a ** 48 if c > y else r ** 48; y = k * y + (1 - k) * c; g[i:i + 48] = y
duck = 10 ** (-12.5 * g / 20); mix = bus['voice'] + bus['music'] * duck[:, None] + bus['fx'] * (10 ** (-7 * g / 20))[:, None]; mix = mix[:N]
mix *= db(-14.5 - pl.Meter(SR).integrated_loudness(mix))
# a soft limiter at -1 dB
pk = np.abs(mix).max(1); th = db(-1.2); h = int(.004 * SR); from_ = np.maximum(pk, 1e-9); need = np.minimum(1, th / from_); from scipy.ndimage import minimum_filter1d, uniform_filter1d; gl = uniform_filter1d(minimum_filter1d(need, 2 * h + 1), 2 * h + 1); mix *= gl[:, None]; mix = np.clip(mix, -th, th)
sf.write(f'{R}/edit/out/ad_mix.wav', mix.astype(np.float32), SR, subtype='PCM_24'); print('loudness', round(pl.Meter(SR).integrated_loudness(mix), 1), 'LUFS, peak', round(20 * np.log10(np.abs(mix).max()), 2), 'dB, limiter at most', round(20 * np.log10(gl.min()), 1), 'dB')
from scipy.signal import butter, sosfilt
B = butter(4, [300, 5000], 'band', fs=SR, output='sos'); sv = bus['voice'][:N]; sm = (bus['music'] * duck[:, None] + bus['fx'] * (10 ** (-7 * g / 20))[:, None])[:N]; sv, sm = sosfilt(B, sv, axis=0), sosfilt(B, sm, axis=0)
for k, t in VO.items(): L = len(load(f'{R}/voice/out/{k}.wav')) / SR; a_, b_ = int(t * SR), int((t + L) * SR); print(k, f'voice over bed {10*np.log10((sv[a_:b_]**2).mean()/((sm[a_:b_]**2).mean()+1e-12)):.1f} dB', end=' | ')
