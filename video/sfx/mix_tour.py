"""The tour's soundtrack: narration on the edit list's times, a quiet music bed, a soft sweep at each chapter -> edit/out/tour_mix.wav; subtitles too."""
import json, numpy as np, soundfile as sf, soxr, pyloudnorm as pl
from scipy.ndimage import minimum_filter1d, uniform_filter1d
import os; R = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SR = 48000; E = json.load(open(f'{R}/edit/src/data/tour.json')); N = int(E['length'] * SR); db = lambda v: 10 ** (v / 20)
def load(p): x, sr = sf.read(p, always_2d=True); x = x if x.shape[1] == 2 else np.repeat(x, 2, 1); return soxr.resample(x, sr, SR) if sr != SR else x
voice, music, fx = (np.zeros((N + SR * 6, 2)) for _ in range(3))
def put(b, x, at, g=1.): i = max(0, int(at * SR)); n = min(len(x), len(b) - i); b[i:i + n] += g * x[:n]
for v in E['vo']: put(voice, load(f'{R}/voice/tour/{v["id"]}.wav'), v['start'], db(1.5))
# music: a piece of the advert's score under the opening and the close, two calm pieces in turn between them
def level(x, l): return x * db(l - pl.Meter(SR).integrated_loudness(x))
def fade(x, a, b): x = x.copy(); n, m = int(a * SR), int(b * SR); x[:n] *= np.linspace(0, 1, n)[:, None]; x[len(x) - m:] *= np.linspace(1, 0, m)[:, None]; return x
first = next(c['start'] for c in E['chapters'] if c['title'] == 'First look'); last = E['chapters'][-1]['start']
rv = load(f'{R}/music/ad_reveal_1_00001.flac'); put(music, fade(level(rv, -24)[:int((first + 1.5) * SR)], .6, 2.5), 0); put(music, fade(level(rv, -23)[int(6 * SR):int((6 + E['length'] - last) * SR)], 1.5, 3.0), last)
beds = [fade(level(load(f'{R}/music/{n}_00001.flac'), -30), 3, 5) for n in ('tour_a_1', 'tour_b_1', 'tour_a_2', 'tour_b_2')]; t, k = first - .5, 0
while t < last - 4: b = beds[k % 4]; L = min(len(b), int((last + 1.5 - t) * SR)); put(music, fade(b[:L], 0.01, 3.0) if L < len(b) else b, t); t += L / SR - 4; k += 1; print('bed', k, round(t, 1), round(L / SR, 1), flush=True); assert L / SR > 5
w = load(f'{R}/sfx/whoosh_low.wav'); [put(fx, w, c['start'] + .35, db(-19)) for c in E['chapters'][1:-1]]; g = [load(f'{R}/sfx/glass{i}.wav') for i in range(3)]
v22 = next(v['start'] for v in E['vo'] if v['id'] == 'n22'); [put(fx, x, v22 - .2 + .4 * i, db(-24)) for i, x in enumerate(g)]
e = np.sqrt(uniform_filter1d((voice ** 2).max(1), int(.05 * SR))); gate = (e > .01).astype(float); y = 0.; h = np.zeros(len(gate)); a, r = np.exp(-1 / .08 / 1000), np.exp(-1 / .8 / 1000)
for i in range(0, len(gate), 48): c = gate[i:i + 48].max(); q = a if c > y else r; y = q * y + (1 - q) * c; h[i:i + 48] = y
mix = (voice + (music + fx) * db(-5 * h)[:, None])[:N]; mix *= db(-15.5 - pl.Meter(SR).integrated_loudness(mix)); th = db(-1.5); H = int(.004 * SR); need = np.minimum(1, th / np.maximum(np.abs(mix).max(1), 1e-9)); gl = uniform_filter1d(minimum_filter1d(need, 2 * H + 1), 2 * H + 1); mix = np.clip(mix * gl[:, None], -th, th)
sf.write(f'{R}/edit/out/tour_mix.wav', mix.astype(np.float32), SR, subtype='PCM_24'); print('loudness', round(pl.Meter(SR).integrated_loudness(mix), 1), 'limiter', round(20 * np.log10(gl.min()), 1), 'dB; bed during speech', round(10 * np.log10(((music[:N] * db(-5 * h[:N])[:, None])[gate[:N] > 0] ** 2).mean() / (voice[:N][gate[:N] > 0] ** 2).mean()), 1), 'dB')
