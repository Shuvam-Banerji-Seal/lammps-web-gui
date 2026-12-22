"""Sound effects, synthesized: every sound is a short recipe of noise, sines and filters."""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve
SR = 48000; rng = np.random.default_rng(5)
t = lambda s: np.arange(int(s * SR)) / SR
env = lambda n, a, d: np.minimum(1, np.arange(n) / max(1, a * SR)) * np.exp(-np.maximum(0, np.arange(n) - a * SR) / (d * SR))
noise = lambda s: rng.standard_normal(int(s * SR))
def flt(x, kind, f, o=2): return sosfilt(butter(o, f, kind, fs=SR, output='sos'), x)
def sweep(x, f0, f1, bw=.5, curve=1.):  # band-pass whose centre glides
    out = np.zeros(len(x)); N = 1024; w = np.hanning(N); fr = np.fft.rfftfreq(N, 1 / SR)
    for k in range(0, len(x) - N, N // 4): u = (k / len(x)) ** curve; c = f0 * (f1 / f0) ** u; out[k:k + N] += w * np.fft.irfft(np.fft.rfft(x[k:k + N] * w) * np.exp(-(np.log2(np.maximum(fr, 1) / c) / bw) ** 2))
    return out
def room(x, s=2.2, mix=.35, hi=6000):
    ir = np.stack([flt(noise(s) * np.exp(-t(s) / (s / 5)), 'low', hi) for _ in range(2)], 1); ir /= np.sqrt((ir ** 2).sum(0)); d = x if x.ndim == 2 else np.stack([x, x], 1); pad = np.concatenate([d, np.zeros((len(ir), 2))]); w = np.stack([fftconvolve(pad[:, c], ir[:, c])[:len(pad)] for c in (0, 1)], 1); return pad * (1 - mix) + w * mix * 1.6
def save(n, x, peak=.9): x = x if x.ndim == 2 else np.stack([x, x], 1); sf.write(f'{FILM}/sfx/{n}.wav', (x / np.abs(x).max() * peak).astype(np.float32), SR); print(n, f'{len(x)/SR:.2f}s')
T = t(3.2); f = 30 + 95 * np.exp(-T / .09); boom = np.tanh(2.2 * np.sin(2 * np.pi * np.cumsum(f) / SR) * env(len(T), .002, .75)); crack = flt(noise(3.2), 'band', [900, 7000]) * env(len(T), .001, .05); body = flt(noise(3.2), 'low', 380) * env(len(T), .002, .28)
save('impact', room(boom + .5 * crack + .8 * body, 3.2, .3))
T = t(4.0); f = 27 + 45 * np.exp(-T / .5); save('subdrop', np.tanh(1.6 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * env(len(T), .01, 1.3))
T = t(3.0); br = sum(np.tanh(3 * np.sin(2 * np.pi * 36.71 * m * T * (1 + d))) / m for m in (1, 2, 3, 4) for d in (-.004, 0, .005)); save('braam', room(flt(br, 'low', 1500) * env(len(T), .03, 1.0) + .6 * boom[:len(T)], 3.5, .35))
s = 5.0; T = t(s); u = T / s; rise = sweep(noise(s), 250, 9000, .6, 1.4) * u ** 2.2 + .25 * np.sin(2 * np.pi * np.cumsum(110 * 2 ** (2.2 * u ** 1.5)) / SR) * u ** 2; rise *= np.minimum(1, (s - T) / .02); save('riser', rise)
for n, a, b, s in (('whoosh', 300, 3800, .75), ('whoosh_low', 120, 900, 1.0), ('whoosh_fast', 700, 7000, .42)):
    x = sweep(noise(s), a, b, .75) * np.sin(np.pi * np.minimum(1, t(s) / s)) ** 2.2; p = np.linspace(.2, .8, len(x)); save(n, np.stack([x * np.cos(p * np.pi / 2), x * np.sin(p * np.pi / 2)], 1), .8)
T = t(.09); save('click', flt(noise(.09), 'band', [1800, 6500]) * env(len(T), .0005, .006) + .35 * np.sin(2 * np.pi * 320 * T) * env(len(T), .0005, .012), .7)
for k in range(4): T = t(.06); save(f'key{k}', flt(noise(.06), 'band', [1200 + 250 * k, 5200 + 400 * k]) * env(len(T), .0004, .005 + .001 * k) + .25 * np.sin(2 * np.pi * (180 + 25 * k) * T) * env(len(T), .0005, .01), .6)
for k, fq in enumerate((587.33, 739.99, 880.0)): T = t(3.0); save(f'glass{k}', room(sum(a * np.sin(2 * np.pi * fq * m * T) * np.exp(-T / d) for m, a, d in ((1, 1, 1.1), (2.756, .45, .5), (5.404, .22, .22), (8.93, .1, .1))) * np.minimum(1, T / .002), 3.0, .4), .7)
T = t(1.4); beat = lambda at: np.where(T > at, np.sin(2 * np.pi * (48 + 40 * np.exp(-np.maximum(0, T - at) / .03)) * np.maximum(0, T - at)) * np.exp(-np.maximum(0, T - at) / .11), 0); save('heart', beat(.02) + .7 * beat(.30), .9)
s = 2.6; x = sweep(noise(s), 90, 420, .7) * t(s) / s; save('grind', np.tanh(3 * x / np.abs(x).max()) * np.minimum(1, (s - t(s)) / .15), .8)
