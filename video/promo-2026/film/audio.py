"""Original soundtrack for the LAMMPS Web GUI film, synthesized from scratch in numpy (no samples).

120 BPM, A minor (Am - F - C - G), 88 s, cues locked to the film's cut list in film.py.
Writes out/music.wav (48 kHz stereo, 16-bit).
"""
import numpy as np
import wave
from functools import lru_cache

SR = 48000
BPM = 120
BEAT = 60 / BPM            # 0.5 s
BAR = 4 * BEAT             # 2 s
DUR = 88.0
FPS = 30
N = int(SR * DUR)
rng = np.random.RandomState(11)


def f2s(frame):
    return frame / FPS


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env_adsr(n, a, d, s, r, sr=SR):
    a, d, r = int(a * sr), int(d * sr), int(r * sr)
    e = np.full(n, s, np.float32)
    a = min(a, n); e[:a] = np.linspace(0, 1, a, endpoint=False)
    d2 = min(d, n - a)
    if d2 > 0:
        e[a:a + d2] = np.linspace(1, s, d2, endpoint=False)
    if r > 0 and n > r:
        e[n - r:] *= np.linspace(1, 0, r)
    return e


def onepole_lp(x, fc):
    """One-pole low-pass; fc may be scalar or per-sample array."""
    fc = np.broadcast_to(np.asarray(fc, np.float64), x.shape)
    a = np.exp(-2 * np.pi * fc / SR)
    y = np.empty_like(x)
    z = 0.0
    for i in range(len(x)):   # small buffers only
        z = (1 - a[i]) * x[i] + a[i] * z
        y[i] = z
    return y


def fft_filter(x, lo=None, hi=None):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    m = np.ones_like(f)
    if lo:
        m *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4)
    if hi:
        m *= 1 / (1 + (f / hi) ** 4)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(freq, n, detune=0.0, phase=0.0):
    t = np.arange(n) / SR
    out = np.zeros(n, np.float32)
    for d in (-detune, 0.0, detune) if detune else (0.0,):
        ph = (t * freq * (1 + d) + phase + rng.rand()) % 1.0
        out += (2 * ph - 1).astype(np.float32)
    return out / (3 if detune else 1)


def sine(freq, n, phase=0.0):
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * freq * t + phase).astype(np.float32)


class Track:
    def __init__(self):
        self.L = np.zeros(N, np.float32)
        self.R = np.zeros(N, np.float32)

    def add(self, sig, t, gain=1.0, pan=0.0):
        i = int(t * SR)
        if i >= N:
            return
        if i < 0:
            sig = sig[-i:]; i = 0
        n = min(len(sig), N - i)
        l = gain * np.sqrt(0.5 * (1 - pan)); r = gain * np.sqrt(0.5 * (1 + pan))
        self.L[i:i + n] += sig[:n] * l
        self.R[i:i + n] += sig[:n] * r


# ----------------------------------------------------------------------------- instruments
def kick(strength=1.0):
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    f = 46 + 110 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t * 6.5)
    click = rng.randn(n) * np.exp(-t * 400) * 0.25
    return ((body + click) * strength).astype(np.float32)


def boom():
    n = int(3.2 * SR)
    t = np.arange(n) / SR
    f = 32 + 70 * np.exp(-t * 9)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t * 1.3)
    noise = fft_filter(rng.randn(n).astype(np.float32), hi=900) * np.exp(-t * 5) * 0.5
    return (body + noise).astype(np.float32)


def hat(open_=False):
    n = int((0.28 if open_ else 0.06) * SR)
    t = np.arange(n) / SR
    x = fft_filter(rng.randn(n).astype(np.float32), lo=7000)
    return (x * np.exp(-t * (14 if open_ else 70))).astype(np.float32)


def clap():
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    x = fft_filter(rng.randn(n).astype(np.float32), lo=900, hi=5000)
    e = np.zeros(n, np.float32)
    for o in (0, 0.011, 0.022):
        e += np.where(t >= o, np.exp(-(t - o) * 90), 0)
    e += np.where(t >= 0.03, np.exp(-(t - 0.03) * 14), 0) * 0.6
    return (x * e).astype(np.float32)


def tick():
    n = int(0.03 * SR)
    t = np.arange(n) / SR
    x = fft_filter(rng.randn(n).astype(np.float32), lo=2500, hi=9000)
    return (x * np.exp(-t * 220)).astype(np.float32)


@lru_cache(maxsize=None)
def bass(note, dur):
    n = int(dur * SR)
    x = saw(midi(note), n, 0.004) * 0.7 + sine(midi(note), n) * 0.6
    fc = 180 + 900 * np.exp(-np.arange(n) / SR * 18)
    x = onepole_lp(onepole_lp(x, fc), fc)
    return (x * env_adsr(n, 0.004, 0.12, 0.6, 0.04)).astype(np.float32)


@lru_cache(maxsize=None)
def _pluck(note, dur, bright):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = saw(midi(note), n, 0.003)
    fc = 300 + 3800 * bright * np.exp(-t * 22)
    x = onepole_lp(onepole_lp(x, fc), fc)
    return (x * np.exp(-t * 9)).astype(np.float32)


def pad(notes, dur, bright=900):
    n = int(dur * SR)
    x = np.zeros(n, np.float32)
    for m in notes:
        x += saw(midi(m), n, 0.006)
    x = fft_filter(x, lo=80, hi=bright)
    return (x * env_adsr(n, 0.6, 0.5, 0.85, 0.9) / len(notes)).astype(np.float32)


def riser(dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.randn(n).astype(np.float32)
    out = np.zeros(n, np.float32)
    seg = 2048
    for i in range(0, n, seg):
        u = i / n
        out[i:i + seg] = fft_filter(x[i:i + seg], lo=400 + 6000 * u ** 2, hi=1500 + 12000 * u ** 2)
    tone = sine(1, n) * 0
    f = 200 * 2 ** (3 * t / dur)
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR).astype(np.float32) * 0.15
    return ((out * 0.8 + tone) * (t / dur) ** 2.2).astype(np.float32)


def whoosh(dur=0.55):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.randn(n).astype(np.float32)
    out = np.zeros(n, np.float32)
    seg = 1024
    for i in range(0, n, seg):
        u = i / n
        c = 600 + 5000 * np.sin(np.pi * u)
        out[i:i + seg] = fft_filter(x[i:i + seg], lo=c * 0.5, hi=c * 1.6)
    return (out * np.sin(np.pi * t / dur) ** 2).astype(np.float32)


def shimmer(notes, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for k, m in enumerate(notes):
        x += sine(midi(m), n) * (0.5 + 0.5 * np.sin(2 * np.pi * (0.3 + 0.07 * k) * t)) ** 2
    return (x * env_adsr(n, 1.2, 0.5, 0.8, 1.5) / len(notes)).astype(np.float32)


def reverb(x, seconds=2.2, mix=0.25, seed=3):
    r = np.random.RandomState(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = r.randn(n).astype(np.float32) * np.exp(-t * 6.9 / seconds)
    ir = fft_filter(ir, lo=200, hi=6000)
    ir /= np.sqrt(np.sum(ir ** 2))
    m = len(x) + n
    L = 1 << int(np.ceil(np.log2(m)))
    y = np.fft.irfft(np.fft.rfft(x, L) * np.fft.rfft(ir, L), L)[:len(x)]
    return x * (1 - mix) + y.astype(np.float32) * mix * 2.5


def pluck(note, dur=0.32, bright=1.0):
    return _pluck(note, dur, round(bright * 20) / 20)


# ----------------------------------------------------------------------------- arrangement
CHORDS = [  # (root midi for bass, chord tones for pad/plucks)
    (45, [57, 60, 64, 67]),   # Am7
    (41, [53, 57, 60, 64]),   # Fmaj7
    (48, [55, 60, 64, 67]),   # C
    (43, [55, 59, 62, 67]),   # G
]


def chord_at(t):
    return CHORDS[int(t // BAR) % 4]


def build():
    drums, bassT, keys, pads, fx = Track(), Track(), Track(), Track(), Track()
    duck = np.ones(N, np.float32)

    def put_kick(t, s=1.0):
        drums.add(kick(s), t, 0.9)
        i = int(t * SR); n = int(0.28 * SR)
        if i < N:
            k = min(n, N - i)
            duck[i:i + k] = np.minimum(duck[i:i + k], 1 - 0.55 * s * np.exp(-np.arange(k) / SR * 9))

    # cold open: typing ticks synced to the characters in sc_type (2.4 chars/frame line 1, 1.2 line 2)
    for c in range(55):
        drums.add(tick(), f2s(6 + c / 2.4), 0.18, pan=rng.uniform(-0.3, 0.3))
    for c in range(9):
        drums.add(tick(), f2s(33 + c / 1.2), 0.18, pan=rng.uniform(-0.3, 0.3))
    drums.add(clap() * 0.5, f2s(44), 0.35)               # the Run press
    fx.add(riser(f2s(60 - 30)), f2s(30), 0.5)
    pads.add(pad([45, 57, 64], 2.2, 500), 0.0, 0.35)

    # section A: cold-open montage, frames 60-360 (2 s - 12 s)
    for cut in (60, 150, 210, 270, 330):
        put_kick(f2s(cut), 1.1)
        fx.add(boom()[:int(0.9 * SR)], f2s(cut), 0.25)
    t = 2.0
    while t < 12.0 - 1e-6:
        b = int(round((t - 2.0) / BEAT))
        if b % 2 == 0 and t not in (5.0, 7.0, 9.0, 11.0):
            put_kick(t, 0.8)
        drums.add(hat(), t + BEAT / 2, 0.22, pan=0.25)
        root, tones = chord_at(t)
        bassT.add(bass(root, BEAT * 0.9), t, 0.5)
        bassT.add(bass(root + 12, BEAT * 0.4), t + BEAT / 2, 0.3)
        t += BEAT
    for k in range(int(10 / (BEAT / 2))):
        tt = 2.0 + k * BEAT / 2
        root, tones = chord_at(tt)
        keys.add(pluck(tones[k % 4] + 12, 0.25, 0.7), tt, 0.16, pan=0.35 * (-1) ** k)
    fx.add(riser(2.0), 10.0, 0.6)

    # title hit at frame 360 (12 s)
    fx.add(boom(), 12.0, 0.8)
    put_kick(12.0, 1.3)
    pads.add(pad([45, 52, 57, 60, 64, 71], 6.5, 1400), 12.0, 0.85)
    pads.add(shimmer([76, 79, 83, 88], 6.0), 12.0, 0.3)

    # section B: features, 18 s - 72 s (frames 540-2160)
    t = 18.0
    while t < 72.0 - 1e-6:
        beat = int(round((t - 18.0) / BEAT))
        root, tones = chord_at(t)
        intensity = 0.8 if t < 62 else 1.0
        put_kick(t, 0.85 * intensity)
        if beat % 4 in (1, 3):
            drums.add(clap(), t, 0.3 * intensity, pan=-0.05)
        drums.add(hat(), t + BEAT / 2, 0.20, pan=0.25)
        drums.add(hat(), t + BEAT / 4, 0.07, pan=-0.25)
        if beat % 8 == 7:
            drums.add(hat(True), t + BEAT / 2, 0.12, pan=0.3)
        bassT.add(bass(root, BEAT * 0.45), t, 0.55)
        bassT.add(bass(root + (12 if beat % 2 else 7), BEAT * 0.4), t + BEAT / 2, 0.35)
        for s in range(4):
            tt = t + s * BEAT / 4
            note = tones[(beat * 4 + s) % 4] + (24 if (beat // 2) % 2 else 12)
            keys.add(pluck(note, 0.22, 0.55 + 0.45 * (t - 18) / 54), tt, 0.10, pan=0.45 * (-1) ** s)
        if beat % 4 == 0:
            pads.add(pad(tones, BAR + 0.4, 700 + 600 * (t > 40)), t, 0.30)
        t += BEAT
    # proof build (62-72 s): counter ticks while the numbers count up, riser into the montage
    for k in range(40):
        drums.add(tick(), 63.3 + k * 0.045, 0.10, pan=rng.uniform(-0.5, 0.5))
    fx.add(riser(4.0), 68.0, 0.55)

    # transitions
    for cut in (540, 1080, 1380, 1680, 2160):
        fx.add(whoosh(0.55), f2s(cut) - 0.3, 0.45, pan=-0.2)
    for cut in (840, 1860):
        fx.add(riser(0.7), f2s(cut) - 0.7, 0.45)
        fx.add(boom()[:int(1.4 * SR)], f2s(cut), 0.45)

    # section C: montage (72-78 s), stabs on every card change
    t = 72.0
    while t < 78.0 - 1e-6:
        root, tones = chord_at(t)
        put_kick(t, 1.0)
        drums.add(hat(), t + BEAT / 4, 0.14, pan=-0.3)
        drums.add(hat(), t + BEAT / 2, 0.22, pan=0.3)
        drums.add(hat(), t + 3 * BEAT / 4, 0.14, pan=-0.3)
        if int(round((t - 72) / BEAT)) % 2 == 1:
            drums.add(clap(), t, 0.32)
        bassT.add(bass(root, BEAT * 0.45), t, 0.55)
        bassT.add(bass(root + 12, BEAT * 0.4), t + BEAT / 2, 0.35)
        t += BEAT
    for s0 in (0, 30, 45, 60, 75, 90, 120, 150):
        tt = f2s(2160 + s0)
        root, tones = chord_at(tt)
        for m in tones:
            keys.add(pluck(m + 12, 0.45, 1.0), tt, 0.09)
    fx.add(riser(2.0), 76.0, 0.5)

    # end card (78 s): impact, resolve, long tail
    fx.add(boom(), 78.0, 0.75)
    put_kick(78.0, 1.2)
    pads.add(pad([45, 52, 57, 59, 64, 71], 10.0, 1100), 78.0, 0.55)
    pads.add(shimmer([69, 76, 81, 83, 88], 9.5), 78.0, 0.2)
    bassT.add(bass(33, 4.0) * np.exp(-np.arange(int(4 * SR)) / SR * 0.8).astype(np.float32), 78.0, 0.45)

    # mix
    duckS = duck
    L = drums.L + bassT.L * duckS + keys.L * (0.4 + 0.6 * duckS) + pads.L * duckS + fx.L
    R = drums.R + bassT.R * duckS + keys.R * (0.4 + 0.6 * duckS) + pads.R * duckS + fx.R
    wetL = reverb(keys.L + pads.L * 0.6 + fx.L * 0.3 + drums.L * 0.08, 2.4, 1.0, seed=3)
    wetR = reverb(keys.R + pads.R * 0.6 + fx.R * 0.3 + drums.R * 0.08, 2.4, 1.0, seed=4)
    L = L + wetL * 0.22; R = R + wetR * 0.22
    # master: gentle fade, soft clip, normalise
    tt = np.arange(N) / SR
    fade = np.clip((DUR - tt) / 4.0, 0, 1) ** 1.5 * np.clip(tt / 0.05, 0, 1)
    L *= fade; R *= fade
    peak = max(np.abs(L).max(), np.abs(R).max())
    L = np.tanh(L / peak * 1.4) / np.tanh(1.4) * 0.89
    R = np.tanh(R / peak * 1.4) / np.tanh(1.4) * 0.89
    return L, R


if __name__ == '__main__':
    L, R = build()
    pcm = (np.stack([L, R], 1) * 32767).astype(np.int16)
    import os
    os.makedirs('out', exist_ok=True)
    with wave.open('out/music.wav', 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print('wrote out/music.wav', pcm.shape)
