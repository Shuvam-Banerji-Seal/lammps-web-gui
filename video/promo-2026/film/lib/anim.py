"""Timing helpers: easing curves and keyframe interpolation (frame-driven, deterministic)."""
import math
import numpy as np

FPS = 30
BPM = 120
BEAT = FPS * 60 / BPM   # 15 frames
BAR = BEAT * 4          # 60 frames


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def lin(t, t0, t1):
    if t1 == t0:
        return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0))


def ease_out_cubic(x): return 1 - (1 - x) ** 3
def ease_in_cubic(x): return x ** 3
def ease_in_out_cubic(x): return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def ease_out_expo(x): return 1.0 if x >= 1 else 1 - 2 ** (-10 * x)
def ease_in_expo(x): return 0.0 if x <= 0 else 2 ** (10 * x - 10)
def ease_in_out_expo(x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    return 2 ** (20 * x - 10) / 2 if x < 0.5 else (2 - 2 ** (-20 * x + 10)) / 2
def ease_out_quint(x): return 1 - (1 - x) ** 5
def ease_in_out_sine(x): return -(math.cos(math.pi * x) - 1) / 2
def ease_out_back(x, s=1.4):
    x -= 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def spring(x, damping=9.0, freq=2.2):
    """Critically-underdamped spring from 0 to 1 over x in 0..1 (overshoots slightly)."""
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    return 1 - math.exp(-damping * x) * math.cos(freq * math.pi * x * 2) * (1 - x) - 0 * x


def key(t, frames, values, ease=ease_in_out_cubic):
    """Piecewise interpolation of a scalar or vector through (frame, value) keys."""
    if t <= frames[0]:
        return np.asarray(values[0], dtype=np.float64)
    for i in range(len(frames) - 1):
        if t <= frames[i + 1]:
            u = ease(lin(t, frames[i], frames[i + 1]))
            a = np.asarray(values[i], np.float64); b = np.asarray(values[i + 1], np.float64)
            return a + (b - a) * u
    return np.asarray(values[-1], dtype=np.float64)


def smooth_noise(t, seed=0, freq=0.5):
    """Deterministic smooth 1-D noise in -1..1 (sum of sines), for handheld camera drift."""
    r = np.random.RandomState(seed)
    ph = r.rand(4) * 6.283
    fr = np.array([1.0, 1.7, 2.9, 4.3]) * freq
    am = np.array([0.5, 0.25, 0.15, 0.1])
    return float(np.sum(am * np.sin(t / FPS * fr * 6.283 + ph)))


def fmt_int(n):
    return f"{int(round(n)):,}"
