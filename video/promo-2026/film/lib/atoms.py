"""Atom colouring and a cheap ambient-occlusion estimate from local density."""
import numpy as np


def hexc(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


# warm film colour ramp: deep sage-teal -> sage -> cream -> caramel -> terracotta
RAMP = np.array([hexc(c) for c in ['#1d3430', '#3f6b52', '#7fa66b', '#cfd7b0', '#ede5d8', '#e0b070', '#d9a05b', '#c0653d']])

TYPE_COLORS = {
    'sage': hexc('#7fa66b'), 'deep': hexc('#4f7a5a'), 'cream': hexc('#e8dfcf'), 'amber': hexc('#d9a05b'),
    'terracotta': hexc('#c0653d'), 'slate': hexc('#5f7f8c'), 'teal': hexc('#3f8a84'), 'rose': hexc('#c98a7a'),
    'ink': hexc('#3a3129'), 'sand': hexc('#bfa77f'),
}


def ramp(u, ramp=RAMP):
    u = np.clip(np.asarray(u, np.float32), 0, 1) * (len(ramp) - 1)
    i = np.minimum(u.astype(int), len(ramp) - 2)
    f = (u - i)[..., None]
    return ramp[i] * (1 - f) + ramp[i + 1] * f


def _box3(a, r=1):
    for ax in range(3):
        acc = np.zeros_like(a)
        for k in range(-r, r + 1):
            acc += np.roll(a, k, axis=ax)
        a = acc / (2 * r + 1)
    return a


def ambient_occlusion(pos, cell=2.0, strength=0.75, r=1, two_d=False):
    """Per-atom AO factor in 0..1 from a smoothed density grid (denser surroundings -> darker)."""
    if len(pos) == 0:
        return np.ones(0, np.float32)
    lo = pos.min(0) - cell; hi = pos.max(0) + cell
    n = np.maximum(((hi - lo) / cell).astype(int) + 1, 1)
    idx = ((pos - lo) / cell).astype(int)
    idx = np.minimum(idx, n - 1)
    grid = np.zeros(n, np.float32)
    np.add.at(grid, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)
    g = _box3(grid, r)
    if two_d:
        g = _box3(grid, r)
    d = g[idx[:, 0], idx[:, 1], idx[:, 2]]
    ref = np.percentile(d, 95) + 1e-6
    return np.clip(1 - strength * (d / ref) ** 1.3, 0.25, 1).astype(np.float32)


def with_alpha(rgb, ao):
    return np.concatenate([rgb.astype(np.float32), ao[:, None].astype(np.float32)], 1)
