"""Frame compositing and finishing in numpy: backgrounds, layer blending, bloom, vignette, grain."""
import numpy as np
from PIL import Image, ImageFilter

W, H = 1920, 1080

# Coffee & sage palette (src/theme.ts PALETTE.dark), as 0..1 floats
def hexc(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)

BASE = hexc('#16130f'); SURFACE = hexc('#1e1913'); RAISED = hexc('#241e16'); BORDER = hexc('#332a1f')
TEXT = hexc('#ede5d8'); MUTED = hexc('#a3937f'); SAGE = hexc('#7fa66b'); SAGE_DEEP = hexc('#567a46')
AMBER = hexc('#d9a05b')

_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_nx = (_xx - W / 2) / (W / 2); _ny = (_yy - H / 2) / (H / 2)
_r2 = _nx ** 2 * 0.75 + _ny ** 2
VIGNETTE = (1.0 - 0.42 * np.clip(_r2 - 0.15, 0, None) ** 1.2)[..., None].astype(np.float32)

_bg_cache = {}


def background(kind='warm', cx=0.5, cy=0.42):
    key = (kind, round(cx, 3), round(cy, 3))
    if key in _bg_cache:
        return _bg_cache[key]
    dx = (_xx / W - cx) * 1.6; dy = _yy / H - cy
    d = np.sqrt(dx ** 2 + dy ** 2)
    if kind == 'warm':
        inner = np.array([0.135, 0.108, 0.080], np.float32); outer = np.array([0.040, 0.032, 0.025], np.float32)
    elif kind == 'black':
        inner = np.array([0.03, 0.025, 0.02], np.float32); outer = np.array([0.0, 0.0, 0.0], np.float32)
    elif kind == 'sage':
        inner = np.array([0.090, 0.110, 0.080], np.float32); outer = np.array([0.030, 0.030, 0.024], np.float32)
    else:
        inner = np.array([0.11, 0.09, 0.07], np.float32); outer = np.array([0.04, 0.035, 0.03], np.float32)
    u = np.clip(d / 0.95, 0, 1)[..., None] ** 1.3
    bg = inner * (1 - u) + outer * u
    if len(_bg_cache) > 24:
        _bg_cache.clear()
    _bg_cache[key] = bg.astype(np.float32)
    return _bg_cache[key]


def over(dst, src_premult, alpha=1.0):
    """dst (H,W,3) float; src premultiplied RGBA (H,W,4)."""
    if alpha <= 0:
        return dst
    a = src_premult[..., 3:4] * alpha
    return dst * (1 - a) + src_premult[..., :3] * alpha


def over_at(dst, src, x, y, alpha=1.0):
    """Composite a small premultiplied RGBA patch at integer pixel (x, y) (top-left), clipped."""
    if alpha <= 0.002:
        return dst
    h, w = src.shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + w), min(H, y0 + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return dst
    s = src[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    a = s[..., 3:4] * alpha
    region = dst[dy0:dy1, dx0:dx1]
    dst[dy0:dy1, dx0:dx1] = region * (1 - a) + s[..., :3] * alpha
    return dst


def _box1(a, r, axis):
    if r < 1:
        return a
    n = a.shape[axis]
    pad = [(0, 0)] * a.ndim; pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode='edge'), axis=axis, dtype=np.float32)
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def blur(img, radius):
    """Approximate Gaussian blur (three box passes per axis) of a float (H,W,C) image."""
    if radius <= 0.3:
        return img
    r = max(1, int(round(radius * 0.85)))
    out = img.astype(np.float32)
    for _ in range(3):
        out = _box1(out, r, 0); out = _box1(out, r, 1)
    return out


def downsample(img, f):
    h, w = img.shape[:2]
    return img.reshape(h // f, f, w // f, f, -1).mean(axis=(1, 3))


def upsample(img, size):
    w, h = size
    sh, sw = img.shape[:2]
    ys = (np.arange(h) + 0.5) * sh / h - 0.5; xs = (np.arange(w) + 0.5) * sw / w - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, sh - 1); x0 = np.clip(np.floor(xs).astype(int), 0, sw - 1)
    y1 = np.minimum(y0 + 1, sh - 1); x1 = np.minimum(x0 + 1, sw - 1)
    fy = np.clip(ys - y0, 0, 1)[:, None, None].astype(np.float32); fx = np.clip(xs - x0, 0, 1)[None, :, None].astype(np.float32)
    top = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    bot = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def bloom(img, threshold=0.62, strength=0.35):
    small = downsample(img, 4)
    lum = small.max(axis=2, keepdims=True)
    bright = small * np.clip((lum - threshold) / (1 - threshold + 1e-3), 0, 1)
    b1 = blur(bright, 3); b2 = blur(downsample(bright, 2), 6)
    b = b1 + upsample(b2, (b1.shape[1], b1.shape[0]))
    return img + upsample(b, (W, H)) * strength


def defocus(img, radius):
    """Cheap lens blur for out-of-focus backgrounds: blur at quarter resolution."""
    if radius < 0.5:
        return img
    f = 4 if radius > 6 else 2
    s = downsample(img, f)
    return upsample(blur(s, radius / f), (W, H))


_rng = np.random.RandomState(7)
_GRAIN = [(_rng.randn(H // 2, W // 2, 1).astype(np.float32)) for _ in range(6)]


def finish(img, t, grain=0.018, vignette=True, bloom_amt=0.32, exposure=1.0, lift=0.0):
    if bloom_amt > 0:
        img = bloom(img, strength=bloom_amt)
    img = img * exposure + lift
    if vignette:
        img = img * VIGNETTE
    # gentle filmic shoulder
    img = img / (1 + 0.18 * np.clip(img - 0.75, 0, None))
    g = _GRAIN[int(t) % len(_GRAIN)]
    g = np.repeat(np.repeat(g, 2, 0), 2, 1)
    img = img + g * grain
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def fade_to(img, color, a):
    if a <= 0:
        return img
    return img * (1 - a) + np.asarray(color, np.float32) * a
