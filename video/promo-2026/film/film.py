"""LAMMPS Web GUI — promo film (2026). Frame-driven: every pixel is a pure function of the frame number.

Run:  LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a python3 film.py --start 0 --end 2640 --out out/seg.mp4
"""
import sys, os, math, argparse, subprocess, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'lib'))
import numpy as np
from PIL import Image

from anim import (FPS, BEAT, BAR, clamp, lin, key, ease_out_cubic, ease_in_cubic, ease_in_out_cubic, ease_out_expo,
                  ease_in_expo, ease_in_out_expo, ease_out_quint, ease_in_out_sine, ease_out_back, smooth_noise, fmt_int)
from gfx import Gfx, perspective, look_at, orbit_eye, model_matrix, W, H
import post
from post import TEXT, MUTED, SAGE, AMBER, BASE
import text as T
import sims
from atoms import ramp, with_alpha, ambient_occlusion, hexc, TYPE_COLORS as TC

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('PROMO_REPO', os.path.abspath(os.path.join(HERE, '..', '..', '..')))
SHOTS = os.environ.get('PROMO_SHOTS', os.path.join(REPO, 'docs', 'screenshots'))
CREAM = np.array([0.93, 0.90, 0.85], np.float32)
SUB = (0.80, 0.76, 0.70)


def shifted(proj, sx=0.0, sy=0.0):
    """Lens shift: move the image by (sx, sy) in NDC without changing the perspective."""
    m = proj.copy(); m[0, 2] = -sx; m[1, 2] = -sy
    return m


BLOOM = {'notebook': 0.10, 'builder': 0.10, 'viewer': 0.10, 'compiler': 0.10, 'montage': 0.10}

# ----------------------------------------------------------------------------- timeline (frames @ 30 fps, 120 BPM)
SCENES = [
    ('type',      0,    60),
    ('pour',      60,   150),
    ('crack',     150,  210),
    ('shear',     210,  270),
    ('peptide',   270,  330),
    ('micelle',   330,  360),
    ('title',     360,  540),
    ('notebook',  540,  840),
    ('hardware',  840,  1080),
    ('builder',   1080, 1380),
    ('viewer',    1380, 1680),
    ('compiler',  1680, 1860),
    ('proof',     1860, 2160),
    ('montage',   2160, 2340),
    ('end',       2340, 2640),
]
TOTAL = 2640
# transitions: (frame of the cut, kind, half-length in frames)
TRANSITIONS = {360: ('flash', 6), 540: ('whip', 8), 840: ('zoom', 8), 1080: ('whip', 8), 1380: ('whip', 8),
               1680: ('whip', 8), 1860: ('zoom', 8), 2160: ('whip', 6), 2340: ('fade', 12)}
HARD_CUTS = {60, 150, 210, 270, 330}


class Ctx:
    def __init__(self):
        self.g = Gfx()
        self.cards = {}
        self.sim = {}
        self.thermo = json.load(open(os.path.join(sims.SIMS, 'melt2', 'out', 'thermo.json')))

    def simstate(self, name):
        if name not in self.sim:
            self.sim[name] = getattr(sims, name)()[0]
        return self.sim[name]

    # screenshot cards: rounded corners, hairline border; returns (texture, aspect)
    def card(self, name, radius=22, border=(0.20, 0.17, 0.13)):
        if name in self.cards:
            return self.cards[name]
        if name == 'MCP':
            rgba = mcp_card_rgba()
            tex = self.g.texture(name, rgba)
            self.cards[name] = (tex, rgba.shape[1] / rgba.shape[0])
            return self.cards[name]
        im = Image.open(f'{SHOTS}/{name}.png').convert('RGB')
        w, h = im.size
        ss = 3
        from PIL import ImageDraw
        m = Image.new('L', (w * ss, h * ss), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius * ss, fill=255)
        m = m.resize((w, h), Image.LANCZOS)
        b = Image.new('L', (w * ss, h * ss), 0)
        ImageDraw.Draw(b).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius * ss, outline=255, width=3 * ss)
        b = np.asarray(b.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255
        rgb = np.asarray(im, np.float32) / 255 * 0.88
        rgb = rgb * (1 - b) + np.asarray(border, np.float32) * b
        rgba = np.concatenate([rgb, np.asarray(m, np.float32)[..., None] / 255], -1)
        rgba8 = (rgba * 255 + 0.5).astype(np.uint8)
        tex = self.g.texture(name, rgba8)
        self.cards[name] = (tex, w / h)
        return self.cards[name]

    def shadow(self):
        if 'shadow' not in self.cards:
            w, h, pad = 400, 260, 60
            a = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
            a[pad:pad + h, pad:pad + w] = 1
            a = post.blur(a[..., None], 22)[..., 0]
            rgba = np.zeros(a.shape + (4,), np.uint8); rgba[..., 3] = (np.clip(a, 0, 1) * 255).astype(np.uint8)
            self.cards['shadow'] = (self.g.texture('shadow', rgba), (w + 2 * pad) / (h + 2 * pad), (w + 2 * pad) / w)
        return self.cards['shadow']


# ----------------------------------------------------------------------------- drawing helpers
def atoms_frame(C, P, R, Col, eye, tgt, fov=30, fog=(1e4, 2e4), bg='warm', up=(0, 1, 0), spec=0.55, rscale=1.0,
                defocus=0.0, dim=1.0, bgc=(0.5, 0.42), shift=0.0):
    g = C.g
    proj = shifted(perspective(fov, W / H, 0.5, 2000), shift, 0)
    view = look_at(eye, tgt, up)
    g.begin()
    g.spheres(P, R, Col, view, proj, fog_near=fog[0], fog_far=fog[1], spec=spec, rscale=rscale,
              fog=tuple(post.background(bg)[H // 2, W // 2]))
    img = g.end()
    out = post.over(post.background(bg, *bgc).copy(), img)
    if defocus > 0:
        out = post.defocus(out, defocus)
    if dim != 1.0:
        out = out * dim
    return out


def card3d(C, out_layers, name, pos, width, rot, view, proj, opacity=1.0, sheen=-5, sheen_amt=0.0, shadow=True):
    tex, asp = C.card(name)
    g = C.g
    if shadow:
        st, sasp, sgrow = C.shadow()
        m = model_matrix((pos[0] + 0.25, pos[1] - 0.45, pos[2] - 0.05), (width * sgrow * 1.02, width / asp * sgrow * 1.05),
                         rot)
        g.card(st, m, view, proj, opacity=0.75 * opacity, depth=False)
    m = model_matrix(pos, (width, width / asp), rot)
    g.card(tex, m, view, proj, opacity=opacity, sheen=sheen, sheen_amt=sheen_amt)
    return m


def project(pt, mvp):
    p = mvp @ np.array([pt[0], pt[1], pt[2], 1.0])
    p = p[:3] / p[3]
    return ((p[0] + 1) / 2 * W, (1 - p[1]) / 2 * H)


def card_point(asp, width, px, py, imgw=1600, imgh=1000):
    return ((px / imgw - 0.5) * width, (0.5 - py / imgh) * width / asp, 0.0)


def card_world(m, asp, width, px, py, imgw=1600, imgh=1000):
    """World position of pixel (px, py) of a card placed with model matrix m (unit quad scaled)."""
    lx, ly = px / imgw - 0.5, 0.5 - py / imgh
    p = m @ np.array([lx, ly, 0.0, 1.0])
    return p[:3]


def put_text(img, s, x, y, *, font='display-bold', size=64, color=CREAM, alpha=1.0, anchor='l', tracking=0.0, blur=0.0,
             shadow=None):
    patch, pad = T.text(s, font, size, tuple(color), tracking, blur)
    w = patch.shape[1] - 2 * pad
    if anchor == 'c':
        x = x - w / 2
    elif anchor == 'r':
        x = x - w
    asc = T.font(font, size).getmetrics()[0]
    if shadow is None:
        shadow = size >= 28 and sum(color) > 1.5
    if shadow:
        sp, spad = T.text(s, font, size, (0.0, 0.0, 0.0), tracking, round(size * 0.10 + 2))
        post.over_at(img, sp, x - spad + size * 0.02, y - spad - asc + size * 0.04, alpha * 0.65)
    return post.over_at(img, patch, x - pad, y - pad - asc, alpha)


def words(img, s, x, y, lf, t_in, *, font='display-bold', size=76, color=CREAM, stagger=3, dur=14, rise=34,
          t_out=None, out_dur=10, anchor='l', tracking=0.0):
    """Kinetic headline: words rise and sharpen in, staggered; optional exit."""
    ws = s.split(' ')
    space = T.font(font, size).getlength(' ') + tracking * size
    widths = [T.size_of(wd, font, size, tracking)[0] for wd in ws]
    total = sum(widths) + space * (len(ws) - 1)
    x0 = x - total / 2 if anchor == 'c' else (x - total if anchor == 'r' else x)
    cx = x0
    for i, wd in enumerate(ws):
        u = lin(lf, t_in + i * stagger, t_in + i * stagger + dur)
        e = ease_out_expo(u)
        a = e
        dy = (1 - e) * rise
        bl = (1 - ease_out_cubic(u)) * 6
        if t_out is not None:
            v = lin(lf, t_out + i * 2, t_out + i * 2 + out_dur)
            a *= 1 - ease_in_cubic(v)
            dy -= ease_in_cubic(v) * rise * 0.6
            bl += ease_in_cubic(v) * 5
        if a > 0.003:
            put_text(img, wd, cx, y + dy, font=font, size=size, color=color, alpha=a, tracking=tracking,
                     blur=round(bl * 2) / 2)
        cx += widths[i] + space
    return img


def kicker(img, s, x, y, lf, t_in, t_out=None, color=SAGE, size=22, anchor='l'):
    u = ease_out_cubic(lin(lf, t_in, t_in + 16))
    a = u
    if t_out is not None:
        a *= 1 - lin(lf, t_out, t_out + 10)
    n = int(round(len(s) * u))
    if a > 0.003 and n > 0:
        put_text(img, s[:n], x, y, font='mono-bold', size=size, color=color, alpha=a, tracking=0.22, anchor=anchor)
    # accent rule
    if anchor == 'l' and a > 0.003:
        ln = int(46 * u)
        img[int(y) + 14:int(y) + 17, int(x):int(x) + ln] = img[int(y) + 14:int(y) + 17, int(x):int(x) + ln] * (1 - a) + SAGE * a
    return img


def fade_text(img, s, x, y, lf, t_in, t_out=None, dur=12, **kw):
    a = ease_out_cubic(lin(lf, t_in, t_in + dur))
    if t_out is not None:
        a *= 1 - ease_in_cubic(lin(lf, t_out, t_out + 10))
    dy = (1 - a) * 12
    if a > 0.003:
        put_text(img, s, x, y + dy, alpha=a, **kw)
    return img


def scrim(img, side='bl', strength=0.75):
    """Darken a corner/edge so overlaid type reads on busy footage."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if side == 'bl':
        d = np.clip(1 - ((xx / W) * 0.9 + (1 - yy / H) * 1.1) / 1.15, 0, 1)
    elif side == 'l':
        d = np.clip(1 - xx / (W * 0.62), 0, 1)
    elif side == 'b':
        d = np.clip((yy / H - 0.45) / 0.55, 0, 1)
    else:
        d = np.zeros_like(xx)
    return img * (1 - strength * d[..., None] ** 1.4)


_scrims = {}


def scrim_c(img, side, strength=0.75):
    k = (side, strength)
    if k not in _scrims:
        _scrims[k] = scrim(np.ones((H, W, 3), np.float32), side, strength)
    return img * _scrims[k]


def caption(img, s, lf, t_in, t_out):
    """Small mono caption bottom-left naming the simulation shown."""
    a = ease_out_cubic(lin(lf, t_in, t_in + 10)) * (1 - lin(lf, t_out - 8, t_out))
    if a > 0.003:
        img[H - 92:H - 89, 96:96 + 28] = img[H - 92:H - 89, 96:96 + 28] * (1 - a) + AMBER * a
        put_text(img, s, 136, H - 82, font='mono', size=20, color=(0.82, 0.78, 0.72), alpha=a, tracking=0.04)
    return img


# ----------------------------------------------------------------------------- scenes
def sc_type(C, lf):
    """A notebook cell: the pour input is typed, Run is pressed, and we dive into the atoms."""
    img = post.background('black', 0.5, 0.5).copy()
    l1 = 'fix ins all pour 8000 1 300719 vol 0.13 50 region slab'
    l2 = 'run 50000'
    n1 = int(clamp((lf - 6) * 2.4, 0, len(l1)))
    n2 = int(clamp((lf - 33) * 1.2, 0, len(l2)))
    zoom = ease_in_expo(lin(lf, 46, 60))
    a = ease_out_cubic(lin(lf, 0, 10)) * (1 - zoom)
    pw, ph, fs, lh = 1560, 250, 34, 60
    panel = T.rounded_rect(pw, ph, 18, fill=(0.105, 0.09, 0.072), border=(0.24, 0.20, 0.15))
    x0, y0 = W / 2 - pw / 2, H / 2 - ph / 2
    tx = x0 + 160
    if a > 0.003:
        post.over_at(img, panel, x0, y0, a)
        put_text(img, 'In [1]', x0 + 34, y0 + 74, font='mono', size=26, color=MUTED, alpha=a)
        put_text(img, l1[:n1], tx, y0 + 74, font='mono', size=fs, color=CREAM, alpha=a, shadow=False)
        put_text(img, l2[:n2], tx, y0 + 74 + lh, font='mono', size=fs, color=CREAM, alpha=a, shadow=False)
        if n1 >= 3:
            put_text(img, 'fix', tx, y0 + 74, font='mono', size=fs, color=SAGE, alpha=a, shadow=False)
        if n2 >= 3:
            put_text(img, 'run', tx, y0 + 74 + lh, font='mono', size=fs, color=SAGE, alpha=a, shadow=False)
        if (lf // 8) % 2 == 0 and lf < 46:
            line = 0 if lf < 33 else 1
            cx = tx + T.font('mono', fs).getlength((l1[:n1] if line == 0 else l2[:n2]))
            cy = y0 + 42 + line * lh
            img[int(cy):int(cy) + 40, int(cx) + 3:int(cx) + 7] = CREAM
        press = lin(lf, 42, 48)
        glow = math.sin(math.pi * press)
        bw, bh = 150, 54
        btn = T.rounded_rect(bw, bh, 12, fill=SAGE * (0.55 + 0.45 * glow) + 0.05 * glow)
        bx, by = x0 + pw - bw - 30, y0 + ph - bh - 26
        post.over_at(img, btn, bx, by, a)
        put_text(img, '▶ Run', bx + bw / 2, by + 37, font='semibold', size=26, color=(0.08, 0.07, 0.05), alpha=a,
                 anchor='c', shadow=False)
    if zoom > 0:
        img = zoom_img(img, 1 + zoom * 2.2) * (1 - zoom)
    return img


def sc_pour(C, lf):
    st = C.simstate('pour')
    u = 0.10 + 0.50 * ease_in_out_sine(lf / 90)
    P, R, Col = st(u)
    t = ease_in_out_cubic(lin(lf, 0, 90))
    tgt = np.array([0.0, 5.0 + 2.0 * (1 - t), 0.0])
    eye = orbit_eye(tgt, 40 - 8 * t, 10 + 30 * t, 4 + 18 * t)
    eye = eye + np.array([smooth_noise(lf, 1) * 0.3, smooth_noise(lf, 2) * 0.2, 0])
    img = atoms_frame(C, P, R, Col, eye, tgt, fov=34, fog=(30, 75))
    img = scrim_c(img, 'bl', 0.7)
    words(img, 'Molecular dynamics.', 120, 860, lf, 8, size=92, t_out=78)
    caption(img, 'GRANULAR POUR  ·  fix pour  ·  gran/hooke/history', lf, 12, 90)
    return img


def sc_crack(C, lf):
    st = C.simstate('crack')
    u = 0.40 + 0.55 * (lf / 60)
    P, R, Col = st(u)
    t = ease_in_out_sine(lf / 60)
    tgt = np.array([62.0, 42.0, 0.0])
    eye = orbit_eye(tgt, 122 - 14 * t, -16 + 10 * t, -18 + 6 * t)
    img = atoms_frame(C, P, R, Col, eye, tgt, fov=32, fog=(110, 240))
    img = scrim_c(img, 'bl', 0.7)
    words(img, 'In your browser.', 120, 860, lf, 2, size=92, t_out=50)
    caption(img, 'CRACK IN A LENNARD-JONES SOLID  ·  8,141 atoms', lf, 4, 60)
    return img


def sc_shear(C, lf):
    st = C.simstate('shear')
    u = 0.25 + 0.75 * (lf / 60)
    P, R, Col = st(u)
    t = ease_in_out_sine(lf / 60)
    tgt = np.array([30.0 + 10 * t, 17.0, 5.0])
    eye = orbit_eye(tgt, 88 - 8 * t, 26 - 16 * t, 14)
    img = atoms_frame(C, P, R, Col, eye, tgt, fov=34, fog=(70, 150))
    img = scrim_c(img, 'bl', 0.7)
    words(img, 'On your own hardware.', 120, 860, lf, 2, size=92, t_out=50)
    caption(img, 'NICKEL UNDER SHEAR  ·  pair_style eam  ·  1,912 atoms', lf, 4, 60)
    return img


def sc_peptide(C, lf):
    st = C.simstate('peptide')
    u = lf / 60
    P, R, Col, water = st(u)
    pep = P[:len(water)][~water]
    tgt = pep.mean(0)
    t = ease_in_out_sine(lf / 60)
    eye = orbit_eye(tgt, 27 - 4 * t, 20 + 40 * t, 14)
    img = atoms_frame(C, P, R, Col, eye, tgt, fov=36, fog=(18, 42))
    img = scrim_c(img, 'bl', 0.7)
    words(img, 'True to LAMMPS.', 120, 860, lf, 2, size=92, t_out=50)
    caption(img, 'SOLVATED PEPTIDE  ·  CHARMM  ·  PPPM  ·  SHAKE  ·  2,004 atoms', lf, 4, 60)
    return img


def sc_micelle(C, lf):
    st = C.simstate('micelle')
    u = 0.55 + 0.45 * (lf / 30)
    P, R, Col = st(u)
    t = ease_in_expo(lin(lf, 0, 30))
    tgt = np.array([18.0, 18.0, 0.0])
    ang = math.radians(-25 * t)
    up = (math.sin(ang), math.cos(ang), 0)
    eye = tgt + np.array([0, 0, 30 + 70 * t])
    img = atoms_frame(C, P, R, Col, eye, tgt, fov=40, up=up, bg='black')
    caption(img, 'SURFACTANTS FORMING MICELLES  ·  2d  ·  1,200 atoms', lf, 0, 30)
    return img


def sc_title(C, lf):
    st = C.simstate('melt')
    p, v, box = st(0.25 + 0.5 * lf / 180)
    c = box.mean(1)
    col = with_alpha(ramp(0.2 + np.clip(v / 4.5, 0, 1) * 0.75), ambient_occlusion(p, 2.0))
    eye = orbit_eye(c, 70, 30 + lf * 0.12, 22)
    img = atoms_frame(C, p, np.full(len(p), 0.5, np.float32), col, eye, c, fov=34, fog=(55, 110),
                      defocus=12 - 4 * ease_out_cubic(lin(lf, 0, 60)), dim=0.38)
    title = 'LAMMPS Web GUI'
    size = 150
    f = T.font('display-bold', size)
    tr = 0.06 * (1 - ease_out_expo(lin(lf, 4, 60))) - 0.012
    widths = [f.getlength(ch) + tr * size for ch in title]
    total = sum(widths) - tr * size
    x = W / 2 - total / 2
    ex = ease_in_cubic(lin(lf, 160, 180))
    for i, ch in enumerate(title):
        u = ease_out_expo(lin(lf, 6 + i * 1.6, 26 + i * 1.6))
        if ch != ' ' and u > 0.003:
            put_text(img, ch, x, 560 + (1 - u) * 60 - ex * 40, font='display-bold', size=size, color=CREAM,
                     alpha=u * (1 - ex), blur=round((1 - u) * 8 * 2) / 2)
        x += widths[i]
    # sage rule
    ru = ease_in_out_expo(lin(lf, 40, 70)) * (1 - ex)
    if ru > 0:
        ln = int(560 * ru)
        img[600:603, W // 2 - ln // 2:W // 2 + ln // 2] = SAGE
    words(img, 'Molecular dynamics in your browser. True to LAMMPS.', W / 2, 668, lf, 52, font='display-light',
          size=44, anchor='c', stagger=2, rise=20, t_out=150)
    kicker(img, 'NO INSTALL  ·  NO ACCOUNT  ·  NOTHING UPLOADED', W / 2, 760, lf, 84, t_out=150, color=AMBER,
           size=20, anchor='c')
    return img


def sc_notebook(C, lf):
    g = C.g
    img = post.background('warm', 0.62, 0.45).copy()
    wdt = 12.0
    asp = C.card('notebook-run')[1]
    ry = float(key(lf, [0, 150, 300], [-10, -3, 4], ease_in_out_sine))
    m = model_matrix((0, 0, 0), (wdt, wdt / asp), (0, ry, 0))
    view_pt = card_world(m, asp, wdt, 1265, 300)
    push = ease_in_out_cubic(lin(lf, 140, 200))
    sx = 0.42 * (1 - push)
    eyeA = key(lf, [0, 150], [(-3.5, 1.8, 24.0), (1.0, 0.6, 21.0)], ease_out_cubic)
    eyeB = view_pt + np.array([-1.2, 0.3, 6.0]) + np.array([0.6, 0, 0.8]) * lin(lf, 200, 300)
    eye = eyeA * (1 - push) + eyeB * push
    tgt = np.zeros(3) * (1 - push) + view_pt * push
    eye = eye + np.array([smooth_noise(lf, 3) * 0.08, smooth_noise(lf, 4) * 0.05, 0])
    view = look_at(eye, tgt)
    proj = shifted(perspective(30, W / H, 0.1, 200), sx, 0)
    g.begin()
    card3d(C, None, 'notebook-run', (0, 0, 0), wdt, (0, ry, 0), view, proj, sheen=-0.5 + 2.4 * lin(lf, 10, 120),
           sheen_amt=0.10)
    if lf > 210:
        u = ease_out_expo(lin(lf, 212, 250))
        mp = view_pt + np.array([1.9 + (1 - u) * 5, -0.7, 2.2])
        card3d(C, None, 'notebook-monitor', mp, 1.9, (0, -20 - (1 - u) * 40, 0), view, proj, opacity=u)
    layer = g.end()
    img = post.over(img, layer)
    if lf > 165:
        img = scrim_c(img, 'l', 0.55 * ease_out_cubic(lin(lf, 165, 185)))
        img = thermo_chart(img, C.thermo, lf - 165, x=110, y=330, w=760, h=330, life=135)
    kicker(img, '01  MD NOTEBOOK', 120, 330, lf, 6, t_out=140)
    words(img, 'Type LAMMPS.', 120, 440, lf, 10, size=84, t_out=140)
    words(img, 'Press Run.', 120, 535, lf, 18, size=84, t_out=140, color=(0.70, 0.86, 0.62))
    fade_text(img, 'The engine steps the atoms in your tab,', 122, 620, lf, 30, t_out=140, font='regular', size=32,
              color=SUB)
    fade_text(img, 'with thermo, live charts and a 3D view.', 122, 664, lf, 34, t_out=140, font='regular', size=32,
              color=SUB)
    return img


def thermo_chart(img, rows, lf, x, y, w, h, life=95):
    """A glass panel drawing temperature and potential energy from the engine's thermo rows."""
    a = ease_out_cubic(lin(lf, 0, 14)) * (1 - lin(lf, life - 12, life))
    if a < 0.003:
        return img
    panel = T.rounded_rect(w, h, 16, fill=(0.07, 0.06, 0.05), alpha=0.86, border=(0.25, 0.21, 0.16))
    post.over_at(img, panel, x, y, a)
    put_text(img, 'LIVE THERMO  ·  examples/melt, 4,000 atoms', x + 26, y + 40, font='mono-bold', size=18, color=SAGE,
             alpha=a, tracking=0.1)
    rows = rows[:41]
    n = len(rows)
    prog = ease_in_out_cubic(lin(lf, 6, 70))
    k = max(2, int(n * prog))
    temp = np.array([r['temp'] for r in rows]); pe = np.array([r['pe'] for r in rows])
    px0, py0, pw, ph = x + 26, y + 70, w - 52, h - 110
    for series, col, lo, hi in [(temp, AMBER, 1.4, 3.1), (pe, SAGE, -6.9, -4.6)]:
        xs = px0 + np.arange(k) / (n - 1) * pw
        ys = py0 + ph - (series[:k] - lo) / (hi - lo) * ph
        # thick polyline by stamping dots
        for i in range(k - 1):
            seg = max(2, int(abs(xs[i + 1] - xs[i]) + abs(ys[i + 1] - ys[i])))
            tt = np.linspace(0, 1, seg)
            sx = (xs[i] + (xs[i + 1] - xs[i]) * tt).astype(int); sy = (ys[i] + (ys[i + 1] - ys[i]) * tt).astype(int)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy = np.clip(sy + dy, 0, H - 1); xx = np.clip(sx + dx, 0, W - 1)
                    img[yy, xx] = img[yy, xx] * (1 - a) + col * a
    r = rows[k - 1]
    put_text(img, f"step {r['step']:>4}   temp {r['temp']:.4f}   pe {r['pe']:.4f}", x + 26, y + h - 20,
             font='mono', size=20, color=(0.85, 0.81, 0.75), alpha=a)
    put_text(img, 'temp', x + w - 150, y + h - 20, font='mono-bold', size=20, color=AMBER, alpha=a)
    put_text(img, 'pe', x + w - 70, y + h - 20, font='mono-bold', size=20, color=SAGE, alpha=a)
    return img


THREAD_COLS = np.array([hexc(c) for c in ['#7fa66b', '#d9a05b', '#c0653d', '#5f7f8c', '#e8dfcf', '#3f8a84', '#c98a7a',
                                           '#bfa77f']], np.float32)


def sc_hardware(C, lf):
    st = C.simstate('melt')
    p, v, box = st(0.2 + 0.6 * lf / 240)
    c = box.mean(1)
    L = box[:, 1] - box[:, 0]
    slab = np.minimum(((p[:, 0] - box[0, 0]) / L[0] * 8).astype(int), 7)
    split = ease_in_out_cubic(lin(lf, 40, 90)) * (1 - ease_in_out_cubic(lin(lf, 140, 175)))
    pp = p.copy()
    pp[:, 0] += (slab - 3.5) * 2.6 * split
    speed = ramp(0.2 + np.clip(v / 4.5, 0, 1) * 0.75)
    tc = THREAD_COLS[slab]
    m1 = ease_in_out_cubic(lin(lf, 30, 60)) * (1 - ease_in_out_cubic(lin(lf, 140, 170)))
    gpu = ease_in_out_cubic(lin(lf, 150, 185))
    glow = SAGE * 1.25 + 0.15
    rgb = speed * (1 - m1) + tc * m1
    rgb = rgb * (1 - gpu) + (speed * 0.35 + glow * 0.75) * gpu
    col = with_alpha(rgb, ambient_occlusion(pp, 2.0, 0.6))
    eye = orbit_eye(c, 78 + 10 * split, -30 + lf * 0.18, 24)
    img = atoms_frame(C, pp, np.full(len(pp), 0.5, np.float32), col, eye, c, fov=34,
                      fog=(60, 125), bgc=(0.70, 0.45), shift=0.40)
    img = scrim_c(img, 'l', 0.85)
    kicker(img, '02  YOUR HARDWARE', 120, 250, lf, 4, t_out=226)
    words(img, 'Every core.', 120, 350, lf, 8, size=88, t_out=226)
    words(img, 'And your GPU.', 120, 450, lf, 150, size=88, t_out=226, color=(0.70, 0.86, 0.62))
    fade_text(img, '8 worker threads share one copy of the atoms.', 122, 540, lf, 46, t_out=140, font='regular',
              size=30, color=(0.82, 0.78, 0.72))
    fade_text(img, 'WebGPU compute shaders run the forces where the browser has them.', 122, 540, lf, 160, t_out=226,
              font='regular', size=30, color=(0.82, 0.78, 0.72))
    # measured numbers (README: Chromium, 24-core Xeon, NVIDIA A100)
    stat(img, '42.6 → 8.9 ms', 'per force step, 16,384 atoms, 1 → 8 threads', 122, 690, lf, 70, 226)
    stat(img, '~750 steps/s', 'live run of 55,296 atoms on the GPU', 122, 820, lf, 175, 226)
    fade_text(img, 'Measured in Chromium on a 24-core Xeon with an NVIDIA A100.', 122, 940, lf, 180, t_out=226,
              font='regular', size=20, color=(0.62, 0.57, 0.50))
    return img


def stat(img, big, small, x, y, lf, t_in, t_out):
    a = ease_out_expo(lin(lf, t_in, t_in + 18)) * (1 - ease_in_cubic(lin(lf, t_out, t_out + 10)))
    if a < 0.003:
        return img
    put_text(img, big, x, y + (1 - a) * 18, font='display-semibold', size=64, color=AMBER, alpha=a)
    put_text(img, small, x + 2, y + 44 + (1 - a) * 18, font='regular', size=24, color=(0.80, 0.76, 0.70), alpha=a)
    return img


def callout(img, x, y, label, lf, t_in, t_out, dx=60, dy=-70, color=AMBER):
    """A pin on a point of a card with a leader line and a label chip."""
    a = ease_out_cubic(lin(lf, t_in, t_in + 12)) * (1 - lin(lf, t_out, t_out + 8))
    if a < 0.003:
        return img
    # pin
    r = 9
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disk = (xx ** 2 + yy ** 2 <= r * r)
    ring = disk & (xx ** 2 + yy ** 2 >= (r - 3) ** 2)
    xi, yi = int(x), int(y)
    if 0 < xi - r and xi + r < W and 0 < yi - r and yi + r < H:
        reg = img[yi - r:yi + r + 1, xi - r:xi + r + 1]
        reg[ring] = reg[ring] * (1 - a) + color * a
        img[yi - r:yi + r + 1, xi - r:xi + r + 1] = reg
    # leader
    grow = ease_out_cubic(lin(lf, t_in + 4, t_in + 16))
    ex, ey = x + dx * grow, y + dy * grow
    n = int(max(abs(ex - x), abs(ey - y))) + 1
    lx = np.linspace(x, ex, n).astype(int); ly = np.linspace(y, ey, n).astype(int)
    ok = (lx >= 0) & (lx < W - 1) & (ly >= 0) & (ly < H - 1)
    for o in (0, 1):
        img[ly[ok] + o, lx[ok]] = img[ly[ok] + o, lx[ok]] * (1 - a) + color * a
    # chip
    if grow > 0.6:
        fa = a * lin(grow, 0.6, 1.0)
        tw, th = T.size_of(label, 'semibold', 26)
        chip = T.rounded_rect(int(tw + 36), 48, 24, fill=(0.09, 0.075, 0.06), alpha=0.92, border=color, border_w=2)
        cx = ex if dx >= 0 else ex - chip.shape[1]
        post.over_at(img, chip, cx, ey - 24, fa)
        put_text(img, label, cx + 18, ey + 9, font='semibold', size=26, color=CREAM, alpha=fa)
    return img


def sc_builder(C, lf):
    g = C.g
    img = post.background('warm', 0.62, 0.45).copy()
    wdt = 12.0
    asp = C.card('flowchart-branching')[1]
    eye = key(lf, [0, 300], [(-4.0, 2.2, 23.0), (1.5, 0.2, 20.0)], ease_in_out_sine)
    view = look_at(eye, (0.3, 0.0, 0))
    proj = shifted(perspective(30, W / H, 0.1, 200), 0.42, 0)
    ry = float(key(lf, [0, 300], [-12, 2], ease_in_out_sine))
    g.begin()
    m = card3d(C, None, 'flowchart-branching', (0, 0, 0), wdt, (0, ry, 0), view, proj,
               sheen=-0.5 + 2.4 * lin(lf, 10, 100), sheen_amt=0.08)
    m2 = None
    if lf > 150:
        u = ease_out_expo(lin(lf, 150, 195))
        m2 = card3d(C, None, 'script-check', (3.0 + (1 - u) * 9, -1.5, 2.4 + (1 - u) * 2), 8.0,
                    (0, -14 - (1 - u) * 40, 0), view, proj, opacity=min(1, u * 1.5))
    layer = g.end()
    img = post.over(img, layer)
    mvp = proj @ view
    p_cmds = project(card_world(m, asp, wdt, 200, 300), mvp)
    p_fork = project(card_world(m, asp, wdt, 640, 806), mvp)
    callout(img, *p_cmds, '200+ LAMMPS commands', lf, 30, 140, dx=70, dy=-80)
    callout(img, *p_fork, 'Branch an idea, then promote it', lf, 75, 150, dx=110, dy=80, color=SAGE)
    if m2 is not None:
        p_err = project(card_world(m2, asp, 8.0, 760, 294), mvp)
        callout(img, *p_err, 'Every rule cites docs.lammps.org', lf, 205, 290, dx=-60, dy=-110)
    kicker(img, '03  SCRIPT BUILDER', 120, 330, lf, 6, t_out=286)
    words(img, 'Build input', 120, 440, lf, 10, size=84, t_out=286)
    words(img, 'as a flowchart.', 120, 535, lf, 16, size=84, t_out=286)
    fade_text(img, 'Import any in.* script.', 122, 620, lf, 28, t_out=286, font='regular', size=32, color=SUB)
    fade_text(img, 'Check it against the manual', 122, 664, lf, 160, t_out=286, font='regular', size=32, color=SUB)
    fade_text(img, 'before you run.', 122, 708, lf, 164, t_out=286, font='regular', size=32, color=SUB)
    return img


FORMATS = ['data', 'dump', 'dump yaml', 'dump cfg', 'XYZ', 'PDB', 'CIF']


VIEW_CARDS = [('viewer-c60', 0, 105), ('viewer-dump-playback', 95, 205), ('analysis-desktop', 195, 300)]


def sc_viewer(C, lf):
    g = C.g
    img = post.background('warm', 0.62, 0.45).copy()
    proj = shifted(perspective(30, W / H, 0.1, 300), 0.42, 0)
    eye = np.array([0.5 * smooth_noise(lf, 5), 1.0, 22.0])
    view = look_at(eye, (0, 0, 0))
    g.begin()
    for name, t0, t1 in VIEW_CARDS:
        if not (t0 <= lf < t1):
            continue
        uin = ease_out_cubic(lin(lf, t0, t0 + 24)) if t0 > 0 else 1.0
        uout = ease_in_cubic(lin(lf, t1 - 14, t1)) if t1 < 300 else 0.0
        x = (1 - uin) * 9 - uout * 9
        z = -(1 - uin) * 4 - uout * 4
        ry = -55 * (1 - uin) + 55 * uout + float(key(lf, [t0, t1], [-6, 4]))
        card3d(C, None, name, (x, 0.2, z), 12.0, (0, ry, 0), view, proj, opacity=min(uin * 1.4, 1) * (1 - uout),
               sheen=-0.4 + 2.0 * lin(lf, t0 + 6, t0 + 80), sheen_amt=0.07)
    layer = g.end()
    img = post.over(img, layer)
    kicker(img, '04  STRUCTURE VIEWER', 120, 250, lf, 6, t_out=286)
    words(img, 'Open it. Play it.', 120, 360, lf, 10, size=82, t_out=286)
    words(img, 'Measure it.', 120, 455, lf, 22, size=82, t_out=286, color=(0.70, 0.86, 0.62))
    fade_text(img, 'Ten representations, trajectories,', 122, 540, lf, 34, t_out=286, font='regular', size=32,
              color=SUB)
    fade_text(img, 'RDF and MSD, video export.', 122, 584, lf, 38, t_out=286, font='regular', size=32, color=SUB)
    rows = [FORMATS[:4], FORMATS[4:]]
    k = 0
    for r, row in enumerate(rows):
        x = 122
        for fm in row:
            u = ease_out_back(lin(lf, 60 + k * 5, 76 + k * 5)) if lf < 286 else 1 - lin(lf, 286, 296)
            k += 1
            tw, _ = T.size_of(fm, 'mono-bold', 24)
            cw = int(tw + 34)
            yy = 650 + r * 64 + (1 - min(u, 1)) * 30
            if u > 0.01:
                hl = fm in ('dump yaml', 'dump cfg')
                chip = T.rounded_rect(cw, 48, 24, fill=(0.10, 0.085, 0.065), alpha=0.92,
                                      border=AMBER if hl else (0.32, 0.27, 0.20), border_w=2)
                post.over_at(img, chip, x, yy, clamp(u))
                put_text(img, fm, x + 17, yy + 33, font='mono-bold', size=24, color=AMBER if hl else CREAM,
                         alpha=clamp(u), shadow=False)
            x += cw + 12
    return img


def _fix_chip_rows():
    pass


CMAKE = ['cmake ../cmake \\', '  -D PKG_EXTRA-PAIR=yes \\', '  -D PKG_KSPACE=yes \\', '  -D PKG_MANYBODY=yes \\',
         '  -D PKG_MEAM=yes \\', '  -D CMAKE_BUILD_TYPE=Release', 'cmake --build . --parallel 8']


def sc_compiler(C, lf):
    g = C.g
    img = post.background('warm', 0.62, 0.45).copy()
    proj = shifted(perspective(30, W / H, 0.1, 200), 0.42, 0)
    eye = key(lf, [0, 180], [(-3.0, 1.5, 22), (0.5, 0.3, 20)], ease_in_out_sine)
    view = look_at(eye, (0, 0, 0))
    g.begin()
    card3d(C, None, 'compiler-flags', (1.0, 0, 0), 12.0, (0, float(key(lf, [0, 180], [-12, -2])), 0), view, proj,
           sheen=-0.5 + 2.2 * lin(lf, 10, 120), sheen_amt=0.08)
    layer = g.end()
    img = post.over(img, layer)
    px, py, pw, ph = 120, 590, 760, 400
    a = ease_out_cubic(lin(lf, 20, 34)) * (1 - lin(lf, 168, 180))
    if a > 0.003:
        post.over_at(img, T.rounded_rect(pw, ph, 16, fill=(0.06, 0.05, 0.04), alpha=0.95, border=(0.28, 0.23, 0.17)),
                     px, py, a)
        for k, c in enumerate([(0.75, 0.4, 0.3), AMBER, SAGE]):
            post.over_at(img, T.rounded_rect(14, 14, 7, fill=c), px + 22 + k * 22, py + 20, a)
        put_text(img, 'build.sh', px + pw / 2, py + 33, font='mono', size=18, color=MUTED, alpha=a, anchor='c')
        chars = int(max(0, lf - 34) * 3.2)
        y = py + 86
        for line in CMAKE:
            s = line[:max(0, chars)]
            chars -= len(line)
            if s:
                put_text(img, s, px + 30, y, font='mono', size=25, color=SAGE if s.startswith('cmake') else CREAM,
                         alpha=a, shadow=False)
            y += 44
    kicker(img, '05  COMPILER HELPER', 120, 250, lf, 6, t_out=168)
    words(img, 'Your own LAMMPS', 120, 360, lf, 10, size=78, t_out=168)
    words(img, 'build, scripted.', 120, 450, lf, 16, size=78, t_out=168)
    fade_text(img, '46 CMake options  ·  71 packages', 122, 535, lf, 24, t_out=168,
              font='regular', size=30, color=SUB)
    return img


def sc_proof(C, lf):
    st = C.simstate('crack')
    P, R, Col = st(0.6 + 0.35 * lf / 300)
    tgt = np.array([60.0, 42.0, 0.0])
    eye = orbit_eye(tgt, 120, -10 + lf * 0.05, -12)
    img = atoms_frame(C, P, R, Col, eye, tgt, fov=34, fog=(100, 220), defocus=9, dim=0.30)
    kicker(img, '06  CHECKED AGAINST NATIVE LAMMPS', W / 2, 250, lf, 6, t_out=286, anchor='c')
    words(img, 'Same input. Same numbers.', W / 2, 345, lf, 10, size=80, anchor='c', t_out=286)
    cols = [(W / 2 - 560, 2736, '{:,}', 'native parity cases'), (W / 2, 702, '{} of 894', 'LAMMPS example inputs run'),
            (W / 2 + 560, None, '1e-8', 'relative agreement, most cases')]
    for i, (x, n, fmt, label) in enumerate(cols):
        t0 = 40 + i * 22
        u = ease_out_expo(lin(lf, t0, t0 + 50))
        a = ease_out_cubic(lin(lf, t0, t0 + 12)) * (1 - lin(lf, 286, 296))
        if a < 0.003:
            continue
        s = fmt.format(int(round(n * u))) if n is not None else fmt
        put_text(img, s, x, 560, font='display-semibold', size=104, color=AMBER, alpha=a, anchor='c')
        put_text(img, label, x, 615, font='regular', size=28, color=(0.82, 0.78, 0.72), alpha=a, anchor='c')
    # the engine's own thermo for examples/melt, printed as LAMMPS prints it
    rows = C.thermo
    a = ease_out_cubic(lin(lf, 120, 140)) * (1 - lin(lf, 286, 296))
    if a > 0.003:
        px, py, pw = W / 2 - 520, 690, 1040
        post.over_at(img, T.rounded_rect(int(pw), 250, 14, fill=(0.06, 0.05, 0.04), alpha=0.9,
                                         border=(0.28, 0.23, 0.17)), px, py, a)
        put_text(img, 'examples/melt  ·  thermo from the engine in your browser', px + 28, py + 40, font='mono-bold',
                 size=17, color=SAGE, alpha=a, tracking=0.06)
        put_text(img, '   Step          Temp          E_pair         TotEng         Press', px + 28, py + 82,
                 font='mono', size=21, color=MUTED, alpha=a)
        shown = int(clamp((lf - 135) / 4, 0, 5))
        for k in range(shown):
            r = rows[k * 10]
            line = f"{r['step']:>7}   {r['temp']:>12.7g}   {r['pe']:>12.8g}   {r['etotal']:>12.8g}   {r['press']:>11.7g}"
            put_text(img, line, px + 28, py + 116 + k * 30, font='mono', size=21, color=CREAM, alpha=a)
    fade_text(img, 'Thermo output, positions, velocities and forces compared with LAMMPS built from the same commit.',
              W / 2, 1000, lf, 60, t_out=286, font='regular', size=24, color=(0.66, 0.61, 0.54), anchor='c')
    return img


def mcp_card_rgba():
    w, h = 1200, 760
    out = np.zeros((h, w, 3), np.float32) + np.array([0.105, 0.09, 0.07], np.float32)
    put_text_local = lambda s, x, y, **kw: T.text(s, **kw)
    img = post.over_at(np.zeros((h, w, 3), np.float32) + np.array([0.105, 0.09, 0.07], np.float32),
                       np.zeros((1, 1, 4), np.float32), 0, 0)
    canvas = img

    def pt(s, x, y, font='mono', size=26, color=CREAM):
        patch, pad = T.text(s, font, size, tuple(color))
        asc = T.font(font, size).getmetrics()[0]
        hh, ww = patch.shape[:2]
        x0, y0 = int(x - pad), int(y - pad - asc)
        sub = canvas[max(0, y0):y0 + hh, max(0, x0):x0 + ww]
        p = patch[:sub.shape[0], :sub.shape[1]]
        canvas[max(0, y0):y0 + hh, max(0, x0):x0 + ww] = sub * (1 - p[..., 3:4]) + p[..., :3]
    pt('MCP SERVER FOR CODING AGENTS', 60, 90, 'mono-bold', 26, SAGE)
    pt('$ claude mcp add lammps -- npx -y …/lammps-mcp.tgz', 60, 160, 'mono', 26, MUTED)
    tools = ['search_lammps_docs', 'get_lammps_doc', 'validate_lammps_script', 'check_browser_support',
             'list_templates', 'get_template', 'list_examples', 'generate_cmake_build', 'read_guide']
    for i, tl in enumerate(tools):
        pt('●', 60, 240 + i * 52, 'mono', 22, AMBER)
        pt(tl, 100, 240 + i * 52, 'mono', 30, CREAM)
    m = T.rounded_rect(w, h, 26, fill=(1, 1, 1))
    a = m[..., 3:4]
    rgba = np.concatenate([canvas * a, a], -1)
    # un-premultiply for texture upload (card shader premultiplies)
    rgb = np.where(a > 0, rgba[..., :3] / np.maximum(a, 1e-4), 0)
    return (np.concatenate([rgb, a], -1) * 255 + 0.5).clip(0, 255).astype(np.uint8)


MONTAGE = [  # (start, end, card names (fanned), label)
    (0, 30, ['app-mobile', 'viewer-dock-mobile', 'analysis-mobile'], 'On a phone, too'),
    (30, 45, ['notebook-script'], 'Markdown notes between cells'),
    (45, 60, ['simulation-box'], 'Crystals from CIF'),
    (60, 75, ['templates-menu'], 'Starter templates'),
    (75, 90, ['shortcuts-overlay'], 'Keyboard first'),
    (90, 120, ['MCP'], 'An MCP server for coding agents'),
    (120, 150, ['viewer-representations'], 'Ten representations'),
    (150, 180, ['app-light'], 'Five themes'),
]


def sc_montage(C, lf):
    g = C.g
    img = post.background('warm', 0.5, 0.5).copy()
    proj = perspective(30, W / H, 0.1, 200)
    for s0, s1, names, label in MONTAGE:
        if s0 <= lf < s1:
            u = (lf - s0) / (s1 - s0)
            push = ease_out_cubic(u)
            view = look_at((0.8 - 1.6 * push, 0.3, 19 - 2.5 * push), (0, 0, 0))
            g.begin()
            if len(names) == 3:
                for k, n in enumerate(names):
                    fan = (k - 1)
                    card3d(C, None, n, (fan * 5.2, -0.2 + abs(fan) * -0.3, -abs(fan) * 1.2), 4.6,
                           (0, -fan * 14, -fan * 4 * (1 - push)), view, proj)
            else:
                n = names[0]
                wdt = 17.0 if n == 'viewer-representations' else (11.0 if n == 'MCP' else 14.0)
                rot = (0, 10 - 20 * push, 0)
                card3d(C, None, n, (0, 0.4, 0), wdt, rot, view, proj, sheen=-0.3 + 1.8 * u, sheen_amt=0.08)
            layer = g.end()
            img = post.over(img, layer)
            img = scrim_c(img, 'b', 0.75)
            a = ease_out_cubic(lin(lf, s0, s0 + 5)) * (1 - lin(lf, s1 - 3, s1))
            put_text(img, label, W / 2, 990, font='display-semibold', size=48, color=CREAM, alpha=a, anchor='c')
            break
    return img


def sc_end(C, lf):
    st = C.simstate('micelle')
    P, R, Col = st(0.3 + 0.7 * lf / 300)
    tgt = np.array([18.0, 18.0, 0.0])
    eye = tgt + np.array([0, -6, 46])
    img = atoms_frame(C, P, R, Col, eye, tgt, fov=40, defocus=10, dim=0.22, bg='black')
    a = ease_out_cubic(lin(lf, 6, 26))
    # title block left, QR right
    words(img, 'LAMMPS Web GUI', 200, 380, lf, 4, size=104, stagger=4)
    fade_text(img, 'Molecular dynamics in your browser. True to LAMMPS.', 204, 450, lf, 16, font='display-light',
              size=38, color=(0.70, 0.86, 0.62))
    rows = [('OPEN THE APP', 'shuvam-banerji-seal.github.io/lammps-web-gui'),
            ('SOURCE', 'github.com/Shuvam-Banerji-Seal/lammps-web-gui'),
            ('LAMMPS MANUAL', 'docs.lammps.org')]
    for i, (k, v) in enumerate(rows):
        t0 = 30 + i * 6
        fade_text(img, k, 204, 560 + i * 58, lf, t0, font='mono-bold', size=18, color=AMBER, tracking=0.18)
        fade_text(img, v, 430, 560 + i * 58, lf, t0 + 2, font='mono', size=26, color=CREAM)
    legal = ['Free for education and non-commercial research. Commercial use needs a licence.',
             'Made by Shuvam Banerji Seal. Built on LAMMPS (lammps.org), Copyright (2003) Sandia Corporation, GPL-2.0.',
             'Every simulation in this film was run by the app\'s own engine.']
    for i, s in enumerate(legal):
        fade_text(img, s, 204, 800 + i * 36, lf, 60 + i * 4, font='regular', size=22, color=(0.62, 0.57, 0.50))
    # QR code
    qa = ease_out_back(lin(lf, 24, 44))
    if qa > 0.01:
        qr = qr_patch()
        s = clamp(qa, 0, 1.2)
        q = qr
        x, y = 1420, 300
        post.over_at(img, q, x, y + (1 - min(qa, 1)) * 30, min(1, qa))
        fade_text(img, 'Scan to open the app', x + q.shape[1] / 2, y + q.shape[0] + 50, lf, 40, font='semibold',
                  size=24, color=CREAM, anchor='c')
    out = ease_in_cubic(lin(lf, 268, 300))
    return img * (1 - out)


_qr = None


def qr_patch():
    global _qr
    if _qr is None:
        import segno, io
        q = segno.make('https://shuvam-banerji-seal.github.io/lammps-web-gui/', error='m')
        mat = np.array(list(q.matrix), dtype=np.uint8)  # 1 = dark
        n = mat.shape[0]
        cell = 9; pad = 4 * cell
        sz = n * cell + 2 * pad
        rgb = np.ones((sz, sz, 3), np.float32) * np.array([0.93, 0.90, 0.85], np.float32)
        big = np.kron(mat, np.ones((cell, cell), np.uint8)).astype(bool)
        rgb[pad:pad + n * cell, pad:pad + n * cell][big] = np.array([0.086, 0.075, 0.059], np.float32)
        m = T.rounded_rect(sz, sz, 22, fill=(1, 1, 1))
        a = m[..., 3:4]
        _qr = np.concatenate([rgb * a, a], -1)
    return _qr


SCENE_FN = {'type': sc_type, 'pour': sc_pour, 'crack': sc_crack, 'shear': sc_shear, 'peptide': sc_peptide,
            'micelle': sc_micelle, 'title': sc_title, 'notebook': sc_notebook, 'hardware': sc_hardware,
            'builder': sc_builder, 'viewer': sc_viewer, 'compiler': sc_compiler, 'proof': sc_proof,
            'montage': sc_montage, 'end': sc_end}


def scene_at(f):
    for name, a, b in SCENES:
        if a <= f < b:
            return name, a, b
    return SCENES[-1]


def render_scene(C, name, f):
    _, a, b = next(s for s in SCENES if s[0] == name)
    return SCENE_FN[name](C, f - a)


def whip_shift(img, dx, blur_r):
    out = np.roll(img, int(dx), axis=1)
    if blur_r > 1:
        out = post._box1(out, int(blur_r), 1)
        out = post._box1(out, int(blur_r * 0.6), 1)
    return out


def zoom_img(img, s):
    cx, cy = W / 2, H / 2
    iy = np.clip(((np.arange(H) - cy) / s + cy).astype(int), 0, H - 1)
    ix = np.clip(((np.arange(W) - cx) / s + cx).astype(int), 0, W - 1)
    return img[iy][:, ix]


def render_frame(C, f):
    name, a, b = scene_at(f)
    # transition windows around a cut
    for cut, (kind, hl) in TRANSITIONS.items():
        if cut - hl <= f < cut + hl:
            prev = next(s for s in SCENES if s[2] == cut)[0]
            nxt = next(s for s in SCENES if s[1] == cut)[0]
            u = (f - (cut - hl)) / (2 * hl)    # 0..1 across the window
            if kind == 'flash':
                if f < cut:
                    img = render_scene(C, prev, f)
                else:
                    img = render_scene(C, nxt, f)
                fl = math.exp(-((f - cut) / 3.0) ** 2)
                return img * (1 - fl) + np.array([1.0, 0.96, 0.9], np.float32) * fl * 1.1
            if kind == 'fade':
                A = render_scene(C, prev, min(f, cut - 1)) if f < cut else None
                if f < cut:
                    return A * (1 - ease_in_cubic(u * 2) * 1.0)
                return render_scene(C, nxt, f) * ease_out_cubic((u - 0.5) * 2)
            if kind == 'whip':
                e = ease_in_out_cubic(u)
                if f < cut:
                    A = render_scene(C, prev, f)
                    return whip_shift(A, -e * W * 0.5, 2 + 60 * math.sin(math.pi * u))
                B = render_scene(C, nxt, f)
                return whip_shift(B, (1 - e) * W * 0.5, 2 + 60 * math.sin(math.pi * u))
            if kind == 'zoom':
                if f < cut:
                    A = render_scene(C, prev, f)
                    s = 1 + 0.35 * ease_in_expo(u * 2)
                    out = zoom_img(A, s)
                    return post.defocus(out, 10 * u * 2) * (1 - 0.5 * u)
                B = render_scene(C, nxt, f)
                v = (u - 0.5) * 2
                s = 1.25 - 0.25 * ease_out_expo(v)
                return post.defocus(zoom_img(B, s), 10 * (1 - v)) * (0.5 + 0.5 * v)
    img = render_scene(C, name, f)
    if f in HARD_CUTS or f - 1 in HARD_CUTS:
        # punch-in on hard cuts
        img = zoom_img(img, 1.025 if f in HARD_CUTS else 1.012)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=TOTAL)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--stills', default=None)
    ap.add_argument('--frames', default=None)
    args = ap.parse_args()
    C = Ctx()
    enc = None
    if args.out:
        enc = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                                '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '12',
                                '-pix_fmt', 'yuv444p', args.out], stdin=subprocess.PIPE)
    import time
    t0 = time.time()
    frames = [int(x) for x in args.frames.split(',')] if args.frames else range(args.start, args.end, args.step)
    for f in frames:
        img = render_frame(C, f)
        fin = post.finish(img, f, bloom_amt=BLOOM.get(scene_at(f)[0], 0.32))
        if enc:
            enc.stdin.write(fin.tobytes())
        if args.stills:
            Image.fromarray(fin).save(f'{args.stills}/f{f:05d}.jpg', quality=90)
        n_done = n_done + 1 if 'n_done' in dir() else 1
        if args.frames or (f - args.start) % 30 == 0:
            print(f'frame {f}  {(time.time() - t0) / n_done:.2f}s/frame', flush=True)
    if enc:
        enc.stdin.close(); enc.wait()


if __name__ == '__main__':
    main()
