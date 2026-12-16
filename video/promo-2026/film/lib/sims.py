import os
"""The simulations shown in the film, all run by the app's own engine (src/engine, transpiled and run in Node).

Each loader returns a function state(u) -> (centers, radii, rgba) for u in 0..1 across the trajectory, with linear
interpolation between dump frames (no interpolation across a periodic wrap).
"""
import numpy as np
from dump import read_dump
from atoms import ramp, ambient_occlusion, with_alpha, TYPE_COLORS as TC, hexc

SIMS = os.environ.get('PROMO_SIMS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'sims'))


def _interp(frames, boxes, u, pos_cols, periodic=(False, False, False)):
    n = len(frames)
    x = np.clip(u, 0, 1) * (n - 1)
    i = min(int(x), n - 2); f = x - i
    a, b = frames[i], frames[i + 1]
    if len(a) != len(b):
        return (a if f < 0.5 else b), boxes[i if f < 0.5 else i + 1]
    pa = a[:, pos_cols]; pb = b[:, pos_cols]
    d = pb - pa
    L = boxes[i][:, 1] - boxes[i][:, 0]
    for k in range(3):
        if periodic[k]:
            jump = np.abs(d[:, k]) > 0.5 * L[k]
            d[jump, k] = 0
    out = a.copy()
    out[:, pos_cols] = pa + d * f
    other = [c for c in range(a.shape[1]) if c not in pos_cols]
    out[:, other] = a[:, other] * (1 - f) + b[:, other] * f
    return out, boxes[i]


class Sim:
    def __init__(self, name, file):
        self.cols, self.frames, self.boxes, self.steps = read_dump(f'{SIMS}/{name}/out/{file}')
        self.c = {k: i for i, k in enumerate(self.cols)}

    def col(self, a, k):
        return a[:, self.c[k]]


def pour():
    s = Sim('pour', 'pour.dump')
    pc = [s.c['x'], s.c['y'], s.c['z']]

    def state(u):
        a, box = _interp(s.frames, s.boxes, u, pc, (True, True, False))
        # LAMMPS z is up: map to y-up world
        p = a[:, pc][:, [0, 2, 1]].copy(); p[:, 2] *= -1
        r = s.col(a, 'radius')
        v = np.linalg.norm(a[:, [s.c['vx'], s.c['vy'], s.c['vz']]], axis=1)
        ao = ambient_occlusion(p, 1.2, 0.55)
        rgb = ramp(0.18 + np.clip(v / 9.0, 0, 1) * 0.78)
        return p, r, with_alpha(rgb, ao)
    return state, s


def crack():
    from scipy.spatial import cKDTree
    s = Sim('crack', 'crack.dump')
    pc = [s.c['x'], s.c['y'], s.c['z']]

    def state(u):
        a, box = _interp(s.frames, s.boxes, u, pc)
        p = a[:, pc].copy(); p[:, 2] = 0
        t = s.col(a, 'type').astype(int)
        vy = s.col(a, 'vy')
        tree = cKDTree(p[:, :2])
        nb = tree.query_ball_point(p[:, :2], 1.35, return_length=True) - 1
        # local average of vy shows the strain wave travelling through the solid
        idx = tree.query(p[:, :2], k=12)[1]
        vys = vy[idx].mean(1)
        base = ramp(0.10 + np.clip(np.abs(vys) / 0.05, 0, 1) * 0.30)
        surf = np.clip((6 - nb) / 2.0, 0, 1)        # broken bonds: crack faces glow amber
        rgb = base * (1 - surf[:, None]) + (TC['amber'] * 1.15) * surf[:, None]
        rgb[t >= 4] = TC['ink'] * 1.6
        ao = np.ones(len(p), np.float32) * 0.95
        r = np.full(len(p), 0.56, np.float32) + 0.06 * surf
        return p, r, with_alpha(rgb, ao)
    return state, s


def shear():
    s = Sim('shear', 'shear.dump')
    pc = [s.c['x'], s.c['y'], s.c['z']]

    def state(u):
        a, box = _interp(s.frames, s.boxes, u, pc, (False, False, True))
        p = a[:, pc].copy()
        vx = s.col(a, 'vx'); t = s.col(a, 'type').astype(int)
        rgb = ramp(0.12 + np.clip(vx / 1.0, 0, 1) * 0.85)
        rgb[t == 2] = TC['ink'] * 1.4; rgb[t == 3] = TC['amber'] * 0.9
        ao = ambient_occlusion(p, 2.6, 0.6)
        return p, np.full(len(p), 1.12, np.float32), with_alpha(rgb, ao)
    return state, s


ELEM_OF_TYPE = {1: 'C', 2: 'C', 3: 'O', 4: 'H', 5: 'N', 6: 'C', 7: 'C', 8: 'C', 9: 'O', 10: 'H', 11: 'H', 12: 'S', 13: 'O', 14: 'H'}
ELEM_RGB = {'C': hexc('#5a5048'), 'O': hexc('#c0653d'), 'H': hexc('#ede5d8'), 'N': hexc('#5f7f8c'), 'S': hexc('#d9a05b')}
ELEM_R = {'C': 0.62, 'O': 0.58, 'H': 0.36, 'N': 0.6, 'S': 0.8}


def _peptide_bonds():
    lines = open(f'{SIMS}/peptide/data.peptide').read().split('\n')
    i = next(k for k, l in enumerate(lines) if l.strip() == 'Bonds') + 2
    b = []
    while i < len(lines) and lines[i].strip():
        w = lines[i].split(); b.append((int(w[2]) - 1, int(w[3]) - 1)); i += 1
    return np.array(b)


def peptide():
    s = Sim('peptide', 'peptide.dump')
    pc = [s.c['xu'], s.c['yu'], s.c['zu']]
    bonds = _peptide_bonds()
    types = s.frames[0][:, s.c['type']].astype(int)
    elem = [ELEM_OF_TYPE[t] for t in types]
    water = types >= 13
    base_rgb = np.array([ELEM_RGB[e] for e in elem], np.float32)
    base_r = np.array([ELEM_R[e] for e in elem], np.float32)
    pb = bonds[~water[bonds[:, 0]]]   # peptide bonds only
    nb = 3

    def state(u, cut=11.0):
        a, box = _interp(s.frames, s.boxes, u, pc)
        p = a[:, pc].copy()
        # wrap each water molecule (by its oxygen) into the periodic box centred on the peptide
        L = box[:, 1] - box[:, 0]
        cen = p[~water].mean(0)
        o = np.where(water & (types == 13))[0]
        shift = np.round((p[o] - cen) / L) * L
        p[o] -= shift; p[o + 1] -= shift; p[o + 2] -= shift
        # bead sticks along peptide bonds
        A = p[pb[:, 0]]; B = p[pb[:, 1]]
        fr = (np.arange(1, nb + 1) / (nb + 1))[None, :, None]
        beads = (A[:, None, :] * (1 - fr) + B[:, None, :] * fr).reshape(-1, 3)
        bead_rgb = np.repeat((base_rgb[pb[:, 0]] + base_rgb[pb[:, 1]]) * 0.5, nb, 0) * 0.85
        rgb = base_rgb.copy(); r = base_r.copy()
        rgb[water] = rgb[water] * 0.35 + hexc('#5f7f8c') * 0.45
        r[water] *= 0.55
        # cut the solvent to a sphere around the peptide so the molecule reads
        d = np.linalg.norm(p - cen, axis=1)
        keep = (~water) | (d < cut)
        P = np.concatenate([p[keep], beads]); R = np.concatenate([r[keep], np.full(len(beads), 0.2, np.float32)])
        C = np.concatenate([rgb[keep], bead_rgb])
        ao = ambient_occlusion(P, 2.5, 0.5)
        wk = np.concatenate([water[keep], np.zeros(len(beads), bool)])
        return P, R, with_alpha(C, ao), wk
    return state, s


def micelle():
    s = Sim('micelle', 'micelle2.dump')
    pc = [s.c['x'], s.c['y'], s.c['z']]
    cmap = {1: TC['slate'] * 0.8, 2: TC['cream'], 3: TC['amber'], 4: TC['terracotta']}

    def state(u):
        a, box = _interp(s.frames, s.boxes, u, pc, (True, True, False))
        p = a[:, pc].copy(); p[:, 2] = 0
        t = s.col(a, 'type').astype(int)
        rgb = np.array([cmap[k] for k in t], np.float32)
        r = np.where(t == 1, 0.42, np.where(t == 4, 0.33, 0.5)).astype(np.float32)
        return p, r, with_alpha(rgb, np.ones(len(p), np.float32) * 0.95)
    return state, s


def melt():
    s = Sim('melt', 'melt.dump')
    pc = [s.c['x'], s.c['y'], s.c['z']]

    def state(u):
        a, box = _interp(s.frames, s.boxes, u, pc, (True, True, True))
        p = a[:, pc].copy()
        L = box[:, 1] - box[:, 0]
        p = box[:, 0] + np.mod(p - box[:, 0], L)
        v = np.linalg.norm(a[:, [s.c['vx'], s.c['vy'], s.c['vz']]], axis=1)
        return p, v, box
    return state, s
