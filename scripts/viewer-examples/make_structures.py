#!/usr/bin/env python3
"""Writes the structures of the viewer's example gallery that are built rather than downloaded or simulated (README.md):

    python3 scripts/viewer-examples/make_structures.py <output directory>

peapod.data     C60 molecules inside a (10,10) carbon nanotube, LAMMPS data file with bonds
graphene.xyz    two graphene sheets twisted by 5.09 degrees (a commensurate cell, repeated 3 x 3), extended XYZ
quartz.cif      alpha-quartz, 4 x 4 x 3 unit cells written out
rhodopsin.data  rhodopsin in its membrane (third_party/lammps/examples/GRAPHICS/data.rhodo), types regrouped for colouring

Only the Python standard library is used, and every structure is checked (atom counts, bond lengths) before it is written.
"""
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CC = 1.42  # carbon-carbon distance of graphene and nanotubes, Angstrom
A = CC * math.sqrt(3)


def check(ok, what):
    if not ok:
        sys.exit(f'check failed: {what}')


def dist(p, q, period=None):
    d = [a - b for a, b in zip(p, q)]
    if period:
        d[2] -= period * round(d[2] / period)
    return math.sqrt(sum(x * x for x in d))


def read_c60():
    """Atoms and bonds of public/c60.data, centred."""
    text = (ROOT / 'public' / 'c60.data').read_text()
    atoms = [list(map(float, m.group(0).split()[-3:])) for m in re.finditer(r'^\s*\d+ +\d+ +\d+ +[-.\d]+ +[-.\de]+ +[-.\de]+ +[-.\de]+', text[text.index('Atoms'):], re.M)]
    if len(atoms) != 60:
        body = text[text.index('Atoms'):].split('\n\n')[1]
        atoms = [list(map(float, l.split()[-3:])) for l in body.strip().split('\n')]
    check(len(atoms) == 60, 'C60 has 60 atoms')
    c = [sum(p[k] for p in atoms) / 60 for k in range(3)]
    return [[p[k] - c[k] for k in range(3)] for p in atoms]


def rotation(rng):
    """A uniformly random rotation matrix (from a unit quaternion)."""
    while True:
        q = [rng.gauss(0, 1) for _ in range(4)]
        n = math.sqrt(sum(x * x for x in q))
        if n > 1e-6:
            break
    w, x, y, z = (v / n for v in q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def neighbour_bonds(atoms, cut, period):
    """Pairs closer than cut (periodic along z), by a cell list."""
    cells = {}
    n = max(1, int(period / cut))
    key = lambda p: (math.floor(p[0] / cut), math.floor(p[1] / cut), int((p[2] % period) / period * n) % n)
    for i, p in enumerate(atoms):
        cells.setdefault(key(p), []).append(i)
    out = []
    for (cx, cy, cz), members in cells.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in {(-1) % n, 0, 1 % n}:
                    for j in cells.get((cx + dx, cy + dy, (cz + dz) % n), ()):
                        for i in members:
                            if i < j and dist(atoms[i], atoms[j], period) < cut:
                                out.append((i, j))
    return sorted(set(out))


def peapod(out):
    # a (10,10) tube: 40 atoms per period a along the axis, on a cylinder of radius a sqrt(300) / 2 pi = 6.78 A
    n, cells, balls = 10, 24, 6
    radius = A * math.sqrt(3 * n * n) / (2 * math.pi)
    period = cells * A
    check(abs(radius - 6.78) < 0.01, 'the radius of the (10,10) tube')
    tube = []
    for c in range(cells):
        for k in range(n):
            base = 2 * math.pi * k / n
            # an armchair ring: atoms at arc positions 0, d, 1.5 d, 2.5 d of each 3 d, alternate pairs shifted by a / 2
            for s, z in ((0.0, 0.0), (CC, 0.0), (1.5 * CC, 0.5), (2.5 * CC, 0.5)):
                phi = base + s / radius
                tube.append([radius * math.cos(phi), radius * math.sin(phi), (c + z) * A])
    c60 = read_c60()
    rng = random.Random(60)
    peas = []
    for b in range(balls):
        r = rotation(rng)
        zc = (b + 0.5) * period / balls
        peas.append([[sum(r[k][m] * p[m] for m in range(3)) + (zc if k == 2 else 0) for k in range(3)] for p in c60])
    atoms = tube + [p for ball in peas for p in ball]
    mol = [1] * len(tube) + [b + 2 for b in range(balls) for _ in range(60)]
    bonds = neighbour_bonds(atoms, 1.62, period)
    lengths = [dist(atoms[i], atoms[j], period) for i, j in bonds]
    check(len(bonds) == len(tube) * 3 // 2 + 90 * balls, f'{len(bonds)} bonds, three per atom')
    check(min(lengths) > 1.3 and max(lengths) < 1.52, 'bond lengths')
    gap = min(dist(p, q, period) for p in peas[0] for q in tube)
    check(gap > 2.8, f'the C60 molecules fit into the tube ({gap:.2f} A)')
    # a bond across the periodic end would be drawn through the whole tube
    inside = [(i, j) for i, j in bonds if abs(atoms[i][2] - atoms[j][2]) < period / 2]
    with open(out / 'peapod.data', 'w') as f:
        f.write(f'C60 molecules in a (10,10) carbon nanotube (a "peapod"), {period / balls:.2f} A apart; built for LAMMPS Web GUI\n\n')
        f.write(f'{len(atoms)} atoms\n{len(inside)} bonds\n2 atom types\n1 bond types\n\n')
        f.write(f'-15 15 xlo xhi\n-15 15 ylo yhi\n0 {period:.4f} zlo zhi\n\nMasses\n\n1 12.011 # C-tube\n2 12.011 # C-C60\n\nAtoms # molecular\n\n')
        for i, p in enumerate(atoms):
            f.write(f'{i + 1} {mol[i]} {1 if mol[i] == 1 else 2} {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}\n')
        f.write('\nBonds\n\n')
        for k, (i, j) in enumerate(inside):
            f.write(f'{k + 1} 1 {i + 1} {j + 1}\n')
    return f'{len(atoms)} atoms, {len(inside)} bonds, C60 to tube {gap:.2f} A'


def graphene(out):
    # the commensurate cell (m, r = 1): cos theta = (3 m^2 + 3 m + 1/2) / (3 m^2 + 3 m + 1), 4 (3 m^2 + 3 m + 1) atoms
    # (Lopes dos Santos, Peres and Castro Neto, Phys. Rev. Lett. 99, 256802 (2007)); m = 6 gives 5.09 degrees
    m, rep, gap = 6, 3, 3.35
    cos = (3 * m * m + 3 * m + 0.5) / (3 * m * m + 3 * m + 1)
    theta = math.acos(cos)
    a1, a2 = (A, 0.0), (A / 2, A * math.sqrt(3) / 2)
    t1 = (m * a1[0] + (m + 1) * a2[0], m * a1[1] + (m + 1) * a2[1])
    rot = lambda v, w: (v[0] * math.cos(w) - v[1] * math.sin(w), v[0] * math.sin(w) + v[1] * math.cos(w))
    # turn everything so that the cell's first vector lies along x; the second is 60 degrees from it
    turn = -math.atan2(t1[1], t1[0])
    side = math.hypot(*t1)
    big = side * rep
    atoms = []
    for layer, (angle, z) in enumerate(((0.0, 0.0), (theta, gap))):
        found = set()
        # the second sheet is turned by theta, which brings its lattice vector (m + 1, m) onto the first one's (m, m + 1)
        for i in range(-4 * m * rep, 4 * m * rep):
            for j in range(-4 * m * rep, 4 * m * rep):
                for b in (0, 1):
                    p = (i * a1[0] + j * a2[0] + (b * (a1[0] + a2[0]) / 3), i * a1[1] + j * a2[1] + (b * (a1[1] + a2[1]) / 3))
                    q = rot(p, turn + angle)
                    fy = q[1] / (big * math.sqrt(3) / 2)
                    fx = q[0] / big - fy / 2
                    # the window is moved off the lattice, so that no atom lies on its edge
                    if 0 <= fx + 0.00137 < 1 and 0 <= fy + 0.00071 < 1:
                        found.add((round(q[0], 4), round(q[1], 4)))
        atoms += [(x, y, z) for x, y in sorted(found, key=lambda v: (v[1], v[0]))]
    want = 4 * (3 * m * m + 3 * m + 1) * rep * rep
    check(len(atoms) == want, f'{len(atoms)} atoms in the commensurate cell, expected {want}')
    # three neighbours at 1.42 A for every atom, through the periodic boundary: both sheets fit the cell
    v1, v2 = (big, 0.0), (big / 2, big * math.sqrt(3) / 2)
    grid = {}
    for k, p in enumerate(atoms):
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                q = (p[0] + sx * v1[0] + sy * v2[0], p[1] + sx * v1[1] + sy * v2[1], p[2])
                if -3 < q[1] < v2[1] + 3 and -3 < q[0] < big * 1.5 + 3:
                    grid.setdefault((math.floor(q[0] / 2), math.floor(q[1] / 2), q[2] > 1), []).append(q)
    for p in atoms:
        near = [dist(p, q) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for q in grid.get((math.floor(p[0] / 2) + dx, math.floor(p[1] / 2) + dy, p[2] > 1), ()) if 0.01 < dist(p, q) < 1.6]
        check(len(near) == 3 and max(abs(d - CC) for d in near) < 0.002, 'three neighbours at 1.42 A')
    with open(out / 'graphene.xyz', 'w') as f:
        f.write(f'{len(atoms)}\nLattice="{big:.4f} 0 0 {v2[0]:.4f} {v2[1]:.4f} 0 0 0 20" Properties=species:S:1:pos:R:3 '
                f'comment="Bilayer graphene twisted by {math.degrees(theta):.2f} degrees (commensurate cell m = {m}, r = 1, {rep} x {rep}); built for LAMMPS Web GUI"\n')
        for p in atoms:
            f.write(f'C {p[0]:.3f} {p[1]:.3f} {p[2]:.2f}\n')
    return f'{len(atoms)} atoms, twist {math.degrees(theta):.2f} degrees, cell {side:.2f} A'


def quartz(out):
    # public/examples/quartz.cif: P3(2)21, a = 4.9134, c = 5.4052; Si (0.4697, 0, 0), O (0.4135, 0.2669, 0.1191) in the
    # setting of P3(1)21 / P3(2)21 with the operations below (International Tables A)
    text = (ROOT / 'public' / 'examples' / 'quartz.cif').read_text()
    num = lambda key: float(re.search(key + r'\s+([\d.]+)', text).group(1))
    a, c = num('_cell_length_a'), num('_cell_length_c')
    ops = re.findall(r"^\s*'?([-+xyz/0-9., ]+,[-+xyz/0-9., ]+,[-+xyz/0-9., ]+)'?\s*$", text, re.M)
    check(len(ops) == 6, f'six operations of P3(2)21 or P3(1)21, found {len(ops)}')
    sites = re.findall(r'^\s*(Si|O)\w*\s+(?:(?:Si|O)\s+)?([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)', text, re.M)
    check(len(sites) == 2, 'two sites')
    cell = []
    for el, *xyz in sites:
        x, y, z = map(float, xyz)
        seen = []
        for op in ops:
            p = [eval(re.sub(r'(\d+)/(\d+)', r'(\1/\2)', e), {'__builtins__': {}}, {'x': x, 'y': y, 'z': z}) % 1 for e in op.split(',')]
            if not any(all(min(abs(u - v), 1 - abs(u - v)) < 1e-3 for u, v in zip(p, q)) for q in seen):
                seen.append(p)
        cell += [(el, p) for p in seen]
    check(sorted(e for e, _ in cell) == ['O'] * 6 + ['Si'] * 3, 'nine atoms per cell')
    na, nc = 4, 3
    rows = [(el, (p[0] + i) / na, (p[1] + j) / na, (p[2] + k) / nc) for k in range(nc) for j in range(na) for i in range(na) for el, p in cell]
    cart = lambda u, v, w: ((u - v / 2) * a * na, v * math.sqrt(3) / 2 * a * na, w * c * nc)
    # every silicon has four oxygens at 1.61 A
    ox = [cart(u + s, v + t, w + r) for el, u, v, w in rows if el == 'O' for s in (-1, 0, 1) for t in (-1, 0, 1) for r in (-1, 0, 1)]
    for el, u, v, w in rows[:27]:
        if el == 'Si':
            near = sorted(dist(cart(u, v, w), q) for q in ox)[:5]
            check(near[3] < 1.63 and near[0] > 1.59 and near[4] > 2.5, f'the tetrahedron of a silicon: {near}')
    with open(out / 'quartz-supercell.cif', 'w') as f:
        f.write(f"# {na} x {na} x {nc} unit cells of alpha-quartz (examples/quartz.cif), written out in P 1; built for LAMMPS Web GUI\n")
        f.write(f"data_quartz_supercell\n_cell_length_a {a * na:.4f}\n_cell_length_b {a * na:.4f}\n_cell_length_c {c * nc:.4f}\n"
                "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 120\n_symmetry_space_group_name_H-M 'P 1'\n"
                "loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z'\nloop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n")
        for k, (el, u, v, w) in enumerate(rows):
            f.write(f'{el}{k + 1} {el} {u:.5f} {v:.5f} {w:.5f}\n')
    return f'{len(rows)} atoms'


def rhodopsin(out):
    text = (ROOT / 'third_party' / 'lammps' / 'examples' / 'GRAPHICS' / 'data.rhodo').read_text()
    section = lambda name: text[re.search(rf'^{name}.*$', text, re.M).end():].lstrip('\n').split('\n\n')[0].split('\n')
    mass = {int(l.split()[0]): float(l.split()[1]) for l in section('Masses')}
    element = lambda m: min({'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'P': 30.974, 'S': 32.06, 'Na': 22.99, 'Cl': 35.45}.items(), key=lambda e: abs(e[1] - m))[0]
    atoms = [l.split() for l in section('Atoms')]
    check(len(atoms) == 32000, '32000 atoms')
    bonds = [l.split() for l in section('Bonds')]
    # which molecule an atom is in comes from the bonds, as protein and lipid share some atom types
    root = {int(w[0]): int(w[0]) for w in atoms}

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for b in bonds:
        root[find(int(b[2]))] = find(int(b[3]))
    kind = {int(w[0]): int(w[2]) for w in atoms}
    molecules = {}
    for i in kind:
        molecules.setdefault(find(i), []).append(i)
    parts, count = {}, {}
    for members in molecules.values():
        formula = {}
        for i in members:
            e = element(mass[kind[i]])
            formula[e] = formula.get(e, 0) + 1
        if formula == {'O': 1, 'H': 2}: name = 'Water'
        elif len(members) == 1: name = 'Ion'
        elif formula == {'C': 44, 'H': 84, 'N': 1, 'O': 8, 'P': 1}: name = 'Lipid'
        elif len(members) > 5000: name = 'Protein'
        else: name = f'other {formula}'
        count[name] = count.get(name, 0) + 1
        for i in members:
            # the chromophore, types 54-68 of in.rhodo-delaunay beside data.rhodo
            parts[i] = 'Retinal' if name == 'Protein' and kind[i] >= 54 else name
    check(count.get('Protein') == 1 and count.get('Lipid') == 99 and set(count) == {'Protein', 'Lipid', 'Water', 'Ion'}, f'one protein (with its two palmitoyl groups), 99 DOPC lipids, water and ions: {count}')
    order = [f'{e}-{q}' for q, elements in (('Protein', 'SONCH'), ('Retinal', 'ONCH'), ('Lipid', 'PONCH'), ('Water', 'OH'), ('Ion', ('Na', 'Cl'))) for e in elements]
    label = {i: f'{element(mass[kind[i]])}-{parts[i]}' for i in kind}
    present = set(label.values())
    names = [n for n in order if n in present]
    check(present == set(names), f'every group is listed: {present - set(names)}')
    masses = {names.index(label[i]) + 1: mass[kind[i]] for i in kind}
    lo = [float(re.search(rf'^\s*([-\d.e+]+) ([-\d.e+]+) {d}lo', text, re.M).group(1)) for d in 'xyz']
    hi = [float(re.search(rf'^\s*([-\d.e+]+) ([-\d.e+]+) {d}lo', text, re.M).group(2)) for d in 'xyz']
    pos = {int(w[0]): [float(v) for v in w[4:7]] for w in atoms}
    keep = [b for b in bonds if dist(pos[int(b[2])], pos[int(b[3])]) < 3]
    with open(out / 'rhodopsin.data', 'w') as f:
        f.write('Rhodopsin in a lipid membrane with water: LAMMPS examples/GRAPHICS/data.rhodo (GPL-2.0), types regrouped\n\n')
        f.write(f'{len(atoms)} atoms\n{len(keep)} bonds\n{len(names)} atom types\n1 bond types\n\n')
        for k, d in enumerate('xyz'):
            f.write(f'{lo[k]:.4f} {hi[k]:.4f} {d}lo {d}hi\n')
        f.write('\nMasses\n\n' + ''.join(f'{k + 1} {masses[k + 1]:g} # {n}\n' for k, n in enumerate(names)))
        f.write('\nAtoms # molecular\n\n')
        for w in atoms:
            f.write(f'{w[0]} {w[1]} {names.index(label[int(w[0])]) + 1} {float(w[4]):.2f} {float(w[5]):.2f} {float(w[6]):.2f}\n')
        f.write('\nBonds\n\n')
        for k, b in enumerate(keep):
            f.write(f'{k + 1} 1 {b[2]} {b[3]}\n')
    return f'{len(atoms)} atoms, {len(keep)} of {len(bonds)} bonds (the others cross the periodic box), {count}, types {names}'


if __name__ == '__main__':
    target = Path(sys.argv[1])
    for make in (peapod, graphene, quartz, rhodopsin):
        print(f'{make.__name__}: {make(target)}')
