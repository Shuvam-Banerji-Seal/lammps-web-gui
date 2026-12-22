import { describe, expect, it } from 'vitest';
import { Session } from '../src/engine/interpreter';
import { parseFile } from '../src/services/fileParser';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { VIEWER_FILE_ACCEPT, chooseUploadFormat } from '../src/services/fileFormat';
import { parseDumpFile } from '../src/services/dumpParser';
import { isCfgDump, isYamlDump } from '../src/services/dumpFormats';

/*
 * The viewer reads dump yaml and dump cfg (extended CFG) files: by content, whatever the file is called.
 */

const load = (name: string, text: string) => parseFile(text, chooseUploadFormat(name, text));
const symbols = (m: ReturnType<typeof parseFile>) => m.atoms.map((a) => m.atomTypes[a.type]?.element);

describe('dump yaml', () => {
  // the layout native LAMMPS writes (dump_yaml.cpp): units and time keys, a thermo block, lists ending in ", ]", and a
  // triclinic box as its bounding box plus a row of tilt factors
  const LAMMPS_YAML = `---
creator: LAMMPS
timestep: 100
units: real
time: 100
natoms: 3
boundary: [ p, p, p, p, f, f, ]
thermo:
  - keywords: [ Step, Temp, ]
  - data: [ 100, 300, ]
box:
  - [ 0, 12, ]
  - [ 0, 10, ]
  - [ -1, 9, ]
  - [ 2, 0, 0, ]
keywords: [ id, type, xs, ys, zs, mass, ]
data:
  - [ 1, 1, 0.1, 0.1, 0.1, 15.9994, ]
  - [ 2, 2, 0.2, 0.1, 0.1, 1.008, ]
  - [ 3, 2, 0.1, 0.2, 0.1, 1.008, ]
...
---
creator: LAMMPS
timestep: 200
units: real
time: 200
natoms: 3
boundary: [ p, p, p, p, f, f, ]
box:
  - [ 0, 12, ]
  - [ 0, 10, ]
  - [ -1, 9, ]
  - [ 2, 0, 0, ]
keywords: [ id, type, xs, ys, zs, mass, ]
data:
  - [ 1, 1, 0.15, 0.1, 0.1, 15.9994, ]
  - [ 2, 2, 0.25, 0.1, 0.1, 1.008, ]
  - [ 3, 2, 0.15, 0.2, 0.1, 1.008, ]
...
`;

  it('is recognised by content, under any name', () => {
    expect(isYamlDump(LAMMPS_YAML)).toBe(true);
    for (const name of ['dump.yaml', 'traj.yml', 'run.txt', 'dump.melt']) expect(chooseUploadFormat(name, LAMMPS_YAML)).toBe('lammpsdump');
  });

  it('reads frames, the triclinic box, scaled coordinates and the elements from the masses', () => {
    const m = load('dump.yaml', LAMMPS_YAML);
    expect(m.frames?.length).toBe(2);
    expect(m.box).toMatchObject({ xlo: 0, xhi: 10, ylo: 0, yhi: 10, zlo: -1, zhi: 9, xy: 2, xz: 0, yz: 0 });
    // x = xlo + xs lx + ys xy
    expect(m.atoms[0].x).toBeCloseTo(0.1 * 10 + 0.1 * 2, 10);
    expect(m.atoms[0].z).toBeCloseTo(-1 + 0.1 * 10, 10);
    expect(symbols(m)).toEqual(['O', 'H', 'H']);
    expect(m.frames![1].atoms[0].x).toBeCloseTo(0.15 * 10 + 0.1 * 2, 10);
  });

  it('reads the dump yaml the notebook engine writes', async () => {
    const files = new Map<string, string>();
    const session = new Session({ emit: () => {}, writeFile: (n, t, ap) => files.set(n, (ap ? files.get(n) ?? '' : '') + t) });
    await session.execute(`units metal
atom_style atomic
lattice fcc 4.05
region b block 0 2 0 2 0 2
create_box 1 b
create_atoms 1 box
mass 1 26.98
dump y all yaml 1 cu.yaml id type x y z ix iy iz mass
dump_modify y sort id
run 2
`);
    const m = load('cu.yaml', files.get('cu.yaml')!);
    expect(m.atoms.length).toBe(32);
    expect(m.frames?.length).toBe(3);
    expect(m.box).toMatchObject({ xlo: 0, xhi: 8.1, ylo: 0, yhi: 8.1, zlo: 0, zhi: 8.1 });
    expect(new Set(symbols(m))).toEqual(new Set(['Al']));
    expect(m.atoms[1]).toMatchObject({ id: 2, ix: 0, iy: 0, iz: 0 });
  });
});

describe('dump cfg (extended CFG)', () => {
  it('reads the cfg files the notebook engine writes, with their elements and triclinic cell', async () => {
    const files = new Map<string, string>();
    const session = new Session({ emit: () => {}, writeFile: (n, t, ap) => files.set(n, (ap ? files.get(n) ?? '' : '') + t) });
    await session.execute(`units real
atom_style atomic
region b prism 0 6 0 6 0 6 1 0.5 0.3
create_box 2 b
mass 1 15.9994
mass 2 1.008
create_atoms 1 single 1 1 1
create_atoms 2 single 1.9 1 1
create_atoms 2 single 1 1.9 1
dump c all cfg 1 w.*.cfg mass type xs ys zs id
dump_modify c element O H
dump n all cfg 1 n.*.cfg mass type xs ys zs
run 0
`);
    const text = files.get('w.0.cfg')!;
    expect(isCfgDump(text)).toBe(true);
    expect(chooseUploadFormat('w.0.cfg', text)).toBe('lammpsdump');
    const m = load('w.0.cfg', text);
    expect(m.box).toMatchObject({ xlo: 0, xhi: 6, ylo: 0, yhi: 6, zlo: 0, zhi: 6, xy: 1, xz: 0.5, yz: 0.3 });
    expect(symbols(m)).toEqual(['O', 'H', 'H']);
    expect(m.atoms.map((a) => a.id)).toEqual([1, 2, 3]);
    expect([m.atoms[1].x, m.atoms[1].y, m.atoms[1].z].map((v) => +v.toFixed(4))).toEqual([1.9, 1, 1]);
    // without dump_modify element every atom is written as "C": the masses tell O from H
    expect(symbols(load('n.0.cfg', files.get('n.0.cfg')!))).toEqual(['O', 'H', 'H']);
  });

  it('keeps carbon when every atom really is carbon', () => {
    const cfg = `Number of particles = 2
A = 1 Angstrom (basic length-scale)
H0(1,1) = 5 A
H0(1,2) = 0 A
H0(1,3) = 0 A
H0(2,1) = 0 A
H0(2,2) = 5 A
H0(2,3) = 0 A
H0(3,1) = 0 A
H0(3,2) = 0 A
H0(3,3) = 5 A
.NO_VELOCITY.
entry_count = 3
12.011000
C
0.1 0.1 0.1
0.4 0.1 0.1
`;
    const m = parseDumpFile(cfg);
    expect(symbols(m)).toEqual(['C', 'C']);
    expect(m.atoms[1].x).toBeCloseTo(2, 10);
  });
});

describe("the viewer's file picker", () => {
  const accepted = VIEWER_FILE_ACCEPT.split(',');

  it('offers every extension the File Formats guide says the viewer reads, and gzipped files', () => {
    // the guide's opening paragraph names the extensions read by name and by content
    const guide = readFileSync(join(__dirname, '..', 'wiki', 'File-Formats.md'), 'utf8');
    const intro = guide.slice(0, guide.indexOf('\n---'));
    const named = [...intro.matchAll(/`(\.[a-z0-9]+)`/g)].map((m) => m[1]);
    expect(named).toEqual(expect.arrayContaining(['.data', '.xyz', '.lammpstrj', '.txt', '.yaml', '.cfg']));
    for (const ext of named) expect(accepted).toContain(ext);
    expect(accepted).toContain('.gz');
    expect(accepted).toContain('.yml');
  });

  it('is the list the Structure Viewer passes to its file input', () => {
    const src = readFileSync(join(__dirname, '..', 'src', 'components', 'workbench', 'ViewerModule.tsx'), 'utf8');
    expect(src).toContain('accept={VIEWER_FILE_ACCEPT}');
    expect(src).not.toMatch(/accept="\.data,/);
  });

  it('reads a .yaml or .yml dump and a .cfg file by content', () => {
    const yaml = '---\nnatoms: 1\nkeywords: [ id, type, x, y, z, ]\ndata:\n  - [ 1, 1, 0, 0, 0, ]\n...\n';
    expect(chooseUploadFormat('dump.yaml', yaml)).toBe('lammpsdump');
    expect(chooseUploadFormat('dump.yml', yaml)).toBe('lammpsdump');
    expect(chooseUploadFormat('w.0.cfg', 'Number of particles = 1\n')).toBe('lammpsdump');
  });
});
