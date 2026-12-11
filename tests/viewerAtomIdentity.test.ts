import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { parseDataFile, resolveElementFromMass, looksReducedMasses, massesAreAmu, unitedAtomHydrogens } from '../src/services/parser';
import { parseDumpFile } from '../src/services/dumpParser';
import { parseXYZFile } from '../src/services/xyzParser';
import { chooseUploadFormat, detectFormatFromContent } from '../src/services/fileFormat';
import { inheritTypeInfo } from '../src/services/elementTypes';

/*
 * Which element the Structure Viewer draws for each atom of a LAMMPS data, dump or xyz file. A type NUMBER is never an
 * element; a mass names one only when masses are in amu (docs.lammps.org/units.html: mass is "grams/mole" in real and
 * metal units, "amu" in electron units, and reduced in lj units).
 */

const EX = 'third_party/lammps/examples';

describe('lj (reduced) units: mass 1 is not hydrogen', () => {
  it('a write_data file that says units = lj draws no element for mass 1 (examples/triclinic)', () => {
    const m = parseDataFile(readFileSync(`${EX}/triclinic/data.8Apr24.fcc.orthog.g++.1`, 'utf8'));
    expect(Object.values(m.atomTypes).map((t) => t.element)).toEqual(['X']);
    expect(m.atomTypes[1].mass).toBe(1);
  });

  it('a write_data file in metal units still reads its elements from the masses (examples/nb3b data.NaPO3)', () => {
    const m = parseDataFile(readFileSync(`${EX}/nb3b/data.NaPO3`, 'utf8'));
    expect([1, 2, 3].map((t) => m.atomTypes[t].element)).toEqual(['P', 'Na', 'O']);
  });

  it('a data file that names no units, with masses 1.0 and 0.5, is read as reduced units', () => {
    const m = parseDataFile(`LJ binary mixture

2 atoms
2 atom types
0 10 xlo xhi
0 10 ylo yhi
0 10 zlo zhi

Masses

1 1.0
2 0.5

Atoms # atomic

1 1 1 1 1
2 2 2 2 2
`);
    expect(m.atomTypes[1].element).toBe('X');
    expect(m.atomTypes[2].element).toBe('X');
  });

  it('hydrogen written as 1.008 (or 1.00794) stays hydrogen without a units line', () => {
    expect(looksReducedMasses([1.008, 15.9994])).toBe(false);
    expect(looksReducedMasses([1.00794])).toBe(false);
    expect(looksReducedMasses([1.0])).toBe(true);
    expect(looksReducedMasses([1.0, 12.011])).toBe(false);
  });

  it('a Masses comment that is an element symbol names the element even in lj units', () => {
    expect(resolveElementFromMass(1.0, 'O', { massIsAmu: false }).symbol).toBe('O');
    // ...but a lower-case force-field name is no element without a mass to agree with it
    expect(resolveElementFromMass(1.0, 'ca', { massIsAmu: false }).symbol).toBe('X');
    expect(resolveElementFromMass(1.0, undefined, { massIsAmu: false }).symbol).toBe('X');
  });

  it('units that are not amu', () => {
    expect(massesAreAmu('lj')).toBe(false);
    expect(massesAreAmu('si')).toBe(false);
    expect(massesAreAmu('real')).toBe(true);
    expect(massesAreAmu('metal')).toBe(true);
    expect(massesAreAmu(undefined)).toBeUndefined();
  });

  it('a dump with dump_modify units yes (ITEM: UNITS lj) and a mass column draws no element', () => {
    const d = parseDumpFile(`ITEM: UNITS
lj
ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS id type mass x y z
1 1 1.0 1 1 1
2 2 1.0 2 2 2
`);
    expect(Object.values(d.atomTypes).map((t) => t.element)).toEqual(['X', 'X']);
  });

  it('a dump in real units with a mass column keeps its elements', () => {
    const d = parseDumpFile(`ITEM: UNITS
real
ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS id type mass x y z
1 1 15.9994 1 1 1
2 2 1.008 2 2 2
`);
    expect([d.atomTypes[1].element, d.atomTypes[2].element]).toEqual(['O', 'H']);
  });
});

describe('united-atom CHn sites are carbon, not nitrogen or oxygen', () => {
  it('CH, CH2, CH3 and CH4 masses (exact and TraPPE-rounded)', () => {
    for (const [m, n] of [[13.019, 1], [14.027, 2], [14.03, 2], [15.035, 3], [15.03, 3], [16.043, 4], [16.04, 4]] as const) {
      expect(unitedAtomHydrogens(m), String(m)).toBe(n);
      expect(resolveElementFromMass(m).symbol, String(m)).toBe('C');
    }
  });

  it('real nitrogen and oxygen masses are still nitrogen and oxygen', () => {
    for (const m of [14.007, 14.0067, 14.01]) expect(resolveElementFromMass(m).symbol).toBe('N');
    for (const m of [15.999, 15.9994, 16.0]) expect(resolveElementFromMass(m).symbol).toBe('O');
  });

  it('a TraPPE butane data file: CH3 and CH2 types are carbon, labelled as united atoms', () => {
    const m = parseDataFile(`TraPPE-UA butane

4 atoms
2 atom types
0 20 xlo xhi
0 20 ylo yhi
0 20 zlo zhi

Masses

1 15.035
2 14.027

Atoms # molecular

1 1 1 0.0 0.0 0.0
2 1 2 1.54 0.0 0.0
3 1 2 2.05 1.45 0.0
4 1 1 3.59 1.45 0.0
`);
    expect(m.atomTypes[1]).toMatchObject({ element: 'C', label: 'CH3 (united atom)' });
    expect(m.atomTypes[2]).toMatchObject({ element: 'C', label: 'CH2 (united atom)' });
  });
});

describe('trajectories', () => {
  const frame = (step: number, rows: string[]) => `ITEM: TIMESTEP
${step}
ITEM: NUMBER OF ATOMS
${rows.length}
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS id type x y z
${rows.join('\n')}
`;

  it('a type that first appears in a later frame (fix deposit) gets its own entry', () => {
    const d = parseDumpFile(frame(0, ['1 1 1 1 1']) + frame(100, ['1 1 1 1 1', '2 3 5 5 5']));
    expect(Object.keys(d.atomTypes).map(Number)).toEqual([1, 3]);
    expect(d.atomTypes[3]).toMatchObject({ element: 'X', count: 0, label: 'Type 3' });
  });

  it('atoms keep their own type when a later frame lists them in another order', () => {
    const d = parseDumpFile(frame(0, ['1 1 1 1 1', '2 2 2 2 2']) + frame(1, ['2 2 2 2 2', '1 1 1 1 1']));
    const f1 = d.frames![1].atoms;
    expect(f1.find((a) => a.id === 1)!.type).toBe(1);
    expect(f1.find((a) => a.id === 2)!.type).toBe(2);
  });

  it('a data file loaded first names the types, even when a deposited type is missing from it', () => {
    const data = parseDataFile(`t

1 atoms
2 atom types
0 10 xlo xhi
0 10 ylo yhi
0 10 zlo zhi

Masses

1 63.546
2 63.546

Atoms # atomic

1 1 1 1 1
`);
    const d = parseDumpFile(frame(0, ['1 1 1 1 1']) + frame(100, ['1 1 1 1 1', '2 2 5 5 5']));
    const out = inheritTypeInfo(d, { atomTypes: data.atomTypes, natoms: data.atoms.length });
    expect(out.atomTypes[1].element).toBe('Cu');
    expect(out.atomTypes[2].element).toBe('X');
  });
});

describe('file format sniffing', () => {
  const lammpsXyz = `2
 Atoms. Timestep: 0
1 0.0 0.0 0.0
2 1.0 1.0 1.0
`;
  it('a LAMMPS dump xyz without dump_modify element (type numbers in the first column) is xyz', () => {
    expect(detectFormatFromContent(lammpsXyz)).toBe('xyz');
    const x = parseXYZFile(lammpsXyz);
    // the type numbers name no element
    expect(Object.values(x.atomTypes).map((t) => t.element)).toEqual(['X', 'X']);
  });

  it('an xyz file whose species are type labels longer than two letters is xyz', () => {
    expect(detectFormatFromContent('3\nwater\nOW 0 0 0\nHW1 0.9 0 0\nHW2 -0.3 0.9 0\n')).toBe('xyz');
  });

  it('a data file is not mistaken for xyz', () => {
    expect(detectFormatFromContent('LAMMPS data file\n\n2 atoms\n1 atom types\n')).toBe('lammps');
  });

  it('dumps and xyz files with unknown extensions are sniffed, not read as data files', () => {
    const dump = 'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 1\n0 1\n0 1\nITEM: ATOMS id type x y z\n1 1 0 0 0\n';
    expect(chooseUploadFormat('dump.melt', dump)).toBe('lammpsdump');
    expect(chooseUploadFormat('traj.atom', dump)).toBe('lammpsdump');
    expect(chooseUploadFormat('dump.water', lammpsXyz)).toBe('xyz');
    expect(chooseUploadFormat('system.data', 'LAMMPS data\n\n1 atoms\n')).toBe('lammps');
  });
});

describe('data files that name their atom style only by an "N lines" or "N triangles" header line', () => {
  it('reads every atom of examples/gransurf (line and tri styles) at the right type and position', () => {
    const tri = parseDataFile(readFileSync(`${EX}/gransurf/data.tribox`, 'utf8'));
    expect(tri.atoms.length).toBe(24);
    // first row "1 1 2 1 1 4.0 0.0 -6.0": id mol type triangleflag density x y z
    expect(tri.atoms[0].type).toBe(2);
    expect([tri.atoms[0].x, tri.atoms[0].y, tri.atoms[0].z]).toEqual([4, 0, -6]);
    const line = parseDataFile(readFileSync(`${EX}/gransurf/data.line`, 'utf8'));
    expect(line.atoms.length).toBe(9);
  });
});
