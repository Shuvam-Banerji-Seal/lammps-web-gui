import { describe, expect, it } from 'vitest';
import { Session } from '../src/engine/interpreter';
import { compareTextFile } from '../src/nativeBench/compare';

/*
 * dump extxyz and dump yaml as native LAMMPS writes them (src/EXTRA-DUMP/dump_extxyz.cpp and dump_yaml.cpp at
 * b332f28). Measured with native LAMMPS b332f28 (lmp -in, serial) on the input below: the comment line of each extxyz
 * snapshot and every yaml line but the atoms' rows and the box bounds. Thermo runs every 10 steps and the dumps every 5,
 * so the energy, temperature and stress words of extxyz and the thermo block of yaml are on steps 0 and 10 only.
 */
const INPUT = `units lj
lattice fcc 0.8442
region box prism 0 2 0 2 0 2 0.5 0.0 0.3
create_box 1 box
create_atoms 1 box
mass 1 1.5
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
velocity all create 2.0 87287 loop geom
compute ke all ke/atom
dump x all extxyz 5 a.extxyz
dump_modify x element Ar vel no mass yes time no
dump y all yaml 5 a.yaml id type element x y z c_ke
dump_modify y sort id units yes time yes thermo yes element Ar colname x x-pos format line "%d %d %s %.10g %.10g %.10g %.10g"
fix 1 all nve
thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz
thermo 10
run 10
`;

const NATIVE_EXTXYZ_COMMENTS = "Timestep=0 pbc=\"T T T\" Lattice=\"3.35919 0 0 0.839798 3.35919 0 0 0.503879 3.35919\" Potential_energy=82.7367460887075 Temperature=1.9999999999999996 Stress=\"-4.349848986107234 -0.6563364140091561 0.17000649415517113 -0.6563364140091561 67.86248190377465 -8.045083837186409 0.17000649415517113 -8.045083837186409 35.48463866102491\" Properties=species:S:1:pos:R:3:forces:R:3:mass:R:1\nTimestep=5 pbc=\"T T T\" Lattice=\"3.35919 0 0 0.839798 3.35919 0 0 0.503879 3.35919\" Properties=species:S:1:pos:R:3:forces:R:3:mass:R:1\nTimestep=10 pbc=\"T T T\" Lattice=\"3.35919 0 0 0.839798 3.35919 0 0 0.503879 3.35919\" Potential_energy=-158.00165189588157 Temperature=7.115460991323969 Stress=\"1.7712865370488509 -0.7445349693345734 -1.0316190108362433 -0.7445349693345734 16.472875486716376 -8.948386669608796 -1.0316190108362433 -8.948386669608796 12.464543038959974\" Properties=species:S:1:pos:R:3:forces:R:3:mass:R:1";

const NATIVE_YAML_HEADERS = "---\ncreator: LAMMPS\ntimestep: 0\nunits: lj\ntime: 0\nnatoms: 32\nboundary: [ p, p, p, p, p, p, ]\nthermo:\n  - keywords: [ Step, Temp, PotEng, Pxx, Pyy, Pzz, Pxy, Pxz, Pyz, ]\n  - data: [ 0, 1.9999999999999996, 2.5855233152721095, -4.349848986107234, 67.86248190377465, 35.48463866102491, -0.6563364140091561, 0.17000649415517113, -8.045083837186409, ]\nbox:\nkeywords: [ id, type, element, 'x-pos', y, z, c_ke,  ]\ndata:\n...\n---\ncreator: LAMMPS\ntimestep: 5\nunits: lj\ntime: 0.025\nnatoms: 32\nboundary: [ p, p, p, p, p, p, ]\nbox:\nkeywords: [ id, type, element, 'x-pos', y, z, c_ke,  ]\ndata:\n...\n---\ncreator: LAMMPS\ntimestep: 10\nunits: lj\ntime: 0.05\nnatoms: 32\nboundary: [ p, p, p, p, p, p, ]\nthermo:\n  - keywords: [ Step, Temp, PotEng, Pxx, Pyy, Pzz, Pxy, Pxz, Pyz, ]\n  - data: [ 10, 7.115460991323969, -4.937551621746299, 1.7712865370488509, 16.472875486716376, 12.464543038959974, -0.7445349693345734, -1.0316190108362433, -8.948386669608796, ]\nbox:\nkeywords: [ id, type, element, 'x-pos', y, z, c_ke,  ]\ndata:\n...";

const run = async (input: string) => {
  const files = new Map<string, string>();
  const s = new Session({ emit: () => {}, writeFile: (n: string, t: string, ap?: boolean) => files.set(n, (ap ? files.get(n) ?? '' : '') + t) } as never);
  await s.execute(input);
  return files;
};

const TOL = { filerel: 1e-9, fileabs: 1e-10, bitwise: false } as never;

describe('dump extxyz and dump yaml as native LAMMPS writes them', () => {
  it('writes the extxyz comment line with time, pbc, lattice, thermo energy, temperature and stress, and the columns that are on', async () => {
    const files = await run(INPUT);
    const text = files.get('a.extxyz') ?? '';
    const comments = text.split('\n').filter((l) => l.startsWith('Timestep=')).join('\n');
    const c = compareTextFile('a.extxyz', NATIVE_EXTXYZ_COMMENTS, comments, TOL);
    expect(c.detail).toMatch(/agree/);
    // Measured with native LAMMPS b332f28: the first atom's line is "Ar 0 0 0 -9.10383e-14 356.515 -231.26 1.5"
    expect(text.split('\n')[2]).toMatch(/^Ar 0 0 0 \S+ 356\.515 -231\.26 1\.5$/);
  });

  it('writes the yaml header, thermo block, quoted column names and the rows in the column formats', async () => {
    const files = await run(INPUT);
    const text = files.get('a.yaml') ?? '';
    const headers = text.split('\n').filter((l) => l && !/^ {2}- \[ \d/.test(l)).join('\n');
    const c = compareTextFile('a.yaml', NATIVE_YAML_HEADERS, headers, TOL);
    expect(c.detail).toMatch(/agree/);
    // Measured with native LAMMPS b332f28: the tilted box's bounding box and tilt factors, and the first atom's row
    expect(text).toContain('box:\n  - [ 0, 4.198990478456269 ]\n  - [ 0, 3.8630712401797664 ]\n  - [ 0, 3.3591923827650145 ]\n  - [ 0.8397980956912536, 0, 0.5038788574147521 ]\n');
    expect(text.split('\n').find((l) => l.startsWith('  - [ 1 ,'))).toMatch(/^ {2}- \[ 1 , 1 , Ar , 0 , 0 , 0 , [\d.e+-]+, \]$/);
  });

  it('takes dump_modify vel, forces and mass for extxyz and thermo for yaml, with native messages for a missing value', async () => {
    const base = 'units lj\nlattice fcc 0.8442\nregion box block 0 2 0 2 0 2\ncreate_box 1 box\ncreate_atoms 1 box\nmass 1 1.0\n';
    await expect(run(`${base}dump x all extxyz 5 a.xyz\ndump_modify x vel`)).rejects.toThrow('Illegal dump_modify command');
    await expect(run(`${base}dump y all yaml 5 a.yaml id x\ndump_modify y thermo`)).rejects.toThrow("expected 'yes' or 'no' after 'thermo' keyword.");
  });
});
