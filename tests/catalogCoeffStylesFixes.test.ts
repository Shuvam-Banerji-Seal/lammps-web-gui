import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ALL_COMMANDS, COMMAND_BY_ID, defaultParams } from '../src/lammps/catalog';
import { matchLine, tokenizeLine } from '../src/lammps/scriptParser';
import { Session } from '../src/engine/interpreter';

/*
 * The pair styles, computes and fixes added to the Script Builder after the 2026-12 gap review.
 * Each editor's line is (1) run through the in-browser engine on a small system, (2) imported back to the same editor,
 * and (3) where a native-parity case (tests/oracle, checked against native LAMMPS b332f28 by engineOracle.test.ts)
 * uses the same command, the editor is shown to write that case's line exactly, so the line is one native LAMMPS runs.
 */

const ORACLE = join(__dirname, 'oracle');

const LJ = `units lj
atom_style atomic
lattice fcc 0.8442
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
mass 1 1.0
pair_style lj/cut 2.5
pair_coeff * * 1.0 1.0 2.5
velocity all create 1.0 87287 loop geom
`;

const TOPOLOGY = `units lj
atom_style molecular
lattice sc 0.5
region box block 0 4 0 4 0 4
create_box 1 box bond/types 1 angle/types 1 dihedral/types 1 improper/types 1 extra/bond/per/atom 2 extra/special/per/atom 4
create_atoms 1 box
mass 1 1.0
set atom * mol 1
pair_style lj/cut 2.5
pair_coeff * * 1.0 1.0 2.5
bond_style harmonic
angle_style harmonic
dihedral_style harmonic
improper_style harmonic
create_bonds single/bond 1 1 2
velocity all create 1.0 87287 loop geom
`;

const MOLECULAR = `units lj
atom_style bond
lattice sc 0.5
region box block 0 4 0 4 0 4
create_box 1 box bond/types 1 extra/bond/per/atom 2
create_atoms 1 box
mass 1 1.0
set atom * mol 1
pair_style lj/cut 2.5
pair_coeff * * 1.0 1.0 2.5
bond_style harmonic
bond_coeff 1 100.0 1.0
create_bonds single/bond 1 1 2
velocity all create 1.0 87287 loop geom
`;

const CHARGED = `units real
atom_style full
lattice sc 4.0
region box block 0 4 0 4 0 4
create_box 2 box
region left block 0 1.9 INF INF INF INF
region right block 1.9 4 INF INF INF INF
create_atoms 1 region left
create_atoms 2 region right
mass * 12.0
set type 1 charge 0.5
set type 2 charge -0.5
velocity all create 300.0 87287 loop geom
`;

const SPHERE = `units lj
atom_style sphere
boundary p p f
lattice sc 0.5
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
displace_atoms all move 0 0 1 units box
pair_style lj/cut 2.5
pair_coeff * * 1.0 1.0 2.5
velocity all create 1.0 87287 loop geom
`;

const ELLIPSOID = `units lj
atom_style ellipsoid
lattice sc 0.5
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
set group all shape 1.0 0.8 0.6
set group all density 1.0
set group all quat/random 18238
pair_style lj/cut 2.5
pair_coeff * * 1.0 1.0 2.5
velocity all create 1.0 87287 loop geom
`;

const TIP4P = `units real
atom_style full
read_data w12tip4p_long_water.data
`;

const TIP4P_AFTER = `pair_coeff 1 1 0.1852 3.1589
pair_coeff 1 2 0.0 1.0
pair_coeff 2 2 0.0 1.0
bond_style harmonic
bond_coeff 1 450.0 0.9572
angle_style harmonic
angle_coeff 1 55.0 104.52
kspace_style pppm/tip4p 1.0e-4
fix 1 all shake 1.0e-6 200 0 b 1 a 1
fix 2 all nve`;

/** [catalog id, param overrides, system, lines before the command, lines after it (before the run)] */
// The four coeff editors predate this file; they are run here with the coefficients of the topology system's harmonic styles.
const CASES: [string, Record<string, string>, string, string, string][] = [
  ['bond_coeff', { coeffs: '100.0 1.0' }, TOPOLOGY, '', 'angle_coeff 1 50.0 109.47\ndihedral_coeff 1 1.0 1 3\nimproper_coeff 1 10.0 0.0\nfix nve all nve'],
  ['angle_coeff', { coeffs: '50.0 109.47' }, TOPOLOGY, 'bond_coeff 1 100.0 1.0', 'dihedral_coeff 1 1.0 1 3\nimproper_coeff 1 10.0 0.0\nfix nve all nve'],
  ['dihedral_coeff', { coeffs: '1.0 1 3' }, TOPOLOGY, 'bond_coeff 1 100.0 1.0\nangle_coeff 1 50.0 109.47', 'improper_coeff 1 10.0 0.0\nfix nve all nve'],
  ['improper_coeff', { coeffs: '10.0 0.0' }, TOPOLOGY, 'bond_coeff 1 100.0 1.0\nangle_coeff 1 50.0 109.47\ndihedral_coeff 1 1.0 1 3', 'fix nve all nve'],
  ['pair_style_charmm', {}, CHARGED, '', 'pair_coeff * * 0.1 3.0\nkspace_style pppm 1.0e-4\nfix nve all nve'],
  ['pair_style_tip4p', { cutoff: '8.5' }, TIP4P, '', TIP4P_AFTER],
  ['pair_style_popular', { style: 'lj/class2', args: '2.5' }, LJ, '', 'pair_coeff * * 1.0 1.0\nfix nve all nve'],
  ['pair_style_popular', { style: 'lj/class2/coul/long', args: '8.5' }, CHARGED, '', 'pair_coeff * * 0.1 3.0\nkspace_style pppm 1.0e-4\nfix nve all nve'],
  ['pair_style_popular', { style: 'harmonic/cut' }, LJ, '', 'pair_coeff * * 1.0 1.0\nfix nve all nve'],
  ['kspace_style', { style: 'pppm/cg' }, CHARGED, 'pair_style lj/cut/coul/long 8.0\npair_coeff * * 0.1 3.0', 'fix nve all nve'],
  ['compute_pe', {}, LJ, 'fix nve all nve', 'thermo_style custom step c_myPE'],
  ['compute_pe', { keywords: 'pair' }, LJ, 'fix nve all nve', 'thermo_style custom step c_myPE'],
  ['compute_ke', {}, LJ, 'fix nve all nve', 'thermo_style custom step c_myKE'],
  ['compute_temp_asphere', {}, ELLIPSOID, 'fix nve all nve/asphere', 'thermo_style custom step c_tempAsphere'],
  ['compute_temp_asphere', { dof: 'rotate' }, ELLIPSOID, 'fix nve all nve/asphere', 'thermo_style custom step c_tempAsphere'],
  ['compute_erotate_asphere', {}, ELLIPSOID, 'fix nve all nve/asphere', 'thermo_style custom step c_erotAsphere'],
  ['fix_adapt', {}, LJ, 'variable eps equal ramp(1.0,0.5)\nfix nve all nve', ''],
  ['fix_adapt', { n: '0', keywords: 'scale yes reset yes', args: 'lj/cut sigma * * v_s' }, LJ, 'variable s equal 0.98\nfix nve all nve', ''],
  ['fix_nve_asphere', {}, ELLIPSOID, '', ''],
  ['fix_wall_gran', {}, SPHERE, 'fix nve all nve/sphere', ''],
  ['fix_freeze', {}, SPHERE, 'fix nve all nve/sphere', ''],
  ['fix_rattle', { group: 'all', args: 'b 1' }, MOLECULAR, 'fix nve all nve', ''],
];

const runScript = async (text: string) => {
  const session = new Session({ emit: () => {}, writeFile: () => {} });
  session.addFile('w12tip4p_long_water.data', readFileSync(join(ORACLE, 'w12tip4p_long_water.data'), 'utf8'));
  await session.execute(text);
};

const build = (id: string, p: Record<string, string> = {}) => {
  const def = COMMAND_BY_ID[id];
  expect(def, id).toBeDefined();
  return def.build({ ...defaultParams(def), ...p });
};

/** The first line of an oracle case that starts like `start`, with its whitespace runs made single spaces. */
const oracleLine = (file: string, start: string): string => {
  const lines = readFileSync(join(ORACLE, file), 'utf8').split('\n').map((l) => l.trim().replace(/\s+/g, ' '));
  const hit = lines.find((l) => l.startsWith(start));
  expect(hit, `${file}: ${start}`).toBeDefined();
  return hit as string;
};

describe('coefficient editors, pair styles, computes and fixes', () => {
  it.each(CASES)('%s %o: the line runs in the engine', async (id, p, system, before, after) => {
    const lines = build(id, p);
    await expect(runScript([system, before, ...lines, after, 'run 10', ''].join('\n'))).resolves.toBeUndefined();
  }, 60000);

  it.each(CASES)('%s %o: the line imports back to the same editor', (id, p) => {
    const [lineText] = build(id, p);
    expect(matchLine(tokenizeLine(lineText))?.def.id, lineText).toBe(id);
  });

  it('writes the lines of native-parity cases', () => {
    const same: [string, Record<string, string>, string, string][] = [
      ['bond_coeff', { coeffs: '450.0 0.9572' }, 'w12tip4p_long.in', 'bond_coeff'],
      ['angle_coeff', { coeffs: '55.0 104.52' }, 'w12tip4p_long.in', 'angle_coeff'],
      ['dihedral_coeff', { coeffs: '1.5 -1 3' }, 'hybrid_molecular.in', 'dihedral_coeff'],
      ['improper_coeff', { coeffs: '12.0 20.0' }, 'hybrid_molecular.in', 'improper_coeff'],
      ['pair_style_charmm', {}, 'w13dihcharmm_long.in', 'pair_style'],
      ['pair_style_tip4p', { cutoff: '8.5' }, 'w12tip4p_long.in', 'pair_style'],
      ['pair_style_popular', { style: 'lj/class2/coul/long', args: '8.5' }, 'w114cf_nylon_stab_long.in', 'pair_style'],
      ['pair_style_popular', { style: 'harmonic/cut' }, 'w17harmcut.in', 'pair_style'],
      ['pair_style_popular', { style: 'sw/mod' }, 'w22pot_sw_mod_mos.in', 'pair_style'],
      ['pair_style_popular', { style: 'pace' }, 'pace_yaml_multi.in', 'pair_style'],
      ['compute_pe', { id: 'mype', keywords: 'pair' }, 'variables_control.in', 'compute mype'],
      ['compute_ke', { id: 'myke' }, 'variables_control.in', 'compute myke'],
      ['compute_temp_asphere', { id: 'temp' }, 'w133mf_region_ees.in', 'compute temp'],
      ['compute_erotate_asphere', { id: '1' }, 'w105cf_erotate_line.in', 'compute 1 all erotate'],
      ['fix_adapt', { id: 'soft', args: 'soft a * * v_prefactor' }, 'w79srd_dimer.in', 'fix soft'],
      ['fix_nve_asphere', { id: '1' }, 'w122m_langevin_angmom.in', 'fix 1 all nve/asphere'],
      ['fix_wall_gran', { id: '3', fparams: '2000.0 700.0 50.0 30.0 0.5 1' }, 'w6wgran_freeze.in', 'fix 3 all wall/gran'],
      ['fix_freeze', { id: 'frz', group: 'ps' }, 'w45gm_example_sync_verlet.in', 'fix frz'],
      ['fix_rattle', { id: '2', group: 'all', tol: '1.0e-12', iter: '400' }, 'w29ehex_rattle_constrain.in', 'fix 2 all rattle'],
    ];
    for (const [id, p, file, start] of same) expect(build(id, p)[0], `${id} vs ${file}`).toBe(oracleLine(file, start));
  });

  it('gives every Script Builder command its own id', () => {
    const ids = ALL_COMMANDS.map((d) => d.id);
    expect(ids.filter((id, i) => ids.indexOf(id) !== i)).toEqual([]);
  });

  it('emits the documented default lines', () => {
    expect(build('bond_coeff')).toEqual([]);
    expect(build('dihedral_coeff', { types: '*', coeffs: '1.0 1 3' })[0]).toBe('dihedral_coeff * 1.0 1 3');
    expect(build('pair_style_charmm')[0]).toBe('pair_style lj/charmm/coul/long 8.0 10.0');
    expect(build('pair_style_charmm', { coul: '12.0' })[0]).toBe('pair_style lj/charmm/coul/long 8.0 10.0 12.0');
    expect(build('pair_style_tip4p', { cutoff2: '12.0' })[0]).toBe('pair_style lj/cut/tip4p/long 1 2 1 1 0.1546 10.0 12.0');
    expect(build('compute_pe')[0]).toBe('compute myPE all pe');
    expect(build('compute_temp_asphere', { dof: 'all' })[0]).toBe('compute tempAsphere all temp/asphere dof all');
    expect(build('fix_adapt')[0]).toBe('fix ramp all adapt 1 pair lj/cut epsilon * * v_eps');
    expect(build('fix_wall_gran')[0]).toBe('fix floor all wall/gran hooke/history 2000.0 NULL 50.0 NULL 0.5 0 zplane 0.0 NULL');
    expect(build('kspace_style', { style: 'pppm/cg' })[0]).toBe('kspace_style pppm/cg 1.0e-4');
  });
});
