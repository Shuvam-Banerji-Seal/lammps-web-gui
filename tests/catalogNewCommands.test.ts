import { describe, expect, it } from 'vitest';
import { COMMAND_BY_ID, defaultParams } from '../src/lammps/catalog';
import { matchLine, tokenizeLine } from '../src/lammps/scriptParser';
import { Session } from '../src/engine/interpreter';

/*
 * Commands added to the Script Builder in the 2026-12 catalog round. Each default line follows the Syntax block quoted
 * in its catalog entry (docs.lammps.org page in `doc`). Here every default line is also run through the in-browser
 * engine on a small system, followed by `run 10`, so a line the engine rejects fails this test, and every default line
 * imports back to the same command.
 */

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
velocity all create 1.0 87287 loop geom
`;

const SPHERE = `units lj
atom_style sphere
lattice sc 0.5
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
pair_style lj/cut 2.5
pair_coeff * * 1.0 1.0 2.5
velocity all create 1.0 87287 loop geom
`;

/** [catalog id, system, lines before the command, lines after it (before the run)] */
const CASES: [string, string, string, string][] = [
  ['region_cone', LJ, '', 'group cone region funnel'],
  ['region_plane', LJ, '', 'group above region floor'],
  ['region_union', LJ, 'region r1 sphere 1 1 1 1\nregion r2 sphere 4 4 4 1', 'group both region both'],
  ['region_intersect', LJ, 'region r1 block 0 3 0 3 0 3\nregion r2 block 1 4 1 4 1 4', 'group overlap region overlap'],
  ['dump_atom', LJ, '', ''],
  ['compute_temp_partial', LJ, '', 'thermo_style custom step c_tempYZ'],
  ['compute_temp_com', LJ, '', 'thermo_style custom step c_tempCOM'],
  ['compute_temp_region', LJ, 'region slab block INF INF INF INF 0 2', 'thermo_style custom step c_tempSlab'],
  ['compute_pressure', LJ, '', 'thermo_style custom step c_myPress'],
  ['compute_displace_atom', LJ, '', 'compute maxd all reduce max c_disp[4]\nthermo_style custom step c_maxd'],
  ['compute_cluster_atom', LJ, '', 'compute nc all reduce max c_clusters\nthermo_style custom step c_nc'],
  ['compute_property_atom', LJ, '', 'compute m all reduce sum c_props[3]\nthermo_style custom step c_m'],
  ['compute_chunk_atom', LJ, '', 'fix prof all ave/chunk 1 10 10 layers vx'],
  ['compute_msd_chunk', MOLECULAR, 'compute molChunk all chunk/atom molecule', 'fix msd all ave/time 1 1 10 c_msdMol[4] mode vector'],
  ['fix_ave_atom', LJ, 'fix nve all nve', ''],
  ['fix_store_state', LJ, 'fix nve all nve', ''],
  ['fix_nve_limit', LJ, '', ''],
  ['fix_nve_sphere', SPHERE, '', ''],
  ['fix_nvt_sllod', LJ, 'change_box all triclinic\nfix shear all deform 1 xy erate 0.01 remap v', ''],
  ['fix_spring_self', LJ, 'fix nve all nve', ''],
  ['fix_planeforce', LJ, 'fix nve all nve', ''],
  ['fix_lineforce', LJ, 'fix nve all nve', ''],
  ['fix_wall_region', LJ, 'fix nve all nve\nregion inside block -1 7 -1 7 -1 7', ''],
  ['fix_viscosity', LJ, 'fix nve all nve', ''],
  ['fix_thermal_conductivity', LJ, 'fix nve all nve', ''],
  ['compute_bond_local', MOLECULAR, 'create_bonds single/bond 1 1 2\nfix nve all nve', 'dump bl all local 5 bonds.local c_bondInfo[1] c_bondInfo[2]'],
  ['compute_pair_local', LJ, 'fix nve all nve', 'dump pl all local 5 pairs.local c_pairInfo[1] c_pairInfo[2]'],
  ['compute_temp_sphere', SPHERE, 'fix nve all nve/sphere', 'thermo_style custom step c_tempSphere'],
  ['compute_erotate_sphere', SPHERE, 'fix nve all nve/sphere', 'thermo_style custom step c_erot'],
];

const runScript = async (text: string) => {
  const session = new Session({ emit: () => {}, writeFile: () => {} });
  await session.execute(text);
};

describe('new Script Builder commands', () => {
  it.each(CASES)('%s: the default line runs in the engine', async (id, system, before, after) => {
    const def = COMMAND_BY_ID[id];
    expect(def, id).toBeDefined();
    const lines = def.build(defaultParams(def));
    await expect(runScript([system, before, ...lines, after, 'run 10', ''].join('\n'))).resolves.toBeUndefined();
  });

  it.each(CASES.map(([id]) => [id]))('%s: the default line imports back to the same command', (id) => {
    const def = COMMAND_BY_ID[id];
    const [lineText] = def.build(defaultParams(def));
    const m = matchLine(tokenizeLine(lineText));
    expect(m?.def.id).toBe(id);
  });

  it('imports common chunk/atom lines into the chunk editor', () => {
    for (const l of ['compute 1 all chunk/atom molecule', 'compute bin all chunk/atom bin/1d y 0.0 1.0', 'compute cchT all chunk/atom bin/1d z lower 0.05 units reduced nchunk once']) {
      expect(matchLine(tokenizeLine(l))?.def.id, l).toBe('compute_chunk_atom');
    }
  });

  it('emits the documented lines', () => {
    const b = (id: string, p: Record<string, string> = {}) => COMMAND_BY_ID[id].build({ ...defaultParams(COMMAND_BY_ID[id]), ...p })[0];
    expect(b('region_cone')).toBe('region funnel cone z 5 5 1 4 0 10');
    expect(b('region_plane', { side: 'out' })).toBe('region floor plane 0.0 0.0 0.0 0.0 0.0 1.0 side out');
    expect(b('region_union', { n: '3', regions: 'a b c' })).toBe('region both union 3 a b c');
    expect(b('dump_atom')).toBe('dump atomtraj all atom 1000 dump.lammpstrj');
    expect(b('compute_temp_partial')).toBe('compute tempYZ all temp/partial 0 1 1');
    expect(b('fix_spring_self')).toBe('fix tether all spring/self 10.0');
    expect(b('fix_spring_self', { dir: 'xy' })).toBe('fix tether all spring/self 10.0 xy');
    expect(b('fix_nvt_sllod')).toBe('fix sllod all nvt/sllod temp 1.0 1.0 1.0');
    expect(b('fix_wall_region', { style: 'morse', args: '1.0 2.0 1.5 3.0' })).toBe('fix container all wall/region inside morse 1.0 2.0 1.5 3.0');
    expect(b('fix_viscosity')).toBe('fix mpVisc all viscosity 100 x z 20');
    expect(b('fix_thermal_conductivity')).toBe('fix mpHeat all thermal/conductivity 100 z 20');
    expect(b('compute_chunk_atom')).toBe('compute layers all chunk/atom bin/1d z lower 0.05 units reduced');
    // molecule and type chunks take no bin arguments, whatever the bin fields still hold
    expect(b('compute_chunk_atom', { style: 'molecule', keywords: 'nchunk once' })).toBe('compute layers all chunk/atom molecule nchunk once');
    expect(b('compute_chunk_atom', { style: 'type', units: '' })).toBe('compute layers all chunk/atom type');
    expect(b('compute_temp_sphere')).toBe('compute tempSphere all temp/sphere');
    expect(b('compute_temp_sphere', { dof: 'rotate' })).toBe('compute tempSphere all temp/sphere dof rotate');
    expect(b('compute_pair_local', { values: 'dist eng cutoff radius' })).toBe('compute pairInfo all pair/local dist eng cutoff radius');
  });

  it('the dump editor writes no attributes for an xyz dump, and offers yaml', async () => {
    const b = (p: Record<string, string>) => COMMAND_BY_ID.dump_custom.build({ ...defaultParams(COMMAND_BY_ID.dump_custom), ...p })[0];
    expect(b({ style: 'xyz', file: 'traj.xyz' })).toBe('dump traj all xyz 1000 traj.xyz');
    expect(b({ style: 'yaml', file: 'traj.yaml' })).toBe('dump traj all yaml 1000 traj.yaml id type x y z vx vy vz');
    for (const style of ['xyz', 'yaml']) {
      await expect(runScript([LJ, b({ style, file: `t.${style}` }), 'fix nve all nve', 'run 10', ''].join('\n'))).resolves.toBeUndefined();
    }
    expect(matchLine(tokenizeLine('dump traj all yaml 1000 traj.yaml id type x y z'))?.def.id).toBe('dump_custom');
  });
});
