/**
 * The accelerated run loop (src/engine/run/accel.ts) against the CPU engine: the GPU computes the pair forces only, so
 * everything else a run reads (neighbor lists, torques, a sub-style's share, single pairs) must be there as on the CPU
 * path. The GPU is a stand-in that computes the same laws in fp64 (gpuStandIn.ts), so the two agree to round-off.
 * ORACLE_GPU=1 (or =resident) npx vitest run tests/engineOracle runs all oracle cases that way.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Session } from '../src/engine/interpreter';
import type { System } from '../src/engine/system';
import { GpuStandIn } from './gpuStandIn';

interface Out { rows: Record<string, number>[]; log: string; calls: number; made: number }

const run = async (script: string, gpu?: GpuStandIn): Promise<Out> => {
  const rows: Record<string, number>[] = [];
  let log = '', error = '';
  const session = new Session({
    emit: (e) => {
      if (e.kind === 'thermo') rows.push(e.row as unknown as Record<string, number>);
      else if (e.kind === 'log') log += `${e.text}\n`;
      else if (e.kind === 'error') error = e.message;
    },
    writeFile: () => {},
  }, gpu);
  try { await session.execute(script); } catch (e) { throw new Error(error || String(e)); }
  return { rows, log, calls: gpu?.calls ?? 0, made: (session as unknown as { sys: System }).sys.nb.madeOnRead };
};

const same = (cpu: Out, gpu: Out, tol = 1e-9): void => {
  expect(gpu.rows.length).toBe(cpu.rows.length);
  expect(cpu.rows.length).toBeGreaterThan(1);
  cpu.rows.forEach((row, r) => {
    for (const [k, v] of Object.entries(row)) expect(Math.abs(gpu.rows[r][k] - v) / Math.max(1, Math.abs(v)), `row ${r} ${k}: ${gpu.rows[r][k]} vs ${v}`).toBeLessThan(tol);
  });
};

/** Runs on both; the GPU run must have used the stand-in. */
const both = async (script: string, o: { resident?: boolean; tol?: number } = {}): Promise<{ cpu: Out; gpu: Out }> => {
  const cpu = await run(script), gpu = await run(script, new GpuStandIn({ resident: o.resident ?? false }));
  expect(gpu.calls).toBeGreaterThan(0);
  same(cpu, gpu, o.tol);
  return { cpu, gpu };
};
/** The run must stay on the CPU, saying why. */
const staysOnCpu = async (script: string, why: RegExp): Promise<void> => {
  const cpu = await run(script), gpu = await run(script, new GpuStandIn());
  expect(gpu.calls).toBe(0);
  expect(gpu.log).toMatch(why);
  same(cpu, gpu);
};

const melt = (extra: string, columns: string, tail = 'thermo 10\nrun 30\n') => `units lj
atom_style ${/torque|omega/.test(extra) ? 'sphere' : 'atomic'}
lattice fcc 0.8442
region box block 0 5 0 5 0 5
create_box 2 box
create_atoms 1 box
${/torque|omega/.test(extra) ? 'set type 1 diameter 1.0\nset type 1 density 1.9\n' : 'mass * 1.0\n'}set group all type/fraction 2 0.4 5511
velocity all create 1.44 87287 loop geom
pair_style lj/cut 2.5
pair_coeff * * 1.0 1.0 2.5
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
${extra}
thermo_style custom step temp pe press ${columns}
${tail}`;

describe('computes and fixes that read the neighbor lists of a run on the GPU', () => {
  it.each([
    ['rdf', 'fix 1 all nve\ncompute c all rdf 20', 'c_c[10][2] c_c[15][3]'],
    ['ackland/atom', 'fix 1 all nve\ncompute a all ackland/atom\ncompute c all reduce sum c_a', 'c_c'],
    ['composition/atom', 'fix 1 all nve\ncompute a all composition/atom\ncompute c all reduce sum c_a[1] c_a[2]', 'c_c[1] c_c[2]'],
    ['group/group', 'fix 1 all nve\ngroup g1 type 1\ngroup g2 type 2\ncompute c g1 group/group g2', 'c_c c_c[1]'],
    ['pair/local', 'fix 1 all nve\ncompute p all pair/local eng\ncompute c all reduce sum c_p inputs local', 'c_c'],
    ['stress/mop', 'fix 1 all nve\ncompute c all stress/mop x 2.0 total', 'c_c[1] c_c[2]'],
  ])('compute %s', async (_name, extra, columns) => {
    await both(melt(extra, columns));
  });

  it('gives them the lists of the last build, not of the step that reads them', async () => {
    // As native LAMMPS does, the half list of the build says which periodic copy of a pair near the box edge counts, and
    // compute stress/spherical bins its force there: rows between builds would differ
    await both(melt('fix 1 all nvt temp 1.4 1.4 0.2\nfix 2 all recenter INIT INIT INIT\ncompute c all stress/spherical 4 4 4 0.5 5', 'c_c[8][6] c_c[9][7] c_c[10][8]', 'thermo 7\nrun 63\n'));
  });

  it('also when the box changes between builds', async () => {
    await both(melt('fix 1 all npt temp 1.4 1.4 0.2 iso 2.0 6.0 0.4\ncompute c all rdf 20 cutoff 2.0', 'vol c_c[10][2] c_c[15][3]', 'thermo 7\nrun 42\n'));
  });

  it('makes none for a run that reads none', async () => {
    const { gpu } = await both(melt('fix 1 all nve', ''));
    expect(gpu.made).toBe(0);
  });

  it('works between whole steps on the GPU', async () => {
    const { gpu } = await both(melt('fix 1 all nve\ncompute c all rdf 20', 'c_c[10][2]'), { resident: true });
    expect(gpu.made).toBeGreaterThan(0);
  });

  it('gives the single pairs of a Coulomb style their constant from the first step on', async () => {
    const script = melt('fix 1 all nve\ngroup g1 type 1\ngroup g2 type 2\ncompute c g1 group/group g2', 'c_c')
      .replace('atom_style atomic', 'atom_style charge').replace('units lj', 'units lj\ndielectric 0.05')
      .replace('pair_style lj/cut 2.5', 'set type 1 charge 0.4\nset type 2 charge -0.6\npair_style lj/cut/coul/cut 2.5');
    await both(script);
  });
});

describe('forces of a run on the GPU', () => {
  it('starts the torques at zero every step', async () => {
    await both(melt('fix 1 all nve/sphere\nfix 2 all addtorque/atom 0.3 0.0 0.1\ncompute r all erotate/sphere', 'c_r'));
  });

  it('keeps the z differences once a thermostat moves atoms off the plane of a 2d system', async () => {
    const script = (extra: string) => `units lj\ndimension 2\natom_style atomic\nlattice sq2 0.8442\nregion b block 0 10 0 10 -0.1 0.1\ncreate_box 1 b\ncreate_atoms 1 box
mass 1 1.0\nvelocity all create 1.44 87287 loop geom\npair_style lj/cut 2.5\npair_coeff 1 1 1.0 1.0 2.5\nfix 1 all nve\n${extra}thermo 5\nrun 20\n`;
    const { gpu } = await both(script('fix 2 all temp/csld 0.9 0.9 0.2 777\n'));
    expect(gpu.log).toMatch(/left the z = 0 plane/);
    // fix deposit inserts atoms off the plane, and fix enforce2d changes the forces of those steps
    expect((await both(readFileSync('tests/oracle/w433deposit_2d_global_local.in', 'utf8'))).gpu.log).toMatch(/left the z = 0 plane/);
    for (const resident of [false, true]) expect((await both(script(''), { resident })).gpu.log).not.toMatch(/z = 0 plane/);
    // a z velocity: the whole-step kernel would move the atoms off the plane without seeing it
    await both(script('set atom 1 vz -0.8\n'), { resident: true });
  });
});

describe('runs that need the CPU pair term', () => {
  const hybrid = melt('fix 1 all nve', 'c_c').replace('pair_style lj/cut 2.5\npair_coeff * * 1.0 1.0 2.5', 'pair_style hybrid lj/cut 2.5 morse 2.5\npair_coeff 1 1 lj/cut 1.0 1.0\npair_coeff 1 2 morse 1.0 2.0 1.1\npair_coeff 2 2 lj/cut 0.8 1.0');

  it('a compute of one sub-style of pair hybrid', async () => {
    await staysOnCpu(hybrid.replace('fix 1 all nve', 'fix 1 all nve\ncompute c all pair lj/cut'), /compute pair of one sub-style/);
    await staysOnCpu(hybrid.replace('fix 1 all nve', 'fix 1 all nve\ncompute c all pressure NULL pair/hybrid morse'), /compute pressure of one sub-style/);
    // the whole hybrid is computed on the GPU
    await both(hybrid.replace(' c_c', ''));
  });

  it('comm_modify group', async () => {
    await staysOnCpu(readFileSync('tests/oracle/w479comm_border_group.in', 'utf8'), /comm_modify group/);
  });

  it('fix pafi, which reads the forces on the ghost atoms', async () => {
    await staysOnCpu(readFileSync('tests/oracle/w155mx_pafi_dyn.in', 'utf8'), /fix pafi/);
  });

  it('bonds longer than the ghost cutoff', async () => {
    const chain = (length: number) => `units lj\natom_style bond\nregion b block 0 12 0 12 0 12\ncreate_box 1 b bond/types 1 extra/bond/per/atom 2 extra/special/per/atom 4
create_atoms 1 single 0.5 6 6\ncreate_atoms 1 single ${12.5 - length} 6 6\ncreate_atoms 1 single 5 5 5\ncreate_atoms 1 single 5 6.1 5\nmass 1 1.0
velocity all create 0.1 4928 loop geom\npair_style lj/cut 1.5\npair_coeff 1 1 1.0 1.0\nbond_style harmonic\nbond_coeff 1 5.0 1.2\ncreate_bonds single/bond 1 1 2\ncreate_bonds single/bond 1 3 4
fix 1 all nve\nthermo_style custom step pe ebond press\nthermo 5\nrun 10\n`;
    await both(chain(1.3));
    await staysOnCpu(chain(3.0), /bonded terms longer than the ghost cutoff/);
  });
});
