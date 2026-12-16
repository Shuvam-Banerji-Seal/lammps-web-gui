/**
 * Native Test: reading a build's capabilities from "lmp -h". The two fixtures are the real help text of two builds
 * (Ubuntu's lammps package, 7 Feb 2024 Update 1 with Open MPI, and the PyPI lammps wheel, 22 Jul 2025 Update 4 with
 * MPICH), with the executable path and kernel line shortened. The GPU/KOKKOS text is the 2025 one with the
 * accelerator section a GPU + KOKKOS(CUDA) build prints (docs.lammps.org/Run_options.html, -help: "print a list of
 * options compiled into this executable for each LAMMPS style").
 */
import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseHelp, versionNumber, hasStyle, describeAccelerators } from '../../native-bench/lib/help.mjs';

const fixture = (name: string) => readFileSync(join(__dirname, 'fixtures', name), 'utf8');
export const DEBIAN = fixture('help-debian.txt');
export const PIP = fixture('help-pip.txt');

/** The 2025 help text as a GPU (mixed) + KOKKOS (CUDA, OpenMP host) + INTEL build prints it. */
export const GPU_KOKKOS = PIP.replace(
  /Accelerator configuration:\n\n[\s\S]*?\n\nFFT information:/,
  [
    'Accelerator configuration:',
    '',
    'GPU package API: CUDA',
    'GPU package precision: mixed',
    'KOKKOS package API: CUDA OpenMP',
    'KOKKOS package precision: double',
    'Kokkos library version: 4.6.1',
    'INTEL package API: OpenMP',
    'INTEL package precision: single mixed double',
    'OPENMP package API: OpenMP',
    'OPENMP package precision: double',
    'OpenMP standard: OpenMP 4.5',
    '',
    'Compatible GPU present: yes',
    '',
    'FFT information:',
  ].join('\n'),
).replace(/Installed packages:\n\n/, 'Installed packages:\n\nGPU INTEL KOKKOS ');

describe('parseHelp on real builds', () => {
  it('reads the 2024 Debian build', () => {
    const c = parseHelp(DEBIAN);
    expect(c.ok).toBe(true);
    expect(c.version).toBe('7 Feb 2024');
    expect(c.update).toBe('Update 1');
    expect(c.versionNumber).toBe(20240207);
    expect(c.mpi.stub).toBe(false);
    expect(c.mpi.library).toMatch(/^Open MPI v4\.1\.6/);
    expect(c.packages).toEqual(expect.arrayContaining(['KSPACE', 'MANYBODY', 'MOLECULE', 'RIGID', 'OPENMP', 'OPT']));
    expect(c.packages).not.toContain('GPU');
    expect(c.accelerators.OPENMP).toEqual({ api: ['OpenMP'], precision: 'double', extra: { 'OpenMP standard': 'OpenMP 4.5' } });
    expect(c.styles.pair).toEqual(expect.arrayContaining(['lj/cut', 'lj/cut/omp', 'lj/cut/opt', 'eam/alloy', 'tersoff']));
    expect(c.styles.fix).toEqual(expect.arrayContaining(['nve', 'rigid', 'shake', 'box/relax']));
    expect(c.styles.kspace).toEqual(expect.arrayContaining(['pppm', 'ewald']));
    expect(c.options).toEqual(expect.arrayContaining(['-in', '-log', '-screen', '-var', '-suffix', '-package', '-kokkos', '-skiprun', '-partition', '-nocite', '-nonbuf', '-restart2data']));
    expect(c.fft.precision).toBe('double');
    expect(c.bigint).toBe('64-bit');
    expect(c.warnings).toEqual([]);
  });

  it('reads the 2025 PyPI build', () => {
    const c = parseHelp(PIP);
    expect(c.version).toBe('22 Jul 2025');
    expect(c.update).toBe('Update 4');
    expect(c.git).toBe('HEAD / stable_22Jul2025_update4');
    expect(c.mpi.library).toMatch(/^MPICH/);
    expect(c.options).toContain('-restart2info');
    expect(c.styles.pair.length).toBeGreaterThan(400);
    // style lists end at the next section: no prose words leak into them
    expect(c.styles.command).not.toContain('List');
    expect(c.styles.pair.every((s) => /^[a-z0-9/_.+-]+$/i.test(s))).toBe(true);
  });

  it('reads GPU and KOKKOS accelerator lines', () => {
    const c = parseHelp(GPU_KOKKOS);
    expect(c.accelerators.GPU).toMatchObject({ api: ['CUDA'], precision: 'mixed' });
    expect(c.accelerators.KOKKOS).toMatchObject({ api: ['CUDA', 'OpenMP'], precision: 'double' });
    expect(c.accelerators.KOKKOS.extra['Kokkos library version']).toBe('4.6.1');
    expect(c.accelerators.INTEL.precision).toBe('single mixed double');
    expect(c.packages).toEqual(expect.arrayContaining(['GPU', 'INTEL', 'KOKKOS']));
    expect(describeAccelerators(c)).toContain('GPU (CUDA, mixed precision)');
  });

  it('flags text that is not "lmp -h" output', () => {
    const c = parseHelp('bash: lmp: command not found\n');
    expect(c.ok).toBe(false);
    expect(c.warnings[0]).toMatch(/No LAMMPS version line/);
  });

  it('reads an MPI STUBS build', () => {
    const c = parseHelp(DEBIAN.replace(/^MPI v3\.1: .*$/m, 'MPI v1.0: LAMMPS MPI STUBS for LAMMPS version 7 Feb 2024'));
    expect(c.mpi.stub).toBe(true);
  });
});

describe('help helpers', () => {
  it('turns LAMMPS version strings into sortable numbers', () => {
    expect(versionNumber('7 Feb 2024')).toBe(20240207);
    expect(versionNumber('29Aug2024')).toBe(20240829);
    expect(versionNumber('stable_2Aug2023_update3')).toBe(20230802);
    expect(versionNumber('no date')).toBeNull();
  });

  it('treats a style kind the help did not list as unknown (present)', () => {
    const c = parseHelp(DEBIAN);
    expect(hasStyle(c, 'pair', 'lj/cut')).toBe(true);
    expect(hasStyle(c, 'pair', 'no/such/style')).toBe(false);
    expect(hasStyle(c, 'gizmo', 'anything')).toBe(true);
  });
});
