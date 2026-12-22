/**
 * Native Test suite: the case header grammar, the run plan (which case runs on which build and variant, and why
 * not), the native command line, and a check of every case file in native-bench/cases.
 */
import { describe, expect, it } from 'vitest';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { parseHelp } from '../../native-bench/lib/help.mjs';
import {
  parseCase, parseCompare, splitArgs, thermoKeywords, planCell, nativeCommand, nativeInput, webInput, profileFor,
  variantById, VARIANTS, FINAL_DUMP, UNSAFE_COMMANDS, type BenchCase, type Variant,
} from '../../native-bench/lib/suite.mjs';
import { loadSuiteFromDisk, CASES_DIR } from './helpers';
import { DEBIAN, GPU_KOKKOS } from './help.test';

const v = (id: string) => variantById(id) as Variant;
const deb = parseHelp(DEBIAN);
const gpu = parseHelp(GPU_KOKKOS);
const build = { id: 'b', path: '/opt/lammps/bin/lmp', launcher: 'mpirun -np {np}' };

const LJ = `# bench: LJ melt
# bench-packages: KSPACE
# bench-compare: thermo=first-last rel=1e-9 skip=press
# bench-native-args: -var t 2.5 -echo "both"
# bench-web-preamble: variable t index 2.5 | variable n index 10
# bench-expect: log has Loop time
# bench-expect: file:out.txt exists
units lj
thermo_style    custom step temp pe ke etotal press cpu
run 10
`;

describe('case headers', () => {
  it('reads every header', () => {
    const c = parseCase('units/lj', LJ);
    expect(c).toMatchObject({
      id: 'units/lj', category: 'units', name: 'lj', title: 'LJ melt', packages: ['KSPACE'],
      nativeArgs: ['-var', 't', '2.5', '-echo', 'both'], webPreamble: ['variable t index 2.5', 'variable n index 10'],
      partitions: 1, stdin: false, log: null, screen: null, variants: null, bitwiseWith: null,
      thermoKeywords: ['step', 'temp', 'pe', 'ke', 'etotal', 'press', 'cpu'],
    });
    expect(c.compare).toMatchObject({ thermo: 'first-last', rel: 1e-9, skip: ['press'], atoms: 'all', mode: 'deterministic' });
    expect(c.expect).toEqual([
      { stream: 'log', op: 'has', text: 'Loop time' },
      { stream: 'file:out.txt', op: 'exists', text: '' },
    ]);
  });

  it('rejects malformed headers', () => {
    expect(() => parseCase('x/y', '# bench-expect: log contains x\n')).toThrow(/bench-expect/);
    expect(() => parseCase('x/y', '# bench-partitions: 0\n')).toThrow(/positive integer/);
    expect(() => parseCase('x/y', '# bench-styles: lj/cut\n')).toThrow(/kind:name/);
    expect(() => parseCompare('rel=-1')).toThrow(/number >= 0/);
    expect(() => parseCompare('thermo=some')).toThrow(/thermo=some/);
    expect(() => parseCompare('colour=blue')).toThrow(/unknown key/);
    expect(parseCompare('atoms=state').atoms).toBe('state');
  });

  it('splits command-line arguments like a shell, without running one', () => {
    expect(splitArgs(`-var name "two words" -pk omp 2 'a b'`)).toEqual(['-var', 'name', 'two words', '-pk', 'omp', '2', 'a b']);
    expect(splitArgs('mpirun $(rm -rf ~) -np 2')).toEqual(['mpirun', '$(rm', '-rf', '~)', '-np', '2']);
  });

  it('takes the thermo keywords of the last thermo_style custom', () => {
    expect(thermoKeywords('thermo_style custom step pe\nthermo_style custom step temp etotal\n')).toEqual(['step', 'temp', 'etotal']);
    expect(thermoKeywords('run 10\n')).toEqual(['step', 'temp', 'epair', 'emol', 'etotal', 'press']);
  });
});

describe('run plan', () => {
  const c = parseCase('units/lj', LJ);

  it('runs the reference variants on a CPU build and skips the accelerator ones with reasons', () => {
    expect(planCell(c, v('serial'), build, deb)).toEqual({ run: true, profile: 'reference' });
    expect(planCell(c, v('mpi4'), build, deb)).toEqual({ run: true, profile: 'reordered' });
    expect(planCell(c, v('omp2'), build, deb)).toEqual({ run: true, profile: 'reordered' });
    expect(planCell(c, v('gpu'), build, deb)).toEqual({ run: false, reason: 'the build lacks the GPU package' });
    expect(planCell(c, v('kokkos-device'), build, deb)).toEqual({ run: false, reason: 'the build lacks the KOKKOS package' });
    expect(planCell(c, v('intel-mixed'), build, deb)).toEqual({ run: false, reason: 'the build lacks the INTEL package' });
  });

  it('needs an MPI library and a launcher for MPI variants', () => {
    expect(planCell(c, v('mpi2'), { ...build, launcher: undefined }, deb)).toMatchObject({ run: false, reason: expect.stringMatching(/no MPI launcher/) });
    const stub = { ...deb, mpi: { ...deb.mpi, stub: true } };
    expect(planCell(c, v('mpi2'), build, stub)).toMatchObject({ run: false, reason: expect.stringMatching(/MPI STUBS/) });
    expect(planCell(c, v('omp2'), { ...build, launcher: undefined }, stub)).toMatchObject({ run: true });
  });

  it('follows the build precision for GPU and KOKKOS', () => {
    expect(planCell(c, v('gpu'), build, gpu)).toEqual({ run: true, profile: 'mixed' });
    expect(planCell(c, v('kokkos-device'), build, gpu)).toEqual({ run: true, profile: 'reordered' });
    expect(planCell(c, v('kokkos-host'), build, gpu)).toEqual({ run: true, profile: 'reordered' });
    expect(planCell(c, v('intel-mixed'), build, gpu)).toEqual({ run: true, profile: 'mixed' });
    const single = { ...gpu, accelerators: { ...gpu.accelerators, GPU: { ...gpu.accelerators.GPU, precision: 'single' } } };
    expect(profileFor(v('gpu'), single)).toBe('single');
    const dbl = { ...gpu, accelerators: { ...gpu.accelerators, GPU: { ...gpu.accelerators.GPU, precision: 'double' } } };
    expect(profileFor(v('gpu-mpi2'), dbl)).toBe('reordered');
  });

  it('skips KOKKOS GPU on a host-only KOKKOS build', () => {
    const host = { ...gpu, accelerators: { ...gpu.accelerators, KOKKOS: { api: ['Serial'], precision: 'double', extra: {} } } };
    expect(planCell(c, v('kokkos-device'), build, host)).toMatchObject({ run: false, reason: expect.stringMatching(/without a CUDA\/HIP\/SYCL\/OpenMPTarget back end/) });
    expect(planCell(c, v('kokkos-host'), build, host)).toMatchObject({ run: true });
    expect(nativeCommand(c, v('kokkos-host'), build, host).argv).toEqual(expect.arrayContaining(['-k', 'on', 't', '1', '-sf', 'kk']));
  });

  it('honours the case limits: packages, styles, versions, variants', () => {
    const missingPkg = parseCase('a/b', '# bench-packages: ML-PACE\nrun 1\n');
    expect(planCell(missingPkg, v('serial'), build, deb)).toEqual({ run: false, reason: 'the build lacks the ML-PACE package' });
    const missingStyle = parseCase('a/b', '# bench-styles: pair:no/such\nrun 1\n');
    expect(planCell(missingStyle, v('serial'), build, deb)).toEqual({ run: false, reason: 'the build has no pair style no/such' });
    const newer = parseCase('a/b', '# bench-min-version: 22 Jul 2025\nrun 1\n');
    expect(planCell(newer, v('serial'), build, deb)).toMatchObject({ run: false, reason: expect.stringMatching(/needs LAMMPS 22 Jul 2025 or newer/) });
    const only = parseCase('a/b', '# bench-variants: serial\nrun 1\n');
    expect(planCell(only, v('mpi2'), build, deb)).toEqual({ run: false, reason: 'the case runs only as serial' });
    const skip = parseCase('a/b', '# bench-skip-variants: opt\n# bench-skip-reason: no opt style here\nrun 1\n');
    expect(planCell(skip, v('opt'), build, deb)).toEqual({ run: false, reason: 'no opt style here' });
    expect(planCell(c, v('serial'), build, parseHelp('nothing'))).toMatchObject({ run: false });
  });
});

describe('native command line', () => {
  const c = parseCase('units/lj', LJ);

  it('builds argv from the case, the variant and the build only', () => {
    const cmd = nativeCommand(c, v('mpi2-omp2'), build, deb);
    expect(cmd.argv).toEqual(['mpirun', '-np', '2', '/opt/lammps/bin/lmp', '-in', 'in.bench', '-log', 'log.lammps', '-var', 't', '2.5', '-echo', 'both', '-sf', 'omp', '-pk', 'omp', '2']);
    expect(cmd.env.OMP_NUM_THREADS).toBe('2');
    expect(cmd.np).toBe(2);
    expect(cmd.logFiles).toEqual(['log.lammps']);
  });

  it('handles stdin, -screen, -log none and partitions', () => {
    const s = parseCase('f/s', '# bench-stdin\n# bench-log: none\n# bench-screen: out.screen\nrun 1\n');
    const cmd = nativeCommand(s, v('serial'), build, deb);
    expect(cmd.argv).toEqual(['/opt/lammps/bin/lmp', '-log', 'none', '-screen', 'out.screen']);
    expect(cmd).toMatchObject({ stdin: true, logFiles: [], screenFile: 'out.screen' });
    const p = parseCase('f/p', '# bench-partitions: 2\nrun 1\n');
    const pc = nativeCommand(p, v('mpi2'), build, deb);
    expect(pc.argv.slice(0, 3)).toEqual(['mpirun', '-np', '4']);
    expect(pc.argv).toEqual(expect.arrayContaining(['-partition', '2x2']));
    expect(pc.logFiles).toEqual(['log.lammps', 'log.lammps.0', 'log.lammps.1']);
  });

  it('adds -np when the launcher has no {np}', () => {
    expect(nativeCommand(c, v('mpi4'), { ...build, launcher: 'srun --mpi=pmix' }, deb).argv.slice(0, 4)).toEqual(['srun', '--mpi=pmix', '-np', '4']);
  });

  it('appends the final dump, and the web preamble on the web side', () => {
    expect(nativeInput(c).trimEnd().endsWith(FINAL_DUMP)).toBe(true);
    expect(webInput(c).startsWith('variable t index 2.5\nvariable n index 10\n# bench: LJ melt')).toBe(true);
    const p = parseCase('f/p', '# bench-partitions: 2\nrun 1\n');
    expect(nativeInput(p)).toMatch(/variable bench_p world 0 1\nwrite_dump all custom bench_final\.\$\{bench_p\}\.dump/);
  });
});

describe('unsafe commands in custom inputs', () => {
  it.each(['shell rm -rf /', 'python source here', 'plugin load x.so', 'fix 1 all python/invoke 1 end_of_step f', 'variable x python f', '  mdi engine', 'kim init x'])('refuses %s', (line) => {
    expect(UNSAFE_COMMANDS.test(`units lj\n${line}\n`)).toBe(true);
  });
  it('lets ordinary inputs through', () => {
    expect(UNSAFE_COMMANDS.test('units lj\nprint "shell is a word"\npair_style lj/cut 2.5\n')).toBe(false);
  });
});

describe('the suite in native-bench/cases', () => {
  const suite: BenchCase[] = loadSuiteFromDisk();

  it('has the cases the module promises, with unique ids', () => {
    expect(suite.length).toBeGreaterThanOrEqual(660);
    expect(new Set(suite.map((c) => c.id)).size).toBe(suite.length);
    const cats = new Set(suite.map((c) => c.category));
    for (const k of ['units', 'pair', 'manybody', 'bonded', 'kspace', 'fix', 'compute', 'region', 'minimize', 'io', 'flags', 'commands', 'atom']) expect(cats).toContain(k);
  });

  it.each(loadSuiteFromDisk().map((c) => [c.id, c] as const))('%s is well formed', (_id, c) => {
    expect(c.title.length).toBeGreaterThan(5);
    for (const f of c.inputs) expect(existsSync(join(CASES_DIR, c.category, f)), `input ${f}`).toBe(true);
    for (const f of c.potentials) expect(existsSync(join(__dirname, '..', '..', 'third_party', 'lammps', 'potentials', f)), `potential ${f}`).toBe(true);
    expect(UNSAFE_COMMANDS.test(c.text)).toBe(false);
    if (c.bitwiseWith) expect(suite.some((x) => x.id === c.bitwiseWith)).toBe(true);
    for (const id of c.variants ?? []) expect(VARIANTS.some((x) => x.id === id)).toBe(true);
    // a case prints its numbers in full so that comparisons are not limited by the output format
    if (c.compare.thermo !== 'none') expect(c.text).toMatch(/thermo_modify\s+.*format float %\.15g/);
  });
});
