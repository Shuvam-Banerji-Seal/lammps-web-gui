/**
 * Native Test comparison logic: reading native output (thermo tables, dumps, expectations), comparing two runs
 * within a tolerance profile, and the results matrix with its exports.
 */
import { describe, expect, it } from 'vitest';
import { parseThermo, parseDump, firstError, warnings, checkExpectations } from '../../native-bench/lib/parse.mjs';
import { parseCase, FINAL_DUMP_FILE } from '../../native-bench/lib/suite.mjs';
import {
  close, relDiff, toleranceFor, sortDataSections, compareThermo, compareStatistical, blockStats, compareDump, compareTextFile, compareRuns,
  nativeOutput, type RunOutput, type NativeRunResult,
} from '../../src/nativeBench/compare';
import { buildMatrix, matrixCsv, matrixMarkdown, cellProblems, type ResultsFile } from '../../src/nativeBench/report';
import { DEBIAN } from './help.test';

const LOG = `LAMMPS (7 Feb 2024 - Update 1)
thermo_style    custom step temp pe press
Per MPI rank memory allocation (min/avg/max) = 3.1 | 3.1 | 3.1 Mbytes
   Step          Temp          PotEng         Press
         0   1.5            -6.7733681      -5.0196694
WARNING: Lost atoms? (src/thermo.cpp:1)
        10   1.4            -6.70           -4.9
Loop time of 0.01 on 1 procs for 10 steps with 500 atoms
   Step          Temp          PotEng         Press
        10   1.4            -6.70           -4.9
        20   nan            inf             -inf
Loop time of 0.01 on 1 procs for 10 steps with 500 atoms
`;

const dump = (step: number, atoms: number[][], cols = 'id type xu yu zu vx vy vz fx fy fz') => `ITEM: TIMESTEP
${step}
ITEM: NUMBER OF ATOMS
${atoms.length}
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS ${cols}
${atoms.map((a) => a.join(' ')).join('\n')}
`;

describe('reading native output', () => {
  it('reads thermo tables across runs, with warnings in between and nan/inf', () => {
    const rows = parseThermo(LOG, ['step', 'temp', 'pe', 'press']);
    expect(rows.map((r) => r.step)).toEqual([0, 10, 10, 20]);
    expect(rows[0]).toEqual({ step: 0, temp: 1.5, pe: -6.7733681, press: -5.0196694 });
    expect(rows[3].temp).toBeNaN();
    expect(rows[3].pe).toBe(Infinity);
    expect(rows[3].press).toBe(-Infinity);
    // a table with another column count is not this case's thermo
    expect(parseThermo(LOG, ['step', 'temp'])).toEqual([]);
  });

  it('reads past the lines fix colvars prints between thermo rows', () => {
    const log = ['Step Temp', '0 1.5', '10 1.2', 'Synchronizing (emptying the buffer of) trajectory file "scn.colvars.traj".',
      'Saving collective variables state to "scn.colvars.state".', '20 0.8', 'Loop time of 0.01 on 1 procs'].join('\n');
    expect(parseThermo(log, ['step', 'temp']).map((r) => r.step)).toEqual([0, 10, 20]);
  });

  it('reads multi-frame dumps', () => {
    const frames = parseDump(dump(0, [[1, 1, 0.5, 0, 0, 1, 0, 0, 0.1, 0, 0]]) + dump(10, [[1, 1, 0.6, 0, 0, 1, 0, 0, 0.2, 0, 0]]));
    expect(frames).toHaveLength(2);
    expect(frames[1]).toMatchObject({ step: 10, columns: ['id', 'type', 'xu', 'yu', 'zu', 'vx', 'vy', 'vz', 'fx', 'fy', 'fz'], box: [[0, 10], [0, 10], [0, 10]] });
    expect(frames[1].atoms[0].xu).toBe(0.6);
  });

  it('finds the first error and the warnings', () => {
    expect(firstError('x\nERROR on proc 1: Lost atoms: original 500 current 499 (src/thermo.cpp:488)\nERROR: other')).toBe('Lost atoms: original 500 current 499 (src/thermo.cpp:488)');
    expect(firstError('all fine')).toBeNull();
    expect(warnings('WARNING: a\nWARNING: b\nWARNING: a\n')).toEqual(['a', 'b']);
  });

  it('checks expectations, ignoring the echoed comment lines of the case itself', () => {
    const c = parseCase('f/x', '# bench-expect: log lacks Loop time\n# bench-expect: screen has Step\n# bench-expect: file:a.txt missing\n# bench-expect: file:log.cite exists\n');
    const log = '# bench-expect: log lacks Loop time\nunits lj\n';
    const res = checkExpectations(c.expect, { log, screen: '   Step Temp\n', files: {} }, ['log.cite']);
    expect(res.map((r) => r.ok)).toEqual([true, true, true, true]);
    const res2 = checkExpectations(c.expect, { log: `${log}Loop time of 1 on 1 procs`, screen: '', files: {} }, ['a.txt']);
    expect(res2.map((r) => r.ok)).toEqual([false, false, false, false]);
    expect(checkExpectations(c.expect.slice(0, 1), { log: null, screen: '', files: {} }, [])[0]).toMatchObject({ ok: false, detail: 'no log output' });
  });
});

describe('numbers', () => {
  it('compares with abs + rel and treats NaN and infinities strictly', () => {
    expect(close(1, 1 + 1e-9, 1e-8, 0)).toBe(true);
    expect(close(1, 1 + 1e-7, 1e-8, 0)).toBe(false);
    expect(close(0, 1e-11, 0, 1e-10)).toBe(true);
    expect(close(NaN, NaN, 1, 1)).toBe(true);
    expect(close(NaN, 1, 1, 1)).toBe(false);
    expect(close(Infinity, Infinity, 0, 0)).toBe(true);
    expect(close(Infinity, 1e308, 1, 1)).toBe(false);
    expect(relDiff(2, 1)).toBe(0.5);
    expect(relDiff(1, Infinity)).toBe(Infinity);
  });

  it('widens case tolerances by profile, and bitwise asks for identity', () => {
    const c = parseCase('a/b', '# bench-compare: rel=1e-10 abs=1e-12\nrun 1\n');
    expect(toleranceFor(c, 'reference')).toMatchObject({ bitwise: false, rel: 1e-10, abs: 1e-12 });
    expect(toleranceFor(c, 'reordered')).toMatchObject({ rel: 1e-7, atomrel: 1e-5 });
    expect(toleranceFor(c, 'mixed')).toMatchObject({ rel: 5e-4, atomrel: 5e-3 });
    expect(toleranceFor(c, 'single')).toMatchObject({ rel: 5e-3, atomrel: 5e-2 });
    expect(toleranceFor(c, 'bitwise')).toMatchObject({ bitwise: true, rel: 0 });
  });
});

describe('comparing runs', () => {
  const c = parseCase('u/lj', 'thermo_style custom step temp pe press cpu\nrun 10\n');
  const tol = toleranceFor(c, 'reference');
  const ref = parseThermo(LOG, ['step', 'temp', 'pe', 'press']).slice(0, 2);

  it('passes identical thermo and fails a changed value, naming it', () => {
    expect(compareThermo(c, ref, ref.map((r) => ({ ...r })), tol).ok).toBe(true);
    const bad = ref.map((r) => ({ ...r }));
    bad[1].pe = -6.7;
    bad[1].pe *= 1 + 1e-6;
    const ch = compareThermo(c, ref, bad, tol);
    expect(ch.ok).toBe(false);
    expect(ch.diffs?.[0].where).toBe('row 1 (step 10) pe');
    expect(compareThermo(c, ref, ref.slice(0, 1), tol).detail).toMatch(/1 thermo rows vs 2/);
  });

  it('skips timing keywords and keys the case skips, and honours keys= and thermo=', () => {
    const a = [{ step: 0, temp: 1, cpu: 0.1 }], b = [{ step: 0, temp: 1, cpu: 9.9 }];
    expect(compareThermo(c, a, b, tol).ok).toBe(true);
    const k = parseCase('a/b', '# bench-compare: keys=temp thermo=last\nrun 1\n');
    expect(compareThermo(k, [{ step: 0, temp: 1, pe: 1 }, { step: 1, temp: 2, pe: 2 }], [{ step: 0, temp: 9, pe: 9 }, { step: 1, temp: 2, pe: 7 }], tol).ok).toBe(true);
  });

  it('is bitwise when asked', () => {
    const b = toleranceFor(c, 'bitwise');
    expect(compareThermo(c, [{ step: 0, pe: 0.1 + 0.2 }], [{ step: 0, pe: 0.3 }], b).ok).toBe(false);
    expect(compareThermo(c, [{ step: 0, pe: 0.3 }], [{ step: 0, pe: 0.3 }], b).ok).toBe(true);
  });

  it('compares means statistically for stochastic runs', () => {
    const s = parseCase('a/b', '# bench-compare: mode=statistical keys=temp stat-from=0 stat-blocks=5 stat-z=4\nrun 1\n');
    const series = (m: number, phase: number) => Array.from({ length: 100 }, (_, i) => ({ step: i, temp: m + 0.05 * Math.sin(i * 0.7 + phase) }));
    expect(compareStatistical(s, series(1, 0), series(1.001, 2), tol).ok).toBe(true);
    expect(compareStatistical(s, series(1, 0), series(1.2, 2), tol).ok).toBe(false);
    expect(blockStats([1, 1, 1, 1], 2)).toEqual({ mean: 1, se: 0, n: 4 });
  });

  it('compares dumps atom by atom by id, scaled per vector', () => {
    const a = dump(10, [[1, 1, 0.5, 0.25, 0, 1, 0, 0, 100, 1e-12, 0], [2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]]);
    // atoms in another order, and a force component that is round-off next to a large one
    const b = dump(10, [[2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 0.5, 0.25, 0, 1, 0, 0, 100, 3e-12, 0]]);
    const tol6 = { ...tol, atomrel: 1e-6 };
    expect(compareDump('d', a, b, tol6).ok).toBe(true);
    const moved = dump(10, [[1, 1, 0.5001, 0.25, 0, 1, 0, 0, 100, 0, 0], [2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]]);
    const ch = compareDump('d', a, moved, tol6);
    expect(ch.ok).toBe(false);
    expect(ch.diffs?.[0].where).toBe('step 10 atom 1 xu');
    expect(compareDump('d', a, dump(20, []), tol6).detail).toBe('1 values differ beyond rel 1e-6');
    expect(compareDump('d', a, undefined, tol6).detail).toBe('this run did not write it');
    // atoms=state: forces are not compared
    const noForces = dump(10, [[1, 1, 0.5, 0.25, 0, 1, 0, 0, 0, 0, 0], [2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]]);
    expect(compareDump('d', a, noForces, tol6).ok).toBe(false);
    expect(compareDump('d', a, noForces, tol6, true).ok).toBe(true);
  });

  it('compares text files token by token and ignores the data file title and dates', () => {
    const tol6 = { ...tol, filerel: 1e-6, fileabs: 1e-12 };
    expect(compareTextFile('a.txt', '# Time-averaged data\n10 1.0 2.0\n', '# Time-averaged data\n10 1.0000000001 2.0\n', tol6).ok).toBe(true);
    expect(compareTextFile('a.txt', '10 1.0 2.0\n', '10 1.0 2.1\n', tol6).ok).toBe(false);
    // numbers inside a token (dump yaml "-2.77," and dump extxyz "Potential_energy=-631.17" or "Stress="1.5") are
    // compared within the tolerance; the words around them exactly
    expect(compareTextFile('a.yaml', '- [ 1 , -6.77336805325309, ]\n', '- [ 1 , -6.773368053253092, ]\n', tol6).ok).toBe(true);
    expect(compareTextFile('a.xyz', 'Potential_energy=-631.1745506517108 Stress="1.5 2"\n', 'Potential_energy=-631.174550651711 Stress="1.5 2"\n', tol6).ok).toBe(true);
    expect(compareTextFile('a.xyz', 'Potential_energy=-631.17\n', 'Kinetic_energy=-631.17\n', tol6).ok).toBe(false);
    expect(compareTextFile('a.yaml', '- [ 1 , 2.0, ]\n', '- [ 1 , 2.1, ]\n', tol6).ok).toBe(false);
    expect(compareTextFile('a.txt', '10 1.0\n', '10 1.0 2.0\n', tol6).detail).toBe('3 tokens vs 2 in the reference');
    expect(compareTextFile('s.data', 'LAMMPS data file via write_data, version 7 Feb 2024\n\n500 atoms\n', 'LAMMPS data file written by the web engine\n\n500 atoms\n', tol6).ok).toBe(true);
    // write_data lists atoms in the order the ranks own them
    const serial = 'x\n\n2 atoms\n\nAtoms # atomic\n\n1 1 0.5 0 0 0 0 0\n2 1 1.5 0 0 0 0 0\n\nVelocities\n\n1 0.1 0 0\n2 0.2 0 0\n';
    const mpi = 'x\n\n2 atoms\n\nAtoms # atomic\n\n2 1 1.5 0 0 0 0 0\n1 1 0.5 0 0 0 0 0\n\nVelocities\n\n2 0.2 0 0\n1 0.1 0 0\n';
    expect(compareTextFile('s.data', serial, mpi, tol6).ok).toBe(true);
    expect(sortDataSections('Bonds\n\n10 1 3 4\n2 1 1 2\n')).toBe('Bonds\n\n2 1 1 2\n10 1 3 4\n');
    // the accelerator suffix in write_data's style comments says how the run was made, not what it computed
    const omp = 'x\n\nPair Coeffs # lj/cut/omp\n\n1 1 1\n', plain = 'x\n\nPair Coeffs # lj/cut\n\n1 1 1\n';
    expect(compareTextFile('s.data', plain, omp, tol6).ok).toBe(true);
    expect(compareTextFile('s.data', plain, omp.replace('/omp', '/kk/host'), tol6).ok).toBe(true);
    expect(compareTextFile('s.data', plain, omp.replace('lj/cut/omp', 'lj/cut/coul/cut'), tol6).ok).toBe(false);
  });

  it('turns a run that failed into an error cell, and reads the second native invocation', () => {
    const ok: RunOutput = { error: null, thermo: [[{ step: 0, pe: 1 }]], files: {} };
    expect(compareRuns(c, { ...ok, error: 'Lost atoms' }, ok, 'reference').status).toBe('error');
    const native = {
      caseId: 'f/r', buildId: 'b', variantId: 'serial', argv: [], exitCode: 0, signal: null, timedOut: false, seconds: 1, error: null,
      logs: { 'log.lammps': '   Step PotEng\n 0 1\nLoop time\n' }, screen: '', stderr: '', files: {}, present: [], expectations: [],
      after: { argv: ['lmp', '-r2data', 'a', 'b'], exitCode: 1, screen: 'ERROR: Cannot open restart file a', stderr: '' },
    } satisfies NativeRunResult;
    const pc = parseCase('f/r', 'thermo_style custom step pe\nrun 0\n');
    expect(nativeOutput(pc, native)).toMatchObject({ error: 'second run (lmp -r2data a b): Cannot open restart file a', thermo: [[{ step: 0, pe: 1 }]] });
  });
});

describe('results matrix', () => {
  const lj = parseCase('units/lj', 'thermo_style custom step pe\nrun 10\n');
  const flag = parseCase('flags/nocite', '# bench-bitwise-with: units/lj\n# bench-variants: serial\nthermo_style custom step pe\nrun 10\n');
  const log = (pe: number) => `   Step PotEng\n 0 ${pe}\nLoop time\n`;
  const final = dump(10, [[1, 1, 0.5, 0, 0, 0, 0, 0, 0, 0, 0]]);
  const run = (caseId: string, variantId: string, pe: number, extra: Partial<NativeRunResult> = {}): NativeRunResult => ({
    caseId, buildId: 'deb', variantId, argv: ['lmp'], exitCode: 0, signal: null, timedOut: false, seconds: 0.5, error: null,
    logs: { 'log.lammps': log(pe) }, screen: '', stderr: '', files: { [FINAL_DUMP_FILE]: final }, present: [], expectations: [], ...extra,
  });
  const results: ResultsFile = {
    format: 'lammps-bench-results', protocol: 1, runner: '1.0.0', created: '2026-12-11T00:00:00Z', suiteHash: 'x',
    builds: [{ id: 'deb', label: 'Debian', path: 'lmp', launcher: 'mpirun -np {np}', help: DEBIAN, helpError: null }],
    runs: [
      run('units/lj', 'serial', -1),
      run('units/lj', 'mpi2', -1 * (1 + 1e-9)),
      run('units/lj', 'mpi4', -1.5),
      run('flags/nocite', 'serial', -1 * (1 + 1e-15)),
    ],
    skipped: [{ caseId: 'units/lj', buildId: 'deb', variantId: 'opt', reason: 'skipped by --variant' }],
  };
  const web = new Map<string, RunOutput>([
    ['units/lj', { error: null, thermo: [[{ step: 0, pe: -1 }]], files: { [FINAL_DUMP_FILE]: final } }],
    ['flags/nocite', { error: null, thermo: [[{ step: 0, pe: -1 }]], files: { [FINAL_DUMP_FILE]: final } }],
  ]);
  const m = buildMatrix([lj, flag], results, web);
  const cell = (caseId: string, variantId: string) => m.cells.find((x) => x.caseId === caseId && x.variantId === variantId)!;

  it('fills every cell: pass, fail against serial, bitwise twin, skip with reason', () => {
    expect(cell('units/lj', 'serial')).toMatchObject({ status: 'pass', profile: 'reference' });
    expect(cell('units/lj', 'mpi2')).toMatchObject({ status: 'pass', profile: 'reordered' });
    expect(cell('units/lj', 'mpi4').status).toBe('fail');
    expect(cell('units/lj', 'mpi4').vsSerial?.status).toBe('fail');
    expect(cell('units/lj', 'opt')).toMatchObject({ status: 'skip', reason: 'skipped by --variant' });
    // the flag case differs from its twin in the last bit: bitwise fails although the web comparison passes
    expect(cell('flags/nocite', 'serial').vsWeb?.status).toBe('pass');
    expect(cell('flags/nocite', 'serial').vsTwin?.status).toBe('fail');
    expect(cell('flags/nocite', 'mpi2')).toMatchObject({ status: 'skip', reason: 'the case runs only as serial' });
    expect(cellProblems(cell('units/lj', 'mpi4'))[0]).toMatch(/^vs web engine: thermo: 1 values differ/);
    expect(m.columns.map((c) => c.variantId)).toEqual(['serial', 'mpi2', 'mpi4', 'omp2', 'mpi2-omp2', 'opt']);
  });

  it('marks cells pending until the web side has run', () => {
    const m2 = buildMatrix([lj], results, new Map());
    expect(m2.cells.find((x) => x.variantId === 'serial')?.status).toBe('pending');
    // a failure among native runs shows without waiting for the web engine
    expect(m2.cells.find((x) => x.variantId === 'mpi4')?.status).toBe('fail');
  });

  it('exports Markdown and CSV', () => {
    const md = matrixMarkdown(m);
    expect(md).toMatch(/^# LAMMPS Web GUI native comparison/);
    expect(md).toMatch(/\| units\/lj \| ✓ \| ✓ \| ✗ \|/);
    expect(md).toMatch(/## Problems/);
    expect(md).toMatch(/Debian\*\*: LAMMPS 7 Feb 2024 \(Update 1\), MPI Open MPI/);
    const csv = matrixCsv(m).split('\n');
    expect(csv[0]).toBe('case,build,variant,status,profile,worst_thermo_rel_vs_web,worst_atom_rel_vs_web,seconds,reason_or_problems');
    expect(csv.find((l) => l.startsWith('units/lj,deb,mpi4,fail'))).toBeDefined();
  });
});
