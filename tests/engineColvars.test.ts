import { describe, expect, it } from 'vitest';
import { Session } from '../src/engine/interpreter';
import type { EngineEvent } from '../src/engine/types';

/*
 * fix colvars (src/engine-gpl/colvars/): what the port refuses, each with an error that names it, and the shell form of
 * rm that examples/PACKAGES/colvars uses. The values are checked against native LAMMPS by tests/oracle/w762cv_*.in.
 */

const newSession = () => {
  const events: EngineEvent[] = [];
  const session = new Session({ emit: (e) => events.push(e) });
  return { session, events };
};

const BOX = `units lj
atom_modify map array
lattice fcc 0.8442
region box block 0 2 0 2 0 2
create_box 1 box
create_atoms 1 box
mass 1 1.0
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
fix 1 all nve
`;

const config = (body: string) => `colvarsTrajFrequency 1\ncolvar {\n  name d\n  distance {\n    group1 { atomNumbers 1 2 }\n    group2 { atomNumbers 3 }\n  }\n}\n${body}`;

const run = async (files: Record<string, string>, script: string): Promise<{ events: EngineEvent[]; error: string | null; session: Session }> => {
  const { session, events } = newSession();
  for (const [n, t] of Object.entries(files)) session.addFile(n, t);
  try {
    await session.execute(script);
    return { events, error: null, session };
  } catch (e) {
    return { events, error: (e as Error).message, session };
  }
};

describe('fix colvars: the supported subset and its refusals', () => {
  it('runs a distance with a harmonic restraint and reports f_ID and f_ID[1][1]', async () => {
    const { events, error } = await run({ 'a.colvars': config('harmonic {\n  colvars d\n  centers 1.0\n  forceConstant 2.0\n}\n') },
      `${BOX}fix 2 all colvars a.colvars\nthermo_style custom step f_2 f_2[1][1]\nrun 0\n`);
    expect(error).toBeNull();
    const row = events.find((e): e is Extract<EngineEvent, { kind: 'thermo' }> => e.kind === 'thermo')!.row;
    const d = row['f_2[1][1]'];
    expect(d).toBeGreaterThan(0.5);
    // the scalar is the bias energy 0.5 k (d - d0)^2, extensive (thermo normalizes by the 32 atoms in lj units)
    expect(row.f_2).toBeCloseTo((0.5 * 2.0 * (d - 1.0) ** 2) / 32, 14);
  });

  it('refuses a component, a bias and a keyword outside the subset, naming them', async () => {
    const cn = await run({ 'a.colvars': 'colvar {\n  name t\n  inertia {\n    atoms { atomNumbers 1 2 3 }\n  }\n}\n' },
      `${BOX}fix 2 all colvars a.colvars\nrun 0\n`);
    expect(cn.error).toMatch(/Colvars component "inertia" is not supported by the browser engine \(supported: distance, distanceVec, distanceZ, distanceXY, angle, dihedral, cartesian, gyration, coordNum, selfCoordNum, groupCoord, rmsd, orientation, orientationAngle, orientationProj, tilt, spinAngle, eulerPhi, eulerPsi, eulerTheta\)/);
    // rmsd (colvar::rmsd::init): reference positions are required and must match the group
    const rm = (body: string) => run({ 'a.colvars': `colvar {\n  name r\n  rmsd {\n${body}  }\n}\n` }, `${BOX}fix 2 all colvars a.colvars\nrun 0\n`);
    expect((await rm('    atoms { atomNumbers 1 2 3 }\n')).error).toMatch(/no reference positions for RMSD; use either refPositions of refPositionsFile/);
    expect((await rm('    atoms { atomNumbers 1 2 3 }\n    refPositions (0,0,0) (1,0,0)\n')).error)
      .toMatch(/the number of reference positions provided \(2\) does not match the number of atoms of group "atoms" \(3\)/);
    expect((await rm('    atoms { atomNumbers 1 2 3 }\n    refPositions (0,0,0) (1,0,0) (0,1,0)\n')).error).toBeNull();
    // orientation components (colvar::orientation::init): reference coordinates are required and must match the group
    const or = (body: string) => run({ 'a.colvars': `colvar {\n  name o\n  orientationAngle {\n${body}  }\n}\n` }, `${BOX}fix 2 all colvars a.colvars\nrun 0\n`);
    expect((await or('    atoms { atomNumbers 1 2 3 }\n')).error).toMatch(/must define a set of reference coordinates/);
    expect((await or('    atoms { atomNumbers 1 2 3 }\n    refPositions (0,0,0) (1,0,0)\n')).error).toMatch(/reference positions do not match the number of requested atoms/);
    expect((await or('    atoms { atomNumbers 1 2 3 }\n    refPositions (0,0,0) (1,0,0) (0,1,0)\n')).error).toBeNull();
    const abf = await run({ 'a.colvars': config('abf {\n  colvars d\n}\n') }, `${BOX}fix 2 all colvars a.colvars\nrun 0\n`);
    expect(abf.error).toMatch(/Colvars bias "abf" is not supported by the browser engine \(supported: harmonic, harmonicWalls, metadynamics\)/);
    // colvarbias_meta::init: "Error: hillWeight must be provided, and a positive number."
    const meta = await run({ 'a.colvars': config('metadynamics {\n  colvars d\n}\n') }, `${BOX}fix 2 all colvars a.colvars\nrun 0\n`);
    expect(meta.error).toMatch(/hillWeight must be provided, and a positive number/);
    const kw = await run({ 'a.colvars': config('harmonic {\n  colvars d\n  centers 1.0\n  springiness 3\n}\n') }, `${BOX}fix 2 all colvars a.colvars\nrun 0\n`);
    expect(kw.error).toMatch(/keyword "springiness" is not supported, or not recognized in this context/);
  });

  // Measured with native LAMMPS b332f28: each configuration below gives the "colvars: ..." line quoted here, or runs
  it('reads the fit of an atom group as the library does (parse_fitting_options)', async () => {
    const REF3 = 'refPositions (0,0,0) (1,0,0) (0,1,0)\n';
    const go = (fit: string, atoms = 'atomNumbers 1 2 3') => run(
      { 'a.colvars': `colvar {\n  name d\n  distance {\n    group1 {\n${atoms}\n${fit}    }\n    group2 { atomNumbers 9 10 }\n  }\n}\n` },
      `${BOX}fix 2 all colvars a.colvars\nthermo_style custom step f_2[1][1]\nrun 0\n`);
    const logged = (r: { events: EngineEvent[] }) => r.events.map((e) => (e.kind === 'log' ? e.text : '')).join('\n');
    // the fit's own keywords are read only when the group is fitted: without a fit they are errors, not ignored
    expect((await go('fittingGroup { atomNumbers 5 6 7 }\n')).error).toMatch(/keyword "fittingGroup" is not supported, or not recognized in this context/);
    expect((await go(REF3)).error).toMatch(/keyword "refPositions" is not supported, or not recognized in this context/);
    // enableFitGradients is always read
    expect((await go('enableFitGradients off\n')).error).toBeNull();
    expect((await go('centerToOrigin on\ncenterToReference off\nrefPositions (0,0,0)\n')).error).toMatch(/centerToReference may not be disabled if centerToOriginis enabled\./);
    expect((await go('centerToReference on\n')).error).toMatch(/no reference positions provided/);
    expect((await go('rotateToReference on\nrefPositions (0,0,0) (1,0,0)\n')).error)
      .toMatch(/the number of reference positions provided\(2\) does not match the number of atoms within "group1" \(3\): to perform a rotational fit, these numbers should be equal/);
    expect((await go('centerToReference on\nrefPositions (0,0,0)\n', 'dummyAtom (1,1,1)')).error).toMatch(/centerToReference or rotateToReference cannot be defined for a dummy atom/);
    // refPositionsGroup, the old name of fittingGroup, is read first; a fittingGroup beside it is then an error
    const old = await go(`centerToReference on\nrefPositionsGroup { atomNumbers 6 7 8 }\n${REF3}`);
    expect(old.error).toBeNull();
    expect(logged(old)).toMatch(/keyword "refPositionsGroup" is deprecated: please use "fittingGroup" instead/);
    expect((await go(`centerToReference on\nfittingGroup { atomNumbers 5 6 7 }\nrefPositionsGroup { atomNumbers 6 7 8 }\n${REF3}`)).error)
      .toMatch(/keyword "fittingGroup" is not supported, or not recognized in this context/);
  });

  // Measured with native LAMMPS b332f28: the errors, the atoms taken and the positions read below
  it('reads index files, named groups and XYZ reference files as the library does', async () => {
    const files = {
      'g.ndx': '[ one ]\n1 2 3\n4 5\n[ two ]\n 7 9 8\n[ three ]\n10',
      'bad.ndx': '[one]\n1 2 3\n',
      'stop.ndx': '[ one ]\n1 2 3\n[two]\n4 5\n',
      're.ndx': '[ one ]\n1 2 4\n',
      'part.xyz': '3\ncomment\nAr 1.0 0.1 0.2\nAr 2.0 0.3 0.4\nAr 3.0 0.5 0.6',
      'short.xyz': '2\ncomment\nAr 1.0 0.1 0.2\nAr 2.0 0.3 0.4\n',
      'junk.xyz': '3\ncomment\nAr 1.0 0.1 0.2\nAr 2.0 x 0.4\nAr 3.0 0.5 0.6\n',
      'all.xyz': `32\ncomment\n${Array.from({ length: 32 }, (_, i) => `Ar ${0.01 * (i + 1)} ${0.02 * (i + 1)} 0.25 extra`).join('\n')}\n`,
    };
    const go = (text: string, thermo = 'f_2[1][1]') => run({ ...files, 'a.colvars': text }, `${BOX}fix 2 all colvars a.colvars\nthermo_style custom step ${thermo}\nrun 0\n`);
    const first = (r: { events: EngineEvent[] }) => r.events.find((e): e is Extract<EngineEvent, { kind: 'thermo' }> => e.kind === 'thermo')!.row;
    const logged = (r: { events: EngineEvent[] }) => r.events.map((e) => (e.kind === 'log' ? e.text : '')).join('\n');
    const dist = (g: string, head = 'indexFile g.ndx') => `${head}\ncolvar {\n  name d\n  distance {\n    group1 {\n      ${g}\n    }\n    group2 { atomNumbers 20 }\n  }\n}\n`;
    const value = async (text: string) => { const r = await go(text); expect(r.error).toBeNull(); return first(r)['f_2[1][1]']; };
    // index groups: the last group of a file may end without a newline; the same file may be read twice
    expect(await value(dist('indexGroup two'))).toBe(await value(dist('atomNumbers 7 9 8', '')));
    expect(await value(dist('indexGroup three'))).toBe(await value(dist('atomNumbers 10', '')));
    expect(await value(dist('indexGroup one', 'indexFile g.ndx\nindexFile g.ndx'))).toBe(await value(dist('atomNumbersRange 1-5', '')));
    expect((await go(dist('indexGroup four'))).error).toMatch(/could not find index group four among those already provided/);
    expect((await go(dist('indexGroup one', 'indexFile bad.ndx'))).error).toMatch(/in parsing index file "bad\.ndx"/);
    expect((await go(dist('indexGroup two', 'indexFile stop.ndx'))).error).toMatch(/could not find index group two/);
    expect((await go(dist('indexGroup one', 'indexFile no.ndx'))).error).toMatch(/cannot open index file "no\.ndx"/);
    expect((await go(dist('indexGroup one', 'indexFile g.ndx\nindexFile re.ndx'))).error).toMatch(/the index group "one" was redefined/);
    // atomsOfGroup takes the atoms after those of the source group, and says so
    const two = (g: string) => `colvar {\n  name a\n  distance {\n    group1 {\n      name aa\n      atomNumbers 5 9\n    }\n    group2 { atomNumbers 20 }\n  }\n}\n${dist(g, '')}`.replace('name d', 'name b');
    const named = await go(two('atomsOfGroup aa'), 'f_2[2][1]');
    expect(named.error).toBeNull();
    expect(first(named)['f_2[2][1]']).toBe(await value(dist('atomNumbers 6 10', '')));
    expect(logged(named)).toMatch(/WARNING: as native LAMMPS does, atomsOfGroup takes atom N\+1 for each atom N of the group "aa"/);
    expect((await go(dist('atomsOfGroup zz', ''))).error).toMatch(/cannot find atom group with name zz/);
    expect((await go(two('name aa\n      atomNumbers 7'))).error).toMatch(/this atom group cannot have the same name, "aa", as another atom group/);
    expect((await go(dist('atomsFile a.pdb\n      atomsCol B', ''))).error).toMatch(/loading atom indices from a PDB file is currently not implemented in LAMMPS/);
    // a centred fit onto the position of one atom puts the atom there: the colvar reads the file back
    const at = (atoms: string, file: string) => `colvar {\n  name d\n  distanceVec {\n    group1 { dummyAtom (0,0,0) }\n    group2 {\n      atomNumbers ${atoms}\n      centerToReference on\n      refPositionsFile ${file}\n    }\n  }\n}\n`;
    const full = await go(at('5', 'all.xyz'), 'f_2[1][1] f_2[1][2] f_2[1][3]');
    expect(full.error).toBeNull();
    // atom 5 gets the line of atom 6, as in native, with a warning
    expect(first(full)['f_2[1][1]']).toBeCloseTo(0.06, 14);
    expect(first(full)['f_2[1][2]']).toBeCloseTo(0.12, 14);
    expect(logged(full)).toMatch(/"all\.xyz" has more atoms \(32\) than the group \(1\)\. As native LAMMPS does, atom N gets the position in the line of atom N\+1/);
    // the last atom has no line: native goes on with the position read before it, here it is an error
    expect((await go(at('5 32', 'all.xyz'))).error).toMatch(/"all\.xyz" has no line for atom 32/);
    expect((await go(at('1 2 3', 'short.xyz'))).error).toMatch(/File "short\.xyz" contains fewer atoms \(2\) than expected \(3\)/);
    expect((await go(at('30', 'part.xyz'))).error).toMatch(/File "part\.xyz" contains fewer atoms \(3\) than expected \(30\)/);
    expect((await go(at('1 2 3', 'none.xyz'))).error).toMatch(/cannot open XYZ file "none\.xyz"/);
    expect((await go(at('1 2 3', 'junk.xyz'))).error).toMatch(/cannot parse XYZ file "junk\.xyz"/);
    expect((await go(at('1 2 3', 'ref.pdb'))).error).toMatch(/loading atomic coordinates from a PDB file is currently not implemented in LAMMPS/);
    // rmsd reads the file only without refPositions; orientation lets the file replace them; a group's fit refuses both
    const REF3 = 'refPositions (0,0,0) (1,0,0) (0,1,0)';
    const comp = (c: string, body: string) => `colvar {\n  name d\n  ${c} {\n    atoms { atomNumbers 1 2 3 }\n    ${body}\n  }\n}\n`;
    expect((await go(comp('rmsd', 'refPositionsFile part.xyz'))).error).toBeNull();
    expect((await go(comp('rmsd', `${REF3}\n    refPositionsFile part.xyz`))).error).toMatch(/keyword "refPositionsFile" is not supported, or not recognized in this context/);
    expect((await go(comp('rmsd', 'refPositionsFile part.xyz\n    refPositionsCol B'))).error).toMatch(/PDB column may not be specified for XYZ coordinate files/);
    expect(await value(comp('orientationAngle', `${REF3}\n    refPositionsFile part.xyz`))).toBe(await value(comp('orientationAngle', 'refPositionsFile part.xyz')));
    expect((await go(at('1 2 3', 'part.xyz').replace('refPositionsFile', 'refPositions (0,0,0)\n      refPositionsFile'))).error)
      .toMatch(/cannot specify "refPositionsFile" and "refPositions" at the same time/);
    // the sign tracking of the quaternion is not ported: refused, not ignored
    expect((await go(`monitorEigenvalueCrossing on\n${dist('atomNumbers 1', '')}`)).error).toMatch(/"monitorEigenvalueCrossing" is not supported by the browser engine/);
    expect((await go(`monitorEigenvalueCrossing off\n${dist('atomNumbers 1', '')}`)).error).toBeNull();
  });

  it('carries the force of a fitted group to the fitting atoms, so the total force stays zero', async () => {
    // a centred fit makes the colvar invariant under a translation of the group and its fitting atoms together: with
    // the fit gradients the bias forces on them sum to zero; without, the group is pulled by a net force
    const force = async (extra: string) => {
      const r = await run({ 'a.colvars': `colvar {\n  name d\n  distance {\n    group1 {\n      atomNumbers 1 2 3\n      centerToReference on\n      fittingGroup { atomNumbers 9 10 11 12 }\n      refPositions (0.2,0.1,0)\n${extra}    }\n    group2 { dummyAtom (3,1,1) }\n  }\n}\nharmonic {\n  colvars d\n  centers 0.5\n  forceConstant 7\n}\n` },
        `${BOX}pair_coeff 1 1 0.0 1.0 2.5\nfix 2 all colvars a.colvars\ncompute fx all reduce sum fx fy fz\ncompute fm all reduce max fx fy fz\nthermo_style custom step c_fx[1] c_fx[2] c_fx[3] c_fm[1]\nrun 0\n`);
      expect(r.error).toBeNull();
      const row = r.events.find((e): e is Extract<EngineEvent, { kind: 'thermo' }> => e.kind === 'thermo')!.row;
      return { net: Math.hypot(row['c_fx[1]'], row['c_fx[2]'], row['c_fx[3]']), max: row['c_fm[1]'] };
    };
    const on = await force('');
    expect(Math.abs(on.max)).toBeGreaterThan(0.1);
    expect(on.net).toBeLessThan(1e-12);
    expect((await force('      enableFitGradients off\n')).net).toBeGreaterThan(0.1);
  });

  // Measured with native LAMMPS b332f28: f_2 37.6018298300843, f_2[1][1] 74.2328566386029
  it('takes eulerTheta as an angle that is not periodic (euler_theta: init_as_angle)', async () => {
    const r = await run({ 'a.colvars': `colvar {\n  name c\n  eulerTheta {\n    atoms { atomNumbers 1 2 3 4 }\n    refPositions (0.0, 0.0, 0.0) (1.0, 0.1, 0.0) (0.0, 1.0, 0.2) (0.1, 0.2, 1.0)\n  }\n}\nharmonic {\n  colvars c\n  centers -200.0\n  forceConstant 0.001\n}\n` },
      `${BOX}fix 2 all colvars a.colvars\nthermo_style custom step f_2 f_2[1][1]\nthermo_modify norm no\nrun 0\n`);
    expect(r.error).toBeNull();
    const row = r.events.find((e): e is Extract<EngineEvent, { kind: 'thermo' }> => e.kind === 'thermo')!.row;
    expect(row['f_2[1][1]']).toBeCloseTo(74.2328566386029, 11);
    expect(row.f_2).toBeCloseTo(37.6018298300843, 11);
  });

  it('checks the grid parameters and the metadynamics keywords as the library does', async () => {
    const cv = (opts: string, bias = '') => `colvar {\n  name d\n${opts}  distance {\n    group1 { atomNumbers 1 2 }\n    group2 { atomNumbers 3 }\n  }\n}\n${bias}`;
    const go = (text: string, extra = '') => run({ 'a.colvars': text }, `${BOX}${extra}fix 2 all colvars a.colvars\nrun 0\n`);
    // colvar::check_grid_parameters
    expect((await go(cv('  lowerBoundary 2.0\n  upperBoundary 1.0\n'))).error).toMatch(/the upper boundary, 1, is not higher than the lower boundary, 2/);
    // distance has a hard lower boundary at 0 (cvc::init_as_distance); hardUpperBoundary makes both hard
    expect((await go(cv('  upperBoundary 3.0\n  hardUpperBoundary on\n  expandBoundaries on\n'))).error)
      .toMatch(/trying to expand boundaries, but both hardLowerBoundary and hardUpperBoundary are enabled/);
    // colvarbias_meta::init and init_well_tempered_params
    expect((await go(cv('', 'metadynamics {\n  colvars d\n  hillWeight 0.1\n  hillWidth 2\n  gaussianSigmas 0.3\n}\n'))).error).toMatch(/hillWidth and gaussianSigmas are mutually exclusive/);
    expect((await go(cv('', 'metadynamics {\n  colvars d\n  hillWeight 0.1\n}\n'))).error).toMatch(/either hillWidth or gaussianSigmas must be set to positive values/);
    expect((await go(cv('', 'metadynamics {\n  colvars d\n  hillWeight 0.1\n  hillWidth 2\n  wellTempered on\n}\n'))).error).toMatch(/biasTemperature must be set to a positive value/);
    // FixColvars::set_thermostat_temperature: the tstat fix must give t_target
    const ts = await run({ 'a.colvars': cv('') }, `${BOX}fix 2 all colvars a.colvars tstat 1\n`);
    expect(ts.error).toMatch(/Fix ID 1 is not a thermostat fix/);
    // a metadynamics state is read back (grids, then the hills); a state from another grid size is an error
    const meta = cv('', 'metadynamics {\n  colvars d\n  hillWeight 0.1\n  hillWidth 2\n}\n');
    const first = await run({ 'a.colvars': meta }, `${BOX}fix 2 all colvars a.colvars output m\nrun 10\n`);
    expect(first.error).toBeNull();
    const state = first.session.sys.readFile('m.colvars.state');
    expect(state).toMatch(/metadynamics \{\n  configuration \{\n    step 10\n    name metadynamics1\n  \}\n\nhills_energy\ngrid_parameters/);
    const again = await run({ 'a.colvars': meta, 'm.colvars.state': state }, `${BOX}fix 2 all colvars a.colvars input m\nrun 0\n`);
    expect(again.error).toBeNull();
    const cut = state.replace(/hills_energy_gradients[\s\S]*$/, '}\n');
    const bad = await run({ 'a.colvars': meta, 'm.colvars.state': cut }, `${BOX}fix 2 all colvars a.colvars input m\nrun 0\n`);
    expect(bad.error).toMatch(/couldn't read grid data for metadynamics bias "metadynamics1"/);
  });

  it('refuses a script command other than config and configfile and a second instance; a row past the colvars reads 0', async () => {
    const cmd = await run({}, `${BOX}fix 2 all colvars none\nfix_modify 2 reset\n`);
    expect(cmd.error).toMatch(/Colvars script command "reset" is not supported by the browser engine/);
    const two = await run({}, `${BOX}fix 2 all colvars none\nfix 3 all colvars none\n`);
    expect(two.error).toMatch(/Only one fix colvars instance may be active at a time/);
    // As native LAMMPS does (src/thermo.cpp Thermo::compute_fix at b332f28): fix colvars has a variable row count,
    // and thermo prints 0 for a row past it
    const oob = await run({ 'a.colvars': config('') }, `${BOX}fix 2 all colvars a.colvars\nthermo_style custom step f_2[2][1]\nrun 0\n`);
    expect(oob.error).toBeNull();
    const row = oob.events.find((e): e is Extract<EngineEvent, { kind: 'thermo' }> => e.kind === 'thermo')!.row;
    expect(row['f_2[2][1]']).toBe(0);
  });

  it('refuses a second keyword after a closing brace on the same line (each keyword starts a line)', async () => {
    const r = await run({ 'a.colvars': 'colvar {\n  name t\n  angle {\n    group1 { atomNumbers 1 } group2 { atomNumbers 2 }\n    group3 { atomNumbers 3 }\n  }\n}\n' },
      `${BOX}fix 2 all colvars a.colvars\nrun 0\n`);
    expect(r.error).toMatch(/follows the closing brace of "group1" on the same line/);
  });

  it('refuses a minimization before the first run (native reads no atoms then)', async () => {
    const r = await run({ 'a.colvars': config('') }, `${BOX}fix 2 all colvars a.colvars\nminimize 1e-6 1e-6 5 10\n`);
    expect(r.error).toMatch(/a minimization before the first run is not supported/);
  });
});

describe('shell with one quoted word: the sh form of rm', () => {
  it('removes the session files a pattern matches and keeps the others', async () => {
    const r = await run({ 'out.colvars.traj': 'x', 'out2.colvars.state': 'y', 'keep.txt': 'z' }, 'shell "rm -f out*.colvars.*"\n');
    expect(r.error).toBeNull();
    expect(r.session.sys.files.has('out.colvars.traj')).toBe(false);
    expect(r.session.sys.files.has('out2.colvars.state')).toBe(false);
    expect(r.session.sys.files.has('keep.txt')).toBe(true);
  });

  it('warns, as native does for a non-zero status, when rm without -f misses', async () => {
    const r = await run({}, 'shell "rm none*.dat"\n');
    expect(r.error).toBeNull();
    const warned = r.events.some((e) => e.kind === 'log' && e.text.includes("Shell command rm none*.dat returned with non-zero status"));
    expect(warned).toBe(true);
  });
});
