/**
 * The rows of the Colvars keyword table: each supported component with one more keyword line (or two) in its block.
 * scripts/parity/run-colvars-keywords.mjs runs them through native LAMMPS (tests/fixtures/colvars_keywords.json) and
 * tests/engineColvarsKeywords.test.ts through the engine, which must accept and refuse the same keywords.
 */
const REF = 'refPositions (0.0, 0.0, 0.0) (1.0, 0.1, 0.0) (0.0, 1.0, 0.2) (0.1, 0.2, 1.0)';
const groups = (names: string[]) => names.map((n, k) => `    ${n} { atomNumbers ${[[1, 2], [11, 12], [21, 22], [31, 32]][k].join(' ')} }`).join('\n');
const fitted = `    atoms { atomNumbers 1 2 3 4 }\n    ${REF}`;

const COMPONENTS: Record<string, string> = {
  distance: groups(['group1', 'group2']),
  distanceVec: groups(['group1', 'group2']),
  distanceZ: groups(['main', 'ref']),
  distanceXY: groups(['main', 'ref']),
  angle: groups(['group1', 'group2', 'group3']),
  dihedral: groups(['group1', 'group2', 'group3', 'group4']),
  cartesian: groups(['atoms']),
  gyration: groups(['atoms']),
  coordNum: groups(['group1', 'group2']),
  selfCoordNum: groups(['group1']),
  groupCoord: groups(['group1', 'group2']),
  rmsd: fitted,
  orientation: fitted,
  orientationAngle: fitted,
  orientationProj: fitted,
  tilt: fitted,
  spinAngle: fitted,
  eulerPhi: fitted,
  eulerPsi: fitted,
  eulerTheta: fitted,
};

const LINES = [
  'name x', 'componentCoeff 2.0', 'componentExp 2', 'period 5.0', 'wrapAround 1.0', 'period 5.0; wrapAround 1.0', 'debugGradients off', 'forceNoPBC on',
  'scalable off', 'oneSiteTotalForce on', 'oneSiteSystemForce on', 'axis (0.0, 1.0, 0.0)', 'ref2 { atomNumbers 25 }',
  'axis (0.0, 1.0, 0.0); ref2 { atomNumbers 25 }', 'group1CenterOnly on', 'group2CenterOnly on', 'cutoff 1.5', 'cutoff3 (1.5, 1.4, 1.3)',
  'cutoff 1.5; cutoff3 (1.5, 1.4, 1.3)', 'expNumer 8', 'expDenom 14', 'tolerance 0.001', 'pairListFrequency 5', 'tolerance 0.001; pairListFrequency 5',
  'useX off', 'refPositionsCol B', 'closestToQuaternion (1.0, 0.0, 0.0, 0.0)', 'atomPermutation 3 2 4 5', 'group3 { atomNumbers 25 }', 'lowerBoundary 1.0',
  'width 0.5', 'bogusKey 3',
];

export interface KeywordRow { name: string; config: string }

export const keywordRows = (): KeywordRow[] => Object.entries(COMPONENTS).flatMap(([comp, body]) => LINES.map((line) => ({
  name: `${comp} | ${line}`,
  config: `colvar {\n  name c\n  ${comp} {\n${body}\n${line.split('; ').map((l) => `    ${l}`).join('\n')}\n  }\n}\n`,
})));

export const KEYWORD_INPUT = `units lj
atom_modify map array
lattice fcc 0.8442
region box block 0 2 0 2 0 2
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create 1.5 87287 loop geom
pair_style lj/cut 1.5
pair_coeff 1 1 1.0 1.0 1.5
fix 1 all nve
fix 2 all colvars a.colvars output o
run 1
`;
