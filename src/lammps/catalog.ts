/**
 * LAMMPS workbench data model.
 *
 * Every user-visible command in the Script Builder is a CommandDef:
 * declarative metadata (params, categories, docs link) plus a `build`
 * function that renders the exact LAMMPS input line(s).
 *
 * Sources: docs.lammps.org (git 4Jul2026) — see plans/08-lammps-research.md.
 * [VERIFIED] for enumerations; curated parameter sets for popular commands.
 */

export type ScriptSection =
  | 'setup'
  | 'system'
  | 'interactions'
  | 'output'
  | 'control';

export type ParamType = 'enum' | 'number' | 'string' | 'flag' | 'text';

export interface ParamOption {
  value: string;
  label?: string;
}

export interface ParamDef {
  key: string;
  label: string;
  type: ParamType;
  options?: ParamOption[];
  default?: string;
  placeholder?: string;
  /** Shown as hint text under the control. */
  help?: string;
}

export interface CommandDef {
  /** Unique id, e.g. "fix.nvt". */
  id: string;
  /** Primary keyword, e.g. "fix", "pair_style". */
  command: string;
  label: string;
  section: ScriptSection;
  category: string;
  doc?: string;
  /**
   * Set when LAMMPS has REMOVED or deprecated this command. The def stays in
   * the catalog so old scripts still import losslessly, but it is hidden from
   * the palette so nobody reaches for it in a new pipeline, and the validator
   * warns about it. The string is shown to the user verbatim.
   */
  deprecated?: string;
  params: ParamDef[];
  /**
   * Render the exact input line(s). Return empty array to skip emission
   * (e.g. optional blocks the user left blank).
   */
  build: (p: Record<string, string>) => string[];
}

/** One user-added step in the builder pipeline. */
export interface ScriptStep {
  uid: string;
  defId: string;
  params: Record<string, string>;
  enabled: boolean;
  /** Optional user comment rendered above the command. */
  note?: string;
}

/**
 * A divergent concept line: an alternative tail (or detour) that starts
 * after a given trunk step.
 *
 * Branching lets one flowchart carry several competing ideas — swap a
 * thermostat, try a different pair style, extend a production run — without
 * duplicating the shared prefix. Exactly one branch may be taken per fork
 * point; the taken set lives in `ScriptModel.activeBranchIds`.
 */
export interface ScriptBranch {
  id: string;
  /** Human label shown on the fork chip, e.g. "NPT variant". */
  label: string;
  /**
   * uid of the TRUNK step this branch forks after.
   * `null` forks before the first trunk step (whole-script alternative).
   */
  forkAfter: string | null;
  steps: ScriptStep[];
  /**
   * `false` (default): the branch REPLACES the trunk tail — a truly
   * divergent concept. `true`: the trunk resumes after the branch steps,
   * making the branch an insertable detour.
   */
  rejoin: boolean;
  /** Optional note describing the concept being tested. */
  note?: string;
}

export interface ScriptModel {
  title: string;
  steps: ScriptStep[];
  /** Divergent concept lines. Absent/empty = a plain linear pipeline. */
  branches?: ScriptBranch[];
  /** Branch ids currently taken (at most one per fork point). */
  activeBranchIds?: string[];
  /**
   * Manual-edit mode: when set, the generator emits this text VERBATIM and
   * ignores the step list. The flowchart still shows the steps so the user
   * can return to builder mode without losing work.
   */
  manualText?: string;
  /**
   * Snapshot of JSON.stringify(steps) taken when the manual override was
   * entered — lets the UI detect that the steps moved on while an override
   * is active (stale banner).
   */
  manualBase?: string;
}

/** One tab in the multi-flowchart workspace. */
export interface ScriptTab {
  id: string;
  model: ScriptModel;
}

/** The whole multi-tab workspace as persisted. */
export interface ScriptWorkspace {
  tabs: ScriptTab[];
  activeId: string;
}

export const emptyScriptModel = (title = 'Untitled'): ScriptModel => ({
  title,
  steps: [],
});

let tabCounter = 1;
export const newTabId = (): string => `tab-${Date.now().toString(36)}-${tabCounter++}`;

let branchCounter = 1;
export const newBranchId = (): string =>
  `br-${Date.now().toString(36)}-${branchCounter++}`;

/**
 * The five builder sections follow the input-script structure on
 * https://docs.lammps.org/Commands_structure.html: "Initialization" (setup),
 * "System definition" (system) and "Simulation settings", which this builder
 * splits into interactions ("pair_coeff, bond_coeff, ... kspace_style,
 * dielectric, special_bonds" and the neighbor list commands "neighbor,
 * neigh_modify"), output ("thermo, dump, restart") and run control together
 * with the run itself ("timestep, reset_timestep, run_style, min_style,
 * min_modify", fixes, "run", "minimize"). The page adds: "The last 2 parts
 * can be repeated as many times as desired", so a script may come back to a
 * section; the generator labels the second banner "(continued)".
 */
export const SECTION_ORDER: ScriptSection[] = [
  'setup',
  'system',
  'interactions',
  'output',
  'control',
];

export const SECTION_LABELS: Record<ScriptSection, string> = {
  setup: '1 · Simulation setup',
  system: '2 · System definition',
  interactions: '3 · Interactions',
  output: '4 · Output',
  control: '5 · Run control',
};

const p = (
  key: string,
  label: string,
  type: ParamType,
  extra: Partial<ParamDef> = {}
): ParamDef => ({ key, label, type, ...extra });

const num = (key: string, label: string, def: string, help?: string): ParamDef =>
  p(key, label, 'number', { default: def, help });

const en = (key: string, label: string, values: string[], def?: string, help?: string): ParamDef =>
  p(key, label, 'enum', {
    options: values.map(v => ({ value: v })),
    default: def,
    help,
  });

const str = (key: string, label: string, def = '', placeholder?: string, help?: string): ParamDef =>
  p(key, label, 'string', { default: def, placeholder, help });

const flag = (key: string, label: string, def = 'no'): ParamDef =>
  p(key, label, 'flag', { default: def });

/** Join non-empty tokens with single spaces. */
const line = (...tokens: (string | number | undefined | null | false)[]): string =>
  tokens.filter(t => t !== '' && t !== undefined && t !== null && t !== false)
    .map(String).join(' ');

/* ------------------------------------------------------------------ */
/* 1 · SETUP                                                           */
/* ------------------------------------------------------------------ */

export const SETUP_COMMANDS: CommandDef[] = [
  {
    id: 'units',
    command: 'units',
    label: 'units — unit system',
    section: 'setup',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/units.html',
    params: [en('style', 'Style', ['lj', 'real', 'metal', 'si', 'cgs', 'electron', 'micro', 'nano'], 'metal')],
    build: v => [line('units', v.style)],
  },
  {
    id: 'dimension',
    command: 'dimension',
    label: 'dimension — 2d/3d',
    section: 'setup',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/dimension.html',
    params: [en('n', 'Dimensions', ['3', '2'], '3')],
    build: v => [line('dimension', v.n)],
  },
  {
    id: 'boundary',
    command: 'boundary',
    label: 'boundary — periodicity per axis',
    section: 'setup',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/boundary.html',
    params: ['x', 'y', 'z'].flatMap(ax => [en(`b${ax}`, `${ax.toUpperCase()} boundary`, ['p', 'f', 's', 'm'], 'p')]),
    build: v => [line('boundary', v.bx, v.by, v.bz)],
  },
  {
    // [VERIFIED 2026-09-22] docs.lammps.org/Commands_removed.html:
    //   "Removed in version 22Dec2022. The box command has been removed and
    //    the LAMMPS code changed so it won't be needed. If present, LAMMPS
    //    will ignore the command and print a warning."
    // Kept so scripts that still contain `box tilt large` import losslessly.
    id: 'box_cmd',
    command: 'box',
    label: 'box — REMOVED in 22Dec2022 (ignored with a warning)',
    section: 'setup',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/Commands_removed.html',
    deprecated:
      'LAMMPS removed the `box` command in 22Dec2022 — it is ignored with a ' +
      'warning. Triclinic tilt limits no longer need declaring.',
    params: [
      en('style', 'Tilt limit', ['large', 'small'], 'small',
        'large = allow tilt > half the box length'),
    ],
    build: v => [line('box', 'tilt', v.style)],
  },
  {
    // [VERIFIED 2026-09-22] docs.lammps.org/fenix.html — added 2Sep2026,
    // FENIX package: "fenix keyword value ... keyword = restart_file,
    // restart_label, universal, or spares". Initializes Fenix for online
    // process recovery, claiming ranks as spares.
    id: 'fenix_cmd',
    command: 'fenix',
    label: 'fenix — online MPI process recovery',
    section: 'setup',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/fenix.html',
    params: [
      str('args', 'Keywords', 'spares 1',
        'restart_file <f> · restart_label <l> · universal · spares <n>'),
    ],
    build: v => (v.args.trim() ? [line('fenix', v.args)] : []),
  },
  {
    id: 'atom_style_cmd',
    command: 'atom_style',
    label: 'atom_style — particle attributes',
    section: 'setup',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/atom_style.html',
    // atom_style.html: "style = *amoeba* or *angle* or *apip* or *atomic* or ..." and "*apip* arg =
    // *conservative*/*thermostat* (optional) for conservative APIP/lambda thermostat APIP"
    params: [
      en('style', 'Style',
        ['atomic', 'charge', 'molecular', 'full', 'angle', 'bond', 'sphere', 'ellipsoid',
         'line', 'tri', 'body', 'dipole', 'spin', 'peri', 'sph', 'smd', 'dpd', 'edpd',
         'mdpd', 'tdpd', 'oxdna', 'electron', 'dielectric', 'apip', 'template', 'hybrid'],
        'full'),
      str('args', 'Extra args (hybrid substyles / tdpd Nspecies / template ID / apip thermostat|conservative)', '', 'e.g. hybrid charge bond'),
    ],
    build: v => [line('atom_style', v.style, v.args)],
  },
  {
    id: 'processors',
    command: 'processors',
    label: 'processors — MPI grid layout',
    section: 'setup',
    category: 'Performance',
    doc: 'https://docs.lammps.org/processors.html',
    params: [
      str('grid', 'Grid', '* * *', '* * *'),
      flag('local', 'one proc per local region'),
    ],
    build: v => [v.local === 'yes' ? line('processors * * * local') : line('processors', v.grid)],
  },
  {
    id: 'neighbor',
    command: 'neighbor',
    label: 'neighbor — skin distance + style',
    section: 'interactions',
    category: 'Neighbor lists',
    doc: 'https://docs.lammps.org/neighbor.html',
    params: [
      num('skin', 'Skin distance', '2.0'),
      en('style', 'Build style', ['bin', 'nsq', 'multi'], 'bin'),
    ],
    build: v => [line('neighbor', v.skin, v.style)],
  },
  {
    id: 'neigh_modify',
    command: 'neigh_modify',
    label: 'neigh_modify — tuning',
    section: 'interactions',
    category: 'Neighbor lists',
    doc: 'https://docs.lammps.org/neigh_modify.html',
    params: [
      str('args', 'Keywords', '', 'every N · delay N · check yes/no/N · exclude group A B · page N · one N'),
    ],
    build: v => (v.args.trim() ? [line('neigh_modify', v.args)] : []),
  },
  {
    id: 'timestep',
    command: 'timestep',
    label: 'timestep — dt',
    section: 'control',
    category: 'Integration',
    doc: 'https://docs.lammps.org/timestep.html',
    params: [num('dt', 'Timestep', '0.001', 'metal: ps · real: fs · lj: tau')],
    build: v => [line('timestep', v.dt)],
  },
  {
    id: 'reset_timestep',
    command: 'reset_timestep',
    label: 'reset_timestep',
    section: 'control',
    category: 'Integration',
    doc: 'https://docs.lammps.org/reset_timestep.html',
    params: [num('n', 'Start at step', '0')],
    build: v => [line('reset_timestep', v.n)],
  },
  {
    id: 'newton',
    command: 'newton',
    label: 'newton — pairwise/bonded force coupling',
    section: 'setup',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/newton.html',
    params: [
      en('pair', 'Pairwise', ['on', 'off'], 'on'),
      en('bond', 'Bonded', ['on', 'off'], 'on'),
    ],
    build: v => [line('newton', v.pair, v.bond)],
  },
  {
    id: 'suffix',
    command: 'suffix',
    label: 'suffix — accelerated-style preference',
    section: 'setup',
    category: 'Performance',
    doc: 'https://docs.lammps.org/suffix.html',
    params: [en('style', 'Style', ['on', 'off', 'omp', 'opt', 'intel', 'gpu', 'kk'], 'off')],
    build: v => [line('suffix', v.style)],
  },
  {
    id: 'package_cmd',
    command: 'package',
    label: 'package — accelerator runtime tuning',
    section: 'setup',
    category: 'Performance',
    doc: 'https://docs.lammps.org/package.html',
    params: [
      en('style', 'Style', ['kokkos', 'gpu', 'omp', 'intel', 'opt'], 'kokkos'),
      str('args', 'Style args', '', 'e.g. kokkos cuda/neigh half threads 4'),
    ],
    build: v => [line('package', v.style, v.args)],
  },
  {
    id: 'comm_style_cmd',
    command: 'comm_style',
    label: 'comm_style — ghost-atom layout',
    section: 'setup',
    category: 'Communication',
    doc: 'https://docs.lammps.org/comm_style.html',
    params: [en('style', 'Style', ['brick', 'tiled'], 'brick')],
    build: v => [line('comm_style', v.style)],
  },
  {
    id: 'comm_modify',
    command: 'comm_modify',
    label: 'comm_modify — communication tuning',
    section: 'setup',
    category: 'Communication',
    doc: 'https://docs.lammps.org/comm_modify.html',
    params: [
      str('args', 'Keywords', '', 'e.g. cutoff 9.0 · vel yes · exclude group A B'),
    ],
    build: v => (v.args.trim() ? [line('comm_modify', v.args)] : []),
  },
  {
    id: 'atom_modify',
    command: 'atom_modify',
    label: 'atom_modify — atom attributes',
    section: 'setup',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/atom_modify.html',
    params: [
      str('args', 'Keywords', '', 'e.g. map array · sort 1000 0.0 · first mobile'),
    ],
    build: v => (v.args.trim() ? [line('atom_modify', v.args)] : []),
  },
  {
    id: 'dielectric',
    command: 'dielectric',
    label: 'dielectric — system permittivity',
    section: 'interactions',
    category: 'Fundamentals',
    doc: 'https://docs.lammps.org/dielectric.html',
    params: [num('value', 'Dielectric constant', '1.0')],
    build: v => [line('dielectric', v.value)],
  },
  {
    id: 'timer_cmd',
    command: 'timer',
    label: 'timer — performance instrumentation',
    section: 'setup',
    category: 'Performance',
    doc: 'https://docs.lammps.org/timer.html',
    params: [
      num('timeout', 'Wall-time limit (s, 0 = none)', '0'),
      en('mode', 'Level', ['normal', 'loop', 'full', 'off'], 'normal'),
    ],
    // docs.lammps.org/timer.html: "timer args" with "args = one or more of off
    // or loop or normal or full or sync or nosync or timeout or every";
    // "timeout elapse = set wall time limit to elapse" — keyword form only.
    build: v => [line('timer', v.mode, Number(v.timeout) > 0 ? line('timeout', v.timeout) : '')],
  },
  {
    id: 'balance',
    command: 'balance',
    label: 'balance — load rebalance MPI ranks',
    section: 'setup',
    category: 'Performance',
    doc: 'https://docs.lammps.org/balance.html',
    params: [
      str('args', 'Arguments', '1.1 shift xy z 10 1.05', 'thresh shift dims iter weight…'),
    ],
    build: v => (v.args.trim() ? [line('balance', v.args)] : []),
  },
  {
    id: 'run_style',
    command: 'run_style',
    label: 'run_style — integrator style',
    section: 'control',
    category: 'Integration',
    doc: 'https://docs.lammps.org/run_style.html',
    params: [
      en('style', 'Style', ['verlet', 'respa'], 'verlet'),
      str('args', 'Style args', '', 'e.g. respa 1 2 2 bond 1 pair 2 kspace 2'),
    ],
    build: v => [line('run_style', v.style, v.args)],
  },
];

/* ------------------------------------------------------------------ */
/* 2 · SYSTEM                                                          */
/* ------------------------------------------------------------------ */

export const SYSTEM_COMMANDS: CommandDef[] = [
  {
    id: 'read_data',
    command: 'read_data',
    label: 'read_data — import structure file',
    section: 'system',
    category: 'Structure source',
    doc: 'https://docs.lammps.org/read_data.html',
    params: [
      str('file', 'Data file', 'structure.data'),
      str('extra', 'Keywords', '', 'e.g. fix prop/atom … / nolabelmap'),
    ],
    build: v => [line('read_data', v.file || 'structure.data', v.extra)],
  },
  {
    id: 'read_restart',
    command: 'read_restart',
    label: 'read_restart — continue from restart',
    section: 'system',
    category: 'Structure source',
    doc: 'https://docs.lammps.org/read_restart.html',
    params: [str('file', 'Restart file', 'restart.equil')],
    build: v => [line('read_restart', v.file)],
  },
  {
    id: 'region_block',
    command: 'region',
    label: 'region — block box',
    section: 'system',
    category: 'Regions',
    doc: 'https://docs.lammps.org/region.html',
    params: [
      str('id', 'Region ID', 'box'),
      en('side', 'Side', ['in', 'out'], 'in'),
      num('xlo', 'xlo', '0'), num('xhi', 'xhi', '10'),
      num('ylo', 'ylo', '0'), num('yhi', 'yhi', '10'),
      num('zlo', 'zlo', '0'), num('zhi', 'zhi', '10'),
      en('units', 'units kw', ['box', 'lattice', ''], ''),
    ],
    build: v => [line('region', v.id, 'block', v.xlo, v.xhi, v.ylo, v.yhi, v.zlo, v.zhi, v.side === 'out' ? 'side out' : '', v.units && line('units', v.units))],
  },
  {
    id: 'region_sphere',
    command: 'region',
    label: 'region — sphere',
    section: 'system',
    category: 'Regions',
    doc: 'https://docs.lammps.org/region.html',
    params: [
      str('id', 'Region ID', 'ball'),
      num('cx', 'center x', '0'), num('cy', 'center y', '0'), num('cz', 'center z', '0'),
      num('r', 'radius', '5'),
      en('units', 'units kw', ['box', 'lattice', ''], ''),
    ],
    build: v => [line('region', v.id, 'sphere', v.cx, v.cy, v.cz, v.r, v.units && line('units', v.units))],
  },
  {
    id: 'create_box',
    command: 'create_box',
    label: 'create_box — from region',
    section: 'system',
    category: 'Box creation',
    doc: 'https://docs.lammps.org/create_box.html',
    params: [
      num('ntypes', 'Number of atom types', '1'),
      str('region', 'Region ID', 'box'),
    ],
    build: v => [line('create_box', v.ntypes, v.region)],
  },
  {
    id: 'lattice',
    command: 'lattice',
    label: 'lattice — crystal lattice',
    section: 'system',
    category: 'Lattice & fill',
    doc: 'https://docs.lammps.org/lattice.html',
    params: [
      en('style', 'Style', ['sc', 'bcc', 'fcc', 'hcp', 'diamond', 'sq', 'sq2', 'hex', 'custom'], 'fcc'),
      num('scale', 'Scale (density or a)', '3.615'),
      str('basis', 'basis keywords', '', 'optional'),
    ],
    build: v => [line('lattice', v.style, v.scale, v.basis)],
  },
  {
    id: 'create_atoms',
    command: 'create_atoms',
    label: 'create_atoms — fill region',
    section: 'system',
    category: 'Lattice & fill',
    doc: 'https://docs.lammps.org/create_atoms.html',
    params: [
      num('type', 'Atom type', '1'),
      en('where', 'Where', ['box', 'region', 'single'], 'box'),
      str('region', 'Region ID (if region)', '', ''),
      str('single', 'x y z (if single)', '', ''),
    ],
    build: v => [line('create_atoms', v.type, v.where, v.where === 'region' ? v.region : '', v.where === 'single' ? v.single : '')],
  },
  {
    id: 'mass',
    command: 'mass',
    label: 'mass — per type',
    section: 'system',
    category: 'Types',
    doc: 'https://docs.lammps.org/mass.html',
    params: [
      str('type', 'Type (* or N)', '1'),
      num('value', 'Mass (g/mol)', '12.011'),
    ],
    build: v => [line('mass', v.type, v.value)],
  },
  {
    id: 'group',
    command: 'group',
    label: 'group — define atom group',
    section: 'system',
    category: 'Groups',
    doc: 'https://docs.lammps.org/group.html',
    params: [
      str('id', 'Group ID', 'mobile'),
      en('style', 'Style', ['type', 'id', 'region', 'molecule', 'all', 'subtract', 'union', 'intersect'], 'type'),
      str('args', 'Style args', '1', 'e.g. 1 2 3'),
    ],
    build: v => [line('group', v.id, v.style, v.args)],
  },
  {
    id: 'set_type',
    command: 'set',
    label: 'set — assign attributes',
    section: 'system',
    category: 'Types',
    doc: 'https://docs.lammps.org/set.html',
    params: [
      en('scope', 'Scope', ['group', 'type', 'region'], 'group'),
      str('scopeval', 'Scope value', 'all'),
      en('attr', 'Attribute', ['type', 'charge', 'mass', 'diameter'], 'charge'),
      str('value', 'Value', '0.0'),
    ],
    build: v => [line('set', v.scope, v.scopeval, v.attr, v.value)],
  },
  {
    id: 'velocity_create',
    command: 'velocity',
    label: 'velocity — create thermal velocities',
    section: 'system',
    category: 'Velocities',
    doc: 'https://docs.lammps.org/velocity.html',
    params: [
      str('group', 'Group', 'all'),
      en('style', 'Style', ['create', 'set', 'scale'], 'create'),
      num('temp', 'Temperature (T)', '300.0'),
      num('seed', 'RNG seed', '4928459'),
      en('dist_kw', 'Distribution', ['', 'uniform', 'gaussian'], '', 'dist keyword — empty = LAMMPS default (uniform)'),
      flag('mom', 'zero total momentum (mom yes)'),
      str('extra', 'Extra keywords', '', 'e.g. loop geom · sum yes'),
    ],
    build: v => [line('velocity', v.group, v.style, v.temp, v.seed,
      v.dist_kw ? line('dist', v.dist_kw) : '',
      v.mom === 'yes' ? 'mom yes' : '', v.extra)],
  },
  {
    id: 'replicate',
    command: 'replicate',
    label: 'replicate — tile the system',
    section: 'system',
    category: 'Box creation',
    doc: 'https://docs.lammps.org/replicate.html',
    params: [num('nx', 'nx', '2'), num('ny', 'ny', '2'), num('nz', 'nz', '2')],
    build: v => [line('replicate', v.nx, v.ny, v.nz)],
  },
  {
    id: 'region_cylinder',
    command: 'region',
    label: 'region — cylinder',
    section: 'system',
    category: 'Regions',
    doc: 'https://docs.lammps.org/region.html',
    params: [
      str('id', 'Region ID', 'tube'),
      en('axis', 'Axis', ['x', 'y', 'z'], 'z'),
      num('c1', 'Center coord 1', '5'),
      num('c2', 'Center coord 2', '5'),
      num('radius', 'Radius', '3'),
      num('lo', 'Lower bound', '0'),
      num('hi', 'Upper bound', '10'),
      en('side', 'Side', ['in', 'out'], 'in'),
      en('units', 'units kw', ['box', 'lattice', ''], ''),
    ],
    build: v => [
      line(
        'region', v.id, 'cylinder', v.axis, v.c1, v.c2, v.radius, v.lo, v.hi,
        v.side === 'out' ? 'side out' : '',
        v.units && line('units', v.units)
      ),
    ],
  },
  {
    id: 'region_prism',
    command: 'region',
    label: 'region — prism (triclinic)',
    section: 'system',
    category: 'Regions',
    doc: 'https://docs.lammps.org/region.html',
    params: [
      str('id', 'Region ID', 'cell'),
      num('xlo', 'xlo', '0'), num('xhi', 'xhi', '10'),
      num('ylo', 'ylo', '0'), num('yhi', 'yhi', '10'),
      num('zlo', 'zlo', '0'), num('zhi', 'zhi', '10'),
      num('xy', 'xy tilt', '0'), num('xz', 'xz tilt', '0'), num('yz', 'yz tilt', '0'),
      en('side', 'Side', ['in', 'out'], 'in'),
    ],
    build: v => [
      line('region', v.id, 'prism', v.xlo, v.xhi, v.ylo, v.yhi, v.zlo, v.zhi,
        v.xy, v.xz, v.yz, v.side === 'out' ? 'side out' : ''),
    ],
  },
  {
    id: 'create_bonds',
    command: 'create_bonds',
    label: 'create_bonds — add bonds manually',
    section: 'system',
    category: 'Topology edits',
    doc: 'https://docs.lammps.org/create_bonds.html',
    params: [str('args', 'Style + args', '', 'see docs: all · inter · intra · one · type …')],
    build: v => (v.args.trim() ? [line('create_bonds', v.args)] : []),
  },
  {
    id: 'delete_atoms',
    command: 'delete_atoms',
    label: 'delete_atoms — remove atoms',
    section: 'system',
    category: 'Topology edits',
    doc: 'https://docs.lammps.org/delete_atoms.html',
    params: [
      en('style', 'Selection style', ['group', 'region', 'type', 'id', 'molecule', 'overlap'], 'group'),
      str('args', 'Style args', 'vacant', 'e.g. group name · region name · overlap 1.2 1 2'),
      flag('mol', 'mol yes (remove whole molecules)'),
      flag('compress', 'compress yes (renumber atom IDs)'),
    ],
    build: v => [
      line('delete_atoms', v.style, v.args,
        v.mol === 'yes' ? 'mol yes' : '',
        v.compress === 'yes' ? 'compress yes' : ''),
    ],
  },
  {
    id: 'delete_bonds',
    command: 'delete_bonds',
    label: 'delete_bonds — break topology entries',
    section: 'system',
    category: 'Topology edits',
    doc: 'https://docs.lammps.org/delete_bonds.html',
    params: [
      str('group', 'Group', 'all'),
      str('args', 'Style + args', 'multi', 'e.g. multi · bond 1 · special …'),
      flag('special', 'special yes (recompute 1-2/1-3/1-4)'),
      flag('undo', 'undo last delete_bonds'),
    ],
    build: v => [
      line('delete_bonds', v.group, v.args,
        v.special === 'yes' ? 'special yes' : '',
        v.undo === 'yes' ? 'undo' : ''),
    ],
  },
  {
    id: 'displace_atoms',
    command: 'displace_atoms',
    label: 'displace_atoms — move atoms now',
    section: 'system',
    category: 'Topology edits',
    doc: 'https://docs.lammps.org/displace_atoms.html',
    params: [
      en('style', 'Style', ['move', 'ramp', 'rotate'], 'move'),
      str('args', 'Style args', '0 0 1.5 units box', 'e.g. move dx dy dz · rotate axis…'),
    ],
    build: v => [line('displace_atoms', v.style, v.args)],
  },
  {
    id: 'change_box',
    command: 'change_box',
    label: 'change_box — resize/remap the cell',
    section: 'system',
    category: 'Box creation',
    doc: 'https://docs.lammps.org/change_box.html',
    params: [
      str('args', 'Arguments', 'all x final -5 5 remap units box', 'see docs for full grammar'),
    ],
    build: v => (v.args.trim() ? [line('change_box', v.args)] : []),
  },
  {
    id: 'reset_atoms',
    command: 'reset_atoms',
    label: 'reset_atoms — renumber IDs / molecule IDs',
    section: 'system',
    category: 'Topology edits',
    doc: 'https://docs.lammps.org/reset_atoms.html',
    params: [
      // docs.lammps.org/reset_atoms.html: "reset_atoms property arguments ..."
      // with "property = id or image or mol"; "reset_atoms id keyword value"
      // with "sort value = yes or no"; "reset_atoms image group-ID";
      // "reset_atoms mol group-ID keyword value ...".
      str('args', 'Arguments', 'id sort yes', 'id [sort yes|no] · image group-ID · mol group-ID [compress yes|no] …'),
    ],
    build: v => (v.args.trim() ? [line('reset_atoms', v.args)] : []),
  },
  {
    id: 'molecule_cmd',
    command: 'molecule',
    label: 'molecule — read a molecule template',
    section: 'system',
    category: 'Structure source',
    doc: 'https://docs.lammps.org/molecule.html',
    params: [
      str('id', 'Molecule ID', 'mol1'),
      str('file', 'File', 'molecule.txt'),
      str('extra', 'Keywords', '', 'e.g. offset 0 0 0 0 · template …'),
    ],
    build: v => [line('molecule', v.id, v.file || 'molecule.txt', v.extra)],
  },
  {
    id: 'read_dump',
    command: 'read_dump',
    label: 'read_dump — import snapshot coords',
    section: 'system',
    category: 'Structure source',
    doc: 'https://docs.lammps.org/read_dump.html',
    params: [
      str('file', 'Dump file', 'traj.dump'),
      num('nstep', 'Snapshot step', '500000'),
      str('group', 'Group', 'all'),
      str('fields', 'Fields', 'x y z', 'subset of x y z vx vy vz ix iy iz …'),
      str('extra', 'Keywords', 'replace trim', 'replace|add · purge · trim · format …'),
    ],
    build: v => [line('read_dump', v.file || 'traj.dump', v.nstep, v.group, v.fields, v.extra)],
  },
  {
    id: 'velocity_set',
    command: 'velocity',
    label: 'velocity — set components',
    section: 'system',
    category: 'Velocities',
    doc: 'https://docs.lammps.org/velocity.html',
    params: [
      str('group', 'Group', 'all'),
      num('vx', 'vx', '0.0'), num('vy', 'vy', '0.0'), num('vz', 'vz', '0.0'),
    ],
    build: v => [line('velocity', v.group, 'set', v.vx, v.vy, v.vz)],
  },
  {
    id: 'labelmap',
    command: 'labelmap',
    label: 'labelmap — type labels',
    section: 'system',
    category: 'Types',
    doc: 'https://docs.lammps.org/labelmap.html',
    params: [
      en('kind', 'Kind', ['atom', 'bond', 'angle', 'dihedral', 'improper'], 'atom'),
      str('args', 'Mappings', '1 C 2 O', 'e.g. 1 C 2 O 3 H · clear'),
    ],
    build: v => [line('labelmap', v.kind, v.args)],
  },
  {
    id: 'velocity_ramp',
    command: 'velocity',
    label: 'velocity — ramp along an axis',
    section: 'system',
    category: 'Velocities',
    doc: 'https://docs.lammps.org/velocity.html',
    params: [
      str('group', 'Group', 'flow'),
      en('vdim', 'Velocity component', ['vx', 'vy', 'vz'], 'vx'),
      num('vlo', 'Lower velocity', '0.0'),
      num('vhi', 'Upper velocity', '5.0'),
      en('axis', 'Coordinate axis', ['x', 'y', 'z'], 'y'),
      num('clo', 'Lower coordinate bound', '0.0'),
      num('chi', 'Upper coordinate bound', '10.0'),
      str('extra', 'Extra keywords', '', 'e.g. sum yes · units box'),
    ],
    build: v => [
      line('velocity', v.group, 'ramp', v.vdim, v.vlo, v.vhi, v.axis, v.clo, v.chi, v.extra),
    ],
  },
  {
    id: 'velocity_scale',
    command: 'velocity',
    label: 'velocity scale — rescale to T',
    section: 'system',
    category: 'Velocities',
    doc: 'https://docs.lammps.org/velocity.html',
    params: [
      str('group', 'Group', 'all'),
      num('temp', 'Temperature (T)', '300.0'),
      str('extra', 'Extra keywords', '', 'e.g. temp myTemp · units box'),
    ],
    build: v => [line('velocity', v.group, 'scale', v.temp, v.extra)],
  },
  {
    id: 'velocity_zero',
    command: 'velocity',
    label: 'velocity zero — remove momentum',
    section: 'system',
    category: 'Velocities',
    doc: 'https://docs.lammps.org/velocity.html',
    params: [
      str('group', 'Group', 'all'),
      en('what', 'Zero', ['linear', 'angular'], 'linear'),
      str('extra', 'Extra keywords', '', 'e.g. rigid fixID'),
    ],
    build: v => [line('velocity', v.group, 'zero', v.what, v.extra)],
  },
  {
    id: 'region_cone',
    command: 'region',
    label: 'region — cone (frustum)',
    section: 'system',
    category: 'Regions',
    doc: 'https://docs.lammps.org/region.html',
    params: [
      str('id', 'Region ID', 'funnel'),
      en('axis', 'Axis', ['x', 'y', 'z'], 'z'),
      num('c1', 'Center coord 1', '5'),
      num('c2', 'Center coord 2', '5'),
      num('radlo', 'Radius at lower end', '1'),
      num('radhi', 'Radius at upper end', '4'),
      num('lo', 'Lower bound', '0'),
      num('hi', 'Upper bound', '10'),
      en('side', 'Side', ['in', 'out'], 'in'),
      en('units', 'units kw', ['box', 'lattice', ''], ''),
    ],
    // docs.lammps.org/region.html: "cone args = dim c1 c2 radlo radhi lo hi";
    // "dim = x or y or z = axis of cone"; "radlo,radhi = cone radii at lo and
    // hi end (distance units)"; "lo,hi = bounds of cone in dim (distance units)".
    build: v => [
      line(
        'region', v.id, 'cone', v.axis, v.c1, v.c2, v.radlo, v.radhi, v.lo, v.hi,
        v.side === 'out' ? 'side out' : '',
        v.units && line('units', v.units)
      ),
    ],
  },
  {
    id: 'region_plane',
    command: 'region',
    label: 'region — plane (half space)',
    section: 'system',
    category: 'Regions',
    doc: 'https://docs.lammps.org/region.html',
    params: [
      str('id', 'Region ID', 'floor'),
      num('px', 'Point x', '0.0'), num('py', 'Point y', '0.0'), num('pz', 'Point z', '0.0'),
      num('nx', 'Normal x', '0.0'), num('ny', 'Normal y', '0.0'), num('nz', 'Normal z', '1.0'),
      en('side', 'Side', ['in', 'out'], 'in'),
      en('units', 'units kw', ['box', 'lattice', ''], ''),
    ],
    // docs.lammps.org/region.html: "plane args = px py pz nx ny nz"; "px,py,pz
    // = point on the plane (distance units)"; "nx,ny,nz = direction normal to
    // plane (distance units)". The "in" side is the side the normal points to.
    build: v => [
      line(
        'region', v.id, 'plane', v.px, v.py, v.pz, v.nx, v.ny, v.nz,
        v.side === 'out' ? 'side out' : '',
        v.units && line('units', v.units)
      ),
    ],
  },
  {
    id: 'region_union',
    command: 'region',
    label: 'region — union of regions',
    section: 'system',
    category: 'Regions',
    doc: 'https://docs.lammps.org/region.html',
    params: [
      str('id', 'Region ID', 'both'),
      num('n', 'Number of regions N', '2'),
      str('regions', 'Region IDs', 'r1 r2', 'reg-ID1 reg-ID2 …'),
    ],
    // docs.lammps.org/region.html: "union args = N reg-ID1 reg-ID2 ..."; "N =
    // # of regions to follow, must be 2 or greater"; "reg-ID1,reg-ID2, ... =
    // IDs of regions to join together".
    build: v => [line('region', v.id, 'union', v.n, v.regions)],
  },
  {
    id: 'region_intersect',
    command: 'region',
    label: 'region — intersection of regions',
    section: 'system',
    category: 'Regions',
    doc: 'https://docs.lammps.org/region.html',
    params: [
      str('id', 'Region ID', 'overlap'),
      num('n', 'Number of regions N', '2'),
      str('regions', 'Region IDs', 'r1 r2', 'reg-ID1 reg-ID2 …'),
    ],
    // docs.lammps.org/region.html: "intersect args = N reg-ID1 reg-ID2 ...";
    // "N = # of regions to follow, must be 2 or greater"; "reg-ID1,reg-ID2,
    // ... = IDs of regions to intersect".
    build: v => [line('region', v.id, 'intersect', v.n, v.regions)],
  },
];

/* ------------------------------------------------------------------ */
/* 3 · INTERACTIONS                                                    */
/* ------------------------------------------------------------------ */

const PAIR_POPULAR: { style: string; coeffHelp: string }[] = [
  { style: 'lj/cut', coeffHelp: 'type1 type2 epsilon sigma cutoff' },
  { style: 'lj/cut/coul/long', coeffHelp: 'type1 type2 epsilon sigma; coulomb cutoff via pair_coeff * * rc' },
  { style: 'lj/cut/coul/cut', coeffHelp: 'type1 type2 epsilon sigma rc' },
  { style: 'lj/cut/coul/wolf', coeffHelp: 'type1 type2 epsilon sigma alpha rc' },
  { style: 'lj/smooth/linear', coeffHelp: 'type1 type2 epsilon sigma cutinner cut' },
  { style: 'lj96/cut', coeffHelp: 'type1 type2 epsilon sigma cutoff' },
  { style: 'gauss', coeffHelp: 'type1 type2 height position width cutoff' },
  { style: 'mie/cut', coeffHelp: 'type1 type2 epsilon sigma gamma6 gammaN cutoff' },
  { style: 'buck', coeffHelp: 'type1 type2 A rho C cutoff' },
  { style: 'buck/coul/long', coeffHelp: 'type1 type2 A rho C cutoff' },
  { style: 'morse', coeffHelp: 'type1 type2 D alpha r0 cutoff' },
  { style: 'yukawa', coeffHelp: 'type1 type2 kappa cutoff' },
  { style: 'eam', coeffHelp: 'type1..N potential-file' },
  { style: 'eam/alloy', coeffHelp: 'type1..N potential-file' },
  { style: 'eam/fs', coeffHelp: 'type1..N potential-file' },
  { style: 'tersoff', coeffHelp: 'type1..N potential-file' },
  { style: 'tersoff/mod', coeffHelp: 'type1..N potential-file' },
  { style: 'sw', coeffHelp: 'type1..N potential-file' },
  { style: 'vashishta', coeffHelp: 'type1..N potential-file' },
  { style: 'airebo', coeffHelp: 'type1..N potential-file [LJ|CH flags]' },
  { style: 'comb3', coeffHelp: 'type1..N potential-dir/potfile' },
  { style: 'edip', coeffHelp: 'type1..N potential-file' },
  { style: 'reaxff', coeffHelp: '* * control-field potential-file' },
  { style: 'table', coeffHelp: 'style N type1 type2 table-file keyword' },
  { style: 'soft', coeffHelp: 'type1 type2 epsilon lambda-start lambda-stop' },
  { style: 'coul/long', coeffHelp: '(no coeffs needed; cutoff via pair_coeff * * rc)' },
  { style: 'coul/dsf', coeffHelp: 'alpha rc' },
  { style: 'zbl', coeffHelp: 'type1 type2 inner outer' },
  { style: 'meam', coeffHelp: 'type1..N library-file element-list parameter-file' },
  // Granular contact models — pair_coeff carries the contact model itself and
  // atom_style sphere supplies per-particle mass/radius.
  { style: 'granular', coeffHelp: 'I J <normal model> … tangential … [rolling …] [twisting …]' },
  { style: 'gran/hooke', coeffHelp: '(coeffs are on pair_style; use `pair_coeff * *`)' },
  { style: 'gran/hooke/history', coeffHelp: '(coeffs are on pair_style; use `pair_coeff * *`)' },
  { style: 'gran/hertz/history', coeffHelp: '(coeffs are on pair_style; use `pair_coeff * *`)' },
  // pair_class2.html: "The *lj/class2* styles compute a 6/9 Lennard-Jones potential"; "The *lj/class2/coul/cut* and
  // *lj/class2/coul/long* styles add a Coulombic term"; coefficients epsilon, sigma, cutoff1 (cutoff2).
  { style: 'lj/class2', coeffHelp: 'type1 type2 epsilon sigma cutoff' },
  { style: 'lj/class2/coul/long', coeffHelp: 'type1 type2 epsilon sigma cutoff' },
  // pair_harmonic_cut.html: "Note that the usual 1/2 factor is included in k"; pair_coeff arguments k and r_c
  { style: 'harmonic/cut', coeffHelp: 'type1 type2 k r_c' },
  { style: 'sw/mod', coeffHelp: 'type1..N potential-file' },
  // pair_pace.html: "pair_coeff * * file elem1 ... elemN"
  { style: 'pace', coeffHelp: '* * potential.yace elem1 .. elemN' },
  { style: 'hybrid', coeffHelp: 'sub-style args… (advanced)' },
];

/**
 * Pair styles whose `pair_style` line takes no cutoff argument, so the cutoff the builder keeps from an
 * earlier style (e.g. `2.5` from lj/cut) must not be written. Each line quotes the page's Syntax section:
 * - pair_eam.html Syntax: "pair_style eam/alloy" (the same page also covers eam, eam/fs, eam/cd and eam/he).
 * - pair_tersoff.html Syntax: "pair_style style keywords values"
 * - pair_sw.html Syntax: "pair_style style keyword values"
 * - pair_edip.html Syntax: "pair_style edip"
 * - pair_meam.html Syntax: "pair_style meam"
 * - pair_meam_spline.html Syntax: "pair_style meam/spline"
 * - pair_snap.html Syntax: "pair_style snap"
 * - pair_adp.html Syntax: "pair_style adp"
 * - pair_sw.html Syntax: "pair_style style keyword values" with "style = *sw* or *sw/mod*" and "*maxdelcs* value =
 *   delta1 delta2 (optional, sw/mod only)"
 * - pair_pace.html: "pair_style pace [recursive|product] [chunksize N] [neigh auto|shared|global]"
 * - pair_harmonic_cut.html: the pair_coeff arguments are k and r_c; pair_style harmonic/cut takes no arguments
 */
const PAIR_STYLE_NO_ARGS = new Set([
  'eam', 'eam/alloy', 'eam/fs', 'eam/he', 'eam/cd', 'tersoff', 'sw', 'edip', 'meam', 'meam/spline', 'snap', 'adp',
  'sw/mod', 'pace', 'harmonic/cut',
]);

export const INTERACTION_COMMANDS: CommandDef[] = [
  {
    id: 'pair_style_popular',
    command: 'pair_style',
    label: 'pair_style — interaction model',
    section: 'interactions',
    category: 'Pair styles',
    doc: 'https://docs.lammps.org/pair_style.html',
    params: [
      en('style',
        'Style',
        PAIR_POPULAR.map(x => x.style),
        'lj/cut',
        'Full catalog (~280 styles) linked in docs'),
      str('args', 'pair_style args', '10.0', 'e.g. global cutoff / hybrid substyles'),
    ],
    build: v => [line('pair_style', v.style, PAIR_STYLE_NO_ARGS.has(v.style) ? '' : v.args)],
  },
  {
    id: 'pair_coeff',
    command: 'pair_coeff',
    label: 'pair_coeff — parameters',
    section: 'interactions',
    category: 'Pair styles',
    doc: 'https://docs.lammps.org/pair_coeff.html',
    params: [
      str('types', 'Type selection', '1 1'),
      str('coeffs', 'Coefficients / files', '0.0103 3.4 10.0'),
    ],
    build: v => (v.coeffs.trim() ? [line('pair_coeff', v.types, v.coeffs)] : []),
  },
  {
    id: 'pair_modify',
    command: 'pair_modify',
    label: 'pair_modify — mixing/tail options',
    section: 'interactions',
    category: 'Pair styles',
    doc: 'https://docs.lammps.org/pair_modify.html',
    params: [
      str('args', 'Keywords', 'mix arithmetic', 'mix geometric/arithmetic/sixthpower · tail yes · shift …'),
    ],
    build: v => (v.args.trim() ? [line('pair_modify', v.args)] : []),
  },
  {
    id: 'kspace_style',
    command: 'kspace_style',
    label: 'kspace_style — long-range electrostatics',
    section: 'interactions',
    category: 'Long range',
    doc: 'https://docs.lammps.org/kspace_style.html',
    params: [
      en('style', 'Style', ['pppm', 'pppm/disp', 'pppm/tip4p', 'pppm/cg', 'ewald', 'ewald/disp', 'msm', 'pppm/stagger', 'none'], 'pppm'),
      num('precision', 'Relative force accuracy', '1.0e-4'),
    ],
    // pppm/cg: docs.lammps.org/kspace_style.html: "The *pppm/cg* style is identical to the *pppm* style except that it
    // has an optimization for systems where most particles are uncharged." It takes the same accuracy argument.
    build: v => [line('kspace_style', v.style, v.style === 'none' ? '' : v.precision)],
  },
  {
    id: 'special_bonds',
    command: 'special_bonds',
    label: 'special_bonds — 1-2/1-3/1-4 scaling',
    section: 'interactions',
    category: 'Molecular topology',
    doc: 'https://docs.lammps.org/special_bonds.html',
    params: [
      en('preset', 'Preset', ['amber', 'charmm', 'dreiding', 'custom'], 'amber'),
      str('weights', 'Custom w1 w2 w3 (if custom)', '0.0 0.0 0.5'),
    ],
    build: v => [line('special_bonds', v.preset === 'custom' ? v.weights : v.preset)],
  },
  {
    id: 'bond_style',
    command: 'bond_style',
    label: 'bond_style',
    section: 'interactions',
    category: 'Topology styles',
    doc: 'https://docs.lammps.org/bond_style.html',
    params: [en('style', 'Style', ['none', 'zero', 'harmonic', 'fene', 'fene/expand', 'quartic', 'morse',
      'class2', 'gromos', 'mm3', 'nonlinear', 'table', 'bpm/spring', 'hybrid'], 'harmonic')],
    build: v => [line('bond_style', v.style)],
  },
  {
    id: 'angle_style',
    command: 'angle_style',
    label: 'angle_style',
    section: 'interactions',
    category: 'Topology styles',
    doc: 'https://docs.lammps.org/angle_style.html',
    params: [en('style', 'Style', ['none', 'zero', 'harmonic', 'charmm', 'cosine', 'cosine/delta',
      'cosine/periodic', 'cosine/squared', 'fourier', 'fourier/simple', 'quadratic',
      'quartic', 'class2', 'mm3', 'spica', 'table', 'hybrid'], 'harmonic')],
    build: v => [line('angle_style', v.style)],
  },
  {
    id: 'dihedral_style',
    command: 'dihedral_style',
    label: 'dihedral_style',
    section: 'interactions',
    category: 'Topology styles',
    doc: 'https://docs.lammps.org/dihedral_style.html',
    params: [en('style', 'Style', ['none', 'zero', 'harmonic', 'charmm', 'charmmfsw', 'multi/harmonic',
      'opls', 'fourier', 'nharmonic', 'quadratic', 'spherical', 'table', 'hybrid'], 'harmonic')],
    build: v => [line('dihedral_style', v.style)],
  },
  {
    id: 'improper_style',
    command: 'improper_style',
    label: 'improper_style',
    section: 'interactions',
    category: 'Topology styles',
    doc: 'https://docs.lammps.org/improper_style.html',
    params: [en('style', 'Style', ['none', 'zero', 'harmonic', 'cvff', 'umbrella', 'fourier', 'ring',
      'cossq', 'class2', 'hybrid'], 'harmonic')],
    build: v => [line('improper_style', v.style)],
  },
  {
    id: 'pair_style_charmm',
    command: 'pair_style',
    label: 'pair_style lj/charmm/coul/long — CHARMM LJ with switching + long-range Coulomb',
    section: 'interactions',
    category: 'Pair styles',
    doc: 'https://docs.lammps.org/pair_charmm.html',
    params: [
      num('inner', 'Inner LJ switching cutoff', '8.0'),
      num('outer', 'Outer LJ cutoff', '10.0'),
      str('coul', 'Coulomb cutoff (optional)', '', 'empty = the outer LJ cutoff'),
    ],
    // docs.lammps.org/pair_charmm.html: "*lj/charmm/coul/long* args = inner outer (cutoff)"; "cutoff = global cutoff
    // for Coulombic (optional, outer is Coulombic cutoff if only 2 args)"; "the inner cutoff distance must be less
    // than the outer cutoff." Used with kspace_style ewald, pppm or msm.
    build: v => [line('pair_style', 'lj/charmm/coul/long', v.inner, v.outer, v.coul)],
  },
  {
    id: 'pair_style_tip4p',
    command: 'pair_style',
    label: 'pair_style lj/cut/tip4p/long — TIP4P water with long-range Coulomb',
    section: 'interactions',
    category: 'Pair styles',
    doc: 'https://docs.lammps.org/pair_lj_cut_tip4p.html',
    params: [
      str('otype', 'O atom type', '1'),
      str('htype', 'H atom type', '2'),
      str('btype', 'O-H bond type', '1'),
      str('atype', 'H-O-H angle type', '1'),
      num('qdist', 'O to M-site distance', '0.1546'),
      num('cutoff', 'LJ cutoff', '10.0'),
      str('cutoff2', 'Coulomb cutoff (optional)', '', 'empty = the LJ cutoff'),
    ],
    // docs.lammps.org/pair_lj_cut_tip4p.html: "*lj/cut/tip4p/cut* args = otype htype btype atype qdist cutoff
    // (cutoff2)" (lj/cut/tip4p/long takes the same arguments); "otype,htype = atom types (numeric or type label) for
    // TIP4P O and H", "btype,atype = bond and angle types (numeric or type label) for TIP4P waters", "qdist = distance
    // from O atom to massless charge (distance units)". Pair it with kspace_style pppm/tip4p.
    build: v => [line('pair_style', 'lj/cut/tip4p/long', v.otype, v.htype, v.btype, v.atype, v.qdist, v.cutoff, v.cutoff2)],
  },
  {
    id: 'pair_style_hybrid',
    command: 'pair_style',
    label: 'pair_style hybrid — combine sub-styles',
    section: 'interactions',
    category: 'Pair styles',
    doc: 'https://docs.lammps.org/pair_hybrid.html',
    params: [
      en('mode', 'Mode', ['hybrid', 'hybrid/overlay'], 'hybrid'),
      str('substyles', 'Sub-styles + args', 'lj/cut 2.5 coul/long 10.0'),
    ],
    build: v => [line('pair_style', v.mode, v.substyles)],
  },
  {
    id: 'pair_write',
    command: 'pair_write',
    label: 'pair_write — tabulate a pair potential',
    section: 'interactions',
    category: 'Pair styles',
    doc: 'https://docs.lammps.org/pair_write.html',
    params: [
      // docs.lammps.org/pair_write.html: "pair_write itype jtype N style inner
      // outer file keyword Qi Qj" with "style = r or rsq or bitmap".
      str('args', 'Arguments', '1 1 1000 r 0.5 10.0 table.txt LJ',
          'itype jtype N delta rmin rmax file header'),
    ],
    build: v => [line('pair_write', v.args)],
  },
  {
    id: 'kspace_modify',
    command: 'kspace_modify',
    label: 'kspace_modify — solver tuning',
    section: 'interactions',
    category: 'Long range',
    doc: 'https://docs.lammps.org/kspace_modify.html',
    params: [
      str('args', 'Keywords', '', 'e.g. mesh 24 24 24 · order 5 · gewald …'),
    ],
    build: v => (v.args.trim() ? [line('kspace_modify', v.args)] : []),
  },
  ...(['bond', 'angle', 'dihedral', 'improper'] as const).flatMap((kind): CommandDef[] => [
    {
      id: `${kind}_coeff`,
      command: `${kind}_coeff`,
      label: `${kind}_coeff — parameters per type`,
      section: 'interactions',
      category: 'Topology styles',
      doc: `https://docs.lammps.org/${kind}_coeff.html`,
      params: [
        str('types', 'Type selection', '1'),
        str('coeffs', 'Coefficients', ''),
      ],
      build: v => (v.coeffs.trim() ? [line(`${kind}_coeff`, v.types, v.coeffs)] : []),
    },
  ]),
];

/* ------------------------------------------------------------------ */
/* 4 · OUTPUT                                                          */
/* ------------------------------------------------------------------ */

export const OUTPUT_COMMANDS: CommandDef[] = [
  {
    id: 'thermo_style',
    command: 'thermo_style',
    label: 'thermo_style — screen/log columns',
    section: 'output',
    category: 'Thermodynamics',
    doc: 'https://docs.lammps.org/thermo_style.html',
    params: [
      en('style', 'Style', ['one', 'two', 'multi', 'custom'], 'custom'),
      str('fields', 'Fields', 'step temp pe etotal press vol density'),
    ],
    build: v => [line('thermo_style', v.style, v.fields)],
  },
  {
    id: 'thermo',
    command: 'thermo',
    label: 'thermo — print every N steps',
    section: 'output',
    category: 'Thermodynamics',
    doc: 'https://docs.lammps.org/thermo.html',
    params: [num('n', 'Every N steps', '1000')],
    build: v => [line('thermo', v.n)],
  },
  {
    id: 'compute',
    command: 'compute',
    label: 'compute — derived quantities',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute.html',
    params: [
      str('id', 'Compute ID', 'myMSD'),
      str('group', 'Group', 'all'),
      str('style', 'Style + args', 'msd com yes'),
    ],
    build: v => [line('compute', v.id, v.group, v.style)],
  },
  {
    id: 'dump_custom',
    command: 'dump',
    label: 'dump — trajectory (custom)',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump.html',
    params: [
      str('id', 'Dump ID', 'traj'),
      str('group', 'Group', 'all'),
      en('style', 'Style', ['custom', 'yaml', 'xyz', 'cfg', 'local'], 'custom'),
      num('n', 'Every N steps', '1000'),
      str('file', 'File pattern', 'traj.dump.*'),
      str('fields', 'Fields', 'id type x y z vx vy vz', 'not used by xyz; cfg needs mass type xs ys zs first'),
    ],
    // docs.lammps.org/dump.html: "dump ID group-ID style N file attribute1 attribute2 ..."; "attributes = list of
    // attributes for a particular style" (custom, yaml, cfg and local take them, xyz takes none: LAMMPS stops with
    // "Illegal dump xyz command" when an xyz dump is given attributes).
    build: v => [v.style === 'xyz'
      ? line('dump', v.id, v.group, v.style, v.n, v.file)
      : line('dump', v.id, v.group, v.style, v.n, v.file, v.fields)],
  },
  {
    id: 'dump_modify',
    command: 'dump_modify',
    label: 'dump_modify — sort/scale',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump_modify.html',
    params: [
      str('dumpid', 'Dump ID', 'traj'),
      en('sort', 'Sort by id', ['', 'id', 'no'], '', 'empty = off (LAMMPS default)'),
      str('extra', 'Keywords', '', 'e.g. element O H · colname … · every N'),
    ],
    build: v => [line('dump_modify', v.dumpid, v.sort ? line('sort', v.sort) : '', v.extra)],
  },
  {
    id: 'restart_out',
    command: 'restart',
    label: 'restart — periodic checkpoints',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/restart.html',
    params: [
      num('n', 'Every N steps', '50000'),
      str('f1', 'File A pattern', 'prod.restart.*'),
      str('f2', 'File B pattern (optional)', ''),
    ],
    build: v => [line('restart', v.n, v.f1, v.f2)],
  },
  {
    id: 'write_data_out',
    command: 'write_data',
    label: 'write_data — final structure',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/write_data.html',
    params: [str('file', 'File', 'final.data'), str('kw', 'Keywords', '', 'e.g. nocoeff')],
    build: v => [line('write_data', v.file || 'final.data', v.kw)],
  },
  {
    id: 'log_cmd',
    command: 'log',
    label: 'log — redirect logfile',
    section: 'output',
    category: 'Misc',
    doc: 'https://docs.lammps.org/log.html',
    params: [str('file', 'Log file', 'log.lammps')],
    build: v => [line('log', v.file)],
  },
  {
    id: 'thermo_modify',
    command: 'thermo_modify',
    label: 'thermo_modify — thermo output tuning',
    section: 'output',
    category: 'Thermodynamics',
    doc: 'https://docs.lammps.org/thermo_modify.html',
    params: [
      str('args', 'Keywords', '', 'e.g. lost warn · norm yes · flush yes · temp myTemp'),
    ],
    build: v => (v.args.trim() ? [line('thermo_modify', v.args)] : []),
  },
  {
    id: 'dump_xyz',
    command: 'dump',
    label: 'dump xyz — element-symbol trajectory',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump.html',
    params: [
      str('id', 'Dump ID', 'trajxyz'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps', '1000'),
      str('file', 'File pattern', 'traj.xyz.*'),
    ],
    build: v => [line('dump', v.id, v.group, 'xyz', v.n, v.file || 'traj.xyz.*')],
  },
  {
    id: 'dump_dcd',
    command: 'dump',
    label: 'dump dcd — binary trajectory (VMD/OVITO)',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump.html',
    params: [
      str('id', 'Dump ID', 'trajdcd'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps', '1000'),
      str('file', 'File', 'traj.dcd'),
    ],
    build: v => [line('dump', v.id, v.group, 'dcd', v.n, v.file || 'traj.dcd')],
  },
  {
    id: 'dump_cfg',
    command: 'dump',
    label: 'dump cfg — config snapshots',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump.html',
    params: [
      str('id', 'Dump ID', 'trajcfg'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps', '1000'),
      str('file', 'File pattern', 'traj.cfg.*'),
      str('fields', 'Fields', 'id type xs ys zs'),
    ],
    build: v => [line('dump', v.id, v.group, 'cfg', v.n, v.file || 'traj.cfg.*', v.fields)],
  },
  {
    id: 'dump_local',
    command: 'dump',
    label: 'dump local — per-interaction rows',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump.html',
    params: [
      str('id', 'Dump ID', 'bondout'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps', '1000'),
      str('file', 'File pattern', 'bonds.txt.*'),
      str('fields', 'Fields', 'index c_bondlocal[1] c_bondlocal[2]'),
    ],
    build: v => [line('dump', v.id, v.group, 'local', v.n, v.file, v.fields)],
  },
  {
    id: 'dump_image',
    command: 'dump',
    label: 'dump image — render PNG/JPG snapshots',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump_image.html',
    params: [
      str('id', 'Dump ID', 'frames'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps', '1000'),
      str('file', 'File pattern', 'frame*.jpg'),
      str('type', 'Color-by field', 'type'),
      str('size', 'Size keywords', 'width 1280 height 720', 'e.g. width W height H · zoom 1.2'),
    ],
    build: v => [line('dump', v.id, v.group, 'image', v.n, v.file || 'frame*.jpg', v.type, v.size)],
  },
  {
    id: 'write_dump',
    command: 'write_dump',
    label: 'write_dump — one-shot snapshot export',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/write_dump.html',
    params: [
      en('style', 'Style', ['custom', 'xyz'], 'custom'),
      str('group', 'Group', 'all'),
      str('file', 'File', 'snapshot.dump'),
      str('fields', 'Fields', 'id type x y z'),
      str('extra', 'Keywords', 'modify sort id'),
    ],
    build: v => [line('write_dump', v.style, v.group, v.file || 'snapshot.dump', v.fields, v.extra)],
  },
  {
    id: 'write_restart_out',
    command: 'write_restart',
    label: 'write_restart — save restart now',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/write_restart.html',
    params: [str('file', 'File', 'restart.equil'), str('kw', 'Keywords', '')],
    build: v => [line('write_restart', v.file || 'restart.equil', v.kw)],
  },
  {
    id: 'fix_ave_time',
    command: 'fix',
    label: 'fix ave/time — time-average globals',
    section: 'output',
    category: 'Averaging',
    doc: 'https://docs.lammps.org/fix_ave_time.html',
    params: [
      str('group', 'Group (ignored)', 'all'),
      num('nevery', 'Nevery', '100'),
      num('nrepeat', 'Nrepeat', '5'),
      num('nfreq', 'Nfreq', '1000'),
      str('values', 'Inputs', 'c_thermo_temp', 'c_ID / c_ID[N] / f_ID / v_name …'),
      en('ave', 'Averaging', ['one', 'running', 'window'], 'one'),
      num('windowM', 'Window M (if window)', '10'),
      en('mode', 'Mode', ['scalar', 'vector'], 'scalar'),
      str('file', 'Output file', '', 'optional .txt or .yaml'),
    ],
    build: v => [
      line(
        'fix', 'avetime', v.group, 'ave/time', v.nevery, v.nrepeat, v.nfreq, v.values,
        v.mode !== 'scalar' ? line('mode', v.mode) : '',
        v.ave === 'running' ? 'ave running' : '',
        v.ave === 'window' ? line('ave window', v.windowM) : '',
        v.file && line('file', v.file)
      ),
    ],
  },
  {
    id: 'fix_ave_histo',
    command: 'fix',
    label: 'fix ave/histo — histogram values',
    section: 'output',
    category: 'Averaging',
    doc: 'https://docs.lammps.org/fix_ave_histo.html',
    params: [
      str('id', 'Fix ID', 'histo'),
      str('group', 'Group (ignored)', 'all'),
      num('nevery', 'Nevery', '100'),
      num('nrepeat', 'Nrepeat', '5'),
      num('nfreq', 'Nfreq', '1000'),
      str('values', 'Inputs', 'v_myTemp', 'c_/f_/v_ inputs to bin'),
      num('lo', 'Histogram lower bound', '0.0'),
      num('hi', 'Histogram upper bound', '5.0'),
      num('bins', 'Number of bins', '50'),
      str('file', 'Output file', '', 'optional'),
    ],
    // docs.lammps.org/fix_ave_histo.html: "fix ID group-ID style Nevery
    // Nrepeat Nfreq lo hi Nbin value1 value2 ... keyword args ..." — the
    // bounds and bin count come BEFORE the values.
    build: v => [
      line('fix', v.id, v.group, 'ave/histo', v.nevery, v.nrepeat, v.nfreq,
        v.lo, v.hi, v.bins, v.values, v.file && line('file', v.file)),
    ],
  },
  {
    id: 'fix_print_out',
    command: 'fix',
    label: 'fix print — emit text during runs',
    section: 'output',
    category: 'Misc',
    doc: 'https://docs.lammps.org/fix_print.html',
    params: [
      str('id', 'Fix ID', 'printer'),
      num('n', 'Every N steps', '1000'),
      str('text', 'String (variables expand)', '"step = ${myStep}"'),
      str('file', 'Append to file', '', 'optional'),
      flag('screen', 'also print to screen'),
    ],
    build: v => [
      line('fix', v.id, 'all', 'print', v.n, v.text,
        v.file && line('file', v.file),
        v.screen === 'yes' ? 'screen yes' : ''),
    ],
  },
  {
    id: 'compute_rdf',
    command: 'compute',
    label: 'compute rdf — radial distribution function',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_rdf.html',
    params: [
      str('id', 'Compute ID', 'myRDF'),
      str('group', 'Group', 'all'),
      num('nbins', 'Number of bins', '200'),
      str('pairs', 'Type pairs', '', 'e.g. 1 1 · 1 2 2 1 · * 3'),
      num('cutoff', 'Cutoff override', '', 'blank = pair cutoff'),
    ],
    build: v => [
      line('compute', v.id, v.group, 'rdf', v.nbins, v.pairs,
        v.cutoff && line('cutoff', v.cutoff)),
    ],
  },
  {
    id: 'compute_msd',
    command: 'compute',
    label: 'compute msd — mean-squared displacement',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_msd.html',
    params: [
      str('id', 'Compute ID', 'myMSD'),
      str('group', 'Group', 'all'),
      str('extra', 'Keywords', '', 'e.g. com yes · output array'),
    ],
    build: v => [line('compute', v.id, v.group, 'msd', v.extra)],
  },
  {
    id: 'compute_com_cmd',
    command: 'compute',
    label: 'compute com — center of mass',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_com.html',
    params: [str('id', 'Compute ID', 'myCOM'), str('group', 'Group', 'all')],
    build: v => [line('compute', v.id, v.group, 'com')],
  },
  {
    id: 'compute_gyration',
    command: 'compute',
    label: 'compute gyration — radius of gyration',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_gyration.html',
    params: [str('id', 'Compute ID', 'myRg'), str('group', 'Group', 'polymer')],
    build: v => [line('compute', v.id, v.group, 'gyration')],
  },
  {
    id: 'write_coeff',
    command: 'write_coeff',
    label: 'write_coeff — export force-field coeffs',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/write_coeff.html',
    params: [str('file', 'File', 'coeffs.inc')],
    build: v => [line('write_coeff', v.file || 'coeffs.inc')],
  },
  {
    id: 'write_molecule',
    command: 'write_molecule',
    label: 'write_molecule — molecule template export',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/write_molecule.html',
    // docs.lammps.org/write_molecule.html: "write_molecule mol-ID file"
    params: [
      str('molid', 'Molecule template ID', 'mol1'),
      str('file', 'File', 'mol1.mol'),
    ],
    build: v => [line('write_molecule', v.molid, v.file || 'mol1.mol')],
  },
  {
    id: 'angle_write',
    command: 'angle_write',
    label: 'angle_write — dump angle types to file',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/angle_write.html',
    // docs.lammps.org/angle_write.html: "angle_write atype N file keyword"
    params: [
      str('type', 'Type', '1'),
      num('n', 'Number of table points N', '500'),
      str('file', 'File', 'table.txt'),
      str('keyword', 'Section keyword', 'Angle_1'),
    ],
    build: v => [line('angle_write', v.type, v.n, v.file || 'table.txt', v.keyword)],
  },
  {
    id: 'bond_write',
    command: 'bond_write',
    label: 'bond_write — dump bond types to file',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/bond_write.html',
    // docs.lammps.org/bond_write.html: "bond_write btype N inner outer file
    // keyword itype jtype" (itype, jtype optional).
    params: [
      str('type', 'Bond type', '1'),
      num('n', 'Number of table points N', '500'),
      num('inner', 'Inner bond length', '0.5'),
      num('outer', 'Outer bond length', '3.5'),
      str('file', 'File', 'table.txt'),
      str('keyword', 'Section keyword', 'Bond_1'),
    ],
    build: v => [line('bond_write', v.type, v.n, v.inner, v.outer, v.file || 'table.txt', v.keyword)],
  },
  {
    id: 'dihedral_write',
    command: 'dihedral_write',
    label: 'dihedral_write — dump dihedral types',
    section: 'output',
    category: 'Checkpoints',
    doc: 'https://docs.lammps.org/dihedral_write.html',
    // docs.lammps.org/dihedral_write.html: "dihedral_write dtype N file keyword"
    params: [
      str('type', 'Type', '1'),
      num('n', 'Number of table points N', '500'),
      str('file', 'File', 'table.txt'),
      str('keyword', 'Section keyword', 'Dihedral_1'),
    ],
    build: v => [line('dihedral_write', v.type, v.n, v.file || 'table.txt', v.keyword)],
  },
  {
    id: 'group2ndx',
    command: 'group2ndx',
    label: 'group2ndx — export groups to .ndx',
    section: 'output',
    category: 'Misc',
    doc: 'https://docs.lammps.org/group2ndx.html',
    params: [
      str('file', 'File', 'groups.ndx'),
      str('groups', 'Group names', '', 'optional list'),
    ],
    build: v => [line('group2ndx', v.file || 'groups.ndx', v.groups)],
  },
  {
    id: 'ndx2group',
    command: 'ndx2group',
    label: 'ndx2group — import groups from .ndx',
    section: 'output',
    category: 'Misc',
    doc: 'https://docs.lammps.org/group2ndx.html',
    params: [str('file', 'File', 'groups.ndx')],
    build: v => [line('ndx2group', v.file || 'groups.ndx')],
  },
  {
    id: 'region2vmd',
    command: 'region2vmd',
    label: 'region2vmd — region → VMD script',
    section: 'output',
    category: 'Misc',
    doc: 'https://docs.lammps.org/region2vmd.html',
    params: [
      // docs.lammps.org/region2vmd.html: "region2vmd filename keyword arg ..."
      // with "keyword = region or color or material or command".
      str('args', 'Arguments', 'regions.vmd region box', 'filename region ID · color name · material name · command "…"'),
    ],
    build: v => [line('region2vmd', v.args)],
  },
  {
    id: 'dump_any',
    command: 'dump',
    label: 'dump — any style (free-form)',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump.html',
    params: [
      str('id', 'Dump ID', 'd1'),
      str('group', 'Group', 'all'),
      str('style', 'Style', 'custom', 'any style: atom dcd extxyz vtk h5md yaml grid …'),
      num('n', 'Every N steps', '1000'),
      str('file', 'File', 'dump.file'),
      str('args', 'Style args', 'id type x y z'),
    ],
    build: v => [line('dump', v.id, v.group, v.style, v.n, v.file || 'dump.file', v.args)],
  },
  {
    id: 'compute_reduce',
    command: 'compute',
    label: 'compute reduce — combine per-atom values',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_reduce.html',
    params: [
      str('id', 'Compute ID', 'sumPE'),
      str('group', 'Group', 'all'),
      en('op', 'Reduce operator', ['sum', 'min', 'max', 'ave'], 'sum'),
      str('input', 'Per-atom input', 'c_pe/atom', 'c_/f_/v_ per-atom quantity'),
    ],
    build: v => [line('compute', v.id, v.group, 'reduce', v.op, v.input)],
  },
  {
    id: 'compute_coord_atom',
    command: 'compute',
    label: 'compute coord/atom — coordination number',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_coord_atom.html',
    params: [
      str('id', 'Compute ID', 'myCoord'),
      str('group', 'Group', 'all'),
      num('cutoff', 'Cutoff', '1.6'),
      str('extra', 'Keywords', '', 'e.g. type 1 2'),
    ],
    build: v => [line('compute', v.id, v.group, 'coord/atom', v.cutoff, v.extra)],
  },
  {
    id: 'compute_centro_atom',
    command: 'compute',
    label: 'compute centro/atom — centrosymmetry',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_centro_atom.html',
    params: [
      str('id', 'Compute ID', 'centro'),
      str('group', 'Group', 'all'),
      // docs.lammps.org/compute_centro_atom.html: "lattice = fcc or bcc or N
      // = # of neighbors per atom to include"
      str('lattice', 'Lattice (fcc, bcc or neighbour count N)', 'fcc'),
    ],
    build: v => [line('compute', v.id, v.group, 'centro/atom', v.lattice)],
  },
  {
    id: 'compute_cna_atom',
    command: 'compute',
    label: 'compute cna/atom — common neighbor analysis',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_cna_atom.html',
    params: [
      str('id', 'Compute ID', 'cna'),
      str('group', 'Group', 'all'),
      num('cutoff', 'Cutoff', '3.5'),
    ],
    build: v => [line('compute', v.id, v.group, 'cna/atom', v.cutoff)],
  },
  {
    id: 'compute_pe_atom',
    command: 'compute',
    label: 'compute pe/atom — per-atom potential energy',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_pe_atom.html',
    params: [
      str('id', 'Compute ID', 'peAtom'),
      str('group', 'Group', 'all'),
      str('kw', 'Keywords', '', 'e.g. pair bond kspace'),
    ],
    build: v => [line('compute', v.id, v.group, 'pe/atom', v.kw)],
  },
  {
    id: 'compute_ke_atom',
    command: 'compute',
    label: 'compute ke/atom — per-atom kinetic energy',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_ke_atom.html',
    params: [str('id', 'Compute ID', 'keAtom'), str('group', 'Group', 'all')],
    build: v => [line('compute', v.id, v.group, 'ke/atom')],
  },
  {
    id: 'compute_stress_atom',
    command: 'compute',
    label: 'compute stress/atom — per-atom stress tensor',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_stress_atom.html',
    params: [
      str('id', 'Compute ID', 'stress'),
      str('group', 'Group', 'all'),
      str('key', 'Temperature key', 'NULL'),
      str('pairs', 'Energy/virial terms', 'virial'),
    ],
    build: v => [line('compute', v.id, v.group, 'stress/atom', v.key, v.pairs)],
  },
  {
    id: 'compute_heat_flux',
    command: 'compute',
    label: 'compute heat/flux — Green-Kubo flux',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_heat_flux.html',
    params: [
      str('id', 'Compute ID', 'flux'),
      str('group', 'Group', 'all'),
      str('tempID', 'Temperature compute', 'thermo_temp'),
    ],
    build: v => [line('compute', v.id, v.group, 'heat/flux', v.tempID)],
  },
  {
    id: 'compute_vacf',
    command: 'compute',
    label: 'compute vacf — velocity autocorrelation',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_vacf.html',
    params: [
      str('id', 'Compute ID', 'vacf'),
      str('group', 'Group', 'all'),
    ],
    // docs.lammps.org/compute_vacf.html: "compute ID group-ID vacf" — no
    // further arguments (sample it with fix ave/time).
    build: v => [line('compute', v.id, v.group, 'vacf')],
  },
  {
    id: 'dump_atom',
    command: 'dump',
    label: 'dump atom — native LAMMPS trajectory',
    section: 'output',
    category: 'Trajectories',
    doc: 'https://docs.lammps.org/dump.html',
    params: [
      str('id', 'Dump ID', 'atomtraj'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps', '1000'),
      str('file', 'File', 'dump.lammpstrj'),
    ],
    // docs.lammps.org/dump.html: "dump ID group-ID style N file attribute1
    // attribute2 ..."; style atom takes no attributes ("atom args = none") and
    // writes "id type xs ys zs" (scaled coordinates) per atom.
    build: v => [line('dump', v.id, v.group, 'atom', v.n, v.file)],
  },
  {
    id: 'compute_temp_partial',
    command: 'compute',
    label: 'compute temp/partial — temperature from chosen axes',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_temp_partial.html',
    params: [
      str('id', 'Compute ID', 'tempYZ'),
      str('group', 'Group', 'all'),
      en('xflag', 'Include x', ['0', '1'], '0'),
      en('yflag', 'Include y', ['0', '1'], '1'),
      en('zflag', 'Include z', ['0', '1'], '1'),
    ],
    // docs.lammps.org/compute_temp_partial.html: "compute ID group-ID
    // temp/partial xflag yflag zflag"; "xflag,yflag,zflag = 0/1 for whether to
    // exclude/include this dimension".
    build: v => [line('compute', v.id, v.group, 'temp/partial', v.xflag, v.yflag, v.zflag)],
  },
  {
    id: 'compute_temp_com',
    command: 'compute',
    label: 'compute temp/com — temperature without COM motion',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_temp_com.html',
    params: [str('id', 'Compute ID', 'tempCOM'), str('group', 'Group', 'all')],
    // docs.lammps.org/compute_temp_com.html: "compute ID group-ID temp/com".
    build: v => [line('compute', v.id, v.group, 'temp/com')],
  },
  {
    id: 'compute_temp_region',
    command: 'compute',
    label: 'compute temp/region — temperature inside a region',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_temp_region.html',
    params: [
      str('id', 'Compute ID', 'tempSlab'),
      str('group', 'Group', 'all'),
      str('region', 'Region ID', 'slab'),
    ],
    // docs.lammps.org/compute_temp_region.html: "compute ID group-ID
    // temp/region region-ID"; "region-ID = ID of region to use for choosing
    // atoms".
    build: v => [line('compute', v.id, v.group, 'temp/region', v.region)],
  },
  {
    id: 'compute_pressure',
    command: 'compute',
    label: 'compute pressure — pressure with a chosen temperature',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_pressure.html',
    params: [
      str('id', 'Compute ID', 'myPress'),
      str('group', 'Group (must be all)', 'all'),
      str('temp', 'Temperature compute ID', 'thermo_temp', 'temp-ID or NULL'),
      str('keywords', 'Keywords', '', 'e.g. ke pair bond · virial'),
    ],
    // docs.lammps.org/compute_pressure.html: "compute ID group-ID pressure
    // temp-ID keyword ..."; "temp-ID = user-assigned ID of temperature
    // compute or NULL"; "keyword = ke or pair or bond or angle or dihedral or
    // improper or kspace or fix or virial or pair/hybrid".
    build: v => [line('compute', v.id, v.group, 'pressure', v.temp, v.keywords)],
  },
  {
    id: 'compute_displace_atom',
    command: 'compute',
    label: 'compute displace/atom — per-atom displacement',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_displace_atom.html',
    params: [
      str('id', 'Compute ID', 'disp'),
      str('group', 'Group', 'all'),
      str('keywords', 'Keywords', '', 'e.g. refresh v_name'),
    ],
    // docs.lammps.org/compute_displace_atom.html: "compute ID group-ID
    // displace/atom keyword value ..."; "keyword = refresh". Each atom gets
    // dx dy dz and the total displacement from where it was when defined.
    build: v => [line('compute', v.id, v.group, 'displace/atom', v.keywords)],
  },
  {
    id: 'compute_cluster_atom',
    command: 'compute',
    label: 'compute cluster/atom — cluster ID per atom',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_cluster_atom.html',
    params: [
      str('id', 'Compute ID', 'clusters'),
      str('group', 'Group', 'all'),
      num('cutoff', 'Cutoff', '1.5', 'atoms closer than this are in one cluster; not beyond the force cutoff'),
    ],
    // docs.lammps.org/compute_cluster_atom.html: "compute ID group-ID
    // cluster/atom cutoff"; "cutoff = distance within which to label atoms as
    // part of same cluster (distance units)".
    build: v => [line('compute', v.id, v.group, 'cluster/atom', v.cutoff)],
  },
  {
    id: 'compute_property_atom',
    command: 'compute',
    label: 'compute property/atom — per-atom attributes',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_property_atom.html',
    params: [
      str('id', 'Compute ID', 'props'),
      str('group', 'Group', 'all'),
      str('inputs', 'Attributes', 'id type mass', 'e.g. mol q xu yu zu ix iy iz radius'),
    ],
    // docs.lammps.org/compute_property_atom.html: "compute ID group-ID
    // property/atom input1 input2 ..."; possible inputs include id, mol, proc,
    // type, mass, x, y, z, xs, xu, ix, vx, fx, q, mu, radius, omegax, ...
    build: v => [line('compute', v.id, v.group, 'property/atom', v.inputs)],
  },
  {
    id: 'compute_chunk_atom',
    command: 'compute',
    label: 'compute chunk/atom — layers, molecules or types as chunks',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_chunk_atom.html',
    params: [
      str('id', 'Compute ID', 'layers'),
      str('group', 'Group', 'all'),
      en('style', 'Chunk style', ['bin/1d', 'molecule', 'type'], 'bin/1d'),
      en('dim', 'Layer axis (bin/1d)', ['x', 'y', 'z'], 'z'),
      str('origin', 'Origin (bin/1d)', 'lower', 'lower · center · upper · a coordinate'),
      num('delta', 'Layer thickness (bin/1d)', '0.05'),
      en('units', 'units kw (bin/1d)', ['', 'box', 'lattice', 'reduced'], 'reduced', 'reduced: fractions of the box; blank: lattice (the default)'),
      str('keywords', 'Other keywords', '', 'e.g. nchunk once · ids once · compress yes'),
    ],
    // docs.lammps.org/compute_chunk_atom.html: "compute ID group-ID chunk/atom
    // style args keyword values ..."; "bin/1d args = dim origin delta"; "dim
    // = x or y or z"; "origin = lower or center or upper or coordinate value";
    // "molecule args = none"; "type args = none"; "units value = box or
    // lattice or reduced". Other bin styles (bin/2d, bin/3d, bin/sphere,
    // bin/cylinder) and the c_ID / f_ID / v_name styles go through compute (any style).
    build: v => {
      const bin = v.style === 'bin/1d';
      return [line('compute', v.id, v.group, 'chunk/atom', v.style,
        bin ? line(v.dim, v.origin, v.delta) : '',
        bin && v.units ? line('units', v.units) : '',
        v.keywords)];
    },
  },
  {
    id: 'compute_bond_local',
    command: 'compute',
    label: 'compute bond/local — length, energy and force of each bond',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_bond_local.html',
    params: [
      str('id', 'Compute ID', 'bondInfo'),
      str('group', 'Group', 'all'),
      str('values', 'Values', 'dist engpot force', 'dist dx dy dz engpot force fx fy fz engvib engrot engtrans omega velvib v_name'),
    ],
    // docs.lammps.org/compute_bond_local.html: "compute ID group-ID bond/local value1 value2 ... keyword args ...";
    // "The value *dist* is the current length of the bond."; "The value *engpot* is the potential energy for the bond".
    // Output with dump local (c_bondInfo[1] ...) or compute reduce.
    build: v => [line('compute', v.id, v.group, 'bond/local', v.values)],
  },
  {
    id: 'compute_pair_local',
    command: 'compute',
    label: 'compute pair/local — distance, energy and force of each pair',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_pair_local.html',
    params: [
      str('id', 'Compute ID', 'pairInfo'),
      str('group', 'Group', 'all'),
      str('values', 'Values', 'dist eng force', 'dist dx dy dz eng force fx fy fz p1 ... pN; then cutoff type|radius'),
    ],
    // docs.lammps.org/compute_pair_local.html: "compute ID group-ID pair/local value1 value2 ... keyword args ...";
    // "The value *eng* is the interaction energy for the pair of atoms."; cutoff: "For the default setting of *type*,
    // the pairwise cutoff defined by the pair_style command for the types of the two atoms is used."
    build: v => [line('compute', v.id, v.group, 'pair/local', v.values)],
  },
  {
    id: 'compute_temp_sphere',
    command: 'compute',
    label: 'compute temp/sphere — temperature of finite-size spheres',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_temp_sphere.html',
    params: [
      str('id', 'Compute ID', 'tempSphere'),
      str('group', 'Group', 'all'),
      en('dof', 'Degrees of freedom', ['', 'all', 'rotate'], '', 'all = translational and rotational, rotate = rotational only'),
    ],
    // docs.lammps.org/compute_temp_sphere.html: "compute ID group-ID temp/sphere keyword value ..."; "*dof* value =
    // *all* or *rotate*"; "For 3d spherical particles, each has six degrees of freedom (three translational, three
    // rotational)." Needs atom_style sphere (the angular velocity omega).
    build: v => [v.dof ? line('compute', v.id, v.group, 'temp/sphere', 'dof', v.dof) : line('compute', v.id, v.group, 'temp/sphere')],
  },
  {
    id: 'compute_erotate_sphere',
    command: 'compute',
    label: 'compute erotate/sphere — rotational energy of spheres',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_erotate_sphere.html',
    params: [str('id', 'Compute ID', 'erot'), str('group', 'Group', 'all')],
    // docs.lammps.org/compute_erotate_sphere.html: "compute ID group-ID erotate/sphere"; "The rotational energy is
    // computed as 1/2 I omega^2, where I is the moment of inertia for a sphere and omega is the particle's angular
    // velocity." Needs atom_style sphere.
    build: v => [line('compute', v.id, v.group, 'erotate/sphere')],
  },
  {
    id: 'compute_pe',
    command: 'compute',
    label: 'compute pe — total potential energy',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_pe.html',
    params: [
      str('id', 'Compute ID', 'myPE'),
      str('keywords', 'Terms (optional)', '', 'pair bond angle dihedral improper kspace fix; empty = all of them'),
    ],
    // docs.lammps.org/compute_pe.html: "The specified group must be "all"." "If no extra keywords are listed, then the
    // potential energy is the sum of pair, bond, angle, dihedral, improper, k-space (long-range), and fix energy (i.e.,
    // it is as though all the keywords were listed). If any extra keywords are listed, then only those components are
    // summed".
    build: v => [line('compute', v.id, 'all', 'pe', v.keywords)],
  },
  {
    id: 'compute_ke',
    command: 'compute',
    label: 'compute ke — translational kinetic energy of a group',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_ke.html',
    params: [
      str('id', 'Compute ID', 'myKE'),
      str('group', 'Group', 'all'),
    ],
    // docs.lammps.org/compute_ke.html: "Define a computation that calculates the translational kinetic energy of a
    // group of particles. The kinetic energy of each particle is computed as 1/2 m v^2".
    build: v => [line('compute', v.id, v.group, 'ke')],
  },
  {
    id: 'compute_temp_asphere',
    command: 'compute',
    label: 'compute temp/asphere — temperature of aspherical particles',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_temp_asphere.html',
    params: [
      str('id', 'Compute ID', 'tempAsphere'),
      str('group', 'Group', 'all'),
      en('dof', 'Degrees of freedom', ['', 'all', 'rotate'], '', 'all = translational and rotational, rotate = rotational only'),
    ],
    // docs.lammps.org/compute_temp_asphere.html: "For 3d finite-size particles, each has six degrees of freedom (three
    // translational, three rotational)." "a setting of *all* calculates a temperature that includes both translational
    // and rotational degrees of freedom." "A setting of *rotate* calculates a temperature that includes only rotational
    // degrees of freedom." Needs atom_style ellipsoid.
    build: v => [v.dof ? line('compute', v.id, v.group, 'temp/asphere', 'dof', v.dof) : line('compute', v.id, v.group, 'temp/asphere')],
  },
  {
    id: 'compute_erotate_asphere',
    command: 'compute',
    label: 'compute erotate/asphere — rotational energy of aspherical particles',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_erotate_asphere.html',
    params: [
      str('id', 'Compute ID', 'erotAsphere'),
      str('group', 'Group', 'all'),
    ],
    // docs.lammps.org/compute_erotate_asphere.html: "All particles in the group must be of finite size." "They cannot
    // be point particles."
    build: v => [line('compute', v.id, v.group, 'erotate/asphere')],
  },
  {
    id: 'compute_msd_chunk',
    command: 'compute',
    label: 'compute msd/chunk — MSD of each chunk (e.g. molecule)',
    section: 'output',
    category: 'Computes',
    doc: 'https://docs.lammps.org/compute_msd_chunk.html',
    params: [
      str('id', 'Compute ID', 'msdMol'),
      str('group', 'Group', 'all'),
      str('chunk', 'Chunk compute ID', 'molChunk', 'a compute chunk/atom, e.g. molecule'),
    ],
    // docs.lammps.org/compute_msd_chunk.html: "compute ID group-ID msd/chunk
    // chunkID"; "chunkID = ID of compute chunk/atom command".
    build: v => [line('compute', v.id, v.group, 'msd/chunk', v.chunk)],
  },
  {
    id: 'fix_ave_atom',
    command: 'fix',
    label: 'fix ave/atom — time-average per-atom values',
    section: 'output',
    category: 'Averaging',
    doc: 'https://docs.lammps.org/fix_ave_atom.html',
    params: [
      str('id', 'Fix ID', 'aveVel'),
      str('group', 'Group', 'all'),
      num('nevery', 'Nevery', '10'),
      num('nrepeat', 'Nrepeat', '10'),
      num('nfreq', 'Nfreq', '100'),
      str('values', 'Per-atom inputs', 'vx vy vz', 'x vx fx · c_ID · c_ID[N] · f_ID · v_name'),
    ],
    // docs.lammps.org/fix_ave_atom.html: "fix ID group-ID ave/atom Nevery
    // Nrepeat Nfreq value1 value2 ..."; "value = x, y, z, vx, vy, vz, fx, fy,
    // fz, c_ID, c_ID[i], f_ID, f_ID[i], v_name".
    build: v => [line('fix', v.id, v.group, 'ave/atom', v.nevery, v.nrepeat, v.nfreq, v.values)],
  },
  {
    id: 'fix_store_state',
    command: 'fix',
    label: 'fix store/state — keep per-atom values from a step',
    section: 'output',
    category: 'Averaging',
    doc: 'https://docs.lammps.org/fix_store_state.html',
    params: [
      str('id', 'Fix ID', 'start'),
      str('group', 'Group', 'all'),
      num('n', 'Store every N steps (0 = once)', '0'),
      str('values', 'Inputs and keywords', 'xu yu zu', 'xu vx q · c_ID · v_name · com yes'),
    ],
    // docs.lammps.org/fix_store_state.html: "fix ID group-ID store/state N
    // input1 input2 ... keyword value ..."; "N = 0 = store values only once";
    // "keyword = com".
    build: v => [line('fix', v.id, v.group, 'store/state', v.n, v.values)],
  },
];

/* ------------------------------------------------------------------ */
/* 5 · RUN CONTROL                                                     */
/* ------------------------------------------------------------------ */

export const CONTROL_COMMANDS: CommandDef[] = [
  {
    id: 'fix_nve',
    command: 'fix',
    label: 'fix nve — NVE integration',
    section: 'control',
    category: 'Integrators',
    doc: 'https://docs.lammps.org/fix_nve.html',
    params: [
      str('id', 'Fix ID', 'integrate'),str('group', 'Group', 'all')],
    build: v => [line('fix', v.id, v.group, 'nve')],
  },
  {
    id: 'fix_nvt',
    command: 'fix',
    label: 'fix nvt — Nose-Hoover thermostat',
    section: 'control',
    category: 'Integrators',
    doc: 'https://docs.lammps.org/fix_nh.html',
    params: [
      str('id', 'Fix ID', 'integrate'),
      str('group', 'Group', 'all'),
      num('temp_start', 'T start', '300.0'),
      num('temp_end', 'T end', '300.0'),
      num('temp_damp', 'T damp (≈100·dt)', '0.1'),
    ],
    build: v => [line('fix', v.id, v.group, 'nvt', 'temp', v.temp_start, v.temp_end, v.temp_damp)],
  },
  {
    id: 'fix_npt',
    command: 'fix',
    label: 'fix npt — thermostat + barostat',
    section: 'control',
    category: 'Integrators',
    doc: 'https://docs.lammps.org/fix_nh.html',
    params: [
      str('id', 'Fix ID', 'integrate'),
      str('group', 'Group', 'all'),
      num('temp_start', 'T start', '300.0'),
      num('temp_end', 'T end', '300.0'),
      num('temp_damp', 'T damp', '0.1'),
      en('pstyle', 'Pressure components', ['iso', 'aniso', 'tri'], 'iso'),
      num('p_start', 'P start', '0.0'),
      num('p_end', 'P end', '0.0'),
      num('p_damp', 'P damp', '1.0'),
    ],
    build: v => [line('fix', v.id, v.group, 'npt', 'temp', v.temp_start, v.temp_end, v.temp_damp, v.pstyle, v.p_start, v.p_end, v.p_damp)],
  },
  {
    id: 'fix_langevin',
    command: 'fix',
    label: 'fix langevin — stochastic thermostat',
    section: 'control',
    category: 'Thermostats',
    doc: 'https://docs.lammps.org/fix_langevin.html',
    params: [
      str('id', 'Fix ID', 'lang'),
      str('group', 'Group', 'all'),
      num('temp_start', 'T start', '300.0'),
      num('temp_end', 'T end', '300.0'),
      num('damp', 'Damping', '0.1'),
      num('seed', 'Seed', '12345'),
    ],
    build: v => [line('fix', v.id, v.group, 'langevin', v.temp_start, v.temp_end, v.damp, v.seed)],
  },
  {
    id: 'fix_berendsen',
    command: 'fix',
    label: 'fix berendsen (no such style — emits temp/berendsen)',
    section: 'control',
    category: 'Thermostats',
    doc: 'https://docs.lammps.org/fix_temp_berendsen.html',
    // There is no "fix berendsen" in LAMMPS (docs.lammps.org/fix_berendsen.html
    // is a 404); the Berendsen thermostat is "fix ID group-ID temp/berendsen
    // Tstart Tstop Tdamp" (docs.lammps.org/fix_temp_berendsen.html). Kept so
    // old pipelines still load, and it now emits the real command.
    deprecated: 'There is no fix berendsen in LAMMPS — this step emits fix temp/berendsen; use that command instead.',
    params: [
      str('id', 'Fix ID', 'berend'),
      str('group', 'Group', 'all'),
      num('temp_start', 'T start', '300.0'),
      num('temp_end', 'T end', '300.0'),
      num('tdamp', 'T damp', '0.1'),
    ],
    build: v => [line('fix', v.id, v.group, 'temp/berendsen', v.temp_start, v.temp_end, v.tdamp)],
  },
  {
    id: 'fix_minimize',
    command: 'minimize',
    label: 'minimize — energy minimization',
    section: 'control',
    category: 'Minimization',
    doc: 'https://docs.lammps.org/minimize.html',
    params: [
      num('etol', 'Energy tolerance', '0.0'),
      num('ftol', 'Force tolerance', '1.0e-6'),
      num('maxiter', 'Max iterations', '10000'),
      num('maxeval', 'Max force evals', '100000'),
    ],
    build: v => [line('minimize', v.etol, v.ftol, v.maxiter, v.maxeval)],
  },
  {
    id: 'min_style_cmd',
    command: 'min_style',
    label: 'min_style — minimizer',
    section: 'control',
    category: 'Minimization',
    doc: 'https://docs.lammps.org/min_style.html',
    params: [en('style', 'Style', ['cg', 'hftn', 'sd', 'fire', 'quickmin'], 'cg')],
    build: v => [line('min_style', v.style)],
  },
  {
    id: 'fix_shake',
    command: 'fix',
    label: 'fix shake — constrain bonds/angles',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_shake.html',
    params: [
      str('id', 'Fix ID', 'shake'),
      str('group', 'Group', 'water'),
      num('tol', 'Tolerance', '1.0e-4'),
      num('iter', 'Max SHAKE iterations', '20'),
      num('nprint', 'Print statistics every N steps (0 = never)', '0'),
      str('args', 'Constraints + keywords', 'b 1 a 1', 'b N · a N · t N · m mass · mol ID · kbond K · store yes'),
    ],
    // docs.lammps.org/fix_shake.html: "fix ID group-ID style tol iter N
    // constraint values ..." with "N = print SHAKE or RATTLE statistics every
    // this many timesteps (0 = never)" — N is required.
    build: v => [line('fix', v.id, v.group, 'shake', v.tol, v.iter, v.nprint, v.args)],
  },
  {
    id: 'fix_rigid',
    command: 'fix',
    label: 'fix rigid — rigid bodies',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_rigid.html',
    params: [
      str('id', 'Fix ID', 'rigid'),
      str('group', 'Group', 'molecules'),
      en('style', 'Style', ['rigid', 'rigid/nve', 'rigid/nvt', 'rigid/npt', 'rigid/nph',
        'rigid/small', 'rigid/nve/small', 'rigid/nvt/small', 'rigid/npt/small', 'rigid/nph/small'], 'rigid/nvt'),
      en('bodystyle', 'Bodies', ['single', 'molecule', 'group'], 'molecule'),
      str('args', 'Body args + keywords', 'temp 300 300 100', 'group: N groupIDs · temp T T damp · iso P P damp · langevin …'),
    ],
    // docs.lammps.org/fix_rigid.html: "fix ID group-ID style bodystyle args
    // keyword values ..." with "style = rigid or rigid/nve or rigid/nvt or
    // rigid/npt or rigid/nph or rigid/small or ..." and "bodystyle = single
    // or molecule or group". (Older saved steps stored only the suffix.)
    build: v => [line('fix', v.id, v.group,
      v.style.startsWith('rigid') ? v.style : `rigid/${v.style}`, v.bodystyle, v.args)],
  },
  {
    id: 'fix_wall',
    command: 'fix',
    label: 'fix wall/<style> — single LJ / colloid / harmonic wall',
    section: 'control',
    category: 'Walls',
    doc: 'https://docs.lammps.org/fix_wall.html',
    params: [
      str('id', 'Fix ID', 'walls'),
      str('group', 'Group', 'all'),
      en('style', 'Potential', ['lj93', 'lj126', 'lj1043', 'colloid', 'harmonic'], 'lj126'),
      en('axis', 'Face', ['xlo', 'xhi', 'ylo', 'yhi', 'zlo', 'zhi'], 'zlo'),
      num('pos', 'Position', '0.0'),
      num('epsilon', 'epsilon', '1.0'),
      num('sigma', 'sigma', '1.0'),
      num('cutoff', 'cutoff', '3.0'),
      en('units', 'units kw', ['box', 'lattice'], 'box'),
    ],
    // docs.lammps.org/fix_wall.html: "fix ID group-ID style [tabstyle] [N]
    // face args ... keyword value ..." with "style = wall/lj93 or wall/lj126
    // or wall/lj1043 or wall/colloid or wall/harmonic ..."; for these "args =
    // coord epsilon sigma cutoff"; "units value = lattice or box". There is no
    // bare "wall" style. A reflecting wall is fix wall/reflect, which takes
    // only "face arg" pairs (older saved steps with style 'reflect').
    build: v => [v.style === 'reflect'
      ? line('fix', v.id, v.group, 'wall/reflect', v.axis, v.pos, v.units && line('units', v.units))
      : line('fix', v.id, v.group, `wall/${v.style}`, v.axis, v.pos, v.epsilon, v.sigma, v.cutoff,
        v.units && line('units', v.units))],
  },
  {
    id: 'fix_addforce',
    command: 'fix',
    label: 'fix addforce — constant force',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_addforce.html',
    params: [
      str('id', 'Fix ID', 'pull'),
      str('group', 'Group', 'pull'),
      num('fx', 'Fx', '0.0'), num('fy', 'Fy', '0.0'), num('fz', 'Fz', '1.0'),
    ],
    build: v => [line('fix', v.id, v.group, 'addforce', v.fx, v.fy, v.fz)],
  },
  {
    id: 'fix_momentum',
    command: 'fix',
    label: 'fix momentum — drift removal',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_momentum.html',
    params: [
      str('id', 'Fix ID', 'drift'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps', '100'),
      str('args', 'Keywords', 'linear 1 1 1', 'linear xflag yflag zflag · angular · rescale'),
    ],
    // docs.lammps.org/fix_momentum.html: "fix ID group-ID momentum N keyword
    // values ..." — "one or more keyword/value pairs may be appended" with
    // "keyword = linear or angular or rescale"; at least one is required.
    build: v => [line('fix', v.id, v.group, 'momentum', v.n, v.args)],
  },
  {
    id: 'fix_recenter',
    command: 'fix',
    label: 'fix recenter — hold COM position',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_recenter.html',
    params: [
      str('id', 'Fix ID', 'rcm'),
      str('group', 'Group', 'all'),
      str('coords', 'INIT INIT INIT mode…', 'INIT INIT INIT'),
    ],
    build: v => [line('fix', v.id, v.group, 'recenter', v.coords)],
  },
  {
    id: 'run',
    command: 'run',
    label: 'run — molecular dynamics',
    section: 'control',
    category: 'Execution',
    doc: 'https://docs.lammps.org/run.html',
    params: [
      num('steps', 'Number of steps', '100000'),
      str('post_kw', 'Post-run keywords', '', 'e.g. up 100 every 1000 "print …"'),
    ],
    build: v => [line('run', v.steps, v.post_kw)],
  },
  {
    id: 'variable_eq',
    command: 'variable',
    label: 'variable — equal-style expression',
    section: 'control',
    category: 'Scripting',
    doc: 'https://docs.lammps.org/variable.html',
    params: [
      str('name', 'Name', 'myTemp'),
      str('expr', 'Expression', 'equal temp'),
    ],
    build: v => [line('variable', v.name, v.expr)],
  },
  {
    id: 'print_cmd',
    command: 'print',
    label: 'print — emit text to log',
    section: 'control',
    category: 'Scripting',
    doc: 'https://docs.lammps.org/print.html',
    params: [str('text', 'Text', '"Hello from LAMMPS Web GUI"')],
    build: v => [line('print', v.text)],
  },
  {
    id: 'fix_nph',
    command: 'fix',
    label: 'fix nph — pressure-only integration',
    section: 'control',
    category: 'Integrators',
    doc: 'https://docs.lammps.org/fix_nh.html',
    params: [
      str('id', 'Fix ID', 'integrate'),
      str('group', 'Group', 'all'),
      en('pstyle', 'Pressure components', ['iso', 'aniso', 'tri'], 'iso'),
      num('p_start', 'P start', '0.0'),
      num('p_end', 'P end', '0.0'),
      num('p_damp', 'P damp', '1.0'),
    ],
    build: v => [line('fix', v.id, v.group, 'nph', v.pstyle, v.p_start, v.p_end, v.p_damp)],
  },
  {
    id: 'fix_temp_rescale',
    command: 'fix',
    label: 'fix temp/rescale — hard thermostat',
    section: 'control',
    category: 'Thermostats',
    doc: 'https://docs.lammps.org/fix_temp_rescale.html',
    params: [
      str('id', 'Fix ID', 'trescale'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps', '100'),
      num('t_start', 'T start', '300.0'),
      num('t_end', 'T end', '300.0'),
      num('window', 'Window T', '0.0', 'only rescale outside window'),
      num('fraction', 'Fraction', '1.0', 'velocity rescale fraction'),
    ],
    // docs.lammps.org/fix_temp_rescale.html: "fix ID group-ID temp/rescale N
    // Tstart Tstop window fraction" — window and fraction are positional
    // numbers, not keywords (e.g. "fix 3 flow temp/rescale 100 1.0 1.1 0.02 0.5").
    build: v => [line('fix', v.id, v.group, 'temp/rescale', v.n, v.t_start, v.t_end, v.window, v.fraction)],
  },
  {
    id: 'fix_temp_berendsen',
    command: 'fix',
    label: 'fix temp/berendsen — smooth thermostat',
    section: 'control',
    category: 'Thermostats',
    doc: 'https://docs.lammps.org/fix_temp_berendsen.html',
    params: [
      str('id', 'Fix ID', 'tberend'),
      str('group', 'Group', 'all'),
      num('t_start', 'T start', '300.0'),
      num('t_end', 'T end', '300.0'),
      num('t_damp', 'T damp', '0.5'),
    ],
    build: v => [line('fix', v.id, v.group, 'temp/berendsen', v.t_start, v.t_end, v.t_damp)],
  },
  {
    id: 'fix_press_berendsen',
    command: 'fix',
    label: 'fix press/berendsen — weak barostat',
    section: 'control',
    category: 'Barostats',
    doc: 'https://docs.lammps.org/fix_press_berendsen.html',
    params: [
      str('id', 'Fix ID', 'pberend'),
      str('group', 'Group', 'all'),
      en('pstyle', 'Pressure components', ['iso', 'aniso', 'tri'], 'iso'),
      num('p_start', 'P start', '0.0'),
      num('p_end', 'P end', '0.0'),
      num('p_damp', 'P damp', '1.0'),
    ],
    build: v => [line('fix', v.id, v.group, 'press/berendsen', v.pstyle, v.p_start, v.p_end, v.p_damp)],
  },
  {
    id: 'fix_press_langevin',
    command: 'fix',
    label: 'fix press/langevin — stochastic barostat',
    section: 'control',
    category: 'Barostats',
    doc: 'https://docs.lammps.org/fix_press_langevin.html',
    params: [
      str('id', 'Fix ID', 'plangevin'),
      str('group', 'Group', 'all'),
      en('pstyle', 'Pressure components', ['iso', 'aniso', 'tri'], 'iso'),
      num('p_start', 'P start', '0.0'),
      num('p_end', 'P end', '0.0'),
      num('p_damp', 'P damp', '1.0'),
      num('seed', 'Seed', '12345'),
      num('t_temp', 'Thermo T (with fix nvt)', '300.0'),
      num('t_damp', 'Thermo T damp', '0.1'),
    ],
    build: v => [
      line('fix', v.id, v.group, 'press/langevin', v.pstyle,
        v.p_start, v.p_end, v.p_damp, v.seed, v.t_temp, v.t_damp),
    ],
  },
  {
    id: 'fix_box_relax',
    command: 'fix',
    label: 'fix box/relax — cell relaxation during minimization',
    section: 'control',
    category: 'Minimization',
    doc: 'https://docs.lammps.org/fix_box_relax.html',
    params: [
      str('id', 'Fix ID', 'relax'),
      str('group', 'Group', 'all'),
      en('dims', 'Coupled dims', ['iso', 'aniso', 'x', 'y', 'z', 'xy', 'xz', 'yz'], 'iso'),
      num('p', 'Target P (or 0 for dim pairs)', '0.0'),
      num('vmax', 'vmax', '0.0001'),
      str('extra', 'Extra keywords', '', 'e.g. couple none · nreset 0 · dilate all · fixedpoint …'),
    ],
    build: v => [line('fix', v.id, v.group, 'box/relax', v.dims, v.p, 'vmax', v.vmax, v.extra)],
  },
  {
    id: 'fix_deform',
    command: 'fix',
    label: 'fix deform — box deformation / NEMD',
    section: 'control',
    category: 'Deformation',
    doc: 'https://docs.lammps.org/fix_deform.html',
    params: [
      str('group', 'Group', 'all'),
      num('n', 'Apply every N steps', '1'),
      en('param', 'Parameter', ['x', 'y', 'z', 'xy', 'xz', 'yz'], 'x'),
      en('style', 'Style', ['final', 'delta', 'scale', 'vel', 'erate', 'trate', 'volume', 'wiggle'], 'erate'),
      str('v1', 'Value 1', '0.001', 'lo/factor/V/R/A or blank for volume'),
      str('v2', 'Value 2 (final hi / wiggle period)', ''),
      en('remap', 'Remap', ['x', 'v', 'none'], 'x'),
      flag('flip', 'allow box flips (flip yes)'),
      en('units', 'units kw', ['lattice', 'box'], 'lattice'),
      str('extra', 'More parameter blocks (verbatim)', '', 'e.g. y volume z volume'),
    ],
    build: v => [
      line(
        'fix', 'deform', v.group, 'deform', v.n,
        v.param, v.style, v.v1, v.v2 || '',
        v.extra,
        line('remap', v.remap),
        v.flip === 'yes' ? 'flip yes' : '',
        v.units ? line('units', v.units) : ''
      ),
    ],
  },
  {
    id: 'fix_dt_reset',
    command: 'fix',
    label: 'fix dt/reset — adaptive timestep',
    section: 'control',
    category: 'Integration',
    doc: 'https://docs.lammps.org/fix_dt_reset.html',
    params: [
      str('id', 'Fix ID', 'adaptivedt'),
      str('group', 'Group', 'all'),
      num('n', 'Check every N steps', '1'),
      num('tmin', 'dt lower bound (or NULL)', '0.0001'),
      num('tmax', 'dt upper bound (or NULL)', '0.01'),
      num('xmax', 'Max atom displacement per step', '0.1'),
      // docs.lammps.org/fix_dt_reset.html: "keyword = emax or units"
      str('extra', 'Extra keywords', '', 'emax E · units box|lattice'),
    ],
    build: v => [line('fix', v.id, v.group, 'dt/reset', v.n, v.tmin, v.tmax, v.xmax, v.extra)],
  },
  {
    id: 'fix_enforce2d',
    command: 'fix',
    label: 'fix enforce2d — zero z forces/velocities',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_enforce2d.html',
    params: [
      str('id', 'Fix ID', 'flat'),str('group', 'Group', 'all')],
    build: v => [line('fix', v.id, v.group, 'enforce2d')],
  },
  {
    id: 'fix_spring',
    command: 'fix',
    label: 'fix spring — harmonic tether / couple',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_spring.html',
    params: [
      str('id', 'Fix ID', 'springy'),
      str('group', 'Group', 'pull'),
      en('mode', 'Mode', ['tether', 'couple'], 'tether'),
      str('group2', '2nd group (couple only)', '', 'group-ID2'),
      num('k', 'Spring constant K', '10.0'),
      str('coords', 'x y z (tether point, or couple direction; NULL allowed)', '0.0 0.0 0.0'),
      num('r0', 'Equilibrium distance R0', '0.0'),
    ],
    // docs.lammps.org/fix_spring.html: "fix ID group-ID spring keyword
    // values"; "keyword = tether or couple"; "tether values = K x y z R0";
    // "couple values = group-ID2 K x y z R0". (Older saved steps used 'pull'.)
    build: v => {
      const couple = v.mode === 'couple';
      return [line('fix', v.id, v.group, 'spring', couple ? 'couple' : 'tether',
        couple ? v.group2 : '', v.k, v.coords, v.r0)];
    },
  },
  {
    id: 'fix_drag',
    command: 'fix',
    label: 'fix drag — pull atoms toward a point',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_drag.html',
    params: [
      str('id', 'Fix ID', 'dragged'),
      str('group', 'Group', 'all'),
      str('x', 'Target x (or NULL)', '0.0'),
      str('y', 'Target y (or NULL)', '0.0'),
      str('z', 'Target z (or NULL)', '0.0'),
      num('fmag', 'Force magnitude', '5.0'),
      num('delta', 'No force within distance', '2.0'),
    ],
    // docs.lammps.org/fix_drag.html: "fix ID group-ID drag x y z fmag delta"
    // with "x,y,z = coord to drag atoms towards", "fmag = magnitude of force
    // to apply to each atom", "delta = cutoff distance inside of which force
    // is not applied".
    build: v => [line('fix', v.id, v.group, 'drag', v.x, v.y, v.z, v.fmag, v.delta)],
  },
  {
    id: 'fix_viscous',
    command: 'fix',
    label: 'fix viscous — F = -γ·v damping',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_viscous.html',
    params: [
      str('id', 'Fix ID', 'goo'),
      str('group', 'Group', 'all'),
      num('gamma', 'Damping γ (per unit mass)', '0.5'),
    ],
    build: v => [line('fix', v.id, v.group, 'viscous', v.gamma)],
  },
  {
    id: 'fix_gravity',
    command: 'fix',
    label: 'fix gravity — constant acceleration',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_gravity.html',
    params: [
      str('id', 'Fix ID', 'grav'),
      str('group', 'Group', 'all'),
      num('magnitude', 'Magnitude g', '9.8'),
      en('style', 'Direction style', ['vector', 'chute', 'spherical'], 'vector'),
      str('args', 'Style args', '0 0 -1', 'vector: x y z · chute: angle · spherical: phi theta'),
    ],
    // docs.lammps.org/fix_gravity.html: "fix ID group gravity magnitude style
    // args" with "style = chute or spherical or gradient or vector"; "chute
    // args = angle", "spherical args = phi theta", "vector args = x y z".
    build: v => [line('fix', v.id, v.group, 'gravity', v.magnitude, v.style, v.args)],
  },
  {
    id: 'fix_efield',
    command: 'fix',
    label: 'fix efield — external electric field',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_efield.html',
    params: [
      str('id', 'Fix ID', 'field'),
      str('group', 'Group', 'ions'),
      num('ex', 'Ex', '0.0'), num('ey', 'Ey', '1.0'), num('ez', 'Ez', '0.0'),
      str('extra', 'Extra keywords', '', 'e.g. region zone'),
    ],
    build: v => [line('fix', v.id, v.group, 'efield', v.ex, v.ey, v.ez, v.extra)],
  },
  {
    id: 'fix_setforce',
    command: 'fix',
    label: 'fix setforce — freeze force components',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_setforce.html',
    params: [
      str('id', 'Fix ID', 'pinforce'),
      str('group', 'Group', 'frozen'),
      str('fx', 'Fx (NULL or value)', 'NULL'),
      str('fy', 'Fy', 'NULL'),
      str('fz', 'Fz', 'NULL'),
    ],
    build: v => [line('fix', v.id, v.group, 'setforce', v.fx, v.fy, v.fz)],
  },
  {
    id: 'fix_aveforce',
    command: 'fix',
    label: 'fix aveforce — apply averaged force',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_aveforce.html',
    params: [
      str('id', 'Fix ID', 'shared'),
      str('group', 'Group', 'interface'),
      str('fx', 'Fx', '0.0'), str('fy', 'Fy', '0.0'), str('fz', 'Fz', '-v_cm'),
    ],
    build: v => [line('fix', v.id, v.group, 'aveforce', v.fx, v.fy, v.fz)],
  },
  {
    id: 'fix_move',
    command: 'fix',
    label: 'fix move — prescribed atom motion',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_move.html',
    params: [
      str('id', 'Fix ID', 'driver'),
      str('group', 'Group', 'piston'),
      en('style', 'Style', ['linear', 'wiggle', 'rotate'], 'linear'),
      str('args', 'Style args', '0.0 0.0 2.0', 'linear Vx Vy Vz · wiggle A T axis · rotate …'),
    ],
    build: v => [line('fix', v.id, v.group, 'move', v.style, v.args)],
  },
  {
    id: 'fix_indent',
    command: 'fix',
    label: 'fix indent — nanoindentation indenter',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_indent.html',
    params: [
      str('id', 'Fix ID', 'tip'),
      str('group', 'Group', 'all'),
      num('k', 'Indenter stiffness K', '10.0'),
      str('args', 'Shape args', 'sphere 0 0 15 5 units box'),
    ],
    build: v => [line('fix', v.id, v.group, 'indent', v.k, v.args)],
  },
  {
    id: 'fix_wall_potential',
    command: 'fix',
    label: 'fix wall/<style> — attractive/repulsive wall',
    section: 'control',
    category: 'Walls',
    doc: 'https://docs.lammps.org/fix_wall.html',
    params: [
      str('id', 'Fix ID', 'walls'),
      str('group', 'Group', 'all'),
      en('style', 'Potential', ['lj93', 'lj126', 'lj1043', 'colloid', 'harmonic'], 'lj126'),
      en('face', 'Wall face', ['xlo', 'xhi', 'ylo', 'yhi', 'zlo', 'zhi'], 'zlo'),
      num('pos', 'Position', '0.0'),
      num('epsilon', 'epsilon', '1.0'),
      num('sigma', 'sigma', '1.0'),
      num('cutoff', 'cutoff', '3.0'),
      en('units', 'units kw', ['box', 'lattice'], 'box'),
    ],
    // docs.lammps.org/fix_wall.html: "style = wall/lj93 or wall/lj126 or
    // wall/lj1043 or wall/colloid or wall/harmonic ..."; "args = coord epsilon
    // sigma cutoff"; "units value = lattice or box".
    build: v => [
      line('fix', v.id, v.group, `wall/${v.style}`, v.face, v.pos,
        v.epsilon, v.sigma, v.cutoff, v.units ? line('units', v.units) : ''),
    ],
  },
  {
    id: 'fix_wall_reflect',
    command: 'fix',
    label: 'fix wall/reflect — bouncing wall',
    section: 'control',
    category: 'Walls',
    doc: 'https://docs.lammps.org/fix_wall_reflect.html',
    params: [
      str('id', 'Fix ID', 'bounce'),
      str('group', 'Group', 'all'),
      en('face', 'Wall face', ['xlo', 'xhi', 'ylo', 'yhi', 'zlo', 'zhi'], 'zhi'),
      num('pos', 'Position', '30.0'),
    ],
    build: v => [line('fix', v.id, v.group, 'wall/reflect', v.face, v.pos)],
  },
  {
    id: 'fix_deposit',
    command: 'fix',
    label: 'fix deposit — insert atoms over time',
    section: 'control',
    category: 'Insert / remove',
    doc: 'https://docs.lammps.org/fix_deposit.html',
    params: [
      str('id', 'Fix ID', 'deposit'),
      str('group', 'Group for new atoms', 'all'),
      num('n', 'N — total insertions', '1000'),
      str('type', 'Atom type of inserted atoms', '1'),
      num('m', 'M — insert one every M steps', '100'),
      num('seed', 'RNG seed', '29494'),
      str('region', 'region-ID (insertion volume)', 'myblock'),
      flag('near', 'near R — keep distance from existing'),
      num('nearDist', 'near distance R', '2.0'),
      en('units', 'units kw', ['', 'lattice', 'box'], '', 'empty = LAMMPS default (lattice)'),
      str('extra', 'More keywords', '', 'vz lo hi · gaussian x y z s · rate V · target …'),
    ],
    build: v => [
      line('fix', v.id, v.group, 'deposit', v.n, v.type, v.m, v.seed,
        v.region && line('region', v.region),
        v.near === 'yes' ? line('near', v.nearDist) : '',
        v.units ? line('units', v.units) : '',
        v.extra),
    ],
  },
  {
    id: 'fix_pour',
    command: 'fix',
    label: 'fix pour — rain granular particles',
    section: 'control',
    category: 'Insert / remove',
    doc: 'https://docs.lammps.org/fix_pour.html',
    params: [
      str('id', 'Fix ID', 'pour'),
      str('group', 'Group for new particles', 'all'),
      num('n', 'N — total particles', '10000'),
      str('type', 'Atom type of inserted particles', '1'),
      num('seed', 'RNG seed', '19985583'),
      str('region', 'region-ID (insertion volume)', 'disk'),
      str('diam', 'diam style args', 'range 0.9 1.1', 'one D · range Dlo Dhi · poly …'),
      str('vol', 'vol fraction + attempts', '', 'e.g. 0.33 100'),
      num('rate', 'Insertion-volume descent velocity', '0.0'),
      str('extra', 'More keywords', '', 'dens lo hi · vel … · mol ID …'),
    ],
    build: v => [
      line('fix', v.id, v.group, 'pour', v.n, v.type, v.seed,
        v.region && line('region', v.region),
        line('diam', v.diam),
        v.vol.trim() ? line('vol', v.vol) : '',
        Number(v.rate) !== 0 ? line('rate', v.rate) : '',
        v.extra),
    ],
  },
  {
    id: 'fix_evaporate',
    command: 'fix',
    label: 'fix evaporate — delete atoms over time',
    section: 'control',
    category: 'Insert / remove',
    doc: 'https://docs.lammps.org/fix_evaporate.html',
    params: [
      str('id', 'Fix ID', 'evap'),
      str('group', 'Group', 'liquid'),
      num('n', 'Delete every N steps', '1000'),
      num('m', 'Atoms deleted each time', '10'),
      str('region', 'Region ID (required)', 'surface'),
      num('seed', 'Random seed', '49892'),
      flag('molecule', 'molecule yes — remove whole molecules'),
    ],
    // docs.lammps.org/fix_evaporate.html: "fix ID group-ID evaporate N M
    // region-ID seed" — all four are required; "keyword = molecule".
    build: v => [
      line('fix', v.id, v.group, 'evaporate', v.n, v.m, v.region, v.seed,
        v.molecule === 'yes' ? 'molecule yes' : ''),
    ],
  },
  {
    id: 'fix_heat_cmd',
    command: 'fix',
    label: 'fix heat — add/remove energy',
    section: 'control',
    category: 'Thermostats',
    doc: 'https://docs.lammps.org/fix_heat.html',
    params: [
      str('id', 'Fix ID', 'heater'),
      str('group', 'Group', 'hotend'),
      num('n', 'Apply every N steps', '100'),
      num('flux', 'Energy add rate (+/-)', '1.0'),
    ],
    build: v => [line('fix', v.id, v.group, 'heat', v.n, v.flux)],
  },
  {
    id: 'fix_gcmc',
    command: 'fix',
    label: 'fix gcmc — grand-canonical MC exchange',
    section: 'control',
    category: 'Insert / remove',
    doc: 'https://docs.lammps.org/fix_gcmc.html',
    params: [
      str('id', 'Fix ID', 'exchange'),
      str('group', 'Group (gas type)', 'gas'),
      num('nevery', 'N — invoke every N steps', '100'),
      num('nexchg', 'X — exchanges attempted every N steps', '100'),
      num('nmove', 'M — MC moves attempted every N steps', '100'),
      str('type', 'Inserted atom type (0 with mol)', '1'),
      num('seed', 'RNG seed', '6172'),
      num('temp', 'Reservoir temperature T', '300.0'),
      num('mu', 'Chemical potential mu', '-1.0'),
      num('disp', 'Max MC displacement', '0.5'),
      str('extra', 'Keywords', '', 'pressure P · fugacity_coeff f · mol ID · region ID · full_energy …'),
    ],
    // docs.lammps.org/fix_gcmc.html: "fix ID group-ID gcmc N X M type seed T
    // mu displace keyword values ..." — X = "average number of GCMC exchanges
    // to attempt every N steps", M = "average number of MC moves"; mu stays
    // required even when the pressure keyword is used.
    build: v => [
      line('fix', v.id, v.group, 'gcmc', v.nevery, v.nexchg, v.nmove,
        v.type, v.seed, v.temp, v.mu, v.disp, v.extra),
    ],
  },
  {
    id: 'fix_modify_cmd',
    command: 'fix_modify',
    label: 'fix_modify — tune an existing fix',
    section: 'control',
    category: 'Lifecycle',
    doc: 'https://docs.lammps.org/fix_modify.html',
    params: [
      str('fixid', 'Fix ID', 'integrate'),
      str('args', 'Options', '', 'e.g. temp myTemp · energy yes'),
    ],
    build: v => [line('fix_modify', v.fixid, v.args)],
  },
  {
    id: 'compute_modify',
    command: 'compute_modify',
    label: 'compute_modify — tune a compute',
    section: 'control',
    category: 'Lifecycle',
    doc: 'https://docs.lammps.org/compute_modify.html',
    params: [
      str('compid', 'Compute ID', 'myTemp'),
      str('args', 'Options', 'dynamic yes', 'e.g. dynamic/dof yes · extra/dof N'),
    ],
    build: v => [line('compute_modify', v.compid, v.args)],
  },
  {
    id: 'min_modify',
    command: 'min_modify',
    label: 'min_modify — minimizer tuning',
    section: 'control',
    category: 'Minimization',
    doc: 'https://docs.lammps.org/min_modify.html',
    params: [str('args', 'Keywords', '', 'e.g. dmax 0.1 · line quadratic')],
    build: v => (v.args.trim() ? [line('min_modify', v.args)] : []),
  },
  {
    id: 'unfix_cmd',
    command: 'unfix',
    label: 'unfix — remove a fix',
    section: 'control',
    category: 'Lifecycle',
    doc: 'https://docs.lammps.org/unfix.html',
    params: [str('fixid', 'Fix ID', 'integrate')],
    build: v => [line('unfix', v.fixid)],
  },
  {
    id: 'undump_cmd',
    command: 'undump',
    label: 'undump — remove a dump',
    section: 'control',
    category: 'Lifecycle',
    doc: 'https://docs.lammps.org/undump.html',
    params: [str('dumpid', 'Dump ID', 'traj')],
    build: v => [line('undump', v.dumpid)],
  },
  {
    id: 'uncompute_cmd',
    command: 'uncompute',
    label: 'uncompute — remove a compute',
    section: 'control',
    category: 'Lifecycle',
    doc: 'https://docs.lammps.org/uncompute.html',
    params: [str('compid', 'Compute ID', 'myMSD')],
    build: v => [line('uncompute', v.compid)],
  },
  {
    id: 'variable_atom',
    command: 'variable',
    label: 'variable — atom-style expression',
    section: 'control',
    category: 'Scripting',
    doc: 'https://docs.lammps.org/variable.html',
    params: [
      str('name', 'Name', 'myCoord'),
      // docs.lammps.org/variable.html: "atom vector = id, mass, type, mol,
      // radius, q, x, y, z, vx, vy, vz, fx, fy, fz" — bare names, no prefix.
      str('expr', 'Per-atom formula', 'x>5.0', 'quote it if it contains spaces'),
    ],
    build: v => [line('variable', v.name, 'atom', v.expr)],
  },
  {
    id: 'if_cmd',
    command: 'if',
    label: 'if — conditional block',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/if.html',
    params: [
      str('condition', 'Boolean condition', '${steps} > 10000'),
      str('thenBlock', 'Then commands', '"print \'done\'"', 'comma-separated "cmd" strings'),
      str('elseBlock', 'Else commands', '', 'optional comma-separated "cmd" strings'),
    ],
    build: v => [
      line('if', `"${v.condition}"`, `then ${v.thenBlock}`,
        v.elseBlock.trim() ? `else ${v.elseBlock}` : ''),
    ],
  },
  {
    id: 'label_cmd',
    command: 'label',
    label: 'label — jump target',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/label.html',
    params: [str('id', 'Label ID', 'loopStart')],
    build: v => [line('label', v.id)],
  },
  {
    id: 'jump_cmd',
    command: 'jump',
    label: 'jump — continue in another file',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/jump.html',
    params: [
      str('file', 'File', 'in.equil'),
      str('label', 'Label inside file', '', 'optional; SELF = current file'),
    ],
    build: v => [line('jump', v.file || 'in.equil', v.label)],
  },
  {
    id: 'next_cmd',
    command: 'next',
    label: 'next — advance loop variables',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/next.html',
    params: [str('vars', 'Variable names', 'a', 'space-separated list')],
    build: v => [line('next', v.vars)],
  },
  {
    id: 'include_cmd',
    command: 'include',
    label: 'include — read another input file',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/include.html',
    params: [str('file', 'File', 'run.npt')],
    build: v => [line('include', v.file || 'run.npt')],
  },
  {
    id: 'shell_cmd',
    command: 'shell',
    label: 'shell — run a shell command',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/shell.html',
    params: [str('cmd', 'Command', 'mkdir results')],
    build: v => [line('shell', v.cmd)],
  },
  {
    id: 'clear_cmd',
    command: 'clear',
    label: 'clear — reset simulation state',
    section: 'control',
    category: 'Lifecycle',
    doc: 'https://docs.lammps.org/clear.html',
    params: [],
    build: () => ['clear'],
  },
  {
    id: 'echo_cmd',
    command: 'echo',
    label: 'echo — echo input to output',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/echo.html',
    params: [en('mode', 'Mode', ['log', 'screen', 'both'], 'log')],
    build: v => [line('echo', v.mode)],
  },
  {
    id: 'info_cmd',
    command: 'info',
    label: 'info — report system details',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/info.html',
    params: [
      str('args', 'Category + args', 'all', 'all · systems · box · atoms · communication …'),
    ],
    build: v => [line('info', v.args || 'all')],
  },
  {
    id: 'quit_cmd',
    command: 'quit',
    label: 'quit — stop reading the script',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/quit.html',
    params: [],
    build: () => ['quit'],
  },
  {
    id: 'partition_cmd',
    command: 'partition',
    label: 'partition — run command on sub-partitions',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/partition.html',
    params: [
      str('range', 'Partition range', '1 2', 'single N · range N M · * · *N'),
      str('command', 'Command to invoke', '"thermo 1000"'),
    ],
    build: v => [line('partition', v.range, v.command)],
  },
  {
    id: 'geturl',
    command: 'geturl',
    label: 'geturl — download a file',
    section: 'control',
    category: 'Script flow',
    doc: 'https://docs.lammps.org/geturl.html',
    params: [
      str('url', 'URL', 'https://lammps.org/potentials/Cu_u3.eam'),
      str('output', 'Output file', '', 'optional'),
    ],
    // docs.lammps.org/geturl.html: "geturl url keyword args ..." with
    // "output filename = write to filename instead of inferring the name"
    build: v => [line('geturl', v.url, v.output && line('output', v.output))],
  },
  {
    id: 'fix_ave_chunk',
    command: 'fix',
    label: 'fix ave/chunk — profile per spatial chunk',
    section: 'control',
    category: 'Averaging',
    doc: 'https://docs.lammps.org/fix_ave_chunk.html',
    params: [
      str('id', 'Fix ID', 'avechunk'),
      str('group', 'Group', 'all'),
      str('chunk', 'chunk-ID (compute chunk/atom)', 'myChunk'),
      num('nevery', 'Nevery', '100'),
      num('nrepeat', 'Nrepeat', '5'),
      num('nfreq', 'Nfreq', '1000'),
      str('values', 'Values', 'vx', 'vx vy vz c_myComp …'),
      str('file', 'Output file', 'profile.txt'),
      str('extra', 'Keywords', '', 'e.g. norm sample · ave running · bias …'),
    ],
    // docs.lammps.org/fix_ave_chunk.html: "fix ID group-ID ave/chunk Nevery
    // Nrepeat Nfreq chunkID value1 value2 ... keyword args ..."
    build: v => [line('fix', v.id, v.group, 'ave/chunk', v.nevery, v.nrepeat, v.nfreq,
      v.chunk, v.values, v.file && line('file', v.file), v.extra)],
  },
  {
    id: 'fix_ave_correlate',
    command: 'fix',
    label: 'fix ave/correlate — correlation analysis',
    section: 'control',
    category: 'Averaging',
    doc: 'https://docs.lammps.org/fix_ave_correlate.html',
    params: [
      str('id', 'Fix ID', 'corr'),
      str('group', 'Group (ignored)', 'all'),
      num('nevery', 'Nevery', '100'),
      num('nrepeat', 'Nrepeat', '5'),
      num('nfreq', 'Nfreq', '1000'),
      str('args', 'Values + keywords', 'c_thermo_temp type auto file corr.txt', 'c_/f_/v_ inputs · type auto · file F · ave running'),
    ],
    build: v => [line('fix', v.id, v.group, 'ave/correlate', v.nevery, v.nrepeat,
      v.nfreq, v.args)],
  },
  {
    id: 'fix_qeq_reaxff',
    command: 'fix',
    label: 'fix qeq/reaxff — ReaxFF charge equilibration',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_qeq_reaxff.html',
    // [VERIFIED 2026-09-22] docs.lammps.org/fix_qeq_reaxff.html:
    //   fix ID group-ID qeq/reaxff Nevery cutlo cuthi tolerance params args
    //   example: fix 1 all qeq/reaxff 1 0.0 10.0 1.0e-6 reaxff
    params: [
      str('id', 'Fix ID', 'qeq'),
      str('group', 'Group', 'all'),
      num('nevery', 'Every N steps', '1'),
      num('cutlo', 'Taper cutoff low', '0.0'),
      num('cuthi', 'Taper cutoff high', '10.0'),
      num('tolerance', 'Convergence tolerance', '1.0e-6'),
      str('params', 'Params', 'reaxff', 'a parameter file, or "reaxff" to read them from the force field'),
      str('args', 'Extra keywords', '', 'e.g. maxiter N · dual · nowarn'),
    ],
    build: v => [
      line('fix', v.id, v.group, 'qeq/reaxff',
        v.nevery, v.cutlo, v.cuthi, v.tolerance, v.params, v.args),
    ],
  },
  {
    id: 'fix_reaxff_species',
    command: 'fix',
    label: 'fix reaxff/species — molecule output',
    section: 'control',
    category: 'Output',
    doc: 'https://docs.lammps.org/fix_reaxff_species.html',
    params: [
      str('id', 'Fix ID', 'spec'),
      str('group', 'Group', 'all'),
      num('nevery', 'Nevery (sample bond orders)', '10'),
      num('nrepeat', 'Nrepeat (samples averaged)', '10'),
      num('nfreq', 'Nfreq (output every)', '100'),
      str('file', 'Species file', 'species.out'),
      str('extra', 'Keywords', '', 'cutoff I J R · element C H O · position N file · delete file …'),
    ],
    // docs.lammps.org/fix_reaxff_species.html: "fix ID group-ID
    // reaxff/species Nevery Nrepeat Nfreq filename keyword value ..." — the
    // filename is positional; "keyword = cutoff or element or position or
    // delete or delete_rate_limit".
    build: v => [line('fix', v.id, v.group || 'all', 'reaxff/species', v.nevery, v.nrepeat, v.nfreq,
      v.file, v.extra)],
  },
  {
    id: 'fix_temp_csvr',
    command: 'fix',
    label: 'fix temp/csvr — stochastic velocity rescaling',
    section: 'control',
    category: 'Thermostats',
    doc: 'https://docs.lammps.org/fix_temp_csvr.html',
    params: [
      str('id', 'Fix ID', 'csvr'),
      str('group', 'Group', 'all'),
      num('t_start', 'T start', '300.0'),
      num('t_end', 'T end', '300.0'),
      num('t_damp', 'T damp', '0.1'),
      num('seed', 'Seed', '12345'),
    ],
    build: v => [line('fix', v.id, v.group, 'temp/csvr', v.t_start, v.t_end, v.t_damp, v.seed)],
  },
  {
    id: 'fix_bond_break',
    command: 'fix',
    label: 'fix bond/break — break bonds on stretch',
    section: 'control',
    category: 'Insert / remove',
    doc: 'https://docs.lammps.org/fix_bond_break.html',
    params: [
      str('id', 'Fix ID', 'brk'),
      str('group', 'Group', 'all'),
      num('n', 'Check every N steps', '1'),
      str('btype', 'Bond type', '1'),
      num('rmin', 'Rmax — bonds longer than this can break', '5.0'),
      str('prob', 'prob fraction seed (optional)', '', 'e.g. 0.5 49829'),
    ],
    // docs.lammps.org/fix_bond_break.html: "fix ID group-ID bond/break Nevery
    // bondtype Rmax keyword values ..." with "keyword = prob" and "prob values
    // = fraction seed" — there is no maxdistance keyword.
    build: v => [line('fix', v.id, v.group, 'bond/break', v.n, v.btype, v.rmin,
      v.prob && line('prob', v.prob))],
  },
  {
    id: 'fix_bond_create',
    command: 'fix',
    label: 'fix bond/create — create bonds on approach',
    section: 'control',
    category: 'Insert / remove',
    doc: 'https://docs.lammps.org/fix_bond_create.html',
    params: [
      str('id', 'Fix ID', 'bcreate'),
      str('group', 'Group', 'all'),
      num('n', 'Check every N steps', '10'),
      str('itype', 'Atom type i', '1'),
      str('jtype', 'Atom type j', '2'),
      num('rmin', 'Rmin — bond when closer than', '0.8'),
      str('btype', 'Type of created bonds', '1'),
      str('iparam', 'iparam maxbond newtype (optional)', '', 'e.g. 2 3'),
      str('jparam', 'jparam maxbond newtype (optional)', '', 'e.g. 1 27'),
      str('prob', 'prob fraction seed (optional)', '', 'e.g. 0.5 85784'),
    ],
    // docs.lammps.org/fix_bond_create.html: "fix ID group-ID style Nevery itype
    // jtype Rmin bondtype keyword values ..." with "iparam values = maxbond,
    // newtype", "jparam values = maxbond, newtype", "prob values = fraction seed".
    build: v => [line('fix', v.id, v.group, 'bond/create', v.n, v.itype, v.jtype, v.rmin, v.btype,
      v.iparam && line('iparam', v.iparam), v.jparam && line('jparam', v.jparam),
      v.prob && line('prob', v.prob))],
  },
  {
    id: 'fix_adapt',
    command: 'fix',
    label: 'fix adapt — change a force-field or atom parameter during a run',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_adapt.html',
    params: [
      str('id', 'Fix ID', 'ramp'),
      str('group', 'Group', 'all'),
      num('n', 'Every N steps (0 = once, before the run)', '1'),
      en('attribute', 'Attribute', ['pair', 'atom', 'bond', 'angle', 'dihedral', 'improper', 'kspace'], 'pair'),
      str('args', 'Attribute args', 'lj/cut epsilon * * v_eps',
        'pair: pstyle pparam I J v_name · atom: atomparam v_name · bond: bstyle bparam I v_name · kspace: v_name'),
      str('keywords', 'Keywords (optional)', '', 'scale yes/no · reset yes/no · mass yes/no'),
    ],
    // docs.lammps.org/fix_adapt.html: "fix ID group-ID adapt N attribute args ... keyword value ..."; "N = adapt
    // simulation settings every this many timesteps"; "If N is specified as 0, the specified attributes are only
    // changed once, before the simulation begins."; "*pair* args = pstyle pparam I J v_name"; "*atom* args = atomparam
    // v_name"; "*bond* args = bstyle bparam I v_name", "*angle* args = astyle aparam I v_name", and the same for
    // *dihedral* and *improper*; "*scale* value = *no* or *yes*"; "*reset* value = *no* or *yes*". The kspace
    // attribute takes one v_name: "The *kspace* keyword used the specified variable as a scale factor on the energy,
    // forces, virial calculated by whatever k-space solver is defined by the kspace_style command."
    build: v => [line('fix', v.id, v.group, 'adapt', v.n, v.attribute, v.args, v.keywords)],
  },
  {
    id: 'fix_nve_asphere',
    command: 'fix',
    label: 'fix nve/asphere — NVE for aspherical particles',
    section: 'control',
    category: 'Integrators',
    doc: 'https://docs.lammps.org/fix_nve_asphere.html',
    params: [
      str('id', 'Fix ID', 'nveAsphere'),
      str('group', 'Group', 'all'),
    ],
    // docs.lammps.org/fix_nve_asphere.html: "Perform constant NVE integration to update position, velocity,
    // orientation, and angular velocity for aspherical particles in the group each timestep." "All particles in the
    // group must be finite-size." Needs atom_style ellipsoid.
    build: v => [line('fix', v.id, v.group, 'nve/asphere')],
  },
  {
    id: 'fix_wall_gran',
    command: 'fix',
    label: 'fix wall/gran — frictional wall for granular particles',
    section: 'control',
    category: 'Walls',
    doc: 'https://docs.lammps.org/fix_wall_gran.html',
    params: [
      str('id', 'Fix ID', 'floor'),
      str('group', 'Group', 'all'),
      en('fstyle', 'Contact model', ['hooke', 'hooke/history', 'hertz/history', 'granular'], 'hooke/history'),
      str('fparams', 'Contact parameters', '2000.0 NULL 50.0 NULL 0.5 0',
        'hooke and hertz: Kn Kt gamma_n gamma_t xmu dampflag · granular: the pair_coeff model words'),
      en('wallstyle', 'Wall', ['xplane', 'yplane', 'zplane', 'zcylinder'], 'zplane'),
      str('wallargs', 'Wall position', '0.0 NULL', 'plane: lo hi (NULL = no wall) · zcylinder: radius'),
      str('keywords', 'Keywords (optional)', '', 'wiggle dim amplitude period · shear dim vshear · contacts'),
    ],
    // docs.lammps.org/fix_wall_gran.html: "fix ID group-ID wall/gran fstyle fstyle_params wallstyle args keyword
    // values ..."; "The equation for the force between the wall and particles touching it is the same as the
    // corresponding equation on the pair_style gran/* and pair_style granular doc pages, in the limit of one of the two
    // particles going to infinite radius and mass (flat wall)." "If a NULL is used for *Kt*, then a default value is
    // used where *Kt* = 2/7 *Kn*" and "If a NULL is used for *gamma_t*, then a default value is used where *gamma_t* =
    // 1/2 *gamma_n*." Needs atom_style sphere.
    build: v => [line('fix', v.id, v.group, 'wall/gran', v.fstyle, v.fparams, v.wallstyle, v.wallargs, v.keywords)],
  },
  {
    id: 'fix_freeze',
    command: 'fix',
    label: 'fix freeze — hold granular particles in place',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_freeze.html',
    params: [
      str('id', 'Fix ID', 'frozen'),
      str('group', 'Group', 'all'),
    ],
    // docs.lammps.org/fix_freeze.html: "Zero out the force and torque on a granular particle. This is useful for
    // preventing certain particles from moving in a simulation." "There can only be a single freeze fix defined."
    build: v => [line('fix', v.id, v.group, 'freeze')],
  },
  {
    id: 'fix_rattle',
    command: 'fix',
    label: 'fix rattle — constrain bonds/angles, positions and velocities',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_shake.html',
    params: [
      str('id', 'Fix ID', 'rattle'),
      str('group', 'Group', 'water'),
      num('tol', 'Tolerance', '1.0e-4'),
      num('iter', 'Max iterations', '20'),
      num('nprint', 'Print statistics every N steps (0 = never)', '0'),
      str('args', 'Constraints + keywords', 'b 1 a 1', 'b N · a N · t N · m mass · mol ID · kbond K · store yes'),
    ],
    // docs.lammps.org/fix_shake.html: "fix ID group-ID style tol iter N constraint values ..." with "N = print SHAKE
    // or RATTLE statistics every this many timesteps (0 = never)"; "*b* values = one or more bond types (may use type
    // labels)".
    build: v => [line('fix', v.id, v.group, 'rattle', v.tol, v.iter, v.nprint, v.args)],
  },
  {
    id: 'fix_any',
    command: 'fix',
    label: 'fix — any style (free-form)',
    section: 'control',
    category: 'Any style',
    doc: 'https://docs.lammps.org/fix.html',
    params: [
      str('id', 'Fix ID', 'myFix'),
      str('group', 'Group', 'all'),
      str('style', 'Style', 'nve', 'any of the ~330 fix styles'),
      str('args', 'Style args', '', 'style-specific arguments'),
    ],
    build: v => [line('fix', v.id, v.group, v.style, v.args)],
  },
  {
    id: 'raw_line',
    command: 'raw',
    label: 'raw line — emit verbatim',
    section: 'control',
    category: 'Import',
    doc: 'https://docs.lammps.org/Commands_parse.html',
    params: [
      str('line', 'Verbatim line', '', 'emitted exactly as typed'),
    ],
    build: v => (v.line.trim() ? [v.line] : []),
  },
  {
    id: 'neb_cmd',
    command: 'neb',
    label: 'neb — nudged elastic band',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/neb.html',
    // docs.lammps.org/neb.html: "neb etol ftol N1 N2 Nevery file-style arg
    // keyword values" with "file-style = final or each or none".
    params: [str('args', 'Arguments', '0.0 0.001 1000 500 50 none', 'etol ftol N1 N2 Nevery final|each file · none')],
    build: v => [line('neb', v.args)],
  },
  {
    id: 'neb_spin_cmd',
    command: 'neb/spin',
    label: 'neb/spin — spin NEB',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/neb_spin.html',
    // docs.lammps.org/neb_spin.html: "neb/spin etol ttol N1 N2 Nevery
    // file-style arg keyword" with "file-style = final or each or none".
    params: [str('args', 'Arguments', '0.0 0.001 1000 500 50 none', 'etol ttol N1 N2 Nevery final|each file · none')],
    build: v => [line('neb/spin', v.args)],
  },
  {
    id: 'prd_cmd',
    command: 'prd',
    label: 'prd — parallel replica dynamics',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/prd.html',
    params: [str('args', 'Arguments', '10000 100 100 12345', 't_event t_ideal nloops seed')],
    build: v => [line('prd', v.args)],
  },
  {
    id: 'tad_cmd',
    command: 'tad',
    label: 'tad — temperature-accelerated dynamics',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/tad.html',
    params: [str('args', 'Arguments', '10000 100 100 12345', 't_event t_ideal nloops seed')],
    build: v => [line('tad', v.args)],
  },
  {
    id: 'temper_cmd',
    command: 'temper',
    label: 'temper — parallel tempering',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/temper.html',
    // docs.lammps.org/temper.html: "temper Nsteps Nevery temp fix-ID seed1
    // seed2 index" (index optional).
    params: [str('args', 'Arguments', '100000 100 $t tempfix 0 58728', 'Nsteps Nevery temp fix-ID seed1 seed2 [index]')],
    build: v => [line('temper', v.args)],
  },
  {
    id: 'temper_grem',
    command: 'temper/grem',
    label: 'temper/grem — generalized REST',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/temper_grem.html',
    params: [str('args', 'Arguments', '100 100 2 12345 1.03 300 500', 'N steps index seed gamma Tlo Thi')],
    build: v => [line('temper/grem', v.args)],
  },
  {
    id: 'temper_npt',
    command: 'temper/npt',
    label: 'temper/npt — tempering with NPT',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/temper_npt.html',
    params: [str('args', 'Arguments', '100 100 100 2 12345 1.0 1.0', 'N swap steps temp index seed P start')],
    build: v => [line('temper/npt', v.args)],
  },
  {
    id: 'hyper_cmd',
    command: 'hyper',
    label: 'hyper — hyperdynamics',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/hyper.html',
    params: [str('args', 'Arguments', '100 0.1 10000 100 …', 'see docs for full grammar')],
    build: v => [line('hyper', v.args)],
  },
  {
    id: 'rerun',
    command: 'rerun',
    label: 'rerun — post-process dump frames',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/rerun.html',
    params: [
      str('file', 'Dump file pattern', 'dump.*'),
      str('args', 'Keywords', 'dump x y z', 'dump/first/last/every/… + fields'),
    ],
    build: v => [line('rerun', v.file || 'dump.*', v.args)],
  },
  {
    id: 'dynamical_matrix_cmd',
    command: 'dynamical_matrix',
    label: 'dynamical_matrix — phonon dynamical matrix',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/dynamical_matrix.html',
    params: [str('args', 'Keywords', '', 'e.g. binary file …'),
             str('group', 'Group', 'all')],
    build: v => [line('dynamical_matrix', v.group, v.args)],
  },
  {
    id: 'third_order_cmd',
    command: 'third_order',
    label: 'third_order — third-order force constants',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/third_order.html',
    params: [str('args', 'Keywords', '', 'e.g. binary file …'),
             str('group', 'Group', 'all')],
    build: v => [line('third_order', v.group, v.args)],
  },
  {
    id: 'fitpod_cmd',
    command: 'fitpod',
    label: 'fitpod — fit POD potential',
    section: 'control',
    category: 'Actions',
    doc: 'https://docs.lammps.org/fitpod_command.html',
    params: [str('args', 'Arguments', 'pod.fitpod', 'input file')],
    build: v => [line('fitpod', v.args)],
  },
  {
    id: 'kim_cmd',
    command: 'kim',
    label: 'kim — OpenKIM models',
    section: 'control',
    category: 'Interfaces',
    doc: 'https://docs.lammps.org/kim_commands.html',
    params: [str('args', 'Arguments', 'init Mo_… metal unit conversion', 'init | query | …')],
    build: v => [line('kim', v.args)],
  },
  {
    id: 'mdi_cmd',
    command: 'mdi',
    label: 'mdi — MDI driver/engine coupling',
    section: 'control',
    category: 'Interfaces',
    doc: 'https://docs.lammps.org/mdi.html',
    params: [str('args', 'Arguments', 'engine live', 'see MDI docs')],
    build: v => [line('mdi', v.args)],
  },
  {
    id: 'python_cmd',
    command: 'python',
    label: 'python — invoke Python code',
    section: 'control',
    category: 'Interfaces',
    doc: 'https://docs.lammps.org/python.html',
    params: [
      str('func', 'Function name', 'myFunc'),
      // docs.lammps.org/python.html: "file arg = filename" and "here arg =
      // inline" (inline Python code, not a file name).
      str('args', 'Keywords', 'input 1 2 format ii return v_res file here.py', 'input N … format … return v_x · file name.py | here inline-code'),
    ],
    build: v => [line('python', v.func, v.args)],
  },
  {
    id: 'plugin_cmd',
    command: 'plugin',
    label: 'plugin — load/unload plugins',
    section: 'control',
    category: 'Interfaces',
    doc: 'https://docs.lammps.org/plugin.html',
    params: [
      en('action', 'Action', ['load', 'unload'], 'load'),
      str('args', 'Arguments', 'myplugin.so', 'library path / plugin class …'),
    ],
    build: v => [line('plugin', v.action, v.args)],
  },
  {
    id: 'fix_nve_limit',
    command: 'fix',
    label: 'fix nve/limit — NVE with a cap on each step',
    section: 'control',
    category: 'Integrators',
    doc: 'https://docs.lammps.org/fix_nve_limit.html',
    params: [
      str('id', 'Fix ID', 'limited'),
      str('group', 'Group', 'all'),
      num('xmax', 'Max move per step', '0.1', 'distance units; useful to relax overlapping atoms'),
    ],
    // docs.lammps.org/fix_nve_limit.html: "fix ID group-ID nve/limit xmax";
    // "xmax = maximum distance an atom can move in one timestep (distance
    // units)".
    build: v => [line('fix', v.id, v.group, 'nve/limit', v.xmax)],
  },
  {
    id: 'fix_nve_sphere',
    command: 'fix',
    label: 'fix nve/sphere — NVE for finite-size spheres',
    section: 'control',
    category: 'Integrators',
    doc: 'https://docs.lammps.org/fix_nve_sphere.html',
    params: [
      str('id', 'Fix ID', 'integrate'),
      str('group', 'Group', 'all'),
      str('keywords', 'Keywords', '', 'e.g. update dipole · disc'),
    ],
    // docs.lammps.org/fix_nve_sphere.html: "fix ID group-ID nve/sphere"
    // with optional keywords "update" (dipole or dipole/dlm) and "disc". It
    // needs an atom style with radius, omega and torque, such as sphere.
    build: v => [line('fix', v.id, v.group, 'nve/sphere', v.keywords)],
  },
  {
    id: 'fix_nvt_sllod',
    command: 'fix',
    label: 'fix nvt/sllod — thermostat for sheared flow (with fix deform remap v)',
    section: 'control',
    category: 'Thermostats',
    doc: 'https://docs.lammps.org/fix_nvt_sllod.html',
    params: [
      str('id', 'Fix ID', 'sllod'),
      str('group', 'Group', 'all'),
      num('tstart', 'T start', '1.0'),
      num('tstop', 'T stop', '1.0'),
      num('tdamp', 'T damp', '1.0'),
      str('keywords', 'Keywords', '', 'e.g. tchain 1 · psllod yes'),
    ],
    // docs.lammps.org/fix_nvt_sllod.html: "fix ID group-ID nvt/sllod keyword
    // value ..."; "keyword = temp and other keywords from the fix nvt
    // command"; "temp values = Tstart Tstop Tdamp". It is used with fix
    // deform ... remap v.
    build: v => [line('fix', v.id, v.group, 'nvt/sllod temp', v.tstart, v.tstop, v.tdamp, v.keywords)],
  },
  {
    id: 'fix_spring_self',
    command: 'fix',
    label: 'fix spring/self — tether each atom to its start',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_spring_self.html',
    params: [
      str('id', 'Fix ID', 'tether'),
      str('group', 'Group', 'all'),
      num('k', 'Spring constant K', '10.0'),
      en('dir', 'Directions', ['', 'xyz', 'xy', 'xz', 'yz', 'x', 'y', 'z'], '', 'blank = all three (xyz)'),
    ],
    // docs.lammps.org/fix_spring_self.html: "fix ID group-ID spring/self K
    // dir"; "K = spring constant (force/distance units)"; "dir = xyz, xy, xz,
    // yz, x, y, or z (optional, default: xyz)".
    build: v => [line('fix', v.id, v.group, 'spring/self', v.k, v.dir)],
  },
  {
    id: 'fix_planeforce',
    command: 'fix',
    label: 'fix planeforce — keep motion in a plane',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_planeforce.html',
    params: [
      str('id', 'Fix ID', 'inplane'),
      str('group', 'Group', 'all'),
      num('x', 'Normal x', '0'), num('y', 'Normal y', '0'), num('z', 'Normal z', '1'),
    ],
    // docs.lammps.org/fix_planeforce.html: "fix ID group-ID planeforce x y z";
    // "x y z = 3-vector that is normal to the plane".
    build: v => [line('fix', v.id, v.group, 'planeforce', v.x, v.y, v.z)],
  },
  {
    id: 'fix_lineforce',
    command: 'fix',
    label: 'fix lineforce — keep motion along a line',
    section: 'control',
    category: 'Constraints',
    doc: 'https://docs.lammps.org/fix_lineforce.html',
    params: [
      str('id', 'Fix ID', 'online'),
      str('group', 'Group', 'all'),
      num('x', 'Direction x', '1'), num('y', 'Direction y', '0'), num('z', 'Direction z', '0'),
    ],
    // docs.lammps.org/fix_lineforce.html: "fix ID group-ID lineforce x y z";
    // "x y z = direction of line as a 3-vector".
    build: v => [line('fix', v.id, v.group, 'lineforce', v.x, v.y, v.z)],
  },
  {
    id: 'fix_wall_region',
    command: 'fix',
    label: 'fix wall/region — wall on a region surface',
    section: 'control',
    category: 'Walls',
    doc: 'https://docs.lammps.org/fix_wall_region.html',
    params: [
      str('id', 'Fix ID', 'container'),
      str('group', 'Group', 'all'),
      str('region', 'Region ID', 'inside'),
      en('style', 'Potential', ['lj93', 'lj126', 'lj1043', 'colloid', 'harmonic', 'morse'], 'harmonic'),
      str('args', 'Args and cutoff', '1.0 1.0 2.5', 'epsilon sigma cutoff · morse: D0 alpha r0 cutoff'),
    ],
    // docs.lammps.org/fix_wall_region.html: "fix ID group-ID wall/region
    // regionID style args ... cutoff"; "style = lj93 or lj126 or lj1043 or
    // colloid or harmonic or morse"; "args for styles lj93 or lj126 or lj1043
    // or colloid or harmonic = epsilon sigma"; "args for style morse = D_0
    // alpha r_0"; "cutoff = distance from wall at which wall-particle
    // interaction is cut off".
    build: v => [line('fix', v.id, v.group, 'wall/region', v.region, v.style, v.args)],
  },
  {
    id: 'fix_viscosity',
    command: 'fix',
    label: 'fix viscosity — Muller-Plathe momentum swaps',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_viscosity.html',
    params: [
      str('id', 'Fix ID', 'mpVisc'),
      str('group', 'Group', 'all'),
      num('n', 'Swap every N steps', '100'),
      en('vdim', 'Momentum component', ['x', 'y', 'z'], 'x'),
      en('pdim', 'Layer direction', ['x', 'y', 'z'], 'z'),
      num('nbin', 'Layers Nbin (even)', '20'),
      str('keywords', 'Keywords', '', 'e.g. swap 1 · vtarget INF'),
    ],
    // docs.lammps.org/fix_viscosity.html: "fix ID group-ID viscosity N vdim
    // pdim Nbin keyword value ..."; "vdim = x or y or z"; "pdim = x or y or
    // z"; "Nbin = # of layers in pdim direction (must be even number)";
    // "keyword = swap or target".
    build: v => [line('fix', v.id, v.group, 'viscosity', v.n, v.vdim, v.pdim, v.nbin, v.keywords)],
  },
  {
    id: 'fix_thermal_conductivity',
    command: 'fix',
    label: 'fix thermal/conductivity — Muller-Plathe energy swaps',
    section: 'control',
    category: 'Forcing',
    doc: 'https://docs.lammps.org/fix_thermal_conductivity.html',
    params: [
      str('id', 'Fix ID', 'mpHeat'),
      str('group', 'Group', 'all'),
      num('n', 'Swap every N steps', '100'),
      en('edim', 'Layer direction', ['x', 'y', 'z'], 'z'),
      num('nbin', 'Layers Nbin (even)', '20'),
      str('keywords', 'Keywords', '', 'e.g. swap 1'),
    ],
    // docs.lammps.org/fix_thermal_conductivity.html: "fix ID group-ID
    // thermal/conductivity N edim Nbin keyword value ..."; "edim = x or y or
    // z"; "Nbin = # of layers in edim direction (must be even number)";
    // "keyword = swap".
    build: v => [line('fix', v.id, v.group, 'thermal/conductivity', v.n, v.edim, v.nbin, v.keywords)],
  },
];

export const ALL_COMMANDS: CommandDef[] = [
  ...SETUP_COMMANDS,
  ...SYSTEM_COMMANDS,
  ...INTERACTION_COMMANDS,
  ...OUTPUT_COMMANDS,
  ...CONTROL_COMMANDS,
];

export const COMMAND_BY_ID: Record<string, CommandDef> = Object.fromEntries(
  ALL_COMMANDS.map(d => [d.id, d])
);

/** Default param map for a fresh step of the given command. */
export const defaultParams = (def: CommandDef): Record<string, string> =>
  Object.fromEntries(def.params.map(pd => [pd.key, pd.default ?? '']));
