// @ts-check
/**
 * The native comparison suite: case headers, run variants (serial, MPI, OPENMP, OPT, INTEL, GPU, KOKKOS) and the
 * plan of which case runs on which build and variant, with the reason when one is skipped.
 *
 * A case is a LAMMPS input in native-bench/cases/<category>/<name>.in. Its header lines (comments) say what it needs
 * and how it is compared:
 *
 *   # bench: <one-line description>
 *   # bench-packages: MOLECULE KSPACE         packages the build must have ("lmp -h", Installed packages)
 *   # bench-styles: pair:lj/cut kspace:pppm   styles the build must list (kind:name)
 *   # bench-min-version: 2Aug2023             oldest LAMMPS version that runs the case
 *   # bench-variants: serial mpi2             only these variants (default: all that the build supports)
 *   # bench-skip-variants: gpu kokkos-device  never these variants; the reason follows in bench-skip-reason
 *   # bench-skip-reason: <text>
 *   # bench-inputs: a.data b.mol              files next to the case
 *   # bench-potentials: Cu_u3.eam             unmodified LAMMPS potential files (third_party/lammps/potentials)
 *   # bench-files: out.data rdf.txt           files the case writes that are compared (number by number)
 *   # bench-compare: thermo=all atoms=all|state|none rel=1e-8 abs=1e-10 atomrel=1e-6 mode=deterministic|statistical
 *                    keys=temp,pe skip=cpu stat-z=4 stat-blocks=5 stat-from=0.5
 *   # bench-native-args: -var n 50 -echo both extra command-line flags for every native run of the case
 *   # bench-web-preamble: variable n index 50 | ...   lines run before the case on the web engine (what the flags mean)
 *   # bench-stdin                               native reads the input from standard input (no -in flag)
 *   # bench-log: none | <file>                  -log flag (default log.lammps); thermo is then read from the screen
 *   # bench-screen: none | <file>               -screen flag (default: the runner reads standard output)
 *   # bench-partitions: N                       the case runs on N partitions (mpirun -np N lmp -partition Nx1)
 *   # bench-native-after: <flags>               a second native invocation after the case (e.g. -r2data a b)
 *   # bench-web-after: cmd | cmd                what the second invocation means, run on the web engine after the case
 *   # bench-expect: <log|screen|file:NAME> <has|lacks|exists|missing> [text]
 *                                               checks of the native output itself
 *   # bench-bitwise-with: <case id>             the native run must print exactly the same numbers as that case's
 *                                               (same build, same variant): for flags that only move output around
 *
 * Every case appends the final dump FINAL_DUMP (the harness adds it, native and web alike). Files named
 * bench_*.dump that a case writes are compared frame by frame, atom by atom.
 */

/** The per-atom state written at the end of every case, as the repo's oracle harness does (tests/oracleHarness.ts). */
export const FINAL_DUMP_FILE = 'bench_final.dump';
export const FINAL_DUMP = `write_dump all custom ${FINAL_DUMP_FILE} id type xu yu zu vx vy vz fx fy fz modify format float %.17g sort id`;
/** Partitioned cases: one final dump per partition (bench_p is a world-style variable). */
export const partitionFinalDump = (/** @type {number} */ n) =>
  `variable bench_p world ${[...Array(n).keys()].join(' ')}\nwrite_dump all custom bench_final.\${bench_p}.dump id type xu yu zu vx vy vz fx fy fz modify format float %.17g sort id`;

/** Thermo keywords that measure wall-clock time: never compared. */
export const TIMING_KEYWORDS = ['cpu', 'tpcpu', 'spcpu', 'cpuremain', 'elapsed', 'elaplong', 'dt_cpu'];

/**
 * @typedef {{ stream: string; op: 'has' | 'lacks' | 'exists' | 'missing'; text: string }} Expectation
 * @typedef {{
 *   thermo: 'all' | 'first' | 'last' | 'first-last' | 'none';
 *   atoms: 'all' | 'none' | 'state';
 *   rel: number; abs: number; atomrel: number | null; filerel: number; fileabs: number;
 *   mode: 'deterministic' | 'statistical';
 *   keys: string[]; skip: string[];
 *   statZ: number; statBlocks: number; statFrom: number;
 * }} CompareSpec
 * @typedef {{
 *   id: string; category: string; name: string; title: string; text: string;
 *   packages: string[]; styles: { kind: string; name: string }[]; minVersion: string | null;
 *   variants: string[] | null; skipVariants: string[]; skipReason: string | null;
 *   inputs: string[]; potentials: string[]; files: string[];
 *   compare: CompareSpec;
 *   nativeArgs: string[]; webPreamble: string[]; stdin: boolean;
 *   log: string | null; screen: string | null; partitions: number;
 *   nativeAfter: string[] | null; webAfter: string[];
 *   expect: Expectation[];
 *   bitwiseWith: string | null;
 *   thermoKeywords: string[];
 * }} BenchCase
 */

/**
 * Splits a header value into words, keeping quoted strings together ("-var name 'a b'").
 * @param {string} s
 */
export const splitArgs = (s) => {
  /** @type {string[]} */
  const out = [];
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let m;
  while ((m = re.exec(s))) out.push(m[1] ?? m[2] ?? m[3]);
  return out;
};

/**
 * @param {string} text
 * @param {string} key
 * @returns {string[]} every value of the header (one per line that has it)
 */
const headerValues = (text, key) => {
  const out = [];
  const re = new RegExp(`^#\\s*${key.replace(/[\\^$.*+?()[\]{}|/-]/g, '\\$&')}(?::\\s*(.*))?\\s*$`, 'gm');
  let m;
  while ((m = re.exec(text))) out.push((m[1] ?? '').trim());
  return out;
};
const header1 = (/** @type {string} */ text, /** @type {string} */ key) => headerValues(text, key)[0] ?? null;
const words = (/** @type {string} */ text, /** @type {string} */ key) => headerValues(text, key).flatMap((v) => v.split(/\s+/).filter(Boolean));

/**
 * The keywords of the case's thermo_style (the last one in the input), in column order. The repo's oracle runner
 * reads its thermo tables the same way (scripts/oracle/run-oracle.mjs thermoKeywords).
 * @param {string} text
 */
export const thermoKeywords = (text) => {
  let kw = ['step', 'temp', 'epair', 'emol', 'etotal', 'press'];
  for (const line of text.split('\n')) {
    const w = line.replace(/#.*/, '').trim().split(/\s+/);
    if (w[0] !== 'thermo_style') continue;
    if (w[1] === 'custom') kw = w.slice(2);
    else if (w[1] === 'multi' || w[1] === 'yaml' || w[1] === 'one') kw = ['step', 'temp', 'epair', 'emol', 'etotal', 'press'];
  }
  return kw;
};

/**
 * @param {string} spec "thermo=all rel=1e-8 ..."
 * @returns {CompareSpec}
 */
export const parseCompare = (spec) => {
  /** @type {CompareSpec} */
  const c = {
    thermo: 'all', atoms: 'all', rel: 1e-8, abs: 1e-10, atomrel: null, filerel: 1e-6, fileabs: 1e-12,
    mode: 'deterministic', keys: [], skip: [], statZ: 4, statBlocks: 5, statFrom: 0.5,
  };
  for (const w of spec.split(/\s+/).filter(Boolean)) {
    const eq = w.indexOf('=');
    if (eq < 0) throw new Error(`bench-compare: "${w}" is not key=value`);
    const k = w.slice(0, eq), v = w.slice(eq + 1);
    const num = () => {
      const n = Number(v);
      if (!Number.isFinite(n) || n < 0) throw new Error(`bench-compare: ${k} needs a number >= 0, got "${v}"`);
      return n;
    };
    if (k === 'thermo') {
      if (!['all', 'first', 'last', 'first-last', 'none'].includes(v)) throw new Error(`bench-compare: thermo=${v}`);
      c.thermo = /** @type {CompareSpec['thermo']} */ (v);
    } else if (k === 'atoms') {
      if (v !== 'all' && v !== 'none' && v !== 'state') throw new Error(`bench-compare: atoms=${v}`);
      c.atoms = v;
    } else if (k === 'rel') c.rel = num();
    else if (k === 'abs') c.abs = num();
    else if (k === 'atomrel') c.atomrel = num();
    else if (k === 'filerel') c.filerel = num();
    else if (k === 'fileabs') c.fileabs = num();
    else if (k === 'mode') {
      if (v !== 'deterministic' && v !== 'statistical') throw new Error(`bench-compare: mode=${v}`);
      c.mode = v;
    } else if (k === 'keys') c.keys = v.split(',').filter(Boolean);
    else if (k === 'skip') c.skip = v.split(',').filter(Boolean);
    else if (k === 'stat-z') c.statZ = num();
    else if (k === 'stat-blocks') c.statBlocks = Math.max(2, Math.round(num()));
    else if (k === 'stat-from') c.statFrom = Math.min(0.95, num());
    else throw new Error(`bench-compare: unknown key "${k}"`);
  }
  return c;
};

/**
 * Reads one case file.
 * @param {string} id "<category>/<name>"
 * @param {string} text
 * @returns {BenchCase}
 */
export const parseCase = (id, text) => {
  const [category, name] = id.includes('/') ? [id.slice(0, id.lastIndexOf('/')), id.slice(id.lastIndexOf('/') + 1)] : ['misc', id];
  const variants = header1(text, 'bench-variants');
  const partitions = Number(header1(text, 'bench-partitions') ?? 1);
  if (!Number.isInteger(partitions) || partitions < 1) throw new Error(`${id}: bench-partitions must be a positive integer`);
  const expect = headerValues(text, 'bench-expect').map((v) => {
    const m = /^(\S+)\s+(has|lacks|exists|missing)\s*(.*)$/.exec(v);
    if (!m) throw new Error(`${id}: bench-expect "${v}" is not "<stream> <has|lacks|exists|missing> [text]"`);
    return { stream: m[1], op: /** @type {Expectation['op']} */ (m[2]), text: m[3] };
  });
  const after = header1(text, 'bench-native-after');
  const lines = (/** @type {string} */ key) => headerValues(text, key).flatMap((v) => v.split('|').map((s) => s.trim()).filter(Boolean));
  return {
    id, category, name, title: header1(text, 'bench') ?? name, text,
    packages: words(text, 'bench-packages'),
    styles: words(text, 'bench-styles').map((s) => {
      const c = s.indexOf(':');
      if (c < 0) throw new Error(`${id}: bench-styles "${s}" is not kind:name`);
      return { kind: s.slice(0, c), name: s.slice(c + 1) };
    }),
    minVersion: header1(text, 'bench-min-version'),
    variants: variants === null ? null : variants.split(/\s+/).filter(Boolean),
    skipVariants: words(text, 'bench-skip-variants'),
    skipReason: header1(text, 'bench-skip-reason'),
    inputs: words(text, 'bench-inputs'),
    potentials: words(text, 'bench-potentials'),
    files: words(text, 'bench-files'),
    compare: parseCompare(headerValues(text, 'bench-compare').join(' ')),
    nativeArgs: headerValues(text, 'bench-native-args').flatMap(splitArgs),
    webPreamble: lines('bench-web-preamble'),
    stdin: headerValues(text, 'bench-stdin').length > 0,
    log: header1(text, 'bench-log'),
    screen: header1(text, 'bench-screen'),
    partitions,
    nativeAfter: after === null ? null : splitArgs(after),
    webAfter: lines('bench-web-after'),
    expect,
    bitwiseWith: header1(text, 'bench-bitwise-with'),
    thermoKeywords: thermoKeywords(text),
  };
};

/**
 * Tolerance profiles. A variant's profile widens the case's own tolerances to what that kind of run can promise:
 *  - bitwise: the same build and the same arithmetic (a flag that only changes where output goes): every printed
 *    number must be identical.
 *  - reference: the web engine against native serial (fp64 both, different code): the case's own tolerances.
 *  - reordered: MPI ranks, OpenMP/KOKKOS threads, OPT and INTEL double sum forces in another order; round-off of
 *    about 1e-15 per step grows through a short run, so thermo 1e-7 and per-atom 1e-5 relative.
 *  - mixed: GPU or INTEL mixed precision (forces in fp32, sums in fp64): 5e-4 relative on thermo and 5e-3 on forces.
 *  - single: fp32 throughout: 5e-3 thermo, 5e-2 per atom.
 * The bounds are documented in native-bench/README.md; a statistical case uses its own (block averages).
 */
export const PROFILES = /** @type {const} */ ({
  bitwise: { label: 'bitwise', rel: 0, abs: 0, atomrel: 0 },
  reference: { label: 'fp64, independent code', rel: 0, abs: 0, atomrel: 0 },
  reordered: { label: 'fp64, reordered sums', rel: 1e-7, abs: 1e-9, atomrel: 1e-5 },
  mixed: { label: 'mixed precision', rel: 5e-4, abs: 1e-5, atomrel: 5e-3 },
  single: { label: 'single precision', rel: 5e-3, abs: 1e-4, atomrel: 5e-2 },
});

/**
 * @typedef {keyof typeof PROFILES} ProfileName
 * @typedef {{
 *   id: string; label: string; description: string;
 *   np: number; args: string[]; env: Record<string, string>;
 *   needsMpi: boolean; needsPackages: string[]; needsApi?: { pkg: string; any: string[] };
 *   profile: ProfileName;
 * }} Variant
 */

/**
 * The run variants. Each is a way to run the same input on a native build; the command-line flags are the ones
 * docs.lammps.org/Run_options.html documents: "-suffix style args" ("Use variants of various styles if they
 * exist."), "-package style args" ("Invoke the package command with style and args."), and "-kokkos on/off
 * keyword/value ..." ("Explicitly enable or disable KOKKOS support"). The accelerator variants follow
 * docs.lammps.org/Speed_packages.html.
 * @type {Variant[]}
 */
export const VARIANTS = [
  { id: 'serial', label: 'Serial', description: 'one process, no accelerator flags (the reference run)', np: 1, args: [], env: { OMP_NUM_THREADS: '1' }, needsMpi: false, needsPackages: [], profile: 'reference' },
  { id: 'mpi2', label: 'MPI ×2', description: '2 MPI ranks', np: 2, args: [], env: { OMP_NUM_THREADS: '1' }, needsMpi: true, needsPackages: [], profile: 'reordered' },
  { id: 'mpi4', label: 'MPI ×4', description: '4 MPI ranks', np: 4, args: [], env: { OMP_NUM_THREADS: '1' }, needsMpi: true, needsPackages: [], profile: 'reordered' },
  { id: 'omp2', label: 'OPENMP ×2', description: '-sf omp -pk omp 2 (2 OpenMP threads)', np: 1, args: ['-sf', 'omp', '-pk', 'omp', '2'], env: { OMP_NUM_THREADS: '2' }, needsMpi: false, needsPackages: ['OPENMP'], profile: 'reordered' },
  { id: 'mpi2-omp2', label: 'MPI ×2 + OMP ×2', description: '2 MPI ranks with -sf omp -pk omp 2', np: 2, args: ['-sf', 'omp', '-pk', 'omp', '2'], env: { OMP_NUM_THREADS: '2' }, needsMpi: true, needsPackages: ['OPENMP'], profile: 'reordered' },
  { id: 'opt', label: 'OPT', description: '-sf opt', np: 1, args: ['-sf', 'opt'], env: { OMP_NUM_THREADS: '1' }, needsMpi: false, needsPackages: ['OPT'], profile: 'reordered' },
  { id: 'intel-double', label: 'INTEL double', description: '-sf intel -pk intel 0 mode double', np: 1, args: ['-sf', 'intel', '-pk', 'intel', '0', 'mode', 'double'], env: { OMP_NUM_THREADS: '1' }, needsMpi: false, needsPackages: ['INTEL'], profile: 'reordered' },
  { id: 'intel-mixed', label: 'INTEL mixed', description: '-sf intel -pk intel 0 mode mixed', np: 1, args: ['-sf', 'intel', '-pk', 'intel', '0', 'mode', 'mixed'], env: { OMP_NUM_THREADS: '1' }, needsMpi: false, needsPackages: ['INTEL'], profile: 'mixed' },
  { id: 'gpu', label: 'GPU', description: '-sf gpu -pk gpu 1 (precision as the build was compiled)', np: 1, args: ['-sf', 'gpu', '-pk', 'gpu', '1'], env: { OMP_NUM_THREADS: '1' }, needsMpi: false, needsPackages: ['GPU'], profile: 'mixed' },
  { id: 'gpu-mpi2', label: 'GPU + MPI ×2', description: '2 MPI ranks sharing one GPU', np: 2, args: ['-sf', 'gpu', '-pk', 'gpu', '1'], env: { OMP_NUM_THREADS: '1' }, needsMpi: true, needsPackages: ['GPU'], profile: 'mixed' },
  { id: 'kokkos-host', label: 'KOKKOS host', description: '-k on t 2 -sf kk (KOKKOS on CPU threads)', np: 1, args: ['-k', 'on', 't', '2', '-sf', 'kk'], env: { OMP_NUM_THREADS: '2' }, needsMpi: false, needsPackages: ['KOKKOS'], needsApi: { pkg: 'KOKKOS', any: ['OpenMP', 'Threads', 'pthreads', 'Serial'] }, profile: 'reordered' },
  { id: 'kokkos-device', label: 'KOKKOS GPU', description: '-k on g 1 -sf kk -pk kokkos newton on neigh half', np: 1, args: ['-k', 'on', 'g', '1', '-sf', 'kk', '-pk', 'kokkos', 'newton', 'on', 'neigh', 'half'], env: { OMP_NUM_THREADS: '1' }, needsMpi: false, needsPackages: ['KOKKOS'], needsApi: { pkg: 'KOKKOS', any: ['CUDA', 'HIP', 'SYCL', 'OpenMPTarget'] }, profile: 'reordered' },
];

export const variantById = (/** @type {string} */ id) => VARIANTS.find((v) => v.id === id) ?? null;

/**
 * The tolerance profile of a variant on a build: GPU and KOKKOS follow the precision the build reports.
 * @param {Variant} v
 * @param {import('./help.mjs').BuildCapabilities} caps
 * @returns {ProfileName}
 */
export const profileFor = (v, caps) => {
  const prec = (/** @type {string} */ pkg) => (caps.accelerators[pkg]?.precision ?? '').toLowerCase();
  if (v.id.startsWith('gpu')) {
    const p = prec('GPU');
    if (p.includes('double')) return 'reordered';
    if (p.includes('single')) return 'single';
    return 'mixed';
  }
  if (v.id.startsWith('kokkos')) {
    const p = prec('KOKKOS');
    if (p.includes('single')) return 'single';
    if (p.includes('mixed')) return 'mixed';
    return 'reordered';
  }
  // the threaded host variant on a KOKKOS build with only the Serial back end runs one thread
  return v.profile;
};

/**
 * The KOKKOS host thread count: 2 with a threaded back end, else 1 (a Serial-only KOKKOS build rejects t > 1).
 * @param {import('./help.mjs').BuildCapabilities} caps
 */
const kokkosHostThreads = (caps) => {
  const api = caps.accelerators.KOKKOS?.api ?? [];
  return api.some((a) => ['OpenMP', 'Threads', 'pthreads'].includes(a)) ? 2 : 1;
};

/**
 * @typedef {{ id: string; label?: string; path: string; launcher?: string | null; env?: Record<string, string> }} BuildSpec
 *   launcher: an MPI launcher template with {np} (e.g. "mpirun -np {np}"); without one the build runs no MPI variant
 * @typedef {{ run: true; profile: ProfileName } | { run: false; reason: string }} PlanCell
 */

/**
 * Whether a case runs on a build in a variant, and with which tolerance profile; else why not.
 * @param {BenchCase} c
 * @param {Variant} v
 * @param {BuildSpec} build
 * @param {import('./help.mjs').BuildCapabilities} caps
 * @returns {PlanCell}
 */
export const planCell = (c, v, build, caps) => {
  if (!caps.ok) return { run: false, reason: 'the build did not answer "lmp -h"' };
  if (c.variants && !c.variants.includes(v.id)) return { run: false, reason: `the case runs only as ${c.variants.join(', ')}` };
  if (c.skipVariants.includes(v.id)) return { run: false, reason: c.skipReason ?? `the case skips ${v.id}` };
  const np = c.partitions > 1 ? c.partitions * v.np : v.np;
  if (np > 1) {
    if (caps.mpi.stub) return { run: false, reason: 'the build has no MPI library (MPI STUBS)' };
    if (!build.launcher) return { run: false, reason: 'no MPI launcher set for this build (e.g. "mpirun -np {np}")' };
  }
  for (const p of v.needsPackages) if (!caps.packages.includes(p)) return { run: false, reason: `the build lacks the ${p} package` };
  if (v.needsApi) {
    const api = caps.accelerators[v.needsApi.pkg]?.api ?? [];
    if (!api.some((a) => v.needsApi?.any.includes(a))) return { run: false, reason: `${v.needsApi.pkg} was built without a ${v.needsApi.any.join('/')} back end` };
  }
  for (const p of c.packages) if (!caps.packages.includes(p)) return { run: false, reason: `the build lacks the ${p} package` };
  for (const s of c.styles) if (!hasStyleLocal(caps, s.kind, s.name)) return { run: false, reason: `the build has no ${s.kind} style ${s.name}` };
  if (c.minVersion) {
    const want = versionNum(c.minVersion), have = caps.versionNumber;
    if (want !== null && have !== null && have < want) return { run: false, reason: `needs LAMMPS ${c.minVersion} or newer (build is ${caps.version})` };
  }
  return { run: true, profile: profileFor(v, caps) };
};

// local copies (this module is imported without help.mjs in some tools)
const hasStyleLocal = (/** @type {import('./help.mjs').BuildCapabilities} */ caps, /** @type {string} */ kind, /** @type {string} */ name) => {
  const list = caps.styles[kind];
  return !list || list.length === 0 || list.includes(name);
};
const versionNum = (/** @type {string} */ s) => {
  const m = /(\d{1,2})\s*([A-Za-z]{3})[A-Za-z]*\s*(\d{4})/.exec(s);
  if (!m) return null;
  const mon = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'].indexOf(m[2].toLowerCase());
  return mon < 0 ? null : Number(m[3]) * 10000 + (mon + 1) * 100 + Number(m[1]);
};

export const INPUT_FILE = 'in.bench';
export const DEFAULT_LOG = 'log.lammps';

/**
 * The input text a native run reads: the case, then the final dump (or one per partition).
 * @param {BenchCase} c
 */
export const nativeInput = (c) => `${c.text.replace(/\s*$/, '')}\n${c.partitions > 1 ? partitionFinalDump(c.partitions) : FINAL_DUMP}\n`;

/**
 * The input text the web engine runs: the preamble (what the case's command-line flags mean), the case, the final
 * dump(s) and the web side of a second native invocation.
 * @param {BenchCase} c
 */
export const webInput = (c) => {
  const pre = c.webPreamble.length ? `${c.webPreamble.join('\n')}\n` : '';
  const after = c.webAfter.length ? `${c.webAfter.join('\n')}\n` : '';
  return `${pre}${nativeInput(c)}${after}`;
};

/**
 * The native command line: the launcher (MPI), the binary and its flags. Nothing here comes from the browser: the
 * runner builds it from the case file on disk, the variant table above and the build the user registered.
 * @param {BenchCase} c
 * @param {Variant} v
 * @param {BuildSpec} build
 * @param {import('./help.mjs').BuildCapabilities} caps
 * @returns {{ argv: string[]; env: Record<string, string>; stdin: boolean; np: number; logFiles: string[]; screenFile: string | null }}
 */
export const nativeCommand = (c, v, build, caps) => {
  const np = c.partitions > 1 ? c.partitions * v.np : v.np;
  let args = [...v.args];
  const env = { ...v.env };
  if (v.id === 'kokkos-host') {
    const t = kokkosHostThreads(caps);
    args = ['-k', 'on', 't', String(t), '-sf', 'kk'];
    env.OMP_NUM_THREADS = String(t);
  }
  /** @type {string[]} */
  const flags = [];
  if (!c.stdin) flags.push('-in', INPUT_FILE);
  const log = c.log ?? DEFAULT_LOG;
  flags.push('-log', log);
  if (c.screen) flags.push('-screen', c.screen);
  if (c.partitions > 1) flags.push('-partition', `${c.partitions}x${v.np}`);
  flags.push(...c.nativeArgs, ...args);
  /** @type {string[]} */
  let launcher = [];
  if (np > 1) {
    if (!build.launcher) throw new Error('no MPI launcher');
    launcher = splitArgs(build.launcher.replace(/\{np\}/g, String(np)));
    if (!build.launcher.includes('{np}')) launcher.push('-np', String(np));
  }
  const logFiles = log === 'none' ? [] : c.partitions > 1 ? [log, ...[...Array(c.partitions).keys()].map((k) => `${log}.${k}`)] : [log];
  return { argv: [...launcher, build.path, ...flags], env: { ...env, ...(build.env ?? {}) }, stdin: c.stdin, np, logFiles, screenFile: c.screen && c.screen !== 'none' ? c.screen : null };
};

/**
 * Commands that let an input run programs or load code: refused in custom inputs (runner --allow-custom-input).
 * docs.lammps.org/shell.html: "Execute a shell command."; python.html, plugin.html.
 */
export const UNSAFE_COMMANDS = /^\s*(shell|python|plugin|fix\s+\S+\s+\S+\s+python\S*|pair_style\s+python|variable\s+\S+\s+python|mdi|kim)\b/m;
