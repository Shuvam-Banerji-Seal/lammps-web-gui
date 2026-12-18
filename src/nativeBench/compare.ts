/**
 * Native Test comparison: one run of a suite case on the web engine or a native build, normalised to the same shape,
 * and the comparison of two such runs within a tolerance profile (native-bench/lib/suite.mjs PROFILES).
 *
 * What is compared, in order:
 *  - errors: both runs must finish (a run that fails is an error cell, with the first ERROR line);
 *  - thermo rows (every row of every run, or the rows the case's bench-compare thermo= picks), timing keywords skipped;
 *  - the final per-atom state (bench_final.dump: unwrapped positions, velocities, forces, sorted by id);
 *  - every bench_*.dump trajectory the case writes, frame by frame (same steps, same atoms, every column);
 *  - files the case lists in bench-files, token by token (numbers within the file tolerance, words exactly);
 *  - statistical cases: block averages of the chosen thermo keywords over the second part of the run, within
 *    stat-z combined standard errors (for stochastic runs whose trajectories legitimately differ).
 */
import { PROFILES, TIMING_KEYWORDS, FINAL_DUMP_FILE, DEFAULT_LOG, type BenchCase, type ProfileName } from '../../native-bench/lib/suite.mjs';
import { parseDump, parseThermo, firstError, type DumpFrame } from '../../native-bench/lib/parse.mjs';

export type ThermoRow = Record<string, number>;

/** A finished run, from either side, as the comparison reads it. */
export interface RunOutput {
  /** the first ERROR line (or why the run did not happen), null when it finished */
  error: string | null;
  /** thermo rows per partition (index 0 for an ordinary run) */
  thermo: ThermoRow[][];
  /** files the case wrote that are compared: bench_*.dump and the case's bench-files */
  files: Record<string, string>;
}

/** The runner's answer for one native run (native-bench/runner/lammps-bench.mjs RunResult). */
export interface NativeRunResult {
  caseId: string; buildId: string; variantId: string;
  argv: string[]; exitCode: number | null; signal: string | null; timedOut: boolean; seconds: number;
  error: string | null; logs: Record<string, string>; screen: string; stderr: string;
  files: Record<string, string>; present: string[];
  expectations: { expectation: string; ok: boolean; detail: string }[];
  after?: { argv: string[]; exitCode: number | null; screen: string; stderr: string } | null;
}

/** Thermo rows of a native run: the partition logs, else the log, else the screen (-log none). */
export const nativeOutput = (c: BenchCase, r: NativeRunResult): RunOutput => {
  const log = c.log ?? DEFAULT_LOG;
  const thermo: ThermoRow[][] = [];
  if (c.partitions > 1) {
    for (let k = 0; k < c.partitions; k++) thermo.push(parseThermo(r.logs[`${log}.${k}`] ?? '', c.thermoKeywords));
  } else {
    const text = log !== 'none' && r.logs[log] !== undefined ? r.logs[log] : r.screen;
    thermo.push(parseThermo(text, c.thermoKeywords));
  }
  let error = r.error;
  if (!error && r.after && r.after.exitCode !== 0) error = `second run (${r.after.argv.join(' ')}): ${firstError(r.after.screen) ?? `exit code ${r.after.exitCode}`}`;
  return { error, thermo, files: r.files };
};

export interface Tolerance {
  bitwise: boolean;
  rel: number; abs: number; atomrel: number; filerel: number; fileabs: number;
}

/** The case's tolerances widened by a profile (bitwise asks for identical numbers). */
export const toleranceFor = (c: BenchCase, profile: ProfileName): Tolerance => {
  const p = PROFILES[profile];
  const cc = c.compare;
  const atomrel = cc.atomrel ?? Math.max(cc.rel, 1e-9) * 100;
  if (profile === 'bitwise') return { bitwise: true, rel: 0, abs: 0, atomrel: 0, filerel: 0, fileabs: 0 };
  return {
    bitwise: false,
    rel: Math.max(cc.rel, p.rel), abs: Math.max(cc.abs, p.abs), atomrel: Math.max(atomrel, p.atomrel),
    filerel: Math.max(cc.filerel, p.rel * 10), fileabs: Math.max(cc.fileabs, p.abs),
  };
};

/** Whether two numbers agree: identical (NaN with NaN, equal infinities) or within abs + rel * larger magnitude. */
export const close = (a: number, b: number, rel: number, abs: number): boolean => {
  if (Object.is(a, b) || a === b) return true;
  if (Number.isNaN(a) || Number.isNaN(b)) return false;
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  return Math.abs(a - b) <= abs + rel * Math.max(Math.abs(a), Math.abs(b));
};

/** Relative difference used for reporting the worst mismatch (absolute below `floor`). */
export const relDiff = (a: number, b: number, floor = 1e-300): number => {
  if (Object.is(a, b) || a === b) return 0;
  if (!Number.isFinite(a) || !Number.isFinite(b)) return Infinity;
  return Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b), floor);
};

export interface DiffRow { where: string; reference: number | string; other: number | string; rel: number }

export interface Check {
  name: string;
  ok: boolean;
  detail: string;
  /** largest relative difference seen, and the tolerance it was held to */
  worst?: number;
  tol?: number;
  /** the first mismatches (or, for a passing check, the worst values) */
  diffs?: DiffRow[];
}

const MAX_DIFFS = 12;

const pickRows = (rows: ThermoRow[], mode: BenchCase['compare']['thermo']): ThermoRow[] => {
  if (mode === 'first') return rows.slice(0, 1);
  if (mode === 'last') return rows.slice(-1);
  if (mode === 'first-last') return rows.length > 1 ? [rows[0], rows[rows.length - 1]] : rows.slice();
  if (mode === 'none') return [];
  return rows;
};

/** Thermo rows, key by key. */
export const compareThermo = (c: BenchCase, ref: ThermoRow[], other: ThermoRow[], tol: Tolerance, label = 'thermo'): Check => {
  const want = pickRows(ref, c.compare.thermo), got = pickRows(other, c.compare.thermo);
  if (c.compare.thermo === 'none') return { name: label, ok: true, detail: 'not compared (thermo=none)' };
  if (want.length !== got.length) {
    return { name: label, ok: false, detail: `${got.length} thermo rows vs ${want.length} in the reference` };
  }
  if (!want.length) return { name: label, ok: false, detail: 'no thermo rows found in either run' };
  const skip = new Set([...TIMING_KEYWORDS, ...c.compare.skip]);
  const only = c.compare.keys.length ? new Set(['step', ...c.compare.keys]) : null;
  const diffs: DiffRow[] = [];
  let worst = 0;
  let worstRow: DiffRow | null = null;
  let bad = 0;
  for (let r = 0; r < want.length; r++) {
    for (const [k, v] of Object.entries(want[r])) {
      if (skip.has(k) || (only && !only.has(k))) continue;
      const g = got[r][k];
      const where = `row ${r} (step ${want[r].step ?? r}) ${k}`;
      if (g === undefined) { bad++; if (diffs.length < MAX_DIFFS) diffs.push({ where, reference: v, other: 'missing', rel: Infinity }); continue; }
      const d = Math.abs(v) > tol.abs || Math.abs(g) > tol.abs ? relDiff(g, v) : 0;
      if (d > worst) { worst = d; worstRow = { where, reference: v, other: g, rel: d }; }
      const ok = tol.bitwise ? Object.is(g, v) || g === v : close(g, v, tol.rel, tol.abs);
      if (!ok) { bad++; if (diffs.length < MAX_DIFFS) diffs.push({ where, reference: v, other: g, rel: relDiff(g, v) }); }
    }
  }
  const tolTxt = tol.bitwise ? 'bitwise' : `rel ${tol.rel.toExponential(0)}, abs ${tol.abs.toExponential(0)}`;
  return {
    name: label, ok: bad === 0, worst, tol: tol.bitwise ? 0 : tol.rel,
    detail: bad === 0 ? `${want.length} rows agree (${tolTxt}; worst ${worst.toExponential(1)})` : `${bad} values differ beyond ${tolTxt}`,
    diffs: bad ? diffs : worstRow ? [worstRow] : [],
  };
};

const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / Math.max(1, a.length);

/** Mean and standard error from block averages (blocks absorb the time correlation of MD samples). */
export const blockStats = (xs: number[], blocks: number): { mean: number; se: number; n: number } => {
  const n = xs.length;
  if (n === 0) return { mean: NaN, se: NaN, n };
  const b = Math.max(1, Math.min(blocks, n));
  const size = Math.floor(n / b);
  const means: number[] = [];
  for (let i = 0; i < b; i++) means.push(mean(xs.slice(i * size, i === b - 1 ? n : (i + 1) * size)));
  const m = mean(means);
  if (b < 2) return { mean: m, se: 0, n };
  let v = 0;
  for (const x of means) v += (x - m) ** 2;
  return { mean: m, se: Math.sqrt(v / (b - 1) / b), n };
};

/** Statistical comparison: block averages over the second part of each run, key by key. */
export const compareStatistical = (c: BenchCase, ref: ThermoRow[], other: ThermoRow[], tol: Tolerance, label = 'thermo (statistical)'): Check => {
  const keys = c.compare.keys.length ? c.compare.keys : Object.keys(ref[0] ?? {}).filter((k) => k !== 'step' && !TIMING_KEYWORDS.includes(k));
  if (!ref.length || !other.length) return { name: label, ok: false, detail: 'no thermo rows found' };
  const tail = (rows: ThermoRow[]) => rows.slice(Math.floor(rows.length * c.compare.statFrom));
  const a = tail(ref), b = tail(other);
  const diffs: DiffRow[] = [];
  let bad = 0;
  let worstZ = 0;
  for (const k of keys) {
    if (!(k in (a[0] ?? {})) || !(k in (b[0] ?? {}))) { bad++; diffs.push({ where: k, reference: 'missing', other: 'missing', rel: Infinity }); continue; }
    const sa = blockStats(a.map((r) => r[k]), c.compare.statBlocks), sb = blockStats(b.map((r) => r[k]), c.compare.statBlocks);
    const se = Math.hypot(sa.se, sb.se);
    const diff = Math.abs(sa.mean - sb.mean);
    // a series with no spread (a constant) falls back to the deterministic tolerance
    const allowed = se > 0 ? c.compare.statZ * se : tol.abs + Math.max(tol.rel, 1e-6) * Math.max(Math.abs(sa.mean), Math.abs(sb.mean));
    const z = se > 0 ? diff / se : diff <= allowed ? 0 : Infinity;
    worstZ = Math.max(worstZ, z);
    const ok = diff <= allowed;
    if (!ok) bad++;
    diffs.push({ where: `${k}: mean ± se (z = ${Number.isFinite(z) ? z.toFixed(2) : '∞'})`, reference: `${sa.mean.toPrecision(8)} ± ${sa.se.toPrecision(2)}`, other: `${sb.mean.toPrecision(8)} ± ${sb.se.toPrecision(2)}`, rel: relDiff(sa.mean, sb.mean) });
  }
  return {
    name: label, ok: bad === 0, worst: worstZ, tol: c.compare.statZ,
    detail: bad === 0 ? `means of ${keys.join(', ')} agree within ${c.compare.statZ} standard errors (worst z ${worstZ.toFixed(2)})` : `${bad} of ${keys.length} means differ by more than ${c.compare.statZ} standard errors`,
    diffs,
  };
};

const POSITION_COLS = new Set(['x', 'y', 'z', 'xu', 'yu', 'zu', 'xs', 'ys', 'zs']);

/** Two dumps, frame by frame and atom by atom (atoms matched by id). */
export const compareDump = (name: string, refText: string | undefined, otherText: string | undefined, tol: Tolerance, skipForces = false): Check => {
  if (refText === undefined || otherText === undefined) {
    return { name, ok: false, detail: refText === undefined ? 'the reference run did not write it' : 'this run did not write it' };
  }
  const ref = parseDump(refText), other = parseDump(otherText);
  if (ref.length !== other.length) return { name, ok: false, detail: `${other.length} frames vs ${ref.length} in the reference` };
  if (!ref.length) return { name, ok: false, detail: 'no frames' };
  const diffs: DiffRow[] = [];
  let worst = 0;
  let worstRow: DiffRow | null = null;
  let bad = 0;
  for (let f = 0; f < ref.length; f++) {
    const a = ref[f], b = other[f];
    if (a.step !== b.step) { bad++; diffs.push({ where: `frame ${f} step`, reference: a.step, other: b.step, rel: Infinity }); continue; }
    const byId = (fr: DumpFrame) => new Map(fr.atoms.map((x) => [x.id, x]));
    const ma = byId(a), mb = byId(b);
    if (ma.size !== mb.size) { bad++; diffs.push({ where: `step ${a.step} atom count`, reference: ma.size, other: mb.size, rel: Infinity }); continue; }
    // atoms=state leaves forces out: a run that never set up its forces (-skiprun) writes zeros there
    const cols = a.columns.filter((col) => col !== 'id' && b.columns.includes(col) && !(skipForces && /^f[xyz]$/.test(col)));
    for (const [id, x] of ma) {
      const y = mb.get(id);
      if (!y) { bad++; if (diffs.length < MAX_DIFFS) diffs.push({ where: `step ${a.step} atom ${id}`, reference: 'present', other: 'missing', rel: Infinity }); continue; }
      // a component is judged against its vector's size: a force component that cancels to ~0 in a large force
      // carries the round-off of the large ones (the repo's oracle harness scales forces the same way)
      const fscale = Math.max(1, Math.abs(x.fx ?? 0), Math.abs(x.fy ?? 0), Math.abs(x.fz ?? 0));
      const vscale = Math.max(1, Math.abs(x.vx ?? 0), Math.abs(x.vy ?? 0), Math.abs(x.vz ?? 0));
      for (const col of cols) {
        const va = x[col], vb = y[col];
        if (col === 'type' || col === 'mol' || col === 'proc') {
          if (va !== vb && col !== 'proc') { bad++; if (diffs.length < MAX_DIFFS) diffs.push({ where: `step ${a.step} atom ${id} ${col}`, reference: va, other: vb, rel: Infinity }); }
          continue;
        }
        const scale = col[0] === 'f' && col.length === 2 ? fscale : col[0] === 'v' && col.length === 2 ? vscale : POSITION_COLS.has(col) ? Math.max(1, Math.abs(va)) : Math.max(1, Math.abs(va));
        const d = Math.abs(va - vb) / scale;
        const where = `step ${a.step} atom ${id} ${col}`;
        if (d > worst || Number.isNaN(d)) { worst = Number.isNaN(d) ? Infinity : d; worstRow = { where, reference: va, other: vb, rel: worst }; }
        const ok = tol.bitwise ? Object.is(va, vb) : d <= tol.atomrel;
        if (!ok) { bad++; if (diffs.length < MAX_DIFFS) diffs.push({ where, reference: va, other: vb, rel: d }); }
      }
    }
  }
  const tolTxt = tol.bitwise ? 'bitwise' : `rel ${tol.atomrel.toExponential(0)}`;
  const atoms = ref[0].atoms.length;
  return {
    name, ok: bad === 0, worst, tol: tol.bitwise ? 0 : tol.atomrel,
    detail: bad === 0 ? `${ref.length} frame${ref.length > 1 ? 's' : ''} × ${atoms} atoms agree (${tolTxt}; worst ${worst.toExponential(1)})` : `${bad} values differ beyond ${tolTxt}`,
    diffs: bad ? diffs : worstRow ? [worstRow] : [],
  };
};

const NUMBER = /^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/;
/** A number inside a longer token. */
const NUMBER_IN = /[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g;

/**
 * A token with numbers inside it, split into its words and numbers: dump yaml writes "-2.77049974358," and dump extxyz
 * "Potential_energy=-631.1745506517108" and "Stress="-4.53 ...", whose numbers are compared within the tolerance like
 * any other (measured with native LAMMPS b332f28: two runs that differ in the last digits of a sum differ there).
 */
const splitNumbers = (t: string): string[] => {
  if (NUMBER.test(t)) return [t];
  const out: string[] = [];
  let last = 0;
  for (const m of t.matchAll(NUMBER_IN)) {
    if (m.index > last) out.push(t.slice(last, m.index));
    out.push(m[0]);
    last = m.index + m[0].length;
  }
  if (last < t.length) out.push(t.slice(last));
  return out;
};

/**
 * A text file written by a case, token by token: numbers within the file tolerance, words exactly. The title line of
 * a data file names the program that wrote it and is not compared; a "DATE: YYYY-MM-DD" field is the day of the run.
 */
/**
 * write_data lists atoms, velocities and bonds in the order the MPI ranks own them: sort the lines of every section by
 * their first number (the atom or bond ID) so a data file compares the same from any number of ranks.
 */
export const sortDataSections = (text: string): string => {
  const lines = text.split('\n');
  const out: string[] = [];
  let i = 0;
  while (i < lines.length) {
    out.push(lines[i]);
    const header = /^[A-Z][A-Za-z ]*(#.*)?$/.test(lines[i].trim());
    i++;
    if (!header) continue;
    while (i < lines.length && !lines[i].trim()) out.push(lines[i++]);
    const body: string[] = [];
    while (i < lines.length && /^\s*-?\d/.test(lines[i])) body.push(lines[i++]);
    const key = (l: string) => Number(l.trim().split(/\s+/)[0]);
    out.push(...body.sort((a, b) => key(a) - key(b)));
  }
  return out.join('\n');
};

export const compareTextFile = (name: string, refText: string | undefined, otherText: string | undefined, tol: Tolerance): Check => {
  if (refText === undefined || otherText === undefined) {
    return { name, ok: false, detail: refText === undefined ? 'the reference run did not write it' : 'this run did not write it' };
  }
  const prep = (t: string) => {
    let s = t.replace(/\r\n?/g, '\n').replace(/\bDATE: \d{4}-\d{2}-\d{2}\b/g, 'DATE: <date>');
    if (/\.data$/.test(name)) s = sortDataSections(s.split('\n').slice(1).join('\n'));
    // write_data names the style in a comment ("Pair Coeffs # lj/cut/omp"): an accelerator suffix is how the run
    // was made, not what it computed
    s = s.replace(/(#\s*[\w/.-]+?)\/(?:omp|opt|gpu|intel|kk(?:\/host|\/device)?)\b/g, '$1');
    // comment lines of fix ave/* output name the fix and its keywords; "# Time-averaged data for fix ..." stays
    return s.split(/\s+/).filter(Boolean).flatMap(splitNumbers);
  };
  const a = prep(refText), b = prep(otherText);
  if (a.length !== b.length) return { name, ok: false, detail: `${b.length} tokens vs ${a.length} in the reference` };
  const diffs: DiffRow[] = [];
  let worst = 0;
  let bad = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    if (NUMBER.test(x) && NUMBER.test(y)) {
      const va = Number(x), vb = Number(y);
      const d = relDiff(va, vb, 1);
      worst = Math.max(worst, d);
      const ok = tol.bitwise ? x === y || va === vb : close(va, vb, tol.filerel, tol.fileabs);
      if (!ok) { bad++; if (diffs.length < MAX_DIFFS) diffs.push({ where: `token ${i}`, reference: x, other: y, rel: d }); }
    } else if (x !== y) {
      bad++;
      if (diffs.length < MAX_DIFFS) diffs.push({ where: `token ${i}`, reference: x, other: y, rel: Infinity });
    }
  }
  return {
    name, ok: bad === 0, worst, tol: tol.bitwise ? 0 : tol.filerel,
    detail: bad === 0 ? `${a.length} tokens agree` : `${bad} tokens differ`, diffs,
  };
};

export type CellStatus = 'pass' | 'fail' | 'error' | 'skip';

export interface Comparison {
  status: CellStatus;
  profile: ProfileName;
  /** one line for the matrix cell's tooltip */
  summary: string;
  checks: Check[];
}

/**
 * Compares a run with a reference run of the same case.
 * The reference is usually the native run and `other` the web engine (or another variant of the same build).
 */
export const compareRuns = (c: BenchCase, ref: RunOutput, other: RunOutput, profile: ProfileName, labels = { ref: 'reference', other: 'this run' }): Comparison => {
  if (ref.error || other.error) {
    const parts = [ref.error ? `${labels.ref}: ${ref.error}` : '', other.error ? `${labels.other}: ${other.error}` : ''].filter(Boolean);
    return { status: 'error', profile, summary: parts.join('; '), checks: [{ name: 'run', ok: false, detail: parts.join('; ') }] };
  }
  const tol = toleranceFor(c, profile);
  const checks: Check[] = [];
  const parts = Math.max(ref.thermo.length, other.thermo.length);
  for (let k = 0; k < parts; k++) {
    const label = parts > 1 ? `thermo (partition ${k})` : 'thermo';
    const a = ref.thermo[k] ?? [], b = other.thermo[k] ?? [];
    checks.push(c.compare.mode === 'statistical' ? compareStatistical(c, a, b, tol, label) : compareThermo(c, a, b, tol, label));
  }
  if (c.compare.atoms !== 'none' && c.compare.mode === 'deterministic') {
    const finals = parts > 1 ? [...Array(parts).keys()].map((k) => `bench_final.${k}.dump`) : [FINAL_DUMP_FILE];
    for (const f of finals) checks.push(compareDump(f, ref.files[f], other.files[f], tol, c.compare.atoms === 'state'));
  }
  if (c.compare.mode === 'deterministic') {
    const dumps = [...new Set([...Object.keys(ref.files), ...Object.keys(other.files)])]
      .filter((f) => /^bench_.*\.dump$/.test(f) && !/^bench_final(\.\d+)?\.dump$/.test(f)).sort();
    for (const f of dumps) checks.push(compareDump(f, ref.files[f], other.files[f], tol));
  }
  for (const f of c.files) {
    if (/\.dump$/.test(f) && /^bench_/.test(f)) continue;
    if (c.compare.mode === 'statistical') continue;
    checks.push(compareTextFile(f, ref.files[f], other.files[f], tol));
  }
  const failed = checks.filter((x) => !x.ok);
  return {
    status: failed.length ? 'fail' : 'pass', profile, checks,
    summary: failed.length ? failed.map((x) => `${x.name}: ${x.detail}`).join('; ') : `${checks.length} checks pass (${PROFILES[profile].label})`,
  };
};

/** Native-only checks the case states about its output (bench-expect), as one comparison-like result. */
export const expectationCheck = (r: NativeRunResult): Check | null => {
  if (!r.expectations.length) return null;
  const bad = r.expectations.filter((e) => !e.ok);
  return {
    name: 'native output', ok: bad.length === 0,
    detail: bad.length ? bad.map((e) => `${e.expectation}: ${e.detail}`).join('; ') : `${r.expectations.length} expectations hold`,
  };
};
