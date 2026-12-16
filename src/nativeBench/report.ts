/**
 * Native Test results: the matrix of cases × (build, variant) cells, each compared with the web engine, with the same
 * build's serial run, and (for flag cases) bitwise with its twin case; plus Markdown, CSV and JSON exports.
 */
import { parseHelp, type BuildCapabilities } from '../../native-bench/lib/help.mjs';
import { VARIANTS, planCell, variantById, type BenchCase, type ProfileName } from '../../native-bench/lib/suite.mjs';
import { compareRuns, expectationCheck, nativeOutput, type Check, type CellStatus, type Comparison, type NativeRunResult, type RunOutput } from './compare';

export interface ResultsBuild { id: string; label?: string; path: string; launcher: string | null; help: string; helpError: string | null }

/** The runner's results file (offline mode), and the shape the live mode fills in as it goes. */
export interface ResultsFile {
  format: 'lammps-bench-results';
  protocol: number;
  runner: string;
  created: string;
  suiteHash: string;
  builds: ResultsBuild[];
  runs: NativeRunResult[];
  skipped: { caseId: string; buildId: string; variantId: string; reason: string }[];
}

export interface Cell {
  caseId: string; buildId: string; variantId: string;
  status: CellStatus | 'pending';
  /** why a cell was skipped */
  reason?: string;
  profile?: ProfileName;
  vsWeb: Comparison | null;
  vsSerial: Comparison | null;
  vsTwin: Comparison | null;
  expectations: Check | null;
  seconds?: number;
  argv?: string[];
}

export interface Column { buildId: string; variantId: string; label: string }

export interface Matrix {
  columns: Column[];
  caseIds: string[];
  cells: Cell[];
  builds: { id: string; label: string; caps: BuildCapabilities }[];
  counts: Record<CellStatus | 'pending', number>;
}

const worse = (a: CellStatus, b: CellStatus): CellStatus => {
  const rank: Record<CellStatus, number> = { skip: 0, pass: 1, fail: 2, error: 3 };
  return rank[a] >= rank[b] ? a : b;
};

export const cellKey = (caseId: string, buildId: string, variantId: string) => `${caseId}|${buildId}|${variantId}`;

/**
 * Builds the matrix. `web` holds the web engine's run of each case (missing: not run yet).
 * Columns are every (build, variant) that has at least one run or that the plan would run.
 */
export const buildMatrix = (cases: BenchCase[], results: ResultsFile, web: Map<string, RunOutput>): Matrix => {
  const builds = results.builds.map((b) => ({ id: b.id, label: b.label ?? b.id, caps: parseHelp(b.help), spec: { id: b.id, path: b.path, launcher: b.launcher } }));
  const runs = new Map(results.runs.map((r) => [cellKey(r.caseId, r.buildId, r.variantId), r]));
  const skipped = new Map(results.skipped.map((s) => [cellKey(s.caseId, s.buildId, s.variantId), s.reason]));
  const columns: Column[] = [];
  for (const b of builds) {
    for (const v of VARIANTS) {
      const used = cases.some((c) => runs.has(cellKey(c.id, b.id, v.id)) || planCell(c, v, b.spec, b.caps).run);
      if (used) columns.push({ buildId: b.id, variantId: v.id, label: `${b.label} · ${v.label}` });
    }
  }
  const byId = new Map(cases.map((c) => [c.id, c]));
  const cells: Cell[] = [];
  const counts: Matrix['counts'] = { pass: 0, fail: 0, error: 0, skip: 0, pending: 0 };
  for (const c of cases) {
    for (const col of columns) {
      const b = builds.find((x) => x.id === col.buildId)!;
      const v = variantById(col.variantId)!;
      const key = cellKey(c.id, col.buildId, col.variantId);
      const r = runs.get(key);
      const cell: Cell = { caseId: c.id, buildId: col.buildId, variantId: col.variantId, status: 'pending', vsWeb: null, vsSerial: null, vsTwin: null, expectations: null };
      const plan = planCell(c, v, b.spec, b.caps);
      if (!r) {
        const reason = skipped.get(key) ?? (plan.run ? undefined : plan.reason);
        if (reason) { cell.status = 'skip'; cell.reason = reason; }
        cells.push(cell);
        counts[cell.status]++;
        continue;
      }
      const profile: ProfileName = plan.run ? plan.profile : v.profile;
      cell.profile = profile;
      cell.seconds = r.seconds;
      cell.argv = r.argv;
      const nat = nativeOutput(c, r);
      let status: CellStatus = 'pass';
      const w = web.get(c.id);
      if (w) {
        // the web engine is fp64 serial: against native serial the case's own tolerance, against a variant its profile
        cell.vsWeb = compareRuns(c, nat, w, profile, { ref: `native ${col.label}`, other: 'web engine' });
        status = worse(status, cell.vsWeb.status);
      }
      if (v.id !== 'serial') {
        const s = runs.get(cellKey(c.id, col.buildId, 'serial'));
        if (s) {
          cell.vsSerial = compareRuns(c, nativeOutput(c, s), nat, profile, { ref: 'native serial', other: `native ${v.label}` });
          status = worse(status, cell.vsSerial.status);
        }
      }
      if (c.bitwiseWith) {
        const twinCase = byId.get(c.bitwiseWith);
        const t = runs.get(cellKey(c.bitwiseWith, col.buildId, col.variantId));
        if (twinCase && t) {
          cell.vsTwin = compareRuns(c, nativeOutput(twinCase, t), nat, 'bitwise', { ref: `native ${c.bitwiseWith}`, other: `native ${c.id}` });
          status = worse(status, cell.vsTwin.status);
        }
      }
      cell.expectations = expectationCheck(r);
      if (cell.expectations && !cell.expectations.ok) status = worse(status, 'fail');
      if (!w && status === 'pass') { cell.status = 'pending'; counts.pending++; cells.push(cell); continue; }
      cell.status = status;
      counts[status]++;
      cells.push(cell);
    }
  }
  return { columns, caseIds: cases.map((c) => c.id), cells, builds: builds.map(({ id, label, caps }) => ({ id, label, caps })), counts };
};

const SYMBOL: Record<Cell['status'], string> = { pass: '✓', fail: '✗', error: '!', skip: '–', pending: '…' };

/** One line per failed check of a cell. */
export const cellProblems = (cell: Cell): string[] => {
  const out: string[] = [];
  const add = (label: string, cmp: Comparison | null) => {
    if (!cmp || cmp.status === 'pass') return;
    for (const ch of cmp.checks.filter((x) => !x.ok)) {
      const first = ch.diffs?.[0];
      out.push(`${label} ${ch.name}: ${ch.detail}${first ? ` (first: ${first.where}: ${first.reference} vs ${first.other})` : ''}`);
    }
  };
  add('vs web engine:', cell.vsWeb);
  add('vs native serial:', cell.vsSerial);
  add('bitwise twin:', cell.vsTwin);
  if (cell.expectations && !cell.expectations.ok) out.push(`native output: ${cell.expectations.detail}`);
  return out;
};

export const matrixMarkdown = (m: Matrix): string => {
  const lines: string[] = [];
  lines.push('# LAMMPS Web GUI native comparison');
  lines.push('');
  lines.push(`${m.counts.pass} pass, ${m.counts.fail} fail, ${m.counts.error} error, ${m.counts.skip} skipped${m.counts.pending ? `, ${m.counts.pending} pending` : ''}.`);
  lines.push('');
  for (const b of m.builds) {
    lines.push(`- **${b.label}**: LAMMPS ${b.caps.version ?? '?'}${b.caps.update ? ` (${b.caps.update})` : ''}, MPI ${b.caps.mpi.stub ? 'none' : b.caps.mpi.library ?? '?'}, accelerators ${Object.keys(b.caps.accelerators).join(', ') || 'none'}`);
  }
  lines.push('');
  lines.push(`| case | ${m.columns.map((c) => c.label).join(' | ')} |`);
  lines.push(`|---|${m.columns.map(() => ':-:').join('|')}|`);
  for (const id of m.caseIds) {
    const row = m.columns.map((col) => SYMBOL[m.cells.find((x) => x.caseId === id && x.buildId === col.buildId && x.variantId === col.variantId)?.status ?? 'skip']);
    lines.push(`| ${id} | ${row.join(' | ')} |`);
  }
  const bad = m.cells.filter((c) => c.status === 'fail' || c.status === 'error');
  if (bad.length) {
    lines.push('');
    lines.push('## Problems');
    for (const c of bad) {
      lines.push(`- **${c.caseId}** on ${c.buildId} / ${c.variantId}:`);
      for (const p of cellProblems(c)) lines.push(`  - ${p}`);
    }
  }
  const skips = new Map<string, number>();
  for (const c of m.cells) if (c.status === 'skip' && c.reason) skips.set(c.reason, (skips.get(c.reason) ?? 0) + 1);
  if (skips.size) {
    lines.push('');
    lines.push('## Skipped');
    for (const [r, n] of [...skips].sort((a, b) => b[1] - a[1])) lines.push(`- ${n} × ${r}`);
  }
  return `${lines.join('\n')}\n`;
};

const csvField = (s: string | number | undefined): string => {
  const t = s === undefined ? '' : String(s);
  return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t;
};

export const matrixCsv = (m: Matrix): string => {
  const rows = [['case', 'build', 'variant', 'status', 'profile', 'worst_thermo_rel_vs_web', 'worst_atom_rel_vs_web', 'seconds', 'reason_or_problems']];
  for (const c of m.cells) {
    const worstOf = (prefix: string) => {
      const ch = c.vsWeb?.checks.filter((x) => x.name.startsWith(prefix) && x.worst !== undefined) ?? [];
      return ch.length ? ch.reduce((m, x) => Math.max(m, x.worst!), 0).toExponential(2) : '';
    };
    rows.push([c.caseId, c.buildId, c.variantId, c.status, c.profile ?? '', worstOf('thermo'), worstOf('bench_'), c.seconds?.toFixed(2) ?? '', c.reason ?? cellProblems(c).join(' | ')]);
  }
  return rows.map((r) => r.map(csvField).join(',')).join('\n') + '\n';
};
