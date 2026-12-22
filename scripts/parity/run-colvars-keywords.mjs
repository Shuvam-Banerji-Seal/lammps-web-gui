#!/usr/bin/env node
/**
 * The native side of the Colvars keyword table (tests/colvarsKeywordRows.ts): runs every row through a native LAMMPS
 * binary with the COLVARS package and writes tests/fixtures/colvars_keywords.json, the first "Error" line of the
 * Colvars log for a row that stops, or OK (exit 0 and the "Total wall time" line).
 *
 *   LMP=/path/to/lmp node scripts/parity/run-colvars-keywords.mjs
 *
 * JOBS (default 4) rows run at once. Needs Node 24 (it imports the TypeScript rows).
 */
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { KEYWORD_INPUT, keywordRows } from '../../tests/colvarsKeywordRows.ts';

const OUT = join(new URL('../..', import.meta.url).pathname, 'tests/fixtures/colvars_keywords.json');
const LMP = process.env.LMP ?? 'lmp';
const JOBS = Number(process.env.JOBS ?? 4);

const runNative = (config) => new Promise((resolve, reject) => {
  const dir = mkdtempSync(join(tmpdir(), 'colvars-kw-'));
  writeFileSync(join(dir, 'a.colvars'), config);
  writeFileSync(join(dir, 'in.kw'), KEYWORD_INPUT);
  const p = spawn(LMP, ['-in', 'in.kw', '-log', 'none', '-echo', 'none'], { cwd: dir, env: { ...process.env, OMP_NUM_THREADS: '1' } });
  let out = '';
  p.stdout.on('data', (d) => { out += d; });
  p.stderr.on('data', (d) => { out += d; });
  const timer = setTimeout(() => p.kill('SIGKILL'), 60000);
  p.on('error', reject);
  p.on('close', (code) => {
    clearTimeout(timer);
    rmSync(dir, { recursive: true, force: true });
    if (code === 0 && /Total wall time/.test(out)) { resolve('OK'); return; }
    const err = /^\s*(Error: .*?)\s*$/m.exec(out) ?? /^(ERROR.*?)\s*$/m.exec(out);
    resolve(err ? err[1] : `CRASH rc=${code}`);
  });
});

const rows = keywordRows();
const result = {};
let next = 0;
await Promise.all(Array.from({ length: JOBS }, async () => {
  while (next < rows.length) {
    const row = rows[next++];
    result[row.name] = await runNative(row.config);
  }
}));
const ordered = Object.fromEntries(rows.map((r) => [r.name, result[r.name]]));
writeFileSync(OUT, `${JSON.stringify(ordered, null, 1)}\n`);
console.log(`${rows.length} rows, ${Object.values(ordered).filter((v) => v === 'OK').length} accepted by native LAMMPS, ${Object.values(ordered).filter((v) => v.startsWith('CRASH')).length} crashes`);
