/**
 * Native Test, headless: compares a results file written by the runner
 *   node native-bench/runner/lammps-bench.mjs run --build ... --out results.json
 * with the web engine, case by case, and prints the matrix. Runs only when BENCH_RESULTS names the file:
 *   BENCH_RESULTS=results.json npx vitest run tests/nativeBench/live
 * BENCH_REPORT=report.md writes the Markdown report as well; BENCH_WEB_OUT=dir keeps each web run's log and files there. It fails when any cell fails, so it can gate a CI job on
 * a machine that has LAMMPS installed.
 */
import { describe, expect, it } from 'vitest';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { loadSuiteFromDisk, diskFiles, sessionEngine } from './helpers';
import { runOnWeb } from '../../src/nativeBench/webRunner';
import { buildMatrix, matrixMarkdown, type ResultsFile } from '../../src/nativeBench/report';

const file = process.env.BENCH_RESULTS;

describe.skipIf(!file)('native bench against a results file', () => {
  it('web engine agrees with every native run in the file', async () => {
    const results = JSON.parse(readFileSync(file!, 'utf8')) as ResultsFile;
    const suite = loadSuiteFromDisk();
    const only = process.env.BENCH_CASE;
    const cases = suite.filter((c) => (!only || c.id.includes(only)) && results.runs.some((r) => r.caseId === c.id));
    const engine = sessionEngine();
    const web = new Map<string, Awaited<ReturnType<typeof runOnWeb>>>();
    for (const c of cases) {
      const run = await runOnWeb(c, engine, diskFiles);
      web.set(c.id, run);
      const keep = process.env.BENCH_WEB_OUT;
      if (keep) {
        const dir = join(keep, c.id);
        mkdirSync(dir, { recursive: true });
        writeFileSync(join(dir, 'log.web'), run.log);
        for (const [n, t] of Object.entries(run.files)) writeFileSync(join(dir, n), t);
      }
    }
    const matrix = buildMatrix(cases, results, web);
    const md = matrixMarkdown(matrix);
    console.log(md);
    if (process.env.BENCH_REPORT) writeFileSync(process.env.BENCH_REPORT, md);
    const bad = matrix.cells.filter((x) => x.vsWeb && x.vsWeb.status !== 'pass');
    expect(bad.map((x) => `${x.caseId} ${x.buildId}/${x.variantId}: ${x.vsWeb!.summary}`)).toEqual([]);
  }, 1_800_000);
});
