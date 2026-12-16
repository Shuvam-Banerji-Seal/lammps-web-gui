/**
 * Native Test suite on the web engine alone: every case in native-bench/cases runs to the end in the browser engine,
 * prints the thermo rows its comparison reads and writes the files it compares. This keeps the suite runnable when
 * someone adds a case or changes the engine, on machines without LAMMPS (the comparison itself needs a native run:
 * tests/nativeBench/live.test.ts with BENCH_RESULTS).
 */
import { describe, expect, it } from 'vitest';
import { loadSuiteFromDisk, diskFiles, sessionEngine } from './helpers';
import { runOnWeb } from '../../src/nativeBench/webRunner';
import { FINAL_DUMP_FILE } from '../../native-bench/lib/suite.mjs';

describe('every native bench case runs on the web engine', () => {
  const engine = sessionEngine();
  it.each(loadSuiteFromDisk().map((c) => [c.id, c] as const))('%s', async (_id, c) => {
    const r = await runOnWeb(c, engine, diskFiles);
    expect(r.error).toBeNull();
    if (c.compare.thermo !== 'none') for (const rows of r.thermo) expect(rows.length).toBeGreaterThan(0);
    if (c.compare.atoms !== 'none') {
      const finals = c.partitions > 1 ? [...Array(c.partitions).keys()].map((k) => `bench_final.${k}.dump`) : [FINAL_DUMP_FILE];
      for (const f of finals) expect(r.files[f], f).toMatch(/^ITEM: TIMESTEP/);
    }
    for (const f of c.files) expect(r.files[f], f).toBeDefined();
  }, 120_000);
});
