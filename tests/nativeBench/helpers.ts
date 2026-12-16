/**
 * Test helpers for the Native Test module: the suite read from disk, a BenchEngine on a Session (no worker) and the
 * files a case reads.
 */
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { parseCase, type BenchCase } from '../../native-bench/lib/suite.mjs';
import { Session } from '../../src/engine/interpreter';
import type { EngineEvent } from '../../src/engine/types';
import type { BenchEngine, CaseFiles } from '../../src/nativeBench/webRunner';

export const BENCH = join(__dirname, '..', '..', 'native-bench');
export const CASES_DIR = join(BENCH, 'cases');
const POTENTIALS = join(__dirname, '..', '..', 'third_party', 'lammps', 'potentials');

export const loadSuiteFromDisk = (): BenchCase[] => {
  const out: BenchCase[] = [];
  for (const cat of readdirSync(CASES_DIR).sort()) {
    if (!statSync(join(CASES_DIR, cat)).isDirectory()) continue;
    for (const f of readdirSync(join(CASES_DIR, cat)).sort()) {
      if (f.endsWith('.in')) out.push(parseCase(`${cat}/${f.slice(0, -3)}`, readFileSync(join(CASES_DIR, cat, f), 'utf8')));
    }
  }
  return out;
};

export const diskFiles: CaseFiles = {
  input: async (caseId, name) => readFileSync(join(CASES_DIR, caseId.slice(0, caseId.lastIndexOf('/')), name), 'utf8'),
  potential: async (name) => readFileSync(join(POTENTIALS, name), 'utf8'),
};

/** A BenchEngine on a Session in this thread (what EngineClient does in a worker). */
export const sessionEngine = (): BenchEngine => {
  let session: Session | null = null;
  let onEvent: (e: EngineEvent) => void = () => {};
  let onFile: (n: string, t: string, a: boolean, at?: number) => void = () => {};
  const files = new Map<string, string>();
  return {
    async reset(partitions) {
      session = new Session({ emit: (e) => onEvent(e), writeFile: (n, t, a, at) => onFile(n, t, a, at) }, undefined, 0, partitions);
      session.recordPartitionOutput = partitions > 1;
      for (const [n, t] of files) session.addFile(n, t);
    },
    addFile(n, t) { files.set(n, t); session?.addFile(n, t); },
    removeFile(n) { files.delete(n); session?.removeFile(n); },
    async exec(text, ev, fi) {
      onEvent = ev; onFile = fi;
      try { await session!.execute(text); return { ok: true, cancelled: false }; } catch { return { ok: false, cancelled: false }; }
    },
  };
};
