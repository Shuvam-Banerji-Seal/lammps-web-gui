/**
 * Runs a suite case on the web engine and collects what the comparison needs (compare.ts RunOutput): thermo rows per
 * partition, the final dump(s), bench_*.dump trajectories and the case's bench-files.
 *
 * The engine is reached through a small interface so that the UI uses the notebook's engine worker (EngineClient,
 * its own instance) and the tests use a Session directly, with the same code in between.
 */
import { webInput, type BenchCase } from '../../native-bench/lib/suite.mjs';
import { applyFileWrite } from '../engine/fileWrite';
import type { EngineEvent } from '../engine/types';
import type { RunOutput, ThermoRow } from './compare';

export interface BenchEngine {
  /** a fresh session with `partitions` replicas whose other-partition output is kept */
  reset(partitions: number): Promise<void>;
  addFile(name: string, text: string): void;
  removeFile(name: string): void;
  exec(text: string, onEvent: (e: EngineEvent) => void, onFile: (name: string, text: string, append: boolean, at?: number) => void): Promise<{ ok: boolean; cancelled: boolean }>;
}

/** Reads the files a case needs: its inputs (next to the case file) and LAMMPS potential files. */
export interface CaseFiles {
  input(caseId: string, name: string): Promise<string>;
  potential(name: string): Promise<string>;
}

export interface WebRun extends RunOutput {
  seconds: number;
  log: string;
  /** every file the run wrote (for the detail view); RunOutput.files holds only the compared ones */
  written: string[];
}

export const runOnWeb = async (c: BenchCase, engine: BenchEngine, files: CaseFiles): Promise<WebRun> => {
  const t0 = performance.now();
  const added: string[] = [];
  const out: WebRun = { error: null, thermo: Array.from({ length: c.partitions }, () => [] as ThermoRow[]), files: {}, seconds: 0, log: '', written: [] };
  const all = new Map<string, string>();
  const logLines: string[] = [];
  try {
    await engine.reset(c.partitions);
    for (const f of c.inputs) { engine.addFile(f, await files.input(c.id, f)); added.push(f); }
    for (const f of c.potentials) { engine.addFile(f, await files.potential(f)); added.push(f); }
    const r = await engine.exec(webInput(c), (e) => {
      if (e.kind === 'thermo') out.thermo[e.partition ?? 0]?.push(e.row);
      else if (e.kind === 'log') logLines.push(e.text);
      else if (e.kind === 'error' && !out.error) out.error = `${e.message}${e.command ? ` (${e.command})` : ''}`;
    }, (name, text, append, at) => all.set(name, applyFileWrite(all.get(name), text, append, at)));
    if (!r.ok && !out.error) out.error = r.cancelled ? 'cancelled' : 'the engine stopped without a message';
  } catch (e) {
    out.error ??= e instanceof Error ? e.message : String(e);
  } finally {
    for (const f of added) engine.removeFile(f);
  }
  for (const [name, text] of all) {
    if (/^bench_.*\.dump$/.test(name) || c.files.includes(name)) out.files[name] = text;
  }
  out.written = [...all.keys()].sort();
  out.log = logLines.join('\n');
  out.seconds = (performance.now() - t0) / 1000;
  return out;
};
