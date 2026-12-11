import type { FileFormat, MoleculeData } from '../types';

/**
 * Client side of the parser worker. Routes responses by request id so
 * concurrent parses cannot cross wires. Falls back to synchronous parsing
 * when Workers are unavailable (tests, very old browsers).
 */
export interface ParseRequest {
  id: number;
  text: string;
  format?: FileFormat;
}

export interface ParseResponse {
  id: number;
  ok: boolean;
  data?: MoleculeData;
  error?: string;
}

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, { resolve: (d: MoleculeData) => void; reject: (e: Error) => void }>();

const ensureWorker = (): Worker | null => {
  if (worker) return worker;
  try {
    const w = new Worker(new URL('../workers/parser.worker.ts', import.meta.url), { type: 'module' });
    worker = w;
    w.onmessage = (ev: MessageEvent<ParseResponse>) => {
      const entry = pending.get(ev.data.id);
      if (!entry) return;
      pending.delete(ev.data.id);
      if (ev.data.ok && ev.data.data) entry.resolve(ev.data.data);
      else entry.reject(new Error(ev.data.error ?? 'Worker parse failed'));
    };
    w.onerror = () => {
      // Fail every in-flight request; callers fall back to sync parsing. The worker is dropped too: one that
      // failed to load (a chunk gone after a redeploy) answers nothing, so later requests posted to it would
      // never settle. The next request starts a fresh worker, or falls back again.
      for (const [, entry] of pending) entry.reject(new Error('worker-crashed'));
      pending.clear();
      w.terminate();
      if (worker === w) worker = null;
    };
    return w;
  } catch {
    worker = null;
    return null;
  }
};

/** Parse off the main thread. Rejects with 'no-worker' when unavailable. */
export const parseInWorker = (text: string, format?: FileFormat): Promise<MoleculeData> =>
  new Promise((resolve, reject) => {
    const w = ensureWorker();
    if (!w) {
      reject(new Error('no-worker'));
      return;
    }
    const id = nextId++;
    pending.set(id, { resolve, reject });
    w.postMessage({ id, text, format } satisfies ParseRequest);
  });
