/**
 * The site's engine in a Node worker thread. The engine is written for a Web Worker; the start script below gives the
 * thread the few globals it uses (self, onmessage, postMessage, Worker), so the site's modules run unchanged, with
 * shared-memory threads. They are part of the npm package (mcp/build.mjs puts them in engine/ beside the server), so
 * nothing is downloaded to run and the server and its engine are always of one build.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';
import type { FromEngine, ToEngine } from '../../src/engine/protocol';
import type { EngineTransport } from './transport';

/** Runs first in every engine thread: the Web Worker globals, then the module named in workerData. */
const START = `
import { parentPort, workerData, Worker as Thread } from 'node:worker_threads';
import os from 'node:os';
const def = (name, value) => Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
def('self', globalThis);
def('WorkerGlobalScope', class {});
// SharedArrayBuffer and Atomics.wait need no page isolation here
def('crossOriginIsolated', true);
def('location', new URL(workerData.url));
def('navigator', { hardwareConcurrency: os.availableParallelism ? os.availableParallelism() : os.cpus().length, userAgent: 'Node.js' });
def('postMessage', (m) => parentPort.postMessage(m));
def('Worker', class {
  constructor(url) {
    // the site's address of the engine's own thread modules (/lammps-web-gui/assets/x.js): here they lie beside the engine
    const name = /\\/([A-Za-z0-9_.-]+\\.js)$/.exec(new URL(url).pathname);
    if (!name || new URL(url).protocol !== 'file:') throw new Error('only workers of the engine run here');
    this.t = new Thread(new URL(workerData.start), { workerData: { url: new URL('./' + name[1], workerData.url).href, start: workerData.start } });
    this.t.on('message', (data) => this.onmessage && this.onmessage({ data, origin: '' }));
    this.t.on('error', (e) => this.onerror && this.onerror({ message: e.message }));
  }
  postMessage(m, transfer) { this.t.postMessage(m, Array.isArray(transfer) ? transfer : undefined); }
  terminate() { void this.t.terminate(); }
  addEventListener(type, f) { this['on' + type] = f; }
});
const early = [];
let handler = null;
Object.defineProperty(globalThis, 'onmessage', {
  configurable: true, get: () => handler,
  set: (f) => { handler = f; while (handler && early.length) handler(early.shift()); },
});
parentPort.on('message', (data) => { const e = { data, origin: '' }; if (handler) handler(e); else early.push(e); });
await import(workerData.url);
`;

/** engine/index.json: which of the modules beside it is the engine worker. */
export interface EngineIndex { version: string; worker: string }

/** The path of the engine worker in the package's engine directory. */
export const engineWorker = (dir: string): string => {
  let index: EngineIndex;
  try { index = JSON.parse(readFileSync(join(dir, 'index.json'), 'utf8')) as EngineIndex; } catch {
    throw new Error(`this copy of the server came without its engine (${dir}): run it with npx, or unpack lammps-mcp.tgz and run package/lammps-mcp.mjs`);
  }
  return join(dir, index.worker);
};

export class NodeEngine implements EngineTransport {
  readonly where = `Node.js ${process.versions.node}`;
  onMessage: (msg: FromEngine) => void = () => {};
  onFail: (reason: string) => void = () => {};
  private readonly thread: Worker;
  private closed = false;

  constructor(workerPath: string) {
    const start = `data:text/javascript;charset=utf-8,${encodeURIComponent(START)}`;
    this.thread = new Worker(new URL(start), { workerData: { url: pathToFileURL(workerPath).href, start }, stdout: true, stderr: true });
    this.thread.on('message', (m: FromEngine) => this.onMessage(m));
    this.thread.on('error', (e) => this.fail(e instanceof Error ? e.message : String(e)));
    this.thread.on('exit', (code) => this.fail(`the engine thread ended (code ${code})`));
  }

  private fail(reason: string): void {
    if (this.closed) return;
    this.closed = true;
    this.onFail(reason);
  }

  post(msg: ToEngine): void { this.thread.postMessage(msg); }

  async close(): Promise<void> {
    this.closed = true;
    await this.thread.terminate();
  }
}
