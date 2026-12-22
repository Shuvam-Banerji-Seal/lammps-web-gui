/**
 * The site's engine in a Node worker thread. The engine is written for a Web Worker; the start script below gives the
 * thread the few globals it uses (self, onmessage, postMessage, Worker), so the published modules run unchanged, with
 * shared-memory threads. They come from the site as one file (/mcp/engine.json), are checked against its SHA-256 and kept
 * in the user's cache directory, so later runs need no download and work offline.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';
import type { FromEngine, ToEngine } from '../../src/engine/protocol';
import { bundleText, ENGINE_PROTOCOL, type EngineBundle, type EngineTransport } from './transport';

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
    if (!String(url).startsWith('file:')) throw new Error('only the engine\\'s own workers run here');
    this.t = new Thread(new URL(workerData.start), { workerData: { url: String(url), start: workerData.start } });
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

export const bundleHash = (files: Record<string, string>): string => createHash('sha256').update(bundleText(files)).digest('hex');

const cacheRoot = (): string => {
  if (process.env.LAMMPS_MCP_CACHE) return process.env.LAMMPS_MCP_CACHE;
  if (process.platform === 'win32') return join(process.env.LOCALAPPDATA ?? join(homedir(), 'AppData', 'Local'), 'lammps-web-gui');
  if (process.platform === 'darwin') return join(homedir(), 'Library', 'Caches', 'lammps-web-gui');
  return join(process.env.XDG_CACHE_HOME ?? join(homedir(), '.cache'), 'lammps-web-gui');
};

/** The files of a cached engine, or null when it is absent or was changed. */
const readCached = (dir: string): { files: Record<string, string>; worker: string } | null => {
  try {
    const { worker, names, sha256 } = JSON.parse(readFileSync(join(dir, 'engine.json'), 'utf8')) as { worker: string; names: string[]; sha256: string };
    const files: Record<string, string> = {};
    for (const n of names) files[n] = readFileSync(join(dir, n), 'utf8');
    return bundleHash(files) === sha256 ? { files, worker } : null;
  } catch { return null; }
};

/** Engines not used for this long are removed from the cache (another server may still be loading modules of a newer one). */
const KEEP_MS = 7 * 24 * 3600 * 1000;
const used = (dir: string): void => { const now = new Date(); try { utimesSync(dir, now, now); } catch { /* read-only cache */ } };

const MODULE_NAME = /^[A-Za-z0-9_.-]+\.js$/;

/** Checks a downloaded bundle and writes it to its cache directory (named by its hash); returns the worker's path. */
const store = (root: string, b: EngineBundle): string => {
  if (b.protocol !== ENGINE_PROTOCOL) {
    throw new Error(`the site's engine speaks protocol ${b.protocol}, this MCP server ${ENGINE_PROTOCOL}: update the server (npx keeps an old copy: run "npm cache clean --force", or download lammps-mcp.mjs again)`);
  }
  if (!Object.hasOwn(b.files, b.worker) || Object.keys(b.files).some((n) => !MODULE_NAME.test(n))) throw new Error('the engine file of the site is not well formed');
  if (bundleHash(b.files) !== b.sha256) throw new Error('the engine file of the site does not match its SHA-256 (an incomplete download?)');
  const dir = join(root, b.sha256.slice(0, 24));
  if (readCached(dir)) { used(dir); return join(dir, b.worker); }
  const tmp = `${dir}.${process.pid}.tmp`;
  rmSync(tmp, { recursive: true, force: true });
  mkdirSync(tmp, { recursive: true, mode: 0o700 });
  for (const [n, t] of Object.entries(b.files)) writeFileSync(join(tmp, n), t);
  writeFileSync(join(tmp, 'package.json'), '{"type":"module"}\n');
  writeFileSync(join(tmp, 'NOTICE'), `${b.notice}\n`);
  writeFileSync(join(tmp, 'engine.json'), JSON.stringify({ worker: b.worker, version: b.version, sha256: b.sha256, names: Object.keys(b.files) }));
  rmSync(dir, { recursive: true, force: true });
  try { renameSync(tmp, dir); } catch (e) {
    // another server wrote the same engine meanwhile
    rmSync(tmp, { recursive: true, force: true });
    if (!readCached(dir)) throw e;
  }
  // the engines of older builds of the site: only directories this function wrote
  for (const d of readdirSync(root)) {
    const old = join(root, d);
    if (/^[0-9a-f]{24}$/.test(d) && old !== dir && existsSync(join(old, 'engine.json')) && Date.now() - statSync(old).mtimeMs > KEEP_MS) rmSync(old, { recursive: true, force: true });
  }
  return join(dir, b.worker);
};

/** The newest engine in the cache, for a machine that is offline. */
const newestCached = (root: string): string | null => {
  if (!existsSync(root)) return null;
  const dirs = readdirSync(root).filter((d) => /^[0-9a-f]{24}$/.test(d)).map((d) => join(root, d)).sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs);
  for (const d of dirs) { const c = readCached(d); if (c) return join(d, c.worker); }
  return null;
};

export interface EngineFile { path: string; note: string | null }

/** The engine of the site, from the cache when the site still serves the same one. */
export const fetchEngine = async (site: string): Promise<EngineFile> => {
  const root = cacheRoot();
  let b: EngineBundle;
  try {
    const r = await fetch(`${site}mcp/engine.json`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    b = await r.json() as EngineBundle;
  } catch (e) {
    const path = newestCached(root);
    if (path) return { path, note: `${site} could not be read (${(e as Error).message}); this run uses the engine downloaded before.` };
    throw new Error(`the engine could not be downloaded from ${site}mcp/engine.json (${(e as Error).message}); the first run needs the network`);
  }
  return { path: store(root, b), note: null };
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
