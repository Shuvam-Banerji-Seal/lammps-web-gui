import type { BackendChoice, FromEngine, ToEngine } from './protocol';
import type { EngineEvent } from './types';
import { RETRY_AFTER } from './loadFailure';

/**
 * UI side of the notebook engine. Runs the engine in a Web Worker when
 * possible and on the calling thread otherwise (tests, locked-down embeds),
 * with the same message protocol either way.
 */

export interface ExecHandlers {
  onEvent: (event: EngineEvent) => void;
  onFile?: (name: string, text: string, append: boolean, at?: number) => void;
}

export interface ExecResult { ok: boolean; cancelled: boolean }

type Ready = Extract<FromEngine, { type: 'ready' }>;

const NOT_STARTED = 'The engine could not be loaded. Check the internet connection, then run the cell again. '
  + 'If that does not help, reload the page: the site may have been updated while it was open.';

export class EngineClient {
  private worker: Worker | null = null;
  /** Main-thread fallback, loaded on demand so the UI bundle does not carry the engine. */
  private host: Promise<{ handle(msg: ToEngine): Promise<void> }> | null = null;
  private nextId = 1;
  private pending = new Map<number, { text: string; firstLine: number; handlers: ExecHandlers; resolve: (r: ExecResult) => void }>();
  private readyWaiters: { resolve: (info: Ready) => void; reject: (e: Error) => void }[] = [];
  /** Where the engine runs, for display. */
  readonly onMainThread: boolean;
  /** Hears every session that starts, also one that a new worker started without a call of reset, and a change of its threads. */
  onReady: ((info: Ready) => void) | null = null;
  private lastReady: Ready | null = null;

  // What a new worker needs to take over from one whose files did not load
  private session: Extract<ToEngine, { type: 'reset' }> | null = null;
  private files = new Map<string, string>();
  private failures = 0;
  private retry: ReturnType<typeof setTimeout> | null = null;
  private closed = false;
  /** The worker missed a file and cannot ask for it again (loadFailure.ts): the next session gets a new one. */
  private worn = false;

  constructor(useWorker = typeof Worker !== 'undefined') {
    if (useWorker) this.startWorker();
    if (!this.worker) this.host = import('./host').then((m) => new m.EngineHost((msg) => this.receive(msg)));
    this.onMainThread = !this.worker;
  }

  private startWorker(): void {
    this.worker?.terminate();
    this.worker = null;
    this.worn = false;
    let worker: Worker;
    try {
      worker = new Worker(new URL('../workers/engine.worker.ts', import.meta.url), { type: 'module' });
    } catch {
      return;
    }
    let answered = false;
    worker.onmessage = (ev: MessageEvent<FromEngine>) => {
      if (worker !== this.worker) return;
      answered = true;
      this.receive(ev.data);
    };
    // the worker's script (or a file it imports) did not load. An engine that has answered tells its errors itself
    worker.onerror = (ev) => {
      if (answered || worker !== this.worker) return;
      if (!this.startAgain()) this.giveUp(ev.message ? `The engine did not start: ${ev.message}` : NOT_STARTED);
    };
    this.worker = worker;
  }

  /** Puts a new worker in place of one that could not load its files, after a pause; false when that was tried enough. */
  private startAgain(): boolean {
    if (this.onMainThread || this.failures >= RETRY_AFTER.length) return false;
    this.worker?.terminate();
    this.worker = null;
    this.retry ??= setTimeout(() => { this.retry = null; this.takeOver(); }, RETRY_AFTER[this.failures++]);
    return true;
  }

  /** A new worker with the session, the files and the waiting cells of the last one. */
  private takeOver(): void {
    this.startWorker();
    if (!this.worker) { this.giveUp(NOT_STARTED); return; }
    if (this.session) this.worker.postMessage(this.session);
    for (const [name, text] of this.files) this.worker.postMessage({ type: 'file', name, text } satisfies ToEngine);
    for (const [id, { text, firstLine }] of this.pending) this.worker.postMessage({ type: 'exec', id, text, firstLine } satisfies ToEngine);
  }

  /** Ends everything that waits for an engine that does not start. The next message starts a new worker. */
  private giveUp(why: string): void {
    this.worker?.terminate();
    this.worker = null;
    this.failures = 0;
    const waiters = this.readyWaiters, cells = [...this.pending.values()];
    this.readyWaiters = [];
    this.pending.clear();
    for (const w of waiters) w.reject(new Error(why));
    for (const c of cells) {
      c.handlers.onEvent({ kind: 'error', message: why, line: 0, command: '' });
      c.resolve({ ok: false, cancelled: false });
    }
  }

  private send(msg: ToEngine): void {
    if (this.host) { void this.host.then((h) => h.handle(msg)); return; }
    if (this.closed) throw new Error('the engine was closed');
    if (msg.type === 'reset') { this.session = msg; if (this.retry === null) this.failures = 0; }
    else if (msg.type === 'backend') this.session = { type: 'reset', frameEvery: 0, ...this.session, backend: msg.backend, threads: msg.threads };
    else if (msg.type === 'file') { if (msg.text === null) this.files.delete(msg.name); else this.files.set(msg.name, msg.text); }
    if (this.worker && !(this.worn && msg.type === 'reset')) { this.worker.postMessage(msg); return; }
    // no worker to send it to, or one to be replaced: the new worker gets it (takeOver). A reset stops the cells before it
    if (msg.type === 'reset') this.stopCells();
    if (this.retry === null && msg.type !== 'file' && msg.type !== 'cancel') this.takeOver();
  }

  private receive(msg: FromEngine): void {
    if (msg.type === 'threads') {
      this.worn = true;
      if (!this.lastReady) return;
      this.lastReady = { ...this.lastReady, backend: msg.backend, threads: msg.threads, auto: msg.auto, note: msg.note };
      this.onReady?.(this.lastReady);
      return;
    }
    if (msg.type === 'ready') {
      if (msg.notLoaded) this.worn = true;
      // the session is new and nothing has run in it: a new worker can ask for the WebGPU file again
      if (msg.notLoaded === 'start' && this.startAgain()) return;
      this.lastReady = msg;
      const waiters = this.readyWaiters;
      this.readyWaiters = [];
      waiters.forEach((w) => w.resolve(msg));
      this.onReady?.(msg);
      return;
    }
    const entry = this.pending.get(msg.id);
    if (!entry) return;
    if (msg.type === 'event') entry.handlers.onEvent(msg.event);
    else if (msg.type === 'file') entry.handlers.onFile?.(msg.name, msg.text, msg.append, msg.at);
    else if (msg.type === 'finished') {
      if (msg.notLoaded) this.worn = true;
      // nothing of the cell has run, and nothing before it either (the first cell loads these files): it runs in a new worker
      if (msg.notLoaded === 'start' && this.startAgain()) return;
      this.failures = 0;
      this.pending.delete(msg.id);
      if (msg.reason) entry.handlers.onEvent({ kind: 'error', message: msg.reason, line: 0, command: '' });
      entry.resolve({ ok: msg.ok, cancelled: msg.cancelled });
    }
  }

  /** Starts a fresh session (with `partitions` replicas, as lammps -partition N); resolves with the backend in use, rejects when the engine does not start. */
  /** partitionOutput: the other replicas' thermo rows and files reach the handlers too (the Native Test module). */
  reset(backend: BackendChoice, frameEvery = 0, threads = 1, frameVelocities = false, partitions = 1, partitionOutput = false): Promise<Ready> {
    const p = new Promise<Ready>((resolve, reject) => this.readyWaiters.push({ resolve, reject }));
    this.send({ type: 'reset', backend, threads, frameEvery, frameVelocities, partitions, ...(partitionOutput ? { partitionOutput } : {}) });
    return p;
  }

  /** Changes CPU/GPU or the CPU thread count, keeping the current system. */
  setBackend(backend: BackendChoice, threads = 1): Promise<Ready> {
    const p = new Promise<Ready>((resolve, reject) => this.readyWaiters.push({ resolve, reject }));
    this.send({ type: 'backend', backend, threads });
    return p;
  }

  /** Makes a file available to the session (read_data, include, potential files). */
  addFile(name: string, text: string): void {
    this.send({ type: 'file', name, text });
  }

  /** Removes a file added with addFile. */
  removeFile(name: string): void {
    this.send({ type: 'file', name, text: null });
  }

  /** Runs one cell; events for it stream to `handlers` until it finishes. */
  exec(text: string, firstLine: number, handlers: ExecHandlers): Promise<ExecResult> {
    const id = this.nextId++;
    const p = new Promise<ExecResult>((resolve) => this.pending.set(id, { text, firstLine, handlers, resolve }));
    this.send({ type: 'exec', id, text, firstLine });
    return p;
  }

  cancel(): void {
    if (this.closed) return;
    // no worker runs the cells while one waits to be started again: they stop here
    if (this.retry !== null) this.stopCells();
    this.send({ type: 'cancel' });
  }

  private stopCells(): void {
    for (const [, e] of this.pending) e.resolve({ ok: false, cancelled: true });
    this.pending.clear();
  }

  dispose(): void {
    if (this.retry !== null) clearTimeout(this.retry);
    this.retry = null;
    this.closed = true;
    this.worker?.terminate();
    this.worker = null;
    this.stopCells();
  }
}
