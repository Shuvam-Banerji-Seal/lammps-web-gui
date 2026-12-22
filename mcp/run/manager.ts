/**
 * The runs of the MCP server's run_lammps: which engine a run gets, what is kept of it, and its files. A run goes on when
 * the tool call that started it returns, so that long runs fit clients with short tool timeouts.
 */
import { closeSync, mkdirSync, openSync, readFileSync, writeSync } from 'node:fs';
import os from 'node:os';
import { isAbsolute, join, resolve } from 'node:path';
import type { DeviceProfile } from '../../src/engine/device';
import { applyFileWrite } from '../../src/engine/fileWrite';
import type { FromEngine } from '../../src/engine/protocol';
import { fileBytes } from '../../src/components/workbench/notebook/runFiles';
import { scriptWords } from '../../src/lammps/potentialIndex';
import type { InputFile, MachineReport, RunRequest, RunSnapshot, Runner } from '../runner';
import { BrowserEngine, findBrowser } from './browserEngine';
import { engineWorker, NodeEngine } from './nodeEngine';
import type { EngineTransport } from './transport';

/** Runs going at once, finished runs kept, and what one run may hold (thermo rows, log characters, file characters). */
const MAX_ACTIVE = 4, MAX_KEPT = 20, MAX_ROWS = 200_000, MAX_LOG = 2_000_000, MAX_FILES = 512 * 2 ** 20;

/** The bytes of an input file as the engine takes them: UTF-8 text, else one character per byte (fileStore.ts readInputText). */
const engineText = (name: string, bytes: Uint8Array): string => {
  const latin1 = () => Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('latin1');
  if (name.toLowerCase().endsWith('.gz')) return latin1();
  try { return new TextDecoder('utf-8', { fatal: true }).decode(bytes); } catch { return latin1(); }
};

/**
 * The name in output_dir for a file of the script, whose name may have directories: its last part, so nothing lands outside
 * output_dir; with the directories (a_out.dump) when an earlier file of the run has that name already.
 */
export const savedName = (name: string, used: Set<string>): string => {
  const parts = name.replace(/\\/g, '/').split('/').filter((p) => p && p !== '.' && p !== '..');
  let out = parts[parts.length - 1] ?? 'file';
  if (used.has(out) && parts.length > 1) out = parts.join('_');
  while (used.has(out)) out = `_${out}`;
  used.add(out);
  return out;
};

class Run {
  status: RunSnapshot['status'] = 'starting';
  engine = '';
  readonly notes: string[] = [];
  readonly rows: Record<string, number>[] = [];
  rowsDropped = 0;
  log = '';
  error: string | null = null;
  readonly files = new Map<string, string>();
  private fileChars = 0;
  saved: string[] = [];
  readonly started = Date.now();
  ended: number | null = null;
  speed: string | null = null;
  transport: EngineTransport | null = null;
  /** The end of the engine, once the run has ended. */
  closing: Promise<void> | null = null;
  private readonly wakers = new Set<() => void>();

  constructor(readonly id: string, readonly request: RunRequest) {}

  get active(): boolean { return this.status === 'starting' || this.status === 'running'; }

  addLog(text: string): void {
    this.log += `${text}\n`;
    if (this.log.length > MAX_LOG) this.log = `[the first part of the log was dropped]\n${this.log.slice(-MAX_LOG / 2)}`;
  }

  /** Applies one file write; false when the run holds too much. */
  write(name: string, text: string, append: boolean, at?: number): boolean {
    const prev = this.files.get(name);
    const next = applyFileWrite(prev, text, append, at);
    this.fileChars += next.length - (prev?.length ?? 0);
    this.files.set(name, next);
    return this.fileChars <= MAX_FILES;
  }

  finish(status: RunSnapshot['status'], error: string | null = null): void {
    if (!this.active) return;
    this.status = status;
    this.error ??= error;
    this.ended = Date.now();
    this.closing = this.transport?.close() ?? null;
    this.transport = null;
    this.save();
    for (const w of this.wakers) w();
    this.wakers.clear();
  }

  /** Writes the files to output_dir, never over a file that was there. */
  private save(): void {
    const dir = this.request.outputDir;
    if (!dir || this.files.size === 0) return;
    try {
      mkdirSync(dir, { recursive: true });
      const used = new Set<string>();
      for (const [name, text] of this.files) {
        const file = join(dir, savedName(name, used));
        try {
          const fd = openSync(file, this.request.overwrite ? 'w' : 'wx');
          try { writeSync(fd, fileBytes(text, name)); } finally { closeSync(fd); }
          this.saved.push(file);
        } catch (e) {
          this.notes.push((e as NodeJS.ErrnoException).code === 'EEXIST' ? `${file} exists and was left alone (overwrite: true replaces it).` : `${file} could not be written: ${(e as Error).message}`);
        }
      }
    } catch (e) { this.notes.push(`${dir} could not be written: ${(e as Error).message}`); }
  }

  /** Resolves when the run has ended, or after ms. */
  async wait(ms: number): Promise<void> {
    if (!this.active || ms <= 0) return;
    await new Promise<void>((r) => {
      const done = () => { clearTimeout(timer); this.wakers.delete(done); r(); };
      const timer = setTimeout(done, ms);
      this.wakers.add(done);
    });
  }

  snapshot(): RunSnapshot {
    return {
      id: this.id, status: this.status, engine: this.engine, notes: [...this.notes], rows: this.rows, rowsDropped: this.rowsDropped, log: this.log,
      error: this.error, speed: this.speed, seconds: ((this.ended ?? Date.now()) - this.started) / 1000, saved: [...this.saved],
      files: [...this.files].map(([name, text]) => ({ name, chars: text.length })),
    };
  }
}

export class RunManager implements Runner {
  private readonly runs = new Map<string, Run>();
  private count = 0;
  /** What the browser of this machine offers, asked once: null when there is none or it does not work. */
  private browserProbe: Promise<{ device: DeviceProfile; where: string } | { failed: string }> | null = null;

  /** site: where the run page and the potential files are; engineDir: the engine's modules (the package's engine/). */
  constructor(private readonly site: string, private readonly engineDir: string) {}

  private probeBrowser(): Promise<{ device: DeviceProfile; where: string } | { failed: string }> {
    this.browserProbe ??= (async () => {
      const path = findBrowser();
      if (!path) return { failed: process.env.LAMMPS_MCP_BROWSER ? `LAMMPS_MCP_BROWSER is ${process.env.LAMMPS_MCP_BROWSER}` : 'no Chrome, Edge, Chromium or Brave was found' };
      let engine: EngineTransport | null = null;
      try {
        engine = await BrowserEngine.start(path, this.site);
        const e = engine;
        const device = await new Promise<DeviceProfile>((ok, bad) => {
          const timer = setTimeout(() => bad(new Error('the engine did not start in the browser within 20 s')), 20_000);
          e.onFail = (r) => { clearTimeout(timer); bad(new Error(r)); };
          e.onMessage = (m) => { if (m.type === 'ready') { clearTimeout(timer); ok(m.device); } };
          e.post({ type: 'reset', backend: 'auto', threads: 0, frameEvery: 0 });
        });
        return { device, where: engine.where };
      } catch (e) {
        return { failed: `${path} did not run the engine: ${(e as Error).message}` };
      } finally { await engine?.close(); }
    })();
    return this.browserProbe;
  }

  async machine(): Promise<MachineReport> {
    const b = await this.probeBrowser();
    const gpu = 'device' in b ? b.device.gpu : null;
    return {
      node: process.versions.node, platform: `${process.platform} ${process.arch}`, cores: os.availableParallelism?.() ?? os.cpus().length,
      browser: 'device' in b ? b.where : null, browserProblem: 'failed' in b ? b.failed : null,
      gpu: gpu?.kind === 'hardware' ? gpu.name || 'hardware GPU' : null, softwareGpu: gpu?.kind === 'software', site: this.site,
    };
  }

  /** The engine for a request: the browser for a GPU, Node for the CPU. */
  private async open(run: Run): Promise<EngineTransport> {
    const want = run.request.backend;
    if (want !== 'cpu') {
      const b = await this.probeBrowser();
      if ('device' in b && b.device.gpu.kind === 'hardware') {
        try { return await BrowserEngine.start(findBrowser()!, this.site); } catch (e) {
          if (want === 'webgpu') throw e;
          run.notes.push(`The browser could not be started (${(e as Error).message}); this run uses the CPU.`);
        }
      } else if (want === 'webgpu') {
        throw new Error('failed' in b ? `WebGPU needs a browser on this machine: ${b.failed}. Use backend "cpu" (or "auto").`
          : `the browser (${b.where}) offers WebGPU no hardware GPU${b.device.gpu.kind === 'software' ? ', only a software one, which is slower than the CPU' : ''}. Use backend "cpu" (or "auto"); on Linux the GPU needs its Vulkan driver.`);
      }
    }
    return new NodeEngine(engineWorker(this.engineDir));
  }

  /** Input files: texts given inline, files of this machine, and the potential files the script names (from the site's library). */
  private async inputs(run: Run): Promise<Map<string, string>> {
    const out = new Map<string, string>();
    for (const f of run.request.files) out.set(f.name, f.text ?? this.readLocal(f));
    const missing = new Set(scriptWords(run.request.script).filter((w) => !out.has(w)));
    if (missing.size) {
      try {
        const index = await (await fetch(`${this.site}potentials/index.json`)).json() as { files: { name: string; kind: string }[] };
        const wanted = index.files.filter((f) => f.kind !== 'doc' && missing.has(f.name));
        for (const f of wanted) {
          const r = await fetch(`${this.site}potentials/${encodeURIComponent(f.name)}`);
          if (r.ok) out.set(f.name, await r.text());
        }
        if (wanted.length) run.notes.push(`From the site's library of LAMMPS potential files (GPL-2.0): ${wanted.map((f) => f.name).join(', ')}.`);
      } catch { /* offline: the engine names a file it cannot open */ }
    }
    return out;
  }

  private readLocal(f: InputFile): string {
    const path = f.path!;
    if (!isAbsolute(path)) throw new Error(`input file ${f.name}: give an absolute path ("${path}" would be read from ${resolve('.')}, the server's directory)`);
    try { return engineText(f.name, readFileSync(path)); } catch (e) { throw new Error(`input file ${f.name}: ${(e as Error).message}`); }
  }

  async start(request: RunRequest): Promise<string> {
    const active = [...this.runs.values()].filter((r) => r.active);
    if (active.length >= MAX_ACTIVE) throw new Error(`${active.length} runs are going (${active.map((r) => r.id).join(', ')}); wait for one or stop it with stop_lammps_run`);
    const run = new Run(`run-${++this.count}`, request);
    this.runs.set(run.id, run);
    for (const [id, r] of this.runs) if (this.runs.size > MAX_KEPT && !r.active) this.runs.delete(id);
    void this.go(run).catch((e: Error) => run.finish('error', e.message));
    return run.id;
  }

  private async go(run: Run): Promise<void> {
    const files = await this.inputs(run);
    const engine = await this.open(run);
    // stopped while it was starting
    if (!run.active) { await engine.close(); return; }
    run.transport = engine;
    engine.onFail = (reason) => run.finish('error', reason);
    engine.onMessage = (m) => this.take(run, engine, files, m);
    engine.post({ type: 'reset', backend: engine instanceof NodeEngine ? 'cpu' : 'auto', threads: run.request.threads, frameEvery: 0, partitions: run.request.partitions });
  }

  private take(run: Run, engine: EngineTransport, files: Map<string, string>, m: FromEngine): void {
    if (!run.active) return;
    if (m.type === 'ready') {
      run.engine = `${m.backend}, in ${engine.where}`;
      if (m.note) run.notes.push(m.note);
      run.status = 'running';
      for (const [name, text] of files) engine.post({ type: 'file', name, text });
      engine.post({ type: 'exec', id: 1, text: run.request.script, firstLine: 1 });
    } else if (m.type === 'event') {
      const e = m.event;
      if (e.kind === 'thermo') {
        if (run.rows.length < MAX_ROWS) run.rows.push(e.row as unknown as Record<string, number>); else run.rowsDropped++;
      } else if (e.kind === 'log') run.addLog(e.text);
      else if (e.kind === 'error') run.error = e.message;
      else if (e.kind === 'perf') run.speed = `${e.stepsPerSec >= 100 ? Math.round(e.stepsPerSec) : e.stepsPerSec.toPrecision(3)} steps/s`;
    } else if (m.type === 'threads') run.notes.push(m.note);
    else if (m.type === 'file') {
      if (!run.write(m.name, m.text, m.append, m.at)) run.finish('error', `the run wrote more than ${MAX_FILES / 2 ** 20} MB of files; dump less often`);
    } else if (m.type === 'finished') run.finish(m.ok ? 'finished' : m.cancelled ? 'stopped' : 'error', m.ok || m.cancelled ? null : m.reason ?? 'the engine stopped without a message');
  }

  private find(id: string): Run {
    const run = this.runs.get(id);
    if (!run) throw new Error(`no run "${id}"${this.runs.size ? `; runs: ${[...this.runs.keys()].join(', ')}` : '; nothing was run since this server started'}`);
    return run;
  }

  async wait(id: string, ms: number): Promise<RunSnapshot> {
    const run = this.find(id);
    await run.wait(ms);
    return run.snapshot();
  }

  readFile(id: string, name: string): string {
    const run = this.find(id);
    const text = run.files.get(name);
    if (text === undefined) throw new Error(`${id} has no file "${name}"${run.files.size ? `; files: ${[...run.files.keys()].join(', ')}` : ''}`);
    return text;
  }

  async stop(id: string): Promise<RunSnapshot> {
    const run = this.find(id);
    if (run.status === 'running') {
      // the engine ends the step and prints its last row; it gets a few seconds for that
      run.transport?.post({ type: 'cancel' });
      await run.wait(5000);
    }
    run.finish('stopped');
    return run.snapshot();
  }

  /** Ends every run (the server is closing). */
  async close(): Promise<void> {
    for (const r of this.runs.values()) r.finish('stopped');
    await Promise.all([...[...this.runs.values()].map((r) => r.closing), this.browserProbe]);
  }
}
