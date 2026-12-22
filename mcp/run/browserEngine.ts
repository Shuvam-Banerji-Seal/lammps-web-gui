/**
 * The site's engine in a headless browser of this machine (Chrome, Edge, Chromium or Brave), for WebGPU. The browser
 * gets a throwaway profile and is driven over the DevTools protocol on a pipe (--remote-debugging-pipe), so no port is
 * opened; it loads /mcp/run.html of the site, whose script starts the engine worker and passes its messages on.
 */
import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';
import type { Readable, Writable } from 'node:stream';
import { LINUX_GPU_OPTIONS } from '../../src/engine/gpuOptions';
import type { FromEngine, ToEngine } from '../../src/engine/protocol';
import type { EngineTransport } from './transport';

/** Browsers by platform: absolute paths, and on Linux names looked up in PATH. */
const candidates = (): string[] => {
  const env = process.env;
  if (process.platform === 'win32') {
    const roots = [env.PROGRAMFILES, env['PROGRAMFILES(X86)'], env.LOCALAPPDATA].filter((r): r is string => !!r);
    return roots.flatMap((r) => [
      join(r, 'Google', 'Chrome', 'Application', 'chrome.exe'), join(r, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      join(r, 'Chromium', 'Application', 'chrome.exe'), join(r, 'BraveSoftware', 'Brave-Browser', 'Application', 'brave.exe'),
    ]);
  }
  if (process.platform === 'darwin') {
    return ['Google Chrome', 'Microsoft Edge', 'Chromium', 'Brave Browser'].map((n) => `/Applications/${n}.app/Contents/MacOS/${n}`);
  }
  const names = ['google-chrome', 'google-chrome-stable', 'microsoft-edge', 'microsoft-edge-stable', 'chromium', 'chromium-browser', 'brave-browser'];
  const dirs = (env.PATH ?? '').split(delimiter).filter(Boolean);
  // a snap browser cannot reach the profile directory in /tmp
  return names.flatMap((n) => dirs.map((d) => join(d, n))).filter((p) => !p.startsWith('/snap/'));
};

/** The browser to use: LAMMPS_MCP_BROWSER (a path, or "none"), else the first one installed; null without one. */
export const findBrowser = (): string | null => {
  const asked = process.env.LAMMPS_MCP_BROWSER;
  if (asked === 'none') return null;
  if (asked) return existsSync(asked) ? asked : null;
  return candidates().find((p) => existsSync(p)) ?? null;
};

interface Reply { id?: number; method?: string; params?: Record<string, unknown>; sessionId?: string; result?: Record<string, unknown>; error?: { message: string } }

/** The DevTools protocol on the browser's pipe: JSON messages, each ended by a zero byte. */
class Pipe {
  private nextId = 1;
  private readonly waiting = new Map<number, { ok: (r: Record<string, unknown>) => void; bad: (e: Error) => void }>();
  private rest: Buffer[] = [];
  onEvent: (m: Reply) => void = () => {};

  constructor(private readonly out: Writable, input: Readable) {
    input.on('data', (chunk: Buffer) => {
      let from = 0;
      for (let at = chunk.indexOf(0, from); at >= 0; at = chunk.indexOf(0, from)) {
        this.take(Buffer.concat([...this.rest, chunk.subarray(from, at)]).toString('utf8'));
        this.rest = [];
        from = at + 1;
      }
      if (from < chunk.length) this.rest.push(chunk.subarray(from));
    });
    // the browser may end while something is being written
    out.on('error', () => {});
    input.on('error', () => {});
  }

  private take(text: string): void {
    const m = JSON.parse(text) as Reply;
    const w = m.id === undefined ? undefined : this.waiting.get(m.id);
    if (!w) { this.onEvent(m); return; }
    this.waiting.delete(m.id!);
    if (m.error) w.bad(new Error(m.error.message)); else w.ok(m.result ?? {});
  }

  send(method: string, params: Record<string, unknown> = {}, sessionId?: string): Promise<Record<string, unknown>> {
    const id = this.nextId++;
    return new Promise((ok, bad) => {
      this.waiting.set(id, { ok, bad });
      this.out.write(`${JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) })}\0`);
    });
  }

  fail(reason: string): void {
    for (const w of this.waiting.values()) w.bad(new Error(reason));
    this.waiting.clear();
  }
}

const within = async <T>(ms: number, what: string, p: Promise<T>): Promise<T> => {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([p, new Promise<never>((_, bad) => { timer = setTimeout(() => bad(new Error(`${what} took more than ${ms / 1000} s`)), ms); })]);
  } finally { clearTimeout(timer); }
};

const sleep = (ms: number): Promise<void> => new Promise((r) => { setTimeout(r, ms); });

/** The throwaway profiles, named after the server's process: lammps-mcp-browser-<pid>-<random>. */
const PROFILE = 'lammps-mcp-browser-';

const removeProfile = (dir: string): void => {
  try { rmSync(dir, { recursive: true, force: true }); } catch { /* still written to; the next try takes the rest */ }
};

/** Removes a profile whose browser has ended: helper processes write their last files after it, so until it stays away. */
const removeWhenQuiet = async (dir: string): Promise<void> => {
  for (let gone = 0, tries = 0; gone < 2 && tries < 15; tries++) {
    gone = existsSync(dir) ? 0 : gone + 1;
    removeProfile(dir);
    await sleep(150);
  }
};

/** Removes the profiles of servers that were killed: the process in the name is gone, and the profile is a day old. */
export const removeStaleProfiles = (root = tmpdir()): void => {
  const alive = (pid: number): boolean => { try { process.kill(pid, 0); return true; } catch (e) { return (e as NodeJS.ErrnoException).code !== 'ESRCH'; } };
  try {
    for (const name of readdirSync(root)) {
      const m = /^lammps-mcp-browser-(\d+)-[A-Za-z0-9]{6}$/.exec(name);
      if (m && !alive(Number(m[1])) && Date.now() - statSync(join(root, name)).mtimeMs > 24 * 3600 * 1000) removeProfile(join(root, name));
    }
  } catch { /* the temporary directory cannot be listed */ }
};

export class BrowserEngine implements EngineTransport {
  where = 'browser';
  onMessage: (msg: FromEngine) => void = () => {};
  onFail: (reason: string) => void = () => {};
  private closed = false;
  private closing: Promise<void> | null = null;
  private session = '';

  private constructor(private readonly child: ChildProcess, private readonly pipe: Pipe, private readonly profile: string) {
    child.on('exit', () => { this.pipe.fail('the browser ended'); this.fail('the browser ended'); });
    process.once('exit', this.kill);
  }

  /** Starts the browser and loads the site's run page; throws when either fails (nothing is left running). */
  static async start(browser: string, site: string): Promise<BrowserEngine> {
    removeStaleProfiles();
    const profile = mkdtempSync(join(tmpdir(), `${PROFILE}${process.pid}-`));
    const args = [
      '--headless=new', '--remote-debugging-pipe', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
      '--disable-extensions', '--disable-sync', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--mute-audio',
      // the profile keeps no secrets, so no keyring: without a desktop session Chrome waits 25 s (the D-Bus timeout) for one,
      // and macOS would ask the user for the keychain
      '--password-store=basic', '--use-mock-keychain',
      ...(process.platform === 'linux' ? LINUX_GPU_OPTIONS.split(' ') : []), 'about:blank',
    ];
    const child = spawn(browser, args, { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'], windowsHide: true });
    const started = new Promise<void>((ok, bad) => { child.once('spawn', ok); child.once('error', bad); });
    try { await started; } catch (e) { removeProfile(profile); throw e; }
    const pipe = new Pipe(child.stdio[3] as Writable, child.stdio[4] as Readable);
    const engine = new BrowserEngine(child, pipe, profile);
    try {
      await within(30_000, 'starting the browser', engine.open(site));
      return engine;
    } catch (e) {
      await engine.close();
      throw e;
    }
  }

  private async open(site: string): Promise<void> {
    const version = await this.pipe.send('Browser.getVersion');
    this.where = `${String(version.product).replace('HeadlessChrome', 'Chrome').replace('/', ' ')} (headless)`;
    const { targetId } = await this.pipe.send('Target.createTarget', { url: 'about:blank' });
    this.session = String((await this.pipe.send('Target.attachToTarget', { targetId, flatten: true })).sessionId);
    this.pipe.onEvent = (m) => {
      if (m.method === 'Runtime.bindingCalled' && m.params?.name === 'lammpsOut') this.onMessage(JSON.parse(String(m.params.payload)) as FromEngine);
      else if (m.method === 'Inspector.targetCrashed') this.fail('the browser page crashed');
    };
    await this.pipe.send('Runtime.enable', {}, this.session);
    await this.pipe.send('Inspector.enable', {}, this.session);
    await this.pipe.send('Runtime.addBinding', { name: 'lammpsOut' }, this.session);
    const nav = await this.pipe.send('Page.navigate', { url: `${site}mcp/run.html` }, this.session);
    if (nav.errorText) throw new Error(`${site}mcp/run.html: ${String(nav.errorText)}`);
    // the page reloads itself once to become cross-origin isolated, so ask until it says that it is ready
    for (;;) {
      try { if (await this.evaluate('window.lammps?.ready === true')) break; } catch { /* between two documents */ }
      if (this.closed) throw new Error('the browser ended');
      await new Promise((r) => setTimeout(r, 100));
    }
    await this.evaluate('window.lammps.open((m) => lammpsOut(JSON.stringify(m)))');
  }

  private async evaluate(expression: string): Promise<unknown> {
    const r = await this.pipe.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }, this.session);
    if (r.exceptionDetails) throw new Error(String((r.exceptionDetails as { exception?: { description?: string }; text: string }).exception?.description ?? 'script error'));
    return (r.result as { value?: unknown }).value;
  }

  private fail(reason: string): void {
    if (this.closed) return;
    this.closed = true;
    this.closing = this.end();
    this.onFail(reason);
  }

  /** The server's process is ending without close(): what can be done at once. */
  private readonly kill = (): void => { this.child.kill('SIGKILL'); removeProfile(this.profile); };

  /** Ends the browser, in a few seconds at most, and removes its profile. */
  private async end(): Promise<void> {
    if (this.child.exitCode === null && this.child.signalCode === null) {
      const gone = new Promise<void>((r) => { this.child.once('exit', () => r()); });
      this.pipe.send('Browser.close').catch(() => {});
      const timer = setTimeout(() => this.child.kill('SIGKILL'), 2000);
      await gone;
      clearTimeout(timer);
    }
    await removeWhenQuiet(this.profile);
    process.removeListener('exit', this.kill);
  }

  post(msg: ToEngine): void {
    this.evaluate(`window.lammps.post(${JSON.stringify(msg)})`).catch((e: Error) => this.fail(e.message));
  }

  /** Every call waits for the same end: a run closes its engine, and so does the server when it leaves. */
  close(): Promise<void> {
    this.closed = true;
    this.closing ??= this.end();
    return this.closing;
  }
}
