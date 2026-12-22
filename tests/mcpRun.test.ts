// @vitest-environment node
/**
 * The MCP server's LAMMPS runs: the tools with a stand-in for the runner (mcp/runner.ts), and the runner's own parts
 * (mcp/run/) with a small engine worker that speaks the protocol of src/engine/protocol.ts. mcp/build.mjs runs the real
 * engine through the published server at every build.
 */
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, utimesSync, writeFileSync, mkdirSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import type { Knowledge } from '../mcp/knowledge';
import { removeStaleProfiles } from '../mcp/run/browserEngine';
import { RunManager } from '../mcp/run/manager';
import { bundleHash, fetchEngine } from '../mcp/run/nodeEngine';
import { engineModules, runPageHtml } from '../mcp/run/page';
import { ENGINE_PROTOCOL, type EngineBundle } from '../mcp/run/transport';
import type { MachineReport, Runner, RunRequest, RunSnapshot } from '../mcp/runner';
import { createMcpServer } from '../mcp/server';

const example = { file: 'water.lmpnb', name: 'Water', summary: '', script: 'units real\nread_data water.data\n', markdown: '', files: [{ name: 'water.data', bytes: 4 }] };
const knowledge = {
  name: 'lammps-web-gui', version: '9.9.9', site: 'https://site.example/', templates: [], examples: [example], guides: [], builder: [],
  docIndex: { docs: 'https://docs.lammps.org/', raw: '', commit: 'b332f28', pages: {}, entries: [] },
  engine: { commands: [], styles: {}, refused: {} }, compiler: { packages: [], presets: [], accelerators: [] },
} as unknown as Knowledge;

type Result = { content: { text: string }[]; structuredContent?: Record<string, never>; isError?: boolean };
const caller = (server: ReturnType<typeof createMcpServer>) => async (name: string, args: Record<string, unknown> = {}): Promise<Result> => {
  const r = await server.handle({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args } }) as { result?: Result; error?: { message: string } };
  if (!r.result) throw new Error(r.error?.message);
  return r.result;
};

const snapshot = (o: Partial<RunSnapshot> = {}): RunSnapshot => ({
  id: 'run-1', status: 'finished', engine: 'CPU · fp64 · 8 threads, in Node.js 24', notes: [], rows: [], rowsDropped: 0, log: '', error: null, speed: null,
  seconds: 1.5, files: [], saved: [], ...o,
});

describe('run_lammps and its companions', () => {
  let started: RunRequest[] = [], waits: number[] = [], next = snapshot();
  const machine: MachineReport = { node: '24.0.0', platform: 'linux x64', cores: 8, browser: null, browserProblem: 'no Chrome, Edge, Chromium or Brave was found', gpu: null, softwareGpu: false, site: 'https://site.example/' };
  const runner: Runner = {
    start: async (r) => { started.push(r); return 'run-1'; },
    wait: async (id, ms) => { if (id !== 'run-1') throw new Error(`no run "${id}"`); waits.push(ms); return next; },
    stop: async () => snapshot({ status: 'stopped' }),
    readFile: (_id, name) => { if (name !== 'a.dump') throw new Error(`run-1 has no file "${name}"`); return '0123456789'; },
    machine: async () => machine,
  };
  const call = caller(createMcpServer(knowledge, { runner, fetch: async () => ({ ok: true, status: 200, text: async () => JSON.stringify({ cells: [], inputFiles: { 'water.data': 'data' } }) }) }));
  beforeEach(() => { started = []; waits = []; next = snapshot(); });

  it('are offered only with a runner', () => {
    const names = ['run_lammps', 'get_lammps_run', 'stop_lammps_run', 'check_lammps_machine'];
    expect(createMcpServer(knowledge, { runner }).tools).toEqual(expect.arrayContaining(names));
    expect(createMcpServer(knowledge).tools.filter((t) => names.includes(t))).toEqual([]);
  });

  it('passes the script, its files and the settings on', async () => {
    await call('run_lammps', { script: 'units lj\n', input_files: [{ name: 'a.txt', text: 'x' }, { path: '/data/b.data' }, { path: 'C:\\d\\c.data', name: 'in/c.data' }], backend: 'cpu', threads: 3, partitions: 2, output_dir: '/out', overwrite: true, wait_seconds: 5 });
    expect(started).toEqual([{ script: 'units lj\n', files: [{ name: 'a.txt', text: 'x' }, { name: 'b.data', path: '/data/b.data' }, { name: 'in/c.data', path: 'C:\\d\\c.data' }], backend: 'cpu', threads: 3, partitions: 2, outputDir: '/out', overwrite: true }]);
    expect(waits).toEqual([5000]);
    await call('run_lammps', { script: 'units lj\n' });
    expect(started[1]).toMatchObject({ backend: 'auto', threads: 0, partitions: 1, outputDir: null, overwrite: false });
    expect(waits[1]).toBe(45_000);
  });

  it('runs an example of the site with its input files', async () => {
    await call('run_lammps', { example: 'water.lmpnb' });
    expect(started[0]).toMatchObject({ script: example.script, files: [{ name: 'water.data', text: 'data' }] });
  });

  it.each([
    [{}, /either script/], [{ script: 'x', example: 'water.lmpnb' }, /either script/], [{ example: 'nope' }, /no example "nope"/],
    [{ script: 'x', output_dir: 'rel/dir' }, /absolute/], [{ script: 'x', backend: 'cuda' }, /backend must be one of/], [{ script: 'x', wait_seconds: 'soon' }, /wait_seconds/],
    [{ script: 'x', input_files: [{ name: 'a' }] }, /either text or path/], [{ script: 'x', input_files: [{ text: 'a' }] }, /needs a name/],
  ])('refuses %j', async (args, why) => {
    const r = await call('run_lammps', args);
    expect(r.isError).toBe(true);
    expect(r.content[0].text).toMatch(why);
    expect(started).toEqual([]);
  });

  it('reports thermo rows, warnings and files; long tables are thinned but keep their ends', async () => {
    next = snapshot({ rows: Array.from({ length: 101 }, (_, i) => ({ step: 10 * i, temp: 1 + i / 3 })), log: 'WARNING: odd\nWARNING: odd\nLoop time of 1 s\n', files: [{ name: 'a.dump', chars: 10 }] });
    const r = await call('run_lammps', { script: 'x', max_rows: 3 });
    expect(r.content[0].text).toContain('step temp\n0 1\n500 17.666667\n1000 34.333333');
    expect(r.content[0].text.match(/WARNING: odd/g)).toHaveLength(1);
    expect(r.content[0].text).toMatch(/3 of 101 rows[\s\S]*Loop time of 1 s[\s\S]*a\.dump \(10 characters\)/);
    expect(r.structuredContent).toMatchObject({ run_id: 'run-1', status: 'finished', thermo_rows_total: 101 });
    const later = await call('get_lammps_run', { run_id: 'run-1', from_step: 990 });
    expect(later.structuredContent!.thermo).toEqual([{ step: 990, temp: 34 }, { step: 1000, temp: 1 + 100 / 3 }]);
  });

  it('starts a new table when thermo_style changes the columns', async () => {
    next = snapshot({ rows: [{ step: 0, temp: 1 }, { step: 0, pe: -2 }] });
    expect((await call('run_lammps', { script: 'x' })).content[0].text).toContain('step temp\n0 1\nstep pe\n0 -2');
  });

  it('marks a failed run as an error and says how to give a missing file', async () => {
    next = snapshot({ status: 'error', error: 'line 2: Cannot open file w.data: No such file or directory\nThe notebook has no file w.data: add it to the notebook\'s files (upload) or write it earlier in the session' });
    const r = await call('run_lammps', { script: 'x' });
    expect(r.isError).toBe(true);
    expect(r.content[0].text).toMatch(/Cannot open file w\.data[^\n]*\nGive w\.data to run_lammps in input_files/);
    expect(r.content[0].text).not.toContain('notebook');
  });

  it('follows a run that goes on, reads its files in parts and stops it', async () => {
    next = snapshot({ status: 'running' });
    const r = await call('run_lammps', { script: 'x', wait_seconds: 0 });
    expect(r.isError).toBeUndefined();
    expect(r.content[0].text).toMatch(/run-1: running[^\n]*get_lammps_run/);
    const part = await call('get_lammps_run', { run_id: 'run-1', file: 'a.dump', offset: 2, max_chars: 3 });
    expect(part.content[0].text).toBe('234\n[5 of 10 characters; offset 5 continues]');
    expect((await call('get_lammps_run', { run_id: 'run-1', file: 'b' })).content[0].text).toContain('no file "b"');
    expect((await call('get_lammps_run', { run_id: 'run-7' })).isError).toBe(true);
    expect((await call('stop_lammps_run', { run_id: 'run-1' })).content[0].text).toContain('run-1: stopped');
  });

  it('says what the machine offers', async () => {
    const r = await call('check_lammps_machine');
    expect(r.content[0].text).toMatch(/8 cores[\s\S]*no Chrome, Edge, Chromium or Brave was found/);
  });
});

/** An engine worker that answers like the real one: thermo rows, files, an error, and a run that waits for cancel. */
const WORKER = `
import { twice } from './part-x.js';
const say = (m) => postMessage(m); const files = {};
onmessage = (e) => {
  const m = e.data;
  if (m.type === 'reset') say({ type: 'ready', backend: 'CPU ' + m.threads + ' ' + crossOriginIsolated, device: { gpu: { kind: 'none' } } });
  else if (m.type === 'file') files[m.name] = m.text;
  else if (m.type === 'cancel') say({ type: 'finished', id: 1, ok: false, cancelled: true });
  else if (m.type === 'exec') {
    const event = (x) => say({ type: 'event', id: 1, event: x });
    event({ kind: 'log', text: 'WARNING: files ' + Object.keys(files).join(',') });
    event({ kind: 'thermo', row: { step: 0, temp: twice(1.5) } });
    say({ type: 'file', name: '../../up/a.dump', text: 'one\\n', append: false }); say({ type: 'file', name: '../../up/a.dump', text: 'two \\u00e5\\n', append: true });
    say({ type: 'file', name: 't.dcd', text: '\\u0000\\u00ff\\u0001', append: false });
    if (m.text.includes('fail')) { event({ kind: 'error', message: 'line 1: bad' }); say({ type: 'finished', id: 1, ok: false, cancelled: false }); }
    else if (m.text.includes('crash')) throw new Error('worker broke');
    else if (!m.text.includes('forever')) say({ type: 'finished', id: 1, ok: true, cancelled: false });
  }
};`;

describe('the runner on this machine', () => {
  const files = { 'engine.worker-a.js': WORKER, 'part-x.js': 'export const twice = (x) => 2 * x;' };
  let bundle: EngineBundle, http: Server, site = '', dir = '', requests: string[] = [], online = true;
  const saved = { ...process.env };
  const cache = () => join(dir, 'cache');

  beforeAll(async () => {
    http = createServer((req, res) => {
      requests.push(req.url!);
      if (!online) { res.statusCode = 503; res.end(); return; }
      if (req.url === '/mcp/engine.json') res.end(JSON.stringify(bundle));
      else if (req.url === '/potentials/index.json') res.end(JSON.stringify({ files: [{ name: 'Cu_u3.eam', kind: 'eam' }, { name: 'README', kind: 'doc' }] }));
      else if (req.url === '/potentials/Cu_u3.eam') res.end('pot');
      else { res.statusCode = 404; res.end(); }
    });
    await new Promise<void>((r) => http.listen(0, '127.0.0.1', r));
    site = `http://127.0.0.1:${(http.address() as AddressInfo).port}/`;
  });
  afterAll(() => { http.close(); process.env = saved; });
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mcp-run-test-'));
    process.env.LAMMPS_MCP_CACHE = cache();
    process.env.LAMMPS_MCP_BROWSER = 'none';
    bundle = { protocol: ENGINE_PROTOCOL, version: '1', sha256: bundleHash(files), worker: 'engine.worker-a.js', notice: 'licences', files };
    requests = []; online = true;
    return () => rmSync(dir, { recursive: true, force: true });
  });

  const request = (o: Partial<RunRequest>): RunRequest => ({ script: 'units lj', files: [], backend: 'auto', threads: 2, partitions: 1, outputDir: null, overwrite: false, ...o });
  const runIt = async (o: Partial<RunRequest>): Promise<RunSnapshot> => {
    const m = new RunManager(site);
    const r = await m.wait(await m.start(request(o)), 15_000);
    await m.close();
    return r;
  };

  it('runs the site\'s engine in a Node thread and saves the files inside output_dir only', async () => {
    writeFileSync(join(dir, 'in.data'), 'local');
    const out = join(dir, 'out', 'deep');
    const r = await runIt({ script: 'pair_coeff * * Cu_u3.eam # README', files: [{ name: 'x', text: 'y' }, { name: 'd', path: join(dir, 'in.data') }], outputDir: out });
    expect(r).toMatchObject({ status: 'finished', error: null, rows: [{ step: 0, temp: 3 }] });
    expect(r.engine).toMatch(/^CPU 2 true, in Node\.js/);
    expect(r.log).toBe('WARNING: files x,d,Cu_u3.eam\n');
    expect(r.notes.join()).toContain('Cu_u3.eam');
    expect(readdirSync(out).sort()).toEqual(['a.dump', 't.dcd']);
    expect(readFileSync(join(out, 'a.dump'), 'utf8')).toBe('one\ntwo å\n');
    expect([...readFileSync(join(out, 't.dcd'))]).toEqual([0, 255, 1]);
    expect(existsSync(join(dir, 'up'))).toBe(false);
  });

  it('leaves files alone that are in output_dir already, unless overwrite is set', async () => {
    writeFileSync(join(dir, 'a.dump'), 'mine');
    const r = await runIt({ outputDir: dir });
    expect(readFileSync(join(dir, 'a.dump'), 'utf8')).toBe('mine');
    expect(r.saved).toEqual([join(dir, 't.dcd')]);
    expect(r.notes.join()).toMatch(/a\.dump exists and was left alone/);
    await runIt({ outputDir: dir, overwrite: true });
    expect(readFileSync(join(dir, 'a.dump'), 'utf8')).toBe('one\ntwo å\n');
  });

  it('reports a failed script, a broken engine and a missing input file', async () => {
    expect(await runIt({ script: 'fail' })).toMatchObject({ status: 'error', error: 'line 1: bad' });
    expect(await runIt({ script: 'crash' })).toMatchObject({ status: 'error', error: 'worker broke' });
    expect((await runIt({ files: [{ name: 'a', path: join(dir, 'none') }] })).error).toMatch(/input file a: ENOENT/);
    expect((await runIt({ files: [{ name: 'a', path: 'none' }] })).error).toMatch(/absolute path/);
    expect((await runIt({ backend: 'webgpu' })).error).toMatch(/WebGPU needs a browser.*LAMMPS_MCP_BROWSER is none/);
  });

  it('stops a run, and starts no more than a few at once', async () => {
    const m = new RunManager(site);
    const ids = [];
    for (let i = 0; i < 4; i++) ids.push(await m.start(request({ script: 'forever' })));
    await expect(m.start(request({}))).rejects.toThrow(/4 runs are going/);
    while ((await m.wait(ids[0], 20)).rows.length === 0) { /* starting */ }
    expect(await m.stop(ids[0])).toMatchObject({ status: 'stopped', rows: [{ step: 0, temp: 3 }], error: null });
    expect(m.readFile(ids[0], 't.dcd')).toHaveLength(3);
    const last = await m.start(request({}));
    expect((await m.wait(last, 15_000)).status).toBe('finished');
    await m.close();
    expect((await m.wait(ids[1], 0)).status).toBe('stopped');
  });

  it('keeps the engine in the cache, checks it and works offline', async () => {
    const first = await fetchEngine(site);
    expect(readFileSync(join(first.path, '..', 'NOTICE'), 'utf8')).toContain('licences');
    online = false;
    const off = await fetchEngine(site);
    expect(off).toMatchObject({ path: first.path, note: expect.stringContaining('engine downloaded before') });
    // a changed file in the cache is not run
    writeFileSync(join(first.path, '..', 'part-x.js'), 'export const twice = () => 0;');
    await expect(fetchEngine(site)).rejects.toThrow(/could not be downloaded/);
    online = true;
    await fetchEngine(site);
    expect(readFileSync(join(first.path, '..', 'part-x.js'), 'utf8')).toBe(files['part-x.js']);
  });

  it('refuses an engine that is incomplete, badly named or of another protocol', async () => {
    const good = bundle;
    bundle = { ...good, files: { ...files, 'part-x.js': 'export const twice = 1;' } };
    await expect(fetchEngine(site)).rejects.toThrow(/SHA-256/);
    const bad = { ...files, '../evil.js': '' };
    bundle = { ...good, files: bad, sha256: bundleHash(bad) };
    await expect(fetchEngine(site)).rejects.toThrow(/not well formed/);
    bundle = { ...good, protocol: ENGINE_PROTOCOL + 1 };
    await expect(fetchEngine(site)).rejects.toThrow(/update the server/);
    expect(existsSync(cache()) ? readdirSync(cache()) : []).toEqual([]);
  });

  it('removes only its own engines that were not used for a week', async () => {
    const old = join(cache(), 'a'.repeat(24)), recent = join(cache(), 'b'.repeat(24)), other = join(cache(), 'c'.repeat(24));
    for (const d of [old, recent, other]) mkdirSync(d, { recursive: true });
    for (const d of [old, recent]) writeFileSync(join(d, 'engine.json'), '{}');
    const month = new Date(Date.now() - 30 * 24 * 3600 * 1000);
    for (const d of [old, other]) utimesSync(d, month, month);
    await fetchEngine(site);
    expect([old, recent, other].map((d) => existsSync(d))).toEqual([false, true, true]);
  });
});

describe('the run page and the engine file', () => {
  it('collects every module a worker can load', () => {
    const src: Record<string, string> = {
      'w.js': 'import"./a.js";const u=new URL("/lammps-web-gui/assets/p.worker-1.js",import.meta.url);import(`./b.js`)', 'a.js': 'export{x}from"./b.js"', 'b.js': '"./not-js.css"', 'p.worker-1.js': '',
    };
    expect(Object.keys(engineModules(['w.js'], (n) => src[n])).sort()).toEqual(['a.js', 'b.js', 'p.worker-1.js', 'w.js']);
  });

  it('starts the worker of the build', () => {
    const html = runPageHtml('engine.worker-xyz.js');
    expect(html).toContain("'../assets/engine.worker-xyz.js'");
    expect(html).toContain('coi-sw.js');
  });
});

describe('browser profiles of servers that were killed', () => {
  it('are removed when their process is gone and they are old, and nothing else is', () => {
    const root = mkdtempSync(join(tmpdir(), 'mcp-profiles-test-'));
    // no process has this number (above the largest that Linux, macOS and Windows give out in practice)
    const dead = 2 ** 30;
    const names = { stale: `lammps-mcp-browser-${dead}-abc123`, recent: `lammps-mcp-browser-${dead}-def456`, running: `lammps-mcp-browser-${process.pid}-abc123`, other: 'lammps-mcp-browser-notes' };
    for (const n of Object.values(names)) mkdirSync(join(root, n, 'Default'), { recursive: true });
    const old = new Date(Date.now() - 2 * 24 * 3600 * 1000);
    for (const n of [names.stale, names.running, names.other]) utimesSync(join(root, n), old, old);
    removeStaleProfiles(root);
    expect(readdirSync(root).sort()).toEqual([names.recent, names.running, names.other].sort());
    rmSync(root, { recursive: true });
  });
});
