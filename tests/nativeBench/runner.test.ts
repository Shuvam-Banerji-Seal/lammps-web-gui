// @vitest-environment node
/**
 * Native Test runner (native-bench/runner/lammps-bench.mjs): option parsing, the suite fingerprint, running programs
 * without a shell, one case in a scratch directory, and the local HTTP server's guards (loopback Host only, allowed
 * origins, pairing token, suite cases only, custom inputs off by default and screened when on).
 * A fake "lmp" (a Node script) stands in for LAMMPS, so these tests need no LAMMPS install.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { chmodSync, existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { request } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { AddressInfo } from 'node:net';
import { parseOptions, suiteHash, runProgram, detectBuild, runCase, createRunnerServer, loadSuite, PROTOCOL, rankMismatch } from '../../native-bench/runner/lammps-bench.mjs';
import { variantById, type Variant } from '../../native-bench/lib/suite.mjs';
import { CASES_DIR } from './helpers';

const work = mkdtempSync(join(tmpdir(), 'bench-runner-test-'));
const help = readFileSync(join(__dirname, 'fixtures', 'help-debian.txt'), 'utf8');

// a stand-in for lmp: -h prints the help text; a run prints a thermo table to the log and writes the final dump
const FAKE = join(work, 'lmp');
writeFileSync(join(work, 'help.txt'), help);
writeFileSync(FAKE, `#!${process.execPath}
const fs = require('fs');
const a = process.argv.slice(2);
if (a.includes('-h')) { process.stdout.write(fs.readFileSync(${JSON.stringify(join(work, 'help.txt'))}, 'utf8')); process.exit(0); }
const input = a.includes('-in') ? fs.readFileSync(a[a.indexOf('-in') + 1], 'utf8') : fs.readFileSync(0, 'utf8');
if (/fail_here/.test(input)) { process.stdout.write('ERROR: Unknown command: fail_here (src/input.cpp:314)\\n'); process.exit(1); }
if (/sleep_here/.test(input)) { setTimeout(() => {}, 60000); return; }
const log = a.includes('-log') ? a[a.indexOf('-log') + 1] : 'log.lammps';
const out = 'LAMMPS (fake)\\n' + input + '   Step PotEng\\n         0 -1.5\\n        10 ' + (process.env.FAKE_PE || '-1.25') + '\\nLoop time of 0.1\\nargv: ' + a.join(' ') + '\\n';
if (log !== 'none') fs.writeFileSync(log, out);
process.stdout.write(out);
fs.writeFileSync('bench_final.dump', 'ITEM: TIMESTEP\\n10\\nITEM: NUMBER OF ATOMS\\n1\\nITEM: BOX BOUNDS pp pp pp\\n0 1\\n0 1\\n0 1\\nITEM: ATOMS id type xu yu zu vx vy vz fx fy fz\\n1 1 0.5 0.5 0.5 0 0 0 0 0 0\\n');
fs.writeFileSync('not_compared.txt', 'x');
`);
chmodSync(FAKE, 0o755);

// a one-case suite next to it
const cases = join(work, 'cases');
mkdirSync(join(cases, 't'), { recursive: true });
writeFileSync(join(cases, 't', 'one.in'), '# bench: a fake case\n# bench-expect: log has Loop time\nthermo_style custom step pe\nrun 10\n');
writeFileSync(join(cases, 't', 'boom.in'), '# bench: fails\nfail_here\n');
writeFileSync(join(cases, 't', 'slow.in'), '# bench: never ends\nsleep_here\n');
const suite = loadSuite(cases);
const serial = variantById('serial') as Variant;

afterAll(() => rmSync(work, { recursive: true, force: true }));

describe('MPI rank check', () => {
  it('catches a launcher that started separate one-rank copies', () => {
    const one = 'Loop time of 0.0320662 on 1 procs for 100 steps with 500 atoms\n99.3% CPU use with 1 MPI tasks x 1 OpenMP threads\n';
    expect(rankMismatch(one, 1)).toBeNull();
    expect(rankMismatch(one + one, 2)).toBe(1);
    // threads count in "on N procs" but are not ranks
    expect(rankMismatch('Loop time of 0.03 on 4 procs for 100 steps with 500 atoms\n98% CPU use with 2 MPI tasks x 2 OpenMP threads\n', 2)).toBeNull();
    // no run yet (or -skiprun): the processor grid of create_box
    expect(rankMismatch('  1 by 1 by 2 MPI processor grid\n', 2)).toBeNull();
    expect(rankMismatch('  1 by 1 by 1 MPI processor grid\n', 4)).toBe(1);
    expect(rankMismatch('no run here\n', 4)).toBeNull();
  });
});

describe('options', () => {
  it('reads builds, launchers, environments and filters', () => {
    const o = parseOptions(['run', '--build', 'cpu=/opt/lmp', '--build', 'gpu=/opt/lmp-gpu', '--mpi', 'cpu=mpirun -np {np}', '--env', 'gpu:CUDA_VISIBLE_DEVICES=1', '--variant', 'serial,mpi2', '--case', 'pair/', '--out', 'r.json']);
    expect(o.command).toBe('run');
    expect(o.builds).toEqual([
      { id: 'cpu', path: '/opt/lmp', launcher: 'mpirun -np {np}', env: {} },
      { id: 'gpu', path: '/opt/lmp-gpu', launcher: null, env: { CUDA_VISIBLE_DEVICES: '1' } },
    ]);
    expect(o).toMatchObject({ variants: ['serial', 'mpi2'], cases: ['pair/'], out: 'r.json', port: 8787, allowCustom: false });
  });

  it('refuses mistakes', () => {
    expect(() => parseOptions(['run', '--mpi', 'x=mpirun'])).toThrow(/no --build x/);
    expect(() => parseOptions(['run', '--build', 'a=/x', '--build', 'a=/y'])).toThrow(/used twice/);
    expect(() => parseOptions(['run', '--build', 'a b=/x'])).toThrow(/letters, digits/);
    expect(() => parseOptions(['run', '--variant', 'turbo'])).toThrow(/unknown variant turbo/);
    expect(() => parseOptions(['run', '--frobnicate'])).toThrow(/unknown option/);
    expect(() => parseOptions(['serve', '--port', '99999'])).toThrow(/--port/);
  });
});

describe('suite fingerprint', () => {
  it('is the same in any order and changes with any case text', () => {
    const a = [{ id: 'a/x', text: '1' }, { id: 'b/y', text: '2' }];
    expect(suiteHash(a)).toBe(suiteHash([...a].reverse()));
    expect(suiteHash(a)).not.toBe(suiteHash([{ id: 'a/x', text: '1 ' }, a[1]]));
    expect(suiteHash(loadSuite(CASES_DIR))).toMatch(/^[0-9a-f]{64}$/);
  });
});

describe('running programs', () => {
  it('passes arguments without a shell', async () => {
    const r = await runProgram([process.execPath, '-e', 'console.log(JSON.stringify(process.argv.slice(1)))', '$(touch pwned)', ';', '*']);
    expect(JSON.parse(r.stdout)).toEqual(['$(touch pwned)', ';', '*']);
    expect(existsSync('pwned')).toBe(false);
  });

  it('reports a program that cannot start and stops one that runs too long', async () => {
    const missing = await runProgram([join(work, 'no-such-binary')]);
    expect(missing.spawnError).toMatch(/ENOENT/);
    const slow = await runProgram([process.execPath, '-e', 'setTimeout(() => {}, 60000)'], { timeoutSec: 0.3 });
    expect(slow.timedOut).toBe(true);
  });

  it('detects a build from its help text', async () => {
    const b = await detectBuild({ id: 'fake', path: FAKE });
    expect(b.caps?.version).toBe('7 Feb 2024');
    expect(b.helpError).toBeNull();
    const bad = await detectBuild({ id: 'none', path: process.execPath, launcher: null, env: {} });
    expect(bad.caps?.ok).toBe(false);
    expect(bad.helpError).toMatch(/no LAMMPS header/);
  });

  it('runs a case in a scratch directory and returns what it wrote', async () => {
    const b = await detectBuild({ id: 'fake', path: FAKE });
    const r = await runCase(suite.find((c) => c.id === 't/one')!, serial, b, { timeoutSec: 30, keep: false });
    expect(r).toMatchObject({ caseId: 't/one', buildId: 'fake', variantId: 'serial', exitCode: 0, error: null });
    // the binary's path is not sent to the page: only its name
    expect(r.argv).toEqual(['lmp', '-in', 'in.bench', '-log', 'log.lammps']);
    expect(r.logs['log.lammps']).toMatch(/write_dump all custom bench_final\.dump/);
    expect(Object.keys(r.files)).toEqual(['bench_final.dump']);
    expect(r.present).toEqual(['bench_final.dump', 'in.bench', 'log.lammps', 'not_compared.txt']);
    expect(r.expectations).toEqual([{ expectation: 'log has "Loop time"', ok: true, detail: 'found' }]);
    const fail = await runCase(suite.find((c) => c.id === 't/boom')!, serial, b, { timeoutSec: 30, keep: false });
    expect(fail).toMatchObject({ exitCode: 1, error: 'Unknown command: fail_here (src/input.cpp:314)' });
  });
});

describe('runner server', () => {
  const token = 'test-token-0123456789abcdef';
  let port = 0;
  let server: ReturnType<typeof createRunnerServer>;

  beforeAll(async () => {
    const b = await detectBuild({ id: 'fake', path: FAKE, launcher: null, env: {} });
    server = createRunnerServer({ builds: [b], suite, token, origins: ['https://example.github.io'], timeoutSec: 30, keep: false, allowCustom: false });
    await new Promise<void>((ok) => server.listen(0, '127.0.0.1', () => ok()));
    port = (server.address() as AddressInfo).port;
  });
  afterAll(() => new Promise<void>((ok) => server.close(() => ok())));

  const call = (method: string, path: string, o: { body?: unknown; raw?: string; headers?: Record<string, string>; auth?: boolean } = {}) =>
    new Promise<{ status: number; headers: Record<string, string | string[] | undefined>; json: any }>((done, fail) => {
      const data = o.raw ?? (o.body === undefined ? undefined : JSON.stringify(o.body));
      const req = request({
        host: '127.0.0.1', port, method, path,
        headers: { Host: `127.0.0.1:${port}`, ...(o.auth === false ? {} : { Authorization: `Bearer ${token}` }), ...(data ? { 'Content-Type': 'application/json' } : {}), ...o.headers },
      }, (res) => {
        let t = '';
        res.on('data', (d) => { t += d; });
        res.on('end', () => done({ status: res.statusCode ?? 0, headers: res.headers, json: t ? JSON.parse(t) : null }));
      });
      req.on('error', fail);
      req.end(data);
    });

  it('answers health without a token, and nothing else', async () => {
    const h = await call('GET', '/v1/health', { auth: false });
    expect(h.json).toEqual({ runner: 'lammps-bench', version: '1.0.0', protocol: PROTOCOL });
    expect((await call('GET', '/v1/info', { auth: false })).status).toBe(401);
    expect((await call('GET', '/v1/info', { headers: { Authorization: 'Bearer wrong-token-0123456789abcd' } })).status).toBe(401);
    expect((await call('GET', '/v1/info', { headers: { Authorization: `Bearer ${token}x` } })).status).toBe(401);
  });

  it('refuses another Host header (DNS rebinding) and another origin', async () => {
    expect((await call('GET', '/v1/health', { headers: { Host: `evil.example:${port}` } })).status).toBe(421);
    const bad = await call('GET', '/v1/info', { headers: { Origin: 'https://evil.example' } });
    expect(bad.status).toBe(403);
    expect(bad.headers['access-control-allow-origin']).toBeUndefined();
    const good = await call('GET', '/v1/info', { headers: { Origin: 'https://example.github.io' } });
    expect(good.status).toBe(200);
    expect(good.headers['access-control-allow-origin']).toBe('https://example.github.io');
    // a local build of the app (vite preview) is allowed
    expect((await call('GET', '/v1/info', { headers: { Origin: 'http://127.0.0.1:4173' } })).status).toBe(200);
    expect((await call('GET', '/v1/info', { headers: { Origin: 'http://192.168.1.5:4173' } })).status).toBe(403);
  });

  it('answers the CORS and Private Network Access preflight for allowed origins', async () => {
    const pre = await call('OPTIONS', '/v1/run', { auth: false, headers: { Origin: 'https://example.github.io', 'Access-Control-Request-Method': 'POST', 'Access-Control-Request-Private-Network': 'true' } });
    expect(pre.status).toBe(204);
    expect(pre.headers['access-control-allow-private-network']).toBe('true');
    expect(pre.headers['access-control-allow-headers']).toMatch(/Authorization/);
  });

  it('lists builds and the suite', async () => {
    const info = (await call('GET', '/v1/info')).json;
    expect(info).toMatchObject({ protocol: PROTOCOL, suiteHash: suiteHash(suite), allowCustom: false, cases: ['t/boom', 't/one', 't/slow'] });
    expect(info.builds[0]).toMatchObject({ id: 'fake', helpError: null });
    expect(info.builds[0].help).toMatch(/7 Feb 2024/);
  });

  it('runs suite cases only, by id', async () => {
    const r = await call('POST', '/v1/run', { body: { caseId: 't/one', buildId: 'fake', variantId: 'serial' } });
    expect(r.status).toBe(200);
    expect(r.json).toMatchObject({ caseId: 't/one', exitCode: 0, error: null });
    expect((await call('POST', '/v1/run', { body: { caseId: '../../etc/passwd', buildId: 'fake', variantId: 'serial' } })).status).toBe(404);
    expect((await call('POST', '/v1/run', { body: { caseId: 't/one', buildId: 'other', variantId: 'serial' } })).status).toBe(404);
    expect((await call('POST', '/v1/run', { body: { caseId: 't/one', buildId: 'fake', variantId: 'turbo' } })).status).toBe(404);
    // the fake build has no MPI launcher, so an MPI variant is a skip with its reason
    const skip = await call('POST', '/v1/run', { body: { caseId: 't/one', buildId: 'fake', variantId: 'mpi2' } });
    expect(skip.status).toBe(409);
    expect(skip.json.skip).toMatch(/no MPI launcher/);
    expect((await call('POST', '/v1/run', { raw: '{not json', headers: { 'Content-Type': 'text/plain' } })).status).toBe(400);
  });

  it('keeps custom inputs off unless the runner was started with --allow-custom-input', async () => {
    const r = await call('POST', '/v1/custom', { body: { input: 'run 1\n', buildId: 'fake', variantId: 'serial' } });
    expect(r.status).toBe(403);
  });

  it('cancels a running case', async () => {
    const running = call('POST', '/v1/run', { body: { caseId: 't/slow', buildId: 'fake', variantId: 'serial' } });
    await new Promise((ok) => setTimeout(ok, 400));
    expect((await call('POST', '/v1/cancel')).json).toEqual({ ok: true });
    const r = await running;
    expect(r.json.exitCode).not.toBe(0);
  });
});

describe('runner server with custom inputs on', () => {
  const token = 'custom-token-0123456789abcdef';
  let port = 0;
  let server: ReturnType<typeof createRunnerServer>;
  beforeAll(async () => {
    const b = await detectBuild({ id: 'fake', path: FAKE, launcher: null, env: {} });
    server = createRunnerServer({ builds: [b], suite, token, origins: [], timeoutSec: 30, keep: false, allowCustom: true });
    await new Promise<void>((ok) => server.listen(0, '127.0.0.1', () => ok()));
    port = (server.address() as AddressInfo).port;
  });
  afterAll(() => new Promise<void>((ok) => server.close(() => ok())));

  const post = (body: unknown) => new Promise<{ status: number; json: any }>((done, fail) => {
    const data = JSON.stringify(body);
    const req = request({ host: '127.0.0.1', port, method: 'POST', path: '/v1/custom', headers: { Host: `localhost:${port}`, Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' } }, (res) => {
      let t = '';
      res.on('data', (d) => { t += d; });
      res.on('end', () => done({ status: res.statusCode ?? 0, json: JSON.parse(t) }));
    });
    req.on('error', fail);
    req.end(data);
  });

  it('runs a screened input and refuses commands that run programs or load code', async () => {
    const ok = await post({ input: 'thermo_style custom step pe\nrun 10\n', buildId: 'fake', variantId: 'serial', files: { 'data.txt': '1 2 3' } });
    expect(ok.status).toBe(200);
    expect(ok.json.present).toContain('data.txt');
    for (const bad of ['shell touch /tmp/x', 'python f source here', 'plugin load evil.so']) {
      const r = await post({ input: `units lj\n${bad}\n`, buildId: 'fake', variantId: 'serial' });
      expect(r.status).toBe(400);
      expect(r.json.error).toMatch(/^refused/);
    }
    for (const name of ['../escape', '/etc/passwd', '.hidden', 'a/b']) {
      expect((await post({ input: 'run 1\n', buildId: 'fake', variantId: 'serial', files: { [name]: 'x' } })).status).toBe(400);
    }
  });
});
