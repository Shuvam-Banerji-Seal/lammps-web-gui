#!/usr/bin/env node
// @ts-check
/**
 * lammps-bench: the companion runner of the web GUI's Native Test module.
 *
 * A web page cannot start programs on your computer, so this small Node program (no dependencies, Node 18 or newer)
 * runs your native LAMMPS builds for it. You start it yourself, in a terminal, and tell it which binaries it may run.
 *
 *   node native-bench/runner/lammps-bench.mjs serve --build serial=/usr/bin/lmp --build mpi=/opt/lammps/bin/lmp_mpi \
 *        --mpi mpi="mpirun -np {np}"
 *
 * Safety:
 *  - it listens on 127.0.0.1 only and answers only requests whose Host header is the loopback address;
 *  - every request needs the one-time pairing token it prints at start (a new one each start);
 *  - browsers may call it only from the app's own origins (CORS), plus any --origin you add;
 *  - it runs only the builds you registered, and only the inputs of the suite in native-bench/cases on your disk
 *    (the page sends a case id, never a command line); custom inputs need --allow-custom-input, and even then
 *    inputs with shell, python, plugin or similar commands are refused;
 *  - every run happens in a fresh temporary directory that is removed afterwards (--keep to keep it).
 *
 * Offline mode (no browser connection at all): `run` runs the suite and writes a results file that the Native Test
 * module loads. See native-bench/README.md.
 */
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { randomBytes, timingSafeEqual } from 'node:crypto';
import { mkdtempSync, readFileSync, readdirSync, writeFileSync, copyFileSync, rmSync, existsSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname, basename, resolve, isAbsolute } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseHelp, describeAccelerators } from '../lib/help.mjs';
import { readSuiteDir, suiteHash } from '../lib/files.mjs';
import { parseCase, VARIANTS, variantById, planCell, nativeCommand, nativeInput, INPUT_FILE, UNSAFE_COMMANDS, splitArgs } from '../lib/suite.mjs';
import { checkExpectations, parseThermo, firstError } from '../lib/parse.mjs';

export const RUNNER_VERSION = '1.0.0';
export const PROTOCOL = 1;
const HERE = dirname(fileURLToPath(import.meta.url));
const BENCH = resolve(HERE, '..');
const REPO = resolve(BENCH, '..');
const DEFAULT_CASES = join(BENCH, 'cases');
const POTENTIALS = join(REPO, 'third_party', 'lammps', 'potentials');
const DEFAULT_APP = 'https://shuvam-banerji-seal.github.io/lammps-web-gui/';
const DEFAULT_ORIGINS = ['https://shuvam-banerji-seal.github.io'];
/** Largest output file the runner returns (bytes); a larger one is cut and marked. */
const MAX_FILE = 16 * 1024 * 1024;
const MAX_BODY = 4 * 1024 * 1024;

// ---------------------------------------------------------------- suite

/**
 * Every case of the suite: native-bench/cases/<category>/<name>.in, sorted by id.
 * @param {string} dir
 */
export const loadSuite = (dir = DEFAULT_CASES) => readSuiteDir(dir).cases.map((f) => ({ ...parseCase(f.id, f.text), dir: f.dir }));

export { suiteHash };

// ---------------------------------------------------------------- builds

/**
 * @typedef {import('../lib/suite.mjs').BuildSpec & { help?: string; helpError?: string | null; caps?: import('../lib/help.mjs').BuildCapabilities }} Build
 */

/**
 * Runs a program, collecting its output. Never through a shell: argv[0] is the program, the rest its arguments.
 * @param {string[]} argv
 * @param {{ cwd?: string; env?: Record<string, string>; stdin?: string | null; timeoutSec?: number; onSpawn?: (kill: () => void) => void }} o
 * @returns {Promise<{ code: number | null; signal: string | null; stdout: string; stderr: string; timedOut: boolean; seconds: number; spawnError: string | null }>}
 */
export const runProgram = (argv, o = {}) => new Promise((done) => {
  const t0 = Date.now();
  let stdout = '', stderr = '', timedOut = false, cut = false;
  /** @type {import('node:child_process').ChildProcess} */
  let child;
  try {
    child = spawn(argv[0], argv.slice(1), {
      cwd: o.cwd, env: { ...process.env, ...(o.env ?? {}) }, stdio: ['pipe', 'pipe', 'pipe'],
      detached: process.platform !== 'win32', windowsHide: true,
    });
  } catch (e) {
    done({ code: null, signal: null, stdout: '', stderr: '', timedOut: false, seconds: 0, spawnError: e instanceof Error ? e.message : 'the program could not be started' });
    return;
  }
  const kill = () => {
    try {
      if (child.pid && process.platform !== 'win32') process.kill(-child.pid, 'SIGTERM');
      else child.kill('SIGTERM');
    } catch { /* already gone */ }
    setTimeout(() => {
      try {
        if (child.pid && process.platform !== 'win32') process.kill(-child.pid, 'SIGKILL');
        else child.kill('SIGKILL');
      } catch { /* already gone */ }
    }, 3000).unref();
  };
  o.onSpawn?.(kill);
  const timer = o.timeoutSec ? setTimeout(() => { timedOut = true; kill(); }, o.timeoutSec * 1000) : null;
  child.stdout?.on('data', (d) => { if (stdout.length < MAX_FILE) stdout += d; else cut = true; });
  child.stderr?.on('data', (d) => { if (stderr.length < MAX_FILE) stderr += d; });
  child.stdin?.on('error', () => { /* the program did not read its input */ });
  if (o.stdin != null) child.stdin?.end(o.stdin); else child.stdin?.end();
  let spawnError = /** @type {string | null} */ (null);
  child.on('error', (e) => { spawnError = e.message || 'the program could not be started'; });
  child.on('close', (code, signal) => {
    if (timer) clearTimeout(timer);
    if (cut) stdout += '\n[lammps-bench: output cut at 16 MB]\n';
    done({ code, signal, stdout, stderr, timedOut, seconds: (Date.now() - t0) / 1000, spawnError });
  });
});

/**
 * Asks a build for its capabilities ("lmp -h"). A build that needs its MPI launcher even for -h is tried with it.
 * @param {Build} b
 */
export const detectBuild = async (b) => {
  let r = await runProgram([b.path, '-h'], { timeoutSec: 60, env: b.env });
  let text = r.stdout + r.stderr;
  if (!/Massively Parallel Simulator/.test(text) && b.launcher) {
    const launcher = splitArgs(b.launcher.replace(/\{np\}/g, '1'));
    r = await runProgram([...launcher, b.path, '-h'], { timeoutSec: 60, env: b.env });
    text = r.stdout + r.stderr;
  }
  b.help = text;
  b.caps = parseHelp(text);
  b.helpError = b.caps.ok ? null : r.spawnError ?? (r.timedOut ? '"lmp -h" timed out' : `"lmp -h" printed no LAMMPS header (exit ${r.code})`);
  return b;
};

// ---------------------------------------------------------------- one run

/**
 * @typedef {{
 *   caseId: string; buildId: string; variantId: string;
 *   argv: string[]; exitCode: number | null; signal: string | null; timedOut: boolean; seconds: number;
 *   error: string | null; logs: Record<string, string>; screen: string; stderr: string;
 *   files: Record<string, string>; present: string[];
 *   expectations: import('../lib/parse.mjs').ExpectResult[];
 *   after?: { argv: string[]; exitCode: number | null; screen: string; stderr: string } | null;
 * }} RunResult
 */

const readCapped = (/** @type {string} */ p) => {
  const buf = readFileSync(p);
  return buf.length > MAX_FILE ? buf.subarray(0, MAX_FILE).toString('utf8') + '\n[lammps-bench: file cut at 16 MB]\n' : buf.toString('utf8');
};

/**
 * The MPI rank count LAMMPS itself reports, when it differs from what the variant asked for: an MPI launcher from
 * another MPI library starts N independent one-rank copies, which then agree with the serial run and would pass every
 * comparison without testing MPI at all. Read from "with 2 MPI tasks x 1 OpenMP threads" after a run, else from the
 * "1 by 1 by 2 MPI processor grid" of create_box/read_data ("Loop time ... on N procs" counts threads too).
 * @param {string} text
 * @param {number} np
 * @returns {number | null}
 */
export const rankMismatch = (text, np) => {
  const tasks = [...text.matchAll(/ with (\d+) MPI tasks x \d+ OpenMP threads/g)].map((m) => Number(m[1]));
  const grids = [...text.matchAll(/^\s*(\d+) by (\d+) by (\d+) MPI processor grid/gm)].map((m) => Number(m[1]) * Number(m[2]) * Number(m[3]));
  for (const n of tasks.length ? tasks : grids) if (n !== np) return n;
  return null;
};

/**
 * Runs one case on one build in one variant, in a fresh directory.
 * @param {ReturnType<typeof loadSuite>[number]} c
 * @param {import('../lib/suite.mjs').Variant} v
 * @param {Build} b
 * @param {{ timeoutSec: number; keep: boolean; extraFiles?: Record<string, string>; onSpawn?: (kill: () => void) => void }} o
 * @returns {Promise<RunResult>}
 */
export const runCase = async (c, v, b, o) => {
  const dir = mkdtempSync(join(tmpdir(), 'lammps-bench-'));
  const base = { caseId: c.id, buildId: b.id, variantId: v.id };
  try {
    const input = nativeInput(c);
    writeFileSync(join(dir, INPUT_FILE), input);
    for (const f of c.inputs) {
      if (f.includes('..') || isAbsolute(f)) throw new Error(`bad input file name ${f}`);
      mkdirSync(dirname(join(dir, f)), { recursive: true });
      copyFileSync(join(c.dir, f), join(dir, f));
    }
    for (const f of c.potentials) {
      if (f.includes('/') || f.includes('..')) throw new Error(`bad potential file name ${f}`);
      copyFileSync(join(POTENTIALS, f), join(dir, f));
    }
    for (const [f, text] of Object.entries(o.extraFiles ?? {})) writeFileSync(join(dir, f), text);
    const cmd = nativeCommand(c, v, b, /** @type {import('../lib/help.mjs').BuildCapabilities} */ (b.caps));
    const r = await runProgram(cmd.argv, { cwd: dir, env: cmd.env, stdin: cmd.stdin ? input : null, timeoutSec: o.timeoutSec, onSpawn: o.onSpawn });
    /** @type {RunResult['after']} */
    let after = null;
    if (c.nativeAfter && r.code === 0) {
      const argv = [/** @type {string} */ (b.path), ...c.nativeAfter, '-log', 'log.after'];
      const a = await runProgram(argv, { cwd: dir, env: b.env, timeoutSec: o.timeoutSec, onSpawn: o.onSpawn });
      after = { argv: argv.map((s) => s === b.path ? basename(s) : s), exitCode: a.code, screen: a.stdout, stderr: a.stderr };
    }
    const present = readdirSync(dir).sort();
    /** @type {Record<string, string>} */
    const logs = {};
    for (const f of cmd.logFiles) if (present.includes(f)) logs[f] = readCapped(join(dir, f));
    const screen = cmd.screenFile ? (present.includes(cmd.screenFile) ? readCapped(join(dir, cmd.screenFile)) : '') : r.stdout;
    /** @type {Record<string, string>} */
    const files = {};
    for (const f of present) {
      if (f === INPUT_FILE || cmd.logFiles.includes(f)) continue;
      if (c.files.includes(f) || /^bench_.*\.dump$/.test(f)) files[f] = readCapped(join(dir, f));
    }
    const out = { log: cmd.logFiles.length ? logs[cmd.logFiles[0]] ?? null : null, screen, files };
    const expectations = checkExpectations(c.expect, out, present);
    const text = `${screen}\n${Object.values(logs).join('\n')}`;
    let error = r.spawnError ?? (r.timedOut ? `timed out after ${o.timeoutSec} s` : r.code !== 0 ? firstError(text) ?? `exit code ${r.code}${r.signal ? ` (${r.signal})` : ''}` : null);
    const ranks = rankMismatch(text, v.np);
    if (ranks !== null || (error && /Processor partitions do not match/.test(error))) {
      error = `${ranks !== null ? `LAMMPS reported ${ranks} MPI rank(s) per run where the launcher was asked for ${v.np}` : error}. `
        + 'The launcher probably started separate one-rank copies: this lmp is not built with the same MPI as the launcher. '
        + 'Check the MPI line of "lmp -h" and pass the matching mpirun with --mpi.';
    }
    return {
      ...base, argv: cmd.argv.map((s) => (s === b.path ? basename(s) : s)), exitCode: r.code, signal: r.signal, timedOut: r.timedOut,
      seconds: r.seconds, error, logs, screen, stderr: r.stderr, files, present, expectations, after,
    };
  } catch (e) {
    return { ...base, argv: [], exitCode: null, signal: null, timedOut: false, seconds: 0, error: e instanceof Error ? e.message : 'the run could not be set up', logs: {}, screen: '', stderr: '', files: {}, present: [], expectations: [], after: null };
  } finally {
    if (o.keep) process.stderr.write(`kept ${dir}\n`);
    else rmSync(dir, { recursive: true, force: true });
  }
};

// ---------------------------------------------------------------- options

/**
 * @typedef {{
 *   command: string; builds: Build[]; port: number; origins: string[]; timeoutSec: number; keep: boolean;
 *   allowCustom: boolean; out: string | null; cases: string[]; variants: string[]; appUrl: string; casesDir: string;
 *   quiet: boolean;
 * }} Options
 */

/** @param {string[]} argv */
export const parseOptions = (argv) => {
  /** @type {Options} */
  const o = {
    command: 'serve', builds: [], port: 8787, origins: [...DEFAULT_ORIGINS], timeoutSec: 600, keep: false,
    allowCustom: false, out: null, cases: [], variants: [], appUrl: DEFAULT_APP, casesDir: DEFAULT_CASES, quiet: false,
  };
  /** @type {Record<string, string>} */
  const launchers = {};
  /** @type {Record<string, Record<string, string>>} */
  const envs = {};
  let i = 0;
  if (argv[0] && !argv[0].startsWith('-')) o.command = argv[i++];
  const need = (/** @type {string} */ flag) => {
    const v = argv[++i];
    if (v === undefined) throw new Error(`${flag} needs a value`);
    return v;
  };
  for (; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--build' || a === '-b') {
      const v = need(a);
      const eq = v.indexOf('=');
      const id = eq > 0 ? v.slice(0, eq) : `build${o.builds.length + 1}`;
      o.builds.push({ id, path: eq > 0 ? v.slice(eq + 1) : v, launcher: null, env: {} });
    } else if (a === '--mpi') {
      const v = need(a);
      const eq = v.indexOf('=');
      if (eq < 1) throw new Error('--mpi takes id="launcher -np {np}"');
      launchers[v.slice(0, eq)] = v.slice(eq + 1);
    } else if (a === '--env') {
      const v = need(a);
      const m = /^([^:]+):([A-Za-z_][A-Za-z0-9_]*)=(.*)$/.exec(v);
      if (!m) throw new Error('--env takes id:NAME=value');
      (envs[m[1]] ??= {})[m[2]] = m[3];
    } else if (a === '--config') {
      const cfg = JSON.parse(readFileSync(need(a), 'utf8'));
      for (const b of cfg.builds ?? []) {
        if (!b.id || !b.path) throw new Error('config: every build needs id and path');
        o.builds.push({ id: String(b.id), label: b.label, path: String(b.path), launcher: b.launcher ?? null, env: b.env ?? {} });
      }
      if (Array.isArray(cfg.origins)) o.origins.push(...cfg.origins.map(String));
      if (cfg.timeout) o.timeoutSec = Number(cfg.timeout);
    } else if (a === '--port') o.port = Number(need(a));
    else if (a === '--origin') o.origins.push(need(a).replace(/\/$/, ''));
    else if (a === '--timeout') o.timeoutSec = Number(need(a));
    else if (a === '--keep') o.keep = true;
    else if (a === '--allow-custom-input') o.allowCustom = true;
    else if (a === '--out' || a === '-o') o.out = need(a);
    else if (a === '--case') o.cases.push(need(a));
    else if (a === '--variant') o.variants.push(...need(a).split(','));
    else if (a === '--app-url') o.appUrl = need(a);
    else if (a === '--cases-dir') o.casesDir = resolve(need(a));
    else if (a === '--quiet') o.quiet = true;
    else if (a === '--help' || a === '-h') o.command = 'help';
    else throw new Error(`unknown option ${a} (see --help)`);
  }
  for (const b of o.builds) {
    if (launchers[b.id]) b.launcher = launchers[b.id];
    if (envs[b.id]) b.env = { ...(b.env ?? {}), ...envs[b.id] };
    b.path = resolve(b.path);
  }
  for (const id of Object.keys(launchers)) if (!o.builds.some((b) => b.id === id)) throw new Error(`--mpi ${id}: no --build ${id}`);
  const ids = new Set();
  for (const b of o.builds) {
    if (!/^[A-Za-z0-9_.-]+$/.test(b.id)) throw new Error(`build id "${b.id}": use letters, digits, - _ .`);
    if (ids.has(b.id)) throw new Error(`build id "${b.id}" is used twice`);
    ids.add(b.id);
  }
  for (const v of o.variants) if (!variantById(v)) throw new Error(`unknown variant ${v} (${VARIANTS.map((x) => x.id).join(', ')})`);
  if (!Number.isInteger(o.port) || o.port < 0 || o.port > 65535) throw new Error('--port must be 0..65535');
  return o;
};

const USAGE = `lammps-bench ${RUNNER_VERSION}: runs your native LAMMPS builds for the web GUI's Native Test module

Usage:
  node native-bench/runner/lammps-bench.mjs serve  [build options] [--port 8787] [--origin URL] [--allow-custom-input]
  node native-bench/runner/lammps-bench.mjs run    [build options] --out results.json [--case PATTERN] [--variant a,b]
  node native-bench/runner/lammps-bench.mjs detect [build options]
  node native-bench/runner/lammps-bench.mjs list

Build options (repeat for every build):
  --build ID=PATH            a LAMMPS binary, e.g. --build serial=/usr/bin/lmp --build gpu=$HOME/lammps/build-gpu/lmp
  --mpi ID="LAUNCHER"        the MPI launcher of build ID, with {np} for the rank count, e.g. --mpi mpi="mpirun -np {np}"
  --env ID:NAME=VALUE        an environment variable for build ID (e.g. --env gpu:CUDA_VISIBLE_DEVICES=0)
  --config FILE.json         {"builds":[{"id":"mpi","path":"...","launcher":"mpirun -np {np}","env":{}}],"origins":[],"timeout":600}

Other options:
  --timeout SEC              per-run limit (default 600)
  --keep                     keep every run directory (printed on stderr)
  --app-url URL              where the pairing link points (default ${DEFAULT_APP})
  --origin URL               another web origin allowed to call the runner (e.g. http://127.0.0.1:4173 for a local build)
  --case PATTERN             only cases whose id contains PATTERN (repeatable)
  --variant a,b              only these variants (${VARIANTS.map((v) => v.id).join(', ')})
`;

// ---------------------------------------------------------------- planning

/**
 * Every (case, build, variant) the options select, with the plan for each.
 * @param {ReturnType<typeof loadSuite>} suite
 * @param {Build[]} builds
 * @param {Options} o
 */
export const planAll = (suite, builds, o) => {
  const cases = suite.filter((c) => !o.cases.length || o.cases.some((p) => c.id.includes(p)));
  const variants = VARIANTS.filter((v) => !o.variants.length || o.variants.includes(v.id));
  const cells = [];
  for (const c of cases) for (const b of builds) for (const v of variants) {
    cells.push({ c, b, v, plan: planCell(c, v, b, /** @type {import('../lib/help.mjs').BuildCapabilities} */ (b.caps)) });
  }
  return cells;
};

const publicBuild = (/** @type {Build} */ b) => ({ id: b.id, label: b.label ?? b.id, path: b.path, launcher: b.launcher ?? null, help: b.help ?? '', helpError: b.helpError ?? null });

// ---------------------------------------------------------------- serve

/**
 * The HTTP server. Exported for the tests; `serve` starts it on 127.0.0.1.
 * @param {{ builds: Build[]; suite: ReturnType<typeof loadSuite>; token: string; origins: string[]; timeoutSec: number; keep: boolean; allowCustom: boolean; log?: (s: string) => void }} s
 */
export const createRunnerServer = (s) => {
  const hash = suiteHash(s.suite);
  const tokenBuf = Buffer.from(s.token);
  /** @type {Promise<unknown>} */
  let queue = Promise.resolve();
  /** @type {(() => void) | null} */
  let killCurrent = null;
  let cancelled = 0;

  const originAllowed = (/** @type {string | undefined} */ origin) => {
    if (!origin) return true; // not a browser (curl, scripts)
    if (s.origins.includes(origin)) return true;
    // a local build of the app (vite preview or the dev server) on the same machine
    return /^http:\/\/(127\.0\.0\.1|localhost|\[::1\]):\d+$/.test(origin);
  };
  const hostAllowed = (/** @type {string | undefined} */ host, /** @type {number} */ port) =>
    !!host && [`127.0.0.1:${port}`, `localhost:${port}`, `[::1]:${port}`].includes(host);
  const authorised = (/** @type {string | undefined} */ h) => {
    const m = /^Bearer\s+(\S+)$/.exec(h ?? '');
    if (!m) return false;
    const got = Buffer.from(m[1]);
    return got.length === tokenBuf.length && timingSafeEqual(got, tokenBuf);
  };

  const server = createServer((req, res) => {
    const addr = server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;
    const origin = req.headers.origin;
    /** @param {number} status @param {unknown} body */
    const send = (status, body) => {
      const headers = /** @type {Record<string, string>} */ ({ 'Content-Type': 'application/json', 'Cache-Control': 'no-store', Vary: 'Origin' });
      if (origin && originAllowed(origin)) headers['Access-Control-Allow-Origin'] = origin;
      res.writeHead(status, headers);
      res.end(JSON.stringify(body));
    };
    if (!hostAllowed(req.headers.host, port)) { send(421, { error: 'wrong Host header (the runner answers only on 127.0.0.1)' }); return; }
    if (!originAllowed(origin)) { send(403, { error: `origin ${origin} is not allowed (add it with --origin)` }); return; }
    if (req.method === 'OPTIONS') {
      /** @type {Record<string, string>} */
      const headers = {
        'Access-Control-Allow-Origin': origin ?? '*', 'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Authorization, Content-Type', 'Access-Control-Max-Age': '600', Vary: 'Origin',
      };
      // Private Network Access: a public https page may reach a loopback server only when the server says so
      if (req.headers['access-control-request-private-network'] === 'true') headers['Access-Control-Allow-Private-Network'] = 'true';
      res.writeHead(204, headers);
      res.end();
      return;
    }
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    if (req.method === 'GET' && url.pathname === '/v1/health') { send(200, { runner: 'lammps-bench', version: RUNNER_VERSION, protocol: PROTOCOL }); return; }
    if (!authorised(req.headers.authorization)) { send(401, { error: 'missing or wrong pairing token' }); return; }

    if (req.method === 'GET' && url.pathname === '/v1/info') {
      send(200, {
        runner: 'lammps-bench', version: RUNNER_VERSION, protocol: PROTOCOL, suiteHash: hash, allowCustom: s.allowCustom,
        cases: s.suite.map((c) => c.id), variants: VARIANTS.map((v) => v.id), builds: s.builds.map(publicBuild),
      });
      return;
    }
    if (req.method === 'POST' && url.pathname === '/v1/cancel') {
      cancelled++;
      killCurrent?.();
      send(200, { ok: true });
      return;
    }
    if (req.method === 'POST' && (url.pathname === '/v1/run' || url.pathname === '/v1/custom')) {
      let size = 0;
      /** @type {Buffer[]} */
      const chunks = [];
      req.on('data', (d) => { size += d.length; if (size <= MAX_BODY) chunks.push(d); });
      req.on('end', () => {
        if (size > MAX_BODY) { send(413, { error: 'request too large' }); return; }
        /** @type {any} */
        let body;
        try { body = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { send(400, { error: 'body is not JSON' }); return; }
        const b = s.builds.find((x) => x.id === body.buildId);
        const v = variantById(String(body.variantId));
        if (!b) { send(404, { error: `no build ${body.buildId}` }); return; }
        if (!v) { send(404, { error: `no variant ${body.variantId}` }); return; }
        /** @type {ReturnType<typeof loadSuite>[number] | undefined} */
        let c;
        /** @type {Record<string, string>} */
        let extraFiles = {};
        if (url.pathname === '/v1/run') {
          c = s.suite.find((x) => x.id === body.caseId);
          if (!c) { send(404, { error: `no case ${body.caseId}` }); return; }
        } else {
          if (!s.allowCustom) { send(403, { error: 'custom inputs are off (start the runner with --allow-custom-input)' }); return; }
          const input = String(body.input ?? '');
          const bad = UNSAFE_COMMANDS.exec(input);
          if (bad) { send(400, { error: `refused: the input uses "${bad[0].trim()}", which runs programs or loads code` }); return; }
          extraFiles = {};
          for (const [name, text] of Object.entries(body.files ?? {})) {
            if (!/^[A-Za-z0-9_.-]+$/.test(name) || name.startsWith('.')) { send(400, { error: `bad file name ${name}` }); return; }
            extraFiles[name] = String(text);
          }
          try { c = { ...parseCase('custom/input', input), dir: tmpdir(), inputs: [], potentials: [] }; } catch (e) { send(400, { error: String(/** @type {Error} */ (e).message) }); return; }
        }
        const plan = planCell(c, v, b, /** @type {import('../lib/help.mjs').BuildCapabilities} */ (b.caps));
        if (!plan.run) { send(409, { error: `skipped: ${plan.reason}`, skip: plan.reason }); return; }
        const mark = cancelled;
        const job = queue.then(async () => {
          if (cancelled !== mark) return { ...emptyResult(c, b, v), error: 'cancelled' };
          s.log?.(`run ${c.id} on ${b.id} (${v.id})`);
          const r = await runCase(c, v, b, { timeoutSec: s.timeoutSec, keep: s.keep, extraFiles, onSpawn: (k) => { killCurrent = k; } });
          killCurrent = null;
          return r;
        });
        queue = job.catch(() => undefined);
        job.then((r) => send(200, r), (e) => {
          // the details stay on this computer's console; the page gets a fixed message, not the error or its stack
          console.error('lammps-bench: run failed:', e);
          send(500, { error: 'the runner failed to run this case; its terminal shows why' });
        });
      });
      return;
    }
    send(404, { error: 'not found' });
  });
  return server;
};

const emptyResult = (/** @type {{ id: string }} */ c, /** @type {Build} */ b, /** @type {{ id: string }} */ v) => ({
  caseId: c.id, buildId: b.id, variantId: v.id, argv: [], exitCode: null, signal: null, timedOut: false, seconds: 0,
  error: null, logs: {}, screen: '', stderr: '', files: {}, present: [], expectations: [], after: null,
});

// ---------------------------------------------------------------- main

const printBuild = (/** @type {Build} */ b) => {
  const c = /** @type {import('../lib/help.mjs').BuildCapabilities} */ (b.caps);
  if (!c.ok) { console.log(`  ${b.id}: ${b.path}\n    NOT USABLE: ${b.helpError}`); return; }
  console.log(`  ${b.id}: ${b.path}`);
  console.log(`    LAMMPS ${c.version}${c.update ? ` (${c.update})` : ''}; MPI: ${c.mpi.stub ? 'none (STUBS)' : c.mpi.library ?? 'unknown'}${b.launcher ? `; launcher "${b.launcher}"` : ''}`);
  console.log(`    accelerators: ${describeAccelerators(c).join(', ') || 'none'}`);
  console.log(`    ${c.packages.length} packages: ${c.packages.join(' ')}`);
};

const main = async () => {
  /** @type {Options} */
  let o;
  try { o = parseOptions(process.argv.slice(2)); } catch (e) { console.error(`lammps-bench: ${/** @type {Error} */ (e).message}`); process.exit(2); }
  if (o.command === 'help') { console.log(USAGE); return; }
  const suite = loadSuite(o.casesDir);
  if (o.command === 'list') {
    for (const c of suite) console.log(`${c.id.padEnd(40)} ${c.title}`);
    console.log(`\n${suite.length} cases; variants: ${VARIANTS.map((v) => v.id).join(', ')}; suite ${suiteHash(suite).slice(0, 12)}`);
    return;
  }
  if (!['serve', 'run', 'detect'].includes(o.command)) { console.error(`lammps-bench: unknown command ${o.command}\n\n${USAGE}`); process.exit(2); }
  if (!o.builds.length) { console.error('lammps-bench: register at least one build: --build ID=/path/to/lmp (see --help)'); process.exit(2); }
  for (const b of o.builds) if (!existsSync(b.path)) { console.error(`lammps-bench: ${b.id}: ${b.path} does not exist`); process.exit(2); }
  console.log('Detecting builds ("lmp -h")...');
  await Promise.all(o.builds.map(detectBuild));
  o.builds.forEach(printBuild);
  if (o.command === 'detect') return;

  if (o.command === 'run') {
    if (!o.out) { console.error('lammps-bench run: --out results.json is required'); process.exit(2); }
    const cells = planAll(suite, o.builds, o);
    /** @type {RunResult[]} */
    const runs = [];
    const todo = cells.filter((x) => x.plan.run);
    console.log(`\n${todo.length} runs (${cells.length - todo.length} skipped by plan)`);
    // the file is rewritten after every run, so a long suite that is stopped keeps what it finished
    const save = () => writeFileSync(/** @type {string} */ (o.out), JSON.stringify({
      format: 'lammps-bench-results', protocol: PROTOCOL, runner: RUNNER_VERSION, created: new Date().toISOString(),
      suiteHash: suiteHash(suite), builds: o.builds.map(publicBuild), runs,
      skipped: cells.filter((x) => !x.plan.run).map((x) => ({ caseId: x.c.id, buildId: x.b.id, variantId: x.v.id, reason: /** @type {{reason: string}} */ (x.plan).reason })),
    }));
    save();
    let n = 0;
    for (const x of todo) {
      n++;
      const r = await runCase(x.c, x.v, x.b, { timeoutSec: o.timeoutSec, keep: o.keep });
      const rows = parseThermo(Object.values(r.logs)[0] ?? r.screen, x.c.thermoKeywords).length;
      if (!o.quiet || r.error) console.log(`[${n}/${todo.length}] ${x.c.id} ${x.b.id}/${x.v.id}: ${r.error ? `ERROR ${r.error}` : `ok, ${rows} thermo rows, ${r.seconds.toFixed(1)} s`}`);
      runs.push(r);
      save();
    }
    console.log(`\nWrote ${o.out}. Load it in the web GUI: Native Tests > Load results file.`);
    return;
  }

  // serve
  const token = randomBytes(24).toString('base64url');
  const server = createRunnerServer({ builds: o.builds, suite, token, origins: o.origins, timeoutSec: o.timeoutSec, keep: o.keep, allowCustom: o.allowCustom, log: o.quiet ? undefined : (s) => console.log(s) });
  server.on('error', (e) => { console.error(`lammps-bench: ${e.message}`); process.exit(1); });
  server.listen(o.port, '127.0.0.1', () => {
    const addr = server.address();
    const port = typeof addr === 'object' && addr ? addr.port : o.port;
    const endpoint = `http://127.0.0.1:${port}`;
    console.log(`\nlammps-bench ${RUNNER_VERSION} listening on ${endpoint} (this computer only), suite ${suite.length} cases`);
    if (o.allowCustom) console.log('WARNING: custom inputs are ON. Any page you pair can run its own LAMMPS input here (shell/python/plugin are refused, but an input can still read and write files your account can reach).');
    console.log('\nOpen this link to pair the web GUI (the token is in the #fragment, which never leaves your browser):');
    console.log(`  ${o.appUrl}#bench=${encodeURIComponent(endpoint)}&token=${token}`);
    console.log(`\nor paste into Native Tests > Connect:\n  address ${endpoint}\n  token   ${token}\n\nStop with Ctrl+C.`);
  });
};

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((e) => { console.error(e); process.exit(1); });
}
