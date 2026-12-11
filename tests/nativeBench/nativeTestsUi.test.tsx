/**
 * The Native Tests screen: it loads the suite, reads a pairing link from the address bar (and removes the token from
 * it), connects to the runner and lists the builds the runner detected; a refused token shows the pairing message.
 * Plain react-dom with act, as the repo's other UI tests; fetch is stubbed, so no runner or LAMMPS is needed.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import NativeTests from '../../src/components/workbench/NativeTests';
import { suiteJson } from '../../native-bench/lib/files.mjs';
import { RUNNER_PROTOCOL } from '../../src/nativeBench/runnerClient';
import { CASES_DIR } from './helpers';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const SUITE = suiteJson(CASES_DIR);
const DEBIAN = readFileSync(join(__dirname, 'fixtures', 'help-debian.txt'), 'utf8');
const TOKEN = 'abcdefghijklmnopqrstuvwx';

let container: HTMLDivElement;
let root: Root;
let calls: { url: string; auth?: string }[];

const stubFetch = (runnerStatus = 200) => {
  calls = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const auth = (init?.headers as Record<string, string> | undefined)?.Authorization;
    calls.push({ url: String(url), auth });
    if (String(url).endsWith('native-bench/suite.json')) return new Response(JSON.stringify(SUITE));
    if (String(url).endsWith('/v1/info')) {
      if (runnerStatus !== 200) return new Response(JSON.stringify({ error: 'no' }), { status: runnerStatus });
      return new Response(JSON.stringify({
        runner: 'lammps-bench', version: '1.0.0', protocol: RUNNER_PROTOCOL, suiteHash: SUITE.hash, allowCustom: false,
        cases: SUITE.cases.map((c: { id: string }) => c.id), variants: ['serial', 'mpi2'],
        builds: [{ id: 'deb', path: 'lmp', launcher: 'mpirun -np {np}', help: DEBIAN, helpError: null }],
      }));
    }
    return new Response('{}', { status: 404 });
  }));
};

const flush = async () => {
  for (let i = 0; i < 4; i++) await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
};

beforeEach(() => {
  sessionStorage.clear();
  container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
  history.replaceState(null, '', '/');
});

describe('Native Tests screen', () => {
  it('loads the suite and offers the connect form and the offline results file', async () => {
    stubFetch();
    await act(async () => { root.render(<NativeTests theme="dark" />); });
    await flush();
    expect(container.textContent).toContain(`${SUITE.cases.length} test inputs`);
    expect(container.textContent).toContain('Load results file');
    expect(calls.some((c) => c.url.includes('/v1/'))).toBe(false);
  });

  it('pairs from the link, removes the token from the address bar and lists the builds', async () => {
    stubFetch();
    history.replaceState(null, '', `/#bench=${encodeURIComponent('http://127.0.0.1:8787')}&token=${TOKEN}`);
    await act(async () => { root.render(<NativeTests theme="dark" />); });
    await flush();
    expect(window.location.hash).toBe('');
    const info = calls.find((c) => c.url === 'http://127.0.0.1:8787/v1/info');
    expect(info?.auth).toBe(`Bearer ${TOKEN}`);
    expect(container.textContent).toContain('Connected to lammps-bench 1.0.0');
    expect(container.textContent).toContain('deb');
    expect(container.textContent).toMatch(/Run \d+ cases/);
  });

  it('ignores a pairing link that points away from this computer', async () => {
    stubFetch();
    history.replaceState(null, '', `/#bench=${encodeURIComponent('http://evil.example:8787')}&token=${TOKEN}`);
    await act(async () => { root.render(<NativeTests theme="dark" />); });
    await flush();
    expect(calls.some((c) => c.url.includes('evil.example'))).toBe(false);
    expect(container.textContent).not.toContain('Connected to');
  });

  it('says when the runner refuses the token', async () => {
    stubFetch(401);
    history.replaceState(null, '', `/#bench=${encodeURIComponent('http://127.0.0.1:8787')}&token=${TOKEN}`);
    await act(async () => { root.render(<NativeTests theme="dark" />); });
    await flush();
    expect(container.textContent).toContain('refused the pairing token');
  });
});
