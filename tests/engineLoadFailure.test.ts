import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { EngineClient } from '../src/engine/client';
import { EngineHost } from '../src/engine/host';
import { asLoadError, EngineLoadError } from '../src/engine/loadFailure';
import { LAZY_GROUPS } from '../src/engine/lazyStyles';
import type { FromEngine, ToEngine } from '../src/engine/protocol';
import type { EngineEvent } from '../src/engine/types';

/** What happens when a file of the engine does not arrive: a new try where one can help, and a clear message otherwise. */

const chromeError = (file: string) => new TypeError(`Failed to fetch dynamically imported module: https://x.github.io/app/assets/${file}`);

describe('asLoadError', () => {
  it('knows the wording of each browser and names the file', () => {
    expect((asLoadError(chromeError('engine-libm-CPngcEnu.js')) as Error).message).toContain('(engine-libm-CPngcEnu.js)');
    expect((asLoadError(new TypeError('error loading dynamically imported module: https://x/assets/engine-exp.js?v=2')) as Error).message).toContain('(engine-exp.js)');
    const safari = asLoadError(new TypeError('Importing a module script failed.'));
    expect(safari).toBeInstanceOf(EngineLoadError);
    expect((safari as Error).message).toMatch(/^A part of the engine could not be loaded\. /);
  });
  it('leaves other errors alone', () => {
    const e = new Error('the box is lost');
    expect(asLoadError(e)).toBe(e);
    expect(asLoadError('text')).toBe('text');
  });
});

describe('the engine side', { timeout: 30_000 }, () => {
  const group = (id: string) => LAZY_GROUPS.find((g) => g.id === id) as { load: () => Promise<unknown> };
  const restore: (() => void)[] = [];
  afterEach(() => { restore.splice(0).forEach((f) => f()); });
  /** The group's file fails `times` times, then loads. */
  const failing = (id: string, times: number) => {
    const g = group(id), load = g.load;
    const spy = vi.fn(() => (times-- > 0 ? Promise.reject(chromeError(`engine-${id}.js`)) : load()));
    g.load = spy;
    restore.push(() => { g.load = load; });
    return spy;
  };
  const run = async (host: EngineHost, sent: FromEngine[], id: number, text: string) => {
    await host.handle({ type: 'exec', id, text, firstLine: 1 });
    return sent.find((m): m is Extract<FromEngine, { type: 'finished' }> => m.type === 'finished' && m.id === id)!;
  };

  it('says why a cell failed before its first command, and does not run the next one without the missing file', async () => {
    const load = failing('gpl_libm', 2);
    const sent: FromEngine[] = [], host = new EngineHost((m) => sent.push(m));
    await host.handle({ type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0 });
    for (const id of [1, 2]) {
      const end = await run(host, sent, id, 'units lj');
      expect(end).toMatchObject({ ok: false, cancelled: false, notLoaded: 'start' });
      expect(end.reason).toContain('(engine-gpl_libm.js)');
    }
    expect(await run(host, sent, 3, 'units lj')).toEqual({ type: 'finished', id: 3, ok: true, cancelled: false });
    expect(load).toHaveBeenCalledTimes(3);
  });

  it('reports a style file that is missing in the middle of a cell once, as the error of its command', async () => {
    failing('gpl_sw', 1);
    const sent: FromEngine[] = [], host = new EngineHost((m) => sent.push(m));
    await host.handle({ type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0 });
    const text = 'units metal\nregion b block 0 9 0 9 0 9\ncreate_box 1 b\npair_style sw';
    const end = await run(host, sent, 1, text);
    expect(end).toEqual({ type: 'finished', id: 1, ok: false, cancelled: false, notLoaded: 'command' });
    const errors = sent.flatMap((m) => (m.type === 'event' && m.event.kind === 'error' ? [m.event] : []));
    expect(errors).toHaveLength(1);
    expect(errors[0]).toMatchObject({ line: 4, command: 'pair_style' });
    expect(errors[0].message).toContain('could not be loaded (engine-gpl_sw.js)');
  });

  it('keeps an ordinary error as it was: one event, no reason', async () => {
    const sent: FromEngine[] = [], host = new EngineHost((m) => sent.push(m));
    await host.handle({ type: 'reset', backend: 'cpu', threads: 1, frameEvery: 0 });
    expect(await run(host, sent, 1, 'bogus 1')).toEqual({ type: 'finished', id: 1, ok: false, cancelled: false });
  });
});

describe('the client', () => {
  class FakeWorker {
    static all: FakeWorker[] = [];
    static get last() { return FakeWorker.all[FakeWorker.all.length - 1]; }
    got: ToEngine[] = [];
    dead = false;
    onmessage: ((e: { data: FromEngine }) => void) | null = null;
    onerror: ((e: { message?: string }) => void) | null = null;
    constructor() { FakeWorker.all.push(this); }
    postMessage(m: ToEngine) { this.got.push(m); }
    terminate() { this.dead = true; }
    say(data: unknown) { this.onmessage?.({ data: data as FromEngine }); }
    kinds() { return this.got.map((m) => (m.type === 'exec' ? `exec ${m.id}` : m.type === 'file' ? `file ${m.name}` : m.type)); }
  }
  beforeEach(() => { FakeWorker.all = []; vi.stubGlobal('Worker', FakeWorker); vi.useFakeTimers(); });
  afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });
  const listen = () => { const events: EngineEvent[] = []; return { events, handlers: { onEvent: (e: EngineEvent) => events.push(e) } }; };
  const errorsOf = (events: EngineEvent[]) => events.flatMap((e) => (e.kind === 'error' ? [e.message] : []));
  const ready = { type: 'ready', backend: 'CPU' };

  it('starts a new worker when the script does not load, with the session, the files and the cell', async () => {
    const client = new EngineClient(), { events, handlers } = listen(), started = vi.fn();
    client.onReady = started;
    const reset = client.reset('auto', 25, 0, true, 2);
    client.addFile('a.data', 'x'); client.addFile('b.data', 'y'); client.removeFile('a.data');
    const cell = client.exec('run 0', 1, handlers);
    FakeWorker.last.onerror!({});
    expect(FakeWorker.last.dead).toBe(true);
    client.addFile('late.data', 'z'); // while no worker runs
    vi.advanceTimersByTime(500);
    expect(FakeWorker.all).toHaveLength(2);
    expect(FakeWorker.last.kinds()).toEqual(['reset', 'file b.data', 'file late.data', 'exec 1']);
    expect(FakeWorker.last.got[0]).toMatchObject({ frameEvery: 25, frameVelocities: true, partitions: 2 });
    FakeWorker.last.say(ready);
    expect(await reset).toMatchObject(ready);
    expect(started).toHaveBeenCalledTimes(1);
    FakeWorker.last.say({ type: 'finished', id: 1, ok: true, cancelled: false });
    expect(await cell).toEqual({ ok: true, cancelled: false });
    expect(events).toEqual([]);
  });

  it('gives up after three workers with a message, and tries again when asked again', async () => {
    const client = new EngineClient(), { events, handlers } = listen();
    const reset = client.reset('auto').catch((e: Error) => e.message);
    const cell = client.exec('run 0', 1, handlers);
    for (const wait of [500, 2000, 0]) { FakeWorker.last.onerror!({}); vi.advanceTimersByTime(wait); }
    expect(FakeWorker.all).toHaveLength(3);
    expect(await reset).toContain('could not be loaded');
    expect(await cell).toEqual({ ok: false, cancelled: false });
    expect(errorsOf(events)).toEqual([expect.stringContaining('could not be loaded')]);
    client.addFile('a.data', 'x'); // a file alone starts nothing
    expect(FakeWorker.all).toHaveLength(3);
    const again = client.exec('run 0', 1, handlers);
    expect(FakeWorker.last.kinds()).toEqual(['reset', 'file a.data', 'exec 2']);
    FakeWorker.last.say({ type: 'finished', id: 2, ok: true, cancelled: false });
    expect((await again).ok).toBe(true);
  });

  it('runs a cell again in a new worker when nothing of it has run yet, and shows the reason in the end', async () => {
    const client = new EngineClient(), { events, handlers } = listen();
    void client.reset('auto'); FakeWorker.last.say(ready);
    const cell = client.exec('units lj', 1, handlers), miss = { type: 'finished', id: 1, ok: false, cancelled: false, reason: 'no libm', notLoaded: 'start' };
    for (const wait of [500, 2000]) { FakeWorker.last.say(miss); expect(events).toEqual([]); vi.advanceTimersByTime(wait); }
    expect(FakeWorker.all).toHaveLength(3);
    FakeWorker.last.say(miss);
    expect(await cell).toEqual({ ok: false, cancelled: false });
    expect(errorsOf(events)).toEqual(['no libm']);
    // the user runs the cell again: the retries start over
    void client.exec('units lj', 1, handlers);
    FakeWorker.last.say({ ...miss, id: 2 });
    vi.advanceTimersByTime(500);
    expect(FakeWorker.all).toHaveLength(4);
  });

  it('keeps the session when a file is missing in the middle of a cell, and replaces the worker at the next reset', async () => {
    const client = new EngineClient(), { events, handlers } = listen(), first = FakeWorker.last;
    void client.reset('auto'); first.say(ready);
    const cell = client.exec('pair_style sw', 1, handlers);
    first.say({ type: 'event', id: 1, event: { kind: 'error', message: 'line 1: missing', line: 1, command: 'pair_style' } });
    first.say({ type: 'finished', id: 1, ok: false, cancelled: false, notLoaded: 'command' });
    expect(await cell).toEqual({ ok: false, cancelled: false });
    expect(errorsOf(events)).toEqual(['line 1: missing']);
    void client.exec('write_data x', 1, handlers);
    expect(FakeWorker.all).toHaveLength(1);
    expect(first.kinds()).toEqual(['reset', 'exec 1', 'exec 2']);
    void client.reset('cpu');
    expect(first.dead).toBe(true);
    expect(FakeWorker.last.kinds()).toEqual(['reset']); // the cell before the reset is stopped, not run after it
  });

  it('stops at once while it waits for a new worker, and starts none after dispose', async () => {
    const client = new EngineClient(), { handlers } = listen();
    const cell = client.exec('run 0', 1, handlers);
    FakeWorker.last.onerror!({});
    client.cancel();
    expect(await cell).toEqual({ ok: false, cancelled: true });
    client.dispose();
    vi.advanceTimersByTime(5000);
    expect(FakeWorker.all).toHaveLength(1);
  });

  it('asks a new worker for the WebGPU file, then takes the CPU and says so; the next reset tries again', async () => {
    const client = new EngineClient(), seen: string[] = [];
    client.onReady = (i) => seen.push(`${i.backend}: ${i.note}`);
    const reset = client.reset('auto'), onCpu = { type: 'ready', backend: 'CPU', note: 'no WebGPU file', notLoaded: 'start' };
    for (const wait of [500, 2000]) { FakeWorker.last.say(onCpu); expect(seen).toEqual([]); vi.advanceTimersByTime(wait); }
    FakeWorker.last.say(onCpu);
    expect(await reset).toMatchObject({ backend: 'CPU' });
    expect(seen).toEqual(['CPU: no WebGPU file']);
    expect(FakeWorker.all).toHaveLength(3);
    void client.reset('auto');
    expect(FakeWorker.all).toHaveLength(4);
    FakeWorker.last.say(onCpu); // the count starts over with the user's reset
    vi.advanceTimersByTime(500);
    expect(FakeWorker.all).toHaveLength(5);
  });

  it('keeps a session that switched to a GPU whose file is missing', async () => {
    const client = new EngineClient();
    void client.reset('cpu'); FakeWorker.last.say(ready);
    const switched = client.setBackend('webgpu');
    FakeWorker.last.say({ ...ready, notLoaded: 'command' });
    await switched;
    vi.advanceTimersByTime(5000);
    expect(FakeWorker.all).toHaveLength(1);
    void client.reset('webgpu');
    expect(FakeWorker.all).toHaveLength(2);
  });

  it('does not start workers for ever when each one is ready and then misses the first cell\'s files', async () => {
    const client = new EngineClient(), { handlers } = listen();
    void client.reset('auto');
    const cell = client.exec('units lj', 1, handlers);
    for (let k = 0; k < 10; k++) {
      FakeWorker.last.say(ready);
      FakeWorker.last.say({ type: 'finished', id: 1, ok: false, cancelled: false, reason: 'no libm', notLoaded: 'start' });
      vi.advanceTimersByTime(3000);
    }
    expect(await cell).toEqual({ ok: false, cancelled: false });
    expect(FakeWorker.all).toHaveLength(3);
  });

  it('passes on that the threads are gone, and gives the next session a new worker', () => {
    const client = new EngineClient(), seen: unknown[] = [];
    client.onReady = (i) => seen.push([i.backend, i.threads, i.note, i.cores]);
    void client.reset('cpu'); FakeWorker.last.say({ type: 'ready', backend: 'CPU 8', threads: 8, cores: 24 });
    FakeWorker.last.say({ type: 'threads', backend: 'CPU 1', threads: 1, note: 'why' });
    expect(seen).toEqual([['CPU 8', 8, undefined, 24], ['CPU 1', 1, 'why', 24]]);
    void client.reset('cpu');
    expect(FakeWorker.all).toHaveLength(2);
  });

  it('leaves a running engine alone when a script error reaches the page', () => {
    const client = new EngineClient();
    void client.reset('auto'); FakeWorker.last.say(ready);
    FakeWorker.last.onerror!({ message: 'odd' });
    vi.advanceTimersByTime(5000);
    expect(FakeWorker.all).toHaveLength(1);
    expect(FakeWorker.last.dead).toBe(false);
  });
});

describe('the service worker', () => {
  const ORIGIN = 'https://x.github.io';
  /** Sends one request through public/coi-sw.js; `answers` are what the network gives, one after the other. */
  const through = async (path: string, answers: (number | 'down')[], init: RequestInit = {}) => {
    const asked: string[] = [], handlers: Record<string, (e: unknown) => void> = {};
    const self = { location: { origin: ORIGIN }, addEventListener: (n: string, f: (e: unknown) => void) => { handlers[n] = f; }, skipWaiting() {}, clients: { claim() {} } };
    const fetch = async (r: Request) => {
      const a = answers[Math.min(asked.length, answers.length - 1)];
      asked.push(r.cache);
      if (a === 'down') throw new TypeError('Failed to fetch');
      return new Response(a === 200 ? 'ok' : null, { status: a });
    };
    vm.runInNewContext(readFileSync('public/coi-sw.js', 'utf8'), { self, fetch, Request, Response, Headers, URL, setTimeout: (f: () => void) => setTimeout(f, 0) });
    let answer!: Promise<Response>;
    handlers.fetch({ request: new Request(new URL(path, ORIGIN), init), respondWith: (p: Promise<Response>) => { answer = p; } });
    return { asked, result: await answer.then((r) => ({ status: r.status, coep: r.headers.get('Cross-Origin-Embedder-Policy') }), (e: Error) => e.message) };
  };

  it('repeats a failed download of the app\'s own scripts, past the cache', async () => {
    const r = await through('/app/assets/engine-libm-CPngcEnu.js', ['down', 503, 200]);
    expect(r).toEqual({ asked: ['default', 'reload', 'reload'], result: { status: 200, coep: 'credentialless' } });
    expect((await through('/app/assets/engine.worker-x.js', [404, 200])).asked).toHaveLength(2);
  });
  it('passes the failure on after the third try', async () => {
    expect(await through('/app/assets/a.js', ['down'])).toMatchObject({ asked: { length: 3 }, result: 'Failed to fetch' });
    expect(await through('/app/assets/a.js', [404])).toMatchObject({ asked: { length: 3 }, result: { status: 404 } });
  });
  it('asks once for everything else', async () => {
    for (const [path, init] of [['/app/videos/tour.mp4', {}], ['/app/', {}], ['https://other.org/assets/a.js', {}], ['/app/assets/a.js', { method: 'POST', body: 'x' }]] as const) {
      expect((await through(path, [503], init)).asked).toHaveLength(1);
    }
    expect((await through('/app/assets/a.js', [200])).asked).toEqual(['default']);
  });
});
