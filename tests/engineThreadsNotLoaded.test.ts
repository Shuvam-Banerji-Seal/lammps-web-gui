import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SharedPairThreads } from '../src/engine/cpu/pairThreads';
import { PairThreadWorker, READY, type PairThreadMessage, type PairThreadReport, type PairWorkerLike } from '../src/engine/cpu/pairThreadsCore';
import { ParallelCpuForceBackend, type ForceWorkerLike } from '../src/engine/cpu/parallel';
import { computeCellRange, type RangeTask } from '../src/engine/cpu/rangeKernel';
import { CpuForceBackend } from '../src/engine/cpu/forces';
import { autoPlan, deviceHints, type DeviceProfile } from '../src/engine/device';
import { EngineHost } from '../src/engine/host';
import { makeLattice, latticePoints } from '../src/engine/lattice';
import { addAtoms, emptyState } from '../src/engine/md';
import { newPairTable, resolvePairs, setPairCoeff } from '../src/engine/pairs';
import { UNIT_SYSTEMS } from '../src/engine/units';
import type { FromEngine } from '../src/engine/protocol';
import type { Pair } from '../src/engine/force/types';

/** A file of the CPU threads or of the WebGPU part that does not load: tried again, then done without and told. */

const missing = (file: string) => new TypeError(`Failed to fetch dynamically imported module: https://x.github.io/app/assets/${file}`);
const gpuFile = vi.hoisted(() => ({ missing: false }));
vi.mock('../src/engine/gpu/webgpuForces', async (original) => {
  const real = await original<typeof import('../src/engine/gpu/webgpuForces')>();
  const orMissing = <A extends unknown[], R>(f: (...a: A) => R) => (...a: A): R => {
    if (gpuFile.missing) throw new TypeError('Failed to fetch dynamically imported module: https://x/assets/engine-webgpuForces-x.js');
    return f(...a);
  };
  return { ...real, webgpuAdapterInfo: orMissing(real.webgpuAdapterInfo), createWebGpuBackend: orMissing(real.createWebGpuBackend) };
});

describe('the shared-memory threads', () => {
  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });

  class Thread implements PairWorkerLike {
    static all: Thread[] = [];
    onmessage: ((ev: MessageEvent) => void) | null = null;
    onerror: ((ev: ErrorEvent) => void) | null = null;
    got: PairThreadMessage[] = [];
    dead = false;
    constructor() { Thread.all.push(this); }
    postMessage(m: unknown) { this.got.push(m as PairThreadMessage); }
    terminate() { this.dead = true; }
    start() { const m = this.got[0]; if (m.type === 'init') Atomics.add(new Int32Array(m.ctl), READY, 1); }
    fail(message?: string) { this.onerror!({ message } as ErrorEvent); }
  }
  beforeEach(() => { Thread.all = []; });
  /** Arrays that a style asks for before the workers have started (Pair.threadKernel). */
  const askArrays = (t: SharedPairThreads) => t.kernelsFor({ name: 'x', threadKernel: () => {} } as unknown as Pair)!.arrays([8], [4]);

  it('replaces a worker that did not load, and gives the new one what was sent meanwhile', () => {
    const threads = new SharedPairThreads(3, () => new Thread()), lost = vi.fn();
    threads.onLost = lost;
    expect(Thread.all).toHaveLength(2);
    Thread.all[0].start();
    askArrays(threads);
    Thread.all[1].fail();
    expect(Thread.all[1].dead).toBe(true);
    vi.advanceTimersByTime(500);
    expect(Thread.all).toHaveLength(3);
    expect(Thread.all[2].got.map((m) => m.type)).toEqual(['init', 'kbuffers']);
    expect(Thread.all[2].got[0]).toMatchObject({ index: 1 });
    expect(Thread.all[2].got[1]).toBe(Thread.all[0].got[1]);
    Thread.all[2].start();
    expect(lost).not.toHaveBeenCalled();
    threads.dispose();
  });

  it('says once that the threads are gone after the third failure, and starts none after dispose', () => {
    const threads = new SharedPairThreads(3, () => new Thread()), lost = vi.fn();
    threads.onLost = lost;
    for (const wait of [500, 2000, 0]) { for (const t of Thread.all.filter((x) => !x.dead)) t.fail(); vi.advanceTimersByTime(wait); }
    expect(Thread.all).toHaveLength(6);
    expect(lost.mock.calls).toEqual([[null]]);
    threads.dispose();
    const again = new SharedPairThreads(2, () => new Thread());
    Thread.all[6].fail();
    again.dispose();
    vi.advanceTimersByTime(5000);
    expect(Thread.all).toHaveLength(7);
  });

  it('leaves a worker alone whose code runs and reports an error', () => {
    const threads = new SharedPairThreads(2, () => new Thread());
    Thread.all[0].fail('RangeError');
    vi.advanceTimersByTime(5000);
    expect(Thread.all).toHaveLength(1);
    threads.dispose();
  });

  it('a worker reports a style whose file is missing, and no other failure', async () => {
    const told: PairThreadReport[] = [], bad = { 'lj/cut': missing('lj_cut.js'), morse: new Error('odd') } as Record<string, Error>;
    const w = new PairThreadWorker((name) => Promise.reject(bad[name]), (r) => told.push(r));
    for (const name of Object.keys(bad)) w.handle({ type: 'pair', name, fields: {} });
    await vi.advanceTimersByTimeAsync(0);
    expect(told).toEqual([{ type: 'not-loaded', what: 'pair style lj/cut' }]);
    const threads = new SharedPairThreads(3, () => new Thread()), lost = vi.fn();
    threads.onLost = lost;
    for (const t of Thread.all) t.onmessage!({ data: told[0] } as MessageEvent);
    expect(lost.mock.calls).toEqual([['pair style lj/cut']]);
    threads.dispose();
  });
});

describe('the threads without shared memory', () => {
  it('computes the ranges of a worker that did not load itself, then tries new workers', async () => {
    let good = false, answered = 0, made = 0;
    const spawn = (): ForceWorkerLike => {
      const works = good; made++;
      const w: ForceWorkerLike = { onmessage: null, onerror: null, terminate() {}, postMessage(msg) {
        const { id, task } = structuredClone(msg) as { id: number; task: RangeTask };
        setTimeout(() => { if (works) { answered++; w.onmessage?.({ data: { id, ...computeCellRange(task) } } as MessageEvent); } else w.onerror?.({} as ErrorEvent); }, 0);
      } };
      return w;
    };
    const lat = makeLattice('fcc', 0.8442, UNIT_SYSTEMS.lj, 3), hi: [number, number, number] = [6 * lat.spacing[0], 6 * lat.spacing[1], 6 * lat.spacing[2]];
    const s = emptyState(UNIT_SYSTEMS.lj, 3, { lo: [0, 0, 0], hi, periodic: [true, true, true] }, 1);
    addAtoms(s, latticePoints(lat, [0, 0, 0], hi, 3).map((v, k) => (v + 0.02 * ((k * 7919) % 13) / 13) % hi[k % 3]), 1);
    s.massByType[1] = 1;
    const t = newPairTable(1, 2.5); setPairCoeff(t, '1', '1', 1, 1); resolvePairs(t);
    const serial = await new CpuForceBackend().compute(s, t), f = Float64Array.from(s.f);
    const backend = new ParallelCpuForceBackend(3, spawn), lost = vi.fn();
    backend.onLost = lost;
    s.f.fill(7);
    expect(await backend.compute(s, t)).toEqual(serial); // on the engine thread: the same bits
    expect(Array.from(s.f)).toEqual(Array.from(f));
    good = true;
    await vi.waitFor(() => expect(made).toBe(4), { timeout: 3000 });
    expect((await backend.compute(s, t)).pe).toBeCloseTo(serial.pe, 8);
    expect(answered).toBeGreaterThan(0);
    expect(lost).not.toHaveBeenCalled();
    backend.dispose();
  });

  it('says so after the third failure', () => {
    vi.useFakeTimers();
    const made: ForceWorkerLike[] = [], lost = vi.fn();
    const backend = new ParallelCpuForceBackend(3, () => { const w: ForceWorkerLike = { onmessage: null, onerror: null, terminate() {}, postMessage() {} }; made.push(w); return w; });
    backend.onLost = lost;
    for (const wait of [500, 2000, 0]) { made[made.length - 1].onerror!({} as ErrorEvent); vi.advanceTimersByTime(wait); }
    expect(made).toHaveLength(6);
    expect(lost).toHaveBeenCalledTimes(1);
    backend.dispose();
    vi.useRealTimers();
  });
});

describe('the host', () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });
  it('tells the page that the threads are gone, once, and nothing about a backend that was replaced', async () => {
    const made: { onerror: ((e: unknown) => void) | null }[] = [];
    vi.stubGlobal('navigator', { hardwareConcurrency: 8 });
    vi.stubGlobal('Worker', class { onerror = null; onmessage = null; constructor() { made.push(this); } postMessage() {} terminate() {} });
    const sent: FromEngine[] = [], host = new EngineHost((m) => sent.push(m));
    await host.handle({ type: 'reset', backend: 'auto', threads: 3, frameEvery: 0 });
    vi.useFakeTimers();
    const failAll = () => { for (const wait of [500, 2000, 0]) { made[made.length - 1].onerror!({}); vi.advanceTimersByTime(wait); } };
    failAll();
    const told = sent.filter((m) => m.type === 'threads');
    expect(told).toHaveLength(1);
    expect(told[0]).toMatchObject({ backend: 'CPU · fp64 · 1 thread', threads: 1, auto: { backend: 'cpu', threads: 1 }, note: expect.stringMatching(/^the engine uses one CPU thread, because/) });
    await host.handle({ type: 'backend', backend: 'cpu', threads: 3 });
    const old = made[made.length - 1];
    await host.handle({ type: 'backend', backend: 'cpu', threads: 1 });
    old.onerror!({});
    vi.advanceTimersByTime(5000);
    expect(sent.filter((m) => m.type === 'threads')).toHaveLength(1);
  });
});

describe('the WebGPU file', { timeout: 30_000 }, () => {
  afterEach(() => { gpuFile.missing = false; vi.unstubAllGlobals(); });
  const device: DeviceProfile = { cores: 8, measuredCores: null, memoryGB: 8, workers: true, sharedMemory: true, gpuNotLoaded: true, gpu: { kind: 'none', name: '', compatibility: false, maxStorageBufferMB: 0 } };

  it('is not taken for a computer without a GPU', () => {
    expect(autoPlan(device).why).toMatch(/the WebGPU part of the engine did not load$/);
    const hints = deviceHints(device, { renderer: 'NVIDIA GeForce RTX 3060', webgpu: true, linux: true }).join(' ');
    expect(hints).toContain('its WebGPU part did not load');
    expect(hints).not.toContain('google-chrome');
  });

  it('gives a new session on the CPU that says why, and keeps a session that switched', async () => {
    vi.stubGlobal('navigator', { gpu: {}, hardwareConcurrency: 8 });
    gpuFile.missing = true;
    const sent: FromEngine[] = [], host = new EngineHost((m) => sent.push(m));
    const last = () => sent.filter((m) => m.type === 'ready').at(-1)!;
    await host.handle({ type: 'reset', backend: 'auto', threads: 1, frameEvery: 0 });
    expect(last()).toMatchObject({ kind: 'cpu', notLoaded: 'start', device: { gpuNotLoaded: true }, note: expect.stringContaining('WebGPU part of the engine could not be loaded') });
    await host.handle({ type: 'backend', backend: 'cpu', threads: 1 });
    expect(last()).not.toHaveProperty('notLoaded');
    await host.handle({ type: 'backend', backend: 'webgpu', threads: 1 });
    expect(last()).toMatchObject({ kind: 'cpu', notLoaded: 'command' });
  });
});
