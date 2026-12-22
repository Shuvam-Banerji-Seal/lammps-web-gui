import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { autoPlan, autoThreads, deviceHints, gpuName, usableCores, type DeviceProfile } from '../src/engine/device';
import { LINUX_GPU_OPTIONS } from '../src/engine/gpuOptions';
import { coresFromRates, probeCounts, PROBE_UPTO } from '../src/engine/coreProbe';
import { EngineHost } from '../src/engine/host';
import { Session } from '../src/engine/interpreter';
import type { EngineEvent } from '../src/engine/types';
import type { FromEngine } from '../src/engine/protocol';
import { simulatedPerDay } from '../src/lammps/thermoUnits';

const dev = (over: Partial<DeviceProfile> = {}): DeviceProfile => ({
  cores: 16, memoryGB: 8, workers: true, sharedMemory: true,
  gpu: { kind: 'none', name: '', compatibility: false, maxStorageBufferMB: 0 }, ...over,
});

describe('device profile and Auto', () => {
  it('auto threads: every core up to 4, then one fewer, at most 8, one without Web Workers', () => {
    expect(autoThreads(dev({ cores: 24 }))).toBe(8);
    expect(autoThreads(dev({ cores: 8 }))).toBe(7);
    expect(autoThreads(dev({ cores: 6 }))).toBe(5);
    expect(autoThreads(dev({ cores: 4 }))).toBe(4);
    expect(autoThreads(dev({ cores: 2 }))).toBe(2);
    expect(autoThreads(dev({ cores: 1 }))).toBe(1);
    expect(autoThreads(dev({ cores: 16, workers: false }))).toBe(1);
  });

  it('measured cores lift a low reported count, never lower it', () => {
    expect(usableCores(dev({ cores: 2, measuredCores: 8 }))).toBe(8);
    expect(usableCores(dev({ cores: 4, measuredCores: null }))).toBe(4);
    expect(autoThreads(dev({ cores: 2, measuredCores: 8 }))).toBe(7);
    expect(autoPlan(dev({ cores: 2, measuredCores: 6 })).why).toMatch(/5 CPU threads of 6 cores \(the browser reports 2\)/);
    expect(deviceHints(dev({ cores: 2, measuredCores: 8 })).join(' ')).toMatch(/reports 2 logical cores, but 8 measured cores/);
  });

  it('the core probe counts cores whose workers keep most of the single rate', () => {
    expect(probeCounts(2)).toEqual([3, 4, 6, 8]);
    expect(probeCounts(4)).toEqual([6, 8]);
    expect(probeCounts(PROBE_UPTO)).toEqual([]);
    const even = (n: number, v: number) => Array.from({ length: n }, () => v);
    // 8 real cores behind a reported 2
    expect(coresFromRates(2, 100, new Map([[3, even(3, 98)], [4, even(4, 97)], [6, even(6, 95)], [8, even(8, 90)]]))).toBe(8);
    // 4 cores: 6 workers share them (each about 4/6 of the rate)
    expect(coresFromRates(2, 100, new Map([[3, even(3, 99)], [4, even(4, 96)], [6, even(6, 66)], [8, even(8, 50)]]))).toBe(4);
    // truly 2 cores: 3 workers already share
    expect(coresFromRates(2, 100, new Map([[3, even(3, 67)]]))).toBe(2);
    // one worker starved: a core that is not there
    expect(coresFromRates(2, 100, new Map([[3, [100, 100, 20]]]))).toBe(2);
    expect(coresFromRates(2, 0, new Map())).toBe(2);
  });

  it('names the GPU from a WebGL renderer string', () => {
    expect(gpuName('ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 (0x00002504) Direct3D11 vs_5_0 ps_5_0, D3D11)')).toBe('NVIDIA GeForce RTX 3060');
    expect(gpuName('ANGLE (Intel, Mesa Intel(R) UHD Graphics 620 (KBL GT2), OpenGL 4.6)')).toBe('Mesa Intel(R) UHD Graphics 620 (KBL GT2)');
    expect(gpuName('Apple M2')).toBe('Apple M2');
  });

  it('auto picks a hardware GPU (keeping CPU threads for the rest), else the CPU', () => {
    expect(autoPlan(dev({ gpu: { kind: 'hardware', name: 'nvidia ampere', compatibility: true, maxStorageBufferMB: 2048 } })))
      .toMatchObject({ backend: 'webgpu', threads: 8 });
    const sw = autoPlan(dev({ gpu: { kind: 'software', name: 'google swiftshader', compatibility: false, maxStorageBufferMB: 128 } }));
    expect(sw).toMatchObject({ backend: 'cpu', threads: 8 });
    expect(sw.why).toMatch(/software/);
    expect(autoPlan(dev({ cores: 4 })).why).toMatch(/4 CPU threads of 4 cores; no WebGPU adapter/);
  });

  it('hints name what limits the device', () => {
    expect(deviceHints(dev())).toEqual([]);
    expect(deviceHints(dev({ sharedMemory: false })).join(' ')).toMatch(/not cross-origin isolated/);
    expect(deviceHints(dev({ workers: false, sharedMemory: false })).join(' ')).toMatch(/Web Workers are unavailable/);
    expect(deviceHints(dev({ cores: 2, memoryGB: 2 })).length).toBe(2);
    // a GPU the page sees through WebGL but the engine gets no WebGPU adapter for
    const gpu = deviceHints(dev(), { renderer: 'ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 (0x00002504) Direct3D11 vs_5_0 ps_5_0, D3D11)', webgpu: false }).join(' ');
    expect(gpu).toMatch(/has a GPU \(NVIDIA GeForce RTX 3060\)/);
    expect(gpu).toContain(`google-chrome ${LINUX_GPU_OPTIONS}`);
    // a software rasteriser or a working hardware adapter: no GPU hint
    expect(deviceHints(dev(), { renderer: 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)', webgpu: true })).toEqual([]);
    expect(deviceHints(dev({ gpu: { kind: 'hardware', name: 'nvidia', compatibility: false, maxStorageBufferMB: 2048 } }), { renderer: 'NVIDIA', webgpu: true, linux: true })).toEqual([]);
  });

  it('tells a Linux user how to start Chrome when the page sees only software rendering, or none', () => {
    const swift = 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)';
    // plain Chrome on a server with a GPU: no adapter; with only the chrome://flags pair: the software adapter
    for (const gpu of [dev().gpu, { kind: 'software' as const, name: 'google swiftshader', compatibility: false, maxStorageBufferMB: 1024 }]) {
      for (const renderer of [swift, '']) {
        const h = deviceHints(dev({ gpu }), { renderer, webgpu: true, linux: true }).join(' ');
        expect(h).toContain('If this computer has a GPU, the browser does not show it to the page');
        expect(h).toContain(`google-chrome ${LINUX_GPU_OPTIONS}`);
      }
    }
    // the GPU hint appears once, and only for desktop Linux
    expect(deviceHints(dev(), { renderer: 'ANGLE (NVIDIA Corporation, NVIDIA A100 80GB PCIe/PCIe/SSE2, OpenGL ES 3.2)', webgpu: true, linux: true })).toHaveLength(1);
    expect(deviceHints(dev(), { renderer: '', webgpu: false, linux: false })).toEqual([]);
  });

  it('the host answers reset(auto) with the device profile and the plan it used', async () => {
    const out: FromEngine[] = [];
    const host = new EngineHost((m) => out.push(m));
    await host.handle({ type: 'reset', backend: 'auto', threads: 0, frameEvery: 0 });
    const ready = out.find((m) => m.type === 'ready') as Extract<FromEngine, { type: 'ready' }>;
    expect(ready.device.cores).toBeGreaterThanOrEqual(1);
    expect(ready.auto?.backend).toBe('cpu'); // no WebGPU in the test environment
    expect(ready.kind).toBe('cpu');
    expect(ready.threads).toBeGreaterThanOrEqual(1);
  });
});

describe('run speed for the resource monitor', () => {
  it('a run reports its timestep/units and its speed (perf) at the end', async () => {
    const ev: EngineEvent[] = [];
    await new Session({ emit: (e) => ev.push(e) }).execute(`units real
lattice fcc 5.3
region b block 0 3 0 3 0 3
create_box 1 b
create_atoms 1 box
mass 1 39.95
pair_style lj/cut 8.5
pair_coeff 1 1 0.238 3.405
fix 1 all nve
timestep 2.0
run 20
`);
    const run = ev.find((e) => e.kind === 'run');
    expect(run).toMatchObject({ kind: 'run', from: 0, to: 20, dt: 2, units: 'real' });
    const perf = ev.filter((e) => e.kind === 'perf');
    expect(perf.length).toBeGreaterThanOrEqual(1);
    const last = perf[perf.length - 1] as Extract<EngineEvent, { kind: 'perf' }>;
    expect(last.step).toBe(20);
    expect(last.atoms).toBe(108);
    expect(last.stepsPerSec).toBeGreaterThan(0);
  });

  it('simulated time per day follows the units style', () => {
    expect(simulatedPerDay('real', 1, 1000)).toBe('86.4 ns/day'); // 1 fs x 1000 steps/s x 86400 s
    expect(simulatedPerDay('metal', 0.001, 100)).toBe('8.6 ns/day'); // 1 fs (0.001 ps) x 100 steps/s
    expect(simulatedPerDay('lj', 0.005, 1000)).toBe('4.3e+5 τ/day');
    expect(simulatedPerDay('real', 1, 0)).toBeNull();
  });

  it('scripts/chrome-gpu.sh starts Chrome with the options of the hint', () => {
    const script = readFileSync('scripts/chrome-gpu.sh', 'utf8');
    for (const o of LINUX_GPU_OPTIONS.split(' ')) expect(script).toContain(` ${o} `);
  });
});
