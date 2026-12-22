/**
 * What this device offers the engine, and the settings "Auto" picks from it.
 *
 * The probe runs where the engine runs (the Web Worker, or the page when Workers are missing), so it
 * reports what the engine can really use: logical cores, memory, Web Workers, shared memory (a
 * cross-origin isolated page, needed for the general engine's pair threads, see cpu/pairThreads.ts)
 * and the WebGPU adapter.
 */
import { LINUX_GPU_OPTIONS } from './gpuOptions';
import { isLoadError } from './loadFailure';
import type { WebGpuAdapterInfo } from './gpu/webgpuForces';

/**
 * The same test as cpu/pairThreads.ts sharedThreadsAvailable, repeated here so that the notebook's
 * resource monitor (which imports this module) does not pull the threaded pair code into the page bundle.
 */
const sharedMemoryAvailable = (): boolean =>
  typeof SharedArrayBuffer !== 'undefined' && typeof Atomics !== 'undefined' && typeof Worker !== 'undefined'
  && (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true
  && typeof (globalThis as { WorkerGlobalScope?: unknown }).WorkerGlobalScope !== 'undefined';

export interface DeviceProfile {
  /** navigator.hardwareConcurrency (at least 1): what the browser reports, which privacy settings can lower. */
  cores: number;
  /**
   * Cores measured by running workers side by side (coreProbe.ts), when the browser reports fewer than 8;
   * null when not measured. Never below `cores`.
   */
  measuredCores?: number | null;
  /** navigator.deviceMemory in GB (Chromium; rounded by the browser), or null. */
  memoryGB: number | null;
  workers: boolean;
  /** SharedArrayBuffer + Atomics in a cross-origin isolated context: every threaded pair style can run. */
  sharedMemory: boolean;
  gpu: WebGpuAdapterInfo;
  /** The engine's WebGPU file did not load, so whether there is a GPU is not known (loadFailure.ts). */
  gpuNotLoaded?: boolean;
}

const nav = (): { hardwareConcurrency?: number; deviceMemory?: number; gpu?: unknown } =>
  (globalThis as { navigator?: { hardwareConcurrency?: number; deviceMemory?: number } }).navigator ?? {};

/** The cores the engine may use: the larger of the reported and the measured count. */
export const usableCores = (d: Pick<DeviceProfile, 'cores' | 'measuredCores'>): number =>
  Math.max(d.cores, d.measuredCores ?? 0);

/** probeDevice without measuring the cores (the page side, and tests). measure adds coreProbe.ts's count. */
export const probeDevice = async (measure?: (reported: number) => Promise<number | null>): Promise<DeviceProfile> => {
  const n = nav();
  const cores = n.hardwareConcurrency && n.hardwareConcurrency > 0 ? n.hardwareConcurrency : 1;
  const measuring = measure && typeof Worker !== 'undefined' ? measure(cores).catch(() => null) : null;
  let gpuNotLoaded = false;
  let gpu: WebGpuAdapterInfo = { kind: 'none', name: '', compatibility: false, maxStorageBufferMB: 0 };
  if (n.gpu) {
    try {
      // loaded on demand, like the WebGPU backend itself
      const { webgpuAdapterInfo } = await import('./gpu/webgpuForces');
      gpu = await webgpuAdapterInfo();
    } catch (e) { gpuNotLoaded = isLoadError(e); /* otherwise no adapter */ }
  }
  const measured = measuring ? await measuring : null;
  return {
    cores,
    measuredCores: measured !== null && measured > cores ? measured : null,
    memoryGB: typeof n.deviceMemory === 'number' && n.deviceMemory > 0 ? n.deviceMemory : null,
    workers: typeof Worker !== 'undefined',
    sharedMemory: sharedMemoryAvailable(),
    gpu,
    ...(gpuNotLoaded ? { gpuNotLoaded } : {}),
  };
};

/**
 * CPU threads for "Auto": every usable core up to 4, then one core fewer (left to the page, the 3D view
 * and the OS), at most 8; 1 without Web Workers.
 * Measured in Chromium (24 logical cores, cross-origin isolated, LJ melt, steps/s at 1/2/4/8/12/16
 * threads): 2048 atoms 373/437/491/499/384/306, 6912 atoms 117/153/149/152/134/119, 16384 atoms
 * 46/60/69/71/71/53, 42592 atoms 18/20/27/28/26/27: throughput peaks at 4-8 threads and falls beyond 8
 * (the threads' synchronisation and the serial force reduction grow with the thread count). On small
 * machines every core helps (4 cores, 2048 atoms: 632/830/901/906 steps/s at 1/2/3/4 threads), and the
 * old rule of half the cores left a 2- or 4-core machine on 1 or 2 threads.
 */
export const autoThreads = (d: Pick<DeviceProfile, 'cores' | 'workers' | 'measuredCores'>): number => {
  if (!d.workers) return 1;
  const c = usableCores(d);
  return Math.max(1, c <= 4 ? c : Math.min(8, c - 1));
};

export interface AutoPlan {
  backend: 'cpu' | 'webgpu';
  threads: number;
  /** One line for the monitor: why this choice. */
  why: string;
}

/** Auto: a hardware GPU when there is one (the CPU threads still run what the GPU path cannot), else the CPU. */
export const autoPlan = (d: DeviceProfile): AutoPlan => {
  const threads = autoThreads(d);
  const cpu = `${threads} CPU thread${threads === 1 ? '' : 's'}`;
  if (d.gpu.kind === 'hardware') {
    return { backend: 'webgpu', threads, why: `hardware GPU${d.gpu.name ? ` (${d.gpu.name})` : ''} for the pair styles of its kernels (the lj/cut, lj/class2, buck, born, morse, soft, yukawa and lj96/cut families with cut or long-range Coulomb, coul/cut, coul/long, lj/charmm/coul/long, table, eam, eam/alloy and eam/fs, sw, sw/mod, tersoff and the TIP4P water styles; bonded terms and kspace on the CPU beside them); ${cpu} for everything else` };
  }
  const gpuNote = d.gpuNotLoaded ? 'the WebGPU part of the engine did not load'
    : d.gpu.kind === 'software'
    ? 'the only WebGPU adapter is a software one (slower than the CPU)'
    : 'no WebGPU adapter';
  const c = usableCores(d);
  return { backend: 'cpu', threads, why: `${cpu} of ${c} core${c === 1 ? '' : 's'}${c > d.cores ? ` (the browser reports ${d.cores})` : ''}; ${gpuNote}` };
};

/** What the page sees of the GPU when the engine has no hardware WebGPU adapter (see pageGpu). */
export interface PageGpu {
  /** The WebGL renderer string, e.g. "ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 ...)", or ''. */
  renderer: string;
  /** navigator.gpu exists on the page. */
  webgpu: boolean;
  /** A desktop Linux browser, where Chrome gives WebGPU the GPU only when it is started with options (LINUX_GPU_OPTIONS). */
  linux?: boolean;
}

/** The page's GPU through WebGL (an OffscreenCanvas, so nothing is added to the document), or null. */
export const pageGpu = (): PageGpu | null => {
  try {
    const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
    const page = { webgpu: typeof navigator !== 'undefined' && 'gpu' in navigator, linux: /Linux/.test(ua) && !/Android/.test(ua) };
    const gl = typeof OffscreenCanvas === 'undefined' ? null : new OffscreenCanvas(1, 1).getContext('webgl');
    if (!gl) return page.linux ? { renderer: '', ...page } : null;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return { renderer, ...page };
  } catch { return null; }
};

/** A software rasteriser, not a GPU. */
const softwareRenderer = (r: string): boolean => /swiftshader|llvmpipe|softpipe|software|microsoft basic/i.test(r);

/** The GPU's name from a WebGL renderer string ("ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 (0x...) Direct3D11 ...)" → the middle part). */
export const gpuName = (renderer: string): string => {
  if (!/^ANGLE \(/.test(renderer)) return renderer.trim();
  const part = renderer.slice(7).split(', ')[1] ?? renderer;
  return part.replace(/\s*\(0x[0-9a-f]+\).*$/i, '').replace(/\s+(Direct3D|OpenGL|Vulkan|Metal)\b.*$/i, '').trim();
};

/** Short hints about what limits this device, for the monitor. */
export const deviceHints = (d: DeviceProfile, page?: PageGpu | null): string[] => {
  const out: string[] = [];
  const c = usableCores(d);
  if (!d.workers) out.push('Web Workers are unavailable: the engine runs on the page thread, on one core.');
  else if (!d.sharedMemory) out.push('The page is not cross-origin isolated, so shared-memory threads are off: only plain lj/cut runs on several threads. Reload the page once (a normal reload, not a hard one) to turn them on.');
  if (c > d.cores) out.push(`The browser reports ${d.cores} logical core${d.cores === 1 ? '' : 's'}, but ${c} measured cores run side by side, so the engine uses up to ${c}.`);
  else if (c <= 2) out.push(`This device reports ${c} logical core${c === 1 ? '' : 's'}: keep systems small (a few thousand atoms).`);
  if (d.memoryGB !== null && d.memoryGB <= 2) out.push(`This device reports about ${d.memoryGB} GB of memory: very large systems may not fit.`);
  if (d.gpu.kind === 'software') out.push('WebGPU is software-only here (SwiftShader); the CPU engine is faster, so Auto uses it.');
  const linuxHow = `start Chrome from a terminal, with no other Chrome window open: google-chrome ${LINUX_GPU_OPTIONS} (this works without a display too, and the GPU needs its Vulkan driver)`;
  if (d.gpuNotLoaded) out.push('Whether the engine can use a GPU here is not known: its WebGPU part did not load. Check the internet connection, then use Reset session.');
  else if (d.gpu.kind !== 'hardware' && page?.renderer && !softwareRenderer(page.renderer)) {
    const name = gpuName(page.renderer);
    out.push(`This computer has a GPU (${name}), but the browser does not offer it to the engine through WebGPU${page.webgpu ? ' (WebGPU is on for the page but gives the engine no hardware adapter)' : ''}, so the engine runs on the CPU. `
      + 'WebGPU is on by default in Chrome and Edge on Windows, macOS and ChromeOS, and in Safari 26. '
      + `On Linux, ${linuxHow}; `
      + 'in Firefox, use version 141 or later on Windows, or set dom.webgpu.enabled in about:config. Check that hardware acceleration is on in the browser settings.');
  } else if (d.gpu.kind !== 'hardware' && page?.linux) {
    // Chrome on Linux draws WebGL in software too until it is started this way, so the page cannot see the GPU
    out.push(`If this computer has a GPU, the browser does not show it to the page. To let the engine use it, ${linuxHow}.`);
  }
  return out;
};
