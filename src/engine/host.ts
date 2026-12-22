import { Session, RunCancelled, SUPPORTED_COMMANDS } from './interpreter';
import { styleNames } from './styles';
import { CpuForceBackend } from './cpu/forces';
import { ParallelCpuForceBackend } from './cpu/parallel';
import { SharedThreadsBackend, SharedPairThreads, sharedThreadsAvailable } from './cpu/pairThreads';
import { probeDevice, autoPlan, autoThreads, usableCores, type AutoPlan, type DeviceProfile } from './device';
import { measureCores } from './coreProbe';
import type { ForceBackend } from './types';
import type { BackendChoice, FromEngine, ToEngine } from './protocol';
import { normalizeFileName } from './fileName';
import { EngineLoadError, isLoadError } from './loadFailure';

/**
 * The engine side of the notebook protocol, independent of where it runs:
 * the Web Worker wraps it, and the client uses it directly on the main
 * thread when Workers are unavailable (tests, locked-down embeds).
 */

const reportedCores = (): number => {
  const n = (globalThis as { navigator?: { hardwareConcurrency?: number } }).navigator?.hardwareConcurrency;
  return n && n > 0 ? n : 1;
};

/**
 * The most threads a backend takes: the usable cores (reported or measured, see device.ts), and never fewer
 * than asked up to MAX_THREADS: the reported count is a hint that privacy settings lower, and a thread
 * more than the cores only shares one, so the user's own choice stands.
 */
const MAX_THREADS = 64;

const GPU_NOT_LOADED = 'the WebGPU part of the engine could not be loaded, so this session runs on the CPU; Reset session loads it again';

const hasWorkers = (): boolean => typeof Worker !== 'undefined';

export class EngineHost {
  private session: Session | null = null;
  private backend: ForceBackend | null = null;
  private current = 0;
  /** The current cell has sent an 'error' event. */
  private errorShown = false;
  private frameEvery = 0;
  private frameVelocities = false;
  /** Files added by the notebook; kept across session resets. */
  private files = new Map<string, string>();
  private device: DeviceProfile | null = null;
  private plan: AutoPlan | undefined;
  private threadsInUse = 1;

  /** The device profile (probed once: the WebGPU adapter request is not free). */
  private async profile(): Promise<DeviceProfile> {
    // the cores are measured where the engine runs (coreProbe.ts), when the browser reports fewer than 8
    this.device ??= await probeDevice(measureCores);
    return this.device;
  }

  constructor(private post: (msg: FromEngine, transfer?: Transferable[]) => void) {}

  /** The reset, backend and exec messages taken so far, one after the other (see handle). */
  private queue: Promise<void> = Promise.resolve();
  /** Cells sent so far, and how many of them the last stop (or reset) covers: those not started yet do not run. */
  private sent = 0;
  private stopped = 0;

  /** Runs `job` once every message before it is done; a failed one does not hold up the next. */
  private inOrder(job: () => Promise<void>): Promise<void> {
    const done = this.queue.then(job);
    this.queue = done.catch(() => {});
    return done;
  }

  /** Stops the running cell and the ones waiting behind it. */
  private stop(): void {
    this.stopped = this.sent;
    this.session?.cancel();
  }

  /**
   * Takes one message. The worker's onmessage does not wait for the message before, and a reset takes a while (the
   * device probe asks for the GPU adapter and may measure the cores), so a cell can arrive before its session exists,
   * and a backend change during a run. Reset, backend and exec therefore run in the order they came. A reset drops the
   * system, so it first stops the cells before it. A stop and the files act at once.
   */
  async handle(msg: ToEngine): Promise<void> {
    if (msg.type === 'reset') {
      this.stop();
      return this.inOrder(() => this.reset(msg.backend, msg.threads, msg.frameEvery, msg.frameVelocities ?? false, msg.partitions ?? 1, msg.partitionOutput ?? false));
    }
    if (msg.type === 'backend') return this.inOrder(() => this.switchBackend(msg.backend, msg.threads));
    if (msg.type === 'cancel') { this.stop(); return; }
    if (msg.type === 'exec') {
      const nth = ++this.sent;
      return this.inOrder(() => this.exec(msg.id, msg.text, msg.firstLine, nth));
    }
    if (msg.type === 'file') {
      const name = normalizeFileName(msg.name);
      if (msg.text === null) { this.files.delete(name); this.session?.removeFile(name); return; }
      this.files.set(name, msg.text);
      this.session?.addFile(name, msg.text);
    }
  }

  private cores(): number {
    return this.device ? usableCores(this.device) : reportedCores();
  }

  private cpuBackend(threads: number): ForceBackend {
    const t = Math.max(1, Math.min(Math.floor(threads) || 1, MAX_THREADS));
    this.threadsInUse = t <= 1 || !hasWorkers() ? 1 : t;
    // threads need (nested) Web Workers; with shared memory (a cross-origin isolated page) the
    // general engine runs its pair term on them, otherwise only plain lj/cut runs threaded
    if (t <= 1 || !hasWorkers()) return new CpuForceBackend();
    const backend = sharedThreadsAvailable() ? new SharedThreadsBackend(t) : new ParallelCpuForceBackend(t);
    this.watchThreads(backend, backend instanceof SharedThreadsBackend ? backend.pairThreads : backend);
    return backend;
  }

  /** The session goes on when a file of the threads does not load, with the same results and more slowly: the notebook shows it. */
  private watchThreads(backend: ForceBackend, threads: { onLost: ((what: string | null) => void) | null }): void {
    threads.onLost = (what) => {
      if (this.backend !== backend) return;
      const all = what === null;
      const slow = !all ? `one CPU thread computes ${what}` : backend.kind === 'cpu' ? 'the engine uses one CPU thread' : 'runs that the GPU cannot take use one CPU thread';
      const note = `${slow}, because the files of the other threads could not be loaded; Reset session loads them again`;
      if (all) this.threadsInUse = 1;
      const label = all && backend.kind === 'cpu' ? 'CPU · fp64 · 1 thread' : backend.label;
      const auto = this.plan && all ? { ...this.plan, threads: 1, why: note } : this.plan;
      this.post({ type: 'threads', backend: label, threads: this.threadsInUse, note, ...(auto ? { auto } : {}) });
    };
  }

  private async makeBackend(choice: BackendChoice, threads: number): Promise<{ backend: ForceBackend; note?: string; gpuMissing?: boolean }> {
    const device = await this.profile();
    this.plan = undefined;
    if (choice === 'auto') {
      this.plan = autoPlan(device);
      choice = this.plan.backend;
      if (threads <= 0) threads = this.plan.threads;
      if (device.gpuNotLoaded) return { backend: this.cpuBackend(threads), note: GPU_NOT_LOADED, gpuMissing: true };
    }
    if (threads <= 0) {
      threads = autoThreads(device);
      this.plan ??= { backend: choice, threads, why: `${threads} CPU thread${threads === 1 ? '' : 's'} of ${usableCores(device)} cores` };
    }
    if (choice === 'webgpu') {
      try {
        // loaded on demand: the WGSL backend is only needed when chosen
        const { createWebGpuBackend, webgpuAdapterKind } = await import('./gpu/webgpuForces');
        const gpu = await createWebGpuBackend();
        if (gpu) return { backend: this.withFallbackThreads(gpu, threads) };
        const kind = await webgpuAdapterKind();
        return {
          backend: this.cpuBackend(threads),
          note: kind === 'software'
            ? 'this browser offers only a software WebGPU adapter (SwiftShader), which is slower than the CPU engine; using the CPU'
            : 'no WebGPU adapter in this browser; using the CPU',
        };
      } catch (e) {
        if (isLoadError(e)) return { backend: this.cpuBackend(threads), note: GPU_NOT_LOADED, gpuMissing: true };
        const why = e instanceof Error ? e.message : String(e);
        return { backend: this.cpuBackend(threads), note: `WebGPU failed to start (${why}); using the CPU` };
      }
    }
    return { backend: this.cpuBackend(threads) };
  }

  /**
   * A GPU backend runs plain lj/cut only (run/accel.ts); every other run takes the general fp64 engine,
   * which used to run on one thread under a GPU backend. With shared memory it now gets the pair threads.
   */
  private withFallbackThreads(gpu: ForceBackend, threads: number): ForceBackend {
    const t = Math.max(1, Math.min(Math.floor(threads) || 1, MAX_THREADS));
    this.threadsInUse = 1;
    if (t <= 1 || !hasWorkers() || !sharedThreadsAvailable()) return gpu;
    const pairThreads = new SharedPairThreads(t);
    this.threadsInUse = t;
    const dispose = gpu.dispose.bind(gpu);
    this.watchThreads(gpu, pairThreads);
    return Object.assign(gpu, { pairThreads, dispose: () => { pairThreads.dispose(); dispose(); } });
  }

  private ready(backend: ForceBackend, note?: string, notLoaded?: 'start' | 'command'): void {
    const webgpuAvailable = typeof navigator !== 'undefined' && 'gpu' in navigator;
    this.post({
      type: 'ready', backend: backend.label, kind: backend.kind, webgpuAvailable, cores: this.cores(), note,
      device: this.device!, auto: this.plan, threads: this.threadsInUse, partitions: this.session?.partitions ?? 1,
      commands: [...SUPPORTED_COMMANDS], styles: styleNames(), ...(notLoaded ? { notLoaded } : {}),
    });
  }

  private async reset(choice: BackendChoice, threads: number, frameEvery: number, frameVelocities = false, partitions = 1, partitionOutput = false): Promise<void> {
    this.backend?.dispose();
    this.frameEvery = frameEvery;
    this.frameVelocities = frameVelocities;
    const { backend, note, gpuMissing } = await this.makeBackend(choice, threads);
    this.backend = backend;
    this.session = new Session({
      emit: (event) => {
        if (event.kind === 'frame') {
          const transfer = [event.x.buffer, event.image.buffer, event.type.buffer, event.id.buffer];
          if (event.v) transfer.push(event.v.buffer);
          if (event.mass) transfer.push(event.mass.buffer);
          if (event.bonds) transfer.push(event.bonds.buffer);
          this.post({ type: 'event', id: this.current, event }, transfer);
        } else {
          if (event.kind === 'error') this.errorShown = true;
          this.post({ type: 'event', id: this.current, event });
        }
      },
      writeFile: (name, text, append, at) => this.post({ type: 'file', id: this.current, name, text, append, ...(at === undefined ? {} : { at }) }),
    }, backend, this.frameEvery, partitions);
    this.session.setFrameVelocities(this.frameVelocities);
    this.session.recordPartitionOutput = partitionOutput;
    for (const [name, text] of this.files) this.session.addFile(name, text);
    this.ready(backend, note, gpuMissing ? 'start' : undefined);
  }

  private async switchBackend(choice: BackendChoice, threads: number): Promise<void> {
    if (!this.session) return this.reset(choice, threads, this.frameEvery, this.frameVelocities);
    const { backend, note, gpuMissing } = await this.makeBackend(choice, threads);
    const old = this.backend;
    this.backend = backend;
    this.session.setBackend(backend);
    old?.dispose();
    this.ready(backend, note, gpuMissing ? 'command' : undefined);
  }

  private async exec(id: number, text: string, firstLine: number, nth: number): Promise<void> {
    this.current = id;
    this.errorShown = false;
    try {
      if (!this.session && nth > this.stopped) await this.reset('auto', 0, 0);
      if (nth <= this.stopped) throw new RunCancelled();
      await this.session!.execute(text, firstLine);
      this.post({ type: 'finished', id, ok: true, cancelled: false });
    } catch (e) {
      const cancelled = e instanceof RunCancelled;
      const notLoaded = e instanceof EngineLoadError ? 'start' : e instanceof Error && e.cause instanceof EngineLoadError ? 'command' : undefined;
      // the session has sent an 'error' event for what went wrong in a command; the rest is told here
      const reason = cancelled || this.errorShown ? undefined : e instanceof Error ? e.message : String(e);
      this.post({ type: 'finished', id, ok: false, cancelled, ...(reason === undefined ? {} : { reason }), ...(notLoaded ? { notLoaded } : {}) });
    }
  }
}
