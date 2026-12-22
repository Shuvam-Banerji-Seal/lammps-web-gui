import { CpuForceBackend } from '../src/engine/cpu/forces';
import { buildAtomMap, massOf, type SpecialList } from '../src/engine/atoms';
import { NO_IMAGE } from '../src/engine/gpu/cellSort';
import { excludedPair, type GpuExclusions } from '../src/engine/gpu/exclusions';
import { pairSpecEval, TABLE_LAW, type GpuPairSpec } from '../src/engine/gpu/pairSpec';
import type { ForceBackend, ForceResult, SimState } from '../src/engine/types';

/*
 * A WebGPU backend without a GPU: it answers as gpu/webgpuForces.ts does (kind, forces, energies, the virial tensor, whole
 * steps when asked), with the kernels' laws in fp64 over every pair. A run on it takes the accelerated run loop
 * (run/accel.ts), so what differs from a CPU run comes from that loop and from the computes and fixes on it, not from
 * single precision. Node has no WebGPU; the shaders themselves are checked in a browser.
 */

/** The minimum image as the shaders take it (gpu/cellSort.ts WGSL_BOX_IMAGE). */
const image = (d: number[], L: number[], t: number[]): void => {
  const fz = d[2] / L[2];
  const fy = (d[1] - t[2] * fz) / L[1];
  const fx = (d[0] - t[0] * fy - t[1] * fz) / L[0];
  const kx = Math.round(fx), ky = Math.round(fy), kz = Math.round(fz);
  d[0] -= kx * L[0] + ky * t[0] + kz * t[1];
  d[1] -= ky * L[1] + kz * t[2];
  d[2] -= kz * L[2];
};

export interface StandInOptions {
  /** Takes whole NVE steps (gpu/resident.ts advance, advanceSpec). */
  resident?: boolean;
  /** The largest system it computes (every pair is visited). */
  maxAtoms?: number;
}

type SpecResult = ForceResult & { evdwl: number; ecoul: number };

export class GpuStandIn implements ForceBackend {
  readonly kind = 'webgpu' as const;
  readonly label = 'WebGPU · fp64 stand-in';
  /** Force evaluations so far: 0 after a run means that the run stayed on the CPU path. */
  calls = 0;
  private readonly cpu = new CpuForceBackend();
  readonly canAdvance?: (s: SimState, table: Parameters<ForceBackend['compute']>[1]) => boolean;
  readonly canAdvanceSpec?: (s: SimState, spec: GpuPairSpec) => boolean;
  readonly advance?: (s: SimState, table: Parameters<ForceBackend['compute']>[1], n: number) => Promise<ForceResult>;
  readonly advanceSpec?: (s: SimState, spec: GpuPairSpec, n: number) => Promise<ForceResult>;

  constructor(private readonly opts: StandInOptions = {}) {
    if (!opts.resident) return;
    // webgpuForces.ts canAdvance and canAdvanceSpec: a periodic orthogonal box at least 3 cutoffs wide
    const wide = (s: SimState, cut: number): boolean => s.n > 0 && cut > 0 && !s.box.triclinic
      && [0, 1, 2].every((d) => (d === 2 && s.dimension === 2) || (s.box.periodic[d] && Math.floor((s.box.hi[d] - s.box.lo[d]) / cut) >= 3));
    this.canAdvance = (s, table) => {
      let cut = 0;
      for (const q of table.pairs) if (q) cut = Math.max(cut, q.cutoff);
      return wide(s, cut);
    };
    this.canAdvanceSpec = (s, spec) => spec.law !== TABLE_LAW && wide(s, spec.maxCutoff);
    this.advance = (s, table, n) => this.steps(s, n, async () => this.compute(s, table));
    this.advanceSpec = (s, spec, n) => this.steps(s, n, () => this.computeSpec(s, spec));
  }

  dispose(): void {}

  compute(s: SimState, table: Parameters<ForceBackend['compute']>[1]): ForceResult | Promise<ForceResult> {
    this.calls++;
    return this.cpu.compute(s, table);
  }

  /** n velocity Verlet steps with the positions wrapped into the box, as the whole-step shader takes them. */
  private async steps(s: SimState, n: number, force: () => Promise<ForceResult>): Promise<ForceResult> {
    let r!: ForceResult;
    const kick = (): void => {
      for (let i = 0; i < s.n; i++) {
        const h = 0.5 * s.dt * s.units.ftm2v / massOf(s, i);
        for (let k = 0; k < 3; k++) s.v[3 * i + k] += h * s.f[3 * i + k];
      }
    };
    for (let m = 0; m < n; m++) {
      kick();
      for (let i = 0; i < s.n; i++) {
        for (let k = 0; k < 3; k++) {
          const q = 3 * i + k, L = s.box.hi[k] - s.box.lo[k];
          s.x[q] += s.dt * s.v[q];
          if (k === 2 && s.dimension === 2) continue;
          const w = Math.floor((s.x[q] - s.box.lo[k]) / L);
          s.x[q] -= w * L;
          s.image[q] += w;
        }
      }
      r = await force();
      kick();
    }
    return r;
  }

  async computeSpec(s: SimState, spec: GpuPairSpec, special: SpecialList | null = null, ex: GpuExclusions | null = null): Promise<SpecResult> {
    this.calls++;
    const n = s.n, b = s.box;
    if (n > (this.opts.maxAtoms ?? 4000)) throw new Error('stand-in: too many atoms');
    const L = [0, 1, 2].map((d) => (b.periodic[d] ? b.hi[d] - b.lo[d] : NO_IMAGE));
    const t = b.triclinic ? [...b.tilt] : [0, 0, 0];
    const idx = spec.special && special ? buildAtomMap(s) : null;
    const order = (i: number, j: number): number => {
      if (!idx) return 0;
      for (let e = special!.offset[i]; e < special!.offset[i + 1]; e++) if (idx[special!.partner[e]] === j) return special!.order[e];
      return 0;
    };
    const cut2 = spec.maxCutoff * spec.maxCutoff;
    s.f.fill(0, 0, 3 * n);
    let evdwl = 0, ecoul = 0, virial = 0;
    const vt = [0, 0, 0, 0, 0, 0], d = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        for (let k = 0; k < 3; k++) d[k] = s.x[3 * i + k] - s.x[3 * j + k];
        image(d, L, t);
        if (s.dimension === 2) d[2] = 0;
        const rsq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (rsq > cut2) continue;
        if (ex && excludedPair(ex, s.mask, s.molecule, i, j)) continue;
        const o = order(i, j);
        const flj = o ? spec.special!.lj[o] : 1, fc = o ? spec.special!.coul[o] : 1;
        if (flj === 0 && fc === 0 && spec.gewald === 0) continue;
        const r = pairSpecEval(spec, s.type[i], s.type[j], rsq, spec.charges ? s.q[i] : 0, spec.charges ? s.q[j] : 0, flj, fc);
        const fp = r.fpair;
        evdwl += r.evdwl; ecoul += r.ecoul; virial += fp * rsq;
        vt[0] += fp * d[0] * d[0]; vt[1] += fp * d[1] * d[1]; vt[2] += fp * d[2] * d[2];
        vt[3] += fp * d[0] * d[1]; vt[4] += fp * d[0] * d[2]; vt[5] += fp * d[1] * d[2];
        for (let k = 0; k < 3; k++) { s.f[3 * i + k] += fp * d[k]; s.f[3 * j + k] -= fp * d[k]; }
      }
    }
    return { pe: evdwl + ecoul, virial, evdwl, ecoul, virialTensor: vt };
  }
}
