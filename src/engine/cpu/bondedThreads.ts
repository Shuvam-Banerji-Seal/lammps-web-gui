import { adoptFields, atomChunk, CHUNKS_PER_THREAD, sumForces, type PairWorkerLike } from './pairThreadsCore';
import { newAccum, PairParams, type Accum, type Bonded, type BondedCompute } from '../force/types';
import type { SimState, TopoList } from '../types';
import { BondHarmonic } from '../force/bond/harmonic';
import { BondClass2, BondFene, BondMorse } from '../force/bond/styles';
import { AngleHarmonic } from '../force/angle/harmonic';
import { AngleCharmm, AngleCosine, AngleCosineSquared } from '../force/angle/styles';
import { DihedralCharmm, DihedralCharmmfsw } from '../force/dihedral/charmm';
import { DihedralHarmonic } from '../force/dihedral/harmonic';
import { DihedralMultiHarmonic, DihedralOpls } from '../force/dihedral/styles';
import { ImproperHarmonic } from '../force/improper/harmonic';

/*
 * The bonded terms (bond, angle, dihedral, improper) on the shared-memory pair threads (pairThreads.ts). Loaded on
 * first use by SharedPairThreads.bonded on the engine thread and by the pair worker (pairThreadsCore.ts), so neither
 * first chunk holds it. A style's list is cut into chunks of consecutive terms; every thread, the engine thread too,
 * claims chunks from a shared counter and runs the style's own compute() on a list that holds only that chunk, with
 * its own force array and a fresh energy and virial accumulator per chunk. Once every thread has finished its chunks,
 * the threads sum the force arrays slice by slice into the engine thread's (its own, then each worker's in worker
 * order), which the engine thread adds to the forces; it adds the chunks' energies and virials in chunk order. The
 * per-term arithmetic is the style's own, so the results equal the one-thread ones up to the order of the additions.
 *
 * Only the styles of STYLES run here: each reads nothing but its own list, the owned positions, the copy table of the
 * neighbor build (bonded_util.ts delta), the ID map and its coefficients (the CHARMM dihedrals also the types, the
 * charges and the 1-4 coefficients of the linked pair style), and keeps no state between calls. Everything else runs
 * on the engine thread as before: other styles, per-atom energy, virial or centroid virial, minimum-image placement
 * (no copy table), lists too short or too cheap (MIN_TERMS, WORK), and any call in which a chunk warns (FENE bond too
 * long) or throws, which is then computed again on the engine thread so its warnings and errors come out exactly as there.
 */

/** The styles the threads run, by "kind name"; a style runs here only when it is an instance of exactly this class. */
const STYLES: Record<string, new () => Bonded> = {
  'bond harmonic': BondHarmonic, 'bond fene': BondFene, 'bond morse': BondMorse, 'bond class2': BondClass2,
  'angle harmonic': AngleHarmonic, 'angle charmm': AngleCharmm, 'angle cosine': AngleCosine, 'angle cosine/squared': AngleCosineSquared,
  'dihedral charmm': DihedralCharmm, 'dihedral charmmfsw': DihedralCharmmfsw, 'dihedral harmonic': DihedralHarmonic,
  'dihedral opls': DihedralOpls, 'dihedral multi/harmonic': DihedralMultiHarmonic,
  'improper harmonic': ImproperHarmonic,
};

const LISTS = { bond: 'bonds', angle: 'angles', dihedral: 'dihedrals', improper: 'impropers' } as const;

/**
 * Words of the control array: workers done, failed workers, next unclaimed chunk, workers that are ready, threads (the
 * engine's too) that finished their chunks, next unclaimed slice of the force sum.
 */
const DONE = 0, FAILED = 1, NEXT = 2, READY = 3, FIN = 4, NEXT2 = 5;
/**
 * Fewest terms, per atom of the pair threads' minimum (SharedPairThreads.minAtoms), that run here: a call costs about a
 * millisecond more than its terms (the copies, the messages, the force sum), more than a short list takes on one thread.
 */
const MIN_TERMS = 4;
/**
 * A term's rough cost by kind (one-thread times of the rhodo benchmark: about 50-90 ns per bond, 250 per angle, 700
 * per dihedral or improper). A call runs here only with at least SharedPairThreads.bondedWork of it per owned atom: the
 * copies and the force sum grow with the atoms, so cheaper lists (the bonds of a polymer, a few impropers) gain
 * nothing from the threads (measured: the FENE chain and rhodo's bonds and impropers took longer on four threads).
 */
const WORK = { bond: 1, angle: 3, dihedral: 8, improper: 8 } as const;
/** Doubles of a chunk's result: evdwl ecoul elong ebond eangle edihed eimp, the style's virial, the pair virial. */
const CHUNK = 19;
/** Shared Float64 arrays (F_*) and Int32 arrays (I_*). */
const F_X = 0, F_XA = 1, F_XB = 2, F_Q = 3, F_OUT = 4;
const I_MAP = 0, I_START = 1, I_IMAGE = 2, I_TYPE = 3, I_ATOMS = 4, I_TTYPE = 5;

/** The pair style's part the CHARMM 1-4 terms read (dihedral/charmm.ts PairCuts), as a structured clone carries it. */
interface Pair14 { name: string; inner: number; outer: number; cutCoul: number; coulConstScale: number; p: PairParams }

export type BondedMessage =
  | { type: 'bonded'; op: 'init'; ctl: SharedArrayBuffer }
  /** fs: the force arrays of the workers (this one's is fs[k]) and, last, the engine thread's */
  | { type: 'bonded'; op: 'buffers'; f64: SharedArrayBuffer[]; i32: SharedArrayBuffer[]; fs: SharedArrayBuffer[]; k: number }
  | {
    type: 'bonded'; op: 'run'; key: string; fields: Record<string, unknown>;
    /** the 1-4 pair of a CHARMM dihedral when it changed since the last call (the worker keeps it) */
    pair?: Pair14;
    /** owned atoms, terms, chunks; lengths of the copy positions, built positions (-1: none), ID map, image table */
    n: number; nterms: number; nchunks: number; xaLen: number; xbLen: number; mapLen: number; imgLen: number;
    reach2: number; box: number[]; step: number; qqr2e: number; history: boolean; nbuild: number;
    /** the style has a 1-4 pair (a CHARMM dihedral with a nonzero weight) */
    lj: boolean;
    /** the threads sum the forces (sumSlices); else the engine thread does, after the workers are done */
    sum: boolean;
  };

const accToOut = (a: Accum, v: Float64Array, out: Float64Array, o: number): void => {
  out[o] = a.evdwl; out[o + 1] = a.ecoul; out[o + 2] = a.elong; out[o + 3] = a.ebond; out[o + 4] = a.eangle;
  out[o + 5] = a.edihed; out[o + 6] = a.eimp;
  for (let c = 0; c < 6; c++) { out[o + 7 + c] = v[c]; out[o + 13 + c] = a.virial[c]; }
};

class Warned extends Error {}
const warned = (): never => { throw new Warned(); };

/**
 * Claims chunks of the style's terms until none are left, each computed by the style on a copy of `bc` whose list holds
 * only that chunk; its energies and virial go to out. Returns false after a chunk warned or threw (the other threads
 * then claim no more chunks).
 */
const claimChunks = (ctl: Int32Array, nchunks: number, style: Bonded, bc: BondedCompute, list: TopoList, out: Float64Array): boolean => {
  const name = LISTS[style.kind], w = list.width;
  const topo = { ...bc.s.topo };
  bc.s = { ...bc.s, topo };
  bc.warn = warned;
  try {
    for (;;) {
      const c = Atomics.add(ctl, NEXT, 1);
      if (c >= nchunks) return true;
      const [k0, k1] = atomChunk(list.n, nchunks, c);
      topo[name] = { n: k1 - k0, width: w, type: list.type.subarray(k0, k1), atoms: list.atoms.subarray(k0 * w, k1 * w) };
      bc.acc = newAccum();
      bc.virial = new Float64Array(6);
      style.compute(bc);
      accToOut(bc.acc, bc.virial, out, CHUNK * c);
    }
  } catch {
    Atomics.store(ctl, NEXT, nchunks);
    return false;
  }
};

/**
 * After this thread's chunks: waits until every thread (W workers and the engine) has finished its chunks, then claims
 * slices of [0, len) and sums the workers' force arrays into the engine thread's (fs[W]) there, as sumForces does.
 */
const sumSlices = (ctl: Int32Array, fs: readonly Float64Array[], len: number): void => {
  const W = fs.length - 1, nslices = 4 * (W + 1), sl = Math.ceil(len / nslices);
  Atomics.add(ctl, FIN, 1);
  Atomics.notify(ctl, FIN);
  for (;;) {
    const v = Atomics.load(ctl, FIN);
    if (v > W) break;
    if (Atomics.wait(ctl, FIN, v, 60_000) === 'timed-out') throw new Error('bonded force threads did not answer within 60 s');
  }
  const own = fs[W], parts = fs.slice(0, W);
  for (;;) {
    const c = Atomics.add(ctl, NEXT2, 1);
    if (c >= nslices) return;
    sumForces(own, parts, c * sl, Math.min(len, (c + 1) * sl));
  }
};

const addForces = (f: Float64Array, a: Float64Array, len: number): void => {
  for (let k = 0; k < len; k++) f[k] += a[k];
};

/** A style's fields that the worker's copy takes (the links to the pair style are left out: see Pair14). */
const styleFields = (style: Bonded): Record<string, unknown> => {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(style)) if (typeof v !== 'function' && k !== 'link' && k !== 'ljPair') out[k] = v;
  return out;
};

/** The pair worker's side: builds the style of each call from its fields and claims chunks as the engine does. */
export class BondedWorker {
  private ctl: Int32Array<ArrayBufferLike> = new Int32Array(4);
  private f64: Float64Array[] = [];
  private i32: Int32Array[] = [];
  private fs: Float64Array[] = [];
  private k = 0;
  private pair: Pair14 | null = null;

  handle(m: BondedMessage): void {
    if (m.op === 'init') { this.ctl = new Int32Array(m.ctl); Atomics.add(this.ctl, READY, 1); return; }
    if (m.op === 'buffers') {
      this.f64 = m.f64.map((b) => new Float64Array(b) as Float64Array);
      this.i32 = m.i32.map((b) => new Int32Array(b) as Int32Array);
      this.fs = m.fs.map((b) => new Float64Array(b) as Float64Array);
      this.k = m.k;
      return;
    }
    const ctl = this.ctl, A = this.f64, I = this.i32, f = this.fs[this.k];
    try {
      const style = new STYLES[m.key]();
      style.allocate(m.fields.ntypes as number);
      adoptFields(style as unknown as Record<string, unknown>, m.fields);
      if (m.pair) {
        const p = new PairParams(m.pair.p.ntypes, m.pair.p.names);
        adoptFields(p as unknown as Record<string, unknown>, m.pair.p as unknown as Record<string, unknown>);
        this.pair = { ...m.pair, p };
      }
      if (style instanceof DihedralCharmm) (style as unknown as { ljPair: Pair14 | null }).ljPair = m.lj ? this.pair : null;
      const n = m.n, [lx, ly, lz, xy, xz, yz] = m.box;
      f.fill(0, 0, 3 * n);
      const width = { bond: 2, angle: 3, dihedral: 4, improper: 4 }[style.kind] as TopoList['width'];
      const list: TopoList = { n: m.nterms, width, type: I[I_TTYPE], atoms: I[I_ATOMS] };
      const empty: TopoList = { n: 0, width: 2, type: new Int32Array(0), atoms: new Int32Array(0) };
      const s = {
        n, x: A[F_X].subarray(0, 3 * n), type: I[I_TYPE], q: A[F_Q], step: m.step, units: { qqr2e: m.qqr2e },
        topo: { bonds: empty, angles: empty, dihedrals: empty, impropers: empty },
      } as unknown as SimState;
      const bc: BondedCompute = {
        s, geom: { lx, ly, lz, xy, xz, yz } as BondedCompute['geom'], map: I[I_MAP].subarray(0, m.mapLen), f,
        acc: newAccum(), virial: new Float64Array(6), eatom: null, vatom: null, cvatom: null, pairEatom: null, pairVatom: null,
        copies: {
          start: I[I_START], image: I[I_IMAGE].subarray(0, m.imgLen), x: A[F_XA].subarray(0, m.xaLen),
          built: m.xbLen < 0 ? undefined : A[F_XB].subarray(0, m.xbLen), reach2: m.reach2,
        },
        historyUpdate: m.history, nbuild: m.nbuild,
      };
      if (!claimChunks(ctl, m.nchunks, style, bc, list, A[F_OUT])) Atomics.add(ctl, FAILED, 1);
    } catch {
      Atomics.store(ctl, NEXT, m.nchunks);
      Atomics.add(ctl, FAILED, 1);
    }
    if (m.sum) try { sumSlices(ctl, this.fs, 3 * m.n); } catch { Atomics.add(ctl, FAILED, 1); }
    Atomics.add(ctl, DONE, 1);
    Atomics.notify(ctl, DONE);
  }
}

/** The engine thread's side (SharedPairThreads.bonded). */
export class BondedThreads {
  /** Style evaluations that ran on the threads. */
  calls = 0;
  private readonly ctl = new Int32Array(new SharedArrayBuffer(24));
  private f64: Float64Array[] = [];
  private i32: Int32Array[] = [];
  /** each worker's force array, and last the engine thread's own */
  private fw: Float64Array[] = [];
  /** the built positions the shared copy table was filled from (it changes at each neighbor build only) */
  private builtFor: Float64Array | null | undefined = null;
  private startLen = -1;
  /** the evaluation (the force field's BondedCompute, one per compute) whose positions and map the shared arrays hold */
  private bcFor: BondedCompute | null = null;
  private pairRef: unknown = null;
  private pairVersion = -1;

  constructor(private readonly workers: readonly PairWorkerLike[], private readonly opts: { readonly minAtoms: number; readonly parallelSum: boolean; readonly bondedWork: number }) {
    for (const w of workers) w.postMessage({ type: 'bonded', op: 'init', ctl: this.ctl.buffer as SharedArrayBuffer } satisfies BondedMessage);
  }

  /** Runs style.compute(bc) on the threads; false (nothing done) when this style or call cannot use them. */
  run(style: Bonded, bc: BondedCompute): boolean {
    const W = this.workers.length;
    const key = `${style.kind} ${style.name}`;
    const list = bc.s.topo[LISTS[style.kind]];
    const cp = bc.copies;
    if (W === 0 || !Object.hasOwn(STYLES, key) || style.constructor !== STYLES[key] || list.n < Math.max(1, MIN_TERMS * this.opts.minAtoms)
      || WORK[style.kind] * list.n < this.opts.bondedWork * bc.s.n
      || bc.eatom || bc.vatom || bc.cvatom || bc.pairEatom || bc.pairVatom || !cp?.x || Atomics.load(this.ctl, READY) < W) return false;
    const s = bc.s, n = s.n, w = list.width, nall3 = cp.x.length, xb = cp.built;
    const lj = (style as unknown as { ljPair?: (Pair14 & { version: number }) | null }).ljPair ?? null;
    if (lj && !s.q) return false;
    const nchunks = Math.min(list.n, CHUNKS_PER_THREAD * (W + 1));
    const g = bc.geom;
    const msg: BondedMessage = {
      type: 'bonded', op: 'run', key, fields: styleFields(style), n, nterms: list.n, nchunks, xaLen: nall3, xbLen: xb ? xb.length : -1,
      mapLen: bc.map.length, imgLen: cp.image.length, reach2: cp.reach2 ?? 0, box: [g.lx, g.ly, g.lz, g.xy, g.xz, g.yz],
      step: s.step, qqr2e: s.units.qqr2e, history: !!bc.historyUpdate, nbuild: bc.nbuild ?? 0, lj: lj !== null,
      sum: this.opts.parallelSum,
    };
    if (lj && (lj !== this.pairRef || lj.version !== this.pairVersion)) {
      this.pairRef = lj;
      this.pairVersion = lj.version;
      msg.pair = { name: lj.name, inner: lj.inner, outer: lj.outer, cutCoul: lj.cutCoul, coulConstScale: lj.coulConstScale, p: lj.p };
    }
    // the shared arrays at the sizes of this call (new ones are announced, and the copy table refilled)
    const f64Lens = [3 * n, nall3, xb ? xb.length : 0, lj ? n : 0, CHUNK * nchunks];
    const i32Lens = [bc.map.length, cp.start.length, cp.image.length, lj ? n : 0, w * list.n, list.n];
    if (this.fw.length !== W + 1 || this.fw[0].length < 3 * n || f64Lens.some((l, k) => this.f64[k].length < l) || i32Lens.some((l, k) => this.i32[k].length < l)) {
      const room = (l: number) => Math.max(8, Math.ceil(1.25 * l));
      const grow = <T extends Float64Array | Int32Array>(cur: T[], lens: number[], make: (b: SharedArrayBuffer) => T, bytes: number): T[] =>
        lens.map((l, k) => (cur[k] && cur[k].length >= l ? cur[k] : make(new SharedArrayBuffer(bytes * room(l)))));
      this.f64 = grow(this.f64, f64Lens, (b) => new Float64Array(b), 8);
      this.i32 = grow(this.i32, i32Lens, (b) => new Int32Array(b), 4);
      const fl = Math.max(this.fw[0]?.length ?? 0, room(3 * n));
      this.fw = Array.from({ length: W + 1 }, (_, k) => (this.fw[k]?.length === fl ? this.fw[k] : new Float64Array(new SharedArrayBuffer(8 * fl))));
      const f64 = this.f64.map((a) => a.buffer as SharedArrayBuffer), i32 = this.i32.map((a) => a.buffer as SharedArrayBuffer);
      const fs = this.fw.map((a) => a.buffer as SharedArrayBuffer);
      this.workers.forEach((wk, k) => wk.postMessage({ type: 'bonded', op: 'buffers', f64, i32, fs, k } satisfies BondedMessage));
      this.builtFor = null;
      this.bcFor = null;
    }
    const A = this.f64, I = this.i32;
    // positions, map, types and charges are the same for every style of one evaluation (one BondedCompute)
    if (bc !== this.bcFor) {
      A[F_X].set(s.x.subarray(0, 3 * n));
      A[F_XA].set(cp.x);
      I[I_MAP].set(bc.map);
      this.bcFor = bc;
    }
    if (lj) { I[I_TYPE].set(s.type.subarray(0, n)); A[F_Q].set(s.q.subarray(0, n)); }
    // the copy table changes at a neighbor build only (which makes a new array of built positions)
    if (xb !== this.builtFor || cp.start.length !== this.startLen) {
      if (xb) A[F_XB].set(xb);
      I[I_START].set(cp.start);
      I[I_IMAGE].set(cp.image);
      this.builtFor = xb;
      this.startLen = cp.start.length;
    }
    I[I_ATOMS].set(list.atoms.subarray(0, w * list.n));
    I[I_TTYPE].set(list.type.subarray(0, list.n));
    const ctl = this.ctl;
    Atomics.store(ctl, DONE, 0);
    Atomics.store(ctl, FAILED, 0);
    Atomics.store(ctl, NEXT, 0);
    Atomics.store(ctl, FIN, 0);
    Atomics.store(ctl, NEXT2, 0);
    for (const wk of this.workers) wk.postMessage(msg);
    // the engine thread's chunks: the style itself, on the engine's own arrays, into its own force array
    const own = this.fw[W];
    own.fill(0, 0, 3 * n);
    const ok = claimChunks(ctl, nchunks, style, { ...bc, f: own }, list, A[F_OUT]);
    if (msg.sum) sumSlices(ctl, this.fw, 3 * n);
    for (;;) {
      const done = Atomics.load(ctl, DONE);
      if (done >= W) break;
      if (Atomics.wait(ctl, DONE, done, 60_000) === 'timed-out') throw new Error('bonded force threads did not answer within 60 s');
    }
    if (!ok || Atomics.load(ctl, FAILED) > 0) {
      // the workers' copy of the 1-4 pair may be stale after a failure: send it again with the next call
      this.pairRef = null;
      return false;
    }
    if (!msg.sum) sumForces(own, this.fw.slice(0, W), 0, 3 * n);
    addForces(bc.f, own, 3 * n);
    const acc = bc.acc, vir = bc.virial, out = A[F_OUT];
    for (let c = 0; c < nchunks; c++) {
      const o = CHUNK * c;
      acc.evdwl += out[o]; acc.ecoul += out[o + 1]; acc.elong += out[o + 2]; acc.ebond += out[o + 3]; acc.eangle += out[o + 4];
      acc.edihed += out[o + 5]; acc.eimp += out[o + 6];
      for (let q = 0; q < 6; q++) { vir[q] += out[o + 7 + q]; acc.virial[q] += out[o + 13 + q]; }
    }
    this.calls++;
    return true;
  }
}
