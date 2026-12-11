import { Pair, StyleError, type PairCompute } from '../types';
import { NEIGHMASK } from '../../neighbor';
import { rowFilter } from '../rowFilter';

/*
 * The two loops of pair eam, eam/alloy and eam/fs on a shared table grid (eam.ts), kept apart from the potential files
 * and splines so the pair worker (cpu/threadedPairs.ts) holds only these loops. As native LAMMPS does
 * (src/MANYBODY/pair_eam.cpp compute at b332f28): one table index per pair, p = r rdr + 1, m = (int) p clamped to
 * nr - 1, p -= m clamped to 1, and the seven coefficients of the interval (eam.ts Spline.coef: the derivative's
 * 3 c3/dr, 2 c2/dr and s/dr, then c3, c2, s and y).
 */

/** A table as the loops read it (eam.ts Spline). */
export interface EAMKernelSpline { readonly n: number; readonly rdx: number; readonly coef: Float64Array }

/**
 * The density and r*phi tables by type pair (index i * (ntypes + 1) + j), the squared cutoffs and fix adapt's scale
 * factors (native PairEAM::extract "scale").
 */
export interface EAMKernelTables {
  readonly ntypes: number;
  readonly cutsq: Float64Array;
  readonly scale: Float64Array;
  readonly rhoTab: readonly (EAMKernelSpline | null)[];
  readonly gTab: readonly (EAMKernelSpline | null)[];
}

/**
 * The grid of the density and r*phi tables (eam.ts puts every table of a style on one grid, as native does), or null when
 * the style has no tables (types without a table pair, e.g. NULL elements under pair hybrid, have no list entries).
 */
export const eamGrid = (t: EAMKernelTables): { nr: number; rdr: number } | null => {
  for (const sp of t.rhoTab) if (sp) return { nr: sp.n, rdr: sp.rdx };
  return null;
};

/**
 * A set of tables (rhoTab or gTab) laid end to end in one array, with the start of each type pair's table: the same
 * coefficients, read by the loops from one typed array instead of a different one per pair (a load and its checks on
 * every pair). Kept per set while the set holds the same tables (eam.ts makes a table's coefficients once).
 */
interface FlatTables { readonly tabs: (Float64Array | null)[]; readonly c: Float64Array; readonly off: Int32Array }
const flatCache = new WeakMap<readonly (EAMKernelSpline | null)[], FlatTables>();
const flat = (set: readonly (EAMKernelSpline | null)[]): FlatTables => {
  const held = flatCache.get(set);
  if (held && held.tabs.length === set.length && held.tabs.every((c, k) => c === (set[k]?.coef ?? null))) return held;
  const tabs = set.map((sp) => sp?.coef ?? null);
  const at = new Map<Float64Array, number>();
  let n = 0;
  for (const c of tabs) if (c && !at.has(c)) { at.set(c, n); n += c.length; }
  const c = new Float64Array(n);
  for (const [t, o] of at) c.set(t, o);
  const off = new Int32Array(tabs.map((t) => (t ? at.get(t)! : 0)));
  const made = { tabs, c, off };
  flatCache.set(set, made);
  return made;
};

/**
 * The densities the half-list rows [ilo, inum) add (native's first loop): each pair within the cutoff adds to both of
 * its atoms, owned or ghost, in rho (the caller zeroes it and sums the ghosts to their owners).
 */
export const eamDensities = (t: EAMKernelTables, name: string, pc: PairCompute, rho: Float64Array): void => {
  const half = pc.half;
  if (!half) throw new Error(`pair style ${name} needs a half neighbor list`);
  const grid = eamGrid(t);
  if (!grid) return;
  const { nr, rdr } = grid;
  const nr1 = nr - 1;
  const { x, type } = pc;
  const nt = t.ntypes + 1;
  const cutsq = t.cutsq;
  const { c: rc, off: roff } = flat(t.rhoTab);
  const first = half.firstneigh, num = half.numneigh, nbr = half.neighbors;
  const rf = rowFilter;
  for (let i = half.ilo ?? 0; i < half.inum; i++) {
    const xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
    const itype = type[i];
    const ti = itype * nt;
    let rhotmp = rho[i];
    // the entries within the cutoff, in list order (rowFilter.ts)
    const n = rf.withinTyped(x, nbr, first[i], first[i] + num[i], xi, yi, zi, type, ti, cutsq);
    const kj = rf.jj, krsq = rf.rsq;
    for (let q = 0; q < n; q++) {
      const j = kj[q] & NEIGHMASK;
      const jtype = type[j];
      let p = Math.sqrt(krsq[q]) * rdr + 1.0;
      // (int) p: p is positive and far below 2^31 within the cutoff
      let m = p | 0;
      if (m > nr1) m = nr1;
      p -= m;
      if (p > 1.0) p = 1.0;
      let o = roff[ti + jtype] + 7 * (m - 1);
      rhotmp += ((rc[o + 3] * p + rc[o + 4]) * p + rc[o + 5]) * p + rc[o + 6];
      o = roff[jtype * nt + itype] + 7 * (m - 1);
      rho[j] += ((rc[o + 3] * p + rc[o + 4]) * p + rc[o + 5]) * p + rc[o + 6];
    }
    rho[i] = rhotmp;
  }
};

/** The forces and pair energies of the half-list rows [ilo, inum) (native's second loop), with F' of every atom in fp. */
export const eamForces = (t: EAMKernelTables, name: string, pc: PairCompute, fp: Float64Array): void => {
  const half = pc.half;
  if (!half) throw new Error(`pair style ${name} needs a half neighbor list`);
  const grid = eamGrid(t);
  if (!grid) return;
  const { nr, rdr } = grid;
  const nr1 = nr - 1;
  const { x, f, type } = pc;
  const nt = t.ntypes + 1;
  const cutsq = t.cutsq, scale = t.scale;
  const { c: rc, off: roff } = flat(t.rhoTab), { c: zc, off: zoff } = flat(t.gTab);
  const first = half.firstneigh, num = half.numneigh, nbr = half.neighbors;
  const rf = rowFilter;
  const eatom = pc.eatom, vatom = pc.vatom;
  let evdwl = 0;
  for (let i = half.ilo ?? 0; i < half.inum; i++) {
    const xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
    const itype = type[i];
    const ti = itype * nt;
    let fxtmp = f[3 * i], fytmp = f[3 * i + 1], fztmp = f[3 * i + 2];
    const fptmp = fp[i];
    const n = rf.withinTyped(x, nbr, first[i], first[i] + num[i], xi, yi, zi, type, ti, cutsq);
    const kj = rf.jj, krsq = rf.rsq;
    for (let q = 0; q < n; q++) {
      const j = kj[q] & NEIGHMASK;
      const delx = xi - x[3 * j], dely = yi - x[3 * j + 1], delz = zi - x[3 * j + 2];
      const jtype = type[j];
      const r = Math.sqrt(krsq[q]);
      let p = r * rdr + 1.0;
      let m = p | 0;
      if (m > nr1) m = nr1;
      p -= m;
      if (p > 1.0) p = 1.0;
      const o = 7 * (m - 1);
      // rhoip: the derivative of the density at j due to i; rhojp: at i due to j
      let c = roff[jtype * nt + itype] + o;
      const rhoip = (rc[c] * p + rc[c + 1]) * p + rc[c + 2];
      c = roff[ti + jtype] + o;
      const rhojp = (rc[c] * p + rc[c + 1]) * p + rc[c + 2];
      c = zoff[ti + jtype] + o;
      const z2p = (zc[c] * p + zc[c + 1]) * p + zc[c + 2];
      const z2 = ((zc[c + 3] * p + zc[c + 4]) * p + zc[c + 5]) * p + zc[c + 6];
      const recip = 1.0 / r;
      const phi = z2 * recip;
      const phip = z2p * recip - phi * recip;
      const psip = fptmp * rhojp + fp[j] * rhoip + phip;
      // the pair's force and energy times fix adapt's scale[itype][jtype]
      const sc = scale[ti + jtype];
      const fpair = -sc * psip * recip;
      fxtmp += delx * fpair;
      fytmp += dely * fpair;
      fztmp += delz * fpair;
      f[3 * j] -= delx * fpair;
      f[3 * j + 1] -= dely * fpair;
      f[3 * j + 2] -= delz * fpair;
      const ev = sc * phi;
      evdwl += ev;
      if (eatom) { eatom[i] += 0.5 * ev; eatom[j] += 0.5 * ev; }
      if (vatom) {
        const v0 = delx * delx * fpair, v1 = dely * dely * fpair, v2 = delz * delz * fpair;
        const v3 = delx * dely * fpair, v4 = delx * delz * fpair, v5 = dely * delz * fpair;
        vatom[6 * i] += 0.5 * v0; vatom[6 * i + 1] += 0.5 * v1; vatom[6 * i + 2] += 0.5 * v2;
        vatom[6 * i + 3] += 0.5 * v3; vatom[6 * i + 4] += 0.5 * v4; vatom[6 * i + 5] += 0.5 * v5;
        vatom[6 * j] += 0.5 * v0; vatom[6 * j + 1] += 0.5 * v1; vatom[6 * j + 2] += 0.5 * v2;
        vatom[6 * j + 3] += 0.5 * v3; vatom[6 * j + 4] += 0.5 * v4; vatom[6 * j + 5] += 0.5 * v5;
      }
    }
    f[3 * i] = fxtmp; f[3 * i + 1] = fytmp; f[3 * i + 2] = fztmp;
  }
  pc.acc.evdwl += evdwl;
};

/**
 * A force thread's copy of an EAM style (cpu/threadedPairs.ts): the engine's tables cloned into it, and only the two
 * loops the threads run (TwoPassPair densities and forces). The embedding step and every other use stay with the
 * engine's style (eam.ts).
 */
export class PairEAMKernel extends Pair implements EAMKernelTables {
  manybody = true;
  virialFdotr = true;
  rhoTab: (EAMKernelSpline | null)[] = [];
  gTab: (EAMKernelSpline | null)[] = [];
  scale = new Float64Array(0);

  constructor(readonly name: string) { super(); }

  twoPassReady(): boolean { return true; }
  densities(pc: PairCompute, rho: Float64Array): void { eamDensities(this, this.name, pc, rho); }
  forces(pc: PairCompute, fp: Float64Array): void { eamForces(this, this.name, pc, fp); }

  embed(): void { throw new StyleError(`pair style ${this.name}: the embedding step runs on the engine thread`); }
  compute(): void { throw new StyleError(`pair style ${this.name}: a force thread runs only the two loops`); }
  settings(): void { throw new StyleError(`pair style ${this.name}: a force thread's copy takes no settings`); }
  coeff(): void { throw new StyleError(`pair style ${this.name}: a force thread's copy takes no coefficients`); }
  initOne(): number { throw new StyleError(`pair style ${this.name}: a force thread's copy is not initialized`); }
}
