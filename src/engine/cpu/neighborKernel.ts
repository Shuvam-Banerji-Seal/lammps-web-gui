/*
 * The pair search of the common half neighbor lists (no exclusions, include group or radii; a type pair without
 * interaction has cutsq 0), with or without special bonds, shared by Neighbor.buildList (neighbor.ts) and the shared-memory threads
 * (pairThreads.ts, pairThreadsCore.ts), which run it on ranges of bins. The order of the entries is buildList's: for
 * each bin and each of its rows (the bin itself first), each owned atom of the bin with the owned atoms of the row
 * (later ones in its own bin) and then the ghosts of the row, then each ghost of the bin with the owned atoms of the
 * row. An owned pair is kept by the lower index, a ghost when it lies above the owned atom. Skipping candidates that
 * cannot be within the cutoff (HalfBins.geo) leaves the entries and their order unchanged; special bonds are applied to
 * the entries afterwards (specialPairs), which leaves their order unchanged too.
 */

/** The binned atoms of one list build (see Neighbor.buildList). */
export interface HalfBins {
  /** prefix sums of the owned and of the ghost atoms per bin (nbins + 1) */
  bL: Int32Array;
  bG: Int32Array;
  /** the stencil rows, as bin offsets [rLo, rHi] (nrows) */
  rLo: Int32Array;
  rHi: Int32Array;
  nrows: number;
  /** owned and ghost atoms in bin order: index, type, position */
  lk: Int32Array;
  lt: Int32Array;
  lxs: Float64Array;
  gk: Int32Array;
  gt: Int32Array;
  gxs: Float64Array;
  /** squared neighbor cutoff per type pair ((ntypes + 1)^2), nt = ntypes + 1 */
  cutsq: Float64Array;
  nt: number;
  /**
   * Which copy of a pair through a periodic image the list keeps (keepGhostPair): 0, or 1 and 2 by the atom IDs, which
   * ltag and gtag hold for the owned and the ghost atoms in bin order (a ghost has its owner's ID); delta is rule 1's
   * coordinate tolerance.
   */
  rule?: number;
  ltag?: Int32Array;
  gtag?: Int32Array;
  delta?: number;
  /**
   * The bins that hold atoms (owned or ghost), ascending, occ[0 .. nocc): the kernels visit only these, as the empty bins
   * add no entry (a grid over a sparse system is mostly empty bins). Without it every bin is visited.
   */
  occ?: Int32Array;
  nocc?: number;
  /**
   * The bin grid, given when the bins hold enough atoms that skipping the bins of a row beyond an atom's cutoff pays:
   * the corner of bin 0 (x, y, z), the bin sizes (x, y, z), the bins along x and y (padding included), and the largest
   * neighbor cutoff with a margin for rounding. The atoms of bin (i, j, k) lie in [corner + i size, corner + (i + 1) size).
   */
  geo?: ArrayLike<number>;
}

/** reach's result: the first and the last bin of a row within the cutoff, counted from the row's first bin. */
const span = new Int32Array(2);

/**
 * Whether a bin of a row (bins 0 .. len, the first one's corner at (xr, yr, zr), the grid g = HalfBins.geo) can hold an
 * atom within the cutoff of the point (px, py, pz), and which ones (span).
 */
const reach = (g: ArrayLike<number>, px: number, py: number, pz: number, xr: number, yr: number, zr: number, len: number): boolean => {
  const dy = py < yr ? yr - py : py - yr - g[4], dz = pz < zr ? zr - pz : pz - zr - g[5];
  const rem2 = g[8] * g[8] - (dy > 0 ? dy * dy : 0) - (dz > 0 ? dz * dz : 0);
  if (!(rem2 >= 0)) return false;
  const rem = Math.sqrt(rem2), i0 = Math.floor((px - rem - xr) / g[3]), i1 = Math.floor((px + rem - xr) / g[3]);
  span[0] = i0 > 0 ? i0 : 0;
  span[1] = i1 < len ? i1 : len;
  return span[0] <= span[1];
};

/** Each stencil row's first bin as bin offsets along x, y and z (for HalfBins.geo), grown when needed. */
let rowOff = new Int32Array(0);

/** The first index of occ[0 .. n) (ascending) whose bin is at least b. */
const firstOccupied = (occ: Int32Array, n: number, b: number): number => {
  let lo = 0, hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (occ[mid] < b) lo = mid + 1; else hi = mid;
  }
  return lo;
};

/**
 * Whether a half list keeps the pair of owned atom i (ID itag) and ghost atom j (ID jtag), the ghost at offset
 * (ox, oy, oz) = x_j - x_i. A pair through a periodic image is met twice, once as each atom's ghost neighbor, and exactly
 * one of the two is kept.
 *  - rule 0: the copy whose ghost lies above, in the order of z, then y, then x of the offset.
 *  - rules 1 and 2, as native LAMMPS does in a triclinic box and for neighbor nsq (src/npair_bin.cpp and src/npair_nsq.cpp
 *    at b332f28): the parity of itag + jtag, the smaller ID keeping the pair when the sum is even and the larger when it is
 *    odd; an atom and its own image by their coordinates, rule 2 as rule 0 and rule 1 (triclinic) taking each coordinate
 *    only when the two differ by more than delta. The two copies of a pair round its distance differently, so the copy
 *    decides a pair at the cutoff exactly.
 */
export const keepGhostPair = (rule: number, itag: number, jtag: number, ox: number, oy: number, oz: number, delta: number): boolean => {
  if (rule !== 0 && itag !== jtag) return itag < jtag ? ((itag + jtag) & 1) === 0 : ((itag + jtag) & 1) === 1;
  if (rule === 1) {
    if (Math.abs(oz) > delta) return !(oz < 0);
    if (Math.abs(oy) > delta) return !(oy < 0);
    return !(ox < 0);
  }
  return !(oz < 0 || (oz === 0 && (oy < 0 || (oy === 0 && ox < 0))));
};

/**
 * An upper bound of the pairs any one bin tests: with at most F atoms in a bin, each of a bin's atoms tests at most F
 * atoms in its own bin and F in each bin of the half-stencil rows.
 */
export const binBound = (B: HalfBins, nbins: number): number => {
  const { bL, bG, rLo, rHi } = B;
  let F = 0;
  const occ = B.occ;
  const nb = occ ? B.nocc! : nbins;
  for (let o = 0; o < nb; o++) {
    const b = occ ? occ[o] : o;
    const c = bL[b + 1] - bL[b] + bG[b + 1] - bG[b];
    if (c > F) F = c;
  }
  let nhalf = 1;
  for (let r = 0; r < B.nrows; r++) nhalf += rHi[r] - rLo[r] + 1;
  return F * F * nhalf;
};

/**
 * Appends the entries of bins [b0, b1) to (pa, pj) from entry np, stopping before a bin when binMax more entries (an
 * upper bound of one bin's candidates, binBound) would not fit in cap. out[0] is the bin it stopped at (b1 when every
 * bin was done), out[1] the number of entries.
 */
export const halfBinsPairs = (
  B: HalfBins, b0: number, b1: number, pa: Int32Array, pj: Int32Array, np0: number, cap: number, binMax: number, out: Int32Array,
): void => {
  const { bL, bG, rLo, rHi, nrows, lk, lt, lxs, gk, gt, gxs, cutsq, nt } = B;
  const rule = B.rule ?? 0, ltag = B.ltag!, gtag = B.gtag!, delta = B.delta ?? 0;
  const g = B.geo ?? null, nbx = g ? g[6] : 1, nby = g ? g[7] : 1;
  if (g) {
    // a row's bins are b + rLo .. b + rHi, |dx| and |dy| below half the padded grid: the rounding finds them
    if (rowOff.length < 3 * nrows) rowOff = new Int32Array(3 * nrows);
    for (let r = 0; r < nrows; r++) {
      const dz = Math.round(rLo[r] / (nbx * nby)), rest = rLo[r] - dz * nbx * nby, dy = Math.round(rest / nbx);
      rowOff[3 * r] = rest - dy * nbx; rowOff[3 * r + 1] = dy; rowOff[3 * r + 2] = dz;
    }
  }
  let np = np0;
  let b = b0;
  const occ = B.occ ?? null, nocc = B.nocc ?? 0;
  let oi = occ ? firstOccupied(occ, nocc, b0) : 0;
  for (; b < b1; b++) {
    if (occ) {
      // the next bin that holds atoms
      while (oi < nocc && occ[oi] < b) oi++;
      if (oi >= nocc || occ[oi] >= b1) { b = b1; break; }
      b = occ[oi];
    }
    const l0 = bL[b], l1 = bL[b + 1], g0 = bG[b], g1 = bG[b + 1];
    if (l1 === l0 && g1 === g0) continue;
    if (np + binMax > cap) break;
    let ix = 0, iy = 0, iz = 0;
    if (g) { ix = b % nbx; iy = ((b - ix) / nbx) % nby; iz = Math.floor(b / (nbx * nby)); }
    for (let r = -1; r < nrows; r++) {
      const own = r < 0;
      let lA = l0, lB = l1, gA = g0, gB = g1;
      // the row's first bin, its last (counted from the first) and the first one's corner (HalfBins.geo)
      let ba = b, len = 0, xr = 0, yr = 0, zr = 0, cut = false;
      if (!own) {
        ba = b + rLo[r];
        len = rHi[r] - rLo[r];
        lA = bL[ba]; lB = bL[ba + len + 1];
        gA = bG[ba]; gB = bG[ba + len + 1];
        if (lB === lA && gB === gA) continue;
        if (g) { cut = true; xr = g[0] + (ix + rowOff[3 * r]) * g[3]; yr = g[1] + (iy + rowOff[3 * r + 1]) * g[4]; zr = g[2] + (iz + rowOff[3 * r + 2]) * g[5]; }
      }
      // an entry is written before its distance test and kept by advancing np
      for (let p = l0; p < l1; p++) {
        const kp = lk[p], tp = lt[p], row = tp * nt;
        const px = lxs[3 * p], py = lxs[3 * p + 1], pz = lxs[3 * p + 2];
        let qa = own ? p + 1 : lA, qb = lB, ha = gA, hb = gB;
        if (cut) {
          if (!reach(g!, px, py, pz, xr, yr, zr, len)) continue;
          qa = bL[ba + span[0]]; qb = bL[ba + span[1] + 1]; ha = bG[ba + span[0]]; hb = bG[ba + span[1] + 1];
        }
        for (let q = qa; q < qb; q++) {
          const kq = lk[q], tq = lt[q];
          const dx = lxs[3 * q] - px, dy = lxs[3 * q + 1] - py, dz = lxs[3 * q + 2] - pz;
          const r2 = dx * dx + dy * dy + dz * dz;
          const low = kp < kq;
          pa[np] = low ? kp : kq; pj[np] = low ? kq : kp;
          np += +(r2 <= (low ? cutsq[row + tq] : cutsq[tq * nt + tp]));
        }
        if (rule === 0) {
          for (let q = ha; q < hb; q++) {
            const dx = gxs[3 * q] - px, dy = gxs[3 * q + 1] - py, dz = gxs[3 * q + 2] - pz;
            const r2 = dx * dx + dy * dy + dz * dz;
            pa[np] = kp; pj[np] = gk[q];
            np += +(r2 <= cutsq[row + gt[q]] && !(dz < 0 || (dz === 0 && (dy < 0 || (dy === 0 && dx < 0)))));
          }
        } else {
          const itag = ltag[p];
          for (let q = ha; q < hb; q++) {
            const dx = gxs[3 * q] - px, dy = gxs[3 * q + 1] - py, dz = gxs[3 * q + 2] - pz;
            const r2 = dx * dx + dy * dy + dz * dz;
            pa[np] = kp; pj[np] = gk[q];
            const jtag = gtag[q];
            // the parity test without a branch: its outcome is close to random from pair to pair
            np += +(r2 <= cutsq[row + gt[q]]) & (itag !== jtag ? ((itag + jtag + +(itag > jtag)) & 1) ^ 1 : +keepGhostPair(rule, itag, jtag, dx, dy, dz, delta));
          }
        }
      }
      if (own) continue;
      for (let p = g0; p < g1; p++) {
        const kp = gk[p], tp = gt[p];
        const px = gxs[3 * p], py = gxs[3 * p + 1], pz = gxs[3 * p + 2];
        let qa = lA, qb = lB;
        if (g) {
          if (!reach(g, px, py, pz, xr, yr, zr, len)) continue;
          qa = bL[ba + span[0]]; qb = bL[ba + span[1] + 1];
        }
        if (rule === 0) {
          for (let q = qa; q < qb; q++) {
            const dx = lxs[3 * q] - px, dy = lxs[3 * q + 1] - py, dz = lxs[3 * q + 2] - pz;
            const r2 = dx * dx + dy * dy + dz * dz;
            pa[np] = lk[q]; pj[np] = kp;
            // the ghost lies at offset p - q from the owned atom q: kept when that is lex-positive
            np += +(r2 <= cutsq[lt[q] * nt + tp] && !(dz > 0 || (dz === 0 && (dy > 0 || (dy === 0 && dx > 0)))));
          }
        } else {
          const jtag = gtag[p];
          for (let q = qa; q < qb; q++) {
            const dx = lxs[3 * q] - px, dy = lxs[3 * q + 1] - py, dz = lxs[3 * q + 2] - pz;
            const r2 = dx * dx + dy * dy + dz * dz;
            pa[np] = lk[q]; pj[np] = kp;
            const itag = ltag[q];
            np += +(r2 <= cutsq[lt[q] * nt + tp]) & (itag !== jtag ? ((itag + jtag + +(itag > jtag)) & 1) ^ 1 : +keepGhostPair(rule, itag, jtag, -dx, -dy, -dz, delta));
          }
        }
      }
    }
  }
  out[0] = b;
  out[1] = np;
};

/** The special bonds of a list build (Neighbor.buildList encode, for a list with special bonds and no exclusions). */
export interface SpecialBins {
  /** the partners (atom IDs) of owned atom a at offset[a] .. offset[a + 1] - 1, with their order (1 = 1-2, 2 = 1-3, 3 = 1-4) */
  offset: Int32Array;
  partner: Int32Array;
  order: Int8Array;
  /** the smallest and the largest partner ID of each owned atom (2 per atom, specialRange): any other ID is no partner */
  range: Int32Array;
  /** atom IDs of the owned atoms, the owned atom each owned or ghost atom is (an image of), and their positions */
  id: Int32Array;
  owner: Int32Array;
  x: Float64Array;
  /** special_bonds lj and coul weights by order (index 0 unused); keep pairs whose weights are both 0 (kspace) */
  lj: Float64Array;
  coul: Float64Array;
  keep: boolean;
  /**
   * Half the box length of each periodic dimension (Infinity for a non-periodic one): a partner seen through an image
   * more than half a box away is an ordinary neighbor (see buildList).
   */
  hx: number;
  hy: number;
  hz: number;
  /** neighbor.ts SBBITS: the order is stored in the bits above it */
  sbbits: number;
}

/** SpecialBins.range of owned atoms 0 .. n - 1, into out (an atom without partners gets an empty range). */
export const specialRange = (offset: Int32Array, partner: Int32Array, n: number, out: Int32Array): Int32Array => {
  for (let a = 0; a < n; a++) {
    let lo = 0x7fffffff, hi = -1;
    for (let k = offset[a]; k < offset[a + 1]; k++) {
      const t = partner[k];
      if (t < lo) lo = t;
      if (t > hi) hi = t;
    }
    out[2 * a] = lo; out[2 * a + 1] = hi;
  }
  return out;
};

/**
 * Applies the special bonds to entries e0 .. e1 - 1 of (pa, pj) as buildList's encode does, in place: each neighbor
 * j of owned atom a becomes j, j with its order, or is dropped. Returns the end of the kept entries.
 */
export const specialPairs = (S: SpecialBins, pa: Int32Array, pj: Int32Array, e0: number, e1: number): number => {
  const { offset, partner, range, id, owner, x } = S;
  let w = e0;
  for (let e = e0; e < e1; e++) {
    const a = pa[e], j = pj[e], jid = id[owner[j]];
    pa[w] = a; pj[w] = j;
    w++;
    if (jid < range[2 * a] || jid > range[2 * a + 1]) continue;
    for (let k = offset[a]; k < offset[a + 1]; k++) {
      if (partner[k] !== jid) continue;
      if (Math.abs(x[3 * j] - x[3 * a]) > S.hx || Math.abs(x[3 * j + 1] - x[3 * a + 1]) > S.hy || Math.abs(x[3 * j + 2] - x[3 * a + 2]) > S.hz) break;
      const o = S.order[k];
      const lj = S.lj[o], cl = S.coul[o];
      if (lj === 1 && cl === 1) break;
      if (lj === 0 && cl === 0 && !S.keep) w--;
      else pj[w - 1] = j | (o << S.sbbits);
      break;
    }
  }
  return w;
};

/** Adds entries e0 .. e1 - 1 of pa to the count of their owned atoms (cnt). */
export const countOwners = (cnt: Int32Array, pa: Int32Array, e0: number, e1: number): void => {
  for (let e = e0; e < e1; e++) cnt[pa[e]]++;
};

/** Entries o .. o + n - 1 of the arrays (a: the owned atom, j: its neighbor). */
export interface ListSegment { a: Int32Array; j: Int32Array; o: number; n: number }

/** Threads that run halfBinsPairs on ranges of bins (pairThreads.ts SharedPairThreads.halfList). */
export interface NeighborThreads {
  /**
   * The entries of all bins, as segments in buildList's order (read before the next search, which reuses the arrays);
   * numneigh the entries of each owned atom; null when the threads cannot take this build (the engine thread then runs
   * the kernel alone).
   */
  halfList(B: HalfBins, S: SpecialBins | null, nbins: number, nlocal: number, binMax: number): { segs: ListSegment[]; np: number; numneigh: Int32Array } | null;
}
