import { NEIGHMASK } from '../neighbor';

/*
 * A branch-free first pass over one neighbor-list row, for the hot pair loops. A list built with a skin holds many
 * entries past the force cutoff, and in a liquid or a hot solid whether the next one is inside is close to a coin flip:
 * the usual `if (rsq >= cutsq) continue` then costs a mispredicted branch on a large share of the entries, more than
 * the force arithmetic of a Lennard-Jones pair. This pass computes rsq for every entry of the row and writes each one to
 * the next free slot of a scratch row, advancing the slot only for an entry inside the cutoff (an add of the comparison,
 * not a jump), so the style's own loop then runs over the kept entries alone, in list order. The kept rsq is the same
 * double the style's loop computed (the same expression in the same order), and the style recomputes its dx, dy, dz
 * from x the same way, so the results are bit for bit those of the one-pass loop. The test keeps an entry unless
 * rsq >= cutsq, as the loops' `continue` did (a NaN distance still reaches the style).
 */

/**
 * Rows per call of a style's row loop. A pair loop that runs once per step over every row is called too rarely for V8
 * to compile the function itself soon: it runs on-stack-replacement code entered in the middle of the loop, measured
 * 1.5x slower than the function's own optimized code here (Node 22, in.lj's lj/cut loop), and a statement after the
 * loop that has not yet run when that code is made (the energy sum into pc.acc) throws it away at every call. A style
 * that calls a method for each block of ROW_BLOCK rows, carrying its sums from block to block (the same additions in
 * the same order), gets that method's own optimized code after the first block or two.
 */
export const ROW_BLOCK = 512;

/** The kept entries of one row: the list words (atom index and special-bond bits) and their squared distances. */
export class RowFilter {
  jj = new Int32Array(512);
  rsq = new Float64Array(512);

  private grow(n: number): void {
    this.jj = new Int32Array(2 * n);
    this.rsq = new Float64Array(2 * n);
  }

  /** Keeps the entries [k0, k1) of nb with rsq < cutsq (one cutoff for every type pair); returns their count. */
  within(x: Float64Array, nb: Int32Array, k0: number, k1: number, xi: number, yi: number, zi: number, cutsq: number): number {
    if (k1 - k0 > this.jj.length) this.grow(k1 - k0);
    const sj = this.jj, sr = this.rsq;
    let n = 0;
    for (let k = k0; k < k1; k++) {
      const jj = nb[k];
      const j = jj & NEIGHMASK;
      const dx = xi - x[3 * j], dy = yi - x[3 * j + 1], dz = zi - x[3 * j + 2];
      const rsq = dx * dx + dy * dy + dz * dz;
      sj[n] = jj;
      sr[n] = rsq;
      n += +!(rsq >= cutsq);
    }
    return n;
  }

  /** As within, with the cutoff of each type pair: cutsq[ti + type[j]] (ti = type of the row's atom times ntypes + 1). */
  withinTyped(
    x: Float64Array, nb: Int32Array, k0: number, k1: number, xi: number, yi: number, zi: number,
    type: Int32Array, ti: number, cutsq: Float64Array,
  ): number {
    if (k1 - k0 > this.jj.length) this.grow(k1 - k0);
    const sj = this.jj, sr = this.rsq;
    let n = 0;
    for (let k = k0; k < k1; k++) {
      const jj = nb[k];
      const j = jj & NEIGHMASK;
      const dx = xi - x[3 * j], dy = yi - x[3 * j + 1], dz = zi - x[3 * j + 2];
      const rsq = dx * dx + dy * dy + dz * dz;
      sj[n] = jj;
      sr[n] = rsq;
      n += +!(rsq >= cutsq[ti + type[j]]);
    }
    return n;
  }
}

/** The one scratch row of this thread (a pair loop fills and reads it within one row; nothing nests). */
export const rowFilter = new RowFilter();
