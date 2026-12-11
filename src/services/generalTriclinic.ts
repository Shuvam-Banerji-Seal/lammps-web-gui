import type { BoxBounds } from '../types';

/**
 * A general triclinic box (edge vectors A, B, C from an origin; data-file "avec", "bvec", "cvec", "abc origin" lines,
 * dump "ITEM: BOX BOUNDS abc origin") as the restricted triclinic box the viewer draws, and the rotation that takes a
 * point or vector of the file into it.
 *
 * docs.lammps.org/Howto_triclinic.html: "The conversion of the simulation box and per-atom data from general triclinic
 * to restricted triclinic (and vice versa) is a 3d rotation operation around an origin, which is the lower left corner
 * of the simulation box." The restricted edges are a = (|A|, 0, 0), b = (B . Ahat, |Ahat x B|, 0) and
 * c = (C . Ahat, (B . C - b_x c_x) / b_y, C . (A x B)hat); the rotation has the rows e1 = Ahat, e2 = (B - b_x Ahat) / b_y
 * and e3 = e1 x e2 (the same construction as src/engine/triclinic_general.ts). The structure is unchanged: distances,
 * angles and neighbours stay as they are; only the orientation in space is LAMMPS's restricted one.
 */
export interface GeneralTriclinic {
  box: BoxBounds;
  /** A position of the file in the restricted frame (rotated about the origin). */
  point: (x: number, y: number, z: number) => [number, number, number];
  /** A vector of the file (a velocity) in the restricted frame. */
  vector: (x: number, y: number, z: number) => [number, number, number];
}

type V = [number, number, number];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** null when the edges do not span a box (zero or parallel edges, or a left-handed set, which LAMMPS rejects). */
export const generalTriclinic = (A: V, B: V, C: V, origin: V): GeneralTriclinic | null => {
  const ax = Math.sqrt(dot(A, A));
  if (!(ax > 0)) return null;
  const e1: V = [A[0] / ax, A[1] / ax, A[2] / ax];
  const bx = dot(B, e1);
  const r: V = [B[0] - bx * e1[0], B[1] - bx * e1[1], B[2] - bx * e1[2]];
  const by = Math.sqrt(dot(r, r));
  if (!(by > 0)) return null;
  const e2: V = [r[0] / by, r[1] / by, r[2] / by];
  const e3: V = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  const cx = dot(C, e1), cy = dot(C, e2), cz = dot(C, e3);
  if (!(cz > 0)) return null;
  const vector = (x: number, y: number, z: number): V => {
    const v: V = [x, y, z];
    return [dot(e1, v), dot(e2, v), dot(e3, v)];
  };
  const [ox, oy, oz] = origin;
  const point = (x: number, y: number, z: number): V => {
    const [u, v, w] = vector(x - ox, y - oy, z - oz);
    return [ox + u, oy + v, oz + w];
  };
  return {
    box: { xlo: ox, xhi: ox + ax, ylo: oy, yhi: oy + by, zlo: oz, zhi: oz + cz, xy: bx, xz: cx, yz: cy },
    point,
    vector,
  };
};
