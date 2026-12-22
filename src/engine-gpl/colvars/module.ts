/*
 * Ported from LAMMPS (https://github.com/lammps/lammps, commit b332f28): the Colvars library it bundles (lib/colvars,
 * Colvars version 2026-07-27) and its LAMMPS proxy (src/COLVARS/colvarproxy_lammps.cpp, part of Colvars).
 * Licence: Colvars (https://github.com/Colvars/colvars; Giacomo Fiorin, Jerome Henin and the Colvars developers) is
 * distributed under the GNU Lesser General Public License, version 3 (LGPL-3.0). This file translates library code and
 * is LGPL-3.0 too (the licence texts are colvars/LICENSE.lgpl-3.0 and colvars/LICENSE.gpl-3.0; see
 * src/engine-gpl/README.md). The rest of this directory, LAMMPS ported code, is GPL-2.0.
 *
 * Sources: colvarmodule.cpp (calc, calc_biases, update_colvar_forces, write_traj_files, write_traj_label, write_traj,
 * write_state, read_state, setup_input, setup_output, parse_global_params, parse_colvars, parse_biases), colvar.cpp
 * (init, collect_cvc_values, update_forces_energy, communicate_forces, dist2, dist2_lgrad, write_traj_label, write_traj,
 * get_state_params), colvarcomp.cpp (cvc::init, cvc::dist2, cvc::dist2_lgrad, cvc::apply_force),
 * colvarcomp_distances.cpp (distance, distance_vec, distance_z, distance_xy, cartesian, gyration),
 * colvarcomp_angles.cpp (angle, dihedral), colvarcomp_distances.cpp rmsd (with init_permutation), colvartypes.cpp
 * rotation (build_correlation_matrix, compute_overlap_matrix, calc_optimal_rotation with MathEigen::Jacobi on 4x4)
 * and colvaratoms.cpp parse_fitting_options, calc_required_properties, calc_apply_roto_translation, center_ref_pos,
 * rotate, calc_fit_gradients, calc_fit_forces_impl, group_force_object (apply_force_with_fitting_group),
 * colvarcomp_rotations.cpp and colvartypes.h (orientationAngle, orientationProj, tilt, spinAngle, eulerPhi, eulerPsi,
 * eulerTheta; rotation::cos_theta, dcos_theta_dq, spin_angle, dspin_angle_dq), colvar_rotation_derivative.h
 * (prepare_derivative, project_force_to_C_from_dxdqi, project_force_to_group1, project_force_to_group2),
 * colvarcomp_coordnums.cpp/.h (coordnum, selfcoordnum, groupcoordnum, the
 * switching function and pair list), colvaratoms.cpp (atom_group parse, update_total_mass,
 * calc_center_of_mass, set_weighted_gradient, apply_colvar_force, apply_force), colvarbias.cpp and
 * colvarbias_restraint.cpp (the harmonic and harmonic_walls restraints), colvarbias_meta.cpp/.h (metadynamics: hills,
 * grids, well-tempered, the PMF and hills trajectory files), colvargrid.h, colvargrid_def.h and colvargrid.cpp (the
 * scalar and gradient grids: init_from_colvars, setup, map_grid, write_restart, write_multicol), colvar.cpp
 * init_grid_parameters and check_grid_parameters, colvars_system.h (system_boundary_conditions), colvartypes.h/.cpp
 * and colvarvalue.cpp (vector arithmetic and stream formats), colvarscript_commands.h (config, configfile),
 * colvarproxy.cpp, colvarproxy_io.cpp (output streams, backup_file) and colvarproxy_lammps.cpp (init, setup, compute).
 *
 * The supported subset: the components distance, distanceVec, distanceZ, distanceXY, angle, dihedral, cartesian,
 * gyration, coordNum, selfCoordNum, groupCoord, rmsd with atomPermutation, and the scalar
 * orientation components orientationAngle, orientationProj, tilt, spinAngle, eulerPhi, eulerPsi, eulerTheta, and the
 * quaternion orientation (quaternion dist2 and dist2_grad, normalized centres) (atom groups from
 * atomNumbers, atomNumbersRange, an indexGroup of an indexFile, atomsOfGroup or a dummyAtom, fitted with
 * centerToReference, rotateToReference, centerToOrigin, refPositions or refPositionsFile, fittingGroup and
 * enableFitGradients), linear or polynomial combinations of components
 * (componentCoeff, componentExp), periodic components (dihedral; distanceZ with period), the harmonic and
 * harmonicWalls restraints, metadynamics on one replica (hillWeight, hillWidth or gaussianSigmas, newHillFrequency,
 * useGrids with gridsUpdateFrequency, expandBoundaries, keepHills, wellTempered with biasTemperature, stepZeroData,
 * outputFreq, writeFreeEnergyFile, writeHillsTrajectory), the trajectory file (colvarsTrajFrequency) and the state
 * file (colvarsRestartFrequency, the end of each run, the input state, with the metadynamics grids and hills).
 * Every other component, bias or keyword stops with an error naming it. The
 * arithmetic follows the library's order of operations, so the values match native LAMMPS to the last bit.
 */
import { compileCFormat } from '../../engine/cformat';
import { Conf, colvarsError, parseBool, parseInt10, parseReal, splitValues } from './config';
import { type GroupFiles, loadCoords, readIndexFile } from './files';
import { acos } from '../libm/acos';
import { exp } from '../libm/exp';
import { cos as libmCos, sin as libmSin } from '../libm/sincos';
import { jacobiRows } from '../rigid/math_extra';

/** colvarmodule.h widths and precisions of the trajectory and state files. */
const IT_WIDTH = 12;
const CV_WIDTH = 21;
const EN_WIDTH = 21;
/** colvars_version.h at b332f28. */
export const COLVARS_VERSION = '2026-07-27';

const fmtSci = compileCFormat('%21.14e', 'float');
const fmtGen = compileCFormat('%21.14g', 'float');
const fmtDt = compileCFormat('%e', 'float');

/** colvarmodule::wrap_string: pads with spaces or cuts to nchars. */
const wrapString = (s: string, nchars: number): string =>
  s.length === 0 ? ' '.repeat(nchars) : s.length <= nchars ? s + ' '.repeat(nchars - s.length) : s.slice(0, nchars);

const padLeft = (s: string, w: number): string => (s.length >= w ? s : ' '.repeat(w - s.length) + s);

/** cvm::integer_power (from LAMMPS math_special.h). */
const integerPower = (x: number, n: number): number => {
  if (x === 0.0) return 0.0;
  let nn = n > 0 ? n : -n;
  let ww = x;
  let yy = 1.0;
  for (; nn !== 0; nn >>= 1, ww *= ww) if (nn & 1) yy *= ww;
  return n > 0 ? yy : 1.0 / yy;
};

type ValueType = 'scalar' | '3vector' | 'quaternion' | 'vector';

const TYPE_DESC: Record<ValueType, string> = { scalar: 'scalar number', '3vector': '3-dimensional vector', quaternion: '4-dimensional unit quaternion', vector: 'n-dimensional vector' };

/** quaternion::dist2: the squared angle between the rotations (q and -q are the same rotation). */
const quaternionDist2 = (a: Float64Array, b: Float64Array): number => {
  const cosOmega = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const omega = acos(cosOmega > 1.0 ? 1.0 : cosOmega < -1.0 ? -1.0 : cosOmega);
  return cosOmega > 0.0 ? omega * omega : (Math.PI - omega) * (Math.PI - omega);
};

/** quaternion::dist2_grad: the gradient of dist2 with respect to the first quaternion (0 when sin(omega) < 1e-14). */
const quaternionDist2Grad = (a: Float64Array, b: Float64Array): Float64Array => {
  const cosOmega = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const omega = acos(cosOmega > 1.0 ? 1.0 : cosOmega < -1.0 ? -1.0 : cosOmega);
  const sinOmega = libmSin(omega);
  if (Math.abs(sinOmega) < 1.0e-14) return new Float64Array(4);
  const g = new Float64Array(4);
  for (let k = 0; k < 4; k++) g[k] = -1.0 * sinOmega * b[k] + cosOmega * (a[k] - cosOmega * b[k]) / sinOmega;
  const f = cosOmega > 0.0 ? 2.0 * omega : -2.0 * (Math.PI - omega);
  for (let k = 0; k < 4; k++) g[k] = f * g[k];
  return g;
};

/** quaternion::rotation_matrix (row-major xx xy xz yx yy yz zx zy zz). */
const rotationMatrix = (q: readonly number[]): number[] => {
  const [q0, q1, q2, q3] = q;
  return [
    q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q0 * q2 + q1 * q3),
    2.0 * (q0 * q3 + q1 * q2), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q2 * q3 - q0 * q1),
    2.0 * (q1 * q3 - q0 * q2), 2.0 * (q0 * q1 + q2 * q3), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
  ];
};

/** The proxy's atoms: positions, masses and the forces the colvars apply (colvarproxy_atoms). */
export class ColvarsAtoms {
  readonly ids: number[] = [];
  readonly refcount: number[] = [];
  pos = new Float64Array(0);
  mass = new Float64Array(0);
  force = new Float64Array(0);
  /** The list changed since the fix last built its tag list (modified_atom_list). */
  modified = false;
  /** cvm::log, the session files, the units and the index groups, for the atom groups (set by the module). */
  readonly io: GroupFiles = { log: () => {}, readFile: () => undefined, toInternal: (l) => l, indexGroups: new Map(), xyzReads: 0 };
  /** named_atom_groups: the atom IDs of the groups given a name. */
  readonly namedGroups = new Map<string, readonly number[]>();

  /** colvarproxy_lammps::init_atom: the slot of an atom ID, added on first use. */
  initAtom(id: number): number {
    for (let i = 0; i < this.ids.length; i++) {
      if (this.ids[i] === id) { this.refcount[i] += 1; return i; }
    }
    if (id < 0) throw colvarsError(`Error: invalid atom number specified, ${id}`);
    this.ids.push(id);
    this.refcount.push(1);
    this.modified = true;
    const n = this.ids.length;
    const grow = (a: Float64Array, m: number): Float64Array<ArrayBuffer> => { const b = new Float64Array(m * n); b.set(a); return b; };
    this.pos = grow(this.pos, 3);
    this.mass = grow(this.mass, 1);
    this.force = grow(this.force, 3);
    return n - 1;
  }

  /** proxy->apply_atom_force: atoms_new_colvar_forces[index] += f. */
  addForce(index: number, fx: number, fy: number, fz: number): void {
    this.force[3 * index] += fx;
    this.force[3 * index + 1] += fy;
    this.force[3 * index + 2] += fz;
  }
}

/** cvm::system_boundary_conditions: the minimum-image convention of the Colvars library. */
export class Boundaries {
  type: 'non_periodic' | 'mixed' | 'pbc_orthogonal' | 'pbc_triclinic' = 'non_periodic';
  private px = false; private py = false; private pz = false;
  private ux = [0, 0, 0]; private uy = [0, 0, 0]; private uz = [0, 0, 0];
  private rx = [0, 0, 0]; private ry = [0, 0, 0]; private rz = [0, 0, 0];

  reset(): void {
    this.type = 'non_periodic';
    this.ux = [0, 0, 0]; this.uy = [0, 0, 0]; this.uz = [0, 0, 0];
    this.rx = [0, 0, 0]; this.ry = [0, 0, 0]; this.rz = [0, 0, 0];
  }

  copyFrom(b: Boundaries): void {
    this.type = b.type; this.px = b.px; this.py = b.py; this.pz = b.pz;
    this.ux = [...b.ux]; this.uy = [...b.uy]; this.uz = [...b.uz];
    this.rx = [...b.rx]; this.ry = [...b.ry]; this.rz = [...b.rz];
  }

  /** set_boundaries(periodic flags, A, B, C) as colvarproxy_lammps::compute passes the LAMMPS box. */
  set(px: boolean, py: boolean, pz: boolean, A: number[], B: number[], C: number[]): void {
    const tol2 = 1.0e-10;
    this.px = px; this.py = py; this.pz = pz;
    this.rx = [0, 0, 0]; this.ry = [0, 0, 0]; this.rz = [0, 0, 0];
    if (px === py && px === pz) {
      if (px) this.type = 'pbc_orthogonal';
      else { this.reset(); return; }
    } else this.type = 'mixed';
    const n2 = (v: number[]): number => v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const div = (v: number[], a: number): number[] => [v[0] / a, v[1] / a, v[2] / a];
    let offDiagonal = false;
    if (px) {
      this.ux = [...A];
      if (A[1] * A[1] > tol2 || A[2] * A[2] > tol2) offDiagonal = true;
      else this.rx = div(this.ux, n2(this.ux));
    } else { this.ux = [0, 0, 0]; this.rx = [0, 0, 0]; }
    if (py) {
      this.uy = [...B];
      if (B[0] * B[0] > tol2 || B[2] * B[2] > tol2) offDiagonal = true;
      else this.ry = div(this.uy, n2(this.uy));
    } else { this.uy = [0, 0, 0]; this.ry = [0, 0, 0]; }
    if (pz) {
      this.uz = [...C];
      if (C[0] * C[0] > tol2 || C[1] * C[1] > tol2) offDiagonal = true;
      else this.rz = div(this.uz, n2(this.uz));
    } else { this.uz = [0, 0, 0]; this.rz = [0, 0, 0]; }
    if (this.type === 'pbc_orthogonal' && offDiagonal) this.type = 'pbc_triclinic';
    if (this.type === 'pbc_triclinic') {
      // rvector::outer and the dot product, in the library's order
      const outer = (a: number[], b: number[]): number[] => [a[1] * b[2] - b[1] * a[2], -a[0] * b[2] + b[0] * a[2], a[0] * b[1] - b[0] * a[1]];
      const dot = (a: number[], b: number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      const vyz = outer(this.uy, this.uz);
      this.rx = div(vyz, dot(vyz, this.ux));
      const vzx = outer(this.uz, this.ux);
      this.ry = div(vzx, dot(vzx, this.uy));
      const vxy = outer(this.ux, this.uy);
      this.rz = div(vxy, dot(vxy, this.uz));
    }
  }

  /** position_distance(pos1, pos2): pos2 - pos1, shifted to the nearest image. */
  distance(p1: ArrayLike<number>, p2: ArrayLike<number>, out: number[]): void {
    let dx = p2[0] - p1[0], dy = p2[1] - p1[1], dz = p2[2] - p1[2];
    if (this.type === 'non_periodic') { out[0] = dx; out[1] = dy; out[2] = dz; return; }
    const { rx, ry, rz, ux, uy, uz } = this;
    const xs = Math.floor(rx[0] * dx + rx[1] * dy + rx[2] * dz + 0.5);
    const ys = Math.floor(ry[0] * dx + ry[1] * dy + ry[2] * dz + 0.5);
    const zs = Math.floor(rz[0] * dx + rz[1] * dy + rz[2] * dz + 0.5);
    dx -= xs * ux[0] + ys * uy[0] + zs * uz[0];
    dy -= xs * ux[1] + ys * uy[1] + zs * uz[1];
    dz -= xs * ux[2] + ys * uy[2] + zs * uz[2];
    if (this.type !== 'pbc_orthogonal') {
      // get_triclinic_shift: the neighbouring cell with the shortest distance
      let min2 = dx * dx + dy * dy + dz * dz;
      let sx = 0, sy = 0, sz = 0;
      const nx = this.px ? 1 : 0, ny = this.py ? 1 : 0, nz = this.pz ? 1 : 0;
      for (let ix = -nx; ix <= nx; ix++) {
        for (let iy = -ny; iy <= ny; iy++) {
          for (let iz = -nz; iz <= nz; iz++) {
            const hx = ix * ux[0] + iy * uy[0] + iz * uz[0];
            const hy = ix * ux[1] + iy * uy[1] + iz * uz[1];
            const hz = ix * ux[2] + iy * uy[2] + iz * uz[2];
            const ex = dx + hx, ey = dy + hy, ez = dz + hz;
            const d2 = ex * ex + ey * ey + ez * ez;
            if (d2 < min2) { sx = hx; sy = hy; sz = hz; min2 = d2; }
          }
        }
      }
      dx += sx; dy += sy; dz += sz;
    }
    out[0] = dx; out[1] = dy; out[2] = dz;
  }
}

/**
 * rotation_derivative's prepare_derivative(use_dq) and project_force_to_C_from_dxdq: from the eigenvalues L and the
 * eigenvectors Q (rows) of the overlap matrix, tmp_Q0Q0_L[p][i][j] = sum over k = 1..3 of (Qk[i] Q0[j]) / (L0 - Lk)
 * Qk[p], then the force on the 9 elements of the correlation matrix (row-major) of a force (or dx/dq) on q; only0 takes
 * the q0 term alone (project_force_to_C_from_dxdqi<0>).
 */
const projectDxdqToC = (Q: number[][], L: number[], dxdq: number[], only0 = false): number[] => {
  const T: number[][][] = [];
  for (let p = 0; p < 4; p++) {
    T.push([]);
    for (let i = 0; i < 4; i++) {
      T[p].push([]);
      for (let j = 0; j < 4; j++) {
        T[p][i].push((Q[1][i] * Q[0][j]) / (L[0] - L[1]) * Q[1][p] + (Q[2][i] * Q[0][j]) / (L[0] - L[2]) * Q[2][p] + (Q[3][i] * Q[0][j]) / (L[0] - L[3]) * Q[3][p]);
      }
    }
  }
  const C = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < (only0 ? 1 : 4); i++) {
    const f = dxdq[i], t = T[i];
    C[0] += f * (t[0][0] + t[1][1] - t[2][2] - t[3][3]);
    C[1] += f * (t[0][3] + t[1][2] + t[2][1] + t[3][0]);
    C[2] += f * (-t[0][2] + t[1][3] - t[2][0] + t[3][1]);
    C[3] += f * (-t[0][3] + t[1][2] + t[2][1] - t[3][0]);
    C[4] += f * (t[0][0] - t[1][1] + t[2][2] - t[3][3]);
    C[5] += f * (t[0][1] + t[1][0] + t[2][3] + t[3][2]);
    C[6] += f * (t[0][2] + t[1][3] + t[2][0] + t[3][1]);
    C[7] += f * (-t[0][1] - t[1][0] + t[2][3] + t[3][2]);
    C[8] += f * (t[0][0] - t[1][1] - t[2][2] + t[3][3]);
  }
  return C;
};

/** rotation::calc_optimal_rotation of positions (x, y, z) onto the reference (correlation matrix C = r1^T r2). */
const optimalRotation = (p1: Float64Array[], p2: Float64Array[], n: number): { q: number[]; L: number[]; Q: number[][] } => {
  const [ax, ay, az] = p1, [bx, by, bz] = p2;
  let xx = 0.0, xy = 0.0, xz = 0.0, yx = 0.0, yy = 0.0, yz = 0.0, zx = 0.0, zy = 0.0, zz = 0.0;
  for (let i = 0; i < n; i++) {
    xx += ax[i] * bx[i]; xy += ax[i] * by[i]; xz += ax[i] * bz[i];
    yx += ay[i] * bx[i]; yy += ay[i] * by[i]; yz += ay[i] * bz[i];
    zx += az[i] * bx[i]; zy += az[i] * by[i]; zz += az[i] * bz[i];
  }
  // compute_overlap_matrix
  const S = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  S[0][0] = xx + yy + zz;
  S[1][0] = yz - zy; S[0][1] = S[1][0];
  S[2][0] = -xz + zx; S[0][2] = S[2][0];
  S[3][0] = xy - yx; S[0][3] = S[3][0];
  S[1][1] = xx - yy - zz;
  S[2][1] = xy + yx; S[1][2] = S[2][1];
  S[3][1] = xz + zx; S[1][3] = S[3][1];
  S[2][2] = -xx + yy - zz;
  S[3][2] = yz + zy; S[2][3] = S[3][2];
  S[3][3] = -xx - yy + zz;
  const { eval: L, rows } = jacobiRows(S, 4, true, 'Error: Too many iterations in jacobi diagonalization.\nThis is usually the result of an ill-defined set of atoms for rotational alignment (RMSD, rotateReference, etc).');
  return { q: rows[0].slice(), L, Q: rows };
};

/** get_keyval of a list of positions, "(x, y, z) (x, y, z) ...". */
const readPositions = (c: Conf, key: string): number[][] | undefined => {
  const text = c.get(key);
  return text === undefined ? undefined : splitValues(text).map((v) => {
    if (!Array.isArray(v) || v.length !== 3) throw colvarsError(`Error: could not read the reference positions of "${key}" from "${text.trim()}".`);
    return [...v];
  });
};

/** refPositionsFile with refPositionsCol and refPositionsColValue (read only beside it), for the atoms of a group. */
const readPositionsFile = (c: Conf, io: GroupFiles, ids: readonly number[], given = false): number[][] | undefined => {
  const name = c.get('refPositionsFile');
  if (name === undefined) return undefined;
  if (given) throw colvarsError('Error: cannot specify "refPositionsFile" and "refPositions" at the same time.');
  const col = c.get('refPositionsCol');
  const value = col === undefined ? undefined : c.get('refPositionsColValue');
  if (value !== undefined && parseReal(value, 'refPositionsColValue') === 0.0) throw colvarsError('Error: refPositionsColValue, if provided, must be non-zero.');
  return loadCoords(io, name.trim(), ids, (col ?? '').trim());
};

/**
 * cvm::atom_group: the atoms of a component, their centre of mass and of geometry and the gradients; optionally fitted
 * to reference positions (centerToReference, rotateToReference, centerToOrigin, a fittingGroup), with the fit
 * gradients that carry a component's gradient to the atoms that define the fit (calc_fit_gradients,
 * calc_fit_forces_impl).
 */
class AtomGroup {
  readonly index: number[] = [];
  readonly ids: number[] = [];
  dummy: number[] | null = null;
  noforce = false;
  weight = new Float64Array(0);
  totalMass = 0;
  px = new Float64Array(0); py = new Float64Array(0); pz = new Float64Array(0);
  gx = new Float64Array(0); gy = new Float64Array(0); gz = new Float64Array(0);
  readonly com = [0, 0, 0];
  /** calc_center_of_geometry. */
  readonly cog = [0, 0, 0];

  /** f_ag_center, f_ag_rotate, f_ag_center_origin and f_ag_fit_gradients. */
  center = false;
  rotate = false;
  centerOrigin = false;
  fitGradients = false;
  /** fittingGroup: the atoms that define the fit, if not the group itself. */
  fitting: AtomGroup | null = null;
  /** The reference positions of the fit, centred (ref_pos after center_ref_pos), and their centre of geometry. */
  private refX = new Float64Array(0); private refY = new Float64Array(0); private refZ = new Float64Array(0);
  private readonly refCog = [0, 0, 0];
  /** The optimal rotation of the last fit (rot.q), and the eigen-decomposition of its overlap matrix. */
  readonly q = [1, 0, 0, 0];
  private L: number[] = [0, 0, 0, 0];
  private Q: number[][] = [];
  /** atoms_pos_unrotated: the positions after centring and before the rotation (for the fit gradients). */
  private ux = new Float64Array(0); private uy = new Float64Array(0); private uz = new Float64Array(0);
  /** fit_gradients of the group used for the fit. */
  private fgx = new Float64Array(0); private fgy = new Float64Array(0); private fgz = new Float64Array(0);
  /** b_user_defined_fit: a centring or rotation keyword was given in the group's configuration. */
  userDefinedFit = false;

  constructor(readonly atoms: ColvarsAtoms, readonly key: string, readonly description: string, conf: string) {
    const c = new Conf(conf);
    const name = c.get('name')?.trim();
    if (name !== undefined) {
      if (atoms.namedGroups.has(name)) throw colvarsError(`Error: this atom group cannot have the same name, "${name}", as another atom group.`);
      atoms.namedGroups.set(name, this.ids);
    }
    // atom_group::parse: the fitting features first (get_keyval_feature sets each to the value given or the default)
    const flag = (k: string): boolean | undefined => { const v = c.get(k); return v === undefined ? undefined : parseBool(v, k); };
    const co = flag('centerToOrigin');
    this.centerOrigin = co ?? false;
    let definedCenter = co !== undefined;
    const cRef = flag('centerReference');
    this.center = cRef ?? this.centerOrigin;
    definedCenter ||= cRef !== undefined;
    const cTo = flag('centerToReference');
    this.center = cTo ?? this.center;
    definedCenter ||= cTo !== undefined;
    if (this.centerOrigin && !this.center) throw colvarsError('centerToReference may not be disabled if centerToOriginis enabled.');
    const rRef = flag('rotateReference');
    this.rotate = rRef ?? false;
    const rTo = flag('rotateToReference');
    this.rotate = rTo ?? this.rotate;
    this.userDefinedFit = definedCenter || rRef !== undefined || rTo !== undefined;
    for (const k of ['psfSegID', 'atomNameResidueRange']) {
      if (c.get(k) !== undefined) throw colvarsError(`Error: the atom group keyword "${k}" is not supported by the browser engine (supported: atomNumbers, atomNumbersRange, indexGroup, atomsOfGroup, dummyAtom, enableForces, centerToReference, rotateToReference, centerToOrigin, refPositions, refPositionsFile, fittingGroup, enableFitGradients).`);
    }
    if (c.get('atomsFile') !== undefined) throw colvarsError('Error: loading atom indices from a PDB file is currently not implemented in LAMMPS.');
    const seen = new Set<number>();
    const add = (id: number): void => {
      if (id < 0) throw colvarsError(`Error: invalid atom number ${id}`);
      // atom_modifier::add_atom: an atom listed twice is counted once
      if (seen.has(id)) return;
      seen.add(id);
      this.ids.push(id);
      this.index.push(atoms.initAtom(id));
    };
    const of = c.get('atomsOfGroup')?.trim();
    if (of !== undefined) {
      const source = atoms.namedGroups.get(of);
      if (!source) throw colvarsError(`Error: cannot find atom group with name ${of}.`);
      if (source.length === 0) throw colvarsError('Error: source atom group contains no atoms".');
      // Measured with native LAMMPS b332f28: add_atoms_of_group adds 1 to each ID (the library's IDs are zero-based,
      // those of LAMMPS are not), so the atoms are those after the ones of the source group
      atoms.io.log(`WARNING: as native LAMMPS does, atomsOfGroup takes atom N+1 for each atom N of the group "${of}"; list the atoms again (atomNumbers or indexGroup) to use the same ones.`);
      for (const id of [...source]) add(id + 1);
    }
    for (const v of c.all('atomNumbers')) {
      const nums = v.trim() === '' ? [] : v.trim().split(/\s+/);
      if (nums.length === 0) throw colvarsError('Error: no numbers provided for "atomNumbers".');
      for (const t of nums) add(parseInt10(t, 'atomNumbers'));
    }
    const ig = c.get('indexGroup')?.trim();
    if (ig !== undefined) {
      const list = atoms.io.indexGroups.get(ig);
      if (!list) throw colvarsError(`Error: could not find index group ${ig} among those already provided.`);
      for (const id of list) add(id);
    }
    for (const v of c.all('atomNumbersRange')) {
      const m = /^\s*(\d+)\s*-\s*(\d+)\s*$/.exec(v);
      if (!m || Number(m[1]) <= 0 || Number(m[2]) <= 0) throw colvarsError(`Error: no valid definition for "atomNumbersRange", "${v.trim()}".`);
      for (let a = Number(m[1]); a <= Number(m[2]); a++) add(a);
    }
    const dummy = c.get('dummyAtom');
    if (dummy !== undefined) {
      const v = splitValues(dummy);
      if (v.length !== 1 || !Array.isArray(v[0]) || v[0].length !== 3) throw colvarsError(`Error: could not read the position of "dummyAtom" from "${dummy.trim()}".`);
      if (this.ids.length > 0) throw colvarsError('Error: cannot set up group "' + key + '" as a dummy atom and provide it with atom definitions.');
      this.dummy = [...v[0]];
    } else if (this.ids.length === 0) {
      throw colvarsError(`Error: no atoms defined for atom group "${key}".`);
    }
    const ef = c.get('enableForces');
    if (ef !== undefined) this.noforce = !parseBool(ef, 'enableForces');
    c.get('printAtomIDs');
    // parse_fitting_options: the fit's own keywords are looked up only for a fitted group (without one, check_keywords
    // finds them unread and stops), and refPositionsGroup, the old name, before fittingGroup
    const fitted = this.center || this.rotate;
    if (fitted) {
      if (this.dummy) throw colvarsError('Error: centerToReference or rotateToReference cannot be defined for a dummy atom.');
      let fgConf: string | undefined = c.all('refPositionsGroup')[0];
      if (fgConf !== undefined) atoms.io.log('Warning: keyword "refPositionsGroup" is deprecated: please use "fittingGroup" instead.');
      else fgConf = c.all('fittingGroup')[0];
      if (fgConf !== undefined) {
        atoms.io.log(`Within atom group "${key}":`);
        this.fitting = new AtomGroup(atoms, 'fittingGroup', 'atom group "fittingGroup"', fgConf);
      }
      const gf = this.fitting ?? this;
      const given = readPositions(c, 'refPositions') ?? [];
      const ref = readPositionsFile(c, atoms.io, gf.ids, given.length > 0) ?? given;
      if (!ref.length) throw colvarsError('Error: no reference positions provided.');
      if (this.rotate && ref.length !== gf.ids.length) {
        throw colvarsError(`Error: the number of reference positions provided(${ref.length}) does not match the number of atoms within "${key}" (${gf.ids.length}): to perform a rotational fit, these numbers should be equal.`);
      }
      this.setRef(ref);
      if (this.rotate && !this.noforce) {
        atoms.io.log(`Warning: atom group "${key}" will be aligned to a fixed orientation given by the reference positions provided.  If the internal structure of the group changes too much (i.e. its RMSD is comparable to its radius of gyration), the optimal rotation and its gradients may become discontinuous.  If that happens, use fittingGroup (or a different definition for it if already defined) to align the coordinates.`);
      }
    }
    this.fitGradients = (flag('enableFitGradients') ?? true) && fitted;
    c.check(`atom group "${key}"`);
    const n = this.ids.length;
    this.px = new Float64Array(n); this.py = new Float64Array(n); this.pz = new Float64Array(n);
    this.gx = new Float64Array(n); this.gy = new Float64Array(n); this.gz = new Float64Array(n);
    this.ux = new Float64Array(n); this.uy = new Float64Array(n); this.uz = new Float64Array(n);
    const nf = (this.fitting ?? this).ids.length;
    this.fgx = new Float64Array(nf); this.fgy = new Float64Array(nf); this.fgz = new Float64Array(nf);
  }

  /** update_total_mass: the sum of the masses (std::accumulate) and each atom's weight m/M. */
  setup(): void {
    this.fitting?.setup();
    if (this.dummy) { this.totalMass = 1.0; return; }
    const n = this.ids.length;
    let total = 0.0;
    for (let i = 0; i < n; i++) total += this.atoms.mass[this.index[i]];
    this.totalMass = total;
    this.weight = new Float64Array(n);
    for (let i = 0; i < n; i++) this.weight[i] = this.atoms.mass[this.index[i]] / total;
    if (total < 1e-15) throw colvarsError(`Error: ${this.description} has zero total mass.`);
  }

  /** cvc::read_data for one group: reset_atoms_data (the gradients), read_positions (with the fitting group's), then calc_required_properties. */
  calc(): void {
    this.gx.fill(0); this.gy.fill(0); this.gz.fill(0);
    if (this.dummy) { this.com[0] = this.dummy[0]; this.com[1] = this.dummy[1]; this.com[2] = this.dummy[2]; this.cog[0] = this.dummy[0]; this.cog[1] = this.dummy[1]; this.cog[2] = this.dummy[2]; return; }
    this.readPositions();
    this.fitting?.readPositions();
    this.calcCom();
    if (this.center || this.rotate) {
      this.fitting?.calcCog();
      this.applyRotoTranslation();
      // update COM and COG after fitting
      this.calcCog();
      this.calcComOnly();
      this.fitting?.calcCog();
    }
  }

  private readPositions(): void {
    const p = this.atoms.pos;
    for (let i = 0; i < this.ids.length; i++) {
      const k = 3 * this.index[i];
      this.px[i] = p[k]; this.py[i] = p[k + 1]; this.pz[i] = p[k + 2];
    }
  }

  /** calc_center_of_mass, then calc_center_of_geometry. */
  private calcCom(): void {
    this.calcComOnly();
    this.calcCog();
  }

  private calcComOnly(): void {
    let cx = 0.0, cy = 0.0, cz = 0.0;
    for (let i = 0; i < this.ids.length; i++) {
      const m = this.atoms.mass[this.index[i]];
      cx += m * this.px[i]; cy += m * this.py[i]; cz += m * this.pz[i];
    }
    this.com[0] = cx / this.totalMass; this.com[1] = cy / this.totalMass; this.com[2] = cz / this.totalMass;
  }

  /** calc_center_of_geometry: cog /= size. */
  private calcCog(): void {
    const n = this.ids.length;
    let gx = 0.0, gy = 0.0, gz = 0.0;
    for (let i = 0; i < n; i++) { gx += this.px[i]; gy += this.py[i]; gz += this.pz[i]; }
    this.cog[0] = gx / n; this.cog[1] = gy / n; this.cog[2] = gz / n;
  }

  /** set_ref_pos_from_aos and center_ref_pos: the reference positions centred on their centre of geometry. */
  private setRef(ref: number[][]): void {
    const n = ref.length;
    this.refX = Float64Array.from(ref, (r) => r[0]); this.refY = Float64Array.from(ref, (r) => r[1]); this.refZ = Float64Array.from(ref, (r) => r[2]);
    let cx = 0.0, cy = 0.0, cz = 0.0;
    for (let i = 0; i < n; i++) { cx += this.refX[i]; cy += this.refY[i]; cz += this.refZ[i]; }
    this.refCog[0] = cx / n; this.refCog[1] = cy / n; this.refCog[2] = cz / n;
    for (let i = 0; i < n; i++) { this.refX[i] -= this.refCog[0]; this.refY[i] -= this.refCog[1]; this.refZ[i] -= this.refCog[2]; }
  }

  /** The default centring of a gyration group (gyration::init: f_ag_center on, fit gradients off). */
  enableCenter(ref: number[][]): void {
    this.center = true;
    this.fitGradients = false;
    this.setRef(ref);
  }

  /** The default fit of an rmsd group (rmsd::init: f_ag_center and f_ag_rotate on, fit gradients off). */
  enableFit(ref: number[][]): void {
    this.center = true;
    this.rotate = true;
    this.fitGradients = false;
    this.setRef(ref);
  }

  private translate(t: number[]): void {
    for (let i = 0; i < this.ids.length; i++) { this.px[i] += t[0]; this.py[i] += t[1]; this.pz[i] += t[2]; }
  }

  private rotatePositions(R: number[]): void {
    const { px, py, pz } = this;
    for (let i = 0; i < this.ids.length; i++) {
      const nx = R[0] * px[i] + R[1] * py[i] + R[2] * pz[i];
      const ny = R[3] * px[i] + R[4] * py[i] + R[5] * pz[i];
      const nz = R[6] * px[i] + R[7] * py[i] + R[8] * pz[i];
      px[i] = nx; py[i] = ny; pz[i] = nz;
    }
  }

  /**
   * calc_apply_roto_translation: translate the centre of geometry of the fitting atoms to the origin, keep the
   * unrotated positions for the fit gradients, rotate by the optimal rotation of the fitting atoms onto the centred
   * reference, then translate to the reference's centre (unless centerToOrigin).
   */
  private applyRotoTranslation(): void {
    const gf = this.fitting ?? this;
    if (this.center) {
      const t = [-1.0 * gf.cog[0], -1.0 * gf.cog[1], -1.0 * gf.cog[2]];
      this.translate(t);
      this.fitting?.translate(t);
    }
    if (this.fitGradients) { this.ux.set(this.px); this.uy.set(this.py); this.uz.set(this.pz); }
    if (this.rotate) {
      const r = optimalRotation([gf.px, gf.py, gf.pz], [this.refX, this.refY, this.refZ], gf.ids.length);
      for (let k = 0; k < 4; k++) this.q[k] = r.q[k];
      this.L = r.L;
      this.Q = r.Q;
      const R = rotationMatrix(this.q);
      this.rotatePositions(R);
      this.fitting?.rotatePositions(R);
    }
    if (this.center && !this.centerOrigin) {
      this.translate(this.refCog);
      this.fitting?.translate(this.refCog);
    }
  }

  /** set_weighted_gradient: grad_i = (m_i / M) grad. */
  setWeightedGradient(g: number[]): void {
    if (this.dummy) return;
    for (let i = 0; i < this.ids.length; i++) {
      const w = this.weight[i];
      this.gx[i] = w * g[0]; this.gy[i] = w * g[1]; this.gz[i] = w * g[2];
    }
  }

  /**
   * calc_fit_forces_impl: the centre of geometry term (minus the main vectors' sum, rotated back, over the number of
   * fitting atoms) and the rotation term (the vectors projected on the rotation matrix with the unrotated positions,
   * derivative_element_wise_product_sum to q, project_force_to_C_from_dxdq, project_force_to_group1 with the
   * reference) for each atom of the fitting group.
   */
  private fitForces(main: (i: number) => number[], out: (j: number, f: number[]) => void): void {
    const gf = this.fitting ?? this;
    const ag = [0, 0, 0];
    const C = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < this.ids.length; i++) {
      const v = main(i);
      if (this.center) { ag[0] += v[0]; ag[1] += v[1]; ag[2] += v[2]; }
      if (this.rotate) {
        C[0] += v[0] * this.ux[i]; C[1] += v[0] * this.uy[i]; C[2] += v[0] * this.uz[i];
        C[3] += v[1] * this.ux[i]; C[4] += v[1] * this.uy[i]; C[5] += v[1] * this.uz[i];
        C[6] += v[2] * this.ux[i]; C[7] += v[2] * this.uy[i]; C[8] += v[2] * this.uz[i];
      }
    }
    let dxdq = [0, 0, 0, 0];
    if (this.rotate) {
      // quaternion::derivative_element_wise_product_sum
      const [q0, q1, q2, q3] = this.q;
      dxdq = [
        2.0 * (q0 * C[0] - q3 * C[1] + q2 * C[2] + q3 * C[3] + q0 * C[4] - q1 * C[5] + -q2 * C[6] + q1 * C[7] + q0 * C[8]),
        2.0 * (q1 * C[0] + q2 * C[1] + q3 * C[2] + q2 * C[3] - q1 * C[4] - q0 * C[5] + q3 * C[6] + q0 * C[7] - q1 * C[8]),
        2.0 * (-q2 * C[0] + q1 * C[1] + q0 * C[2] + q1 * C[3] + q2 * C[4] + q3 * C[5] + -q0 * C[6] + q3 * C[7] - q2 * C[8]),
        2.0 * (-q3 * C[0] - q0 * C[1] + q1 * C[2] + q0 * C[3] - q3 * C[4] + q2 * C[5] + q1 * C[6] + q2 * C[7] + q3 * C[8]),
      ];
    }
    let atomGrad = ag;
    if (this.center) {
      if (this.rotate) {
        const R = rotationMatrix([this.q[0], -this.q[1], -this.q[2], -this.q[3]]);
        atomGrad = [R[0] * ag[0] + R[1] * ag[1] + R[2] * ag[2], R[3] * ag[0] + R[4] * ag[1] + R[5] * ag[2], R[6] * ag[0] + R[7] * ag[1] + R[8] * ag[2]];
      }
      const a = (-1.0) / gf.ids.length;
      atomGrad = [atomGrad[0] * a, atomGrad[1] * a, atomGrad[2] * a];
    }
    const dxdC = this.rotate ? projectDxdqToC(this.Q, this.L, dxdq) : null;
    for (let j = 0; j < gf.ids.length; j++) {
      const f = [0, 0, 0];
      if (this.center) { f[0] += atomGrad[0]; f[1] += atomGrad[1]; f[2] += atomGrad[2]; }
      if (dxdC) {
        // project_force_to_group1 (pos2: the centred reference)
        const a2x = this.refX[j], a2y = this.refY[j], a2z = this.refZ[j];
        f[0] += dxdC[0] * a2x + dxdC[1] * a2y + dxdC[2] * a2z;
        f[1] += dxdC[3] * a2x + dxdC[4] * a2y + dxdC[5] * a2z;
        f[2] += dxdC[6] * a2x + dxdC[7] * a2y + dxdC[8] * a2z;
      }
      out(j, f);
    }
  }

  /** calc_fit_gradients: the fit gradients from the component's gradients of this group. */
  calcFitGradients(): void {
    if (this.dummy || !this.fitGradients) return;
    this.fitForces((i) => [this.gx[i], this.gy[i], this.gz[i]], (j, f) => { this.fgx[j] = f[0]; this.fgy[j] = f[1]; this.fgz[j] = f[2]; });
  }

  private checkForces(): void {
    if (this.noforce) throw colvarsError('Error: sending a force to a group that has "enableForces" set to off.');
  }

  /**
   * apply_colvar_force: each atom gets force times its gradient (rotated back to the lab frame when the group is
   * rotated); with fit gradients, each fitting atom gets force times its fit gradient.
   */
  applyColvarForce(force: number): void {
    if (this.dummy) return;
    this.checkForces();
    if (this.rotate) {
      // rot.inverse().matrix(): the rotation matrix of the conjugate quaternion
      const R = rotationMatrix([this.q[0], -this.q[1], -this.q[2], -this.q[3]]);
      for (let i = 0; i < this.ids.length; i++) {
        const g0 = this.gx[i], g1 = this.gy[i], g2 = this.gz[i];
        this.atoms.addForce(this.index[i], force * (R[0] * g0 + R[1] * g1 + R[2] * g2), force * (R[3] * g0 + R[4] * g1 + R[5] * g2), force * (R[6] * g0 + R[7] * g1 + R[8] * g2));
      }
    } else {
      for (let i = 0; i < this.ids.length; i++) this.atoms.addForce(this.index[i], force * this.gx[i], force * this.gy[i], force * this.gz[i]);
    }
    if ((this.center || this.rotate) && this.fitGradients) {
      const gf = this.fitting ?? this;
      for (let j = 0; j < gf.ids.length; j++) gf.atoms.addForce(gf.index[j], force * this.fgx[j], force * this.fgy[j], force * this.fgz[j]);
    }
  }

  /**
   * group_force_object: atom forces given in the group's (fitted) frame. Without a fit they reach the atoms directly;
   * with one they are collected, rotated back and applied, and with fit gradients their effect on the fit goes to the
   * fitting atoms (apply_force_with_fitting_group).
   */
  applyAtomForces(fill: (add: (i: number, fx: number, fy: number, fz: number) => void) => void): void {
    if (!(this.center || this.rotate)) {
      fill((i, fx, fy, fz) => this.atoms.addForce(this.index[i], fx, fy, fz));
      return;
    }
    const n = this.ids.length;
    const fx = new Float64Array(n), fy = new Float64Array(n), fz = new Float64Array(n);
    fill((i, ax, ay, az) => { fx[i] += ax; fy[i] += ay; fz[i] += az; });
    if (this.dummy) return;
    if (this.rotate) {
      const R = rotationMatrix([this.q[0], -this.q[1], -this.q[2], -this.q[3]]);
      for (let i = 0; i < n; i++) {
        this.atoms.addForce(this.index[i], R[0] * fx[i] + R[1] * fy[i] + R[2] * fz[i], R[3] * fx[i] + R[4] * fy[i] + R[5] * fz[i], R[6] * fx[i] + R[7] * fy[i] + R[8] * fz[i]);
      }
    } else {
      for (let i = 0; i < n; i++) this.atoms.addForce(this.index[i], fx[i], fy[i], fz[i]);
    }
    if (this.fitGradients) {
      const gf = this.fitting ?? this;
      this.fitForces((i) => [fx[i], fy[i], fz[i]], (j, f) => gf.atoms.addForce(gf.index[j], f[0], f[1], f[2]));
    }
  }

  /** apply_force: each atom gets its weight times the vector force (through the group force object). */
  applyForce(f: number[]): void {
    if (this.dummy) return;
    this.checkForces();
    this.applyAtomForces((add) => {
      for (let i = 0; i < this.ids.length; i++) {
        const w = this.weight[i];
        add(i, w * f[0], w * f[1], w * f[2]);
      }
    });
  }
}

/** colvar::cvc: one component of a colvar. */
abstract class Component {
  abstract get functionType(): string;
  abstract readonly type: ValueType;
  x = new Float64Array(1);
  name = '';
  coeff = 1.0;
  exponent = 1;
  readonly groups: AtomGroup[] = [];
  readonly bc = new Boundaries();
  private pbc = true;
  /** f_cvc_periodic: enabled, its period and wrap centre (cvc::init_as_periodic_angle); available per style. */
  periodic = false;
  period = 0.0;
  wrapCenter = 0.0;
  /**
   * f_cvc_lower_boundary / f_cvc_upper_boundary: the intrinsic boundaries of a scalar component (cvc::init_as_distance
   * sets lower 0; init_as_angle 0 and 180; init_as_periodic_angle -180 and 180; init_scalar_boundaries), null if none.
   */
  lowerBoundary: number | null = null;
  upperBoundary: number | null = null;
  /** f_cvc_explicit_gradient: the component sets atom gradients (all but distanceVec, cartesian and orientation). */
  explicitGradient = true;

  /** cvc::init: the keywords every component reads. */
  protected initBase(c: Conf): void {
    const name = c.get('name');
    if (name !== undefined) this.name = name.trim();
    const coeff = c.get('componentCoeff');
    if (coeff !== undefined) this.coeff = parseReal(coeff, 'componentCoeff');
    const exp = c.get('componentExp');
    if (exp !== undefined) this.exponent = parseInt10(exp, 'componentExp');
    const period = c.get('period');
    if (period !== undefined) this.period = parseReal(period, 'period');
    const wrap = c.get('wrapAround');
    if (wrap !== undefined) this.wrapCenter = parseReal(wrap, 'wrapAround');
    if (this.period !== 0.0) {
      if (!this.periodicAvailable()) throw colvarsError(`Error: invalid use of period and/or wrapAround in a "${this.functionType}" component.`);
      this.periodic = true;
    }
    if (this.wrapCenter !== 0.0 && !this.periodic) throw colvarsError('Error: wrapAround was defined for a non-periodic component.');
    c.get('debugGradients');
    const nopbc = c.get('forceNoPBC');
    if (nopbc !== undefined) this.pbc = !parseBool(nopbc, 'forceNoPBC');
    const scalable = c.get('scalable');
    if (scalable !== undefined) parseBool(scalable, 'scalable');
  }

  /** provide(f_cvc_periodic): whether period and wrapAround may be given. */
  protected periodicAvailable(): boolean { return false; }

  /** cvc::init_total_force_params: the total force is not computed, so the choice of the group it is taken on has no effect. */
  protected initTotalForceParams(c: Conf): void {
    for (const k of ['oneSiteSystemForce', 'oneSiteTotalForce']) {
      const v = c.get(k);
      if (v !== undefined) parseBool(v, k);
    }
  }

  /** cvc::parse_group. */
  protected group(atoms: ColvarsAtoms, c: Conf, key: string, cvName: string): AtomGroup {
    // key_lookup without a saved position: the first block of that name counts, a second one is not looked at
    const conf = c.all(key)[0];
    if (conf === undefined) throw colvarsError(`Error: definition for atom group "${key}" not found.`);
    const g = new AtomGroup(atoms, key, `atom group "${key}" of colvar "${cvName}"`, conf);
    this.groups.push(g);
    return g;
  }

  /** cvc::read_data: the boundaries of the proxy, or none with forceNoPBC. */
  readData(bc: Boundaries): void {
    if (this.pbc) this.bc.copyFrom(bc); else this.bc.reset();
    for (const g of this.groups) g.calc();
  }

  /** cvc::calc_value; stepRelative is the module's step since its last restart (coordNum's pair list). */
  abstract calcValue(stepRelative: number): void;
  calcGradients(): void {}
  /** cvc::apply_force: the colvar force on each atom group. */
  applyForce(f: Float64Array): void {
    for (const g of this.groups) if (!g.noforce) g.applyColvarForce(f[0]);
  }

  /** cvc::dist2 (the scalar default; a periodic component takes the nearest period). */
  dist2(a: Float64Array, b: Float64Array): number {
    let d = a[0] - b[0];
    if (this.periodic) d -= Math.floor(d / this.period + 0.5) * this.period;
    return d * d;
  }

  /** cvc::dist2_lgrad. */
  dist2Lgrad(a: Float64Array, b: Float64Array): Float64Array {
    let d = a[0] - b[0];
    if (this.periodic) d -= Math.floor(d / this.period + 0.5) * this.period;
    return Float64Array.of(2.0 * d);
  }

  /** cvc::wrap: a periodic value into [wrapCenter - period/2, wrapCenter + period/2). */
  wrap(x: Float64Array): void {
    if (!this.periodic) return;
    x[0] -= Math.floor((x[0] - this.wrapCenter) / this.period + 0.5) * this.period;
  }
}

/** colvar::distance: |COM2 - COM1| (minimum image). */
class Distance extends Component {
  get functionType(): string { return 'distance'; }
  // cvc::init_as_distance: lower boundary 0
  lowerBoundary: number | null = 0.0;
  readonly type: ValueType = 'scalar';
  protected g1: AtomGroup;
  protected g2: AtomGroup;
  protected readonly dist = [0, 0, 0];

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string) {
    super();
    this.initBase(c);
    this.g1 = this.group(atoms, c, 'group1', cvName);
    this.g2 = this.group(atoms, c, 'group2', cvName);
    this.initTotalForceParams(c);
  }

  calcValue(): void {
    this.bc.distance(this.g1.com, this.g2.com, this.dist);
    const d = this.dist;
    this.x[0] = Math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  }

  calcGradients(): void {
    // rvector::unit: v / |v|, or (1, 0, 0) for a zero vector
    const d = this.dist;
    const n = Math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const u = n > 0.0 ? [d[0] / n, d[1] / n, d[2] / n] : [1.0, 0.0, 0.0];
    this.g1.setWeightedGradient([-1.0 * u[0], -1.0 * u[1], -1.0 * u[2]]);
    this.g2.setWeightedGradient(u);
  }
}

/** colvar::distance_vec: COM2 - COM1 (minimum image), a 3-vector. */
class DistanceVec extends Distance {
  get functionType(): string { return 'distanceVec'; }
  explicitGradient = false;
  readonly type: ValueType = '3vector';
  private readonly tmp = [0, 0, 0];

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string) {
    super(atoms, c, cvName);
    this.x = new Float64Array(3);
  }

  calcValue(): void {
    this.bc.distance(this.g1.com, this.g2.com, this.dist);
    this.x[0] = this.dist[0]; this.x[1] = this.dist[1]; this.x[2] = this.dist[2];
  }

  calcGradients(): void {}

  applyForce(f: Float64Array): void {
    if (!this.g1.noforce) this.g1.applyForce([-1.0 * f[0], -1.0 * f[1], -1.0 * f[2]]);
    if (!this.g2.noforce) this.g2.applyForce([f[0], f[1], f[2]]);
  }

  /** |position_distance(x1, x2)|^2. */
  dist2(a: Float64Array, b: Float64Array): number {
    this.bc.distance(a, b, this.tmp);
    const t = this.tmp;
    return t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
  }

  /** 2 position_distance(x2, x1). */
  dist2Lgrad(a: Float64Array, b: Float64Array): Float64Array {
    this.bc.distance(b, a, this.tmp);
    return Float64Array.of(2.0 * this.tmp[0], 2.0 * this.tmp[1], 2.0 * this.tmp[2]);
  }
}

/** colvar::cartesian: the selected coordinates of the atoms, atom by atom. */
class Cartesian extends Component {
  get functionType(): string { return 'cartesian'; }
  readonly type: ValueType = 'vector';
  explicitGradient = false;
  private readonly atomsGroup: AtomGroup;
  private readonly axes: number[] = [];

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string) {
    super();
    this.initBase(c);
    this.atomsGroup = this.group(atoms, c, 'atoms', cvName);
    const use = (k: string): boolean => { const v = c.get(k); return v === undefined ? true : parseBool(v, k); };
    if (use('useX')) this.axes.push(0);
    if (use('useY')) this.axes.push(1);
    if (use('useZ')) this.axes.push(2);
    if (this.axes.length === 0) throw colvarsError('Error: a "cartesian" component was defined with all three axes disabled.');
    this.x = new Float64Array(this.atomsGroup.ids.length * this.axes.length);
  }

  calcValue(): void {
    const g = this.atomsGroup, dim = this.axes.length;
    for (let ia = 0; ia < g.ids.length; ia++) {
      const pos = [g.px[ia], g.py[ia], g.pz[ia]];
      for (let j = 0; j < dim; j++) this.x[dim * ia + j] = pos[this.axes[j]];
    }
  }

  applyForce(f: Float64Array): void {
    const g = this.atomsGroup, dim = this.axes.length;
    if (g.noforce) return;
    // as the library does, one force vector is reused from atom to atom (axes not used keep their earlier values)
    const fv = [0.0, 0.0, 0.0];
    g.applyAtomForces((add) => {
      for (let ia = 0; ia < g.ids.length; ia++) {
        for (let j = 0; j < dim; j++) fv[this.axes[j]] = f[dim * ia + j];
        add(ia, fv[0], fv[1], fv[2]);
      }
    });
  }

  /** (x1 - x2).norm2() of a vector1d. */
  dist2(a: Float64Array, b: Float64Array): number {
    let r = 0.0;
    for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; r += d * d; }
    return r;
  }

  dist2Lgrad(a: Float64Array, b: Float64Array): Float64Array {
    const out = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = 2.0 * (a[i] - b[i]);
    return out;
  }
}

/** 180/PI of colvarcomp_angles.cpp (cvm's PI is 3.14159265358979323846). */
const DEG = 180.0 / Math.PI;

const dot3 = (a: number[], b: number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm3 = (a: number[]): number => Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
/** rvector::outer (the cross product, in the library's order of operations). */
const outer3 = (a: number[], b: number[]): number[] => [a[1] * b[2] - b[1] * a[2], -a[0] * b[2] + b[0] * a[2], a[0] * b[1] - b[0] * a[1]];
/** rvector::unit: v / |v|, or (1, 0, 0) for a zero vector. */
const unit3 = (v: number[]): number[] => { const n = norm3(v); return n > 0.0 ? [v[0] / n, v[1] / n, v[2] / n] : [1.0, 0.0, 0.0]; };

/** colvar::angle: the angle at the centre of mass of group2, in degrees. */
class Angle extends Component {
  get functionType(): string { return 'angle'; }
  // cvc::init_as_angle: boundaries 0 and 180
  lowerBoundary: number | null = 0.0;
  upperBoundary: number | null = 180.0;
  readonly type: ValueType = 'scalar';
  private readonly g1: AtomGroup;
  private readonly g2: AtomGroup;
  private readonly g3: AtomGroup;
  private r21 = [0, 0, 0];
  private r23 = [0, 0, 0];
  private r21l = 0;
  private r23l = 0;

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string) {
    super();
    this.initBase(c);
    this.g1 = this.group(atoms, c, 'group1', cvName);
    this.g2 = this.group(atoms, c, 'group2', cvName);
    this.g3 = this.group(atoms, c, 'group3', cvName);
    this.initTotalForceParams(c);
  }

  calcValue(): void {
    const r21 = [0, 0, 0], r23 = [0, 0, 0];
    this.bc.distance(this.g2.com, this.g1.com, r21);
    this.bc.distance(this.g2.com, this.g3.com, r23);
    this.r21 = r21; this.r23 = r23;
    this.r21l = norm3(r21); this.r23l = norm3(r23);
    const cosTheta = dot3(r21, r23) / (this.r21l * this.r23l);
    this.x[0] = DEG * acos(cosTheta);
  }

  calcGradients(): void {
    const { r21, r23, r21l, r23l } = this;
    const cosTheta = dot3(r21, r23) / (r21l * r23l);
    const dxdcos = -1.0 / Math.sqrt(1.0 - cosTheta * cosTheta);
    const c1 = DEG * dxdcos * (1.0 / r21l), c3 = DEG * dxdcos * (1.0 / r23l);
    const mc = -1.0 * cosTheta;
    const d1 = [0, 1, 2].map((k) => c1 * (r23[k] / r23l + (mc * r21[k]) / r21l));
    const d3 = [0, 1, 2].map((k) => c3 * (r21[k] / r21l + (mc * r23[k]) / r23l));
    this.g1.setWeightedGradient(d1);
    this.g2.setWeightedGradient([0, 1, 2].map((k) => (d1[k] + d3[k]) * -1.0));
    this.g3.setWeightedGradient(d3);
  }
}

/** colvar::dihedral: the dihedral angle of four centres of mass, in degrees, periodic over 360. */
class Dihedral extends Component {
  get functionType(): string { return 'dihedral'; }
  // cvc::init_as_periodic_angle: boundaries -180 and 180
  lowerBoundary: number | null = -180.0;
  upperBoundary: number | null = 180.0;
  readonly type: ValueType = 'scalar';
  protected periodicAvailable(): boolean { return true; }
  private readonly g: AtomGroup[];
  private r12 = [0, 0, 0];
  private r23 = [0, 0, 0];
  private r34 = [0, 0, 0];

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string) {
    super();
    // cvc::init_as_periodic_angle: periodic, period 360
    this.periodic = true;
    this.period = 360.0;
    this.initBase(c);
    this.g = ['group1', 'group2', 'group3', 'group4'].map((k) => this.group(atoms, c, k, cvName));
    this.initTotalForceParams(c);
  }

  calcValue(): void {
    const [g1, g2, g3, g4] = this.g;
    const r12 = [0, 0, 0], r23 = [0, 0, 0], r34 = [0, 0, 0];
    // the usual sign convention: r12 = r2 - r1
    this.bc.distance(g1.com, g2.com, r12);
    this.bc.distance(g2.com, g3.com, r23);
    this.bc.distance(g3.com, g4.com, r34);
    this.r12 = r12; this.r23 = r23; this.r34 = r34;
    const n1 = outer3(r12, r23), n2 = outer3(r23, r34);
    const cosPhi = dot3(n1, n2);
    const sinPhi = dot3(n1, r34) * norm3(r23);
    // std::atan2: JavaScript's Math.atan2 may differ from the C library's in the last bit
    this.x[0] = DEG * Math.atan2(sinPhi, cosPhi);
    this.wrap(this.x);
  }

  calcGradients(): void {
    const { r12, r23, r34 } = this;
    const A = outer3(r12, r23), B = outer3(r23, r34);
    const nG = norm3(r23);
    const A2 = dot3(A, A), B2 = dot3(B, B);
    const K = DEG;
    const a1 = K * nG / A2, a3 = K * nG / B2;
    const fa = dot3(r12, r23) / (A2 * nG), fb = dot3(r34, r23) / (B2 * nG);
    const f1 = A.map((v) => a1 * v);
    const f2 = [0, 1, 2].map((k) => K * (fa * A[k] + fb * B[k]));
    const f3 = B.map((v) => a3 * v);
    const [g1, g2, g3, g4] = this.g;
    g1.setWeightedGradient(f1.map((v) => -v));
    g2.setWeightedGradient([0, 1, 2].map((k) => f2[k] + f1[k]));
    g3.setWeightedGradient([0, 1, 2].map((k) => -f3[k] - f2[k]));
    g4.setWeightedGradient(f3);
  }
}

/** colvar::distance_z: the projection of main - ref on a fixed axis, or on the axis from ref to ref2. */
class DistanceZ extends Component {
  get functionType(): string { return 'distanceZ'; }
  readonly type: ValueType = 'scalar';
  protected periodicAvailable(): boolean { return true; }
  protected readonly main: AtomGroup;
  protected readonly ref1: AtomGroup;
  protected readonly ref2: AtomGroup | null;
  protected readonly fixedAxis: boolean;
  protected axis = [0.0, 0.0, 1.0];
  protected axisNorm = 0;
  protected distV = [0, 0, 0];

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string) {
    super();
    this.initBase(c);
    this.main = this.group(atoms, c, 'main', cvName);
    this.ref1 = this.group(atoms, c, 'ref', cvName);
    this.ref2 = c.all('ref2').length ? this.group(atoms, c, 'ref2', cvName) : null;
    const ax = c.get('axis');
    if (this.ref2) {
      this.fixedAxis = false;
    } else {
      this.fixedAxis = true;
      if (ax !== undefined) {
        const v = splitValues(ax);
        if (v.length !== 1 || !Array.isArray(v[0]) || v[0].length !== 3) throw colvarsError(`Error: could not read the vector of "axis" from "${ax.trim()}".`);
        let a = [...v[0]];
        const n2 = dot3(a, a);
        if (n2 === 0.0) throw colvarsError('Axis vector is zero!');
        if (n2 !== 1.0) a = unit3(a);
        this.axis = a;
      }
    }
    this.initTotalForceParams(c);
  }

  calcValue(): void {
    const d = [0, 0, 0];
    if (this.fixedAxis) {
      this.bc.distance(this.ref1.com, this.main.com, d);
    } else {
      const R1 = this.ref1.com, R2 = this.ref2!.com;
      const C = [0.5 * (R1[0] + R2[0]), 0.5 * (R1[1] + R2[1]), 0.5 * (R1[2] + R2[2])];
      this.bc.distance(C, this.main.com, d);
      const ax = [0, 0, 0];
      this.bc.distance(R1, R2, ax);
      this.axisNorm = norm3(ax);
      this.axis = unit3(ax);
    }
    this.distV = d;
    this.x[0] = dot3(this.axis, d);
    this.wrap(this.x);
  }

  calcGradients(): void {
    this.main.setWeightedGradient(this.axis);
    if (this.fixedAxis) {
      this.ref1.setWeightedGradient(this.axis.map((v) => -1.0 * v));
    } else {
      const x = this.x[0];
      const perp = [0, 1, 2].map((k) => this.distV[k] - this.axis[k] * x);
      this.ref1.setWeightedGradient([0, 1, 2].map((k) => -perp[k] / this.axisNorm - 0.5 * this.axis[k]));
      this.ref2!.setWeightedGradient([0, 1, 2].map((k) => perp[k] / this.axisNorm - 0.5 * this.axis[k]));
    }
  }
}

/** colvar::distance_xy: the length of the part of main - ref perpendicular to the axis. */
class DistanceXY extends DistanceZ {
  get functionType(): string { return 'distanceXY'; }
  // distance_xy: cvc::init_as_distance, lower boundary 0
  lowerBoundary: number | null = 0.0;
  // provide(f_cvc_periodic, false): the inherited distanceZ flag is withdrawn
  protected periodicAvailable(): boolean { return false; }
  private ortho = [0, 0, 0];

  calcValue(): void {
    const d = [0, 0, 0];
    this.bc.distance(this.ref1.com, this.main.com, d);
    if (!this.fixedAxis) {
      const v12 = [0, 0, 0];
      this.bc.distance(this.ref1.com, this.ref2!.com, v12);
      this.axisNorm = norm3(v12);
      this.axis = unit3(v12);
    }
    this.distV = d;
    const p = dot3(d, this.axis);
    this.ortho = [0, 1, 2].map((k) => d[k] - p * this.axis[k]);
    this.x[0] = norm3(this.ortho);
  }

  calcGradients(): void {
    // a zero value has no direction: the gradients stay at the zeros of reset_atoms_data
    if (this.x[0] === 0.0) return;
    const xInv = 1.0 / this.x[0];
    const o = this.ortho;
    if (this.fixedAxis) {
      const c = -1.0 * xInv;
      this.ref1.setWeightedGradient(o.map((v) => c * v));
      this.main.setWeightedGradient(o.map((v) => xInv * v));
    } else {
      const A = dot3(this.distV, this.axis) / this.axisNorm;
      const c1 = (A - 1.0) * xInv, c2 = -A * xInv, c3 = 1.0 * xInv;
      this.ref1.setWeightedGradient(o.map((v) => c1 * v));
      this.ref2!.setWeightedGradient(o.map((v) => c2 * v));
      this.main.setWeightedGradient(o.map((v) => c3 * v));
    }
  }
}

/** colvar::gyration: the radius of gyration of the atoms about their own centre of geometry. */
class Gyration extends Component {
  get functionType(): string { return 'gyration'; }
  // cvc::init_as_distance: lower boundary 0
  lowerBoundary: number | null = 0.0;
  readonly type: ValueType = 'scalar';
  private readonly atomsGroup: AtomGroup;

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string, ctx: ComponentContext) {
    super();
    this.initBase(c);
    this.atomsGroup = this.group(atoms, c, 'atoms', cvName);
    if (this.atomsGroup.dummy) throw colvarsError('Error: the "atoms" group of a gyration component cannot be a dummy atom.');
    // gyration::init: without explicit fitting parameters the group is centred (f_ag_center) on a reference of one
    // point at the origin, so its positions are moved by -COG and then by (0, 0, 0); the fit gradients stay off
    if (this.atomsGroup.userDefinedFit) ctx.log('WARNING: explicit fitting parameters were provided for atom group "atoms".');
    else this.atomsGroup.enableCenter([[0, 0, 0]]);
  }

  calcValue(): void {
    // x = sqrt(sum of pos^2 / N) over the group's (fitted) positions, stored x of every atom, then y, then z
    const g = this.atomsGroup, n = g.ids.length;
    let r = 0.0;
    for (let i = 0; i < n; i++) r += g.px[i] * g.px[i];
    for (let i = 0; i < n; i++) r += g.py[i] * g.py[i];
    for (let i = 0; i < n; i++) r += g.pz[i] * g.pz[i];
    this.x[0] = Math.sqrt(r / n);
  }

  calcGradients(): void {
    const g = this.atomsGroup, n = g.ids.length;
    const drdx = 1.0 / (n * this.x[0]);
    for (let i = 0; i < n; i++) { g.gx[i] = drdx * g.px[i]; g.gy[i] = drdx * g.py[i]; g.gz[i] = drdx * g.pz[i]; }
  }
}

/** coordnum::switching_function: (1 - l2^(n/2)) / (1 - l2^(d/2)), with its log-derivative, the pair-list tolerance. */
const switchingFunction = (l2: number, en: number, ed: number, usePairlist: boolean, gradients: boolean, tol: number, out: { dFdl2: number }): number => {
  const en2 = Math.trunc(en / 2), ed2 = Math.trunc(ed / 2);
  const xn = integerPower(l2, en2), xd = integerPower(l2, ed2);
  const epsL2 = 1.0e-7;
  const h = l2 - 1.0;
  const en2r = en2, ed2r = ed2;
  let f0: number;
  if (Math.abs(h) < epsL2) {
    // order-2 Taylor expansion about l2 = 1
    const c0 = en2r / ed2r;
    const c1 = (en2r * (en2r - ed2r)) / (2.0 * ed2r);
    const c2 = (en2r * (en2r - ed2r) * (2.0 * en2r - ed2r - 3.0)) / (12.0 * ed2r);
    f0 = c0 + h * (c1 + h * c2);
  } else {
    f0 = (1.0 - xn) / (1.0 - xd);
  }
  let func: number, inv = 0;
  if (usePairlist) {
    inv = 1 / (1.0 - tol);
    func = (f0 - tol) * inv;
  } else {
    func = f0;
  }
  if (func < 0) return 0;
  if (gradients) {
    let logDeriv: number;
    if (Math.abs(h) < epsL2) {
      const g0 = 0.5 * (en2r - ed2r);
      const g1 = ((en2r - ed2r) * (en2r + ed2r - 6.0)) / 12.0;
      logDeriv = g0 + h * g1;
    } else {
      logDeriv = (ed2r * xd / ((1.0 - xd) * l2)) - (en2r * xn / ((1.0 - xn) * l2));
    }
    out.dFdl2 = usePairlist ? f0 * inv * logDeriv : func * logDeriv;
  }
  return func;
};

/**
 * colvar::coordnum and its kinds: coordNum (the sum over atom pairs of group1 and group2 of the switching function of
 * their distance), selfCoordNum (over the pairs i < j of group1) and groupCoord (between the two centres of mass).
 */
class CoordNum extends Component {
  get functionType(): string { return this.kind; }
  readonly type: ValueType = 'scalar';
  private readonly g1: AtomGroup;
  private readonly g2: AtomGroup | null;
  private readonly center1: boolean;
  private readonly center2: boolean;
  private r0 = [0, 0, 0];
  private invR0 = [0, 0, 0];
  private invR0sq = [0, 0, 0];
  private en = 6;
  private ed = 12;
  private tolerance = 0.0;
  private tolL2Max = 1.0e20;
  private pairlistFreq = 100;
  private pairlist: Uint8Array | null = null;

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string, ctx: ComponentContext, private readonly kind: 'coordNum' | 'selfCoordNum' | 'groupCoord' = 'coordNum') {
    super();
    // the default cutoff, 4 A in the units of the input (proxy->angstrom_to_internal)
    const r0 = 4.0 * ctx.angstrom;
    this.updateCutoffs([r0, r0, r0]);
    this.initBase(c);
    this.g1 = this.group(atoms, c, 'group1', cvName);
    if (this.g1.dummy) throw colvarsError('Error: group1 may not be a dummy atom');
    if (kind === 'selfCoordNum') {
      this.g2 = null;
      this.center1 = false;
      this.center2 = false;
    } else {
      const g2 = this.group(atoms, c, 'group2', cvName);
      this.g2 = g2;
      const shared = this.g1.ids.find((id) => g2.ids.includes(id));
      if (shared !== undefined) throw colvarsError(`Error: group1 and group2 share a common atom (number: ${shared})`);
      if (kind === 'coordNum') {
        const b1 = c.get('group1CenterOnly'), b2 = c.get('group2CenterOnly');
        const dummy2 = g2.dummy !== null;
        this.center1 = b1 !== undefined ? parseBool(b1, 'group1CenterOnly') : dummy2;
        this.center2 = b2 !== undefined ? parseBool(b2, 'group2CenterOnly') : dummy2;
      } else {
        // groupCoord: hard-coded centres of mass
        this.center1 = true;
        this.center2 = true;
      }
    }
    const cut = c.get('cutoff');
    const cut3 = c.get('cutoff3');
    if (cut3 !== undefined) {
      if (cut !== undefined) throw colvarsError('Error: cannot specify "cutoff" and "cutoff3" at the same time.');
      const v = splitValues(cut3);
      if (v.length !== 1 || !Array.isArray(v[0]) || v[0].length !== 3) throw colvarsError(`Error: could not read the vector of "cutoff3" from "${cut3.trim()}".`);
      // remove meaningless negative signs
      this.updateCutoffs(v[0].map((r) => (r < 0.0 ? r * -1.0 : r)));
    } else if (cut !== undefined) {
      const r = parseReal(cut, 'cutoff');
      this.updateCutoffs([r, r, r]);
    }
    const en = c.get('expNumer'), ed = c.get('expDenom');
    if (en !== undefined) this.en = parseInt10(en, 'expNumer');
    if (ed !== undefined) this.ed = parseInt10(ed, 'expDenom');
    if (this.en % 2 || this.ed % 2) throw colvarsError('Error: odd exponent(s) provided, can only use even ones.');
    if (this.en <= 0 || this.ed <= 0) throw colvarsError('Error: negative exponent(s) provided.');
    // every kind but groupCoord may use a pair list
    const tol = kind !== 'groupCoord' ? c.get('tolerance') : undefined;
    if (tol !== undefined) this.tolerance = parseReal(tol, 'tolerance');
    if (this.tolerance > 0) {
      this.computeTolL2Max();
      const pf = c.get('pairListFrequency');
      if (pf !== undefined) this.pairlistFreq = parseInt10(pf, 'pairListFrequency');
      if (!(this.pairlistFreq > 0)) throw colvarsError('Error: non-positive pairlistfrequency provided.');
      const n = this.g1.ids.length;
      const pairs = this.g2 === null ? (n * (n - 1)) / 2 : (this.center1 ? 1 : n) * (this.center2 ? 1 : this.g2.ids.length);
      this.pairlist = new Uint8Array(pairs).fill(1);
    }
    // coordnum::init: init_scalar_boundaries(0.0, num_pairs)
    const n1 = this.g1.ids.length;
    this.lowerBoundary = 0.0;
    this.upperBoundary = this.g2 === null ? Math.floor((n1 * (n1 - 1)) / 2) : (this.center1 ? 1 : n1) * (this.center2 ? 1 : this.g2.ids.length);
  }

  private updateCutoffs(r0: number[]): void {
    this.r0 = r0;
    this.invR0 = [1.0 / r0[0], 1.0 / r0[1], 1.0 / r0[2]];
    this.invR0sq = [this.invR0[0] * this.invR0[0], this.invR0[1] * this.invR0[1], this.invR0[2] * this.invR0[2]];
  }

  /** compute_tolerance_l2_max: the l2 where the tolerance-shifted switching function reaches 0 (Newton). */
  private computeTolL2Max(): void {
    let l2 = 1.001;
    const d = { dFdl2: 0.0 };
    for (let i = 0; i < 1000000; i++) {
      const F = switchingFunction(l2, this.en, this.ed, true, true, this.tolerance, d);
      if (Math.abs(F) < 1.0e-6 || Math.abs(d.dFdl2) < 1.0e-9) break;
      l2 -= F / d.dFdl2;
    }
    this.tolL2Max = l2;
  }

  /** The pair term of compute_pair_coordnum: F, with the gradient G added to (g1, i) negated and to (g2, j). */
  private pair(p1: number[], p2: number[], usePl: boolean, diff: number[], d: { dFdl2: number }, G: number[]): number {
    this.bc.distance(p1, p2, diff);
    const sx = diff[0] * this.invR0[0], sy = diff[1] * this.invR0[1], sz = diff[2] * this.invR0[2];
    const l2 = sx * sx + sy * sy + sz * sz;
    if (usePl && l2 > this.tolL2Max) return -1;
    d.dFdl2 = 0.0;
    const F = switchingFunction(l2, this.en, this.ed, usePl, true, this.tolerance, d);
    if (F > 0.0) {
      G[0] = d.dFdl2 * ((2.0 * this.invR0sq[0]) * diff[0]);
      G[1] = d.dFdl2 * ((2.0 * this.invR0sq[1]) * diff[1]);
      G[2] = d.dFdl2 * ((2.0 * this.invR0sq[2]) * diff[2]);
    }
    return F;
  }

  calcValue(stepRelative: number): void {
    const usePl = this.pairlist !== null;
    const rebuild = usePl && stepRelative % this.pairlistFreq === 0;
    if (this.g2 === null) { this.selfLoop(usePl, rebuild); return; }
    const g1 = this.g1, g2 = this.g2;
    // cvc::read_data reset the gradients (AtomGroup.calc); the loop sums the pair terms into them
    const n1 = this.center1 ? 1 : g1.ids.length, n2 = this.center2 ? 1 : g2.ids.length;
    const com1 = g1.com, com2 = g2.com;
    const cg1 = [0.0, 0.0, 0.0], cg2 = [0.0, 0.0, 0.0];
    const diff = [0, 0, 0];
    const p1 = [0, 0, 0], p2 = [0, 0, 0];
    const d = { dFdl2: 0.0 };
    let x = 0.0;
    let k = 0;
    for (let i = 0; i < n1; i++) {
      if (this.center1) { p1[0] = com1[0]; p1[1] = com1[1]; p1[2] = com1[2]; } else { p1[0] = g1.px[i]; p1[1] = g1.py[i]; p1[2] = g1.pz[i]; }
      for (let j = 0; j < n2; j++) {
        if (this.center2) { p2[0] = com2[0]; p2[1] = com2[1]; p2[2] = com2[2]; } else { p2[0] = g2.px[j]; p2[1] = g2.py[j]; p2[2] = g2.pz[j]; }
        const within = usePl ? (this.pairlist![k] === 1 || rebuild) : true;
        let partial = 0.0;
        if (within) {
          this.bc.distance(p1, p2, diff);
          const sx = diff[0] * this.invR0[0], sy = diff[1] * this.invR0[1], sz = diff[2] * this.invR0[2];
          const l2 = sx * sx + sy * sy + sz * sz;
          if (!(usePl && l2 > this.tolL2Max)) {
            d.dFdl2 = 0.0;
            const F = switchingFunction(l2, this.en, this.ed, usePl, true, this.tolerance, d);
            if (F > 0.0) {
              const Gx = d.dFdl2 * ((2.0 * this.invR0sq[0]) * diff[0]);
              const Gy = d.dFdl2 * ((2.0 * this.invR0sq[1]) * diff[1]);
              const Gz = d.dFdl2 * ((2.0 * this.invR0sq[2]) * diff[2]);
              if (this.center1) { cg1[0] += -1.0 * Gx; cg1[1] += -1.0 * Gy; cg1[2] += -1.0 * Gz; } else { g1.gx[i] += -1.0 * Gx; g1.gy[i] += -1.0 * Gy; g1.gz[i] += -1.0 * Gz; }
              if (this.center2) { cg2[0] += Gx; cg2[1] += Gy; cg2[2] += Gz; } else { g2.gx[j] += Gx; g2.gy[j] += Gy; g2.gz[j] += Gz; }
            }
            partial = F;
          }
        }
        if (usePl && rebuild) this.pairlist![k] = partial > 0.0 ? 1 : 0;
        x += partial;
        if (usePl) k++;
      }
    }
    this.x[0] = x;
    if (this.center1) g1.setWeightedGradient(cg1);
    if (this.center2) g2.setWeightedGradient(cg2);
  }

  /** selfcoordnum_sequential_loop: the pairs i < j of group1, in order. */
  private selfLoop(usePl: boolean, rebuild: boolean): void {
    const g = this.g1, n = g.ids.length;
    const diff = [0, 0, 0], p1 = [0, 0, 0], p2 = [0, 0, 0], G = [0, 0, 0];
    const d = { dFdl2: 0.0 };
    let x = 0.0;
    let k = 0;
    for (let i = 0; i < n - 1; i++) {
      p1[0] = g.px[i]; p1[1] = g.py[i]; p1[2] = g.pz[i];
      for (let j = i + 1; j < n; j++) {
        p2[0] = g.px[j]; p2[1] = g.py[j]; p2[2] = g.pz[j];
        const within = usePl ? (this.pairlist![k] === 1 || rebuild) : true;
        let partial = 0.0;
        if (within) {
          const F = this.pair(p1, p2, usePl, diff, d, G);
          if (F > 0.0) {
            g.gx[i] += -1.0 * G[0]; g.gy[i] += -1.0 * G[1]; g.gz[i] += -1.0 * G[2];
            g.gx[j] += G[0]; g.gy[j] += G[1]; g.gz[j] += G[2];
          }
          partial = F < 0 ? 0.0 : F;
        }
        if (usePl && rebuild) this.pairlist![k] = partial > 0.0 ? 1 : 0;
        x += partial;
        if (usePl) k++;
      }
    }
    this.x[0] = x;
  }
}

/** What a component needs from the module: the unit of length (proxy->angstrom_to_internal). */
export interface ComponentContext {
  /** force->angstrom of the unit style. */
  angstrom: number;
  /** cvm::log. */
  log: (text: string) => void;
}

/** The components of this port, and the ones of the library it refuses. */
/**
 * The orientation components (colvarcomp_rotations.cpp): the optimal rotation q of the reference positions (centred on
 * their centre of geometry) onto the group's positions shifted by the group's centre of geometry, and the gradient of a
 * function of q through the derivative of the leading eigenvector (colvar_rotation_derivative.h: prepare_derivative,
 * project_force_to_C_from_dxdq, project_force_to_group2).
 */
abstract class OrientationBase extends Component {
  readonly type: ValueType = 'scalar';
  protected readonly atomsGroup: AtomGroup;
  private readonly refX: Float64Array; private readonly refY: Float64Array; private readonly refZ: Float64Array;
  /** rot.q, and the eigenvalues and eigenvectors (rows) of the overlap matrix. */
  protected readonly q = [1, 0, 0, 0];
  /** closestToQuaternion (default 1 0 0 0). */
  protected refQuat = [1.0, 0.0, 0.0, 0.0];
  private L: number[] = [0, 0, 0, 0];
  private Q: number[][] = [];
  /** shifted_pos: the positions about their centre of geometry. */
  private readonly sx: Float64Array; private readonly sy: Float64Array; private readonly sz: Float64Array;

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string, ctx: ComponentContext) {
    super();
    this.setupType();
    this.initBase(c);
    const g = this.group(atoms, c, 'atoms', cvName);
    this.atomsGroup = g;
    if (g.dummy || g.ids.length === 0) throw colvarsError('Error: no atoms defined for atom group "atoms".');
    let ref = readPositions(c, 'refPositions') ?? [];
    if (ref.length) {
      ctx.log('Using reference positions from input file.');
      if (ref.length !== g.ids.length) throw colvarsError('Error: reference positions do not match the number of requested atoms.');
    }
    // a file replaces the positions given in the input
    ref = readPositionsFile(c, atoms.io, g.ids) ?? ref;
    if (!ref.length) throw colvarsError('Error: must define a set of reference coordinates.');
    // the reference centred on its centre of geometry (ref_cog /= size, then ref_pos[i] -= ref_cog)
    const n = ref.length;
    let gx = 0.0, gy = 0.0, gz = 0.0;
    for (const r of ref) { gx += r[0]; gy += r[1]; gz += r[2]; }
    gx /= n; gy /= n; gz /= n;
    this.sx = new Float64Array(n); this.sy = new Float64Array(n); this.sz = new Float64Array(n);
    this.refX = Float64Array.from(ref, (r) => r[0] - gx); this.refY = Float64Array.from(ref, (r) => r[1] - gy); this.refZ = Float64Array.from(ref, (r) => r[2] - gz);
    const cq = c.get('closestToQuaternion');
    if (cq !== undefined) {
      const v = splitValues(cq);
      if (v.length !== 1 || !Array.isArray(v[0]) || v[0].length !== 4) throw colvarsError(`Error: could not read the quaternion of "closestToQuaternion" from "${cq.trim()}".`);
      this.refQuat = [...v[0]];
    }
  }

  /** The value type, boundaries and periodicity of the subclass (its constructor chain). */
  protected setupType(): void {}

  /** calc_value's fit: shifted = pos - cog, rot.calc_optimal_rotation_soa(ref, shifted). */
  protected fit(): void {
    const g = this.atomsGroup;
    const n = g.ids.length;
    // positions_shifted(-cog)
    const tx = -1.0 * g.cog[0], ty = -1.0 * g.cog[1], tz = -1.0 * g.cog[2];
    for (let i = 0; i < n; i++) { this.sx[i] = g.px[i] + tx; this.sy[i] = g.py[i] + ty; this.sz[i] = g.pz[i] + tz; }
    const r = optimalRotation([this.refX, this.refY, this.refZ], [this.sx, this.sy, this.sz], n);
    this.L = r.L;
    this.Q = r.Q;
    for (let k = 0; k < 4; k++) this.q[k] = r.q[k];
  }

  /**
   * The gradients of x on the atoms from dx/dq: prepare_derivative(use_dq) (tmp_Q0Q0_L[p][i][j] = sum over k = 1..3 of
   * (Qk[i] Q0[j]) / (L0 - Lk) Qk[p]), project_force_to_C_from_dxdqi for each listed component of q (summed), then
   * project_force_to_group2 with the centred reference.
   */
  protected gradientsFrom(dxdq: number[], only0 = false): void {
    const C = this.dxdC(dxdq, only0);
    const g = this.atomsGroup;
    for (let ia = 0; ia < g.ids.length; ia++) {
      const a1x = this.refX[ia], a1y = this.refY[ia], a1z = this.refZ[ia];
      g.gx[ia] = C[0] * a1x + C[3] * a1y + C[6] * a1z;
      g.gy[ia] = C[1] * a1x + C[4] * a1y + C[7] * a1z;
      g.gz[ia] = C[2] * a1x + C[5] * a1y + C[8] * a1z;
    }
  }

  /** project_force_to_group2 for atom ia of the 3x3 matrix C (row-major). */
  protected toGroup2(ia: number, C: number[]): number[] {
    const a1x = this.refX[ia], a1y = this.refY[ia], a1z = this.refZ[ia];
    return [C[0] * a1x + C[3] * a1y + C[6] * a1z, C[1] * a1x + C[4] * a1y + C[7] * a1z, C[2] * a1x + C[5] * a1y + C[8] * a1z];
  }

  /** prepare_derivative(use_dq) and project_force_to_C_from_dxdq (or only its q0 term). */
  protected dxdC(dxdq: number[], only0 = false): number[] { return projectDxdqToC(this.Q, this.L, dxdq, only0); }
}

/**
 * colvar::orientation: the optimal rotation itself, a unit quaternion (q or -q, whichever is closer to
 * closestToQuaternion); a force on it reaches the atoms through the derivative of q (apply_force).
 */
class Orientation extends OrientationBase {
  get functionType(): string { return 'orientation'; }
  readonly type: ValueType = 'quaternion';
  explicitGradient = false;
  x = new Float64Array(4);

  calcValue(): void {
    this.fit();
    const q = this.q, r = this.refQuat;
    const sign = q[0] * r[0] + q[1] * r[1] + q[2] * r[2] + q[3] * r[3] >= 0.0 ? 1.0 : -1.0;
    for (let k = 0; k < 4; k++) this.x[k] = sign === 1.0 ? q[k] : -1.0 * q[k];
  }

  applyForce(f: Float64Array): void {
    const g = this.atomsGroup;
    if (g.noforce) return;
    const q = this.q, r = this.refQuat;
    const sign = q[0] * r[0] + q[1] * r[1] + q[2] * r[2] + q[3] * r[3] >= 0.0 ? 1.0 : -1.0;
    const C = this.dxdC([f[0], f[1], f[2], f[3]]);
    g.applyAtomForces((add) => {
      for (let ia = 0; ia < g.ids.length; ia++) {
        const v = this.toGroup2(ia, C);
        add(ia, sign * v[0], sign * v[1], sign * v[2]);
      }
    });
  }

  dist2(a: Float64Array, b: Float64Array): number { return quaternionDist2(a, b); }
  dist2Lgrad(a: Float64Array, b: Float64Array): Float64Array { return quaternionDist2Grad(a, b); }
  wrap(): void {}
}

/** colvar::orientation_angle: 2 acos(|q0|) in degrees. */
class OrientationAngle extends OrientationBase {
  get functionType(): string { return 'orientationAngle'; }
  protected setupType(): void { this.lowerBoundary = 0.0; this.upperBoundary = 180.0; }
  calcValue(): void {
    this.fit();
    const q0 = this.q[0];
    this.x[0] = q0 >= 0.0 ? (180.0 / Math.PI) * 2.0 * acos(q0) : (180.0 / Math.PI) * 2.0 * acos(-1.0 * q0);
  }
  calcGradients(): void {
    const q0 = this.q[0];
    const sign = q0 >= 0.0 ? 1.0 : -1.0;
    const dxdq0 = sign * (q0 * q0 < 1.0 ? (180.0 / Math.PI) * -2.0 / Math.sqrt(1.0 - q0 * q0) : 0.0);
    this.gradientsFrom([dxdq0, 0, 0, 0], true);
  }
}

/** colvar::orientation_proj: 2 q0^2 - 1. */
class OrientationProj extends OrientationBase {
  get functionType(): string { return 'orientationProj'; }
  protected setupType(): void { this.lowerBoundary = 0.0; this.upperBoundary = 1.0; }
  calcValue(): void {
    this.fit();
    this.x[0] = 2.0 * this.q[0] * this.q[0] - 1.0;
  }
  calcGradients(): void {
    this.gradientsFrom([2.0 * 2.0 * this.q[0], 0, 0, 0], true);
  }
}

/** colvar::tilt: rotation::cos_theta(axis), the cosine of the tilt about the axis (default z, normalized). */
class Tilt extends OrientationBase {
  get functionType(): string { return 'tilt'; }
  protected axis = [0.0, 0.0, 1.0];
  protected setupType(): void { this.lowerBoundary = -1.0; this.upperBoundary = 1.0; }

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string, ctx: ComponentContext) {
    super(atoms, c, cvName, ctx);
    const ax = c.get('axis');
    if (ax !== undefined) {
      const v = splitValues(ax);
      if (v.length !== 1 || !Array.isArray(v[0]) || v[0].length !== 3) throw colvarsError(`Error: could not read the vector of "axis" from "${ax.trim()}".`);
      this.axis = [...v[0]];
    }
    const a = this.axis;
    const n2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    if (n2 !== 1.0) {
      const nrm = Math.sqrt(n2);
      this.axis = [a[0] / nrm, a[1] / nrm, a[2] / nrm];
      ctx.log(`Normalizing rotation axis to ( ${this.axis.join(' , ')} ).`);
    }
  }

  protected iprod(): number {
    const a = this.axis, q = this.q;
    return a[0] * q[1] + a[1] * q[2] + a[2] * q[3];
  }

  calcValue(): void {
    this.fit();
    const q0 = this.q[0];
    const alpha = (180.0 / Math.PI) * 2.0 * Math.atan2(this.iprod(), q0);
    const cosSpin2 = libmCos(alpha * (Math.PI / 180.0) * 0.5);
    const cosTheta2 = cosSpin2 !== 0.0 ? q0 / cosSpin2 : 0.0;
    this.x[0] = 2.0 * (cosTheta2 * cosTheta2) - 1.0;
  }

  calcGradients(): void {
    // rotation::dcos_theta_dq
    const q0 = this.q[0], a = this.axis;
    const iprod = this.iprod();
    const cosSpin2 = libmCos(Math.atan2(iprod, q0));
    let d: number[];
    if (q0 !== 0.0) {
      const d0 = (4.0 * q0 / (cosSpin2 * cosSpin2)) * (1.0 - (iprod * iprod) / (q0 * q0) / (1.0 + (iprod * iprod) / (q0 * q0)));
      const dn = (4.0 * q0 / (cosSpin2 * cosSpin2) * (iprod / q0) / (1.0 + (iprod * iprod) / (q0 * q0)));
      d = [d0, dn * a[0], dn * a[1], dn * a[2]];
    } else {
      const dn = (4.0 / (cosSpin2 * cosSpin2 * iprod));
      d = [0.0, dn * a[0], dn * a[1], dn * a[2]];
    }
    this.gradientsFrom(d);
  }
}

/** colvar::spin_angle: rotation::spin_angle(axis) in degrees, periodic (period 360). */
class SpinAngle extends Tilt {
  get functionType(): string { return 'spinAngle'; }
  protected setupType(): void {
    // cvc::init_as_periodic_angle
    this.periodic = true;
    this.period = 360.0;
    this.lowerBoundary = -180.0;
    this.upperBoundary = 180.0;
  }
  protected periodicAvailable(): boolean { return true; }

  calcValue(): void {
    this.fit();
    let alpha = (180.0 / Math.PI) * 2.0 * Math.atan2(this.iprod(), this.q[0]);
    while (alpha > 180.0) alpha -= 360;
    while (alpha < -180.0) alpha += 360;
    this.x[0] = alpha;
    this.wrap(this.x);
  }

  calcGradients(): void {
    // rotation::dspin_angle_dq
    const q0 = this.q[0], a = this.axis;
    const iprod = this.iprod();
    let d: number[];
    if (q0 !== 0.0) {
      const dspindx = (180.0 / Math.PI) * 2.0 * (1.0 / (1.0 + (iprod * iprod) / (q0 * q0)));
      d = [dspindx * (iprod * -1.0 / (q0 * q0)), dspindx * ((1.0 / q0) * a[0]), dspindx * ((1.0 / q0) * a[1]), dspindx * ((1.0 / q0) * a[2])];
    } else {
      d = [(180.0 / Math.PI) * 2.0 * (-1.0 / iprod), 0.0, 0.0, 0.0];
    }
    this.gradientsFrom(d);
  }
}

/** colvar::euler_phi, euler_psi and euler_theta: the Euler angles of the optimal rotation, in degrees. */
abstract class EulerAngle extends OrientationBase {
  protected setupType(): void {
    // eulerPhi and eulerPsi: cvc::init_as_periodic_angle
    this.periodic = true;
    this.period = 360.0;
    this.lowerBoundary = -180.0;
    this.upperBoundary = 180.0;
  }
  protected periodicAvailable(): boolean { return true; }

  calcValue(): void {
    this.fit();
    const [q0, q1, q2, q3] = this.q;
    if (this.functionType === 'eulerPhi') this.x[0] = Math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2)) * (180.0 / Math.PI);
    else if (this.functionType === 'eulerPsi') this.x[0] = Math.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3)) * (180.0 / Math.PI);
    else this.x[0] = Math.asin(2 * (q0 * q2 - q3 * q1)) * (180.0 / Math.PI);
  }

  calcGradients(): void {
    const [q0, q1, q2, q3] = this.q;
    let d: number[];
    if (this.functionType === 'eulerPhi') {
      const den = (2 * q0 * q1 + 2 * q2 * q3) * (2 * q0 * q1 + 2 * q2 * q3) + (-2 * q1 * q1 - 2 * q2 * q2 + 1) * (-2 * q1 * q1 - 2 * q2 * q2 + 1);
      d = [
        (180.0 / Math.PI) * 2 * q1 * (-2 * q1 * q1 - 2 * q2 * q2 + 1) / den,
        (180.0 / Math.PI) * (2 * q0 * (-2 * q1 * q1 - 2 * q2 * q2 + 1) - 4 * q1 * (-2 * q0 * q1 - 2 * q2 * q3)) / den,
        (180.0 / Math.PI) * (-4 * q2 * (-2 * q0 * q1 - 2 * q2 * q3) + 2 * q3 * (-2 * q1 * q1 - 2 * q2 * q2 + 1)) / den,
        (180.0 / Math.PI) * 2 * q2 * (-2 * q1 * q1 - 2 * q2 * q2 + 1) / den,
      ];
    } else if (this.functionType === 'eulerPsi') {
      const den = (2 * q0 * q3 + 2 * q1 * q2) * (2 * q0 * q3 + 2 * q1 * q2) + (-2 * q2 * q2 - 2 * q3 * q3 + 1) * (-2 * q2 * q2 - 2 * q3 * q3 + 1);
      d = [
        (180.0 / Math.PI) * 2 * q3 * (-2 * q2 * q2 - 2 * q3 * q3 + 1) / den,
        (180.0 / Math.PI) * 2 * q2 * (-2 * q2 * q2 - 2 * q3 * q3 + 1) / den,
        (180.0 / Math.PI) * (2 * q1 * (-2 * q2 * q2 - 2 * q3 * q3 + 1) - 4 * q2 * (-2 * q0 * q3 - 2 * q1 * q2)) / den,
        (180.0 / Math.PI) * (2 * q0 * (-2 * q2 * q2 - 2 * q3 * q3 + 1) - 4 * q3 * (-2 * q0 * q3 - 2 * q1 * q2)) / den,
      ];
    } else {
      const den = Math.sqrt(1 - (2 * q0 * q2 - 2 * q1 * q3) * (2 * q0 * q2 - 2 * q1 * q3));
      d = [(180.0 / Math.PI) * 2 * q2 / den, (180.0 / Math.PI) * -2 * q3 / den, (180.0 / Math.PI) * 2 * q0 / den, (180.0 / Math.PI) * -2 * q1 / den];
    }
    this.gradientsFrom(d);
  }
}

class EulerPhi extends EulerAngle { get functionType(): string { return 'eulerPhi'; } }
class EulerPsi extends EulerAngle { get functionType(): string { return 'eulerPsi'; } }
/** colvar::euler_theta: cvc::init_as_angle, not periodic. */
class EulerTheta extends EulerAngle {
  get functionType(): string { return 'eulerTheta'; }
  protected setupType(): void { this.lowerBoundary = 0.0; this.upperBoundary = 180.0; }
  protected periodicAvailable(): boolean { return false; }
}

/**
 * colvar::rmsd: the RMSD of the group "atoms" from refPositions after the optimal fit (by default the group is
 * centred and rotated onto the reference: rmsd::init enables f_ag_center and f_ag_rotate, and the fit gradients are
 * off since they cancel in the gradients), the minimum over the atomPermutation lists; gradients 2 (x - ref) /
 * (2 N rmsd), rotated back to the lab frame when the forces are applied.
 */
class Rmsd extends Component {
  get functionType(): string { return 'rmsd'; }
  readonly type: ValueType = 'scalar';
  // cvc::init_as_distance: lower boundary 0
  lowerBoundary: number | null = 0.0;
  private readonly atomsGroup: AtomGroup;
  /** The reference positions (not centred) of each permutation, the identity first. */
  private readonly refs: number[][][] = [];
  private best = 0;

  constructor(atoms: ColvarsAtoms, c: Conf, cvName: string, ctx: ComponentContext) {
    super();
    this.initBase(c);
    const g = this.group(atoms, c, 'atoms', cvName);
    this.atomsGroup = g;
    if (g.dummy || g.ids.length === 0) throw colvarsError('Error: no atoms defined for atom group "atoms".');
    // the file is looked up only without refPositions (with both, check_keywords finds refPositionsFile unread)
    const given = readPositions(c, 'refPositions');
    if (given !== undefined && given.length !== g.ids.length) {
      throw colvarsError(`Error: the number of reference positions provided (${given.length}) does not match the number of atoms of group "atoms" (${g.ids.length}).`);
    }
    const ref = given ?? readPositionsFile(c, atoms.io, g.ids);
    if (ref === undefined) throw colvarsError('Error: no reference positions for RMSD; use either refPositions of refPositionsFile.');
    if (g.userDefinedFit) ctx.log('WARNING: explicit fitting parameters were provided for atom group "atoms".');
    else {
      ctx.log('Enabling "centerToReference" and "rotateToReference", to minimize RMSD before calculating it as a variable: if this is not the desired behavior, disable them explicitly within the "atoms" block.');
      g.enableFit(ref);
      ctx.log('This is a standard minimum RMSD, derivatives of the optimal rotation will not be computed as they cancel out in the gradients.');
    }
    // init_permutation: each atomPermutation lists the atom numbers in the order matching the reference positions
    this.refs.push(ref);
    for (const pc of c.all('atomPermutation')) {
      if (pc.trim() === '') continue;
      const perm: number[] = [];
      for (const t of pc.trim().split(/\s+/)) {
        const id = parseInt10(t, 'atomPermutation');
        // As native LAMMPS does (lib/colvars/colvarcomp_distances.cpp init_permutation at b332f28): the group's ids are
        // the LAMMPS atom numbers, but the lookup is "std::find(ids.begin(), ids.end(), index-1)", so each entry
        // names its atom as atom number + 1
        const ia = g.ids.indexOf(id - 1);
        if (ia < 0) throw colvarsError(`Error: atom id ${id} is not a member of group "atoms".`);
        if (perm.includes(ia)) throw colvarsError(`Error: atom id ${id} is mentioned more than once in atomPermutation list.`);
        perm.push(ia);
      }
      if (perm.length !== g.ids.length) throw colvarsError(`Error: symmetry permutation in input contains ${perm.length} indices, but group "atoms" contains ${g.ids.length} atoms.`);
      this.refs.push(perm.map((k) => ref[k]));
    }
  }

  calcValue(): void {
    const g = this.atomsGroup;
    const n = g.ids.length;
    // permutation_msds, then the first minimum (std::min_element)
    let bestMsd = 0.0;
    this.refs.forEach((ref, ip) => {
      let msd = 0;
      for (let ia = 0; ia < n; ia++) {
        const dx = g.px[ia] - ref[ia][0], dy = g.py[ia] - ref[ia][1], dz = g.pz[ia] - ref[ia][2];
        msd += dx * dx + dy * dy + dz * dz;
      }
      if (ip === 0 || msd < bestMsd) { bestMsd = msd; this.best = ip; }
    });
    let x = bestMsd;
    x /= n;
    this.x[0] = Math.sqrt(x);
  }

  calcGradients(): void {
    const g = this.atomsGroup;
    const n = g.ids.length;
    const drmsddx2 = this.x[0] > 0.0 ? 0.5 / (this.x[0] * n) : 0.0;
    const ref = this.refs[this.best];
    const a = drmsddx2 * 2.0;
    for (let ia = 0; ia < n; ia++) {
      g.gx[ia] = a * (g.px[ia] - ref[ia][0]);
      g.gy[ia] = a * (g.py[ia] - ref[ia][1]);
      g.gz[ia] = a * (g.pz[ia] - ref[ia][2]);
    }
  }
}

/**
 * The supported components, in the order colvar::init_components reads the types (a colvar's components, and so the
 * order of their sum, follow it): distance, distanceVec, cartesian, distanceZ, distanceXY, coordNum, selfCoordNum,
 * groupCoord, angle, dihedral, orientation, orientationAngle, orientationProj, tilt, spinAngle, rmsd, gyration, eulerPhi, eulerPsi,
 * eulerTheta.
 */
const COMPONENTS: Record<string, (atoms: ColvarsAtoms, c: Conf, cvName: string, ctx: ComponentContext) => Component> = {
  distance: (a, c, n) => new Distance(a, c, n),
  distancevec: (a, c, n) => new DistanceVec(a, c, n),
  cartesian: (a, c, n) => new Cartesian(a, c, n),
  distancez: (a, c, n) => new DistanceZ(a, c, n),
  distancexy: (a, c, n) => new DistanceXY(a, c, n),
  coordnum: (a, c, n, x) => new CoordNum(a, c, n, x),
  selfcoordnum: (a, c, n, x) => new CoordNum(a, c, n, x, 'selfCoordNum'),
  groupcoord: (a, c, n, x) => new CoordNum(a, c, n, x, 'groupCoord'),
  angle: (a, c, n) => new Angle(a, c, n),
  dihedral: (a, c, n) => new Dihedral(a, c, n),
  orientation: (a, c, n, x) => new Orientation(a, c, n, x),
  orientationangle: (a, c, n, x) => new OrientationAngle(a, c, n, x),
  orientationproj: (a, c, n, x) => new OrientationProj(a, c, n, x),
  tilt: (a, c, n, x) => new Tilt(a, c, n, x),
  spinangle: (a, c, n, x) => new SpinAngle(a, c, n, x),
  rmsd: (a, c, n, x) => new Rmsd(a, c, n, x),
  gyration: (a, c, n, x) => new Gyration(a, c, n, x),
  eulerphi: (a, c, n, x) => new EulerPhi(a, c, n, x),
  eulerpsi: (a, c, n, x) => new EulerPsi(a, c, n, x),
  eulertheta: (a, c, n, x) => new EulerTheta(a, c, n, x),
};
const LIBRARY_COMPONENTS = [
  'distanceDir', 'distanceInv', 'distancePairs', 'dipoleMagnitude', 'dipoleAngle',
  'hBond', 'eigenvector', 'inertia',
  'inertiaZ', 'alpha', 'dihedralPC',
  'polarTheta', 'polarPhi', 'linearCombination', 'customColvar', 'neuralNetwork', 'mapTotal', 'aspathCV', 'azpathCV',
  'gspath', 'gzpath', 'gspathCV', 'gzpathCV', 'dipoleDirection',
  'alchLambda', 'alchFLambda', 'componentDistance', 'distanceEuler',
];
const COMPONENT_NAMES = 'distance, distanceVec, distanceZ, distanceXY, angle, dihedral, cartesian, gyration, coordNum, selfCoordNum, groupCoord, rmsd, orientation, orientationAngle, orientationProj, tilt, spinAngle, eulerPhi, eulerPsi, eulerTheta';

/** One collective variable. */
export class Colvar {
  name: string;
  width = 1.0;
  readonly cvcs: Component[] = [];
  type: ValueType = 'scalar';
  x = new Float64Array(1);
  /** The bias forces summed (fb) and the force applied (f). */
  fb = new Float64Array(1);
  f = new Float64Array(1);
  homogeneous = true;
  /** f_cv_periodic. */
  periodic = false;
  /** A bias applies forces to this colvar (f_cv_apply_force). */
  applyForceFlag = false;
  outputValue = true;
  outputAppliedForce = false;
  /** The value last read from an input state file (x_restart), checked once (after_restart). */
  xRestart: Float64Array | null = null;
  /** colvar::period of a periodic colvar (the components' period), 0 otherwise. */
  period = 0.0;
  /**
   * Grid parameters (colvar::init_grid_parameters): the boundaries, default 0 and width ("Default to 1-wide grids"),
   * f_cv_lower_boundary / f_cv_upper_boundary, the hard boundaries and expandBoundaries.
   */
  lowerBoundary = 0.0;
  upperBoundary = 1.0;
  lowerBoundaryOn = false;
  upperBoundaryOn = false;
  hardLower = false;
  hardUpper = false;
  expandBoundaries = false;

  constructor(atoms: ColvarsAtoms, conf: string, index: number, existing: (name: string) => boolean, ctx: ComponentContext) {
    const c = new Conf(conf);
    const nm = c.get('name');
    this.name = nm !== undefined ? nm.trim() : `colvar${index}`;
    if (existing(this.name)) throw colvarsError(`Error: this colvar cannot have the same name, "${this.name}", as another colvar.`);
    const w = c.get('width');
    if (w !== undefined) {
      this.width = parseReal(w, 'width');
      if (!(this.width > 0.0)) throw colvarsError('Error: "width" must be positive.');
    }
    // the grid parameters are read here and applied once the components are known (init_grid_parameters)
    const lbText = c.get('lowerBoundary'), ubText = c.get('upperBoundary');
    const lbIn = lbText !== undefined ? parseReal(lbText, 'lowerBoundary') : undefined;
    const ubIn = ubText !== undefined ? parseReal(ubText, 'upperBoundary') : undefined;
    const hlText = c.get('hardLowerBoundary'), huText = c.get('hardUpperBoundary'), exText = c.get('expandBoundaries');
    const hlIn = hlText !== undefined ? parseBool(hlText, 'hardLowerBoundary') : undefined;
    const huIn = huText !== undefined ? parseBool(huText, 'hardUpperBoundary') : undefined;
    if (exText !== undefined) this.expandBoundaries = parseBool(exText, 'expandBoundaries');
    const ov = c.get('outputValue');
    if (ov !== undefined) this.outputValue = parseBool(ov, 'outputValue');
    const oa = c.get('outputAppliedForce');
    if (oa !== undefined) this.outputAppliedForce = parseBool(oa, 'outputAppliedForce');
    for (const k of ['outputVelocity', 'outputEnergy', 'outputTotalForce', 'extendedLagrangian', 'subtractAppliedForce', 'runAve', 'corrFunc', 'outputSystemForce', 'hardLowerBoundary_']) {
      const v = c.get(k);
      if (v !== undefined && parseBool(v, k)) throw colvarsError(`Error: the colvar option "${k}" is not supported by the browser engine.`);
    }
    for (const k of ['timeStepFactor']) {
      const v = c.get(k);
      if (v !== undefined && parseInt10(v, k) !== 1) throw colvarsError(`Error: the colvar option "${k}" other than 1 is not supported by the browser engine.`);
    }
    for (const k of ['scriptedFunction', 'customFunction', 'lowerWall', 'upperWall', 'lowerWallConstant', 'upperWallConstant']) {
      if (c.get(k) !== undefined) throw colvarsError(`Error: the colvar option "${k}" is not supported by the browser engine.`);
    }
    // colvar::init_components: every component keyword of the block, in the library's order of types
    for (const key of c.blockKeys()) {
      if (Object.hasOwn(COMPONENTS, key.toLowerCase())) continue;
      if (LIBRARY_COMPONENTS.some((n) => n.toLowerCase() === key.toLowerCase())) {
        throw colvarsError(`Error: the Colvars component "${key}" is not supported by the browser engine (supported: ${COMPONENT_NAMES}).`);
      }
    }
    for (const [lower, make] of Object.entries(COMPONENTS)) {
      for (const v of c.all(lower)) {
        const cc = new Conf(v);
        const cvc = make(atoms, cc, this.name, ctx);
        // init_components_type: the component must have read every keyword of its block
        cc.check(`component "${cvc.functionType}" of colvar "${this.name}"`);
        this.cvcs.push(cvc);
      }
    }
    c.check(`colvar "${this.name}"`);
    if (this.cvcs.length === 0) throw colvarsError(`Error: no valid components were provided for this collective variable.`);
    const t0 = this.cvcs[0].type;
    for (const cvc of this.cvcs) {
      if (cvc.type !== t0) throw colvarsError(`Error: you are combining components of different types ("${TYPE_DESC[t0]}" and "${TYPE_DESC[cvc.type]}") in colvar "${this.name}".`);
      if (t0 !== 'scalar' && cvc.exponent !== 1) throw colvarsError('Error: cannot use a non-unit exponent (componentExp) for a non-scalar component.');
    }
    this.type = t0;
    // f_cv_linear and f_cv_homogeneous
    let linear = true;
    for (const cvc of this.cvcs) if (cvc.exponent !== 1) linear = false;
    let homogeneous = linear;
    for (const cvc of this.cvcs) if (Math.abs(Math.abs(cvc.coeff) - 1.0) > 1.0e-10) homogeneous = false;
    this.homogeneous = homogeneous;
    // f_cv_periodic: a homogeneous colvar whose components are all periodic with one period
    if (homogeneous && this.cvcs[0].periodic) {
      const period = this.cvcs[0].period;
      this.periodic = this.cvcs.every((cvc) => cvc.periodic && cvc.period === period);
    }
    if (this.periodic) this.period = this.cvcs[0].period;
    const size = this.cvcs[0].x.length;
    if (this.type === 'vector') for (const cvc of this.cvcs) if (cvc.x.length !== size) throw colvarsError(`Error: the components of colvar "${this.name}" have different sizes.`);
    this.x = new Float64Array(size);
    this.initGridParameters(lbIn, ubIn, hlIn, huIn);
    this.fb = new Float64Array(size);
    this.f = new Float64Array(size);
  }

  /**
   * colvar::init_grid_parameters for a scalar colvar: a single component (f_cv_single_cvc: one homogeneous component
   * with coefficient 1 and exponent 1) gives its intrinsic boundaries, which are hard; a user boundary farther than
   * colvar_boundaries_tol (1e-10 widths) from the intrinsic one is not hard; hardLowerBoundary and hardUpperBoundary
   * set the features; then check_grid_parameters.
   */
  private initGridParameters(lbIn: number | undefined, ubIn: number | undefined, hlIn: boolean | undefined, huIn: boolean | undefined): void {
    this.lowerBoundary = 0.0;
    this.upperBoundary = this.width;
    if (this.type !== 'scalar') return;
    const single = this.cvcs.length === 1 && this.homogeneous && Math.abs(this.cvcs[0].coeff - 1.0) < 1.0e-10 && this.cvcs[0].exponent === 1;
    let cvcLb = 0.0, cvcUb = 0.0;
    if (single) {
      const cvc = this.cvcs[0];
      if (cvc.lowerBoundary !== null) { this.lowerBoundaryOn = true; this.hardLower = true; this.lowerBoundary = cvcLb = cvc.lowerBoundary; }
      if (cvc.upperBoundary !== null) { this.upperBoundaryOn = true; this.hardUpper = true; this.upperBoundary = cvcUb = cvc.upperBoundary; }
    }
    const tol = 1.0e-10;
    if (lbIn !== undefined) {
      this.lowerBoundary = lbIn;
      this.lowerBoundaryOn = true;
      if (single && this.hardLower && Math.sqrt(this.dist2(Float64Array.of(lbIn), Float64Array.of(cvcLb))) / this.width > tol) this.hardLower = false;
    }
    if (ubIn !== undefined) {
      this.upperBoundary = ubIn;
      this.upperBoundaryOn = true;
      if (single && this.hardUpper && Math.sqrt(this.dist2(Float64Array.of(ubIn), Float64Array.of(cvcUb))) / this.width > tol) this.hardUpper = false;
    }
    if (hlIn !== undefined) this.hardLower = hlIn;
    if (huIn !== undefined) this.hardUpper = huIn;
    if (this.hardLower && !this.lowerBoundaryOn) throw colvarsError(`Error: feature "hard_lower_boundary" of colvar "${this.name}" requires "lower_boundary" (lowerBoundary).`);
    if (this.hardUpper && !this.upperBoundaryOn) throw colvarsError(`Error: feature "hard_upper_boundary" of colvar "${this.name}" requires "upper_boundary" (upperBoundary).`);
    // check_grid_parameters
    if (this.lowerBoundaryOn && this.upperBoundaryOn && this.lowerBoundary >= this.upperBoundary) {
      throw colvarsError(`Error: the upper boundary, ${this.upperBoundary}, is not higher than the lower boundary, ${this.lowerBoundary}.`);
    }
    if (this.expandBoundaries && this.periodicBoundaries()) throw colvarsError('Error: trying to expand boundaries that already cover a whole period of a periodic colvar.');
    if (this.expandBoundaries && this.hardLower && this.hardUpper) {
      throw colvarsError('Error: inconsistent configuration (trying to expand boundaries, but both hardLowerBoundary and hardUpperBoundary are enabled).');
    }
  }

  /** colvar::periodic_boundaries(lb, ub): a periodic colvar whose interval spans one period (within 1e-10 widths). */
  periodicBoundariesOf(lb: number, ub: number): boolean {
    return this.period > 0.0 && Math.sqrt(this.dist2(Float64Array.of(lb), Float64Array.of(ub))) / this.width < 1.0e-10;
  }

  /** colvar::periodic_boundaries(): false unless both boundaries are defined. */
  periodicBoundaries(): boolean {
    if (!this.lowerBoundaryOn || !this.upperBoundaryOn) return false;
    return this.periodicBoundariesOf(this.lowerBoundary, this.upperBoundary);
  }

  /** colvar::calc: component values and gradients, then collect_cvc_values. */
  calc(bc: Boundaries, simulationRunning: boolean, stepRelative: number): void {
    for (const cvc of this.cvcs) {
      cvc.readData(bc);
      cvc.calcValue(stepRelative);
      cvc.calcGradients();
      // cvc::calc_fit_gradients: the chain rule through the fit of each group, for explicit gradients
      if (cvc.explicitGradient) for (const g of cvc.groups) g.calcFitGradients();
    }
    this.x.fill(0);
    if (this.type === 'scalar') {
      for (const cvc of this.cvcs) this.x[0] += cvc.coeff * (cvc.exponent !== 1 ? integerPower(cvc.x[0], cvc.exponent) : cvc.x[0]);
    } else {
      for (const cvc of this.cvcs) for (let k = 0; k < this.x.length; k++) this.x[k] += cvc.coeff * cvc.x[k];
    }
    if (this.xRestart) {
      const xr = this.xRestart;
      this.xRestart = null;
      if (simulationRunning) {
        const jump2 = this.dist2(this.x, xr) / (this.width * this.width);
        if (jump2 > 0.25) {
          throw colvarsError(`Error: the calculated value of colvar "${this.name}":\n${this.valueText(this.x)}\n differs greatly from the value last read from the state file:\n${this.valueText(xr)}\nPossible causes are changes in configuration, wrong state file, or how PBC wrapping is handled.`);
        }
      }
    }
  }

  private valueText(v: Float64Array): string {
    return this.type === 'scalar' ? String(v[0]) : `( ${[...v].join(' , ')} )`;
  }

  /** colvar::dist2. */
  dist2(a: Float64Array, b: Float64Array): number {
    if (this.homogeneous) return this.cvcs[0].dist2(a, b);
    let r = 0.0;
    if (this.type === 'scalar') return (a[0] - b[0]) * (a[0] - b[0]);
    if (this.type === '3vector') { const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2]; return dx * dx + dy * dy + dz * dz; }
    if (this.type === 'quaternion') return quaternionDist2(a, b);
    for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; r += d * d; }
    return r;
  }

  /** colvar::dist2_lgrad. */
  dist2Lgrad(a: Float64Array, b: Float64Array): Float64Array {
    if (this.homogeneous) return this.cvcs[0].dist2Lgrad(a, b);
    if (this.type === 'quaternion') return quaternionDist2Grad(a, b);
    const out = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = 2.0 * (a[i] - b[i]);
    return out;
  }

  /** colvar::update_forces_energy: f = fb (no extended Lagrangian, no walls). */
  updateForces(): void {
    this.f.fill(0);
    for (let k = 0; k < this.f.length; k++) this.f[k] += this.fb[k];
  }

  /** colvar::communicate_forces. */
  communicateForces(): void {
    if (this.type === 'scalar') {
      for (const cvc of this.cvcs) {
        cvc.applyForce(Float64Array.of(this.f[0] * cvc.coeff * cvc.exponent * integerPower(cvc.x[0], cvc.exponent - 1)));
      }
    } else {
      for (const cvc of this.cvcs) {
        const g = new Float64Array(this.f.length);
        for (let k = 0; k < g.length; k++) g[k] = this.f[k] * cvc.coeff;
        cvc.applyForce(g);
      }
    }
  }

  /** colvarvalue::output_width(cv_width). */
  outputWidth(): number {
    if (this.type === 'scalar') return CV_WIDTH;
    if (this.type === '3vector') return 3 * CV_WIDTH + 10;
    if (this.type === 'quaternion') return 4 * CV_WIDTH + 13;
    return CV_WIDTH * this.x.length + 3 * (this.x.length - 1) + 4;
  }
}

/** The stream form of a colvar value with a field width: a number, or "( a , b , ... )". */
const valueStream = (v: Float64Array, type: ValueType, fmt: (x: number) => string): string =>
  type === 'scalar' ? fmt(v[0]) : `( ${[...v].map(fmt).join(' , ')} )`;

/**
 * colvarbias: names, colvars, output, the state block. Each bias type adds its update, its state data and its output
 * files.
 */
abstract class Bias {
  abstract readonly biasType: string;
  abstract readonly stateKeyword: string;
  name = '';
  readonly colvars: Colvar[] = [];
  outputEnergy = false;
  energy = 0.0;
  forces: Float64Array[] = [];
  /** outputFreq: default the module's colvarsRestartFrequency when the bias is defined (colvarbias constructor). */
  outputFreq = 0;
  /** f_cvb_step_zero_data (stepZeroData). */
  stepZeroData = false;
  protected module!: ColvarsModule;

  /** colvarbias::init: the keywords every bias reads. */
  protected initBias(c: Conf, rank: number, module: ColvarsModule, unsupported: string[]): void {
    this.module = module;
    this.outputFreq = module.restartFreq;
    // colvarbias::init: name = bias_type + rank (bias_type is the keyword in lower case)
    this.name = `${this.biasType.toLowerCase()}${rank}`;
    const nm = c.get('name');
    if (nm !== undefined) this.name = nm.trim();
    if (module.biases.some((b) => b.name === this.name)) throw colvarsError(`Error: this bias cannot have the same name, "${this.name}", as another bias.`);
    const names = c.get('colvars');
    if (names !== undefined) {
      for (const n of names.trim().split(/\s+/).filter((t) => t)) {
        const cv = module.colvars.find((x) => x.name === n);
        if (!cv) throw colvarsError(`Error: cannot find a colvar named "${n}".`);
        this.colvars.push(cv);
        cv.applyForceFlag = true;
      }
    }
    if (this.colvars.length === 0) throw colvarsError('Error: no collective variables specified.');
    const sz = c.get('stepZeroData');
    if (sz !== undefined) this.stepZeroData = parseBool(sz, 'stepZeroData');
    const oe = c.get('outputEnergy');
    if (oe !== undefined) this.outputEnergy = parseBool(oe, 'outputEnergy');
    const of = c.get('outputFreq');
    if (of !== undefined) this.outputFreq = parseInt10(of, 'outputFreq');
    for (const k of ['writeTISamples', 'writeTIPMF', 'scaledBiasingForce', 'timeStepFactor', ...unsupported]) {
      const v = c.get(k);
      if (v !== undefined && !/^\s*(off|no|false)\s*$/i.test(v)) throw colvarsError(`Error: the ${this.biasType} option "${k}" is not supported by the browser engine.`);
    }
    this.forces = this.colvars.map((cv) => new Float64Array(cv.x.length));
  }

  /** colvarbias::can_accumulate_data. */
  protected canAccumulateData(): boolean {
    return (this.module.stepRelative() > 0 && !this.module.continuing) || this.stepZeroData;
  }

  /** The update of the bias: the energy and the force on each colvar. */
  abstract update(): void;

  /** colvarbias::communicate_forces: add to each colvar's bias force. */
  communicateForces(): void {
    this.colvars.forEach((cv, i) => { for (let k = 0; k < cv.fb.length; k++) cv.fb[k] += 1.0 * this.forces[i][k]; });
  }

  trajLabel(): string {
    return ' ' + (this.outputEnergy ? ' E_' + wrapString(this.name, EN_WIDTH - 2) : '');
  }

  trajLine(): string {
    return ' ' + (this.outputEnergy ? ' ' + fmtSci(this.energy) : '');
  }

  /** colvarbias::write_state: the configuration block (get_state_params), then the bias's own data. */
  stateText(step: number): string {
    return `${this.stateKeyword} {\n  configuration {\n${this.stateParams(step)}  }\n${this.stateData()}}\n\n`;
  }

  /** get_state_params. */
  protected stateParams(step: number): string {
    return `    step ${step}\n    name ${this.name}\n`;
  }

  /** write_state_data. */
  protected stateData(): string { return ''; }

  /** setup_output (each run setup). */
  setupOutput(): void {}

  /** write_output_files. */
  writeOutputFiles(): void {}
}

/** colvarbias_restraint and colvarbias_restraint_k. */
abstract class Restraint extends Bias {
  readonly stateKeyword = 'restraint';
  forceK = 1.0;

  /** colvarbias::init, colvarbias_restraint::init and colvarbias_restraint_k::init. */
  protected initBase(c: Conf, rank: number, module: ColvarsModule, unsupported: string[]): void {
    this.initBias(c, rank, module, ['targetForceConstant', 'targetNumSteps', 'targetNumStages', 'lambdaSchedule', 'targetEquilSteps', 'decoupling', 'outputAccumulatedWork', ...unsupported]);
    // colvarbias_restraint_k::init: forceConstant, default 1
    const k = c.get('forceConstant');
    if (k !== undefined) this.forceK = parseReal(k, 'forceConstant');
    if (this.forceK < 0.0) throw colvarsError('Error: undefined or invalid force constant.');
  }
}

/** One value per colvar of a bias (centers, walls): scalars or parenthesized vectors. */
const parseColvarValues = (text: string, key: string, colvars: Colvar[]): Float64Array[] => {
  const vals = splitValues(text);
  if (vals.length !== colvars.length) throw colvarsError(`Error: the number of values of "${key}" does not match that of collective variables.`);
  return vals.map((v, i) => {
    const cv = colvars[i];
    if (cv.type === 'scalar') {
      if (Array.isArray(v)) throw colvarsError(`Error: the value of "${key}" for colvar "${cv.name}" must be a scalar number.`);
      return Float64Array.of(v);
    }
    if (!Array.isArray(v) || v.length !== cv.x.length) throw colvarsError(`Error: the value of "${key}" for colvar "${cv.name}" must be a vector of ${cv.x.length} components.`);
    return Float64Array.from(v);
  });
};

/** colvarbias_restraint_harmonic. */
class Harmonic extends Restraint {
  readonly biasType = 'harmonic';
  centers: Float64Array[] = [];

  constructor(conf: string, rank: number, module: ColvarsModule) {
    super();
    const c = new Conf(conf);
    this.initBase(c, rank, module, ['targetCenters', 'centersFile', 'bypassExtendedLagrangian', 'outputCenters']);
    const centers = c.get('centers');
    if (centers === undefined) throw colvarsError('Error: must define the initial centers of the restraints.');
    if (splitValues(centers).length !== this.colvars.length) throw colvarsError('Error: number of centers does not match that of collective variables.');
    this.centers = parseColvarValues(centers, 'centers', this.colvars);
    // colvarvalue::apply_constraints: a quaternion centre is normalized (q /= sqrt(norm2))
    this.colvars.forEach((cv, i) => {
      if (cv.type !== 'quaternion') return;
      const q = this.centers[i];
      const nrm = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
      for (let k = 0; k < 4; k++) q[k] /= nrm;
    });
    c.check(`harmonic "${this.name}"`);
  }

  /** restraint_potential and restraint_force of colvarbias_restraint_harmonic. */
  update(): void {
    this.energy = 0.0;
    this.colvars.forEach((cv, i) => {
      const w = cv.width;
      this.energy += 0.5 * this.forceK / (w * w) * cv.dist2(cv.x, this.centers[i]);
      const g = cv.dist2Lgrad(cv.x, this.centers[i]);
      const c = -0.5 * this.forceK / (w * w);
      for (let k = 0; k < g.length; k++) this.forces[i][k] = c * g[k];
    });
  }
}

/** colvarbias_restraint_harmonic_walls: half-harmonic walls below lowerWalls and above upperWalls (scalar colvars). */
class HarmonicWalls extends Restraint {
  readonly biasType = 'harmonicWalls';
  private lowerWalls: Float64Array[] = [];
  private upperWalls: Float64Array[] = [];
  private lowerK = -1.0;
  private upperK = -1.0;

  constructor(conf: string, rank: number, module: ColvarsModule) {
    super();
    const c = new Conf(conf);
    this.initBase(c, rank, module, ['targetLowerWalls', 'targetUpperWalls']);
    // bypassExtendedLagrangian defaults to on here; without extended Lagrangian colvars it changes nothing
    const bel = c.get('bypassExtendedLagrangian');
    if (bel !== undefined) parseBool(bel, 'bypassExtendedLagrangian');
    for (const cv of this.colvars) {
      if (cv.type !== 'scalar') throw colvarsError(`Error: the harmonicWalls bias "${this.name}" requires scalar colvars ("${cv.name}" is not).`);
    }
    const lw = c.get('lowerWalls');
    const uw = c.get('upperWalls');
    if (lw !== undefined) this.lowerWalls = parseColvarValues(lw, 'lowerWalls', this.colvars);
    if (uw !== undefined) this.upperWalls = parseColvarValues(uw, 'upperWalls', this.colvars);
    if (!this.lowerWalls.length && !this.upperWalls.length) throw colvarsError('Error: no walls provided.');
    const lk = c.get('lowerWallConstant');
    const uk = c.get('upperWallConstant');
    if (this.lowerWalls.length) this.lowerK = lk !== undefined ? parseReal(lk, 'lowerWallConstant') : this.forceK;
    else if (lk !== undefined) parseReal(lk, 'lowerWallConstant');
    if (this.upperWalls.length) this.upperK = uk !== undefined ? parseReal(uk, 'upperWallConstant') : this.forceK;
    else if (uk !== undefined) parseReal(uk, 'upperWallConstant');
    if (!this.lowerWalls.length || !this.upperWalls.length) {
      for (const cv of this.colvars) if (cv.periodic) throw colvarsError('Error: at least one variable is periodic, both walls must be provided.');
    }
    if (this.lowerWalls.length && this.upperWalls.length) {
      this.colvars.forEach((cv, i) => {
        if (this.lowerWalls[i][0] >= this.upperWalls[i][0]) {
          throw colvarsError(`Error: one upper wall, ${this.upperWalls[i][0]}, is not higher than the lower wall, ${this.lowerWalls[i][0]}.`);
        }
        if (cv.dist2(this.lowerWalls[i], this.upperWalls[i]) < 1.0e-12) {
          throw colvarsError(`Error: lower wall and upper wall are equal in the domain of the variable "${cv.name}".`);
        }
      });
      if (this.lowerK * this.upperK === 0.0) throw colvarsError('Error: lowerWallConstant and upperWallConstant, when defined, must both be positive.');
      // the two constants relative to their geometric mean, which becomes the force constant
      this.forceK = Math.sqrt(this.lowerK * this.upperK);
      this.lowerK /= this.forceK;
      this.upperK /= this.forceK;
    } else {
      if (this.lowerWalls.length) { this.forceK = this.lowerK; this.lowerK = 1.0; }
      if (this.upperWalls.length) { this.forceK = this.upperK; this.upperK = 1.0; }
    }
    c.check(`harmonicWalls "${this.name}"`);
  }

  /** colvar_distance: how far the colvar is beyond the wall it touches (0 between the walls). */
  private distance(i: number): number {
    const cv = this.colvars[i];
    const x = cv.x;
    if (cv.periodic) {
      // both walls may apply to a periodic colvar: the closer one counts
      if (cv.dist2(x, this.lowerWalls[i]) < cv.dist2(x, this.upperWalls[i])) {
        const g = cv.dist2Lgrad(x, this.lowerWalls[i])[0];
        if (g < 0.0) return 0.5 * g;
      } else {
        const g = cv.dist2Lgrad(x, this.upperWalls[i])[0];
        if (g > 0.0) return 0.5 * g;
      }
      return 0.0;
    }
    if (this.lowerWalls.length) {
      const g = cv.dist2Lgrad(x, this.lowerWalls[i])[0];
      if (g < 0.0) return 0.5 * g;
    }
    if (this.upperWalls.length) {
      const g = cv.dist2Lgrad(x, this.upperWalls[i])[0];
      if (g > 0.0) return 0.5 * g;
    }
    return 0.0;
  }

  /** restraint_potential and restraint_force of colvarbias_restraint_harmonic_walls. */
  update(): void {
    this.energy = 0.0;
    this.colvars.forEach((cv, i) => {
      const w = cv.width;
      const dist = this.distance(i);
      const scale = dist > 0.0 ? this.upperK : this.lowerK;
      this.energy += 0.5 * this.forceK * scale / (w * w) * dist * dist;
      this.forces[i][0] = -this.forceK * scale / (w * w) * dist;
    });
  }
}

/** The state stream's std::scientific precision 14 with no field width (write_state: "os.precision(cv_prec)"). */
const sci14 = compileCFormat('%.14e', 'float');
/** A std::ostringstream's default floating-point format (precision 6): %g. */
const fmtDefault = compileCFormat('%g', 'float');
/** std::setw(cv_width or en_width) with precision 14: %21.14e. */
const sci21 = fmtSci;

/** A cursor over the whitespace-separated words of a state block (the formatted stream reads of read_state_data). */
class StateTokens {
  private p = 0;
  constructor(private readonly t: string[], private readonly error: () => Error) {}
  done(): boolean { return this.p >= this.t.length; }
  peek(): string { return this.t[this.p] ?? ''; }
  fail(): never { throw this.error(); }
  next(): string { if (this.done()) this.fail(); return this.t[this.p++]; }
  expect(w: string): void { if (this.next() !== w) this.fail(); }
  /** std::istream >> double: a decimal or scientific number (correctly rounded, as Number()). */
  num(): number {
    const w = this.next();
    if (!/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(w)) this.fail();
    return Number(w);
  }
}

/**
 * colvar_grid<cvm::real> with colvar_grid_scalar (mult 1) and colvar_grid_gradient (mult = number of colvars):
 * per colvar the lower and upper boundaries, the width, the number of points nx and periodicity; the data in row-major
 * order (the last index the fastest), nxc the strides (colvar_grid::setup, which counts the multiplicity in).
 */
class ColvarGrid {
  nd: number;
  mult: number;
  nx: number[] = [];
  nxc: number[] = [];
  lower: number[];
  upper: number[];
  widths: number[];
  periodic: boolean[] = [];
  hardLower: boolean[];
  hardUpper: boolean[];
  data = new Float64Array(0);

  /** colvar_grid::init_from_colvars (no extra bin, no template) then init_from_boundaries and setup. */
  constructor(readonly cv: Colvar[], mult: number) {
    this.nd = cv.length;
    this.mult = mult;
    for (const c of cv) {
      if (c.type !== 'scalar') throw colvarsError('Error: Colvar grids can only be automatically constructed for scalar variables.  ABF and histogram can not be used; metadynamics can be used with useGrids disabled.');
      if (c.width <= 0.0) throw colvarsError('Error: Tried to initialize a grid on a variable with negative or zero width.');
    }
    this.widths = cv.map((c) => c.width);
    this.hardLower = cv.map((c) => c.hardLower);
    this.hardUpper = cv.map((c) => c.hardUpper);
    this.lower = cv.map((c) => c.lowerBoundary);
    this.upper = cv.map((c) => c.upperBoundary);
    this.periodic = cv.map((c, i) => c.periodicBoundariesOf(this.lower[i], this.upper[i]));
    this.initFromBoundaries();
    this.setup(this.nx, this.mult);
  }

  /** A copy with the same parameters and data (the copy constructor). */
  clone(): ColvarGrid {
    const g = Object.create(ColvarGrid.prototype) as ColvarGrid;
    Object.assign(g, this, { nx: this.nx.slice(), nxc: this.nxc.slice(), lower: this.lower.slice(), upper: this.upper.slice(), widths: this.widths.slice(), periodic: this.periodic.slice(), data: this.data.slice() });
    return g;
  }

  /** init_from_boundaries: nx = (ub - lb) / width rounded; an incommensurate interval moves the upper boundary. */
  initFromBoundaries(): void {
    this.nx = [];
    for (let i = 0; i < this.lower.length; i++) {
      this.periodic[i] = this.cv[i].periodicBoundariesOf(this.lower[i], this.upper[i]);
      const nbins = (this.upper[i] - this.lower[i]) / this.widths[i];
      const nbinsRound = Math.trunc(nbins + 0.5);
      if (Math.abs(nbins - nbinsRound) > 1.0e-10) this.upper[i] = this.lower[i] + nbinsRound * this.widths[i];
      this.nx.push(nbinsRound);
    }
  }

  /** colvar_grid::setup: the strides and zeroed data. */
  setup(nx: number[], mult: number): void {
    this.mult = mult;
    this.nx = nx.slice();
    this.nxc = new Array(this.nd).fill(0);
    let nt = mult;
    for (let i = this.nd - 1; i >= 0; i--) {
      if (this.nx[i] <= 0) throw colvarsError(`Error: providing an invalid number of grid points, ${this.nx[i]}.`);
      this.nxc[i] = nt;
      nt *= this.nx[i];
    }
    this.data = new Float64Array(nt);
  }

  address(ix: number[]): number {
    let a = 0;
    for (let i = 0; i < this.nd; i++) a += ix[i] * this.nxc[i];
    return a;
  }

  indexOk(ix: number[]): boolean {
    for (let i = 0; i < this.nd; i++) if (ix[i] < 0 || ix[i] >= this.nx[i]) return false;
    return true;
  }

  /** incr: the last index runs fastest; past the end the first index becomes nx[0]. */
  incr(ix: number[]): void {
    for (let i = ix.length - 1; i >= 0; i--) {
      ix[i]++;
      if (ix[i] >= this.nx[i]) {
        if (i > 0) { ix[i] = 0; continue; }
        ix[0] = this.nx[0];
        return;
      }
      return;
    }
  }

  /** value_to_bin_scalar: floor((x - lb) / width). */
  valueToBin(x: number, i: number): number {
    return Math.floor((x - this.lower[i]) / this.widths[i]);
  }

  /** bin_to_value_scalar: the centre of the bin. */
  binToValue(ib: number, i: number): number {
    return this.lower[i] + this.widths[i] * (0.5 + ib);
  }

  /** get_colvars_index(values). */
  index(values: readonly number[]): number[] {
    return values.map((v, i) => this.valueToBin(v, i));
  }

  /** bin_distance_from_boundaries (skip_hard_boundaries): the smallest distance in bins, negative off the grid. */
  binDistanceFromBoundaries(values: readonly number[], skipHard: boolean): number {
    let minimum = 1.0e16;
    for (let i = 0; i < this.nd; i++) {
      if (this.periodic[i]) continue;
      const cv = this.cv[i];
      let dl = Math.sqrt(cv.dist2(Float64Array.of(values[i]), Float64Array.of(this.lower[i]))) / this.widths[i];
      let du = Math.sqrt(cv.dist2(Float64Array.of(values[i]), Float64Array.of(this.upper[i]))) / this.widths[i];
      if (values[i] < this.lower[i]) dl *= -1.0;
      if (values[i] > this.upper[i]) du *= -1.0;
      if ((!skipHard || !this.hardLower[i]) && dl < minimum) minimum = dl;
      if ((!skipHard || !this.hardUpper[i]) && du < minimum) minimum = du;
    }
    return minimum;
  }

  /** map_grid: the values of the bins of `other` that hold this grid's bin centres. */
  mapGrid(other: ColvarGrid): void {
    const ix = new Array(this.nd).fill(0);
    const oix = new Array(this.nd).fill(0);
    for (; this.indexOk(ix); this.incr(ix)) {
      for (let i = 0; i < this.nd; i++) oix[i] = Math.floor((this.binToValue(ix[i], i) - other.lower[i]) / other.widths[i]);
      if (!other.indexOk(oix)) continue;
      const a = this.address(ix), oa = other.address(oix);
      for (let im = 0; im < this.mult; im++) this.data[a + im] = other.data[oa + im];
    }
  }

  /** get_state_params: its own std::ostringstream, so the default format (%g). */
  stateParams(): string {
    let s = `  n_colvars ${this.nd}\n`;
    s += '  lower_boundaries ' + this.lower.map((v) => ' ' + fmtDefault(v)).join('') + '\n';
    s += '  upper_boundaries ' + this.upper.map((v) => ' ' + fmtDefault(v)).join('') + '\n';
    s += '  widths ' + this.widths.map((v) => ' ' + fmtDefault(v)).join('') + '\n';
    s += '  sizes ' + this.nx.map((v) => ' ' + v).join('') + '\n';
    return s;
  }

  /** write_restart: the parameters block, then write_raw (three values per line). */
  restartText(): string {
    let s = `grid_parameters {\n${this.stateParams()}}\n`;
    let count = 0;
    for (let k = 0; k < this.data.length; k++) {
      s += ' ' + sci14(this.data[k]);
      if (++count % 3 === 0) s += '\n';
    }
    if (count % 3 !== 0) s += '\n';
    return s;
  }

  /** write_multicol: the header (dimensions, then per colvar lower boundary, width, points, periodic) and the points. */
  multicolText(): string {
    let s = `# ${this.nd}\n`;
    for (let i = 0; i < this.nd; i++) s += `# ${sci21(this.lower[i])} ${sci21(this.widths[i])} ${padLeft(String(this.nx[i]), 10)}  ${this.periodic[i] ? 1 : 0}\n`;
    const ix = new Array(this.nd).fill(0);
    for (; this.indexOk(ix); this.incr(ix)) {
      if (ix[this.nd - 1] === 0) s += '\n';
      for (let i = 0; i < this.nd; i++) s += ' ' + sci21(this.binToValue(ix[i], i));
      s += ' ';
      const a = this.address(ix);
      for (let im = 0; im < this.mult; im++) s += ' ' + sci21(this.data[a + im]);
      s += '\n';
    }
    return s;
  }
}

/** colvarbias_meta::hill: step, weight W (sW = 1), centres, sigmas and the last Gaussian value. */
interface Hill {
  it: number;
  W: number;
  centers: Float64Array[];
  sigmas: number[];
  value: number;
}

const copyHill = (h: Hill): Hill => ({ it: h.it, W: h.W, centers: h.centers.map((c) => c.slice()), sigmas: h.sigmas.slice(), value: 0.0 });

/**
 * colvarbias_meta (one replica): Gaussian hills of weight hillWeight every newHillFrequency steps, with half-widths
 * sigma = width * hillWidth / 2 (or gaussianSigmas), projected every gridsUpdateFrequency steps onto an energy grid
 * and a gradient grid (useGrids, default on); hills near or beyond the grid edges stay off-grid and are summed
 * analytically. Well-tempered metadynamics scales each new hill by exp(-V / (k biasTemperature)). Output: the PMF
 * (writeFreeEnergyFile, default on with grids) and the hills trajectory (writeHillsTrajectory).
 */
class Metadynamics extends Bias {
  readonly biasType = 'metadynamics';
  readonly stateKeyword = 'metadynamics';
  private hillWeight = 0.0;
  private hillWidth = 0.0;
  private newHillFreq = 1000;
  private sigmas: number[] = [];
  private useGrids = true;
  private gridsFreq = 0;
  private expandGrids = false;
  private dumpFes = true;
  private keepHills = false;
  private hillsTraj = false;
  private wellTempered = false;
  private biasTemperature = -1.0;
  private hills: Hill[] = [];
  /** new_hills_begin: the first hill not yet projected onto the grids. */
  private newHillsBegin = 0;
  private hillsOffGrid: Hill[] = [];
  private hillsEnergy: ColvarGrid | null = null;
  private hillsGradients: ColvarGrid | null = null;
  private hillsTrajBuf = '';
  private outputPrefix = '';
  /** The colvar values cached at update (colvar_values). */
  private values: Float64Array[] = [];

  constructor(conf: string, rank: number, module: ColvarsModule) {
    super();
    const c = new Conf(conf);
    this.initBias(c, rank, module, ['multipleReplicas', 'ebMeta', 'rebinGrids', 'keepFreeEnergyFiles', 'writePartialFreeEnergyFile', 'dumpPartialFreeEnergyFile']);
    for (const k of ['replicaID', 'replicasRegistry', 'replicaUpdateFrequency', 'targetDistFile', 'ebMetaEquilSteps', 'grid']) {
      if (c.get(k) !== undefined) throw colvarsError(`Error: the metadynamics option "${k}" is not supported by the browser engine.`);
    }
    const hw = c.get('hillWeight');
    if (hw !== undefined) this.hillWeight = parseReal(hw, 'hillWeight');
    if (!(this.hillWeight > 0.0)) throw colvarsError('Error: hillWeight must be provided, and a positive number.');
    const nf = c.get('newHillFrequency');
    if (nf !== undefined) this.newHillFreq = parseInt10(nf, 'newHillFrequency');
    const gs = c.get('gaussianSigmas');
    if (gs !== undefined) this.sigmas = splitValues(gs).map((v) => { if (Array.isArray(v)) throw colvarsError('Error: gaussianSigmas must be numbers.'); return v; });
    const hwid = c.get('hillWidth');
    if (hwid !== undefined) this.hillWidth = parseReal(hwid, 'hillWidth');
    if (this.sigmas.length > 0 && this.hillWidth > 0.0) throw colvarsError('Error: hillWidth and gaussianSigmas are mutually exclusive.');
    if (this.hillWidth > 0.0) {
      this.sigmas = this.colvars.map((cv) => cv.width * this.hillWidth / 2.0);
      module.log('Half-widths of the Gaussian hills (sigma\'s) for each colvar:');
      this.colvars.forEach((cv, i) => module.log(`  ${cv.name}: ${this.sigmas[i]}`));
    }
    if (this.sigmas.length === 0) throw colvarsError('either hillWidth or gaussianSigmas must be set to positive values.');
    const ug = c.get('useGrids');
    if (ug !== undefined) this.useGrids = parseBool(ug, 'useGrids');
    if (this.useGrids && this.sigmas.length === this.colvars.length) {
      if (this.gridsFreq === 0) this.gridsFreq = this.newHillFreq;
      this.colvars.forEach((cv, i) => {
        if (2.0 * this.sigmas[i] < cv.width) module.log(`Warning: gaussianSigmas is too narrow for the grid spacing along ${cv.name}.`);
      });
      const gf = c.get('gridsUpdateFrequency');
      if (gf !== undefined) this.gridsFreq = parseInt10(gf, 'gridsUpdateFrequency');
      for (const cv of this.colvars) {
        if (cv.expandBoundaries) {
          this.expandGrids = true;
          module.log(`Metadynamics bias "${this.name}": Will expand grids when the colvar "${cv.name}" approaches its boundaries.`);
        }
      }
      const wf = c.get('writeFreeEnergyFile');
      if (wf !== undefined) this.dumpFes = parseBool(wf, 'writeFreeEnergyFile');
      const kh = c.get('keepHills');
      if (kh !== undefined) this.keepHills = parseBool(kh, 'keepHills');
      this.hillsEnergy = new ColvarGrid(this.colvars, 1);
      this.hillsGradients = new ColvarGrid(this.colvars, this.colvars.length);
    } else {
      this.useGrids = false;
      this.dumpFes = false;
    }
    const ht = c.get('writeHillsTrajectory');
    if (ht !== undefined) this.hillsTraj = parseBool(ht, 'writeHillsTrajectory');
    // init_well_tempered_params
    const wt = c.get('wellTempered');
    if (wt !== undefined) this.wellTempered = parseBool(wt, 'wellTempered');
    const bt = c.get('biasTemperature');
    if (bt !== undefined) this.biasTemperature = parseReal(bt, 'biasTemperature');
    if (this.biasTemperature === -1.0 && this.wellTempered) throw colvarsError('Error: biasTemperature must be set to a positive value.');
    if (this.wellTempered) {
      module.log('Well-tempered metadynamics is used.');
      module.log(`The bias temperature is ${this.biasTemperature}.`);
    }
    c.check(`metadynamics "${this.name}"`);
    this.values = this.colvars.map((cv) => new Float64Array(cv.x.length));
  }

  /** f_cvb_calc_pmf (every metadynamics bias). */
  readonly calcPmf = true;

  /** add_hill: append; with grids, a hill within 3 floor(hillWidth) + 1 bins of a soft boundary is also kept off-grid. */
  private addHill(h: Hill): void {
    this.hills.push(h);
    if (this.useGrids) {
      const minDist = this.hillsEnergy!.binDistanceFromBoundaries(h.centers.map((c) => c[0]), true);
      if (minDist < 3.0 * Math.floor(this.hillWidth) + 1.0) this.hillsOffGrid.push(copyHill(h));
    }
    if (this.hillsTraj) this.hillsTrajBuf += this.hillTraj(h);
  }

  /** colvarbias_meta::update. */
  update(): void {
    // colvarbias::update: cache the colvar values, then calc_energy and calc_forces
    this.colvars.forEach((cv, i) => this.values[i].set(cv.x));
    this.calcEnergy(null);
    this.calcForces(null);
    this.updateGridParams();
    this.updateBias();
    if (this.useGrids) this.updateGridData();
    this.calcEnergy(null);
    this.calcForces(null);
  }

  /** update_grid_params: expand the grids by whole bins when a colvar with expandBoundaries nears a soft boundary. */
  private updateGridParams(): void {
    if (!this.useGrids || !this.expandGrids) return;
    const he = this.hillsEnergy!;
    const currBin = he.index(this.values.map((v) => v[0]));
    let changed = false;
    const minBuffer = 3 * Math.floor(this.hillWidth) + 1;
    const newSizes = he.nx.slice();
    const newLb = he.lower.slice();
    const newUb = he.upper.slice();
    this.colvars.forEach((cv, i) => {
      if (!cv.expandBoundaries) return;
      let chLb = false, chUb = false;
      if (!cv.hardLower && currBin[i] < minBuffer) {
        const extra = minBuffer - currBin[i];
        newLb[i] -= extra * cv.width;
        newSizes[i] += extra;
        currBin[i] += extra;
        chLb = true;
        this.module.log(`Metadynamics bias "${this.name}": new lower boundary for colvar "${cv.name}", at ${fmtDefault(newLb[i])}.`);
      }
      if (!cv.hardUpper && currBin[i] > newSizes[i] - minBuffer - 1) {
        const extra = currBin[i] - (newSizes[i] - 1) + minBuffer;
        newUb[i] += extra * cv.width;
        newSizes[i] += extra;
        chUb = true;
        this.module.log(`Metadynamics bias "${this.name}": new upper boundary for colvar "${cv.name}", at ${fmtDefault(newUb[i])}.`);
      }
      if (chLb || chUb) changed = true;
    });
    if (!changed) return;
    const ne = he.clone();
    ne.lower = newLb.slice(); ne.upper = newUb.slice();
    ne.setup(newSizes, 1);
    const ng = this.hillsGradients!.clone();
    ng.lower = newLb.slice(); ng.upper = newUb.slice();
    ng.setup(newSizes, this.colvars.length);
    ne.mapGrid(he);
    ng.mapGrid(this.hillsGradients!);
    this.hillsEnergy = ne;
    this.hillsGradients = ng;
  }

  /** update_bias: a new hill every newHillFrequency steps once data can be accumulated. */
  private updateBias(): void {
    const it = this.module.it;
    if (!(this.newHillFreq > 0 && it % this.newHillFreq === 0 && this.canAccumulateData())) return;
    let scale = 1.0;
    if (this.wellTempered) {
      let here = 0.0;
      if (this.useGrids) {
        const bin = this.hillsEnergy!.index(this.values.map((v) => v[0]));
        if (this.hillsEnergy!.indexOk(bin)) here += this.hillsEnergy!.data[this.hillsEnergy!.address(bin)];
        else here = this.calcHills(this.keepHills ? this.hills : this.hillsOffGrid, 0, here, null);
      } else {
        here = this.calcHills(this.hills, 0, here, null);
      }
      scale *= exp(-1.0 * here / (this.biasTemperature * this.module.boltzmann));
    }
    this.addHill({ it, W: this.hillWeight * scale, centers: this.values.map((v) => v.slice()), sigmas: this.sigmas.slice(), value: 0.0 });
  }

  /** update_grid_data: every gridsUpdateFrequency steps, project the new hills onto the grids. */
  private updateGridData(): void {
    if (this.module.it % this.gridsFreq === 0) this.projectNewHills();
  }

  private projectNewHills(): void {
    this.projectHills(this.newHillsBegin, this.hills.length);
    this.newHillsBegin = this.hills.length;
  }

  /** calc_hills: each hill's Gaussian at the values (0 past an exponent of 23), summed into energy. */
  private calcHills(list: Hill[], first: number, energy: number, values: Float64Array[] | null): number {
    const x = values ?? this.values;
    for (let k = first; k < list.length; k++) {
      const h = list[k];
      let sq = 0.0;
      for (let i = 0; i < this.colvars.length; i++) {
        const sigma = h.sigmas[i];
        sq += this.colvars[i].dist2(x[i], h.centers[i]) / (sigma * sigma);
      }
      // cvm::exp is the C library's exp (the glibc port)
      h.value = sq > 23.0 ? 0.0 : exp(-0.5 * sq);
      energy += h.W * 1.0 * h.value;
    }
    return energy;
  }

  /** calc_hills_force for colvar i: W v (0.5 / sigma^2) dist2_lgrad(x, centre), skipping hills of value 0. */
  private calcHillsForce(i: number, list: Hill[], first: number, forces: Float64Array[], values: Float64Array[] | null): void {
    const x = (values ?? this.values)[i];
    const cv = this.colvars[i];
    for (let k = first; k < list.length; k++) {
      const h = list[k];
      if (h.value === 0.0) continue;
      const sigma = h.sigmas[i];
      const g = cv.dist2Lgrad(x, h.centers[i]);
      const a = h.W * 1.0 * h.value * (0.5 / (sigma * sigma));
      for (let d = 0; d < g.length; d++) forces[i][d] += a * g[d];
    }
  }

  /** calc_energy: the grid value at the current bin (or the off-grid hills), then the hills not projected yet. */
  private calcEnergy(values: Float64Array[] | null): void {
    this.energy = 0.0;
    let ok = false;
    let bin: number[] = [];
    if (this.useGrids) {
      bin = this.hillsEnergy!.index((values ?? this.values).map((v) => v[0]));
      ok = this.hillsEnergy!.indexOk(bin);
    }
    if (ok) this.energy += this.hillsEnergy!.data[this.hillsEnergy!.address(bin)];
    else this.energy = this.calcHills(this.hillsOffGrid, 0, this.energy, values);
    this.energy = this.calcHills(this.hills, this.newHillsBegin, this.energy, values);
  }

  /** calc_forces: minus the grid gradient at the current bin (or the off-grid hills), then the new hills. */
  private calcForces(values: Float64Array[] | null): void {
    for (const f of this.forces) f.fill(0);
    let ok = false;
    let bin: number[] = [];
    if (this.useGrids) {
      bin = this.hillsEnergy!.index((values ?? this.values).map((v) => v[0]));
      ok = this.hillsEnergy!.indexOk(bin);
    }
    if (ok) {
      const g = this.hillsGradients!;
      const a = g.address(bin);
      for (let ic = 0; ic < this.colvars.length; ic++) this.forces[ic][0] += -1.0 * g.data[a + ic];
    } else {
      for (let ic = 0; ic < this.colvars.length; ic++) this.calcHillsForce(ic, this.hillsOffGrid, 0, this.forces, values);
    }
    for (let ic = 0; ic < this.colvars.length; ic++) this.calcHillsForce(ic, this.hills, this.newHillsBegin, this.forces, values);
  }

  /**
   * project_hills: at every grid point, the energy and the forces of the given hills are accumulated (acc_value; the
   * gradient grid sums minus the forces, acc_force); unless keepHills, all hills are then forgotten.
   */
  private projectHills(first: number, last: number): void {
    const he = this.hillsEnergy!, hg = this.hillsGradients!;
    const nv = this.colvars.length;
    const list = this.hills.slice(first, last);
    const vals = this.colvars.map(() => new Float64Array(1));
    const f = this.colvars.map(() => new Float64Array(1));
    const ix = new Array(he.nd).fill(0);
    const gx = new Array(hg.nd).fill(0);
    for (; he.indexOk(ix) && hg.indexOk(gx);) {
      for (let i = 0; i < nv; i++) vals[i][0] = he.binToValue(ix[i], i);
      const e = this.calcHills(list, 0, 0.0, vals);
      he.data[he.address(ix)] += e;
      const ga = hg.address(gx);
      for (let i = 0; i < nv; i++) {
        f[i][0] = 0.0;
        this.calcHillsForce(i, list, 0, f, vals);
      }
      for (let i = 0; i < nv; i++) hg.data[ga + i] -= f[i][0];
      he.incr(ix);
      hg.incr(gx);
    }
    if (!this.keepHills) {
      this.hills = [];
      this.newHillsBegin = 0;
    }
  }

  /** output_traj: one line of the hills trajectory. */
  private hillTraj(h: Hill): string {
    let s = padLeft(String(h.it), IT_WIDTH) + ' ';
    s += '  ';
    h.centers.forEach((c, i) => { s += ' ' + valueStream(c, this.colvars[i].type, sci21); });
    s += '  ';
    for (const sg of h.sigmas) s += ' ' + sci21(sg);
    s += '  ' + sci21(h.W) + '\n';
    return s;
  }

  /** write_hill (formatted): the step, the weight, the centres and the widths (twice the sigmas). */
  private hillState(h: Hill): string {
    let s = `hill {\nstep ${padLeft(String(h.it), IT_WIDTH)}\nweight ${sci21(h.W)}\ncenters `;
    h.centers.forEach((c, i) => { s += ' ' + valueStream(c, this.colvars[i].type, sci21); });
    s += '\nwidths ';
    for (const sg of h.sigmas) s += ' ' + sci21(2.0 * sg);
    return s + '\n}\n';
  }

  /**
   * colvarbias::read_state for this bias's block (the configuration's step and keepHills: set_state_params) and
   * read_state_data_template_: with grids, both grids as written (their parameters replace the current ones when they
   * differ: parse_params, init_from_boundaries, setup), then the hills; a hill not newer than the state's step is
   * skipped unless the state kept every hill ("keepHills on"). The hills read count as projected (new_hills_begin is
   * set past them); hills that were in memory before are dropped.
   */
  readStateBlock(tokens: string[], fileName: string): void {
    const t = new StateTokens(tokens, () => colvarsError(`Error: in reading state data for bias "${this.name}" from "${fileName}".`));
    // configuration { step N name X [keepHills on] }
    t.expect('configuration'); t.expect('{');
    let stateStep = this.module.it;
    let restartKeepHills = false;
    while (!t.done() && t.peek() !== '}') {
      const k = t.next();
      const v = t.next();
      if (k === 'step') stateStep = Number(v);
      else if (k === 'keepHills') restartKeepHills = /^(on|yes|true)$/i.test(v);
    }
    t.expect('}');
    if (restartKeepHills) this.module.log('This state file/stream contains explicit hills.');
    if (this.useGrids) {
      // read_grid_data_template_: a missing key or an unreadable grid (read_restart) is "couldn't read grid data"
      for (const [key, g] of [['hills_energy', this.hillsEnergy!], ['hills_energy_gradients', this.hillsGradients!]] as const) {
        let ok = t.peek() === key;
        if (ok) {
          t.next();
          try { this.readGrid(t, g); } catch { ok = false; }
        }
        if (!ok) throw colvarsError(`Error: couldn't read grid data for metadynamics bias "${this.name}"; if useGrids was off when the state file was written, try enabling rebinGrids now to regenerate the grids.`);
      }
      this.module.log('  successfully read the biasing potential and its gradients from grids.');
    }
    const existing = this.hills.length > 0;
    const oldSize = this.hills.length, oldOffGrid = this.hillsOffGrid.length;
    // read_hill: step, then weight, centers and widths (twice the sigmas)
    while (!t.done() && t.peek() === 'hill') {
      t.next(); t.expect('{');
      t.expect('step');
      const it = t.num();
      let W = 0.0;
      const centers = this.colvars.map((cv) => new Float64Array(cv.x.length));
      const sigmas = this.colvars.map(() => 0.0);
      if (t.peek() === 'weight') { t.next(); W = t.num(); }
      if (t.peek() === 'centers') {
        t.next();
        this.colvars.forEach((cv, i) => {
          if (cv.type === 'scalar') { centers[i][0] = t.num(); return; }
          t.expect('(');
          for (let d = 0; d < cv.x.length; d++) { if (d) t.expect(','); centers[i][d] = t.num(); }
          t.expect(')');
        });
      }
      if (t.peek() === 'widths') { t.next(); for (let i = 0; i < sigmas.length; i++) sigmas[i] = t.num() / 2.0; }
      t.expect('}');
      if (it <= stateStep && !restartKeepHills) continue;
      const h: Hill = { it, W, centers, sigmas, value: 0.0 };
      this.hills.push(h);
      if (this.useGrids) {
        const minDist = this.hillsEnergy!.binDistanceFromBoundaries(centers.map((c) => c[0]), true);
        if (minDist < 3.0 * Math.floor(this.hillWidth) + 1.0) this.hillsOffGrid.push(copyHill(h));
      }
    }
    if (!t.done()) t.fail();
    this.module.log(`  successfully read ${this.hills.length - oldSize} explicit hills from state.`);
    if (existing) {
      this.hills.splice(0, oldSize);
      this.hillsOffGrid.splice(0, oldOffGrid);
    }
    this.newHillsBegin = this.hills.length;
    if (this.useGrids && this.hillsOffGrid.length) this.module.log(`${this.hillsOffGrid.length} hills are near the grid boundaries: they will be computed analytically and saved to the state files.`);
    this.module.log(`Restarted metadynamics bias "${this.name}" with step number ${stateStep}.`);
  }

  /** colvar_grid::read_restart: grid_parameters (parse_params in restart mode), then the values (read_raw). */
  private readGrid(t: StateTokens, g: ColvarGrid): void {
    t.expect('grid_parameters'); t.expect('{');
    const keys = ['n_colvars', 'lower_boundaries', 'upper_boundaries', 'widths', 'sizes'];
    const params = new Map<string, number[]>();
    while (!t.done() && t.peek() !== '}') {
      const k = t.next();
      const vals: number[] = [];
      while (!t.done() && t.peek() !== '}' && !keys.includes(t.peek())) vals.push(t.num());
      params.set(k, vals);
    }
    t.expect('}');
    const nd = params.get('n_colvars')?.[0] ?? g.nd;
    if (nd !== g.nd) throw colvarsError(`Error: trying to read data for a grid that contains a different number of colvars (${nd}) than the grid defined in the configuration file(${g.nd}).`);
    const oldNx = g.nx.slice(), oldLb = g.lower.slice(), oldUb = g.upper.slice(), oldW = g.widths.slice();
    g.lower = params.get('lower_boundaries') ?? g.lower;
    g.upper = params.get('upper_boundaries') ?? g.upper;
    g.widths = params.get('widths') ?? g.widths;
    g.nx = params.get('sizes') ?? g.nx;
    const far = (i: number, a: number, b: number) => Math.sqrt(g.cv[i].dist2(Float64Array.of(a), Float64Array.of(b))) > 1.0e-10;
    let changed = false;
    for (let i = 0; i < g.nd; i++) {
      if (oldNx[i] !== g.nx[i] || far(i, oldLb[i], g.lower[i]) || far(i, oldUb[i], g.upper[i]) || Math.abs(oldW[i] - g.widths[i]) > 1.0e-10) changed = true;
    }
    if (changed) { g.initFromBoundaries(); g.setup(g.nx, g.mult); }
    for (let k = 0; k < g.data.length; k++) g.data[k] = t.num();
  }

  /** colvarbias_meta::get_state_params: "keepHills on" (unindented) when the hills are kept. */
  protected stateParams(step: number): string {
    return super.stateParams(step) + (this.keepHills ? 'keepHills on\n' : '');
  }

  /** write_state_data: with grids, project the pending hills first, then both grids and the off-grid hills. */
  protected stateData(): string {
    let s = '';
    if (this.useGrids) {
      this.projectNewHills();
      s += '\nhills_energy\n' + this.hillsEnergy!.restartText();
      s += '\nhills_energy_gradients\n' + this.hillsGradients!.restartText();
    }
    const list = !this.useGrids || this.keepHills ? this.hills : this.hillsOffGrid;
    for (const h of list) s += this.hillState(h);
    return s;
  }

  /** setup_output: the PMF prefix (with the bias name when several biases write one) and the hills trajectory file. */
  setupOutput(): void {
    this.outputPrefix = this.module.outputPrefixValue();
    if (this.module.biases.filter((b) => (b as Partial<Metadynamics>).calcPmf).length > 1) this.outputPrefix += '.' + this.name;
    if (this.hillsTraj) this.module.openOutput(this.hillsTrajName());
  }

  private hillsTrajName(): string {
    return `${this.module.outputPrefixValue()}.colvars.${this.name}.hills.traj`;
  }

  /** write_output_files: the PMF (write_pmf) and the buffered hills trajectory. */
  writeOutputFiles(): void {
    if (this.dumpFes) {
      // write_pmf: -(V - max V), times (T_bias + T) / T_bias when well-tempered
      const pmf = this.hillsEnergy!.clone();
      pmf.data.fill(0);
      for (let k = 0; k < pmf.data.length; k++) pmf.data[k] += this.hillsEnergy!.data[k];
      let max = pmf.data[0];
      for (let k = 1; k < pmf.data.length; k++) if (pmf.data[k] > max) max = pmf.data[k];
      for (let k = 0; k < pmf.data.length; k++) pmf.data[k] += -1.0 * max;
      for (let k = 0; k < pmf.data.length; k++) pmf.data[k] *= -1.0;
      if (this.wellTempered) {
        const s = (this.biasTemperature + this.module.targetTemperature) / this.biasTemperature;
        for (let k = 0; k < pmf.data.length; k++) pmf.data[k] *= s;
      }
      this.module.writeWholeFile(this.outputPrefix + '.pmf', pmf.multicolText());
    }
    if (this.hillsTraj) {
      const name = this.hillsTrajName();
      this.module.openOutput(name);
      if (this.hillsTrajBuf) this.module.appendOutput(name, this.hillsTrajBuf);
      this.hillsTrajBuf = '';
    }
  }
}

/** The bias keywords of the library, in its order of parsing (colvarmodule::parse_biases). */
const BIAS_TYPES = ['abf', 'abmd', 'ALB', 'harmonic', 'harmonicWalls', 'histogram', 'histogramRestraint', 'linear', 'metadynamics', 'reweightaMD', 'opes_metad'];

/** What the module needs from the engine: files and the log. */
export interface ColvarsHost {
  readFile(name: string): string | undefined;
  writeFile(name: string, text: string, append: boolean): void;
  /** Renames a file of the session, if it exists. */
  rename(from: string, to: string): void;
  exists(name: string): boolean;
  log(text: string): void;
}

/** colvarmodule with the colvarproxy_lammps state that drives it. */
export class ColvarsModule {
  readonly atoms = new ColvarsAtoms();
  readonly colvars: Colvar[] = [];
  readonly biases: Bias[] = [];
  private readonly configQueue: { cmd: 'config' | 'configfile'; text: string }[] = [];
  private biasCount = new Map<string, number>();
  trajFreq = 100;
  restartFreq = 0;
  it = 0;
  itRestart = 0;
  private firstTimestep = true;
  private previousStep = 0;
  /** proxy->simulation_running(): false before the first run's setup. */
  private running = false;
  private outputPrefix = '';
  private trajName = '';
  private trajWriteLabels = true;
  /** Output files this module opened (colvarproxy_io output streams). */
  private readonly open = new Set<string>();
  inputPrefix = '';
  /** force->angstrom of the unit style (proxy->angstrom_to_internal), set by the fix. */
  angstrom = 1.0;
  /** integration timestep in fs (dt * force->femtosecond). */
  dt = 1.0;
  readonly bc = new Boundaries();
  biasEnergy = 0.0;
  /** proxy->boltzmann(): force->boltz of the unit style. */
  boltzmann = 1.0;
  /** proxy->target_temperature(): the t_target of the tstat fix when fix colvars was defined, else 0. */
  targetTemperature = 0.0;
  /** proxy->simulation_continuing(): the step did not advance by one since the last compute (run 0, a new run). */
  continuing = false;

  /** cvm::step_relative(). */
  stepRelative(): number { return this.it - this.itRestart; }

  /** cvm::log. */
  log(text: string): void { this.host.log(text); }

  /** cvmodule->output_prefix(). */
  outputPrefixValue(): string { return this.outputPrefix; }

  /** output_stream on first use (backup of an existing file), kept open. */
  openOutput(name: string): void { this.openStream(name); }

  appendOutput(name: string, text: string): void { this.host.writeFile(name, text, true); }

  /** output_stream, write, close_output_stream: an existing file is backed up each time. */
  writeWholeFile(name: string, text: string): void {
    if (this.host.exists(name)) this.host.rename(name, name + (name.includes('.colvars.state') ? '.old' : '.BAK'));
    this.host.writeFile(name, text, false);
  }

  constructor(private readonly host: ColvarsHost) {
    this.atoms.io.log = (t) => host.log(t);
    this.atoms.io.readFile = (name) => host.readFile(name);
    this.atoms.io.toInternal = (l) => l * this.angstrom;
  }

  /** colvarproxy::add_config. */
  addConfig(cmd: 'config' | 'configfile', text: string): void {
    this.configQueue.push({ cmd, text });
  }

  /** colvarproxy_lammps::init: the engine's step, when it is not 0, starts the count; the timestep in fs. */
  initFromEngine(step: number, dtFs: number): void {
    if (step !== 0) { this.it = step; this.itRestart = step; }
    this.dt = dtFs;
  }

  /** colvarscript::run with the commands of this port, config and configfile (colvarscript_commands.h), which queue configuration. */
  runScript(words: string[]): void {
    const cmd = words[0];
    if (cmd !== 'config' && cmd !== 'configfile') throw colvarsError(`Error: the Colvars script command "${cmd}" is not supported by the browser engine (supported: config, configfile).`);
    if (words.length !== 2) throw colvarsError(`Error: wrong number of arguments to command "${cmd}"; 1 expected, ${words.length - 1} given.`);
    this.addConfig(cmd, words[1]);
  }

  /** colvarproxy::parse_module_config: reads the queued configuration. */
  parseModuleConfig(): void {
    while (this.configQueue.length) {
      const p = this.configQueue.shift()!;
      if (p.cmd === 'config') this.readConfig(p.text);
      else {
        const text = this.host.readFile(p.text);
        if (text === undefined) throw colvarsError(`Error: cannot read from file "${p.text}".`);
        this.host.log(`Reading new configuration from file "${p.text}":`);
        this.readConfig(text);
      }
    }
  }

  /** colvarmodule::parse_config: global parameters, colvars and then the biases by type. */
  private readConfig(text: string): void {
    const c = new Conf(text);
    // parse_global_params
    c.get('logLevel'); c.get('debugGradientsStepSize'); c.get('eigenvalueCrossingThreshold');
    // rotation::monitor_crossings keeps the sign of the quaternion of the step before, which the rotations here do not
    const monitor = c.get('monitorEigenvalueCrossing');
    if (monitor !== undefined && parseBool(monitor, 'monitorEigenvalueCrossing')) throw colvarsError('Error: the Colvars keyword "monitorEigenvalueCrossing" is not supported by the browser engine.');
    const units = c.get('units');
    if (units !== undefined) throw colvarsError('Error: the Colvars keyword "units" is not supported by the browser engine (the colvars use the units of the LAMMPS input).');
    for (const f of c.all('indexFile')) readIndexFile(this.atoms.io, f.trim());
    c.get('smp');
    const an = c.get('analysis');
    if (an !== undefined) parseBool(an, 'analysis');
    const tf = c.get('colvarsTrajFrequency');
    if (tf !== undefined) this.trajFreq = parseInt10(tf, 'colvarsTrajFrequency');
    const rf = c.get('colvarsRestartFrequency');
    if (rf !== undefined) this.restartFreq = parseInt10(rf, 'colvarsRestartFrequency');
    if (this.trajFreq < 0 || this.restartFreq < 0) throw colvarsError('Error: colvarsTrajFrequency and colvarsRestartFrequency must not be negative.');
    for (const k of ['scriptedColvarForces', 'scriptingAfterBiases']) {
      const v = c.get(k);
      if (v !== undefined && parseBool(v, k)) throw colvarsError(`Error: "${k}" (scripted forces) is not supported by the browser engine.`);
    }
    if (c.get('sourceTclFile') !== undefined) throw colvarsError('Error: Tcl scripting (sourceTclFile) is not supported by the browser engine.');
    // parse_colvars
    let added = false;
    for (const v of c.all('colvar')) {
      if (v.trim() === '') throw colvarsError('Error: "colvar" keyword found without any configuration.');
      const cv = new Colvar(this.atoms, v, this.colvars.length + 1, (n) => this.colvars.some((x) => x.name === n), { angstrom: this.angstrom, log: (t: string) => this.host.log(t) });
      this.colvars.push(cv);
      added = true;
    }
    // parse_biases
    for (const type of BIAS_TYPES) {
      const confs = c.all(type);
      if (confs.length === 0) continue;
      if (type !== 'harmonic' && type !== 'harmonicWalls' && type !== 'metadynamics') throw colvarsError(`Error: the Colvars bias "${type}" is not supported by the browser engine (supported: harmonic, harmonicWalls, metadynamics).`);
      for (const v of confs) {
        if (v.trim() === '') throw colvarsError(`Error: keyword "${type}" found without configuration.`);
        const lower = type.toLowerCase();
        const rank = (this.biasCount.get(lower) ?? 0) + 1;
        this.biasCount.set(lower, rank);
        this.biases.push(type === 'harmonic' ? new Harmonic(v, rank, this) : type === 'harmonicWalls' ? new HarmonicWalls(v, rank, this) : new Metadynamics(v, rank, this));
        added = true;
      }
    }
    // time_dependent_biases: more than one bias whose forces change with time (here the metadynamics biases)
    const timeBiases = this.biases.filter((b) => b instanceof Metadynamics).map((b) => b.name);
    if (timeBiases.length > 1) {
      this.host.log(`WARNING: there are ${timeBiases.length} time-dependent biases with non-zero force parameters:\n{${timeBiases.join(', ')}}\nPlease ensure that their forces do not counteract each other.`);
    }
    c.check('the global configuration');
    if (added) this.trajWriteLabels = true;
  }

  /** colvarproxy_lammps::setup: the timestep, atom groups (masses), the input state and the output files. */
  setup(dtFs: number): void {
    this.dt = dtFs;
    this.running = true;
    for (const cv of this.colvars) for (const cvc of cv.cvcs) for (const g of cvc.groups) g.setup();
    this.setupInput();
    this.setupOutput();
  }

  /** colvarmodule::setup_input: reads the input state once. */
  private setupInput(): void {
    if (this.inputPrefix === '') return;
    let name = this.inputPrefix + '.colvars.state';
    if (!this.host.exists(name)) {
      name = this.inputPrefix;
      if (!this.host.exists(name)) throw colvarsError(`Error: cannot open file "${name}" for reading (input state file).`);
    }
    this.inputPrefix = '';
    this.host.log(`Loading state from text file "${name}".`);
    this.readState(this.host.readFile(name) ?? '', name);
  }

  /** colvarmodule::read_state (formatted): the configuration block, then each colvar and bias. */
  private readState(text: string, name: string): void {
    const c = new Conf(text);
    const conf = c.all('configuration');
    if (conf.length) {
      const cc = new Conf(conf[0]);
      const step = cc.get('step');
      this.itRestart = step !== undefined ? parseInt10(step, 'step') : 0;
      this.it = this.itRestart;
    }
    for (const v of c.all('colvar')) {
      const cc = new Conf(v);
      const nm = (cc.get('name') ?? '').trim();
      const cv = this.colvars.find((x) => x.name === nm);
      if (!cv) { this.host.log(`Warning: input state file contains unknown colvar object "${nm}", discarding.`); continue; }
      const xs = cc.get('x');
      if (xs === undefined) throw colvarsError(`Error: restart file does not contain the value of the colvar "${nm}".`);
      const vals = splitValues(xs);
      const v0 = vals[0];
      cv.xRestart = Array.isArray(v0) ? Float64Array.from(v0) : Float64Array.of(v0 as number);
      if (cv.xRestart.length !== cv.x.length) throw colvarsError(`Error: in reading the state of colvar "${nm}" from "${name}": wrong number of values.`);
    }
    for (const v of c.all('metadynamics')) {
      const inner = new Conf(new Conf(v).all('configuration')[0] ?? '');
      const nm = (inner.get('name') ?? '').trim();
      const bias = this.biases.find((b) => b.name === nm);
      if (bias instanceof Metadynamics) bias.readStateBlock(v.split(/\s+/).filter((t) => t), name);
      else this.host.log(`Warning: input state file contains unknown bias object "${nm}", discarding.`);
    }
    for (const key of ['restraint', 'harmonic']) {
      for (const v of c.all(key)) {
        const cc = new Conf(v);
        const inner = cc.all('configuration');
        const ic = new Conf(inner[0] ?? '');
        const nm = (ic.get('name') ?? '').trim();
        if (!this.biases.some((b) => b.name === nm)) this.host.log(`Warning: input state file contains unknown bias object "${nm}", discarding.`);
      }
    }
  }

  /** colvarmodule::setup_output. */
  private setupOutput(): void {
    if (this.outputPrefix !== this.pendingOutputPrefix) {
      this.outputPrefix = this.pendingOutputPrefix;
      if (this.open.has(this.trajName)) { this.open.delete(this.trajName); this.trajWriteLabels = true; }
      this.trajName = this.outputPrefix ? this.outputPrefix + '.colvars.traj' : '';
      for (const b of this.biases) b.setupOutput();
    }
  }

  /** The output prefix the fix sets at each setup (proxy->set_output_prefix). */
  pendingOutputPrefix = '';

  /** colvarproxy_lammps::compute: the step counter, the box, then colvarmodule::calc. Returns the bias energy. */
  compute(ntimestep: number, periodic: [boolean, boolean, boolean], A: number[], B: number[], C: number[]): number {
    if (this.firstTimestep) this.firstTimestep = false;
    else if (ntimestep - this.previousStep === 1) { this.it++; this.continuing = false; } else this.continuing = true;
    this.previousStep = ntimestep;
    this.bc.set(periodic[0], periodic[1], periodic[2], A, B, C);
    this.atoms.force.fill(0);
    this.biasEnergy = 0.0;
    this.calc();
    return this.biasEnergy;
  }

  /** colvarmodule::calc. */
  private calc(): void {
    // calc_colvars
    for (const cv of this.colvars) cv.calc(this.bc, this.running, this.it - this.itRestart);
    // calc_biases
    for (const cv of this.colvars) cv.fb.fill(0);
    let total = 0.0;
    for (const b of this.biases) b.update();
    for (const b of this.biases) total += b.energy;
    // update_colvar_forces
    for (const b of this.biases) b.communicateForces();
    this.biasEnergy += total;
    let colvarEnergy = 0.0;
    for (const cv of this.colvars) { cv.updateForces(); colvarEnergy += 0.0; }
    this.biasEnergy += colvarEnergy;
    for (const cv of this.colvars) if (cv.applyForceFlag) cv.communicateForces();
    // trajectory and restart files
    if (this.trajFreq && this.trajName) this.writeTrajFiles();
    if (this.restartFreq && this.it - this.itRestart > 0 && this.it % this.restartFreq === 0) {
      if (this.outputPrefix) this.writeRestartFile(this.outputPrefix + '.colvars.state');
    }
    // the output files of each bias at its outputFreq
    for (const b of this.biases) {
      if (b.outputFreq > 0 && this.it - this.itRestart > 0 && this.it % b.outputFreq === 0) b.writeOutputFiles();
    }
  }

  /** colvarproxy_io::output_stream on first use: an existing file is kept as NAME.old (state) or NAME.BAK. */
  private openStream(name: string): void {
    if (this.open.has(name)) return;
    if (this.host.exists(name)) this.host.rename(name, name + (name.includes('.colvars.state') ? '.old' : '.BAK'));
    this.host.writeFile(name, '', false);
    this.open.add(name);
  }

  /** colvarmodule::write_traj_files. */
  private writeTrajFiles(): void {
    this.openStream(this.trajName);
    let text = '';
    if (this.it - this.itRestart === 0 || this.trajWriteLabels || this.it % (this.trajFreq * 1000) === 0) {
      text += this.trajLabel();
      this.trajWriteLabels = false;
    }
    if (this.it % this.trajFreq === 0) text += this.trajLine();
    if (text) this.host.writeFile(this.trajName, text, true);
  }

  private trajLabel(): string {
    let s = '# ' + wrapString('step', IT_WIDTH - 2) + ' ';
    for (const cv of this.colvars) {
      const w = cv.outputWidth();
      s += ' ';
      if (cv.outputValue) s += ' ' + wrapString(cv.name, w);
      if (cv.outputAppliedForce) s += ' fa_' + wrapString(cv.name, w - 3);
    }
    for (const b of this.biases) s += b.trajLabel();
    return s + '\n';
  }

  private trajLine(): string {
    let s = padLeft(String(this.it), IT_WIDTH) + ' ';
    for (const cv of this.colvars) {
      s += ' ';
      if (cv.outputValue) s += ' ' + valueStream(cv.x, cv.type, fmtSci);
      if (cv.outputAppliedForce) s += ' ' + valueStream(cv.f, cv.type, fmtSci);
    }
    for (const b of this.biases) s += b.trajLine();
    return s + '\n';
  }

  /** colvarmodule::write_restart_file: the formatted state. */
  writeRestartFile(name: string): void {
    this.host.log(`Saving collective variables state to "${name}".`);
    if (this.host.exists(name)) this.host.rename(name, name + (name.includes('.colvars.state') ? '.old' : '.BAK'));
    this.host.writeFile(name, this.stateText(), false);
  }

  /** write_state_template_: the configuration block, each colvar, each bias. */
  stateText(): string {
    let s = `configuration {\n  step ${padLeft(String(this.it), IT_WIDTH)}\n  dt ${fmtDt(this.dt)}\n  version ${COLVARS_VERSION}\n}\n\n`;
    for (const cv of this.colvars) s += `colvar {\n  name ${cv.name}\n  x ${valueStream(cv.x, cv.type, fmtGen)}\n}\n\n`;
    for (const b of this.biases) s += b.stateText(this.it);
    return s;
  }

  /** colvarproxy::post_run: the final state file. */
  postRun(): void {
    if (!this.outputPrefix) return;
    this.writeRestartFile(this.outputPrefix + '.colvars.state');
    // colvarmodule::write_output_files: the biases whose files were not written at this step already
    for (const b of this.biases) {
      if (b.outputFreq === 0 || this.it - this.itRestart === 0 || this.it % b.outputFreq !== 0) b.writeOutputFiles();
    }
  }

  /** The number of array columns (the largest colvar size). */
  arrayCols(): number {
    let n = 0;
    for (const cv of this.colvars) n = Math.max(n, cv.x.length);
    return n;
  }
}
