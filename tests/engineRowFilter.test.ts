import { describe, expect, it } from 'vitest';
import { RowFilter, ROW_BLOCK } from '../src/engine/force/rowFilter';
import { NEIGHMASK, SBBITS } from '../src/engine/neighbor';
import { Session } from '../src/engine/interpreter';

/*
 * The neighbor-row prefilter of the pair loops (src/engine/force/rowFilter.ts) and the pair styles that use it with
 * rows in blocks of ROW_BLOCK: lj/cut (per-atom tallies in a second pass) and lj/charmm/coul/long (per-atom tallies
 * through the base class's loop). The forces must not depend on whether per-atom energies or virials are tallied.
 */

/** A deterministic pseudo-random sequence in [0, 1). */
const lcg = (seed: number) => () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);

describe('RowFilter', () => {
  const rnd = lcg(7);
  const nat = 1500;
  const x = new Float64Array(3 * nat);
  for (let k = 0; k < x.length; k++) x[k] = 10 * rnd();
  x[3 * 5] = Number.NaN; // an entry whose distance is NaN is kept, as the unfiltered loops ran it
  const type = new Int32Array(nat);
  for (let i = 0; i < nat; i++) type[i] = 1 + (i % 2);
  // one row of every other atom (more entries than the scratch arrays start with), with special bits on some
  const nb = new Int32Array(nat - 1);
  for (let k = 0; k < nb.length; k++) nb[k] = (k + 1) | ((k % 7 === 0 ? 1 : 0) << SBBITS);
  const xi = x[0], yi = x[1], zi = x[2];
  const rsqOf = (j: number) => (xi - x[3 * j]) ** 2 + (yi - x[3 * j + 1]) ** 2 + (zi - x[3 * j + 2]) ** 2;

  it('keeps, in order, the entries with rsq < cutsq or NaN, with their rsq and raw neighbor word', () => {
    const rf = new RowFilter();
    const n = rf.within(x, nb, 0, nb.length, xi, yi, zi, 9);
    const want = [...nb].filter((jj) => !(rsqOf(jj & NEIGHMASK) >= 9));
    expect(n).toBe(want.length);
    expect(rf.jj.length).toBeGreaterThanOrEqual(nb.length); // the scratch arrays grew past their first size
    expect([...rf.jj.subarray(0, n)]).toEqual(want);
    for (let k = 0; k < n; k++) expect(Object.is(rf.rsq[k], rsqOf(rf.jj[k] & NEIGHMASK))).toBe(true);
    expect(want.some((jj) => (jj & NEIGHMASK) === 5)).toBe(true);
  });

  it('withinTyped takes the cutoff of the type pair', () => {
    const rf = new RowFilter();
    const nt = 3, ti = type[0] * nt;
    const cutsq = new Float64Array(nt * nt);
    cutsq[ti + 1] = 4; cutsq[ti + 2] = 16;
    const n = rf.withinTyped(x, nb, 10, 900, xi, yi, zi, type, ti, cutsq);
    const want = [...nb.subarray(10, 900)].filter((jj) => !(rsqOf(jj & NEIGHMASK) >= cutsq[ti + type[jj & NEIGHMASK]]));
    expect([...rf.jj.subarray(0, n)]).toEqual(want);
  });
});

/** Runs a script and returns the session. */
const run = async (text: string) => {
  const session = new Session({ emit: () => {} });
  await session.execute(text);
  return session;
};

const sum = (a: ArrayLike<number>) => { let t = 0; for (let i = 0; i < a.length; i++) t += a[i]; return t; };

/** The forces of a script without and with per-atom energy and virial tallies; the tallied pair energy and the global one. */
const withAndWithoutTally = async (setup: string) => {
  const plain = await run(`${setup}\nrun 0`);
  const tallied = await run(`${setup}
compute pa all pe/atom pair
compute sa all stress/atom NULL pair
compute ps all reduce sum c_pa
compute ss all reduce sum c_sa[1] c_sa[2] c_sa[3]
compute pp all pair ${setup.match(/pair_style\s+(\S+)/)![1]}
thermo_style custom step pe c_ps c_ss[1] c_ss[2] c_ss[3] c_pp
run 0`);
  const st = tallied.sys.state;
  return {
    nAtoms: st.n,
    fPlain: Array.from(plain.sys.state.f.subarray(0, 3 * st.n)),
    fTallied: Array.from(st.f.subarray(0, 3 * st.n)),
    eatom: sum(tallied.sys.compute('pa').peratomValues()),
    epair: tallied.sys.compute('pp').scalarValue(),
  };
};

describe('pair loops in row blocks: forces with and without per-atom tallies', () => {
  it('lj/cut over more than one block of rows', async () => {
    const r = await withAndWithoutTally(`
units lj
atom_style atomic
lattice fcc 0.8442
region box block 0 6 0 6 0 6
create_box 2 box
create_atoms 1 box
set group all type/fraction 2 0.3 4321
mass * 1.0
displace_atoms all random 0.05 0.05 0.05 1234 units box
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0
pair_coeff 1 2 1.2 1.1 2.2
pair_coeff 2 2 0.8 0.9`);
    expect(r.nAtoms).toBeGreaterThan(ROW_BLOCK);
    expect(r.fTallied).toEqual(r.fPlain);
    expect(r.eatom).toBeCloseTo(r.epair, 8);
  });

  it('lj/charmm/coul/long over more than one block of rows', async () => {
    const r = await withAndWithoutTally(`
units real
atom_style charge
lattice sc 3.5
region box block 0 10 0 9 0 9
create_box 1 box
create_atoms 1 box
mass 1 12.0
set group all charge 0.4
group odd id 1:810:2
set group odd charge -0.4
displace_atoms all random 0.3 0.3 0.3 99 units box
pair_style lj/charmm/coul/long 6.0 8.0
pair_coeff 1 1 0.1 3.0
kspace_style ewald 1.0e-4`);
    expect(r.nAtoms).toBeGreaterThan(ROW_BLOCK);
    expect(r.fTallied).toEqual(r.fPlain);
    expect(r.eatom).toBeCloseTo(r.epair, 6);
  });
});
