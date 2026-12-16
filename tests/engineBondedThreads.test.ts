import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { Session } from '../src/engine/interpreter';
import type { EngineEvent } from '../src/engine/types';
import { SharedThreadsBackend } from '../src/engine/cpu/pairThreads';
import { PairThreadWorker, type PairThreadMessage, type PairWorkerLike } from '../src/engine/cpu/pairThreadsCore';
import { THREADED_PAIRS } from '../src/engine/cpu/threadedPairFactories';

/*
 * The bonded terms on the shared-memory pair threads (src/engine/cpu/bondedThreads.ts). The workers run in-process
 * (each message is handled at once, so the first worker claims every chunk of a call, unless it fails), which
 * exercises the shared arrays, the worker's copy of the style and the reduction. Each threaded style must give the
 * one-thread energies, virial and forces up to the order of the additions; every other case must fall back to the
 * engine thread unchanged.
 */

class InProcessWorker implements PairWorkerLike {
  onmessage: ((ev: MessageEvent) => void) | null = null;
  readonly worker = new PairThreadWorker(THREADED_PAIRS);
  bondedRuns = 0;
  postMessage(msg: unknown): void {
    const m = msg as PairThreadMessage;
    if (m.type === 'bonded' && m.op === 'run') this.bondedRuns++;
    this.worker.handle(m);
  }
  terminate(): void {}
}

/**
 * A worker that answers the bonded calls without claiming a chunk (it only reports itself done), so the engine thread
 * computes every chunk: the engine thread's side of the chunks and of the force sum.
 */
class IdleBondedWorker extends InProcessWorker {
  private ctl: Int32Array | null = null;
  postMessage(msg: unknown): void {
    const m = msg as PairThreadMessage;
    if (m.type !== 'bonded') { this.worker.handle(m); return; }
    if (m.op === 'init') { this.ctl = new Int32Array(m.ctl); Atomics.add(this.ctl, 3, 1); }
    if (m.op === 'run') { this.bondedRuns++; Atomics.add(this.ctl!, 0, 1); }
  }
}

const CHAIN_DATA = readFileSync(join(__dirname, 'oracle', 'mol_chains.data'), 'utf8');
/** The same atoms for atom_style full: a charge column (0) after the type in the Atoms section. */
const CHAIN_DATA_FULL = (() => {
  let inAtoms = false;
  return CHAIN_DATA.split('\n').map((l) => {
    if (/^Atoms/.test(l)) { inAtoms = true; return 'Atoms # full'; }
    if (inAtoms && /^[A-Z]/.test(l)) inAtoms = false;
    if (!inAtoms || l.trim() === '') return l;
    const w = l.trim().split(/\s+/);
    return [...w.slice(0, 3), '0.0', ...w.slice(3)].join(' ');
  }).join('\n');
})();

/** tests/oracle/mol_chains.data (branched chains crossing the periodic boundaries), replicated, with every style harmonic. */
const BASE = {
  head: 'units lj\natom_style molecular\nread_data mol_chains.data\nreplicate 2 2 2\npair_style lj/cut 2.5\npair_coeff * * 0.5 0.9\n',
  bond: 'bond_style harmonic\nbond_coeff * 120.0 1.05\n',
  angle: 'angle_style harmonic\nangle_coeff * 40.0 109.5\n',
  dihedral: 'dihedral_style harmonic\ndihedral_coeff * 1.5 -1 3\n',
  improper: 'improper_style harmonic\nimproper_coeff * 12.0 20.0\n',
};
type Parts = Partial<typeof BASE>;
const input = (p: Parts): string => {
  const q = { ...BASE, ...p };
  return `${q.head}${q.bond}${q.angle}${q.dihedral}${q.improper}`;
};
/** CHARMM dihedrals with 1-4 terms: charges, a CHARMM pair style and special_bonds charmm. */
const charmmHead = (pair: string): string => 'units lj\natom_style full\nread_data mol_chains_full.data\nreplicate 2 2 2\n'
  + `set type 1 charge 0.3\nset type 2 charge -0.2\nset type 3 charge 0.1\npair_style ${pair} 2.0 2.5\npair_coeff * * 0.5 0.9 0.3 0.8\npair_coeff 1 2 0.4 1.0 0.2 0.9\nspecial_bonds charmm\n`;

/** Each threaded style (cpu/bondedThreads.ts STYLES), with the other three terms harmonic (also threaded). */
const STYLES: Record<string, Parts> = {
  'bond harmonic, angle harmonic, dihedral harmonic, improper harmonic': {},
  'bond fene': { bond: 'bond_style fene\nbond_coeff * 30.0 1.6 1.0 0.9\nspecial_bonds fene\n' },
  'bond morse': { bond: 'bond_style morse\nbond_coeff * 1.0 2.0 1.05\n' },
  'bond class2': { bond: 'bond_style class2\nbond_coeff * 1.05 100.0 -20.0 10.0\n' },
  'angle charmm': { angle: 'angle_style charmm\nangle_coeff 1 40.0 109.5 10.0 1.7\nangle_coeff 2 30.0 115.0 0.0 0.0\n' },
  'angle cosine': { angle: 'angle_style cosine\nangle_coeff * 20.0\n' },
  'angle cosine/squared': { angle: 'angle_style cosine/squared\nangle_coeff * 20.0 109.5\n' },
  'dihedral opls': { dihedral: 'dihedral_style opls\ndihedral_coeff * 1.0 0.5 0.3 0.1\n' },
  'dihedral multi/harmonic': { dihedral: 'dihedral_style multi/harmonic\ndihedral_coeff * 1.0 0.5 0.3 0.1 0.05\n' },
  'dihedral charmm with 1-4 terms (lj/charmm/coul/charmm)': {
    head: charmmHead('lj/charmm/coul/charmm'), dihedral: 'dihedral_style charmm\ndihedral_coeff 1 1.5 3 0 1.0\n',
  },
  'dihedral charmm with 1-4 weight 0.5 (lj/charmm/coul/long)': {
    head: `${charmmHead('lj/charmm/coul/long')}kspace_style ewald 1e-4\n`, dihedral: 'dihedral_style charmm\ndihedral_coeff 1 1.5 2 180 0.5\n',
  },
  'dihedral charmmfsw with 1-4 terms (lj/charmmfsw/coul/charmmfsh)': {
    head: charmmHead('lj/charmmfsw/coul/charmmfsh'), dihedral: 'dihedral_style charmmfsw\ndihedral_coeff 1 1.5 3 0 1.0\n',
  },
  'dihedral charmm, weight 0 (no 1-4 terms, any pair style)': { dihedral: 'dihedral_style charmm\ndihedral_coeff 1 1.5 3 0 0.0\n' },
};

interface Outcome { rows: Record<string, number>[]; x: number[]; f: number[]; calls: number; runs: number; warnings: string[] }

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const runCase = async (text: string, threads: number, extra = '', steps = 20, Worker = InProcessWorker, bondedWork = 0): Promise<Outcome> => {
  const workers: InProcessWorker[] = [];
  const backend = threads > 1 ? new SharedThreadsBackend(threads, () => { const w = new Worker(); workers.push(w); return w; }) : undefined;
  if (backend) { backend.pairThreads.minAtoms = 1; backend.pairThreads.bondedWork = bondedWork; }
  const events: EngineEvent[] = [];
  const files = new Map<string, string>();
  const session = new Session({ emit: (e) => events.push(e), writeFile: (n, t) => files.set(n, t) }, backend);
  session.addFile('mol_chains.data', CHAIN_DATA);
  session.addFile('mol_chains_full.data', CHAIN_DATA_FULL);
  await session.execute(`${text}neighbor 0.3 bin
mass * 1.0
velocity all create 1.0 87287 loop geom
fix 1 all nve
timestep 0.002
thermo_style custom step pe ebond eangle edihed eimp evdwl ecoul press pxx pyy pxy pyz
thermo_modify format float %.16g
thermo 5
${extra}
run 0 post no`);
  // the threads' module loads on the first call (engine thread, then each worker): a moment later they are ready
  for (let k = 0; k < 20 && backend && bondedWork === 0 && backend.pairThreads.bondedCalls === 0; k++) {
    await sleep(20);
    await session.execute('run 0 post no');
  }
  events.length = 0;
  await session.execute(`run 0 post no
run ${steps} post no
write_dump all custom out.dump id x y z fx fy fz modify sort id format float %.17g
`);
  const rows = events.filter((e): e is Extract<EngineEvent, { kind: 'thermo' }> => e.kind === 'thermo').map((e) => e.row);
  const warnings = events.filter((e) => e.kind === 'log').map((e) => String((e as { text?: string }).text ?? '')).filter((t) => t.includes('WARNING'));
  const dump = files.get('out.dump')!.trim().split('\n');
  const k0 = dump.findIndex((l) => l.startsWith('ITEM: ATOMS'));
  const cols = dump.slice(k0 + 1).map((l) => l.trim().split(/\s+/).map(Number));
  const calls = backend?.pairThreads.bondedCalls ?? 0;
  backend?.dispose();
  return {
    rows, x: cols.flatMap((c) => c.slice(1, 4)), f: cols.flatMap((c) => c.slice(4, 7)), warnings,
    calls, runs: workers.reduce((s, w) => s + w.bondedRuns, 0),
  };
};

/** Thermo rows within rel (the first row, run 0, within rel0), positions and forces within rel. */
const expectClose = (a: Outcome, b: Outcome, rel: number, rel0 = 1e-13): void => {
  expect(b.rows.length).toBe(a.rows.length);
  for (let r = 0; r < a.rows.length; r++) {
    const tol = r === 0 ? rel0 : rel;
    for (const k of Object.keys(a.rows[r])) {
      const u = a.rows[r][k], v = b.rows[r][k];
      expect(Math.abs(u - v), `row ${r} ${k}: ${u} vs ${v}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(u)));
    }
  }
  for (const key of ['x', 'f'] as const) {
    expect(b[key].length).toBe(a[key].length);
    let worst = 0;
    for (let i = 0; i < a[key].length; i++) worst = Math.max(worst, Math.abs(a[key][i] - b[key][i]) / Math.max(1, Math.abs(a[key][i])));
    expect(worst, key).toBeLessThanOrEqual(rel);
  }
};

describe('bonded terms on the shared-memory threads: each threaded style matches the engine thread', () => {
  for (const [name, parts] of Object.entries(STYLES)) {
    it(name, async () => {
      const text = input(parts);
      const serial = await runCase(text, 1);
      const threaded = await runCase(text, 4);
      // every style of every force evaluation of the run (setup and 20 steps), each sent to the three workers
      expect(threaded.calls).toBeGreaterThanOrEqual(4 * 21);
      expect(threaded.runs).toBeGreaterThanOrEqual(3 * 4 * 21);
      expectClose(serial, threaded, 1e-10);
    });
  }
});

describe('bonded terms on the shared-memory threads: special cases', () => {
  it('types switched off by delete_bonds (negative types) are skipped as on the engine thread', async () => {
    const text = `${input({})}delete_bonds all bond 1\ndelete_bonds all angle 2\ndelete_bonds all improper 1\n`;
    const serial = await runCase(text, 1);
    const threaded = await runCase(text, 4);
    expect(threaded.calls).toBeGreaterThan(0);
    expect(serial.rows[0].eimp).toBe(0);
    expectClose(serial, threaded, 1e-10);
  });

  it('bonds and angles constrained by fix shake are left out as on the engine thread', async () => {
    const text = input({});
    const shake = 'fix s all shake 0.0001 20 0 b 2';
    // SHAKE's iterations (tolerance 1e-4) amplify the reordered sums: the threaded pair term alone moves the setup
    // forces by 3e-11 here
    expectClose(await runCase(text, 1, shake, 0), await runCase(text, 4, shake, 0), 1e-10);
    const serial = await runCase(text, 1, shake);
    const threaded = await runCase(text, 4, shake);
    expect(threaded.calls).toBeGreaterThan(0);
    expectClose(serial, threaded, 1e-9);
  });

  it('the engine thread computes the chunks the workers leave, with the same results', async () => {
    const text = input({ dihedral: 'dihedral_style opls\ndihedral_coeff * 1.0 0.5 0.3 0.1\n' });
    const serial = await runCase(text, 1);
    const threaded = await runCase(text, 4, '', 20, IdleBondedWorker);
    expect(threaded.calls).toBeGreaterThanOrEqual(4 * 21);
    expect(threaded.runs).toBeGreaterThanOrEqual(3 * 4 * 21);
    expectClose(serial, threaded, 1e-10);
  });

  it('a triclinic box', async () => {
    const text = `${input({})}change_box all triclinic\nchange_box all xy final 1.3 xz final -0.8 yz final 0.6 remap\n`;
    const serial = await runCase(text, 1);
    const threaded = await runCase(text, 4);
    expect(threaded.calls).toBeGreaterThan(0);
    expectClose(serial, threaded, 1e-10);
  });

  it('styles the threads do not run stay on the engine thread', async () => {
    const text = input({
      bond: 'bond_style gromos\nbond_coeff * 120.0 1.05\n', angle: 'angle_style quartic\nangle_coeff * 109.5 40.0 0.0 0.0\n',
      dihedral: 'dihedral_style quadratic\ndihedral_coeff * 2.0 30.0\n', improper: 'improper_style cvff\nimproper_coeff * 12.0 -1 2\n',
    });
    const serial = await runCase(text, 1);
    const threaded = await runCase(text, 4, '', 5);
    expect(threaded.calls).toBe(0);
    expect(threaded.runs).toBe(0);
    expectClose({ ...serial, rows: serial.rows.slice(0, 2), x: [], f: [] }, { ...threaded, rows: threaded.rows.slice(0, 2), x: [], f: [] }, 1e-10);
  });

  it('lists with too little work per atom stay on the engine thread', async () => {
    const text = input({});
    const serial = await runCase(text, 1, '', 5);
    const threaded = await runCase(text, 4, '', 5, InProcessWorker, 100);
    expect(threaded.calls).toBe(0);
    expect(threaded.runs).toBe(0);
    expectClose(serial, threaded, 1e-10);
  });

  it('per-atom energy and virial requests stay on the engine thread', async () => {
    const extra = 'compute pea all pe/atom\ncompute sa all stress/atom NULL\ndump pa all custom 1 pa.dump id c_pea c_sa[1] c_sa[4]';
    const text = input({});
    const serial = await runCase(text, 1, extra);
    const threaded = await runCase(text, 4, extra);
    // every evaluation of the run tallies per-atom values (the dump is written every step)
    expect(threaded.runs).toBe(0);
    expectClose(serial, threaded, 1e-10);
  });

  it('a call that warns (FENE bond too long) is computed again on the engine thread with the same warnings', async () => {
    // R0 1.12 with bonds near 1.05: the logarithm's argument falls below 0.1 for the stretched bonds
    const text = input({ bond: 'bond_style fene\nbond_coeff * 30.0 1.12 1.0 0.9\nspecial_bonds fene\n' });
    const serial = await runCase(text, 1, '', 10);
    const threaded = await runCase(text, 4, '', 10);
    expect(serial.warnings.some((w) => w.includes('FENE bond too long'))).toBe(true);
    // the same lines (r to 12 digits: the threaded pair term adds its forces in another order)
    const strip = (w: string[]) => w.map((t) => t.replace(/(\d+\.\d+)$/, (r) => Number(r).toPrecision(12)));
    expect(strip(threaded.warnings)).toEqual(strip(serial.warnings));
    // the workers were asked (and gave the call back)
    expect(threaded.runs).toBeGreaterThan(0);
    expectClose(serial, threaded, 1e-10);
  });
});
