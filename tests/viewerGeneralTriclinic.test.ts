import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { Session } from '../src/engine/interpreter';
import { parseDataFile } from '../src/services/parser';
import { parseDumpFile } from '../src/services/dumpParser';
import { generalTriclinic } from '../src/services/generalTriclinic';

/*
 * General triclinic boxes (docs.lammps.org/Howto_triclinic.html): a data file with "avec", "bvec", "cvec" and
 * "abc origin" lines, or a dump with "ITEM: BOX BOUNDS abc origin", is rotated into the restricted box the viewer draws.
 */

const close = (a: number[], b: number[], tol = 1e-6) => a.forEach((v, k) => expect(v).toBeCloseTo(b[k], -Math.log10(tol)));

describe('general triclinic boxes in the viewer', () => {
  it('matches the native LAMMPS conversion measured in src/engine/triclinic_general.ts', () => {
    // A = (1 1 0), B = (0 1 0.5), C = (0.2 0.1 1), origin (0.5 0.2 0.1): xlo xhi = 0.5 1.914213562373095, tilts
    // 0.7071067811865476 0.2121320343559643 0.5196152422706631 (tests/engineGeneralTriclinic.test.ts); atom (1.15 1.025 0.975) -> (1.5429825 0.8062178 0.7429911)
    const g = generalTriclinic([1, 1, 0], [0, 1, 0.5], [0.2, 0.1, 1], [0.5, 0.2, 0.1])!;
    close([g.box.xlo, g.box.xhi], [0.5, 1.914213562373095], 1e-12);
    close([g.box.xy!, g.box.xz!, g.box.yz!], [0.7071067811865476, 0.2121320343559643, 0.5196152422706631], 1e-12);
    close(g.point(1.15, 1.025, 0.975), [1.5429825, 0.8062178, 0.7429911]);
    close(g.vector(1, 2, 3), [2.1213203, 2.3094011, 2.0412415]);
  });

  it('rejects edges that span no box', () => {
    expect(generalTriclinic([0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0])).toBeNull();
    expect(generalTriclinic([1, 0, 0], [2, 0, 0], [0, 0, 1], [0, 0, 0])).toBeNull();
    expect(generalTriclinic([1, 0, 0], [0, 1, 0], [0, 0, -1], [0, 0, 0])).toBeNull(); // left-handed
  });

  it('reads the general triclinic write_data examples of LAMMPS (examples/triclinic)', () => {
    const m = parseDataFile(readFileSync('third_party/lammps/examples/triclinic/data.8Apr24.fcc.primitive.g++.4', 'utf8'));
    // fcc primitive cell: three edges of 0.7688809598286293 * sqrt(2) at 60 degrees
    const a = 0.7688809598286293 * Math.SQRT2;
    expect(m.box!.xhi - m.box!.xlo).toBeCloseTo(a, 9);
    expect(m.box!.xy!).toBeCloseTo(a / 2, 9);
    expect(m.atoms.length).toBe(1);
  });

  it('a general triclinic data file and dump from the engine give the same structure as the restricted ones', async () => {
    const files = new Map<string, string>();
    const session = new Session({ emit: () => {}, writeFile: (n, t, ap) => files.set(n, (ap ? files.get(n) ?? '' : '') + t) });
    await session.execute(`units lj
atom_style atomic
lattice custom 1.0 triclinic/general a1 1.0 1.0 0.0 a2 0.0 1.0 0.5 a3 0.2 0.1 1.0 basis 0.0 0.0 0.0 basis 0.5 0.5 0.5
create_box 2 NULL 0 2 0 2 0 2
create_atoms 1 box basis 2 2
mass * 1.0
write_data gen.data triclinic/general
write_data res.data
dump g all custom 1 gen.dump id type x y z
dump_modify g triclinic/general yes sort id
dump r all custom 1 res.dump id type x y z
dump_modify r sort id
run 0
`);
    const pairs: [ReturnType<typeof parseDataFile>, ReturnType<typeof parseDataFile>][] = [
      [parseDataFile(files.get('gen.data')!), parseDataFile(files.get('res.data')!)],
      [parseDumpFile(files.get('gen.dump')!), parseDumpFile(files.get('res.dump')!)],
    ];
    for (const [gen, res] of pairs) {
      expect(gen.atoms.length).toBe(16);
      for (const k of ['xlo', 'xhi', 'ylo', 'yhi', 'zlo', 'zhi', 'xy', 'xz', 'yz'] as const) expect(gen.box![k]!).toBeCloseTo(res.box![k]!, 9);
      const byId = new Map(res.atoms.map((a) => [a.id, a]));
      for (const a of gen.atoms) {
        const b = byId.get(a.id)!;
        expect(a.type).toBe(b.type);
        close([a.x, a.y, a.z], [b.x, b.y, b.z], 1e-4); // data files are written to 6 significant digits
      }
    }
  });
});
