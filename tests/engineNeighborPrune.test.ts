import { describe, expect, it } from 'vitest';
import { Session } from '../src/engine/interpreter';
import { binBound, halfBinsPairs, specialPairs, specialRange, type HalfBins, type SpecialBins } from '../src/engine/cpu/neighborKernel';
import type { Neighbor } from '../src/engine/neighbor';

/*
 * Dense bins (cpu/neighborKernel.ts HalfBins.geo): buildList hands the kernel the bin grid, and the kernel skips the bins
 * of each stencil row beyond an atom's cutoff. The entries and their order must be exactly those of the kernel without
 * the grid, before and after the special-bond pass (specialPairs). The half list's threads hook (Neighbor.listThreads)
 * receives the very bins and special data of each build, so the test runs the kernel on them both ways.
 */

const LJ = (lattice: string, region: string, cut: number, extra = ''): string =>
  `units lj\natom_style atomic\nlattice ${lattice}\nregion box ${region}\ncreate_box 2 box\ncreate_atoms 1 box\nset type 1 type/fraction 2 0.3 7\nmass * 1.0\n${extra}pair_style lj/cut ${cut}\npair_coeff * * 1.0 1.0\npair_coeff 1 2 1.0 1.0 ${(0.8 * cut).toFixed(3)}\n`;

const BONDED = (weights: string): string =>
  `units lj\natom_style bond\nlattice fcc 0.8442\nregion box block 0 4 0 4 0 4\ncreate_box 1 box bond/types 1 extra/bond/per/atom 12 extra/special/per/atom 200\ncreate_atoms 1 box\nmass 1 1.0\ndisplace_atoms all random 0.05 0.05 0.05 4823\nbond_style harmonic\nbond_coeff 1 100.0 1.12\npair_style lj/cut 3.5\npair_coeff 1 1 1.0 1.0\ncreate_bonds many all all 1 1.0 1.2\nspecial_bonds ${weights}\n`;

const SYSTEMS: Record<string, string> = {
  'orthogonal box, two types': LJ('fcc 0.8442', 'block 0 5 0 5 0 5', 5.0, 'displace_atoms all random 0.1 0.1 0.1 991\n'),
  'triclinic box (pairs through an image by the atom IDs)': LJ('fcc 0.8442', 'prism 0 5 0 5 0 5 1.1 0.4 -0.7', 4.0),
  'neighbor nsq': `${LJ('fcc 0.8442', 'block 0 4 0 4 0 4', 4.0)}neighbor 0.3 nsq\n`,
  'non-periodic box': LJ('fcc 0.8442', 'block 0 5 0 4 0 4', 4.0).replace('atom_style atomic', 'atom_style atomic\nboundary s s p'),
  '2d': LJ('sq2 0.8442', 'block 0 12 0 12 -0.5 0.5', 5.0).replace('units lj', 'units lj\ndimension 2'),
  'special bonds, weights 0 0.5 0.8': BONDED('lj 0.0 0.5 0.8'),
  'special bonds, weights 0 0 0 (pairs dropped)': BONDED('lj 0.0 0.0 0.0'),
};

/** The kernel's entries over every bin, with or without the bin grid, then the special-bond pass. */
const entries = (B: HalfBins, S: SpecialBins | null, nbins: number, geo: boolean): { plain: number[]; special: number[] } => {
  const binMax = binBound(B, nbins);
  const cap = 1 << 21;
  const pa = new Int32Array(cap + binMax), pj = new Int32Array(cap + binMax), out = new Int32Array(2);
  const bins: HalfBins = { ...B, geo: geo ? B.geo : undefined };
  let np = 0;
  for (let b = 0; b < nbins;) {
    halfBinsPairs(bins, b, nbins, pa, pj, np, cap + binMax, binMax, out);
    expect(out[0]).toBeGreaterThan(b);
    b = out[0]; np = out[1];
  }
  const plain: number[] = [];
  for (let e = 0; e < np; e++) plain.push(pa[e], pj[e]);
  const end = S ? specialPairs(S, pa, pj, 0, np) : np;
  const special: number[] = [];
  for (let e = 0; e < end; e++) special.push(pa[e], pj[e]);
  return { plain, special };
};

describe('dense bins: the pruned kernel gives the entries of the full rows', () => {
  for (const [name, text] of Object.entries(SYSTEMS)) {
    it(name, async () => {
      const s = new Session({ emit: () => {}, writeFile: () => {} });
      await s.execute(text);
      const nb = (s as unknown as { sys: { nb: Neighbor } }).sys.nb;
      let builds = 0, pairs = 0, specials = 0;
      nb.listThreads = {
        halfList: (B, S, nbins) => {
          expect(B.geo).toBeDefined();
          const full = entries(B, S, nbins, false), pruned = entries(B, S, nbins, true);
          expect(pruned.plain).toEqual(full.plain);
          expect(pruned.special).toEqual(full.special);
          builds++;
          pairs += full.plain.length / 2;
          specials += full.special.length / 2;
          if (S) {
            // the special pass changed entries (weights) or dropped some
            const changed = full.special.length !== full.plain.length || full.special.some((v, k) => v !== full.plain[k]);
            expect(changed).toBe(true);
          }
          return null;
        },
      };
      await s.execute('velocity all create 2.0 87287 loop geom\nfix 1 all nve\nneighbor 0.3 bin\nneigh_modify every 1 delay 0 check no\nrun 3\n'.replace(text.includes('nsq') ? 'neighbor 0.3 bin\n' : '', ''));
      expect(builds).toBeGreaterThan(1);
      expect(pairs).toBeGreaterThan(0);
      expect(specials).toBeGreaterThan(0);
    });
  }
});

describe('specialRange', () => {
  it('holds each atom\'s smallest and largest partner ID, and an empty range for an atom without partners', () => {
    const offset = Int32Array.from([0, 3, 3, 5]);
    const partner = Int32Array.from([9, 2, 5, 7, 7]);
    const r = specialRange(offset, partner, 3, new Int32Array(6));
    expect(Array.from(r)).toEqual([2, 9, 0x7fffffff, -1, 7, 7]);
  });
});
