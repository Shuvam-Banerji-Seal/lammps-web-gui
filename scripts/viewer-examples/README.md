# The Structure Viewer's examples: how they are made

The gallery of the viewer's Data tab is the list in `src/components/workbench/viewerExamples.ts` (title, caption, file and the
view that shows it best). The files are in `public/examples` (`public/c60.data` for C60), the pictures in
`public/examples/thumbs`. A link opens an example: `?module=viewer&example=<id>`. `tests/viewerExamples.test.tsx` checks that
every file is what its card and its caption say.

## Simulations

Run with native LAMMPS (`lmp`, commit `b332f28`) from the inputs of this directory. All but `in.nanoparticle` are LAMMPS
examples (`examples/` of the LAMMPS distribution, GPL-2.0) with other sizes, lengths and dump lines; each file says what differs.

| File | Command |
|---|---|
| `crack.lammpstrj` | `lmp -in in.crack -var every 250 -var steps 10000` |
| `pour.lammpstrj` | `lmp -in in.pour -var every 1400 -var steps 58000` |
| `micelle.lammpstrj` | `lmp -in in.micelle -var every 4000 -var steps 200000 -var micelledata <repository>/third_party/lammps/examples/micelle/data.micelle` |
| `nanoparticle.lammpstrj` | `lmp -in in.nanoparticle -var every 1200 -var steps 60000 -var pot <repository>/third_party/lammps/potentials` |
| `melt.lammpstrj` | `lmp -in in.melt -var every 10 -var steps 500` |

## Built structures

`python3 make_structures.py <directory>` writes `peapod.data`, `graphene.xyz`, `quartz-supercell.cif` and `rhodopsin.data`, and
checks each one (atom counts, bond lengths, chemical formulas) before it writes it. `rhodopsin.data` holds the coordinates and
bonds of `data.rhodo` of the LAMMPS distribution (GPL-2.0, see `third_party/lammps/LICENSE`), with the atom types regrouped by
molecule and element; it stays under that licence. `ice_ih.cif` comes from `scripts/examples/gen_ice.py`.

## Downloaded structures (unmodified)

| File | Source | Licence |
|---|---|---|
| `1mbn.pdb` | Protein Data Bank, entry 1MBN (sperm whale myoglobin) | CC0 1.0 |
| `1bna.pdb` | Protein Data Bank, entry 1BNA (Drew et al., PNAS 78, 2179 (1981)) | CC0 1.0 |
| `mof-5.cif` | Crystallography Open Database, entry 1516287 (J. Phys. Chem. C, 2010) | public domain |

## Pictures

`make_thumbs.cjs` takes them from a local build of the app, `thumbs_to_webp.py` converts them; the commands are in the files.
