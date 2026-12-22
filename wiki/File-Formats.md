# File Formats

LAMMPS Web GUI auto-detects formats by extension **and** content sniffing:
`.data` `.lmp` `.lammps` `.xyz` `.pdb` `.ent` `.cif` `.mmcif` `.lammpstrj`
and `.dump` are read by their extension; any other name (`.txt`, `.yaml`,
`.cfg`, `dump.melt`, `traj.1000`) and pasted data are recognised by their
content.

A gzipped file (`.gz` with the gzip magic bytes) is decompressed in the browser
and opened under its name without `.gz`, so a `dump.lammpstrj.gz` opens like
the plain dump. The Structure Viewer opens text files up to 512 MB (about
what a browser string can hold): a larger file, or a `.gz` whose trailer says
it holds more, is refused with a message instead of freezing the tab.

---

## LAMMPS data files (`.data`, `.lmp`, `.lammps`)

The `Atoms` section is read for every atom style `read_data` accepts, with the
column layout of that style (docs.lammps.org/read_data.html), and with or
without the 3 trailing image flags. The common ones:

| Style | Columns |
|---|---|
| `atomic` | `id type x y z` |
| `charge` | `id type q x y z` |
| `molecular` / `bond` / `angle` | `id molecule type x y z` |
| `full` | `id molecule type q x y z` |
| `sphere` | `id type diameter density x y z` |

For three styles the columns follow what native LAMMPS reads and writes
(`write_data`) rather than the doc page: `dielectric` carries a molecule ID,
`template` puts the atom type after the template index and atom, and `smd`
draws the current `x y z`, not the reference `x0 y0 z0`.

The style comes from the `Atoms # style` comment. Without one (or with a
comment that fits no row) it is chosen from the rows: `full`, `molecular`,
`charge` and `atomic` are tried first, then the other styles; an
`N ellipsoids` / `N lines` / `N triangles` / `N bodies` header line names its
style. One layout is used for the whole section.

Also parsed:

- **Box bounds**: `-10.0 4.9 xlo xhi` lines → simulation box rendering (`X`)
- **Triclinic tilt**: `0.0 1.0 0.5 xy xz yz` → true parallelepiped rendering
- **General triclinic** boxes (`avec`, `bvec`, `cvec`, `abc origin` header
  lines): the cell and the atoms are rotated into LAMMPS's restricted
  orientation, as LAMMPS does internally; distances and angles are unchanged
- **Atom Type Labels**: a type label can stand in for the type number in
  `Masses` and `Atoms`, and becomes the type's name
- **Masses section**: the element comes from the comment symbol ("C") or
  element name ("Carbon"), a united-atom CHn mass (14.03, 15.03, 16.04 … is
  carbon, not nitrogen or oxygen), or the nearest IUPAC mass (±0.5 u)
- **Units**: when the title line names lj, si, cgs, micro or nano units
  (`units = lj`, as `write_data` writes it), or, with no units named, the
  masses look like lj reduced masses (all ≤3.5 and whole quarters, such as 1
  or 0.5), a mass names no element; only the comment can
- A type whose element is not named anywhere stays unknown (drawn in a distinct
  colour, set it in the viewer's **Elements** tab); a type number is never read
  as an atomic number
- **Bonds** come from the `Bonds` section; other sections (Velocities,
  Angles, coefficients…) are skipped

```text
# Example header
60 atoms
90 bonds
-10.0 4.9 xlo xhi          <- box bounds
Masses
1 12.011 # Carbon           <- element from comment/mass
Atoms # full                <- style declaration
   1 1 6 0.0  -1.18 -5.22 0.52
Bonds
   1 1 1 2
```

## XYZ (`.xyz`)

Standard two-line-header format. **Every frame** of a multi-frame file is kept
for playback. Extended XYZ comment lines are read: `Lattice=` (the cell
vectors, drawn as the box, per frame), `Origin=` and `Properties=` (the species
and position columns); other keys are ignored. The species is an element
symbol, a label such as `OW` (kept as the type's name), or a LAMMPS type
number (a `dump xyz` written without `dump_modify element`); a `Z` column of
atomic numbers (extended XYZ) works too. A label or type number names no element: set it in
the viewer's **Elements** tab.
Bonds are inferred automatically using an O(n) spatial hash over Cordero
covalent radii (tolerance ×1.2) — H₂ at 0.74 Å bonds, non-bonded contacts at
3 Å don't.

## LAMMPS dump trajectories (`.lammpstrj`, `.dump`)

Native `ITEM:`-block dump format from `dump custom` / `dump atom`. Every frame
is captured and the built-in scrubber plays them back (`P` play/pause, `,`/`.`
step). Handled per docs.lammps.org (dump.html, re-verified 2026-09-22):

- **Boxes** — orthogonal (`BOX BOUNDS pp pp pp`) as-is; restricted triclinic
  (`BOX BOUNDS xy xz yz …`) converted from the bounding box to the true cell
  (`xlo = xlo_bound − MIN(0, xy, xz, xy+xz)` per Howto triclinic) and rendered
  as true parallelepipeds; general triclinic (`BOX BOUNDS abc origin`,
  `dump_modify triclinic/general yes`) rotated into the restricted box, atoms
  and velocities with it. **Every frame keeps its own cell**, so an NPT box
  that breathes is drawn correctly rather than frozen at frame 0.
- **Coordinates** — all four documented forms:

  | Columns | Meaning | Notes |
  |---|---|---|
  | `x y z` | wrapped, distance units | preferred for rendering |
  | `xu yu zu` | unwrapped by the image flags | |
  | `xs ys zs` | scaled to 0–1 | de-scaled in the triclinic vector basis |
  | `xsu ysu zsu` | scaled **and** unwrapped | values run outside 0–1 |

- **Image flags** — `ix iy iz` are read and kept **separate** from the
  rendered position, which stays wrapped. This matters:

  - rendering wants **wrapped** coordinates, or a diffusing system scatters
    across periodic images and looks broken;
  - **MSD wants unwrapped**. With no image flags the only option is the
    minimum-image convention, which clamps every displacement to half a box,
    so MSD *saturates near (L/2)²* and can never show linear diffusion. The
    Analysis tab says which mode it is using.

  **If you care about long-time diffusion, dump `ix iy iz` (or `xu yu zu`):**

  ```
  dump 1 all custom 1000 traj.lammpstrj id type x y z ix iy iz
  ```

- **Columns** — arbitrary `ITEM: ATOMS` layouts; `element` resolves CPK colors
  directly, then a type label that is an element symbol, then a `mass` column
  when the masses are in amu (not in lj, si, cgs, micro or nano units given by
  an `ITEM: UNITS` block, nor when they look like lj reduced masses); a type
  number is never read as an atomic number. A dump that only numbers its types
  takes their names, elements and masses from a data file of the same system
  loaded before it; otherwise such a type is drawn as unknown until you pick
  its element. `q`, `mol` and `vx vy vz` honored (velocities feed the speed
  histogram).
- **Bonds** — inferred on the first frame (dumps carry no topology), up to
  30 000 atoms.
- **dump yaml** — one `---` … `...` document per snapshot, recognised by its
  content (`.yaml`, `.yml`, `.txt` …, or a dump extension). The `box` rows,
  including the fourth row of tilt factors of a triclinic box, the `keywords`
  and `data` lists and the `units` key are read as for a text dump.
- **dump cfg** (extended CFG, the AtomEye format) — one snapshot per file,
  recognised by its content: the `H0` cell (times `A`), the mass and element of
  each atom and the scaled coordinates. Without `dump_modify element` LAMMPS
  writes `C` for every atom; the masses then tell the species apart.

## PDB (`.pdb`, `.ent`)

- `ATOM` / `HETATM` coordinates; `MODEL`/`ENDMDL` blocks play back as frames
- Element resolution: columns 77–78 first, then the atom-name heuristic that
  respects the right-justified two-letter convention (`"CL  "` starting at
  column 13 is chlorine, `" CA "` is an alpha carbon, `"CA  "` is calcium)
- Alternate locations: only the first conformer is kept
- `CONECT` bonds (deduplicated). A PDB file does not list the bonds inside
  standard residues, so those are found from the distances; atoms with `CONECT`
  records keep to them
- `CRYST1` cell lengths → box rendering (the angles are not used: the box is
  drawn as `a × b × c`)

## CIF (`.cif`, `.mmcif`)

- `_cell_length_*` / `_cell_angle_*` → cell vectors
- `_atom_site` loop with fractional (`fract_x/y/z`) or Cartesian (`Cartn_x/y/z`) coords
- Element from `_atom_site_type_symbol` (charges like `Fe3+` stripped) or the
  alphabetic prefix of `_atom_site_label` (`Cl2` → Cl)
- Triclinic cells render as true parallelepipeds via LAMMPS-convention tilt factors
- First `data_` block only. A symmetry-operation loop
  (`_space_group_symop_operation_xyz` or `_symmetry_equiv_pos_as_xyz`)
  expands the listed sites to the full cell, with duplicates merged; a file
  without one is read as P1. Cartesian files are not expanded
- Bonds inferred up to 30 000 atoms

## Writing files

- **Structure Viewer → Export**: the shown frame as a LAMMPS data file
  (`atom_style full`, types renumbered 1..N), extended XYZ (with `Lattice` when
  a cell is known) or PDB (`CRYST1` for an orthogonal cell); every frame of a
  trajectory as extended XYZ. Also a PNG screenshot, a video (MP4, or WebM
  where the browser cannot write MP4), and the RDF and MSD as CSV.
- **MD Notebook → Import structure…**: a PDB, CIF, XYZ or LAMMPS data file
  becomes a `read_data` file (`atom_style atomic`, `charge` or `full`) or a
  molecule template for the `molecule` command.

## Element colors across all formats

Each atom type carries an element when the file names one; that element
indexes the built-in CPK/Jmol palette for all 118 elements. A type whose
element is unknown gets a distinct colour of its own, and the **Elements** tab
of the viewer lets you set its element (its colour, size and guessed bonds
follow, and later files with the same type keep your choice).
