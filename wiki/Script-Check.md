# Script check

The Script Builder validates the script it produces against the LAMMPS
command rules, and links every finding to the documentation page that
defines it.

Open it with the shield/warning badge in the toolbar, or press `C`. The badge
itself shows the current error count (or warning count when there are no
errors), so you can see at a glance whether the pipeline is sound.

Coding agents get the same rules through the `validate_lammps_script` tool of
the LAMMPS MCP server (all but the potential-file units rule, which needs the
app's potential library).

## What it checks

It reads the **final text** — generated *or* hand-edited in manual mode — so
what is validated is exactly what you will feed to `lmp -in`.

### Errors — LAMMPS will refuse, or silently do the wrong thing

| Rule | Requirement |
|---|---|
| `order/units-after-box` | `units` *"cannot be used after the simulation box is defined by a read_data or create_box command"* — [units](https://docs.lammps.org/units.html) |
| `order/dimension-after-box` | must come **before** the box — [dimension](https://docs.lammps.org/dimension.html) |
| `order/boundary-after-box` | cannot follow `read_data`/`create_box`/`read_restart`; use `change_box` — [boundary](https://docs.lammps.org/boundary.html) |
| `order/atom_style-after-box` | cannot follow the box definition — [atom_style](https://docs.lammps.org/atom_style.html) |
| `order/newton-after-box` | cannot follow `read_data`/`create_box`/`read_restart` — [newton](https://docs.lammps.org/newton.html) |
| `order/pair_coeff-before-box` | *"must come after the simulation box is defined"* — [pair_coeff](https://docs.lammps.org/pair_coeff.html) |
| `order/bond_coeff-before-box` · `order/angle_coeff-before-box` · `order/dihedral_coeff-before-box` · `order/improper_coeff-before-box` | the same requirement for the bonded coefficients |
| `order/mass-before-box` | same requirement — [mass](https://docs.lammps.org/mass.html) |
| `order/velocity-before-box` · `order/create_atoms-before-box` | `velocity` and `create_atoms` need the box too |
| `order/pair_coeff-without-pair_style` | coefficients with no style declared (not flagged after a `read_data`) |
| `order/create_atoms-without-atom_style` | *"An atom_style must be previously defined to use this command"* — [create_atoms](https://docs.lammps.org/create_atoms.html) |
| `order/velocity-without-atoms` | no `read_data`/`read_restart`/`read_dump`/`create_atoms` yet |
| `ref/unknown-fix` · `ref/unknown-dump` · `ref/unknown-compute` | `unfix`/`undump`/`uncompute` of an ID that was never defined, or already removed |
| `ref/unknown-group` | a `fix` or `dump` uses a group that was never defined (`all` always exists) |
| `ref/unknown-region` | `create_box` or `group … region` names a region that was never defined |
| `id/fix-reuse` | re-issuing a fix ID with a **different** style (the same style is legal and is not flagged) |
| `id/dump-reuse` · `id/compute-reuse` | duplicate IDs |
| `run/no-atoms` | `run` or `minimize` with nothing to act on (a `fix pour`/`deposit`/`gcmc`/`widom`/`append/atoms` counts as an atom source) |
| `reaxff/missing-qeq` | *"LAMMPS requires that fix qeq/reaxff … is used with pair_style reaxff"* unless `checkqeq no`; any `qeq/*`, `acks2/*` or `qtpie/*` fix satisfies it — [pair_reaxff](https://docs.lammps.org/pair_reaxff.html) |

### Warnings — it runs, but probably not as intended

| Rule | Why |
|---|---|
| `run/no-integrator` | a `run` with no `fix nve`/`nvt`/`npt`/`nph`/`rigid` (or another time-integration style) active — LAMMPS runs and the atoms do not move |
| `run/no-pair-style` | atoms will not interact (not flagged after a `read_data`) |
| `order/mass-after-velocity` | *"All masses must be defined before a velocity or fix shake command is used"* — [mass](https://docs.lammps.org/mass.html) |
| `order/create_atoms-without-lattice` | `create_atoms … box` fills from the current lattice; with no `lattice` command the default `lattice none 1.0` applies (not flagged for `random`, or `single` with `units box`) |
| `order/create_box-without-atom_style` | you get the default `atom_style atomic` — no charges, bonds or molecule IDs |
| `kspace/pair-mismatch` | a long-range solver needs a matching `coul/long`-family pair style |
| `deprecated/removed-command` | `box`, `reset_ids`, `reset_atom_ids` or `reset_mol_ids`, which LAMMPS has removed — [Removed commands](https://docs.lammps.org/Commands_removed.html) |
| `units/potential-file-units` | a `pair_coeff` names a file of the LAMMPS potential library whose stated units differ from the script's `units`; the message quotes the pair style's doc page (Script Builder only) |
| `script/no-run` | nothing is simulated |
| `script/pair-style-without-coeff` | a style with no coefficients and no data file to supply them |
| `script/no-mass` | no `mass` and no data file (not flagged for `atom_style sphere` and friends, which carry per-atom mass) |

## What it deliberately does not do

It is a **static ordering and reference checker**, not a physics referee. It
will not tell you that your timestep is too large, your thermostat damping is
unphysical or your force field is wrong for your system. It also does not
validate the style-specific argument grammar of the hundreds of
fix/compute/pair styles.

Treat a clean check as "this script is structurally valid LAMMPS", not as
"this simulation is correct". The licence's warranty section says as much.

## No false alarms

A linter that fires on the official examples would be worse than none, so the
whole rule set is asserted **silent** — zero errors *and* zero warnings — on
canonical scripts from the `lammps/lammps` examples tree: `in.melt`,
`in.heatflux`, `in.msd.2d` and `in.cos.1000SPCE`. Every shipped starter
template is held to the same bar.

If you hit a false positive, that is a bug worth reporting — use the
**"Incorrect LAMMPS output"** issue template and quote the docs sentence.

## See also

- [[Concept Branching]] — the check follows whichever concept is taken
- [`src/lammps/validate.ts`](https://github.com/Shuvam-Banerji-Seal/lammps-web-gui/blob/main/src/lammps/validate.ts) — the rules, each with its citation
