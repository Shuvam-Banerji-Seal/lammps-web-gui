# Native LAMMPS comparison tests

The **Native Tests** tab of the web GUI runs a suite of LAMMPS inputs twice: once on the
browser engine and once on LAMMPS builds installed on your own computer (serial, MPI,
OpenMP, OPT, INTEL, GPU, KOKKOS). It then compares thermo output, per-atom positions and
forces, dump frames and written files number by number, and shows the result as a matrix
of cases × builds × variants that you can export.

A web page cannot start programs on your computer, so a small companion runner does that
part. It is one Node script with no dependencies:

```
native-bench/
  runner/lammps-bench.mjs   the runner (serve, run, detect, list)
  lib/                      shared by the runner, the web app and the tests:
    help.mjs                  reads `lmp -h`: version, packages, styles, accelerators, MPI
    suite.mjs                 case headers, variants, tolerance profiles, the run plan
    parse.mjs                 log, dump and data-file parsers and the comparison
    files.mjs                 reads the case folder; the suite hash
  cases/<category>/<name>.in  the test inputs (70 cases, 11 categories)
```

## Quick start

You need Node 18 or newer and at least one LAMMPS binary. From a clone of this repository:

```sh
# 1. See what the runner finds in your builds (version, packages, accelerators, MPI)
npm run bench -- detect --build serial=/usr/local/bin/lmp

# 2. Start the runner with every build you want to test
npm run bench -- serve \
  --build mpi=$HOME/lammps/build/lmp --mpi mpi="mpirun -np {np}" \
  --build gpu=$HOME/lammps/build-gpu/lmp --mpi gpu="mpirun -np {np}" --env gpu:CUDA_VISIBLE_DEVICES=0 \
  --build kk=$HOME/lammps/build-kokkos-cuda/lmp
```

`serve` prints a pairing link. Open it, and the web GUI opens on the Native Tests tab,
already connected. (Or open Native Tests yourself and paste the address and token that
`serve` printed.) Pick categories and variants, press **Run**, and watch the matrix fill
in. Click any cell for its diffs, the exact command line, and the native stderr.

`--mpi` takes the launcher with `{np}` where the rank count goes, for example
`"mpirun -np {np}"`, `"mpiexec -n {np}"`, `"srun -n {np}"` or
`"mpirun --oversubscribe -np {np}"` on a laptop with few cores. Without `--mpi` a build
runs only the single-process variants. OpenMPI refuses to run as root unless you add
`--env ID:OMPI_ALLOW_RUN_AS_ROOT=1 --env ID:OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.

The runner checks that LAMMPS really ran on the ranks it asked for. A launcher from a
different MPI library than the one `lmp` was built with starts several independent
one-rank copies, which would agree with the serial run and test nothing; such runs fail
with a message that says so. The MPI line of `lmp -h` names the library to match (Python
wheels of LAMMPS may not run under any system `mpirun`; test those without `--mpi`).

Many builds are easier in a config file:

```json
{
  "builds": [
    { "id": "mpi", "path": "/opt/lammps/bin/lmp", "launcher": "mpirun -np {np}" },
    { "id": "gpu", "path": "/opt/lammps-gpu/bin/lmp", "launcher": "mpirun -np {np}", "env": { "CUDA_VISIBLE_DEVICES": "0" } }
  ],
  "timeout": 600
}
```

```sh
npm run bench -- serve --config builds.json
```

### Without a browser connection (offline and CI)

`run` does the native side without the web app and writes a results file:

```sh
npm run bench -- run --config builds.json --out results.json            # every case, every variant
npm run bench -- run --config builds.json --out r.json --case kspace/ --variant serial,mpi4,gpu
```

Load `results.json` in Native Tests with **Load results file**: the browser then runs the web
side of every case and fills in the same matrix. This also works where a browser will not
let a page talk to a local server (see below). The file is written after every run, so an
interrupted run keeps what it finished.

For a headless comparison, the repository's test runner can do the web side in Node:

```sh
BENCH_RESULTS=results.json BENCH_REPORT=report.md npx vitest run tests/nativeBench/live
```

`BENCH_CASE=pair/` limits it to some cases, and `BENCH_WEB_OUT=dir` keeps the web logs.

## What the variants run

A variant is how a case is run on a build. The runner reads `lmp -h` and skips, with the
reason, every variant a build cannot run (no MPI launcher, package not installed, KOKKOS
without a GPU back end, and so on).

| Variant | Command line | Needs | Tolerance profile |
| --- | --- | --- | --- |
| serial | `lmp -in case.in` (OMP_NUM_THREADS=1) | | reference |
| mpi2, mpi4 | launcher with 2 or 4 ranks | `--mpi` | reordered |
| omp2 | `-sf omp -pk omp 2` | OPENMP | reordered |
| mpi2-omp2 | 2 ranks, `-sf omp -pk omp 2` | OPENMP, `--mpi` | reordered |
| opt | `-sf opt` | OPT | reordered |
| intel-double | `-sf intel -pk intel 0 mode double` | INTEL | reordered |
| intel-mixed | `-sf intel -pk intel 0 mode mixed` | INTEL | mixed |
| gpu | `-sf gpu -pk gpu 1` | GPU | from the build's precision |
| gpu-mpi2 | 2 ranks sharing one GPU | GPU, `--mpi` | from the build's precision |
| kokkos-host | `-k on t 2 -sf kk` | KOKKOS with OpenMP, Threads or Serial | from the build's precision |
| kokkos-device | `-k on g 1 -sf kk -pk kokkos newton on neigh half` | KOKKOS with CUDA, HIP, SYCL or OpenMPTarget | from the build's precision |

Each case is also checked against the build's own serial run (**vs serial**) and, for the
command-line flag cases, against a twin case that must print exactly the same numbers
(**vs twin**).

## Tolerances

| Profile | Thermo (relative) | Per-atom (relative) | When |
| --- | --- | --- | --- |
| bitwise | 0 | 0 | the same build and arithmetic, only the output goes elsewhere (`-echo`, `-log none`, `-screen`, `-nocite`, `-nonbuf`, stdin) |
| reference | the case's own, usually 1e-8 | the case's own, usually 1e-6 | the web engine against native serial: both fp64, independent code |
| reordered | 1e-7 | 1e-5 | MPI, OpenMP, OPT, INTEL double, KOKKOS double: the same math, forces summed in another order |
| mixed | 5e-4 | 5e-3 | GPU or INTEL mixed precision, KOKKOS mixed |
| single | 5e-3 | 5e-2 | single-precision GPU or KOKKOS builds |

A case can widen its own bounds with `# bench-compare:` (for example the box relaxation,
which compares at 1e-6). Stochastic cases (`fix langevin`) use `mode=statistical`: block
averages of temperature, energy and pressure must agree within 5 standard errors, because
the random streams differ between builds.

## What the suite covers

| Category | Cases |
| --- | --- |
| pair | lj/cut (shifted, tail), lj96, lj/smooth/linear, morse, born, buck, gauss, soft, yukawa, table, coul/cut, coul/dsf, coul/wolf, hybrid/overlay |
| manybody | EAM alloy (CuNi), Stillinger-Weber and Tersoff silicon |
| bonded | harmonic bond, angle, dihedral and improper; morse bond, cosine/squared angle, OPLS dihedral, cvff improper; cosine angle, multi/harmonic dihedral |
| kspace | ewald, pppm (fixed grid and accuracy target), pppm with slab correction |
| fix | nve, nvt and npt (Nosé-Hoover), temp/berendsen and press/berendsen, temp/rescale, langevin (statistical), deform, momentum and recenter, setforce, addforce and aveforce, spring tether and spring/self, wall/lj93, shake (water), rigid bodies, ave/time to a file |
| compute | com, gyration, temp/partial, temp/com and group functions; per-atom pe, ke, stress and coord/atom with reduce; rdf, msd and vacf |
| minimize | cg, sd, fire, box relaxation |
| region | triclinic prism box; create_atoms in sphere, cylinder, union and intersect regions; delete_atoms overlap |
| units | lj (3d melt and 2d with enforce2d), real, metal (EAM copper), si, cgs |
| io | read_data of a molecular data file, write_data and read_data, restart round trip, dump custom, atom and xyz |
| flags | `-in`, `-var`, `-log none`, `-screen none` and file, `-echo both`, `-nocite`, `-nonbuf`, `-skiprun`, `-suffix`/`-package omp`, `-kokkos off`, `-partition 2x1`, `-restart2data`, input on stdin |

Run `npm run bench -- list` for every case with its title.

## Security

The runner is a program on your computer that a web page can ask to run LAMMPS, so it is
locked down:

- It listens on 127.0.0.1 only, and refuses requests whose `Host` header is not a loopback address
  (so a DNS-rebinding page cannot reach it).
- Every request needs the token printed at start. The token is new each time and the
  pairing link carries it in the `#fragment`, which browsers never send to a server. The web
  app removes it from the address bar and keeps it only for the browser tab's session.
- Only the GitHub Pages site of this project and pages served from this computer
  (`http://localhost:PORT`, `http://127.0.0.1:PORT`) may call it (CORS); add another site
  with `--origin URL`.
- It runs only the binaries you registered on its command line, and only the cases in
  `native-bench/cases/`. A page cannot send a path, a flag or an input.
- Each run happens in its own temporary folder that is deleted afterwards (`--keep` keeps
  them). Runs are queued one at a time and have a time limit (`--timeout`, default 600 s).

`--allow-custom-input` lets the paired page send its own LAMMPS input. The runner refuses
`shell`, `python`, `plugin`, `mdi` and `kim` commands, but a LAMMPS input can still read and
write any file your account can reach (`read_data`, `write_data`, `dump`, `include`,
`log`). Turn it on only while you use it, and only with a page you trust.

### Browser notes

- **Chrome and Edge** ask once whether the site may reach devices on your local network.
  Allow it for the Native Tests tab to talk to the runner.
- **Safari** and some other browsers may block a secure (https) page from calling an `http`
  address on your computer. Use the offline mode above, or run the web app locally with
  `npm run build && npm run preview` and start the runner with
  `--app-url http://localhost:4173/lammps-web-gui/` so the pairing link opens it (use the
  address `vite preview` prints).

## Adding a case

A case is a plain LAMMPS input with `# bench-…` header lines that say what it needs and how
to compare it. The full grammar is at the top of `lib/suite.mjs`; the common lines are:

```
# bench-title: LJ melt with pppm on a slab
# bench-packages: KSPACE MOLECULE
# bench-styles: pair:lj/cut/coul/long kspace:pppm
# bench-compare: rel=1e-8 atomrel=1e-6
# bench-files: out.data
# bench-expect: log has PPPM initialization
```

Keep cases deterministic (lattice placement or `create_atoms ... single`, fixed seeds, no
`random` placement that depends on the processor grid) and short (a few hundred steps at
most), and print thermo with `thermo_modify format float %.15g` so the comparison sees every
digit. `npx vitest run tests/nativeBench/suite` checks every header, and
`npx vitest run tests/nativeBench/webSuite` runs every case on the web engine.
