# AGENTS.md — map for coding agents

Browser-only LAMMPS workbench: a branching script builder, a CMake compiler
helper, a WebGL structure/trajectory viewer, an MD notebook that runs a
documented subset of LAMMPS input in the browser, and a Native Tests module that
compares that engine with the user's own LAMMPS builds. There is **no backend**;
everything runs client-side.

## Stack

- Node 24, npm. React 19.3 (pinned `~19.3.0`; `@react-three/fiber@9.8.1`
  accepts React `>=19 <19.4`, so React 19.4 needs a newer fiber first), three.js 0.185, @react-three/fiber 9, @react-three/drei 10,
  Tailwind CSS 4, Vite 8, TypeScript 7, Vitest 5 (jsdom environment).
- **Do not add dependencies.** Everything needed is installed.

## Commands

```bash
npm test             # vitest run — the whole suite (about 26,000 tests, around fifteen minutes on one machine; 2753 are native-LAMMPS oracle cases in 8 shard files)
npx vitest run tests/<file>.test.ts   # one file
npm run typecheck    # tsc --noEmit — must be clean
npm run build        # tsc && vite build && node mcp/build.mjs (the MCP server, /mcp/ page, llms.txt, the static pages, 404.html and sitemap.xml into dist/)
npm run check:size   # gzip budgets: 140 KB initial JS (React, app shell, Script Builder), 430 KB lazy (three.js and the structure viewer, compiler helper, notebook UI, file parsers, storage panel, engine client, small workers incl. the pair-thread worker, and the host-* engine chunks the page itself loads; scripts/bundle-chunks.mjs), 20 KB Native Tests module, 400 KB engine worker (+ its static engine-* chunks), 60 KB per lazy style chunk, 300 KB any other chunk
```

There is no linter configured; `typecheck` is the static gate.

### Native parity (oracle cases)

Engine behaviour is checked against native LAMMPS (`/home/roy/.local/bin/lmp`, built from commit `b332f28`):
a case is `tests/oracle/<case>.in` (header lines `# oracle:`, optional `# oracle-inputs:` (files next to the
case), `# oracle-potentials:` (unmodified LAMMPS potential files from `third_party/lammps/potentials`), `# oracle-examples:`
(unmodified files of the examples tree, `third_party/lammps/examples/<dir>/<file>`) and
`# oracle-compare:`); `LMP=/home/roy/.local/bin/lmp node scripts/oracle/run-oracle.mjs <case>` writes the native
fixture `tests/fixtures/oracle/<case>.json`, and `npx vitest run tests/engineOracle -t <case>` compares the
engine with it (the cases are split over the shard files tests/engineOracle*.test.ts, run in parallel; the path prefix
matches all of them). Put `thermo_modify format float %.15g` after `thermo_style`. Measured native behaviour is written in
comments as "Measured with native LAMMPS: ..." without quote marks; quote marks are for doc text only.

Parity matrices check how each style reads a changed word (a bad number, 0, -1, ...) against native LAMMPS: a matrix
in `tests/parityMatrices.ts` takes one line per style from the oracle cases, changes one word and runs 0 steps.
`LMP=/home/roy/.local/bin/lmp LMP_BUILDS=ML-PACE=/path/lmp,APIP=/path/lmp,... node scripts/parity/run-parity.mjs
[matrix]` writes the native results to `tests/fixtures/parity/<matrix>.json` (rows needing a package run on the build
listed for it), and `tests/engineParity.<matrix>.test.ts` checks that the engine gives the same first ERROR line, or
none. A row is skipped, with the reason in the fixture, when native crashes, fails an allocation, has undefined
behaviour (listed per style in the matrix) or needs a package no native build has. A new matrix is a `MATRICES` entry,
its fixture and a one-line suite file; keep these checks in the repo, not in scratch files. The keywords of the Colvars
components have a table of their own (`tests/colvarsKeywordRows.ts`, `scripts/parity/run-colvars-keywords.mjs`,
`tests/engineColvarsKeywords.test.ts`): run the script again after adding a component.

LAMMPS is open source: read its C++ (github.com/lammps/lammps at `b332f28`) to find the exact behaviour before
implementing, in core fixes as well as ports. Native runs are the check, not the way to discover a rule. Where the
code goes is rule 7: logic translated from the C++ lives in `src/engine-gpl/`; a core fix is written in the engine's
own terms and may name the LAMMPS source file it was checked against ("As native LAMMPS does (src/X.cpp at
b332f28): ...").

## Layout

| Path | What lives there |
|---|---|
| `src/lammps/catalog.ts` | Every Script Builder command (`CommandDef`: params + `build()` that emits the exact LAMMPS line) |
| `src/lammps/generator.ts` | Model → script text, branch resolution (`resolvePath`), flowchart graph |
| `src/lammps/model.ts` | Lane-aware edits for branching models |
| `src/lammps/validate.ts` | Script validator — every rule cites a docs.lammps.org page |
| `src/lammps/scriptParser.ts` | `in.*` script → model (import) |
| `src/lammps/compiler.ts` | CMake package/option catalog + build-script generation |
| `src/lammps/templates.ts` | Starter pipelines (must lint clean — tested) |
| `src/services/*Parser.ts` | Structure parsers: LAMMPS data (`parser.ts`), dump, XYZ, PDB, CIF |
| `src/services/trajectoryAnalysis.ts` | RDF (cell list), MSD, density, speeds |
| `src/services/instanceMatrix.ts` | Direct instanced-matrix writes |
| `src/components/workbench/` | The five modules: `ScriptBuilder`, `CompilerHelper`, `ViewerModule`, `Notebook` (lazy-loaded), `NativeTests` (lazy-loaded) |
| `native-bench/` | Native Tests suite and companion runner (`runner/lammps-bench.mjs`, no deps; `lib/` shared with `src/nativeBench/`; `cases/*/*.in` with `# bench-…` headers). Setup and security model: `native-bench/README.md`. Tests: `tests/nativeBench/` (`webSuite` runs every case on the web engine; `live` compares a results file when `BENCH_RESULTS` is set) |
| `src/engine/` | In-browser MD engine for the notebook: `types.ts` (contracts), `units`, `rng`, `lattice`, `pairs`, `cpu/forces.ts` (fp64 reference), `cpu/parallel.ts` + `cpu/rangeKernel.ts` (lj/cut-only threaded forces via `src/workers/force.worker.ts`, used without cross-origin isolation), `cpu/pairThreads.ts` + `cpu/pairThreadsCore.ts` + `cpu/threadedPairs.ts` (shared-memory threads for the general engine's pair term via `src/workers/pair.worker.ts`; the same threads run the neighbor search of `cpu/neighborKernel.ts`, PPPM's per-atom loops and, through `cpu/bondedThreads.ts`, the common bond/angle/dihedral/improper styles when the term lists are long enough; a GPL-ported style listed in `lazyStyles.ts` `GPL_THREADED_PAIRS` reaches the workers as the URL of its registry module, `engine-gpl/registry/threaded_pairs.ts`, which the engine thread loaded through `lazyStyles.ts`), `force/` (pair, bond, angle, dihedral, improper, kspace styles), `fix/`, `compute/`, `commands/`, `registry/` (style factories merged in `styles.ts`; the registries listed in `lazyStyles.ts` are loaded on first use instead — a style added to one of those modules must also be added to its name list there, `tests/engineLazyStyles.test.ts` checks it; a style registered only to refuse with a specific reason — its factory throws — must be listed in `refusedStyles.ts` so it is not shown as supported), `neighbor.ts`, `force/rowFilter.ts` (cutoff filter of neighbor rows for lj/cut, eam and the charmm styles), `device.ts` + `coreProbe.ts` (device detection, Auto's thread count, core measurement), `gpu/webgpuForces.ts` (WGSL forces) + `gpu/resident.ts` (whole NVE steps on the GPU), `integrate`, `velocity`, `observables`, `md` (run loop), `script` + `expr` (input parsing), `interpreter.ts` (LAMMPS subset), `fixes.ts`, `host`/`client`/`protocol` (worker plumbing), `view.ts` |
| `docs/design/notebook.md` | Notebook design: scope, supported subset, acceptance test (LAMMPS `examples/melt` log) |
| `src/components/*.tsx` | three.js scene pieces (instanced meshes, camera, box, labels) |
| `src/workers/` | Parser and analysis Web Workers |
| `tests/*.test.ts` | Vitest suites, one per module |
| `tests/parityMatrices.ts`, `scripts/parity/`, `tests/fixtures/parity/` | Parity matrices: row generators, the native runner and its results (suites `tests/engineParity.*.test.ts`) |
| `third_party/lammps/` | Unmodified LAMMPS potential files (GPL-2.0, own `LICENSE` and `README.md`; not under this project's licence). Data only: rule 7 still forbids LAMMPS source code |
| `mcp/` | The MCP server for coding agents (`mcp/README.md`): `server.ts` (tools, transport-free), `main.ts` (stdio), `run/` (`run_lammps`: the site's engine in a Node thread or a headless browser), `knowledge.ts` (built from the app's sources), `site.ts` (`/mcp/` page, `index.json`, `llms.txt`), `pages.ts` (the static pages for search engines and readers without JavaScript, the 404 page and the sitemap, built from the same knowledge object; the guides they publish are listed in `sources.ts`), `build.mjs` (run by `npm run build`, writes `dist/mcp/` and the pages), `data/lammps-doc-index.json` (regenerate with `mcp/scripts/doc-index.mjs` when the parity commit changes) |
| `src/engine-gpl/` | Styles ported from the LAMMPS C++ source (GPL-2.0, own `LICENSE` and `README.md`; each file names its LAMMPS source file and commit). Registered through `src/engine/lazyStyles.ts` only (rule 7) |

## Rules that are enforced

1. **LAMMPS correctness.** Anything that changes a command grammar, a
   template or a validator rule must cite the `docs.lammps.org` page it comes
   from in a code comment, quoting the sentence it relies on. Do not write a
   grammar from memory.
2. **Every template lints clean** — `tests/lammpsTemplates.test.ts` asserts zero
   validator errors and warnings.
3. **Do not touch attribution or licensing**: `LICENSE`, `NOTICE`,
   `COMMERCIAL.md`, `CITATION.cff`, the header credit in `src/App.tsx`, or
   `tests/attribution.test.ts`. The project is source-available under an
   educational / non-commercial licence, not MIT.
4. **Do not touch `.github/`.**
5. No `Math.min(...arr)` / `Math.max(...arr)` on data-sized arrays — it throws
   `RangeError` past the engine's argument limit. Loop instead.
6. Rendering keeps O(1) draw calls (instancing). Do not add per-atom meshes.
7. **LAMMPS source code goes only into `src/engine-gpl/`** (LAMMPS is GPL-2.0,
   this project is not). You may READ the LAMMPS source
   (github.com/lammps/lammps, commit `b332f28`, the native binary's commit) to
   compare behaviour. Code PORTED or translated from it lives only in
   `src/engine-gpl/`, which is licensed GPL-2.0 (its own `LICENSE` and
   `README.md`); every file there starts with a header naming the LAMMPS
   source file(s) and the commit it was ported from. Everything else in `src/`
   (including `src/engine/`) stays independently written from textbook physics
   and the documented behaviour on docs.lammps.org, citing the page as in
   rule 1. Core code reaches `src/engine-gpl/` only through the lazy registries
   in `src/engine/lazyStyles.ts` (`tests/engineGplBoundary.test.ts` checks the
   import boundary and the headers). Ported styles still need native-parity
   oracle cases. An unsupported command must be an `EngineError` naming it —
   never a silent no-op.

## Environment notes

- **Real browser checks (WebGL2 + WebGPU):** the default headless browsers
  here have neither, but a Chromium launched with SwiftShader flags has both.
  Run a node script like this (playwright-core is NOT a repo dependency —
  borrow the installed copy; do not add it to package.json):

  ```js
  const { chromium } = require('/store/shuvam/qiskit_fallfest/node_modules/playwright-core');
  const browser = await chromium.launch({
    executablePath: '/home/roy/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
    headless: true,
    args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist'],
  });
  ```

  The page must be a secure context (`http://127.0.0.1:…`); on `about:blank`
  `navigator.gpu` is absent. SwiftShader proves correctness, not speed.
  If the shell has `DISPLAY` set without a reachable X server, SwiftShader's
  ANGLE backend fails (`xcb_connect() failed`) and both WebGL2 and WebGPU look
  unavailable: run the script as `env -u DISPLAY -u WAYLAND_DISPLAY node script.cjs`.
- **A real GPU for WebGPU (Linux):** Chrome gives WebGPU the computer's GPU only when started with
  `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --disable-vulkan-surface`
  (`src/engine/gpuOptions.ts`; `scripts/chrome-gpu.sh` opens the app that way). It works headless too, also from
  playwright-core (`executablePath: '/usr/bin/google-chrome'`, those four as `args`). `nvidia-smi pmon` lists the browser
  while it computes; the plain `nvidia-smi` table does not. Native LAMMPS and the engine agree on a GPU run only to fp32,
  and only with `neigh_modify ... check yes`: with `check no` native misses pairs that the GPU kernel counts.
- **The GPU path without a GPU:** `ORACLE_GPU=1 npx vitest run tests/engineOracle` runs the oracle cases on the
  accelerated run loop with an fp64 stand-in for the GPU (`tests/gpuStandIn.ts`; `ORACLE_GPU=resident` for whole GPU
  steps); cases that stay on the CPU path are skipped. Not all of the others pass: the kernels have no Coulomb tables
  (`pair_modify table 0` makes those cases agree), no stale lists (`check no`), and no stand-in for EAM, sw, tersoff,
  TIP4P and the atom kernels. Run it before and after a change to `run/accel.ts` and compare.
- **Serve the app** from the production build — `vite` dev crashes here with
  `ENOSPC` (inotify limit):
  `npm run build && ln -sfn . dist/lammps-web-gui && python3 -m http.server <port> --bind 127.0.0.1 --directory dist`,
  then open `http://127.0.0.1:<port>/lammps-web-gui/`. Use your own port; do not
  kill servers you did not start.
- jsdom ignores CSS media and container queries — measure layout in a real
  browser.

## Orchestrator-only

Agents working a scoped task: ignore this section. Commits, branches and
pushes are made by the orchestrator, never by a worker.
