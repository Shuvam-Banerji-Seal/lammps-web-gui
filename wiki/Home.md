# Home

**LAMMPS Web GUI** is a free, GPU-accelerated LAMMPS workbench and 3D molecular
structure viewer that runs entirely in your browser. It has five modules:

| Module | What it does | Link |
|---|---|---|
| **Script Builder** | build LAMMPS input scripts as a flowchart, branch alternative ideas, import `in.*` files, check the script | `?module=builder` |
| **Compiler Helper** | pick packages and accelerators, get a CMake build script for native LAMMPS | `?module=compiler` |
| **Structure Viewer** | 3D viewer for structures and trajectories, with an example gallery, measurements and RDF/MSD analysis | `?module=viewer` |
| **MD Notebook** | run a documented subset of LAMMPS input in the browser, on CPU threads or WebGPU | `?module=notebook` |
| **Native Tests** | compare the browser engine with your own LAMMPS builds through a small local runner | `?module=nativetest` |

Add the `?module=` parameter to the app's address to open that module.

It is **source-available**, not open source: free for education and
non-commercial research with attribution, commercial use by written licence.
See [LICENSE](https://github.com/Shuvam-Banerji-Seal/lammps-web-gui/blob/main/LICENSE)
and [COMMERCIAL.md](https://github.com/Shuvam-Banerji-Seal/lammps-web-gui/blob/main/COMMERCIAL.md).

▶ **Live app**: https://shuvam-banerji-seal.github.io/lammps-web-gui/
💻 **Source**: https://github.com/Shuvam-Banerji-Seal/lammps-web-gui

## Supported formats

- LAMMPS data files (`.data` `.lmp` `.lammps`) — every `read_data` atom style,
  type labels, orthogonal, triclinic & general triclinic boxes
- LAMMPS dump trajectories (`.lammpstrj` `.dump`, also `dump yaml` and
  `dump cfg`) — multi-frame playback, a cell per frame, triclinic & general
  triclinic cells, image flags
- XYZ and extended-XYZ trajectories (`.xyz`) — multi-frame, `Lattice` cells
- Protein Data Bank (`.pdb` `.ent`) — MODEL frames, CONECT + CRYST1
- CIF crystals (`.cif` `.mmcif`) — fractional coordinates, triclinic cells,
  symmetry expansion
- Any of these gzipped (`.gz`)

## Wiki pages

| Page | Contents |
|---|---|
| [[Concept Branching]] | one flowchart, several divergent ideas |
| [[Script Check]] | the validator, every rule with its docs citation |
| [[File Formats]] | format guides with example snippets |
| [[Keyboard Shortcuts]] | every shortcut, printable |
| [[Performance]] | instancing, spatial hashing, quality ladder, bundle budgets |
| [[Deployment]] | CI/CD pipeline, build output, `?module=` links and Pages setup |

## Highlights

- **LAMMPS Workbench** — Script Builder (editable flowchart, a library of over
  200 command forms, starter templates, undo/redo, manual script mode, Run in
  Notebook), Compiler Helper (presets → CMake scripts with a click-to-inspect
  flag list), the 3D viewer and the MD Notebook, with state that persists
  across module switches and reloads
- Five colour themes across the whole app (coffee-and-sage dark, warm paper,
  midnight, solarized light, high contrast)
- All 118 elements with CPK/Jmol colors, resolved by symbol from any format
- Simulation box rendering including triclinic tilt
- One-draw-call instanced atoms *and* bonds; O(n) bond inference
- Ten representations, five lighting presets, four materials, full keyboard
  control
- Drag & drop anywhere; files never leave your machine
- An MCP server for coding agents (runs LAMMPS input on your machine without a
  LAMMPS installation; LAMMPS docs index, the script check, the guides) at
  `/mcp/` on the site

## Contributing

PRs welcome — see [CONTRIBUTING](https://github.com/Shuvam-Banerji-Seal/lammps-web-gui/blob/main/CONTRIBUTING.md).
