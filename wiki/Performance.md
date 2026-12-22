# Performance Architecture

How LAMMPS Web GUI stays smooth on large systems.

## Draw calls

| Object | Strategy | Cost |
|---|---|---|
| Atoms | single `THREE.InstancedMesh`, per-instance color+matrix (spheres, or cubes in the Cubes representation) | **1 draw call** |
| Atoms as points | Points, Flat discs and Lines draw every atom as one point of a single `THREE.Points` | **1 draw call** |
| Bonds | single `InstancedMesh` of half-bond cylinders (2 instances/bond); in the Lines representation one `LineSegments` | **1 draw call** |
| Labels | canvas-texture sprites, drawn only for structures of ≤400 atoms | ≤400 |
| Box | one `LineSegments` geometry | 1 |

Legacy versions created one mesh per bond — a 10k-bond system paid 10k draw
calls. Everything is instanced now.

## Parsing

Bond inference (XYZ, CIF, and the first frame of a dump; also again when you
give a type an element) uses a uniform spatial hash grid: atoms are bucketed
into cubic cells sized to the maximum bond cutoff, and each atom only tests the
27 adjacent buckets. Complexity drops from O(n²) all-pairs to O(n·k). A
regression test holds a 10k-atom grid under 2 s. CIF files and dumps above
30 000 atoms skip bond inference.

## Rendering quality ladder

The viewer's quality setting (Low, Auto, High, Ultra; Auto is the default)
scales the sphere tessellation, the device pixel ratio and the shadows with the
system size (`src/services/atomStyle.ts`). Auto:

| System size | Sphere segments | Device pixel ratio | Shadows (when on) |
|---|---|---|---|
| ≤ 1 000 atoms | 32 | 1–2× | cast |
| ≤ 5 000 | 20 | 1–2× | cast |
| ≤ 10 000 | 20 | 1–1.5× | cast up to 8 000 atoms |
| ≤ 20 000 | 12 | 1–1.5× | off |
| ≤ 30 000 | 12 | 0.75–1.25× | off |
| > 30 000 | 8 | 0.75–1.25× | off |

The other settings move the same thresholds: Low uses 16/12/8/6 segments, a
0.75–1× pixel ratio and shadows up to 2 000 atoms; High 48/32/20/12 segments,
1–2× and 4k shadow maps up to 20 000 atoms; Ultra 64/48/32/20 segments,
supersampling at 2–3× and shadows up to 50 000 atoms.

Antialiasing switches off beyond 20k atoms, and a structure of more than 20k
atoms loads with auto-rotation off (one static frame instead of continuous
rendering).

## Few runtime network fetches

Lighting is pure three.js lights; the optional environment lighting uses
three's procedural `RoomEnvironment` (no HDR files are fetched). Labels use
canvas-drawn textures, and styling ships in the bundle (no Tailwind CDN). The
only third-party service is Google Fonts (Inter, JetBrains Mono): the stylesheet
from `fonts.googleapis.com` and the font files from `fonts.gstatic.com`, loaded
without blocking first paint.

## v2.2 additions

| Mechanism | Effect |
|---|---|
| Web Worker parsing | File text is parsed off the main thread — the UI stays interactive while 100k-atom files process. Falls back to synchronous parsing when Workers are unavailable. A worker that crashes or fails to load is dropped: the parses it held fall back to the main thread and the next file starts a fresh worker. |
| Split matrix/color effects | Instance matrices rewrite only when positions or radius inputs change; toggling materials/labels/lighting costs zero per-atom work. |
| `computeBoundingSphere()` | Both instanced meshes derive true bounds from instance placements, so frustum culling stays correct when zoomed in. |
| FPS-adaptive DPR (PerformanceMonitor) | At the Auto and Low qualities, sustained frame drops lower the device pixel ratio by 40%, recovering automatically. |
| Hover picking guard | Per-move raycasting switches off beyond 50,000 atoms; orbit/zoom remain unaffected. |
| No `preserveDrawingBuffer` | Screenshots force an explicit render before capture instead of keeping the drawing buffer alive every frame. |

## v3.5 additions

| Mechanism | Effect |
|---|---|
| Cell-list RDF | `g(r)` bins pairs through a periodic cell list instead of an all-pairs loop. Measured on a fixed-density gas: **7x faster at 10 000 atoms**, **36x at 30 000** (36.9 s → 1.0 s). The accelerated histogram is asserted **bin-for-bin identical** to a brute-force reference, including the awkward 1-cell and 2-cell wrap cases and thin-z 2D slabs. |
| Analysis Web Worker | RDF, MSD and the density profile run off the main thread. They used to be called **inline in the Analysis panel's JSX**, so every React render recomputed all of them — up to 30x/second with a trajectory playing. Now: once per loaded structure, with stale results discarded by request generation. |
| Allocation-free MSD | A stable atom ordering is resolved once instead of rebuilding an `id → atom` Map inside the (lag x origin) loop. A permutation array is allocated only for frames whose atom order actually differs — for a normal LAMMPS dump, none. |
| Direct instance-matrix writes | An atom instance is a translation plus a uniform scale, so its 4x4 is written straight into the `InstancedBufferAttribute`: no `Object3D.updateMatrix()` quaternion compose, no `setMatrixAt` copy per atom. Unit-tested against `THREE.Object3D` for random inputs so the shortcut is provably identical. |
| Typed-array bond buffers | Bonds no longer allocate 2 `Vector3` + 1 `Quaternion` per half-bond — 300k short-lived objects for a 50k-bond structure, previously rebuilt whenever `atomMap` changed identity. |
| Per-type colour cache | Both instanced meshes cached one `THREE.Color` per atom **type** instead of calling `color.set(hexString)` once per instance, which re-parsed the same handful of strings tens of thousands of times per frame. |
| Geometry disposal | The sphere and cylinder geometries are `useMemo`'d and replaced when the tessellation tier changes. R3F only disposes what it builds from `args`, so each differently sized load used to leak the previous GPU buffers. |
| Lazy `atomMap` | Only built when something needs id lookup (bonds, or a measurement selection). A LAMMPS dump has no bonds, so playback was doing 60k `Map` inserts per frame for nothing. |
| Stable camera radius | The framing radius is keyed on the simulation box, not on `data` identity. Playback previously rescanned every atom per frame and handed the camera a slightly different radius each time — the view visibly pumped. |
| No argument spreading | `computeSpeedDistribution` / `computeDensityProfile` used `Math.min(...atoms.map(...))`, which throws `RangeError` past the engine's argument limit — the bundled 60k example was already near it. Both now track their extent in one pass; regression-tested at 200 000 atoms. |

## Rendering only when needed

The canvas renders on demand: frames are drawn while you interact, while
auto-rotation or a trajectory plays, or while a video is recorded, and none
when the view is idle. The viewer and the notebook stay mounted behind another
module once opened, so a loaded trajectory or a running simulation survives a
module switch; a hidden canvas draws nothing until its module is shown again.

## The notebook engine

The MD Notebook's engine runs in its own Web Worker, so the page stays
responsive during a run. On a cross-origin isolated page (the site isolates
itself with a service worker, `public/coi-sw.js`) it runs the pair term, the neighbor search and the costlier bonded terms on
shared-memory CPU threads; without isolation, extra CPU threads speed up plain
`lj/cut` only. WebGPU, where the browser has it, runs the forces of the
supported styles on the GPU; computes and fixes read the same neighbor lists as in
a CPU run. Rarely used styles load on first use. The details
and the measurements are in the
[browser engine guide](https://github.com/Shuvam-Banerji-Seal/lammps-web-gui/blob/main/docs/design/notebook.md).

### The GPU on Linux

Chrome and Edge on Windows and macOS offer the GPU to WebGPU by themselves. On
Linux, Chrome does so only when it is started with these options, with no other
Chrome window open (the GPU's Vulkan driver must be installed):

```bash
google-chrome --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --disable-vulkan-surface \
  "https://shuvam-banerji-seal.github.io/lammps-web-gui/?module=notebook"
```

`scripts/chrome-gpu.sh` does the same with a browser profile of its own, so other
windows may stay open. The notebook's resource monitor then names the GPU. The
"Unsafe WebGPU Support" and "Vulkan" switches of `chrome://flags` alone give a
software adapter, which the engine does not use because the CPU is faster.

## Bundle budget

The 3D viewer and three.js are loaded only when a 3D view is first shown, so the
first paint of the Script Builder does not wait for them. CI fails
(`scripts/check-bundle-size.mjs`) if the gzipped JS exceeds:

| Budget | Covers |
|---|---|
| **140 KB** initial | what `index.html` loads: React, the app shell and the Script Builder |
| **430 KB** lazy | three.js and the viewer, the compiler helper, the file parsers, the notebook UI, the browser-storage panel, the engine client, the small workers, and the engine chunks the page itself loads |
| **400 KB** engine | the notebook's engine worker (its main-thread fallback copy is counted once) |
| **60 KB** each | the engine's lazily loaded style chunks |
| **20 KB** | the Native Tests module |
| **300 KB** | any single chunk outside the engine |
