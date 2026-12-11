# Promo film (2026)

Source for `lammps-web-gui-film-2026.mp4`, an 88-second, 1920×1080, 30 fps film about the LAMMPS Web GUI.
Everything in it is generated from this folder: no stock footage, no samples, no third-party music.

- **Every simulation in the film is run by the app's own engine.** `engine/` compiles `src/engine` to
  CommonJS and `engine/run.cjs` feeds it the inputs in `sims/`, which are the LAMMPS examples `pour`,
  `crack`, `shear`, `peptide`, `micelle` and `melt` with a `dump` line added (pour also inserts 8,000
  grains instead of 3,000). The dumps it writes are what you see.
- **The app shots are the repository's own screenshots** in `docs/screenshots/`, placed as cards in 3D.
- **Rendering** is `film/film.py`: OpenGL sphere impostors (moderngl), numpy compositing, Inter and
  DejaVu Sans Mono for type. Every frame is a pure function of its frame number, so segments render
  in parallel.
- **Sound** is `film/audio.py`: an original track synthesized in numpy at 120 BPM in A minor, with
  hits and whooshes placed on the film's cuts.
- **Voiceover** is `film/voice.py`: twelve narration lines spoken offline by Festival's
  `cmu_us_slt_arctic_hts` voice, timed to the shots, with the music ducked under the voice.
  To use a recorded voice instead, replace `speak()` with a function that loads your takes.

## Storyboard

| Time | Frames | Shot |
| --- | --- | --- |
| 0:00 | 0–60 | A notebook cell types `fix ins all pour 8000 …` and `run 50000`; Run is pressed; dive in |
| 0:02 | 60–150 | Granular pour, low crane up: "Molecular dynamics." |
| 0:05 | 150–210 | Crack in a Lennard-Jones solid, crack faces lit: "In your browser." |
| 0:07 | 210–270 | Nickel under shear (EAM): "On your own hardware." |
| 0:09 | 270–330 | Solvated peptide (CHARMM, PPPM, SHAKE), orbit: "True to LAMMPS." |
| 0:11 | 330–360 | 2d micelles, spinning pull-back; flash |
| 0:12 | 360–540 | Title over a defocused 16,384-atom melt |
| 0:18 | 540–840 | 01 MD Notebook: card in 3D, push into the 3D view, live thermo from `examples/melt` |
| 0:28 | 840–1080 | 02 Hardware: the melt splits into 8 thread slabs, then glows as one GPU block; measured numbers |
| 0:36 | 1080–1380 | 03 Script Builder: flowchart card with callouts, script check flies in |
| 0:46 | 1380–1680 | 04 Structure Viewer: three cards swing through; file format chips |
| 0:56 | 1680–1860 | 05 Compiler Helper: card plus a typed `cmake` build |
| 1:02 | 1860–2160 | 06 Parity: 2,736 cases, 702 of 894 examples, 1e-8; the engine's thermo table |
| 1:12 | 2160–2340 | Beat montage: phone, notes, CIF, templates, shortcuts, MCP server, representations, themes |
| 1:18 | 2340–2640 | End card: title, links, QR code to the app, licence and credits |

Transitions sit on the 120 BPM grid (one bar is 60 frames): hard cuts with a punch-in through the cold
open, a flash into the title, whip pans and zoom-throughs between sections, a fade into the end card.

## Narration

| Time | Line |
| --- | --- |
| 0:02 to 0:09 | Molecular dynamics. In your browser. On your own hardware. True to LAMMPS. |
| 0:13 | LAMMPS Web GUI. |
| 0:19 | Type a LAMMPS input, press Run, and watch the atoms move, with live thermo and a 3D view. |
| 0:29 | It spreads the work across your CPU cores, and runs the forces on your GPU where the browser allows it. |
| 0:37 | Build scripts as a flowchart. Branch an idea, and check every line against the LAMMPS manual. |
| 0:47 | Open structures and trajectories, play them back, and measure them. |
| 0:57 | When you outgrow the browser, it writes the build for your own LAMMPS. |
| 1:03 | And every result is checked against native LAMMPS. Thousands of cases. The same numbers. |
| 1:19 | LAMMPS Web GUI. No install, no account, nothing uploaded. |

## Build

```bash
cd video/promo-2026
JOBS=4 ./build.sh
```

Needs Festival with the `cmu_us_slt_arctic_hts` voice (Debian or Ubuntu: `festival festvox-us-slt-hts`), Node with `tsc` (tested with TypeScript 6.0; the CommonJS settings in `engine/tsconfig.json` may need adjusting for TypeScript 7), Python 3 with `numpy pillow scipy moderngl segno`,
`ffmpeg` with libx264, the Inter and DejaVu Sans Mono fonts, and an OpenGL 3.3 context
(`xvfb-run` with Mesa llvmpipe works on a headless machine). None of these are app dependencies.
On 4 CPU cores with software OpenGL a full render takes about 15 minutes.

To look at single frames while editing:

```bash
cd film
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a python3 film.py --frames 100,640,1990 --stills /tmp
```

Numbers on screen come from the README: parity cases, examples run, thread timings
(Chromium, 24-core Xeon) and GPU throughput (NVIDIA A100).
