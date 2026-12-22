# The films

Source of the two films in `public/videos/`:

| Film | Length | What it is |
|---|---|---|
| `lammps-web-gui-ad.mp4` | 86 s, 1080p60 | *Three Layers*: one experiment told as a thriller. Water is squeezed between two sheets of graphene. What does it do? The app answers. |
| `lammps-web-gui-tour.mp4` | 7 min 21 s, 1080p30 | *The Complete Tour*: every module, filmed and narrated, with the same experiment built from an empty notebook. |

What you see is real. The app is filmed on a GNOME desktop with a real mouse pointer; where a run is shortened, the picture says so. The
water and graphene of the 3D scenes are a trajectory computed by the app's own engine (`sim/graphene-water.in`; native LAMMPS gives the same
gap and the same three layers). The crack, gold, pouring, micelle, protein and DNA scenes are the viewer's example gallery
(`scripts/viewer-examples`). Voice and music are computer-generated.

Do not put numbers into the films that grow with the project (tests, styles, examples): describe how results are checked instead.

## Folders

| Folder | Content |
|---|---|
| `story/lines.py` | every narrated line of both films, by id; the takes, the edit and the subtitles all use these ids |
| `sim/` | the experiment: SPC/E water, graphene, the carbon-oxygen interaction of Werder et al., J. Phys. Chem. B 107, 1345 (2003) |
| `voice/` | narration with Qwen3-TTS: `design.py` makes a voice, `lines.py` records with it, `check.py` compares what Whisper hears with the script, `pace.py` evens out the tour |
| `music/`, `sfx/` | the score (ACE Music on a local ComfyUI), synthesized effects, and the mixes (`mix_ad.py`, `mix_tour.py`) |
| `record/` | the camera: a private headless GNOME session records its own screen (Mutter ScreenCast) and moves its own pointer (Mutter RemoteDesktop). `takes/` holds one script per take; each logs when a line starts and where the camera should look |
| `render3d/` | the 3D scenes: a WebGL renderer that averages 160 passes per frame over lens, light and shutter |
| `edit/` | the edit in [Remotion](https://www.remotion.dev/): `src/Ad.tsx`, and `src/Tour.tsx`, which is laid out by `tour_edl.py` from the take logs and the narration |

## Making them

Everything the scripts write stays in this folder and is ignored by git. The Python scripts need numpy, scipy, soundfile, soxr and
pyloudnorm; the voice scripts also qwen-tts, transformers and librosa.

```bash
cd video
# 1 the trajectory: run sim/graphene-water.in up to cell 4 with
#     dump film all custom 10 hero.lammpstrj id type xu yu zu
#   move the file to sim/hero/, then
python3 render3d/prep.py
# 2 voices (QWEN_TTS_DESIGN, QWEN_TTS_BASE and WHISPER are model folders); check.py also writes the lengths that the edit needs
python3 voice/design.py trailer alto
python3 voice/lines.py AD voice/cand_trailer_1.wav && python3 voice/lines.py TOUR voice/cand_alto_1.wav
python3 voice/check.py && python3 voice/pace.py
#   effects, and music from a ComfyUI on port 8190 (copy its output files to music/)
python3 sfx/make.py && python3 music/make.py
# 3 the footage: a build of the app on http://127.0.0.1:8798/lammps-web-gui/, and a results file of the native test runner
#   (native-bench/README.md) as record/native_results.json
record/up.sh && python3 record/ctl.py record/takes/open.py
record/quiet.sh opening viewer measure builder nb1 nb2 nb3 nb3b nb4 nb5 nb6 misc tests ad_nb ad_ui ad_ui2 ad_ui3
python3 record/ctl.py quit
# 4 the 3D scenes (PLAYWRIGHT is a playwright-core folder)
FPS60=1 Q=160 node render3d/render.cjs answer render/answer 0 360 .5      # also drop, trap, squeeze, sheet
# 5 the edit: npm install in edit/; Inter, JetBrains Mono and Big Shoulders Display (OFL) as Inter.woff2, JetBrainsMono.woff2 and
#   BigShoulders.woff2 in edit/public/fonts/
edit/clips.sh && edit/heroes.sh drop trap squeeze answer sheet && python3 edit/tour_edl.py
edit/render.sh Ad 5136 12 4 4 && edit/render.sh Tour 13234 24 4 4
python3 sfx/mix_ad.py && python3 sfx/mix_tour.py && python3 edit/subs.py
edit/finish.sh Ad ad_mix.wav ad.mp4 22 2 "Three Layers" && edit/finish.sh Tour tour_mix.wav tour.mp4 23 0 "The Complete Tour"
#   the thumbnails: a frame of the answer scene as edit/public/img/layers.jpg, then in edit/
npx remotion still src/index.ts ThumbAd out/ThumbAd.jpg               # also ThumbTour
```

Two traps: a shell with `OMP_PROC_BIND` set makes ffmpeg 4 run every thread on one core (the scripts unset it), and Mutter sends a picture
only when something moves, so the recorder waits for pictures before a take begins.

The pictures of the project's README are taken by `scripts/screenshots/take.cjs`.
