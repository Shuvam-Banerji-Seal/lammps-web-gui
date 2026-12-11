#!/usr/bin/env bash
# Rebuild the LAMMPS Web GUI promo film from source.
#   1. compile the app's own engine (src/engine) to CommonJS so Node can run it
#   2. run the LAMMPS example inputs in sims/ with that engine (writes sims/*/out/)
#   3. render 2,640 frames with OpenGL (moderngl) + numpy and encode them
#   4. synthesize the soundtrack, speak the voiceover, mix them, and mux everything into film/out/
# Needs: node, tsc (tested with TypeScript 6.0), python3 with numpy pillow scipy moderngl segno, ffmpeg (libx264),
# Festival with the cmu_us_slt_arctic_hts voice (Debian/Ubuntu: festival festvox-us-slt-hts) for the voiceover,
# the Inter and DejaVu Sans Mono fonts, and an OpenGL 3.3 context (xvfb-run + Mesa llvmpipe works headless).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
EX="$REPO/third_party/lammps/examples"
JOBS="${JOBS:-4}"

echo "== 1/4 engine"
cd "$HERE/engine"
tsc -p tsconfig.json
echo '{"type":"commonjs"}' > out/package.json
grep -rl 'import\.meta' out | xargs -r sed -i 's#import\.meta\.url#"file:///nowhere.js"#g; s#import\.meta\.env#({})#g'

echo "== 2/4 simulations"
cp "$EX/micelle/data.micelle" "$HERE/sims/micelle/"
cp "$EX/peptide/data.peptide" "$HERE/sims/peptide/"
cp "$EX/shear/Ni_u3.eam" "$HERE/sims/shear/"
for s in pour crack shear peptide micelle melt melt2; do
  (cd "$HERE/sims/$s" && node "$HERE/engine/run.cjs" in.x out 2> log.txt && echo "   $s ok")
done

echo "== 3/4 frames"
cd "$HERE/film"
mkdir -p out/seg
TOTAL=2640; STEP=$(( (TOTAL + JOBS - 1) / JOBS ))
pids=()
for i in $(seq 0 $((JOBS - 1))); do
  s=$((i * STEP)); e=$(( (i + 1) * STEP )); [ $e -gt $TOTAL ] && e=$TOTAL
  LP_NUM_THREADS=1 OMP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=1 \
    xvfb-run -a -s "-screen 0 64x64x24" python3 film.py --start $s --end $e --out out/seg/s$i.mp4 > out/seg/log$i.txt 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
: > out/seg/list.txt
for i in $(seq 0 $((JOBS - 1))); do echo "file 's$i.mp4'" >> out/seg/list.txt; done

echo "== 4/4 sound and mux"
python3 audio.py
python3 voice.py
# master (CRF 18, about 300 MB) and a web copy (2-pass 4.3 Mbit/s, about 50 MB)
ffmpeg -y -v error -f concat -safe 0 -i out/seg/list.txt -i out/mix.wav -map 0:v -map 1:a \
  -c:v libx264 -preset slow -crf 18 -profile:v high -pix_fmt yuv420p -tune film \
  -c:a aac -b:a 256k -movflags +faststart -shortest out/lammps-web-gui-film-2026.mp4
W="-vf hqdn3d=1.5:1.5:6:6 -c:v libx264 -preset slow -b:v 4300k -maxrate 8M -bufsize 16M -pix_fmt yuv420p -profile:v high -tune film"
ffmpeg -y -v error -f concat -safe 0 -i out/seg/list.txt $W -pass 1 -passlogfile out/pass -an -f null -
ffmpeg -y -v error -f concat -safe 0 -i out/seg/list.txt -i out/mix.wav -map 0:v -map 1:a $W -pass 2 -passlogfile out/pass \
  -c:a aac -b:a 192k -movflags +faststart -shortest out/lammps-web-gui-film-2026-web.mp4
echo "wrote $HERE/film/out/lammps-web-gui-film-2026.mp4 and -web.mp4"
