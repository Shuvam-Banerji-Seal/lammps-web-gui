#!/bin/bash
# render.sh <composition> <frames> <parts> <parts at once> <workers per part>: the picture in parts -> out/<composition>_<k>.mp4; a part that fails is made again, three times at most
unset OMP_PROC_BIND OMP_PLACES OMP_NUM_THREADS; cd "$(dirname "$(readlink -f "$0")")"; export C=$1 N=$2 P=$3 W=$5; mkdir -p out/parts; export B=out/bundle_$C
npx remotion bundle src/index.ts --out-dir=$B > out/bundle_$C.log 2>&1 || exit 1
part() { k=$1; a=$((N*k/P)); b=$((N*(k+1)/P-1)); o=out/parts/${C}_$k; for try in 1 2 3; do npx remotion render $B $C $o.tmp.mp4 --muted --codec=h264 --crf=13 --frames=$a-$b --concurrency=$W --timeout=240000 --offthreadvideo-cache-size-in-bytes=3000000000 > $o.log 2>&1 && mv $o.tmp.mp4 $o.mp4 && echo "part $k ok $(date +%T)" >> out/bundle_$C.log && return; done; echo "part $k FAILED" >> out/bundle_$C.log; return 1; }
export -f part; seq 0 $((P-1)) | xargs -P $4 -I{} bash -c 'part {}' || { echo "RENDER-FAILED $(date +%T)" | tee -a out/bundle_$C.log; exit 1; }
for k in $(seq 0 $((P-1))); do echo "file 'parts/${C}_$k.mp4'"; done > out/$C.txt; echo "RENDER-DONE $(date +%T)" >> out/bundle_$C.log
