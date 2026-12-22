#!/bin/bash
# patch.sh <composition> <frames> <parts> <k>..: render single parts again
unset OMP_PROC_BIND OMP_PLACES OMP_NUM_THREADS; cd "$(dirname "$(readlink -f "$0")")"; C=$1 N=$2 P=$3; shift 3; B=out/bundle_$C; npx remotion bundle src/index.ts --out-dir=$B > /dev/null 2>&1
for k in "$@"; do npx remotion render $B $C out/parts/${C}_$k.new.mp4 --muted --codec=h264 --crf=13 --frames=$((N*k/P))-$((N*(k+1)/P-1)) --concurrency=6 --timeout=240000 --offthreadvideo-cache-size-in-bytes=3000000000 > out/parts/${C}_$k.log 2>&1 && mv out/parts/${C}_$k.new.mp4 out/parts/${C}_$k.mp4 && echo "part $k patched $(date +%T)" >> out/bundle_$C.log & done; wait; echo PATCH-DONE >> out/bundle_$C.log
