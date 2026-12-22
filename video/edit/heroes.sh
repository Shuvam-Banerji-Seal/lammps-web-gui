#!/bin/bash
# rendered frames -> edit/public/v
unset OMP_PROC_BIND OMP_PLACES OMP_NUM_THREADS; cd "$(dirname "$(readlink -f "$0")")/../render" && mkdir -p ../edit/public/v; for s in "$@"; do ffmpeg -v error -y -framerate 60 -i $s/%04d.jpg -c:v libx264 -preset fast -crf 12 -g 15 -pix_fmt yuv420p -threads 4 ../edit/public/v/$s.mp4 && echo "$s $(ls $s | wc -l) frames $(du -h ../edit/public/v/$s.mp4 | cut -f1)" || { echo "$s FAILED"; bad=1; }; done; exit ${bad:-0}
