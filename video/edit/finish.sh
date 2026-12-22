#!/bin/bash
# finish.sh <composition> <mix.wav> <out.mp4> <crf> <grain>: join the parts, add grain and sound
unset OMP_PROC_BIND OMP_PLACES OMP_NUM_THREADS; cd "$(dirname "$(readlink -f "$0")")/out"; G=$([ "$5" -gt 0 ] && echo "noise=c0s=$5:c0f=t+u," )
ffmpeg -v error -y -f concat -safe 0 -i $1.txt -i $2 -map 0:v -map 1:a -vf "${G}format=yuv420p" -c:v libx264 -preset slow -crf $4 -profile:v high -g 120 -bf 3 -c:a aac -b:a 192k -movflags +faststart -shortest -metadata title="$6" $3 && ls -la $3 | awk '{print $5/1e6 " MB", $9}' && ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,duration -of csv=p=0 $3
