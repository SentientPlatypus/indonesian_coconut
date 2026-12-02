#!/bin/bash
# usage: capture_episode.sh episode.json out.mp4 — headless, CPU only (Mesa lavapipe; NVIDIA ICD hidden), nice 19
set -u
cd "$(dirname "$0")"
EP=$1; OUT=$2; DUR=$(./venv/bin/python -c "import json,sys; e=json.load(open('$EP')); print(len(e['frames'])/e['meta']['hz'])")
export DISPLAY=:97 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan CUDA_VISIBLE_DEVICES=
rm -f /tmp/rlv_go
Xvfb :97 -screen 0 1280x720x24 >xvfb.log 2>&1 & XP=$!
sleep 1
(while [ ! -e /tmp/rlv_go ]; do sleep 0.05; done; nice -n 19 ffmpeg -y -loglevel error -f x11grab -video_size 1280x720 -framerate 30 -i :97 -t "$DUR" -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p raw_$OUT) & FP=$!
timeout $((${DUR%.*} + 60)) nice -n 19 ./venv/bin/python render_episode.py "$EP" > render.log 2>&1
wait $FP; kill $XP
# reward / event overlay burned in from the episode's events (sidecar stays in the JSON)
./venv/bin/python overlay.py "$EP" raw_$OUT "$OUT"
