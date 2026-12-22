#!/usr/bin/env bash
# Opens the app in Chrome or Chromium on Linux with the options that give WebGPU the computer's GPU
# (src/engine/gpuOptions.ts LINUX_GPU_OPTIONS). The page cannot set these options itself.
#
#   scripts/chrome-gpu.sh [URL]
#
# It uses a browser profile of its own, because Chrome ignores the options when it is already running with the same
# profile. CHROME names another binary. The GPU needs its Vulkan driver (vulkaninfo --summary lists it).
set -euo pipefail
url=${1:-https://shuvam-banerji-seal.github.io/lammps-web-gui/?module=notebook}
chrome=${CHROME:-}
if [ -z "$chrome" ]; then
  for c in google-chrome google-chrome-stable chromium chromium-browser; do
    if command -v "$c" >/dev/null 2>&1; then chrome=$c; break; fi
  done
fi
if [ -z "$chrome" ]; then echo "No Chrome or Chromium found; set CHROME=/path/to/chrome." >&2; exit 2; fi
if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then echo "No display: run this in a desktop session." >&2; exit 2; fi
exec "$chrome" --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --disable-vulkan-surface \
  --user-data-dir="${XDG_CACHE_HOME:-$HOME/.cache}/lammps-web-gui-chrome" --no-first-run "$url"
