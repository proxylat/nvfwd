#!/bin/bash
# Run any CUDA binary through the nvFwd shim: ./run.sh <cmd> [args...]
# Server address from tools/nvfwd.conf (local, untracked) or env.
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$D/build/libnvfwd.so" ] && [ -f "$D/build/libcudnn.so.9" ] || "$D/tools/build.sh"
if [ -f "$D/tools/nvfwd.conf" ]; then source "$D/tools/nvfwd.conf"; fi
export GPUMIXER_HOST="${GPUMIXER_HOST:-${NVFWD_HOST:-127.0.0.1}}"
export LD_LIBRARY_PATH="$D/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$D/build/libnvfwd.so:$D/build/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
export OMP_NUM_THREADS=1
export TORCH_CUDNN_V8_API_DISABLED="${TORCH_CUDNN_V8_API_DISABLED:-1}"
export MALLOC_ARENA_MAX=4
export GGML_CUDA_NO_PINNED=1
ln -sf libnvfwd.so "$D/build/libcuda.so.1"
exec "$@"
