#!/bin/bash
# nvFwd guest shim build (Linux LD_PRELOAD .so).
# Output: nvFwd/build/libnvfwd.so (or $OUT_DIR/libnvfwd.so).
set -euo pipefail
D="$(dirname "$0")/.."
cd "$D"
OUT_DIR="${OUT_DIR:-build}"
mkdir -p "$OUT_DIR"
CFLAGS=(-fPIC -O2 -D_GNU_SOURCE -Wall -Wextra -fstack-protector-strong -D_FORTIFY_SOURCE=2)
LDFLAGS=("-Wl,-z,relro,-z,now" "-Wl,-z,noexecstack")
if [ "${NVFWD_PROFILE:-0}" = "1" ]; then
  CFLAGS+=(-DNVFWD_PROFILE=1)
fi

pids=()
gcc "${CFLAGS[@]}" -Werror -c shim/net.c -o "$OUT_DIR/net.o" & pids+=($!)
g++ "${CFLAGS[@]}" -Werror -c shim/stubs.cpp -o "$OUT_DIR/stubs.o" & pids+=($!)
g++ "${CFLAGS[@]}" -Werror -O3 -c shim/cpu.cpp -o "$OUT_DIR/cpu.o" & pids+=($!)
g++ "${CFLAGS[@]}" -Werror -c shim/cudnn.cpp -o "$OUT_DIR/cudnn.o" & pids+=($!)
gcc "${CFLAGS[@]}" -Werror -c shim/vk_icd.c -o "$OUT_DIR/vk_icd.o" & pids+=($!)
for pid in "${pids[@]}"; do
  wait "$pid"
done

g++ -shared -O2 "${LDFLAGS[@]}" -o "$OUT_DIR/libnvfwd.so" "$OUT_DIR/stubs.o" "$OUT_DIR/cpu.o" "$OUT_DIR/net.o" \
  -lpthread -ldl
# Fake libcudnn.so.9 (v7 conv-only MVP): all torch-imported symbols.
g++ -shared -O2 "${LDFLAGS[@]}" -o "$OUT_DIR/libcudnn.so.9" "$OUT_DIR/cudnn.o" \
  -Wl,-soname,libcudnn.so.9 -Wl,--version-script,shim/cudnn.map
# Guest Vulkan ICD (Phase 1): shares net.o wire transport with hostd.
gcc -shared -O2 "${LDFLAGS[@]}" -o "$OUT_DIR/libvulkan_nvfwd.so" "$OUT_DIR/vk_icd.o" "$OUT_DIR/net.o" -lpthread
rm -f "$OUT_DIR"/*.o
ls -la "$OUT_DIR/libnvfwd.so" "$OUT_DIR/libcudnn.so.9" "$OUT_DIR/libvulkan_nvfwd.so"
nm -D --defined-only "$OUT_DIR/libnvfwd.so" | grep -c " T cu" | xargs echo "cu exports:"
