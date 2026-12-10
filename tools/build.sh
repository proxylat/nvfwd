#!/bin/bash
# nvFwd guest shim build (Linux LD_PRELOAD .so).
# Output: nvFwd/build/libnvfwd.so (never committed; built per-machine).
set -eu
D="$(dirname "$0")/.."
cd "$D"
mkdir -p build
CFLAGS="-fPIC -O2 -D_GNU_SOURCE -Wall -Wextra -fstack-protector-strong -D_FORTIFY_SOURCE=2"
LDFLAGS="-Wl,-z,relro,-z,now -Wl,-z,noexecstack"
if [ "${NVFWD_PROFILE:-0}" = "1" ]; then
  CFLAGS="$CFLAGS -DNVFWD_PROFILE=1"
fi

pids=()
gcc $CFLAGS -c shim/net.c -o build/net.o & pids+=($!)
g++ $CFLAGS -c shim/stubs.cpp -o build/stubs.o & pids+=($!)
g++ $CFLAGS -O3 -c shim/cpu.cpp -o build/cpu.o & pids+=($!)
g++ $CFLAGS -c shim/cudnn.cpp -o build/cudnn.o & pids+=($!)
gcc $CFLAGS -c shim/vk_icd.c -o build/vk_icd.o & pids+=($!)
for pid in "${pids[@]}"; do
  wait "$pid"
done

g++ -shared -O2 $LDFLAGS -o build/libnvfwd.so build/stubs.o build/cpu.o build/net.o \
  -lpthread -ldl
# Fake libcudnn.so.9 (v7 conv-only MVP): all torch-imported symbols.
g++ -shared -O2 $LDFLAGS -o build/libcudnn.so.9 build/cudnn.o \
  -Wl,-soname,libcudnn.so.9 -Wl,--version-script,shim/cudnn.map
# Guest Vulkan ICD (Phase 1): shares net.o wire transport with hostd.
gcc -shared -O2 $LDFLAGS -o build/libvulkan_nvfwd.so build/vk_icd.o build/net.o -lpthread
rm -f build/*.o
ls -la build/libnvfwd.so build/libcudnn.so.9 build/libvulkan_nvfwd.so
nm -D --defined-only build/libnvfwd.so | grep -c " T cu" | xargs echo "cu exports:"
