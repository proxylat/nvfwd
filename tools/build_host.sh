#!/bin/bash
# Deterministic Windows host daemon build (cross-compiled with mingw).
# Output: nvFwd/build/win/hostd.exe.
set -eu
D="$(dirname "$0")/.."
cd "$D"
mkdir -p build/win
X="${NVFWD_MINGW:-x86_64-w64-mingw32-}"
EXTRA_SRCS=""
EXTRA_CFLAGS=""
if [ "${NVFWD_PROFILE:-0}" = "1" ]; then
  EXTRA_CFLAGS="-DNVFWD_PROFILE=1 -Ihost"
  EXTRA_SRCS="internal/dev/prof.c"
fi
${X}gcc -O2 -Wall -Wextra -frandom-seed=hostd $EXTRA_CFLAGS -o build/win/hostd.exe \
  host/hostd.c host/guard.c host/log.c host/mon.c host/sched.c host/ver.c host/mod_cache.c host/deps.c host/vk_host.c host/llm_sup.c host/gpu_enum.c host/gguf_plan.c host/vt_host.c $EXTRA_SRCS \
  -lws2_32 -ladvapi32 -lbcrypt -Wl,--no-insert-timestamp
md5sum build/win/hostd.exe
