#!/bin/bash
# Deterministic Windows host daemon build (cross-compiled with mingw).
# Output: nvFwd/build/win/hostd.exe (or $OUT_DIR/win/hostd.exe).
set -euo pipefail
D="$(dirname "$0")/.."
cd "$D"
OUT_DIR="${OUT_DIR:-build}"
mkdir -p "$OUT_DIR/win/obj_hostd"
X="${NVFWD_MINGW:-x86_64-w64-mingw32-}"
EXTRA_SRCS=()
EXTRA_CFLAGS=""
if [ "${NVFWD_PROFILE:-0}" = "1" ]; then
  EXTRA_CFLAGS="-DNVFWD_PROFILE=1 -Ihost"
  EXTRA_SRCS=("internal/dev/prof.c")
fi
CFLAGS="-O2 -Wall -Wextra -Werror -fstack-protector-strong -D_FORTIFY_SOURCE=2 $EXTRA_CFLAGS"
SRCS=(
  host/hostd.c host/guard.c host/log.c host/mon.c host/sched.c host/ver.c
  host/mod_cache.c host/deps.c host/vk_host.c host/llm_sup.c host/gpu_enum.c
  host/gguf_plan.c host/vt_host.c
)
if [ "${#EXTRA_SRCS[@]}" -gt 0 ]; then
  SRCS+=("${EXTRA_SRCS[@]}")
fi
export OUT_DIR X CFLAGS
printf '%s\n' "${SRCS[@]}" | xargs -P "$(nproc)" -I{} sh -c '
  src="$1"
  base="$(basename "${src%.c}")"
  exec ${X}gcc $CFLAGS -frandom-seed="$base" -c "$src" -o "$OUT_DIR/win/obj_hostd/${base}.o"
' _ {}
${X}gcc -O2 -o "$OUT_DIR/win/hostd.exe" "$OUT_DIR/win/obj_hostd"/*.o \
  -lws2_32 -ladvapi32 -lbcrypt -Wl,--no-insert-timestamp,--nxcompat,--dynamicbase,--high-entropy-va
rm -rf "$OUT_DIR/win/obj_hostd"
sha256sum "$OUT_DIR/win/hostd.exe"
