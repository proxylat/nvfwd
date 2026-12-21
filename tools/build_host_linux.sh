#!/bin/bash
# Native Linux host daemon build (for cloud/Colab NVIDIA GPUs).
# Output: nvFwd/build/hostd (or $OUT_DIR/hostd).
set -euo pipefail
D="$(dirname "$0")/.."
cd "$D"
OUT_DIR="${OUT_DIR:-build}"
mkdir -p "$OUT_DIR/obj_hostd"
CFLAGS="-O2 -D_GNU_SOURCE -Wall -Wextra -Werror -Wformat=2 -Wformat-security -fstack-protector-strong -D_FORTIFY_SOURCE=2 -fPIE"
SRCS=(
  host/hostd.c host/guard.c host/log.c host/mon.c host/sched.c host/ver.c
  host/mod_cache.c host/deps.c host/vk_host.c host/llm_sup.c host/gpu_enum.c
  host/gguf_plan.c host/vt_host.c
)
export OUT_DIR CFLAGS
printf '%s\n' "${SRCS[@]}" | xargs -P "$(nproc)" -I{} sh -c '
  src="$1"
  obj="$OUT_DIR/obj_hostd/$(basename "${src%.c}.o")"
  exec gcc $CFLAGS -c "$src" -o "$obj"
' _ {}
gcc -O2 -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -o "$OUT_DIR/hostd" \
  "$OUT_DIR/obj_hostd"/*.o -lpthread -ldl -lm
rm -rf "$OUT_DIR/obj_hostd"
ls -la "$OUT_DIR/hostd"
