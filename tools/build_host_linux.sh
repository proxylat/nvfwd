#!/bin/bash
# Native Linux host daemon build (for cloud/Colab NVIDIA GPUs).
# Output: nvFwd/build/hostd.
set -eu
D="$(dirname "$0")/.."
cd "$D"
mkdir -p build
gcc -O2 -D_GNU_SOURCE -Wall -Wextra -o build/hostd \
  host/hostd.c host/guard.c host/log.c host/mon.c host/sched.c host/ver.c \
  host/mod_cache.c host/deps.c host/vk_host.c host/llm_sup.c host/gpu_enum.c \
  host/gguf_plan.c host/vt_host.c \
  -lpthread -ldl -lm
ls -la build/hostd
