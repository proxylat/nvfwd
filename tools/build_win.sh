#!/bin/bash
# nvFwd Windows guest DLL, cross-compiled with mingw.
# Output: nvFwd/build/win/nvcuda.dll (or $OUT_DIR/win/nvcuda.dll).
set -euo pipefail
D="$(dirname "$0")/.."
cd "$D"
OUT_DIR="${OUT_DIR:-build}"
mkdir -p "$OUT_DIR/win"
X="${NVFWD_MINGW:-x86_64-w64-mingw32-}"
CFLAGS=(-O2 -Wall -Wextra -fstack-protector-strong -D_FORTIFY_SOURCE=2)
LDFLAGS=("-Wl,--no-insert-timestamp,--nxcompat,--dynamicbase,--high-entropy-va")

pids=()
"${X}gcc" "${CFLAGS[@]}" -Werror -frandom-seed=net -c shim/net.c -o "$OUT_DIR/win/net.o" & pids+=($!)
"${X}g++" "${CFLAGS[@]}" -Werror -frandom-seed=stubs -c shim/stubs.cpp -o "$OUT_DIR/win/stubs.o" & pids+=($!)
"${X}g++" "${CFLAGS[@]}" -Werror -O3 -frandom-seed=cpu -c shim/cpu.cpp -o "$OUT_DIR/win/cpu.o" & pids+=($!)
"${X}gcc" "${CFLAGS[@]}" -Werror -frandom-seed=vk_icd -c shim/vk_icd.c -o "$OUT_DIR/win/vk_icd.o" & pids+=($!)
"${X}g++" "${CFLAGS[@]}" -Werror -frandom-seed=cudnn -c shim/cudnn.cpp -o "$OUT_DIR/win/cudnn.o" & pids+=($!)
for pid in "${pids[@]}"; do
  wait "$pid"
done

"${X}g++" -shared -O2 -static-libgcc -static-libstdc++ -o "$OUT_DIR/win/nvcuda.dll" \
  "$OUT_DIR/win/stubs.o" "$OUT_DIR/win/cpu.o" "$OUT_DIR/win/net.o" -lws2_32 -ladvapi32 "${LDFLAGS[@]}"
"${X}gcc" -shared -O2 -static-libgcc -o "$OUT_DIR/win/nvfwd_vk.dll" \
  "$OUT_DIR/win/vk_icd.o" "$OUT_DIR/win/net.o" -lws2_32 -ladvapi32 "${LDFLAGS[@]}"
"${X}g++" -shared -O2 -static-libgcc -static-libstdc++ -o "$OUT_DIR/win/cudnn64_9.dll" \
  "$OUT_DIR/win/cudnn.o" "${LDFLAGS[@]}"
rm -f "$OUT_DIR/win"/*.o
cat > "$OUT_DIR/win/nvfwd_vk_icd.json" << 'EOF'
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": ".\\nvfwd_vk.dll",
        "api_version": "1.3.0"
    }
}
EOF
sha256sum "$OUT_DIR/win/nvcuda.dll" "$OUT_DIR/win/nvfwd_vk.dll" "$OUT_DIR/win/cudnn64_9.dll"
"${X}nm" --defined-only "$OUT_DIR/win/nvcuda.dll" | grep -c " T cu" | xargs echo "cu exports:"
"${X}nm" --defined-only "$OUT_DIR/win/nvfwd_vk.dll" | grep -c " T vk" | xargs echo "vk exports:"
"${X}nm" --defined-only "$OUT_DIR/win/cudnn64_9.dll" | grep -c " T cudnn" | xargs echo "cudnn exports:"
