#!/bin/bash
# nvFwd Windows guest DLL, cross-compiled with mingw.
# Output: nvFwd/build/win/nvcuda.dll.
set -eu
D="$(dirname "$0")/.."
cd "$D"
mkdir -p build/win
X="${NVFWD_MINGW:-x86_64-w64-mingw32-}"
${X}gcc -O2 -frandom-seed=net -c shim/net.c -o build/win/net.o
${X}g++ -O2 -frandom-seed=stubs -c shim/stubs.cpp -o build/win/stubs.o
${X}g++ -O3 -frandom-seed=cpu -c shim/cpu.cpp -o build/win/cpu.o
${X}g++ -shared -O2 -static-libgcc -static-libstdc++ -o build/win/nvcuda.dll \
  build/win/stubs.o build/win/cpu.o build/win/net.o -lws2_32 -ladvapi32 -Wl,--no-insert-timestamp
${X}gcc -O2 -Wall -Wextra -frandom-seed=vk_icd -c shim/vk_icd.c -o build/win/vk_icd.o
${X}gcc -shared -O2 -static-libgcc -o build/win/nvfwd_vk.dll \
  build/win/vk_icd.o build/win/net.o -lws2_32 -ladvapi32 -Wl,--no-insert-timestamp
${X}g++ -O2 -frandom-seed=cudnn -c shim/cudnn.cpp -o build/win/cudnn.o
${X}g++ -shared -O2 -static-libgcc -static-libstdc++ -o build/win/cudnn64_9.dll \
  build/win/cudnn.o -Wl,--no-insert-timestamp
rm -f build/win/*.o
cat > build/win/nvfwd_vk_icd.json << 'EOF'
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": ".\\nvfwd_vk.dll",
        "api_version": "1.3.0"
    }
}
EOF
md5sum build/win/nvcuda.dll build/win/nvfwd_vk.dll build/win/cudnn64_9.dll
${X}nm --defined-only build/win/nvcuda.dll | grep -c " T cu" | xargs echo "cu exports:"
${X}nm --defined-only build/win/nvfwd_vk.dll | grep -c " T vk" | xargs echo "vk exports:"
${X}nm --defined-only build/win/cudnn64_9.dll | grep -c " T cudnn" | xargs echo "cudnn exports:"
