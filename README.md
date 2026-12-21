<div align="center">

<pre>
             _____              _
 _ __ __   _|  ___|_      ____| |
| '_ \\ \ / / |_  \ \ /\ / / _` |
| | | |\ V /|  _|  \ V  V / (_| |
|_| |_| \_/ |_|     \_/\_/ \__,_|
</pre>

**GPU API forwarding, multi-GPU partitioning, and OS-sandboxed LLM serving for VMs and containers.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Language: C / C++](https://img.shields.io/badge/Language-C%20%2F%20C%2B%2B-512bd4.svg)](#building)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20%7C%20Linux-informational.svg)](#requirements-and-feature-specific-dependencies)

</div>

---

## Why nvFwd

`nvFwd` lets guest VMs and containers use physical host GPUs without PCI passthrough, Hyper-V GPU-PV, or matching guest NVIDIA driver versions:

1. **Host Daemon (`hostd.exe`):** Runs on the Windows host, dynamically loads the native `nvcuda.dll`, `nvml.dll`, `vulkan-1.dll`, `cudnn64_9.dll`, and `dxgi.dll` drivers, and multiplexes guest requests across one or more physical GPUs.
2. **Guest Shims (`libnvfwd.so` / `nvcuda.dll`, `libcudnn.so.9` / `cudnn64_9.dll`, `libvulkan_nvfwd.so` / `nvfwd_vk.dll`):** Intercept CUDA Driver API, cuBLAS/cuBLASLt, cuDNN v9, Vulkan Compute, and NVML calls in userspace and forward them over TCP or VMCI (`vsock`).
3. **Multi-GPU Partitioning (`[[partitions]]`):** Splits one or more GPUs across isolated ports with strict VRAM quotas, weighted time-slicing, and zero-on-alloc memory wiping.
4. **Sandboxed Native LLM Runner (`[[llm]]`):** Launches and monitors native inference servers (`llama-server.exe` / `llama-server`) on the host inside a profileless Windows **AppContainer** (`CreateAppContainerToken`) or Low-Integrity token + Job Object (or Linux **`bwrap`** namespace jail / **Landlock** LSM) with automatic `GGUF` / `SafeTensors` / `ONNX` partial-offload planning and thermal/VRAM circuit breakers.

I built it because GPU-PV only works on Hyper-V/HCS with version-locked Windows guest drivers, whereas VMware Workstation and Linux guests needed a driver-agnostic, quota-enforced way to share host GPUs.

## Design goals

- **Low-latency configurable batching (`GM_BATCH_KB`) and timeline-signal sync:** Non-blocking launches and async H2D copies (`async_h2d_max`) batch into 64 KiB frames by default (`GM_BATCH_KB=64`, tunable `0..1024`, `0` = immediate send) and pipeline over `WSABUF` scatter-gather I/O, synchronizing only on D2H reads or explicit sync barriers.
- **Per-GPU scheduling and host responsiveness:** Each physical GPU has an independent scheduler queue (`g_sdevs[]`), weighted time-slicing (`slice_ms`, `idle_ms`), idle quota borrowing (`idle_borrow`), and automatic yielding (`host_yield_util`) when local host GPU usage rises.
- **Driver-version independence:** Guest shims talk a fixed packed binary protocol (`proto/nvfwd.h`) rather than kernel WDDM escapes, so Linux and Windows guests do not need matching NVIDIA driver versions.
- **Fail-closed quotas, pre-zeroed VRAM pool, and zero-on-alloc isolation:** Every client and partition enforces `max_alloc`, `max_total`, `max_ptx`, `max_grid`, `max_block`, rate limits (`max_ops_sec`), error circuit breakers (`max_consec_err`), optional peer IP allowlisting (`allow_ip`), and zeroing of newly allocated device/host memory. Freed buffers (`<= 16 MiB`, up to `64 MiB` total) are zeroed on free and reused from a host-side pool, alongside startup CUDA primary-context pre-warming.
- **OS-sandboxed native LLM serving (`[[llm]]`):** On Windows, host-managed LLM servers run under a profileless **AppContainer** (`CreateAppContainerToken` + `SeChangeNotifyPrivilege` — full read/write filesystem & registry hiding with zero `MpsSvc`/`ProfSvc` dependency) or Low-Integrity (`S-1-16-4096`) / restricted token, `STARTUPINFOEXA` handle allowlist and process mitigation policies (DEP, SEHOP, ASLR, no remote/low-label image loads), allowlisted child environment (`env_pass`), and Job Object UI/RAM/CPU caps. On Linux, they run inside a **`bwrap`** (PID/IPC/UTS/mount namespace) jail or kernel **Landlock** LSM + `prctl` + `rlimit` sandbox, all backed by a 3-trip crash/VRAM watchdog.
- **Multi-format auto-offload planning (`ngl = "auto"`):** Inspects `.gguf`, `.safetensors`, and `.onnx` headers before launch to compute layer counts and fit the maximum GPU layers inside `vram_budget`, spilling remaining layers to system RAM.

```text
+-----------------------------------------------------------------------------+
|                    LOW-LATENCY & SECURITY ARCHITECTURE                      |
+-----------------------------------------------------------------------------+
| GUEST VM                               HOST (hostd.exe)                     |
|                                                                             |
|  App -> libnvfwd.so / nvcuda.dll       1. Network & Guard                   |
|          |                              - allow_ip peer filter              |
|          +- GM_BATCH_KB (64 KiB)        - max_ops_sec / max_consec_err      |
|          +- GM_FLAG_NO_REPLY            - max_alloc / max_total / max_grid  |
|          +- timeline-signal sync       2. Low-Latency Execution             |
|                |                        - WSABUF scatter-gather I/O         |
|         TCP / VMCI (vsock)              - Per-GPU sched + idle_borrow       |
|                |                        - Pre-zeroed VRAM pool (<=64 MiB)   |
|                +---------------------> 3. OS Sandbox ([[llm]] & hostd)      |
|                                         - Win: AppContainer (read/write hide) |
|                                                or Low-Integrity (S-1-16-4096) |
|                                         - Win: Job Object + STARTUPINFOEXA    |
|                                         - Linux: bwrap jail / Landlock LSM    |
|                                         - Zero-on-alloc / zero-on-free      |
+-----------------------------------------------------------------------------+
```

## Requirements and feature-specific dependencies

### Core requirements (always required)
- **Host OS:** Windows 10/11 (x64) with vendor GPU drivers installed (`nvcuda.dll` / `vulkan-1.dll` / `nvml.dll`).
- **Guest OS:** Linux (x64, `LD_PRELOAD` via `nvfwd-run` / `run.sh`) or Windows 10/11 (x64, drop-in DLLs).
- **Build toolchain:** `x86_64-w64-mingw32-gcc` / `g++` (for Windows host/guest binaries) and `gcc` / `g++` (for Linux guest `.so` shims).

### Feature-specific components (only required when using the feature)

| Feature | Platform | Underlying Drivers & Binaries |
|---|---|---|
| **CUDA / cuBLASLt / Graph Forwarding** | Host + Linux/Windows Guest | Host `nvcuda.dll` + `cublasLt64_12.dll` (loaded dynamically by `hostd.exe`); guest `libnvfwd.so` or `nvcuda.dll`. |
| **cuDNN v9 Conv2D / BatchNorm** | Host + Linux/Windows Guest | Host `cudnn64_9.dll`; guest `libcudnn.so.9` or `cudnn64_9.dll`. |
| **Vulkan Compute ICD** | Host + Linux/Windows Guest | Host `vulkan-1.dll`; guest `libvulkan_nvfwd.so` or `nvfwd_vk.dll` + `nvfwd_vk_icd.json`. |
| **NVML / `nvidia-smi` Monitoring** | Host + Windows Guest | Host `nvml.dll`; guest `nvml.dll` + `nvidia-smi.exe` (`monitor` thresholds and `[[llm]]` watchdog also use NVML/DXGI). |
| **VMware VMCI (`vsock`) Transport** | Host + Guest | VMware Workstation/ESXi VMCI socket provider (`vsock = true`); falls back to TCP if unavailable. |
| **Sandboxed LLM Firewall Lockdown** | Windows Host (Admin) | `tools/lockdown_llm_fw.ps1` (Windows Defender Firewall rules blocking outbound exfiltration and allowing inbound only from the VM IP). |

## Quickstart

1. **Host (Windows):**
   Place `hostd.exe` and `nvfwd.toml` in the same folder, set `[server]` (`bind` and `port`, or `[[partitions]]`), and start `hostd.exe`:
   ```powershell
   .\hostd.exe --config nvfwd.toml
   ```

2. **Guest (Linux):**
   ```bash
   export GPUMIXER_HOST=<host-ip>:27185
   ./tools/nvfwd-run python3 -c "import torch; print(torch.cuda.get_device_name(0))"
   ```
   Use `./tools/run.sh <cmd>` when the workload also needs `libcudnn.so.9` (PyTorch Conv2D / ONNX Runtime).

3. **Guest (Windows):**
   Place `nvcuda.dll`, `nvfwd_vk.dll`, `nvfwd_vk_icd.json`, `cudnn64_9.dll`, `nvml.dll`, and `nvidia-smi.exe` on `PATH` (or next to the target `.exe`), and set:
   ```powershell
   $env:GPUMIXER_HOST = "<host-ip>"
   $env:GPUMIXER_PORT = "27185"
   ```

   Optional guest env: `GM_BATCH_KB` (`64` default, `0` = disable batching, `1..1024` = custom KiB cap).

### Wiring Coding Agents (OpenCode, Pi, Claude Code)

Point any OpenAI- or Anthropic-compatible coding agent at a local `llama-server` (or `ollama`) backed by `nvFwd`:

- **Host-side (`[[llm]]` in `nvfwd.toml`):** `hostd.exe` runs `llama-server.exe` directly on the host GPU inside its Low-Integrity sandbox with `ngl = "auto"`. Point OpenCode or Pi in the guest VM to `http://<host-ip>:18089/v1` (or `ANTHROPIC_BASE_URL=http://<host-ip>:18089` for Claude Code).
- **Guest-side (`nvfwd-run`):** Launch `llama-server` inside the VM via `./tools/nvfwd-run llama-server -m model.gguf -ngl 99 --port 18089` and point the agent to `http://127.0.0.1:18089/v1`.

## Configuration (`nvfwd.toml`)

Precedence: **CLI flags > environment variables > `nvfwd.toml` > compiled defaults**.
Load a custom config path via `--config <path>` or `GM_CONFIG=<path>`. Size values accept `K`, `M`, or `G` suffixes (e.g. `"4096M"`, `"8G"`).

### `[server]`

| Key | Type / Default | Description |
|---|---|---|
| `port` | `uint` (`""` / `27182`) | TCP listen port. Leave empty (`""`) with `bind = ""` to disable the main TCP listener (e.g. when using `[[partitions]]` or `[[llm]]` only). CLI: `--port`, env: `GM_PORT`. |
| `bind` | `string` (`""`) | Bind IPv4 address (e.g. `"0.0.0.0"` or `"127.0.0.1"`). CLI: `--bind`, env: `GM_BIND`. |
| `lan_ip` | `string` (`""`) | Optional advertised LAN IP for multi-NIC hosts. Env: `GM_LAN_IP`. |
| `vsock` | `bool` (`false`) | Enable VMware VMCI (`vsock`) listener alongside or instead of TCP. CLI: `--vsock`, env: `GM_VSOCK`. |
| `vsock_port` | `uint` (`port`) | Override VMCI listen port (defaults to `server.port`). CLI: `--vsock-port`. |
| `log` | `string` (`"info"`) | Log verbosity: `"err"`, `"info"`, `"verbose"`, or `"debug"`. CLI: `--log=`, `-v`, `-d`, env: `NVFWD_LOG`. |
| `realtime` | `bool` (`true`) | Enable `THREAD_PRIORITY_HIGHEST` on worker threads and `TCP_NODELAY` on client sockets. CLI: `--realtime`, env: `GM_REALTIME`. |
| `async_pipeline` | `bool` (`true`) | Allow non-blocking fire-and-forget op batching (`GM_FLAG_NO_REPLY`). CLI: `--async-pipeline`, env: `GM_ASYNC_PIPELINE`. |
| `async_h2d_max` | `size` (`"64K"` / `"4M"`) | Maximum H2D copy payload eligible for async pipelining. CLI: `--async-h2d-max`, env: `GM_ASYNC_H2D_MAX`. |
| `io_timeout_sec` | `uint` (`120`) | Socket send/receive timeout in seconds (`0` disables). CLI: `--io-timeout`, env: `GM_IO_TIMEOUT`. |
| `d2h_compress` | `string` (`"none"`) | Compress D2H transfers (`"none"` or `"lz4"`). CLI: `--d2h-compress`, env: `GM_D2H_COMPRESS`. |
| `d2h_compress_min` | `size` (`"16K"`) | Minimum D2H payload size before LZ4 compression is attempted. CLI: `--d2h-compress-min`, env: `GM_D2H_COMPRESS_MIN`. |

### `[limits]`

| Key | Type / Default | Description |
|---|---|---|
| `max_alloc` | `size` (`"64M"` / `"4096M"`) | Maximum single device/host allocation per request (`max_vram_alloc` alias accepted). CLI: `--max-alloc`, env: `GM_MAX_ALLOC`. |
| `max_total` | `size` (`"1024M"` / `"4096M"`) | Maximum cumulative VRAM allocated per client (`max_vram_total` alias accepted). CLI: `--max-total`, env: `GM_MAX_TOTAL`. |
| `max_ptx` | `size` (`"48M"`) | Maximum PTX/fatbin module payload size. CLI: `--max-ptx`, env: `GM_MAX_PTX`. |
| `max_grid` | `uint` (`65535` / `2147483647`) | Maximum CUDA kernel grid dimension (`x`, `y`, `z`). CLI: `--max-grid`, env: `GM_MAX_GRID`. |
| `max_block` | `uint` (`1024`) | Maximum threads per CUDA block (`bx * by * bz`). CLI: `--max-block`, env: `GM_MAX_BLOCK`. |

### `[security]`

| Key | Type / Default | Description |
|---|---|---|
| `max_ops_sec` | `uint` (`20000`) | Per-client sliding-window op rate limit (`0` = unlimited). CLI: `--max-ops-sec`, env: `GM_MAX_OPS_SEC`. |
| `max_consec_err` | `uint` (`64`) | Consecutive error threshold before the circuit breaker drops the client (`0` = disabled). CLI: `--max-consec-err`, env: `GM_MAX_CONSEC_ERR`. |
| `max_clients` | `uint` (`32`) | Maximum concurrent guest connections (up to `64`). CLI: `--max-clients`, env: `GM_MAX_CLIENTS`. |
| `unsafe_ops` | `bool` (`false`) | Allow raw memory/slot inspection ops (`GM_OP_READMEM`, `GM_OP_SLOT_*`, etc.). Keep `false` in production. CLI: `--unsafe-ops`, env: `GM_UNSAFE_OPS`. |

### `[monitor]`

| Key | Type / Default | Description |
|---|---|---|
| `max_temp` | `uint` (`85`) | GPU temperature ceiling in Celsius (`0`..`200`, `0` = disabled). Triggers throttling/halt on breach. |
| `max_gpu_util` | `uint` (`0`) | Maximum allowed GPU utilization percentage (`0`..`100`, `0` = disabled). |
| `max_vram` | `size` (`0`) | Global host VRAM usage ceiling (`0` = disabled). |
| `max_allocs` | `uint` (`0`) | Maximum live host allocation count (`0` = disabled). |

### `[scheduler]`

| Key | Type / Default | Description |
|---|---|---|
| `slice_ms` | `uint` (`20`) | Time-slice quantum in ms per scheduled client (`0`..`60000`). |
| `idle_ms` | `uint` (`2`) | Idle wait window in ms before yielding a GPU queue (`0`..`60000`). |
| `part_vram` | `size` (`0`) | Default per-partition VRAM cap when not specified on `[[partitions]]`. |
| `part_weight` | `uint` (`50`) | Default scheduling weight (`1`..`100`) when not specified on `[[partitions]]`. |
| `mod_cache_max` | `uint` (`256`) | Maximum cached FNV-1a compiled CUDA modules kept on disk/memory. |
| `mod_cache_dir` | `string` (`"mod_cache"`) | Directory for persistent compiled module cache. |
| `host_yield_util` | `uint` (`80`) | Host GPU utilization % threshold above which guest queues yield to interactive host apps (`0`..`100`). Env: `GM_HOST_YIELD_UTIL`. |
| `idle_borrow` | `bool` (`true`) | Allow active partitions to borrow unused GPU time when sibling partitions are idle. Env: `GM_IDLE_BORROW`. |

### `[mask]`

| Key | Type / Default | Description |
|---|---|---|
| `gpu_fakename` | `string` (`""`) | Override the GPU device name reported to guests (e.g. `"NVIDIA Geforce RTX 5090"`). CLI: `--gpu-fakename`, env: `GM_GPU_FAKENAME`. |
| `mask_vram` | `bool` (`true`) | Report partition/quota-clamped VRAM instead of full physical VRAM. CLI: `--mask-vram`, env: `GM_MASK_VRAM`. |
| `mask_ids` | `bool` (`true`) | Mask host UUID / PCI bus IDs / LUIDs from guests. CLI: `--mask-ids`, env: `GM_MASK_IDS`. |
| `mask_info` | `bool` (`true`) | Sanitize host-identifying device info strings. CLI: `--mask-info`, env: `GM_MASK_INFO`. |

### `[[partitions]]` (repeatable, up to 8)

Equivalent to repeatable CLI `--part <port>:<vram_pct>:<weight>[:<gpu>]`.

| Key | Type / Default | Description |
|---|---|---|
| `gpu` | `uint` (`0`) | Host GPU index (`0`..`7`) enumerated via DXGI/CUDA/NVML. |
| `port` | `uint` (required) | Dedicated TCP listen port for this partition (`1`..`65535`). |
| `vram` | `size` (`0`) | Fixed VRAM quota (e.g. `"2500M"`). Takes precedence over `vram_pct`. |
| `vram_pct` | `uint` (`0`) | Percentage of the target GPU's VRAM (`1`..`100`). |
| `weight` | `uint` (`50`) | Fair-share scheduler weight (`1`..`10000`). |

### `[host]`

| Key | Type / Default | Description |
|---|---|---|
| `allow_ip` | `string` (`""`) | Optional peer IPv4 allowlist (`127.0.0.1` is always permitted). Rejects TCP connections from any other IP. CLI: `--allow-ip`. |

### `[llm]` / `[[llm]]` (repeatable, up to 8)

| Key | Type / Default | Description |
|---|---|---|
| `name` | `string` (`"llm-N"`) | Instance label used in logs and watchdog messages. |
| `exe` | `string` (required) | Explicit path or executable name of the native inference server (e.g. `"llama-server.exe"`). |
| `args` | `string` (`""`) | Command-line arguments passed to `exe`. |
| `append_args` | `string` (`""`) | Extra sanitized flags appended after `args` (quotes/shell metacharacters rejected). |
| `gpu` | `int` (`0`) | Target host GPU index (`CUDA_VISIBLE_DEVICES` / `GGML_VK_VISIBLE_DEVICES` isolated per child). |
| `backend` | `string` (`"auto"`) | Backend visibility mode: `"auto"`, `"cuda"`, `"vulkan"`, or `"cpu"`. |
| `vram_budget` | `size` (`0`) | Admission-control and watchdog VRAM budget (e.g. `"2500M"`). Process is restarted if usage exceeds `vram_budget + 64M` for 2 consecutive polls. |
| `ngl` | `string` (`"auto"` / int) | `"auto"` runs the GGUF/SafeTensors/ONNX header planner to compute `-ngl` for `vram_budget`; or pass an explicit integer. |
| `max_ram` | `size` (`0`) | Job Object hard commit limit (`JOB_OBJECT_LIMIT_PROCESS_MEMORY`) for the child process. |
| `cpu_pct` | `uint` (`0`) | Job Object hard CPU rate cap (`1`..`100`, `0` = uncapped). Useful when layers spill to CPU RAM. |
| `priority` | `string` (`"normal"`) | Windows process priority class: `"idle"`, `"below_normal"`, `"normal"`, `"above_normal"`, or `"high"`. |
| `max_procs` | `uint` (`1`) | Job Object active process limit (`1` also enables `CHILD_PROCESS_CREATION_RESTRICTED`). Set `4+` if the server spawns worker subprocesses. |
| `max_temp` | `uint` (`0`) | Per-instance NVML thermal shutdown threshold in Celsius (`0` = disabled). |
| `allow_oversubscribe` | `bool` (`false`) | Bypass the 512 MiB host VRAM reserve admission check before launch. |
| `sandbox_level` | `string` (`"low"` / `"bwrap"`) | Windows: `"low"` (`S-1-16-4096`), `"restricted"`, or `"appcontainer"` (profileless `CreateAppContainerToken` + JobObject + Mitigations for full read/write filesystem hiding — zero dependency on `MpsSvc` or `ProfSvc`, uses stock NVIDIA WDDM `S-1-15-2-1` GPU access). Linux: `"bwrap"` (bubblewrap PID/IPC/UTS/mount namespace jail, default) or `"landlock"` (kernel Landlock LSM + `prctl` + `rlimit`). |
| `env_pass` | `string` (`""`) | Comma-separated allowlist of extra host environment variables to pass into the child's minimal environment. |

## Building

```bash
# 1. Windows host daemon -> build/win/hostd.exe
bash tools/build_host.sh

# 2. Linux guest shims -> build/libnvfwd.so, build/libcudnn.so.9, build/libvulkan_nvfwd.so
bash tools/build.sh

# 3. Windows guest shims -> build/win/nvcuda.dll, build/win/nvfwd_vk.dll, build/win/cudnn64_9.dll
bash tools/build_win.sh

# 4. Linux host daemon (cloud/Colab NVIDIA GPUs) -> build/hostd
bash tools/build_host_linux.sh
```

## Limitations

- **Compute-focused forwarding:** Covers CUDA Driver API, cuBLAS/cuBLASLt, cuDNN v9 (Conv2D/BatchNorm), Vulkan Compute, and NVML. DirectX 12 / DXGI / OpenGL display rendering and TensorRT `.engine` execution are not forwarded to guests.
- **No host-side path expansion in `[[llm]]`:** Use explicit paths or paths relative to `hostd.exe` in `exe` and `args`; shell metacharacters (`"`, `&`, `|`, `;`, `<`, `>`) are rejected in `append_args`.

## License

Licensed under [MIT](LICENSE).
