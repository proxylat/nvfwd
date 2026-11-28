#define COBJMACROS
#include "gpu_enum.h"
#ifndef _WIN32
#include "mon.h"
#include <string.h>
static gm_gpu_info_t g_egpus[GM_ENUM_MAX_DEVS];
static unsigned g_egpu_n = 0;
void gpu_enum_init(void) { g_egpu_n = 0; }
unsigned gpu_enum_count(void) { return g_egpu_n; }
const gm_gpu_info_t *gpu_enum_get(int idx) { return (idx >= 0 && (unsigned)idx < g_egpu_n) ? &g_egpus[idx] : NULL; }
void gpu_enum_bind_cuda(int cuda_idx, const uint8_t luid[8], const char *name) {
    gm_mon_snap_t ms;
    if (g_egpu_n >= GM_ENUM_MAX_DEVS) return;
    gm_gpu_info_t *g = &g_egpus[g_egpu_n++];
    memset(g, 0, sizeof *g);
    g->vendor_id = 0x10DEu;
    g->cuda_idx = cuda_idx;
    g->vk_idx = -1;
    if (luid) memcpy(&g->luid, luid, 8);
    if (name) { strncpy(g->name, name, sizeof(g->name) - 1); }
    mon_get_snap_dev(cuda_idx, &ms);
    if (ms.avail && ms.valid && ms.vram_total > 0) g->vram_total = ms.vram_total;
}
void gpu_enum_bind_vk(int vk_idx, const uint8_t luid[8], uint32_t vendor_id, const char *name) {
    (void)vk_idx; (void)luid; (void)vendor_id; (void)name;
}
int gpu_enum_query_vram(int idx, uint64_t *used, uint64_t *total) {
    gm_mon_snap_t ms;
    const gm_gpu_info_t *g = gpu_enum_get(idx);
    if (!g || g->cuda_idx < 0) { if (used) *used = 0; if (total) *total = 0; return -1; }
    mon_get_snap_dev(g->cuda_idx, &ms);
    if (!ms.avail || !ms.valid) { if (used) *used = 0; if (total) *total = g->vram_total; return -1; }
    if (used) *used = ms.vram_used;
    if (total) *total = ms.vram_total;
    return 0;
}
const char *gpu_enum_vendor_str(uint32_t vid) {
    return vid == 0x10DEu ? "NVIDIA" : (vid == 0x1002u ? "AMD" : (vid == 0x8086u ? "Intel" : "GPU"));
}
#else
#include "mon.h"
#include "log.h"

#include <windows.h>
#include <dxgi1_4.h>
#include <stdio.h>
#include <string.h>

typedef HRESULT (WINAPI *pfn_create_dxgi_factory1_t)(REFIID riid, void **ppFactory);

static const GUID GM_IID_IDXGIFactory1 = {
    0x770aae78, 0xf26f, 0x4dba,
    { 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87 }
};
static const GUID GM_IID_IDXGIAdapter3 = {
    0x645967a4, 0x1392, 0x4310,
    { 0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd }
};

static gm_gpu_info_t g_gpus[GM_ENUM_MAX_DEVS];
static IDXGIAdapter3 *g_adapters[GM_ENUM_MAX_DEVS];
static unsigned g_gpu_n = 0;
static HMODULE g_dxgi_dll = NULL;
static int g_enum_done = 0;

static void wchar_to_utf8(const WCHAR *w, char *out, size_t cap)
{
    int n;
    if (!w || !out || cap == 0) return;
    n = WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)cap, NULL, NULL);
    if (n <= 0) out[0] = '\0';
}

static uint64_t luid_to_u64(LUID luid)
{
    uint64_t lo = (uint32_t)luid.LowPart;
    uint64_t hi = (uint32_t)luid.HighPart;
    return lo | (hi << 32);
}

void gpu_enum_init(void)
{
    pfn_create_dxgi_factory1_t p_create = NULL;
    IDXGIFactory1 *fac = NULL;
    UINT idx = 0;
    int vk_next = 0;

    if (g_enum_done) return;
    g_enum_done = 1;
    memset(g_gpus, 0, sizeof g_gpus);
    memset(g_adapters, 0, sizeof g_adapters);
    g_gpu_n = 0;

    g_dxgi_dll = LoadLibraryA("dxgi.dll");
    if (!g_dxgi_dll) return;
    p_create = (pfn_create_dxgi_factory1_t)(void *)GetProcAddress(
        g_dxgi_dll, "CreateDXGIFactory1");
    if (!p_create) return;
    if (FAILED(p_create(&GM_IID_IDXGIFactory1, (void **)&fac)) || !fac) return;

    while (g_gpu_n < GM_ENUM_MAX_DEVS) {
        IDXGIAdapter1 *ad1 = NULL;
        DXGI_ADAPTER_DESC1 desc;
        gm_gpu_info_t *g;
        IDXGIAdapter3 *ad3 = NULL;

        if (IDXGIFactory1_EnumAdapters1(fac, idx, &ad1) == DXGI_ERROR_NOT_FOUND)
            break;
        idx++;
        if (!ad1) continue;
        memset(&desc, 0, sizeof desc);
        if (FAILED(IDXGIAdapter1_GetDesc1(ad1, &desc)) ||
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            IDXGIAdapter1_Release(ad1);
            continue;
        }
        g = &g_gpus[g_gpu_n];
        g->idx = (int)g_gpu_n;
        g->vendor_id = desc.VendorId;
        g->device_id = desc.DeviceId;
        g->luid = luid_to_u64(desc.AdapterLuid);
        g->vram_total = (uint64_t)desc.DedicatedVideoMemory;
        g->sys_shared = (uint64_t)desc.SharedSystemMemory;
        g->cuda_idx = -1;
        g->vk_idx = vk_next++;
        wchar_to_utf8(desc.Description, g->name, sizeof g->name);

        if (SUCCEEDED(IDXGIAdapter1_QueryInterface(
                ad1, &GM_IID_IDXGIAdapter3, (void **)&ad3)) && ad3) {
            g_adapters[g_gpu_n] = ad3;
        }
        IDXGIAdapter1_Release(ad1);
        g_gpu_n++;
    }
    IDXGIFactory1_Release(fac);
}

unsigned gpu_enum_count(void)
{
    if (!g_enum_done) gpu_enum_init();
    return g_gpu_n;
}

const gm_gpu_info_t *gpu_enum_get(int idx)
{
    if (!g_enum_done) gpu_enum_init();
    if (idx < 0 || (unsigned)idx >= g_gpu_n) return NULL;
    return &g_gpus[(unsigned)idx];
}

void gpu_enum_bind_cuda(int cu_idx, const uint8_t luid[8], const char *name)
{
    unsigned i;
    uint64_t target = 0;
    if (!g_enum_done) gpu_enum_init();
    if (luid) memcpy(&target, luid, 8);
    if (target != 0) {
        for (i = 0; i < g_gpu_n; i++) {
            if (g_gpus[i].luid == target) {
                g_gpus[i].cuda_idx = cu_idx;
                return;
            }
        }
    }
    if (name && name[0]) {
        for (i = 0; i < g_gpu_n; i++) {
            if (g_gpus[i].vendor_id == GM_VENDOR_NVIDIA &&
                g_gpus[i].cuda_idx < 0 &&
                strstr(g_gpus[i].name, name) != NULL) {
                g_gpus[i].cuda_idx = cu_idx;
                return;
            }
        }
    }
    for (i = 0; i < g_gpu_n; i++) {
        if (g_gpus[i].vendor_id == GM_VENDOR_NVIDIA && g_gpus[i].cuda_idx < 0) {
            g_gpus[i].cuda_idx = cu_idx;
            return;
        }
    }
}

int gpu_enum_query_vram(int idx, uint64_t *used_out, uint64_t *total_out)
{
    const gm_gpu_info_t *g = gpu_enum_get(idx);
    DXGI_QUERY_VIDEO_MEMORY_INFO info;
    if (!g) return -1;
    if (g->cuda_idx >= 0) {
        gm_mon_snap_t ms;
        mon_get_snap_dev(g->cuda_idx, &ms);
        if (ms.avail && ms.valid && ms.vram_total > 0) {
            if (used_out) *used_out = ms.vram_used;
            if (total_out) *total_out = ms.vram_total;
            return 0;
        }
    }
    if (g_adapters[idx]) {
        memset(&info, 0, sizeof info);
        if (SUCCEEDED(IDXGIAdapter3_QueryVideoMemoryInfo(
                g_adapters[idx], 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            if (used_out) *used_out = (uint64_t)info.CurrentUsage;
            if (total_out) *total_out = g->vram_total ? g->vram_total
                                                      : (uint64_t)info.Budget;
            return 0;
        }
    }
    if (used_out) *used_out = 0;
    if (total_out) *total_out = g->vram_total;
    return 0;
}

const char *gpu_enum_vendor_str(uint32_t vendor_id)
{
    switch (vendor_id) {
    case GM_VENDOR_NVIDIA: return "NVIDIA";
    case GM_VENDOR_AMD:    return "AMD";
    case GM_VENDOR_INTEL:  return "Intel";
    default:               return "GPU";
    }
}

#endif
