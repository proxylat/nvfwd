#include "ver.h"
#include "../proto/nvfwd.h"

#include <string.h>
#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include "host_posix.h"
#endif

static gm_ver_caps_t g_ver_caps;

void ver_probe(int cuda_avail, int drv_ver, void *cu_mod,
               int has_launch_ex, int has_lib_load, int has_ctx_v2)
{
    HMODULE mod = (HMODULE)cu_mod;
    memset(&g_ver_caps, 0, sizeof(g_ver_caps));
    g_ver_caps.cuda_avail = cuda_avail ? 1 : 0;
    g_ver_caps.drv_ver = drv_ver;
    g_ver_caps.has_launch_ex = has_launch_ex ? 1 : 0;
    g_ver_caps.has_lib_load = has_lib_load ? 1 : 0;
    g_ver_caps.has_ctx_v2 = has_ctx_v2 ? 1 : 0;
    g_ver_caps.has_ctx_v3 =
        (mod && GetProcAddress(mod, "cuCtxCreate_v3") != NULL) ? 1 : 0;
    g_ver_caps.wire_ver = NVFWD_WIRE_VER;
}

void ver_get_caps(gm_ver_caps_t *out)
{
    if (!out) return;
    *out = g_ver_caps;
    if (out->wire_ver == 0) out->wire_ver = NVFWD_WIRE_VER;
}

int ver_has_launch_ex(void)
{
    return g_ver_caps.has_launch_ex;
}
