#include "mon.h"
#include "guard.h"
#include "log.h"
#include "../proto/nvfwd.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include "host_posix.h"
#endif

#define MON_POLL_MS 500u
#define NVML_SUCCESS 0
#define NVML_TEMP_GPU 0u
#ifndef PROCESS_QUERY_LIMITED_INFORMATION
#define PROCESS_QUERY_LIMITED_INFORMATION 0x1000
#endif

typedef int nvml_ret_t;
typedef void *nvml_dev_t;
typedef struct {
    unsigned int gpu;
    unsigned int memory;
} nvml_util_t;
typedef struct {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvml_mem_t;
typedef struct {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32];
} nvml_pci_t;
typedef struct {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
} nvml_proc_t;
typedef struct {
    unsigned int pid;
    unsigned long long timeStamp;
    unsigned int smUtil;
    unsigned int memUtil;
    unsigned int encUtil;
    unsigned int decUtil;
} nvml_putil_t;

typedef nvml_ret_t (*nvml_init_f)(void);
typedef nvml_ret_t (*nvml_shut_f)(void);
typedef nvml_ret_t (*nvml_dev_f)(unsigned int, nvml_dev_t *);
typedef nvml_ret_t (*nvml_temp_f)(nvml_dev_t, unsigned int, unsigned int *);
typedef nvml_ret_t (*nvml_util_f)(nvml_dev_t, nvml_util_t *);
typedef nvml_ret_t (*nvml_mem_f)(nvml_dev_t, nvml_mem_t *);
typedef nvml_ret_t (*nvml_sys_drv_f)(char *, unsigned int);
typedef nvml_ret_t (*nvml_two_u_f)(nvml_dev_t, unsigned int *, unsigned int *);
typedef nvml_ret_t (*nvml_pci_f)(nvml_dev_t, nvml_pci_t *);
typedef nvml_ret_t (*nvml_u32_f)(nvml_dev_t, unsigned int *);
typedef nvml_ret_t (*nvml_ecc_f)(nvml_dev_t, unsigned int, unsigned int,
                                 unsigned long long *);
typedef nvml_ret_t (*nvml_procs_f)(nvml_dev_t, unsigned int *, nvml_proc_t *);
typedef nvml_ret_t (*nvml_putil_f)(nvml_dev_t, nvml_putil_t *,
                                   unsigned int *, unsigned long long);
typedef BOOL (WINAPI *k32_qname_f)(HANDLE, DWORD, LPSTR, PDWORD);

gm_mon_cfg_t g_mon_cfg = {
    85u,
    0u,
    0ULL,
    0u
};

static HMODULE g_nvml = NULL;
static nvml_shut_f p_nvmlShutdown = NULL;
static nvml_dev_f p_nvmlDevByIdx = NULL;
static nvml_temp_f p_nvmlTemp = NULL;
static nvml_util_f p_nvmlUtil = NULL;
static nvml_mem_f p_nvmlMem = NULL;
static nvml_sys_drv_f p_nvmlSysDrv = NULL;
static nvml_two_u_f p_nvmlDrvModel = NULL;
static nvml_pci_f p_nvmlPci = NULL;
static nvml_u32_f p_nvmlPersist = NULL;
static nvml_u32_f p_nvmlPower = NULL;
static nvml_u32_f p_nvmlPowerCap = NULL;
static nvml_u32_f p_nvmlPstate = NULL;
static nvml_u32_f p_nvmlCmode = NULL;
static nvml_two_u_f p_nvmlMig = NULL;
static nvml_ecc_f p_nvmlEcc = NULL;
static nvml_procs_f p_nvmlCProcs = NULL;
static nvml_procs_f p_nvmlGProcs = NULL;
static nvml_putil_f p_nvmlPUtil = NULL;
static k32_qname_f p_qfull_name = NULL;
static nvml_dev_t g_nvml_devs[GM_MAX_DEVS];
static unsigned g_nvml_ndevs = 0;

static CRITICAL_SECTION g_mon_cs;
static int g_mon_cs_init = 0;
static HANDLE g_mon_thr = NULL;
static HANDLE g_mon_ev = NULL;
static gm_mon_snap_t g_snaps[GM_MAX_DEVS];
static int g_trip_temp = 0;
static int g_trip_util = 0;
static int g_trip_vram = 0;

static int mon_parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long v;
    uint64_t mult = 1;
    if (!s || !*s || *s == '-') return -1;
    errno = 0;
    v = strtoull(s, &end, 0);
    if (errno != 0 || end == s) return -1;
    if (*end) {
        char c = *end;
        if (c >= 'a' && c <= 'z') c = (char)(c - ('a' - 'A'));
        if (end[1] != '\0') return -1;
        if (c == 'K') mult = 1024ULL;
        else if (c == 'M') mult = 1024ULL * 1024ULL;
        else if (c == 'G') mult = 1024ULL * 1024ULL * 1024ULL;
        else return -1;
    }
    if ((uint64_t)v > UINT64_MAX / mult) return -1;
    *out = (uint64_t)v * mult;
    return 0;
}

static int mon_parse_u32(const char *s, uint32_t *out)
{
    uint64_t v = 0;
    if (mon_parse_u64(s, &v) != 0 || v > UINT32_MAX) return -1;
    *out = (uint32_t)v;
    return 0;
}

static void mon_env_u64(const char *name, uint64_t *dst)
{
    const char *v = getenv(name);
    uint64_t x = 0;
    if (!v || !*v) return;
    if (mon_parse_u64(v, &x) == 0) *dst = x;
    else log_msg(LOG_ERR, "mon: invalid %s=%s, using default\n", name, v);
}

static void mon_env_u32(const char *name, uint32_t *dst, uint32_t maxv)
{
    const char *v = getenv(name);
    uint32_t x = 0;
    if (!v || !*v) return;
    if (mon_parse_u32(v, &x) == 0 && x <= maxv) *dst = x;
    else log_msg(LOG_ERR, "mon: invalid %s=%s, using default\n", name, v);
}

static const char *mon_arg(int argc, char **argv, int *idx, const char *flag)
{
    size_t flen = strlen(flag);
    const char *a = argv[*idx];
    if (!a) return NULL;
    if (strcmp(a, flag) == 0) {
        if (*idx + 1 >= argc || !argv[*idx + 1]) return NULL;
        (*idx)++;
        return argv[*idx];
    }
    if (strncmp(a, flag, flen) == 0 && a[flen] == '=')
        return a + flen + 1;
    return NULL;
}

static void mon_cfg_parse(int argc, char **argv)
{
    int i;
    mon_env_u32("GM_MAX_TEMP", &g_mon_cfg.max_temp, 200u);
    mon_env_u32("GM_MAX_GPU_UTIL", &g_mon_cfg.max_gpu_util, 100u);
    mon_env_u64("GM_MAX_VRAM", &g_mon_cfg.max_vram);
    mon_env_u32("GM_MAX_ALLOCS", &g_mon_cfg.max_allocs, UINT32_MAX);

    for (i = 1; i < argc; i++) {
        const char *val;
        uint32_t u32;
        uint64_t u64;
        if ((val = mon_arg(argc, argv, &i, "--max-temp")) != NULL) {
            if (mon_parse_u32(val, &u32) == 0 && u32 <= 200u)
                g_mon_cfg.max_temp = u32;
            else
                log_msg(LOG_ERR, "mon: invalid --max-temp=%s\n", val);
        } else if ((val = mon_arg(argc, argv, &i, "--max-gpu-util")) != NULL) {
            if (mon_parse_u32(val, &u32) == 0 && u32 <= 100u)
                g_mon_cfg.max_gpu_util = u32;
            else
                log_msg(LOG_ERR, "mon: invalid --max-gpu-util=%s\n", val);
        } else if ((val = mon_arg(argc, argv, &i, "--max-vram")) != NULL) {
            if (mon_parse_u64(val, &u64) == 0)
                g_mon_cfg.max_vram = u64;
            else
                log_msg(LOG_ERR, "mon: invalid --max-vram=%s\n", val);
        } else if ((val = mon_arg(argc, argv, &i, "--max-allocs")) != NULL) {
            if (mon_parse_u32(val, &u32) == 0)
                g_mon_cfg.max_allocs = u32;
            else
                log_msg(LOG_ERR, "mon: invalid --max-allocs=%s\n", val);
        }
    }
}

#ifndef _WIN32
static HMODULE mon_load_nvml_dll(void)
{
    return LoadLibraryA("nvml.dll");
}
#else
static HMODULE mon_try_driverstore(const char *sysdir)
{
    char pat[MAX_PATH * 2 + 64];
    WIN32_FIND_DATAA fd;
    HANDLE fh;
    HMODULE h = NULL;

    snprintf(pat, sizeof(pat), "%s\\DriverStore\\FileRepository\\nv*", sysdir);
    fh = FindFirstFileA(pat, &fd);
    if (fh == INVALID_HANDLE_VALUE) return NULL;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (fd.cFileName[0] == '.') continue;
        snprintf(pat, sizeof(pat),
                 "%s\\DriverStore\\FileRepository\\%s\\nvml.dll",
                 sysdir, fd.cFileName);
        h = LoadLibraryA(pat);
        if (h) break;
    } while (FindNextFileA(fh, &fd));
    FindClose(fh);
    return h;
}

static HMODULE mon_load_nvml_dll(void)
{
    HMODULE h;
    char sysdir[MAX_PATH];
    char path[MAX_PATH + 64];
    const char *pf;
    UINT n;

    h = LoadLibraryA("nvml.dll");
    if (h) return h;

    n = GetSystemDirectoryA(sysdir, (UINT)sizeof(sysdir));
    if (n > 0 && n < (UINT)sizeof(sysdir)) {
        snprintf(path, sizeof(path), "%s\\nvml.dll", sysdir);
        h = LoadLibraryA(path);
        if (h) return h;
    }

    pf = getenv("ProgramW6432");
    if (!pf || !*pf) pf = getenv("ProgramFiles");
    if (pf && *pf) {
        snprintf(path, sizeof(path), "%s\\NVIDIA Corporation\\NVSMI\\nvml.dll", pf);
        h = LoadLibraryA(path);
        if (h) return h;
    }

    if (n > 0 && n < (UINT)sizeof(sysdir)) {
        h = mon_try_driverstore(sysdir);
        if (h) return h;
    }
    return NULL;
}
#endif

static void mon_snap_defaults(gm_mon_snap_t *s)
{
    memset(s, 0, sizeof(*s));
    s->drv_model = -1;
    s->pstate = -1;
    s->compute_mode = -1;
    s->mig_mode = -1;
    s->ecc_uncorr = -1;
    s->persist_mode = -1;
}

static void mon_read_static(unsigned d)
{
    nvml_dev_t dev = g_nvml_devs[d];
    char drv[80];
    nvml_pci_t pci;
    unsigned int cur = 0, pend = 0, uval = 0;

    if (!dev) return;
    memset(drv, 0, sizeof(drv));
    if (p_nvmlSysDrv && p_nvmlSysDrv(drv, (unsigned int)sizeof(drv)) == NVML_SUCCESS) {
        snprintf(g_snaps[d].drv_ver, sizeof(g_snaps[d].drv_ver), "%.31s", drv);
    }
    if (p_nvmlPci) {
        memset(&pci, 0, sizeof(pci));
        if (p_nvmlPci(dev, &pci) == NVML_SUCCESS && pci.busId[0]) {
            snprintf(g_snaps[d].pci_bus, sizeof(g_snaps[d].pci_bus),
                     "%s", pci.busId);
        }
    }
    if (p_nvmlDrvModel && p_nvmlDrvModel(dev, &cur, &pend) == NVML_SUCCESS)
        g_snaps[d].drv_model = (int32_t)cur;
    if (p_nvmlPersist && p_nvmlPersist(dev, &uval) == NVML_SUCCESS)
        g_snaps[d].persist_mode = (int32_t)uval;
    if (p_nvmlCmode && p_nvmlCmode(dev, &uval) == NVML_SUCCESS)
        g_snaps[d].compute_mode = (int32_t)uval;
    if (p_nvmlMig && p_nvmlMig(dev, &cur, &pend) == NVML_SUCCESS)
        g_snaps[d].mig_mode = (int32_t)cur;
    if (p_nvmlPowerCap && p_nvmlPowerCap(dev, &uval) == NVML_SUCCESS)
        g_snaps[d].power_cap_mw = uval;
}

static void mon_sample(void)
{
    unsigned d;
    if (!g_nvml || g_nvml_ndevs == 0) return;

    for (d = 0; d < g_nvml_ndevs; d++) {
        unsigned int tc = 0, pmw = 0, pst = 0;
        unsigned long long ecc = 0;
        nvml_util_t ut;
        nvml_mem_t mi;
        int got_t, got_u, got_m, got_p, got_ps, got_e;
        if (!g_nvml_devs[d]) continue;
        memset(&ut, 0, sizeof(ut));
        memset(&mi, 0, sizeof(mi));

        got_t = (p_nvmlTemp(g_nvml_devs[d], NVML_TEMP_GPU, &tc) == NVML_SUCCESS);
        got_u = (p_nvmlUtil(g_nvml_devs[d], &ut) == NVML_SUCCESS);
        got_m = (p_nvmlMem(g_nvml_devs[d], &mi) == NVML_SUCCESS);
        got_p = (p_nvmlPower && p_nvmlPower(g_nvml_devs[d], &pmw) == NVML_SUCCESS);
        got_ps = (p_nvmlPstate && p_nvmlPstate(g_nvml_devs[d], &pst) == NVML_SUCCESS);
        got_e = (p_nvmlEcc &&
                 p_nvmlEcc(g_nvml_devs[d], 1u, 0u, &ecc) == NVML_SUCCESS);

        EnterCriticalSection(&g_mon_cs);
        if (got_t) g_snaps[d].temp_c = tc;
        if (got_u) g_snaps[d].gpu_util = ut.gpu;
        if (got_m) {
            g_snaps[d].vram_used = mi.used;
            g_snaps[d].vram_total = mi.total;
        }
        if (got_p) g_snaps[d].power_mw = pmw;
        if (got_ps && pst <= 15u) g_snaps[d].pstate = (int32_t)pst;
        if (got_e) g_snaps[d].ecc_uncorr = (int64_t)ecc;
        if (got_t || got_u || got_m) g_snaps[d].valid = 1;
        LeaveCriticalSection(&g_mon_cs);
    }
}

static DWORD WINAPI mon_thr_fn(LPVOID arg)
{
    (void)arg;
    for (;;) {
        DWORD ms = (guard_active_n() == 0) ? 5000u : MON_POLL_MS;
        DWORD wr = WaitForSingleObject(g_mon_ev, ms);
        if (wr == WAIT_OBJECT_0) break;
        mon_sample();
    }
    return 0;
}

void mon_init(int argc, char **argv)
{
    nvml_init_f p_init;
    unsigned d;

    for (d = 0; d < GM_MAX_DEVS; d++)
        mon_snap_defaults(&g_snaps[d]);
    memset(g_nvml_devs, 0, sizeof(g_nvml_devs));
    g_nvml_ndevs = 0;
    if (!g_mon_cs_init) {
        InitializeCriticalSection(&g_mon_cs);
        g_mon_cs_init = 1;
    }
    mon_cfg_parse(argc, argv);

    p_qfull_name = (k32_qname_f)(void *)GetProcAddress(
        GetModuleHandleA("kernel32.dll"), "QueryFullProcessImageNameA");
    g_nvml = mon_load_nvml_dll();
    if (!g_nvml) {
        log_msg(LOG_INFO, "mon: nvml.dll not found, hardware limits inactive\n");
        return;
    }
    p_init = (nvml_init_f)(void *)GetProcAddress(g_nvml, "nvmlInit_v2");
    p_nvmlShutdown = (nvml_shut_f)(void *)GetProcAddress(g_nvml, "nvmlShutdown");
    p_nvmlDevByIdx = (nvml_dev_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetHandleByIndex_v2");
    p_nvmlTemp = (nvml_temp_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetTemperature");
    p_nvmlUtil = (nvml_util_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetUtilizationRates");
    p_nvmlMem = (nvml_mem_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetMemoryInfo");
    p_nvmlSysDrv = (nvml_sys_drv_f)(void *)GetProcAddress(
        g_nvml, "nvmlSystemGetDriverVersion");
    p_nvmlDrvModel = (nvml_two_u_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetDriverModel_v2");
    if (!p_nvmlDrvModel) {
        p_nvmlDrvModel = (nvml_two_u_f)(void *)GetProcAddress(
            g_nvml, "nvmlDeviceGetDriverModel");
    }
    p_nvmlPci = (nvml_pci_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetPciInfo_v3");
    p_nvmlPersist = (nvml_u32_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetPersistenceMode");
    p_nvmlPower = (nvml_u32_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetPowerUsage");
    p_nvmlPowerCap = (nvml_u32_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetEnforcedPowerLimit");
    if (!p_nvmlPowerCap) {
        p_nvmlPowerCap = (nvml_u32_f)(void *)GetProcAddress(
            g_nvml, "nvmlDeviceGetPowerManagementLimit");
    }
    p_nvmlPstate = (nvml_u32_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetPerformanceState");
    p_nvmlCmode = (nvml_u32_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetComputeMode");
    p_nvmlMig = (nvml_two_u_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetMigMode");
    p_nvmlEcc = (nvml_ecc_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetTotalEccErrors");
    p_nvmlCProcs = (nvml_procs_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetComputeRunningProcesses_v3");
    p_nvmlGProcs = (nvml_procs_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetGraphicsRunningProcesses_v3");
    p_nvmlPUtil = (nvml_putil_f)(void *)GetProcAddress(
        g_nvml, "nvmlDeviceGetProcessUtilization");

    if (!p_init || !p_nvmlShutdown || !p_nvmlDevByIdx ||
        !p_nvmlTemp || !p_nvmlUtil || !p_nvmlMem) {
        log_msg(LOG_INFO, "mon: nvml symbols missing, hardware limits inactive\n");
        FreeLibrary(g_nvml);
        g_nvml = NULL;
        return;
    }
    if (p_init() != NVML_SUCCESS) {
        log_msg(LOG_INFO, "mon: nvmlInit failed, hardware limits inactive\n");
        FreeLibrary(g_nvml);
        g_nvml = NULL;
        return;
    }
    for (d = 0; d < GM_MAX_DEVS; d++) {
        nvml_dev_t dev = NULL;
        if (p_nvmlDevByIdx(d, &dev) != NVML_SUCCESS || !dev) break;
        g_nvml_devs[d] = dev;
        g_snaps[d].avail = 1;
        g_nvml_ndevs++;
        mon_read_static(d);
    }
    if (g_nvml_ndevs == 0) {
        log_msg(LOG_INFO, "mon: nvml no devices, hardware limits inactive\n");
        p_nvmlShutdown();
        FreeLibrary(g_nvml);
        g_nvml = NULL;
        return;
    }
    mon_sample();

    g_mon_ev = CreateEventA(NULL, TRUE, FALSE, NULL);
    if (g_mon_ev) {
        g_mon_thr = CreateThread(NULL, 0, mon_thr_fn, NULL, 0, NULL);
    }
}

void mon_fini(void)
{
    unsigned d;
    if (g_mon_ev) SetEvent(g_mon_ev);
    if (g_mon_thr) {
        WaitForSingleObject(g_mon_thr, 2000);
        CloseHandle(g_mon_thr);
        g_mon_thr = NULL;
    }
    if (g_mon_ev) {
        CloseHandle(g_mon_ev);
        g_mon_ev = NULL;
    }
    if (g_nvml) {
        if (p_nvmlShutdown && g_nvml_ndevs > 0) p_nvmlShutdown();
        FreeLibrary(g_nvml);
        g_nvml = NULL;
    }
    for (d = 0; d < GM_MAX_DEVS; d++) {
        g_nvml_devs[d] = NULL;
        mon_snap_defaults(&g_snaps[d]);
    }
    p_nvmlSysDrv = NULL;
    p_nvmlDrvModel = NULL;
    p_nvmlPci = NULL;
    p_nvmlPersist = NULL;
    p_nvmlPower = NULL;
    p_nvmlPowerCap = NULL;
    p_nvmlPstate = NULL;
    p_nvmlCmode = NULL;
    p_nvmlMig = NULL;
    p_nvmlEcc = NULL;
    p_nvmlCProcs = NULL;
    p_nvmlGProcs = NULL;
    p_nvmlPUtil = NULL;
    g_nvml_ndevs = 0;
    if (g_mon_cs_init) {
        DeleteCriticalSection(&g_mon_cs);
        g_mon_cs_init = 0;
    }
}

static void mon_proc_name(uint32_t pid, char *out, size_t cap)
{
    HANDLE hp;
    char full[MAX_PATH * 2];
    DWORD sz = (DWORD)sizeof(full);
    const char *base;
    size_t i;

    if (!out || cap == 0) return;
    snprintf(out, cap, "pid_%u", pid);
    if (!p_qfull_name) return;
    hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!hp) return;
    if (p_qfull_name(hp, 0, full, &sz) && sz > 0) {
        const char *s1 = strrchr(full, '\\');
        const char *s2 = strrchr(full, '/');
        base = (s1 && s2) ? (s1 > s2 ? s1 + 1 : s2 + 1)
             : (s1 ? s1 + 1 : (s2 ? s2 + 1 : full));
        if (*base) {
            for (i = 0; i + 1 < cap && base[i]; i++) {
                unsigned char c = (unsigned char)base[i];
                if (c >= 32 && c < 127) out[i] = (char)c;
                else out[i] = '?';
            }
            out[i] = '\0';
        }
    }
    CloseHandle(hp);
}

static nvml_proc_t *mon_query_procs(nvml_procs_f fn, nvml_dev_t dev,
                                    unsigned *out_n)
{
    unsigned int n = 64;
    nvml_proc_t *arr;
    nvml_ret_t rc;

    *out_n = 0;
    if (!fn || !dev) return NULL;
    arr = (nvml_proc_t *)calloc(n, sizeof(*arr));
    if (!arr) return NULL;
    rc = fn(dev, &n, arr);
    if (rc == 7 && n > 64 && n <= 1024) {
        nvml_proc_t *arr2 = (nvml_proc_t *)realloc(arr, n * sizeof(*arr2));
        if (!arr2) {
            free(arr);
            return NULL;
        }
        arr = arr2;
        rc = fn(dev, &n, arr);
    }
    if (rc != NVML_SUCCESS) {
        free(arr);
        return NULL;
    }
    *out_n = n;
    return arr;
}

static uint32_t mon_find_putil(const nvml_putil_t *ut, unsigned un, uint32_t pid)
{
    unsigned i;
    uint32_t best = 0;
    for (i = 0; i < un; i++) {
        uint32_t u;
        if (ut[i].pid != pid) continue;
        u = ut[i].smUtil;
        if (ut[i].encUtil > u) u = ut[i].encUtil;
        if (ut[i].decUtil > u) u = ut[i].decUtil;
        if (ut[i].memUtil > u && u == 0) u = ut[i].memUtil;
        if (u > best) best = u;
    }
    return best;
}

/* Query real per-process Dedicated VRAM on Windows WDDM via PDH (pdh.dll)
 * "\\GPU Process Memory(*)\\Dedicated Usage", since NVML returns ~0ULL on WDDM. */
static uint64_t mon_wddm_proc_vram(uint32_t pid)
{
    typedef LONG (WINAPI *pdh_open_f)(LPCSTR, DWORD_PTR, HANDLE *);
    typedef LONG (WINAPI *pdh_add_f)(HANDLE, LPCSTR, DWORD_PTR, HANDLE *);
    typedef LONG (WINAPI *pdh_col_f)(HANDLE);
    typedef LONG (WINAPI *pdh_arr_f)(HANDLE, DWORD, DWORD *, DWORD *, void *);
    typedef LONG (WINAPI *pdh_close_f)(HANDLE);
    typedef struct {
        LPSTR szName;
        DWORD CStatus;
        union { LONG longValue; double doubleValue; LONGLONG largeValue; LPCSTR AnsiStringValue; } FmtValue;
    } pdh_item_a_t;
    static HMODULE pdh = NULL;
    static pdh_open_f p_open = NULL;
    static pdh_add_f p_add = NULL;
    static pdh_col_f p_col = NULL;
    static pdh_arr_f p_arr = NULL;
    static pdh_close_f p_close = NULL;
    static int init = 0;
    HANDLE q = NULL, c = NULL;
    DWORD bsz = 0, cnt = 0, i;
    uint64_t total = 0;
    int found = 0;
    char needle[32];

    if (!init) {
        init = 1;
        pdh = LoadLibraryA("pdh.dll");
        if (pdh) {
            p_open = (pdh_open_f)(void *)GetProcAddress(pdh, "PdhOpenQueryA");
            p_add = (pdh_add_f)(void *)GetProcAddress(pdh, "PdhAddEnglishCounterA");
            p_col = (pdh_col_f)(void *)GetProcAddress(pdh, "PdhCollectQueryData");
            p_arr = (pdh_arr_f)(void *)GetProcAddress(pdh, "PdhGetFormattedCounterArrayA");
            p_close = (pdh_close_f)(void *)GetProcAddress(pdh, "PdhCloseQuery");
        }
    }
    if (!p_open || !p_add || !p_col || !p_arr || !p_close) return UINT64_MAX;
    if (p_open(NULL, 0, &q) != 0 || !q) return UINT64_MAX;
    if (p_add(q, "\\GPU Process Memory(*)\\Dedicated Usage", 0, &c) != 0) {
        p_close(q);
        return UINT64_MAX;
    }
    if (p_col(q) != 0) {
        p_close(q);
        return UINT64_MAX;
    }
    p_arr(c, 0x00000400 /* PDH_FMT_LARGE */, &bsz, &cnt, NULL);
    if (bsz > 0) {
        uint8_t *buf = (uint8_t *)malloc(bsz);
        if (buf) {
            if (p_arr(c, 0x00000400, &bsz, &cnt, buf) == 0) {
                pdh_item_a_t *items = (pdh_item_a_t *)buf;
                snprintf(needle, sizeof needle, "pid_%u_", pid);
                for (i = 0; i < cnt; i++) {
                    if (items[i].szName && strstr(items[i].szName, needle) &&
                        items[i].CStatus == 0 && items[i].FmtValue.largeValue > 0) {
                        total += (uint64_t)items[i].FmtValue.largeValue;
                        found = 1;
                    }
                }
            }
            free(buf);
        }
    }
    p_close(q);
    return found ? total : UINT64_MAX;
}

static void mon_merge_procs(gm_mon_proc_t *out, unsigned *cnt, unsigned max_n,
                            const nvml_proc_t *src, unsigned src_n, char ptype,
                            const nvml_putil_t *ut, unsigned un, int got_util)
{
    unsigned i, j;
    for (i = 0; i < src_n; i++) {
        uint32_t pid = src[i].pid;
        uint64_t vb = (uint64_t)src[i].usedGpuMemory;
        if (vb == UINT64_MAX) vb = mon_wddm_proc_vram(pid);
        uint32_t pct = got_util ? mon_find_putil(ut, un, pid) : 0u;
        int has_vram = (vb != UINT64_MAX && vb > 0ULL);
        int has_gpu = (pct > 0u);
        int found = -1;

        if (!has_vram && !has_gpu) {
            if (got_util || ptype != 'C') continue;
        }
        for (j = 0; j < *cnt; j++) {
            if (out[j].pid == pid) {
                found = (int)j;
                break;
            }
        }
        if (found >= 0) {
            gm_mon_proc_t *dst = &out[(unsigned)found];
            if (dst->type != ptype) dst->type = 'B';
            if (vb != UINT64_MAX &&
                (dst->vram_bytes == UINT64_MAX || vb > dst->vram_bytes)) {
                dst->vram_bytes = vb;
            }
            if (pct > dst->gpu_pct) dst->gpu_pct = pct;
            continue;
        }
        if (*cnt >= max_n) continue;
        memset(&out[*cnt], 0, sizeof(out[*cnt]));
        out[*cnt].pid = pid;
        out[*cnt].gpu_pct = pct;
        out[*cnt].vram_bytes = vb;
        out[*cnt].type = ptype;
        mon_proc_name(pid, out[*cnt].name, sizeof(out[*cnt].name));
        (*cnt)++;
    }
}

unsigned mon_list_procs_dev(int dev_idx, gm_mon_proc_t *out, unsigned max_n)
{
    unsigned d = (dev_idx >= 0 && (unsigned)dev_idx < g_nvml_ndevs)
        ? (unsigned)dev_idx : 0u;
    nvml_dev_t dev = NULL;
    nvml_procs_f cfn = NULL, gfn = NULL;
    nvml_putil_f ufn = NULL;
    nvml_proc_t *c_arr = NULL, *g_arr = NULL;
    nvml_putil_t u_arr[128];
    unsigned cn = 0, gn = 0, cnt = 0;
    unsigned int un = 128;
    int got_util = 0;

    if (!out || max_n == 0 || !g_mon_cs_init) return 0;
    EnterCriticalSection(&g_mon_cs);
    if (g_nvml && g_nvml_ndevs > 0) {
        dev = g_nvml_devs[d];
        cfn = p_nvmlCProcs;
        gfn = p_nvmlGProcs;
        ufn = p_nvmlPUtil;
    }
    LeaveCriticalSection(&g_mon_cs);
    if (!dev) return 0;

    if (ufn && ufn(dev, u_arr, &un, 0ULL) == NVML_SUCCESS && un <= 128u) {
        got_util = 1;
    } else {
        un = 0;
    }
    c_arr = mon_query_procs(cfn, dev, &cn);
    g_arr = mon_query_procs(gfn, dev, &gn);
    if (c_arr) {
        mon_merge_procs(out, &cnt, max_n, c_arr, cn, 'C', u_arr, un, got_util);
    }
    if (g_arr) {
        mon_merge_procs(out, &cnt, max_n, g_arr, gn, 'G', u_arr, un, got_util);
    }
    free(c_arr);
    free(g_arr);
    return cnt;
}

unsigned mon_list_procs(gm_mon_proc_t *out, unsigned max_n)
{
    return mon_list_procs_dev(0, out, max_n);
}

void mon_get_snap_dev(int dev_idx, gm_mon_snap_t *out)
{
    unsigned d = (dev_idx >= 0 && (unsigned)dev_idx < g_nvml_ndevs)
        ? (unsigned)dev_idx : 0u;
    if (!out) return;
    if (!g_mon_cs_init || g_nvml_ndevs == 0) {
        memset(out, 0, sizeof(*out));
        return;
    }
    EnterCriticalSection(&g_mon_cs);
    *out = g_snaps[d];
    LeaveCriticalSection(&g_mon_cs);
}

void mon_get_snap(gm_mon_snap_t *out)
{
    mon_get_snap_dev(0, out);
}

uint32_t mon_get_util_dev(int dev_idx)
{
    gm_mon_snap_t s;
    mon_get_snap_dev(dev_idx, &s);
    if (!s.avail || !s.valid) return 0u;
    return s.gpu_util;
}

uint32_t mon_get_util(void)
{
    return mon_get_util_dev(0);
}

int mon_chk_exec_dev(int dev_idx)
{
    gm_mon_snap_t s;
    int over_t = 0, over_u = 0, log_t = 0, log_u = 0;
    mon_get_snap_dev(dev_idx, &s);
    if (!s.avail || !s.valid) return GM_OK;

    if (g_mon_cfg.max_temp > 0 && s.temp_c > g_mon_cfg.max_temp) over_t = 1;
    if (g_mon_cfg.max_gpu_util > 0 && s.gpu_util > g_mon_cfg.max_gpu_util) {
        over_u = 1;
    }

    EnterCriticalSection(&g_mon_cs);
    if (over_t) {
        if (!g_trip_temp) { g_trip_temp = 1; log_t = 1; }
    } else {
        g_trip_temp = 0;
    }
    if (over_u) {
        if (!g_trip_util) { g_trip_util = 1; log_u = 1; }
    } else {
        g_trip_util = 0;
    }
    LeaveCriticalSection(&g_mon_cs);

    if (log_t) {
        log_msg(LOG_ERR, "mon: dev=%d thermal trip temp=%uC > max_temp=%uC\n",
                dev_idx, s.temp_c, g_mon_cfg.max_temp);
    }
    if (log_u) {
        log_msg(LOG_ERR, "mon: dev=%d gpu_util trip util=%u%% > max_gpu_util=%u%%\n",
                dev_idx, s.gpu_util, g_mon_cfg.max_gpu_util);
    }
    if (over_t || over_u) return GM_ERR_QUOTA;
    return GM_OK;
}

int mon_chk_exec(void)
{
    return mon_chk_exec_dev(0);
}

int mon_chk_vram_dev(int dev_idx, uint64_t bytes)
{
    gm_mon_snap_t s;
    int over = 0, do_log = 0;
    if (g_mon_cfg.max_vram == 0) return GM_OK;
    mon_get_snap_dev(dev_idx, &s);
    if (!s.avail || !s.valid) return GM_OK;

    if (bytes > g_mon_cfg.max_vram ||
        s.vram_used > g_mon_cfg.max_vram - bytes) {
        over = 1;
    }
    EnterCriticalSection(&g_mon_cs);
    if (over) {
        if (!g_trip_vram) { g_trip_vram = 1; do_log = 1; }
    } else {
        g_trip_vram = 0;
    }
    LeaveCriticalSection(&g_mon_cs);

    if (do_log) {
        log_msg(LOG_ERR,
                "mon: dev=%d vram quota used=%.1f MiB + req=%.1f MiB > max_vram=%.1f MiB\n",
                dev_idx,
                (double)s.vram_used / 1048576.0,
                (double)bytes / 1048576.0,
                (double)g_mon_cfg.max_vram / 1048576.0);
    }
    return over ? GM_ERR_QUOTA : GM_OK;
}

int mon_chk_vram(uint64_t bytes)
{
    return mon_chk_vram_dev(0, bytes);
}
