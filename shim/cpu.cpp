/* GM_CPU=1 backend: torch.cuda without server. Device memory is real
 * 64B-aligned host memory, identity-mapped (CUdeviceptr IS the pointer),
 * so copies are memcpy and matmuls dereference directly. cublas/cublasLt
 * entry points are hooked in-process to CPU sgemm; real Lt never runs. */
#define _WIN32_WINNT 0x0A00
#include "cpu.h"
#include "cpu_gemm.h"
#include "../proto/nvfwd.h"
#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#include <psapi.h>
#else
#include "linux_compat.h" // Win32 names mapped onto POSIX; see file header
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>

#define GM_NOTSUP 801

// Log paths: env override, else platform temp dir.
static const char *gm_temp_path(const char *name, const char *fn) {
#ifdef _WIN32
    static char bufs[2][MAX_PATH];
    static int n = 0;
    char *buf = bufs[n & 1];
    DWORD r, tn;
    n++;
    r = GetEnvironmentVariableA(name, buf, sizeof bufs[0]);
    if (r > 0 && r < (DWORD)sizeof bufs[0]) return buf;
    tn = GetTempPathA(sizeof bufs[0], buf);
    if (tn > 0 && tn < (DWORD)sizeof bufs[0]) {
        int wn = snprintf(buf + tn, sizeof bufs[0] - tn, "%s", fn);
        if (wn >= 0 && (size_t)wn < sizeof bufs[0] - tn)
            return buf;
    }
    return fn;
#else
    const char *e = getenv(name);
    static char lbufs[2][256];
    static int ln = 0;
    char *lb;
    if (e && *e) return e;
    lb = lbufs[ln & 1];
    ln++;
    snprintf(lb, sizeof lbufs[0], "/tmp/%s", fn);
    return lb;
#endif
}
static const char *gm_perf_log_path(void) {
    return gm_temp_path("GM_CPU_PERF_LOG", "gm_cpu_perf.log");
}
static const char *gm_trace_log_path(void) {
    return gm_temp_path("GM_CPU_TRACE_LOG", "gm_cpu_trace.log");
}

/* ---- env (cached at first use) ---- */
static int env1(const char *n) {
    char v[16];
    DWORD r = GetEnvironmentVariableA(n, v, sizeof v);
    return r == 1 && v[0] == '1';
}
static long envlong(const char *n, long dflt) {
    char v[32];
    DWORD r = GetEnvironmentVariableA(n, v, sizeof v);
    if (r == 0 || r >= (DWORD)sizeof v) return dflt;
    return atol(v);
}
int gm_cpu_on(void) {
    static LONG c = -1;
    if (c < 0) InterlockedCompareExchange(&c, env1("GM_CPU") ? 1 : 0, -1);
    return (int)c;
}
/* GPU-mode BLAS bypass: intercept cublas(Lt) matmuls in-process and run
 * them on CPU with D2H/H2D roundtrips. Real Lt needs g2s1 synthesis that
 * AVs on this cublasLt build; this is correct-first, fast-later.
 * Default ON; GM_GPU_BLAS=0 restores real-Lt (RE use, expect AV). */
int gm_gpu_blas_on(void) {
    static LONG c = -1;
    char v[16];
    DWORD r;
    if (c >= 0) return (int)c;
    r = GetEnvironmentVariableA("GM_GPU_BLAS", v, sizeof v);
    InterlockedCompareExchange(&c, (r == 1 && v[0] == '0') ? 0 : 1, -1);
    return (int)c;
}
static int cpu_perf(void) {
    static LONG c = -1;
    if (c < 0)
        InterlockedCompareExchange(&c, env1("GM_CPU_PERF") ? 1 : 0, -1);
    return (int)c;
}
static int cpu_threads(void) {
    static LONG c = -1;
    if (c < 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        long t = envlong("GM_CPU_THREADS", (long)si.dwNumberOfProcessors);
        if (t < 1) t = 1;
        if (t > 32) t = 32;
        InterlockedCompareExchange(&c, t, -1);
    }
    return (int)c;
}
static size_t cpu_poolcap(void) {
    static LONG c = -1;
    if (c < 0) {
        long mb = envlong("GM_CPU_POOL_MB", 512);
        if (mb < 64) mb = 64;
        InterlockedCompareExchange(&c, mb, -1);
    }
    return (size_t)c * 1048576u;
}

/* ---- lock + logging ---- */
static CRITICAL_SECTION mtx;
static INIT_ONCE mtx_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK mtx_cb(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o;
    (void)p;
    (void)c;
    InitializeCriticalSection(&mtx);
    return TRUE;
}
static void lock(void) {
    InitOnceExecuteOnce(&mtx_once, mtx_cb, NULL, NULL);
    EnterCriticalSection(&mtx);
}
static void unlock(void) { LeaveCriticalSection(&mtx); }

static void perflog(const char *fmt, ...) {
    char b[256];
    va_list ap;
    FILE *f;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    f = fopen(gm_perf_log_path(), "a");
    if (f) {
        fputs(b, f);
        fclose(f);
    }
}
/* GM_CPU_TRACE=1: entry/exit on every gated op that can block (locks,
 * loops, syscalls). Inline canned gates cannot hang; these can. */
static int cpu_trace_on(void) {
    static LONG c = -1;
    if (c < 0) InterlockedCompareExchange(&c, env1("GM_CPU_TRACE") ? 1 : 0, -1);
    return (int)c;
}
void gm_cpu_trace(const char *fmt, ...) {
    char b[256];
    va_list ap;
    FILE *f;
    if (!cpu_trace_on()) return;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    f = fopen(gm_trace_log_path(), "a");
    if (f) {
        fputs(b, f);
        fclose(f);
    }
}
void gm_cpu_note(void) {
    static LONG done = 0;
    if (InterlockedExchange(&done, 1)) return;
    perflog("cpu backend on threads=%d poolmb=%u fma=%d\n", cpu_threads(),
            (unsigned)(cpu_poolcap() >> 20), gm_has_fma());
}

/* ---- fake handles (streams, events, modules, libs) ---- */
static volatile LONG64 seq = 0x6d6978000000000LL;
int gm_cpu_fake(void **p) {
    if (!p) return GM_NOTSUP;
    *p = (void *)(uintptr_t)InterlockedIncrement64(&seq);
    return 0;
}

/* ---- memory: identity-mapped + size-class freelist ----
 * Block: raw=_aligned_malloc(n+64,64); ptr=raw+64; header at raw.
 * Free revalidates via magic; memcpy validates ranges via VirtualQuery
 * (interior pointers from tensor views must also work). */
#define GMCH_MAGIC 0x474d435548314745ULL
#define GMCH_CACHED 0x474d434348314745ULL
typedef struct gmch {
    uint64_t mg;
    size_t size;
    struct gmch *next;
} gmch_t;
#define GMCH_NCLS 18 /* 1KB..64MB pow2 */
static gmch_t *free_list[GMCH_NCLS];
static size_t live_bytes, cached_bytes;

static int size_cls(size_t n) {
    size_t s = 1024;
    int c = 0;
    while (s < n && c < GMCH_NCLS - 1) {
        s <<= 1;
        c++;
    }
    return c;
}
int gm_cpu_alloc(unsigned long long *out, size_t n) {
    gmch_t *h = NULL;
    if (!out || n == 0) return GM_NOTSUP;
    gm_cpu_trace("alloc n=%llu\n", (unsigned long long)n);
    gm_cpu_hooks_try();
    lock();
    {
        int c = size_cls(n);
        if (free_list[c] && free_list[c]->size >= n) {
            h = free_list[c];
            free_list[c] = h->next;
            cached_bytes -= h->size;
            h->mg = GMCH_MAGIC;
            live_bytes += h->size;
        }
    }
    if (!h) {
        if (live_bytes + n > cpu_poolcap()) {
            unlock();
            return GM_NOTSUP;
        }
        void *raw = _aligned_malloc(n + 64, 64);
        if (!raw) {
            unlock();
            return GM_NOTSUP;
        }
        h = (gmch_t *)raw;
        h->mg = GMCH_MAGIC;
        h->size = n;
        live_bytes += n;
    }
    unlock();
    *out = (unsigned long long)(uintptr_t)((char *)h + 64);
    gm_cpu_trace("alloc ok n=%llu\n", (unsigned long long)n);
    return 0;
}
/* Readable+committed range check (no faults, no SEH). */
static int readable_range(const void *p, size_t n) {
    MEMORY_BASIC_INFORMATION mi;
    uintptr_t a = (uintptr_t)p, e = a + n;
    DWORD pr;
    if (!p || n == 0 || e < a) return 0;
    if (!VirtualQuery((LPCVOID)a, &mi, sizeof mi)) return 0;
    if (mi.State != MEM_COMMIT) return 0;
    pr = mi.Protect & 0xFF;
    if (pr == PAGE_NOACCESS || (mi.Protect & PAGE_GUARD)) return 0;
    return (uintptr_t)mi.BaseAddress + mi.RegionSize >= e;
}
int gm_cpu_free(unsigned long long p) {
    gmch_t *h;
    if (!p) return GM_NOTSUP;
    if (p < 64) return GM_NOTSUP;
    gm_cpu_trace("free p=%llx\n", p);
    h = (gmch_t *)(uintptr_t)(p - 64);
    if (!readable_range(h, sizeof(*h))) return GM_NOTSUP;
    if (h->mg != GMCH_MAGIC) return GM_NOTSUP; /* cached/dbl-free/foreign */
    h->mg = GMCH_CACHED;
    lock();
    live_bytes -= h->size < live_bytes ? h->size : live_bytes;
    {
        int c = size_cls(h->size);
        if (h->size <= (64u << 20) && cached_bytes < (256u << 20)) {
            h->next = free_list[c];
            free_list[c] = h;
            cached_bytes += h->size;
            unlock();
            gm_cpu_trace("free ok cached\n");
            return 0;
        }
    }
    unlock();
    h->mg = 0;
    _aligned_free(h);
    gm_cpu_trace("free ok\n");
    return 0;
}
/* Writable+committed range check (SEH-free, no faults). */
static int valid_range(const void *p, size_t n, int wr) {
    MEMORY_BASIC_INFORMATION mi;
    uintptr_t a = (uintptr_t)p, e = a + n;
    if (!p || n == 0 || e < a) return 0;
    while (a < e) {
        DWORD pr;
        if (!VirtualQuery((LPCVOID)a, &mi, sizeof mi)) return 0;
        if (mi.State != MEM_COMMIT) return 0;
        pr = mi.Protect & 0xFF;
        if (pr == PAGE_NOACCESS || (mi.Protect & PAGE_GUARD)) return 0;
        if (wr &&
            pr != PAGE_READWRITE && pr != PAGE_WRITECOPY &&
            pr != PAGE_EXECUTE_READWRITE && pr != PAGE_EXECUTE_WRITECOPY)
            return 0;
        a = (uintptr_t)mi.BaseAddress + mi.RegionSize;
    }
    return 1;
}
int gm_cpu_h2d(unsigned long long d, const void *s, size_t n) {
    if (!s || n == 0) return GM_NOTSUP;
    gm_cpu_trace("h2d n=%llu\n", (unsigned long long)n);
    if (!valid_range((void *)(uintptr_t)d, n, 1)) return GM_NOTSUP;
    memcpy((void *)(uintptr_t)d, s, n);
    return 0;
}
int gm_cpu_d2h(void *d, unsigned long long s, size_t n) {
    if (!d || n == 0) return GM_NOTSUP;
    if (!valid_range((void *)(uintptr_t)s, n, 0)) return GM_NOTSUP;
    memcpy(d, (void *)(uintptr_t)s, n);
    return 0;
}
int gm_cpu_d2d(unsigned long long d, unsigned long long s, size_t n) {
    if (n == 0) return GM_NOTSUP;
    if (!valid_range((void *)(uintptr_t)s, n, 0)) return GM_NOTSUP;
    if (!valid_range((void *)(uintptr_t)d, n, 1)) return GM_NOTSUP;
    memmove((void *)(uintptr_t)d, (void *)(uintptr_t)s, n);
    return 0;
}
int gm_cpu_memset(unsigned long long d, unsigned v, size_t n, int w) {
    void *p = (void *)(uintptr_t)d;
    size_t nb = n * (size_t)w;
    size_t i;
    gm_cpu_trace("memset n=%llu w=%d\n", (unsigned long long)n, w);
    if (n == 0 || (w != 1 && w != 4)) return GM_NOTSUP;
    if (!valid_range(p, nb, 1)) return GM_NOTSUP;
    if (w == 1) {
        memset(p, v & 0xFF, n);
        return 0;
    }
    {
        uint32_t *q = (uint32_t *)p;
        /* 64-wide unrolled word fill */
        for (i = 0; i + 64 <= n; i += 64) {
            int k;
            for (k = 0; k < 64; k++) q[i + k] = v;
        }
        for (; i < n; i++) q[i] = v;
    }
    return 0;
}
int gm_cpu_meminfo(size_t *fr, size_t *tot) {
    size_t cap = cpu_poolcap(), live;
    gm_cpu_trace("meminfo\n");
    lock();
    live = live_bytes;
    unlock();
    if (tot) *tot = cap;
    if (fr) *fr = cap > live ? cap - live : 0;
    return 0;
}

/* ---- device/canned ---- */
int gm_cpu_attr(int *pi, int attr) {
    int v = 0;
    if (!pi) return GM_NOTSUP;
    switch (attr) {
    case 1: v = 1024; break; /* MAX_THREADS_PER_BLOCK */
    case 2: v = 1024; break;
    case 3: v = 1024; break;
    case 4: v = 64; break;
    case 5: v = 2147483647; break;
    case 6: v = 65535; break;
    case 7: v = 65535; break;
    case 8: v = 49152; break;
    case 9: v = 65536; break;
    case 10: v = 32; break; /* WARP_SIZE */
    case 11: v = 2147483647; break;
    case 12: v = 65536; break;
    case 13: v = 1560000; break; /* CLOCK_RATE kHz */
    case 14: v = 512; break;
    case 15: v = 1; break; /* GPU_OVERLAP */
    case 16: v = 14; break; /* SM_COUNT (1650) */
    case 17: v = 1; break; /* EXEC_TIMEOUT (WDDM) */
    case 18: v = 0; break;
    case 19: v = 1; break; /* CAN_MAP_HOST */
    case 20: v = 0; break;
    case 21: v = 131072; break;
    case 22: v = 131072; break;
    case 23: v = 65536; break;
    case 24: v = 16384; break;
    case 25: v = 16384; break;
    case 26: v = 16384; break;
    case 34: v = 512; break;
    case 36: v = 0; break;
    case 37: v = 1; break; /* PCI_BUS_ID */
    case 38: v = 0; break;
    case 39: v = 0; break;
    case 49: v = 65536; break;
    case 62: v = 32; break;
    case 68: v = 1; break; /* STREAM_PRIO_SUPPORTED */
    case 69: v = 1; break;
    case 70: v = 1; break;
    case 71: v = 1024; break;
    case 72: v = 16; break;
    case 75: v = 7; break; /* CC_MAJOR */
    case 76: v = 5; break; /* CC_MINOR */
    case 78: v = 1; break; /* MANAGED_MEM */
    case 86: v = 49152; break;
    default: v = 0; break; /* unknown -> 0 steers cudart to legacy paths */
    }
    *pi = v;
    return 0;
}
int gm_cpu_name(char *n, int len) {
    const char *s = "GPU-MIXER CPU";
    size_t k;
    if (!n || len <= 0) return GM_NOTSUP;
    k = strlen(s) + 1;
    if (k > (size_t)len) k = (size_t)len;
    memcpy(n, s, k);
    n[len - 1] = 0;
    return 0;
}
int gm_cpu_cc(int *maj, int *min) {
    if (!maj || !min) return GM_NOTSUP;
    *maj = 7;
    *min = 5;
    return 0;
}
int gm_cpu_uuid(void *id) {
    static const uint8_t u[16] = {0xc6, 0x93, 0x33, 0x6e, 0x11, 0x21, 0xdf,
                                  0x11, 0xa8, 0xc3, 0x68, 0xf3, 0x55, 0xd8,
                                  0x95, 0x93};
    if (!id) return GM_NOTSUP;
    memcpy(id, u, 16);
    return 0;
}
int gm_cpu_luid(void *id, unsigned *mask) {
    static const char l[8] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                              (char)0x88};
    if (id) memcpy(id, l, 8);
    if (mask) *mask = 1;
    return 0;
}
int gm_cpu_pci(char *id, int len) {
    const char *s = "0000:01:00.0";
    int n;
    if (!id || len < (int)strlen(s) + 1) return GM_NOTSUP;
    n = snprintf(id, (size_t)len, "%s", s);
    return (n >= 0 && n < len) ? 0 : GM_NOTSUP;
}
int gm_cpu_bypci(int *dev, const char *id) {
    if (!dev || !id) return GM_NOTSUP;
    if (!strstr(id, "01:00")) return GM_NOTSUP;
    *dev = 0;
    return 0;
}
int gm_cpu_pdev(int *dev) {
    if (!dev) return GM_NOTSUP;
    *dev = 0;
    return 0;
}
int gm_cpu_func_attr(int *pi, int attr) {
    int v = 0;
    if (!pi) return GM_NOTSUP;
    switch (attr) {
    case 0: v = 1024; break;
    case 4: v = 32; break;
    case 5: v = 80; break;
    case 6: v = 75; break;
    default: v = 0; break;
    }
    *pi = v;
    return 0;
}
int gm_cpu_prio_range(int *lo, int *hi) {
    if (lo) *lo = 0;
    if (hi) *hi = 0;
    return 0;
}
int gm_cpu_prio_get(int *p) {
    if (!p) return GM_NOTSUP;
    *p = 0;
    return 0;
}
int gm_cpu_evt_ms(float *ms) {
    if (!ms) return GM_NOTSUP;
    *ms = 0.0f;
    return 0;
}
/* CU_POINTER_ATTRIBUTE_*: CONTEXT=1, MEMORY_TYPE=2, DEVICE_POINTER=3,
 * HOST_POINTER=4. Identity map: host==device. */
extern unsigned long long gm_cpu_ctx_fake;
int gm_cpu_ptr_attr(void *data, int attr, unsigned long long ptr) {
    if (!data) return GM_NOTSUP;
    switch (attr) {
    case 1: *(void **)data = (void *)(uintptr_t)gm_cpu_ctx_fake; break;
    case 2: *(int *)data = 2; break;
    case 3:
    case 4: *(void **)data = (void *)(uintptr_t)ptr; break;
    default: return GM_NOTSUP;
    }
    return 0;
}
int gm_cpu_pool_get(void *value) {
    if (!value) return GM_NOTSUP;
    *(uint64_t *)value = 0;
    return 0;
}
static HMODULE g_blas_mod[2];
static volatile LONG g_blas_probed[2];
static int g_blas_ver[2];
static int g_blas_prop[2][3];

#ifdef _WIN32
static int ci_has_pfx(const char *s, const char *p) {
    for (; *p; s++, p++) {
        char a = *s, b = *p;
        if (a >= 'A' && a <= 'Z') a += 32;
        if (b >= 'A' && b <= 'Z') b += 32;
        if (a != b) return 0;
    }
    return 1;
}
static int ci_has_sfx(const char *s, const char *x) {
    size_t ls = strlen(s), lx = strlen(x);
    if (ls < lx) return 0;
    return ci_has_pfx(s + ls - lx, x);
}
#endif
static const char *path_base(const char *p) {
    const char *s = p;
    for (; *p; p++)
        if (*p == '/' || *p == '\\') s = p + 1;
    return s;
}
#ifdef _WIN32
static int blas_mod_match(const char *path, int want_lt) {
    const char *b = path_base(path);
    if (want_lt) return ci_has_pfx(b, "cublaslt") && ci_has_sfx(b, ".dll");
    return ci_has_pfx(b, "cublas") && !ci_has_pfx(b, "cublaslt") &&
           ci_has_sfx(b, ".dll");
}
#endif
void *gm_find_blas_mod(int want_lt) {
    int idx = want_lt ? 1 : 0;
    HMODULE cached, found = NULL;
#ifdef _WIN32
    cached = (HMODULE)InterlockedCompareExchangePointer(
        (PVOID *)&g_blas_mod[idx], NULL, NULL);
#else
    cached = __atomic_load_n(&g_blas_mod[idx], __ATOMIC_ACQUIRE);
#endif
    if (cached) return (void *)cached;
#ifdef _WIN32
    {
        HMODULE stk[256], *mods = stk;
        DWORD need = 0, cnt, i;
        HANDLE proc = GetCurrentProcess();
        if (EnumProcessModules(proc, stk, (DWORD)sizeof(stk), &need)) {
            if (need > sizeof(stk)) {
                mods = (HMODULE *)malloc(need);
                if (!mods || !EnumProcessModules(proc, mods, need, &need)) {
                    free(mods);
                    mods = NULL;
                }
            }
            if (mods) {
                cnt = need / (DWORD)sizeof(HMODULE);
                for (i = 0; i < cnt; i++) {
                    char path[MAX_PATH];
                    DWORD len = GetModuleFileNameA(mods[i], path, MAX_PATH);
                    if (len > 0 && len < MAX_PATH &&
                        blas_mod_match(path, want_lt)) {
                        found = mods[i];
                        break;
                    }
                }
            }
            if (mods != stk) free(mods);
        }
    }
#else
    found = gm_dl_find_prefix(want_lt ? "libcublasLt.so" : "libcublas.so");
#endif
    if (!found) return NULL;
#ifdef _WIN32
    InterlockedCompareExchangePointer((PVOID *)&g_blas_mod[idx], found, NULL);
#else
    __atomic_store_n(&g_blas_mod[idx], found, __ATOMIC_RELEASE);
#endif
    return (void *)found;
}
static int blas_name_maj(HMODULE h) {
    char path[512];
    const char *b, *p;
    int v = 0;
    if (!h || !GetModuleFileNameA(h, path, sizeof(path))) return 0;
    b = path_base(path);
#ifdef _WIN32
    p = strrchr(b, '_');
    if (!p) return 0;
    p++;
#else
    p = strstr(b, ".so.");
    if (!p) return 0;
    p += 4;
#endif
    while (*p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        if (v > 999) return 0;
        p++;
    }
    return v;
}
static int cpu_LtGetProperty(int type, int *val);
static int cpu_cbGetProperty(int type, int *val);
static int cpu_cbGetVersion(void *h, int *ver);
static void blas_probe(int want_lt, HMODULE h) {
    int idx = want_lt ? 1 : 0;
    int maj = 0, min = 0, pat = 0, ver = 0;
    typedef int (*prop_fn_t)(int, int *);
    typedef size_t (*ltver_fn_t)(void);
    typedef int (*cbver_fn_t)(void *, int *);
    if (InterlockedCompareExchange(&g_blas_probed[idx], 0, 0)) return;
    if (!h) h = (HMODULE)gm_find_blas_mod(want_lt);
    if (h) {
        prop_fn_t pf = (prop_fn_t)(uintptr_t)GetProcAddress(
            h, want_lt ? "cublasLtGetProperty" : "cublasGetProperty");
        void *self_pf = want_lt ? (void *)cpu_LtGetProperty
                                : (void *)cpu_cbGetProperty;
        if (pf && (void *)pf != self_pf) {
            int t0 = 0, t1 = 0, t2 = 0;
            if (pf(0, &t0) == 0 && t0 > 0) maj = t0;
            if (pf(1, &t1) == 0 && t1 >= 0) min = t1;
            if (pf(2, &t2) == 0 && t2 >= 0) pat = t2;
        }
        if (want_lt) {
            ltver_fn_t vf =
                (ltver_fn_t)(uintptr_t)GetProcAddress(h, "cublasLtGetVersion");
            if (vf) {
                size_t r = vf();
                if (r >= 1000 && r < 100000) ver = (int)r;
            }
        } else {
            cbver_fn_t vf =
                (cbver_fn_t)(uintptr_t)GetProcAddress(h, "cublasGetVersion_v2");
            if (vf && (void *)vf != (void *)cpu_cbGetVersion) {
                int cv = 0;
                if (vf(NULL, &cv) == 0 && cv >= 1000 && cv < 100000) ver = cv;
            }
        }
        if (maj <= 0) maj = blas_name_maj(h);
    }
    if (maj <= 0) {
        int dv = gm_cap_driver_ver();
        if (dv >= 1000) {
            maj = dv / 1000;
            min = (dv % 1000) / 10;
        }
    }
    if (maj <= 0) {
        maj = 12;
        min = 0;
        pat = 0;
    }
    if (ver <= 0) ver = maj * 1000 + min * 100 + pat;
    g_blas_prop[idx][0] = maj;
    g_blas_prop[idx][1] = min;
    g_blas_prop[idx][2] = pat;
    g_blas_ver[idx] = ver;
    if (h) InterlockedExchange(&g_blas_probed[idx], 1);
}
static int blas_ver(int want_lt) {
    int idx = want_lt ? 1 : 0;
    blas_probe(want_lt, NULL);
    return g_blas_ver[idx] > 0 ? g_blas_ver[idx] : 12000;
}
static int blas_prop(int want_lt, int type) {
    int idx = want_lt ? 1 : 0;
    blas_probe(want_lt, NULL);
    if (type < 0 || type > 2) return 0;
    return g_blas_prop[idx][type];
}

int gm_cpu_apiver(unsigned *v) {
    if (!v) return GM_NOTSUP;
    *v = (unsigned)blas_ver(0);
    return 0;
}
int gm_cpu_occ(int *n) {
    if (!n) return GM_NOTSUP;
    *n = 16;
    return 0;
}
int gm_cpu_launch_note(void) {
    static LONG once = 0;
    if (!InterlockedExchange(&once, 1))
        perflog("note: kernel launch unsupported in cpu mode (801)\n");
    return GM_NOTSUP;
}
unsigned long long gm_cpu_ctx_fake = 0x6d69786370750011ULL;

/* ---- sgemm dispatch ---- */
typedef void (*cblas_sgemm_fn)(int, int, int, int, int, int, float,
                               const float *, int, const float *, int, float,
                               float *, int);
static cblas_sgemm_fn blas_fn = NULL;
static LONG blas_try = 0;
static void blas_init(void) {
    static const char *mods[] = {"mkl_rt.2.dll", "mkl_rt.dll",
                                 "libopenblas.dll"};
    unsigned i;
    if (InterlockedExchange(&blas_try, 1)) return;
    for (i = 0; i < sizeof(mods) / sizeof(mods[0]); i++) {
        HMODULE h = GetModuleHandleA(mods[i]);
        if (!h) continue;
        blas_fn = (cblas_sgemm_fn)(uintptr_t)GetProcAddress(h, "cblas_sgemm");
        if (blas_fn) {
            perflog("blas: using %s cblas_sgemm\n", mods[i]);
            /* warm: pay MKL first-call cost now, not on first matmul */
            {
                float a = 1, b = 1, c = 0;
                blas_fn(101, 111, 111, 1, 1, 1, 1.0f, &a, 1, &b, 1, 0.0f,
                        &c, 1);
            }
            return;
        }
    }
}

typedef struct {
    volatile LONG next;
    int N, K, r1;
    gm_rmat A;
    const float *Bp;
    float *C;
    int ldc;
    float alpha, beta;
    int fma;
} gm_job_t;

#ifdef _WIN32
static VOID CALLBACK gm_wcb(PTP_CALLBACK_INSTANCE inst, PVOID ctx,
                            PTP_WORK work) {
    gm_job_t *j = (gm_job_t *)ctx;
    (void)inst;
    (void)work;
    for (;;) {
        LONG r0 = InterlockedExchangeAdd(&j->next, 16);
        LONG r1;
        if (r0 >= j->r1) break;
        r1 = r0 + 16 < j->r1 ? r0 + 16 : j->r1;
        if (j->fma)
            gm_kernel_fma(j->N, j->K, j->A, j->Bp, j->C, j->ldc, j->alpha,
                          j->beta, r0, r1);
        else
            gm_kernel_ref(j->N, j->K, j->A, j->Bp, j->C, j->ldc, j->alpha,
                          j->beta, r0, r1);
    }
}

static PTP_POOL tpool = NULL;
static TP_CALLBACK_ENVIRON tpcbe;
static LONG tpool_init = 0;
static void pool_init(void) {
    if (InterlockedExchange(&tpool_init, 1)) return;
    InitializeThreadpoolEnvironment(&tpcbe);
    tpool = CreateThreadpool(NULL);
    if (tpool) {
        int t = cpu_threads();
        SetThreadpoolThreadMaximum(tpool, (DWORD)t);
        SetThreadpoolThreadMinimum(tpool, (DWORD)t); /* warm threads now */
        SetThreadpoolCallbackPool(&tpcbe, tpool);
    }
}
#else
/* Linux: spawn-join per call, no persistent pool. Spawn ~10us, negligible
 * next to GEMM time; keeps behavior identical without a pool manager. */
static void *gm_wthr(void *ctx) {
    gm_job_t *j = (gm_job_t *)ctx;
    for (;;) {
        LONG r0 = InterlockedExchangeAdd(&j->next, 16);
        LONG r1;
        if (r0 >= j->r1) break;
        r1 = r0 + 16 < j->r1 ? r0 + 16 : j->r1;
        if (j->fma)
            gm_kernel_fma(j->N, j->K, j->A, j->Bp, j->C, j->ldc, j->alpha,
                          j->beta, r0, r1);
        else
            gm_kernel_ref(j->N, j->K, j->A, j->Bp, j->C, j->ldc, j->alpha,
                          j->beta, r0, r1);
    }
    return NULL;
}
#endif

/* Row-major-C run, threaded when worthwhile. */
static void run_rows(int M, int N, int K, gm_rmat A, const float *Bp,
                     float *C, int ldc, float alpha, float beta, int fma) {
    int t = cpu_threads();
    if (t < 2 || M < 64 || (long)M * N < 4096L) {
        if (fma)
            gm_kernel_fma(N, K, A, Bp, C, ldc, alpha, beta, 0, M);
        else
            gm_kernel_ref(N, K, A, Bp, C, ldc, alpha, beta, 0, M);
        return;
    }
#ifdef _WIN32
    pool_init();
    if (!tpool) {
        if (fma)
            gm_kernel_fma(N, K, A, Bp, C, ldc, alpha, beta, 0, M);
        else
            gm_kernel_ref(N, K, A, Bp, C, ldc, alpha, beta, 0, M);
        return;
    }
    {
        gm_job_t j;
        PTP_WORK w;
        int q;
        j.next = 0;
        j.N = N;
        j.K = K;
        j.r1 = M;
        j.A = A;
        j.Bp = Bp;
        j.C = C;
        j.ldc = ldc;
        j.alpha = alpha;
        j.beta = beta;
        j.fma = fma;
        w = CreateThreadpoolWork(gm_wcb, &j, &tpcbe);
        if (!w) {
            if (fma)
                gm_kernel_fma(N, K, A, Bp, C, ldc, alpha, beta, 0, M);
            else
                gm_kernel_ref(N, K, A, Bp, C, ldc, alpha, beta, 0, M);
            return;
        }
        for (q = 0; q < t; q++) SubmitThreadpoolWork(w);
        WaitForThreadpoolWorkCallbacks(w, FALSE);
        CloseThreadpoolWork(w);
    }
#else
    {
        gm_job_t j;
        pthread_t th[64];
        int t2 = t > 64 ? 64 : t, q, k;
        j.next = 0;
        j.N = N;
        j.K = K;
        j.r1 = M;
        j.A = A;
        j.Bp = Bp;
        j.C = C;
        j.ldc = ldc;
        j.alpha = alpha;
        j.beta = beta;
        j.fma = fma;
        for (q = 0; q < t2; q++)
            if (pthread_create(&th[q], NULL, gm_wthr, &j)) break;
        for (k = 0; k < q; k++) pthread_join(th[k], NULL);
        if (q < t2) gm_wthr(&j); /* spawn failed: drain remainder inline */
    }
#endif
}

/* Full dispatch: any C strides. Returns 0 or 801. */
static int gm_sgemm(int M, int N, int K, gm_rmat A, gm_rmat B, const float *Cp,
                    int Crs, int Ccs, float alpha, float beta) {
    LARGE_INTEGER t0 = {}, t1, fr;
    int use_blas = 0, fma = 0, st = 0;
    float *Bp = NULL;
    if (M <= 0 || N <= 0) return 0;
    if (cpu_perf()) QueryPerformanceCounter(&t0);
    if (K <= 0 || alpha == 0.0f) {
        /* C = beta*C (+0): no pack, no threads */
        int i, j;
        float *C = (float *)Cp;
        if (beta == 0.0f) {
            if (Ccs == 1)
                for (i = 0; i < M; i++)
                    memset(C + (long)i * Crs, 0, (size_t)N * 4);
            else
                for (i = 0; i < M; i++)
                    for (j = 0; j < N; j++)
                        C[(long)i * Crs + (long)j * Ccs] = 0.0f;
        } else if (beta != 1.0f) {
            for (i = 0; i < M; i++)
                for (j = 0; j < N; j++)
                    C[(long)i * Crs + (long)j * Ccs] *= beta;
        }
        goto out;
    }
    blas_init();
    fma = gm_has_fma();
    if (Ccs == 1) {
        /* direct row-major */
        Bp = (float *)malloc((size_t)K * (size_t)N * 4);
        if (!Bp) {
            st = GM_NOTSUP;
            goto out;
        }
        gm_pack_b(K, N, B, Bp);
        use_blas =
            blas_fn && (A.cs == 1 || A.rs == 1) ? 1 : 0;
        if (use_blas) {
            int ta = A.cs == 1 ? 111 : 112;
            blas_fn(101, ta, 111, M, N, K, alpha, A.p,
                    A.cs == 1 ? A.rs : A.cs, Bp, N, beta, (float *)Cp, Crs);
        } else {
            run_rows(M, N, K, A, Bp, (float *)Cp, Crs, alpha, beta, fma);
        }
    } else if (Crs == 1) {
        /* col-major C: C^T = B^T * A^T computed row-major */
        gm_rmat At;
        At.p = A.p;
        At.rs = A.cs;
        At.cs = A.rs;
        Bp = (float *)malloc((size_t)K * (size_t)M * 4);
        if (!Bp) {
            st = GM_NOTSUP;
            goto out;
        }
        gm_pack_b(K, M, At, Bp);
        {
            gm_rmat Bt;
            Bt.p = B.p;
            Bt.rs = B.cs;
            Bt.cs = B.rs;
            use_blas = blas_fn && (Bt.cs == 1 || Bt.rs == 1) ? 1 : 0;
            if (use_blas) {
                int ta = Bt.cs == 1 ? 111 : 112;
                blas_fn(101, ta, 111, N, M, K, alpha, Bt.p,
                        Bt.cs == 1 ? Bt.rs : Bt.cs, Bp, M, beta, (float *)Cp,
                        Ccs);
            } else {
                run_rows(N, M, K, Bt, Bp, (float *)Cp, Ccs, alpha, beta,
                         fma);
            }
        }
    } else {
        /* strided C (submatrix view): temp + scatter */
        float *T = (float *)malloc((size_t)M * (size_t)N * 4);
        int i, j;
        if (!T) {
            st = GM_NOTSUP;
            goto out;
        }
        Bp = (float *)malloc((size_t)K * (size_t)N * 4);
        if (!Bp) {
            free(T);
            st = GM_NOTSUP;
            goto out;
        }
        gm_pack_b(K, N, B, Bp);
        if (fma)
            gm_kernel_fma(N, K, A, Bp, T, N, alpha, 0.0f, 0, M);
        else
            gm_kernel_ref(N, K, A, Bp, T, N, alpha, 0.0f, 0, M);
        {
            float *C = (float *)Cp;
            if (beta == 0.0f) {
                for (i = 0; i < M; i++)
                    for (j = 0; j < N; j++)
                        C[(long)i * Crs + (long)j * Ccs] = T[(long)i * N + j];
            } else {
                for (i = 0; i < M; i++)
                    for (j = 0; j < N; j++)
                        C[(long)i * Crs + (long)j * Ccs] =
                            T[(long)i * N + j] +
                            beta * C[(long)i * Crs + (long)j * Ccs];
            }
        }
        free(T);
    }
out:
    free(Bp);
    if (cpu_perf()) {
        double ms, gf;
        QueryPerformanceCounter(&t1);
        QueryPerformanceFrequency(&fr);
        ms = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 /
             (double)fr.QuadPart;
        gf = (2.0 * M * N * (K > 0 ? K : 1)) / (ms * 1e6 + 1e-9);
        perflog("sgemm M=%d N=%d K=%d ms=%.3f gflops=%.2f %s\n", M, N, K, ms,
                gf, use_blas ? "blas" : (fma ? "fma" : "ref"));
    }
    return st;
}

/* ---- inline-hook helper ---- */
#ifdef _WIN32
/* ---- eager hook install at DLL load (closes the retain/alloc trigger race) ----
 * Triggers on retain/alloc miss the window where torch loads cublas(Lt) and
 * creates real descriptors before the next trigger fires; the racing forward
 * then aborts in cpu_LtMatmul (lt-enter dp=0). LdrRegisterDllNotification
 * runs synchronously during LoadLibrary, so no Lt call can slip through. */
void gm_cpu_hooks_try(void); /* defined below; Ldr callback needs it */
typedef struct { unsigned short Length, MaximumLength; wchar_t *Buffer; } gm_unistr_t;
typedef void (NTAPI *gm_dllcb_t)(unsigned long, void *, gm_unistr_t *, void *);
typedef long (NTAPI *gm_ldrreg_t)(unsigned long, gm_dllcb_t, void *, void **);
static int w_ci_eq(wchar_t c, char a) {
    if (c >= L'A' && c <= L'Z') c += 32;
    return c == (wchar_t)(unsigned char)a;
}
static int gm_blas_dllmatch(gm_unistr_t *n) {
    const wchar_t *s, *end;
    const char *pfx = "cublas", *sfx = ".dll";
    int i;
    if (!n || !n->Buffer || n->Length < 20) return 0; /* >= "cublas.dll" */
    end = n->Buffer + n->Length / 2;
    s = end;
    while (s > n->Buffer && s[-1] != L'\\' && s[-1] != L'/') s--;
    if (end - s < 10) return 0;
    for (i = 0; pfx[i]; i++)
        if (!w_ci_eq(s[i], pfx[i])) return 0;
    for (i = 0; i < 4; i++)
        if (!w_ci_eq(end[-4 + i], sfx[i])) return 0;
    return 1;
}
static void NTAPI gm_dll_cb(unsigned long reason, void *reserved, gm_unistr_t *name, void *ctx) {
    (void)reserved; (void)ctx;
    if (reason != 1) return; /* LOADED */
    if (gm_blas_dllmatch(name)) gm_cpu_hooks_try();
}
static void gm_blas_watch(void) {
    static LONG armed = 0;
    HMODULE ntdll;
    gm_ldrreg_t reg;
    void *cookie = NULL;
    if (InterlockedOr(&armed, 1)) return;
    ntdll = GetModuleHandleA("ntdll.dll");
    reg = (gm_ldrreg_t)(void *)(ntdll ? GetProcAddress(ntdll, "LdrRegisterDllNotification") : NULL);
    if (reg && reg(0, gm_dll_cb, NULL, &cookie) == 0) { (void)cookie; return; }
    /* shortcut: no Ldr API (Win7-); retain/alloc triggers remain. Upgrade: poll in gm_forward. */
}
static void tramp_add(const char *name, uint8_t *p, void *dst);
static void patch_apply(uint8_t *p, void *dst);
static int hook_one(HMODULE h, const char *name, void *dst) {
    uint8_t *p;
    DWORD o, t;
    if (!h) return 0; /* not loaded yet: retry later */
    p = (uint8_t *)(uintptr_t)GetProcAddress(h, name);
    if (!p) return 2; /* no such export: fine */
    if (p[0] == 0x48 && p[1] == 0xB8) return 1; /* already hooked */
    if (!strcmp(name, "cublasLtMatmulDescGetAttribute") ||
        !strcmp(name, "cublasLtMatrixLayoutGetAttribute") ||
        !strcmp(name, "cublasLtMatmulDescDestroy") ||
        !strcmp(name, "cublasLtMatrixLayoutDestroy") ||
        !strcmp(name, "cublasLtMatmulDescSetAttribute") ||
        !strcmp(name, "cublasLtMatrixLayoutSetAttribute"))
        tramp_add(name, p, dst); /* real-call slot for foreign descs */
    if (!VirtualProtect(p, 12, PAGE_EXECUTE_READWRITE, &o)) return 0;
    patch_apply(p, dst);
    VirtualProtect(p, 12, o, &t);
    FlushInstructionCache(GetCurrentProcess(), p, 12);
    return 1;
}
/* ---- real-call behind our patch: unpatch/call/repatch ----
 * Only the two GetAttr fns need this (decode foreign Lt descriptors in
 * cpu_LtMatmul). Byte-copy trampolines are unsafe on x64 (12B splits
 * instructions); restoring the saved prologue around the call is exact.
 * Window runs the REAL fn: concurrent GetAttr on OUR fakes in that window
 * would misbehave, but BLAS here is effectively single-threaded. */
typedef struct {
    const char *name;
    uint8_t *addr;
    uint8_t ob[12];
    void *dst;
} tramp_t;
static tramp_t tramps[8];
static int ntramp = 0;
static void patch_apply(uint8_t *p, void *dst) {
    p[0] = 0x48;
    p[1] = 0xB8;
    memcpy(p + 2, &dst, 8);
    p[10] = 0xFF;
    p[11] = 0xE0; /* jmp rax */
}
static void tramp_add(const char *name, uint8_t *p, void *dst) {
    int i;
    for (i = 0; i < ntramp; i++)
        if (!strcmp(tramps[i].name, name)) return; /* slot kept */
    if (ntramp >= 8) return;
    tramps[ntramp].name = name;
    tramps[ntramp].addr = p;
    memcpy(tramps[ntramp].ob, p, 12);
    tramps[ntramp].dst = dst;
    ntramp++;
    perflog("tramp %s orig=%p b0=%02x%02x%02x%02x\n", name, p, p[0], p[1],
            p[2], p[3]);
}
typedef int (*ltget_t)(void *x, int attr, void *buf, size_t n, size_t *w);
typedef int (*ltset_t)(void *x, int attr, const void *buf, size_t n);
typedef int (*ltdel_t)(void *x);
/* unpatch fn `name`, call through it, repatch. Lock held across the window. */
static uint8_t *lt_unpatch(const char *name, DWORD *oprot) {
    uint8_t *p;
    int i;
    for (i = 0; i < ntramp; i++)
        if (!strcmp(tramps[i].name, name)) break;
    if (i >= ntramp) return NULL;
    p = tramps[i].addr;
    if (!p) return NULL;
    lock();
    if (!VirtualProtect(p, 12, PAGE_EXECUTE_READWRITE, oprot)) {
        unlock();
        return NULL;
    }
    memcpy(p, tramps[i].ob, 12);
    FlushInstructionCache(GetCurrentProcess(), p, 12);
    return p;
}
static void lt_repatch(const char *name, uint8_t *p, DWORD oprot) {
    DWORD t;
    int i;
    for (i = 0; i < ntramp; i++)
        if (!strcmp(tramps[i].name, name)) break;
    if (i < ntramp) patch_apply(p, tramps[i].dst);
    VirtualProtect(p, 12, oprot, &t);
    FlushInstructionCache(GetCurrentProcess(), p, 12);
    unlock();
}
static int ltcall(const char *name, void *x, int attr, void *buf, size_t n,
                  size_t *w) {
    uint8_t *p;
    DWORD o;
    int r;
    p = lt_unpatch(name, &o);
    if (!p) return GM_NOTSUP;
    r = ((ltget_t)p)(x, attr, buf, n, w);
    lt_repatch(name, p, o);
    return r;
}
static int lt_setattr(const char *name, void *x, int attr, const void *buf,
                      size_t n) {
    uint8_t *p;
    DWORD o;
    int r;
    p = lt_unpatch(name, &o);
    if (!p) return GM_NOTSUP;
    r = ((ltset_t)p)(x, attr, buf, n);
    lt_repatch(name, p, o);
    return r;
}
static int lt_destroy(const char *name, void *x) {
    uint8_t *p;
    DWORD o;
    int r;
    if (!x) return GM_NOTSUP;
    p = lt_unpatch(name, &o);
    if (!p) return GM_NOTSUP;
    r = ((ltdel_t)p)(x);
    lt_repatch(name, p, o);
    return r;
}
#else
/* Linux: no code patching. The interposers at the end of this file export
 * the same cublas(Lt) symbols, so the loader resolves torch's calls to us
 * directly. Foreign-descriptor decode calls the real lib via RTLD_NEXT. */
typedef int (*ltget_t)(void *x, int attr, void *buf, size_t n, size_t *w);
typedef int (*ltset_t)(void *x, int attr, const void *buf, size_t n);
typedef int (*ltdel_t)(void *x);
static void *lt_next(const char *name) { return dlsym(RTLD_NEXT, name); }
static int ltcall(const char *name, void *x, int attr, void *buf, size_t n,
                  size_t *w) {
    ltget_t f = (ltget_t)lt_next(name);
    if (!f) return GM_NOTSUP;
    return f(x, attr, buf, n, w);
}
static int lt_setattr(const char *name, void *x, int attr, const void *buf,
                      size_t n) {
    ltset_t f = (ltset_t)lt_next(name);
    if (!f) return GM_NOTSUP;
    return f(x, attr, buf, n);
}
static int lt_destroy(const char *name, void *x) {
    ltdel_t f;
    if (!x) return GM_NOTSUP;
    f = (ltdel_t)lt_next(name);
    if (!f) return GM_NOTSUP;
    return f(x);
}
#endif

/* ---- cublasLt CPU objects ---- */
#define LTMAG 0x33544c43u /* "CLT3" */
typedef struct {
    uint32_t mg;
    int compute, scale, pm, ta, tb, tc;
    int epilogue;
    unsigned long long biasPtr;
} ltdesc_t;
typedef struct {
    uint32_t mg;
    int type;
    unsigned long long rows, cols;
    long long ld;
    int order, _p;
    unsigned long long bc;
    long long stride;
} ltlay_t;
static ltdesc_t *ckd(void *d) {
    ltdesc_t *p = (ltdesc_t *)d;
    if (!p || !readable_range(p, 8)) return NULL;
    if (p->mg != LTMAG) return NULL;
    return p;
}
static ltlay_t *ckl(void *d) {
    ltlay_t *p = (ltlay_t *)d;
    if (!p || !readable_range(p, 8)) return NULL;
    if (p->mg != LTMAG) return NULL;
    return p;
}

static int cpu_LtCreate(void **h) { return gm_cpu_fake(h); }
static int cpu_LtDestroy(void *h) {
    (void)h;
    return 0;
}
static int cpu_LtDescCreate(void **d, int compute, int scale) {
    ltdesc_t *p;
    if (!d) return GM_NOTSUP;
    p = (ltdesc_t *)malloc(sizeof(*p));
    if (!p) return GM_NOTSUP;
    p->mg = LTMAG;
    p->compute = compute;
    p->scale = scale;
    p->pm = 0;
    p->ta = p->tb = p->tc = 0;
    p->epilogue = 0;
    p->biasPtr = 0;
    *d = p;
    perflog("lt-desc-create d=%p compute=%d scale=%d\n", p, compute, scale);
    return 0;
}
static int cpu_LtDescDestroy(void *d) {
    perflog("lt-desc-destroy d=%p ok=%d\n", d, !!ckd(d));
    if (!ckd(d)) return lt_destroy("cublasLtMatmulDescDestroy", d);
    free(d);
    return 0;
}
/* attr: 0 compute,1 scale,2 pmode,3 transa,4 transb,5 transc */
static int cpu_LtDescSetAttr(void *d, int attr, const void *buf, size_t n) {
    ltdesc_t *p = ckd(d);
    int v = 0;
    perflog("lt-desc-setattr d=%p attr=%d ok=%d\n", d, attr, !!p);
    if (!p) return lt_setattr("cublasLtMatmulDescSetAttribute", d, attr, buf, n);
    if (!buf || n < 4) return GM_NOTSUP;
    memcpy(&v, buf, 4);
    switch (attr) {
    case 0: p->compute = v; break;
    case 1: p->scale = v; break;
    case 2: p->pm = v; break;
    case 3: p->ta = v; break;
    case 4: p->tb = v; break;
    case 5: p->tc = v; break;
    case 7: p->epilogue = v; break;
    case 8:
        if (n >= 8) memcpy(&p->biasPtr, buf, 8);
        else if (n >= 4) { unsigned t = 0; memcpy(&t, buf, 4); p->biasPtr = t; }
        break;
    default: break; /* ignore the rest */
    }
    return 0;
}
static int cpu_LtLayoutCreate(void **l, int type, unsigned long long rows,
                              unsigned long long cols, long long ld) {
    ltlay_t *p;
    if (!l || rows == 0 || cols == 0 || ld <= 0) return GM_NOTSUP;
    p = (ltlay_t *)malloc(sizeof(*p));
    if (!p) return GM_NOTSUP;
    p->mg = LTMAG;
    p->type = type;
    p->rows = rows;
    p->cols = cols;
    p->ld = ld;
    p->order = 0;
    p->_p = 0;
    p->bc = 1;
    p->stride = (long long)(rows * cols);
    *l = p;
    perflog("lt-lay-create l=%p type=%d rows=%llu cols=%llu ld=%lld\n", p, type,
            rows, cols, ld);
    return 0;
}
static int cpu_LtLayoutDestroy(void *l) {
    perflog("lt-lay-destroy l=%p ok=%d\n", l, !!ckl(l));
    if (!ckl(l)) return lt_destroy("cublasLtMatrixLayoutDestroy", l);
    free(l);
    return 0;
}
/* attr: 0 type,1 order,2 rows,3 cols,4 ld,5 batch,6 stride */
static int cpu_LtLayoutSetAttr(void *l, int attr, const void *buf, size_t n) {
    ltlay_t *p = ckl(l);
    perflog("lt-lay-setattr l=%p attr=%d ok=%d\n", l, attr, !!p);
    if (!p) return lt_setattr("cublasLtMatrixLayoutSetAttribute", l, attr, buf, n);
    if (!buf) return GM_NOTSUP;
    switch (attr) {
    case 0:
        if (n >= 4) memcpy(&p->type, buf, 4);
        break;
    case 1:
        if (n >= 4) memcpy(&p->order, buf, 4);
        break;
    case 2:
        if (n >= 4) {
            unsigned v = 0;
            memcpy(&v, buf, 4);
            p->rows = v;
        }
        break;
    case 3:
        if (n >= 4) {
            unsigned v = 0;
            memcpy(&v, buf, 4);
            p->cols = v;
        }
        break;
    case 4:
        if (n >= 4) {
            unsigned v = 0;
            memcpy(&v, buf, 4);
            p->ld = v;
        }
        break;
    case 5:
        if (n >= 4) {
            unsigned v = 0;
            memcpy(&v, buf, 4);
            p->bc = v ? v : 1;
        }
        break;
    case 6:
        if (n >= 8) memcpy(&p->stride, buf, 8);
        break;
    default: break;
    }
    return 0;
}
static int cpu_LtPrefCreate(void **p) { return gm_cpu_fake(p); }
static int cpu_LtPrefDestroy(void *p) {
    (void)p;
    return 0;
}
static int cpu_LtPrefSetAttr(void *p, int a, const void *b, size_t n) {
    (void)p;
    (void)a;
    (void)b;
    (void)n;
    return 0;
}
/* heuristic result: algoId@0(u64), state@32(int); real sizeof=56 */
static int cpu_LtHeu(void *h, void *d, void *al, void *bl, void *cl, void *dl,
                     void *pref, int req, void *res, int *ret) {
    (void)h;
    (void)d;
    (void)al;
    (void)bl;
    (void)cl;
    (void)dl;
    (void)pref;
    if (!res || !ret || req < 1) return GM_NOTSUP;
    perflog("ltheu req=%d\n", req);
    perflog("ltheu-done req=%d ret=1\n", req);
    memset(res, 0, 56);
    *(uint64_t *)res = 1;
    *(int *)((char *)res + 32) = 0;
    *ret = 1;
    return 0;
}
static int cpu_LtAlgoCheck(void *h, void *d, void *al, void *bl, void *cl,
                           void *dl, void *pref, const void *algo,
                           void *res) {
    perflog("ltalgocheck\n");
    (void)h;
    (void)d;
    (void)al;
    (void)bl;
    (void)cl;
    (void)dl;
    (void)pref;
    (void)algo;
    if (!res) return GM_NOTSUP;
    memset(res, 0, 56);
    *(uint64_t *)res = 1;
    *(int *)((char *)res + 32) = 0;
    return 0;
}
/* version / property / get-attribute mirrors (torch queries these) */
static int cpu_LtGetVersion(int *ver) {
    if (!ver || !valid_range(ver, 4, 1)) return GM_NOTSUP;
    *ver = blas_ver(1);
    return 0;
}
static int cpu_LtGetProperty(int type, int *val) {
    if (!val || !valid_range(val, 4, 1)) return GM_NOTSUP;
    *val = blas_prop(1, type);
    return 0;
}
static int cpu_LtDescGetAttr(void *d, int attr, void *buf, size_t n,
                             size_t *written) {
    ltdesc_t *p = ckd(d);
    int v;
    if (!p) return ltcall("cublasLtMatmulDescGetAttribute", d, attr, buf, n, written);
    if (!buf || n < 4) return GM_NOTSUP;
    switch (attr) {
    case 0: v = p->compute; break;
    case 1: v = p->scale; break;
    case 2: v = p->pm; break;
    case 3: v = p->ta; break;
    case 4: v = p->tb; break;
    case 5: v = p->tc; break;
    case 7:
        if (n < 4) return GM_NOTSUP;
        v = p->epilogue;
        break;
    case 8: {
        unsigned long long bp = p->biasPtr;
        size_t w = n >= 8 ? 8 : 4;
        if (!valid_range(buf, w, 1)) return GM_NOTSUP;
        memcpy(buf, &bp, w);
        if (written && valid_range(written, 8, 1)) *written = w;
        return 0;
    }
    default:
        memset(buf, 0, n > 64 ? 64 : n);
        if (written && valid_range(written, 8, 1)) *written = 0;
        return 0;
    }
    if (!valid_range(buf, 4, 1)) return GM_NOTSUP;
    memcpy(buf, &v, 4);
    if (written && valid_range(written, 8, 1)) *written = 4;
    return 0;
}
static int cpu_LtLayoutGetAttr(void *l, int attr, void *buf, size_t n,
                               size_t *written) {
    ltlay_t *p = ckl(l);
    uint64_t v64 = 0;
    size_t w = 0;
    if (!p) return ltcall("cublasLtMatrixLayoutGetAttribute", l, attr, buf, n, written);
    if (!buf || n < 4) return GM_NOTSUP;
    switch (attr) {
    case 0: v64 = (uint64_t)(uint32_t)p->type; w = 4; break;
    case 1: v64 = (uint64_t)(uint32_t)p->order; w = 4; break;
    case 2: v64 = p->rows; w = n >= 8 ? 8 : 4; break;
    case 3: v64 = p->cols; w = n >= 8 ? 8 : 4; break;
    case 4: v64 = (uint64_t)p->ld; w = n >= 8 ? 8 : 4; break;
    case 5: v64 = p->bc; w = n >= 8 ? 8 : 4; break;
    case 6: v64 = (uint64_t)p->stride; w = n >= 8 ? 8 : 4; break;
    default:
        memset(buf, 0, n > 64 ? 64 : n);
        if (written && valid_range(written, 8, 1)) *written = 0;
        return 0;
    }
    if (!valid_range(buf, w, 1)) return GM_NOTSUP;
    memcpy(buf, &v64, w);
    if (written && valid_range(written, 8, 1)) *written = w;
    return 0;
}
static int cpu_LtPrefGetAttr(void *d, int attr, void *buf, size_t n,
                             size_t *written) {
    (void)d;
    (void)attr;
    if (!buf) return GM_NOTSUP;
    memset(buf, 0, n > 64 ? 64 : n);
    if (written && valid_range(written, 8, 1)) *written = 0;
    return 0;
}
static void lay_strides(ltlay_t *l, int tr, int *rs, int *cs) {
    int r = l->order ? (int)l->ld : 1;
    int c = l->order ? 1 : (int)l->ld;
    if (tr) {
        *rs = c;
        *cs = r;
    } else {
        *rs = r;
        *cs = c;
    }
}
/* ---- GPU-mode BLAS: same math, device handles roundtripped via server ----
 * shortcut: whole-matrix D2H/H2D per matmul; fine for correctness, slow for
 * big/batched GEMMs. Upgrade to a host-side GEMM op (or working g2s1) later. */
#define GPU_BLAS_MAXB (64u * 1024u * 1024u) /* == GM_MAX_XFER_BYTES */

/* Host GEMM (op 73): device pointers never leave the host. Returns 0 or a
 * status; 801/2 mean "use the existing CPU fallback". */
extern "C" int gm_gpu_gemm(const gm_req_gemm_t *q);
extern "C" int gm_gpu_ltmatmul(const gm_req_ltmatmul_t *q);
static long host_gemm_ms;
static long host_gemm_n;
static int host_gemm_live, host_gemm_dead;
static int host_gemm_off; /* latched when server has no op 73 */

static int host_gemm_on(void) {
    static LONG c = -1;
    if (host_gemm_off) return 0;
    if (c < 0) InterlockedCompareExchange(&c, env1("GM_HOST_GEMM_OFF") ? 0 : 1, -1);
    return (int)c;
}

/* gm_rmat strides -> wire op's stored orientation + ld. 0 = row-major
 * logical shape, 1 = stored transposed (column-major bytes). */
static int wire_ld(int rs, int cs, long long *ld) {
    if (cs == 1) { *ld = rs > 0 ? rs : 1; return 0; }
    if (rs == 1) { *ld = cs > 0 ? cs : 1; return 1; }
    return -1;
}
static int wire_gemm(gm_req_gemm_t *q, int m, int n, int k) {
    LARGE_INTEGER t0 = {}, t1 = {}, fr = {};
    int st;
    if (!host_gemm_on()) return GM_NOTSUP;
    if (cpu_perf()) QueryPerformanceCounter(&t0);
    st = gm_gpu_gemm(q);
    if (cpu_perf()) {
        QueryPerformanceCounter(&t1);
        QueryPerformanceFrequency(&fr);
        host_gemm_ms += (long)((t1.QuadPart - t0.QuadPart) * 1000 / fr.QuadPart);
        if (++host_gemm_n == 1 || host_gemm_n % 200 == 0)
            perflog("host-gemm calls=%ld ms=%ld m=%d n=%d k=%d st=%d\n",
                    host_gemm_n, host_gemm_ms, m, n, k, st);
    }
    if (st == GM_ERR_UNKNOWN_OP) {
        /* server predates op 73: latch off so every GEMM stops paying a RTT */
        if (!host_gemm_off) perflog("host-gemm: server has no op 73, CPU path\n");
        host_gemm_off = 1;
    } else if (st == 0) {
        if (!host_gemm_live++) perflog("host-gemm fired m=%d n=%d k=%d dt=%u\n",
                                       m, n, k, q->dtype);
    } else if (!host_gemm_dead++) {
        perflog("host-gemm unavailable st=%d (CPU fallback)\n", st);
    }
    return st;
}
static int host_gemm(unsigned long long a, unsigned long long b,
                     unsigned long long c, unsigned long long d,
                     unsigned long long bias, int m, int n, int k,
                     int ars, int acs, int brs, int bcs, int crs, int ccs,
                     float alpha, float beta, int out_row, int dtype) {
    gm_req_gemm_t q;
    long long lda, ldb;
    int ta, tb;
    if (m <= 0 || n <= 0 || k <= 0) return GM_NOTSUP;
    if (dtype < 0 || dtype > (int)GM_DTYPE_BF16_F32) return GM_NOTSUP;
    ta = wire_ld(ars, acs, &lda);
    tb = wire_ld(brs, bcs, &ldb);
    if (ta < 0 || tb < 0) return GM_NOTSUP;
    if (out_row ? ccs != 1 : crs != 1) return GM_NOTSUP;
    memset(&q, 0, sizeof q);
    q.a = a; q.b = b; q.c = c; q.d = d; q.bias = bias;
    q.lda = lda; q.ldb = ldb;
    q.ldc = q.ldd = out_row ? crs : ccs;
    q.m = m; q.n = n; q.k = k;
    q.trans_a = ta; q.trans_b = tb;
    q.alpha = alpha; q.beta = beta;
    q.dtype = (uint32_t)dtype; q.out_row = out_row;
    return wire_gemm(&q, m, n, k);
}
/* Host cublasLt (op 88): one req per slice, native bias epilogue. Same
 * fail-closed contract as op 73: nonzero means "use the next fallback". */
static int host_lt_live, host_lt_dead;
static int host_lt_off; /* latched when server has no op 88 */
static int wire_lt(gm_req_ltmatmul_t *q, unsigned long long m,
                   unsigned long long n, unsigned long long k) {
    int st;
    if (host_lt_off) return GM_NOTSUP;
    st = gm_gpu_ltmatmul(q);
    if (st == GM_ERR_UNKNOWN_OP) {
        /* server predates op 88: latch off so every Lt stops paying a RTT */
        if (!host_lt_off) perflog("host-lt: server has no op 88, op73/CPU path\n");
        host_lt_off = 1;
    } else if (st == 0) {
        if (!host_lt_live++) perflog("host-lt fired m=%llu n=%llu k=%llu dt=%u\n",
                                     m, n, k, q->dtype);
    } else if (!host_lt_dead++) {
        perflog("host-lt unavailable st=%d (op73/CPU fallback)\n", st);
    }
    return st;
}
/* cublasLt/GemmEx cudaDataType -> GM_DTYPE_* wire code. Mixed types across
 * A/B/C/D are NOT_SUP (one call needs a single uniform dtype). */
static int lt_wire_dtype(int t) {
    switch (t) {
    case 0: return GM_DTYPE_F32;
    case 1: return GM_DTYPE_F64;
    case 2: return GM_DTYPE_F16;
    case 3: return GM_DTYPE_INT8;
    case 14: return GM_DTYPE_BF16;
    case 28: return GM_DTYPE_FP8_E4M3;
    case 29: return GM_DTYPE_FP8_E5M2;
    case 31:
    case 32: return GM_DTYPE_FP6;
    case 33: return GM_DTYPE_FP4;
    default: return -1;
    }
}
static unsigned long long dtype_off_bytes(int dt, long long idx,
                                          long long stride) {
    long long n = idx * stride;
    if (n <= 0) return 0;
    if (dt == GM_DTYPE_F64) return (unsigned long long)(n * 8);
    if (dt == GM_DTYPE_F32 || dt == GM_DTYPE_TF32)
        return (unsigned long long)(n * 4);
    if (dt == GM_DTYPE_F16 || dt == GM_DTYPE_BF16 ||
        dt == (int)GM_DTYPE_F16_F32 || dt == (int)GM_DTYPE_BF16_F32)
        return (unsigned long long)(n * 2);
    if (dt == GM_DTYPE_FP8_E4M3 || dt == GM_DTYPE_FP8_E5M2 ||
        dt == GM_DTYPE_INT8 || dt == GM_DTYPE_MXFP8_E4M3 ||
        dt == GM_DTYPE_MXFP8_E5M2 || dt == GM_DTYPE_MXINT8)
        return (unsigned long long)n;
    if (dt == GM_DTYPE_FP6 || dt == GM_DTYPE_MXFP6_E3M2)
        return (unsigned long long)((n * 6 + 7) / 8);
    if (dt == GM_DTYPE_FP4 || dt == GM_DTYPE_MXFP4_E2M1)
        return (unsigned long long)(n / 2);
    return 0;
}
/* Legacy cublas calls are column-major: trans=1 means the bytes are already
 * column-major, i.e. the row-major wire view is the transpose (trans=0).
 * dtype: wire dtype 0 = f32, 1 = fp16, 2 = bf16 (single type for A/B/C/D;
 * alpha/beta stay f32 iff compute is 32F - caller checks). */
static int host_gemm_cm(int ta, int tb, int m, int n, int k, float alpha,
                        unsigned long long a, int lda,
                        unsigned long long b, int ldb, float beta,
                        unsigned long long c, int ldc, int dtype) {
    gm_req_gemm_t q;
    if (m <= 0 || n <= 0 || k <= 0) return GM_NOTSUP;
    /* Col-major D (m x n, ld) is D^T row-major (n x m, ld): send the
     * transposed problem so the host span check sees exact extents.
     * Host sizes D as (m-1)*ld+n, which overestimates col-major D's
     * (n-1)*ld+m and 801s tall-skinny backward GEMMs. */
    memset(&q, 0, sizeof q);
    q.a = b; q.b = a; q.c = c; q.d = c;
    q.lda = ldb; q.ldb = lda; q.ldc = ldc; q.ldd = ldc;
    q.m = (unsigned)n; q.n = (unsigned)m; q.k = (unsigned)k;
    q.trans_a = tb ? 1 : 0;
    q.trans_b = ta ? 1 : 0;
    q.alpha = alpha; q.beta = beta;
    q.dtype = 0; q.out_row = 1;
    if (dtype < 0 || dtype > (int)GM_DTYPE_BF16_F32) return GM_NOTSUP;
    q.dtype = (uint32_t)dtype;
    return wire_gemm(&q, m, n, k);
}
/* Tiled GPU-mode fallback GEMM: D = alpha*A*B + beta*C (+ optional
 * per-row bias). Tiles one matrix dimension into panels and the k inner
 * dim into slabs; each device transfer covers one index-range extent
 * sized under GPU_BLAS_MAXB, so arbitrarily large matmuls succeed via
 * fallback instead of fail-closed. Panels of the tiled dimension must be
 * disjoint (row-major D tiles rows, col-major D tiles columns): uploads
 * write whole extents, so an overlapping panel would clobber live
 * elements of another. Slabs accumulate into the same D panel (beta
 * applied once, with the first slab), so beta/bias apply exactly once
 * per element. Strides are float-element strides; (chrs,chcs) are C's
 * strides when C's layout differs from D's (Lt C/D split). hC==hD with
 * matching strides downloads once and accumulates in place. */
static int gpu_tile_gemm(unsigned long long hA, unsigned long long hB,
                         unsigned long long hC, unsigned long long hD,
                         int ars, int acs, int brs, int bcs,
                         int crs, int ccs, int chrs, int chcs,
                         int m, int n, int k,
                         float alpha, float beta, const float *bias) {
    const long long cap = (long long)(GPU_BLAS_MAXB / 4); /* floats/xfer */
    long long rowSpanD, colSpanD;
    int direct, st = 0, tileRows;
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    if (ars < 0 || acs < 0 || brs < 0 || bcs < 0 || crs < 0 || ccs < 0 ||
        chrs < 0 || chcs < 0)
        return GM_NOTSUP;
    rowSpanD = (long long)(n - 1) * ccs + 1; /* floats spanned by one D row */
    colSpanD = (long long)(m - 1) * crs + 1; /* floats spanned by one D col */
    if ((long long)crs >= rowSpanD) tileRows = 1;
    else if ((long long)ccs >= colSpanD) tileRows = 0;
    else return GM_NOTSUP;
    direct = (hC == hD && chrs == crs && chcs == ccs);
    if (tileRows) {
        long long rowB, pm, ks, eA, eB, eD, eC;
        float *A = NULL, *B = NULL, *C = NULL, *D = NULL;
        long long i0, k0;
        rowB = (long long)(n - 1) * bcs + 1; /* floats spanned by one B row */
        if (rowSpanD > cap || rowB > cap) return GM_NOTSUP; /* 1 row > 64MB */
        pm = crs > 0 ? (cap - rowSpanD) / crs + 1 : m;
        ks = brs > 0 ? (cap - rowB) / brs + 1 : k;
        if (pm > m) pm = m;
        if (ks > k) ks = k;
        /* A slab-panel must fit too; shrink ks, then pm. */
        while (ks > 1 &&
               (pm - 1) * (long long)ars + (ks - 1) * (long long)acs + 1 > cap) ks--;
        while (pm > 1 &&
               (pm - 1) * (long long)ars + (ks - 1) * (long long)acs + 1 > cap) pm--;
        if (pm < 1) pm = 1;
        if (ks < 1) ks = 1;
        if ((pm - 1) * (long long)ars + (ks - 1) * (long long)acs + 1 > cap)
            return GM_NOTSUP;
        if (!direct && beta != 0.0f) {
            /* split C/D layouts: C panel has its own (longer) rows; the C
             * download is a separate transfer that must fit the cap too. */
            while (pm > 1 && (pm - 1) * (long long)chrs +
                              (long long)(n - 1) * chcs + 1 > cap) pm--;
            if ((pm - 1) * (long long)chrs + (long long)(n - 1) * chcs + 1 > cap)
                return GM_NOTSUP;
        }
        eD = (pm - 1) * (long long)crs + rowSpanD;
        eB = (ks - 1) * (long long)brs + rowB;
        eA = (pm - 1) * (long long)ars + (ks - 1) * (long long)acs + 1;
        eC = (pm - 1) * (long long)chrs + (long long)(n - 1) * chcs + 1;
        A = (float *)malloc((size_t)(eA * 4));
        B = (float *)malloc((size_t)(eB * 4));
        D = (float *)malloc((size_t)(eD * 4));
        if (!direct && beta != 0.0f) C = (float *)malloc((size_t)(eC * 4));
        if (!A || !B || !D || (!direct && beta != 0.0f && !C)) st = GM_NOTSUP;
        perflog("tile-gemm-row m=%d n=%d k=%d pm=%lld ks=%lld direct=%d\n",
                m, n, k, pm, ks, direct);
        for (i0 = 0; i0 < m && !st; i0 += pm) {
            long long im = pm < (long long)m - i0 ? pm : (long long)m - i0;
            long long eDp = (im - 1) * (long long)crs + rowSpanD;
            unsigned long long dbase =
                (unsigned long long)(i0 * (long long)crs) * 4;
            if (beta != 0.0f) {
                /* seed D panel from C once per panel; first slab scales it */
                if (direct)
                    st = gm_gpu_d2h(D, hC + dbase, (unsigned long long)eDp * 4);
                else {
                    long long eCp = (im - 1) * (long long)chrs +
                                    (long long)(n - 1) * chcs + 1;
                    unsigned long long cbase =
                        (unsigned long long)(i0 * (long long)chrs) * 4;
                    int x, y;
                    st = gm_gpu_d2h(C, hC + cbase, (unsigned long long)eCp * 4);
                    if (!st) {
                        for (x = 0; x < (int)im; x++)
                            for (y = 0; y < n; y++)
                                D[(long)x * crs + (long)y * ccs] =
                                    C[(long)x * chrs + (long)y * chcs];
                    }
                }
            }
            for (k0 = 0; k0 < k && !st; k0 += ks) {
                long long kk = ks < (long long)k - k0 ? ks : (long long)k - k0;
                long long eAp = (im - 1) * (long long)ars +
                                (kk - 1) * (long long)acs + 1;
                long long eBp = (kk - 1) * (long long)brs + rowB;
                gm_rmat a2, b2;
                st = gm_gpu_d2h(A, hA + (unsigned long long)(i0 * (long long)ars +
                                      k0 * (long long)acs) * 4,
                                (unsigned long long)eAp * 4);
                if (!st)
                    st = gm_gpu_d2h(B, hB + (unsigned long long)(k0 * (long long)brs) * 4,
                                    (unsigned long long)eBp * 4);
                if (!st) {
                    a2.p = A; a2.rs = ars; a2.cs = acs;
                    b2.p = B; b2.rs = brs; b2.cs = bcs;
                    st = gm_sgemm((int)im, n, (int)kk, a2, b2, D, crs, ccs,
                                  alpha, k0 == 0 ? beta : 1.0f);
                }
            }
            if (!st && bias) {
                int x, y;
                for (x = 0; x < (int)im; x++)
                    for (y = 0; y < n; y++)
                        D[(long)x * crs + (long)y * ccs] += bias[i0 + x];
            }
            if (!st)
                st = gm_gpu_h2d(hD + dbase, D, (unsigned long long)eDp * 4);
        }
        free(A);
        free(B);
        free(C);
        free(D);
        return st;
    }
    {
        /* Column panels: D upload-safe iff columns are disjoint (checked).
         * A slab-panel spans full m rows, so big-m row-major A is tiled
         * once more (inner row loop); D accumulates in the panel temp. */
        long long jn, kk, im, eA, eB, eD, eC;
        float *A = NULL, *B = NULL, *C = NULL, *D = NULL;
        long long j0, k0, i0;
        /* Only the D column itself must fit: A/B panels shrink (kk, jn,
         * then inner im) down to single elements, which always fit. */
        if (colSpanD > cap) return GM_NOTSUP;
        jn = ccs > 0 ? (cap - colSpanD) / ccs + 1 : n;
        if (jn > n) jn = n;
        if (jn < 1) jn = 1;
        kk = brs > 0 ? (cap - ((long long)(jn - 1) * bcs + 1)) / brs + 1 : k;
        if (kk > k) kk = k;
        if (kk < 1) kk = 1;
        /* B slab-panel (kk x jn) must fit; shrink kk, then jn. */
        while (kk > 1 && (kk - 1) * (long long)brs + (jn - 1) * (long long)bcs + 1 > cap) kk--;
        while (jn > 1 && (kk - 1) * (long long)brs + (jn - 1) * (long long)bcs + 1 > cap) jn--;
        if (kk < 1) kk = 1;
        if (jn < 1) jn = 1;
        if ((kk - 1) * (long long)brs + (jn - 1) * (long long)bcs + 1 > cap)
            return GM_NOTSUP;
        if (!direct && beta != 0.0f) {
            /* C col-panel is its own transfer; must fit the cap too. */
            while (jn > 1 && (long long)(m - 1) * chrs +
                              (jn - 1) * (long long)chcs + 1 > cap) jn--;
            if ((long long)(m - 1) * chrs + (jn - 1) * (long long)chcs + 1 > cap)
                return GM_NOTSUP;
        }
        /* Inner row tiles for A: (im x kk) slab-panel must fit. */
        im = m;
        while ((im - 1) * (long long)ars + (kk - 1) * (long long)acs + 1 > cap) {
            if (im > 1) im--;
            else if (kk > 1) { kk--; im = m; } /* B still fits: kk shrank */
            else break;
        }
        if ((im - 1) * (long long)ars + (kk - 1) * (long long)acs + 1 > cap)
            return GM_NOTSUP;
        eD = (long long)(m - 1) * crs + (jn - 1) * (long long)ccs + 1;
        eB = (kk - 1) * (long long)brs + (jn - 1) * (long long)bcs + 1;
        eA = (im - 1) * (long long)ars + (kk - 1) * (long long)acs + 1;
        eC = (long long)(m - 1) * chrs + (jn - 1) * (long long)chcs + 1;
        A = (float *)malloc((size_t)(eA * 4));
        B = (float *)malloc((size_t)(eB * 4));
        D = (float *)malloc((size_t)(eD * 4));
        if (!direct && beta != 0.0f) C = (float *)malloc((size_t)(eC * 4));
        if (!A || !B || !D || (!direct && beta != 0.0f && !C)) st = GM_NOTSUP;
        perflog("tile-gemm-col m=%d n=%d k=%d jn=%lld kk=%lld im=%lld direct=%d\n",
                m, n, k, jn, kk, im, direct);
        for (j0 = 0; j0 < n && !st; j0 += jn) {
            long long jj = jn < (long long)n - j0 ? jn : (long long)n - j0;
            long long eDp = (long long)(m - 1) * crs + (jj - 1) * (long long)ccs + 1;
            unsigned long long dbase =
                (unsigned long long)(j0 * (long long)ccs) * 4;
            if (beta != 0.0f) {
                /* seed D panel from C once per panel; first slab scales it */
                if (direct)
                    st = gm_gpu_d2h(D, hC + dbase, (unsigned long long)eDp * 4);
                else {
                    long long eCp = (long long)(m - 1) * chrs +
                                    (jj - 1) * (long long)chcs + 1;
                    unsigned long long cbase =
                        (unsigned long long)(j0 * (long long)chcs) * 4;
                    int x, y;
                    st = gm_gpu_d2h(C, hC + cbase, (unsigned long long)eCp * 4);
                    if (!st) {
                        for (x = 0; x < m; x++)
                            for (y = 0; y < (int)jj; y++)
                                D[(long)x * crs + (long)y * ccs] =
                                    C[(long)x * chrs + (long)y * chcs];
                    }
                }
            }
            for (i0 = 0; i0 < m && !st; i0 += im) {
                long long im2 = im < (long long)m - i0 ? im : (long long)m - i0;
                for (k0 = 0; k0 < k && !st; k0 += kk) {
                    long long kk2 = kk < (long long)k - k0 ? kk : (long long)k - k0;
                    long long eAp = (im2 - 1) * (long long)ars +
                                    (kk2 - 1) * (long long)acs + 1;
                    long long eBp = (kk2 - 1) * (long long)brs +
                                    (jj - 1) * (long long)bcs + 1;
                    gm_rmat a2, b2;
                    st = gm_gpu_d2h(A, hA + (unsigned long long)(i0 * (long long)ars +
                                          k0 * (long long)acs) * 4,
                                    (unsigned long long)eAp * 4);
                    if (!st)
                        st = gm_gpu_d2h(B, hB + (unsigned long long)(k0 * (long long)brs +
                                              j0 * (long long)bcs) * 4,
                                        (unsigned long long)eBp * 4);
                    if (!st) {
                        a2.p = A; a2.rs = ars; a2.cs = acs;
                        b2.p = B; b2.rs = brs; b2.cs = bcs;
                        st = gm_sgemm((int)im2, (int)jj, (int)kk2, a2, b2,
                                      D + i0 * (long long)crs, crs, ccs,
                                      alpha, k0 == 0 ? beta : 1.0f);
                    }
                }
                if (!st && bias) {
                    int x, y;
                    for (x = 0; x < (int)im2; x++)
                        for (y = 0; y < (int)jj; y++)
                            D[(long)(i0 + x) * crs + (long)y * ccs] += bias[i0 + x];
                }
            }
            if (!st)
                st = gm_gpu_h2d(hD + dbase, D, (unsigned long long)eDp * 4);
        }
        free(A);
        free(B);
        free(C);
        free(D);
        return st;
    }
}
static int is_f32_comp(int comp) {
    return comp == 68 || comp == 69 || comp == 74 || comp == 75;
}
static int gpu_lt_matmul(ltdesc_t *dp, ltlay_t *la, ltlay_t *lb, ltlay_t *lc,
                         ltlay_t *ld, float af, float bf, unsigned long long m,
                         unsigned long long n, unsigned long long k,
                         unsigned long long bc, unsigned long long hA,
                         unsigned long long hB, unsigned long long hC,
                         unsigned long long hD, int ars, int acs, int brs,
                         int bcs) {
    int crs, ccs, cr2, cc2, st2 = 0;
    int dt;
    long long i;
    lay_strides(ld, 0, &crs, &ccs);
    lay_strides(lc, 0, &cr2, &cc2);
    dt = lt_wire_dtype(la->type);
    if (dt < 0 || lb->type != la->type || lc->type != la->type ||
        ld->type != la->type)
        return GM_NOTSUP; /* uniform f32/fp16/bf16 data only */
    if (dt != 0 && gm_cpu_on()) return GM_NOTSUP; /* no CPU half math */
    perflog("gpu-lt-enter m=%llu n=%llu k=%llu bc=%llu af=%f bf=%f\n", m, n, k,
            bc, af, bf);
    if (m == 0 || n == 0) return 0;
    if (k == 0) {
        /* D = beta*C, no A/B traffic. Float-only: half takes NOT_SUP. */
        if (dt != 0) return GM_NOTSUP;
        unsigned long long fC =
            (bc - 1) * (unsigned long long)lc->stride +
            (m - 1) * (unsigned long long)cr2 +
            (n - 1) * (unsigned long long)cc2 + 1;
        unsigned long long fD =
            (bc - 1) * (unsigned long long)ld->stride +
            (m - 1) * (unsigned long long)crs +
            (n - 1) * (unsigned long long)ccs + 1;
        float *C = NULL, *D = NULL;
        int x, y;
        if (fC > GPU_BLAS_MAXB / 4 || fD > GPU_BLAS_MAXB / 4)
            return GM_NOTSUP;
        C = (float *)malloc((size_t)(fC * 4));
        D = (float *)malloc((size_t)(fD * 4));
        if (!C || !D) { free(C); free(D); return GM_NOTSUP; }
        st2 = gm_gpu_d2h(C, hC, fC * 4);
        for (i = 0; i < (long long)bc && !st2; i++)
            for (x = 0; x < (int)m; x++)
                for (y = 0; y < (int)n; y++)
                    D[i * ld->stride + (long)x * crs + (long)y * ccs] =
                        bf * C[i * lc->stride + (long)x * cr2 + (long)y * cc2];
        if (!st2 && dp->epilogue == 4) {
            float *b0 = (float *)malloc((size_t)(m ? m * 4 : 4));
            if (!b0) st2 = GM_NOTSUP;
            else {
                st2 = gm_gpu_d2h(b0, dp->biasPtr, m * 4);
                if (!st2)
                    for (i = 0; i < (long long)bc; i++)
                        for (x = 0; x < (int)m; x++)
                            for (y = 0; y < (int)n; y++)
                                D[i * ld->stride + (long)x * crs + (long)y * ccs] += b0[x];
                free(b0);
            }
        }
        if (!st2) st2 = gm_gpu_h2d(hD, D, fD * 4);
        free(C);
        free(D);
        return st2;
    }
    /* Host path first: no transfers, no 64MB cap. The batching loop below
     * (and its cap) is the float fallback when cublas is missing or
     * rejects; half has no CPU math, so a host miss is NOT_SUP. */
    if (lc == ld && hC == hD && lc->stride == ld->stride && bc <= 1024 &&
        (ccs == 1 || crs == 1)) {
        int hst = 0;
        int out_row = ccs == 1;
        /* Op 88 first: real cublasLtMatmul with native bias epilogue, one
         * req per slice. Fail-closed 801 falls through to op 73 / CPU.
         * shortcut: C/D-split layouts stay on the CPU path for now. */
        {
            /* Lt forwards torch's descriptors VERBATIM (dp->ta/tb + layout
             * ld). Do NOT wire_ld here: it un-transposes into a shared
             * row-major view, but op 88 carries one order bit for all four
             * layouts - a transposed A re-described as N with the same ld
             * is invalid (ld < rows) and dies as matmul st=7. Torch Lt
             * emits all-COL layouts, so verbatim values replay its exact
             * call. Non-COL A/B skip to op73/CPU below. */
            long long lda = (long long)la->ld, ldb = (long long)lb->ld;
            int ta = dp->ta, tb = dp->tb;
            if (!host_lt_off && dt <= (int)GM_DTYPE_BF16 && la->order == 0 &&
                lb->order == 0) {
                long long j;
                for (j = 0; j < (long long)bc && !hst; j++) {
                    gm_req_ltmatmul_t q;
                    memset(&q, 0, sizeof q);
                    q.a = hA + dtype_off_bytes(dt, j, la->stride);
                    q.b = hB + dtype_off_bytes(dt, j, lb->stride);
                    q.c = hC + dtype_off_bytes(dt, j, lc->stride);
                    q.d = hD + dtype_off_bytes(dt, j, ld->stride);
                    q.bias = dp->epilogue == 4 ? dp->biasPtr : 0;
                    q.lda = lda; q.ldb = ldb;
                    q.ldc = q.ldd = out_row ? crs : ccs;
                    q.m = (uint32_t)m; q.n = (uint32_t)n; q.k = (uint32_t)k;
                    q.trans_a = ta; q.trans_b = tb;
                    q.alpha = af; q.beta = bf;
                    q.dtype = (uint32_t)dt; q.out_row = (uint32_t)out_row;
                    q.epilogue = (uint32_t)dp->epilogue;
                    hst = wire_lt(&q, m, n, k);
                }
                if (!hst) {
                    perflog("gpu-lt-host88 ok bc=%llu\n", bc);
                    return 0;
                }
                hst = 0; /* op 88 miss: retry as op 73 below, then CPU */
            }
        }
        for (i = 0; i < (long long)bc && !hst; i++)
            hst = host_gemm(
                hA + dtype_off_bytes(dt, i, la->stride),
                hB + dtype_off_bytes(dt, i, lb->stride),
                hC + dtype_off_bytes(dt, i, lc->stride),
                hD + dtype_off_bytes(dt, i, ld->stride),
                dp->epilogue == 4 ? dp->biasPtr : 0,
                (int)m, (int)n, (int)k, ars, acs, brs, bcs, crs, ccs, af,
                bf, out_row, dt);
        if (!hst) {
            perflog("gpu-lt-host ok bc=%llu\n", bc);
            return 0;
        }
        if (dt != 0) return GM_NOTSUP;
    }
    /* CPU fallback, tiled: each device transfer stays under GPU_BLAS_MAXB,
     * so big matmuls succeed instead of fail-closed. Host path above stays
     * uncapped. Float-only: half/bf16 returned above. */
    {
        float *bv = NULL;
        if (dp->epilogue == 4) {
            /* bias vector (len m, packed); m is tiny vs the cap in practice */
            if (m > GPU_BLAS_MAXB / 4) return GM_NOTSUP;
            bv = (float *)malloc((size_t)(m * 4));
            if (!bv) return GM_NOTSUP;
            st2 = gm_gpu_d2h(bv, dp->biasPtr, m * 4);
            if (st2) { free(bv); return st2; }
        }
        for (i = 0; i < (long long)bc && !st2; i++)
            st2 = gpu_tile_gemm(
                hA + (unsigned long long)((long long)i * la->stride * 4),
                hB + (unsigned long long)((long long)i * lb->stride * 4),
                hC + (unsigned long long)((long long)i * lc->stride * 4),
                hD + (unsigned long long)((long long)i * ld->stride * 4),
                ars, acs, brs, bcs, crs, ccs, cr2, cc2,
                (int)m, (int)n, (int)k, af, bf, bv);
        free(bv);
        perflog("gpu-lt-done st=%d\n", st2);
        return st2;
    }
}
/* ---- foreign-descriptor decode via real GetAttr (unpatch/call/repatch) ----
 * Torch sometimes passes real cublasLt descriptors our Create hooks never
 * saw. Decode dims through the real GetAttribute instead of parsing structs:
 * no layouts, no version coupling. Attr ids/sizes per cublasLt.h. */
static int ltdec_desc(void *d, ltdesc_t *o) {
    static const char *nm = "cublasLtMatmulDescGetAttribute";
    int v;
    size_t w;
    if (!d) return GM_NOTSUP;
    perflog("ltdec-desc enter d=%p\n", d);
    o->mg = LTMAG;
    if (ltcall(nm, d, 0, &v, 4, &w) || w != 4) return GM_NOTSUP;
    o->compute = v;
    perflog("ltdec-desc attr0 ok compute=%d\n", v);
    if (ltcall(nm, d, 1, &v, 4, &w) || w != 4) return GM_NOTSUP;
    o->scale = v;
    if (ltcall(nm, d, 2, &v, 4, &w) || w != 4) return GM_NOTSUP;
    o->pm = v;
    if (ltcall(nm, d, 3, &v, 4, &w) || w != 4) return GM_NOTSUP;
    o->ta = v;
    if (ltcall(nm, d, 4, &v, 4, &w) || w != 4) return GM_NOTSUP;
    o->tb = v;
    if (ltcall(nm, d, 5, &v, 4, &w) || w != 4) return GM_NOTSUP;
    o->tc = v;
    o->epilogue = 0;
    o->biasPtr = 0;
    if (!ltcall(nm, d, 7, &v, 4, &w) && w == 4) o->epilogue = v;
    { unsigned long long bp = 0; size_t w8 = 0; if (!ltcall(nm, d, 8, &bp, 8, &w8) && (w8 == 8 || w8 == 4)) o->biasPtr = bp; }
    perflog("ltdec-desc epi=%d biasPtr=%p\n", o->epilogue, (void *)(uintptr_t)o->biasPtr);
    return 0;
}
static int ltdec_lay(void *l, ltlay_t *o) {
    static const char *nm = "cublasLtMatrixLayoutGetAttribute";
    int v32;
    uint64_t v64;
    int64_t s64;
    size_t w;
    if (!l) return GM_NOTSUP;
    o->mg = LTMAG;
    if (ltcall(nm, l, 0, &v32, 4, &w) || w != 4) return GM_NOTSUP;
    o->type = v32;
    if (ltcall(nm, l, 1, &v32, 4, &w) || w != 4) return GM_NOTSUP;
    o->order = v32;
    if (ltcall(nm, l, 2, &v64, 8, &w) || w != 8) return GM_NOTSUP;
    o->rows = v64;
    if (ltcall(nm, l, 3, &v64, 8, &w) || w != 8) return GM_NOTSUP;
    o->cols = v64;
    if (ltcall(nm, l, 4, &s64, 8, &w) || w != 8) return GM_NOTSUP;
    o->ld = s64;
    if (ltcall(nm, l, 5, &v32, 4, &w) || w != 4) return GM_NOTSUP;
    o->bc = (unsigned long long)(uint32_t)v32;
    if (ltcall(nm, l, 6, &s64, 8, &w) || w != 8) return GM_NOTSUP;
    o->stride = s64;
    return 0;
}
static int cpu_LtMatmul(void *h, void *d, const void *alpha, const void *A,
                        void *al, const void *B, void *bl, const void *beta,
                        const void *C, void *cl, void *D, void *dl,
                        const void *algo, void *ws, size_t wsz, void *st) {
    ltdesc_t *dp = ckd(d);
    ltlay_t *la = ckl(al), *lb = ckl(bl), *lc = ckl(cl), *ld = ckl(dl);
    ltdesc_t dd; /* foreign-decode scratch: function scope, outlives block */
    ltlay_t lla, llb, llc, lld;
    unsigned long long m, n, k, bc;
    long long i;
    float af, bf;
    gm_rmat ma, mb;
    (void)h;
    (void)algo;
    (void)ws;
    (void)wsz;
    (void)st;
    perflog("lt-enter dp=%d la=%d lb=%d lc=%d ld=%d d=%p al=%p bl=%p cl=%p dl=%p A=%p B=%p C=%p D=%p\n",
            !!dp, !!la, !!lb, !!lc, !!ld, d, al, bl, cl, dl, A, B, C, D);
    if (!dp || !la || !lb || !lc || !ld) {
        /* foreign descriptors: decode via real GetAttr, same math below */
        if (!d || !al || !bl || !cl || !dl) return GM_NOTSUP;
        if (ltdec_desc(d, &dd) || ltdec_lay(al, &lla) ||
            ltdec_lay(bl, &llb) || ltdec_lay(cl, &llc) ||
            (cl != dl && ltdec_lay(dl, &lld)))
            return GM_NOTSUP;
        dp = &dd;
        la = &lla;
        lb = &llb;
        lc = &llc;
        ld = (cl == dl) ? &llc : &lld; /* keep C/D aliasing exact */
        perflog("lt-decode compute=%d scale=%d pm=%d ta=%d tb=%d tc=%d "
                "A=%llux%llu B=%llux%llu C=%llux%llu ord=%d/%d/%d "
                "typ=%d/%d/%d/%d ld=%lld/%lld/%lld/%lld "
                "bstr=%lld/%lld/%lld bc=%llu/%llu\n",
                dp->compute, dp->scale, dp->pm, dp->ta, dp->tb, dp->tc,
                la->rows, la->cols, lb->rows, lb->cols, lc->rows, lc->cols,
                la->order, lb->order, lc->order, la->type, lb->type,
                lc->type, ld->type, la->ld, lb->ld, lc->ld, ld->ld,
                la->stride, lb->stride, lc->stride, lc->bc, ld->bc);
    }
    if (!alpha || !beta || !A || !B || !C || !D) return GM_NOTSUP;
    perflog("lt-ptrs alpha=%p beta=%p ra=%d rb=%d\n", alpha, beta,
            !!readable_range(alpha, 4), !!readable_range(beta, 4));
    if (!is_f32_comp(dp->compute) &&
        !(dp->compute == 77 && la->type == 0))
        return GM_NOTSUP;
    if (dp->scale != 0) return GM_NOTSUP; /* f32 scale only */
    {
        int wdt = lt_wire_dtype(la->type);
        if (wdt < 0 || wdt == (int)GM_DTYPE_F64 ||
            wdt == (int)GM_DTYPE_INT8 || lb->type != la->type ||
            lc->type != la->type || ld->type != la->type)
            return GM_NOTSUP;
    }
    if (dp->tc) return GM_NOTSUP;
    /* epilogue: 0/1 = none (0 = zero-init, 1 = DEFAULT), 4 = BIAS;
     * all other fusions (RELU=2, RELU_BIAS=6, GELU=32, ...) unsupported */
    if (dp->epilogue != 0 && dp->epilogue != 1 && dp->epilogue != 4)
        return GM_NOTSUP;
    if (dp->epilogue == 4 && dp->biasPtr == 0) return GM_NOTSUP;
    m = dp->ta ? la->cols : la->rows;
    k = dp->ta ? la->rows : la->cols;
    if ((dp->tb ? lb->cols : lb->rows) != k) return GM_NOTSUP;
    n = dp->tb ? lb->rows : lb->cols;
    if (lc->rows != m || lc->cols != n || ld->rows != m || ld->cols != n)
        return GM_NOTSUP;
    if (m > 0x100000 || n > 0x100000 || k > 0x100000) return GM_NOTSUP;
    if (la->ld > 0x7fffffff || lb->ld > 0x7fffffff || ld->ld > 0x7fffffff)
        return GM_NOTSUP;
    if (dp->pm) {
        /* device pointer mode: alpha/beta live on device, fetch 4B each */
        if (gm_cpu_on()) return GM_NOTSUP;
        if (gm_gpu_d2h(&af, (unsigned long long)(uintptr_t)alpha, 4) ||
            gm_gpu_d2h(&bf, (unsigned long long)(uintptr_t)beta, 4))
            return GM_NOTSUP;
    } else if (!readable_range(alpha, 4) || !readable_range(beta, 4))
        return GM_NOTSUP;
    perflog("lt-checks-ok af=%f\n", dp->pm ? af : *(const float *)alpha);
    perflog("ltmatmul M=%llu N=%llu K=%llu bc=%llu ta=%d tb=%d\n", m, n, k,
            bc ? bc : 1, dp->ta, dp->tb);
    if (!dp->pm) {
        af = *(const float *)alpha;
        bf = *(const float *)beta;
    }
    ma.p = (const float *)A;
    lay_strides(la, dp->ta, &ma.rs, &ma.cs);
    mb.p = (const float *)B;
    lay_strides(lb, dp->tb, &mb.rs, &mb.cs);
    bc = ld->bc;
    if (bc == 0) bc = 1;
    if (bc > 1024) return GM_NOTSUP;
    if (!gm_cpu_on())
        return gpu_lt_matmul(dp, la, lb, lc, ld, af, bf, m, n, k, bc,
                             (unsigned long long)(uintptr_t)A,
                             (unsigned long long)(uintptr_t)B,
                             (unsigned long long)(uintptr_t)C,
                             (unsigned long long)(uintptr_t)D, ma.rs, ma.cs,
                             mb.rs, mb.cs);
    if (lt_wire_dtype(la->type) != 0) return GM_NOTSUP; /* no CPU half math */
    for (i = 0; i < (long long)bc; i++) {
        const float *Ap = ma.p + i * la->stride;
        const float *Bp = mb.p + i * lb->stride;
        const float *Cp = (const float *)C + i * lc->stride;
        float *Dp = (float *)D + i * ld->stride;
        gm_rmat a2 = {Ap, ma.rs, ma.cs}, b2 = {Bp, mb.rs, mb.cs};
        int crs, ccs;
        lay_strides(ld, 0, &crs, &ccs);
        /* beta applies to C's values at D's positions; C==D alias ok:
         * kernel reads each C elem before writing D elem */
        int st2;
        if (lc != ld || C != (const void *)Dp || lc->stride != ld->stride) {
            /* distinct C/D: blend needs C read at same logical pos;
             * run with C as the beta source via temp-free trick:
             * compute into D with beta=0 then add beta*C */
            st2 = gm_sgemm((int)m, (int)n, (int)k, a2, b2, Dp, crs, ccs, af,
                           0.0f);
            if (st2) return st2;
            if (bf != 0.0f) {
                int cr2, cc2, x, y;
                lay_strides(lc, 0, &cr2, &cc2);
                for (x = 0; x < (int)m; x++)
                    for (y = 0; y < (int)n; y++)
                        Dp[(long)x * crs + (long)y * ccs] +=
                            bf * Cp[(long)x * cr2 + (long)y * cc2];
            }
        } else {
            /* C aliases D: kernel reads each C elem before writing */
            st2 = gm_sgemm((int)m, (int)n, (int)k, a2, b2, Dp, crs, ccs, af,
                           bf);
            if (st2) return st2;
        }
        if (dp->epilogue == 4) {
            /* host pointer mode: bias lives in guest address space */
            const float *bvh = (const float *)(uintptr_t)dp->biasPtr;
            int x, y;
            if (!readable_range(bvh, m * 4)) return GM_NOTSUP;
            for (x = 0; x < (int)m; x++)
                for (y = 0; y < (int)n; y++)
                    Dp[(long)x * crs + (long)y * ccs] += bvh[x];
        }
    }
    perflog("ltmatmul done M=%llu N=%llu K=%llu\n", m, n, k);
    return 0;
}

/* ---- legacy cublas CPU ---- */
#define CBMAG 0x53424c43u /* "CLBS" */
typedef struct {
    uint32_t mg;
    void *stream;
    int pm, math, atom;
    void *ws;
    size_t wsz;
} cbh_t;
static cbh_t *ckh(void *h) {
    cbh_t *p = (cbh_t *)h;
    if (!p || !readable_range(p, 8)) return NULL;
    if (p->mg != CBMAG) return NULL;
    return p;
}
static int cpu_cbCreate(void **h) {
    cbh_t *p;
    if (!h) return GM_NOTSUP;
    p = (cbh_t *)malloc(sizeof(*p));
    if (!p) return GM_NOTSUP;
    p->mg = CBMAG;
    p->stream = NULL;
    p->pm = 0;
    p->math = 0;
    p->atom = 0;
    p->ws = NULL;
    p->wsz = 0;
    *h = p;
    return 0;
}
static int cpu_cbDestroy(void *h) {
    if (!ckh(h)) return GM_NOTSUP;
    free(h);
    return 0;
}
static int cpu_cbSetStream(void *h, void *s) {
    cbh_t *p = ckh(h);
    if (!p) return GM_NOTSUP;
    p->stream = s;
    return 0;
}
static int cpu_cbGetStream(void *h, void **s) {
    cbh_t *p = ckh(h);
    if (!p || !s) return GM_NOTSUP;
    *s = p->stream;
    return 0;
}
static int cpu_cbSetPM(void *h, int m) {
    cbh_t *p = ckh(h);
    if (!p) return GM_NOTSUP;
    p->pm = m;
    return 0;
}
static int cpu_cbSetMath(void *h, int m) {
    cbh_t *p = ckh(h);
    if (!p) return GM_NOTSUP;
    p->math = m;
    return 0;
}
static int cpu_cbSetWS(void *h, void *ws, size_t wsz) {
    cbh_t *p = ckh(h);
    if (!p) return GM_NOTSUP;
    p->ws = ws;
    p->wsz = wsz;
    return 0;
}
static int cpu_cbSetAtom(void *h, int m) {
    cbh_t *p = ckh(h);
    if (!p) return GM_NOTSUP;
    p->atom = m;
    return 0;
}
static int cpu_cbGetAtom(void *h, int *m) {
    cbh_t *p = ckh(h);
    if (!p || !m || !valid_range(m, 4, 1)) return GM_NOTSUP;
    *m = p->atom;
    return 0;
}
static int cpu_cbGetVersion(void *h, int *ver) {
    if (!ckh(h) || !ver || !valid_range(ver, 4, 1)) return GM_NOTSUP;
    *ver = blas_ver(0);
    return 0;
}
static int cpu_cbGetProperty(int type, int *val) {
    if (!val || !valid_range(val, 4, 1)) return GM_NOTSUP;
    *val = blas_prop(0, type);
    return 0;
}
static int cpu_cbGetMath(void *h, int *m) {
    cbh_t *p = ckh(h);
    if (!p || !m || !valid_range(m, 4, 1)) return GM_NOTSUP;
    *m = p->math;
    return 0;
}
static int cpu_cbGetPM(void *h, int *m) {
    cbh_t *p = ckh(h);
    if (!p || !m || !valid_range(m, 4, 1)) return GM_NOTSUP;
    *m = p->pm;
    return 0;
}
static int cpu_cbGetSm(void *h, int *v) {
    if (!ckh(h) || !v || !valid_range(v, 4, 1)) return GM_NOTSUP;
    *v = 14;
    return 0;
}
static int cpu_cbSetSm(void *h, int v) {
    if (!ckh(h)) return GM_NOTSUP;
    (void)v;
    return 0;
}
/* col-major legacy: A stored (rs=1,cs=lda), trans swaps */
static int cpu_cbSgemm(void *h, int ta, int tb, int m, int n, int k,
                       const float *alpha, const float *A, int lda,
                       const float *B, int ldb, const float *beta, float *C,
                       int ldc) {
    gm_rmat ma, mb;
    if (!ckh(h) || !alpha || !A || !B || !beta || !C) return GM_NOTSUP;
    perflog("cbsgemm m=%d n=%d k=%d\n", m, n, k);
    if (!readable_range(alpha, 4) || !readable_range(beta, 4))
        return GM_NOTSUP;
    if (m < 0 || n < 0 || k < 0) return GM_NOTSUP;
    if (ta < 0 || ta > 2 || tb < 0 || tb > 2) return GM_NOTSUP;
    ma.p = A;
    ma.rs = ta ? lda : 1;
    ma.cs = ta ? 1 : lda;
    mb.p = B;
    mb.rs = tb ? ldb : 1;
    mb.cs = tb ? 1 : ldb;
    if (!gm_cpu_on()) {
        /* GPU mode: A/B/C are device handles; roundtrip through temps. */
        unsigned long long fC;
        float *c = NULL;
        int st2 = 0;
        if (m <= 0 || n <= 0) return 0;
        /* Host GEMM first: same device pointers, no roundtrip, no cap. */
        if (k > 0) {
            int hst = host_gemm_cm(ta, tb, m, n, k, *alpha,
                                   (unsigned long long)(uintptr_t)A, lda,
                                   (unsigned long long)(uintptr_t)B, ldb,
                                   *beta, (unsigned long long)(uintptr_t)C,
                                   ldc, 0);
            if (hst == 0) return 0;
        }
        if (k == 0) {
            fC = (unsigned long long)(m - 1) * 1 +
                 (unsigned long long)(n - 1) * (unsigned long long)ldc + 1;
            if (fC > GPU_BLAS_MAXB / 4) return GM_NOTSUP;
            c = (float *)malloc((size_t)(fC * 4));
            if (!c) return GM_NOTSUP;
            st2 = gm_gpu_d2h(c, (unsigned long long)(uintptr_t)C, fC * 4);
            if (!st2 && *beta != 1.0f) {
                int x, y;
                for (x = 0; x < m; x++)
                    for (y = 0; y < n; y++) c[(long)x + (long)y * ldc] *= *beta;
            }
            if (!st2)
                st2 = gm_gpu_h2d((unsigned long long)(uintptr_t)C, c, fC * 4);
            free(c);
            return st2;
        }
        /* CPU fallback, tiled: each device transfer stays under
         * GPU_BLAS_MAXB, so big matmuls succeed instead of fail-closed. */
        return gpu_tile_gemm((unsigned long long)(uintptr_t)A,
                             (unsigned long long)(uintptr_t)B,
                             (unsigned long long)(uintptr_t)C,
                             (unsigned long long)(uintptr_t)C,
                             ma.rs, ma.cs, mb.rs, mb.cs, 1, ldc, 1, ldc,
                             m, n, k, *alpha, *beta, NULL);
    }
    return gm_sgemm(m, n, k, ma, mb, C, 1, ldc, *alpha, *beta);
}
static float f16_bits_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}
static int gemm_ex_dtype(int At, int Bt, int Ct, int comp) {
    if (At == 1 && Bt == 1 && Ct == 1)
        return (comp == 70 || comp == 71) ? (int)GM_DTYPE_F64 : -1;
    if (At == 3 && Bt == 3 && Ct == 10)
        return (comp == 72 || comp == 73) ? (int)GM_DTYPE_INT8 : -1;
    if (At == 2 && Bt == 2 && Ct == 2 && (comp == 64 || comp == 65))
        return (int)GM_DTYPE_F16;
    if (At == 2 && Bt == 2 && Ct == 0)
        return is_f32_comp(comp) ? (int)GM_DTYPE_F16_F32 : -1;
    if (At == 14 && Bt == 14 && Ct == 0)
        return is_f32_comp(comp) ? (int)GM_DTYPE_BF16_F32 : -1;
    if (Bt != At || Ct != At) return -1;
    if (At == 0 && comp == 77) return (int)GM_DTYPE_TF32;
    if (!is_f32_comp(comp)) return -1;
    return lt_wire_dtype(At);
}
static int read_ex_scalars(int dt, int comp, const void *alpha,
                           const void *beta, float *af, float *bf) {
    if (comp == 64 || comp == 65) {
        if (!readable_range(alpha, 2) || !readable_range(beta, 2))
            return GM_NOTSUP;
        uint16_t ha, hb;
        memcpy(&ha, alpha, 2);
        memcpy(&hb, beta, 2);
        *af = f16_bits_to_f32(ha);
        *bf = f16_bits_to_f32(hb);
        return 0;
    }
    if (dt == (int)GM_DTYPE_F64) {
        if (!readable_range(alpha, 8) || !readable_range(beta, 8))
            return GM_NOTSUP;
        *af = (float)*(const double *)alpha;
        *bf = (float)*(const double *)beta;
        return 0;
    }
    if (!readable_range(alpha, 4) || !readable_range(beta, 4))
        return GM_NOTSUP;
    if (dt == (int)GM_DTYPE_INT8) {
        *af = (float)*(const int32_t *)alpha;
        *bf = (float)*(const int32_t *)beta;
        return 0;
    }
    *af = *(const float *)alpha;
    *bf = *(const float *)beta;
    return 0;
}
static int cpu_cbGemmEx(void *h, int ta, int tb, int m, int n, int k,
                        const void *alpha, const void *A, int At, int lda,
                        const void *B, int Bt, int ldb, const void *beta,
                        void *C, int Ct, int ldc, int comp, int algo) {
    int dt, hst;
    float af, bf;
    (void)algo;
    if (!ckh(h)) return GM_NOTSUP;
    if (ta < 0 || ta > 2 || tb < 0 || tb > 2) return GM_NOTSUP;
    dt = gemm_ex_dtype(At, Bt, Ct, comp);
    if (dt < 0) return GM_NOTSUP;
    if (dt == (int)GM_DTYPE_F32 ||
        (dt == (int)GM_DTYPE_TF32 && gm_cpu_on()))
        return cpu_cbSgemm(h, ta, tb, m, n, k, (const float *)alpha,
                           (const float *)A, lda, (const float *)B, ldb,
                           (const float *)beta, (float *)C, ldc);
    if (gm_cpu_on()) return GM_NOTSUP;
    if (m < 0 || n < 0 || k < 0) return GM_NOTSUP;
    if (!alpha || !beta || !A || !B || !C) return GM_NOTSUP;
    if (m == 0 || n == 0) return 0;
    if (read_ex_scalars(dt, comp, alpha, beta, &af, &bf)) return GM_NOTSUP;
    hst = host_gemm_cm(ta, tb, m, n, k, af,
                       (unsigned long long)(uintptr_t)A, lda,
                       (unsigned long long)(uintptr_t)B, ldb, bf,
                       (unsigned long long)(uintptr_t)C, ldc, dt);
    return hst ? GM_NOTSUP : 0;
}
static int cpu_cbGemmSB(void *h, int ta, int tb, int m, int n, int k,
                        const void *alpha, const void *A, int At, int lda,
                        long long sA, const void *B, int Bt, int ldb,
                        long long sB, const void *beta, void *C, int Ct,
                        int ldc, long long sC, int bc, int comp, int algo) {
    int i, dt, out_dt, st = 0;
    (void)algo;
    if (!ckh(h)) return GM_NOTSUP;
    dt = gemm_ex_dtype(At, Bt, Ct, comp);
    if (dt < 0) return GM_NOTSUP;
    if (bc < 0 || bc > 1024) return GM_NOTSUP;
    if (dt == (int)GM_DTYPE_F32 ||
        (dt == (int)GM_DTYPE_TF32 && gm_cpu_on())) {
        for (i = 0; i < bc && st == 0; i++)
            st = cpu_cbSgemm(h, ta, tb, m, n, k, (const float *)alpha,
                             (const float *)A + i * sA, lda,
                             (const float *)B + i * sB, ldb,
                             (const float *)beta, (float *)C + i * sC, ldc);
        return st;
    }
    if (gm_cpu_on()) return GM_NOTSUP;
    out_dt = (dt == (int)GM_DTYPE_INT8 || dt == (int)GM_DTYPE_F16_F32 ||
              dt == (int)GM_DTYPE_BF16_F32)
                 ? (int)GM_DTYPE_F32
                 : dt;
    for (i = 0; i < bc && st == 0; i++) {
        const void *Ap = (const char *)A + dtype_off_bytes(dt, i, sA);
        const void *Bp = (const char *)B + dtype_off_bytes(dt, i, sB);
        void *Cp = (char *)C + dtype_off_bytes(out_dt, i, sC);
        st = cpu_cbGemmEx(h, ta, tb, m, n, k, alpha, Ap, At, lda, Bp, Bt, ldb,
                          beta, Cp, Ct, ldc, comp, algo);
    }
    return st;
}
static int cpu_cbSgemmSB(void *h, int ta, int tb, int m, int n, int k,
                         const float *alpha, const float *A, int lda,
                         long long sA, const float *B, int ldb, long long sB,
                         const float *beta, float *C, int ldc, long long sC,
                         int bc) {
    if (!ckh(h)) return GM_NOTSUP;
    return cpu_cbGemmSB(h, ta, tb, m, n, k, alpha, A, 0, lda, sA, B, 0, ldb,
                        sB, beta, C, 0, ldc, sC, bc, 68, 0);
}
#ifndef _WIN32
static int cpu_cbGemmBatchedEx(void *h, int ta, int tb, int m, int n, int k,
                               const void *alpha, const void *const Aarray[],
                               int At, int lda, const void *const Barray[],
                               int Bt, int ldb, const void *beta,
                               void *const Carray[], int Ct, int ldc, int bc,
                               int comp, int algo) {
    int i, st = 0;
    if (!ckh(h)) return GM_NOTSUP;
    if (bc < 0 || bc > 4096) return GM_NOTSUP;
    if (bc == 0 || m == 0 || n == 0) return 0;
    if (!Aarray || !Barray || !Carray) return GM_NOTSUP;
    if (gm_cpu_on()) {
        for (i = 0; i < bc && st == 0; i++)
            st = cpu_cbGemmEx(h, ta, tb, m, n, k, alpha, Aarray[i], At, lda,
                              Barray[i], Bt, ldb, beta, Carray[i], Ct, ldc,
                              comp, algo);
        return st;
    }
    size_t pbytes = (size_t)bc * sizeof(void *);
    void **hA = (void **)malloc(pbytes);
    void **hB = (void **)malloc(pbytes);
    void **hC = (void **)malloc(pbytes);
    if (!hA || !hB || !hC) {
        free(hA); free(hB); free(hC);
        return GM_NOTSUP;
    }
    if (gm_gpu_d2h(hA, (unsigned long long)(uintptr_t)Aarray, pbytes) != 0)
        memcpy(hA, Aarray, pbytes);
    if (gm_gpu_d2h(hB, (unsigned long long)(uintptr_t)Barray, pbytes) != 0)
        memcpy(hB, Barray, pbytes);
    if (gm_gpu_d2h(hC, (unsigned long long)(uintptr_t)Carray, pbytes) != 0)
        memcpy(hC, Carray, pbytes);
    for (i = 0; i < bc && st == 0; i++)
        st = cpu_cbGemmEx(h, ta, tb, m, n, k, alpha, hA[i], At, lda, hB[i], Bt,
                          ldb, beta, hC[i], Ct, ldc, comp, algo);
    free(hA); free(hB); free(hC);
    return st;
}
static int cpu_cbSgemmBatched(void *h, int ta, int tb, int m, int n, int k,
                              const float *alpha, const float *const Aarray[],
                              int lda, const float *const Barray[], int ldb,
                              const float *beta, float *const Carray[],
                              int ldc, int bc) {
    return cpu_cbGemmBatchedEx(h, ta, tb, m, n, k, alpha,
                               (const void *const *)Aarray, 0, lda,
                               (const void *const *)Barray, 0, ldb, beta,
                               (void *const *)Carray, 0, ldc, bc, 68, 0);
}
static void host_strsm_one(int side, int uplo, int trans, int diag, int m,
                           int n, float alpha, const float *A, int lda,
                           float *B, int ldb) {
    int i, j, k;
    int is_left = (side == 0);
    int is_upper = (uplo == 1);
    int is_trans = (trans != 0);
    int is_unit = (diag == 1);
    if (alpha == 0.0f) {
        for (j = 0; j < n; j++)
            for (i = 0; i < m; i++)
                B[j * ldb + i] = 0.0f;
        return;
    }
    if (is_left) {
        for (j = 0; j < n; j++) {
            if (alpha != 1.0f)
                for (i = 0; i < m; i++) B[j * ldb + i] *= alpha;
            if (!is_trans) {
                if (is_upper) {
                    for (k = m - 1; k >= 0; k--) {
                        if (B[j * ldb + k] != 0.0f) {
                            if (!is_unit) B[j * ldb + k] /= A[k * lda + k];
                            for (i = 0; i < k; i++)
                                B[j * ldb + i] -= B[j * ldb + k] * A[k * lda + i];
                        }
                    }
                } else {
                    for (k = 0; k < m; k++) {
                        if (B[j * ldb + k] != 0.0f) {
                            if (!is_unit) B[j * ldb + k] /= A[k * lda + k];
                            for (i = k + 1; i < m; i++)
                                B[j * ldb + i] -= B[j * ldb + k] * A[k * lda + i];
                        }
                    }
                }
            } else {
                if (is_upper) {
                    for (i = 0; i < m; i++) {
                        float tmp = B[j * ldb + i];
                        for (k = 0; k < i; k++) tmp -= A[i * lda + k] * B[j * ldb + k];
                        if (!is_unit) tmp /= A[i * lda + i];
                        B[j * ldb + i] = tmp;
                    }
                } else {
                    for (i = m - 1; i >= 0; i--) {
                        float tmp = B[j * ldb + i];
                        for (k = i + 1; k < m; k++) tmp -= A[i * lda + k] * B[j * ldb + k];
                        if (!is_unit) tmp /= A[i * lda + i];
                        B[j * ldb + i] = tmp;
                    }
                }
            }
        }
    } else {
        int eff_upper = is_trans ? !is_upper : is_upper;
        for (j = 0; j < n; j++) {
            int jj = eff_upper ? j : (n - 1 - j);
            if (alpha != 1.0f)
                for (i = 0; i < m; i++) B[jj * ldb + i] *= alpha;
            for (k = 0; k < j; k++) {
                int kk = eff_upper ? k : (n - 1 - k);
                float a_val = is_trans ? A[kk * lda + jj] : A[jj * lda + kk];
                if (a_val != 0.0f)
                    for (i = 0; i < m; i++)
                        B[jj * ldb + i] -= a_val * B[kk * ldb + i];
            }
            if (!is_unit) {
                float d_val = 1.0f / A[jj * lda + jj];
                for (i = 0; i < m; i++) B[jj * ldb + i] *= d_val;
            }
        }
    }
}
static int cpu_cbStrsmBatched(void *h, int side, int uplo, int trans, int diag,
                              int m, int n, const float *alpha,
                              const float *const Aarray[], int lda,
                              float *const Barray[], int ldb, int bc) {
    if (!ckh(h)) return GM_NOTSUP;
    if (bc < 0 || bc > 4096 || m < 0 || n < 0) return GM_NOTSUP;
    if (bc == 0 || m == 0 || n == 0) return 0;
    if (!alpha || !Aarray || !Barray) return GM_NOTSUP;
    float af = *alpha;
    int kdim = (side == 0) ? m : n;
    size_t aspan = ((size_t)(kdim - 1) * (size_t)lda + (size_t)kdim) * sizeof(float);
    size_t bspan = ((size_t)(n - 1) * (size_t)ldb + (size_t)m) * sizeof(float);
    if (gm_cpu_on()) {
        for (int i = 0; i < bc; i++)
            host_strsm_one(side, uplo, trans, diag, m, n, af, Aarray[i], lda,
                           Barray[i], ldb);
        return 0;
    }
    size_t pbytes = (size_t)bc * sizeof(void *);
    const float **hA = (const float **)malloc(pbytes);
    float **hB = (float **)malloc(pbytes);
    float *abuf = (float *)malloc(aspan);
    float *bbuf = (float *)malloc(bspan);
    if (!hA || !hB || !abuf || !bbuf) {
        free(hA); free(hB); free(abuf); free(bbuf);
        return GM_NOTSUP;
    }
    if (gm_gpu_d2h(hA, (unsigned long long)(uintptr_t)Aarray, pbytes) != 0)
        memcpy(hA, Aarray, pbytes);
    if (gm_gpu_d2h(hB, (unsigned long long)(uintptr_t)Barray, pbytes) != 0)
        memcpy(hB, Barray, pbytes);
    int st = 0;
    for (int i = 0; i < bc && st == 0; i++) {
        st = gm_gpu_d2h(abuf, (unsigned long long)(uintptr_t)hA[i], aspan);
        if (!st) st = gm_gpu_d2h(bbuf, (unsigned long long)(uintptr_t)hB[i], bspan);
        if (!st) {
            host_strsm_one(side, uplo, trans, diag, m, n, af, abuf, lda, bbuf, ldb);
            st = gm_gpu_h2d((unsigned long long)(uintptr_t)hB[i], bbuf, bspan);
        }
    }
    free(hA); free(hB); free(abuf); free(bbuf);
    return st ? GM_NOTSUP : 0;
}
#endif

/* ---- installer (idempotent, retries until modules present) ---- */
void gm_cpu_hooks_try(void) {
#ifdef _WIN32
    static LONG done = 0;
    int ok, total = 0, good = 0;
    HMODULE hlt, hcb;
    gm_blas_watch(); /* arm Ldr notification first; install below covers already-loaded */
    if ((!gm_cpu_on() && !gm_gpu_blas_on()) || InterlockedOr(&done, 0)) return;
    gm_cpu_trace("hooks_try\n");
    hlt = (HMODULE)gm_find_blas_mod(1);
    hcb = (HMODULE)gm_find_blas_mod(0);
    /* Probe real versions before inline patches overwrite GetVersion/GetProperty. */
    if (hlt) blas_probe(1, hlt);
    if (hcb) blas_probe(0, hcb);
    lock();
    if (done) {
        unlock();
        return;
    }
#define H(hm, tag, name, fn)                                       \
    do {                                                           \
        total++;                                                   \
        ok = hook_one((hm), (name), (void *)(fn));                 \
        if (ok) good++;                                            \
        if (ok != 1)                                               \
            perflog("hook-miss %s!%s ok=%d\n", (tag), (name), ok); \
    } while (0)
    H(hlt, "cublasLt", "cublasLtCreate", cpu_LtCreate);
    H(hlt, "cublasLt", "cublasLtDestroy", cpu_LtDestroy);
    H(hlt, "cublasLt", "cublasLtMatmulDescCreate", cpu_LtDescCreate);
    H(hlt, "cublasLt", "cublasLtMatmulDescDestroy", cpu_LtDescDestroy);
    H(hlt, "cublasLt", "cublasLtMatmulDescSetAttribute",
      cpu_LtDescSetAttr);
    H(hlt, "cublasLt", "cublasLtMatrixLayoutCreate", cpu_LtLayoutCreate);
    H(hlt, "cublasLt", "cublasLtMatrixLayoutDestroy",
      cpu_LtLayoutDestroy);
    H(hlt, "cublasLt", "cublasLtMatrixLayoutSetAttribute",
      cpu_LtLayoutSetAttr);
    H(hlt, "cublasLt", "cublasLtMatmulPreferenceCreate",
      cpu_LtPrefCreate);
    H(hlt, "cublasLt", "cublasLtMatmulPreferenceDestroy",
      cpu_LtPrefDestroy);
    H(hlt, "cublasLt", "cublasLtMatmulPreferenceSetAttribute",
      cpu_LtPrefSetAttr);
    H(hlt, "cublasLt", "cublasLtMatmulAlgoGetHeuristic", cpu_LtHeu);
    H(hlt, "cublasLt", "cublasLtMatmulAlgoCheck", cpu_LtAlgoCheck);
    H(hlt, "cublasLt", "cublasLtMatmul", cpu_LtMatmul);
    H(hlt, "cublasLt", "cublasLtGetVersion", cpu_LtGetVersion);
    H(hlt, "cublasLt", "cublasLtGetProperty", cpu_LtGetProperty);
    H(hlt, "cublasLt", "cublasLtMatmulDescGetAttribute",
      cpu_LtDescGetAttr);
    H(hlt, "cublasLt", "cublasLtMatrixLayoutGetAttribute",
      cpu_LtLayoutGetAttr);
    H(hlt, "cublasLt", "cublasLtMatmulPreferenceGetAttribute",
      cpu_LtPrefGetAttr);
    H(hcb, "cublas", "cublasCreate_v2", cpu_cbCreate);
    H(hcb, "cublas", "cublasDestroy_v2", cpu_cbDestroy);
    H(hcb, "cublas", "cublasSetStream_v2", cpu_cbSetStream);
    H(hcb, "cublas", "cublasGetStream_v2", cpu_cbGetStream);
    H(hcb, "cublas", "cublasSetPointerMode_v2", cpu_cbSetPM);
    H(hcb, "cublas", "cublasGetPointerMode_v2", cpu_cbGetPM);
    H(hcb, "cublas", "cublasSetMathMode", cpu_cbSetMath);
    H(hcb, "cublas", "cublasGetMathMode", cpu_cbGetMath);
    H(hcb, "cublas", "cublasSetWorkspace_v2", cpu_cbSetWS);
    H(hcb, "cublas", "cublasSetAtomicsMode", cpu_cbSetAtom);
    H(hcb, "cublas", "cublasGetAtomicsMode", cpu_cbGetAtom);
    H(hcb, "cublas", "cublasGetVersion_v2", cpu_cbGetVersion);
    H(hcb, "cublas", "cublasGetVersion", cpu_cbGetVersion);
    H(hcb, "cublas", "cublasGetProperty", cpu_cbGetProperty);
    H(hcb, "cublas", "cublasGetSmCountTarget", cpu_cbGetSm);
    H(hcb, "cublas", "cublasSetSmCountTarget", cpu_cbSetSm);
    H(hcb, "cublas", "cublasSgemm_v2", cpu_cbSgemm);
    H(hcb, "cublas", "cublasGemmEx", cpu_cbGemmEx);
    H(hcb, "cublas", "cublasGemmStridedBatchedEx", cpu_cbGemmSB);
    H(hcb, "cublas", "cublasSgemmStridedBatched", cpu_cbSgemmSB);
#undef H
    /* done only when a cublas module was present and all its hooks stuck;
     * missing modules (torch without cublas loaded yet) retry later */
    {
        int lt = hlt ? 1 : 0;
        int cb = hcb ? 1 : 0;
        if ((lt || cb) && good == total) {
            done = 1;
            perflog("hooks: %d/%d (lt=%d cb=%d)\n", good, total, lt, cb);
            gm_cpu_trace("hooks done %d/%d\n", good, total);
        }
    }
    unlock();
#else
    (void)0; /* interposed at load; nothing to patch */
#endif
}

#ifndef _WIN32
/* ---- LD_PRELOAD interposers: same entry points hook_one patches on
 * Windows. The loader resolves torch's cublas(Lt) calls to these directly,
 * so no patching or install step is needed. Signatures mirror the real
 * cublas ABI (arg counts/types); bodies forward to the cpu_* handlers. */
extern "C" {
int cublasLtCreate(void **h) { return cpu_LtCreate(h); }
int cublasLtDestroy(void *h) { return cpu_LtDestroy(h); }
int cublasLtMatmulDescCreate(void **d, int comp, int scale) {
    return cpu_LtDescCreate(d, comp, scale);
}
int cublasLtMatmulDescDestroy(void *d) { return cpu_LtDescDestroy(d); }
int cublasLtMatmulDescSetAttribute(void *d, int a, const void *b, size_t n) {
    return cpu_LtDescSetAttr(d, a, b, n);
}
int cublasLtMatrixLayoutCreate(void **l, int t, unsigned long long r,
                               unsigned long long c, long long ld) {
    return cpu_LtLayoutCreate(l, t, r, c, ld);
}
int cublasLtMatrixLayoutDestroy(void *l) { return cpu_LtLayoutDestroy(l); }
int cublasLtMatrixLayoutSetAttribute(void *l, int a, const void *b,
                                     size_t n) {
    return cpu_LtLayoutSetAttr(l, a, b, n);
}
int cublasLtMatmulPreferenceCreate(void **p) { return cpu_LtPrefCreate(p); }
int cublasLtMatmulPreferenceDestroy(void *p) { return cpu_LtPrefDestroy(p); }
int cublasLtMatmulPreferenceSetAttribute(void *p, int a, const void *b,
                                         size_t n) {
    return cpu_LtPrefSetAttr(p, a, b, n);
}
int cublasLtMatmulAlgoGetHeuristic(void *h, void *d, void *al, void *bl,
                                   void *cl, void *dl, void *pr, int req,
                                   void *res, int *ret) {
    return cpu_LtHeu(h, d, al, bl, cl, dl, pr, req, res, ret);
}
int cublasLtMatmulAlgoCheck(void *h, void *d, void *al, void *bl, void *cl,
                            void *dl, void *pr, const void *algo, void *res) {
    return cpu_LtAlgoCheck(h, d, al, bl, cl, dl, pr, algo, res);
}
int cublasLtMatmul(void *h, void *d, const void *al, const void *A, void *al2,
                   const void *B, void *bl, const void *be, const void *C,
                   void *cl, void *D, void *dl, const void *algo, void *ws,
                   size_t wsz, void *st) {
    return cpu_LtMatmul(h, d, al, A, al2, B, bl, be, C, cl, D, dl, algo, ws,
                        wsz, st);
}
int cublasLtGetVersion(int *v) { return cpu_LtGetVersion(v); }
int cublasLtGetProperty(int t, int *v) { return cpu_LtGetProperty(t, v); }
int cublasLtMatmulDescGetAttribute(void *d, int a, void *b, size_t n,
                                   size_t *w) {
    return cpu_LtDescGetAttr(d, a, b, n, w);
}
int cublasLtMatrixLayoutGetAttribute(void *l, int a, void *b, size_t n,
                                     size_t *w) {
    return cpu_LtLayoutGetAttr(l, a, b, n, w);
}
int cublasLtMatmulPreferenceGetAttribute(void *d, int a, void *b, size_t n,
                                         size_t *w) {
    return cpu_LtPrefGetAttr(d, a, b, n, w);
}
int cublasCreate_v2(void **h) { return cpu_cbCreate(h); }
int cublasDestroy_v2(void *h) { return cpu_cbDestroy(h); }
int cublasSetStream_v2(void *h, void *s) { return cpu_cbSetStream(h, s); }
int cublasGetStream_v2(void *h, void **s) { return cpu_cbGetStream(h, s); }
int cublasSetPointerMode_v2(void *h, int m) { return cpu_cbSetPM(h, m); }
int cublasGetPointerMode_v2(void *h, int *m) { return cpu_cbGetPM(h, m); }
int cublasSetMathMode(void *h, int m) { return cpu_cbSetMath(h, m); }
int cublasGetMathMode(void *h, int *m) { return cpu_cbGetMath(h, m); }
int cublasSetWorkspace_v2(void *h, void *ws, size_t n) {
    return cpu_cbSetWS(h, ws, n);
}
int cublasSetAtomicsMode(void *h, int m) { return cpu_cbSetAtom(h, m); }
int cublasGetAtomicsMode(void *h, int *m) { return cpu_cbGetAtom(h, m); }
int cublasGetVersion_v2(void *h, int *v) { return cpu_cbGetVersion(h, v); }
int cublasGetVersion(void *h, int *v) { return cpu_cbGetVersion(h, v); }
int cublasGetProperty(int t, int *v) { return cpu_cbGetProperty(t, v); }
int cublasGetSmCountTarget(void *h, int *v) { return cpu_cbGetSm(h, v); }
int cublasSetSmCountTarget(void *h, int v) { return cpu_cbSetSm(h, v); }
int cublasSgemm_v2(void *h, int ta, int tb, int m, int n, int k,
                    const float *al, const float *A, int lda, const float *B,
                    int ldb, const float *be, float *C, int ldc) {
    return cpu_cbSgemm(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
int cublasGemmEx(void *h, int ta, int tb, int m, int n, int k, const void *al,
                 const void *A, int At, int lda, const void *B, int Bt,
                 int ldb, const void *be, void *C, int Ct, int ldc, int comp,
                 int algo) {
    return cpu_cbGemmEx(h, ta, tb, m, n, k, al, A, At, lda, B, Bt, ldb, be, C,
                        Ct, ldc, comp, algo);
}
int cublasGemmStridedBatchedEx(void *h, int ta, int tb, int m, int n, int k,
                               const void *al, const void *A, int At, int lda,
                               long long sA, const void *B, int Bt, int ldb,
                               long long sB, const void *be, void *C, int Ct,
                               int ldc, long long sC, int bc, int comp,
                               int algo) {
    return cpu_cbGemmSB(h, ta, tb, m, n, k, al, A, At, lda, sA, B, Bt, ldb, sB,
                        be, C, Ct, ldc, sC, bc, comp, algo);
}
int cublasSgemmStridedBatched(void *h, int ta, int tb, int m, int n, int k,
                              const float *al, const float *A, int lda,
                              long long sA, const float *B, int ldb,
                              long long sB, const float *be, float *C,
                              int ldc, long long sC, int bc) {
    return cpu_cbSgemmSB(h, ta, tb, m, n, k, al, A, lda, sA, B, ldb, sB, be, C,
                         ldc, sC, bc);
}
int cublasGemmBatchedEx(void *h, int ta, int tb, int m, int n, int k,
                        const void *al, const void *const Aarray[], int At,
                        int lda, const void *const Barray[], int Bt, int ldb,
                        const void *be, void *const Carray[], int Ct, int ldc,
                        int bc, int comp, int algo) {
    return cpu_cbGemmBatchedEx(h, ta, tb, m, n, k, al, Aarray, At, lda, Barray,
                               Bt, ldb, be, Carray, Ct, ldc, bc, comp, algo);
}
int cublasSgemmBatched(void *h, int ta, int tb, int m, int n, int k,
                       const float *al, const float *const Aarray[], int lda,
                       const float *const Barray[], int ldb, const float *be,
                       float *const Carray[], int ldc, int bc) {
    return cpu_cbSgemmBatched(h, ta, tb, m, n, k, al, Aarray, lda, Barray, ldb,
                              be, Carray, ldc, bc);
}
int cublasStrsmBatched(void *h, int side, int uplo, int trans, int diag, int m,
                       int n, const float *al, const float *const Aarray[],
                       int lda, float *const Barray[], int ldb, int bc) {
    return cpu_cbStrsmBatched(h, side, uplo, trans, diag, m, n, al, Aarray, lda,
                              Barray, ldb, bc);
}
} // extern "C"
#endif // Linux interposers
