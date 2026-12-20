/* Host daemon: GPU backend via dynamic nvcuda (no CUDA link-time dep). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#include <ws2tcpip.h>
#include <ws2spi.h>
#else
#include "host_posix.h"
#endif
#include <setjmp.h>
#include <stdarg.h>

#include "../proto/nvfwd.h"
#include "../proto/lz4_mini.h"
#include "cuda_dyn.h"
#include "deps.h"
#include "gemm_plan.h"
#include "gpu_enum.h"
#include "guard.h"
#include "llm_sup.h"
#include "log.h"
#include "mod_cache.h"
#include "mon.h"
#ifdef NVFWD_PROFILE
#include "../internal/dev/prof.h"
#endif
#include "sched.h"
#include "ver.h"
#include "vk_host.h"
#include "vt_host.h"

static void hlog(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    log_vmsg(LOG_INFO, fmt, ap);
    va_end(ap);
}

static void dlog(const char *fmt, ...)
{
    va_list ap;
    if (log_level() < LOG_DEBUG) return;
    va_start(ap, fmt);
    log_vmsg(LOG_DEBUG, fmt, ap);
    va_end(ap);
}

/* AV guard for raw slot probes: a probed slot may fault on zeroed scratch
 * inputs. VEH + longjmp returns -100 instead of terminating the host. */
static __thread jmp_buf av_jmp;
static __thread volatile int av_armed = 0;
static __thread gm_client_t *tl_cl = NULL;
static __thread uint32_t tl_req_len = 0;
static __thread int32_t tl_last_st = 0;
static __thread int tl_no_reply = 0;
#ifdef _WIN32
static int av_reg = 0;
static LONG CALLBACK av_handler(EXCEPTION_POINTERS *ep) {
    DWORD c = ep->ExceptionRecord->ExceptionCode;
    if (av_armed && (c == EXCEPTION_ACCESS_VIOLATION || c == EXCEPTION_PRIV_INSTRUCTION || c == EXCEPTION_ILLEGAL_INSTRUCTION)) {
        longjmp(av_jmp, 1);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
#endif

/* Host table full: report CUDA out-of-memory to the guest. */
#define CUDA_OOM 2
#define GM_MAP_MAX 65536u
/* g2 (c693 guid, first byte 0xc6) export tables are array-of-pointers:
 * tbl[N] is slot N (NATIVE_GUID reads a host ptr at [0], not a size).
 * All other tables are size-prefixed: tbl[0]=size, tbl[N+1]=slot N. */
static int gm_is_g2(const unsigned char *g) { return g && g[0] == 0xc6; }
/* Denylist: g2 slot 1 dereferences guest-shaped buffers and AVs on every
 * live input. Never resolve it; callers get BAD_MSG with no driver call. */
static int gm_slot_blocked(const unsigned char *g, unsigned slot) { return g && g[0] == 0xc6 && slot == 1; }

static uint64_t next_fake = 0x10000; /* fake handles just need uniqueness */

/* Lookup tables grow lazily from 16 slots so an idle host uses minimal memory.
 * gm_grow fails closed past max and the caller reports CUDA_OOM. */
typedef struct { void **slot; size_t elsz; } gm_col_t;
static int gm_grow(gm_col_t *cols, unsigned ncols, unsigned *cap,
                   unsigned need, unsigned max)
{
    unsigned ncap, i, old;
    if (need < *cap) return 0;
    ncap = *cap ? *cap * 2u : 16u;
    if (ncap > max) ncap = max;
    if (ncap <= *cap || need >= ncap) return -1;
    old = *cap;
    for (i = 0; i < ncols; i++) {
        void *np = realloc(*cols[i].slot, (size_t)ncap * cols[i].elsz);
        if (!np) return -1;
        *cols[i].slot = np;
        /* realloc leaves new slots uninitialized; BSS used to be zero. */
        memset((char *)np + (size_t)old * cols[i].elsz, 0,
               (size_t)(ncap - old) * cols[i].elsz);
    }
    *cap = ncap;
    return 0;
}

/* Single flat maps from fake handle to real driver object (scoped by owner_cid). */
static CUdeviceptr *mem_dev = NULL;
static uint64_t *mem_sz = NULL;
static uint64_t *mem_fake = NULL;
static uint32_t *mem_cid = NULL;
static volatile unsigned mem_n = 0;
static unsigned mem_cap = 0;
static int mem_grow(void)
{
    gm_col_t c[] = {
        { (void **)&mem_dev, sizeof *mem_dev },
        { (void **)&mem_sz, sizeof *mem_sz },
        { (void **)&mem_fake, sizeof *mem_fake },
        { (void **)&mem_cid, sizeof *mem_cid },
    };
    return gm_grow(c, 4, &mem_cap, mem_n, GM_MAP_MAX);
}
/* Mem fakes are sparse (64MB stride >= max block): dense sequential fakes
 * made ranges overlap (0x10380 = run2+0x200 aliased run1+0x207 -> 716),
 * and no match order can disambiguate overlap. Separate counter so other
 * exact-matched handles stay dense. */
/* Start fake device addresses in high canonical VA space (96 TiB) so integer
 * kernel parameters (strides, sizes, counts) never collide with mem_range(). */
static uint64_t mem_fake_next = 0x0000600000000000ULL;
/* Pinned host staging (ops 74-76): fake -> host pointer via next_fake.
 * Cap 256, fail-closed OOM beyond; freed by HOST_FREE or drop_maps. */
#define GM_PIN_MAX 256u
static void **pin_host = NULL;
static CUdeviceptr *pin_dev = NULL; /* mapped ptr cache, 0 until asked */
static uint64_t *pin_fake = NULL;
static uint64_t *pin_sz = NULL;
static uint32_t *pin_cid = NULL;
static unsigned pin_n = 0;
static unsigned pin_cap = 0;
static int pin_grow(void)
{
    gm_col_t c[] = {
        { (void **)&pin_host, sizeof *pin_host },
        { (void **)&pin_dev, sizeof *pin_dev },
        { (void **)&pin_fake, sizeof *pin_fake },
        { (void **)&pin_sz, sizeof *pin_sz },
        { (void **)&pin_cid, sizeof *pin_cid },
    };
    return gm_grow(c, 5, &pin_cap, pin_n, GM_PIN_MAX);
}
static CUmodule *mod_real = NULL;
static uint64_t *mod_fake = NULL;
static uint32_t *mod_cid = NULL;
static volatile unsigned mod_n = 0;
static unsigned mod_cap = 0;
static int mod_grow(void)
{
    gm_col_t c[] = {
        { (void **)&mod_real, sizeof *mod_real },
        { (void **)&mod_fake, sizeof *mod_fake },
        { (void **)&mod_cid, sizeof *mod_cid },
    };
    return gm_grow(c, 3, &mod_cap, mod_n, GM_MAP_MAX);
}
static CUfunction *fn_real = NULL;
static uint64_t *fn_fake = NULL;
static uint64_t *fn_mod = NULL; /* owner module fake */
static uint32_t *fn_cid = NULL;
static volatile unsigned fn_n = 0;
static unsigned fn_cap = 0;
static int fn_grow(void)
{
    gm_col_t c[] = {
        { (void **)&fn_real, sizeof *fn_real },
        { (void **)&fn_fake, sizeof *fn_fake },
        { (void **)&fn_mod, sizeof *fn_mod },
        { (void **)&fn_cid, sizeof *fn_cid },
    };
    return gm_grow(c, 4, &fn_cap, fn_n, GM_MAP_MAX);
}
/* Library path (torch via cuLibraryLoadData/GetKernel/LaunchKernelEx).
 * Blobs stay alive while the library lives (driver may retain the image);
 * freed by LIBRARY_UNLOAD. */
static void **lib_real = NULL;
static uint8_t **lib_blob = NULL;
static uint64_t *lib_fake = NULL;
static uint64_t *lib_size = NULL;
static uint32_t *lib_fnv = NULL;  /* dedup key (memcmp-confirmed) */
static uint64_t *lib_fnv64 = NULL; /* 64-bit dedup key, blob-free */
static uint32_t *lib_ref = NULL;  /* loads sharing this entry */
static uint32_t *lib_cid = NULL;
static volatile unsigned lib_n = 0;
static unsigned lib_cap = 0;
static int lib_grow(void)
{
    gm_col_t c[] = {
        { (void **)&lib_real, sizeof *lib_real },
        { (void **)&lib_blob, sizeof *lib_blob },
        { (void **)&lib_fake, sizeof *lib_fake },
        { (void **)&lib_size, sizeof *lib_size },
        { (void **)&lib_fnv, sizeof *lib_fnv },
        { (void **)&lib_fnv64, sizeof *lib_fnv64 },
        { (void **)&lib_ref, sizeof *lib_ref },
        { (void **)&lib_cid, sizeof *lib_cid },
    };
    return gm_grow(c, 8, &lib_cap, lib_n, GM_MAP_MAX);
}
static void **kern_real = NULL;
static uint64_t *kern_fake = NULL;
static uint64_t *kern_lib = NULL; /* owner lib fake (stable across compacts) */
static uint32_t *kern_cid = NULL;
static volatile unsigned kern_n = 0;
static unsigned kern_cap = 0;
static int kern_grow(void)
{
    gm_col_t c[] = {
        { (void **)&kern_real, sizeof *kern_real },
        { (void **)&kern_fake, sizeof *kern_fake },
        { (void **)&kern_lib, sizeof *kern_lib },
        { (void **)&kern_cid, sizeof *kern_cid },
    };
    return gm_grow(c, 4, &kern_cap, kern_n, GM_MAP_MAX);
}
static int gm_explogged = 0;
/* Retain-on-demand per client: create an explicit ctx so drop <id> can
 * destroy it cleanly without wedging other clients. Fall back to primary ctx
 * if explicit create fails. */
static int gm_is_fault(int32_t st);

static void ensure_cl_ctx_dev(gm_client_t *cl, int dev)
{
    void *c0 = NULL;
    int exp = 0;
    CUdevice cudev = 0;
    if (!cl) return;
    if (dev < 0 || (unsigned)dev >= GM_MAX_DEVS) dev = 0;
    cl->dev_idx = dev;
    if (cl->ctxs[dev]) {
        cl->ctx = cl->ctxs[dev];
        cl->retained_ctx = cl->retained_ctxs[dev];
        cl->ctx_explicit = cl->ctx_explicits[dev];
        if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(cl->ctxs[dev]);
        return;
    }
    if (p_cuDeviceGet && p_cuDeviceGet(&cudev, dev) != 0) cudev = dev;
    if (p_cuCtxCreate_v2) {
        int cc = (int)p_cuCtxCreate_v2(&c0, 0, cudev);
        {
            static int lastcc = -999;
            if (cc != lastcc) {
                hlog("ctx explicit dev=%d create=%p rc=%d\n", dev, (void *)p_cuCtxCreate_v2, cc);
                lastcc = cc;
            }
        }
        if (cc == 0 && c0) exp = 1;
        else c0 = NULL;
    }
    if (!c0 && p_cuDevicePrimaryCtxRetain) {
        int pr = (int)p_cuDevicePrimaryCtxRetain(&c0, cudev);
        if (pr != 0) {
            if (gm_is_fault(pr) && p_cuDevicePrimaryCtxReset)
                p_cuDevicePrimaryCtxReset(cudev);
            if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(NULL);
            c0 = NULL;
            p_cuDevicePrimaryCtxRetain(&c0, cudev);
        }
    }
    cl->ctxs[dev] = c0;
    cl->ctx_explicits[dev] = exp;
    if (!exp && c0 && !cl->retained_ctxs[dev]) cl->retained_ctxs[dev] = c0;
    cl->ctx = c0;
    cl->ctx_explicit = exp;
    cl->retained_ctx = cl->retained_ctxs[dev];
    if (c0 && p_cuCtxSetCurrent) p_cuCtxSetCurrent(c0);
    if (c0 && !gm_explogged) {
        hlog("ctx established dev=%d explicit=%d ctx=%p\n", dev, exp, c0);
        gm_explogged = 1;
    }
}

static void ensure_cl_ctx(gm_client_t *cl)
{
    ensure_cl_ctx_dev(cl, cl ? cl->dev_idx : 0);
}

#define GM_STREAM_MAP_MAX 64
static void **stream_real = NULL;
static uint64_t *stream_fake = NULL;
static uint32_t *stream_cid = NULL;
static volatile unsigned stream_n = 0;
static unsigned stream_cap = 0;
static int stream_grow(void)
{
    gm_col_t c[] = {
        { (void **)&stream_real, sizeof *stream_real },
        { (void **)&stream_fake, sizeof *stream_fake },
        { (void **)&stream_cid, sizeof *stream_cid },
    };
    return gm_grow(c, 3, &stream_cap, stream_n, GM_STREAM_MAP_MAX);
}

#define GM_EVENT_MAP_MAX 64
static void **event_real = NULL;
static uint64_t *event_fake = NULL;
static uint32_t *event_cid = NULL;
static volatile unsigned event_n = 0;
static unsigned event_cap = 0;
static int event_grow(void)
{
    gm_col_t c[] = {
        { (void **)&event_real, sizeof *event_real },
        { (void **)&event_fake, sizeof *event_fake },
        { (void **)&event_cid, sizeof *event_cid },
    };
    return gm_grow(c, 3, &event_cap, event_n, GM_EVENT_MAP_MAX);
}

#define GM_GRAPH_MAP_MAX 4096u
static void **graph_real = NULL;
static uint64_t *graph_fake = NULL;
static uint32_t *graph_cid = NULL;
static volatile unsigned graph_n = 0;
static unsigned graph_cap = 0;
static int graph_grow(void)
{
    gm_col_t c[] = {
        { (void **)&graph_real, sizeof *graph_real },
        { (void **)&graph_fake, sizeof *graph_fake },
        { (void **)&graph_cid, sizeof *graph_cid },
    };
    return gm_grow(c, 3, &graph_cap, graph_n, GM_GRAPH_MAP_MAX);
}

static void **gexec_real = NULL;
static uint64_t *gexec_fake = NULL;
static uint32_t *gexec_cid = NULL;
static volatile unsigned gexec_n = 0;
static unsigned gexec_cap = 0;
static int gexec_grow(void)
{
    gm_col_t c[] = {
        { (void **)&gexec_real, sizeof *gexec_real },
        { (void **)&gexec_fake, sizeof *gexec_fake },
        { (void **)&gexec_cid, sizeof *gexec_cid },
    };
    return gm_grow(c, 3, &gexec_cap, gexec_n, GM_GRAPH_MAP_MAX);
}

static void gm_tables_free(void)
{
    free(mem_dev); mem_dev = NULL;
    free(mem_sz); mem_sz = NULL;
    free(mem_fake); mem_fake = NULL;
    free(mem_cid); mem_cid = NULL;
    mem_cap = 0;
    free(pin_host); pin_host = NULL;
    free(pin_dev); pin_dev = NULL;
    free(pin_fake); pin_fake = NULL;
    free(pin_sz); pin_sz = NULL;
    free(pin_cid); pin_cid = NULL;
    pin_cap = 0;
    free(mod_real); mod_real = NULL;
    free(mod_fake); mod_fake = NULL;
    free(mod_cid); mod_cid = NULL;
    mod_cap = 0;
    free(fn_real); fn_real = NULL;
    free(fn_fake); fn_fake = NULL;
    free(fn_mod); fn_mod = NULL;
    free(fn_cid); fn_cid = NULL;
    fn_cap = 0;
    free(lib_real); lib_real = NULL;
    free(lib_blob); lib_blob = NULL;
    free(lib_fake); lib_fake = NULL;
    free(lib_size); lib_size = NULL;
    free(lib_fnv); lib_fnv = NULL;
    free(lib_fnv64); lib_fnv64 = NULL;
    free(lib_ref); lib_ref = NULL;
    free(lib_cid); lib_cid = NULL;
    lib_cap = 0;
    free(kern_real); kern_real = NULL;
    free(kern_fake); kern_fake = NULL;
    free(kern_lib); kern_lib = NULL;
    free(kern_cid); kern_cid = NULL;
    kern_cap = 0;
    free(stream_real); stream_real = NULL;
    free(stream_fake); stream_fake = NULL;
    free(stream_cid); stream_cid = NULL;
    stream_cap = 0;
    free(event_real); event_real = NULL;
    free(event_fake); event_fake = NULL;
    free(event_cid); event_cid = NULL;
    event_cap = 0;
    free(graph_real); graph_real = NULL;
    free(graph_fake); graph_fake = NULL;
    free(graph_cid); graph_cid = NULL;
    graph_cap = 0;
    free(gexec_real); gexec_real = NULL;
    free(gexec_fake); gexec_fake = NULL;
    free(gexec_cid); gexec_cid = NULL;
    gexec_cap = 0;
}

static void gm_gemm_reset(void);
static void gm_lt_reset(void);
static void gm_cudnn_reset(void);
static void gm_gemm_reset_if(void *ctx);
static void gm_lt_reset_if(void *ctx);
static void gm_cudnn_reset_if(void *ctx);

typedef enum {
    GM_RES_CLEAN = 0,
    GM_RES_POISON = 1
} gm_res_mode_t;

static int gm_mc_unload_mod(void *m)
{
    return (cu_avail && p_cuModuleUnload) ? (int)p_cuModuleUnload(m) : 0;
}

static int gm_mc_unload_lib(void *lib)
{
    return (cu_avail && p_cuLibraryUnload) ? (int)p_cuLibraryUnload(lib) : 0;
}

static void gm_mc_ctx_free(void *ctx, int is_exp, int dev_idx)
{
    if (!cu_avail || !ctx) return;
    if (guard_any_ctx(NULL, ctx)) return;
    if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(ctx);
    gm_gemm_reset_if(ctx);
    gm_cudnn_reset_if(ctx);
    gm_lt_reset_if(ctx);
    if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(NULL);
    if (is_exp && p_cuCtxDestroy) {
        p_cuCtxDestroy(ctx);
    } else if (!is_exp && p_cuDevicePrimaryCtxReset) {
        CUdevice cudev = dev_idx;
        if (p_cuDeviceGet) p_cuDeviceGet(&cudev, dev_idx);
        p_cuDevicePrimaryCtxReset(cudev);
    }
}

#define GM_VRAM_POOL_CAP 32u
#define GM_VRAM_POOL_ITEM_MAX (16ULL * 1024ULL * 1024ULL)
#define GM_VRAM_POOL_TOTAL_MAX (64ULL * 1024ULL * 1024ULL)
typedef struct { CUdeviceptr d; uint64_t sz; int dev; } gm_vpool_ent_t;
static gm_vpool_ent_t g_vpool[GM_VRAM_POOL_CAP];
static unsigned g_vpool_n = 0;
static uint64_t g_vpool_bytes = 0;

static CUdeviceptr gm_vram_pool_pop(int dev, uint64_t sz)
{
    unsigned i;
    int best = -1;
    uint64_t best_sz = 0;
    for (i = 0; i < g_vpool_n; i++) {
        if (g_vpool[i].dev == dev && g_vpool[i].sz >= sz &&
            g_vpool[i].sz <= sz * 2ULL) {
            if (best < 0 || g_vpool[i].sz < best_sz) {
                best = (int)i;
                best_sz = g_vpool[i].sz;
            }
        }
    }
    if (best < 0) return 0;
    {
        CUdeviceptr d = g_vpool[best].d;
        g_vpool_bytes -= g_vpool[best].sz;
        g_vpool_n--;
        g_vpool[best] = g_vpool[g_vpool_n];
        return d;
    }
}

static int gm_vram_pool_push(int dev, CUdeviceptr d, uint64_t sz)
{
    if (!d || sz == 0 || sz > GM_VRAM_POOL_ITEM_MAX) return 0;
    if (g_vpool_n >= GM_VRAM_POOL_CAP || g_vpool_bytes + sz > GM_VRAM_POOL_TOTAL_MAX)
        return 0;
    g_vpool[g_vpool_n].d = d;
    g_vpool[g_vpool_n].sz = sz;
    g_vpool[g_vpool_n].dev = dev;
    g_vpool_n++;
    g_vpool_bytes += sz;
    return 1;
}

static void gm_vram_pool_drain(void)
{
    unsigned i;
    if (cu_avail && p_cuMemFree_v2) {
        for (i = 0; i < g_vpool_n; i++)
            p_cuMemFree_v2(g_vpool[i].d);
    }
    g_vpool_n = 0;
    g_vpool_bytes = 0;
}

static void gm_drop_maps(void)
{
    unsigned i;
    gm_gemm_reset();
    gm_cudnn_reset();
    guard_lock();
    if (cu_avail) {
        for (i = 0; i < lib_n; i++)
            if (!mod_cache_release(lib_real[i]) && p_cuLibraryUnload)
                p_cuLibraryUnload(lib_real[i]);
        for (i = 0; i < mod_n; i++)
            if (!mod_cache_release(mod_real[i]) && p_cuModuleUnload)
                p_cuModuleUnload(mod_real[i]);
        for (i = 0; i < mem_n; i++)
            if (p_cuMemFree_v2) p_cuMemFree_v2(mem_dev[i]);
        gm_vram_pool_drain();
        for (i = 0; i < pin_n; i++)
            if (p_cuMemFreeHost) p_cuMemFreeHost(pin_host[i]);
        for (i = 0; i < stream_n; i++)
            if (p_cuStreamDestroy_v2) p_cuStreamDestroy_v2(stream_real[i]);
        for (i = 0; i < event_n; i++)
            if (p_cuEventDestroy_v2) p_cuEventDestroy_v2(event_real[i]);
        for (i = 0; i < gexec_n; i++)
            if (p_cuGraphExecDestroy) p_cuGraphExecDestroy(gexec_real[i]);
        for (i = 0; i < graph_n; i++)
            if (p_cuGraphDestroy) p_cuGraphDestroy(graph_real[i]);
    }
    for (i = 0; i < lib_n; i++)
        free(lib_blob[i]);
    gm_tables_free();
    hlog("maps dropped: lib=%u mod=%u mem=%u stream=%u event=%u pin=%u graph=%u exec=%u\n",
         lib_n, mod_n, mem_n, stream_n, event_n, pin_n, graph_n, gexec_n);
    mem_n = mod_n = fn_n = lib_n = kern_n = 0;
    stream_n = event_n = pin_n = graph_n = gexec_n = 0;
    guard_unlock();
}

static void gm_drop_client_res(gm_client_t *cl, uint32_t *out_counts,
                               gm_res_mode_t mode)
{
    uint32_t cid = cl->id;
    void *cctx = cl->ctx;
    unsigned i, nlib = 0, nkern = 0, nmod = 0, nfn = 0;
    unsigned nmem = 0, npin = 0, nstrm = 0, nev = 0;
    int other_pctx = 0;

    guard_lock();
    if (mode != GM_RES_POISON) {
        for (i = 0; i < lib_n;) {
            if (lib_cid[i] != cid) { i++; continue; }
            if (!mod_cache_release(lib_real[i]) && cu_avail && p_cuLibraryUnload)
                p_cuLibraryUnload(lib_real[i]);
            free(lib_blob[i]);
            lib_n--;
            lib_real[i] = lib_real[lib_n];
            lib_blob[i] = lib_blob[lib_n];
            lib_fake[i] = lib_fake[lib_n];
            lib_size[i] = lib_size[lib_n];
            lib_fnv[i] = lib_fnv[lib_n];
            lib_fnv64[i] = lib_fnv64[lib_n];
            lib_ref[i] = lib_ref[lib_n];
            lib_cid[i] = lib_cid[lib_n];
            nlib++;
        }
        for (i = 0; i < kern_n;) {
            if (kern_cid[i] != cid) { i++; continue; }
            kern_n--;
            kern_real[i] = kern_real[kern_n];
            kern_fake[i] = kern_fake[kern_n];
            kern_lib[i] = kern_lib[kern_n];
            kern_cid[i] = kern_cid[kern_n];
            nkern++;
        }
    }
    for (i = 0; i < mod_n;) {
        if (mod_cid[i] != cid) { i++; continue; }
        if (!mod_cache_release(mod_real[i]) && cu_avail && p_cuModuleUnload)
            p_cuModuleUnload(mod_real[i]);
        mod_n--;
        mod_real[i] = mod_real[mod_n];
        mod_fake[i] = mod_fake[mod_n];
        mod_cid[i] = mod_cid[mod_n];
        nmod++;
    }
    for (i = 0; i < fn_n;) {
        if (fn_cid[i] != cid) { i++; continue; }
        fn_n--;
        fn_real[i] = fn_real[fn_n];
        fn_fake[i] = fn_fake[fn_n];
        fn_mod[i] = fn_mod[fn_n];
        fn_cid[i] = fn_cid[fn_n];
        nfn++;
    }
    for (i = 0; i < mem_n;) {
        if (mem_cid[i] != cid) { i++; continue; }
        if (cu_avail && p_cuMemFree_v2) p_cuMemFree_v2(mem_dev[i]);
        guard_sub_alloc(cl, mem_sz[i]);
        mem_n--;
        mem_dev[i] = mem_dev[mem_n];
        mem_sz[i] = mem_sz[mem_n];
        mem_fake[i] = mem_fake[mem_n];
        mem_cid[i] = mem_cid[mem_n];
        nmem++;
    }
    for (i = 0; i < pin_n;) {
        if (pin_cid[i] != cid) { i++; continue; }
        if (cu_avail && p_cuMemFreeHost) p_cuMemFreeHost(pin_host[i]);
        guard_sub_alloc(cl, pin_sz[i]);
        pin_n--;
        pin_host[i] = pin_host[pin_n];
        pin_dev[i] = pin_dev[pin_n];
        pin_fake[i] = pin_fake[pin_n];
        pin_sz[i] = pin_sz[pin_n];
        pin_cid[i] = pin_cid[pin_n];
        npin++;
    }
    for (i = 0; i < stream_n;) {
        if (stream_cid[i] != cid) { i++; continue; }
        if (cu_avail && p_cuStreamDestroy_v2) p_cuStreamDestroy_v2(stream_real[i]);
        stream_n--;
        stream_real[i] = stream_real[stream_n];
        stream_fake[i] = stream_fake[stream_n];
        stream_cid[i] = stream_cid[stream_n];
        nstrm++;
    }
    for (i = 0; i < event_n;) {
        if (event_cid[i] != cid) { i++; continue; }
        if (cu_avail && p_cuEventDestroy_v2) p_cuEventDestroy_v2(event_real[i]);
        event_n--;
        event_real[i] = event_real[event_n];
        event_fake[i] = event_fake[event_n];
        event_cid[i] = event_cid[event_n];
        nev++;
    }
    for (i = 0; i < gexec_n;) {
        if (gexec_cid[i] != cid) { i++; continue; }
        if (cu_avail && p_cuGraphExecDestroy) p_cuGraphExecDestroy(gexec_real[i]);
        gexec_n--;
        gexec_real[i] = gexec_real[gexec_n];
        gexec_fake[i] = gexec_fake[gexec_n];
        gexec_cid[i] = gexec_cid[gexec_n];
    }
    for (i = 0; i < graph_n;) {
        if (graph_cid[i] != cid) { i++; continue; }
        if (cu_avail && p_cuGraphDestroy) p_cuGraphDestroy(graph_real[i]);
        graph_n--;
        graph_real[i] = graph_real[graph_n];
        graph_fake[i] = graph_fake[graph_n];
        graph_cid[i] = graph_cid[graph_n];
    }
    guard_unlock();

    for (i = 0; i < GM_MAX_DEVS; i++) {
        void *dctx = cl->ctxs[i];
        int dexp = cl->ctx_explicits[i];
        int other_cctx = 0;
        if (!dctx) continue;
        if (mode == GM_RES_POISON)
            mod_cache_drop_ctx(dctx);
        other_pctx = (!dexp) ? guard_any_pctx(cl, dctx) : 0;
        other_cctx = mod_cache_has_ctx(dctx) || guard_any_ctx(cl, dctx);
        if (!other_cctx) {
            if (cu_avail && p_cuCtxSetCurrent) p_cuCtxSetCurrent(dctx);
            gm_gemm_reset_if(dctx);
            gm_cudnn_reset_if(dctx);
            gm_lt_reset_if(dctx);
        }
        if (cu_avail) {
            if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(NULL);
            if (dexp && !other_cctx && p_cuCtxDestroy) p_cuCtxDestroy(dctx);
            else if (!dexp && !other_pctx && !other_cctx && p_cuDevicePrimaryCtxReset) {
                CUdevice cudev = (int)i;
                if (p_cuDeviceGet) p_cuDeviceGet(&cudev, (int)i);
                p_cuDevicePrimaryCtxReset(cudev);
            }
        }
        cl->ctxs[i] = NULL;
        cl->retained_ctxs[i] = NULL;
        cl->ctx_explicits[i] = 0;
    }
    if (cu_avail && cctx && p_cuCtxSetCurrent) p_cuCtxSetCurrent(NULL);
    cl->ctx = NULL;
    cl->retained_ctx = NULL;
    cl->ctx_explicit = 0;
    cl->dev_idx = 0;

    if (out_counts) {
        out_counts[0] = nlib; out_counts[1] = nkern; out_counts[2] = nmem;
        out_counts[3] = nmod; out_counts[4] = nfn;   out_counts[5] = nstrm;
        out_counts[6] = nev;
    }
    hlog("client #%u freed: lib=%u mod=%u mem=%u pin=%u stream=%u event=%u\n",
         cid, nlib, nmod, nmem, npin, nstrm, nev);
}

static void gm_drop_client(gm_client_t *cl, int reason)
{
    (void)reason;
    if (!cl) return;
    if (InterlockedCompareExchange(&cl->cleaned, 1, 0) != 0) return;
    guard_cl_close(cl);
    guard_dump_ops(cl);
    gm_drop_client_res(cl, NULL, cl->dropped ? GM_RES_POISON : GM_RES_CLEAN);
    vk_host_client_free(cl);
    guard_cl_done(cl);
    if (guard_active_n() == 0) {
        guard_lock();
        if (mem_n == 0 && pin_n == 0 && mod_n == 0 && fn_n == 0 &&
            lib_n == 0 && kern_n == 0 && stream_n == 0 && event_n == 0)
            gm_tables_free();
        guard_unlock();
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
    }
}

static void gm_client_heal(gm_client_t *cl)
{
    if (!cl) return;
    gm_drop_client_res(cl, NULL, GM_RES_POISON);
    ensure_cl_ctx(cl);
    hlog("ctx-heal client=%u explicit=%d ctx=%p\n",
         cl->id, cl->ctx_explicit, cl->ctx);
}

/* Sticky-fault statuses: the ctx is poisoned, not just the call. */
static int gm_is_fault(int32_t st) {
    return st == 700 || st == 710 || st == 716 || st == 719;
}

/* Launch core shared by LAUNCH_EX (live maps) and REPLAY (temp objects).
 * Ex-first: prefer cuLaunchKernelEx when present, falling back to
 * cuLaunchKernel only when p_cuLaunchKernelEx == NULL. */
static int32_t gm_launch_core(void *kobj, int isk, CUstream s, void **kp,
        uint32_t np, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
        uint32_t by, uint32_t bz, uint32_t shm, int32_t *lst,
        const char *tag) {
    int32_t st;
    (void)tag;
    if (p_cuLaunchKernelEx) {
        gm_launch_config_t cfg;
        memset(&cfg, 0, sizeof cfg);
        cfg.g[0] = gx; cfg.g[1] = gy; cfg.g[2] = gz;
        cfg.g[3] = bx; cfg.g[4] = by; cfg.g[5] = bz;
        cfg.shm = shm;
        cfg.stream = s;
        st = (int32_t)p_cuLaunchKernelEx(&cfg, kobj, np ? kp : NULL, NULL);
    } else if (p_cuLaunchKernel) {
        if (isk) {
            void *uf = NULL;
            int ru = p_cuKernelGetFunction ? (int)p_cuKernelGetFunction(&uf, kobj) : -99;
            hlog("op=%s kfunc rc=%d\n", tag, ru);
            st = (ru == 0 && uf)
                ? (int32_t)p_cuLaunchKernel(uf, gx, gy, gz, bx, by, bz,
                                            shm, s, np ? kp : NULL, NULL)
                : GM_ERR_NOT_SUPPORTED;
        } else {
            st = (int32_t)p_cuLaunchKernel(kobj, gx, gy, gz, bx, by, bz,
                                           shm, s, np ? kp : NULL, NULL);
        }
    } else {
        st = GM_ERR_NOT_SUPPORTED;
    }
    *lst = st;
    if (st == GM_OK && !s)
        st = (int32_t)p_cuCtxSynchronize();
    /* Named streams reply async (no sync here): the single TCP channel
     * serializes op arrival, per-stream device FIFO preserves intra-stream
     * order, cross-stream deps go through STREAM_WAIT_EVENT on real
     * objects, and the sync points stay exact (STREAM/EVENT/CTX sync,
     * sync D2H on the legacy default stream). Faults from async launches
     * surface at the next sync point, where gm_is_fault still heals. */
    return st;
}

static int mem_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < mem_n; i++)
        if (mem_cid[i] == cid && mem_fake[i] == f)
            return (int)i;
    return -1;
}

/* Torch's caching allocator carves sub-segments (fake+offset) from our
 * blocks; 0x10379 = block 0x10179 + 0x200 faulted 716 when passed raw.
 * Exact match first, else range match with byte offset. MEM_FREE keeps
 * mem_idx (whole blocks only). */
static int mem_range(uint32_t cid, uint64_t v, uint64_t *off_out)
{
    unsigned i;
    for (i = 0; i < mem_n; i++)
        if (mem_cid[i] == cid && mem_fake[i] == v) { *off_out = 0; return (int)i; }
    for (i = 0; i < mem_n; i++)
        if (mem_cid[i] == cid && v > mem_fake[i] && v - mem_fake[i] < mem_sz[i]) {
            *off_out = v - mem_fake[i];
            return (int)i;
        }
    return -1;
}

static int gm_mem_resolve(uint32_t cid, uint64_t v, CUdeviceptr *dev_out,
                          uint64_t *rem_out)
{
    uint64_t off = 0;
    int i;
    guard_lock();
    i = mem_range(cid, v, &off);
    if (i < 0) {
        guard_unlock();
        return -1;
    }
    *dev_out = mem_dev[(unsigned)i] + off;
    if (rem_out) *rem_out = mem_sz[(unsigned)i] - off;
    guard_unlock();
    return 0;
}

static int mod_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < mod_n; i++)
        if (mod_cid[i] == cid && mod_fake[i] == f)
            return (int)i;
    return -1;
}

static int fn_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < fn_n; i++)
        if (fn_cid[i] == cid && fn_fake[i] == f)
            return (int)i;
    return -1;
}

static int lib_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < lib_n; i++)
        if (lib_cid[i] == cid && lib_fake[i] == f)
            return (int)i;
    return -1;
}

static int kern_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < kern_n; i++)
        if (kern_cid[i] == cid && kern_fake[i] == f)
            return (int)i;
    return -1;
}

/* Normalized kernel-name compare for the LIB_FIND_KERNEL fallback (mirrors
 * the guest fuzzy rule, equality-only): strip L<digits> template args, drop
 * the leading _Z[NK]+digits mangling prefix. Returns length of the
 * normalized form, or 0 if too short to match safely. */
static unsigned kname_norm(const char *s, char *o, unsigned cap)
{
    unsigned i = 0, j = 0;
    if (!s || !o || cap < 2) return 0;
    while ((s[i] == '_' || s[i] == 'Z' || s[i] == 'N' || s[i] == 'K' ||
            (s[i] >= '0' && s[i] <= '9')) && s[i]) i++;
    while (s[i] && j + 1 < cap) {
        if (s[i] == 'L' && s[i + 1] >= '0' && s[i + 1] <= '9') {
            i++;
            while (s[i] >= '0' && s[i] <= '9') i++;
            continue;
        }
        o[j++] = s[i++];
    }
    o[j] = 0;
    return (j >= 16) ? j : 0;
}

/* Reverse lookup by real driver pointer: enumerate/getbyname dedupe so one
 * real kernel keeps one fake across calls. */
static int kern_idx_by_real(uint32_t cid, void *k)
{
    unsigned i;
    for (i = 0; i < kern_n; i++)
        if (kern_cid[i] == cid && kern_real[i] == k)
            return (int)i;
    return -1;
}

static int stream_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < stream_n; i++)
        if (stream_cid[i] == cid && stream_fake[i] == f)
            return (int)i;
    return -1;
}

static int gm_stream_resolve(uint32_t cid, uint64_t f, CUstream *out)
{
    int i;
    if (f == 0) { *out = NULL; return 0; }
    guard_lock();
    i = stream_idx(cid, f);
    if (i < 0 || !stream_real[(unsigned)i]) {
        guard_unlock();
        return -1;
    }
    *out = (CUstream)stream_real[(unsigned)i];
    guard_unlock();
    return 0;
}

static int event_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < event_n; i++)
        if (event_cid[i] == cid && event_fake[i] == f)
            return (int)i;
    return -1;
}

static int graph_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < graph_n; i++)
        if (graph_cid[i] == cid && graph_fake[i] == f)
            return (int)i;
    return -1;
}

static int gexec_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < gexec_n; i++)
        if (gexec_cid[i] == cid && gexec_fake[i] == f)
            return (int)i;
    return -1;
}

static const char *opname(uint32_t op)
{
    switch (op) {
    case GM_OP_INIT: return "INIT";
    case GM_OP_DEVICE_GET_COUNT: return "DEVICE_GET_COUNT";
    case GM_OP_MEM_ALLOC: return "MEM_ALLOC";
    case GM_OP_MEMCPY_H2D: return "MEMCPY_H2D";
    case GM_OP_MEMCPY_D2H: return "MEMCPY_D2H";
    case GM_OP_MEM_FREE: return "MEM_FREE";
    case GM_OP_LAUNCH_KERNELSTUB: return "LAUNCH_KERNELSTUB";
    case GM_OP_MODULE_LOAD: return "MODULE_LOAD";
    case GM_OP_GET_FUNCTION: return "GET_FUNCTION";
    case GM_OP_LAUNCH_KERNEL: return "LAUNCH_KERNEL";
    case GM_OP_CTX_SET_CURRENT: return "CTX_SET_CURRENT";
    case GM_OP_CTX_SYNCHRONIZE: return "CTX_SYNCHRONIZE";
    case GM_OP_STREAM_CREATE: return "STREAM_CREATE";
    case GM_OP_STREAM_SYNCHRONIZE: return "STREAM_SYNCHRONIZE";
    case GM_OP_STREAM_DESTROY: return "STREAM_DESTROY";
    case GM_OP_EVENT_CREATE: return "EVENT_CREATE";
    case GM_OP_EVENT_RECORD: return "EVENT_RECORD";
    case GM_OP_EVENT_SYNCHRONIZE: return "EVENT_SYNCHRONIZE";
    case GM_OP_EVENT_DESTROY: return "EVENT_DESTROY";
    case GM_OP_STREAM_WAIT_EVENT: return "STREAM_WAIT_EVENT";
    case GM_OP_EVENT_QUERY: return "EVENT_QUERY";
    case GM_OP_STREAM_QUERY: return "STREAM_QUERY";
    case GM_OP_MEMCPY_H2D_ASYNC: return "MEMCPY_H2D_ASYNC";
    case GM_OP_MEMCPY_D2H_ASYNC: return "MEMCPY_D2H_ASYNC";
    case GM_OP_MEMCPY_2D_D2D_ASYNC: return "MEMCPY_2D_D2D_ASYNC";
    case GM_OP_MEMSET_D8_ASYNC: return "MEMSET_D8_ASYNC";
    case GM_OP_FUNC_GET_ATTRIBUTE: return "FUNC_GET_ATTRIBUTE";
    case GM_OP_MODULE_LOAD_DATA_EX: return "MODULE_LOAD_DATA_EX";
    case GM_OP_LIBRARY_LOAD: return "LIBRARY_LOAD";
    case GM_OP_LIBRARY_GET_KERNEL: return "LIBRARY_GET_KERNEL";
    case GM_OP_LAUNCH_KERNEL_EX: return "LAUNCH_KERNEL_EX";
    case GM_OP_LIB_GET_KERNEL_COUNT: return "LIB_GET_KERNEL_COUNT";
    case GM_OP_LIB_ENUM_KERNELS: return "LIB_ENUM_KERNELS";
    case GM_OP_KERNEL_GET_NAME: return "KERNEL_GET_NAME";
    case GM_OP_KERNEL_GET_PARAM_INFO: return "KERNEL_GET_PARAM_INFO";
    case GM_OP_FUNC_GET_NAME: return "FUNC_GET_NAME";
    case GM_OP_FUNC_GET_PARAM_INFO: return "FUNC_GET_PARAM_INFO";
    case GM_OP_LIB_GET_UNIFIED_FUNC: return "LIB_GET_UNIFIED_FUNC";
    case GM_OP_KERNEL_GET_PARAM_COUNT: return "KERNEL_GET_PARAM_COUNT";
    case GM_OP_FUNC_GET_PARAM_COUNT: return "FUNC_GET_PARAM_COUNT";
    case GM_OP_LIB_FIND_KERNEL: return "LIB_FIND_KERNEL";
    case GM_OP_LIBRARY_UNLOAD: return "LIBRARY_UNLOAD";
    case GM_OP_MODULE_UNLOAD: return "MODULE_UNLOAD";
    case GM_OP_SELFTEST: return "SELFTEST";
    case GM_OP_CTX_RESET: return "CTX_RESET";
    case GM_OP_REPLAY_LAUNCH: return "REPLAY_LAUNCH";
    case GM_OP_GEMM: return "GEMM";
    case GM_OP_LTMATMUL: return "LTMATMUL";
    case GM_OP_CUDNN_FWD: return "CUDNN_FWD";
    case GM_OP_CUDNN_BWD_DATA: return "CUDNN_BWD_DATA";
    case GM_OP_CUDNN_BWD_FILTER: return "CUDNN_BWD_FILTER";
    case GM_OP_CUDNN_BN_FWD_TRAIN: return "CUDNN_BN_FWD_TRAIN";
    case GM_OP_CUDNN_BN_FWD_INFER: return "CUDNN_BN_FWD_INFER";
    case GM_OP_CUDNN_BN_BWD: return "CUDNN_BN_BWD";
    case GM_OP_CUDNN_BN_SIZES: return "CUDNN_BN_SIZES";
    case GM_OP_CAP_QUERY: return "CAP_QUERY";
    case GM_OP_MOD_CACHE_QUERY: return "MOD_CACHE_QUERY";
    case GM_OP_VT_HELLO:
    case GM_OP_VT_GET_GPU_INFO:
    case GM_OP_VT_PING:
        return vt_op_name(op);
    case GM_OP_GET_EP: return "GET_EP";
    case GM_OP_MEM_HOST_ALLOC: return "HOST_ALLOC";
    case GM_OP_MEM_HOST_GET_DEV_PTR: return "HOST_GET_DEV_PTR";
    case GM_OP_MEM_HOST_FREE: return "HOST_FREE";
    case GM_OP_TOOLS_BUFFER: return "TOOLS_BUFFER";
    case GM_OP_DRIVER_VERSION: return "DRIVER_VERSION";
    case GM_OP_DEVICE_GET_LUID: return "LUID";
    case GM_OP_DEVICE_GET_PCI_BUS: return "PCI_BUS";
    case GM_OP_SLOT_CALL: return "SLOT_CALL";
    case GM_OP_PROBE7: return "PROBE7";
    case GM_OP_NATIVE_SLOT: return "NATIVE_SLOT";
    case GM_OP_NATIVE_GUID: return "NATIVE_GUID";
    case GM_OP_GET_LOG: return "GET_LOG";
    case GM_OP_DEVICE_GET: return "DEVICE_GET";
    case GM_OP_DEVICE_GET_ATTRIBUTE: return "DEVICE_GET_ATTRIBUTE";
    case GM_OP_PRIMARY_CTX_RETAIN: return "PRIMARY_CTX_RETAIN";
    case GM_OP_DEVICE_GET_NAME: return "DEVICE_GET_NAME";
    case GM_OP_DEVICE_TOTAL_MEM: return "DEVICE_TOTAL_MEM";
    case GM_OP_DEVICE_GET_UUID: return "DEVICE_GET_UUID";
    case GM_OP_DEBUG_IFACE: return "DEBUG_IFACE";
    case GM_OP_READMEM: return "READMEM";
    case GM_OP_G3SLOT0: return "G3SLOT0";
    case GM_OP_G3TABLE: return "G3TABLE";
    case GM_OP_SLOT_BIG: return "SLOT_BIG";
    case GM_OP_MSLOT: return "MSLOT";
    case GM_OP_MSLOT2: return "MSLOT2";
    case GM_OP_DEVINFO: return "DEVINFO";
    case GM_OP_STREAM_BEGIN_CAPTURE: return "STREAM_BEGIN_CAPTURE";
    case GM_OP_STREAM_END_CAPTURE: return "STREAM_END_CAPTURE";
    case GM_OP_STREAM_IS_CAPTURING: return "STREAM_IS_CAPTURING";
    case GM_OP_GRAPH_INSTANTIATE: return "GRAPH_INSTANTIATE";
    case GM_OP_GRAPH_LAUNCH: return "GRAPH_LAUNCH";
    case GM_OP_GRAPH_DESTROY: return "GRAPH_DESTROY";
    case GM_OP_GRAPH_EXEC_DESTROY: return "GRAPH_EXEC_DESTROY";
    case GM_OP_GRAPH_EXEC_UPDATE: return "GRAPH_EXEC_UPDATE";
    default:
        if (op >= GM_OP_VK_BASE && op <= GM_OP_VK_MAX)
            return vk_op_name(op);
        return "UNKNOWN";
    }
}

/* TCP can short-read, so loop until full. */
static int rcall(SOCKET s, void *buf, uint32_t n)
{
    uint32_t got = 0;
    while (got < n) {
        int r = (int)recv(s, (char *)buf + got, (int)(n - got), 0);
        if (r <= 0)
            return -1;
        got += (uint32_t)r;
    }
    return 0;
}

#define GM_CUDA_LAUNCH_TIMEOUT 702
#define GM_VK_ERR_DEVICE_LOST (-4)

static int gm_is_tdr(uint32_t op, int32_t rst, int32_t vk_rc)
{
    if ((op == GM_OP_LAUNCH_KERNEL || op == GM_OP_LAUNCH_KERNEL_EX ||
         op == GM_OP_REPLAY_LAUNCH || op == GM_OP_CTX_SYNCHRONIZE ||
         op == GM_OP_STREAM_SYNCHRONIZE || op == GM_OP_EVENT_SYNCHRONIZE) &&
        rst == GM_CUDA_LAUNCH_TIMEOUT)
        return 1;
    if ((op == GM_OP_VK_QUEUE_SUBMIT || op == GM_OP_VK_QUEUE_WAIT_IDLE ||
         op == GM_OP_VK_WAIT_FENCES) &&
        (vk_rc == GM_VK_ERR_DEVICE_LOST || rst == GM_VK_ERR_DEVICE_LOST))
        return 1;
    return 0;
}

static int32_t gm_pop_async_err(gm_client_t *cl, int32_t st)
{
    int32_t ae;
    if (!cl || !cl->async_err) return st;
    if (st == GM_CUDA_LAUNCH_TIMEOUT) {
        cl->async_err = 0;
        return st;
    }
    ae = cl->async_err;
    cl->async_err = 0;
    return ae;
}

/* Response framing: status int32 first, then the full resp struct, then any
   inline payload. h.len = 4 + sizeof(resp struct) + payload bytes.
   Matches what net_call reads on the guest side. */
static __thread int tl_vsock = 0;
#ifdef _WIN32
static WSPPROC_TABLE g_wsp;
static int g_wsp_on = 0;
#endif

static int reply(SOCKET s, uint32_t op, const void *rb, uint32_t rblen,
                 const void *xd, uint32_t xdlen)
{
    gm_header_t h;
    if (rblen >= sizeof(int32_t)) {
        int32_t rst = 0, vk_rc = 0;
        memcpy(&rst, rb, sizeof(int32_t));
        if (op >= GM_OP_VK_BASE && op <= GM_OP_VK_MAX &&
            rblen >= sizeof(int32_t) * 2u) {
            memcpy(&vk_rc, (const char *)rb + sizeof(int32_t), sizeof(int32_t));
        }
        tl_last_st = rst;
        if (tl_cl) {
            guard_log_op(tl_cl, op, tl_req_len, rst);
            if (gm_is_tdr(op, rst, vk_rc)) {
                log_msg(LOG_INFO,
                        "[guard] tdr/device-lost detected client=#%u op=%s(%u) status=%d vk_rc=%d\n",
                        tl_cl->id, opname(op), op, rst, vk_rc);
                guard_trip_breaker(tl_cl, op, rst ? rst : vk_rc);
            } else {
                guard_on_reply(tl_cl, op, rst);
            }
            if (tl_no_reply && rst != 0 && tl_cl->async_err == 0)
                tl_cl->async_err = rst;
        }
    }
    if (tl_no_reply)
        return 0;
    if (rblen < sizeof(int32_t))
        return -1;
    h.magic = GPUMIXER_MAGIC;
    h.op = op;
    h.len = (uint32_t)sizeof(int32_t) + rblen + xdlen;
    {
        WSABUF vec[4];
        DWORD nvec = 3, idx = 0;
        vec[0].buf = (char *)&h;
        vec[0].len = (ULONG)sizeof h;
        vec[1].buf = (char *)rb;
        vec[1].len = (ULONG)sizeof(int32_t);
        vec[2].buf = (char *)rb;
        vec[2].len = (ULONG)rblen;
        if (xdlen) {
            vec[3].buf = (char *)xd;
            vec[3].len = (ULONG)xdlen;
            nvec = 4;
        }
        while (idx < nvec) {
            DWORD sent = 0;
#ifdef _WIN32
            if (tl_vsock && g_wsp_on) {
                int err = 0;
                if (g_wsp.lpWSPSend(s, &vec[idx], nvec - idx, &sent, 0, NULL, NULL, NULL, &err) != 0 || sent == 0)
                    return -1;
            } else
#endif
            {
                if (WSASend(s, &vec[idx], nvec - idx, &sent, 0, NULL, NULL) != 0 || sent == 0)
                    return -1;
            }
            while (idx < nvec && sent >= vec[idx].len) {
                sent -= vec[idx].len;
                idx++;
            }
            if (idx < nvec && sent > 0) {
                vec[idx].buf += sent;
                vec[idx].len -= sent;
            }
        }
    }
    return 0;
}

/* ---- host-side GEMM (op 73) -------------------------------------------
 * Matrices live in host device memory already: map the guest fakes and run
 * cublas in place. dtype 0 (f32) uses cublasSgemm; dtype 1/2 (fp16/bf16)
 * use cublasGemmEx with CUBLAS_COMPUTE_32F (alpha/beta stay f32) and
 * algo CUBLAS_GEMM_DFALT. cublas is optional; a missing DLL or any cublas error returns
 * 801 so the guest keeps its CPU fallback. */
typedef int32_t (*cublas_create_f)(void **);
typedef int32_t (*cublas_destroy_f)(void *);
typedef int32_t (*cublas_sgemm_f)(void *, int, int, int, int, int,
                                  const float *, const float *, int,
                                  const float *, int, const float *,
                                  float *, int);
typedef int32_t (*cublas_gemmex_f)(void *, int, int, int, int, int,
                                   const void *, const void *, int, int,
                                   const void *, int, int,
                                   const void *, const void *, int, int,
                                   int, int);
static cublas_create_f p_cublasCreate;
static cublas_destroy_f p_cublasDestroy;
static cublas_sgemm_f p_cublasSgemm;
static cublas_gemmex_f p_cublasGemmEx;
static void *gemm_handle;
static int gemm_ready; /* 0 = untried, 1 = ok, -1 = unavailable */
static CUdeviceptr gemm_ones;
static uint64_t gemm_ones_n; /* floats */
static CUdeviceptr gemm_ones16;
static uint64_t gemm_ones16_n; /* halves */
static uint16_t gemm_ones16_pat; /* bit pattern cached in gemm_ones16 */
#define GM_CUDA_R_32F       0
#define GM_CUDA_R_64F       1
#define GM_CUDA_R_16F       2
#define GM_CUDA_R_8I        3
#define GM_CUDA_R_32I       10
#define GM_CUDA_R_16BF      14
#define GM_CUDA_R_8F_E4M3   28
#define GM_CUDA_R_8F_E5M2   29
#define GM_CUDA_R_6F_E2M3   31
#define GM_CUDA_R_6F_E3M2   32
#define GM_CUDA_R_4F_E2M1   33
#define GM_CUBLAS_COMPUTE_32F           68
#define GM_CUBLAS_COMPUTE_64F           70
#define GM_CUBLAS_COMPUTE_32I           72
#define GM_CUBLAS_COMPUTE_32F_FAST_TF32 77
/* Fixed algo 0 (CUBLAS_GEMM_ALGO0) returns NOT_SUPPORTED for some half
 * (trans, shape) combos on tensor-coreless GPUs (TU116: st=15 on a valid
 * T/T half problem Sgemm answers fine). DFALT lets cuBLAS pick. */
#define GM_CUBLAS_GEMM_DFALT (-1)
static CRITICAL_SECTION gemm_cs;
static INIT_ONCE gemm_once = INIT_ONCE_STATIC_INIT;
static int gemm_dbg_flag = -1;

static BOOL CALLBACK gemm_cs_cb(PINIT_ONCE o, PVOID p, PVOID *c)
{
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&gemm_cs);
    return TRUE;
}
static int gemm_dbg(void)
{
    char v[8];
    DWORD n;
    if (gemm_dbg_flag >= 0) return gemm_dbg_flag;
    n = GetEnvironmentVariableA("GM_GEMM_LOG", v, sizeof v);
    gemm_dbg_flag = (n == 1 && v[0] == '1');
    return gemm_dbg_flag;
}
/* First working name wins. The exe dir is searched first by LoadLibrary,
 * so a dropped cublas64_*.dll also works without touching PATH. */
static void *gemm_ctx = NULL;
static void gm_gemm_reset_locked(void)
{
    if (gemm_ones && p_cuMemFree_v2) p_cuMemFree_v2(gemm_ones);
    gemm_ones = 0;
    gemm_ones_n = 0;
    if (gemm_ones16 && p_cuMemFree_v2) p_cuMemFree_v2(gemm_ones16);
    gemm_ones16 = 0;
    gemm_ones16_n = 0;
    gemm_ones16_pat = 0;
    if (gemm_handle && p_cublasDestroy) p_cublasDestroy(gemm_handle);
    gemm_handle = 0;
    gemm_ctx = NULL;
    gemm_ready = 0;
}
static int gemm_load(gm_client_t *cl)
{
    HMODULE h = 0;
    void *handle = 0;
    void *actx = cl ? cl->ctx : NULL;
    if (gemm_ready < 0) return GM_ERR_NOT_SUPPORTED;
    if (gemm_ready > 0) {
        if (gemm_ctx == actx) return GM_OK;
        if (gemm_ctx && p_cuCtxSetCurrent) p_cuCtxSetCurrent(gemm_ctx);
        gm_gemm_reset_locked();
        if (actx && p_cuCtxSetCurrent) p_cuCtxSetCurrent(actx);
    }
    InitOnceExecuteOnce(&gemm_once, gemm_cs_cb, NULL, NULL);
    if (!p_cublasCreate) {
        h = deps_load_newest("cublas64_");
        if (h) {
            p_cublasCreate = (cublas_create_f)(void *)GetProcAddress(h, "cublasCreate_v2");
            if (!p_cublasCreate)
                p_cublasCreate = (cublas_create_f)(void *)GetProcAddress(h, "cublasCreate");
            p_cublasDestroy = (cublas_destroy_f)(void *)GetProcAddress(h, "cublasDestroy_v2");
            if (!p_cublasDestroy)
                p_cublasDestroy = (cublas_destroy_f)(void *)GetProcAddress(h, "cublasDestroy");
            p_cublasSgemm = (cublas_sgemm_f)(void *)GetProcAddress(h, "cublasSgemm_v2");
            if (!p_cublasSgemm)
                p_cublasSgemm = (cublas_sgemm_f)(void *)GetProcAddress(h, "cublasSgemm");
            p_cublasGemmEx = (cublas_gemmex_f)(void *)GetProcAddress(h, "cublasGemmEx_v2");
            if (!p_cublasGemmEx)
                p_cublasGemmEx = (cublas_gemmex_f)(void *)GetProcAddress(h, "cublasGemmEx");
            hlog("gemm: cublas load=%p sgemm=%p gemmex=%p\n",
                 (void *)p_cublasCreate, (void *)p_cublasSgemm,
                 (void *)p_cublasGemmEx);
        }
    }
    if (!p_cublasCreate || !p_cublasSgemm) {
        hlog("gemm: no cublas64_*.dll found\n");
        deps_warn_missing("cublas64");
        if (h) FreeLibrary(h);
        p_cublasCreate = 0;
        p_cublasSgemm = 0;
        gemm_ready = -1;
        return GM_ERR_NOT_SUPPORTED;
    }
    ensure_cl_ctx(cl);
    if (p_cublasCreate(&handle) != 0 || !handle) {
        hlog("gemm: cublasCreate failed\n");
        gemm_ready = -1;
        return GM_ERR_NOT_SUPPORTED;
    }
    gemm_handle = handle;
    gemm_ctx = cl ? cl->ctx : NULL;
    gemm_ready = 1;
    return GM_OK;
}
static void gm_gemm_reset(void)
{
    if (gemm_ready == 0 && !gemm_ones && !gemm_ones16) return;
    InitOnceExecuteOnce(&gemm_once, gemm_cs_cb, NULL, NULL);
    EnterCriticalSection(&gemm_cs);
    gm_gemm_reset_locked();
    LeaveCriticalSection(&gemm_cs);
    gm_lt_reset(); /* Lt handle belongs to the dead ctx too (own lock) */
}
static void gm_gemm_reset_if(void *ctx)
{
    if (gemm_ready == 0 && !gemm_ones && !gemm_ones16) return;
    InitOnceExecuteOnce(&gemm_once, gemm_cs_cb, NULL, NULL);
    EnterCriticalSection(&gemm_cs);
    if (gemm_ctx == ctx) gm_gemm_reset_locked();
    LeaveCriticalSection(&gemm_cs);
}
/* Device ones vector, grown on demand. */
static int gemm_ones_get(uint64_t n, CUdeviceptr *out)
{
    CUdeviceptr d = 0;
    float *h;
    uint64_t i;
    if (gemm_ones && gemm_ones_n >= n) { *out = gemm_ones; return 0; }
    if (gemm_ones && p_cuMemFree_v2) p_cuMemFree_v2(gemm_ones);
    gemm_ones = 0;
    gemm_ones_n = 0;
    h = (float *)malloc((size_t)n * 4);
    if (!h) return GM_ERR_NOT_SUPPORTED;
    for (i = 0; i < n; i++) h[i] = 1.0f;
    if (p_cuMemAlloc_v2(&d, n * 4) != 0 ||
        p_cuMemcpyHtoD_v2(d, h, n * 4) != 0) {
        if (d && p_cuMemFree_v2) p_cuMemFree_v2(d);
        free(h);
        return GM_ERR_NOT_SUPPORTED;
    }
    free(h);
    gemm_ones = d;
    gemm_ones_n = n;
    *out = d;
    return 0;
}
/* Half/bf16 ones vector for the 16-bit bias second-GEMM. pat selects the
 * 1.0 encoding: 0x3C00 fp16, 0x3F80 bf16. */
static int gemm_ones16_get(uint64_t n, CUdeviceptr *out, uint16_t pat)
{
    CUdeviceptr d = 0;
    uint16_t *h;
    uint64_t i;
    if (gemm_ones16 && gemm_ones16_n >= n && gemm_ones16_pat == pat) { *out = gemm_ones16; return 0; }
    if (gemm_ones16 && p_cuMemFree_v2) p_cuMemFree_v2(gemm_ones16);
    gemm_ones16 = 0;
    gemm_ones16_n = 0;
    gemm_ones16_pat = 0;
    h = (uint16_t *)malloc((size_t)n * 2);
    if (!h) return GM_ERR_NOT_SUPPORTED;
    for (i = 0; i < n; i++) h[i] = pat;
    if (p_cuMemAlloc_v2(&d, n * 2) != 0 ||
        p_cuMemcpyHtoD_v2(d, h, n * 2) != 0) {
        if (d && p_cuMemFree_v2) p_cuMemFree_v2(d);
        free(h);
        return GM_ERR_NOT_SUPPORTED;
    }
    free(h);
    gemm_ones16 = d;
    gemm_ones16_n = n;
    gemm_ones16_pat = pat;
    *out = d;
    return 0;
}
typedef struct {
    int in_dt, out_dt, comp_dt, scale_dt;
    int in_bits, out_bits, min_sm, is_mx;
} gm_dt_spec_t;

typedef union {
    float f;
    double d;
    int32_t i;
} gm_scalar_t;

static int gm_dev_sm(gm_client_t *cl)
{
    int dev = cl ? cl->dev_idx : 0, cudev = 0, maj = 0, min = 0;
    if (!p_cuDeviceGet || !p_cuDeviceGetAttribute) return 0;
    if (p_cuDeviceGet(&cudev, dev) != 0) return 0;
    if (p_cuDeviceGetAttribute(&maj, 75, cudev) != 0) return 0;
    if (p_cuDeviceGetAttribute(&min, 76, cudev) != 0) min = 0;
    return maj * 10 + min;
}

static int gm_dt_spec(uint32_t dtype, gm_dt_spec_t *out)
{
    static const gm_dt_spec_t tbl[] = {
        { GM_CUDA_R_32F,     GM_CUDA_R_32F,     GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F, 32, 32,   0, 0 },
        { GM_CUDA_R_16F,     GM_CUDA_R_16F,     GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F, 16, 16,   0, 0 },
        { GM_CUDA_R_16BF,    GM_CUDA_R_16BF,    GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F, 16, 16,   0, 0 },
        { GM_CUDA_R_8F_E4M3, GM_CUDA_R_8F_E4M3, GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F,  8,  8,  89, 0 },
        { GM_CUDA_R_8F_E5M2, GM_CUDA_R_8F_E5M2, GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F,  8,  8,  89, 0 },
        { GM_CUDA_R_6F_E2M3, GM_CUDA_R_6F_E2M3, GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F,  6,  6, 100, 0 },
        { GM_CUDA_R_4F_E2M1, GM_CUDA_R_4F_E2M1, GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F,  4,  4, 100, 0 },
        { GM_CUDA_R_64F,     GM_CUDA_R_64F,     GM_CUBLAS_COMPUTE_64F,           GM_CUDA_R_64F, 64, 64,   0, 0 },
        { GM_CUDA_R_32F,     GM_CUDA_R_32F,     GM_CUBLAS_COMPUTE_32F_FAST_TF32, GM_CUDA_R_32F, 32, 32,   0, 0 },
        { GM_CUDA_R_8I,      GM_CUDA_R_32I,     GM_CUBLAS_COMPUTE_32I,           GM_CUDA_R_32I,  8, 32,  61, 0 },
        { GM_CUDA_R_8F_E4M3, GM_CUDA_R_32F,     GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F,  8, 32, 100, 1 },
        { GM_CUDA_R_8F_E5M2, GM_CUDA_R_32F,     GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F,  8, 32, 100, 1 },
        { GM_CUDA_R_6F_E3M2, GM_CUDA_R_32F,     GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F,  6, 32, 100, 1 },
        { GM_CUDA_R_4F_E2M1, GM_CUDA_R_32F,     GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F,  4, 32, 100, 1 },
        { GM_CUDA_R_8I,      GM_CUDA_R_32I,     GM_CUBLAS_COMPUTE_32I,           GM_CUDA_R_32I,  8, 32, 100, 1 },
        { GM_CUDA_R_16F,     GM_CUDA_R_32F,     GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F, 16, 32,   0, 0 },
        { GM_CUDA_R_16BF,    GM_CUDA_R_32F,     GM_CUBLAS_COMPUTE_32F,           GM_CUDA_R_32F, 16, 32,  80, 0 }
    };
    if (dtype >= (uint32_t)(sizeof tbl / sizeof tbl[0])) return -1;
    *out = tbl[dtype];
    return 0;
}

static void gm_pack_scalar(int scale_dt, float v, gm_scalar_t *out)
{
    if (scale_dt == GM_CUDA_R_64F) out->d = (double)v;
    else if (scale_dt == GM_CUDA_R_32I) out->i = (int32_t)v;
    else out->f = v;
}
static int gemm_span_bits(uint64_t rem, uint64_t elems, int bits)
{
    uint64_t bytes;
    if (elems == 0 || bits <= 0) return 0;
    if (elems > (UINT64_MAX - 7u) / (uint64_t)bits) return 0;
    bytes = (elems * (uint64_t)bits + 7u) / 8u;
    return bytes <= rem;
}
static int32_t gemm_run(gm_client_t *cl, gm_req_gemm_t *q)
{
    CUdeviceptr adev = 0, bdev = 0, ddev = 0, bvdev = 0;
    uint64_t arem = 0, brem = 0, drem = 0, bvrem = 0;
    uint64_t aspan, bspan, dspan;
    gm_gemm_plan_t pl;
    gm_dt_spec_t sp;
    gm_scalar_t al, be, one;
    CUdeviceptr ones = 0;
    int32_t st;
    int use_sgemm;
    uint32_t cid = cl ? cl->id : 0;
    if (!q || q->alpha == 0.0f) return GM_ERR_NOT_SUPPORTED;
    if (gm_dt_spec(q->dtype, &sp) != 0 || sp.is_mx) return GM_ERR_NOT_SUPPORTED;
    if (sp.min_sm > 0 && gm_dev_sm(cl) < sp.min_sm) return GM_ERR_NOT_SUPPORTED;
    if (gm_gemm_plan(q, &pl)) return GM_ERR_NOT_SUPPORTED;
    if (q->beta != 0.0f) {
        /* cublasSgemm has no separate C output; guest handles the blend. */
        if (q->c != q->d || q->ldc != q->ldd) return GM_ERR_NOT_SUPPORTED;
    } else {
        q->c = q->d;
        q->ldc = q->ldd;
    }
    if (gm_mem_resolve(cid, q->a, &adev, &arem) ||
        gm_mem_resolve(cid, q->b, &bdev, &brem) ||
        gm_mem_resolve(cid, q->d, &ddev, &drem))
        return GM_ERR_NOT_SUPPORTED;
    aspan = q->trans_a ? (uint64_t)(q->k - 1) * (uint64_t)q->lda + q->m
                       : (uint64_t)(q->m - 1) * (uint64_t)q->lda + q->k;
    bspan = q->trans_b ? (uint64_t)(q->n - 1) * (uint64_t)q->ldb + q->k
                       : (uint64_t)(q->k - 1) * (uint64_t)q->ldb + q->n;
    dspan = (uint64_t)(q->m - 1) * (uint64_t)q->ldd + q->n;
    if (!gemm_span_bits(arem, aspan, sp.in_bits) ||
        !gemm_span_bits(brem, bspan, sp.in_bits) ||
        !gemm_span_bits(drem, dspan, sp.out_bits))
        return GM_ERR_NOT_SUPPORTED;
    if (q->bias) {
        if (q->dtype > GM_DTYPE_BF16 && q->dtype != GM_DTYPE_TF32)
            return GM_ERR_NOT_SUPPORTED;
        if (gm_mem_resolve(cid, q->bias, &bvdev, &bvrem) ||
            !gemm_span_bits(bvrem, q->m, sp.out_bits))
            return GM_ERR_NOT_SUPPORTED;
    }
    use_sgemm = (q->dtype == GM_DTYPE_F32);
    InitOnceExecuteOnce(&gemm_once, gemm_cs_cb, NULL, NULL);
    EnterCriticalSection(&gemm_cs);
    if (gemm_load(cl) ||
        (q->bias && (sp.in_dt == GM_CUDA_R_32F
            ? gemm_ones_get(q->n, &ones)
            : gemm_ones16_get(q->n, &ones, sp.in_dt == GM_CUDA_R_16BF ? 0x3F80 : 0x3C00))) ||
        (!use_sgemm && !p_cublasGemmEx)) {
        LeaveCriticalSection(&gemm_cs);
        return GM_ERR_NOT_SUPPORTED;
    }
    gm_pack_scalar(sp.scale_dt, q->alpha, &al);
    gm_pack_scalar(sp.scale_dt, q->beta, &be);
    gm_pack_scalar(sp.scale_dt, 1.0f, &one);
    {
        const void *A = (const void *)(uintptr_t)adev;
        const void *B = (const void *)(uintptr_t)bdev;
        const void *m1 = pl.first_is_b ? B : A;
        const void *m2 = pl.first_is_b ? A : B;
        void *D = (void *)(uintptr_t)ddev;
        if (use_sgemm) {
            st = p_cublasSgemm(gemm_handle, pl.op_first, pl.op_second,
                               pl.m, pl.n, pl.k, &al.f, m1, pl.ld_first,
                               m2, pl.ld_second, &be.f, D, pl.ld_out);
        } else {
            st = p_cublasGemmEx(gemm_handle, pl.op_first, pl.op_second,
                                pl.m, pl.n, pl.k, &al, m1, sp.in_dt,
                                pl.ld_first, m2, sp.in_dt, pl.ld_second,
                                &be, D, sp.out_dt, pl.ld_out,
                                sp.comp_dt, GM_CUBLAS_GEMM_DFALT);
        }
        if (st == 0 && q->bias) {
            const void *bv = (const void *)(uintptr_t)bvdev;
            const void *ov = (const void *)(uintptr_t)ones;
            const void *bm1 = pl.bias_first_is_bias ? bv : ov;
            const void *bm2 = pl.bias_first_is_bias ? ov : bv;
            if (use_sgemm) {
                st = p_cublasSgemm(gemm_handle, GM_OP_N, GM_OP_N, pl.bm, pl.bn,
                                   1, &one.f, bm1, pl.bld_first, bm2,
                                   pl.bld_second, &one.f, D, pl.ld_out);
            } else {
                st = p_cublasGemmEx(gemm_handle, GM_OP_N, GM_OP_N, pl.bm, pl.bn,
                                    1, &one, bm1, sp.in_dt, pl.bld_first, bm2,
                                    sp.in_dt, pl.bld_second, &one, D, sp.out_dt,
                                    pl.ld_out, sp.comp_dt, GM_CUBLAS_GEMM_DFALT);
            }
        }
        if (st == 0) st = (int32_t)p_cuCtxSynchronize();
        if (st != 0) {
            hlog("gemm: cublas/sync failed st=%d m=%u n=%u k=%u dtype=%u ta=%d tb=%d la=%lld lb=%lld ld=%lld a=%f b=%f bias=%d\n",
                 st, q->m, q->n, q->k, q->dtype, q->trans_a, q->trans_b,
                 (long long)q->lda, (long long)q->ldb, (long long)q->ldd,
                 q->alpha, q->beta, q->bias ? 1 : 0);
            st = GM_ERR_NOT_SUPPORTED;
        }
    }
    LeaveCriticalSection(&gemm_cs);
    if (gemm_dbg())
        hlog("gemm ok m=%u n=%u k=%u ta=%d tb=%d out=%u dt=%u a=%llx b=%llx d=%llx\n",
             q->m, q->n, q->k, q->trans_a, q->trans_b, q->out_row, q->dtype,
             (unsigned long long)q->a, (unsigned long long)q->b,
             (unsigned long long)q->d);
    return st;
}

/* ---- host-side cublasLtMatmul (op 88) -------------------------------
 * Same wire convention as op 73, but descriptors are built per call from
 * the req, plus one heuristic algo query per call (max-ws 0: NULL algo alone
 * fails valid configs as st=15, so a real algo is mandatory). cublasLt is optional-bound like cudnn: a
 * missing DLL or symbol fails closed with 801, never a crash. Every
 * reject logs "lt reject <where>" with values (silent 801s cost full
 * debug sessions). */
typedef int32_t (*lt_create_f)(void **);
typedef int32_t (*lt_destroy_f)(void *);
typedef int32_t (*lt_desc_create_f)(void **, int, int);
typedef int32_t (*lt_desc_setattr_f)(void *, int, const void *, size_t);
typedef int32_t (*lt_desc_destroy_f)(void *);
typedef int32_t (*lt_layout_create_f)(void **, int, uint64_t, uint64_t, int64_t);
typedef int32_t (*lt_layout_setattr_f)(void *, int, const void *, size_t);
typedef int32_t (*lt_layout_destroy_f)(void *);
typedef int32_t (*lt_pref_create_f)(void **);
typedef int32_t (*lt_pref_destroy_f)(void *);
typedef int32_t (*lt_pref_setattr_f)(void *, int, const void *, size_t);
/* cublasLtMatmulHeuristicResult_t, header-verified layout: algo[8] u64 +
 * workspaceSize + state + wavesCount + reserved[4] = 96 bytes. */
typedef struct { uint64_t algo[8]; size_t ws; int32_t state; float waves;
                 int32_t res[4]; } lt_heur_t;
typedef int32_t (*lt_algo_heur_f)(void *, void *, void *, void *, void *,
                                  void *, void *, int, void *, int *);
typedef void (*lt_logger_cb_f)(int, const char *, const char *);
typedef int32_t (*lt_logger_setcb_f)(lt_logger_cb_f);
typedef int32_t (*lt_logger_level_f)(int);
typedef int32_t (*lt_logger_mask_f)(int);
typedef int32_t (*lt_matmul_f)(void *, void *, const void *, const void *,
                               void *, const void *, void *, const void *,
                               const void *, void *, void *, void *,
                               const void *, void *, size_t, void *);
static lt_create_f p_ltCreate;
static lt_destroy_f p_ltDestroy;
static lt_desc_create_f p_ltDescCreate;
static lt_desc_setattr_f p_ltDescSetAttr;
static lt_desc_destroy_f p_ltDescDestroy;
static lt_layout_create_f p_ltLayoutCreate;
static lt_layout_setattr_f p_ltLayoutSetAttr;
static lt_layout_destroy_f p_ltLayoutDestroy;
static lt_matmul_f p_ltMatmul;
static lt_pref_create_f p_ltPrefCreate;
static lt_pref_destroy_f p_ltPrefDestroy;
static lt_pref_setattr_f p_ltPrefSetAttr;
static lt_algo_heur_f p_ltAlgoHeur;
static lt_logger_setcb_f p_ltLoggerSetCb;
static lt_logger_level_f p_ltLoggerLevel;
static lt_logger_mask_f p_ltLoggerMask;
/* Last Lt-logger line for matmul post-mortem. Held under lt_cs, read right after. */
static char lt_lastlog[512];
static void lt_logcb(int lvl, const char *fn, const char *msg)
{
    (void)lvl;
    if (!fn) fn = "?";
    if (!msg) msg = "?";
    _snprintf(lt_lastlog, sizeof lt_lastlog - 1, "%s: %.400s", fn, msg);
    lt_lastlog[sizeof lt_lastlog - 1] = 0;
}
static void *lt_handle;
static int lt_ready; /* 0 = untried, 1 = ok, -1 = unavailable */
/* Algo cache: exact-match on (m,n,k,ta,tb,epi,dtype), 8-slot ring.
 * All access under lt_cs. Miss logs once per new shape. */
#define LT_AC_N 8
static struct { uint32_t m, n, k; int ta, tb, epi, dt; uint64_t algo[8];
                int ok; } lt_ac[LT_AC_N];
static unsigned lt_ac_next;
static CRITICAL_SECTION lt_cs;
static INIT_ONCE lt_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK lt_cs_cb(PINIT_ONCE o, PVOID p, PVOID *c)
{
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&lt_cs);
    return TRUE;
}
#define GM_LT_OP_N 0
#define GM_LT_OP_T 1
#define GM_LT_ORDER_COL 0
#define GM_LT_ORDER_ROW 1
#define GM_LT_EPILOGUE_DEFAULT 1
#define GM_LT_EPILOGUE_BIAS 4
/* Attr ids per cublasLtMatmulDescAttributes_t: 0/1/2 are
 * COMPUTE_TYPE/SCALE_TYPE/POINTER_MODE, so TRANSA/TRANSB are 3/4. */
#define GM_LT_DESC_TRANSA 3
#define GM_LT_DESC_TRANSB 4
#define GM_LT_DESC_EPILOGUE 7
#define GM_LT_DESC_BIAS_PTR 8
#define GM_LT_DESC_A_SCALE_PTR 17
#define GM_LT_DESC_B_SCALE_PTR 18
#define GM_LT_DESC_A_SCALE_MODE 31
#define GM_LT_DESC_B_SCALE_MODE 32
#define GM_LT_SCALE_VEC32_UE8M0 2
#define GM_LT_LAYOUT_ORDER 1
static void *lt_ctx = NULL;
static int lt_load(gm_client_t *cl)
{
    HMODULE h = 0;
    void *handle = 0;
    void *actx = cl ? cl->ctx : NULL;
    if (lt_ready < 0) return GM_ERR_NOT_SUPPORTED;
    if (lt_ready > 0) {
        if (lt_ctx == actx) return GM_OK;
        if (lt_ctx && p_cuCtxSetCurrent) p_cuCtxSetCurrent(lt_ctx);
        if (lt_handle && p_ltDestroy) p_ltDestroy(lt_handle);
        lt_handle = 0;
        lt_ctx = NULL;
        lt_ready = 0;
        if (actx && p_cuCtxSetCurrent) p_cuCtxSetCurrent(actx);
    }
    InitOnceExecuteOnce(&lt_once, lt_cs_cb, NULL, NULL);
    if (!p_ltCreate) {
        h = deps_load_newest("cublasLt64_");
        if (h) {
            p_ltCreate = (lt_create_f)(void *)GetProcAddress(h, "cublasLtCreate");
            p_ltDestroy = (lt_destroy_f)(void *)GetProcAddress(h, "cublasLtDestroy");
            p_ltDescCreate = (lt_desc_create_f)(void *)GetProcAddress(h, "cublasLtMatmulDescCreate");
            p_ltDescSetAttr = (lt_desc_setattr_f)(void *)GetProcAddress(h, "cublasLtMatmulDescSetAttribute");
            p_ltDescDestroy = (lt_desc_destroy_f)(void *)GetProcAddress(h, "cublasLtMatmulDescDestroy");
            p_ltLayoutCreate = (lt_layout_create_f)(void *)GetProcAddress(h, "cublasLtMatrixLayoutCreate");
            p_ltLayoutSetAttr = (lt_layout_setattr_f)(void *)GetProcAddress(h, "cublasLtMatrixLayoutSetAttribute");
            p_ltLayoutDestroy = (lt_layout_destroy_f)(void *)GetProcAddress(h, "cublasLtMatrixLayoutDestroy");
            p_ltMatmul = (lt_matmul_f)(void *)GetProcAddress(h, "cublasLtMatmul");
            p_ltPrefCreate = (lt_pref_create_f)(void *)GetProcAddress(h, "cublasLtMatmulPreferenceCreate");
            p_ltPrefDestroy = (lt_pref_destroy_f)(void *)GetProcAddress(h, "cublasLtMatmulPreferenceDestroy");
            p_ltPrefSetAttr = (lt_pref_setattr_f)(void *)GetProcAddress(h, "cublasLtMatmulPreferenceSetAttribute");
            p_ltAlgoHeur = (lt_algo_heur_f)(void *)GetProcAddress(h, "cublasLtMatmulAlgoGetHeuristic");
            /* Logger is optional: older DLLs may lack it; absence only
             * costs diagnostics, never the op. */
            p_ltLoggerSetCb = (lt_logger_setcb_f)(void *)GetProcAddress(h, "cublasLtLoggerSetCallback");
            p_ltLoggerLevel = (lt_logger_level_f)(void *)GetProcAddress(h, "cublasLtLoggerSetLevel");
            p_ltLoggerMask = (lt_logger_mask_f)(void *)GetProcAddress(h, "cublasLtLoggerSetMask");
            hlog("lt: cublasLt create=%p matmul=%p\n",
                 (void *)p_ltCreate, (void *)p_ltMatmul);
        }
    }
    if (!p_ltCreate || !p_ltDestroy || !p_ltDescCreate || !p_ltDescSetAttr ||
        !p_ltDescDestroy || !p_ltLayoutCreate || !p_ltLayoutSetAttr ||
        !p_ltLayoutDestroy || !p_ltMatmul || !p_ltPrefCreate ||
        !p_ltPrefDestroy || !p_ltPrefSetAttr || !p_ltAlgoHeur) {
        hlog("lt reject load: no cublasLt64_*.dll found\n");
        deps_warn_missing("cublasLt64");
        if (h) FreeLibrary(h);
        p_ltCreate = 0; p_ltDestroy = 0; p_ltDescCreate = 0;
        p_ltDescSetAttr = 0; p_ltDescDestroy = 0; p_ltLayoutCreate = 0;
        p_ltLayoutSetAttr = 0; p_ltLayoutDestroy = 0; p_ltMatmul = 0;
        p_ltPrefCreate = 0; p_ltPrefDestroy = 0; p_ltPrefSetAttr = 0;
        p_ltAlgoHeur = 0; p_ltLoggerSetCb = 0; p_ltLoggerLevel = 0;
        p_ltLoggerMask = 0;
        lt_ready = -1;
        return GM_ERR_NOT_SUPPORTED;
    }
    ensure_cl_ctx(cl);
    if (p_ltCreate(&handle) != 0 || !handle) {
        hlog("lt reject load: cublasLtCreate failed\n");
        lt_ready = -1;
        return GM_ERR_NOT_SUPPORTED;
    }
    lt_handle = handle;
    lt_ctx = cl ? cl->ctx : NULL;
    lt_ready = 1;
    /* Errors-only Lt logger: names the real complaint on st!=0. */
    if (p_ltLoggerSetCb && p_ltLoggerLevel && p_ltLoggerMask) {
        p_ltLoggerLevel(1);
        p_ltLoggerMask(1);
        p_ltLoggerSetCb(lt_logcb);
    }
    return GM_OK;
}
static void gm_lt_reset(void)
{
    if (lt_ready == 0 && !lt_handle) return;
    InitOnceExecuteOnce(&lt_once, lt_cs_cb, NULL, NULL);
    EnterCriticalSection(&lt_cs);
    /* Handle belongs to the dead ctx; DLLs stay loaded (load is sticky). */
    lt_handle = 0;
    lt_ctx = NULL;
    lt_ready = 0;
    LeaveCriticalSection(&lt_cs);
}
static void gm_lt_reset_if(void *ctx)
{
    if (lt_ready == 0 && !lt_handle) return;
    InitOnceExecuteOnce(&lt_once, lt_cs_cb, NULL, NULL);
    EnterCriticalSection(&lt_cs);
    if (lt_ctx == ctx) {
        if (lt_handle && p_ltDestroy) p_ltDestroy(lt_handle);
        lt_handle = 0;
        lt_ctx = NULL;
        lt_ready = 0;
    }
    LeaveCriticalSection(&lt_cs);
}
static int32_t lt_run(gm_client_t *cl, gm_req_ltmatmul_t *q)
{
    CUdeviceptr adev = 0, bdev = 0, cdev = 0, ddev = 0, bvdev = 0;
    CUdeviceptr asdev = 0, bsdev = 0;
    uint64_t arem = 0, brem = 0, crem = 0, drem = 0, bvrem = 0;
    uint64_t asrem = 0, bsrem = 0;
    uint64_t aspan, bspan, dspan;
    gm_dt_spec_t sp;
    gm_scalar_t al, be;
    int opa, opb, order, epi;
    void *desc = 0, *la = 0, *lb = 0, *lc = 0, *ld = 0, *pref = 0;
    int32_t st;
    uint32_t cid = cl ? cl->id : 0;
    if (!q) { hlog("lt reject null\n"); return GM_ERR_NOT_SUPPORTED; }
    if (q->alpha == 0.0f) { hlog("lt reject alpha=0\n"); return GM_ERR_NOT_SUPPORTED; }
    if (q->ws != 0 || q->ws_bytes != 0) {
        hlog("lt reject ws=%llx bytes=%llu\n",
             (unsigned long long)q->ws, (unsigned long long)q->ws_bytes);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->epilogue != 0 && q->epilogue != 1 && q->epilogue != 4) {
        hlog("lt reject epilogue=%u\n", q->epilogue);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->epilogue == 4 && q->bias == 0) {
        hlog("lt reject bias-null\n");
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->m == 0 || q->n == 0 || q->k == 0) {
        hlog("lt reject mnk=%u/%u/%u\n", q->m, q->n, q->k);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->m > 0x100000u || q->n > 0x100000u || q->k > 0x100000u) {
        hlog("lt reject huge mnk=%u/%u/%u\n", q->m, q->n, q->k);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->trans_a < 0 || q->trans_a > 1 || q->trans_b < 0 || q->trans_b > 1) {
        hlog("lt reject trans=%d/%d\n", q->trans_a, q->trans_b);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->out_row > 1) { hlog("lt reject out_row=%u\n", q->out_row); return GM_ERR_NOT_SUPPORTED; }
    if (q->lda <= 0 || q->ldb <= 0 || q->ldc <= 0 || q->ldd <= 0) {
        hlog("lt reject ld=%lld/%lld/%lld/%lld\n",
             (long long)q->lda, (long long)q->ldb,
             (long long)q->ldc, (long long)q->ldd);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->ldc != q->ldd) {
        hlog("lt reject ldc!=ldd %lld vs %lld\n",
             (long long)q->ldc, (long long)q->ldd);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (gm_dt_spec(q->dtype, &sp) != 0) {
        hlog("lt reject dtype=%u\n", q->dtype);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (sp.min_sm > 0 && gm_dev_sm(cl) < sp.min_sm) {
        hlog("lt reject dtype=%u min_sm=%d\n", q->dtype, sp.min_sm);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (gm_mem_resolve(cid, q->a, &adev, &arem) ||
        gm_mem_resolve(cid, q->b, &bdev, &brem) ||
        gm_mem_resolve(cid, q->c, &cdev, &crem) ||
        gm_mem_resolve(cid, q->d, &ddev, &drem)) {
        hlog("lt reject unmapped ptr\n");
        return GM_ERR_NOT_SUPPORTED;
    }
    if ((q->a_scale && gm_mem_resolve(cid, q->a_scale, &asdev, &asrem)) ||
        (q->b_scale && gm_mem_resolve(cid, q->b_scale, &bsdev, &bsrem))) {
        hlog("lt reject unmapped scale ptr\n");
        return GM_ERR_NOT_SUPPORTED;
    }
    aspan = (uint64_t)(q->trans_a ? q->k - 1 : q->m - 1) * (uint64_t)q->lda +
            (uint64_t)(q->trans_a ? q->m : q->k);
    bspan = (uint64_t)(q->trans_b ? q->n - 1 : q->k - 1) * (uint64_t)q->ldb +
            (uint64_t)(q->trans_b ? q->k : q->n);
    dspan = (uint64_t)(q->m - 1) * (uint64_t)q->ldd + q->n;
    if (!gemm_span_bits(arem, aspan, sp.in_bits) ||
        !gemm_span_bits(brem, bspan, sp.in_bits) ||
        !gemm_span_bits(crem, dspan, sp.out_bits) ||
        !gemm_span_bits(drem, dspan, sp.out_bits)) {
        hlog("lt reject span m=%u n=%u k=%u lda=%lld ldb=%lld ldd=%lld\n",
             q->m, q->n, q->k, (long long)q->lda,
             (long long)q->ldb, (long long)q->ldd);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->epilogue == 4) {
        if (sp.is_mx || (q->dtype > GM_DTYPE_BF16 && q->dtype != GM_DTYPE_TF32) ||
            gm_mem_resolve(cid, q->bias, &bvdev, &bvrem) ||
            !gemm_span_bits(bvrem, q->m, sp.out_bits)) {
            hlog("lt reject bias-span m=%u\n", q->m);
            return GM_ERR_NOT_SUPPORTED;
        }
    }
    opa = q->trans_a ? GM_LT_OP_T : GM_LT_OP_N;
    opb = q->trans_b ? GM_LT_OP_T : GM_LT_OP_N;
    order = q->out_row ? GM_LT_ORDER_ROW : GM_LT_ORDER_COL;
    epi = (q->epilogue == 4) ? GM_LT_EPILOGUE_BIAS : GM_LT_EPILOGUE_DEFAULT;
    gm_pack_scalar(sp.scale_dt, q->alpha, &al);
    gm_pack_scalar(sp.scale_dt, q->beta, &be);
    InitOnceExecuteOnce(&lt_once, lt_cs_cb, NULL, NULL);
    EnterCriticalSection(&lt_cs);
    st = GM_ERR_NOT_SUPPORTED;
    do {
        const void *A, *B, *C;
        void *D, *bv;
        lt_heur_t heur;
        int32_t cs, nheur = 0;
        uint64_t zerows = 0;
        int got_algo = 0, aci;
        if (lt_load(cl) != GM_OK) { hlog("lt reject load\n"); break; }
        if (p_ltDescCreate(&desc, sp.comp_dt, sp.scale_dt) != 0 || !desc) {
            hlog("lt reject desc-create\n");
            break;
        }
        if (p_ltDescSetAttr(desc, GM_LT_DESC_TRANSA, &opa, 4) != 0 ||
            p_ltDescSetAttr(desc, GM_LT_DESC_TRANSB, &opb, 4) != 0 ||
            p_ltDescSetAttr(desc, GM_LT_DESC_EPILOGUE, &epi, 4) != 0) {
            hlog("lt reject desc-attr ta=%d tb=%d epi=%d\n", opa, opb, epi);
            break;
        }
        if (sp.is_mx || q->scale_mode != 0) {
            int32_t smode = q->scale_mode ? (int32_t)q->scale_mode
                                          : GM_LT_SCALE_VEC32_UE8M0;
            if (p_ltDescSetAttr(desc, GM_LT_DESC_A_SCALE_MODE, &smode, 4) != 0 ||
                p_ltDescSetAttr(desc, GM_LT_DESC_B_SCALE_MODE, &smode, 4) != 0) {
                hlog("lt reject scale-mode=%d\n", smode);
                break;
            }
        }
        if (asdev) {
            const void *asp = (const void *)(uintptr_t)asdev;
            if (p_ltDescSetAttr(desc, GM_LT_DESC_A_SCALE_PTR, &asp, 8) != 0) {
                hlog("lt reject a-scale-ptr\n");
                break;
            }
        }
        if (bsdev) {
            const void *bsp = (const void *)(uintptr_t)bsdev;
            if (p_ltDescSetAttr(desc, GM_LT_DESC_B_SCALE_PTR, &bsp, 8) != 0) {
                hlog("lt reject b-scale-ptr\n");
                break;
            }
        }
        if (q->epilogue == 4) {
            bv = (void *)(uintptr_t)bvdev;
            if (p_ltDescSetAttr(desc, GM_LT_DESC_BIAS_PTR, &bv, 8) != 0) {
                hlog("lt reject bias-ptr\n");
                break;
            }
        }
        if (p_ltLayoutCreate(&la, sp.in_dt, q->trans_a ? q->k : q->m,
                             q->trans_a ? q->m : q->k, q->lda) != 0 || !la ||
            p_ltLayoutCreate(&lb, sp.in_dt, q->trans_b ? q->n : q->k,
                             q->trans_b ? q->k : q->n, q->ldb) != 0 || !lb ||
            p_ltLayoutCreate(&lc, sp.out_dt, q->m, q->n, q->ldc) != 0 || !lc ||
            p_ltLayoutCreate(&ld, sp.out_dt, q->m, q->n, q->ldd) != 0 || !ld) {
            hlog("lt reject layout m=%u n=%u k=%u ta=%d tb=%d dt=%u\n",
                 q->m, q->n, q->k, q->trans_a, q->trans_b, q->dtype);
            break;
        }
        /* Stored forms fold into rows/cols above; order rides the layout
         * (Lt defaults to col-major, so row-major D needs it explicit). */
        if (p_ltLayoutSetAttr(la, GM_LT_LAYOUT_ORDER, &order, 4) != 0 ||
            p_ltLayoutSetAttr(lb, GM_LT_LAYOUT_ORDER, &order, 4) != 0 ||
            p_ltLayoutSetAttr(lc, GM_LT_LAYOUT_ORDER, &order, 4) != 0 ||
            p_ltLayoutSetAttr(ld, GM_LT_LAYOUT_ORDER, &order, 4) != 0) {
            hlog("lt reject layout-order=%d\n", order);
            break;
        }
        A = (const void *)(uintptr_t)adev;
        B = (const void *)(uintptr_t)bdev;
        C = (const void *)(uintptr_t)cdev;
        D = (void *)(uintptr_t)ddev;
        /* Algo cache: exact-match on (m,n,k,ta,tb,epi,dtype), 8-slot ring under
         * lt_cs. Misses run one heuristic query (max-ws 0) and store the
         * algo; hits skip PrefCreate + AlgoGetHeuristic. Miss logs once
         * per new shape (that line is the profile: frequent misses mean
         * the workload is shape-diverse and the cache is useless). */
        memset(&heur, 0, sizeof heur);
        lt_lastlog[0] = 0;
        got_algo = 0;
        if (!sp.is_mx) {
            for (aci = 0; aci < LT_AC_N; aci++) {
                if (lt_ac[aci].ok && lt_ac[aci].m == q->m && lt_ac[aci].n == q->n &&
                    lt_ac[aci].k == q->k && lt_ac[aci].ta == q->trans_a &&
                    lt_ac[aci].tb == q->trans_b && lt_ac[aci].epi == (int)q->epilogue &&
                    lt_ac[aci].dt == (int)q->dtype) {
                    memcpy(heur.algo, lt_ac[aci].algo, sizeof heur.algo);
                    got_algo = 1;
                    break;
                }
            }
        }
        if (!got_algo) {
        if (p_ltPrefCreate(&pref) != 0 || !pref) {
            hlog("lt reject pref-create\n");
            break;
        }
        if (p_ltPrefSetAttr(pref, 1 /*MAX_WORKSPACE_BYTES*/, &zerows, 8) != 0) {
            hlog("lt reject pref-ws\n");
            break;
        }
        cs = p_ltAlgoHeur(lt_handle, desc, la, lb, lc, ld, pref, 1,
                          &heur, &nheur);
        if (cs != 0 || nheur < 1 || heur.state != 0) {
            hlog("lt reject heuristic cs=%d n=%d state=%d m=%u n=%u k=%u epi=%u\n",
                 (int)cs, (int)nheur, (int)heur.state,
                 q->m, q->n, q->k, q->epilogue);
            break;
        }
        if (heur.ws != 0) {
            hlog("lt reject heuristic-ws %llu\n", (unsigned long long)heur.ws);
            break;
        }
        if (!sp.is_mx) { /* store: ring slot, one line per new shape (the profile) */
            unsigned sl = lt_ac_next++ % LT_AC_N;
            lt_ac[sl].m = q->m; lt_ac[sl].n = q->n; lt_ac[sl].k = q->k;
            lt_ac[sl].ta = q->trans_a; lt_ac[sl].tb = q->trans_b;
            lt_ac[sl].epi = (int)q->epilogue; lt_ac[sl].dt = (int)q->dtype;
            memcpy(lt_ac[sl].algo, heur.algo, sizeof lt_ac[sl].algo);
            lt_ac[sl].ok = 1;
            hlog("lt algo miss m=%u n=%u k=%u ta=%d tb=%d epi=%u dt=%u\n",
                 q->m, q->n, q->k, q->trans_a, q->trans_b,
                 q->epilogue, q->dtype);
        }
        }
        cs = p_ltMatmul(lt_handle, desc, &al, A, la, B, lb,
                        &be, C, lc, D, ld, &heur.algo, NULL, 0, NULL);
        if (cs == 0) cs = (int32_t)p_cuCtxSynchronize();
        if (cs != 0) {
            hlog("lt reject matmul st=%d m=%u n=%u k=%u dtype=%u ta=%d tb=%d la=%lld lb=%lld ld=%lld a=%f b=%f epi=%u\n",
                 cs, q->m, q->n, q->k, q->dtype, q->trans_a, q->trans_b,
                 (long long)q->lda, (long long)q->ldb, (long long)q->ldd,
                 q->alpha, q->beta, q->epilogue);
            if (lt_lastlog[0]) hlog("lt log: %s\n", lt_lastlog);
            break;
        }
        st = GM_OK;
    } while (0);
    if (la && p_ltLayoutDestroy) p_ltLayoutDestroy(la);
    if (lb && p_ltLayoutDestroy) p_ltLayoutDestroy(lb);
    if (lc && p_ltLayoutDestroy) p_ltLayoutDestroy(lc);
    if (ld && p_ltLayoutDestroy) p_ltLayoutDestroy(ld);
    if (desc && p_ltDescDestroy) p_ltDescDestroy(desc);
    if (pref && p_ltPrefDestroy) p_ltPrefDestroy(pref);
    LeaveCriticalSection(&lt_cs);
    return st;
}

/* ---- cuDNN v7 conv+BN path (ops 80-86) ---------------------------------
 * Optional-load: cuDNN 9 DLLs are loaded beside the executable. Every symbol
 * is resolved from the first DLL that exports it (layout varies by 9.x), so
 * missing DLLs fail closed with 801. One shared handle + mutex (handles are
 * not thread-safe); descriptors are created per call and destroyed before
 * reply. Supports fp32/IMPLICIT_GEMM/no-workspace; anything else fails 801. */
typedef void *cudnnHandle_t;
typedef void *cudnnTensorDescriptor_t;
typedef void *cudnnFilterDescriptor_t;
typedef void *cudnnConvolutionDescriptor_t;
typedef int32_t (*cudnn_create_f)(cudnnHandle_t *);
typedef int32_t (*cudnn_destroy_f)(cudnnHandle_t);
typedef int32_t (*cudnn_mkdesc_f)(void **);
typedef int32_t (*cudnn_rmdesc_f)(void *);
typedef int32_t (*cudnn_settensor_f)(cudnnTensorDescriptor_t, int, int, const int *, const int *);
typedef int32_t (*cudnn_setfilter_f)(cudnnFilterDescriptor_t, int, int, int, const int *);
typedef int32_t (*cudnn_setconvnd_f)(cudnnConvolutionDescriptor_t, int, const int *, const int *, const int *, int, int);
typedef int32_t (*cudnn_setgroup_f)(cudnnConvolutionDescriptor_t, int);
typedef int32_t (*cudnn_setmath_f)(cudnnConvolutionDescriptor_t, int);
typedef int32_t (*cudnn_conv_fwd_f)(cudnnHandle_t, const void *, cudnnTensorDescriptor_t, const void *,
        cudnnFilterDescriptor_t, const void *, cudnnConvolutionDescriptor_t, int,
        void *, size_t, const void *, cudnnTensorDescriptor_t, void *);
typedef int32_t (*cudnn_conv_bwddata_f)(cudnnHandle_t, const void *, cudnnFilterDescriptor_t, const void *,
        cudnnTensorDescriptor_t, const void *, cudnnConvolutionDescriptor_t, int,
        void *, size_t, const void *, cudnnTensorDescriptor_t, void *);
typedef int32_t (*cudnn_conv_bwdfilter_f)(cudnnHandle_t, const void *, cudnnTensorDescriptor_t, const void *,
        cudnnTensorDescriptor_t, const void *, cudnnConvolutionDescriptor_t, int,
        void *, size_t, const void *, cudnnFilterDescriptor_t, void *);
typedef int32_t (*cudnn_derivebn_f)(void *, const void *, int);
typedef int32_t (*cudnn_bnfwdtrainex_f)(cudnnHandle_t, int, int,
        const void *, const void *, void *, const void *, void *, const void *,
        void *, void *, void *, const void *, const void *,
        double, void *, void *, double, void *, void *,
        void *, void *, size_t, void *, size_t);
typedef int32_t (*cudnn_bnfwdtrain_f)(cudnnHandle_t, int,
        const void *, const void *, void *, const void *, void *, void *,
        void *, const void *, const void *,
        double, void *, void *, double, void *, void *);
/* Inference takes 14 params: bnScale+bnBias AND estMean+estVar. */
typedef int32_t (*cudnn_bnfwdi_f)(cudnnHandle_t, int,
        const void *, const void *, void *, const void *, void *, void *,
        void *, const void *, const void *, const void *, const void *, double);
/* BackwardEx takes 30 params including saveMean/saveInvVar; count carefully
 * against cudnn.h when modifying. */
typedef int32_t (*cudnn_bnbwdex_f)(cudnnHandle_t, int, int,
        const void *, const void *, const void *, const void *,
        void *, const void *, void *, const void *, void *, const void *,
        void *, const void *, void *, const void *, void *,
        const void *, const void *, void *, void *, double,
        const void *, const void *, void *, void *, size_t, void *, size_t);
typedef int32_t (*cudnn_bnbwd_f)(cudnnHandle_t, int,
        const void *, const void *, const void *, const void *,
        void *, const void *, void *, const void *, void *, void *,
        void *, const void *, void *, void *, double,
        const void *, const void *);
typedef int32_t (*cudnn_bnfwdws_f)(cudnnHandle_t, int, int,
        void *, void *, void *, void *, void *, size_t *);
typedef int32_t (*cudnn_bnbwdws_f)(cudnnHandle_t, int, int,
        void *, void *, void *, void *, void *, void *, void *, size_t *);
typedef int32_t (*cudnn_bnrsv_f)(cudnnHandle_t, int, int, void *, void *, size_t *);
static cudnn_create_f p_cudnnCreate;
static cudnn_mkdesc_f p_cudnnCreateTensorDescriptor;
static cudnn_settensor_f p_cudnnSetTensorNdDescriptor;
static cudnn_rmdesc_f p_cudnnDestroyTensorDescriptor;
static cudnn_mkdesc_f p_cudnnCreateFilterDescriptor;
static cudnn_setfilter_f p_cudnnSetFilterNdDescriptor;
static cudnn_rmdesc_f p_cudnnDestroyFilterDescriptor;
static cudnn_mkdesc_f p_cudnnCreateConvolutionDescriptor;
static cudnn_setconvnd_f p_cudnnSetConvolutionNdDescriptor;
static cudnn_setgroup_f p_cudnnSetConvolutionGroupCount;
static cudnn_setmath_f p_cudnnSetConvolutionMathType;
static cudnn_rmdesc_f p_cudnnDestroyConvolutionDescriptor;
static cudnn_conv_fwd_f p_cudnnConvolutionForward;
static cudnn_conv_bwddata_f p_cudnnConvolutionBackwardData;
static cudnn_conv_bwdfilter_f p_cudnnConvolutionBackwardFilter;
static cudnn_derivebn_f p_cudnnDeriveBNTensorDescriptor;
static cudnn_bnfwdtrainex_f p_cudnnBatchNormalizationForwardTrainingEx;
static cudnn_bnfwdtrain_f p_cudnnBatchNormalizationForwardTraining;
static cudnn_bnfwdi_f p_cudnnBatchNormalizationForwardInference;
static cudnn_bnbwdex_f p_cudnnBatchNormalizationBackwardEx;
static cudnn_bnbwd_f p_cudnnBatchNormalizationBackward;
static cudnn_bnfwdws_f p_cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize;
static cudnn_bnbwdws_f p_cudnnGetBatchNormalizationBackwardExWorkspaceSize;
static cudnn_bnrsv_f p_cudnnGetBatchNormalizationTrainingExReserveSpaceSize;
static cudnnHandle_t cudnn_handle;
static int cudnn_ready; /* 0 = untried, 1 = ok, -1 = unavailable */
static CRITICAL_SECTION cudnn_cs;
static INIT_ONCE cudnn_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK cudnn_cs_cb(PINIT_ONCE o, PVOID p, PVOID *c)
{
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&cudnn_cs);
    return TRUE;
}
static int cudnn_log_on(void)
{
    static int f = -1;
    char v[8];
    DWORD n;
    if (f >= 0) return f;
    n = GetEnvironmentVariableA("GM_CUDNN_LOG", v, sizeof v);
    f = (n == 1 && v[0] == '1');
    return f;
}
static void *cudnn_ctx = NULL;
static cudnn_destroy_f p_cudnnDestroy = NULL;
static int cudnn_load(gm_client_t *cl)
{
    static const char *prefixes[] = {
        "cudnn64_", "cudnn_ops64_", "cudnn_cnn64_",
        "cudnn_adv64_", "cudnn_graph64_", "cudnn_heuristic64_",
        "cudnn_engines_precompiled64_", "cudnn_engines_runtime_compiled64_",
        "cudnn_ops_infer64_", "cudnn_cnn_infer64_",
        "cudnn_ops_train64_", "cudnn_cnn_train64_"
    };
    unsigned i;
    HMODULE got[12] = { 0 };
    unsigned ngot = 0;
    void *actx = cl ? cl->ctx : NULL;
    if (cudnn_ready < 0) return GM_ERR_NOT_SUPPORTED;
    if (cudnn_ready > 0) {
        if (cudnn_ctx == actx) return GM_OK;
        if (cudnn_ctx && p_cuCtxSetCurrent) p_cuCtxSetCurrent(cudnn_ctx);
        if (cudnn_handle && p_cudnnDestroy) p_cudnnDestroy(cudnn_handle);
        cudnn_handle = 0;
        cudnn_ctx = NULL;
        cudnn_ready = 0;
        if (actx && p_cuCtxSetCurrent) p_cuCtxSetCurrent(actx);
    }
    InitOnceExecuteOnce(&cudnn_once, cudnn_cs_cb, NULL, NULL);
#define GM_CUDNN_SYM(var, type, name) do { \
        unsigned k; \
        for (k = 0; k < ngot && !var; k++) \
            var = (type)(void *)GetProcAddress(got[k], name); \
    } while (0)
    if (!p_cudnnCreate) {
        for (i = 0; i < sizeof prefixes / sizeof prefixes[0]; i++) {
            HMODULE h = deps_load_newest(prefixes[i]);
            if (h && ngot < 12) got[ngot++] = h;
        }
        GM_CUDNN_SYM(p_cudnnCreate, cudnn_create_f, "cudnnCreate");
        GM_CUDNN_SYM(p_cudnnDestroy, cudnn_destroy_f, "cudnnDestroy");
        GM_CUDNN_SYM(p_cudnnCreateTensorDescriptor, cudnn_mkdesc_f, "cudnnCreateTensorDescriptor");
        GM_CUDNN_SYM(p_cudnnSetTensorNdDescriptor, cudnn_settensor_f, "cudnnSetTensorNdDescriptor");
        GM_CUDNN_SYM(p_cudnnDestroyTensorDescriptor, cudnn_rmdesc_f, "cudnnDestroyTensorDescriptor");
        GM_CUDNN_SYM(p_cudnnCreateFilterDescriptor, cudnn_mkdesc_f, "cudnnCreateFilterDescriptor");
        GM_CUDNN_SYM(p_cudnnSetFilterNdDescriptor, cudnn_setfilter_f, "cudnnSetFilterNdDescriptor");
        GM_CUDNN_SYM(p_cudnnDestroyFilterDescriptor, cudnn_rmdesc_f, "cudnnDestroyFilterDescriptor");
        GM_CUDNN_SYM(p_cudnnCreateConvolutionDescriptor, cudnn_mkdesc_f, "cudnnCreateConvolutionDescriptor");
        GM_CUDNN_SYM(p_cudnnSetConvolutionNdDescriptor, cudnn_setconvnd_f, "cudnnSetConvolutionNdDescriptor");
        GM_CUDNN_SYM(p_cudnnSetConvolutionGroupCount, cudnn_setgroup_f, "cudnnSetConvolutionGroupCount");
        GM_CUDNN_SYM(p_cudnnSetConvolutionMathType, cudnn_setmath_f, "cudnnSetConvolutionMathType");
        GM_CUDNN_SYM(p_cudnnDestroyConvolutionDescriptor, cudnn_rmdesc_f, "cudnnDestroyConvolutionDescriptor");
        GM_CUDNN_SYM(p_cudnnConvolutionForward, cudnn_conv_fwd_f, "cudnnConvolutionForward");
        GM_CUDNN_SYM(p_cudnnConvolutionBackwardData, cudnn_conv_bwddata_f, "cudnnConvolutionBackwardData");
        GM_CUDNN_SYM(p_cudnnConvolutionBackwardFilter, cudnn_conv_bwdfilter_f, "cudnnConvolutionBackwardFilter");
        GM_CUDNN_SYM(p_cudnnDeriveBNTensorDescriptor, cudnn_derivebn_f, "cudnnDeriveBNTensorDescriptor");
        GM_CUDNN_SYM(p_cudnnBatchNormalizationForwardTrainingEx, cudnn_bnfwdtrainex_f, "cudnnBatchNormalizationForwardTrainingEx");
        GM_CUDNN_SYM(p_cudnnBatchNormalizationForwardTraining, cudnn_bnfwdtrain_f, "cudnnBatchNormalizationForwardTraining");
        GM_CUDNN_SYM(p_cudnnBatchNormalizationForwardInference, cudnn_bnfwdi_f, "cudnnBatchNormalizationForwardInference");
        GM_CUDNN_SYM(p_cudnnBatchNormalizationBackwardEx, cudnn_bnbwdex_f, "cudnnBatchNormalizationBackwardEx");
        GM_CUDNN_SYM(p_cudnnBatchNormalizationBackward, cudnn_bnbwd_f, "cudnnBatchNormalizationBackward");
        GM_CUDNN_SYM(p_cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize, cudnn_bnfwdws_f, "cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize");
        GM_CUDNN_SYM(p_cudnnGetBatchNormalizationBackwardExWorkspaceSize, cudnn_bnbwdws_f, "cudnnGetBatchNormalizationBackwardExWorkspaceSize");
        GM_CUDNN_SYM(p_cudnnGetBatchNormalizationTrainingExReserveSpaceSize, cudnn_bnrsv_f, "cudnnGetBatchNormalizationTrainingExReserveSpaceSize");
        if (!p_cudnnCreate || !p_cudnnCreateTensorDescriptor || !p_cudnnSetTensorNdDescriptor ||
            !p_cudnnDestroyTensorDescriptor || !p_cudnnCreateFilterDescriptor ||
            !p_cudnnSetFilterNdDescriptor || !p_cudnnDestroyFilterDescriptor ||
            !p_cudnnCreateConvolutionDescriptor || !p_cudnnSetConvolutionNdDescriptor ||
            !p_cudnnSetConvolutionGroupCount || !p_cudnnSetConvolutionMathType ||
            !p_cudnnDestroyConvolutionDescriptor || !p_cudnnConvolutionForward ||
            !p_cudnnConvolutionBackwardData || !p_cudnnConvolutionBackwardFilter ||
            !p_cudnnDeriveBNTensorDescriptor || !p_cudnnBatchNormalizationForwardTrainingEx ||
            !p_cudnnBatchNormalizationForwardTraining || !p_cudnnBatchNormalizationForwardInference ||
            !p_cudnnBatchNormalizationBackwardEx || !p_cudnnBatchNormalizationBackward ||
            !p_cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize ||
            !p_cudnnGetBatchNormalizationBackwardExWorkspaceSize ||
            !p_cudnnGetBatchNormalizationTrainingExReserveSpaceSize) {
            hlog("cudnn: incomplete (%u dlls) -> unavailable\n", ngot);
            deps_warn_missing("cudnn64");
            cudnn_ready = -1;
            return GM_ERR_NOT_SUPPORTED;
        }
    }
    ensure_cl_ctx(cl);
    if (p_cudnnCreate(&cudnn_handle) != 0 || !cudnn_handle) {
        hlog("cudnn: cudnnCreate failed\n");
        cudnn_ready = -1;
        return GM_ERR_NOT_SUPPORTED;
    }
    hlog("cudnn: ready (%u dlls)\n", ngot);
    cudnn_ctx = cl ? cl->ctx : NULL;
    cudnn_ready = 1;
    return GM_OK;
}
static void gm_cudnn_reset(void)
{
    if (cudnn_ready == 0) return;
    InitOnceExecuteOnce(&cudnn_once, cudnn_cs_cb, NULL, NULL);
    EnterCriticalSection(&cudnn_cs);
    /* Handle belongs to the dead ctx; DLLs stay loaded (load is sticky). */
    cudnn_handle = 0;
    cudnn_ctx = NULL;
    cudnn_ready = 0;
    LeaveCriticalSection(&cudnn_cs);
}
static void gm_cudnn_reset_if(void *ctx)
{
    if (cudnn_ready == 0) return;
    InitOnceExecuteOnce(&cudnn_once, cudnn_cs_cb, NULL, NULL);
    EnterCriticalSection(&cudnn_cs);
    if (cudnn_ctx == ctx) {
        if (cudnn_handle && p_cudnnDestroy) p_cudnnDestroy(cudnn_handle);
        cudnn_handle = 0;
        cudnn_ctx = NULL;
        cudnn_ready = 0;
    }
    LeaveCriticalSection(&cudnn_cs);
}
/* Allow CUDNN_DATA_FLOAT(0), CUDNN_DATA_HALF(2), and CUDNN_DATA_BFLOAT16(9). */
static int cudnn_dtype_ok(int dt)
{
    return dt == 0 || dt == 2 || dt == 9;
}

/* Build one tensor/filter descriptor from wire ints. is_filter selects
 * the filter API (no strides). Returns 0 with *out set, else nonzero. */
static int cudnn_mktensor(const int32_t *dims, const int32_t *strides, int fmt,
                          int dtype, int ndim, int is_filter, void **out)
{
    int i;
    *out = NULL;
    if (!dims || ndim < 1 || ndim > GM_CUDNN_DIM_MAX || !cudnn_dtype_ok(dtype))
        return -1;
    for (i = 0; i < ndim; i++)
        if (dims[i] <= 0 || dims[i] > 0x1000000) return -1;
    if (is_filter) {
        cudnnFilterDescriptor_t f = 0;
        if (p_cudnnCreateFilterDescriptor((void **)&f) != 0 || !f) return -1;
        if (p_cudnnSetFilterNdDescriptor(f, dtype, fmt, ndim, dims) != 0) {
            p_cudnnDestroyFilterDescriptor(f);
            return -1;
        }
        *out = f;
        return 0;
    }
    {
        cudnnTensorDescriptor_t t = 0;
        if (!strides) return -1;
        if (p_cudnnCreateTensorDescriptor((void **)&t) != 0 || !t) return -1;
        if (p_cudnnSetTensorNdDescriptor(t, dtype, ndim, dims, strides) != 0) {
            p_cudnnDestroyTensorDescriptor(t);
            return -1;
        }
        *out = t;
        return 0;
    }
}
/* Shared body for ops 80-82. fa/fb/fc say which slots are filters. */
static int32_t cudnn_run_conv(gm_client_t *cl, gm_req_cudnn_conv_t *q,
                              int fa, int fb, int fc, int which)
{
    CUdeviceptr adev = 0, bdev = 0, cdev = 0;
    void *da = NULL, *db = NULL, *dc = NULL, *cc = NULL;
    int32_t st = GM_ERR_NOT_SUPPORTED;
    uint32_t cid = cl ? cl->id : 0;
    if (!q || q->ws_bytes != 0 || q->ws != 0 || q->algo != 0) return GM_ERR_NOT_SUPPORTED;
    if (q->a_ndim < 1 || q->a_ndim > GM_CUDNN_DIM_MAX ||
        q->b_ndim < 1 || q->b_ndim > GM_CUDNN_DIM_MAX ||
        q->c_ndim < 1 || q->c_ndim > GM_CUDNN_DIM_MAX) return GM_ERR_NOT_SUPPORTED;
    if (gm_mem_resolve(cid, q->a, &adev, NULL) ||
        gm_mem_resolve(cid, q->b, &bdev, NULL) ||
        gm_mem_resolve(cid, q->c, &cdev, NULL))
        return GM_ERR_NOT_SUPPORTED;
    InitOnceExecuteOnce(&cudnn_once, cudnn_cs_cb, NULL, NULL);
    EnterCriticalSection(&cudnn_cs);
    if (cudnn_load(cl) != GM_OK) goto out;
    if (cudnn_mktensor(q->a_dims, q->a_strides, q->a_format, q->a_dtype, q->a_ndim, fa, &da) ||
        cudnn_mktensor(q->b_dims, q->b_strides, q->b_format, q->b_dtype, q->b_ndim, fb, &db) ||
        cudnn_mktensor(q->c_dims, q->c_strides, q->c_format, q->c_dtype, q->c_ndim, fc, &dc)) goto out;
    {
        int nsp = q->a_ndim - 2; /* spatial rank from the tensor side */
        int i;
        if (nsp < 1 || nsp > GM_CUDNN_DIM_MAX) goto out;
        for (i = 0; i < nsp; i++)
            if (q->pad[i] < 0 || q->stride[i] < 1 || q->dilation[i] < 1) goto out;
        if (p_cudnnCreateConvolutionDescriptor(&cc) != 0 || !cc) goto out;
        if (p_cudnnSetConvolutionNdDescriptor(cc, nsp, q->pad, q->stride, q->dilation,
                                              q->mode, q->compute) != 0) goto out;
        if (p_cudnnSetConvolutionGroupCount(cc, q->groups < 1 ? 1 : q->groups) != 0) goto out;
        if (p_cudnnSetConvolutionMathType(cc, q->math) != 0) goto out;
    }
    {
        const void *pa = (const void *)(uintptr_t)adev;
        const void *pb = (const void *)(uintptr_t)bdev;
        void *pc = (void *)(uintptr_t)cdev;
        int32_t cs;
        if (which == 0)
            cs = p_cudnnConvolutionForward(cudnn_handle, &q->alpha, da, pa, db, pb,
                                           cc, 0, NULL, 0, &q->beta, dc, pc);
        else if (which == 1)
            cs = p_cudnnConvolutionBackwardData(cudnn_handle, &q->alpha, da, pa, db, pb,
                                                cc, 0, NULL, 0, &q->beta, dc, pc);
        else
            cs = p_cudnnConvolutionBackwardFilter(cudnn_handle, &q->alpha, da, pa, db, pb,
                                                  cc, 0, NULL, 0, &q->beta, dc, pc);
        if (cs == 0) cs = (int32_t)p_cuCtxSynchronize();
        st = (cs == 0) ? GM_OK : GM_ERR_NOT_SUPPORTED;
        if (cudnn_log_on() || st != GM_OK)
            hlog("cudnn conv which=%d st=%d->%d a=%llx b=%llx c=%llx g=%d\n",
                 which, (int)cs, (int)st, (unsigned long long)q->a,
                 (unsigned long long)q->b, (unsigned long long)q->c, q->groups);
    }
out:
    if (da) { if (fa) p_cudnnDestroyFilterDescriptor(da); else p_cudnnDestroyTensorDescriptor(da); }
    if (db) { if (fb) p_cudnnDestroyFilterDescriptor(db); else p_cudnnDestroyTensorDescriptor(db); }
    if (dc) { if (fc) p_cudnnDestroyFilterDescriptor(dc); else p_cudnnDestroyTensorDescriptor(dc); }
    if (cc) p_cudnnDestroyConvolutionDescriptor(cc);
    LeaveCriticalSection(&cudnn_cs);
    return st;
}

/* Nullable device-fake translate: 0 -> NULL (docs allow NULL for the save /
 * run-stat slots), else mem_range. Returns 0 with *out set, else nonzero. */
static int bn_p(uint32_t cid, uint64_t f, void **out)
{
    CUdeviceptr dev = 0;
    if (!f) { *out = NULL; return 0; }
    if (gm_mem_resolve(cid, f, &dev, NULL)) return -1;
    *out = (void *)(uintptr_t)dev;
    return 0;
}

/* Wire BN tensor slot -> real tensor desc. ndim==0 means absent (NULL).
 * BN needs the channel dim, so valid here is 2..GM_CUDNN_DIM_MAX. */
static int cudnn_bnslot(const int32_t *dims, const int32_t *strides,
                        int dtype, int ndim, void **out)
{
    int i;
    cudnnTensorDescriptor_t t = 0;
    *out = NULL;
    if (ndim == 0) return 0;
    if (!dims || !strides || ndim < 2 || ndim > GM_CUDNN_DIM_MAX ||
        !cudnn_dtype_ok(dtype))
        return -1;
    for (i = 0; i < ndim; i++)
        if (dims[i] <= 0 || dims[i] > 0x1000000) return -1;
    if (p_cudnnCreateTensorDescriptor((void **)&t) != 0 || !t) return -1;
    if (p_cudnnSetTensorNdDescriptor(t, dtype, ndim, dims, strides) != 0) {
        p_cudnnDestroyTensorDescriptor(t);
        return -1;
    }
    *out = t;
    return 0;
}

/* Shared body for ops 83-85. which: 0=train, 1=infer, 2=bwd.
 * The bnScaleBiasMeanVar desc is re-derived host-side from x+mode (never
 * trusted from the wire); z/dz/activation are implicit NULL by guest
 * contract (bnOps==BN checked on both ends). */
static int32_t cudnn_run_bn(gm_client_t *cl, gm_req_cudnn_bn_t *q, int which)
{
    void *da = NULL, *db = NULL, *dc = NULL, *dd = NULL, *bn = NULL;
    void *pp[GM_CUDNN_BN_PTRS] = { 0 };
    void *rsrv = NULL;
    int i;
    uint32_t cid = cl ? cl->id : 0;
    /* Log every reject reason with parameter values for diagnostics. */
    int32_t st = GM_ERR_NOT_SUPPORTED;
    if (!q || q->bnOps != 0 || q->mode < 0 || q->mode > 2 || q->p_dtype != 0) {
        hlog("cudnn bn reject hdr q=%p bnOps=%d mode=%d pdtype=%d\n",
             (void *)q, q ? q->bnOps : -99, q ? q->mode : -99, q ? q->p_dtype : -99);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (which == 0) { /* train: x+y, no dy/dx; plain ignores rsrv */
        if (q->c_ndim != 0 || q->d_ndim != 0 || (q->ex != 0 && q->ex != 1)) {
            hlog("cudnn bn reject train c=%d d=%d ex=%d\n", q->c_ndim, q->d_ndim, q->ex);
            return GM_ERR_NOT_SUPPORTED;
        }
    } else if (which == 1) { /* infer: x+y only */
        if (q->c_ndim != 0 || q->d_ndim != 0) {
            hlog("cudnn bn reject infer c=%d d=%d\n", q->c_ndim, q->d_ndim);
            return GM_ERR_NOT_SUPPORTED;
        }
    } else { /* bwd: Ex allows y absent (torch omits it + bias, unused when
                * bnOps==BN); plain needs x+dy+dx and no y */
        if (q->ex != 0 && q->ex != 1) {
            hlog("cudnn bn reject bwd ex=%d\n", q->ex);
            return GM_ERR_NOT_SUPPORTED;
        }
        if (!q->ex && q->b_ndim != 0) {
            hlog("cudnn bn reject bwd ex=%d b=%d\n", q->ex, q->b_ndim);
            return GM_ERR_NOT_SUPPORTED;
        }
    }
    if (q->a_ndim == 0) {
        hlog("cudnn bn reject a_ndim=0 which=%d\n", which);
        return GM_ERR_NOT_SUPPORTED;
    }
    if (q->rsrv_bytes != 0) {
        if (bn_p(cid, q->rsrv, &rsrv) != 0) return GM_ERR_NOT_SUPPORTED;
    }
    /* Required data pointers per op; save/run stats may be NULL. */
    {
        static const int req_train[GM_CUDNN_BN_PTRS] = { 1, 1, 1, 1, 0, 0, 0, 0, 0, 0 };
        static const int req_infer[GM_CUDNN_BN_PTRS] = { 1, 1, 1, 1, 1, 1, 0, 0, 0, 0 };
        static const int req_bwd[GM_CUDNN_BN_PTRS] = { 1, 0, 1, 1, 1, 0, 1, 1, 0, 0 };
        static const int req_bwdex[GM_CUDNN_BN_PTRS] = { 1, 0, 1, 1, 1, 0, 1, 1, 0, 0 };
        const int *rq = which == 0 ? req_train : which == 1 ? req_infer :
            q->ex ? req_bwdex : req_bwd;
        for (i = 0; i < GM_CUDNN_BN_PTRS; i++) {
            int br;
            if (rq[i] && !q->p[i]) {
                hlog("cudnn bn reject ptr which=%d i=%d null\n", which, i);
                return GM_ERR_NOT_SUPPORTED;
            }
            br = bn_p(cid, q->p[i], &pp[i]);
            if (br != 0) {
                hlog("cudnn bn reject ptr which=%d i=%d unmapped f=0x%llx\n",
                     which, i, (unsigned long long)q->p[i]);
                return GM_ERR_NOT_SUPPORTED;
            }
        }
        if (which == 2 && !q->ex && q->p[1]) return GM_ERR_NOT_SUPPORTED;
    }
    InitOnceExecuteOnce(&cudnn_once, cudnn_cs_cb, NULL, NULL);
    EnterCriticalSection(&cudnn_cs);
    if (cudnn_load(cl) != GM_OK) {
        hlog("cudnn bn reject load which=%d\n", which);
        goto out;
    }
    if (cudnn_bnslot(q->a_dims, q->a_strides, q->a_dtype, q->a_ndim, &da) ||
        cudnn_bnslot(q->b_dims, q->b_strides, q->b_dtype, q->b_ndim, &db) ||
        cudnn_bnslot(q->c_dims, q->c_strides, q->c_dtype, q->c_ndim, &dc) ||
        cudnn_bnslot(q->d_dims, q->d_strides, q->d_dtype, q->d_ndim, &dd)) {
        hlog("cudnn bn reject slot which=%d a=(%d,%d) b=(%d,%d) c=(%d,%d) d=(%d,%d)\n",
             which, q->a_dtype, q->a_ndim, q->b_dtype, q->b_ndim,
             q->c_dtype, q->c_ndim, q->d_dtype, q->d_ndim);
        goto out;
    }
    {
        /* Derive takes an already-created descriptor by value; create first. */
        if (p_cudnnCreateTensorDescriptor(&bn) != 0 || !bn) {
            hlog("cudnn bn reject bn-create which=%d\n", which);
            goto out;
        }
        {
            int32_t dcs = p_cudnnDeriveBNTensorDescriptor(bn, da, q->mode);
            if (dcs != 0) {
                hlog("cudnn bn reject derive which=%d mode=%d dcs=%d a0=%d astr0=%d\n",
                     which, q->mode, (int)dcs, q->a_dims[0], q->a_strides[0]);
                goto out;
            }
        }
    }
    {
        float alpha, beta, alpha2, beta2;
        int32_t cs = -1;
        memcpy(&alpha, &q->alpha, 4);
        memcpy(&beta, &q->beta, 4);
        memcpy(&alpha2, &q->alpha2, 4);
        memcpy(&beta2, &q->beta2, 4);
        if (which == 0 && q->ex)
            cs = p_cudnnBatchNormalizationForwardTrainingEx(
                cudnn_handle, q->mode, q->bnOps, &alpha, &beta,
                da, pp[0], NULL, NULL, db, pp[1], bn, pp[2], pp[3],
                q->avgFactor, pp[4], pp[5], q->epsilon, pp[6], pp[7],
                NULL, NULL, 0, rsrv, (size_t)q->rsrv_bytes);
        else if (which == 0)
            cs = p_cudnnBatchNormalizationForwardTraining(
                cudnn_handle, q->mode, &alpha, &beta,
                da, pp[0], db, pp[1], bn, pp[2], pp[3],
                q->avgFactor, pp[4], pp[5], q->epsilon, pp[6], pp[7]);
        else if (which == 1)
            cs = p_cudnnBatchNormalizationForwardInference(
                cudnn_handle, q->mode, &alpha, &beta,
                da, pp[0], db, pp[1], bn, pp[2], pp[3], pp[4], pp[5], q->epsilon);
        else if (q->ex)
            cs = p_cudnnBatchNormalizationBackwardEx(
                cudnn_handle, q->mode, q->bnOps, &alpha, &beta, &alpha2, &beta2,
                da, pp[0], db, pp[1], dc, pp[2], NULL, NULL, dd, pp[3],
                bn, pp[4], pp[5], pp[6], pp[7], q->epsilon, pp[8], pp[9],
                NULL, NULL, 0, rsrv, (size_t)q->rsrv_bytes);
        else
            cs = p_cudnnBatchNormalizationBackward(
                cudnn_handle, q->mode, &alpha, &beta, &alpha2, &beta2,
                da, pp[0], dc, pp[2], dd, pp[3],
                bn, pp[4], pp[6], pp[7], q->epsilon, pp[8], pp[9]);
        if (cs == 0) cs = (int32_t)p_cuCtxSynchronize();
        st = (cs == 0) ? GM_OK : GM_ERR_NOT_SUPPORTED;
        if (cudnn_log_on() || st != GM_OK)
            hlog("cudnn bn which=%d ex=%d st=%d->%d a=%llx b=%llx c=%llx d=%llx mode=%d\n",
                 which, q->ex, (int)cs, (int)st,
                 (unsigned long long)q->p[0], (unsigned long long)q->p[1],
                 (unsigned long long)q->p[2], (unsigned long long)q->p[3], q->mode);
    }
out:
    if (da) p_cudnnDestroyTensorDescriptor(da);
    if (db) p_cudnnDestroyTensorDescriptor(db);
    if (dc) p_cudnnDestroyTensorDescriptor(dc);
    if (dd) p_cudnnDestroyTensorDescriptor(dd);
    if (bn) p_cudnnDestroyTensorDescriptor(bn);
    LeaveCriticalSection(&cudnn_cs);
    return st;
}

/* Op 86: host ground truth for fwd/bwd workspace + reserve, one round trip.
 * Runs only the queries whose descs are present (fwd needs a+b, bwd needs
 * a+b+c+d, reserve needs a) and zeroes the rest; any attempted query that
 * fails fails the op. */
static int32_t cudnn_bn_sizes(gm_client_t *cl, gm_req_cudnn_bn_t *q,
                              gm_resp_cudnn_bn_sizes_t *r)
{
    void *da = NULL, *db = NULL, *dc = NULL, *dd = NULL, *bn = NULL;
    int32_t st = GM_ERR_NOT_SUPPORTED;
    size_t f = 0, b = 0, s = 0;
    if (!q || !r || q->bnOps != 0 || q->mode < 0 || q->mode > 2 || q->a_ndim == 0) {
        hlog("cudnn bn reject sizes-hdr bnOps=%d mode=%d a=%d\n",
             q ? q->bnOps : -99, q ? q->mode : -99, q ? q->a_ndim : -99);
        return GM_ERR_NOT_SUPPORTED;
    }
    InitOnceExecuteOnce(&cudnn_once, cudnn_cs_cb, NULL, NULL);
    EnterCriticalSection(&cudnn_cs);
    if (cudnn_load(cl) != GM_OK) {
        hlog("cudnn bn reject sizes-load\n");
        goto out;
    }
    if (cudnn_bnslot(q->a_dims, q->a_strides, q->a_dtype, q->a_ndim, &da) ||
        cudnn_bnslot(q->b_dims, q->b_strides, q->b_dtype, q->b_ndim, &db) ||
        cudnn_bnslot(q->c_dims, q->c_strides, q->c_dtype, q->c_ndim, &dc) ||
        cudnn_bnslot(q->d_dims, q->d_strides, q->d_dtype, q->d_ndim, &dd)) {
        hlog("cudnn bn reject sizes-slot a=(%d,%d) b=(%d,%d)\n",
             q->a_dtype, q->a_ndim, q->b_dtype, q->b_ndim);
        goto out;
    }
    if (p_cudnnCreateTensorDescriptor(&bn) != 0 || !bn) {
        hlog("cudnn bn reject sizes-bn-create\n");
        goto out;
    }
    if (p_cudnnDeriveBNTensorDescriptor(bn, da, q->mode) != 0) {
        hlog("cudnn bn reject sizes-derive mode=%d\n", q->mode);
        goto out;
    }
    if (db && p_cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
            cudnn_handle, q->mode, q->bnOps, da, NULL, db, bn, NULL, &f) != 0) goto out;
    if (db && dc && dd && p_cudnnGetBatchNormalizationBackwardExWorkspaceSize(
            cudnn_handle, q->mode, q->bnOps, da, db, dc, NULL, dd, bn, NULL, &b) != 0) goto out;
    if (p_cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
            cudnn_handle, q->mode, q->bnOps, NULL, da, &s) != 0) goto out;
    r->fwd_ws = (uint64_t)f; r->bwd_ws = (uint64_t)b; r->reserve = (uint64_t)s;
    st = GM_OK;
out:
    if (da) p_cudnnDestroyTensorDescriptor(da);
    if (db) p_cudnnDestroyTensorDescriptor(db);
    if (dc) p_cudnnDestroyTensorDescriptor(dc);
    if (dd) p_cudnnDestroyTensorDescriptor(dd);
    if (bn) p_cudnnDestroyTensorDescriptor(bn);
    LeaveCriticalSection(&cudnn_cs);
    return st;
}

/* Pinned host staging (ops 74-76): debug log only (GM_PIN_LOG=1); the
 * H2D/D2H fast path never logs per call. */
static int pin_dbg_flag = -1;
static int pin_dbg(void)
{
    char v[8];
    DWORD n;
    if (pin_dbg_flag >= 0) return pin_dbg_flag;
    n = GetEnvironmentVariableA("GM_PIN_LOG", v, sizeof v);
    pin_dbg_flag = (n == 1 && v[0] == '1');
    return pin_dbg_flag;
}
static int pin_idx(uint32_t cid, uint64_t f)
{
    unsigned i;
    for (i = 0; i < pin_n; i++)
        if (pin_cid[i] == cid && pin_fake[i] == f)
            return (int)i;
    return -1;
}

/* Shutdown state: g_stop set by console handler; g_ls / g_vls are listeners. */
static volatile LONG g_stop = 0;
static volatile LONG g_done = 0;
static SOCKET g_ls = INVALID_SOCKET;
static SOCKET g_vls = INVALID_SOCKET;

static void gm_stop_ls(SOCKET *ps)
{
    SOCKET s = *ps;
    if (s == INVALID_SOCKET) return;
    *ps = INVALID_SOCKET;
    shutdown(s, SD_BOTH);
    closesocket(s);
}

static uint32_t unsafe_resp_sz(uint32_t op)
{
    switch (op) {
    case GM_OP_TOOLS_BUFFER: return (uint32_t)sizeof(gm_resp_tools_buffer_t);
    case GM_OP_DEBUG_IFACE:  return (uint32_t)sizeof(gm_resp_debug_iface_t);
    case GM_OP_READMEM:      return (uint32_t)sizeof(gm_resp_readmem_t);
    case GM_OP_G3SLOT0:      return (uint32_t)sizeof(gm_resp_g3slot0_t);
    case GM_OP_SLOT_CALL:    return (uint32_t)sizeof(gm_resp_slot_call_t);
    case GM_OP_PROBE7:       return (uint32_t)sizeof(gm_resp_probe7_t);
    case GM_OP_NATIVE_SLOT:  return (uint32_t)sizeof(gm_resp_native_slot_t);
    case GM_OP_NATIVE_GUID:  return (uint32_t)sizeof(gm_resp_native_guid_t);
    case GM_OP_SLOT_BIG:     return (uint32_t)sizeof(gm_resp_slot_big_t);
    case GM_OP_MSLOT:        return (uint32_t)sizeof(gm_resp_mslot_t);
    case GM_OP_MSLOT2:       return (uint32_t)sizeof(gm_resp_mslot2_t);
    case GM_OP_G3TABLE:      return (uint32_t)sizeof(gm_resp_g3table_t);
    default:                 return 0;
    }
}

static void gm_cap_query_fill(gm_client_t *cl, int32_t req_dev, int has_dev,
                              gm_resp_cap_query_t *r)
{
    int dev = has_dev ? req_dev : (cl ? cl->dev_idx : 0);
    int cnt = 0, cudev = 0;
    int gx = 0, gy = 0, gz = 0, bx = 0, by = 0, bz = 0;
    size_t f_b = 0, t_b = 0;
    memset(r, 0, sizeof(*r));
    if (!cu_avail) { r->status = GM_ERR_NOT_SUPPORTED; return; }
    if (p_cuDeviceGetCount(&cnt) != 0 || cnt <= 0 || dev < 0 || dev >= cnt) {
        r->status = GM_ERR_BAD_MSG;
        return;
    }
    if (p_cuDeviceGet(&cudev, dev) != 0) {
        r->status = GM_ERR_NOT_SUPPORTED;
        return;
    }
    r->dev_count = (uint32_t)cnt;
    r->wire_ver = NVFWD_WIRE_VER;
    if (p_cuDriverGetVersion) p_cuDriverGetVersion(&r->driver_ver);
    if (p_cuDeviceGetAttribute) {
        p_cuDeviceGetAttribute(&r->sm_major, 75, cudev);
        p_cuDeviceGetAttribute(&r->sm_minor, 76, cudev);
        p_cuDeviceGetAttribute(&r->sm_count, 16, cudev);
        p_cuDeviceGetAttribute(&r->warp_size, 10, cudev);
        p_cuDeviceGetAttribute(&r->max_threads_block, 1, cudev);
        p_cuDeviceGetAttribute(&r->max_shm_block, 8, cudev);
        p_cuDeviceGetAttribute(&r->l2_cache_bytes, 39, cudev);
        p_cuDeviceGetAttribute(&gx, 5, cudev);
        p_cuDeviceGetAttribute(&gy, 6, cudev);
        p_cuDeviceGetAttribute(&gz, 7, cudev);
        p_cuDeviceGetAttribute(&bx, 2, cudev);
        p_cuDeviceGetAttribute(&by, 3, cudev);
        p_cuDeviceGetAttribute(&bz, 4, cudev);
        if (gx > 0) r->max_grid[0] = (uint32_t)gx;
        if (gy > 0) r->max_grid[1] = (uint32_t)gy;
        if (gz > 0) r->max_grid[2] = (uint32_t)gz;
        if (bx > 0) r->max_block[0] = (uint32_t)bx;
        if (by > 0) r->max_block[1] = (uint32_t)by;
        if (bz > 0) r->max_block[2] = (uint32_t)bz;
    }
    ensure_cl_ctx_dev(cl, dev);
    if (g_cfg.mask_vram || g_cfg.mask_info) {
        guard_mask_mem(cl, &r->vram_bytes, NULL);
    } else if (p_cuMemGetInfo_v2 && p_cuMemGetInfo_v2(&f_b, &t_b) == 0) {
        r->vram_bytes = (uint64_t)t_b;
    }
    {
        const char *fname = guard_mask_name();
        if (fname)
            snprintf(r->name, sizeof r->name, "%s", fname);
        else if (p_cuDeviceGetName)
            p_cuDeviceGetName(r->name, (int)sizeof r->name, cudev);
        if (fname || g_cfg.mask_vram || g_cfg.mask_ids ||
            g_cfg.mask_info)
            r->flags |= GM_CAP_MASK_INFO;
    }
    if (p_cuLaunchKernelEx) r->flags |= GM_CAP_LAUNCH_EX;
    if (p_cuLibraryLoadData) r->flags |= GM_CAP_LIB_LOAD;
    {
        int sm = r->sm_major * 10 + r->sm_minor;
        int has_blas = (gemm_ready > 0 || deps_has_newest("cublas64_"));
        int has_lt = (lt_ready > 0 || deps_has_newest("cublasLt64_"));
        if (sm >= 53) r->flags |= GM_CAP_FP16;
        if (r->sm_major >= 8) r->flags |= GM_CAP_BF16;
        if (sm >= 89) r->flags |= GM_CAP_FP8;
        if (r->sm_major >= 10) r->flags |= GM_CAP_FP4_FP6;
        if (has_blas) r->flags |= GM_CAP_CUBLAS;
        if (cudnn_ready > 0 || deps_has_newest("cudnn64_") ||
            deps_has_newest("cudnn_ops64_")) r->flags |= GM_CAP_CUDNN;
        if (has_blas || has_lt) {
            r->cap_dtypes |= GM_CAP_DT_F32 | GM_CAP_DT_F64;
            if (sm >= 53) r->cap_dtypes |= GM_CAP_DT_F16;
            if (sm >= 61) r->cap_dtypes |= GM_CAP_DT_INT8;
            if (sm >= 80) r->cap_dtypes |= GM_CAP_DT_BF16 | GM_CAP_DT_TF32;
            if (sm >= 89) r->cap_dtypes |= GM_CAP_DT_FP8_E4M3 | GM_CAP_DT_FP8_E5M2;
            if (sm >= 100) r->cap_dtypes |= GM_CAP_DT_FP6 | GM_CAP_DT_FP4;
            if (has_lt && sm >= 100)
                r->cap_dtypes |= GM_CAP_DT_MXFP8_E4M3 | GM_CAP_DT_MXFP8_E5M2 |
                                 GM_CAP_DT_MXFP6_E3M2 | GM_CAP_DT_MXFP4_E2M1 |
                                 GM_CAP_DT_MXINT8;
        }
    }
    r->status = GM_OK;
}

static int gm_bind_cached_lib(uint32_t cid, uint64_t fnv64, uint64_t size,
                              void *mreal, uint64_t *out_h)
{
    unsigned i;
    guard_lock();
    for (i = 0; i < lib_n; i++) {
        if (lib_cid[i] == cid && lib_size[i] == size &&
            lib_fnv64[i] == fnv64) {
            lib_ref[i]++;
            *out_h = lib_fake[i];
            guard_unlock();
            mod_cache_release(mreal);
            return GM_OK;
        }
    }
    if (lib_grow()) {
        guard_unlock();
        mod_cache_release(mreal);
        return CUDA_OOM;
    }
    *out_h = next_fake++;
    lib_real[lib_n] = mreal;
    lib_blob[lib_n] = NULL;
    lib_fake[lib_n] = *out_h;
    lib_size[lib_n] = size;
    lib_fnv[lib_n] = (uint32_t)(fnv64 & 0xffffffffu);
    lib_fnv64[lib_n] = fnv64;
    lib_ref[lib_n] = 1;
    lib_cid[lib_n] = cid;
    lib_n++;
    guard_unlock();
    return GM_OK;
}

static int gm_bind_cached_mod(uint32_t cid, void *mreal, uint64_t *out_h)
{
    guard_lock();
    if (mod_grow()) {
        guard_unlock();
        mod_cache_release(mreal);
        return CUDA_OOM;
    }
    *out_h = next_fake++;
    mod_real[mod_n] = mreal;
    mod_fake[mod_n] = *out_h;
    mod_cid[mod_n] = cid;
    mod_n++;
    guard_unlock();
    return GM_OK;
}

static int gm_load_cached_disk(uint64_t fnv64, uint64_t size, uint32_t kind,
                               int32_t didx, gm_client_t *cl,
                               void **real_out, void **ctx_out, int *exp_out)
{
    void *blob = NULL;
    void *real = NULL;
    void *ctx = NULL;
    int exp = 0;
    int32_t st = GM_ERR_NOT_SUPPORTED;

    if (!mod_cache_load_blob(fnv64, size, &blob))
        return 0;
    if (kind == GM_MOD_KIND_LIBRARY) {
        uint32_t magic = 0;
        uint8_t outer[64];
        if (!p_cuLibraryLoadData || size < 4) {
            free(blob);
            return 0;
        }
        memcpy(&magic, blob, 4);
        if (magic != 0xBA55ED50u) {
            free(blob);
            return 0;
        }
        memset(outer, 0, sizeof outer);
        *(uint32_t *)(outer + 0) = 0x466243b1u;
        *(uint32_t *)(outer + 4) = 1u;
        *(const void **)(outer + 8) = blob;
        st = (int32_t)p_cuLibraryLoadData(&real, outer, NULL, NULL,
                                          0, NULL, NULL, 0);
    } else {
        ctx = cl ? cl->ctxs[didx] : NULL;
        exp = cl ? cl->ctx_explicits[didx] : 0;
        if (!ctx) {
            free(blob);
            return 0;
        }
        if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(ctx);
        if (p_cuModuleLoadDataEx)
            st = (int32_t)p_cuModuleLoadDataEx(&real, blob, 0, NULL, NULL);
        else if (p_cuModuleLoadData)
            st = (int32_t)p_cuModuleLoadData(&real, blob);
    }
    free(blob);
    if (st != GM_OK || !real)
        return 0;
    mod_cache_put(fnv64, size, kind, didx, real, ctx, exp);
    *real_out = real;
    *ctx_out = ctx;
    *exp_out = exp;
    return 1;
}

static int gm_handle_mod_cache_query(SOCKET c, gm_client_t *cl, uint32_t op,
                                     const uint8_t *body, uint32_t len)
{
    gm_req_mod_cache_t q;
    gm_resp_mod_cache_t r;
    void *mreal = NULL;
    void *mctx = NULL;
    int mexp = 0;
    int32_t didx = cl ? cl->dev_idx : 0;
    void *cl_ctx;

    memset(&r, 0, sizeof r);
    if (len != sizeof q) {
        r.status = GM_ERR_BAD_MSG;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    memcpy(&q, body, sizeof q);
    if (q.kind != GM_MOD_KIND_MODULE && q.kind != GM_MOD_KIND_LIBRARY) {
        r.status = GM_ERR_BAD_MSG;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (!cu_avail) {
        r.status = GM_ERR_NOT_SUPPORTED;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (didx < 0 || (unsigned)didx >= GM_MAX_DEVS) didx = 0;
    cl_ctx = cl ? cl->ctxs[didx] : NULL;
    if (!mod_cache_lookup(q.fnv64, q.size, q.kind, didx, cl_ctx,
                          &mreal, &mctx, &mexp) &&
        !gm_load_cached_disk(q.fnv64, q.size, q.kind, didx, cl,
                             &mreal, &mctx, &mexp)) {
        r.status = GM_OK;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (q.kind == GM_MOD_KIND_MODULE && mctx && cl && !cl->ctxs[didx]) {
        cl->ctxs[didx] = mctx;
        cl->ctx_explicits[didx] = mexp;
        if (!mexp && !cl->retained_ctxs[didx])
            cl->retained_ctxs[didx] = mctx;
        cl->ctx = mctx;
        cl->ctx_explicit = mexp;
        cl->retained_ctx = cl->retained_ctxs[didx];
        if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(mctx);
    }
    if (q.kind == GM_MOD_KIND_LIBRARY)
        r.status = gm_bind_cached_lib(cl ? cl->id : 0, q.fnv64, q.size,
                                      mreal, &r.handle);
    else
        r.status = gm_bind_cached_mod(cl ? cl->id : 0, mreal, &r.handle);
    r.hit = (r.status == GM_OK) ? 1u : 0u;
    log_msg(LOG_VERBOSE,
            "modcache query kind=%u size=%llu fnv64=%016llx hit=%u st=%d\n",
            q.kind, (unsigned long long)q.size,
            (unsigned long long)q.fnv64, r.hit, r.status);
    return reply(c, op, &r, sizeof r, NULL, 0);
}

static void *gm_d2h_buf_get(uint64_t sz, int *need_free);

static int one(SOCKET c, gm_client_t *cl, uint32_t op, uint8_t *body,
               uint32_t len)
{
    int32_t st;
    uint32_t cid = cl ? cl->id : 0;
    uint32_t u_rsz = unsafe_resp_sz(op);
    tl_cl = cl;
    tl_req_len = len;
    if (u_rsz > 0) {
        int allow = guard_allow_unsafe(cl);
        if (allow <= 0) {
            uint8_t rbuf[256];
            int32_t nsup = GM_ERR_NOT_SUPPORTED;
            memset(rbuf, 0, sizeof rbuf);
            memcpy(rbuf, &nsup, sizeof nsup);
            if (allow < 0) {
                printf("guard: client #%u blocked unsafe op=%s(%u) (enable with --unsafe-ops or GM_UNSAFE_OPS=1)\n",
                       cid, opname(op), op);
                fflush(stdout);
                hlog("guard: client #%u blocked unsafe op=%s(%u)\n",
                     cid, opname(op), op);
            }
            return reply(c, op, rbuf, u_rsz, NULL, 0);
        }
    }
    if (op == GM_OP_MEM_ALLOC || op == GM_OP_MEM_FREE || op == GM_OP_MEMCPY_H2D || op == GM_OP_MEMCPY_D2H ||
        op == GM_OP_MODULE_LOAD || op == GM_OP_GET_FUNCTION || op == GM_OP_LAUNCH_KERNEL ||
        op == GM_OP_CTX_SYNCHRONIZE || op == GM_OP_STREAM_CREATE ||
        op == GM_OP_STREAM_SYNCHRONIZE || op == GM_OP_EVENT_CREATE ||
        op == GM_OP_EVENT_RECORD || op == GM_OP_EVENT_SYNCHRONIZE ||
        op == GM_OP_STREAM_WAIT_EVENT || op == GM_OP_EVENT_QUERY ||
        op == GM_OP_STREAM_QUERY ||
        op == GM_OP_MEMSET_D8_ASYNC || op == GM_OP_MEMCPY_H2D_ASYNC ||
        op == GM_OP_MEMCPY_D2H_ASYNC || op == GM_OP_MEMCPY_2D_D2D_ASYNC || op == GM_OP_MODULE_LOAD_DATA_EX ||
        op == GM_OP_LIBRARY_LOAD || op == GM_OP_LIBRARY_GET_KERNEL ||
        op == GM_OP_LAUNCH_KERNEL_EX || op == GM_OP_LIB_GET_KERNEL_COUNT ||
        op == GM_OP_LIB_ENUM_KERNELS || op == GM_OP_KERNEL_GET_NAME ||
        op == GM_OP_KERNEL_GET_PARAM_INFO || op == GM_OP_FUNC_GET_NAME ||
        op == GM_OP_FUNC_GET_PARAM_INFO || op == GM_OP_LIB_GET_UNIFIED_FUNC ||
        op == GM_OP_KERNEL_GET_PARAM_COUNT || op == GM_OP_FUNC_GET_PARAM_COUNT ||
        op == GM_OP_LIB_FIND_KERNEL || op == GM_OP_LIBRARY_UNLOAD ||
        op == GM_OP_MODULE_UNLOAD || op == GM_OP_SELFTEST ||
        op == GM_OP_REPLAY_LAUNCH || op == GM_OP_GEMM ||
        op == GM_OP_LTMATMUL || op == GM_OP_CUDNN_FWD || op == GM_OP_CUDNN_BWD_DATA ||
        op == GM_OP_CUDNN_BWD_FILTER ||
        op == GM_OP_CUDNN_BN_FWD_TRAIN || op == GM_OP_CUDNN_BN_FWD_INFER ||
        op == GM_OP_CUDNN_BN_BWD || op == GM_OP_CUDNN_BN_SIZES ||
        op == GM_OP_MEM_HOST_ALLOC || op == GM_OP_MEM_HOST_GET_DEV_PTR ||
        op == GM_OP_MEM_HOST_FREE || op == GM_OP_FUNC_GET_ATTRIBUTE ||
        op == GM_OP_FUNC_SET_ATTRIBUTE || op == GM_OP_STREAM_BEGIN_CAPTURE ||
        op == GM_OP_STREAM_END_CAPTURE || op == GM_OP_GRAPH_INSTANTIATE ||
        op == GM_OP_GRAPH_LAUNCH || op == GM_OP_GRAPH_EXEC_UPDATE) ensure_cl_ctx(cl);
    if (op == GM_OP_GET_EP) {
        gm_resp_get_ep_t r;
        struct in_addr ina;
        memset(&r, 0, sizeof r);
        if (g_cfg.lan_ip[0] && inet_pton(AF_INET, g_cfg.lan_ip, &ina) == 1) {
            r.status = GM_OK;
            r.port = (uint16_t)(g_cfg.port ? g_cfg.port : GPUMIXER_PORT);
            r.ipv4_be = ina.s_addr;
        } else {
            r.status = -1;
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_INIT) {
        gm_resp_init_t r;
        dlog("op=INIT enter len=%u\n", len);
        if (len != sizeof(gm_req_init_t))
            st = GM_ERR_BAD_MSG;
        else if (cu_load())
            st = GM_ERR_NOT_SUPPORTED;
        else {
            st = (int32_t)p_cuInit(0);
            if (st == 0) {
                ensure_cl_ctx(cl);
#ifdef NVFWD_PROFILE
                prof_on_init();
#endif
            }
        }
        r.status = st;
        dlog("op=INIT len=%u -> status=%d\n", len, st);
        dlog("INIT -> status=%d cu=%d libLoad=%p libGetK=%p launchEx=%p\n", st,
             cu_avail, (void *)p_cuLibraryLoadData,
             (void *)p_cuLibraryGetKernel, (void *)p_cuLaunchKernelEx);
        dlog("INIT enum -> kCount=%p enumK=%p kName=%p kParam=%p fName=%p fParam=%p unified=%p\n",
             (void *)p_cuLibraryGetKernelCount, (void *)p_cuLibraryEnumerateKernels,
             (void *)p_cuKernelGetName, (void *)p_cuKernelGetParamInfo,
             (void *)p_cuFuncGetName, (void *)p_cuFuncGetParamInfo,
             (void *)p_cuLibraryGetUnifiedFunction);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_CAP_QUERY) {
        gm_resp_cap_query_t r;
        int32_t req_dev = 0;
        int has_dev = 0;
        if (len == sizeof(gm_req_cap_query_t)) {
            gm_req_cap_query_t *q = (gm_req_cap_query_t *)body;
            req_dev = q->device;
            has_dev = 1;
            gm_cap_query_fill(cl, req_dev, has_dev, &r);
        } else if (len == 0) {
            gm_cap_query_fill(cl, req_dev, has_dev, &r);
        } else {
            memset(&r, 0, sizeof r);
            r.status = GM_ERR_BAD_MSG;
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MOD_CACHE_QUERY)
        return gm_handle_mod_cache_query(c, cl, op, body, len);
    if (op >= GM_OP_VT_HELLO && op <= GM_OP_VT_PING)
        return vt_host_handle(c, cl, op, body, len, reply);
    if (op == GM_OP_DEVICE_GET_COUNT) {
        gm_resp_device_get_count_t r;
        if (len != 0 && len != sizeof(gm_req_device_get_count_t)) {
            st = GM_ERR_BAD_MSG;
            r.count = 0;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
            r.count = 0;
        } else {
            int n = 0;
            st = (int32_t)p_cuDeviceGetCount(&n);
            if (st == GM_OK && cl && cl->part_gpu_pinned && n > 0) n = 1;
            r.count = (st == GM_OK) ? (uint32_t)n : 0;
        }
        r.status = st;
        dlog("op=DEVICE_GET_COUNT len=%u -> status=%d count=%u\n",
             len, st, r.count);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_DEVICE_GET) {
        gm_resp_device_get_t r;
        gm_req_device_get_t *q = (gm_req_device_get_t *)body;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
            r.device = 0;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
            r.device = 0;
        } else {
            int d = 0;
            int ord = (cl && cl->part_gpu_pinned && q->ordinal == 0)
                ? cl->dev_idx : q->ordinal;
            st = (int32_t)p_cuDeviceGet(&d, ord);
            r.device = (st == GM_OK) ? d : 0;
            if (st == GM_OK && cl && ord >= 0 &&
                (unsigned)ord < GM_MAX_DEVS) {
                cl->dev_idx = ord;
                if (cl->ctxs[ord]) {
                    cl->ctx = cl->ctxs[ord];
                    cl->retained_ctx = cl->retained_ctxs[ord];
                    cl->ctx_explicit = cl->ctx_explicits[ord];
                }
            }
        }
        r.status = st;
        dlog("op=DEVICE_GET len=%u -> status=%d device=%d\n",
             len, st, r.device);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_DEVICE_GET_ATTRIBUTE) {
        gm_resp_device_get_attribute_t r;
        gm_req_device_get_attribute_t *q = (gm_req_device_get_attribute_t *)body;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
            r.value = 0;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
            r.value = 0;
        } else {
            int v = 0;
            st = (int32_t)p_cuDeviceGetAttribute(&v, q->attribute, q->device);
            if (st == GM_OK && (g_cfg.mask_ids || g_cfg.mask_info) &&
                (q->attribute == 33 || q->attribute == 34 || q->attribute == 50)) {
                v = 0;
            }
            r.value = (st == GM_OK) ? v : 0;
        }
        r.status = st;
        dlog("op=DEVICE_GET_ATTRIBUTE len=%u -> status=%d value=%d\n",
             len, st, r.value);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_PRIMARY_CTX_RETAIN) {
        gm_resp_primary_ctx_retain_t r;
        gm_req_primary_ctx_retain_t *q = (gm_req_primary_ctx_retain_t *)body;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
            r.ctx = 0;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
            r.ctx = 0;
        } else {
            void *ctx = NULL;
            CUdevice cudev = q->device;
            if (p_cuDeviceGet) p_cuDeviceGet(&cudev, q->device);
            dlog("op13 retain enter dev=%d\n", q->device);
            st = (int32_t)p_cuDevicePrimaryCtxRetain(&ctx, q->device);
            if (gm_is_fault(st) && p_cuDevicePrimaryCtxReset) {
                if (ctx) mod_cache_drop_ctx(ctx);
                if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(NULL);
                p_cuDevicePrimaryCtxReset(cudev);
                ctx = NULL;
                st = (int32_t)p_cuDevicePrimaryCtxRetain(&ctx, q->device);
            }
            dlog("op13 retain returned st=%d ctx=%p\n", st, ctx);
            if (st == GM_OK) {
                /* Try SetCurrent inside the AV guard; fall back to lazy SetCurrent on AV. */
                av_armed = 1;
                if (setjmp(av_jmp) == 0) {
                    int scst = (int32_t)p_cuCtxSetCurrent(ctx);
                    av_armed = 0;
                    dlog("op13 setcurrent returned st=%d ctx=%p\n", scst, ctx);
                } else {
                    dlog("op13 setcurrent AV-caught ctx=%p, staying lazy\n", ctx);
                }
                av_armed = 0;
                if (cl) {
                    int didx = (q->device >= 0 && (unsigned)q->device < GM_MAX_DEVS)
                        ? q->device : 0;
                    cl->dev_idx = didx;
                    cl->retained_ctx = ctx;
                    cl->retained_ctxs[didx] = ctx;
                    if (!cl->ctxs[didx]) {
                        cl->ctxs[didx] = ctx;
                        cl->ctx_explicits[didx] = 0;
                    }
                    if (!cl->ctx || cl->ctx == cl->ctxs[didx]) {
                        cl->ctx = cl->ctxs[didx];
                        cl->ctx_explicit = cl->ctx_explicits[didx];
                    }
                }
            }
            r.ctx = (st == GM_OK) ? (uint64_t)(uintptr_t)ctx : 0; /* raw host ctx, guest passes it back verbatim */
        }
        r.status = st;
        r.reserved = 0;
        dlog("op=PRIMARY_CTX_RETAIN len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_DEVICE_GET_NAME) {
        gm_resp_device_get_name_t r;
        gm_req_device_get_name_t *q = (gm_req_device_get_name_t *)body;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            st = (int32_t)p_cuDeviceGetName(r.name, (int)sizeof r.name,
                                            q->device);
            if (st != GM_OK) {
                memset(r.name, 0, sizeof r.name);
            } else {
                const char *fname = guard_mask_name();
                if (fname) snprintf(r.name, sizeof r.name, "%s", fname);
            }
        }
        r.status = st;
        dlog("op=DEVICE_GET_NAME len=%u -> status=%d name=%.32s\n",
             len, st, r.name);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_DEVICE_TOTAL_MEM) {
        gm_resp_device_total_mem_t r;
        gm_req_device_total_mem_t *q = (gm_req_device_total_mem_t *)body;
        /* cuMemGetInfo can fail (709) once a primary ctx is retained without
         * being current; cache the first success per device. */
        static uint64_t cached_total[GM_MAX_DEVS];
        static int have_cached[GM_MAX_DEVS];
        int didx = 0;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            didx = (q->device >= 0 && (unsigned)q->device < GM_MAX_DEVS)
                ? q->device : 0;
            if (have_cached[didx]) {
                r.bytes = cached_total[didx];
                st = GM_OK;
            } else {
                size_t free = 0, total = 0;
                ensure_cl_ctx_dev(cl, didx);
                st = (int32_t)p_cuMemGetInfo_v2(&free, &total);
                r.bytes = (st == GM_OK) ? (uint64_t)total : 0;
                if (st == GM_OK) {
                    cached_total[didx] = (uint64_t)total;
                    have_cached[didx] = 1;
                }
            }
            if (st == GM_OK && (g_cfg.mask_vram || g_cfg.mask_info))
                guard_mask_mem(cl, &r.bytes, NULL);
        }
        r.status = st;
        r.reserved = 0;
        dlog("op=DEVICE_TOTAL_MEM len=%u -> status=%d bytes=%llu\n",
             len, st, (unsigned long long)r.bytes);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_DEVICE_GET_UUID) {
        gm_resp_device_get_uuid_t r;
        gm_req_device_get_uuid_t *q = (gm_req_device_get_uuid_t *)body;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            /* Pass-through backend: guest handle == host ordinal, so a
               GTX 1650 single-GPU host answers handle 0 with real dev 0. */
            static const uint8_t fake_uuid[16] =
                { 'G','M','-','F','A','K','E','-','U','U','I','D','0','0','0','1' };
            int real = (q->handle < GM_MAP_MAX) ? (int)q->handle : -1;
            CUresult ur = 1;
            if (real >= 0 && p_cuDeviceGetUuid)
                ur = p_cuDeviceGetUuid(r.uuid, real);
            if (ur == 0) {
                st = GM_OK;
                dlog("[uuid] handle=%u -> real dev %d: real UUID\n",
                     (unsigned)q->handle, real);
            } else {
                memcpy(r.uuid, fake_uuid, sizeof r.uuid);
                st = GM_OK;
                dlog("[uuid] handle=%u -> real dev %d: fallback FAKE UUID\n",
                     (unsigned)q->handle, real);
            }
            if (g_cfg.mask_ids || g_cfg.mask_info)
                memset(r.uuid, 0, sizeof r.uuid);
        }
        r.status = st;
        r.reserved = 0;
        dlog("op=DEVICE_GET_UUID len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEM_ALLOC) {
        gm_resp_mem_alloc_t r;
        gm_req_mem_alloc_t *q = (gm_req_mem_alloc_t *)body;
        CUdeviceptr ad = 0;
        r.handle = 0;
        if (len != sizeof *q || q->size == 0) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            int qrc;
            guard_lock();
            qrc = guard_chk_alloc(cl, q->size);
            guard_unlock();
            if (qrc == GM_OK) qrc = mon_chk_vram_dev(cl ? cl->dev_idx : 0, q->size);
            if (qrc != GM_OK) {
                st = qrc;
            } else {
                CUdeviceptr d = 0;
                int from_pool = 0;
                ensure_cl_ctx(cl);
                guard_lock();
                d = gm_vram_pool_pop(cl ? cl->dev_idx : 0, q->size);
                guard_unlock();
                if (d != 0) {
                    st = GM_OK;
                    from_pool = 1;
                } else {
                    st = (int32_t)p_cuMemAlloc_v2(&d, q->size);
                    if (st == 201 && cl && cl->ctx) {
                        gm_client_heal(cl);
                        st = (int32_t)p_cuMemAlloc_v2(&d, q->size);
                    }
                }
                if (st == GM_OK) {
                    guard_lock();
                    if (guard_chk_alloc(cl, q->size) != GM_OK) {
                        guard_unlock();
                        p_cuMemFree_v2(d);
                        st = GM_ERR_QUOTA;
                    } else if (mem_grow()) {
                        guard_unlock();
                        p_cuMemFree_v2(d);
                        st = CUDA_OOM;
                    } else {
                        uint64_t step = (q->size + 0xFFFFFull) & ~0xFFFFFull;
                        if (step < 0x100000ull) step = 0x100000ull;
                        r.handle = mem_fake_next;
                        mem_fake_next += step;
                        mem_dev[mem_n] = d;
                        mem_sz[mem_n] = q->size;
                        mem_fake[mem_n] = r.handle;
                        mem_cid[mem_n] = cid;
                        mem_n++;
                        guard_add_alloc(cl, q->size);
                        ad = d;
                        guard_unlock();
                        if (!from_pool && p_cuMemsetD8Async && q->size > 0)
                            p_cuMemsetD8Async(d, 0, q->size, NULL);
                    }
                }
            }
        }
        r.status = st;
        r.reserved = 0;
        dlog("op=MEM_ALLOC len=%u -> status=%d fake=%llx dev=%llx size=%llu\n", len, st,
             (unsigned long long)r.handle, (unsigned long long)ad,
             (unsigned long long)(len == sizeof *q ? q->size : 0));
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEMCPY_H2D) {
        gm_resp_memcpy_h2d_t r;
        gm_req_memcpy_h2d_t *q = (gm_req_memcpy_h2d_t *)body;
        if (len < sizeof *q || (uint64_t)len != sizeof *q + q->size ||
            q->size > GM_MAX_XFER_BYTES)
            st = GM_ERR_BAD_MSG; /* payload already in body, just drop it */
        else {
            CUdeviceptr dst = 0;
            uint64_t rem = 0;
            if (!cu_avail)
                st = GM_ERR_NOT_SUPPORTED;
            else if (gm_mem_resolve(cid, q->dst, &dst, &rem) || q->size > rem)
                st = GM_ERR_BAD_MSG;
            else
                st = (int32_t)p_cuMemcpyHtoD_v2(dst, body + sizeof *q, q->size);
        }
        r.status = st;
        dlog("op=MEMCPY_H2D len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEMCPY_D2H) {
        gm_req_memcpy_d2h_t *q = (gm_req_memcpy_d2h_t *)body;
        if (len != sizeof *q || q->size > GM_MAX_XFER_BYTES) {
            gm_resp_memcpy_d2h_t r;
            r.status = GM_ERR_BAD_MSG;
            r.reserved = 0;
            r.size = 0;
            dlog("op=MEMCPY_D2H len=%u -> status=%d\n", len, r.status);
            return reply(c, op, &r, sizeof r, NULL, 0);
        } else {
            CUdeviceptr src = 0;
            uint64_t rem = 0;
            gm_resp_memcpy_d2h_t r;
            void *out;
            int rc, out_free = 0;
            if (!cu_avail) {
                r.status = GM_ERR_NOT_SUPPORTED;
                r.reserved = 0;
                r.size = 0;
                dlog("op=MEMCPY_D2H len=%u -> status=%d\n", len, r.status);
                return reply(c, op, &r, sizeof r, NULL, 0);
            }
            if (gm_mem_resolve(cid, q->src, &src, &rem) || q->size > rem) {
                r.status = GM_ERR_BAD_MSG;
                r.reserved = 0;
                r.size = 0;
                dlog("op=MEMCPY_D2H len=%u -> status=%d\n", len, r.status);
                return reply(c, op, &r, sizeof r, NULL, 0);
            }
            out = gm_d2h_buf_get(q->size, &out_free);
            if (!out)
                return -1;
            st = (int32_t)p_cuMemcpyDtoH_v2(out, src, q->size);
            r.status = st;
            r.reserved = 0;
            r.size = (st == GM_OK) ? q->size : 0;
            {
                void *send_buf = out;
                uint32_t send_len = (st == GM_OK) ? (uint32_t)q->size : 0;
                uint8_t *comp = NULL;
                if (st == GM_OK && g_cfg.d2h_compress == GM_COMP_LZ4 &&
                    q->size >= g_cfg.d2h_compress_min && q->size <= 0x7fffffffULL) {
                    comp = (uint8_t *)malloc((size_t)q->size);
                    if (comp) {
                        int clen = lz4_mini_compress((const uint8_t *)out, (int)q->size,
                                                     comp, (int)q->size);
                        if (clen > 0 && (uint64_t)clen < q->size) {
                            r.reserved = 1;
                            send_buf = comp;
                            send_len = (uint32_t)clen;
                        }
                    }
                }
                dlog("op=MEMCPY_D2H len=%u size=%llu comp=%u -> status=%d\n",
                     len, (unsigned long long)q->size, send_len, st);
                rc = reply(c, op, &r, sizeof r, send_buf, send_len);
                free(comp);
            }
            if (out_free) free(out);
            return rc;
        }
    }
    if (op == GM_OP_DEBUG_IFACE) {
        typedef int (*probe_slot_f)(void *, void *);
        gm_req_debug_iface_t q;
        gm_resp_debug_iface_t r;
        static uint64_t abuf[16], bbuf[16];
#ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
        memset(&r, 0, sizeof r);
        r.sa_status = -9; r.sb_status = -9;
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len == sizeof q && p_cuGetExportTable) {
            memcpy(&q, body, sizeof q);
            gm_cu_uuid_t id; memcpy(id.bytes, q.guid, 16);
            const void **tbl = NULL;
            int trc = p_cuGetExportTable((const void **)&tbl, &id);
            if (trc == 0 && tbl) {
                uint64_t size = *(const uint64_t *)tbl;
                r.size = (uint32_t)size;
                r.status = GM_OK;
                if (cl && cl->ctx && p_cuCtxSetCurrent) p_cuCtxSetCurrent(cl->ctx);
                if (q.slot_a >= 0 && (uint64_t)(q.slot_a + 2) * 8 <= size && tbl[q.slot_a + 1]) {
                    memset(abuf, 0, sizeof abuf);
                    av_armed = 1;
                    if (setjmp(av_jmp) == 0)
                        r.sa_status = ((probe_slot_f)tbl[q.slot_a + 1])(&abuf[0], &abuf[8]);
                    else
                        r.sa_status = -100;
                    av_armed = 0;
                    r.a_out1 = abuf[0]; r.a_out2 = abuf[8];
                }
                if (q.slot_b >= 0 && (uint64_t)(q.slot_b + 2) * 8 <= size && tbl[q.slot_b + 1]) {
                    memset(bbuf, 0, sizeof bbuf);
                    av_armed = 1;
                    if (setjmp(av_jmp) == 0)
                        r.sb_status = ((probe_slot_f)tbl[q.slot_b + 1])(&bbuf[0], &bbuf[8]);
                    else
                        r.sb_status = -100;
                    av_armed = 0;
                    r.b_out1 = bbuf[0]; r.b_out2 = bbuf[8];
                }
                dlog("ifaceprobe guid=%02x size=%llu sa=%d a=(%llu,%llu) sb=%d b=(%llu,%llu)\n",
                     q.guid[0], (unsigned long long)size, r.sa_status,
                     (unsigned long long)r.a_out1, (unsigned long long)r.a_out2,
                     r.sb_status, (unsigned long long)r.b_out1, (unsigned long long)r.b_out2);
            }
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_READMEM) {
        gm_req_readmem_t q;
        gm_resp_readmem_t r;
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len == sizeof q) {
            memcpy(&q, body, sizeof q);
    #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
            uint32_t want = q.len > sizeof r.data ? (uint32_t)sizeof r.data : q.len;
            av_armed = 1;
            if (setjmp(av_jmp) == 0) {
                memcpy(r.data, (const void *)(uintptr_t)q.addr, want);
                r.status = GM_OK;
                r.len = want;
            } else {
                r.status = -100;
                r.len = 0;
            }
            av_armed = 0;
            dlog("readmem addr=%llu len=%u -> status=%d\n",
                 (unsigned long long)q.addr, want, r.status);
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_G3SLOT0) {
        /* Real d408 slot0: fn(ver_u32, time_u64, out16). Cached table,
         * SEH-guarded, scratch out-pointer. */
        typedef int (*g3s0_f)(uint32_t, uint64_t, void *);
        static uint64_t *g3tbl = NULL;
        gm_req_g3slot0_t q;
        gm_resp_g3slot0_t r;
        static uint8_t obuf[16];
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len == sizeof q || len == 16) {
            uint64_t t_use;
            memcpy(&q, body, len == sizeof q ? sizeof q : 16);
            if (len != sizeof q) { q.guest_now = 0; q.guest_freq = 0; }
            /* Verbatim relay: torch's validator recomputes the expected bytes
             * guest-side from the SAME t, so the driver must see the exact
             * t torch sent. No substitution, no canned bytes. */
            t_use = q.t;
    #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
            if (!g3tbl && p_cuGetExportTable) {
                const void **t = NULL;
                gm_cu_uuid_t gid = {{(char)0xd4,0x08,0x20,0x55,(char)0xbd,(char)0xe6,0x70,0x4b,
                                     (char)0x8d,0x34,(char)0xba,0x12,0x3c,0x66,(char)0xe1,(char)0xf2}};
                if (p_cuGetExportTable((const void **)&t, &gid) == 0 && t) g3tbl = (uint64_t *)t;
            }
            if (g3tbl && g3tbl[0] >= 16 && g3tbl[1]) {
                memset(obuf, 0, sizeof obuf);
                av_armed = 1;
                /* Mirror the guest's ctx posture: the token is ctx-sensitive
                 * (no-ctx calls return per-call entropy). Init-time native
                 * has none; cublas-time native has one current. */
                if (q.has_ctx) ensure_cl_ctx(cl);
                else if (p_cuCtxSetCurrent) p_cuCtxSetCurrent(NULL);
                if (setjmp(av_jmp) == 0) {
                    int st = ((g3s0_f)g3tbl[1])(q.ver, t_use, obuf);
                    r.status = st;
                    memcpy(r.out, obuf, 16);
                    dlog("g3slot0 live ver=%x st=%d out=%02x%02x%02x%02x...\n",
                         q.ver, st, obuf[0], obuf[1], obuf[2], obuf[3]);
                } else {
                    r.status = -100;
                }
                if (p_cuCtxSetCurrent && cl && cl->ctx) p_cuCtxSetCurrent(cl->ctx);
                av_armed = 0;
                dlog("g3slot0 t=%llu ver=%u has_ctx=%u -> status=%d\n",
                     (unsigned long long)q.t, q.ver, q.has_ctx, r.status);
            } else {
                dlog("g3slot0 no table\n");
            }
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_G3TABLE) {
        static uint64_t *g3t = NULL;
        gm_resp_g3table_t r;
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (!g3t && p_cuGetExportTable) {
            const void **t = NULL;
            gm_cu_uuid_t gid = {{(char)0xd4,0x08,0x20,0x55,(char)0xbd,(char)0xe6,0x70,0x4b,
                                 (char)0x8d,0x34,(char)0xba,0x12,0x3c,0x66,(char)0xe1,(char)0xf2}};
            if (p_cuGetExportTable((const void **)&t, &gid) == 0 && t) g3t = (uint64_t *)t;
        }
        if (g3t && g3t[0] >= 16) {
            uint64_t n = g3t[0] / 8;
            if (n > 8) n = 8;
            memcpy(r.tab, g3t, (size_t)n * 8);
            r.n = (uint32_t)n;
            r.status = GM_OK;
            dlog("g3table n=%u size=%llu s0=%llx s1=%llx\n", r.n,
                 (unsigned long long)g3t[0],
                 (unsigned long long)(n > 1 ? g3t[1] : 0),
                 (unsigned long long)(n > 2 ? g3t[2] : 0));
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_SLOT_CALL) {
        /* Real table slot with (out, out) shape: call fn(s1, s2), ship both
         * full scratch buffers plus a guarded peek at *(out1). */
        typedef int (*slot_f)(void *, void *);
        gm_req_slot_call_t q;
        gm_resp_slot_call_t r;
        static uint8_t s1[64], s2[64];
        static uint8_t e1slot[64]; int volatile has_e1 = 0;
        uint64_t volatile save_s1 = 0, save_s2 = 0;
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (body && (len == 24 || len == sizeof q || len == sizeof q + 64)) {
            memcpy(&q, body, len == 24 ? 24 : sizeof q);
            if (q.slot <= 32) {
                /* One-shot tables (g1/g2): first success is replayed, the
                 * driver is never re-called. Repeat calls AV inside the
                 * driver and the guard longjmp poisons its state. */
                static const uint8_t g1[16] =
                    {0x42,0xd8,0x5a,0x81,0x23,0xf6,0xcb,0x47,
                     0x82,0x98,0xf6,0xe7,0x8a,0x3a,0xec,0xdc};
                static const uint8_t g2[16] =
                    {0xc6,0x93,0x33,0x6e,0x11,0x21,0xdf,0x11,
                     0xa8,0xc3,0x68,0xf3,0x55,0xd8,0x95,0x93};
                static const uint8_t g3[16] =
                    {0xa0,0x94,0x79,0x8c,0x2e,0x74,0x2e,0x74,
                     0x93,0xf2,0x08,0x00,0x20,0x0c,0x0a,0x66};
                static uint8_t c_guid[16]; static uint32_t c_slot = 0xFFFFFFFF;
                static uint64_t c_in1[8], c_in2[8];
                static uint8_t c_out1[64], c_out2[64], c_peek[64];
                static int32_t c_status = -1; static int32_t c_peek_ok = 0;
                volatile int oneshot = (memcmp(q.guid, g1, 16) == 0 ||
                               memcmp(q.guid, g2, 16) == 0 ||
                               memcmp(q.guid, g3, 16) == 0);
                if (oneshot && c_status >= 0 && memcmp(q.guid, c_guid, 16) == 0 &&
                    q.slot == c_slot && len >= (int)sizeof q &&
                    memcmp(q.in1, c_in1, 64) == 0 &&
                    memcmp(q.in2, c_in2, 64) == 0) {
                    r.status = c_status; r.peek_ok = c_peek_ok;
                    memcpy(r.out1, c_out1, 64); memcpy(r.out2, c_out2, 64);
                    memcpy(r.peek, c_peek, 64);
                    dlog("slotcall cached slot=%u -> status=%d\n",
                         q.slot, r.status);
                    return reply(c, op, &r, sizeof r, NULL, 0);
                }
                const void *tbl0 = NULL;
                gm_cu_uuid_t id;
                memcpy(id.bytes, q.guid, 16);
        #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
                /* Arm BEFORE table fetch: unknown guids can AV inside the
                 * driver or yield an invalid table pointer. */
                av_armed = 1;
                if (setjmp(av_jmp) == 0) {
                if (p_cuGetExportTable && p_cuGetExportTable(&tbl0, &id) == 0 && tbl0) {
                    const uint64_t *tbl = (const uint64_t *)tbl0;
                    uint64_t size = tbl[0];
                    if ((uint64_t)q.slot * 8 + 16 <= size && tbl[q.slot + 1]) {
                        slot_f fn = (slot_f)(uintptr_t)tbl[q.slot + 1];
                        if (len == sizeof q || len == sizeof q + 64) { memcpy(s1, q.in1, 64); memcpy(s2, q.in2, 64); }
                        else { memset(s1, 0, sizeof s1); memset(s2, 0, sizeof s2); }
                        /* _pad bit0/1 = NULL arg; bits 8/16 = small-int value
                         * in low qword rather than pointer. */
                        void * volatile sa1 = ((len == sizeof q || len == sizeof q + 64) && (q._pad & 1)) ? NULL :
                                    ((len == sizeof q || len == sizeof q + 64) && (q._pad & 8)) ? (void *)(uintptr_t)*(uint64_t *)s1 : (void *)&s1[0];
                        void * volatile sa2 = ((len == sizeof q || len == sizeof q + 64) && (q._pad & 2)) ? NULL :
                                    ((len == sizeof q || len == sizeof q + 64) && (q._pad & 16)) ? (void *)(uintptr_t)*(uint64_t *)s2 : (void *)&s2[0];
                            has_e1 = (len == sizeof q + 64 && (q._pad & 4));
                            if (has_e1) {
                                memcpy(e1slot, body + sizeof q, 64);
                                save_s1 = s1[1]; save_s2 = s2[0];
                                s1[1] = (uint64_t)e1slot; /* guest p1[1] out-param */
                                s2[0] = (uint64_t)&s1[0]; /* guest p2[0] back-ptr */
                                dlog("slotcall e1 on\n");
                            }
                        dlog("slotcall g=%02x%02x%02x%02x slot=%u in1=%llx in2=%llx\n",
                             q.guid[0], q.guid[1], q.guid[2], q.guid[3], q.slot,
                             *(unsigned long long *)s1, *(unsigned long long *)s2);
                        ensure_cl_ctx(cl); /* torch skips op13 RETAIN: slot fns need current ctx (101 without) */
                        dlog("slotcall run slot=%u fn=%p tblsize=%llu ctx=%p\n",
                             q.slot, (const void *)fn,
                             (unsigned long long)size, cl ? cl->ctx : NULL);
                        if (setjmp(av_jmp) == 0) {
                            r.status = fn(sa1, sa2);
                            /* a094 tools-table slots 2/6 return pointers in
                             * rax, not CUDA statuses. Torch reads the pointer
                             * from the out buffers; the truncated low32
                             * poisons torch's deferred status check. */
                            if (q.guid[0] == 0xa0 &&
                                (q.slot == 2 || q.slot == 6) &&
                                r.status != GM_OK) {
                                dlog("unmask a094 slot=%u raw=%d -> 0\n",
                                     q.slot, r.status);
                                r.status = GM_OK;
                            }
                            if (has_e1) { s1[1] = save_s1; s2[0] = save_s2; }
                            if (sa1) memcpy(r.out1, s1, 64);
                            if (sa2) memcpy(r.out2, s2, 64);
                            dlog("slotcall out o1=%llx o2=%llx\n",
                                 *(unsigned long long *)r.out1, *(unsigned long long *)r.out2);
                            /* Peek: out1's first qword is often a pointer. */
                            {
                                uint64_t p = 0;
                                if (sa1) memcpy(&p, s1, 8);
                                if (p != 0) {
                                    if (setjmp(av_jmp) == 0) {
                                        memcpy(r.peek, (const void *)(uintptr_t)p, 64);
                                        r.peek_ok = 1;
                                    } else {
                                        r.peek_ok = -1;
                                    }
                                }
                            }
                        } else {
                            r.status = -100;
                        }
                        /* Cache every outcome for one-shot fns: successes,
                         * driver errors (replay is safe), and AVs (-100). */
                        if (oneshot && !has_e1) {
                            memcpy(c_guid, q.guid, 16); c_slot = q.slot;
                            if (len >= (int)sizeof q) { memcpy(c_in1, q.in1, 64); memcpy(c_in2, q.in2, 64); }
                            else { memset(c_in1, 0, 64); memset(c_in2, 0, 64); }
                            c_status = r.status; c_peek_ok = r.peek_ok;
                            memcpy(c_out1, r.out1, 64); memcpy(c_out2, r.out2, 64);
                            memcpy(c_peek, r.peek, 64);
                        }
                    }
                }
                } else {
                    r.status = -100;
                }
                av_armed = 0;
            }
            dlog("slotcall slot=%u -> status=%d peek=%d p1=%llx e1=%d\n",
                 q.slot, r.status, r.peek_ok,
                 (unsigned long long)*(uint64_t *)r.out1, has_e1);
        }
        return reply(c, op, &r, sizeof r, has_e1 ? e1slot : NULL, has_e1 ? 64 : 0);
    }
    if (op == GM_OP_SLOT_BIG) {
        /* Variable-length forward: same shape as SLOT_CALL, full buffers.
         * No one-shot cache (always runs the driver); no peek (full data
         * already ships). AV-guarded. */
        typedef int (*slot_f)(void *, void *);
        gm_resp_slot_big_t r;
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len >= sizeof(gm_req_slot_big_t)) {
            gm_req_slot_big_t *q = (gm_req_slot_big_t *)body;
            uint32_t n1 = q->n1, n2 = q->n2;
            const unsigned char *d = body + sizeof(*q);
            if (q->slot <= 64 && n1 <= GM_SLOT_BIG_MAX && n2 <= GM_SLOT_BIG_MAX &&
                len >= sizeof(*q) + n1 + n2) {
                unsigned char * volatile s1 = NULL, * volatile s2 = NULL;
                if (n1) { s1 = (unsigned char *)calloc(1, n1 ? n1 : 1); if (!s1) return reply(c, op, &r, sizeof r, NULL, 0); memcpy(s1, d, n1); }
                if (n2) { s2 = (unsigned char *)calloc(1, n2 ? n2 : 1); if (!s2) { free(s1); return reply(c, op, &r, sizeof r, NULL, 0); } memcpy(s2, d + n1, n2); }
                const void *tbl0 = NULL;
                gm_cu_uuid_t id;
                memcpy(id.bytes, q->guid, 16);
        #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
                void * volatile sa1 = (q->_pad & 1) ? NULL : (n1 ? (void *)s1 : NULL);
                void * volatile sa2 = (q->_pad & 2) ? NULL : (n2 ? (void *)s2 : NULL);
                if ((q->_pad & 8) && n1 >= 8) sa1 = (void *)(uintptr_t)*(uint64_t *)s1;
                if ((q->_pad & 16) && n2 >= 8) sa2 = (void *)(uintptr_t)*(uint64_t *)s2;
                dlog("slotbig g=%02x%02x%02x%02x slot=%u n1=%u n2=%u\n",
                     q->guid[0], q->guid[1], q->guid[2], q->guid[3], q->slot, n1, n2);
                ensure_cl_ctx(cl);
                av_armed = 1;
                if (setjmp(av_jmp) == 0) {
                    if (p_cuGetExportTable && p_cuGetExportTable(&tbl0, &id) == 0 && tbl0) {
                        const uint64_t *tbl = (const uint64_t *)tbl0;
                        uint64_t volatile fnaddr = 0; int volatile have = 0;
                        if (gm_is_g2(q->guid)) { if (!gm_slot_blocked(q->guid, q->slot) && q->slot <= 64 && tbl[q->slot]) { fnaddr = tbl[q->slot]; have = 1; } }
                        else { uint64_t size = *(const uint64_t *)tbl0; if ((uint64_t)q->slot * 8 + 16 <= size && tbl[q->slot + 1]) { fnaddr = tbl[q->slot + 1]; have = 1; } }
                        if (have) {
                            slot_f fn = (slot_f)(uintptr_t)fnaddr;
                            if (setjmp(av_jmp) == 0) {
                                r.status = fn(sa1, sa2);
                                if (q->guid[0] == 0xa0 && (q->slot == 2 || q->slot == 6) && r.status != GM_OK) {
                                    dlog("unmask a094 slot=%u raw=%d -> 0\n", q->slot, r.status);
                                    r.status = GM_OK;
                                }
                            } else r.status = -100;
                        } else r.status = GM_ERR_BAD_MSG;
                    } else r.status = GM_ERR_NOT_SUPPORTED;
                } else r.status = -100;
                av_armed = 0;
                r.n1 = n1; r.n2 = n2;
                dlog("slotbig slot=%u n1=%u n2=%u -> status=%d\n", q->slot, n1, n2, r.status);
                if (r.status != GM_ERR_BAD_MSG && (n1 || n2)) {
                    static unsigned char *ob = NULL;
                    static uint32_t obcap = 0;
                    if (obcap < n1 + n2) { free(ob); ob = NULL; obcap = 0; }
                    if (n1 + n2 && !ob) { ob = (unsigned char *)malloc(n1 + n2); if (ob) obcap = n1 + n2; }
                    if (n1 + n2 && !ob) { free(s1); free(s2); return reply(c, op, &r, sizeof r, NULL, 0); }
                    if (n1) memcpy(ob, s1, n1);
                    if (n2) memcpy(ob + n1, s2, n2);
                    free(s1);
                    free(s2);
                    return reply(c, op, &r, sizeof r, ob, n1 + n2);
                }
                free(s1);
                free(s2);
                return reply(c, op, &r, sizeof r, NULL, 0);
            } else r.status = GM_ERR_BAD_MSG;
        } else r.status = GM_ERR_BAD_MSG;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MSLOT) {
        /* Mirrored-rewrite probe: guest sends slot bytes; host mirrors them,
         * rebases guest-VA pointers to the host mirror, and calls the slot
         * in-process. AV-guarded. */
        typedef int (*slot_f)(void *, void *);
        gm_resp_mslot_t r;
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len >= sizeof(gm_req_mslot_t)) {
            gm_req_mslot_t *q = (gm_req_mslot_t *)body;
            uint32_t n1 = q->n1, n2 = q->n2;
            const unsigned char *d = body + sizeof(*q);
            if (q->slot <= 64 && n1 <= GM_SLOT_BIG_MAX && n2 <= GM_SLOT_BIG_MAX &&
                n1 >= 0x250 && len >= sizeof(*q) + n1 + n2) {
                unsigned char *H1 = NULL, * volatile H2 = NULL;
                int st = -3, nre = 0, nzr = 0, alias_ok = -1;
                uint64_t gbase = 0;
                H1 = (unsigned char *)calloc(1, n1 ? n1 : 1);
                if (!H1) { r.status = GM_ERR_BAD_MSG; }
                else {
                    memcpy(H1, d, n1);
                    uint64_t t0 = 0; memcpy(&t0, H1 + 0x40, 8);
                    if (t0 >= 0x10000) gbase = t0 - 0x248;
                    if ((q->flags & 4)) {
                        /* ALIAS24: single mirror, s2 = H1+24. Verify the
                         * guest's s2 payload matches s1[24:] first. */
                        alias_ok = (n2 <= n1 - 24 && n1 >= 24 &&
                            memcmp(d + n1, H1 + 24, n2) == 0) ? 1 : 0;
                    } else if (n2) {
                        H2 = (unsigned char *)calloc(1, n2);
                        if (H2) memcpy(H2, d + n1, n2);
                    }
                    if ((q->flags & 1) && gbase) {
                        for (uint32_t off = 0; off + 8 <= n1; off += 8) {
                            uint64_t v = 0; memcpy(&v, H1 + off, 8);
                            if (v >= gbase && v < gbase + n1) {
                                uint64_t nv = (uint64_t)(uintptr_t)(H1 + (v - gbase));
                                memcpy(H1 + off, &nv, 8); nre++;
                            }
                        }
                    }
                    if ((q->flags & 2) && n1 >= 0x40 + 64 * 8) {
                        for (int k = 52; k < 64; k++) {
                            uint64_t z = 0; memcpy(H1 + 0x40 + (size_t)k * 8u, &z, 8); nzr++;
                        }
                    }
                    int ntr = 0; long nzt = 0;
                    if ((q->flags & 8) && n1 >= 0x40 + 64 * 8) {
                        /* TRUNC: single-device table (peer-count discriminator
                         * for the 709 = TOO_MANY_PEERS lead). */
                        for (int k = 1; k < 64; k++) {
                            uint64_t z = 0; memcpy(H1 + 0x40 + (size_t)k * 8u, &z, 8); ntr++;
                        }
                    }
                    if (q->flags & 16) {
                        /* ZEROTAIL: file-span [0xE400:0xE800) tail anchor. */
                        uint32_t ts = 0xE400, te = 0xE800;
                        if (q->flags & 4) {
                            if (ts < n1) { uint32_t e = te < n1 ? te : n1; memset(H1 + ts, 0, e - ts); nzt += (long)(e - ts); }
                            if (te > n1 && n2 > 0) { uint32_t e = te - n1 < n2 ? te - n1 : n2; memset(H1 + 24, 0, e); nzt += (long)e; }
                        } else {
                            if (ts < n1) { uint32_t e = te < n1 ? te : n1; memset(H1 + ts, 0, e - ts); nzt += (long)(e - ts); }
                            if (H2 && te > n1) { uint32_t e = te - n1 < n2 ? te - n1 : n2; memset(H2, 0, e); nzt += (long)e; }
                        }
                    }
                    /* In-process call so cuInit works in this context. */
                    ensure_cl_ctx(cl);
                    dlog("mslot g=%02x%02x%02x%02x slot=%u flags=%u n1=%u n2=%u gbase=%llx nre=%d nzr=%d ntr=%d nzt=%ld alias=%d ctx=%p\n",
                         q->guid[0], q->guid[1], q->guid[2], q->guid[3], q->slot,
                         q->flags, n1, n2, (unsigned long long)gbase, nre, nzr, ntr, nzt, alias_ok, cl ? cl->ctx : NULL);
            #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
                    void *a1 = H1;
                    void * volatile a2 = (q->flags & 4) ? (void *)(H1 + 24) : (void *)H2;
                    if ((q->flags & 4) && (n1 < 24 || n2 > n1 - 24)) a2 = NULL;
                    av_armed = 1;
                    if (setjmp(av_jmp) == 0) {
                        const void *tbl0 = NULL;
                        gm_cu_uuid_t id; memcpy(id.bytes, q->guid, 16);
                        if (p_cuGetExportTable && p_cuGetExportTable(&tbl0, &id) == 0 && tbl0) {
                            const uint64_t *tbl = (const uint64_t *)tbl0;
                            uint64_t volatile fnaddr = 0; int volatile have = 0;
                            if (gm_is_g2(q->guid)) { if (!gm_slot_blocked(q->guid, q->slot) && q->slot <= 64 && tbl[q->slot]) { fnaddr = tbl[q->slot]; have = 1; } }
                            else { uint64_t size = *(const uint64_t *)tbl0; if ((uint64_t)q->slot * 8 + 16 <= size && tbl[q->slot + 1]) { fnaddr = tbl[q->slot + 1]; have = 1; } }
                            if (have) {
                                slot_f fn = (slot_f)(uintptr_t)fnaddr;
                                if (setjmp(av_jmp) == 0) {
                                    st = fn(a1, a2);
                                } else st = -100;
                            } else st = GM_ERR_BAD_MSG;
                        } else st = GM_ERR_NOT_SUPPORTED;
                    } else st = -100;
                    av_armed = 0;
                    dlog("mslot slot=%u -> status=%d\n", q->slot, st);
                    r.status = st; r.n1 = n1; r.n2 = n2;
                    {
                        static unsigned char *ob = NULL;
                        static uint32_t obcap = 0;
                        unsigned char *o2 = (q->flags & 4) ? (H1 + 24) : H2;
                        if (n1 + n2) {
                            if (obcap < n1 + n2) { free(ob); ob = NULL; obcap = 0; }
                            if (!ob) { ob = (unsigned char *)malloc(n1 + n2); if (ob) obcap = n1 + n2; }
                            if (!ob) { free(H1); free(H2); return reply(c, op, &r, sizeof r, NULL, 0); }
                            if (n1) memcpy(ob, H1, n1);
                            if (o2) memcpy(ob + n1, o2, n2); else memset(ob + n1, 0, n2);
                        }
                        free(H1);
                        free(H2);
                        return reply(c, op, &r, sizeof r, ob, n1 + n2);
                    }
                }
                free(H1);
                free(H2);
                return reply(c, op, &r, sizeof r, NULL, 0);
            } else r.status = GM_ERR_BAD_MSG;
        } else r.status = GM_ERR_BAD_MSG;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MSLOT2) {
        /* Explicit-rebase variant: guest passes p1/p2 VAs (gbase1/gbase2);
         * host rebases qwords in those ranges to the mirrors. Fixes g2s1
         * where the a094 anchor yields gbase=0 (no rebase -> AV storm). */
        typedef int (*slot2_f)(void *, void *);
        gm_resp_mslot2_t r;
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len >= sizeof(gm_req_mslot2_t)) {
            gm_req_mslot2_t *q = (gm_req_mslot2_t *)body;
            uint32_t n1 = q->n1, n2 = q->n2;
            const unsigned char *d = body + sizeof(*q);
            if (q->slot <= 64 && n1 <= GM_SLOT_BIG_MAX && n2 <= GM_SLOT_BIG_MAX &&
                len >= sizeof(*q) + n1 + n2) {
                unsigned char * volatile H1 = n1 ? (unsigned char *)calloc(1, n1) : NULL;
                unsigned char * volatile H2 = n2 ? (unsigned char *)calloc(1, n2) : NULL;
                int st = -3, nre = 0;
                if ((n1 && !H1) || (n2 && !H2)) r.status = GM_ERR_BAD_MSG;
                else {
                    if (n1) memcpy(H1, d, n1);
                    if (n2) memcpy(H2, d + n1, n2);
                    if (q->flags & 1) {
                        for (uint32_t off = 0; off + 8 <= n1; off += 8) {
                            uint64_t v = 0; memcpy(&v, H1 + off, 8);
                            if (q->gbase1 && v >= q->gbase1 && v < q->gbase1 + n1) {
                                uint64_t nv = (uint64_t)(uintptr_t)(H1 + (v - q->gbase1));
                                memcpy(H1 + off, &nv, 8); nre++;
                            }
                        }
                        for (uint32_t off = 0; off + 8 <= n2; off += 8) {
                            uint64_t v = 0; memcpy(&v, H2 + off, 8);
                            if (q->gbase2 && v >= q->gbase2 && v < q->gbase2 + n2) {
                                uint64_t nv = (uint64_t)(uintptr_t)(H2 + (v - q->gbase2));
                                memcpy(H2 + off, &nv, 8); nre++;
                            } else if (q->gbase1 && v >= q->gbase1 && v < q->gbase1 + n1) {
                                uint64_t nv = (uint64_t)(uintptr_t)(H1 + (v - q->gbase1));
                                memcpy(H2 + off, &nv, 8); nre++;
                            }
                        }
                    }
                    ensure_cl_ctx(cl);
                    dlog("mslot2 g=%02x slot=%u flags=%u n1=%u n2=%u gb1=%llx gb2=%llx nre=%d ctx=%p\n",
                         q->guid[0], q->slot, q->flags, n1, n2,
                         (unsigned long long)q->gbase1, (unsigned long long)q->gbase2, nre, cl ? cl->ctx : NULL);
            #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
                    av_armed = 1;
                    if (setjmp(av_jmp) == 0) {
                        const void *tbl0 = NULL;
                        gm_cu_uuid_t id; memcpy(id.bytes, q->guid, 16);
                        if (p_cuGetExportTable && p_cuGetExportTable(&tbl0, &id) == 0 && tbl0) {
                            const uint64_t *tbl = (const uint64_t *)tbl0;
                            uint64_t volatile fnaddr = 0; int volatile have = 0;
                            if (gm_is_g2(q->guid)) { if (!gm_slot_blocked(q->guid, q->slot) && q->slot <= 64 && tbl[q->slot]) { fnaddr = tbl[q->slot]; have = 1; } }
                            else { uint64_t size = *(const uint64_t *)tbl0; if ((uint64_t)q->slot * 8 + 16 <= size && tbl[q->slot + 1]) { fnaddr = tbl[q->slot + 1]; have = 1; } }
                            if (have) {
                                slot2_f fn = (slot2_f)(uintptr_t)fnaddr;
                                if (setjmp(av_jmp) == 0) st = fn(n1 ? H1 : NULL, n2 ? H2 : NULL);
                                else st = -100;
                            } else st = GM_ERR_BAD_MSG;
                        } else st = GM_ERR_NOT_SUPPORTED;
                    } else st = -100;
                    av_armed = 0;
                    dlog("mslot2 slot=%u -> status=%d\n", q->slot, st);
                    r.status = st; r.n1 = n1; r.n2 = n2;
                    {
                        static unsigned char *ob = NULL;
                        static uint32_t obcap = 0;
                        if (n1 + n2) {
                            if (obcap < n1 + n2) { free(ob); ob = NULL; obcap = 0; }
                            if (!ob) { ob = (unsigned char *)malloc(n1 + n2); if (ob) obcap = n1 + n2; }
                            if (!ob) { free(H1); free(H2); return reply(c, op, &r, sizeof r, NULL, 0); }
                            if (n1) memcpy(ob, H1, n1);
                            if (n2 && H2) memcpy(ob + n1, H2, n2); else if (n2) memset(ob + n1, 0, n2);
                        }
                        free(H1);
                        free(H2);
                        return reply(c, op, &r, sizeof r, ob, n1 + n2);
                    }
                }
                free(H1);
                free(H2);
                return reply(c, op, &r, sizeof r, NULL, 0);
            } else r.status = GM_ERR_BAD_MSG;
        } else r.status = GM_ERR_BAD_MSG;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_DEVINFO) {
        /* Device inventory collected in-process. Empty req; text reply. */
        gm_resp_devinfo_t r;
        char ob[4096];
        memset(&r, 0, sizeof r);
        memset(ob, 0, sizeof ob);
        size_t at = 0;
        ensure_cl_ctx(cl);
        int n = -1;
        int rcCount = -99;
        if (p_cuDeviceGetCount) rcCount = (int)p_cuDeviceGetCount(&n);
        at += (size_t)_snprintf(ob + at, sizeof ob - at,
            "init ctx=%p count rc=%d n=%d\n",
            (g_cfg.mask_ids || g_cfg.mask_info) ? NULL : (cl ? cl->ctx : NULL),
            rcCount, n);
        for (int i = 0; i < n && i < 8 && at < sizeof ob - 256; i++) {
            int dev = -1, rd = -99, rn = -99;
            char name[128]; memset(name, 0, sizeof name);
            if (p_cuDeviceGet) rd = (int)p_cuDeviceGet(&dev, i);
            if (p_cuDeviceGetName && rd == 0)
                rn = (int)p_cuDeviceGetName(name, (int)sizeof name, dev);
            unsigned char uuid[16]; memset(uuid, 0, sizeof uuid);
            int ru = -99;
            if (p_cuDeviceGetUuid && rd == 0) ru = (int)p_cuDeviceGetUuid(uuid, dev);
            {
                const char *fname = guard_mask_name();
                if (fname && rn == 0) _snprintf(name, sizeof name, "%s", fname);
                if (g_cfg.mask_ids || g_cfg.mask_info)
                    memset(uuid, 0, sizeof uuid);
            }
            int ccMaj = -1, ccMin = -1, sm = -1, clock = -1;
            int ra = -99, rb = -99, rs = -99, rk = -99;
            if (p_cuDeviceGetAttribute && rd == 0) {
                ra = (int)p_cuDeviceGetAttribute(&ccMaj, 75, dev);
                rb = (int)p_cuDeviceGetAttribute(&ccMin, 76, dev);
                rs = (int)p_cuDeviceGetAttribute(&sm, 16, dev);
                rk = (int)p_cuDeviceGetAttribute(&clock, 13, dev);
            }
            size_t free = 0, total = 0;
            int rm = -99;
            if (g_cfg.mask_vram || g_cfg.mask_info) {
                uint64_t mt = 0, mf = 0;
                guard_mask_mem(cl, &mt, &mf);
                free = (size_t)mf;
                total = (size_t)mt;
                rm = 0;
            } else if (p_cuMemGetInfo_v2) {
                rm = (int)p_cuMemGetInfo_v2(&free, &total);
            }
            at += (size_t)_snprintf(ob + at, sizeof ob - at,
                "dev%d rd=%d name rc=%d [%s] uuid rc=%d ",
                i, rd, rn, name, ru);
            for (int k = 0; k < 16 && at < sizeof ob - 4; k++)
                at += (size_t)_snprintf(ob + at, sizeof ob - at, "%02x", uuid[k]);
            at += (size_t)_snprintf(ob + at, sizeof ob - at,
                " cc=%d.%d(%d,%d) sm=%d(%d) clock=%d(%d) mem rc=%d free=%llu total=%llu\n",
                ccMaj, ccMin, ra, rb, sm, rs, clock, rk, rm,
                (unsigned long long)free, (unsigned long long)total);
        }
        r.status = GM_OK; r.outlen = (uint32_t)at;
        dlog("devinfo count=%d outlen=%u\n", n, r.outlen);
        return reply(c, op, &r, sizeof r, ob, r.outlen);
    }
    if (op == GM_OP_SELFTEST) {
        /* Host-local CUDA gate: alloc + H2D + D2H + embedded-PTX launch.
         * Uses temporary resources only and frees before return. */
        static const char ptx[] =
            ".version 6.0\n"
            ".target sm_50\n"
            ".address_size 64\n"
            ".visible .entry fill_ab(.param .u64 outp, .param .u32 n)\n"
            "{\n"
            ".reg .u64 %rd<3>;\n"
            ".reg .u32 %r<5>;\n"
            ".reg .b8 %b<1>;\n"
            ".reg .pred %p<2>;\n"
            "ld.param.u64 %rd0, [outp];\n"
            "ld.param.u32 %r0, [n];\n"
            "mov.u32 %r1, %tid.x;\n"
            "mov.u32 %r2, %ntid.x;\n"
            "mov.u32 %r3, %ctaid.x;\n"
            "mad.lo.u32 %r1, %r3, %r2, %r1;\n"
            "setp.ge.u32 %p0, %r1, %r0;\n"
            "@%p0 bra DONE;\n"
            "cvt.u64.u32 %rd1, %r1;\n"
            "add.u64 %rd2, %rd0, %rd1;\n"
            "mov.u32 %r4, 171;\n"
            "cvt.u8.u32 %b0, %r4;\n"
            "st.global.b8 [%rd2], %b0;\n"
            "DONE:\n"
            "ret;\n"
            "}\n";
        static const char ptx_cd[] =
            ".version 6.0\n"
            ".target sm_50\n"
            ".address_size 64\n"
            ".visible .entry fill_cd(.param .u64 outp, .param .u32 n)\n"
            "{\n"
            ".reg .u64 %rd<3>;\n"
            ".reg .u32 %r<5>;\n"
            ".reg .b8 %b<1>;\n"
            ".reg .pred %p<2>;\n"
            "ld.param.u64 %rd0, [outp];\n"
            "ld.param.u32 %r0, [n];\n"
            "mov.u32 %r1, %tid.x;\n"
            "mov.u32 %r2, %ntid.x;\n"
            "mov.u32 %r3, %ctaid.x;\n"
            "mad.lo.u32 %r1, %r3, %r2, %r1;\n"
            "setp.ge.u32 %p0, %r1, %r0;\n"
            "@%p0 bra DONE;\n"
            "cvt.u64.u32 %rd1, %r1;\n"
            "add.u64 %rd2, %rd0, %rd1;\n"
            "mov.u32 %r4, 205;\n"
            "cvt.u8.u32 %b0, %r4;\n"
            "st.global.b8 [%rd2], %b0;\n"
            "DONE:\n"
            "ret;\n"
            "}\n";
        /* Struct kernel: torch-shaped params (u32 n + 432B blob, device
         * ptr at blob+40 like torch's launch). Same fill shape. */
        static const char ptx_st[] =
            ".version 6.0\n"
            ".target sm_50\n"
            ".address_size 64\n"
            ".visible .entry stfill(.param .u32 n, .param .align 8 .b8 blob[432])\n"
            "{\n"
            ".reg .u64 %rd<3>;\n"
            ".reg .u32 %r<5>;\n"
            ".reg .b8 %b<1>;\n"
            ".reg .pred %p<2>;\n"
            "ld.param.u32 %r0, [n];\n"
            "ld.param.u64 %rd0, [blob+40];\n"
            "mov.u32 %r1, %tid.x;\n"
            "mov.u32 %r2, %ntid.x;\n"
            "mov.u32 %r3, %ctaid.x;\n"
            "mad.lo.u32 %r1, %r3, %r2, %r1;\n"
            "setp.ge.u32 %p0, %r1, %r0;\n"
            "@%p0 bra DONE;\n"
            "cvt.u64.u32 %rd1, %r1;\n"
            "add.u64 %rd2, %rd0, %rd1;\n"
            "mov.u32 %r4, 231;\n"
            "cvt.u8.u32 %b0, %r4;\n"
            "st.global.b8 [%rd2], %b0;\n"
            "DONE:\n"
            "ret;\n"
            "}\n";
        enum { ST_OB_SZ = 4096, ST_JIT_SZ = 1024, ST_PAT_SZ = 4096 };
        gm_resp_selftest_t r;
        char *ob = (char *)calloc(1, ST_OB_SZ);
        char *jitlog = (char *)calloc(1, ST_JIT_SZ);
        uint8_t *pat = (uint8_t *)calloc(1, ST_PAT_SZ);
        uint8_t *sblob = (uint8_t *)calloc(1, 436);
        CUdeviceptr d = 0;
        CUmodule m = 0;
        void *lib2 = NULL;
        size_t at = 0;
        int ra = -99, rh = -99, rd = -99, rm = -99, rg = -99, rl = -99, rs = -99;
        int rl2 = -99, rg2 = -99, rx2 = -99, rs2 = -99;
        int rl3 = -99, rg3 = -99, rx3 = -99, rs3 = -99;
        int rh4 = -99, ru3 = -99, rl4 = -99, rs4 = -99;
        int match1 = 0, match2 = 0, matchEx = 0, matchStEx = 0, matchStLeg = 0;
        unsigned i;
        int rc;
        memset(&r, 0, sizeof r);
        if (!ob || !jitlog || !pat || !sblob) {
            free(ob); free(jitlog); free(pat); free(sblob);
            r.status = CUDA_OOM;
            return reply(c, op, &r, sizeof r, NULL, 0);
        }
        ensure_cl_ctx(cl);
        if (!cu_avail || !p_cuMemAlloc_v2 || !p_cuMemFree_v2 ||
            !p_cuMemcpyHtoD_v2 || !p_cuMemcpyDtoH_v2 || !p_cuModuleLoadData ||
            !p_cuModuleGetFunction || (!p_cuLaunchKernel && !p_cuLaunchKernelEx) ||
            !p_cuCtxSynchronize || !p_cuModuleUnload) {
            r.status = GM_ERR_NOT_SUPPORTED;
            r.outlen = (uint32_t)_snprintf(ob, ST_OB_SZ,
                "selftest SKIP missing-binding cu=%d\n", cu_avail);
        } else {
            for (i = 0; i < ST_PAT_SZ; i++) pat[i] = (uint8_t)(i & 0xff);
            ra = (int)p_cuMemAlloc_v2(&d, ST_PAT_SZ);
            if (ra == 0) rh = (int)p_cuMemcpyHtoD_v2(d, pat, ST_PAT_SZ);
            if (rh == 0) {
                memset(pat, 0, ST_PAT_SZ);
                rd = (int)p_cuMemcpyDtoH_v2(pat, d, ST_PAT_SZ);
                if (rd == 0) {
                    match1 = 1;
                    for (i = 0; i < ST_PAT_SZ; i++)
                        if (pat[i] != (uint8_t)(i & 0xff)) { match1 = 0; break; }
                }
            }
            if (match1) {
                CUfunction f = 0;
                uint32_t n = ST_PAT_SZ;
                void *kp[2];
                rm = (int)p_cuModuleLoadData(&m, ptx);
                if (rm != 0 && p_cuModuleLoadDataEx) {
                    /* second try with a JIT log so the text shows exactly why */
                    int opt[] = { 5 /* ERROR_LOG_BUFFER */,
                                  6 /* ERROR_LOG_BUFFER_SIZE_BYTES */,
                                  12 /* LOG_VERBOSE */ };
                    void *val[] = { jitlog, (void *)(uintptr_t)ST_JIT_SZ,
                                    (void *)(uintptr_t)1 };
                    memset(jitlog, 0, ST_JIT_SZ);
                    rm = (int)p_cuModuleLoadDataEx(&m, ptx, 3, opt, val);
                }
                if (rm == 0) rg = (int)p_cuModuleGetFunction(&f, m, "fill_ab");
                if (rg == 0) {
                    kp[0] = &d; kp[1] = &n;
                    if (p_cuLaunchKernelEx) {
                        gm_launch_config_t cfg1;
                        memset(&cfg1, 0, sizeof cfg1);
                        cfg1.g[0] = 16; cfg1.g[1] = 1; cfg1.g[2] = 1;
                        cfg1.g[3] = 256; cfg1.g[4] = 1; cfg1.g[5] = 1;
                        rl = (int)p_cuLaunchKernelEx(&cfg1, f, kp, NULL);
                    } else if (p_cuLaunchKernel) {
                        rl = (int)p_cuLaunchKernel(f, 16, 1, 1, 256, 1, 1, 0, NULL, kp, NULL);
                    } else {
                        rl = GM_ERR_NOT_SUPPORTED;
                    }
                    if (rl == 0) rs = (int)p_cuCtxSynchronize();
                }
                if (rs == 0) {
                    int rv;
                    memset(pat, 0, ST_PAT_SZ);
                    rv = (int)p_cuMemcpyDtoH_v2(pat, d, ST_PAT_SZ);
                    if (rv == 0) {
                        match2 = 1;
                        for (i = 0; i < ST_PAT_SZ; i++)
                            if (pat[i] != 171) { match2 = 0; break; }
                    }
                }
                if (p_cuLibraryLoadData && p_cuLibraryGetKernel &&
                    p_cuLaunchKernelEx && p_cuLibraryUnload) {
                    /* Ex leg: same kernel shape via the library path and our
                     * gm_launch_config_t. Torch uses this path. */
                    void *k2 = NULL;
                    gm_launch_config_t cfg2;
                    rl2 = (int)p_cuLibraryLoadData(&lib2, ptx_cd, NULL, NULL,
                                                   0, NULL, NULL, 0);
                    if (rl2 == 0)
                        rg2 = (int)p_cuLibraryGetKernel(&k2, lib2, "fill_cd");
                    if (rg2 == 0) {
                        memset(&cfg2, 0, sizeof cfg2);
                        cfg2.g[0] = 16; cfg2.g[1] = 1; cfg2.g[2] = 1;
                        cfg2.g[3] = 256; cfg2.g[4] = 1; cfg2.g[5] = 1;
                        kp[0] = &d; kp[1] = &n;
                        rx2 = (int)p_cuLaunchKernelEx(&cfg2, k2, kp, NULL);
                        if (rx2 == 0) rs2 = (int)p_cuCtxSynchronize();
                    }
                    if (rs2 == 0) {
                        int rv2;
                        memset(pat, 0, ST_PAT_SZ);
                        rv2 = (int)p_cuMemcpyDtoH_v2(pat, d, ST_PAT_SZ);
                        if (rv2 == 0) {
                            matchEx = 1;
                            for (i = 0; i < ST_PAT_SZ; i++)
                                if (pat[i] != 205) { matchEx = 0; break; }
                        }
                    }
                } else
                    rl2 = rg2 = rx2 = rs2 = -98; /* Ex bindings missing */
                if (p_cuLibraryLoadData && p_cuLibraryGetKernel &&
                    p_cuLibraryUnload &&
                    (p_cuLaunchKernelEx ||
                     (p_cuKernelGetFunction && p_cuLaunchKernel))) {
                    /* Struct legs: torch-shaped params (u32 + 432B blob,
                     * dptr 3x at +40/+176/+312) via Ex AND kfunc+legacy.
                     * PASS both + torch 700 => torch's VALUES guilty. */
                    void *k3 = NULL, *lib3 = NULL, *uf3 = NULL;
                    gm_launch_config_t cfg3;
                    void *kp3[2];
                    uint32_t n3 = ST_PAT_SZ;
                    memset(sblob, 0, 436);
                    memcpy(sblob, &n3, 4);
                    memcpy(sblob + 4 + 40, &d, 8);
                    memcpy(sblob + 4 + 176, &d, 8);
                    memcpy(sblob + 4 + 312, &d, 8);
                    kp3[0] = sblob; kp3[1] = sblob + 4;
                    rl3 = (int)p_cuLibraryLoadData(&lib3, ptx_st, NULL, NULL,
                                                   0, NULL, NULL, 0);
                    if (rl3 == 0)
                        rg3 = (int)p_cuLibraryGetKernel(&k3, lib3, "stfill");
                    if (rg3 == 0) {
                        memset(&cfg3, 0, sizeof cfg3);
                        cfg3.g[0] = 16; cfg3.g[1] = 1; cfg3.g[2] = 1;
                        cfg3.g[3] = 256; cfg3.g[4] = 1; cfg3.g[5] = 1;
                        rx3 = (int)p_cuLaunchKernelEx(&cfg3, k3, kp3, NULL);
                        if (rx3 == 0) rs3 = (int)p_cuCtxSynchronize();
                    }
                    if (rs3 == 0) {
                        int rv3;
                        memset(pat, 0, ST_PAT_SZ);
                        rv3 = (int)p_cuMemcpyDtoH_v2(pat, d, ST_PAT_SZ);
                        if (rv3 == 0) {
                            matchStEx = 1;
                            for (i = 0; i < ST_PAT_SZ; i++)
                                if (pat[i] != 231) { matchStEx = 0; break; }
                        }
                    }
                    if (rs3 == 0 && rg3 == 0) {
                        memset(pat, 0, ST_PAT_SZ);
                        rh4 = (int)p_cuMemcpyHtoD_v2(d, pat, ST_PAT_SZ);
                        if (rh4 == 0) {
                            if (p_cuLaunchKernelEx) {
                                ru3 = 0;
                                rl4 = (int)p_cuLaunchKernelEx(&cfg3, k3, kp3, NULL);
                            } else if (p_cuKernelGetFunction && p_cuLaunchKernel) {
                                ru3 = (int)p_cuKernelGetFunction(&uf3, k3);
                                if (ru3 == 0 && uf3)
                                    rl4 = (int)p_cuLaunchKernel(uf3, 16, 1, 1,
                                                                256, 1, 1, 0, NULL,
                                                                kp3, NULL);
                            }
                            if (rl4 == 0) rs4 = (int)p_cuCtxSynchronize();
                        }
                    }
                    if (rs4 == 0) {
                        int rv4;
                        memset(pat, 0, ST_PAT_SZ);
                        rv4 = (int)p_cuMemcpyDtoH_v2(pat, d, ST_PAT_SZ);
                        if (rv4 == 0) {
                            matchStLeg = 1;
                            for (i = 0; i < ST_PAT_SZ; i++)
                                if (pat[i] != 231) { matchStLeg = 0; break; }
                        }
                    }
                    if (lib3) p_cuLibraryUnload(lib3);
                } else
                    rl3 = rg3 = rx3 = rs3 = rh4 = ru3 = rl4 = rs4 = -98;
            }
            if (m) p_cuModuleUnload(m);
            if (lib2) p_cuLibraryUnload(lib2);
            if (ra == 0) p_cuMemFree_v2(d);
            /* Culprit is the first nonzero stage rc in run order (a skipped
             * stage keeps -99 but is unreachable past an earlier failure);
             * all-zero with a mismatch => 801. */
            r.status = GM_OK;
            if (!match1)
                r.status = ra ? ra : rh ? rh : rd ? rd : GM_ERR_NOT_SUPPORTED;
            else if (!match2)
                r.status = rm ? rm : rg ? rg : rl ? rl : rs ? rs : GM_ERR_NOT_SUPPORTED;
            else if (!matchEx)
                r.status = rl2 ? rl2 : rg2 ? rg2 : rx2 ? rx2 : rs2 ? rs2 : GM_ERR_NOT_SUPPORTED;
            else if (!matchStEx)
                r.status = rl3 ? rl3 : rg3 ? rg3 : rx3 ? rx3 : rs3 ? rs3 : GM_ERR_NOT_SUPPORTED;
            else if (!matchStLeg)
                r.status = rh4 ? rh4 : ru3 ? ru3 : rl4 ? rl4 : rs4 ? rs4 : GM_ERR_NOT_SUPPORTED;
            at += (size_t)_snprintf(ob + at, ST_OB_SZ - at,
                "alloc rc=%d dev=0x%llx\nh2d rc=%d\nd2h rc=%d match=%d\n"
                "mod rc=%d\ngetfn rc=%d\nlaunch rc=%d\nsync rc=%d\nverify match=%d\n"
                "exlib rc=%d\nexgetk rc=%d\nexlaunch rc=%d\nexsync rc=%d\nexverify match=%d\n"
                "stlib rc=%d\nstgetk rc=%d\nstex rc=%d\nstexsync rc=%d\nstexmatch=%d\n"
                "sth2d rc=%d\nstkfunc rc=%d\nstleg rc=%d\nstlegsync rc=%d\nstlegmatch=%d\n"
                "jit: %.512s\n"
                "SELFTEST %s\n",
                ra, (unsigned long long)d, rh, rd, match1,
                rm, rg, rl, rs, match2,
                rl2, rg2, rx2, rs2, matchEx,
                rl3, rg3, rx3, rs3, matchStEx,
                rh4, ru3, rl4, rs4, matchStLeg,
                jitlog, (match2 && matchEx && matchStEx && matchStLeg) ? "PASS" : "FAIL");
            r.outlen = (uint32_t)at;
        }
        hlog("selftest %s\n", r.status == GM_OK ? "PASS" : "FAIL");
        rc = reply(c, op, &r, sizeof r, ob, r.outlen);
        free(ob); free(jitlog); free(pat); free(sblob);
        return rc;
    }
    if (op == GM_OP_CTX_RESET) {
        /* Explicit op form of gm_client_heal. Frees only this client's
         * resources and recreates its ctx. */
        gm_resp_ctx_reset_t r;
        uint32_t counts[7] = { 0 };
        memset(&r, 0, sizeof r);
        gm_drop_client_res(cl, counts, GM_RES_POISON);
        ensure_cl_ctx(cl);
        r.libs = counts[0]; r.kerns = counts[1]; r.mems = counts[2];
        r.mods = counts[3]; r.fns = counts[4]; r.streams = counts[5];
        r.events = counts[6];
        r.status = (cl && cl->ctx) ? GM_OK : 201;
        hlog("ctxreset cid=%u st=%d libs=%u kerns=%u mems=%u mods=%u fns=%u streams=%u events=%u\n",
             cid, r.status, r.libs, r.kerns, r.mems, r.mods, r.fns, r.streams, r.events);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_PROBE7) {
        typedef void (*p7_f)(void *);
        static uint64_t *p7tbl = NULL;
        gm_req_probe7_t q;
        gm_resp_probe7_t r;
        static uint8_t pbuf[24];
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len == sizeof q) {
            memcpy(&q, body, sizeof q);
    #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
            if (!p7tbl && p_cuGetExportTable) {
                const void **tbl = NULL;
                gm_cu_uuid_t id;
                memcpy(id.bytes, q.guid, 16);
                if (p_cuGetExportTable((const void **)&tbl, &id) == 0 && tbl)
                    p7tbl = (uint64_t *)tbl;
            }
            if (q.slot >= 0 && p7tbl && p7tbl[0] >= 8 * ((uint64_t)q.slot + 2) && p7tbl[1 + q.slot]) {
                memcpy(pbuf, q.in24, sizeof pbuf);
                av_armed = 1;
                if (setjmp(av_jmp) == 0) {
                    ((p7_f)p7tbl[1 + q.slot])(pbuf);
                    r.status = 0;
                    memcpy(r.out, pbuf, 24);
                } else {
                    r.status = -100;
                }
                av_armed = 0;
                dlog("probe7 slot=%d status=%d d0=%llx d1=%llx d2=%llx\n",
                     q.slot, r.status, (unsigned long long)((uint64_t *)pbuf)[0],
                     (unsigned long long)((uint64_t *)pbuf)[1],
                     (unsigned long long)((uint64_t *)pbuf)[2]);
            } else {
                dlog("probe7 no table\n");
            }
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_TOOLS_BUFFER) {
        enum { TBUF_SZ = 4096 };
        gm_req_tools_buffer_t q;
        gm_resp_tools_buffer_t r;
        unsigned char *tbuf = (unsigned char *)calloc(1, TBUF_SZ);
        unsigned n = 0;
        int rc;
        r.status = GM_OK;
        r.n = 0;
        if (!tbuf) {
            r.status = CUDA_OOM;
            return reply(c, op, &r, sizeof r, NULL, 0);
        }
        if (len == sizeof q && p_cuGetExportTable) {
            memcpy(&q, body, sizeof q);
            static const gm_cu_uuid_t tools_id = {{
                (char)0xa0, (char)0x94, (char)0x79, (char)0x8c,
                (char)0x2e, (char)0x74, (char)0x2e, (char)0x74,
                (char)0x93, (char)0xf2, (char)0x08, (char)0x00,
                (char)0x20, (char)0x0c, (char)0x0a, (char)0x66 }};
            const void *tbl = NULL;
            int trc = p_cuGetExportTable(&tbl, &tools_id);
            dlog("toolsbuf: table rc=%d tbl=%p\n", trc, tbl);
            if (trc == 0 && tbl) {
                const gm_tools_table_t *t = (const gm_tools_table_t *)tbl;
                if (t->get_unknown_buffer) {
                    void *dp = NULL;
                    unsigned long long sz = 0;
                    dlog("toolsbuf: fn=%p\n", (void *)t->get_unknown_buffer);
                    t->get_unknown_buffer(&dp, &sz);
                    dlog("toolsbuf: dp=%p sz=%llu\n", dp, sz);
                    if (dp && sz > 0) {
                        unsigned want = sz > TBUF_SZ ? TBUF_SZ : (unsigned)sz;
                        if (q.max_bytes && want > q.max_bytes) want = q.max_bytes;
                        memcpy(tbuf, dp, want);
                        n = want;
                    }
                }
            }
        }
        r.n = n;
        dlog("op=TOOLS_BUFFER -> status=%d n=%u\n", r.status, n);
        rc = reply(c, op, &r, sizeof r, n ? tbuf : NULL, n);
        free(tbuf);
        return rc;
    }
    if (op == GM_OP_NATIVE_GUID) {
        /* Export table discovery via cuGetExportTable. */
        gm_resp_native_guid_t r;
        uint64_t out[64];
        uint32_t volatile cnt = 0;
        r.status = GM_OK; r.reserved = 0; r.count = 0;
        if (len >= sizeof(gm_req_native_guid_t)) {
            gm_req_native_guid_t *q = (gm_req_native_guid_t *)body;
            const unsigned char *g = body + sizeof(*q);
            if (len >= sizeof(*q) + (size_t)q->count * 16u && q->count <= 64) {
                uint32_t volatile i;
                cnt = q->count;
                for (i = 0; i < cnt; i++) {
                    const void *tbl0 = NULL; gm_cu_uuid_t id;
                    memcpy(id.bytes, g + (size_t)i * 16u, 16);
                    out[i] = 0;
            #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
                    av_armed = 1;
                    if (setjmp(av_jmp) == 0) {
                        if (p_cuGetExportTable && p_cuGetExportTable(&tbl0, &id) == 0 && tbl0)
                            out[i] = *(const uint64_t *)tbl0;
                    } else out[i] = 0;
                    av_armed = 0;
                }
                r.count = cnt;
            } else r.status = GM_ERR_BAD_MSG;
        } else r.status = GM_ERR_BAD_MSG;
        dlog("op=NATIVE_GUID count=%u -> status=%d\n", cnt, r.status);
        return reply(c, op, &r, sizeof r, cnt ? out : NULL, cnt * 8);
    }
    if (op == GM_OP_NATIVE_SLOT) {
        /* Invoke export-table slot locally with host-owned buffers. */
        gm_resp_native_slot_t r;
        unsigned char * volatile b1 = (unsigned char *)calloc(1, GM_NATIVE_MAX);
        unsigned char * volatile b2 = (unsigned char *)calloc(1, GM_NATIVE_MAX);
        r.status = GM_ERR_NOT_SUPPORTED; r.reserved = 0; r.n1 = 0; r.n2 = 0;
        if (!b1 || !b2) {
            free(b1); free(b2);
            r.status = CUDA_OOM;
            return reply(c, op, &r, sizeof r, NULL, 0);
        }
        if (len >= sizeof(gm_req_native_slot_t)) {
            gm_req_native_slot_t *q = (gm_req_native_slot_t *)body;
            uint32_t n1 = q->n1, n2 = q->n2;
            const unsigned char *d = body + sizeof(*q);
            if (n1 <= GM_NATIVE_MAX && n2 <= GM_NATIVE_MAX &&
                len >= sizeof(*q) + n1 + n2) {
                const void *tbl0 = NULL; gm_cu_uuid_t id;
                memcpy(id.bytes, q->guid, 16);
                if (n1) memcpy(b1, d, n1);
                if (n2) memcpy(b2, d + n1, n2);
        #ifdef _WIN32
        if (!av_reg) { AddVectoredExceptionHandler(1, av_handler); av_reg = 1; }
#endif
                av_armed = 1;
                if (setjmp(av_jmp) == 0) {
                    if (p_cuGetExportTable && p_cuGetExportTable(&tbl0, &id) == 0 && tbl0) {
                        const uint64_t *tbl = (const uint64_t *)tbl0;
                        uint64_t volatile fnaddr = 0; int volatile have = 0;
                        if (gm_is_g2(q->guid)) { if (!gm_slot_blocked(q->guid, q->slot) && q->slot <= 64 && tbl[q->slot]) { fnaddr = tbl[q->slot]; have = 1; } }
                        else { uint64_t size = *(const uint64_t *)tbl0; if ((uint64_t)q->slot * 8 + 16 <= size && tbl[q->slot + 1]) { fnaddr = tbl[q->slot + 1]; have = 1; } }
                        if (have) {
                            typedef int (*nslot_f)(void *, void *);
                            nslot_f fn = (nslot_f)(uintptr_t)fnaddr;
                            ensure_cl_ctx(cl);
                            if (setjmp(av_jmp) == 0) r.status = fn(n1 ? b1 : NULL, n2 ? b2 : NULL);
                            else r.status = -100;
                            r.n1 = n1; r.n2 = n2;
                        } else r.status = GM_ERR_BAD_MSG;
                    } else r.status = GM_ERR_NOT_SUPPORTED;
                } else r.status = -100;
                av_armed = 0;
            } else r.status = GM_ERR_BAD_MSG;
        } else r.status = GM_ERR_BAD_MSG;
        dlog("op=NATIVE_SLOT slot=%u n1=%u n2=%u -> status=%d\n",
             len >= 20 ? ((gm_req_native_slot_t *)body)->slot : 9999,
             len >= 28 ? ((gm_req_native_slot_t *)body)->n1 : 0,
             len >= 28 ? ((gm_req_native_slot_t *)body)->n2 : 0, r.status);
        if (r.status != GM_ERR_BAD_MSG && (r.n1 || r.n2)) {
            unsigned char *ob = (unsigned char *)malloc(r.n1 + r.n2);
            int rc;
            if (ob) {
                if (r.n1) memcpy(ob, b1, r.n1);
                if (r.n2) memcpy(ob + r.n1, b2, r.n2);
                rc = reply(c, op, &r, sizeof r, ob, r.n1 + r.n2);
                free(ob);
            } else {
                r.status = CUDA_OOM; r.n1 = 0; r.n2 = 0;
                rc = reply(c, op, &r, sizeof r, NULL, 0);
            }
            free(b1); free(b2);
            return rc;
        }
        free(b1); free(b2);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_GET_LOG) {
        /* Self-serve diagnostics: ship the in-memory hlog ring. */
        int32_t st = GM_OK;
        uint32_t n = 0;
        char *snap = log_ring_snap(&n);
        int rc = reply(c, op, &st, sizeof st, snap, n);
        free(snap);
        return rc;
    }
    if (op == GM_OP_GET_TOOL) {
        /* Dev-only diagnostic fetch, no INIT required so analyzer clients
         * never arm a profiling range. Basename-confined to nvfwd_*
         * artifacts and nsys/sqlite reports in the working directory.
         * len==64: plain name (first chunk); len==80: name+off+chunk. */
        static const uint32_t GT_CHUNK = 8u * 1024u * 1024u;
        struct { int32_t st; int32_t _rsv; uint32_t total; } rh;
        char name[65];
        uint64_t off = 0;
        uint32_t want = GT_CHUNK;
        FILE *fp = NULL;
        long fsize = 0;
        uint8_t *buf = NULL;
        uint32_t got = 0;
        size_t i, nlen;
        int named_ok = 0;
        if (len != sizeof(gm_req_get_tool_t) && len != 80u) {
            rh.st = GM_ERR_BAD_MSG; rh._rsv = 0; rh.total = 0;
            return reply(c, op, &rh, sizeof rh, NULL, 0);
        }
        memcpy(name, body, 64);
        name[64] = '\0';
        if (len == 80u) {
            memcpy(&off, (const char *)body + 64, 8);
            memcpy(&want, (const char *)body + 72, 4);
            if (want == 0 || want > GT_CHUNK) want = GT_CHUNK;
        }
        nlen = strlen(name);
        if (nlen > 0 && nlen <= 64 && !strstr(name, "..")) {
            for (i = 0; i < nlen; i++) {
                unsigned char ch = (unsigned char)name[i];
                int ok_ch = (ch >= 'A' && ch <= 'Z') ||
                            (ch >= 'a' && ch <= 'z') ||
                            (ch >= '0' && ch <= '9') ||
                            ch == '.' || ch == '_' || ch == '-';
                if (!ok_ch) break;
            }
            if (i == nlen &&
                (!strncmp(name, "nvfwd_", 6) ||
                 (nlen > 9 && !strcmp(name + nlen - 9, ".nsys-rep")) ||
                 (nlen > 7 && !strcmp(name + nlen - 7, ".sqlite"))))
                named_ok = 1;
        }
        if (!named_ok) {
            rh.st = GM_ERR_BAD_MSG; rh._rsv = 0; rh.total = 0;
            return reply(c, op, &rh, sizeof rh, NULL, 0);
        }
#ifdef _WIN32
        {
            char cwd_abs[MAX_PATH], target_abs[MAX_PATH];
            size_t clen;
            if (_fullpath(cwd_abs, ".", sizeof(cwd_abs)) &&
                _fullpath(target_abs, name, sizeof(target_abs))) {
                clen = strlen(cwd_abs);
                while (clen > 0 && (cwd_abs[clen - 1] == '\\' || cwd_abs[clen - 1] == '/'))
                    cwd_abs[--clen] = '\0';
                if (clen > 0 && _strnicmp(target_abs, cwd_abs, clen) == 0 &&
                    (target_abs[clen] == '\\' || target_abs[clen] == '/'))
                    fp = fopen(target_abs, "rb");
            }
        }
#else
        {
            char cwd_abs[4096], target_abs[4096];
            size_t clen;
            if (realpath(".", cwd_abs) && realpath(name, target_abs)) {
                clen = strlen(cwd_abs);
                while (clen > 1 && cwd_abs[clen - 1] == '/')
                    cwd_abs[--clen] = '\0';
                if ((clen == 1 && cwd_abs[0] == '/' && target_abs[0] == '/') ||
                    (clen > 1 && strncmp(target_abs, cwd_abs, clen) == 0 &&
                     target_abs[clen] == '/')) {
                    int fd = openat(AT_FDCWD, name, O_RDONLY | O_NOFOLLOW);
                    if (fd >= 0) {
                        fp = fdopen(fd, "rb");
                        if (!fp) close(fd);
                    }
                }
            }
        }
#endif
        if (!fp) {
            rh.st = GM_ERR_NOT_SUPPORTED; rh._rsv = 0; rh.total = 0;
            return reply(c, op, &rh, sizeof rh, NULL, 0);
        }
        fseek(fp, 0, SEEK_END);
        fsize = ftell(fp);
        if (fsize < 0 || (uint64_t)fsize < off) {
            fclose(fp);
            rh.st = GM_ERR_BAD_MSG; rh._rsv = 0; rh.total = 0;
            return reply(c, op, &rh, sizeof rh, NULL, 0);
        }
        fseek(fp, (long)off, SEEK_SET);
        if ((uint64_t)fsize - off < want) want = (uint32_t)((uint64_t)fsize - off);
        buf = (uint8_t *)malloc(want ? want : 1);
        if (buf && want) got = (uint32_t)fread(buf, 1, want, fp);
        fclose(fp);
        if (!buf) {
            rh.st = GM_ERR_QUOTA; rh._rsv = 0; rh.total = 0;
            return reply(c, op, &rh, sizeof rh, NULL, 0);
        }
        rh.st = GM_OK; rh._rsv = 0; rh.total = (uint32_t)fsize;
        {
            int rc = reply(c, op, &rh, sizeof rh, buf, got);
            free(buf);
            return rc;
        }
    }
    if (op == GM_OP_DRIVER_VERSION) {
        gm_resp_driver_version_t r;
        r.status = GM_ERR_NOT_SUPPORTED;
        r.version = 0;
        if (p_cuDriverGetVersion) {
            int v = 0;
            int rc = p_cuDriverGetVersion(&v);
            if (rc == 0) { r.status = GM_OK; r.version = v; }
            else r.status = rc;
            dlog("op=DRIVER_VERSION -> status=%d v=%d\n", r.status, v);
        } else {
            dlog("op=DRIVER_VERSION -> no pfn\n");
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_DEVICE_GET_LUID) {
        gm_resp_luid_t r;
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len == sizeof(gm_req_luid_t) && p_cuDeviceGetLuid) {
            gm_req_luid_t *q = (gm_req_luid_t *)body;
            int dev = q->device < 0 ? 0 : q->device;
            char luid[8] = {0};
            unsigned mask = 0;
            int rc = p_cuDeviceGetLuid(luid, &mask, dev);
            if (rc == 0) {
                r.status = GM_OK;
                if (!(g_cfg.mask_ids || g_cfg.mask_info)) {
                    memcpy(r.luid, luid, 8);
                    r.mask = mask;
                }
            } else r.status = rc;
            dlog("op=LUID dev=%d -> status=%d mask=0x%x\n", dev, r.status, mask);
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_DEVICE_GET_PCI_BUS) {
        gm_resp_pci_t r;
        memset(&r, 0, sizeof r);
        r.status = GM_ERR_NOT_SUPPORTED;
        if (len == sizeof(gm_req_pci_t) && p_cuDeviceGetPciBusId) {
            gm_req_pci_t *q = (gm_req_pci_t *)body;
            int dev = q->device < 0 ? 0 : q->device;
            char tmp[16] = {0};
            int rc = p_cuDeviceGetPciBusId(tmp, sizeof tmp, dev);
            if (rc == 0) {
                r.status = GM_OK;
                if (!(g_cfg.mask_ids || g_cfg.mask_info))
                    memcpy(r.id, tmp, sizeof r.id);
            } else r.status = rc;
            dlog("op=PCI dev=%d -> status=%d id=%s\n", dev, r.status, tmp);
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEM_FREE) {
        gm_resp_mem_free_t r;
        if (len != sizeof(gm_req_mem_free_t))
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            gm_req_mem_free_t *q = (gm_req_mem_free_t *)body;
            int i;
            guard_lock();
            i = mem_idx(cid, q->handle);
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                uint64_t sz = mem_sz[(unsigned)i];
                CUdeviceptr fd = mem_dev[(unsigned)i];
                int pooled = 0;
                if (sz <= GM_VRAM_POOL_ITEM_MAX && p_cuMemsetD8Async) {
                    ensure_cl_ctx(cl);
                    if (p_cuMemsetD8Async(fd, 0, sz, NULL) == 0 &&
                        gm_vram_pool_push(cl ? cl->dev_idx : 0, fd, sz)) {
                        pooled = 1;
                        st = GM_OK;
                    }
                }
                if (!pooled)
                    st = (int32_t)p_cuMemFree_v2(fd);
                if (st == GM_OK) { /* compact: move last entry into the hole */
                    unsigned u = (unsigned)i;
                    mem_n--;
                    mem_dev[u] = mem_dev[mem_n];
                    mem_sz[u] = mem_sz[mem_n];
                    mem_fake[u] = mem_fake[mem_n];
                    mem_cid[u] = mem_cid[mem_n];
                    guard_sub_alloc(cl, sz);
                }
            }
            guard_unlock();
        }
        r.status = st;
        dlog("op=MEM_FREE len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MODULE_LOAD) {
        gm_resp_module_load_t r;
        gm_req_module_load_t *q = (gm_req_module_load_t *)body;
        r.handle = 0;
        if (len < sizeof *q || (uint64_t)len != sizeof *q + q->size ||
            q->size == 0)
            st = GM_ERR_BAD_MSG; /* payload already in body, just drop it */
        else if (guard_chk_ptx(q->size) != GM_OK)
            st = GM_ERR_QUOTA;
        else if (!cu_avail)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            char *img = (char *)malloc((size_t)q->size + 1);
            CUmodule m = 0;
            if (!img)
                return -1;
            memcpy(img, body + sizeof *q, (size_t)q->size);
            img[(size_t)q->size] = 0; /* driver takes a NUL-terminated string */
            st = (int32_t)p_cuModuleLoadData(&m, img);
            if (st != GM_OK) {
                /* second try with a JIT log so the guest author sees why */
                typedef int (*ex_f)(void **, const void *, unsigned,
                                    int *, void **);
                ex_f ex = (ex_f)(void *)GetProcAddress(cu_h,
                                                       "cuModuleLoadDataEx");
                if (ex) {
                    enum { JITLOG_SZ = 4096 };
                    char *jitlog = (char *)calloc(1, JITLOG_SZ);
                    if (jitlog) {
                        int opt[] = { 5 /* ERROR_LOG_BUFFER */,
                                      6 /* ERROR_LOG_BUFFER_SIZE_BYTES */,
                                      12 /* LOG_VERBOSE */ };
                        void *val[] = { jitlog, (void *)(uintptr_t)JITLOG_SZ,
                                        (void *)(uintptr_t)1 };
                        st = (int32_t)ex(&m, img, 3, opt, val);
                        dlog("op=MODULE_LOAD jit: %s\n", jitlog);
                        free(jitlog);
                    }
                }
            }
            free(img);
            if (st == GM_OK) {
                guard_lock();
                if (mod_grow()) {
                    guard_unlock();
                    if (p_cuModuleUnload) p_cuModuleUnload(m);
                    st = CUDA_OOM;
                } else {
                    r.handle = next_fake++;
                    mod_real[mod_n] = m;
                    mod_fake[mod_n] = r.handle;
                    mod_cid[mod_n] = cid;
                    mod_n++;
                    guard_unlock();
                    {
                        uint64_t fh64 = mod_fnv64(body + sizeof *q, q->size);
                        mod_cache_put(fh64, q->size, GM_MOD_KIND_MODULE,
                                      cl ? cl->dev_idx : 0, m,
                                      cl ? cl->ctx : NULL,
                                      cl ? cl->ctx_explicit : 0);
                        mod_cache_save_blob(fh64, q->size, body + sizeof *q);
                    }
                }
            }
        }
        r.status = st;
        dlog("op=MODULE_LOAD len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_GET_FUNCTION) {
        gm_resp_get_function_t r;
        gm_req_get_function_t *q = (gm_req_get_function_t *)body;
        r.function = 0;
        if (len != sizeof *q || !memchr(q->name, 0, sizeof q->name))
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            CUmodule mreal = 0;
            int i;
            guard_lock();
            i = mod_idx(cid, q->module);
            if (i >= 0) mreal = mod_real[(unsigned)i];
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                CUfunction f = 0;
                st = (int32_t)p_cuModuleGetFunction(&f, mreal, q->name);
                if (st == GM_OK) {
                    guard_lock();
                    if (fn_grow()) {
                        guard_unlock();
                        st = CUDA_OOM;
                    } else {
                        r.function = next_fake++;
                        fn_real[fn_n] = f;
                        fn_fake[fn_n] = r.function;
                        fn_mod[fn_n] = q->module;
                        fn_cid[fn_n] = cid;
                        fn_n++;
                        guard_unlock();
                    }
                }
            }
        }
        r.status = st;
        dlog("op=GET_FUNCTION len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LAUNCH_KERNEL) {
        gm_resp_launch_kernel_t r;
        gm_req_launch_kernel_t *q = (gm_req_launch_kernel_t *)body;
        int lrc;
        if (len < sizeof *q || (uint64_t)len != sizeof *q + q->args_size ||
            q->args_size > GM_MAX_LAUNCH_ARGS || (q->args_size & 7u))
            st = GM_ERR_BAD_MSG; /* payload already in body, just drop it */
        else if ((lrc = guard_chk_launch(q->gx, q->gy, q->gz,
                                         q->bx, q->by, q->bz)) != GM_OK)
            st = lrc;
        else if ((lrc = mon_chk_exec_dev(cl ? cl->dev_idx : 0)) != GM_OK)
            st = lrc;
        else if (!cu_avail)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            CUfunction freal = 0;
            uint64_t slots[GM_MAX_LAUNCH_ARGS / 8];
            void *kp[GM_MAX_LAUNCH_ARGS / 8];
            uint32_t k, np = q->args_size / 8u;
            uint8_t *ab = body + sizeof *q;
            int i;
            guard_lock();
            i = fn_idx(cid, q->function);
            if (i >= 0) {
                freal = fn_real[(unsigned)i];
                for (k = 0; k < np; k++) {
                    uint64_t v;
                    uint64_t moff = 0;
                    int m;
                    memcpy(&v, ab + (size_t)k * 8u, 8);
                    m = mem_range(cid, v, &moff);
                    slots[k] = (m < 0) ? v : mem_dev[(unsigned)m] + moff;
                    kp[k] = slots + k;
                }
            }
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                if (p_cuLaunchKernelEx) {
                    gm_launch_config_t cfg;
                    memset(&cfg, 0, sizeof cfg);
                    cfg.g[0] = q->gx; cfg.g[1] = q->gy; cfg.g[2] = q->gz;
                    cfg.g[3] = q->bx; cfg.g[4] = q->by; cfg.g[5] = q->bz;
                    st = (int32_t)p_cuLaunchKernelEx(&cfg, freal,
                                                     np ? kp : NULL, NULL);
                } else if (p_cuLaunchKernel) {
                    st = (int32_t)p_cuLaunchKernel(freal, q->gx,
                                                   q->gy, q->gz, q->bx, q->by,
                                                   q->bz, 0, NULL, np ? kp : NULL,
                                                   NULL);
                } else {
                    st = GM_ERR_NOT_SUPPORTED;
                }
                if (gm_is_fault(st)) gm_client_heal(cl);
            }
        }
        r.status = st;
        dlog("op=LAUNCH_KERNEL len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_CTX_SET_CURRENT) {
        gm_req_ctx_set_current_t *q = (gm_req_ctx_set_current_t *)body;
        gm_resp_ctx_set_current_t r;
        int32_t st;
        int match_dev = -1;
        unsigned di;
        if (len == sizeof *q && cl && q->handle != 0) {
            for (di = 0; di < GM_MAX_DEVS; di++) {
                if (q->handle == (uint64_t)(uintptr_t)cl->ctxs[di] ||
                    q->handle == (uint64_t)(uintptr_t)cl->retained_ctxs[di]) {
                    match_dev = (int)di;
                    break;
                }
            }
            if (match_dev < 0 &&
                (q->handle == (uint64_t)(uintptr_t)cl->ctx ||
                 q->handle == (uint64_t)(uintptr_t)cl->retained_ctx))
                match_dev = cl->dev_idx;
        }
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else if (q->handle != 0 && match_dev < 0) {
            st = GM_ERR_BAD_MSG;
        } else {
            void *c0 = (void *)(uintptr_t)q->handle;
            st = (int32_t)p_cuCtxSetCurrent(c0);
            if (st == GM_OK && cl && c0) {
                cl->ctx = c0;
                if (match_dev >= 0 && (unsigned)match_dev < GM_MAX_DEVS) {
                    cl->dev_idx = match_dev;
                    cl->ctx_explicit = cl->ctx_explicits[match_dev];
                }
            }
        }
        r.status = st;
        dlog("op=CTX_SET_CURRENT handle=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->handle : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_CTX_SYNCHRONIZE) {
        gm_resp_ctx_synchronize_t r;
        int32_t st;
        if (len != (uint32_t)sizeof(gm_req_ctx_synchronize_t)) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            st = (int32_t)p_cuCtxSynchronize();
        }
        st = gm_pop_async_err(cl, st);
        r.status = st;
        dlog("op=CTX_SYNCHRONIZE -> status=%d\n", st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_STREAM_CREATE) {
        gm_req_stream_create_t *q = (gm_req_stream_create_t *)body;
        gm_resp_stream_create_t r;
        CUstream s = NULL;
        int32_t st;
        r.handle = 0;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            st = (int32_t)p_cuStreamCreate(&s, 0);
            if (st == 201 && cl && cl->ctx) {
                gm_client_heal(cl);
                st = (int32_t)p_cuStreamCreate(&s, 0);
            }
            if (st == GM_OK) {
                guard_lock();
                if (stream_grow()) {
                    guard_unlock();
                    if (p_cuStreamDestroy_v2) p_cuStreamDestroy_v2(s);
                    st = CUDA_OOM;
                } else {
                    stream_real[stream_n] = s;
                    stream_fake[stream_n] = next_fake++;
                    stream_cid[stream_n] = cid;
                    r.handle = stream_fake[stream_n];
                    stream_n++;
                    guard_unlock();
                }
            }
        }
        r.status = st;
        r.reserved = 0;
        if (st != GM_OK)
            r.handle = 0;
        dlog("op=STREAM_CREATE -> status=%d handle=0x%llx\n", st,
             (unsigned long long)r.handle);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_STREAM_SYNCHRONIZE) {
        gm_req_stream_synchronize_t *q = (gm_req_stream_synchronize_t *)body;
        gm_resp_stream_synchronize_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            CUstream s = NULL;
            if (q->handle != 0 && gm_stream_resolve(cid, q->handle, &s)) {
                st = GM_ERR_BAD_MSG;
            } else {
                st = (int32_t)p_cuStreamSynchronize(s);
            }
        }
        st = gm_pop_async_err(cl, st);
        r.status = st;
        dlog("op=STREAM_SYNCHRONIZE handle=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->handle : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_STREAM_DESTROY) {
        gm_req_stream_destroy_t *q = (gm_req_stream_destroy_t *)body;
        gm_resp_stream_destroy_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            int i;
            guard_lock();
            i = stream_idx(cid, q->handle);
            if (i < 0) {
                st = GM_ERR_BAD_MSG;
            } else {
                unsigned k;
                st = (int32_t)p_cuStreamDestroy_v2(stream_real[i]);
                if (st == GM_OK) {
                    for (k = (unsigned)i; k + 1 < stream_n; k++) {
                        stream_real[k] = stream_real[k + 1];
                        stream_fake[k] = stream_fake[k + 1];
                        stream_cid[k] = stream_cid[k + 1];
                    }
                    stream_n--;
                }
            }
            guard_unlock();
        }
        r.status = st;
        dlog("op=STREAM_DESTROY handle=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->handle : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_EVENT_CREATE) {
        gm_req_event_create_t *q = (gm_req_event_create_t *)body;
        gm_resp_event_create_t r;
        void *e = NULL;
        int32_t st;
        r.handle = 0;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            st = (int32_t)p_cuEventCreate(&e, 0);
            if (st == GM_OK) {
                guard_lock();
                if (event_grow()) {
                    guard_unlock();
                    if (p_cuEventDestroy_v2) p_cuEventDestroy_v2(e);
                    st = CUDA_OOM;
                } else {
                    event_real[event_n] = e;
                    event_fake[event_n] = next_fake++;
                    event_cid[event_n] = cid;
                    r.handle = event_fake[event_n];
                    event_n++;
                    guard_unlock();
                }
            }
        }
        r.status = st;
        r.reserved = 0;
        if (st != GM_OK)
            r.handle = 0;
        dlog("op=EVENT_CREATE -> status=%d handle=0x%llx\n", st,
             (unsigned long long)r.handle);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_EVENT_RECORD) {
        gm_req_event_record_t *q = (gm_req_event_record_t *)body;
        gm_resp_event_record_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            void *ev = NULL;
            CUstream s = NULL;
            int ei, ok = 1;
            guard_lock();
            ei = event_idx(cid, q->event);
            if (ei < 0) ok = 0;
            else {
                ev = event_real[ei];
                if (q->stream != 0) {
                    int si = stream_idx(cid, q->stream);
                    if (si < 0) ok = 0;
                    else s = stream_real[si];
                }
            }
            guard_unlock();
            st = ok ? (int32_t)p_cuEventRecord(ev, s) : GM_ERR_BAD_MSG;
        }
        r.status = st;
        dlog("op=EVENT_RECORD event=0x%llx stream=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->event : 0),
             (unsigned long long)(len == sizeof *q ? q->stream : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_EVENT_SYNCHRONIZE) {
        gm_req_event_synchronize_t *q = (gm_req_event_synchronize_t *)body;
        gm_resp_event_synchronize_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            void *ev = NULL;
            int i;
            guard_lock();
            i = event_idx(cid, q->handle);
            if (i >= 0) ev = event_real[i];
            guard_unlock();
            st = (i < 0) ? GM_ERR_BAD_MSG
                         : (int32_t)p_cuEventSynchronize(ev);
        }
        st = gm_pop_async_err(cl, st);
        r.status = st;
        dlog("op=EVENT_SYNCHRONIZE handle=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->handle : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_EVENT_DESTROY) {
        gm_req_event_destroy_t *q = (gm_req_event_destroy_t *)body;
        gm_resp_event_destroy_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            int i;
            guard_lock();
            i = event_idx(cid, q->handle);
            if (i < 0) {
                st = GM_ERR_BAD_MSG;
            } else {
                unsigned k;
                st = (int32_t)p_cuEventDestroy_v2(event_real[i]);
                if (st == GM_OK) {
                    for (k = (unsigned)i; k + 1 < event_n; k++) {
                        event_real[k] = event_real[k + 1];
                        event_fake[k] = event_fake[k + 1];
                        event_cid[k] = event_cid[k + 1];
                    }
                    event_n--;
                }
            }
            guard_unlock();
        }
        r.status = st;
        dlog("op=EVENT_DESTROY handle=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->handle : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_STREAM_WAIT_EVENT) {
        gm_req_stream_wait_event_t *q = (gm_req_stream_wait_event_t *)body;
        gm_resp_stream_wait_event_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuStreamWaitEvent) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            void *ev = NULL;
            CUstream s = NULL;
            int ei, ok = 1;
            guard_lock();
            ei = event_idx(cid, q->event);
            if (ei < 0) ok = 0;
            else {
                ev = event_real[ei];
                if (q->stream != 0) {
                    int si = stream_idx(cid, q->stream);
                    if (si < 0 || (s = stream_real[si]) == NULL || q->flags != 0)
                        ok = 0;
                }
            }
            guard_unlock();
            st = ok ? (int32_t)p_cuStreamWaitEvent(s, ev, q->flags) : GM_ERR_BAD_MSG;
        }
        r.status = st;
        dlog("op=STREAM_WAIT_EVENT stream=0x%llx event=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->stream : 0),
             (unsigned long long)(len == sizeof *q ? q->event : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_EVENT_QUERY) {
        gm_req_event_synchronize_t *q = (gm_req_event_synchronize_t *)body;
        gm_resp_event_synchronize_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuEventQuery) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            void *ev = NULL;
            int i;
            guard_lock();
            i = event_idx(cid, q->handle);
            if (i >= 0) ev = event_real[i];
            guard_unlock();
            st = (i < 0) ? GM_ERR_BAD_MSG : (int32_t)p_cuEventQuery(ev);
        }
        r.status = st;
        dlog("op=EVENT_QUERY handle=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->handle : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_STREAM_QUERY) {
        gm_req_stream_synchronize_t *q = (gm_req_stream_synchronize_t *)body;
        gm_resp_stream_synchronize_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuStreamQuery) {
            st = GM_ERR_NOT_SUPPORTED;
        } else if (q->handle == 0) {
            st = (int32_t)p_cuStreamQuery(NULL);
        } else {
            CUstream s = NULL;
            st = gm_stream_resolve(cid, q->handle, &s)
                 ? GM_ERR_BAD_MSG
                 : (int32_t)p_cuStreamQuery(s);
        }
        r.status = st;
        dlog("op=STREAM_QUERY handle=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->handle : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_STREAM_BEGIN_CAPTURE) {
        gm_req_stream_begin_cap_t *q = (gm_req_stream_begin_cap_t *)body;
        gm_resp_stream_begin_cap_t r;
        CUstream s = NULL;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuStreamBeginCapture) {
            st = GM_ERR_NOT_SUPPORTED;
        } else if (q->stream != 0 && gm_stream_resolve(cid, q->stream, &s)) {
            st = GM_ERR_BAD_MSG;
        } else {
            ensure_cl_ctx(cl);
            st = (int32_t)p_cuStreamBeginCapture(s, q->mode);
        }
        r.status = st;
        dlog("op=STREAM_BEGIN_CAPTURE stream=0x%llx mode=%u -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->stream : 0),
             len == sizeof *q ? q->mode : 0u, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_STREAM_END_CAPTURE) {
        gm_req_stream_end_cap_t *q = (gm_req_stream_end_cap_t *)body;
        gm_resp_stream_end_cap_t r;
        CUstream s = NULL;
        CUgraph gr = NULL;
        int32_t st;
        r.reserved = 0;
        r.graph = 0;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuStreamEndCapture) {
            st = GM_ERR_NOT_SUPPORTED;
        } else if (q->stream != 0 && gm_stream_resolve(cid, q->stream, &s)) {
            st = GM_ERR_BAD_MSG;
        } else {
            ensure_cl_ctx(cl);
            st = (int32_t)p_cuStreamEndCapture(s, &gr);
            if (st == GM_OK && gr) {
                guard_lock();
                if (graph_grow()) {
                    guard_unlock();
                    if (p_cuGraphDestroy) p_cuGraphDestroy(gr);
                    st = CUDA_OOM;
                } else {
                    graph_real[graph_n] = gr;
                    graph_fake[graph_n] = next_fake++;
                    graph_cid[graph_n] = cid;
                    r.graph = graph_fake[graph_n];
                    graph_n++;
                    guard_unlock();
                }
            }
        }
        r.status = st;
        dlog("op=STREAM_END_CAPTURE stream=0x%llx -> status=%d graph=0x%llx\n",
             (unsigned long long)(len == sizeof *q ? q->stream : 0),
             st, (unsigned long long)r.graph);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_STREAM_IS_CAPTURING) {
        gm_req_stream_is_cap_t *q = (gm_req_stream_is_cap_t *)body;
        gm_resp_stream_is_cap_t r;
        CUstream s = NULL;
        unsigned int cst = 0;
        int32_t st;
        r.capture_status = 0;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuStreamIsCapturing) {
            st = GM_ERR_NOT_SUPPORTED;
        } else if (q->stream != 0 && gm_stream_resolve(cid, q->stream, &s)) {
            st = GM_ERR_BAD_MSG;
        } else {
            ensure_cl_ctx(cl);
            st = (int32_t)p_cuStreamIsCapturing(s, &cst);
            if (st == GM_OK) r.capture_status = (uint32_t)cst;
        }
        r.status = st;
        dlog("op=STREAM_IS_CAPTURING stream=0x%llx -> status=%d cap=%u\n",
             (unsigned long long)(len == sizeof *q ? q->stream : 0),
             st, r.capture_status);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_GRAPH_INSTANTIATE) {
        gm_req_graph_inst_t *q = (gm_req_graph_inst_t *)body;
        gm_resp_graph_inst_t r;
        CUgraph gr = NULL;
        CUgraphExec ge = NULL;
        int32_t st;
        int gi;
        r.reserved = 0;
        r.exec = 0;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail ||
                   (!p_cuGraphInstantiateWithFlags && !p_cuGraphInstantiate_v2)) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            guard_lock();
            gi = graph_idx(cid, q->graph);
            if (gi >= 0) gr = graph_real[(unsigned)gi];
            guard_unlock();
            if (gi < 0 || !gr) {
                st = GM_ERR_BAD_MSG;
            } else {
                ensure_cl_ctx(cl);
                if (p_cuGraphInstantiateWithFlags)
                    st = (int32_t)p_cuGraphInstantiateWithFlags(&ge, gr, q->flags);
                else if (q->flags == 0)
                    st = (int32_t)p_cuGraphInstantiate_v2(&ge, gr, NULL, NULL, 0);
                else
                    st = GM_ERR_NOT_SUPPORTED;
                if (st == GM_OK && ge) {
                    guard_lock();
                    if (gexec_grow()) {
                        guard_unlock();
                        if (p_cuGraphExecDestroy) p_cuGraphExecDestroy(ge);
                        st = CUDA_OOM;
                    } else {
                        gexec_real[gexec_n] = ge;
                        gexec_fake[gexec_n] = next_fake++;
                        gexec_cid[gexec_n] = cid;
                        r.exec = gexec_fake[gexec_n];
                        gexec_n++;
                        guard_unlock();
                    }
                }
            }
        }
        r.status = st;
        dlog("op=GRAPH_INSTANTIATE graph=0x%llx -> status=%d exec=0x%llx\n",
             (unsigned long long)(len == sizeof *q ? q->graph : 0),
             st, (unsigned long long)r.exec);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_GRAPH_LAUNCH) {
        gm_req_graph_launch_t *q = (gm_req_graph_launch_t *)body;
        gm_resp_graph_launch_t r;
        CUgraphExec ge = NULL;
        CUstream s = NULL;
        int32_t st;
        int ei;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuGraphLaunch) {
            st = GM_ERR_NOT_SUPPORTED;
        } else if (q->stream != 0 && gm_stream_resolve(cid, q->stream, &s)) {
            st = GM_ERR_BAD_MSG;
        } else {
            guard_lock();
            ei = gexec_idx(cid, q->exec);
            if (ei >= 0) ge = gexec_real[(unsigned)ei];
            guard_unlock();
            if (ei < 0 || !ge) {
                st = GM_ERR_BAD_MSG;
            } else {
                ensure_cl_ctx(cl);
                st = (int32_t)p_cuGraphLaunch(ge, s);
            }
        }
        r.status = st;
        dlog("op=GRAPH_LAUNCH exec=0x%llx stream=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->exec : 0),
             (unsigned long long)(len == sizeof *q ? q->stream : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_GRAPH_DESTROY) {
        gm_req_graph_destroy_t *q = (gm_req_graph_destroy_t *)body;
        gm_resp_graph_destroy_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuGraphDestroy) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            CUgraph gr = NULL;
            int i;
            guard_lock();
            i = graph_idx(cid, q->graph);
            if (i >= 0) {
                gr = graph_real[(unsigned)i];
                graph_n--;
                graph_real[(unsigned)i] = graph_real[graph_n];
                graph_fake[(unsigned)i] = graph_fake[graph_n];
                graph_cid[(unsigned)i] = graph_cid[graph_n];
            }
            guard_unlock();
            st = (i < 0) ? GM_ERR_BAD_MSG : (int32_t)p_cuGraphDestroy(gr);
        }
        r.status = st;
        dlog("op=GRAPH_DESTROY graph=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->graph : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_GRAPH_EXEC_DESTROY) {
        gm_req_graph_exec_destroy_t *q = (gm_req_graph_exec_destroy_t *)body;
        gm_resp_graph_exec_destroy_t r;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuGraphExecDestroy) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            CUgraphExec ge = NULL;
            int i;
            guard_lock();
            i = gexec_idx(cid, q->exec);
            if (i >= 0) {
                ge = gexec_real[(unsigned)i];
                gexec_n--;
                gexec_real[(unsigned)i] = gexec_real[gexec_n];
                gexec_fake[(unsigned)i] = gexec_fake[gexec_n];
                gexec_cid[(unsigned)i] = gexec_cid[gexec_n];
            }
            guard_unlock();
            st = (i < 0) ? GM_ERR_BAD_MSG : (int32_t)p_cuGraphExecDestroy(ge);
        }
        r.status = st;
        dlog("op=GRAPH_EXEC_DESTROY exec=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->exec : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_GRAPH_EXEC_UPDATE) {
        gm_req_graph_exec_upd_t *q = (gm_req_graph_exec_upd_t *)body;
        gm_resp_graph_exec_upd_t r;
        int32_t st;
        r.result = 1; /* CU_GRAPH_EXEC_UPDATE_ERROR */
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail ||
                   (!p_cuGraphExecUpdate_v2 && !p_cuGraphExecUpdate)) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            CUgraphExec ge = NULL;
            CUgraph gr = NULL;
            int ei, gi;
            guard_lock();
            ei = gexec_idx(cid, q->exec);
            if (ei >= 0) ge = gexec_real[(unsigned)ei];
            gi = graph_idx(cid, q->graph);
            if (gi >= 0) gr = graph_real[(unsigned)gi];
            guard_unlock();
            if (ei < 0 || !ge || gi < 0 || !gr) {
                st = GM_ERR_BAD_MSG;
            } else {
                ensure_cl_ctx(cl);
                if (p_cuGraphExecUpdate_v2) {
                    gm_graph_upd_info_t info;
                    memset(&info, 0, sizeof info);
                    st = (int32_t)p_cuGraphExecUpdate_v2(ge, gr, &info);
                    r.result = info.result;
                } else {
                    void *err_node = NULL;
                    unsigned int res = 1;
                    st = (int32_t)p_cuGraphExecUpdate(ge, gr, &err_node, &res);
                    r.result = res;
                }
            }
        }
        r.status = st;
        dlog("op=GRAPH_EXEC_UPDATE exec=0x%llx graph=0x%llx -> status=%d res=%u\n",
             (unsigned long long)(len == sizeof *q ? q->exec : 0),
             (unsigned long long)(len == sizeof *q ? q->graph : 0),
             st, r.result);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEMSET_D8_ASYNC) {
        gm_req_memset_d8_async_t *q = (gm_req_memset_d8_async_t *)body;
        gm_resp_memset_d8_async_t r;
        CUstream s = NULL;
        CUdeviceptr dst = 0;
        uint64_t rem = 0;
        int32_t st;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (gm_mem_resolve(cid, q->dst, &dst, &rem) || q->size > rem) {
            st = GM_ERR_BAD_MSG;
        } else if (q->size == 0) {
            st = GM_OK; /* driver rejects N=0 with INVALID_VALUE; no-op */
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else if (q->stream != 0 && gm_stream_resolve(cid, q->stream, &s)) {
            st = GM_ERR_BAD_MSG;
        } else {
            st = (int32_t)p_cuMemsetD8Async(dst, (unsigned char)q->value, q->size, s);
        }
        r.status = st;
        dlog("op=MEMSET_D8_ASYNC dst=0x%llx size=%llu value=%u stream=0x%llx -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->dst : 0),
             (unsigned long long)(len == sizeof *q ? q->size : 0),
             len == sizeof *q ? q->value : 0u,
             (unsigned long long)(len == sizeof *q ? q->stream : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_FUNC_GET_ATTRIBUTE) {
        gm_req_func_get_attribute_t *q = (gm_req_func_get_attribute_t *)body;
        gm_resp_func_get_attribute_t r;
        int32_t st;
        r.value = 0;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            CUfunction freal = 0;
            void *kreal = NULL;
            int i, k = -1;
            guard_lock();
            i = fn_idx(cid, q->function);
            if (i >= 0) freal = fn_real[i];
            else {
                k = kern_idx(cid, q->function);
                if (k >= 0) kreal = kern_real[(unsigned)k];
            }
            guard_unlock();
            if (i >= 0) {
                int v = 0;
                st = (int32_t)p_cuFuncGetAttribute(&v, q->attribute, freal);
                if (st != GM_OK && q->attribute >= 0 && q->attribute < 32) {
                    st = GM_OK;
                    v = 0;
                }
                r.value = v;
            } else if (k >= 0) {
                void *uf = NULL;
                int v = 0;
                CUdevice cudev = cl ? cl->dev_idx : 0;
                if (p_cuDeviceGet) p_cuDeviceGet(&cudev, cl ? cl->dev_idx : 0);
                if (p_cuKernelGetAttribute &&
                    (int32_t)p_cuKernelGetAttribute(&v, q->attribute, kreal, cudev) == GM_OK) {
                    st = GM_OK;
                    r.value = v;
                } else if (p_cuKernelGetFunction &&
                           (int32_t)p_cuKernelGetFunction(&uf, kreal) == GM_OK && uf) {
                    st = (int32_t)p_cuFuncGetAttribute(&v, q->attribute, (CUfunction)uf);
                    if (st != GM_OK && q->attribute >= 0 && q->attribute < 32) {
                        st = GM_OK;
                        v = 0;
                    }
                    r.value = v;
                } else {
                    st = GM_OK;
                    r.value = (q->attribute == 0) ? 1024 : 0;
                }
            } else {
                st = GM_ERR_BAD_MSG;
            }
        }
        r.status = st;
        if (st != GM_OK)
            r.value = 0;
        dlog("op=FUNC_GET_ATTRIBUTE func=0x%llx attr=%d -> status=%d value=%d\n",
             (unsigned long long)(len == sizeof *q ? q->function : 0),
             len == sizeof *q ? q->attribute : 0, st, r.value);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_FUNC_SET_ATTRIBUTE) {
        gm_req_func_set_attribute_t *q = (gm_req_func_set_attribute_t *)body;
        gm_resp_func_set_attribute_t r;
        int32_t st = GM_OK;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            CUfunction freal = 0;
            void *kreal = NULL;
            int i, k = -1;
            guard_lock();
            i = fn_idx(cid, q->function);
            if (i >= 0) freal = fn_real[i];
            else {
                k = kern_idx(cid, q->function);
                if (k >= 0) kreal = kern_real[(unsigned)k];
            }
            guard_unlock();
            if (i >= 0) {
                if (p_cuFuncSetAttribute)
                    st = (int32_t)p_cuFuncSetAttribute(freal, q->attribute, q->value);
            } else if (k >= 0) {
                void *uf = NULL;
                CUdevice cudev = cl ? cl->dev_idx : 0;
                if (p_cuDeviceGet) p_cuDeviceGet(&cudev, cl ? cl->dev_idx : 0);
                if (p_cuKernelSetAttribute)
                    st = (int32_t)p_cuKernelSetAttribute(q->attribute, q->value, kreal, cudev);
                if (p_cuKernelGetFunction && p_cuFuncSetAttribute &&
                    (int32_t)p_cuKernelGetFunction(&uf, kreal) == GM_OK && uf) {
                    int32_t st2 = (int32_t)p_cuFuncSetAttribute((CUfunction)uf, q->attribute, q->value);
                    if (st == GM_OK) st = st2;
                }
            }
        }
        r.status = st;
        dlog("op=FUNC_SET_ATTRIBUTE func=0x%llx attr=%d val=%d -> status=%d\n",
             (unsigned long long)(len == sizeof *q ? q->function : 0),
             len == sizeof *q ? q->attribute : 0,
             len == sizeof *q ? q->value : 0, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEMCPY_H2D_ASYNC) {
        CUstream s = NULL;
        gm_resp_memcpy_h2d_async_t r;
        gm_req_memcpy_h2d_async_t *q = (gm_req_memcpy_h2d_async_t *)body;
        if (len < sizeof *q || (uint64_t)len != sizeof *q + q->size ||
            q->size > GM_MAX_XFER_BYTES)
            st = GM_ERR_BAD_MSG; /* payload already in body, just drop it */
        else {
            CUdeviceptr dst = 0;
            uint64_t rem = 0;
            if (!cu_avail)
                st = GM_ERR_NOT_SUPPORTED;
            else if (gm_mem_resolve(cid, q->dst, &dst, &rem) || q->size > rem)
                st = GM_ERR_BAD_MSG;
            else if (q->stream != 0 && gm_stream_resolve(cid, q->stream, &s))
                st = GM_ERR_BAD_MSG;
            else
                st = (int32_t)p_cuMemcpyHtoDAsync_v2(dst, body + sizeof *q, q->size, s);
        }
        r.status = st;
        dlog("op=MEMCPY_H2D_ASYNC len=%u stream=0x%llx -> status=%d\n", len,
             (unsigned long long)(len >= sizeof *q ? q->stream : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEMCPY_2D_D2D_ASYNC) {
        typedef struct {
            size_t srcXInBytes;
            size_t srcY;
            int srcMemoryType;
            const void *srcHost;
            CUdeviceptr srcDevice;
            void *srcArray;
            size_t srcPitch;
            size_t dstXInBytes;
            size_t dstY;
            int dstMemoryType;
            void *dstHost;
            CUdeviceptr dstDevice;
            void *dstArray;
            size_t dstPitch;
            size_t WidthInBytes;
            size_t Height;
        } gm_cu_memcpy2d_host_t;
        gm_resp_memcpy_2d_d2d_t r;
        gm_req_memcpy_2d_d2d_t *q = (gm_req_memcpy_2d_d2d_t *)body;
        CUstream s = NULL;
        if (len != sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            st = GM_ERR_NOT_SUPPORTED;
        } else if (q->width == 0 || q->height == 0) {
            st = GM_OK;
        } else {
            CUdeviceptr ddst = 0, dsrc = 0;
            uint64_t drem = 0, srem = 0;
            uint64_t dp = q->dpitch ? q->dpitch : q->width;
            uint64_t sp = q->spitch ? q->spitch : q->width;
            if (gm_mem_resolve(cid, q->dst, &ddst, &drem) ||
                gm_mem_resolve(cid, q->src, &dsrc, &srem) ||
                (q->stream != 0 && gm_stream_resolve(cid, q->stream, &s))) {
                st = GM_ERR_BAD_MSG;
            } else if (q->height == 1 || (dp == q->width && sp == q->width)) {
                uint64_t total = q->width * q->height;
                if (total > drem || total > srem)
                    st = GM_ERR_BAD_MSG;
                else if (!p_cuMemcpyDtoDAsync_v2)
                    st = GM_ERR_NOT_SUPPORTED;
                else
                    st = (int32_t)p_cuMemcpyDtoDAsync_v2(ddst, dsrc, (unsigned long long)total, s);
            } else {
                uint64_t dspan = (q->height - 1u) * dp + q->width;
                uint64_t sspan = (q->height - 1u) * sp + q->width;
                if (dspan > drem || sspan > srem) {
                    st = GM_ERR_BAD_MSG;
                } else if (!p_cuMemcpy2DAsync_v2) {
                    st = GM_ERR_NOT_SUPPORTED;
                } else {
                    gm_cu_memcpy2d_host_t cp;
                    memset(&cp, 0, sizeof cp);
                    cp.srcMemoryType = 2; /* CU_MEMORYTYPE_DEVICE */
                    cp.srcDevice = dsrc;
                    cp.srcPitch = (size_t)sp;
                    cp.dstMemoryType = 2; /* CU_MEMORYTYPE_DEVICE */
                    cp.dstDevice = ddst;
                    cp.dstPitch = (size_t)dp;
                    cp.WidthInBytes = (size_t)q->width;
                    cp.Height = (size_t)q->height;
                    st = (int32_t)p_cuMemcpy2DAsync_v2(&cp, s);
                }
            }
        }
        r.status = st;
        dlog("op=MEMCPY_2D_D2D_ASYNC len=%u stream=0x%llx -> status=%d\n", len,
             (unsigned long long)(len >= sizeof *q ? q->stream : 0), st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEMCPY_D2H_ASYNC) {
        CUstream s = NULL;
        gm_req_memcpy_d2h_async_t *q = (gm_req_memcpy_d2h_async_t *)body;
        if (len != sizeof *q || q->size > GM_MAX_XFER_BYTES) {
            gm_resp_memcpy_d2h_t r;
            r.status = GM_ERR_BAD_MSG;
            r.reserved = 0;
            r.size = 0;
            dlog("op=MEMCPY_D2H_ASYNC len=%u -> status=%d\n", len, r.status);
            return reply(c, op, &r, sizeof r, NULL, 0);
        } else {
            CUdeviceptr src = 0;
            uint64_t rem = 0;
            gm_resp_memcpy_d2h_t r;
            void *out;
            int rc;
            if (!cu_avail) {
                r.status = GM_ERR_NOT_SUPPORTED;
                r.reserved = 0;
                r.size = 0;
                dlog("op=MEMCPY_D2H_ASYNC len=%u -> status=%d\n", len, r.status);
                return reply(c, op, &r, sizeof r, NULL, 0);
            }
            if (gm_mem_resolve(cid, q->src, &src, &rem) || q->size > rem ||
                (q->stream != 0 && gm_stream_resolve(cid, q->stream, &s))) {
                r.status = GM_ERR_BAD_MSG;
                r.reserved = 0;
                r.size = 0;
                dlog("op=MEMCPY_D2H_ASYNC len=%u -> status=%d\n", len, r.status);
                return reply(c, op, &r, sizeof r, NULL, 0);
            }
            out = malloc((size_t)q->size ? (size_t)q->size : 1);
            if (!out)
                return -1;
            st = (int32_t)p_cuMemcpyDtoHAsync_v2(out, src, q->size, s);
            /* The reply carries the bytes, so the copy must be complete:
             * drain the stream (or ctx for stream 0) before snapshotting. */
            if (st == GM_OK) {
                if (s)
                    st = (int32_t)p_cuStreamSynchronize(s);
                else
                    st = (int32_t)p_cuCtxSynchronize();
            }
            r.status = st;
            r.reserved = 0;
            r.size = (st == GM_OK) ? q->size : 0;
            dlog("op=MEMCPY_D2H_ASYNC len=%u size=%llu stream=0x%llx -> status=%d\n",
                 len, (unsigned long long)q->size, (unsigned long long)q->stream, st);
            rc = reply(c, op, &r, sizeof r, out,
                       (st == GM_OK) ? (uint32_t)q->size : 0);
            free(out);
            return rc;
        }
    }
    if (op == GM_OP_MODULE_LOAD_DATA_EX) {
        gm_req_module_load_data_ex_t *q = (gm_req_module_load_data_ex_t *)body;
        gm_resp_module_load_data_ex_t r;
        CUmodule m = NULL;
        const uint8_t *buf;
        uint64_t n = 0;
        int32_t st;
        unsigned k;
        r.handle = 0;
        if (len < sizeof *q) {
            st = GM_ERR_BAD_MSG;
        } else {
            n = q->size;
            buf = body + sizeof *q;
            if ((uint64_t)len != sizeof *q + n || n == 0 ||
                q->nopt > GM_MLOAD_EX_MAXOPT) {
                st = GM_ERR_BAD_MSG;
            } else if (guard_chk_ptx(n) != GM_OK) {
                st = GM_ERR_QUOTA;
            } else if (!cu_avail) {
                st = GM_ERR_NOT_SUPPORTED;
            } else {
                if (log_level() >= LOG_DEBUG) {
                    printf("mload-ex: image=%llu nopt=%u",
                           (unsigned long long)n, q->nopt);
                    for (k = 0; k < q->nopt; k++)
                        printf(" opt[%u]=%u val=0x%llx", k, q->opts[k],
                               (unsigned long long)q->optvals[k]);
                    printf(" (guest option values ignored)\n");
                    fflush(stdout);
                }
                /* option values are guest addresses; the driver takes none here. */
                st = (int32_t)p_cuModuleLoadDataEx(&m, buf, 0, NULL, NULL);
                if (st == GM_OK) {
                    guard_lock();
                    if (mod_grow()) {
                        guard_unlock();
                        if (p_cuModuleUnload) p_cuModuleUnload(m);
                        st = CUDA_OOM;
                    } else {
                        mod_real[mod_n] = m;
                        mod_fake[mod_n] = next_fake++;
                        mod_cid[mod_n] = cid;
                        r.handle = mod_fake[mod_n];
                        mod_n++;
                        guard_unlock();
                        {
                            uint64_t fh64 = mod_fnv64(buf, n);
                            mod_cache_put(fh64, n, GM_MOD_KIND_MODULE,
                                          cl ? cl->dev_idx : 0, m,
                                          cl ? cl->ctx : NULL,
                                          cl ? cl->ctx_explicit : 0);
                            mod_cache_save_blob(fh64, n, buf);
                        }
                    }
                }
            }
        }
        r.status = st;
        dlog("mload-ex: image=%llu -> %d handle=0x%llx\n",
             (unsigned long long)n, st,
             (unsigned long long)(st == GM_OK ? r.handle : 0));
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LIBRARY_LOAD) {
        /* Guest ships the fatbin blob starting at the inner BA55ED50
         * header; the driver wants the 16B outer wrapper
         * {magic 0x466243b1, ver 1, blob ptr}, rebuilt here. */
        gm_resp_library_load_t r;
        gm_req_library_load_t *q = (gm_req_library_load_t *)body;
        uint8_t outer[64];
        void *lib = 0;
        /* Guest appends its module basename (NUL-terminated, <=128B) after
         * the blob so logs can tie a blob to its origin file. Older guests
         * send exactly sizeof+size; both shapes accepted. */
        const char *fn = "-";
        char fnb[65];
        uint64_t need = 0;
        r.handle = 0;
        r.reserved = 0;
        if (len < sizeof *q || q->size < 16)
            st = GM_ERR_BAD_MSG;
        else {
            need = (uint64_t)sizeof *q + q->size;
            if ((uint64_t)len < need)
                st = GM_ERR_BAD_MSG;
            else {
                if ((uint64_t)len > need) {
                    uint64_t xlen = (uint64_t)len - need;
                    const char *xp = (const char *)body + sizeof *q + q->size;
                    uint64_t xl = 0;
                    if (xlen > 128) xlen = 128;
                    while (xl < xlen && xp[xl]) xl++;
                    if (xl > 64) xl = 64;
                    if (xl) { memcpy(fnb, xp, (size_t)xl); fnb[xl] = 0; fn = fnb; }
                }
                st = guard_chk_ptx(q->size);
            }
        }
        if (st != GM_OK) {
            r.status = st;
            dlog("op=LIBRARY_LOAD -> status=%d size=%llu file=%s\n", st,
                 (unsigned long long)(len >= sizeof *q ? q->size : 0), fn);
            return reply(c, op, &r, sizeof r, NULL, 0);
        } else if (!cu_avail || !p_cuLibraryLoadData)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            uint8_t *blob = (uint8_t *)malloc((size_t)q->size);
            uint32_t magic = 0;
            if (!blob)
                return -1;
            memcpy(blob, body + sizeof *q, (size_t)q->size);
            memcpy(&magic, blob, 4);
            if (magic != 0xBA55ED50u) {
                free(blob);
                st = GM_ERR_BAD_MSG;
            } else {
                uint32_t fh = 2166136261u;
                uint64_t fh64 = 14695981039346656037ULL;
                uint64_t fb;
                unsigned di;
                int dup = -1;
                for (fb = 0; fb < q->size; fb++) {
                    fh ^= blob[fb];
                    fh *= 16777619u;
                    fh64 ^= blob[fb];
                    fh64 *= 1099511628211ULL;
                }
                /* Dedup within this client's own loaded libraries only so
                 * drop <id> and LIBRARY_UNLOAD never cross client boundaries. */
                guard_lock();
                for (di = 0; di < lib_n; di++) {
                    if (lib_cid[di] == cid && lib_size[di] == q->size &&
                        lib_fnv64[di] == fh64) {
                        dup = (int)di;
                        break;
                    }
                }
                if (dup >= 0) {
                    lib_ref[(unsigned)dup]++;
                    r.handle = lib_fake[(unsigned)dup];
                    st = GM_OK;
                    dlog("LIBRARY_LOAD dedup handle=%llx size=%llu fnv=%08x ref=%u file=%s\n",
                         (unsigned long long)r.handle,
                         (unsigned long long)q->size, fh,
                         lib_ref[(unsigned)dup], fn);
                    guard_unlock();
                    free(blob);
                } else {
                    guard_unlock();
                    memset(outer, 0, sizeof outer);
                    *(uint32_t *)(outer + 0) = 0x466243b1u;
                    *(uint32_t *)(outer + 4) = 1u;
                    *(const void **)(outer + 8) = blob;
                    st = (int32_t)p_cuLibraryLoadData(&lib, outer, NULL, NULL,
                                                      0, NULL, NULL, 0);
                    if (st == GM_OK)
                        mod_cache_save_blob(fh64, q->size, blob);
                    free(blob);
                    if (st == GM_OK) {
                        guard_lock();
                        if (lib_grow()) {
                            guard_unlock();
                            if (p_cuLibraryUnload) p_cuLibraryUnload(lib);
                            st = CUDA_OOM;
                        } else {
                            r.handle = next_fake++;
                            lib_real[lib_n] = lib;
                            lib_blob[lib_n] = NULL;
                            lib_fake[lib_n] = r.handle;
                            lib_size[lib_n] = q->size;
                            lib_fnv[lib_n] = fh;
                            lib_fnv64[lib_n] = fh64;
                            lib_ref[lib_n] = 1;
                            lib_cid[lib_n] = cid;
                            lib_n++;
                            guard_unlock();
                            mod_cache_put(fh64, q->size, GM_MOD_KIND_LIBRARY,
                                          cl ? cl->dev_idx : 0, lib, NULL, 0);
                            dlog("LIBRARY_LOAD handle=%llx size=%llu fnv=%08x fnv64=%016llx file=%s (blob freed)\n",
                                 (unsigned long long)r.handle,
                                 (unsigned long long)q->size, fh, fh64, fn);
                        }
                    }
                }
            }
        }
        r.status = st;
        dlog("op=LIBRARY_LOAD len=%u -> status=%d handle=0x%llx size=%llu file=%s cu=%d libFn=%p\n",
             len, st, (unsigned long long)(st == GM_OK ? r.handle : 0),
             (unsigned long long)(len >= sizeof *q ? q->size : 0), fn, cu_avail,
             (void *)p_cuLibraryLoadData);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LIBRARY_GET_KERNEL) {
        gm_resp_library_get_kernel_t r;
        gm_req_library_get_kernel_t *q = (gm_req_library_get_kernel_t *)body;
        r.kernel = 0;
        r.reserved = 0;
        if (len != sizeof *q || !memchr(q->name, 0, sizeof q->name))
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuLibraryGetKernel)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *lreal = NULL;
            int i;
            guard_lock();
            i = lib_idx(cid, q->library);
            if (i >= 0) lreal = lib_real[(unsigned)i];
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                void *k = 0;
                st = (int32_t)p_cuLibraryGetKernel(&k, lreal, q->name);
                if (st == GM_OK) {
                    guard_lock();
                    if (kern_grow()) {
                        guard_unlock();
                        st = CUDA_OOM;
                    } else {
                        r.kernel = next_fake++;
                        kern_real[kern_n] = k;
                        kern_fake[kern_n] = r.kernel;
                        kern_lib[kern_n] = q->library;
                        kern_cid[kern_n] = cid;
                        kern_n++;
                        guard_unlock();
                    }
                }
            }
        }
        r.status = st;
        dlog("op=LIBRARY_GET_KERNEL len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LAUNCH_KERNEL_EX) {
        /* CUkernel (lib map) launches via cuLaunchKernelEx; legacy
         * CUfunction (fn map) via cuLaunchKernel on the same stream.
         * Named streams reply async (see gm_launch_core); stream 0 and
         * the legacy path stay synchronous. */
        gm_resp_launch_kernel_ex_t r;
        gm_req_launch_kernel_ex_t *q = (gm_req_launch_kernel_ex_t *)body;
        CUstream s = NULL;
        int lrc;
        if (len < sizeof *q || q->nparams > 512 ||
            (uint64_t)len != sizeof *q + (uint64_t)q->nparams * 4u + q->args_size ||
            q->args_size > GM_MAX_LAUNCH_ARGS)
            st = GM_ERR_BAD_MSG; /* payload already in body, just drop it */
        else if ((lrc = guard_chk_launch(q->gx, q->gy, q->gz,
                                         q->bx, q->by, q->bz)) != GM_OK)
            st = lrc;
        else if ((lrc = mon_chk_exec_dev(cl ? cl->dev_idx : 0)) != GM_OK)
            st = lrc;
        else if (!cu_avail || (!p_cuLaunchKernelEx && !p_cuLaunchKernel))
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *kobj = NULL;
            int ki = -1, fi = -1, si = -1, bad = 0;
            void *kp[512];
            uint8_t abuf[GM_MAX_LAUNCH_ARGS + 512u * 16u] __attribute__((aligned(16)));
            uint32_t *sz = (uint32_t *)(body + sizeof *q);
            uint8_t *db = body + sizeof *q + (size_t)q->nparams * 4u;
            uint32_t k, np = q->nparams, off = 0, aoff = 0, remap = 0;
            guard_lock();
            ki = kern_idx(cid, q->kernel);
            fi = fn_idx(cid, q->kernel);
            if (ki >= 0) kobj = kern_real[(unsigned)ki];
            else if (fi >= 0) kobj = fn_real[(unsigned)fi];
            if (q->stream != 0) {
                si = stream_idx(cid, q->stream);
                if (si >= 0) s = stream_real[si];
            }
            if ((ki >= 0 || fi >= 0) && (q->stream == 0 || (si >= 0 && s != NULL))) {
                for (k = 0; k < np; k++) {
                    uint32_t o;
                    if (sz[k] == 0 || sz[k] > GM_MAX_LAUNCH_ARGS || off + sz[k] > q->args_size) { bad = 1; break; }
                    for (o = 0; o + 8 <= sz[k]; o += 8) {
                        uint64_t v, moff = 0;
                        int m;
                        memcpy(&v, db + off + o, 8);
                        m = mem_range(cid, v, &moff);
                        if (m >= 0) {
                            uint64_t rd = mem_dev[(unsigned)m] + moff;
                            memcpy(db + off + o, &rd, 8);
                            remap++;
                        }
                    }
                    aoff = (aoff + 15u) & ~15u;
                    if (aoff + sz[k] > sizeof abuf) { bad = 1; break; }
                    memcpy(abuf + aoff, db + off, sz[k]);
                    kp[k] = abuf + aoff;
                    aoff += sz[k];
                    off += sz[k];
                }
            }
            guard_unlock();
            if (ki < 0 && fi < 0)
                st = GM_ERR_BAD_MSG;
            else if (q->stream != 0 && (si < 0 || s == NULL))
                st = GM_ERR_BAD_MSG;
            else if (bad)
                st = GM_ERR_BAD_MSG;
            else {
                if (log_level() >= LOG_DEBUG) {
                  char lb[640]; int dl, kk;
                  dl = snprintf(lb, sizeof lb,
                      "op=LAUNCH_EX g=%u,%u,%u b=%u,%u,%u shm=%u np=%u ki=%d fi=%d remap=%u sz:",
                      q->gx, q->gy, q->gz, q->bx, q->by, q->bz,
                      q->shm, np, ki, fi, remap);
                  for (kk = 0; kk < (int)np && kk < 16 && dl > 0 &&
                       dl < (int)sizeof lb - 12; kk++)
                      dl += snprintf(lb + dl, sizeof lb - dl, " %u", sz[kk]);
                  dlog("%s\n", lb);
                  /* Log post-remap parameter bytes handed to the driver. */
                  uint32_t bo;
                  for (bo = 0; bo < q->args_size; bo += 64) {
                      char hb[256];
                      int hl, bi;
                      uint32_t bn = q->args_size - bo;
                      if (bn > 64) bn = 64;
                      hl = snprintf(hb, sizeof hb, "op=LAUNCH_EX bytes +%u:", bo);
                      for (bi = 0; bi < (int)bn && hl < (int)sizeof hb - 4; bi++)
                          hl += snprintf(hb + hl, sizeof hb - hl, " %02x",
                                         db[bo + (uint32_t)bi]);
                      dlog("%s\n", hb);
                  }
                }
                {
                    int32_t lst = 0;
                    st = gm_launch_core(kobj, ki >= 0, s, np ? kp : NULL, np,
                                        q->gx, q->gy, q->gz, q->bx, q->by,
                                        q->bz, q->shm, &lst, "LAUNCH_EX");
                    dlog("op=LAUNCH_EX done launch_st=%d sync_st=%d\n", lst, st);
                    if (gm_is_fault(st)) {
                        uint64_t rp0 = (np > 0 && sz[0] >= 8) ? *(uint64_t *)kp[0] : 0;
                        uint64_t rp1 = (np > 1 && sz[1] >= 8) ? *(uint64_t *)kp[1] : 0;
                        uint64_t msz0 = 0, msz1 = 0;
                        guard_lock();
                        for (unsigned mi = 0; mi < mem_n; mi++) {
                            if (mem_cid[mi] == cid && rp0 >= mem_dev[mi] && rp0 - mem_dev[mi] < mem_sz[mi]) msz0 = mem_sz[mi] - (rp0 - mem_dev[mi]);
                            if (mem_cid[mi] == cid && rp1 >= mem_dev[mi] && rp1 - mem_dev[mi] < mem_sz[mi]) msz1 = mem_sz[mi] - (rp1 - mem_dev[mi]);
                        }
                        guard_unlock();
                        printf("FAULT LAUNCH_EX lst=%d st=%d ki=%d fi=%d np=%u remap=%u g=%u,%u,%u b=%u,%u,%u shm=%u rp0=%llx(rem=%llu) rp1=%llx(rem=%llu)\n",
                               lst, st, ki, fi, np, remap, q->gx, q->gy, q->gz, q->bx, q->by, q->bz, q->shm,
                               (unsigned long long)rp0, (unsigned long long)msz0,
                               (unsigned long long)rp1, (unsigned long long)msz1);
                        fflush(stdout);
                        gm_client_heal(cl);
                    }
                }
            }
        }
        r.status = st;
        dlog("op=LAUNCH_KERNEL_EX len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LIB_GET_KERNEL_COUNT) {
        gm_resp_lib_get_kernel_count_t r;
        gm_req_lib_get_kernel_count_t *q = (gm_req_lib_get_kernel_count_t *)body;
        r.count = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuLibraryGetKernelCount)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *lr = NULL;
            int i;
            guard_lock();
            i = lib_idx(cid, q->library);
            if (i >= 0) lr = lib_real[(unsigned)i];
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                unsigned cnt = 0;
                st = (int32_t)p_cuLibraryGetKernelCount(&cnt, lr);
                if (st == GM_OK) r.count = cnt;
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LIB_ENUM_KERNELS) {
        gm_resp_lib_enum_kernels_t r;
        gm_req_lib_enum_kernels_t *q = (gm_req_lib_enum_kernels_t *)body;
        r.count = 0;
        if (len != sizeof *q || q->num == 0 || q->num > 4096)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuLibraryEnumerateKernels)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *lr = NULL;
            int i;
            guard_lock();
            i = lib_idx(cid, q->library);
            if (i >= 0) lr = lib_real[(unsigned)i];
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                void **kb = (void **)calloc(q->num, sizeof(void *));
                uint64_t *fb;
                unsigned n;
                if (!kb)
                    st = CUDA_OOM;
                else {
                    st = (int32_t)p_cuLibraryEnumerateKernels(kb, q->num, lr);
                    if (st != GM_OK) { free(kb); r.status = st; return reply(c, op, &r, sizeof r, NULL, 0); }
                    /* Driver fills min(num, actual); count non-NULL. */
                    for (n = 0; n < q->num && kb[n]; n++) {}
                    fb = (uint64_t *)calloc(n ? n : 1, 8);
                    if (n && !fb) { free(kb); st = CUDA_OOM; r.status = st; return reply(c, op, &r, sizeof r, NULL, 0); }
                    guard_lock();
                    for (unsigned k = 0; k < n; k++) {
                        int e = kern_idx_by_real(cid, kb[k]);
                        if (e < 0) {
                            if (kern_grow()) { n = k; break; }
                            e = (int)kern_n;
                            kern_real[kern_n] = kb[k];
                            kern_fake[kern_n] = next_fake++;
                            kern_lib[kern_n] = q->library;
                            kern_cid[kern_n] = cid;
                            kern_n++;
                        }
                        fb[k] = kern_fake[(unsigned)e];
                    }
                    guard_unlock();
                    free(kb);
                    r.count = n;
                    r.status = GM_OK;
                    dlog("op=LIB_ENUM_KERNELS num=%u -> count=%u\n", q->num, n);
                    { int rc = reply(c, op, &r, sizeof r, n ? fb : NULL, n * 8u); free(fb); return rc; }
                }
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_KERNEL_GET_NAME) {
        gm_resp_kernel_get_name_t r;
        gm_req_kernel_get_name_t *q = (gm_req_kernel_get_name_t *)body;
        r.namelen = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuKernelGetName)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *kr = NULL;
            int i;
            guard_lock();
            i = kern_idx(cid, q->kernel);
            if (i >= 0) kr = kern_real[(unsigned)i];
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                const char *nm = NULL;
                st = (int32_t)p_cuKernelGetName(&nm, kr);
                if (st == GM_OK) {
                    size_t L = (nm && !IsBadReadPtr(nm, 1)) ? strlen(nm) : 0;
                    if (L > 4095) L = 4095;
                    if (L == 0) st = GM_ERR_NOT_SUPPORTED;
                    else { r.namelen = (uint32_t)L + 1u; r.status = GM_OK; return reply(c, op, &r, sizeof r, nm, (uint32_t)L + 1u); }
                }
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_KERNEL_GET_PARAM_INFO) {
        gm_resp_kernel_get_param_info_t r;
        gm_req_kernel_get_param_info_t *q = (gm_req_kernel_get_param_info_t *)body;
        r.reserved = 0; r.offset = 0; r.size = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuKernelGetParamInfo)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *kr = NULL;
            int i;
            guard_lock();
            i = kern_idx(cid, q->kernel);
            if (i >= 0) kr = kern_real[(unsigned)i];
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                size_t off = 0, sz = 0;
                st = (int32_t)p_cuKernelGetParamInfo(kr, (size_t)q->index, &off, &sz);
                if (st == GM_OK) { r.offset = off; r.size = sz; }
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_FUNC_GET_NAME) {
        gm_resp_func_get_name_t r;
        gm_req_func_get_name_t *q = (gm_req_func_get_name_t *)body;
        r.namelen = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuFuncGetName)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *fnr = NULL, *kr = NULL;
            int i, k = -1;
            guard_lock();
            i = fn_idx(cid, q->func);
            if (i >= 0) fnr = fn_real[(unsigned)i];
            else {
                k = kern_idx(cid, q->func);
                if (k >= 0) kr = kern_real[(unsigned)k];
            }
            guard_unlock();
            if (i >= 0) {
                const char *nm = NULL;
                st = (int32_t)p_cuFuncGetName(&nm, fnr);
                if (st == GM_OK) {
                    size_t L = (nm && !IsBadReadPtr(nm, 1)) ? strlen(nm) : 0;
                    if (L > 4095) L = 4095;
                    if (L == 0) st = GM_ERR_NOT_SUPPORTED;
                    else { r.namelen = (uint32_t)L + 1u; r.status = GM_OK; return reply(c, op, &r, sizeof r, nm, (uint32_t)L + 1u); }
                }
            } else {
                /* Torch may pass a CUkernel cast to CUfunction; try kern map. */
                if (k < 0)
                    st = GM_ERR_BAD_MSG;
                else if (!p_cuKernelGetName)
                    st = GM_ERR_NOT_SUPPORTED;
                else {
                    const char *nm = NULL;
                    st = (int32_t)p_cuKernelGetName(&nm, kr);
                    if (st == GM_OK) {
                        size_t L = (nm && !IsBadReadPtr(nm, 1)) ? strlen(nm) : 0;
                        if (L > 4095) L = 4095;
                        if (L == 0) st = GM_ERR_NOT_SUPPORTED;
                        else { r.namelen = (uint32_t)L + 1u; r.status = GM_OK; return reply(c, op, &r, sizeof r, nm, (uint32_t)L + 1u); }
                    }
                }
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_FUNC_GET_PARAM_INFO) {
        gm_resp_func_get_param_info_t r;
        gm_req_func_get_param_info_t *q = (gm_req_func_get_param_info_t *)body;
        r.reserved = 0; r.offset = 0; r.size = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuFuncGetParamInfo)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *fnr = NULL, *kr = NULL;
            int i, k = -1;
            guard_lock();
            i = fn_idx(cid, q->func);
            if (i >= 0) fnr = fn_real[(unsigned)i];
            else {
                k = kern_idx(cid, q->func);
                if (k >= 0) kr = kern_real[(unsigned)k];
            }
            guard_unlock();
            if (i >= 0) {
                size_t off = 0, sz = 0;
                st = (int32_t)p_cuFuncGetParamInfo(fnr, (size_t)q->index, &off, &sz);
                if (st == GM_OK) { r.offset = off; r.size = sz; }
            } else {
                if (k < 0)
                    st = GM_ERR_BAD_MSG;
                else if (!p_cuKernelGetParamInfo)
                    st = GM_ERR_NOT_SUPPORTED;
                else {
                    size_t off = 0, sz = 0;
                    st = (int32_t)p_cuKernelGetParamInfo(kr, (size_t)q->index, &off, &sz);
                    if (st == GM_OK) { r.offset = off; r.size = sz; }
                }
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LIB_GET_UNIFIED_FUNC) {
        gm_resp_lib_get_unified_func_t r;
        gm_req_lib_get_unified_func_t *q = (gm_req_lib_get_unified_func_t *)body;
        r.reserved = 0; r.fptr = 0;
        if (len != sizeof *q || !memchr(q->name, 0, sizeof q->name))
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuLibraryGetUnifiedFunction)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *lr = NULL;
            int i;
            guard_lock();
            i = lib_idx(cid, q->library);
            if (i >= 0) lr = lib_real[(unsigned)i];
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                void *f = 0;
                st = (int32_t)p_cuLibraryGetUnifiedFunction(&f, lr, q->name);
                if (st == GM_OK) r.fptr = (uint64_t)(uintptr_t)f;
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_KERNEL_GET_PARAM_COUNT) {
        gm_resp_kernel_get_param_count_t r;
        gm_req_kernel_get_param_count_t *q = (gm_req_kernel_get_param_count_t *)body;
        r.reserved = 0; r.count = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuKernelGetParamCount)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *kr = NULL;
            int i;
            guard_lock();
            i = kern_idx(cid, q->kernel);
            if (i >= 0) kr = kern_real[(unsigned)i];
            guard_unlock();
            if (i < 0)
                st = GM_ERR_BAD_MSG;
            else {
                size_t cnt = 0;
                st = (int32_t)p_cuKernelGetParamCount(kr, &cnt);
                if (st == GM_OK) r.count = (uint64_t)cnt;
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_FUNC_GET_PARAM_COUNT) {
        gm_resp_func_get_param_count_t r;
        gm_req_func_get_param_count_t *q = (gm_req_func_get_param_count_t *)body;
        r.reserved = 0; r.count = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuFuncGetParamCount)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            void *fnr = NULL, *kr = NULL;
            int i, k = -1;
            guard_lock();
            i = fn_idx(cid, q->func);
            if (i >= 0) fnr = fn_real[(unsigned)i];
            else {
                k = kern_idx(cid, q->func);
                if (k >= 0) kr = kern_real[(unsigned)k];
            }
            guard_unlock();
            if (i >= 0) {
                size_t cnt = 0;
                st = (int32_t)p_cuFuncGetParamCount(fnr, &cnt);
                if (st == GM_OK) r.count = (uint64_t)cnt;
            } else {
                if (k < 0)
                    st = GM_ERR_BAD_MSG;
                else if (!p_cuKernelGetParamCount)
                    st = GM_ERR_NOT_SUPPORTED;
                else {
                    size_t cnt = 0;
                    st = (int32_t)p_cuKernelGetParamCount(kr, &cnt);
                    if (st == GM_OK) r.count = (uint64_t)cnt;
                }
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LIB_FIND_KERNEL) {
        gm_resp_lib_find_kernel_t r;
        gm_req_lib_find_kernel_t *q = (gm_req_lib_find_kernel_t *)body;
        r.reserved = 0; r.kernel = 0; r.library = 0;
        if (len != sizeof *q || !memchr(q->name, 0, sizeof q->name))
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuLibraryGetKernel)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            guard_lock();
            if (kern_grow()) {
                guard_unlock();
                st = CUDA_OOM;
            } else {
                /* Torch gives us only the symbol; the lib is unknown.
                 * Scan loaded libs owned by this client; first hit wins. */
                unsigned hits = 0, first_i = 0;
                st = GM_ERR_NOT_SUPPORTED;
                for (unsigned i = 0; i < lib_n; i++) {
                    void *k = 0;
                    int s;
                    if (lib_cid[i] != cid) continue;
                    s = (int32_t)p_cuLibraryGetKernel(&k, lib_real[i], q->name);
                    if (s == GM_OK && k) {
                        if (!hits) {
                            int e = kern_idx_by_real(cid, k);
                            if (e < 0) {
                                if (kern_grow()) continue;
                                e = (int)kern_n;
                                kern_real[kern_n] = k;
                                kern_fake[kern_n] = next_fake++;
                                kern_lib[kern_n] = lib_fake[i];
                                kern_cid[kern_n] = cid;
                                kern_n++;
                            }
                            r.kernel = kern_fake[(unsigned)e];
                            r.library = lib_fake[i];
                            st = GM_OK;
                            first_i = i;
                        }
                        hits++;
                    }
                }
                /* Normalized fallback for template-variant names: match by
                 * exact normalized equality only. */
                if (!hits && p_cuLibraryEnumerateKernels && p_cuKernelGetName &&
                    kern_n < GM_MAP_MAX) {
                    char want[512];
                    if (kname_norm(q->name, want, sizeof want)) {
                        for (unsigned i = 0; i < lib_n && !hits; i++) {
                            void **kb;
                            unsigned n = 0;
                            if (lib_cid[i] != cid) continue;
                            kb = (void **)calloc(16384, sizeof(void *));
                            if (!kb) break;
                            if ((int32_t)p_cuLibraryEnumerateKernels(kb, 16384,
                                    lib_real[i]) != GM_OK) { free(kb); continue; }
                            while (n < 16384 && kb[n]) n++;
                            for (unsigned k = 0; k < n && !hits; k++) {
                                const char *nm = NULL;
                                char got[512];
                                if ((int32_t)p_cuKernelGetName(&nm, kb[k]) != GM_OK || !nm)
                                    continue;
                                if (!kname_norm(nm, got, sizeof got)) continue;
                                if (strcmp(want, got) != 0) continue;
                                { int e = kern_idx_by_real(cid, kb[k]);
                                  if (e < 0) {
                                      if (kern_grow()) break;
                                      e = (int)kern_n;
                                      kern_real[kern_n] = kb[k];
                                      kern_fake[kern_n] = next_fake++;
                                      kern_lib[kern_n] = lib_fake[i];
                                      kern_cid[kern_n] = cid;
                                      kern_n++;
                                  }
                                  r.kernel = kern_fake[(unsigned)e];
                                  r.library = lib_fake[i];
                                  st = GM_OK;
                                  first_i = i;
                                }
                                hits++;
                            }
                            free(kb);
                        }
                        if (hits)
                            dlog("op=LIB_FIND_KERNEL FUZZ libs=%u first_i=%u -> kern=%llx name=%.64s\n",
                                 lib_n, first_i, (unsigned long long)r.kernel, q->name);
                        else
                            dlog("op=LIB_FIND_KERNEL FUZZ miss libs=%u name=%.64s want=%.64s\n",
                                 lib_n, q->name, want);
                    }
                }
                dlog("op=LIB_FIND_KERNEL libs=%u hits=%u first_i=%u -> status=%d kern=%llx lib=%llx name=%.64s\n",
                     lib_n, hits, first_i, st, (unsigned long long)r.kernel,
                     (unsigned long long)r.library, q->name);
                guard_unlock();
            }
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LIBRARY_UNLOAD) {
        gm_resp_library_unload_t r;
        gm_req_library_unload_t *q = (gm_req_library_unload_t *)body;
        r.reserved = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuLibraryUnload)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            guard_lock();
            int i = lib_idx(cid, q->library);
            if (i < 0)
                st = GM_OK; /* idempotent: already gone */
            else if (lib_ref[(unsigned)i] > 1) {
                lib_ref[(unsigned)i]--;
                st = GM_OK; /* shared entry stays alive */
            }
            else {
                uint64_t lf = lib_fake[(unsigned)i];
                unsigned k;
                st = mod_cache_release(lib_real[(unsigned)i])
                    ? GM_OK
                    : (int32_t)p_cuLibraryUnload(lib_real[(unsigned)i]);
                free(lib_blob[(unsigned)i]);
                lib_n--;
                lib_real[(unsigned)i] = lib_real[lib_n];
                lib_blob[(unsigned)i] = lib_blob[lib_n];
                lib_fake[(unsigned)i] = lib_fake[lib_n];
                lib_size[(unsigned)i] = lib_size[lib_n];
                lib_fnv[(unsigned)i] = lib_fnv[lib_n];
                lib_fnv64[(unsigned)i] = lib_fnv64[lib_n];
                lib_ref[(unsigned)i] = lib_ref[lib_n];
                lib_cid[(unsigned)i] = lib_cid[lib_n];
                for (k = 0; k < kern_n;) {
                    if (kern_cid[k] == cid && kern_lib[k] == lf) {
                        kern_n--;
                        kern_real[k] = kern_real[kern_n];
                        kern_fake[k] = kern_fake[kern_n];
                        kern_lib[k] = kern_lib[kern_n];
                        kern_cid[k] = kern_cid[kern_n];
                    } else k++;
                }
            }
            guard_unlock();
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MODULE_UNLOAD) {
        gm_resp_module_unload_t r;
        gm_req_module_unload_t *q = (gm_req_module_unload_t *)body;
        r.reserved = 0;
        if (len != sizeof *q)
            st = GM_ERR_BAD_MSG;
        else if (!cu_avail || !p_cuModuleUnload)
            st = GM_ERR_NOT_SUPPORTED;
        else {
            guard_lock();
            int i = mod_idx(cid, q->module);
            if (i < 0)
                st = GM_OK;
            else {
                uint64_t mf = mod_fake[(unsigned)i];
                unsigned k;
                st = mod_cache_release(mod_real[(unsigned)i])
                    ? GM_OK
                    : (int32_t)p_cuModuleUnload(mod_real[(unsigned)i]);
                mod_n--;
                mod_real[(unsigned)i] = mod_real[mod_n];
                mod_fake[(unsigned)i] = mod_fake[mod_n];
                mod_cid[(unsigned)i] = mod_cid[mod_n];
                for (k = 0; k < fn_n;) {
                    if (fn_cid[k] == cid && fn_mod[k] == mf) {
                        fn_n--;
                        fn_real[k] = fn_real[fn_n];
                        fn_fake[k] = fn_fake[fn_n];
                        fn_mod[k] = fn_mod[fn_n];
                        fn_cid[k] = fn_cid[fn_n];
                    } else k++;
                }
            }
            guard_unlock();
        }
        r.status = st;
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_REPLAY_LAUNCH) {
        /* Forensics fast path: self-contained captured launch. Temp lib +
         * temp kernel, freed before reply; live maps only READ for
         * fake->real remap, never mutated. */
        gm_resp_replay_launch_t r;
        gm_req_replay_launch_t *q = (gm_req_replay_launch_t *)body;
        uint8_t *blob = NULL;
        uint32_t *sz = NULL;
        uint8_t *db = NULL;
        void *lib = 0, *k = 0;
        uint8_t outer[64];
        uint32_t magic = 0;
        int lchk;
        memset(&r, 0, sizeof r);
        r.status = r.load_st = r.getk_st = r.launch_st = r.sync_st = -1;
        if (len < (uint32_t)sizeof *q || q->nparams > 512 ||
            !memchr(q->sym, 0, sizeof q->sym) ||
            q->lib_size < 16 ||
            (uint64_t)len < sizeof *q + (uint64_t)q->nparams * 4u + q->lib_size)
            r.status = GM_ERR_BAD_MSG;
        else if (guard_chk_ptx(q->lib_size) != GM_OK)
            r.status = GM_ERR_QUOTA;
        else if ((lchk = guard_chk_launch(q->gx, q->gy, q->gz, q->bx, q->by, q->bz)) != GM_OK)
            r.status = lchk;
        else if ((lchk = mon_chk_exec_dev(cl ? cl->dev_idx : 0)) != GM_OK)
            r.status = lchk;
        else if (!cu_avail || !p_cuLibraryLoadData || !p_cuLibraryGetKernel)
            r.status = GM_ERR_NOT_SUPPORTED;
        else {
            uint32_t datasz = (uint32_t)((uint64_t)len - sizeof *q -
                (uint64_t)q->nparams * 4u - q->lib_size);
            uint8_t *lblob;
            if (datasz > GM_MAX_LAUNCH_ARGS) {
                r.status = GM_ERR_BAD_MSG;
            } else {
                uint32_t kk, off = 0;
                int bad = 0;
                sz = (uint32_t *)(body + sizeof *q);
                db = body + sizeof *q + (size_t)q->nparams * 4u;
                lblob = db + datasz;
                memcpy(&magic, lblob, 4);
                if (magic != 0xBA55ED50u) {
                    r.status = GM_ERR_BAD_MSG;
                } else {
                    blob = (uint8_t *)malloc((size_t)q->lib_size);
                    if (!blob) return -1;
                    memcpy(blob, lblob, (size_t)q->lib_size);
                    memset(outer, 0, sizeof outer);
                    *(uint32_t *)(outer + 0) = 0x466243b1u;
                    *(uint32_t *)(outer + 4) = 1u;
                    *(const void **)(outer + 8) = blob;
                    ensure_cl_ctx(cl);
                    r.load_st = (int32_t)p_cuLibraryLoadData(&lib, outer, NULL,
                                                             NULL, 0, NULL, NULL, 0);
                    if (r.load_st == GM_OK)
                        r.getk_st = (int32_t)p_cuLibraryGetKernel(&k, lib, q->sym);
                    if (r.getk_st == GM_OK) {
                        void *kp[512];
                        int32_t lst = 0;
                        guard_lock();
                        for (kk = 0; kk < q->nparams; kk++) {
                            uint32_t o;
                            if (sz[kk] == 0 || sz[kk] > GM_MAX_LAUNCH_ARGS ||
                                off + sz[kk] > datasz) { bad = 1; break; }
                            for (o = 0; o + 8 <= sz[kk]; o += 8) {
                                uint64_t v, moff = 0;
                                int m;
                                memcpy(&v, db + off + o, 8);
                                m = mem_range(cid, v, &moff);
                                if (m >= 0) {
                                    uint64_t rd = mem_dev[(unsigned)m] + moff;
                                    memcpy(db + off + o, &rd, 8);
                                    r.remap++;
                                }
                            }
                            kp[kk] = db + off;
                            off += sz[kk];
                        }
                        guard_unlock();
                        if (bad) {
                            r.status = GM_ERR_BAD_MSG;
                        } else {
                            r.sync_st = r.status = gm_launch_core(
                                k, 1, NULL, q->nparams ? kp : NULL, q->nparams,
                                q->gx, q->gy, q->gz, q->bx, q->by, q->bz,
                                q->shm, &lst, "REPLAY");
                            r.launch_st = lst;
                            dlog("op=REPLAY done load=%d getk=%d launch=%d sync=%d remap=%u\n",
                                 r.load_st, r.getk_st, r.launch_st, r.sync_st,
                                 r.remap);
                            if (gm_is_fault(r.status)) gm_client_heal(cl);
                        }
                    } else if (r.load_st == GM_OK) {
                        r.status = r.getk_st;
                    } else {
                        r.status = r.load_st;
                    }
                    if (lib && p_cuLibraryUnload) p_cuLibraryUnload(lib);
                    free(blob);
                }
            }
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_GEMM) {
        gm_resp_gemm_t r;
        memset(&r, 0, sizeof r);
        if (len != sizeof(gm_req_gemm_t)) {
            r.status = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            r.status = GM_ERR_NOT_SUPPORTED;
        } else {
            r.status = gemm_run(cl, (gm_req_gemm_t *)body);
        }
        if (gemm_dbg())
            dlog("op=GEMM len=%u -> status=%d\n", len, r.status);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_LTMATMUL) {
        gm_resp_ltmatmul_t r;
        memset(&r, 0, sizeof r);
        if (len != sizeof(gm_req_ltmatmul_t) && len != 136u) {
            r.status = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            r.status = GM_ERR_NOT_SUPPORTED;
        } else {
            gm_req_ltmatmul_t req;
            memset(&req, 0, sizeof req);
            memcpy(&req, body, len);
            r.status = lt_run(cl, &req);
        }
        if (gemm_dbg())
            dlog("op=LTMATMUL len=%u -> status=%d\n", len, r.status);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEM_HOST_ALLOC) {
        gm_resp_mem_host_alloc_t r;
        memset(&r, 0, sizeof r);
        if (len != sizeof(gm_req_mem_host_alloc_t)) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuMemHostAlloc) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            gm_req_mem_host_alloc_t *q = (gm_req_mem_host_alloc_t *)body;
            void *hp = 0;
            /* Only portable(1)+devicemap(2) cross the wire; mapped ptrs
             * need devicemap or GET_DEV_PTR fails. */
            unsigned hf = q->flags & 0x03u;
            if (q->size == 0) {
                st = GM_ERR_BAD_MSG;
            } else {
                int qst, pg;
                guard_lock();
                qst = guard_chk_alloc(cl, q->size);
                pg = (qst == GM_OK) ? pin_grow() : 0;
                guard_unlock();
                if (qst != GM_OK) {
                    st = qst;
                } else if (pg) {
                    st = CUDA_OOM;
                } else if ((st = (int32_t)p_cuMemHostAlloc(&hp, (size_t)q->size, hf)) == GM_OK) {
                    guard_lock();
                    if (guard_chk_alloc(cl, q->size) != GM_OK) {
                        guard_unlock();
                        if (p_cuMemFreeHost) p_cuMemFreeHost(hp);
                        st = GM_ERR_QUOTA;
                    } else if (pin_grow()) {
                        guard_unlock();
                        if (p_cuMemFreeHost) p_cuMemFreeHost(hp);
                        st = CUDA_OOM;
                    } else {
                        r.handle = next_fake++;
                        pin_host[pin_n] = hp;
                        pin_dev[pin_n] = 0;
                        pin_fake[pin_n] = r.handle;
                        pin_sz[pin_n] = q->size;
                        pin_cid[pin_n] = cid;
                        pin_n++;
                        guard_add_alloc(cl, q->size);
                        guard_unlock();
                        if (hp && q->size > 0) memset(hp, 0, (size_t)q->size);
                    }
                }
            }
        }
        r.status = st;
        r.reserved = 0;
        if (pin_dbg())
            dlog("op=HOST_ALLOC len=%u -> status=%d fake=%llx\n", len, st,
                 (unsigned long long)r.handle);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEM_HOST_GET_DEV_PTR) {
        gm_resp_mem_host_get_dev_ptr_t r;
        memset(&r, 0, sizeof r);
        if (len != sizeof(gm_req_mem_host_get_dev_ptr_t)) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuMemHostGetDevicePointer) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            gm_req_mem_host_get_dev_ptr_t *q = (gm_req_mem_host_get_dev_ptr_t *)body;
            void *hp = NULL;
            CUdeviceptr dv = 0;
            int i;
            guard_lock();
            i = pin_idx(cid, q->handle);
            if (i >= 0) {
                dv = pin_dev[(unsigned)i];
                hp = pin_host[(unsigned)i];
            }
            guard_unlock();
            if (i < 0) {
                st = GM_ERR_BAD_MSG;
            } else if (dv) {
                r.dev = dv;
                st = GM_OK;
            } else {
                st = (int32_t)p_cuMemHostGetDevicePointer(&dv, hp, 0);
                if (st == GM_OK) {
                    guard_lock();
                    i = pin_idx(cid, q->handle);
                    if (i >= 0) pin_dev[(unsigned)i] = dv;
                    guard_unlock();
                    r.dev = dv;
                }
            }
        }
        r.status = st;
        r.reserved = 0;
        if (pin_dbg())
            dlog("op=HOST_GET_DEV_PTR len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_MEM_HOST_FREE) {
        gm_resp_mem_host_free_t r;
        memset(&r, 0, sizeof r);
        if (len != sizeof(gm_req_mem_host_free_t)) {
            st = GM_ERR_BAD_MSG;
        } else if (!cu_avail || !p_cuMemFreeHost) {
            st = GM_ERR_NOT_SUPPORTED;
        } else {
            gm_req_mem_host_free_t *q = (gm_req_mem_host_free_t *)body;
            void *hp = NULL;
            uint64_t sz = 0;
            int i;
            guard_lock();
            i = pin_idx(cid, q->handle);
            if (i >= 0) {
                hp = pin_host[(unsigned)i];
                sz = pin_sz[(unsigned)i];
            }
            guard_unlock();
            if (i < 0) {
                st = GM_ERR_BAD_MSG;
            } else if ((st = (int32_t)p_cuMemFreeHost(hp)) == GM_OK) {
                guard_lock();
                i = pin_idx(cid, q->handle);
                if (i >= 0) {
                    unsigned u = (unsigned)i;
                    pin_n--;
                    pin_host[u] = pin_host[pin_n];
                    pin_dev[u] = pin_dev[pin_n];
                    pin_fake[u] = pin_fake[pin_n];
                    pin_sz[u] = pin_sz[pin_n];
                    pin_cid[u] = pin_cid[pin_n];
                }
                guard_sub_alloc(cl, sz);
                guard_unlock();
            }
        }
        r.status = st;
        if (pin_dbg())
            dlog("op=HOST_FREE len=%u -> status=%d\n", len, st);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_CUDNN_FWD || op == GM_OP_CUDNN_BWD_DATA ||
        op == GM_OP_CUDNN_BWD_FILTER) {
        gm_resp_cudnn_t r;
        memset(&r, 0, sizeof r);
        if (len != sizeof(gm_req_cudnn_conv_t)) {
            r.status = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            r.status = GM_ERR_NOT_SUPPORTED;
        } else if (op == GM_OP_CUDNN_FWD) {
            r.status = cudnn_run_conv(cl, (gm_req_cudnn_conv_t *)body, 0, 1, 0, 0);
        } else if (op == GM_OP_CUDNN_BWD_DATA) {
            r.status = cudnn_run_conv(cl, (gm_req_cudnn_conv_t *)body, 1, 0, 0, 1);
        } else {
            r.status = cudnn_run_conv(cl, (gm_req_cudnn_conv_t *)body, 0, 0, 1, 2);
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_CUDNN_BN_FWD_TRAIN || op == GM_OP_CUDNN_BN_FWD_INFER ||
        op == GM_OP_CUDNN_BN_BWD) {
        gm_resp_cudnn_t r;
        memset(&r, 0, sizeof r);
        if (len != sizeof(gm_req_cudnn_bn_t)) {
            r.status = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            r.status = GM_ERR_NOT_SUPPORTED;
        } else if (op == GM_OP_CUDNN_BN_FWD_TRAIN) {
            r.status = cudnn_run_bn(cl, (gm_req_cudnn_bn_t *)body, 0);
        } else if (op == GM_OP_CUDNN_BN_FWD_INFER) {
            r.status = cudnn_run_bn(cl, (gm_req_cudnn_bn_t *)body, 1);
        } else {
            r.status = cudnn_run_bn(cl, (gm_req_cudnn_bn_t *)body, 2);
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op == GM_OP_CUDNN_BN_SIZES) {
        gm_resp_cudnn_bn_sizes_t r;
        memset(&r, 0, sizeof r);
        if (len != sizeof(gm_req_cudnn_bn_t)) {
            r.status = GM_ERR_BAD_MSG;
        } else if (!cu_avail) {
            r.status = GM_ERR_NOT_SUPPORTED;
        } else {
            r.status = cudnn_bn_sizes(cl, (gm_req_cudnn_bn_t *)body, &r);
        }
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    if (op >= GM_OP_VK_BASE && op <= GM_OP_VK_MAX) {
        uint8_t rbuf[1024];
        uint32_t rlen = 0, xdlen = 0;
        void *xd = NULL;
        int32_t vrc;
        if (vk_host_dispatch(cl, op, body, len, rbuf, sizeof rbuf,
                             &rlen, &xd, &xdlen) == 0 && rlen >= 4) {
            vrc = reply(c, op, rbuf, rlen, xd, xdlen);
            free(xd);
            return vrc;
        }
        free(xd);
    }
    if (op == GM_OP_LAUNCH_KERNELSTUB) {
        gm_resp_launch_kernelstub_t r;
        r.status = GM_ERR_NOT_SUPPORTED; /* no PTX JIT until the real backend lands */
        dlog("op=LAUNCH_KERNELSTUB len=%u -> status=%d\n", len, r.status);
        return reply(c, op, &r, sizeof r, NULL, 0);
    }
    st = GM_ERR_UNKNOWN_OP;
    dlog("op=UNKNOWN(%u) len=%u -> status=%d\n", op, len, st);
    return reply(c, op, &st, sizeof st, NULL, 0);
}

#define GM_D2H_PIN_SZ 0x00200000u
static __thread void *tl_d2h_pin = NULL;
static __thread int tl_d2h_is_pin = 0;

static void gm_d2h_pin_free(void)
{
    if (!tl_d2h_pin) return;
    if (tl_d2h_is_pin && cu_avail && p_cuMemFreeHost)
        p_cuMemFreeHost(tl_d2h_pin);
    else
        free(tl_d2h_pin);
    tl_d2h_pin = NULL;
    tl_d2h_is_pin = 0;
}

static void *gm_d2h_buf_get(uint64_t sz, int *need_free)
{
    *need_free = 0;
    if (sz <= GM_D2H_PIN_SZ) {
        if (!tl_d2h_pin) {
            if (cu_avail && p_cuMemHostAlloc &&
                p_cuMemHostAlloc(&tl_d2h_pin, GM_D2H_PIN_SZ, 0) == 0 && tl_d2h_pin) {
                tl_d2h_is_pin = 1;
            } else {
                tl_d2h_pin = malloc(GM_D2H_PIN_SZ);
                tl_d2h_is_pin = 0;
            }
        }
        if (tl_d2h_pin) return tl_d2h_pin;
    }
    *need_free = 1;
    return malloc((size_t)sz ? (size_t)sz : 1);
}

#define GM_RX_BUF_SZ 65536u
typedef struct {
    uint8_t buf[GM_RX_BUF_SZ];
    uint32_t pos;
    uint32_t end;
} gm_rx_t;

static int rx_read(SOCKET s, gm_rx_t *rx, void *dst, uint32_t n)
{
    uint8_t *p = (uint8_t *)dst;
    while (n > 0) {
        uint32_t avail = rx->end - rx->pos;
        if (avail > 0) {
            uint32_t take = avail < n ? avail : n;
            memcpy(p, rx->buf + rx->pos, take);
            rx->pos += take;
            p += take;
            n -= take;
            continue;
        }
        if (n >= GM_RX_BUF_SZ)
            return rcall(s, p, n);
#ifdef _WIN32
        if (tl_vsock && g_wsp_on) {
            WSABUF wb;
            DWORD got = 0, flags = 0;
            int err = 0;
            wb.buf = (char *)rx->buf;
            wb.len = (ULONG)GM_RX_BUF_SZ;
            if (g_wsp.lpWSPRecv(s, &wb, 1, &got, &flags, NULL, NULL, NULL, &err) != 0 || got == 0)
                return -1;
            rx->pos = 0;
            rx->end = (uint32_t)got;
        } else
#endif
        {
            int got = (int)recv(s, (char *)rx->buf, (int)GM_RX_BUF_SZ, 0);
            if (got <= 0)
                return -1;
            rx->pos = 0;
            rx->end = (uint32_t)got;
        }
    }
    return 0;
}

static void handle(SOCKET c, gm_client_t *cl)
{
    LARGE_INTEGER qpf;
    gm_rx_t *rx = (gm_rx_t *)malloc(sizeof(gm_rx_t));
    uint8_t small_body[4096];
    if (!rx) return;
    rx->pos = 0;
    rx->end = 0;
    QueryPerformanceFrequency(&qpf);
    tl_cl = cl;
    for (;;) {
        gm_header_t h;
        uint32_t op;
        uint8_t *body = NULL;
        int body_heap = 0;
        LARGE_INTEGER t0, t1;
        double ms;
        int hrc;
        if (cl && cl->dropped)
            break;
        if (rx_read(c, rx, &h, sizeof h))
            break;
        if (h.magic != GPUMIXER_MAGIC) {
            log_msg(LOG_ERR, "bad magic 0x%08x, dropping connection\n", h.magic);
            break; /* binary stream cannot resync, start over with a new client */
        }
        op = h.op & GM_OP_MASK;
        tl_no_reply = (h.op & GM_FLAG_NO_REPLY) ? 1 : 0;
        if (h.len > GM_MAX_XFER_BYTES + 256u) {
            log_msg(LOG_ERR, "op=%s(%u) len=%u too big, dropping connection\n",
                    opname(op), op, h.len);
            tl_no_reply = 0;
            break;
        }
        if (h.len) {
            if (h.len <= sizeof(small_body)) {
                body = small_body;
            } else {
                body = (uint8_t *)malloc(h.len);
                if (!body) {
                    tl_no_reply = 0;
                    break;
                }
                body_heap = 1;
            }
            if (rx_read(c, rx, body, h.len)) {
                if (body_heap) free(body);
                tl_no_reply = 0;
                break;
            }
        }
        log_msg(LOG_DEBUG, "op=%s(%u) len=%u enter\n", opname(op), op, h.len);
        if (guard_chk_rate(cl) != GM_OK) {
            int32_t rst = GM_ERR_QUOTA;
            tl_req_len = h.len;
            tl_last_st = rst;
            hrc = reply(c, op, &rst, sizeof rst, NULL, 0);
            tl_no_reply = 0;
            log_op_done(cl ? cl->id : 0, opname(op), op, rst, 0.0);
            if (body_heap) free(body);
            if (hrc || (cl && cl->dropped))
                break;
            continue;
        }
        tl_last_st = 0;
        {
            int gpu_op = sched_is_gpu_op(op);
            if (gpu_op) {
                sched_enter(cl);
            }
            QueryPerformanceCounter(&t0);
            hrc = one(c, cl, op, body, h.len);
            QueryPerformanceCounter(&t1);
            ms = qpf.QuadPart > 0
                ? (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)qpf.QuadPart
                : 0.0;
            if (gpu_op) sched_leave(cl, ms);
        }
        tl_no_reply = 0;
        log_op_done(cl ? cl->id : 0, opname(op), op,
                    (hrc && tl_last_st == 0) ? -1 : tl_last_st, ms);
        if (hrc || (cl && cl->dropped)) {
            if (body_heap) free(body);
            break;
        }
        if (body_heap) free(body);
    }
    gm_d2h_pin_free();
    free(rx);
    tl_no_reply = 0;
    tl_cl = NULL;
}

#define HOST_VERSION "1.0"

static volatile LONG conns = 0;

static DWORD WINAPI hthr(LPVOID p) {
    gm_client_t *cl = (gm_client_t *)p;
    SOCKET c = cl->sock;
    tl_vsock = cl->is_vsock;
    if (g_cfg.realtime)
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    handle(c, cl);
    gm_drop_client(cl, 0);
    /* Release unloaded driver objects when the last guest disconnects. */
    if (InterlockedDecrement(&conns) == 0) {
        gm_drop_maps();
        ensure_cl_ctx(NULL);
#ifdef NVFWD_PROFILE
        if (prof_on_last_drop()) {
            InterlockedExchange(&g_stop, 1);
            gm_stop_ls(&g_ls);
            gm_stop_ls(&g_vls);
            guard_stop_parts();
        }
#endif
    }
    return 0;
}

static BOOL WINAPI gm_ctrl_handler(DWORD type) {
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT ||
        type == CTRL_CLOSE_EVENT || type == CTRL_SHUTDOWN_EVENT ||
        type == CTRL_LOGOFF_EVENT) {
        int i;
        if (InterlockedExchange(&g_stop, 1) == 1)
            ExitProcess(0);
        gm_stop_ls(&g_ls);
        gm_stop_ls(&g_vls);
        guard_stop_parts();
        guard_cl_drop_all();
        for (i = 0; i < 20 && !g_done; i++) Sleep(50);
        if (!g_done)
            ExitProcess(0);
        return TRUE;
    }
    return FALSE;
}

/* --port N / --bind IP / --vsock / --vsock-port N (CLI > env > toml > def). */
static unsigned gm_arg_port(int argc, char **argv) {
    unsigned port = g_cfg.port ? g_cfg.port : GPUMIXER_PORT;
    int i;
    for (i = 1; i < argc; i++) {
        const char *val = NULL;
        if (!strcmp(argv[i], "--port") && i + 1 < argc)
            val = argv[++i];
        else if (!strncmp(argv[i], "--port=", 7))
            val = argv[i] + 7;
        if (val && *val) {
            long p = atol(val);
            if (p > 0 && p < 65536) port = (unsigned)p;
        }
    }
    return port;
}
static const char *gm_arg_bind(int argc, char **argv) {
    const char *ip = g_cfg.bind[0] ? g_cfg.bind : NULL;
    int i;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--bind") && i + 1 < argc) {
            i++;
            if (argv[i][0]) ip = argv[i];
        } else if (!strncmp(argv[i], "--bind=", 7) && argv[i][7]) {
            ip = argv[i] + 7;
        }
    }
    return ip; /* NULL = INADDR_ANY */
}
static int gm_arg_vsock(int argc, char **argv) {
    const char *e = getenv("GM_VSOCK");
    int on = g_cfg.vsock;
    int i;
    if (e && *e)
        on = (strcmp(e, "0") != 0) ? 1 : 0;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--vsock") || !strcmp(argv[i], "--vsock=1"))
            on = 1;
        else if (!strcmp(argv[i], "--vsock=0"))
            on = 0;
    }
    return on;
}
static unsigned gm_arg_vport(int argc, char **argv, unsigned def_port) {
    const char *e = getenv("GM_VSOCK_PORT");
    unsigned out = g_cfg.vsock_port ? g_cfg.vsock_port : def_port;
    int i;
    if (e && *e) {
        char *end = NULL;
        unsigned long p = strtoul(e, &end, 10);
        if (end && *end == '\0' && p > 0 && p <= 0xFFFFFFFFUL)
            out = (unsigned)p;
    }
    for (i = 1; i < argc; i++) {
        const char *val = NULL;
        if (!strcmp(argv[i], "--vsock-port") && i + 1 < argc)
            val = argv[++i];
        else if (!strncmp(argv[i], "--vsock-port=", 13))
            val = argv[i] + 13;
        if (val && *val) {
            char *end = NULL;
            unsigned long p = strtoul(val, &end, 10);
            if (end && *end == '\0' && p > 0 && p <= 0xFFFFFFFFUL)
                out = (unsigned)p;
        }
    }
    return out;
}

#ifdef _WIN32
#define GM_VMCI_IOCTL_AF 0x81032068u
#define GM_VMADDR_CID_ANY 0xFFFFFFFFu

typedef int (*gm_vmci_af_fn)(void);
typedef struct {
    unsigned short svm_family;
    unsigned short svm_reserved1;
    unsigned int svm_port;
    unsigned int svm_cid;
    unsigned char svm_zero[4];
} gm_sockaddr_vm_t;

GM_STATIC_ASSERT(sizeof(gm_sockaddr_vm_t) == sizeof(struct sockaddr),
                 "gm_sockaddr_vm_t size");

static int gm_wcs_has_ci(const wchar_t *hay, const wchar_t *needle) {
    size_t nlen = wcslen(needle);
    if (nlen == 0) return 1;
    for (; *hay; hay++) {
        if (_wcsnicmp(hay, needle, nlen) == 0) return 1;
    }
    return 0;
}

static int gm_vmci_ioctl_af(const wchar_t *dev, DWORD *err_out) {
    HANDLE h;
    DWORD flags = FILE_FLAG_OVERLAPPED;
    unsigned int val = 0xFFFFFFFFu;
    DWORD ret = 0;
    OVERLAPPED ov;
    BOOL ok;

    h = CreateFileW(dev, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                    NULL, OPEN_EXISTING, flags, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        flags = 0;
        h = CreateFileW(dev, GENERIC_READ | GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                        OPEN_EXISTING, 0, NULL);
    }
    if (h == INVALID_HANDLE_VALUE) {
        h = CreateFileW(dev, 0, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        NULL, OPEN_EXISTING, 0, NULL);
    }
    if (h == INVALID_HANDLE_VALUE) {
        if (err_out) *err_out = GetLastError();
        return -1;
    }
    memset(&ov, 0, sizeof(ov));
    if (flags) ov.hEvent = CreateEventA(NULL, TRUE, FALSE, NULL);
    ok = DeviceIoControl(h, GM_VMCI_IOCTL_AF, &val, sizeof(val), &val,
                         sizeof(val), &ret,
                         (flags && ov.hEvent) ? &ov : NULL);
    if (!ok && flags && ov.hEvent && GetLastError() == ERROR_IO_PENDING)
        ok = GetOverlappedResult(h, &ov, &ret, TRUE);
    if (!ok && err_out) *err_out = GetLastError();
    if (ov.hEvent) CloseHandle(ov.hEvent);
    CloseHandle(h);
    return (ok && (int)val > 0) ? (int)val : -1;
}

static int gm_vmci_get_af(void) {
    DWORD sz = 0, err1 = 0, err2 = 0;
    int n, i, af;

    if (WSAEnumProtocolsW(NULL, NULL, &sz) == SOCKET_ERROR &&
        WSAGetLastError() == WSAENOBUFS && sz > 0) {
        WSAPROTOCOL_INFOW *buf = (WSAPROTOCOL_INFOW *)malloc(sz);
        if (buf) {
            n = WSAEnumProtocolsW(NULL, buf, &sz);
            for (i = 0; i < n; i++) {
                if (buf[i].iSocketType == SOCK_STREAM &&
                    (gm_wcs_has_ci(buf[i].szProtocol, L"vmci") ||
                     gm_wcs_has_ci(buf[i].szProtocol, L"vsock") ||
                     gm_wcs_has_ci(buf[i].szProtocol, L"vmware"))) {
                    af = buf[i].iAddressFamily;
                    if (af > 0) {
                        free(buf);
                        return af;
                    }
                }
            }
            for (i = 0; i < n; i++) {
                hlog("vsock: wsa proto[%d] af=%d type=%d name=%ls\n",
                     i, buf[i].iAddressFamily, buf[i].iSocketType, buf[i].szProtocol);
            }
            free(buf);
        }
    }
    af = gm_vmci_ioctl_af(L"\\\\.\\VMCI", &err1);
    if (af > 0) return af;
    af = gm_vmci_ioctl_af(L"\\\\.\\vsock", &err2);
    if (af > 0) return af;
    hlog("vsock: probe failed (\\\\.\\VMCI err=%lu, \\\\.\\vsock err=%lu)\n",
         (unsigned long)err1, (unsigned long)err2);
    return -1;
}

static SOCKET WSPAPI gm_wpu_mod_ifs(DWORD cat, SOCKET s, LPINT err) {
    (void)cat; if (err) *err = 0; return s;
}
static WSAEVENT WSPAPI gm_wpu_cev(LPINT err) {
    WSAEVENT e = WSACreateEvent();
    if (err) *err = (e == WSA_INVALID_EVENT) ? WSAGetLastError() : 0;
    return e;
}
static BOOL WSPAPI gm_wpu_clev(WSAEVENT e, LPINT err) {
    BOOL ok = WSACloseEvent(e);
    if (err) *err = ok ? 0 : WSAGetLastError();
    return ok;
}
static BOOL WSPAPI gm_wpu_sev(WSAEVENT e, LPINT err) {
    BOOL ok = WSASetEvent(e);
    if (err) *err = ok ? 0 : WSAGetLastError();
    return ok;
}
static BOOL WSPAPI gm_wpu_rev(WSAEVENT e, LPINT err) {
    BOOL ok = WSAResetEvent(e);
    if (err) *err = ok ? 0 : WSAGetLastError();
    return ok;
}
static int WSPAPI gm_wpu_fdisset(SOCKET s, fd_set *fds) {
    return FD_ISSET(s, fds);
}
static int WSPAPI gm_wpu_clsh(SOCKET s, LPINT err) {
    (void)s; if (err) *err = 0; return 0;
}

static int gm_wsp_init(int af) {
    HMODULE m;
    LPWSPSTARTUP fn;
    WSPDATA wd;
    WSAPROTOCOL_INFOW pi;
    WSPUPCALLTABLE up;
    int rc;
    if (g_wsp_on) return 0;
    m = LoadLibraryA("vsocklib.dll");
    if (!m) return -1;
    fn = (LPWSPSTARTUP)(void *)GetProcAddress(m, "WSPStartup");
    if (!fn) { FreeLibrary(m); return -1; }
    memset(&wd, 0, sizeof wd);
    memset(&pi, 0, sizeof pi);
    memset(&up, 0, sizeof up);
    memset(&g_wsp, 0, sizeof g_wsp);
    pi.iAddressFamily = af;
    pi.iSocketType = SOCK_STREAM;
    pi.iMaxSockAddr = 16;
    pi.iMinSockAddr = 16;
    up.lpWPUCloseEvent = gm_wpu_clev;
    up.lpWPUCloseSocketHandle = gm_wpu_clsh;
    up.lpWPUCreateEvent = gm_wpu_cev;
    up.lpWPUFDIsSet = gm_wpu_fdisset;
    up.lpWPUModifyIFSHandle = gm_wpu_mod_ifs;
    up.lpWPUResetEvent = gm_wpu_rev;
    up.lpWPUSetEvent = gm_wpu_sev;
    rc = fn(MAKEWORD(2, 2), &wd, &pi, up, &g_wsp);
    if (rc != 0 || !g_wsp.lpWSPSocket || !g_wsp.lpWSPBind ||
        !g_wsp.lpWSPListen || !g_wsp.lpWSPAccept ||
        !g_wsp.lpWSPRecv || !g_wsp.lpWSPSend || !g_wsp.lpWSPCloseSocket) {
        FreeLibrary(m);
        return -1;
    }
    g_wsp_on = 1;
    return 0;
}

static SOCKET gm_vsock_listen(unsigned port) {
    int af = gm_vmci_get_af();
    SOCKET s;
    gm_sockaddr_vm_t va;
    int err = 0;

    if (af <= 0) {
        hlog("vsock: unavailable; TCP only\n");
        return INVALID_SOCKET;
    }
    memset(&va, 0, sizeof(va));
    va.svm_family = (unsigned short)af;
    va.svm_cid = GM_VMADDR_CID_ANY;
    va.svm_port = port;
    s = socket(af, SOCK_STREAM, 0);
    if (s != INVALID_SOCKET) {
        if (bind(s, (struct sockaddr *)&va, sizeof(va)) == SOCKET_ERROR ||
            listen(s, 4) == SOCKET_ERROR) {
            closesocket(s);
            return INVALID_SOCKET;
        }
        hlog("vsock: listening vmci af=%d port=%u\n", af, port);
        return s;
    }
    if (gm_wsp_init(af) != 0) {
        hlog("vsock: socket(af=%d) failed wsa=%d and vsocklib.dll WSPStartup failed; TCP only\n",
             af, WSAGetLastError());
        return INVALID_SOCKET;
    }
    s = g_wsp.lpWSPSocket(af, SOCK_STREAM, 0, NULL, 0, WSA_FLAG_OVERLAPPED, &err);
    if (s == INVALID_SOCKET) {
        hlog("vsock: WSPSocket(af=%d) failed err=%d; TCP only\n", af, err);
        return INVALID_SOCKET;
    }
    if (g_wsp.lpWSPBind(s, (struct sockaddr *)&va, sizeof(va), &err) != 0) {
        hlog("vsock: WSPBind(port=%u) failed err=%d; TCP only\n", port, err);
        g_wsp.lpWSPCloseSocket(s, &err);
        return INVALID_SOCKET;
    }
    if (g_wsp.lpWSPListen(s, 4, &err) != 0) {
        hlog("vsock: WSPListen(port=%u) failed err=%d; TCP only\n", port, err);
        g_wsp.lpWSPCloseSocket(s, &err);
        return INVALID_SOCKET;
    }
    hlog("vsock: listening vmci (vsocklib WSP) af=%d port=%u\n", af, port);
    return s;
}
#else
static SOCKET gm_vsock_listen(unsigned port) { (void)port; return INVALID_SOCKET; }
#endif

static SOCKET gm_tcp_listen(const char *bindip, unsigned port) {
    SOCKET ls;
    struct sockaddr_in a;
    int oneopt = 1;

    ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) {
        fprintf(stderr, "socket failed\n");
        return INVALID_SOCKET;
    }
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char *)&oneopt,
               sizeof oneopt);
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = bindip ? inet_addr(bindip) : htonl(INADDR_ANY);
    if (bindip && a.sin_addr.s_addr == INADDR_NONE)
        a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port = htons((u_short)port);
    if (bind(ls, (struct sockaddr *)&a, sizeof a) == SOCKET_ERROR) {
        fprintf(stderr, "bind %u failed\n", port);
        closesocket(ls);
        return INVALID_SOCKET;
    }
    if (listen(ls, 4) == SOCKET_ERROR) {
        fprintf(stderr, "listen %u failed\n", port);
        closesocket(ls);
        return INVALID_SOCKET;
    }
    return ls;
}

static char g_allow_ip[64] = "";

static int gm_load_allow_ip(int argc, char **argv) {
    int i;
    if (g_cfg.cfg_path[0]) {
        FILE *fp = fopen(g_cfg.cfg_path, "r");
        char line[256];
        int in_host = 0;
        if (!fp) {
            fprintf(stderr, "config: cannot open %s\n", g_cfg.cfg_path);
            return -1;
        }
        while (fgets(line, sizeof line, fp)) {
            char *p = line;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '#' || *p == '\n' || *p == '\r' || !*p) continue;
            if (*p == '[') { in_host = (strncmp(p, "[host]", 6) == 0); continue; }
            if (!in_host) continue;
            if (strncmp(p, "allow_ip", 8) == 0) {
                char *eq = strchr(p, '=');
                if (eq) {
                    char *v = eq + 1;
                    while (*v == ' ' || *v == '\t') v++;
                    char *ve = v + strlen(v);
                    while (ve > v && (ve[-1] == '\n' || ve[-1] == '\r' || ve[-1] == ' ' || ve[-1] == '\t')) *--ve = '\0';
                    if (ve - v >= 2 && v[0] == '"' && ve[-1] == '"') { v++; ve[-1] = '\0'; }
                    snprintf(g_allow_ip, sizeof g_allow_ip, "%s", v);
                }
            }
        }
        fclose(fp);
    }
    for (i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--allow-ip") == 0)
            snprintf(g_allow_ip, sizeof g_allow_ip, "%s", argv[++i]);
    }
    return 0;
}

static void gm_self_harden(int argc, char **argv) {
#ifndef _WIN32
    int i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-sandbox") == 0) return;
    }
    if (getenv("NSYS_PROFILING_SESSION_ID") || getenv("NV_COMPUTE_SANITIZER_PID") ||
        getenv("NCU_PROFILE"))
        return;
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
    return;
#else
    typedef BOOL (WINAPI *pfn_set_mit_t)(PROCESS_MITIGATION_POLICY, PVOID, SIZE_T);
    pfn_set_mit_t p_set_mit;
    int i;
    HANDLE tok = NULL, sj = NULL;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-sandbox") == 0) return;
    }
    if (getenv("NSYS_PROFILING_SESSION_ID") || getenv("QUADD_INJECTION_PROXY") ||
        getenv("NV_COMPUTE_SANITIZER_PID") || getenv("NCU_PROFILE"))
        return;
    SetDllDirectoryA("");
    HeapSetInformation(NULL, HeapEnableTerminationOnCorruption, NULL, 0);
    p_set_mit = (pfn_set_mit_t)(void *)GetProcAddress(
        GetModuleHandleA("kernel32.dll"), "SetProcessMitigationPolicy");
    if (p_set_mit) {
        PROCESS_MITIGATION_STRICT_HANDLE_CHECK_POLICY sh;
        PROCESS_MITIGATION_IMAGE_LOAD_POLICY il;
        PROCESS_MITIGATION_EXTENSION_POINT_DISABLE_POLICY ep;
        memset(&sh, 0, sizeof sh);
        sh.RaiseExceptionOnInvalidHandleReference = 1;
        sh.HandleExceptionsPermanentlyEnabled = 1;
        p_set_mit(ProcessStrictHandleCheckPolicy, &sh, sizeof sh);
        memset(&il, 0, sizeof il);
        il.NoRemoteImages = 1;
        il.NoLowMandatoryLabelImages = 1;
        p_set_mit(ProcessImageLoadPolicy, &il, sizeof il);
        memset(&ep, 0, sizeof ep);
        ep.DisableExtensionPoints = 1;
        p_set_mit(ProcessExtensionPointDisablePolicy, &ep, sizeof ep);
    }
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &tok)) {
        AdjustTokenPrivileges(tok, TRUE, NULL, 0, NULL, NULL);
        CloseHandle(tok);
    }
    sj = CreateJobObjectW(NULL, NULL);
    if (sj) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION ex;
        JOBOBJECT_BASIC_UI_RESTRICTIONS ui;
        memset(&ex, 0, sizeof ex);
        ex.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_BREAKAWAY_OK;
        SetInformationJobObject(sj, JobObjectExtendedLimitInformation, &ex, sizeof ex);
        memset(&ui, 0, sizeof ui);
        ui.UIRestrictionsClass =
            JOB_OBJECT_UILIMIT_READCLIPBOARD | JOB_OBJECT_UILIMIT_WRITECLIPBOARD |
            JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
            JOB_OBJECT_UILIMIT_GLOBALATOMS | JOB_OBJECT_UILIMIT_DESKTOP |
            JOB_OBJECT_UILIMIT_EXITWINDOWS | JOB_OBJECT_UILIMIT_HANDLES;
        SetInformationJobObject(sj, JobObjectBasicUIRestrictions, &ui, sizeof ui);
        AssignProcessToJobObject(sj, GetCurrentProcess());
    }
#endif
}

static void gm_accept_loop(SOCKET ls, uint32_t part_id, int is_tcp) {
    for (;;) {
        SOCKET c;
        gm_client_t *cl;
        HANDLE th;
        if (g_stop) break;
#ifdef _WIN32
        if (!is_tcp && g_wsp_on) {
            int err = 0;
            c = g_wsp.lpWSPAccept(ls, NULL, NULL, NULL, 0, &err);
        } else
#endif
        {
            c = accept(ls, NULL, NULL);
        }
        if (c == INVALID_SOCKET) break;
        if (g_stop) {
            closesocket(c);
            break;
        }
        if (is_tcp && g_allow_ip[0]) {
            struct sockaddr_in sa;
#ifdef _WIN32
            int sl = (int)sizeof sa;
#else
            socklen_t sl = (socklen_t)sizeof sa;
#endif
            if (getpeername(c, (struct sockaddr *)&sa, &sl) == 0 && sa.sin_family == AF_INET) {
                char peer[32];
                unsigned char *b = (unsigned char *)&sa.sin_addr.s_addr;
                snprintf(peer, sizeof peer, "%u.%u.%u.%u", b[0], b[1], b[2], b[3]);
                if (strcmp(peer, g_allow_ip) != 0 && strcmp(peer, "127.0.0.1") != 0) {
                    log_msg(LOG_INFO, "[guard] rejected non-allowlisted peer %s\n", peer);
                    closesocket(c);
                    continue;
                }
            }
        }
        if (g_cfg.max_clients > 0 && guard_active_n() >= g_cfg.max_clients) {
            log_msg(LOG_INFO,
                    "[guard] max clients (%u) reached, dropping connection\n",
                    g_cfg.max_clients);
            closesocket(c);
            continue;
        }
#ifdef _WIN32
        if (!is_tcp && g_wsp_on && g_wsp.lpWSPSetSockOpt) {
            uint64_t vsz = 4ULL * 1024ULL * 1024ULL;
            int err = 0;
            g_wsp.lpWSPSetSockOpt(c, 28 /* AF_VMCI */, 6 /* SO_VMCI_BUFFER_SIZE */,
                                  (const char *)&vsz, (int)sizeof vsz, &err);
        } else
#endif
        {
            int sockbuf = 4 * 1024 * 1024;
            setsockopt(c, SOL_SOCKET, SO_RCVBUF, (const char *)&sockbuf,
                       sizeof sockbuf);
            setsockopt(c, SOL_SOCKET, SO_SNDBUF, (const char *)&sockbuf,
                       sizeof sockbuf);
        }
        if (is_tcp) {
#ifdef _WIN32
            DWORD rcv_ms = 30000u;
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rcv_ms,
                       sizeof rcv_ms);
#else
            struct timeval rcv_tv;
            rcv_tv.tv_sec = 30;
            rcv_tv.tv_usec = 0;
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rcv_tv,
                       sizeof rcv_tv);
#endif
        }
        if (is_tcp && g_cfg.realtime) {
            int nd = 1;
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *)&nd,
                       sizeof nd);
        }
        cl = guard_cl_add_part(c, part_id);
        if (!cl) {
            uint32_t lim = g_cfg.max_clients ? g_cfg.max_clients
                                             : GM_MAX_CLIENTS;
            log_msg(LOG_INFO,
                    "[guard] max clients (%u) reached, dropping connection\n",
                    lim);
#ifdef _WIN32
            if (!is_tcp && g_wsp_on) { int err = 0; g_wsp.lpWSPCloseSocket(c, &err); }
            else
#endif
            closesocket(c);
            continue;
        }
        cl->is_vsock = !is_tcp;
        /* Thread per conn so idle clients cannot block other callers. */
        InterlockedIncrement(&conns);
        th = CreateThread(NULL, 0, hthr, (LPVOID)cl, 0, NULL);
        if (th) CloseHandle(th);
        else hthr((LPVOID)cl);
    }
}

typedef struct {
    SOCKET ls;
    uint32_t part_id;
} gm_part_arg_t;

static gm_part_arg_t g_pargs[GM_MAX_PARTS];

static DWORD WINAPI gm_part_thr(LPVOID p) {
    const gm_part_arg_t *a = (const gm_part_arg_t *)p;
    gm_accept_loop(a->ls, a->part_id, 1);
    return 0;
}

static DWORD WINAPI gm_vsock_thr(LPVOID p) {
    tl_vsock = 1;
    gm_accept_loop((SOCKET)(uintptr_t)p, 0, 0);
    return 0;
}

int main(int argc, char **argv)
{
    WSADATA wd;
    SOCKET ls = INVALID_SOCKET, vls = INVALID_SOCKET;
    HANDLE vth = NULL;
    HANDLE pths[GM_MAX_PARTS];
    gm_part_t parts[GM_MAX_PARTS];
    unsigned part_n = 0, pth_n = 0, i;
    unsigned port, vport;
    const char *bindip;
    int vsock_on;

    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX |
                 SEM_NOOPENFILEERRORBOX);
    if (guard_load_cfg(argc, argv) != 0)
        return 1;
    port = gm_arg_port(argc, argv);
    bindip = gm_arg_bind(argc, argv);
    vsock_on = gm_arg_vsock(argc, argv);
    vport = gm_arg_vport(argc, argv, port);

    memset(pths, 0, sizeof pths);
    memset(parts, 0, sizeof parts);
    log_init(argc, argv);
    mon_init(argc, argv);
    sched_init(argc, argv);
    mod_cache_init(argc, argv);
    mod_cache_set_ops(gm_mc_unload_mod, gm_mc_unload_lib, gm_mc_ctx_free);
    guard_init(argc, argv, opname);
    if (gm_load_allow_ip(argc, argv) != 0) {
        guard_fini();
        return 1;
    }
    gm_self_harden(argc, argv);
    if (WSAStartup(MAKEWORD(2, 2), &wd)) {
        fprintf(stderr, "WSAStartup failed\n");
        guard_fini();
        return 1;
    }
    part_n = guard_get_parts(parts, GM_MAX_PARTS);
    if (part_n == 0) {
        if (port == 0 || !bindip || !bindip[0]) {
            log_msg(LOG_INFO, "[server] port/bind unset: TCP listener disabled\n");
        } else {
            ls = gm_tcp_listen(bindip, port);
            if (ls == INVALID_SOCKET) {
                guard_fini();
                WSACleanup();
                return 1;
            }
            g_ls = ls;
        }
    } else {
        for (i = 0; i < part_n; i++) {
            parts[i].ls = gm_tcp_listen(bindip, parts[i].port);
            if (parts[i].ls == INVALID_SOCKET) {
                guard_stop_parts();
                guard_fini();
                WSACleanup();
                return 1;
            }
            guard_part_set_ls(parts[i].id, parts[i].ls);
        }
        g_ls = parts[0].ls;
    }
    if (vsock_on) {
        vls = gm_vsock_listen(vport);
        if (vls != INVALID_SOCKET) g_vls = vls;
    }
    SetConsoleCtrlHandler(gm_ctrl_handler, TRUE);
    if (!getenv("CUDA_CACHE_MAXSIZE")) {
        /* Persist driver JIT across restarts to avoid re-JIT overhead. */
        SetEnvironmentVariableA("CUDA_CACHE_MAXSIZE", "1073741824");
        log_msg(LOG_VERBOSE, "jit-cache: CUDA_CACHE_MAXSIZE=1G (was unset)\n");
    }
    cu_load();
    if (cu_avail && p_cuInit) {
        p_cuInit(0);
        if (p_cuDevicePrimaryCtxRetain) {
            void *wctx = NULL;
            if (p_cuDevicePrimaryCtxRetain(&wctx, 0) == 0 && p_cuCtxSetCurrent)
                p_cuCtxSetCurrent(NULL);
        }
    }
    gpu_enum_init();
    if (cu_avail && p_cuDeviceGetCount) {
        int n_cu = 0, ci;
        if (p_cuDeviceGetCount(&n_cu) == 0 && n_cu > 0) {
            for (ci = 0; ci < n_cu && ci < (int)GM_MAX_DEVS; ci++) {
                CUdevice cdev = 0;
                uint8_t luid[8] = {0};
                unsigned int nmask = 0;
                char cname[128] = {0};
                if (p_cuDeviceGet && p_cuDeviceGet(&cdev, ci) != 0) cdev = ci;
                if (p_cuDeviceGetLuid) p_cuDeviceGetLuid((char *)luid, &nmask, cdev);
                if (p_cuDeviceGetName) p_cuDeviceGetName(cname, (int)sizeof cname, cdev);
                gpu_enum_bind_cuda(ci, luid, cname);
            }
        }
    }
    {
        gm_banner_t b;
        char dname[128];
        int cver = 0;
        memset(&b, 0, sizeof(b));
        memset(dname, 0, sizeof(dname));
        b.version = HOST_VERSION;
        b.bindip = bindip;
        b.port = part_n ? parts[0].port : port;
        b.cu_avail = cu_avail;
        if (cu_avail) {
            if (p_cuDeviceGetName &&
                p_cuDeviceGetName(dname, (int)sizeof(dname), 0) == 0) {
                b.dev_name = dname;
            }
            {
                gm_mon_snap_t ms0;
                mon_get_snap(&ms0);
                if (ms0.avail && ms0.valid && ms0.vram_total > 0) {
                    b.vram_total = ms0.vram_total;
                    b.vram_free = (ms0.vram_total > ms0.vram_used)
                        ? (ms0.vram_total - ms0.vram_used) : 0;
                }
            }
            if (p_cuDriverGetVersion) p_cuDriverGetVersion(&cver);
            b.cuda_ver = cver;
        }
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
        if (part_n > 0) {
            unsigned d_idx;
            unsigned gn = gpu_enum_count();
            for (d_idx = 0; d_idx < GM_MAX_DEVS; d_idx++) {
                uint64_t tvram = 0;
                if (d_idx < gn) {
                    const gm_gpu_info_t *gi = gpu_enum_get((int)d_idx);
                    if (gi && gi->vram_total > 0) tvram = gi->vram_total;
                }
                if (tvram == 0 && d_idx == 0) tvram = b.vram_total;
                if (tvram == 0) {
                    gm_mon_snap_t ms;
                    mon_get_snap_dev((int)d_idx, &ms);
                    if (ms.avail && ms.valid && ms.vram_total > 0)
                        tvram = ms.vram_total;
                }
                guard_part_set_vram_dev((int)d_idx, tvram);
            }
            part_n = guard_get_parts(parts, GM_MAX_PARTS);
        }
        ver_probe(cu_avail, cver, (void *)cu_h, p_cuLaunchKernelEx != 0,
                  p_cuLibraryLoadData != 0, p_cuCtxCreate_v2 != 0);
        log_banner(&b);
        {
            unsigned gi, gn = gpu_enum_count();
            for (gi = 0; gi < gn; gi++) {
                const gm_gpu_info_t *g = gpu_enum_get((int)gi);
                if (!g) continue;
                hlog("gpu[%u]: [%s] %s  vram=%.0f MiB  cuda=%d  vk=%d\n",
                     gi, gpu_enum_vendor_str(g->vendor_id), g->name,
                     (double)g->vram_total / 1048576.0, g->cuda_idx, g->vk_idx);
            }
        }
        for (i = 0; i < part_n; i++) {
            hlog("part #%u: gpu=%d port=%u vram=%.1f MiB (%u%%) weight=%u\n",
                 parts[i].id, parts[i].gpu, parts[i].port,
                 (double)parts[i].vram_bytes / 1048576.0,
                 parts[i].vram_pct, parts[i].weight);
        }
    }
    llm_sup_init(argc, argv);
#ifdef NVFWD_PROFILE
    prof_init(argc, argv);
    prof_set_pfns((void *)p_cuProfilerStart, (void *)p_cuProfilerStop);
#endif
    guard_con_start(&g_stop, gm_drop_client);
    if (vls != INVALID_SOCKET) {
        vth = CreateThread(NULL, 0, gm_vsock_thr, (LPVOID)(uintptr_t)vls, 0,
                           NULL);
        if (!vth) {
            hlog("vsock: accept thread failed; TCP only\n");
            gm_stop_ls(&g_vls);
        }
    }
    if (part_n > 0) {
        for (i = 1; i < part_n; i++) {
            HANDLE th;
            g_pargs[i].ls = parts[i].ls;
            g_pargs[i].part_id = parts[i].id;
            th = CreateThread(NULL, 0, gm_part_thr, &g_pargs[i], 0, NULL);
            if (th) pths[pth_n++] = th;
            else hlog("part #%u: accept thread failed\n", parts[i].id);
        }
        gm_accept_loop(parts[0].ls, parts[0].id, 1);
    } else if (ls != INVALID_SOCKET) {
        gm_accept_loop(ls, 0, 1);
    } else {
        while (!g_stop) Sleep(500);
    }
    gm_stop_ls(&g_ls);
    gm_stop_ls(&g_vls);
    guard_stop_parts();
    if (vth) {
        WaitForSingleObject(vth, 2000);
        CloseHandle(vth);
    }
    for (i = 0; i < pth_n; i++) {
        WaitForSingleObject(pths[i], 2000);
        CloseHandle(pths[i]);
    }
    guard_con_stop();
    guard_cl_drop_all();
    {
        int t;
        for (t = 0; t < 40 && conns > 0; t++) Sleep(50);
        hlog("shutdown: drained conns=%d\n", (int)conns);
    }
    {
        llm_sup_fini();
        gm_drop_maps();
        mod_cache_fini();
        guard_fini();
        sched_fini();
        mon_fini();
        log_fini();
        WSACleanup();
    }
    InterlockedExchange(&g_done, 1);
    return 0;
}
