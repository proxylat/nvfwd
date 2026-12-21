#include "log.h"
#include "guard.h"
#include "mod_cache.h"
#include "mon.h"
#include "sched.h"
#include "ver.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include "host_posix.h"
#endif

#define LOGRING_SZ (64u * 1024u)
#define STAT_PERIOD_MS 5000.0
#define STAT_PERIOD_OPS 500u
#define OP_RATE_MS 100.0

static CRITICAL_SECTION g_log_cs;
static INIT_ONCE g_log_once = INIT_ONCE_STATIC_INIT;
static int g_lvl = LOG_INFO;
static char g_ring[LOGRING_SZ];
static uint32_t g_ring_n = 0;

static LARGE_INTEGER g_qpf;
static uint64_t g_total_ops = 0;
static double g_sum_ms = 0.0;
static double g_max_ms = 0.0;
static uint64_t g_last_stat_ops = 0;
static double g_last_stat_ms = 0.0;
static double g_last_op_ms = 0.0;

static BOOL CALLBACK log_cs_cb(PINIT_ONCE o, PVOID p, PVOID *c)
{
    (void)o;
    (void)p;
    (void)c;
    InitializeCriticalSection(&g_log_cs);
    QueryPerformanceFrequency(&g_qpf);
    return TRUE;
}

static void log_ensure_cs(void)
{
    InitOnceExecuteOnce(&g_log_once, log_cs_cb, NULL, NULL);
}

static double log_now_ms(void)
{
    LARGE_INTEGER now;
    if (g_qpf.QuadPart <= 0) return 0.0;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)g_qpf.QuadPart;
}

static int parse_lvl(const char *s, int *out)
{
    char buf[16];
    size_t i;
    if (!s || !*s) return -1;
    for (i = 0; i + 1 < sizeof(buf) && s[i]; i++) {
        char ch = s[i];
        if (ch >= 'A' && ch <= 'Z') ch = (char)(ch + ('a' - 'A'));
        buf[i] = ch;
    }
    if (s[i] != '\0') return -1;
    buf[i] = '\0';
    if (strcmp(buf, "err") == 0 || strcmp(buf, "error") == 0) {
        *out = LOG_ERR;
        return 0;
    }
    if (strcmp(buf, "info") == 0) {
        *out = LOG_INFO;
        return 0;
    }
    if (strcmp(buf, "verbose") == 0) {
        *out = LOG_VERBOSE;
        return 0;
    }
    if (strcmp(buf, "debug") == 0) {
        *out = LOG_DEBUG;
        return 0;
    }
    return -1;
}

static int g_def_lvl = LOG_INFO;

int log_set_def(const char *s)
{
    int lvl = LOG_INFO;
    if (parse_lvl(s, &lvl) != 0) return -1;
    g_def_lvl = lvl;
    return 0;
}

void log_init(int argc, char **argv)
{
    const char *env;
    int i;
    int lvl = g_def_lvl;

    log_ensure_cs();
    env = getenv("NVFWD_LOG");
    if (env && *env) {
        if (parse_lvl(env, &lvl) != 0) {
            fprintf(stderr, "log: invalid NVFWD_LOG=%s, using info\n", env);
        }
    }
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--verbose") == 0 || strcmp(argv[i], "-v") == 0) {
            if (lvl < LOG_VERBOSE) lvl = LOG_VERBOSE;
        } else if (strcmp(argv[i], "--debug") == 0 || strcmp(argv[i], "-d") == 0) {
            lvl = LOG_DEBUG;
        } else if (strncmp(argv[i], "--log=", 6) == 0) {
            if (parse_lvl(argv[i] + 6, &lvl) != 0) {
                fprintf(stderr, "log: invalid %s, keeping %s\n",
                        argv[i], log_level_name(lvl));
            }
        }
    }
    EnterCriticalSection(&g_log_cs);
    g_lvl = lvl;
    g_last_stat_ms = log_now_ms();
    g_last_op_ms = g_last_stat_ms;
    LeaveCriticalSection(&g_log_cs);
}

void log_fini(void)
{
    /* Lock persists through process teardown so late worker logs never fault. */
}

int log_level(void)
{
    return g_lvl;
}

const char *log_level_name(int lvl)
{
    if (lvl <= LOG_ERR) return "err";
    if (lvl == LOG_INFO) return "info";
    if (lvl == LOG_VERBOSE) return "verbose";
    return "debug";
}

static void log_ring_append(const char *txt, int n)
{
    if (n <= 0) return;
    if ((uint32_t)n >= LOGRING_SZ) {
        txt += (uint32_t)n - LOGRING_SZ;
        n = (int)LOGRING_SZ;
        g_ring_n = 0;
    }
    if (g_ring_n + (uint32_t)n > LOGRING_SZ) {
        memmove(g_ring, g_ring + LOGRING_SZ / 2, LOGRING_SZ / 2);
        g_ring_n = LOGRING_SZ / 2;
    }
    memcpy(g_ring + g_ring_n, txt, (uint32_t)n);
    g_ring_n += (uint32_t)n;
}

static void log_emit_locked(int lvl, const char *fmt, va_list ap)
{
    char tmp[1024];
    int n;
    n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    if (n <= 0) return;
    if ((uint32_t)n >= sizeof(tmp)) n = (int)sizeof(tmp) - 1;
    log_ring_append(tmp, n);
    if (lvl <= g_lvl) {
        FILE *out = (lvl <= LOG_ERR) ? stderr : stdout;
        fwrite(tmp, 1, (size_t)n, out);
        fflush(out);
    }
}

static void log_put_locked(int lvl, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    log_emit_locked(lvl, fmt, ap);
    va_end(ap);
}

void log_vmsg(int lvl, const char *fmt, va_list ap)
{
    log_ensure_cs();
    EnterCriticalSection(&g_log_cs);
    log_emit_locked(lvl, fmt, ap);
    LeaveCriticalSection(&g_log_cs);
}

void log_msg(int lvl, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    log_vmsg(lvl, fmt, ap);
    va_end(ap);
}

static char *log_strip_paths(const char *src, uint32_t n, uint32_t *out_n)
{
    char *dst = (char *)malloc((size_t)n * 2u + 8u);
    uint32_t i = 0, o = 0;
    if (!dst) {
        *out_n = 0;
        return NULL;
    }
    while (i < n) {
        int drv = (i + 2 < n && isalpha((unsigned char)src[i]) &&
                   src[i + 1] == ':' &&
                   (src[i + 2] == '\\' || src[i + 2] == '/'));
        int unc = (i + 1 < n && src[i] == '\\' && src[i + 1] == '\\');
        if (drv || unc) {
            memcpy(dst + o, "[path]", 7);
            o += 6;
            while (i < n && src[i] != ' ' && src[i] != '\t' &&
                   src[i] != '\r' && src[i] != '\n' &&
                   src[i] != '"' && src[i] != '\'' &&
                   src[i] != ')' && src[i] != ']') {
                i++;
            }
            continue;
        }
        dst[o++] = src[i++];
    }
    *out_n = o;
    return dst;
}

char *log_ring_snap(uint32_t *len_out)
{
    char *raw = NULL;
    char *clean = NULL;
    uint32_t n = 0;
    log_ensure_cs();
    EnterCriticalSection(&g_log_cs);
    n = g_ring_n;
    if (n > 0) {
        raw = (char *)malloc(n);
        if (raw) memcpy(raw, g_ring, n);
        else n = 0;
    }
    LeaveCriticalSection(&g_log_cs);
    if (raw && n > 0) clean = log_strip_paths(raw, n, len_out);
    else *len_out = 0;
    free(raw);
    return clean;
}

static const char *fmt_drv_model(int32_t m)
{
    if (m == 0) return "WDDM";
    if (m == 1) return "TCC";
    if (m == 2) return "MCDM";
    return "n/a";
}

static const char *fmt_cmode(int32_t m)
{
    if (m == 0) return "Default";
    if (m == 1) return "ExclThread";
    if (m == 2) return "Prohibited";
    if (m == 3) return "ExclProc";
    return "n/a";
}

static const char *fmt_flag(int32_t v, const char *on_s, const char *off_s)
{
    if (v == 1) return on_s;
    if (v == 0) return off_s;
    return "n/a";
}

static void fmt_pstate(int32_t ps, char *buf, size_t cap)
{
    if (ps >= 0 && ps <= 99) snprintf(buf, cap, "P%d", (int)ps);
    else snprintf(buf, cap, "n/a");
}

static void fmt_power(uint32_t mw, uint32_t cap_mw, char *buf, size_t cap)
{
    if (mw > 0 && cap_mw > 0) {
        snprintf(buf, cap, "%uW/%uW",
                 (unsigned)((mw + 500u) / 1000u),
                 (unsigned)((cap_mw + 500u) / 1000u));
    } else if (mw > 0) {
        snprintf(buf, cap, "%uW/n/a", (unsigned)((mw + 500u) / 1000u));
    } else {
        snprintf(buf, cap, "n/a");
    }
}

#ifndef _WIN32
static void log_detect_installed(char *out, size_t cap) {
    snprintf(out, cap, "linux");
}
#else
static int has_exe(const char *name) {
    char buf[MAX_PATH];
    return SearchPathA(NULL, name, NULL, MAX_PATH, buf, NULL) > 0;
}

static int has_dir_or_file(const char *p) {
    return GetFileAttributesA(p) != INVALID_FILE_ATTRIBUTES;
}

static void log_detect_installed(char *out, size_t cap) {
    char p[512], py[MAX_PATH];
    int first = 1;
    size_t pos = 0;
    const char *items[10];
    int n = 0, i;

    if (has_exe("python.exe")) {
        /* Check for PyTorch in Python's Lib\site-packages\torch */
        if (SearchPathA(NULL, "python.exe", NULL, MAX_PATH, py, NULL) > 0) {
            char *sl = strrchr(py, '\\');
            if (sl) {
                *sl = '\0';
                snprintf(p, sizeof p, "%s\\Lib\\site-packages\\torch", py);
                if (has_dir_or_file(p)) items[n++] = "PyTorch";
            }
        }
        items[n++] = "Python";
    }
    if (has_exe("ollama.exe")) {
        items[n++] = "Ollama";
    } else if (GetEnvironmentVariableA("LOCALAPPDATA", py, sizeof py) > 0) {
        char ol[512];
        snprintf(ol, sizeof ol, "%s\\Programs\\Ollama\\ollama.exe", py);
        if (has_dir_or_file(ol)) items[n++] = "Ollama";
    }
    if (has_exe("llama-server.exe") || has_dir_or_file("llama-server.exe"))
        items[n++] = "llama.cpp";
    if (GetEnvironmentVariableA("CUDA_PATH", p, sizeof p) > 0 || has_exe("nvcc.exe"))
        items[n++] = "CUDA Toolkit";
    if (has_exe("cudnn64_9.dll") || has_exe("cudnn64_8.dll"))
        items[n++] = "cuDNN";
    if (has_exe("ncu.exe") || has_exe("ncu.bat"))
        items[n++] = "Ncu";
    if (has_exe("nsys.exe"))
        items[n++] = "Nsys";
    if (has_exe("vulkan-1.dll"))
        items[n++] = "Vulkan";
    if (has_exe("nvinfer_10.dll") || has_exe("nvinfer.dll"))
        items[n++] = "TensorRT";

    out[0] = '\0';
    for (i = 0; i < n && pos + 2 < cap; i++) {
        int w = snprintf(out + pos, cap - pos, "%s%s", first ? "" : ", ", items[i]);
        if (w > 0) pos += (size_t)w;
        first = 0;
    }
}

#endif

void log_banner(const gm_banner_t *b)
{
    const char *bind = (b && b->bindip && b->bindip[0]) ? b->bindip : "0.0.0.0";
    const char *ver = (b && b->version) ? b->version : "1.0";
    const char *dname = (b && b->dev_name && b->dev_name[0]) ? b->dev_name : "unknown";
    unsigned port = b ? b->port : 0;
    gm_mon_snap_t ms;
    gm_ver_caps_t vc;
    gm_mod_cache_stat_t mc;
    char mbuf[32], pbuf[32];

    mon_get_snap(&ms);
    ver_get_caps(&vc);
    mod_cache_get_stats(&mc);
    if (g_mon_cfg.max_vram > 0) {
        snprintf(mbuf, sizeof(mbuf), "%.0fM",
                 (double)g_mon_cfg.max_vram / 1048576.0);
    } else {
        snprintf(mbuf, sizeof(mbuf), "unlim");
    }
    if (g_sched_cfg.part_vram > 0) {
        snprintf(pbuf, sizeof(pbuf), "%.0fM",
                 (double)g_sched_cfg.part_vram / 1048576.0);
    } else {
        snprintf(pbuf, sizeof(pbuf), "max_total");
    }

    log_ensure_cs();
    EnterCriticalSection(&g_log_cs);
    log_put_locked(LOG_INFO,
        "------------------------------------------------------------\n");
    if (port == 0 || !b || !b->bindip || !b->bindip[0]) {
        log_put_locked(LOG_INFO,
            "nvfwd_host %-5s  listen=disabled  log=%s  unsafe_ops=%s\n",
            ver, log_level_name(g_lvl), g_cfg.unsafe_ops ? "on" : "off");
    } else {
        log_put_locked(LOG_INFO,
            "nvfwd_host %-5s  listen=%s:%u  log=%s  unsafe_ops=%s\n",
            ver, bind, port, log_level_name(g_lvl),
            g_cfg.unsafe_ops ? "on" : "off");
    }
    if (b && b->cu_avail) {
        double tot_m = (double)b->vram_total / 1048576.0;
        double free_m = (double)b->vram_free / 1048576.0;
        const char *shown = g_cfg.gpu_fakename[0]
            ? g_cfg.gpu_fakename
            : (g_cfg.mask_info ? "CUDA GPU" : dname);
        log_put_locked(LOG_INFO,
            "  device  : %s  vram=%.0f/%.0f MiB (free/total)\n",
            shown, free_m, tot_m);
    } else {
        log_put_locked(LOG_INFO,
            "  device  : unavailable (CUDA ops return 801)\n");
    }
    if (ms.avail) {
        char psbuf[16], pwbuf[32], tbuf[16], ubuf[16], ebuf[24];
        fmt_pstate(ms.pstate, psbuf, sizeof(psbuf));
        fmt_power(ms.power_mw, ms.power_cap_mw, pwbuf, sizeof(pwbuf));
        if (ms.valid) {
            snprintf(tbuf, sizeof(tbuf), "%uC", ms.temp_c);
            snprintf(ubuf, sizeof(ubuf), "%u%%", ms.gpu_util);
        } else {
            snprintf(tbuf, sizeof(tbuf), "n/a");
            snprintf(ubuf, sizeof(ubuf), "n/a");
        }
        if (ms.ecc_uncorr >= 0) {
            snprintf(ebuf, sizeof(ebuf), "%lld", (long long)ms.ecc_uncorr);
        } else {
            snprintf(ebuf, sizeof(ebuf), "n/a");
        }
        log_put_locked(LOG_INFO,
            "  smi     : drv=%s  model=%s  bus=%s  persist=%s\n",
            g_cfg.mask_info ? "masked" : (ms.drv_ver[0] ? ms.drv_ver : "n/a"),
            fmt_drv_model(ms.drv_model),
            g_cfg.mask_info ? "0000:00:00.0" : (ms.pci_bus[0] ? ms.pci_bus : "n/a"),
            fmt_flag(ms.persist_mode, "On", "Off"));
        log_put_locked(LOG_INFO,
            "  smi_rt  : temp=%s  perf=%s  pwr=%s  util=%s  cmode=%s  mig=%s  ecc=%s\n",
            tbuf, psbuf, pwbuf, ubuf,
            fmt_cmode(ms.compute_mode),
            fmt_flag(ms.mig_mode, "On", "Off"),
            ebuf);
    } else {
        log_put_locked(LOG_INFO, "  smi     : unavailable\n");
    }
    log_put_locked(LOG_INFO,
        "  limits  : alloc=%.0fM  total=%.0fM  ptx=%.0fM  grid=%u  block=%u\n",
        (double)g_cfg.max_alloc / 1048576.0,
        (double)g_cfg.max_total / 1048576.0,
        (double)g_cfg.max_ptx / 1048576.0,
        g_cfg.max_grid, g_cfg.max_block);
    log_put_locked(LOG_INFO,
        "  mon     : nvml=%s  max_temp=%uC  max_util=%u%%  max_vram=%s  max_allocs=%u\n",
        ms.avail ? "ready" : "off",
        g_mon_cfg.max_temp, g_mon_cfg.max_gpu_util, mbuf, g_mon_cfg.max_allocs);
    log_put_locked(LOG_INFO,
        "  sched   : slice=%ums  idle=%ums  part_vram=%s  weight=%u\n",
        g_sched_cfg.slice_ms, g_sched_cfg.idle_ms, pbuf,
        g_sched_cfg.part_weight);
    log_put_locked(LOG_INFO,
        "  ver     : cuda_drv=%d launch_ex=%d lib_load=%d ctx_v2=%d ctx_v3=%d wire_v=%u\n",
        vc.drv_ver, vc.has_launch_ex, vc.has_lib_load,
        vc.has_ctx_v2, vc.has_ctx_v3, vc.wire_ver);
    log_put_locked(LOG_INFO,
        "  modcache: max=%u entries=%u\n",
        mc.max_entries, mc.entries);
    if (!g_cfg.mask_info) {
        char inst[256];
        log_detect_installed(inst, sizeof inst);
        if (inst[0])
            log_put_locked(LOG_INFO, "  installed: %s\n", inst);
    }
    if (ms.avail) {
        gm_mon_proc_t procs[16];
        unsigned pn = mon_list_procs(procs, 16), pi;
        if (pn == 0) {
            log_put_locked(LOG_INFO, "  procs   : none\n");
        } else {
            for (pi = 0; pi < pn; pi++) {
                char vbuf[32];
                if (procs[pi].vram_bytes == ~(uint64_t)0)
                    snprintf(vbuf, sizeof vbuf, "n/a");
                else
                    snprintf(vbuf, sizeof vbuf, "%.1f MiB",
                             (double)procs[pi].vram_bytes / 1048576.0);
                log_put_locked(LOG_INFO, "  proc    : pid=%u  vram=%s  %s\n",
                    procs[pi].pid, vbuf,
                    g_cfg.mask_info ? "masked" : procs[pi].name);
            }
        }
    }
    log_put_locked(LOG_INFO,
        "------------------------------------------------------------\n");
    LeaveCriticalSection(&g_log_cs);
}

void log_stats(void)
{
    gm_cl_stat_t cls[GM_MAX_CLIENTS];
    gm_part_t parts[GM_MAX_PARTS];
    gm_mon_snap_t ms;
    gm_sched_snap_t ss;
    gm_mod_cache_stat_t mc;
    unsigned n, pn, i;
    double avg_ms;
    double quota_m = (double)sched_vram_limit() / 1048576.0;

    /* Copy client, partition, monitor, and scheduler snapshots before taking log_cs. */
    n = guard_get_stats(cls, GM_MAX_CLIENTS);
    pn = guard_get_parts(parts, GM_MAX_PARTS);
    mon_get_snap(&ms);
    sched_get_snap(&ss);
    mod_cache_get_stats(&mc);

    log_ensure_cs();
    EnterCriticalSection(&g_log_cs);
    avg_ms = g_total_ops ? (g_sum_ms / (double)g_total_ops) : 0.0;
    log_put_locked(LOG_INFO,
        "[stats] clients=%u  total_ops=%llu  avg=%.2f ms  max=%.2f ms  part_quota=%.1f MiB\n",
        n, (unsigned long long)g_total_ops, avg_ms, g_max_ms, quota_m);
    log_put_locked(LOG_INFO,
        "[sched] gpu=%s  queue=%u  owner=#%u  turns=%llu\n",
        ss.busy ? "BUSY" : "IDLE", ss.queue_depth, ss.owner_id,
        (unsigned long long)ss.total_turns);
    if (pn > 0) {
        for (i = 0; i < pn; i++) {
            log_put_locked(LOG_INFO,
                "[part]  #%u  port=%u  vram=%.1f/%.1f MiB (%u%%)  weight=%u\n",
                parts[i].id, parts[i].port,
                (double)parts[i].bytes_used / 1048576.0,
                (double)parts[i].vram_bytes / 1048576.0,
                parts[i].vram_pct, parts[i].weight);
        }
    }
    if (ms.avail && ms.valid) {
        char psbuf[16], pwbuf[32];
        fmt_pstate(ms.pstate, psbuf, sizeof(psbuf));
        fmt_power(ms.power_mw, ms.power_cap_mw, pwbuf, sizeof(pwbuf));
        log_put_locked(LOG_INFO,
            "[mon]   temp=%uC  perf=%s  pwr=%s  gpu_util=%u%%  nvml_vram=%.1f/%.1f MiB\n",
            ms.temp_c, psbuf, pwbuf, ms.gpu_util,
            (double)ms.vram_used / 1048576.0,
            (double)ms.vram_total / 1048576.0);
    }
    log_put_locked(LOG_INFO,
        "[cache] entries=%u/%u  hits=%llu  misses=%llu\n",
        mc.entries, mc.max_entries,
        (unsigned long long)mc.hits, (unsigned long long)mc.misses);
    if (n == 0) {
        log_put_locked(LOG_INFO, "  (no active clients)\n");
    } else {
        log_put_locked(LOG_INFO,
            "  cid  state    vram_used / quota          ops    slice_ms  ctx\n");
        for (i = 0; i < n; i++) {
            double used_m = (double)cls[i].bytes_used / 1048576.0;
            const char *st = cls[i].dropped ? "dropped" : "active";
            log_put_locked(LOG_INFO,
                "  %3u  %-7s  %7.1f / %7.1f MiB  %9llu  %9.2f  %p\n",
                cls[i].id, st, used_m, quota_m,
                (unsigned long long)cls[i].op_seq, cls[i].slice_used_ms,
                cls[i].ctx);
        }
    }
    LeaveCriticalSection(&g_log_cs);
}

void log_procs(void)
{
    gm_mon_proc_t procs[64];
    unsigned n, i;
    gm_mon_snap_t ms;

    mon_get_snap(&ms);
    log_ensure_cs();
    if (!ms.avail) {
        log_msg(LOG_INFO, "[procs] nvml unavailable\n");
        return;
    }
    n = mon_list_procs(procs, 64);
    EnterCriticalSection(&g_log_cs);
    log_put_locked(LOG_INFO, "[procs] active=%u\n", n);
    if (n == 0) {
        log_put_locked(LOG_INFO, "  (no active GPU processes)\n");
    } else {
        log_put_locked(LOG_INFO,
            "  PID     Name                            Type  GPU%%  VRAM MiB\n");
        for (i = 0; i < n; i++) {
            char vbuf[24];
            if (procs[i].vram_bytes == UINT64_MAX) {
                snprintf(vbuf, sizeof(vbuf), "n/a");
            } else {
                snprintf(vbuf, sizeof(vbuf), "%.1f",
                         (double)procs[i].vram_bytes / 1048576.0);
            }
            log_put_locked(LOG_INFO,
                "  %-6u  %-30.30s  %c     %3u%%  %s\n",
                procs[i].pid, procs[i].name, procs[i].type,
                procs[i].gpu_pct, vbuf);
        }
    }
    LeaveCriticalSection(&g_log_cs);
}

void log_op_done(uint32_t cid, const char *name, uint32_t op, int32_t st,
                 double ms)
{
    int want_stats = 0;
    double now;
    uint64_t d_ops;

    log_ensure_cs();
    EnterCriticalSection(&g_log_cs);
    now = log_now_ms();
    g_total_ops++;
    g_sum_ms += ms;
    if (ms > g_max_ms) g_max_ms = ms;

    if (g_lvl >= LOG_VERBOSE) {
        if (g_lvl >= LOG_DEBUG || st != 0 || (now - g_last_op_ms) >= OP_RATE_MS) {
            log_put_locked(LOG_VERBOSE, "[op] %s(%u) cid=%u st=%d %.2f ms\n",
                           name ? name : "OP", op, cid, st, ms);
            g_last_op_ms = now;
        }
    }

    d_ops = g_total_ops - g_last_stat_ops;
    if (d_ops > 0 &&
        ((now - g_last_stat_ms) >= STAT_PERIOD_MS || d_ops >= STAT_PERIOD_OPS)) {
        want_stats = 1;
        g_last_stat_ops = g_total_ops;
        g_last_stat_ms = now;
    }
    LeaveCriticalSection(&g_log_cs);

    if (want_stats) log_stats();
}
