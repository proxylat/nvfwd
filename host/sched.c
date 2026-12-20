#include "sched.h"
#include "log.h"
#include "mon.h"
#include "../proto/nvfwd.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

gm_sched_cfg_t g_sched_cfg = {
    20u,
    2u,
    0ULL,
    50u
};

typedef struct {
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv;
    uint32_t q_ids[GM_MAX_CLIENTS];
    uint32_t q_head;
    uint32_t q_len;
    uint32_t owner_id;
    double owner_used_ms;
    uint32_t active_exec;
    double last_busy_ms;
    uint64_t total_turns;
} gm_sched_dev_t;

static gm_sched_dev_t g_sdevs[GM_MAX_DEVS];
static int g_sc_init = 0;
static LARGE_INTEGER g_sc_qpf;

static gm_sched_dev_t *sc_dev_for(const gm_client_t *cl, int *dev_idx_out)
{
    int idx = (cl && cl->dev_idx >= 0 && (unsigned)cl->dev_idx < GM_MAX_DEVS)
        ? cl->dev_idx : 0;
    if (dev_idx_out) *dev_idx_out = idx;
    return &g_sdevs[idx];
}

static double sc_now_ms(void)
{
    LARGE_INTEGER now;
    if (g_sc_qpf.QuadPart <= 0) return 0.0;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)g_sc_qpf.QuadPart;
}

static int sc_parse_u64(const char *s, uint64_t *out)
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

static int sc_parse_u32(const char *s, uint32_t *out)
{
    uint64_t v = 0;
    if (sc_parse_u64(s, &v) != 0 || v > UINT32_MAX) return -1;
    *out = (uint32_t)v;
    return 0;
}

static void sc_env_u64(const char *name, uint64_t *dst)
{
    const char *v = getenv(name);
    uint64_t x = 0;
    if (!v || !*v) return;
    if (sc_parse_u64(v, &x) == 0) *dst = x;
    else log_msg(LOG_ERR, "sched: invalid %s=%s, using default\n", name, v);
}

static void sc_env_u32(const char *name, uint32_t *dst, uint32_t lo, uint32_t hi)
{
    const char *v = getenv(name);
    uint32_t x = 0;
    if (!v || !*v) return;
    if (sc_parse_u32(v, &x) == 0 && x >= lo && x <= hi) *dst = x;
    else log_msg(LOG_ERR, "sched: invalid %s=%s, using default\n", name, v);
}

static const char *sc_arg(int argc, char **argv, int *idx, const char *flag)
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

void sched_init(int argc, char **argv)
{
    int i;
    unsigned d;
    if (!g_sc_init) {
        for (d = 0; d < GM_MAX_DEVS; d++) {
            InitializeCriticalSection(&g_sdevs[d].cs);
            InitializeConditionVariable(&g_sdevs[d].cv);
        }
        QueryPerformanceFrequency(&g_sc_qpf);
        g_sc_init = 1;
    }
    sc_env_u32("GM_SCHED_SLICE_MS", &g_sched_cfg.slice_ms, 0u, 60000u);
    sc_env_u32("GM_SCHED_IDLE_MS", &g_sched_cfg.idle_ms, 0u, 60000u);
    sc_env_u64("GM_PART_VRAM", &g_sched_cfg.part_vram);
    sc_env_u32("GM_PART_WEIGHT", &g_sched_cfg.part_weight, 1u, 100u);

    for (i = 1; i < argc; i++) {
        const char *val;
        uint32_t u32;
        uint64_t u64;
        if ((val = sc_arg(argc, argv, &i, "--sched-slice-ms")) != NULL) {
            if (sc_parse_u32(val, &u32) == 0 && u32 <= 60000u)
                g_sched_cfg.slice_ms = u32;
            else
                log_msg(LOG_ERR, "sched: invalid --sched-slice-ms=%s\n", val);
        } else if ((val = sc_arg(argc, argv, &i, "--sched-idle-ms")) != NULL) {
            if (sc_parse_u32(val, &u32) == 0 && u32 <= 60000u)
                g_sched_cfg.idle_ms = u32;
            else
                log_msg(LOG_ERR, "sched: invalid --sched-idle-ms=%s\n", val);
        } else if ((val = sc_arg(argc, argv, &i, "--part-vram")) != NULL) {
            if (sc_parse_u64(val, &u64) == 0)
                g_sched_cfg.part_vram = u64;
            else
                log_msg(LOG_ERR, "sched: invalid --part-vram=%s\n", val);
        } else if ((val = sc_arg(argc, argv, &i, "--part-weight")) != NULL) {
            if (sc_parse_u32(val, &u32) == 0 && u32 >= 1u && u32 <= 100u)
                g_sched_cfg.part_weight = u32;
            else
                log_msg(LOG_ERR, "sched: invalid --part-weight=%s\n", val);
        }
    }
    {
        double now = sc_now_ms();
        for (d = 0; d < GM_MAX_DEVS; d++) {
            g_sdevs[d].q_head = 0;
            g_sdevs[d].q_len = 0;
            g_sdevs[d].owner_id = 0;
            g_sdevs[d].owner_used_ms = 0.0;
            g_sdevs[d].active_exec = 0;
            g_sdevs[d].last_busy_ms = now;
            g_sdevs[d].total_turns = 0;
        }
    }
}

void sched_fini(void)
{
    unsigned d;
    if (!g_sc_init) return;
    for (d = 0; d < GM_MAX_DEVS; d++) {
        EnterCriticalSection(&g_sdevs[d].cs);
        g_sdevs[d].q_len = 0;
        g_sdevs[d].owner_id = 0;
        WakeAllConditionVariable(&g_sdevs[d].cv);
        LeaveCriticalSection(&g_sdevs[d].cs);
        DeleteCriticalSection(&g_sdevs[d].cs);
    }
    g_sc_init = 0;
}

int sched_is_gpu_op(uint32_t op)
{
    switch (op) {
    case GM_OP_MEMCPY_H2D:
    case GM_OP_MEMCPY_D2H:
    case GM_OP_LAUNCH_KERNEL:
    case GM_OP_CTX_SYNCHRONIZE:
    case GM_OP_STREAM_SYNCHRONIZE:
    case GM_OP_EVENT_SYNCHRONIZE:
    case GM_OP_MEMSET_D8_ASYNC:
    case GM_OP_MEMCPY_H2D_ASYNC:
    case GM_OP_MEMCPY_D2H_ASYNC:
    case GM_OP_MEMCPY_2D_D2D_ASYNC:
    case GM_OP_LAUNCH_KERNEL_EX:
    case GM_OP_REPLAY_LAUNCH:
    case GM_OP_GRAPH_LAUNCH:
    case GM_OP_GEMM:
    case GM_OP_LTMATMUL:
    case GM_OP_CUDNN_FWD:
    case GM_OP_CUDNN_BWD_DATA:
    case GM_OP_CUDNN_BWD_FILTER:
    case GM_OP_CUDNN_BN_FWD_TRAIN:
    case GM_OP_CUDNN_BN_FWD_INFER:
    case GM_OP_CUDNN_BN_BWD:
        return 1;
    default:
        return 0;
    }
}

uint64_t sched_vram_limit(void)
{
    if (g_sched_cfg.part_vram > 0) return g_sched_cfg.part_vram;
    return g_cfg.max_total;
}

static int q_contains(const gm_sched_dev_t *sd, uint32_t cid)
{
    uint32_t i;
    for (i = 0; i < sd->q_len; i++) {
        if (sd->q_ids[(sd->q_head + i) % GM_MAX_CLIENTS] == cid) return 1;
    }
    return 0;
}

static void q_push(gm_sched_dev_t *sd, uint32_t cid)
{
    if (sd->q_len >= GM_MAX_CLIENTS || q_contains(sd, cid)) return;
    sd->q_ids[(sd->q_head + sd->q_len) % GM_MAX_CLIENTS] = cid;
    sd->q_len++;
}

static uint32_t q_peek(const gm_sched_dev_t *sd)
{
    if (sd->q_len == 0) return 0;
    return sd->q_ids[sd->q_head];
}

static uint32_t q_pop(gm_sched_dev_t *sd)
{
    uint32_t cid;
    if (sd->q_len == 0) return 0;
    cid = sd->q_ids[sd->q_head];
    sd->q_head = (sd->q_head + 1) % GM_MAX_CLIENTS;
    sd->q_len--;
    return cid;
}

static void q_remove(gm_sched_dev_t *sd, uint32_t cid)
{
    uint32_t i, n = 0;
    uint32_t tmp[GM_MAX_CLIENTS];
    for (i = 0; i < sd->q_len; i++) {
        uint32_t v = sd->q_ids[(sd->q_head + i) % GM_MAX_CLIENTS];
        if (v != cid) tmp[n++] = v;
    }
    sd->q_head = 0;
    sd->q_len = n;
    for (i = 0; i < n; i++) sd->q_ids[i] = tmp[i];
}

static double client_budget_ms(const gm_client_t *cl)
{
    uint32_t w = g_sched_cfg.part_weight;
    double b;
    if (cl && cl->part_weight > 0) w = cl->part_weight;
    else if (cl && cl->sched_weight > 0) w = cl->sched_weight;
    if (g_sched_cfg.slice_ms == 0) return 0.0;
    b = (double)g_sched_cfg.slice_ms * (double)w / 50.0;
    return (b < 0.1) ? 0.1 : b;
}

void sched_enter(gm_client_t *cl)
{
    uint32_t cid;
    double budget;
    int yielded_host = 0;
    int did_idle = 0;
    int dev_idx = 0;
    gm_sched_dev_t *sd;
    if (!g_sc_init || !cl) return;
    cid = cl->id;
    budget = client_budget_ms(cl);
    sd = sc_dev_for(cl, &dev_idx);

    EnterCriticalSection(&sd->cs);
    if (sd->owner_id == 0 && sd->active_exec == 0 && g_cfg.host_yield_util > 0 &&
        mon_get_util_dev(dev_idx) >= g_cfg.host_yield_util) {
        DWORD yms = g_sched_cfg.idle_ms > 0 ? g_sched_cfg.idle_ms : 5u;
        yielded_host = 1;
        LeaveCriticalSection(&sd->cs);
        Sleep(yms);
        EnterCriticalSection(&sd->cs);
    }
    if (!g_cfg.idle_borrow && sd->q_len == 0 && sd->active_exec == 0 &&
        sd->owner_id == cid && g_sched_cfg.slice_ms > 0 &&
        sd->owner_used_ms >= budget) {
        if (g_sched_cfg.idle_ms > 0) {
            did_idle = 1;
            LeaveCriticalSection(&sd->cs);
            Sleep(g_sched_cfg.idle_ms);
            EnterCriticalSection(&sd->cs);
        }
        if (sd->owner_id == cid) sd->owner_used_ms = 0.0;
    }
    /* Fast path: uncontended single-client execution skips waiting. */
    if (sd->q_len == 0 && sd->active_exec == 0 &&
        (sd->owner_id == 0 || sd->owner_id == cid)) {
        if (sd->owner_id != cid) {
            sd->owner_id = cid;
            sd->owner_used_ms = 0.0;
            sd->total_turns++;
        } else if (g_cfg.idle_borrow && g_sched_cfg.slice_ms > 0 &&
                   sd->owner_used_ms >= budget) {
            sd->owner_used_ms = 0.0;
        }
        sd->active_exec++;
        sd->last_busy_ms = sc_now_ms();
        LeaveCriticalSection(&sd->cs);
        return;
    }

    q_push(sd, cid);
    for (;;) {
        double idle_gap;
        int only_me;
        if (cl->dropped) {
            q_remove(sd, cid);
            LeaveCriticalSection(&sd->cs);
            return;
        }
        if (!yielded_host && sd->owner_id == 0 && sd->active_exec == 0 &&
            g_cfg.host_yield_util > 0 &&
            mon_get_util_dev(dev_idx) >= g_cfg.host_yield_util) {
            DWORD yms = g_sched_cfg.idle_ms > 0 ? g_sched_cfg.idle_ms : 5u;
            yielded_host = 1;
            LeaveCriticalSection(&sd->cs);
            Sleep(yms);
            EnterCriticalSection(&sd->cs);
            continue;
        }
        idle_gap = sc_now_ms() - sd->last_busy_ms;
        only_me = (sd->q_len == 0 || (sd->q_len == 1 && q_peek(sd) == cid));
        if (sd->active_exec == 0) {
            if (sd->owner_id == cid && (g_sched_cfg.slice_ms == 0 ||
                sd->owner_used_ms < budget || (g_cfg.idle_borrow && only_me))) {
                if (only_me && !g_cfg.idle_borrow && !did_idle &&
                    g_sched_cfg.slice_ms > 0 && sd->owner_used_ms >= budget &&
                    g_sched_cfg.idle_ms > 0) {
                    did_idle = 1;
                    LeaveCriticalSection(&sd->cs);
                    Sleep(g_sched_cfg.idle_ms);
                    EnterCriticalSection(&sd->cs);
                    continue;
                }
                if (only_me && sd->owner_used_ms >= budget)
                    sd->owner_used_ms = 0.0;
                q_remove(sd, cid);
                break;
            }
            if (q_peek(sd) == cid && (sd->owner_id == 0 || sd->owner_id == cid ||
                g_sched_cfg.slice_ms == 0 || idle_gap >= 1.0)) {
                q_pop(sd);
                if (sd->owner_id != cid) {
                    sd->owner_id = cid;
                    sd->owner_used_ms = 0.0;
                    sd->total_turns++;
                }
                break;
            }
        }
        SleepConditionVariableCS(&sd->cv, &sd->cs, 2);
    }
    sd->active_exec++;
    sd->last_busy_ms = sc_now_ms();
    LeaveCriticalSection(&sd->cs);
}

void sched_leave(gm_client_t *cl, double ms)
{
    uint32_t cid;
    double budget;
    int dev_idx = 0;
    gm_sched_dev_t *sd;
    if (!g_sc_init || !cl) return;
    cid = cl->id;
    budget = client_budget_ms(cl);
    sd = sc_dev_for(cl, &dev_idx);

    EnterCriticalSection(&sd->cs);
    if (sd->active_exec > 0) sd->active_exec--;
    sd->last_busy_ms = sc_now_ms();
    cl->slice_used_ms += ms;
    if (sd->owner_id == cid) sd->owner_used_ms += ms;

    if (sd->active_exec == 0) {
        if (sd->q_len > 0 &&
            (g_sched_cfg.slice_ms == 0 || sd->owner_used_ms >= budget)) {
            sd->owner_id = q_pop(sd);
            sd->owner_used_ms = 0.0;
            sd->total_turns++;
        } else if (sd->q_len == 0 &&
                   (g_sched_cfg.slice_ms == 0 ||
                    (sd->owner_used_ms >= budget && g_cfg.host_yield_util > 0 &&
                     mon_get_util_dev(dev_idx) >= g_cfg.host_yield_util))) {
            sd->owner_id = 0;
            sd->owner_used_ms = 0.0;
        }
        WakeAllConditionVariable(&sd->cv);
    }
    LeaveCriticalSection(&sd->cs);
}

void sched_drop_cl(gm_client_t *cl)
{
    uint32_t cid;
    unsigned d;
    if (!g_sc_init || !cl) return;
    cid = cl->id;
    for (d = 0; d < GM_MAX_DEVS; d++) {
        gm_sched_dev_t *sd = &g_sdevs[d];
        EnterCriticalSection(&sd->cs);
        q_remove(sd, cid);
        if (sd->owner_id == cid && sd->active_exec == 0) {
            sd->owner_id = (sd->q_len > 0) ? q_pop(sd) : 0;
            sd->owner_used_ms = 0.0;
        }
        WakeAllConditionVariable(&sd->cv);
        LeaveCriticalSection(&sd->cs);
    }
}

void sched_get_snap(gm_sched_snap_t *out)
{
    double now;
    unsigned d;
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!g_sc_init) return;
    now = sc_now_ms();
    for (d = 0; d < GM_MAX_DEVS; d++) {
        gm_sched_dev_t *sd = &g_sdevs[d];
        EnterCriticalSection(&sd->cs);
        if (sd->active_exec > 0 ||
            (now - sd->last_busy_ms) < (double)g_sched_cfg.idle_ms) {
            out->busy = 1;
        }
        out->queue_depth += sd->q_len;
        if (out->owner_id == 0 && sd->owner_id != 0)
            out->owner_id = sd->owner_id;
        out->total_turns += sd->total_turns;
        LeaveCriticalSection(&sd->cs);
    }
}
