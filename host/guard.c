#include "guard.h"
#include "log.h"
#include "mon.h"
#include "mod_cache.h"
#include "sched.h"
#include "../proto/nvfwd.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

gm_cfg_t g_cfg = {
    .max_alloc = 64ULL * 1024u * 1024u,
    .max_total = 1024ULL * 1024u * 1024u,
    .max_ptx = 48ULL * 1024u * 1024u,
    .max_grid = 65535u,
    .max_block = 1024u,
    .unsafe_ops = 0,
    .mask_info = 0,
    .mask_vram = 0,
    .mask_ids = 0,
    .realtime = 0,
    .async_pipeline = 1,
    .async_h2d_max = 65536ULL,
    .io_timeout_sec = 120u,
    .d2h_compress = GM_COMP_NONE,
    .d2h_compress_min = 16384ULL,
    .max_ops_sec = 20000u,
    .max_consec_err = 64u,
    .max_clients = 32u,
    .host_yield_util = 80u,
    .idle_borrow = 1,
    .port = GPUMIXER_PORT,
    .vsock = 0,
    .vsock_port = 0u,
    .bind = "",
    .lan_ip = "",
    .gpu_fakename = "",
    .cfg_path = ""
};

static CRITICAL_SECTION g_cs;
static int g_cs_init = 0;
static LARGE_INTEGER g_qpf;
static gm_client_t g_cls[GM_MAX_CLIENTS];
static gm_part_t g_parts[GM_MAX_PARTS];
static unsigned g_part_n = 0;
static uint32_t g_next_id = 1;
static gm_opname_fn g_opname = NULL;

static volatile LONG *g_stop_ptr = NULL;
static gm_drop_fn g_drop_cb = NULL;
static HANDLE g_con_thr = NULL;
static volatile LONG g_con_run = 0;

static int parse_u64_val(const char *s, int allow_zero, uint64_t *out)
{
    char *end = NULL;
    unsigned long long v;
    uint64_t mult = 1;
    if (!s || !*s || *s == '-') return -1;
    errno = 0;
    v = strtoull(s, &end, 0);
    if (errno != 0 || end == s) return -1;
    if (*end) {
        char c = (char)toupper((unsigned char)*end);
        if (end[1] != '\0') return -1;
        if (c == 'K') mult = 1024ULL;
        else if (c == 'M') mult = 1024ULL * 1024ULL;
        else if (c == 'G') mult = 1024ULL * 1024ULL * 1024ULL;
        else return -1;
    }
    if ((!allow_zero && v == 0) || (uint64_t)v > UINT64_MAX / mult) return -1;
    *out = (uint64_t)v * mult;
    return 0;
}

static int parse_u64(const char *s, uint64_t *out)
{
    return parse_u64_val(s, 0, out);
}

static int parse_u32_range(const char *s, uint32_t lo, uint32_t hi,
                           uint32_t *out)
{
    uint64_t v = 0;
    if (parse_u64_val(s, lo == 0, &v) != 0) return -1;
    if (v < lo || v > hi) return -1;
    *out = (uint32_t)v;
    return 0;
}

static int parse_u32(const char *s, uint32_t *out)
{
    return parse_u32_range(s, 1u, UINT32_MAX, out);
}

static int parse_u32_z(const char *s, uint32_t *out)
{
    return parse_u32_range(s, 0u, UINT32_MAX, out);
}

static void cfg_env_u64(const char *name, uint64_t *dst)
{
    const char *v = getenv(name);
    uint64_t x = 0;
    if (!v || !*v) return;
    if (parse_u64(v, &x) == 0) *dst = x;
    else fprintf(stderr, "guard: invalid %s=%s, using default\n", name, v);
}

static void cfg_env_u32(const char *name, uint32_t *dst)
{
    const char *v = getenv(name);
    uint32_t x = 0;
    if (!v || !*v) return;
    if (parse_u32(v, &x) == 0) *dst = x;
    else fprintf(stderr, "guard: invalid %s=%s, using default\n", name, v);
}

static void cfg_env_u32_z(const char *name, uint32_t *dst)
{
    const char *v = getenv(name);
    uint32_t x = 0;
    if (!v || !*v) return;
    if (parse_u32_z(v, &x) == 0) *dst = x;
    else fprintf(stderr, "guard: invalid %s=%s, using default\n", name, v);
}

static void cfg_env_flag(const char *name, int *dst)
{
    const char *v = getenv(name);
    if (!v || !*v) return;
    if (strcmp(v, "1") == 0) *dst = 1;
    else if (strcmp(v, "0") == 0) *dst = 0;
    else fprintf(stderr, "guard: invalid %s=%s, using default\n", name, v);
}

static void cfg_env_str(const char *name, char *dst, size_t cap)
{
    const char *v = getenv(name);
    if (!v || !*v) return;
    snprintf(dst, cap, "%s", v);
}

static const char *match_arg(int argc, char **argv, int *idx, const char *flag)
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

static int guard_add_part(uint32_t port, int32_t gpu, uint32_t pct,
                          uint64_t vram_fixed, uint32_t wt, const char *src)
{
    unsigned i;
    if (port == 0 || port > 65535u || (pct == 0 && vram_fixed == 0) ||
        pct > 100u || wt == 0 || wt > 10000u ||
        gpu < 0 || (unsigned)gpu >= GM_MAX_DEVS)
        return -1;
    if (g_part_n >= GM_MAX_PARTS) {
        fprintf(stderr, "%s: max partitions (%u) exceeded\n",
                src, GM_MAX_PARTS);
        return -1;
    }
    for (i = 0; i < g_part_n; i++) {
        if (g_parts[i].port == (unsigned)port) {
            fprintf(stderr, "%s: duplicate part port %u\n", src, port);
            return -1;
        }
    }
    memset(&g_parts[g_part_n], 0, sizeof g_parts[g_part_n]);
    g_parts[g_part_n].id = g_part_n + 1u;
    g_parts[g_part_n].port = (unsigned)port;
    g_parts[g_part_n].gpu = gpu;
    g_parts[g_part_n].vram_pct = pct;
    g_parts[g_part_n].vram_fixed = vram_fixed;
    g_parts[g_part_n].vram_bytes = vram_fixed;
    g_parts[g_part_n].weight = wt;
    g_parts[g_part_n].ls = INVALID_SOCKET;
    g_part_n++;
    return 0;
}

static int parse_part_spec(const char *s)
{
    unsigned long port, pct, wt, gpu = 0;
    char *e1 = NULL, *e2 = NULL, *e3 = NULL, *e4 = NULL;
    if (!s || !*s || !isdigit((unsigned char)s[0])) return -1;
    port = strtoul(s, &e1, 10);
    if (!e1 || *e1 != ':' || !isdigit((unsigned char)e1[1])) return -1;
    pct = strtoul(e1 + 1, &e2, 10);
    if (!e2 || *e2 != ':' || !isdigit((unsigned char)e2[1])) return -1;
    wt = strtoul(e2 + 1, &e3, 10);
    if (!e3) return -1;
    if (*e3 == ':') {
        if (!isdigit((unsigned char)e3[1])) return -1;
        gpu = strtoul(e3 + 1, &e4, 10);
        if (!e4 || *e4 != '\0') return -1;
    } else if (*e3 != '\0') {
        return -1;
    }
    return guard_add_part((uint32_t)port, (int32_t)gpu, (uint32_t)pct,
                          0ULL, (uint32_t)wt, "guard");
}

typedef struct {
    int active;
    int has_any;
    uint32_t port;
    int32_t gpu;
    uint32_t vram_pct;
    uint64_t vram_fixed;
    uint32_t weight;
} toml_part_t;

static void toml_strip_comment(char *s)
{
    int in_dq = 0, in_sq = 0;
    char *p;
    for (p = s; *p; p++) {
        if (*p == '\\' && in_dq && p[1]) {
            p++;
            continue;
        }
        if (*p == '"' && !in_sq) in_dq = !in_dq;
        else if (*p == '\'' && !in_dq) in_sq = !in_sq;
        else if (*p == '#' && !in_dq && !in_sq) {
            *p = '\0';
            break;
        }
    }
}

static char *toml_trim(char *s)
{
    size_t len;
    while (*s && isspace((unsigned char)*s)) s++;
    len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1]))
        s[--len] = '\0';
    return s;
}

static int toml_unquote(const char *val, char *out, size_t cap)
{
    size_t len = strlen(val);
    size_t i, oi = 0;
    if (cap == 0) return -1;
    if (len >= 2 && val[0] == '"' && val[len - 1] == '"') {
        for (i = 1; i + 1 < len; i++) {
            char c = val[i];
            if (c == '\\' && i + 2 < len) c = val[++i];
            if (oi + 1 >= cap) return -1;
            out[oi++] = c;
        }
        out[oi] = '\0';
        return 0;
    }
    if (len >= 2 && val[0] == '\'' && val[len - 1] == '\'') {
        if (len - 2 >= cap) return -1;
        memcpy(out, val + 1, len - 2);
        out[len - 2] = '\0';
        return 0;
    }
    if (len >= cap) return -1;
    memcpy(out, val, len + 1);
    return 0;
}

static int toml_eq_ci(const char *a, const char *b)
{
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b))
            return 0;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static int toml_parse_bool(const char *s, int *out)
{
    if (toml_eq_ci(s, "true") || strcmp(s, "1") == 0) {
        *out = 1;
        return 0;
    }
    if (toml_eq_ci(s, "false") || strcmp(s, "0") == 0) {
        *out = 0;
        return 0;
    }
    return -1;
}

static void toml_commit_part(toml_part_t *tp, const char *path, int lno)
{
    if (!tp->active) return;
    tp->active = 0;
    if (!tp->has_any) return;
    if (tp->port == 0 || (tp->vram_pct == 0 && tp->vram_fixed == 0) ||
        tp->weight == 0) {
        fprintf(stderr, "config: %s:%d incomplete [[partitions]] entry\n",
                path, lno);
        return;
    }
    guard_add_part(tp->port, tp->gpu, tp->vram_pct, tp->vram_fixed,
                   tp->weight, "config");
}

static int toml_apply_server(const char *k, const char *v)
{
    uint32_t u32;
    int b;
    if (strcmp(k, "port") == 0) {
        if (!v[0]) { g_cfg.port = 0; return 0; }
        if (parse_u32_range(v, 1u, 65535u, &u32) != 0) return -1;
        g_cfg.port = (unsigned)u32;
        return 0;
    }
    if (strcmp(k, "bind") == 0) {
        if (!v[0]) { g_cfg.bind[0] = '\0'; return 0; }
        if (strlen(v) >= sizeof g_cfg.bind) return -1;
        snprintf(g_cfg.bind, sizeof g_cfg.bind, "%s", v);
        return 0;
    }
    if (strcmp(k, "lan_ip") == 0) {
        if (strlen(v) >= sizeof g_cfg.lan_ip) return -1;
        snprintf(g_cfg.lan_ip, sizeof g_cfg.lan_ip, "%s", v);
        return 0;
    }
    if (strcmp(k, "vsock") == 0) {
        if (toml_parse_bool(v, &b) != 0) return -1;
        g_cfg.vsock = b;
        return 0;
    }
    if (strcmp(k, "vsock_port") == 0) {
        if (!v[0]) return 0;
        if (parse_u32_range(v, 1u, 65535u, &u32) != 0) return -1;
        g_cfg.vsock_port = (unsigned)u32;
        return 0;
    }
    if (strcmp(k, "log") == 0) {
        return log_set_def(v);
    }
    if (strcmp(k, "realtime") == 0) {
        if (toml_parse_bool(v, &b) != 0) return -1;
        g_cfg.realtime = b;
        return 0;
    }
    if (strcmp(k, "async_pipeline") == 0) {
        if (toml_parse_bool(v, &b) != 0) return -1;
        g_cfg.async_pipeline = b;
        return 0;
    }
    if (strcmp(k, "async_h2d_max") == 0) {
        uint64_t u64 = 0;
        if (parse_u64_val(v, 1, &u64) != 0) return -1;
        g_cfg.async_h2d_max = u64;
        return 0;
    }
    if (strcmp(k, "io_timeout_sec") == 0) {
        if (parse_u32_z(v, &u32) != 0) return -1;
        g_cfg.io_timeout_sec = u32;
        return 0;
    }
    if (strcmp(k, "d2h_compress") == 0) {
        if (strcmp(v, "none") == 0 || strcmp(v, "0") == 0) g_cfg.d2h_compress = GM_COMP_NONE;
        else if (strcmp(v, "lz4") == 0 || strcmp(v, "1") == 0) g_cfg.d2h_compress = GM_COMP_LZ4;
        else return -1;
        return 0;
    }
    if (strcmp(k, "d2h_compress_min") == 0) {
        uint64_t u64 = 0;
        if (parse_u64_val(v, 1, &u64) != 0) return -1;
        g_cfg.d2h_compress_min = u64;
        return 0;
    }
    return 1;
}

static int toml_apply_limits(const char *k, const char *v)
{
    uint64_t u64;
    uint32_t u32;
    int b;
    if (strcmp(k, "max_vram_alloc") == 0 || strcmp(k, "max_alloc") == 0) {
        if (parse_u64(v, &u64) != 0) return -1;
        g_cfg.max_alloc = u64;
        return 0;
    }
    if (strcmp(k, "max_vram_total") == 0 || strcmp(k, "max_total") == 0) {
        if (parse_u64(v, &u64) != 0) return -1;
        g_cfg.max_total = u64;
        return 0;
    }
    if (strcmp(k, "max_ptx") == 0) {
        if (parse_u64(v, &u64) != 0) return -1;
        g_cfg.max_ptx = u64;
        return 0;
    }
    if (strcmp(k, "max_grid") == 0) {
        if (parse_u32(v, &u32) != 0) return -1;
        g_cfg.max_grid = u32;
        return 0;
    }
    if (strcmp(k, "max_block") == 0) {
        if (parse_u32(v, &u32) != 0) return -1;
        g_cfg.max_block = u32;
        return 0;
    }
    if (strcmp(k, "unsafe_ops") == 0) {
        if (toml_parse_bool(v, &b) != 0) return -1;
        g_cfg.unsafe_ops = b;
        return 0;
    }
    if (strcmp(k, "mask_info") == 0) {
        if (toml_parse_bool(v, &b) != 0) return -1;
        g_cfg.mask_info = b;
        return 0;
    }
    return 1;
}

static int toml_apply_sec(const char *k, const char *v)
{
    uint32_t u32;
    int b = 0;
    if (strcmp(k, "max_ops_sec") == 0) {
        if (parse_u32_z(v, &u32) != 0) return -1;
        g_cfg.max_ops_sec = u32;
        return 0;
    }
    if (strcmp(k, "max_consec_err") == 0) {
        if (parse_u32_z(v, &u32) != 0) return -1;
        g_cfg.max_consec_err = u32;
        return 0;
    }
    if (strcmp(k, "max_clients") == 0) {
        if (parse_u32_z(v, &u32) != 0) return -1;
        g_cfg.max_clients = u32;
        return 0;
    }
    if (strcmp(k, "unsafe_ops") == 0) {
        if (toml_parse_bool(v, &b) != 0) return -1;
        g_cfg.unsafe_ops = b;
        return 0;
    }
    return 1;
}

static int toml_apply_mon(const char *k, const char *v)
{
    uint64_t u64;
    uint32_t u32;
    if (strcmp(k, "max_temp") == 0) {
        if (parse_u32_range(v, 0u, 200u, &u32) != 0) return -1;
        g_mon_cfg.max_temp = u32;
        return 0;
    }
    if (strcmp(k, "max_gpu_util") == 0) {
        if (parse_u32_range(v, 0u, 100u, &u32) != 0) return -1;
        g_mon_cfg.max_gpu_util = u32;
        return 0;
    }
    if (strcmp(k, "max_vram") == 0) {
        if (parse_u64_val(v, 1, &u64) != 0) return -1;
        g_mon_cfg.max_vram = u64;
        return 0;
    }
    if (strcmp(k, "max_allocs") == 0) {
        if (parse_u32_z(v, &u32) != 0) return -1;
        g_mon_cfg.max_allocs = u32;
        return 0;
    }
    return 1;
}

static int toml_apply_sched(const char *k, const char *v)
{
    uint64_t u64;
    uint32_t u32;
    if (strcmp(k, "slice_ms") == 0) {
        if (parse_u32_range(v, 0u, 60000u, &u32) != 0) return -1;
        g_sched_cfg.slice_ms = u32;
        return 0;
    }
    if (strcmp(k, "idle_ms") == 0) {
        if (parse_u32_range(v, 0u, 60000u, &u32) != 0) return -1;
        g_sched_cfg.idle_ms = u32;
        return 0;
    }
    if (strcmp(k, "part_vram") == 0) {
        if (parse_u64_val(v, 1, &u64) != 0) return -1;
        g_sched_cfg.part_vram = u64;
        return 0;
    }
    if (strcmp(k, "part_weight") == 0) {
        if (parse_u32_range(v, 1u, 100u, &u32) != 0) return -1;
        g_sched_cfg.part_weight = u32;
        return 0;
    }
    if (strcmp(k, "mod_cache_max") == 0) {
        if (parse_u32_z(v, &u32) != 0) return -1;
        mod_cache_set_def(u32);
        return 0;
    }
    if (strcmp(k, "host_yield_util") == 0) {
        if (parse_u32_range(v, 0u, 100u, &u32) != 0) return -1;
        g_cfg.host_yield_util = u32;
        return 0;
    }
    if (strcmp(k, "idle_borrow") == 0) {
        int b = 1;
        if (toml_parse_bool(v, &b) != 0) return -1;
        g_cfg.idle_borrow = b;
        return 0;
    }
    return 1;
}

static int toml_apply_part(toml_part_t *tp, const char *k, const char *v)
{
    uint32_t u32;
    uint64_t u64;
    if (strcmp(k, "port") == 0) {
        if (parse_u32_range(v, 1u, 65535u, &u32) != 0) return -1;
        tp->port = u32;
        tp->has_any = 1;
        return 0;
    }
    if (strcmp(k, "gpu") == 0) {
        if (parse_u32_range(v, 0u, GM_MAX_DEVS - 1u, &u32) != 0) return -1;
        tp->gpu = (int32_t)u32;
        tp->has_any = 1;
        return 0;
    }
    if (strcmp(k, "vram_pct") == 0) {
        if (parse_u32_range(v, 1u, 100u, &u32) != 0) return -1;
        tp->vram_pct = u32;
        tp->has_any = 1;
        return 0;
    }
    if (strcmp(k, "vram") == 0) {
        if (parse_u64(v, &u64) != 0 || u64 == 0) return -1;
        tp->vram_fixed = u64;
        tp->has_any = 1;
        return 0;
    }
    if (strcmp(k, "weight") == 0) {
        if (parse_u32_range(v, 1u, 10000u, &u32) != 0) return -1;
        tp->weight = u32;
        tp->has_any = 1;
        return 0;
    }
    return 1;
}

static int toml_apply_mask(const char *k, const char *v)
{
    if (strcmp(k, "mask_info") == 0)
        return toml_parse_bool(v, &g_cfg.mask_info);
    if (strcmp(k, "mask_vram") == 0)
        return toml_parse_bool(v, &g_cfg.mask_vram);
    if (strcmp(k, "mask_ids") == 0)
        return toml_parse_bool(v, &g_cfg.mask_ids);
    if (strcmp(k, "gpu_fakename") == 0) {
        if (strlen(v) >= sizeof g_cfg.gpu_fakename) return -1;
        snprintf(g_cfg.gpu_fakename, sizeof g_cfg.gpu_fakename, "%s", v);
        return 0;
    }
    return 1;
}

static void toml_apply_kv(const char *sec, toml_part_t *tp, const char *k,
                          const char *v, const char *path, int lno)
{
    int rc = 1;
    if (tp->active) rc = toml_apply_part(tp, k, v);
    else if (strcmp(sec, "server") == 0) rc = toml_apply_server(k, v);
    else if (strcmp(sec, "limits") == 0) rc = toml_apply_limits(k, v);
    else if (strcmp(sec, "security") == 0) rc = toml_apply_sec(k, v);
    else if (strcmp(sec, "monitor") == 0) rc = toml_apply_mon(k, v);
    else if (strcmp(sec, "scheduler") == 0) {
        if (strcmp(k, "mod_cache_dir") == 0) return;
        rc = toml_apply_sched(k, v);
    }
    else if (strcmp(sec, "mask") == 0) rc = toml_apply_mask(k, v);
    else if (strcmp(sec, "llm") == 0 || strcmp(sec, "host") == 0) rc = 0;
    if (rc < 0) {
        fprintf(stderr, "config: %s:%d invalid %s=%s\n", path, lno, k, v);
    } else if (rc > 0) {
        fprintf(stderr, "config: %s:%d unknown key [%s].%s\n",
                path, lno, tp->active ? "partitions" : sec, k);
    }
}

static const char *cfg_find_path(int argc, char **argv, int *is_explicit)
{
    const char *path = NULL;
    const char *env;
    int i;
    *is_explicit = 0;
    for (i = 1; i < argc; i++) {
        const char *val = match_arg(argc, argv, &i, "--config");
        if (val && *val) {
            path = val;
            *is_explicit = 1;
        }
    }
    if (path) return path;
    env = getenv("GM_CONFIG");
    if (env && *env) {
        *is_explicit = 1;
        return env;
    }
    return "nvfwd.toml";
}

int guard_load_cfg(int argc, char **argv)
{
    FILE *fp;
    const char *path;
    int is_explicit = 0;
    char line[512], sec[32], val[256];
    toml_part_t tp;
    unsigned i;
    int lno = 0;

    memset(g_parts, 0, sizeof g_parts);
    g_part_n = 0;
    for (i = 0; i < GM_MAX_PARTS; i++)
        g_parts[i].ls = INVALID_SOCKET;
    g_cfg.cfg_path[0] = '\0';

    path = cfg_find_path(argc, argv, &is_explicit);
    fp = fopen(path, "rb");
    if (!fp) {
        if (is_explicit) {
            fprintf(stderr, "config: cannot open %s\n", path);
            return -1;
        }
        return 0;
    }

    sec[0] = '\0';
    memset(&tp, 0, sizeof tp);
    while (fgets(line, sizeof line, fp) != NULL) {
        char *s, *eq, *k, *v;
        size_t len = strlen(line);
        lno++;
        if (len > 0 && line[len - 1] != '\n') {
            int ch;
            while ((ch = fgetc(fp)) != EOF && ch != '\n') {}
        }
        toml_strip_comment(line);
        s = toml_trim(line);
        if (!*s) continue;

        len = strlen(s);
        if (len >= 4 && s[0] == '[' && s[1] == '[' &&
            s[len - 2] == ']' && s[len - 1] == ']') {
            char *hdr;
            s[len - 2] = '\0';
            hdr = toml_trim(s + 2);
            toml_commit_part(&tp, path, lno);
            if (strcmp(hdr, "partitions") == 0) {
                memset(&tp, 0, sizeof tp);
                tp.active = 1;
                snprintf(sec, sizeof sec, "%s", hdr);
            } else if (strcmp(hdr, "llm") == 0) {
                snprintf(sec, sizeof sec, "%s", hdr);
            } else {
                sec[0] = '\0';
                fprintf(stderr, "config: %s:%d unknown array [[%s]]\n",
                        path, lno, hdr);
            }
            continue;
        }
        if (len >= 2 && s[0] == '[' && s[len - 1] == ']') {
            char *hdr;
            s[len - 1] = '\0';
            hdr = toml_trim(s + 1);
            toml_commit_part(&tp, path, lno);
            snprintf(sec, sizeof sec, "%s", hdr);
            continue;
        }
        eq = strchr(s, '=');
        if (!eq) {
            fprintf(stderr, "config: %s:%d expected key = value\n", path, lno);
            continue;
        }
        *eq = '\0';
        k = toml_trim(s);
        v = toml_trim(eq + 1);
        if (toml_unquote(v, val, sizeof val) != 0) {
            fprintf(stderr, "config: %s:%d value too long\n", path, lno);
            continue;
        }
        toml_apply_kv(sec, &tp, k, val, path, lno);
    }
    toml_commit_part(&tp, path, lno);
    fclose(fp);
    snprintf(g_cfg.cfg_path, sizeof g_cfg.cfg_path, "%s", path);
    return 0;
}

static void cfg_parse(int argc, char **argv)
{
    int i, cli_parts = 0;
    cfg_env_u64("GM_MAX_ALLOC", &g_cfg.max_alloc);
    cfg_env_u64("GM_MAX_TOTAL", &g_cfg.max_total);
    cfg_env_u64("GM_MAX_PTX", &g_cfg.max_ptx);
    cfg_env_u32("GM_MAX_GRID", &g_cfg.max_grid);
    cfg_env_u32("GM_MAX_BLOCK", &g_cfg.max_block);
    cfg_env_u32_z("GM_MAX_OPS_SEC", &g_cfg.max_ops_sec);
    cfg_env_u32_z("GM_MAX_CONSEC_ERR", &g_cfg.max_consec_err);
    cfg_env_u32_z("GM_MAX_CLIENTS", &g_cfg.max_clients);
    cfg_env_u32_z("GM_HOST_YIELD_UTIL", &g_cfg.host_yield_util);
    if (g_cfg.host_yield_util > 100u) g_cfg.host_yield_util = 100u;
    cfg_env_flag("GM_IDLE_BORROW", &g_cfg.idle_borrow);
    cfg_env_flag("GM_UNSAFE_OPS", &g_cfg.unsafe_ops);
    cfg_env_flag("GM_MASK_INFO", &g_cfg.mask_info);
    cfg_env_flag("GM_MASK_VRAM", &g_cfg.mask_vram);
    cfg_env_flag("GM_MASK_IDS", &g_cfg.mask_ids);
    cfg_env_str("GM_GPU_FAKENAME", g_cfg.gpu_fakename,
                sizeof g_cfg.gpu_fakename);
    cfg_env_str("GM_LAN_IP", g_cfg.lan_ip, sizeof g_cfg.lan_ip);
    cfg_env_flag("GM_REALTIME", &g_cfg.realtime);
    {
        const char *ce = getenv("GM_D2H_COMPRESS");
        if (ce && *ce) {
            if (strcmp(ce, "lz4") == 0 || strcmp(ce, "1") == 0) g_cfg.d2h_compress = GM_COMP_LZ4;
            else if (strcmp(ce, "none") == 0 || strcmp(ce, "0") == 0) g_cfg.d2h_compress = GM_COMP_NONE;
        }
    }
    cfg_env_u64("GM_D2H_COMPRESS_MIN", &g_cfg.d2h_compress_min);

    for (i = 1; i < argc; i++) {
        const char *val;
        if (!argv[i]) continue;
        if (strcmp(argv[i], "--unsafe-ops") == 0 ||
            strcmp(argv[i], "--unsafe-ops=1") == 0) {
            g_cfg.unsafe_ops = 1;
        } else if (strcmp(argv[i], "--unsafe-ops=0") == 0) {
            g_cfg.unsafe_ops = 0;
        } else if (strcmp(argv[i], "--mask-info") == 0 ||
                   strcmp(argv[i], "--mask-info=1") == 0) {
            g_cfg.mask_info = 1;
        } else if (strcmp(argv[i], "--mask-info=0") == 0) {
            g_cfg.mask_info = 0;
        } else if (strcmp(argv[i], "--mask-vram") == 0 ||
                   strcmp(argv[i], "--mask-vram=1") == 0) {
            g_cfg.mask_vram = 1;
        } else if (strcmp(argv[i], "--mask-vram=0") == 0) {
            g_cfg.mask_vram = 0;
        } else if (strcmp(argv[i], "--mask-ids") == 0 ||
                   strcmp(argv[i], "--mask-ids=1") == 0) {
            g_cfg.mask_ids = 1;
        } else if (strcmp(argv[i], "--mask-ids=0") == 0) {
            g_cfg.mask_ids = 0;
        } else if ((val = match_arg(argc, argv, &i, "--gpu-fakename")) != NULL) {
            snprintf(g_cfg.gpu_fakename, sizeof g_cfg.gpu_fakename, "%s", val);
        } else if (strcmp(argv[i], "--realtime") == 0 ||
                   strcmp(argv[i], "--realtime=1") == 0) {
            g_cfg.realtime = 1;
        } else if (strcmp(argv[i], "--realtime=0") == 0) {
            g_cfg.realtime = 0;
        } else if ((val = match_arg(argc, argv, &i, "--max-alloc")) != NULL) {
            if (parse_u64(val, &g_cfg.max_alloc) != 0)
                fprintf(stderr, "guard: invalid --max-alloc=%s\n", val);
        } else if ((val = match_arg(argc, argv, &i, "--max-total")) != NULL) {
            if (parse_u64(val, &g_cfg.max_total) != 0)
                fprintf(stderr, "guard: invalid --max-total=%s\n", val);
        } else if ((val = match_arg(argc, argv, &i, "--max-ptx")) != NULL) {
            if (parse_u64(val, &g_cfg.max_ptx) != 0)
                fprintf(stderr, "guard: invalid --max-ptx=%s\n", val);
        } else if ((val = match_arg(argc, argv, &i, "--max-grid")) != NULL) {
            if (parse_u32(val, &g_cfg.max_grid) != 0)
                fprintf(stderr, "guard: invalid --max-grid=%s\n", val);
        } else if ((val = match_arg(argc, argv, &i, "--max-block")) != NULL) {
            if (parse_u32(val, &g_cfg.max_block) != 0)
                fprintf(stderr, "guard: invalid --max-block=%s\n", val);
        } else if ((val = match_arg(argc, argv, &i, "--max-ops-sec")) != NULL) {
            if (parse_u32_z(val, &g_cfg.max_ops_sec) != 0)
                fprintf(stderr, "guard: invalid --max-ops-sec=%s\n", val);
        } else if ((val = match_arg(argc, argv, &i, "--max-consec-err")) != NULL) {
            if (parse_u32_z(val, &g_cfg.max_consec_err) != 0)
                fprintf(stderr, "guard: invalid --max-consec-err=%s\n", val);
        } else if ((val = match_arg(argc, argv, &i, "--max-clients")) != NULL) {
            if (parse_u32_z(val, &g_cfg.max_clients) != 0)
                fprintf(stderr, "guard: invalid --max-clients=%s\n", val);
        } else if ((val = match_arg(argc, argv, &i, "--host-yield-util")) != NULL) {
            if (parse_u32_range(val, 0u, 100u, &g_cfg.host_yield_util) != 0)
                fprintf(stderr, "guard: invalid --host-yield-util=%s\n", val);
        } else if (strcmp(argv[i], "--idle-borrow") == 0 ||
                   strcmp(argv[i], "--idle-borrow=1") == 0) {
            g_cfg.idle_borrow = 1;
        } else if (strcmp(argv[i], "--idle-borrow=0") == 0) {
            g_cfg.idle_borrow = 0;
        } else if ((val = match_arg(argc, argv, &i, "--part")) != NULL) {
            if (!cli_parts) {
                unsigned j;
                memset(g_parts, 0, sizeof g_parts);
                for (j = 0; j < GM_MAX_PARTS; j++)
                    g_parts[j].ls = INVALID_SOCKET;
                g_part_n = 0;
                cli_parts = 1;
            }
            if (parse_part_spec(val) != 0)
                fprintf(stderr, "guard: invalid --part=%s\n", val);
        }
    }
}

const char *guard_mask_name(void)
{
    if (g_cfg.gpu_fakename[0]) return g_cfg.gpu_fakename;
    if (g_cfg.mask_info) return "nvFwd Virtual GPU";
    return NULL;
}

void guard_mask_mem(const gm_client_t *cl, uint64_t *total_out,
                    uint64_t *free_out)
{
    uint64_t quota = (cl && cl->part_vram_bytes > 0)
                         ? cl->part_vram_bytes : g_cfg.max_total;
    uint64_t used = cl ? cl->bytes_used : 0;
    uint64_t free_b = (quota > used) ? (quota - used) : 0;
    if (total_out) *total_out = quota;
    if (free_out) *free_out = free_b;
}

void guard_init(int argc, char **argv, gm_opname_fn name_cb)
{
    unsigned i;
    if (!g_cs_init) {
        InitializeCriticalSection(&g_cs);
        g_cs_init = 1;
    }
    QueryPerformanceFrequency(&g_qpf);
    memset(g_cls, 0, sizeof g_cls);
    for (i = 0; i < GM_MAX_CLIENTS; i++)
        g_cls[i].sock = INVALID_SOCKET;
    g_next_id = 1;
    g_opname = name_cb;
    cfg_parse(argc, argv);
    if (g_cfg.cfg_path[0])
        log_msg(LOG_INFO, "config: loaded %s (partitions=%u)\n",
                g_cfg.cfg_path, g_part_n);
    log_msg(LOG_VERBOSE,
            "guard cfg: max_alloc=%llu max_total=%llu max_ptx=%llu max_grid=%u max_block=%u max_ops_sec=%u max_consec_err=%u max_clients=%u unsafe_ops=%s\n",
            (unsigned long long)g_cfg.max_alloc,
            (unsigned long long)g_cfg.max_total,
            (unsigned long long)g_cfg.max_ptx,
            g_cfg.max_grid, g_cfg.max_block,
            g_cfg.max_ops_sec, g_cfg.max_consec_err, g_cfg.max_clients,
            g_cfg.unsafe_ops ? "enabled" : "disabled");
    log_msg(LOG_INFO, "guard: unsafe_ops=%s\n",
            g_cfg.unsafe_ops ? "enabled" : "disabled");
    if (g_cfg.realtime)
        log_msg(LOG_INFO, "guard: realtime=enabled (THREAD_PRIORITY_HIGHEST + TCP_NODELAY)\n");
}

void guard_fini(void)
{
    unsigned i;
    if (!g_cs_init) return;
    for (i = 0; i < GM_MAX_CLIENTS; i++) {
        if (g_cls[i].done_ev) {
            CloseHandle(g_cls[i].done_ev);
            g_cls[i].done_ev = NULL;
        }
    }
    DeleteCriticalSection(&g_cs);
    g_cs_init = 0;
}

void guard_lock(void)
{
    if (g_cs_init) EnterCriticalSection(&g_cs);
}

void guard_unlock(void)
{
    if (g_cs_init) LeaveCriticalSection(&g_cs);
}

gm_client_t *guard_cl_add_part(SOCKET s, uint32_t part_id)
{
    unsigned i, active_n = 0;
    gm_client_t *cl = NULL;
    guard_lock();
    if (g_cfg.max_clients > 0) {
        for (i = 0; i < GM_MAX_CLIENTS; i++)
            if (g_cls[i].active) active_n++;
        if (active_n >= g_cfg.max_clients) {
            guard_unlock();
            return NULL;
        }
    }
    for (i = 0; i < GM_MAX_CLIENTS; i++) {
        if (g_cls[i].active) continue;
        if (g_cls[i].done_ev) CloseHandle(g_cls[i].done_ev);
        memset(&g_cls[i], 0, sizeof g_cls[i]);
        g_cls[i].id = g_next_id++;
        if (g_next_id == 0) g_next_id = 1;
        g_cls[i].sock = s;
        g_cls[i].active = 1;
        g_cls[i].sched_weight = g_sched_cfg.part_weight;
        if (part_id >= 1u && part_id <= g_part_n) {
            const gm_part_t *pt = &g_parts[part_id - 1u];
            g_cls[i].part_id = part_id;
            g_cls[i].dev_idx = pt->gpu;
            g_cls[i].part_gpu_pinned = 1;
            g_cls[i].part_vram_bytes = pt->vram_bytes;
            g_cls[i].part_weight = pt->weight;
            if (pt->weight > 0)
                g_cls[i].sched_weight = pt->weight;
        }
        g_cls[i].done_ev = CreateEventA(NULL, TRUE, FALSE, NULL);
        cl = &g_cls[i];
        break;
    }
    guard_unlock();
    return cl;
}

gm_client_t *guard_cl_add(SOCKET s)
{
    return guard_cl_add_part(s, 0);
}

void guard_cl_close(gm_client_t *cl)
{
    SOCKET s = INVALID_SOCKET;
    if (!cl) return;
    guard_lock();
    s = cl->sock;
    cl->sock = INVALID_SOCKET;
    guard_unlock();
    if (s != INVALID_SOCKET) {
        shutdown(s, SD_BOTH);
        closesocket(s);
    }
}

void guard_cl_done(gm_client_t *cl)
{
    HANDLE ev = NULL;
    if (!cl) return;
    guard_lock();
    if (cl->bytes_used > 0 && cl->part_id >= 1u && cl->part_id <= g_part_n) {
        gm_part_t *pt = &g_parts[cl->part_id - 1u];
        if (pt->bytes_used >= cl->bytes_used) pt->bytes_used -= cl->bytes_used;
        else pt->bytes_used = 0;
    }
    cl->active = 0;
    cl->bytes_used = 0;
    cl->alloc_count = 0;
    ev = cl->done_ev;
    guard_unlock();
    sched_drop_cl(cl);
    if (ev) SetEvent(ev);
}

unsigned guard_active_n(void)
{
    unsigned i, n = 0;
    guard_lock();
    for (i = 0; i < GM_MAX_CLIENTS; i++)
        if (g_cls[i].active) n++;
    guard_unlock();
    return n;
}

unsigned guard_part_count(void)
{
    unsigned n;
    guard_lock();
    n = g_part_n;
    guard_unlock();
    return n;
}

unsigned guard_get_parts(gm_part_t *out, unsigned cap)
{
    unsigned i, n;
    if (!out || cap == 0) return 0;
    guard_lock();
    n = g_part_n < cap ? g_part_n : cap;
    for (i = 0; i < n; i++) out[i] = g_parts[i];
    guard_unlock();
    return n;
}

void guard_part_set_vram_dev(int gpu, uint64_t total_vram)
{
    unsigned i;
    uint64_t base = total_vram ? total_vram : sched_vram_limit();
    guard_lock();
    for (i = 0; i < g_part_n; i++) {
        if (g_parts[i].gpu != gpu) continue;
        if (g_parts[i].vram_fixed > 0) {
            g_parts[i].vram_bytes = g_parts[i].vram_fixed;
        } else {
            g_parts[i].vram_bytes =
                (base / 100ULL) * (uint64_t)g_parts[i].vram_pct +
                ((base % 100ULL) * (uint64_t)g_parts[i].vram_pct) / 100ULL;
        }
    }
    guard_unlock();
}

void guard_part_set_vram(uint64_t total_vram)
{
    guard_part_set_vram_dev(0, total_vram);
}

int guard_part_set_ls(uint32_t part_id, SOCKET ls)
{
    if (part_id < 1u || part_id > g_part_n) return -1;
    guard_lock();
    g_parts[part_id - 1u].ls = ls;
    guard_unlock();
    return 0;
}

void guard_stop_parts(void)
{
    SOCKET socks[GM_MAX_PARTS];
    unsigned i, n = 0;
    guard_lock();
    for (i = 0; i < g_part_n; i++) {
        if (g_parts[i].ls == INVALID_SOCKET) continue;
        socks[n++] = g_parts[i].ls;
        g_parts[i].ls = INVALID_SOCKET;
    }
    guard_unlock();
    for (i = 0; i < n; i++) {
        shutdown(socks[i], SD_BOTH);
        closesocket(socks[i]);
    }
}

void guard_cl_drop_all(void)
{
    SOCKET socks[GM_MAX_CLIENTS];
    unsigned n = 0, i;
    guard_lock();
    for (i = 0; i < GM_MAX_CLIENTS; i++) {
        if (!g_cls[i].active || g_cls[i].sock == INVALID_SOCKET) continue;
        socks[n++] = g_cls[i].sock;
        g_cls[i].sock = INVALID_SOCKET;
    }
    guard_unlock();
    for (i = 0; i < n; i++) {
        shutdown(socks[i], SD_BOTH);
        closesocket(socks[i]);
    }
}

int guard_any_pctx(const gm_client_t *skip, void *pctx)
{
    unsigned i, d;
    int found = 0;
    if (!pctx) return 0;
    guard_lock();
    for (i = 0; i < GM_MAX_CLIENTS && !found; i++) {
        if (&g_cls[i] == skip) continue;
        if (!g_cls[i].active || g_cls[i].cleaned) continue;
        if (g_cls[i].ctx == pctx && !g_cls[i].ctx_explicit) {
            found = 1;
            break;
        }
        for (d = 0; d < GM_MAX_DEVS; d++) {
            if (g_cls[i].ctxs[d] == pctx && !g_cls[i].ctx_explicits[d]) {
                found = 1;
                break;
            }
        }
    }
    guard_unlock();
    return found;
}

int guard_any_ctx(const gm_client_t *skip, void *ctx)
{
    unsigned i, d;
    int found = 0;
    if (!ctx) return 0;
    guard_lock();
    for (i = 0; i < GM_MAX_CLIENTS && !found; i++) {
        if (&g_cls[i] == skip) continue;
        if (!g_cls[i].active || g_cls[i].cleaned) continue;
        if (g_cls[i].ctx == ctx) {
            found = 1;
            break;
        }
        for (d = 0; d < GM_MAX_DEVS; d++) {
            if (g_cls[i].ctxs[d] == ctx) {
                found = 1;
                break;
            }
        }
    }
    guard_unlock();
    return found;
}

void guard_log_op(gm_client_t *cl, uint32_t op, uint32_t len, int32_t st)
{
    uint32_t idx;
    if (!cl) return;
    guard_lock();
    idx = cl->ring_pos % GM_OP_LOG_CAP;
    cl->op_seq++;
    cl->ring[idx].seq = cl->op_seq;
    cl->ring[idx].op = op;
    cl->ring[idx].len = len;
    cl->ring[idx].status = st;
    cl->ring_pos++;
    guard_unlock();
}

void guard_dump_ops(const gm_client_t *cl)
{
    gm_oplog_t snap[GM_OP_LOG_CAP];
    uint32_t pos, count, start, i, cid;
    uint64_t bytes;
    if (!cl) return;
    guard_lock();
    cid = cl->id;
    bytes = cl->bytes_used;
    pos = cl->ring_pos;
    count = pos < GM_OP_LOG_CAP ? pos : GM_OP_LOG_CAP;
    start = pos < GM_OP_LOG_CAP ? 0 : (pos % GM_OP_LOG_CAP);
    for (i = 0; i < count; i++)
        snap[i] = cl->ring[(start + i) % GM_OP_LOG_CAP];
    guard_unlock();

    log_msg(LOG_INFO,
            "[client #%u] drop op-log (last %u of %u, bytes_used=%llu):\n",
            cid, count, pos, (unsigned long long)bytes);
    for (i = 0; i < count; ) {
        uint32_t j = i + 1;
        const char *nm = g_opname ? g_opname(snap[i].op) : "OP";
        while (j < count &&
               snap[j].op == snap[i].op &&
               snap[j].len == snap[i].len &&
               snap[j].status == snap[i].status) {
            j++;
        }
        if (j - i == 1) {
            log_msg(LOG_INFO, "  seq=%llu op=%s(%u) len=%u status=%d\n",
                    (unsigned long long)snap[i].seq, nm, snap[i].op,
                    snap[i].len, snap[i].status);
        } else {
            log_msg(LOG_INFO,
                    "  seq=%llu-%llu (x%u) op=%s(%u) len=%u status=%d\n",
                    (unsigned long long)snap[i].seq,
                    (unsigned long long)snap[j - 1].seq,
                    (unsigned)(j - i), nm, snap[i].op,
                    snap[i].len, snap[i].status);
        }
        i = j;
    }
}

int guard_chk_alloc(const gm_client_t *cl, uint64_t sz)
{
    uint64_t vlim = sched_vram_limit();
    if (sz > g_cfg.max_alloc) return GM_ERR_QUOTA;
    if (!cl) return GM_OK;
    if (g_mon_cfg.max_allocs > 0 && cl->alloc_count >= g_mon_cfg.max_allocs)
        return GM_ERR_QUOTA;
    if (sz > vlim || cl->bytes_used > vlim - sz)
        return GM_ERR_QUOTA;
    if (cl->part_id >= 1u && cl->part_id <= g_part_n) {
        const gm_part_t *pt = &g_parts[cl->part_id - 1u];
        uint64_t plim = cl->part_vram_bytes ? cl->part_vram_bytes
                                            : pt->vram_bytes;
        if (plim > 0 && (sz > plim || pt->bytes_used > plim - sz))
            return GM_ERR_QUOTA;
    }
    return GM_OK;
}

void guard_add_alloc(gm_client_t *cl, uint64_t sz)
{
    if (!cl) return;
    cl->bytes_used += sz;
    cl->alloc_count++;
    if (cl->part_id >= 1u && cl->part_id <= g_part_n)
        g_parts[cl->part_id - 1u].bytes_used += sz;
}

void guard_sub_alloc(gm_client_t *cl, uint64_t sz)
{
    if (!cl) return;
    if (cl->bytes_used >= sz) cl->bytes_used -= sz;
    else cl->bytes_used = 0;
    if (cl->alloc_count > 0) cl->alloc_count--;
    if (cl->part_id >= 1u && cl->part_id <= g_part_n) {
        gm_part_t *pt = &g_parts[cl->part_id - 1u];
        if (pt->bytes_used >= sz) pt->bytes_used -= sz;
        else pt->bytes_used = 0;
    }
}

int guard_chk_ptx(uint64_t sz)
{
    return (sz > g_cfg.max_ptx) ? GM_ERR_QUOTA : GM_OK;
}

int guard_chk_launch(uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t bx, uint32_t by, uint32_t bz)
{
    uint64_t prod;
    if (!gx || !gy || !gz || !bx || !by || !bz)
        return GM_ERR_BAD_MSG;
    if (gx > g_cfg.max_grid || gy > g_cfg.max_grid || gz > g_cfg.max_grid)
        return GM_ERR_QUOTA;
    if (bx > g_cfg.max_block || by > g_cfg.max_block || bz > g_cfg.max_block)
        return GM_ERR_QUOTA;
    prod = (uint64_t)bx * (uint64_t)by;
    if (prod > (uint64_t)g_cfg.max_block) return GM_ERR_QUOTA;
    if (prod > (uint64_t)g_cfg.max_block / (uint64_t)bz) return GM_ERR_QUOTA;
    return GM_OK;
}

/* Returns 1 if unsafe ops are enabled, -1 on first denial for this client,
 * and 0 on subsequent denials so callers log once per client. */
int guard_allow_unsafe(gm_client_t *cl)
{
    int first = 0;
    if (g_cfg.unsafe_ops) return 1;
    if (!cl) return -1;
    guard_lock();
    if (!cl->unsafe_logged) {
        cl->unsafe_logged = 1;
        first = 1;
    }
    guard_unlock();
    return first ? -1 : 0;
}

static uint64_t guard_now_ms(void)
{
    LARGE_INTEGER now;
    if (g_qpf.QuadPart <= 0) return 0;
    QueryPerformanceCounter(&now);
    return (uint64_t)now.QuadPart * 1000ULL / (uint64_t)g_qpf.QuadPart;
}

int guard_chk_rate(gm_client_t *cl)
{
    uint64_t slot, sum = 0;
    uint32_t i, idx;
    if (!cl || g_cfg.max_ops_sec == 0) return GM_OK;
    slot = guard_now_ms() / GM_RATE_BUCKET_MS + 1ULL;
    for (i = 0; i < GM_RATE_SLOTS; i++) {
        uint64_t t = cl->rate_tick[i];
        if (t != 0 && slot >= t && (slot - t) < GM_RATE_SLOTS) {
            sum += cl->rate_cnt[i];
        } else {
            cl->rate_tick[i] = 0;
            cl->rate_cnt[i] = 0;
        }
    }
    if (sum >= g_cfg.max_ops_sec) {
        if (!cl->rate_logged) {
            cl->rate_logged = 1;
            log_msg(LOG_INFO,
                    "[guard] rate limit exceeded client=#%u max_ops_sec=%u\n",
                    cl->id, g_cfg.max_ops_sec);
        }
        return GM_ERR_QUOTA;
    }
    idx = (uint32_t)((slot - 1ULL) % GM_RATE_SLOTS);
    if (cl->rate_tick[idx] != slot) {
        cl->rate_tick[idx] = slot;
        cl->rate_cnt[idx] = 0;
    }
    cl->rate_cnt[idx]++;
    cl->rate_logged = 0;
    return GM_OK;
}

void guard_trip_breaker(gm_client_t *cl, uint32_t op, int32_t st)
{
    const char *nm = g_opname ? g_opname(op) : "OP";
    if (!cl) return;
    if (InterlockedCompareExchange(&cl->dropped, 1, 0) != 0)
        return;
    log_msg(LOG_INFO,
            "[guard] circuit breaker tripped client=#%u consec_err=%u op=%s(%u) status=%d\n",
            cl->id, cl->consec_err, nm, op, st);
}

void guard_on_reply(gm_client_t *cl, uint32_t op, int32_t st)
{
    if (!cl) return;
    if (st == GM_OK ||
        ((op == GM_OP_EVENT_QUERY || op == GM_OP_STREAM_QUERY) &&
         st == 600)) {
        cl->consec_err = 0;
        return;
    }
    cl->consec_err++;
    if (g_cfg.max_consec_err > 0 && cl->consec_err >= g_cfg.max_consec_err)
        guard_trip_breaker(cl, op, st);
}

unsigned guard_get_stats(gm_cl_stat_t *out, unsigned cap)
{
    unsigned i, n = 0;
    guard_lock();
    for (i = 0; i < GM_MAX_CLIENTS && n < cap; i++) {
        if (!g_cls[i].active) continue;
        out[n].id = g_cls[i].id;
        out[n].bytes_used = g_cls[i].bytes_used;
        out[n].op_seq = g_cls[i].op_seq;
        out[n].slice_used_ms = g_cls[i].slice_used_ms;
        out[n].dropped = (long)g_cls[i].dropped;
        out[n].ctx = g_cls[i].ctx;
        n++;
    }
    guard_unlock();
    return n;
}

void guard_list_cl(void)
{
    log_stats();
}

int guard_drop_id(uint32_t id)
{
    unsigned i;
    gm_client_t *cl = NULL;
    SOCKET s = INVALID_SOCKET;
    HANDLE ev = NULL;
    guard_lock();
    for (i = 0; i < GM_MAX_CLIENTS; i++) {
        if (g_cls[i].active && g_cls[i].id == id) {
            cl = &g_cls[i];
            InterlockedExchange(&cl->dropped, 1);
            s = cl->sock;
            cl->sock = INVALID_SOCKET;
            ev = cl->done_ev;
            break;
        }
    }
    guard_unlock();
    if (!cl) {
        printf("drop: client %u not found\n", id);
        fflush(stdout);
        return -1;
    }
    if (s != INVALID_SOCKET) {
        shutdown(s, SD_BOTH);
        closesocket(s);
    }
    /* Wait briefly for worker thread cleanup; force fallback if stuck in driver. */
    if (!ev || WaitForSingleObject(ev, 1000) == WAIT_TIMEOUT) {
        if (g_drop_cb) g_drop_cb(cl, 1);
    }
    printf("dropped client %u\n", id);
    fflush(stdout);
    return 0;
}

static void con_dispatch(char *line)
{
    size_t len = strlen(line);
    char *p = line;
    while (len && (line[len - 1] == '\r' || line[len - 1] == '\n' ||
                   line[len - 1] == ' ' || line[len - 1] == '\t'))
        line[--len] = '\0';
    while (*p == ' ' || *p == '\t') p++;
    if (!*p) return;
    if (strcmp(p, "exit") == 0 || strcmp(p, "quit") == 0 || strcmp(p, "q") == 0) {
        if (g_stop_ptr) InterlockedExchange(g_stop_ptr, 1);
        InterlockedExchange(&g_con_run, 0);
        ExitProcess(0);
    }
    if (strcmp(p, "clients") == 0 || strcmp(p, "stats") == 0) {
        log_stats();
        return;
    }
    if (strcmp(p, "procs") == 0) {
        log_procs();
        return;
    }
    if (strncmp(p, "drop ", 5) == 0 || strncmp(p, "drop\t", 5) == 0) {
        uint32_t id = 0;
        p += 5;
        while (*p == ' ' || *p == '\t') p++;
        if (parse_u32(p, &id) != 0) {
            log_msg(LOG_INFO, "usage: drop <id>\n");
            return;
        }
        guard_drop_id(id);
        return;
    }
    log_msg(LOG_INFO, "unknown command: %s (commands: clients, stats, procs, drop <id>)\n", p);
}

#ifndef _WIN32
static DWORD WINAPI con_thr_posix(LPVOID arg)
{
    char line[256];
    (void)arg;
    while (g_con_run && (!g_stop_ptr || !*g_stop_ptr)) {
        struct pollfd pfd;
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        pfd.revents = 0;
        if (poll(&pfd, 1, 200) <= 0) continue;
        if (!(pfd.revents & POLLIN)) break;
        if (!fgets(line, sizeof line, stdin)) break;
        con_dispatch(line);
    }
    return 0;
}

void guard_con_start(volatile LONG *stop_flag, gm_drop_fn drop_cb)
{
    g_stop_ptr = stop_flag;
    g_drop_cb = drop_cb;
    if (!isatty(STDIN_FILENO)) return;
    g_con_run = 1;
    g_con_thr = CreateThread(NULL, 0, con_thr_posix, NULL, 0, NULL);
}

void guard_con_stop(void)
{
    g_con_run = 0;
    if (g_con_thr) {
        WaitForSingleObject(g_con_thr, 500);
        CloseHandle(g_con_thr);
        g_con_thr = NULL;
    }
}
#else
static int con_ready_char(HANDLE hin)
{
    INPUT_RECORD recs[64];
    DWORD cnt = 0, nread = 0, i;
    DWORD wr = WaitForSingleObject(hin, 100);
    if (wr != WAIT_OBJECT_0) return 0;
    if (!GetNumberOfConsoleInputEvents(hin, &cnt) || cnt == 0) return 0;
    if (!PeekConsoleInputA(hin, recs, 64, &nread) || nread == 0) return 0;
    for (i = 0; i < nread; i++) {
        if (recs[i].EventType == KEY_EVENT && recs[i].Event.KeyEvent.bKeyDown &&
            recs[i].Event.KeyEvent.wVirtualKeyCode == VK_RETURN)
            return 1;
    }
    /* Discard leading non-key events so mouse/focus never spin-wake the wait. */
    if (recs[0].EventType != KEY_EVENT)
        ReadConsoleInputA(hin, recs, 1, &nread);
    else
        Sleep(500);
    return 0;
}

static DWORD WINAPI con_thr_fn(LPVOID arg)
{
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
    char lbuf[256];
    size_t lpos = 0;
    DWORD ft;
    (void)arg;
    if (hin == NULL || hin == INVALID_HANDLE_VALUE)
        return 0;
    ft = GetFileType(hin);
    if (ft == FILE_TYPE_UNKNOWN) return 0;

    while (InterlockedCompareExchange(&g_con_run, 0, 0) &&
           (!g_stop_ptr || !InterlockedCompareExchange(g_stop_ptr, 0, 0))) {
        char chunk[128];
        DWORD nr = 0, i;
        if (ft == FILE_TYPE_PIPE) {
            DWORD avail = 0;
            if (!PeekNamedPipe(hin, NULL, 0, NULL, &avail, NULL)) break;
            if (avail == 0) { Sleep(500); continue; }
            if (avail > sizeof chunk) avail = sizeof chunk;
            if (!ReadFile(hin, chunk, avail, &nr, NULL) || nr == 0) break;
        } else if (ft == FILE_TYPE_CHAR) {
            if (!con_ready_char(hin)) continue;
            if (!ReadFile(hin, chunk, sizeof chunk, &nr, NULL) || nr == 0) break;
        } else {
            if (!ReadFile(hin, chunk, sizeof chunk, &nr, NULL) || nr == 0) break;
        }
        for (i = 0; i < nr; i++) {
            if (chunk[i] == '\n') {
                lbuf[lpos] = '\0';
                con_dispatch(lbuf);
                lpos = 0;
            } else if (lpos + 1 < sizeof lbuf) {
                lbuf[lpos++] = chunk[i];
            }
        }
    }
    if (lpos > 0) {
        lbuf[lpos] = '\0';
        con_dispatch(lbuf);
    }
    return 0;
}

void guard_con_start(volatile LONG *stop_flag, gm_drop_fn drop_cb)
{
    g_stop_ptr = stop_flag;
    g_drop_cb = drop_cb;
    InterlockedExchange(&g_con_run, 1);
    g_con_thr = CreateThread(NULL, 0, con_thr_fn, NULL, 0, NULL);
}

void guard_con_stop(void)
{
    InterlockedExchange(&g_con_run, 0);
    if (g_con_thr) {
        WaitForSingleObject(g_con_thr, 300);
        CloseHandle(g_con_thr);
        g_con_thr = NULL;
    }
}

#endif
