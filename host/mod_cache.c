#include "mod_cache.h"
#include "log.h"
#include "../proto/nvfwd.h"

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

#define MC_DEF_MAX 256u
#define MC_HARD_MAX 512u

typedef struct {
    int valid;
    uint64_t fnv64;
    uint64_t size;
    uint32_t kind;
    int32_t dev_idx;
    void *real;
    void *ctx;
    int ctx_exp;
    uint32_t ref;
    uint64_t lru_seq;
} mc_slot_t;

static CRITICAL_SECTION g_mc_cs;
static int g_mc_cs_init = 0;
static mc_slot_t *g_mc_slots = NULL;
static uint32_t g_mc_max = MC_DEF_MAX;
static uint32_t g_mc_n = 0;
static uint64_t g_mc_seq = 0;
static uint64_t g_mc_hits = 0;
static uint64_t g_mc_misses = 0;
static char g_mc_dir[MAX_PATH] = "mod_cache";

static gm_mc_unload_f p_mc_mod_unload = NULL;
static gm_mc_unload_f p_mc_lib_unload = NULL;
static gm_mc_ctx_free_f p_mc_ctx_free = NULL;

static int mc_parse_u32(const char *s, uint32_t *out)
{
    char *end = NULL;
    unsigned long v;
    if (!s || !*s || *s == '-') return -1;
    errno = 0;
    v = strtoul(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0') return -1;
    if (v > MC_HARD_MAX) v = MC_HARD_MAX;
    *out = (uint32_t)v;
    return 0;
}

static const char *mc_arg(int argc, char **argv, int *idx, const char *flag)
{
    size_t flen = strlen(flag);
    const char *a = argv[*idx];
    if (strcmp(a, flag) == 0) {
        if (*idx + 1 >= argc) return NULL;
        (*idx)++;
        return argv[*idx];
    }
    if (strncmp(a, flag, flen) == 0 && a[flen] == '=')
        return a + flen + 1;
    return NULL;
}

static void mc_unload_item(const mc_slot_t *s)
{
    if (!s->valid || !s->real) return;
    if (s->kind == GM_MOD_KIND_LIBRARY) {
        if (p_mc_lib_unload) p_mc_lib_unload(s->real);
    } else {
        if (p_mc_mod_unload) p_mc_mod_unload(s->real);
    }
}

static int mc_ctx_used_locked(void *ctx, uint32_t skip_idx)
{
    uint32_t i;
    if (!ctx) return 0;
    for (i = 0; i < g_mc_max; i++) {
        if (i == skip_idx || !g_mc_slots[i].valid) continue;
        if (g_mc_slots[i].kind == GM_MOD_KIND_MODULE &&
            g_mc_slots[i].ctx == ctx)
            return 1;
    }
    return 0;
}

static int mc_is_disabled_dir(const char *d)
{
    if (!d || !*d) return 1;
    if (_stricmp(d, "none") == 0 || _stricmp(d, "off") == 0) return 1;
    return 0;
}

static void mc_ensure_dir(void)
{
    DWORD attr;
    if (!g_mc_dir[0]) return;
    attr = GetFileAttributesA(g_mc_dir);
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY))
        return;
    CreateDirectoryA(g_mc_dir, NULL);
}

static void mc_scan_toml_dir(int argc, char **argv)
{
    const char *path = NULL;
    const char *env;
    FILE *fp;
    char line[512];
    int i;

    for (i = 1; i < argc; i++) {
        const char *val = mc_arg(argc, argv, &i, "--config");
        if (val && *val) path = val;
    }
    if (!path) {
        env = getenv("GM_CONFIG");
        if (env && *env) path = env;
    }
    if (!path) path = "nvfwd.toml";
    if (strstr(path, "..") != NULL) return;
#ifdef _WIN32
    {
        char resolved[MAX_PATH];
        if (!_fullpath(resolved, path, sizeof(resolved))) return;
        fp = fopen(resolved, "rb");
    }
#else
    {
        char resolved[4096];
        if (!realpath(path, resolved)) return;
        fp = fopen(resolved, "rb");
    }
#endif
    if (!fp) return;
    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        char *eq;
        char *q1;
        char *q2;
        while (*p == ' ' || *p == '\t') p++;
        if (strncmp(p, "mod_cache_dir", 13) != 0) continue;
        p += 13;
        while (*p == ' ' || *p == '\t') p++;
        if (*p != '=') continue;
        eq = p + 1;
        q1 = strchr(eq, '"');
        if (!q1) continue;
        q2 = strchr(q1 + 1, '"');
        if (!q2) continue;
        *q2 = '\0';
        mod_cache_set_dir(q1 + 1);
        break;
    }
    fclose(fp);
}

void mod_cache_set_def(uint32_t max_n)
{
    if (max_n > MC_HARD_MAX) max_n = MC_HARD_MAX;
    g_mc_max = max_n;
}

void mod_cache_set_dir(const char *dir)
{
    size_t len, i;
    if (mc_is_disabled_dir(dir)) {
        g_mc_dir[0] = '\0';
        return;
    }
    if (strstr(dir, "..") != NULL) {
        g_mc_dir[0] = '\0';
        return;
    }
    len = strlen(dir);
    for (i = 0; i < len; i++) {
        unsigned char ch = (unsigned char)dir[i];
        if (ch < 0x20 || ch == 0x7f) {
            g_mc_dir[0] = '\0';
            return;
        }
    }
    if (len >= sizeof(g_mc_dir)) len = sizeof(g_mc_dir) - 1;
    memcpy(g_mc_dir, dir, len);
    g_mc_dir[len] = '\0';
    while (len > 0 && (g_mc_dir[len - 1] == '/' || g_mc_dir[len - 1] == '\\'))
        g_mc_dir[--len] = '\0';
}

void mod_cache_init(int argc, char **argv)
{
    const char *env;
    int i;
    uint32_t v;

    if (!g_mc_cs_init) {
        InitializeCriticalSection(&g_mc_cs);
        g_mc_cs_init = 1;
    }
    mc_scan_toml_dir(argc, argv);
    env = getenv("GM_MOD_CACHE_MAX");
    if (env && *env) {
        if (mc_parse_u32(env, &v) == 0) g_mc_max = v;
        else log_msg(LOG_ERR, "modcache: invalid GM_MOD_CACHE_MAX=%s\n", env);
    }
    env = getenv("GM_MOD_CACHE_DIR");
    if (env) mod_cache_set_dir(env);
    for (i = 1; i < argc; i++) {
        const char *val = mc_arg(argc, argv, &i, "--mod-cache-max");
        if (val) {
            if (mc_parse_u32(val, &v) == 0) g_mc_max = v;
            else log_msg(LOG_ERR, "modcache: invalid --mod-cache-max=%s\n", val);
            continue;
        }
        val = mc_arg(argc, argv, &i, "--mod-cache-dir");
        if (val) mod_cache_set_dir(val);
    }
    mc_ensure_dir();

    EnterCriticalSection(&g_mc_cs);
    free(g_mc_slots);
    g_mc_slots = NULL;
    g_mc_n = 0;
    g_mc_seq = 0;
    g_mc_hits = 0;
    g_mc_misses = 0;
    {
        uint32_t nslots = g_mc_max;
        if (nslots > MC_HARD_MAX) nslots = MC_HARD_MAX;
        if (nslots > 0) {
            g_mc_max = nslots;
            g_mc_slots = (mc_slot_t *)calloc(MC_HARD_MAX, sizeof(mc_slot_t));
            if (!g_mc_slots) g_mc_max = 0;
        }
    }
    LeaveCriticalSection(&g_mc_cs);
}

void mod_cache_set_ops(gm_mc_unload_f mod_fn, gm_mc_unload_f lib_fn,
                       gm_mc_ctx_free_f ctx_fn)
{
    if (!g_mc_cs_init) return;
    EnterCriticalSection(&g_mc_cs);
    p_mc_mod_unload = mod_fn;
    p_mc_lib_unload = lib_fn;
    p_mc_ctx_free = ctx_fn;
    LeaveCriticalSection(&g_mc_cs);
}

void mod_cache_fini(void)
{
    uint32_t i;
    if (!g_mc_cs_init) return;
    EnterCriticalSection(&g_mc_cs);
    if (g_mc_slots) {
        for (i = 0; i < g_mc_max; i++) {
            if (!g_mc_slots[i].valid) continue;
            mc_unload_item(&g_mc_slots[i]);
            g_mc_slots[i].valid = 0;
        }
        free(g_mc_slots);
        g_mc_slots = NULL;
    }
    g_mc_n = 0;
    LeaveCriticalSection(&g_mc_cs);
    DeleteCriticalSection(&g_mc_cs);
    g_mc_cs_init = 0;
}

uint32_t mod_cache_max(void)
{
    return g_mc_max;
}

uint64_t mod_fnv64(const void *buf, uint64_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    uint64_t h = 14695981039346656037ULL;
    uint64_t i;
    if (!p) return 0;
    for (i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int mod_cache_lookup(uint64_t fnv64, uint64_t size, uint32_t kind,
                     int32_t dev_idx, void *cl_ctx, void **real_out,
                     void **ctx_out, int *exp_out)
{
    uint32_t i;
    int hit = 0;
    if (!g_mc_cs_init || !g_mc_slots || g_mc_max == 0 || size == 0) {
        if (g_mc_cs_init) {
            EnterCriticalSection(&g_mc_cs);
            g_mc_misses++;
            LeaveCriticalSection(&g_mc_cs);
        }
        return 0;
    }
    EnterCriticalSection(&g_mc_cs);
    for (i = 0; i < g_mc_max; i++) {
        mc_slot_t *s = &g_mc_slots[i];
        if (!s->valid) continue;
        if (s->fnv64 != fnv64 || s->size != size ||
            s->kind != kind || s->dev_idx != dev_idx)
            continue;
        if (kind == GM_MOD_KIND_MODULE && s->ctx && cl_ctx && s->ctx != cl_ctx)
            continue;
        s->ref++;
        s->lru_seq = ++g_mc_seq;
        g_mc_hits++;
        if (real_out) *real_out = s->real;
        if (ctx_out) *ctx_out = s->ctx;
        if (exp_out) *exp_out = s->ctx_exp;
        hit = 1;
        break;
    }
    if (!hit) g_mc_misses++;
    LeaveCriticalSection(&g_mc_cs);
    return hit;
}

void mod_cache_put(uint64_t fnv64, uint64_t size, uint32_t kind,
                   int32_t dev_idx, void *real, void *ctx, int ctx_exp)
{
    uint32_t i;
    int free_idx = -1, evict_idx = -1;
    uint64_t oldest = UINT64_MAX;
    mc_slot_t evicted;

    if (!g_mc_cs_init || !g_mc_slots || g_mc_max == 0 || !real || size == 0)
        return;

    memset(&evicted, 0, sizeof(evicted));
    EnterCriticalSection(&g_mc_cs);
    for (i = 0; i < g_mc_max; i++) {
        mc_slot_t *s = &g_mc_slots[i];
        if (!s->valid) {
            if (free_idx < 0) free_idx = (int)i;
            continue;
        }
        if (s->real == real) {
            s->ref++;
            s->lru_seq = ++g_mc_seq;
            LeaveCriticalSection(&g_mc_cs);
            return;
        }
        if (s->fnv64 == fnv64 && s->size == size && s->kind == kind &&
            s->dev_idx == dev_idx &&
            (kind == GM_MOD_KIND_LIBRARY || s->ctx == ctx)) {
            LeaveCriticalSection(&g_mc_cs);
            return;
        }
        if (s->ref == 0 && s->lru_seq < oldest) {
            oldest = s->lru_seq;
            evict_idx = (int)i;
        }
    }
    if (free_idx >= 0) {
        mc_slot_t *dst = &g_mc_slots[(uint32_t)free_idx];
        dst->valid = 1;
        dst->fnv64 = fnv64;
        dst->size = size;
        dst->kind = kind;
        dst->dev_idx = dev_idx;
        dst->real = real;
        dst->ctx = (kind == GM_MOD_KIND_MODULE) ? ctx : NULL;
        dst->ctx_exp = ctx_exp;
        dst->ref = 1;
        dst->lru_seq = ++g_mc_seq;
        g_mc_n++;
        LeaveCriticalSection(&g_mc_cs);
        return;
    }
    if (evict_idx >= 0) {
        mc_slot_t *dst = &g_mc_slots[(uint32_t)evict_idx];
        int drop_ctx = 0;
        evicted = *dst;
        dst->valid = 1;
        dst->fnv64 = fnv64;
        dst->size = size;
        dst->kind = kind;
        dst->dev_idx = dev_idx;
        dst->real = real;
        dst->ctx = (kind == GM_MOD_KIND_MODULE) ? ctx : NULL;
        dst->ctx_exp = ctx_exp;
        dst->ref = 1;
        dst->lru_seq = ++g_mc_seq;
        drop_ctx = (evicted.kind == GM_MOD_KIND_MODULE && evicted.ctx &&
                    !mc_ctx_used_locked(evicted.ctx, (uint32_t)evict_idx));
        LeaveCriticalSection(&g_mc_cs);

        mc_unload_item(&evicted);
        if (drop_ctx && p_mc_ctx_free)
            p_mc_ctx_free(evicted.ctx, evicted.ctx_exp, evicted.dev_idx);
        return;
    }
    LeaveCriticalSection(&g_mc_cs);
}

int mod_cache_release(void *real)
{
    uint32_t i;
    int found = 0;
    if (!g_mc_cs_init || !g_mc_slots || g_mc_max == 0 || !real) return 0;
    EnterCriticalSection(&g_mc_cs);
    for (i = 0; i < g_mc_max; i++) {
        mc_slot_t *s = &g_mc_slots[i];
        if (!s->valid || s->real != real) continue;
        if (s->ref > 0) s->ref--;
        s->lru_seq = ++g_mc_seq;
        found = 1;
        break;
    }
    LeaveCriticalSection(&g_mc_cs);
    return found;
}

int mod_cache_has_ctx(void *ctx)
{
    uint32_t i;
    int found = 0;
    if (!g_mc_cs_init || !g_mc_slots || !ctx) return 0;
    EnterCriticalSection(&g_mc_cs);
    for (i = 0; i < g_mc_max; i++) {
        if (g_mc_slots[i].valid &&
            g_mc_slots[i].kind == GM_MOD_KIND_MODULE &&
            g_mc_slots[i].ctx == ctx) {
            found = 1;
            break;
        }
    }
    LeaveCriticalSection(&g_mc_cs);
    return found;
}

void mod_cache_drop_ctx(void *ctx)
{
    uint32_t i;
    if (!g_mc_cs_init || !g_mc_slots || !ctx) return;
    EnterCriticalSection(&g_mc_cs);
    for (i = 0; i < g_mc_max; i++) {
        mc_slot_t *s = &g_mc_slots[i];
        if (!s->valid || s->kind != GM_MOD_KIND_MODULE || s->ctx != ctx)
            continue;
        mc_unload_item(s);
        s->valid = 0;
        if (g_mc_n > 0) g_mc_n--;
    }
    LeaveCriticalSection(&g_mc_cs);
}

void mod_cache_get_stats(gm_mod_cache_stat_t *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!g_mc_cs_init) {
        out->max_entries = g_mc_max;
        return;
    }
    EnterCriticalSection(&g_mc_cs);
    out->max_entries = g_mc_max;
    out->entries = g_mc_n;
    out->hits = g_mc_hits;
    out->misses = g_mc_misses;
    LeaveCriticalSection(&g_mc_cs);
}

#ifndef _WIN32
static int mc_open_dir(void)
{
    char cwd[4096];
    char resolved[4096];
    size_t clen;
    if (!g_mc_dir[0] || strstr(g_mc_dir, "..") != NULL) return -1;
    if (!getcwd(cwd, sizeof(cwd))) return -1;
    if (!realpath(g_mc_dir, resolved)) return -1;
    clen = strlen(cwd);
    if (strncmp(resolved, cwd, clen) != 0 ||
        (resolved[clen] != '\0' && resolved[clen] != '/'))
        return -1;
    return open(resolved, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
}
#endif

static int mc_is_hex16(const char *s)
{
    int i;
    for (i = 0; i < 16; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            return 0;
    }
    return 1;
}

static int mc_valid_bin_name(const char *s)
{
    return s && strlen(s) == 20 && mc_is_hex16(s) && strcmp(s + 16, ".bin") == 0;
}

static int mc_valid_tmp_name(const char *s)
{
    const char *p;
    if (!s || strlen(s) < 22 || !mc_is_hex16(s) || strncmp(s + 16, ".tmp.", 5) != 0)
        return 0;
    for (p = s + 21; *p; p++) {
        if (*p < '0' || *p > '9') return 0;
    }
    return 1;
}

#ifdef _WIN32
static int mc_blob_path(uint64_t fnv64, char *out, size_t out_sz)
{
    int n;
    if (!g_mc_dir[0]) return -1;
    n = snprintf(out, out_sz, "%s/%016llx.bin", g_mc_dir,
                 (unsigned long long)fnv64);
    if (n < 0 || (size_t)n >= out_sz) return -1;
    return 0;
}
#endif

void mod_cache_save_blob(uint64_t fnv64, uint64_t size, const void *buf)
{
    char bname[32];
    char fname[64];
    FILE *fp;
    size_t written;
    int n;

    if (!g_mc_cs_init || !g_mc_dir[0] || !buf || size == 0) return;
    n = snprintf(bname, sizeof(bname), "%016llx.bin", (unsigned long long)fnv64);
    if (n < 0 || (size_t)n >= sizeof(bname) || !mc_valid_bin_name(bname)) return;
    n = snprintf(fname, sizeof(fname), "%016llx.tmp.%lu",
                 (unsigned long long)fnv64,
                 (unsigned long)GetCurrentThreadId());
    if (n < 0 || (size_t)n >= sizeof(fname) || !mc_valid_tmp_name(fname)) return;

#ifdef _WIN32
    {
        char path[MAX_PATH];
        char tmp[MAX_PATH];
        if (mc_blob_path(fnv64, path, sizeof(path)) != 0) return;
        if (GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES) return;

        mc_ensure_dir();
        if (snprintf(tmp, sizeof(tmp), "%s/%s", g_mc_dir, fname) >= (int)sizeof(tmp))
            return;

        fp = fopen(tmp, "wb");
        if (!fp) return;
        written = fwrite(buf, 1, (size_t)size, fp);
        if (fclose(fp) != 0 || written != (size_t)size) {
            DeleteFileA(tmp);
            return;
        }
        if (!MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING))
            DeleteFileA(tmp);
    }
#else
    {
        struct stat st;
        int dfd, fd;
        mc_ensure_dir();
        dfd = mc_open_dir();
        if (dfd < 0) return;
        if (fstatat(dfd, bname, &st, AT_SYMLINK_NOFOLLOW) == 0) {
            close(dfd);
            return;
        }
        fd = openat(dfd, fname, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) {
            close(dfd);
            return;
        }
        fp = fdopen(fd, "wb");
        if (!fp) {
            close(fd);
            unlinkat(dfd, fname, 0);
            close(dfd);
            return;
        }
        written = fwrite(buf, 1, (size_t)size, fp);
        if (fclose(fp) != 0 || written != (size_t)size) {
            unlinkat(dfd, fname, 0);
            close(dfd);
            return;
        }
        if (renameat(dfd, fname, dfd, bname) != 0)
            unlinkat(dfd, fname, 0);
        close(dfd);
    }
#endif
}

int mod_cache_load_blob(uint64_t fnv64, uint64_t size, void **out_buf)
{
    char bname[32];
    FILE *fp = NULL;
    __int64 fsz;
    uint8_t *buf;
    size_t nread;
    int n;

    if (!out_buf) return 0;
    *out_buf = NULL;
    if (!g_mc_cs_init || !g_mc_dir[0] || size == 0) return 0;
    if (size > (uint64_t)(SIZE_MAX - 1)) return 0;
    n = snprintf(bname, sizeof(bname), "%016llx.bin", (unsigned long long)fnv64);
    if (n < 0 || (size_t)n >= sizeof(bname) || !mc_valid_bin_name(bname)) return 0;

#ifdef _WIN32
    {
        char path[MAX_PATH];
        if (mc_blob_path(fnv64, path, sizeof(path)) != 0) return 0;
        fp = fopen(path, "rb");
    }
#else
    {
        int dfd = mc_open_dir();
        if (dfd >= 0) {
            int fd = openat(dfd, bname, O_RDONLY | O_NOFOLLOW);
            close(dfd);
            if (fd >= 0) {
                fp = fdopen(fd, "rb");
                if (!fp) close(fd);
            }
        }
    }
#endif
    if (!fp) return 0;
    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 0;
    }
    fsz = _ftelli64(fp);
    if (fsz <= 0 || (uint64_t)fsz != size || size >= SIZE_MAX || _fseeki64(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return 0;
    }
    buf = (uint8_t *)calloc(1, (size_t)size + 1);
    if (!buf) {
        fclose(fp);
        return 0;
    }
    nread = fread(buf, 1, (size_t)size, fp);
    fclose(fp);
    if (nread != (size_t)size) {
        free(buf);
        return 0;
    }
    if (mod_fnv64(buf, size) != fnv64) {
        free(buf);
        return 0;
    }
    *out_buf = buf;
    return 1;
}
