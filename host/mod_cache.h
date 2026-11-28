#ifndef GM_MOD_CACHE_H
#define GM_MOD_CACHE_H

#include <stdint.h>

typedef int (*gm_mc_unload_f)(void *obj);
typedef void (*gm_mc_ctx_free_f)(void *ctx, int is_exp, int dev_idx);

typedef struct {
    uint32_t max_entries;
    uint32_t entries;
    uint64_t hits;
    uint64_t misses;
} gm_mod_cache_stat_t;

void mod_cache_set_def(uint32_t max_n);
void mod_cache_set_dir(const char *dir);
void mod_cache_init(int argc, char **argv);
void mod_cache_set_ops(gm_mc_unload_f mod_fn, gm_mc_unload_f lib_fn,
                       gm_mc_ctx_free_f ctx_fn);
void mod_cache_fini(void);

uint32_t mod_cache_max(void);
uint64_t mod_fnv64(const void *buf, uint64_t len);

int mod_cache_lookup(uint64_t fnv64, uint64_t size, uint32_t kind,
                     int32_t dev_idx, void *cl_ctx, void **real_out,
                     void **ctx_out, int *exp_out);
void mod_cache_put(uint64_t fnv64, uint64_t size, uint32_t kind,
                   int32_t dev_idx, void *real, void *ctx, int ctx_exp);
int mod_cache_release(void *real);
int mod_cache_has_ctx(void *ctx);
void mod_cache_drop_ctx(void *ctx);
void mod_cache_get_stats(gm_mod_cache_stat_t *out);
void mod_cache_save_blob(uint64_t fnv64, uint64_t size, const void *buf);
int mod_cache_load_blob(uint64_t fnv64, uint64_t size, void **out_buf);

#endif
