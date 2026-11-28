#ifndef GM_GGUF_PLAN_H
#define GM_GGUF_PLAN_H

#include <stdint.h>

typedef enum {
    GM_KV_F16 = 0,
    GM_KV_Q8_0 = 1,
    GM_KV_Q4_0 = 2,
    GM_KV_F32 = 3
} gm_kv_type_t;

typedef struct {
    uint32_t n_layers;
    uint32_t ngl;
    uint64_t total_model_bytes;
    uint64_t est_vram_bytes;
    uint64_t est_ram_bytes;
    uint64_t kv_vram_bytes;
} gm_gguf_plan_t;

int gguf_plan_from_file(const char *path, uint64_t vram_budget,
                        uint32_t n_ctx, gm_kv_type_t ctk, gm_kv_type_t ctv,
                        gm_gguf_plan_t *out);

int gguf_plan_from_args(const char *args, uint64_t vram_budget,
                        gm_gguf_plan_t *out);

#endif
