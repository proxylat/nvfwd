#ifndef GM_GPU_ENUM_H
#define GM_GPU_ENUM_H

#include <stdint.h>

#define GM_ENUM_MAX_DEVS 8u

#define GM_VENDOR_NVIDIA 0x10DEu
#define GM_VENDOR_AMD    0x1002u
#define GM_VENDOR_INTEL  0x8086u

typedef struct {
    int idx;
    uint32_t vendor_id;
    uint32_t device_id;
    uint64_t luid;
    uint64_t vram_total;
    uint64_t sys_shared;
    int cuda_idx;
    int vk_idx;
    char name[128];
} gm_gpu_info_t;

void gpu_enum_init(void);
unsigned gpu_enum_count(void);
const gm_gpu_info_t *gpu_enum_get(int idx);
void gpu_enum_bind_cuda(int cu_idx, const uint8_t luid[8], const char *name);
int gpu_enum_query_vram(int idx, uint64_t *used_out, uint64_t *total_out);
const char *gpu_enum_vendor_str(uint32_t vendor_id);

#endif
