#ifndef GM_VER_H
#define GM_VER_H

#include <stdint.h>

typedef struct {
    int cuda_avail;
    int drv_ver;
    int has_launch_ex;
    int has_lib_load;
    int has_ctx_v2;
    int has_ctx_v3;
    uint32_t wire_ver;
} gm_ver_caps_t;

void ver_probe(int cuda_avail, int drv_ver, void *cu_mod,
               int has_launch_ex, int has_lib_load, int has_ctx_v2);
void ver_get_caps(gm_ver_caps_t *out);
int ver_has_launch_ex(void);

#endif
