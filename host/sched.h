#ifndef GM_SCHED_H
#define GM_SCHED_H

#include "guard.h"
#include <stdint.h>

typedef struct {
    uint32_t slice_ms;
    uint32_t idle_ms;
    uint64_t part_vram;
    uint32_t part_weight;
} gm_sched_cfg_t;

typedef struct {
    int busy;
    uint32_t queue_depth;
    uint32_t owner_id;
    uint64_t total_turns;
} gm_sched_snap_t;

extern gm_sched_cfg_t g_sched_cfg;

void sched_init(int argc, char **argv);
void sched_fini(void);
int sched_is_gpu_op(uint32_t op);
uint64_t sched_vram_limit(void);
void sched_enter(gm_client_t *cl);
void sched_leave(gm_client_t *cl, double ms);
void sched_drop_cl(gm_client_t *cl);
void sched_get_snap(gm_sched_snap_t *out);

#endif
