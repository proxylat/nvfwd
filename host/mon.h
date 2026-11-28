#ifndef GM_MON_H
#define GM_MON_H

#include <stdint.h>

typedef struct {
    uint32_t max_temp;
    uint32_t max_gpu_util;
    uint64_t max_vram;
    uint32_t max_allocs;
} gm_mon_cfg_t;

typedef struct {
    int avail;
    int valid;
    uint32_t temp_c;
    uint32_t gpu_util;
    uint64_t vram_used;
    uint64_t vram_total;
    char drv_ver[32];
    char pci_bus[32];
    int32_t drv_model;
    int32_t pstate;
    uint32_t power_mw;
    uint32_t power_cap_mw;
    int32_t compute_mode;
    int32_t mig_mode;
    int64_t ecc_uncorr;
    int32_t persist_mode;
} gm_mon_snap_t;

typedef struct {
    uint32_t pid;
    uint32_t gpu_pct;
    uint64_t vram_bytes;
    char type;
    char name[64];
} gm_mon_proc_t;

extern gm_mon_cfg_t g_mon_cfg;

void mon_init(int argc, char **argv);
void mon_fini(void);
void mon_get_snap(gm_mon_snap_t *out);
void mon_get_snap_dev(int dev_idx, gm_mon_snap_t *out);
uint32_t mon_get_util(void);
uint32_t mon_get_util_dev(int dev_idx);
unsigned mon_list_procs(gm_mon_proc_t *out, unsigned max_n);
unsigned mon_list_procs_dev(int dev_idx, gm_mon_proc_t *out, unsigned max_n);
int mon_chk_exec(void);
int mon_chk_exec_dev(int dev_idx);
int mon_chk_vram(uint64_t bytes);
int mon_chk_vram_dev(int dev_idx, uint64_t bytes);

#endif
