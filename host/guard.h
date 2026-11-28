#ifndef GM_GUARD_H
#define GM_GUARD_H

#include <stdint.h>
#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include "host_posix.h"
#endif

#define GM_MAX_CLIENTS 64u
#define GM_MAX_DEVS 8u
#define GM_MAX_PARTS 8u
#define GM_OP_LOG_CAP 32u
#define GM_RATE_SLOTS 20u
#define GM_RATE_BUCKET_MS 50ULL

typedef struct {
    uint32_t id;
    unsigned port;
    int32_t gpu;
    uint32_t vram_pct;
    uint64_t vram_fixed;
    uint64_t vram_bytes;
    uint32_t weight;
    uint64_t bytes_used;
    SOCKET ls;
} gm_part_t;

typedef struct {
    uint64_t max_alloc;
    uint64_t max_total;
    uint64_t max_ptx;
    uint32_t max_grid;
    uint32_t max_block;
    int unsafe_ops;
    int mask_info;
    int mask_vram;
    int mask_ids;
    int realtime;
    int async_pipeline;
    uint64_t async_h2d_max;
    uint32_t io_timeout_sec;
    int d2h_compress;
    uint64_t d2h_compress_min;
    uint32_t max_ops_sec;
    uint32_t max_consec_err;
    uint32_t max_clients;
    uint32_t host_yield_util;
    int idle_borrow;
    unsigned port;
    int vsock;
    unsigned vsock_port;
    char bind[64];
    char lan_ip[64];
    char gpu_fakename[64];
    char cfg_path[260];
} gm_cfg_t;

typedef struct {
    uint64_t seq;
    uint32_t op;
    uint32_t len;
    int32_t status;
} gm_oplog_t;

typedef struct {
    uint32_t id;
    SOCKET sock;
    volatile LONG active;
    int is_vsock;
    volatile LONG dropped;
    volatile LONG cleaned;
    HANDLE done_ev;
    uint64_t bytes_used;
    uint32_t alloc_count;
    uint32_t sched_weight;
    double slice_used_ms;
    void *ctx;
    void *retained_ctx;
    int ctx_explicit;
    int32_t dev_idx;
    void *ctxs[GM_MAX_DEVS];
    void *retained_ctxs[GM_MAX_DEVS];
    int ctx_explicits[GM_MAX_DEVS];
    int unsafe_logged;
    gm_oplog_t ring[GM_OP_LOG_CAP];
    uint32_t ring_pos;
    uint64_t op_seq;
    uint64_t rate_tick[GM_RATE_SLOTS];
    uint32_t rate_cnt[GM_RATE_SLOTS];
    uint32_t consec_err;
    int32_t async_err;
    int rate_logged;
    uint32_t part_id;
    int part_gpu_pinned;
    uint64_t part_vram_bytes;
    uint32_t part_weight;
} gm_client_t;

typedef void (*gm_drop_fn)(gm_client_t *cl, int reason);
typedef const char *(*gm_opname_fn)(uint32_t op);

extern gm_cfg_t g_cfg;

int guard_load_cfg(int argc, char **argv);
#define GM_COMP_NONE 0
#define GM_COMP_LZ4  1

void guard_init(int argc, char **argv, gm_opname_fn name_cb);
void guard_fini(void);
const char *guard_mask_name(void);
void guard_mask_mem(const gm_client_t *cl, uint64_t *total_out,
                    uint64_t *free_out);
void guard_lock(void);
void guard_unlock(void);

gm_client_t *guard_cl_add(SOCKET s);
gm_client_t *guard_cl_add_part(SOCKET s, uint32_t part_id);
void guard_cl_close(gm_client_t *cl);
void guard_cl_done(gm_client_t *cl);
unsigned guard_active_n(void);
unsigned guard_part_count(void);
unsigned guard_get_parts(gm_part_t *out, unsigned cap);
void guard_part_set_vram(uint64_t total_vram);
void guard_part_set_vram_dev(int gpu, uint64_t total_vram);
int guard_part_set_ls(uint32_t part_id, SOCKET ls);
void guard_stop_parts(void);
void guard_cl_drop_all(void);
int guard_any_pctx(const gm_client_t *skip, void *pctx);
int guard_any_ctx(const gm_client_t *skip, void *ctx);

void guard_log_op(gm_client_t *cl, uint32_t op, uint32_t len, int32_t st);
void guard_dump_ops(const gm_client_t *cl);

int guard_chk_alloc(const gm_client_t *cl, uint64_t sz);
void guard_add_alloc(gm_client_t *cl, uint64_t sz);
void guard_sub_alloc(gm_client_t *cl, uint64_t sz);
int guard_chk_ptx(uint64_t sz);
int guard_chk_launch(uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t bx, uint32_t by, uint32_t bz);
int guard_allow_unsafe(gm_client_t *cl);
int guard_chk_rate(gm_client_t *cl);
void guard_on_reply(gm_client_t *cl, uint32_t op, int32_t st);
void guard_trip_breaker(gm_client_t *cl, uint32_t op, int32_t st);

typedef struct {
    uint32_t id;
    uint64_t bytes_used;
    uint64_t op_seq;
    double slice_used_ms;
    long dropped;
    void *ctx;
} gm_cl_stat_t;

void guard_con_start(volatile LONG *stop_flag, gm_drop_fn drop_cb);
void guard_con_stop(void);
void guard_list_cl(void);
unsigned guard_get_stats(gm_cl_stat_t *out, unsigned cap);
int guard_drop_id(uint32_t id);

#endif
