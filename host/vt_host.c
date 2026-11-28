#include "vt_host.h"
#include "gpu_enum.h"
#include "log.h"
#include "mon.h"
#include "../proto/nvfwd.h"

#include <stdio.h>
#include <string.h>

const char *vt_op_name(uint32_t op)
{
    switch (op) {
    case GM_OP_VT_HELLO:        return "VT_HELLO";
    case GM_OP_VT_GET_GPU_INFO: return "VT_GET_GPU_INFO";
    case GM_OP_VT_PING:         return "VT_PING";
    default:                    return NULL;
    }
}

static int resolve_gpu_idx(const gm_client_t *cl, int32_t req_idx)
{
    unsigned cnt = gpu_enum_count();
    if (cl && cl->part_gpu_pinned) return cl->dev_idx;
    if (req_idx >= 0 && (unsigned)req_idx < cnt) return req_idx;
    return 0;
}

static int handle_vt_hello(SOCKET s, gm_client_t *cl, uint32_t op,
                           const uint8_t *body, uint32_t len,
                           vt_reply_fn reply_cb)
{
    gm_resp_vt_hello_t r;
    const gm_req_vt_hello_t *q;
    const gm_gpu_info_t *gi;
    int gidx;

    memset(&r, 0, sizeof r);
    if (len != sizeof(*q)) {
        r.status = GM_ERR_BAD_MSG;
        return reply_cb(s, op, &r, sizeof r, NULL, 0);
    }
    q = (const gm_req_vt_hello_t *)body;
    gidx = resolve_gpu_idx(cl, q->gpu_idx);
    gi = gpu_enum_get(gidx);

    r.status = GM_OK;
    r.proto_ver = GM_VT_PROTO_VER;
    r.gpu_count = gpu_enum_count();
    r.gpu_idx = gidx;
    r.part_id = cl ? cl->part_id : 0u;
    if (gi) {
        const char *fname = guard_mask_name();
        r.vendor_id = gi->vendor_id;
        r.device_id = (g_cfg.mask_ids || g_cfg.mask_info) ? 0u : gi->device_id;
        r.vram_total = (cl && cl->part_vram_bytes > 0)
            ? cl->part_vram_bytes : gi->vram_total;
        if (g_cfg.mask_vram || g_cfg.mask_info)
            guard_mask_mem(cl, &r.vram_total, NULL);
        r.cuda_idx = gi->cuda_idx;
        r.vk_idx = gi->vk_idx;
        snprintf(r.gpu_name, sizeof r.gpu_name, "%s", fname ? fname : gi->name);
    } else {
        r.cuda_idx = -1;
        r.vk_idx = -1;
    }
    if (cl && !cl->part_gpu_pinned && gidx >= 0 && (unsigned)gidx < GM_MAX_DEVS)
        cl->dev_idx = gidx;

    log_msg(LOG_INFO, "vt: HELLO guest=%.63s gpu=%d (%s) part=%u\n",
            q->guest_host, gidx, r.gpu_name[0] ? r.gpu_name : "unknown",
            r.part_id);
    return reply_cb(s, op, &r, sizeof r, NULL, 0);
}

static int handle_vt_gpu_info(SOCKET s, gm_client_t *cl, uint32_t op,
                              const uint8_t *body, uint32_t len,
                              vt_reply_fn reply_cb)
{
    gm_resp_vt_gpu_info_t r;
    const gm_req_vt_gpu_info_t *q;
    const gm_gpu_info_t *gi;
    gm_mon_snap_t ms;
    uint64_t used = 0, total = 0;
    int gidx;

    memset(&r, 0, sizeof r);
    if (len != sizeof(*q)) {
        r.status = GM_ERR_BAD_MSG;
        return reply_cb(s, op, &r, sizeof r, NULL, 0);
    }
    q = (const gm_req_vt_gpu_info_t *)body;
    gidx = resolve_gpu_idx(cl, q->gpu_idx);
    gi = gpu_enum_get(gidx);

    r.status = GM_OK;
    r.gpu_idx = gidx;
    if (gi) {
        const char *fname = guard_mask_name();
        r.vendor_id = gi->vendor_id;
        r.device_id = (g_cfg.mask_ids || g_cfg.mask_info) ? 0u : gi->device_id;
        snprintf(r.gpu_name, sizeof r.gpu_name, "%s", fname ? fname : gi->name);
        if (gpu_enum_query_vram(gidx, &used, &total) == 0) {
            r.vram_used = used;
            r.vram_total = total;
        } else {
            r.vram_total = gi->vram_total;
        }
        if (gi->cuda_idx >= 0) {
            mon_get_snap_dev(gi->cuda_idx, &ms);
            if (ms.avail && ms.valid) {
                r.temp_c = ms.temp_c;
                r.gpu_util = ms.gpu_util;
                r.power_mw = ms.power_mw;
                r.power_cap_mw = ms.power_cap_mw;
                snprintf(r.drv_ver, sizeof r.drv_ver, "%s",
                         g_cfg.mask_info ? "000.00" : ms.drv_ver);
            }
        }
    }
    if (cl && cl->part_vram_bytes > 0)
        r.vram_total = cl->part_vram_bytes;
    if (g_cfg.mask_vram || g_cfg.mask_info) {
        uint64_t mf = 0;
        guard_mask_mem(cl, &r.vram_total, &mf);
        r.vram_used = (r.vram_total > mf) ? (r.vram_total - mf) : 0;
    }
    return reply_cb(s, op, &r, sizeof r, NULL, 0);
}

static int handle_vt_ping(SOCKET s, gm_client_t *cl, uint32_t op,
                          const uint8_t *body, uint32_t len,
                          vt_reply_fn reply_cb)
{
    gm_resp_vt_ping_t r;
    const gm_req_vt_ping_t *q;
    (void)cl;

    memset(&r, 0, sizeof r);
    if (len != sizeof(*q)) {
        r.status = GM_ERR_BAD_MSG;
        return reply_cb(s, op, &r, sizeof r, NULL, 0);
    }
    q = (const gm_req_vt_ping_t *)body;
    r.status = GM_OK;
    r.seq = q->seq;
    r.host_uptime_ms = (uint64_t)GetTickCount64();
    return reply_cb(s, op, &r, sizeof r, NULL, 0);
}

int vt_host_handle(SOCKET s, gm_client_t *cl, uint32_t op,
                   const uint8_t *body, uint32_t len, vt_reply_fn reply_cb)
{
    switch (op) {
    case GM_OP_VT_HELLO:        return handle_vt_hello(s, cl, op, body, len, reply_cb);
    case GM_OP_VT_GET_GPU_INFO: return handle_vt_gpu_info(s, cl, op, body, len, reply_cb);
    case GM_OP_VT_PING:         return handle_vt_ping(s, cl, op, body, len, reply_cb);
    default:                    return -1;
    }
}
