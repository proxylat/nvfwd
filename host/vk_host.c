#include "vk_host.h"
#include "../proto/nvfwd.h"
#include "log.h"
#include "mon.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *(*vk_gipa_f)(void *inst, const char *name);
typedef void *(*vk_gdpa_f)(void *dev, const char *name);
typedef int32_t (*vk_cinst_f)(const void *ci, const void *al, void **inst);
typedef void (*vk_dinst_f)(void *inst, const void *al);
typedef int32_t (*vk_ephys_f)(void *inst, uint32_t *cnt, void **devs);
typedef void (*vk_pprops_f)(void *phys, void *props);
typedef void (*vk_pmprops_f)(void *phys, void *mprops);
typedef void (*vk_pqprops_f)(void *phys, uint32_t *cnt, void *qprops);
typedef int32_t (*vk_cdev_f)(void *phys, const void *ci, const void *al, void **dev);
typedef void (*vk_ddev_f)(void *dev, const void *al);
typedef int32_t (*vk_dwidle_f)(void *dev);
typedef void (*vk_gqueue_f)(void *dev, uint32_t qf, uint32_t qi, void **q);
typedef int32_t (*vk_amem_f)(void *dev, const void *ai, const void *al, uint64_t *mem);
typedef void (*vk_fmem_f)(void *dev, uint64_t mem, const void *al);
typedef int32_t (*vk_map_f)(void *dev, uint64_t mem, uint64_t off, uint64_t sz,
                            uint32_t fl, void **pp);
typedef void (*vk_unmap_f)(void *dev, uint64_t mem);
typedef int32_t (*vk_range_f)(void *dev, uint32_t cnt, const void *rng);
typedef int32_t (*vk_cbuf_f)(void *dev, const void *ci, const void *al, uint64_t *buf);
typedef void (*vk_dbuf_f)(void *dev, uint64_t buf, const void *al);
typedef void (*vk_bmreq_f)(void *dev, uint64_t buf, void *req);
typedef int32_t (*vk_bbuf_f)(void *dev, uint64_t buf, uint64_t mem, uint64_t off);
typedef int32_t (*vk_ccpool_f)(void *dev, const void *ci, const void *al, uint64_t *pool);
typedef void (*vk_dcpool_f)(void *dev, uint64_t pool, const void *al);
typedef int32_t (*vk_acmds_f)(void *dev, const void *ai, void **cmds);
typedef int32_t (*vk_bcmd_f)(void *cmd, const void *bi);
typedef int32_t (*vk_ecmd_f)(void *cmd);
typedef int32_t (*vk_qsub_f)(void *q, uint32_t cnt, const void *sub, uint64_t fence);
typedef int32_t (*vk_qwidle_f)(void *q);
typedef int32_t (*vk_cfence_f)(void *dev, const void *ci, const void *al, uint64_t *f);
typedef int32_t (*vk_wfence_f)(void *dev, uint32_t cnt, const uint64_t *f,
                               uint32_t all, uint64_t to);
typedef void (*vk_dfence_f)(void *dev, uint64_t f, const void *al);
typedef int32_t (*vk_csmod_f)(void *dev, const void *ci, const void *al, uint64_t *m);
typedef void (*vk_dsmod_f)(void *dev, uint64_t m, const void *al);
typedef int32_t (*vk_cdsl_f)(void *dev, const void *ci, const void *al, uint64_t *l);
typedef void (*vk_ddsl_f)(void *dev, uint64_t l, const void *al);
typedef int32_t (*vk_cplay_f)(void *dev, const void *ci, const void *al, uint64_t *l);
typedef void (*vk_dplay_f)(void *dev, uint64_t l, const void *al);
typedef int32_t (*vk_ccpipe_f)(void *dev, uint64_t cache, uint32_t cnt,
                               const void *ci, const void *al, uint64_t *p);
typedef void (*vk_dpipe_f)(void *dev, uint64_t p, const void *al);
typedef int32_t (*vk_cdpool_f)(void *dev, const void *ci, const void *al, uint64_t *p);
typedef void (*vk_ddpool_f)(void *dev, uint64_t p, const void *al);
typedef int32_t (*vk_adsets_f)(void *dev, const void *ai, uint64_t *sets);
typedef void (*vk_udsets_f)(void *dev, uint32_t wcnt, const void *w,
                            uint32_t ccnt, const void *c);
typedef void (*vk_cbpipe_f)(void *cmd, uint32_t bp, uint64_t p);
typedef void (*vk_cbdset_f)(void *cmd, uint32_t bp, uint64_t lay, uint32_t first,
                            uint32_t scnt, const uint64_t *sets,
                            uint32_t dcnt, const uint32_t *doff);
typedef void (*vk_cdisp_f)(void *cmd, uint32_t x, uint32_t y, uint32_t z);
typedef void (*vk_ccopy_f)(void *cmd, uint64_t src, uint64_t dst,
                           uint32_t cnt, const void *reg);

typedef struct {
    vk_dinst_f dinst;
    vk_ephys_f ephys;
    vk_pprops_f pprops;
    vk_pmprops_f pmprops;
    vk_pqprops_f pqprops;
    vk_cdev_f cdev;
} vk_inst_fn_t;

typedef struct {
    vk_ddev_f ddev;
    vk_dwidle_f dwidle;
    vk_gqueue_f gqueue;
    vk_amem_f amem;
    vk_fmem_f fmem;
    vk_map_f map;
    vk_unmap_f unmap;
    vk_range_f flush;
    vk_range_f inval;
    vk_cbuf_f cbuf;
    vk_dbuf_f dbuf;
    vk_bmreq_f bmreq;
    vk_bbuf_f bbuf;
    vk_ccpool_f ccpool;
    vk_dcpool_f dcpool;
    vk_acmds_f acmds;
    vk_bcmd_f bcmd;
    vk_ecmd_f ecmd;
    vk_qsub_f qsub;
    vk_qwidle_f qwidle;
    vk_cfence_f cfence;
    vk_wfence_f wfence;
    vk_dfence_f dfence;
    vk_csmod_f csmod;
    vk_dsmod_f dsmod;
    vk_cdsl_f cdsl;
    vk_ddsl_f ddsl;
    vk_cplay_f cplay;
    vk_dplay_f dplay;
    vk_ccpipe_f ccpipe;
    vk_dpipe_f dpipe;
    vk_cdpool_f cdpool;
    vk_ddpool_f ddpool;
    vk_adsets_f adsets;
    vk_udsets_f udsets;
    vk_cbpipe_f cbpipe;
    vk_cbdset_f cbdset;
    vk_cdisp_f cdisp;
    vk_ccopy_f ccopy;
} vk_dev_fn_t;

enum {
    VK_K_INST = 1,
    VK_K_PHYS,
    VK_K_DEV,
    VK_K_QUEUE,
    VK_K_MEM,
    VK_K_BUF,
    VK_K_CPOOL,
    VK_K_CMD,
    VK_K_FENCE,
    VK_K_MOD,
    VK_K_DSL,
    VK_K_PLAY,
    VK_K_PIPE,
    VK_K_DPOOL,
    VK_K_DSET
};

typedef struct {
    uint64_t id;
    uint64_t parent;
    uint64_t h_u64;
    uint64_t size;
    void *h_ptr;
    void *extra;
    uint32_t cid;
    int kind;
} vk_ent_t;

static INIT_ONCE vk_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION vk_cs;
static HMODULE vk_dll;
static int vk_avail;
static vk_gipa_f p_gipa;
static vk_gdpa_f p_gdpa;
static vk_cinst_f p_cinst;

static vk_ent_t *vk_tbl;
static uint32_t vk_cnt;
static uint32_t vk_cap;
static uint64_t vk_next_id = 1;

static BOOL CALLBACK vk_init_cb(PINIT_ONCE o, PVOID p, PVOID *c)
{
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&vk_cs);
    vk_dll = LoadLibraryA("vulkan-1.dll");
    if (!vk_dll) {
        log_msg(LOG_INFO, "vk: vulkan-1.dll not found, disabled\n");
        return TRUE;
    }
    p_gipa = (vk_gipa_f)(void *)GetProcAddress(vk_dll, "vkGetInstanceProcAddr");
    p_gdpa = (vk_gdpa_f)(void *)GetProcAddress(vk_dll, "vkGetDeviceProcAddr");
    p_cinst = (vk_cinst_f)(void *)GetProcAddress(vk_dll, "vkCreateInstance");
    if (!p_cinst && p_gipa)
        p_cinst = (vk_cinst_f)p_gipa(NULL, "vkCreateInstance");
    if (p_gipa && p_gdpa && p_cinst) {
        vk_avail = 1;
        log_msg(LOG_INFO, "vk: vulkan-1.dll loaded\n");
    } else {
        log_msg(LOG_ERR, "vk: missing loader entrypoints, disabled\n");
        FreeLibrary(vk_dll);
        vk_dll = NULL;
    }
    return TRUE;
}

static int vk_ensure_init(void)
{
    InitOnceExecuteOnce(&vk_once, vk_init_cb, NULL, NULL);
    return vk_avail;
}

static uint64_t vk_add_ent(uint32_t cid, int kind, uint64_t parent,
                           void *h_ptr, uint64_t h_u64, uint64_t size,
                           void *extra)
{
    uint64_t id;
    EnterCriticalSection(&vk_cs);
    if (vk_cnt >= vk_cap) {
        uint32_t nc = vk_cap ? vk_cap * 2u : 128u;
        vk_ent_t *nb = (vk_ent_t *)realloc(vk_tbl, (size_t)nc * sizeof(vk_ent_t));
        if (!nb) {
            LeaveCriticalSection(&vk_cs);
            return 0;
        }
        vk_tbl = nb;
        vk_cap = nc;
    }
    id = vk_next_id++;
    vk_tbl[vk_cnt].id = id;
    vk_tbl[vk_cnt].parent = parent;
    vk_tbl[vk_cnt].h_u64 = h_u64;
    vk_tbl[vk_cnt].size = size;
    vk_tbl[vk_cnt].h_ptr = h_ptr;
    vk_tbl[vk_cnt].extra = extra;
    vk_tbl[vk_cnt].cid = cid;
    vk_tbl[vk_cnt].kind = kind;
    vk_cnt++;
    LeaveCriticalSection(&vk_cs);
    return id;
}

static int vk_get_ent(uint32_t cid, int kind, uint64_t id, vk_ent_t *out)
{
    uint32_t i;
    if (!id) return -1;
    EnterCriticalSection(&vk_cs);
    for (i = 0; i < vk_cnt; i++) {
        if (vk_tbl[i].id == id && vk_tbl[i].cid == cid &&
            vk_tbl[i].kind == kind) {
            if (out) *out = vk_tbl[i];
            LeaveCriticalSection(&vk_cs);
            return 0;
        }
    }
    LeaveCriticalSection(&vk_cs);
    return -1;
}

static int vk_take_ent(uint32_t cid, int kind, uint64_t id, vk_ent_t *out)
{
    uint32_t i;
    if (!id) return -1;
    EnterCriticalSection(&vk_cs);
    for (i = 0; i < vk_cnt; i++) {
        if (vk_tbl[i].id == id && vk_tbl[i].cid == cid &&
            vk_tbl[i].kind == kind) {
            if (out) *out = vk_tbl[i];
            vk_cnt--;
            vk_tbl[i] = vk_tbl[vk_cnt];
            LeaveCriticalSection(&vk_cs);
            return 0;
        }
    }
    LeaveCriticalSection(&vk_cs);
    return -1;
}

static void vk_purge_children(uint32_t cid, uint64_t parent)
{
    uint32_t i = 0;
    EnterCriticalSection(&vk_cs);
    while (i < vk_cnt) {
        if (vk_tbl[i].cid == cid && vk_tbl[i].parent == parent &&
            (vk_tbl[i].kind == VK_K_QUEUE || vk_tbl[i].kind == VK_K_CMD ||
             vk_tbl[i].kind == VK_K_DSET || vk_tbl[i].kind == VK_K_PHYS)) {
            vk_cnt--;
            vk_tbl[i] = vk_tbl[vk_cnt];
            continue;
        }
        i++;
    }
    LeaveCriticalSection(&vk_cs);
}

static void vk_fill_inst_fn(void *inst, vk_inst_fn_t *fn)
{
    memset(fn, 0, sizeof *fn);
    fn->dinst = (vk_dinst_f)p_gipa(inst, "vkDestroyInstance");
    fn->ephys = (vk_ephys_f)p_gipa(inst, "vkEnumeratePhysicalDevices");
    fn->pprops = (vk_pprops_f)p_gipa(inst, "vkGetPhysicalDeviceProperties");
    fn->pmprops = (vk_pmprops_f)p_gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    fn->pqprops = (vk_pqprops_f)p_gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    fn->cdev = (vk_cdev_f)p_gipa(inst, "vkCreateDevice");
}

static void vk_fill_dev_fn(void *dev, vk_dev_fn_t *fn)
{
    memset(fn, 0, sizeof *fn);
    fn->ddev = (vk_ddev_f)p_gdpa(dev, "vkDestroyDevice");
    fn->dwidle = (vk_dwidle_f)p_gdpa(dev, "vkDeviceWaitIdle");
    fn->gqueue = (vk_gqueue_f)p_gdpa(dev, "vkGetDeviceQueue");
    fn->amem = (vk_amem_f)p_gdpa(dev, "vkAllocateMemory");
    fn->fmem = (vk_fmem_f)p_gdpa(dev, "vkFreeMemory");
    fn->map = (vk_map_f)p_gdpa(dev, "vkMapMemory");
    fn->unmap = (vk_unmap_f)p_gdpa(dev, "vkUnmapMemory");
    fn->flush = (vk_range_f)p_gdpa(dev, "vkFlushMappedMemoryRanges");
    fn->inval = (vk_range_f)p_gdpa(dev, "vkInvalidateMappedMemoryRanges");
    fn->cbuf = (vk_cbuf_f)p_gdpa(dev, "vkCreateBuffer");
    fn->dbuf = (vk_dbuf_f)p_gdpa(dev, "vkDestroyBuffer");
    fn->bmreq = (vk_bmreq_f)p_gdpa(dev, "vkGetBufferMemoryRequirements");
    fn->bbuf = (vk_bbuf_f)p_gdpa(dev, "vkBindBufferMemory");
    fn->ccpool = (vk_ccpool_f)p_gdpa(dev, "vkCreateCommandPool");
    fn->dcpool = (vk_dcpool_f)p_gdpa(dev, "vkDestroyCommandPool");
    fn->acmds = (vk_acmds_f)p_gdpa(dev, "vkAllocateCommandBuffers");
    fn->bcmd = (vk_bcmd_f)p_gdpa(dev, "vkBeginCommandBuffer");
    fn->ecmd = (vk_ecmd_f)p_gdpa(dev, "vkEndCommandBuffer");
    fn->qsub = (vk_qsub_f)p_gdpa(dev, "vkQueueSubmit");
    fn->qwidle = (vk_qwidle_f)p_gdpa(dev, "vkQueueWaitIdle");
    fn->cfence = (vk_cfence_f)p_gdpa(dev, "vkCreateFence");
    fn->wfence = (vk_wfence_f)p_gdpa(dev, "vkWaitForFences");
    fn->dfence = (vk_dfence_f)p_gdpa(dev, "vkDestroyFence");
    fn->csmod = (vk_csmod_f)p_gdpa(dev, "vkCreateShaderModule");
    fn->dsmod = (vk_dsmod_f)p_gdpa(dev, "vkDestroyShaderModule");
    fn->cdsl = (vk_cdsl_f)p_gdpa(dev, "vkCreateDescriptorSetLayout");
    fn->ddsl = (vk_ddsl_f)p_gdpa(dev, "vkDestroyDescriptorSetLayout");
    fn->cplay = (vk_cplay_f)p_gdpa(dev, "vkCreatePipelineLayout");
    fn->dplay = (vk_dplay_f)p_gdpa(dev, "vkDestroyPipelineLayout");
    fn->ccpipe = (vk_ccpipe_f)p_gdpa(dev, "vkCreateComputePipelines");
    fn->dpipe = (vk_dpipe_f)p_gdpa(dev, "vkDestroyPipeline");
    fn->cdpool = (vk_cdpool_f)p_gdpa(dev, "vkCreateDescriptorPool");
    fn->ddpool = (vk_ddpool_f)p_gdpa(dev, "vkDestroyDescriptorPool");
    fn->adsets = (vk_adsets_f)p_gdpa(dev, "vkAllocateDescriptorSets");
    fn->udsets = (vk_udsets_f)p_gdpa(dev, "vkUpdateDescriptorSets");
    fn->cbpipe = (vk_cbpipe_f)p_gdpa(dev, "vkCmdBindPipeline");
    fn->cbdset = (vk_cbdset_f)p_gdpa(dev, "vkCmdBindDescriptorSets");
    fn->cdisp = (vk_cdisp_f)p_gdpa(dev, "vkCmdDispatch");
    fn->ccopy = (vk_ccopy_f)p_gdpa(dev, "vkCmdCopyBuffer");
}

static void vk_destroy_one(const vk_ent_t *e, const vk_dev_fn_t *fn,
                           void *dev, gm_client_t *cl)
{
    if (!fn) return;
    switch (e->kind) {
    case VK_K_PIPE:  if (fn->dpipe)  fn->dpipe(dev, e->h_u64, NULL);  break;
    case VK_K_PLAY:  if (fn->dplay)  fn->dplay(dev, e->h_u64, NULL);  break;
    case VK_K_DPOOL: if (fn->ddpool) fn->ddpool(dev, e->h_u64, NULL); break;
    case VK_K_DSL:   if (fn->ddsl)   fn->ddsl(dev, e->h_u64, NULL);   break;
    case VK_K_MOD:   if (fn->dsmod)  fn->dsmod(dev, e->h_u64, NULL);  break;
    case VK_K_FENCE: if (fn->dfence) fn->dfence(dev, e->h_u64, NULL); break;
    case VK_K_CPOOL: if (fn->dcpool) fn->dcpool(dev, e->h_u64, NULL); break;
    case VK_K_BUF:   if (fn->dbuf)   fn->dbuf(dev, e->h_u64, NULL);   break;
    case VK_K_MEM:
        if (fn->fmem) fn->fmem(dev, e->h_u64, NULL);
        if (cl) {
            guard_lock();
            guard_sub_alloc(cl, e->size);
            guard_unlock();
        }
        break;
    default: break;
    }
}

void vk_host_client_free(gm_client_t *cl)
{
    static const int order[] = {
        VK_K_PIPE, VK_K_PLAY, VK_K_DPOOL, VK_K_DSL, VK_K_MOD,
        VK_K_FENCE, VK_K_CPOOL, VK_K_BUF, VK_K_MEM
    };
    uint32_t cid, i, pass, n = 0;
    vk_ent_t *snap = NULL;
    if (!cl || !vk_avail) return;
    cid = cl->id;
    EnterCriticalSection(&vk_cs);
    if (vk_cnt) {
        snap = (vk_ent_t *)malloc((size_t)vk_cnt * sizeof(vk_ent_t));
        if (snap) {
            i = 0;
            while (i < vk_cnt) {
                if (vk_tbl[i].cid == cid) {
                    snap[n++] = vk_tbl[i];
                    vk_cnt--;
                    vk_tbl[i] = vk_tbl[vk_cnt];
                    continue;
                }
                i++;
            }
        }
    }
    LeaveCriticalSection(&vk_cs);
    if (!snap || n == 0) { free(snap); return; }

    for (i = 0; i < n; i++) {
        if (snap[i].kind == VK_K_DEV && snap[i].extra) {
            vk_dev_fn_t *fn = (vk_dev_fn_t *)snap[i].extra;
            if (fn->dwidle) fn->dwidle(snap[i].h_ptr);
        }
    }
    for (pass = 0; pass < sizeof order / sizeof order[0]; pass++) {
        for (i = 0; i < n; i++) {
            uint32_t j;
            if (snap[i].kind != order[pass]) continue;
            for (j = 0; j < n; j++) {
                if (snap[j].kind == VK_K_DEV && snap[j].id == snap[i].parent) {
                    vk_destroy_one(&snap[i], (vk_dev_fn_t *)snap[j].extra,
                                   snap[j].h_ptr, cl);
                    break;
                }
            }
        }
    }
    for (i = 0; i < n; i++) {
        if (snap[i].kind == VK_K_DEV) {
            vk_dev_fn_t *fn = (vk_dev_fn_t *)snap[i].extra;
            if (fn && fn->ddev) fn->ddev(snap[i].h_ptr, NULL);
            free(fn);
        }
    }
    for (i = 0; i < n; i++) {
        if (snap[i].kind == VK_K_INST) {
            vk_inst_fn_t *fn = (vk_inst_fn_t *)snap[i].extra;
            if (fn && fn->dinst) fn->dinst(snap[i].h_ptr, NULL);
            free(fn);
        }
    }
    log_msg(LOG_INFO, "vk: client #%u cleaned %u objects\n", cid, n);
    free(snap);
}

const char *vk_op_name(uint32_t op)
{
    switch (op) {
    case GM_OP_VK_CREATE_INSTANCE:          return "VK_CREATE_INSTANCE";
    case GM_OP_VK_DESTROY_INSTANCE:         return "VK_DESTROY_INSTANCE";
    case GM_OP_VK_ENUM_PHYS_DEVS:           return "VK_ENUM_PHYS_DEVS";
    case GM_OP_VK_GET_PHYS_PROPS:           return "VK_GET_PHYS_PROPS";
    case GM_OP_VK_GET_PHYS_MEM_PROPS:       return "VK_GET_PHYS_MEM_PROPS";
    case GM_OP_VK_GET_PHYS_QUEUE_PROPS:     return "VK_GET_PHYS_QUEUE_PROPS";
    case GM_OP_VK_CREATE_DEVICE:            return "VK_CREATE_DEVICE";
    case GM_OP_VK_DESTROY_DEVICE:           return "VK_DESTROY_DEVICE";
    case GM_OP_VK_GET_DEVICE_QUEUE:         return "VK_GET_DEVICE_QUEUE";
    case GM_OP_VK_ALLOC_MEM:                return "VK_ALLOC_MEM";
    case GM_OP_VK_FREE_MEM:                 return "VK_FREE_MEM";
    case GM_OP_VK_MEM_UPLOAD:               return "VK_MEM_UPLOAD";
    case GM_OP_VK_MEM_DOWNLOAD:             return "VK_MEM_DOWNLOAD";
    case GM_OP_VK_CREATE_BUFFER:            return "VK_CREATE_BUFFER";
    case GM_OP_VK_DESTROY_BUFFER:           return "VK_DESTROY_BUFFER";
    case GM_OP_VK_GET_BUF_MEM_REQ:          return "VK_GET_BUF_MEM_REQ";
    case GM_OP_VK_BIND_BUF_MEM:             return "VK_BIND_BUF_MEM";
    case GM_OP_VK_CREATE_CMD_POOL:          return "VK_CREATE_CMD_POOL";
    case GM_OP_VK_DESTROY_CMD_POOL:         return "VK_DESTROY_CMD_POOL";
    case GM_OP_VK_ALLOC_CMD_BUFS:           return "VK_ALLOC_CMD_BUFS";
    case GM_OP_VK_BEGIN_CMD_BUF:            return "VK_BEGIN_CMD_BUF";
    case GM_OP_VK_END_CMD_BUF:              return "VK_END_CMD_BUF";
    case GM_OP_VK_QUEUE_SUBMIT:             return "VK_QUEUE_SUBMIT";
    case GM_OP_VK_QUEUE_WAIT_IDLE:          return "VK_QUEUE_WAIT_IDLE";
    case GM_OP_VK_CREATE_FENCE:             return "VK_CREATE_FENCE";
    case GM_OP_VK_WAIT_FENCES:              return "VK_WAIT_FENCES";
    case GM_OP_VK_DESTROY_FENCE:            return "VK_DESTROY_FENCE";
    case GM_OP_VK_CREATE_SHADER_MOD:        return "VK_CREATE_SHADER_MOD";
    case GM_OP_VK_DESTROY_SHADER_MOD:       return "VK_DESTROY_SHADER_MOD";
    case GM_OP_VK_CREATE_DESC_SET_LAYOUT:   return "VK_CREATE_DESC_SET_LAYOUT";
    case GM_OP_VK_CREATE_PIPELINE_LAYOUT:   return "VK_CREATE_PIPELINE_LAYOUT";
    case GM_OP_VK_CREATE_COMPUTE_PIPELINES: return "VK_CREATE_COMPUTE_PIPELINES";
    case GM_OP_VK_CREATE_DESC_POOL:         return "VK_CREATE_DESC_POOL";
    case GM_OP_VK_ALLOC_DESC_SETS:          return "VK_ALLOC_DESC_SETS";
    case GM_OP_VK_UPDATE_DESC_SETS:         return "VK_UPDATE_DESC_SETS";
    case GM_OP_VK_CMD_BIND_PIPELINE:        return "VK_CMD_BIND_PIPELINE";
    case GM_OP_VK_CMD_BIND_DESC_SETS:       return "VK_CMD_BIND_DESC_SETS";
    case GM_OP_VK_CMD_DISPATCH:             return "VK_CMD_DISPATCH";
    case GM_OP_VK_CMD_COPY_BUFFER:          return "VK_CMD_COPY_BUFFER";
    default:                                return "VK_UNKNOWN";
    }
}

/* Vulkan ABI structs matching Win64 x86_64 C layout. */
typedef struct {
    uint32_t sType;
    const void *pNext;
    const char *pAppName;
    uint32_t appVer;
    const char *pEngName;
    uint32_t engVer;
    uint32_t apiVer;
} vk_app_info_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    const vk_app_info_t *pAppInfo;
    uint32_t layerCnt;
    const char *const *ppLayers;
    uint32_t extCnt;
    const char *const *ppExts;
} vk_inst_ci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t qf;
    uint32_t qcnt;
    const float *pPrio;
} vk_dev_qci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t qciCnt;
    const vk_dev_qci_t *pQci;
    uint32_t layerCnt;
    const char *const *ppLayers;
    uint32_t extCnt;
    const char *const *ppExts;
    const void *pFeatures;
} vk_dev_ci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint64_t size;
    uint32_t memType;
} vk_mem_ai_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint64_t mem;
    uint64_t offset;
    uint64_t size;
} vk_mem_rng_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    uint64_t size;
    uint32_t usage;
    uint32_t sharing;
    uint32_t qfCnt;
    const uint32_t *pQfs;
} vk_buf_ci_t;

typedef struct {
    uint64_t size;
    uint64_t alignment;
    uint32_t memTypeBits;
    uint32_t pad;
} vk_mem_req_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t qf;
} vk_cpool_ci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint64_t pool;
    uint32_t level;
    uint32_t cnt;
} vk_cmd_ai_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    const void *pInh;
} vk_cmd_bi_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t waitCnt;
    const uint64_t *pWait;
    const uint32_t *pMask;
    uint32_t cmdCnt;
    void *const *pCmds;
    uint32_t sigCnt;
    const uint64_t *pSig;
} vk_submit_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
} vk_fence_ci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    size_t codeSize;
    const uint32_t *pCode;
} vk_smod_ci_t;

typedef struct {
    uint32_t binding;
    uint32_t descType;
    uint32_t descCnt;
    uint32_t stages;
    const void *pSamplers;
} vk_dsl_bind_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t bindCnt;
    const vk_dsl_bind_t *pBinds;
} vk_dsl_ci_t;

typedef struct {
    uint32_t stages;
    uint32_t offset;
    uint32_t size;
} vk_push_rng_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t setCnt;
    const uint64_t *pSets;
    uint32_t pushCnt;
    const vk_push_rng_t *pPush;
} vk_play_ci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t stage;
    uint64_t mod;
    const char *pName;
    const void *pSpec;
} vk_pstage_ci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    vk_pstage_ci_t stage;
    uint64_t layout;
    uint64_t basePipe;
    int32_t baseIdx;
} vk_cpipe_ci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t maxSets;
    uint32_t szCnt;
    const gm_vk_pool_sz_t *pSz;
} vk_dpool_ci_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint64_t pool;
    uint32_t cnt;
    const uint64_t *pLays;
} vk_dset_ai_t;

typedef struct {
    uint64_t buf;
    uint64_t offset;
    uint64_t range;
} vk_dbuf_info_t;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint64_t dstSet;
    uint32_t dstBind;
    uint32_t dstArr;
    uint32_t cnt;
    uint32_t type;
    const void *pImg;
    const vk_dbuf_info_t *pBuf;
    const void *pTex;
} vk_wdesc_t;

static int vk_set_resp(uint8_t *rbuf, uint32_t rcap, uint32_t *rlen,
                       const void *src, uint32_t sz)
{
    if (sz > rcap) return -1;
    memcpy(rbuf, src, sz);
    *rlen = sz;
    return 0;
}

static int vk_ret_rc(uint8_t *rbuf, uint32_t rcap, uint32_t *rlen,
                     int32_t status, int32_t vk_rc)
{
    gm_resp_vk_rc_t r;
    r.status = status;
    r.vk_rc = vk_rc;
    return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
}

static int vk_ret_h(uint8_t *rbuf, uint32_t rcap, uint32_t *rlen,
                    int32_t status, int32_t vk_rc, uint64_t handle)
{
    gm_resp_vk_handle_t r;
    r.status = status;
    r.vk_rc = vk_rc;
    r.handle = handle;
    return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
}

static int vk_get_dev(uint32_t cid, uint64_t dev_id, vk_ent_t *dev_e,
                      const vk_dev_fn_t **fn_out)
{
    if (vk_get_ent(cid, VK_K_DEV, dev_id, dev_e) != 0 || !dev_e->extra)
        return -1;
    *fn_out = (const vk_dev_fn_t *)dev_e->extra;
    return 0;
}

int vk_host_dispatch(gm_client_t *cl, uint32_t op, const uint8_t *body,
                     uint32_t len, uint8_t *rbuf, uint32_t rcap,
                     uint32_t *rlen, void **xd_out, uint32_t *xdlen)
{
    uint32_t cid = cl ? cl->id : 0;
    *rlen = 0;
    *xd_out = NULL;
    *xdlen = 0;
    if (!vk_ensure_init())
        return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);

    switch (op) {
    case GM_OP_VK_CREATE_INSTANCE: {
        const gm_req_vk_create_inst_t *q = (const gm_req_vk_create_inst_t *)body;
        vk_app_info_t app;
        vk_inst_ci_t ci;
        char an[65], en[65];
        void *inst = NULL;
        vk_inst_fn_t *fn;
        uint64_t id;
        int32_t vrc;
        if (len != sizeof *q)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        memcpy(an, q->app_name, 64); an[64] = 0;
        memcpy(en, q->engine_name, 64); en[64] = 0;
        memset(&app, 0, sizeof app);
        app.sType = 0;
        app.pAppName = an[0] ? an : "nvFwd";
        app.appVer = q->app_ver;
        app.pEngName = en[0] ? en : "nvFwd";
        app.engVer = q->engine_ver;
        app.apiVer = q->api_ver ? q->api_ver : ((1u << 22) | (2u << 12));
        memset(&ci, 0, sizeof ci);
        ci.sType = 1;
        ci.flags = q->flags;
        ci.pAppInfo = &app;
        vrc = p_cinst(&ci, NULL, &inst);
        if (vrc != 0 || !inst)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        fn = (vk_inst_fn_t *)malloc(sizeof *fn);
        if (!fn) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_QUOTA, -1, 0);
        vk_fill_inst_fn(inst, fn);
        id = vk_add_ent(cid, VK_K_INST, 0, inst, 0, 0, fn);
        if (!id) {
            if (fn->dinst) fn->dinst(inst, NULL);
            free(fn);
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_QUOTA, -1, 0);
        }
        return vk_ret_h(rbuf, rcap, rlen, GM_OK, 0, id);
    }
    case GM_OP_VK_DESTROY_INSTANCE: {
        const gm_req_vk_h1_t *q = (const gm_req_vk_h1_t *)body;
        vk_ent_t e;
        if (len != sizeof *q) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (vk_take_ent(cid, VK_K_INST, q->handle, &e) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        vk_purge_children(cid, q->handle);
        if (e.extra) {
            vk_inst_fn_t *fn = (vk_inst_fn_t *)e.extra;
            if (fn->dinst) fn->dinst(e.h_ptr, NULL);
            free(fn);
        }
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_ENUM_PHYS_DEVS: {
        const gm_req_vk_h1_t *q = (const gm_req_vk_h1_t *)body;
        gm_resp_vk_handles_t r;
        vk_ent_t ie;
        vk_inst_fn_t *fn;
        void *devs[GM_VK_MAX_ITEMS];
        uint32_t cnt = GM_VK_MAX_ITEMS, i;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q || vk_get_ent(cid, VK_K_INST, q->handle, &ie) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        fn = (vk_inst_fn_t *)ie.extra;
        if (!fn || !fn->ephys)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        r.vk_rc = fn->ephys(ie.h_ptr, &cnt, devs);
        if (r.vk_rc < 0) {
            r.status = GM_OK;
            return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
        }
        if (cnt > GM_VK_MAX_ITEMS) cnt = GM_VK_MAX_ITEMS;
        for (i = 0; i < cnt; i++) {
            r.handles[i] = vk_add_ent(cid, VK_K_PHYS, q->handle, devs[i], 0, 0, fn);
            if (!r.handles[i]) break;
            r.count++;
        }
        r.status = GM_OK;
        return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
    }
    case GM_OP_VK_GET_PHYS_PROPS: {
        const gm_req_vk_h1_t *q = (const gm_req_vk_h1_t *)body;
        gm_resp_vk_phys_props_t r;
        uint8_t buf[1024];
        vk_ent_t pe;
        vk_inst_fn_t *fn;
        memset(&r, 0, sizeof r);
        memset(buf, 0, sizeof buf);
        if (len != sizeof *q || vk_get_ent(cid, VK_K_PHYS, q->handle, &pe) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        fn = (vk_inst_fn_t *)pe.extra;
        if (!fn || !fn->pprops)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        fn->pprops(pe.h_ptr, buf);
        memcpy(r.raw, buf, sizeof r.raw);
        {
            const char *fname = guard_mask_name();
            if (fname) {
                memset(r.raw + 20, 0, 256);
                snprintf((char *)(r.raw + 20), 256, "%s", fname);
            }
            if (g_cfg.mask_ids || g_cfg.mask_info) {
                memset(r.raw + 4, 0, 4);   /* driverVersion */
                memset(r.raw + 12, 0, 4);  /* deviceID */
                memset(r.raw + 276, 0, 16); /* pipelineCacheUUID */
            }
        }
        r.status = GM_OK;
        return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
    }
    case GM_OP_VK_GET_PHYS_MEM_PROPS: {
        const gm_req_vk_h1_t *q = (const gm_req_vk_h1_t *)body;
        gm_resp_vk_mem_props_t r;
        vk_ent_t pe;
        vk_inst_fn_t *fn;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q || vk_get_ent(cid, VK_K_PHYS, q->handle, &pe) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        fn = (vk_inst_fn_t *)pe.extra;
        if (!fn || !fn->pmprops)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        fn->pmprops(pe.h_ptr, &r.mem);
        if (g_cfg.mask_vram || g_cfg.mask_info) {
            uint64_t mt = 0;
            uint32_t hi;
            guard_mask_mem(cl, &mt, NULL);
            for (hi = 0; hi < r.mem.mem_heap_count && hi < 16u; hi++) {
                if ((r.mem.mem_heaps[hi].flags & 1u) != 0)
                    r.mem.mem_heaps[hi].size = mt;
            }
        }
        r.status = GM_OK;
        return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
    }
    case GM_OP_VK_GET_PHYS_QUEUE_PROPS: {
        const gm_req_vk_h1_t *q = (const gm_req_vk_h1_t *)body;
        gm_resp_vk_queue_props_t r;
        vk_ent_t pe;
        vk_inst_fn_t *fn;
        uint32_t cnt = GM_VK_MAX_ITEMS;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q || vk_get_ent(cid, VK_K_PHYS, q->handle, &pe) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        fn = (vk_inst_fn_t *)pe.extra;
        if (!fn || !fn->pqprops)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        fn->pqprops(pe.h_ptr, &cnt, NULL);
        if (cnt > GM_VK_MAX_ITEMS) cnt = GM_VK_MAX_ITEMS;
        fn->pqprops(pe.h_ptr, &cnt, r.queues);
        r.count = cnt;
        r.status = GM_OK;
        return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
    }
    case GM_OP_VK_CREATE_DEVICE: {
        const gm_req_vk_create_dev_t *q = (const gm_req_vk_create_dev_t *)body;
        vk_ent_t pe;
        vk_inst_fn_t *ifn;
        vk_dev_qci_t qci;
        vk_dev_ci_t ci;
        void *dev = NULL;
        vk_dev_fn_t *dfn;
        uint64_t id;
        int32_t vrc;
        if (len != sizeof *q || q->queue_count == 0 ||
            q->queue_count > GM_VK_MAX_ITEMS ||
            vk_get_ent(cid, VK_K_PHYS, q->phys, &pe) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        ifn = (vk_inst_fn_t *)pe.extra;
        if (!ifn || !ifn->cdev)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        memset(&qci, 0, sizeof qci);
        qci.sType = 2;
        qci.qf = q->queue_family;
        qci.qcnt = q->queue_count;
        qci.pPrio = q->priorities;
        memset(&ci, 0, sizeof ci);
        ci.sType = 3;
        ci.flags = q->flags;
        ci.qciCnt = 1;
        ci.pQci = &qci;
        vrc = ifn->cdev(pe.h_ptr, &ci, NULL, &dev);
        if (vrc != 0 || !dev)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        dfn = (vk_dev_fn_t *)malloc(sizeof *dfn);
        if (!dfn) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_QUOTA, -1, 0);
        vk_fill_dev_fn(dev, dfn);
        id = vk_add_ent(cid, VK_K_DEV, q->phys, dev, 0, 0, dfn);
        if (!id) {
            if (dfn->ddev) dfn->ddev(dev, NULL);
            free(dfn);
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_QUOTA, -1, 0);
        }
        return vk_ret_h(rbuf, rcap, rlen, GM_OK, 0, id);
    }
    case GM_OP_VK_DESTROY_DEVICE: {
        const gm_req_vk_h1_t *q = (const gm_req_vk_h1_t *)body;
        vk_ent_t de;
        if (len != sizeof *q || vk_take_ent(cid, VK_K_DEV, q->handle, &de) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        vk_purge_children(cid, q->handle);
        if (de.extra) {
            vk_dev_fn_t *fn = (vk_dev_fn_t *)de.extra;
            if (fn->dwidle) fn->dwidle(de.h_ptr);
            if (fn->ddev) fn->ddev(de.h_ptr, NULL);
            free(fn);
        }
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_GET_DEVICE_QUEUE: {
        const gm_req_vk_get_queue_t *q = (const gm_req_vk_get_queue_t *)body;
        vk_ent_t de;
        const vk_dev_fn_t *fn;
        void *qh = NULL;
        uint64_t id;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->gqueue)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        fn->gqueue(de.h_ptr, q->queue_family, q->queue_index, &qh);
        if (!qh) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        id = vk_add_ent(cid, VK_K_QUEUE, q->dev, qh, 0, 0, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_ALLOC_MEM: {
        const gm_req_vk_alloc_mem_t *q = (const gm_req_vk_alloc_mem_t *)body;
        vk_ent_t de;
        const vk_dev_fn_t *fn;
        vk_mem_ai_t ai;
        uint64_t mem = 0, id;
        int32_t qrc, vrc;
        if (len != sizeof *q || q->size == 0 ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->amem || !fn->fmem)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        guard_lock();
        qrc = guard_chk_alloc(cl, q->size);
        guard_unlock();
        if (qrc == GM_OK) qrc = mon_chk_vram_dev(0, q->size);
        if (qrc != GM_OK)
            return vk_ret_h(rbuf, rcap, rlen, qrc, 0, 0);
        memset(&ai, 0, sizeof ai);
        ai.sType = 5;
        ai.size = q->size;
        ai.memType = q->mem_type_idx;
        vrc = fn->amem(de.h_ptr, &ai, NULL, &mem);
        if (vrc != 0 || !mem)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        guard_lock();
        qrc = guard_chk_alloc(cl, q->size);
        if (qrc == GM_OK) guard_add_alloc(cl, q->size);
        guard_unlock();
        if (qrc != GM_OK) {
            fn->fmem(de.h_ptr, mem, NULL);
            return vk_ret_h(rbuf, rcap, rlen, qrc, 0, 0);
        }
        id = vk_add_ent(cid, VK_K_MEM, q->dev, NULL, mem, q->size, NULL);
        if (!id) {
            fn->fmem(de.h_ptr, mem, NULL);
            guard_lock();
            guard_sub_alloc(cl, q->size);
            guard_unlock();
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_QUOTA, -1, 0);
        }
        return vk_ret_h(rbuf, rcap, rlen, GM_OK, 0, id);
    }
    case GM_OP_VK_FREE_MEM: {
        const gm_req_vk_h2_t *q = (const gm_req_vk_h2_t *)body;
        vk_ent_t de, me;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_take_ent(cid, VK_K_MEM, q->handle, &me) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (fn->fmem) fn->fmem(de.h_ptr, me.h_u64, NULL);
        guard_lock();
        guard_sub_alloc(cl, me.size);
        guard_unlock();
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_MEM_UPLOAD: {
        const gm_req_vk_mem_xfer_t *q = (const gm_req_vk_mem_xfer_t *)body;
        vk_ent_t de, me;
        const vk_dev_fn_t *fn;
        void *mp = NULL;
        int32_t vrc;
        if (len < sizeof *q || q->size == 0 || q->size > GM_MAX_XFER_BYTES ||
            len != sizeof *q + (uint32_t)q->size ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_get_ent(cid, VK_K_MEM, q->mem, &me) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (q->offset > me.size || q->size > me.size - q->offset)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->map || !fn->unmap)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        vrc = fn->map(de.h_ptr, me.h_u64, q->offset, q->size, 0, &mp);
        if (vrc != 0 || !mp) return vk_ret_rc(rbuf, rcap, rlen, GM_OK, vrc);
        memcpy(mp, body + sizeof *q, (size_t)q->size);
        if (fn->flush && q->offset == 0) {
            vk_mem_rng_t rng = { 6, NULL, me.h_u64, 0, ~(uint64_t)0 };
            fn->flush(de.h_ptr, 1, &rng);
        }
        fn->unmap(de.h_ptr, me.h_u64);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_MEM_DOWNLOAD: {
        const gm_req_vk_mem_xfer_t *q = (const gm_req_vk_mem_xfer_t *)body;
        gm_resp_vk_mem_dl_t r;
        vk_ent_t de, me;
        const vk_dev_fn_t *fn;
        void *mp = NULL, *tmp;
        int32_t vrc;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q || q->size == 0 || q->size > GM_MAX_XFER_BYTES ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_get_ent(cid, VK_K_MEM, q->mem, &me) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (q->offset > me.size || q->size > me.size - q->offset)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->map || !fn->unmap)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        tmp = malloc((size_t)q->size);
        if (!tmp) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_QUOTA, -1);
        vrc = fn->map(de.h_ptr, me.h_u64, q->offset, q->size, 0, &mp);
        if (vrc != 0 || !mp) {
            free(tmp);
            r.status = GM_OK;
            r.vk_rc = vrc;
            return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
        }
        if (fn->inval && q->offset == 0) {
            vk_mem_rng_t rng = { 6, NULL, me.h_u64, 0, ~(uint64_t)0 };
            fn->inval(de.h_ptr, 1, &rng);
        }
        memcpy(tmp, mp, (size_t)q->size);
        fn->unmap(de.h_ptr, me.h_u64);
        r.status = GM_OK;
        r.size = q->size;
        *xd_out = tmp;
        *xdlen = (uint32_t)q->size;
        return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
    }
    case GM_OP_VK_CREATE_BUFFER: {
        const gm_req_vk_create_buf_t *q = (const gm_req_vk_create_buf_t *)body;
        vk_ent_t de;
        const vk_dev_fn_t *fn;
        vk_buf_ci_t ci;
        uint64_t buf = 0, id;
        int32_t vrc;
        if (len != sizeof *q || q->size == 0 ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->cbuf) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        memset(&ci, 0, sizeof ci);
        ci.sType = 12;
        ci.flags = q->flags;
        ci.size = q->size;
        ci.usage = q->usage;
        ci.sharing = q->sharing_mode;
        vrc = fn->cbuf(de.h_ptr, &ci, NULL, &buf);
        if (vrc != 0 || !buf)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        id = vk_add_ent(cid, VK_K_BUF, q->dev, NULL, buf, q->size, NULL);
        if (!id && fn->dbuf) fn->dbuf(de.h_ptr, buf, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_DESTROY_BUFFER: {
        const gm_req_vk_h2_t *q = (const gm_req_vk_h2_t *)body;
        vk_ent_t de, be;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_take_ent(cid, VK_K_BUF, q->handle, &be) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (fn->dbuf) fn->dbuf(de.h_ptr, be.h_u64, NULL);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_GET_BUF_MEM_REQ: {
        const gm_req_vk_h2_t *q = (const gm_req_vk_h2_t *)body;
        gm_resp_vk_mem_req_t r;
        vk_ent_t de, be;
        const vk_dev_fn_t *fn;
        vk_mem_req_t mr;
        memset(&r, 0, sizeof r);
        memset(&mr, 0, sizeof mr);
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_get_ent(cid, VK_K_BUF, q->handle, &be) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->bmreq) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        fn->bmreq(de.h_ptr, be.h_u64, &mr);
        r.status = GM_OK;
        r.size = mr.size;
        r.alignment = mr.alignment;
        r.mem_type_bits = mr.memTypeBits;
        return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
    }
    case GM_OP_VK_BIND_BUF_MEM: {
        const gm_req_vk_bind_buf_t *q = (const gm_req_vk_bind_buf_t *)body;
        vk_ent_t de, be, me;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_get_ent(cid, VK_K_BUF, q->buf, &be) != 0 ||
            vk_get_ent(cid, VK_K_MEM, q->mem, &me) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->bbuf) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK,
                         fn->bbuf(de.h_ptr, be.h_u64, me.h_u64, q->offset));
    }
    case GM_OP_VK_CREATE_CMD_POOL: {
        const gm_req_vk_create_cpool_t *q = (const gm_req_vk_create_cpool_t *)body;
        vk_ent_t de;
        const vk_dev_fn_t *fn;
        vk_cpool_ci_t ci;
        uint64_t pool = 0, id;
        int32_t vrc;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->ccpool) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        memset(&ci, 0, sizeof ci);
        ci.sType = 39;
        ci.flags = q->flags;
        ci.qf = q->queue_family;
        vrc = fn->ccpool(de.h_ptr, &ci, NULL, &pool);
        if (vrc != 0 || !pool)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        id = vk_add_ent(cid, VK_K_CPOOL, q->dev, NULL, pool, 0, NULL);
        if (!id && fn->dcpool) fn->dcpool(de.h_ptr, pool, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_DESTROY_CMD_POOL: {
        const gm_req_vk_h2_t *q = (const gm_req_vk_h2_t *)body;
        vk_ent_t de, pe;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_take_ent(cid, VK_K_CPOOL, q->handle, &pe) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        vk_purge_children(cid, q->handle);
        if (fn->dcpool) fn->dcpool(de.h_ptr, pe.h_u64, NULL);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_ALLOC_CMD_BUFS: {
        const gm_req_vk_alloc_cmds_t *q = (const gm_req_vk_alloc_cmds_t *)body;
        gm_resp_vk_handles_t r;
        vk_ent_t de, pe;
        const vk_dev_fn_t *fn;
        vk_cmd_ai_t ai;
        void *cmds[GM_VK_MAX_ITEMS];
        uint32_t i;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q || q->count == 0 || q->count > GM_VK_MAX_ITEMS ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_get_ent(cid, VK_K_CPOOL, q->pool, &pe) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->acmds) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        memset(&ai, 0, sizeof ai);
        ai.sType = 40;
        ai.pool = pe.h_u64;
        ai.level = q->level;
        ai.cnt = q->count;
        r.vk_rc = fn->acmds(de.h_ptr, &ai, cmds);
        if (r.vk_rc != 0) {
            r.status = GM_OK;
            return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
        }
        for (i = 0; i < q->count; i++) {
            r.handles[i] = vk_add_ent(cid, VK_K_CMD, q->dev, cmds[i],
                                      q->pool, 0, NULL);
            if (!r.handles[i]) break;
            r.count++;
        }
        r.status = GM_OK;
        return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
    }
    case GM_OP_VK_BEGIN_CMD_BUF: {
        const gm_req_vk_begin_cmd_t *q = (const gm_req_vk_begin_cmd_t *)body;
        vk_ent_t ce, de;
        const vk_dev_fn_t *fn;
        vk_cmd_bi_t bi;
        if (len != sizeof *q || vk_get_ent(cid, VK_K_CMD, q->cmd, &ce) != 0 ||
            vk_get_dev(cid, ce.parent, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->bcmd) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        memset(&bi, 0, sizeof bi);
        bi.sType = 42;
        bi.flags = q->flags;
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, fn->bcmd(ce.h_ptr, &bi));
    }
    case GM_OP_VK_END_CMD_BUF: {
        const gm_req_vk_h1_t *q = (const gm_req_vk_h1_t *)body;
        vk_ent_t ce, de;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_ent(cid, VK_K_CMD, q->handle, &ce) != 0 ||
            vk_get_dev(cid, ce.parent, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->ecmd) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, fn->ecmd(ce.h_ptr));
    }
    case GM_OP_VK_QUEUE_SUBMIT: {
        const gm_req_vk_submit_t *q = (const gm_req_vk_submit_t *)body;
        vk_ent_t qe, de, ce, fe;
        const vk_dev_fn_t *fn;
        void *cmds[GM_VK_MAX_ITEMS];
        uint64_t fence = 0;
        vk_submit_t si;
        uint32_t i;
        if (len != sizeof *q || q->cmd_count > GM_VK_MAX_ITEMS ||
            vk_get_ent(cid, VK_K_QUEUE, q->queue, &qe) != 0 ||
            vk_get_dev(cid, qe.parent, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->qsub) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        for (i = 0; i < q->cmd_count; i++) {
            if (vk_get_ent(cid, VK_K_CMD, q->cmds[i], &ce) != 0)
                return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
            cmds[i] = ce.h_ptr;
        }
        if (q->fence) {
            if (vk_get_ent(cid, VK_K_FENCE, q->fence, &fe) != 0)
                return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
            fence = fe.h_u64;
        }
        memset(&si, 0, sizeof si);
        si.sType = 4;
        si.cmdCnt = q->cmd_count;
        si.pCmds = q->cmd_count ? cmds : NULL;
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK,
                         fn->qsub(qe.h_ptr, 1, &si, fence));
    }
    case GM_OP_VK_QUEUE_WAIT_IDLE: {
        const gm_req_vk_h1_t *q = (const gm_req_vk_h1_t *)body;
        vk_ent_t qe, de;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_ent(cid, VK_K_QUEUE, q->handle, &qe) != 0 ||
            vk_get_dev(cid, qe.parent, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->qwidle) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, fn->qwidle(qe.h_ptr));
    }
    case GM_OP_VK_CREATE_FENCE: {
        const gm_req_vk_create_fence_t *q = (const gm_req_vk_create_fence_t *)body;
        vk_ent_t de;
        const vk_dev_fn_t *fn;
        vk_fence_ci_t ci;
        uint64_t f = 0, id;
        int32_t vrc;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->cfence) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        memset(&ci, 0, sizeof ci);
        ci.sType = 8;
        ci.flags = q->flags;
        vrc = fn->cfence(de.h_ptr, &ci, NULL, &f);
        if (vrc != 0 || !f)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        id = vk_add_ent(cid, VK_K_FENCE, q->dev, NULL, f, 0, NULL);
        if (!id && fn->dfence) fn->dfence(de.h_ptr, f, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_WAIT_FENCES: {
        const gm_req_vk_wait_fences_t *q = (const gm_req_vk_wait_fences_t *)body;
        vk_ent_t de, fe;
        const vk_dev_fn_t *fn;
        uint64_t fs[GM_VK_MAX_ITEMS];
        uint32_t i;
        if (len != sizeof *q || q->count == 0 || q->count > GM_VK_MAX_ITEMS ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->wfence) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        for (i = 0; i < q->count; i++) {
            if (vk_get_ent(cid, VK_K_FENCE, q->fences[i], &fe) != 0)
                return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
            fs[i] = fe.h_u64;
        }
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK,
                         fn->wfence(de.h_ptr, q->count, fs, q->wait_all, q->timeout_ns));
    }
    case GM_OP_VK_DESTROY_FENCE: {
        const gm_req_vk_h2_t *q = (const gm_req_vk_h2_t *)body;
        vk_ent_t de, fe;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_take_ent(cid, VK_K_FENCE, q->handle, &fe) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (fn->dfence) fn->dfence(de.h_ptr, fe.h_u64, NULL);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_CREATE_SHADER_MOD: {
        const gm_req_vk_shader_t *q = (const gm_req_vk_shader_t *)body;
        vk_ent_t de;
        const vk_dev_fn_t *fn;
        vk_smod_ci_t ci;
        uint64_t mod = 0, id;
        int32_t vrc;
        if (len < sizeof *q || q->code_size < 4 || (q->code_size % 4) != 0 ||
            q->code_size > GM_MAX_XFER_BYTES ||
            len != sizeof *q + (uint32_t)q->code_size ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->csmod) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        memset(&ci, 0, sizeof ci);
        ci.sType = 16;
        ci.codeSize = (size_t)q->code_size;
        ci.pCode = (const uint32_t *)(const void *)(body + sizeof *q);
        vrc = fn->csmod(de.h_ptr, &ci, NULL, &mod);
        if (vrc != 0 || !mod)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        id = vk_add_ent(cid, VK_K_MOD, q->dev, NULL, mod, 0, NULL);
        if (!id && fn->dsmod) fn->dsmod(de.h_ptr, mod, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_DESTROY_SHADER_MOD: {
        const gm_req_vk_h2_t *q = (const gm_req_vk_h2_t *)body;
        vk_ent_t de, me;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_take_ent(cid, VK_K_MOD, q->handle, &me) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (fn->dsmod) fn->dsmod(de.h_ptr, me.h_u64, NULL);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_CREATE_DESC_SET_LAYOUT: {
        const gm_req_vk_dsl_t *q = (const gm_req_vk_dsl_t *)body;
        const gm_vk_dsl_bind_t *wb;
        vk_ent_t de;
        const vk_dev_fn_t *fn;
        vk_dsl_bind_t binds[64];
        vk_dsl_ci_t ci;
        uint64_t dsl = 0, id;
        uint32_t i;
        int32_t vrc;
        if (len < sizeof *q || q->bind_count > 64u ||
            len != sizeof *q + q->bind_count * (uint32_t)sizeof(gm_vk_dsl_bind_t) ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->cdsl) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        wb = (const gm_vk_dsl_bind_t *)(const void *)(body + sizeof *q);
        for (i = 0; i < q->bind_count; i++) {
            binds[i].binding = wb[i].binding;
            binds[i].descType = wb[i].desc_type;
            binds[i].descCnt = wb[i].desc_count;
            binds[i].stages = wb[i].stage_flags;
            binds[i].pSamplers = NULL;
        }
        memset(&ci, 0, sizeof ci);
        ci.sType = 32;
        ci.flags = q->flags;
        ci.bindCnt = q->bind_count;
        ci.pBinds = q->bind_count ? binds : NULL;
        vrc = fn->cdsl(de.h_ptr, &ci, NULL, &dsl);
        if (vrc != 0 || !dsl)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        id = vk_add_ent(cid, VK_K_DSL, q->dev, NULL, dsl, 0, NULL);
        if (!id && fn->ddsl) fn->ddsl(de.h_ptr, dsl, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_CREATE_PIPELINE_LAYOUT: {
        const gm_req_vk_pipe_layout_t *q = (const gm_req_vk_pipe_layout_t *)body;
        vk_ent_t de, le;
        const vk_dev_fn_t *fn;
        uint64_t dsls[GM_VK_MAX_ITEMS];
        vk_push_rng_t push;
        vk_play_ci_t ci;
        uint64_t play = 0, id;
        uint32_t i;
        int32_t vrc;
        if (len != sizeof *q || q->set_layout_count > GM_VK_MAX_ITEMS ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->cplay) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        for (i = 0; i < q->set_layout_count; i++) {
            if (vk_get_ent(cid, VK_K_DSL, q->set_layouts[i], &le) != 0)
                return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
            dsls[i] = le.h_u64;
        }
        memset(&ci, 0, sizeof ci);
        ci.sType = 30;
        ci.flags = q->flags;
        ci.setCnt = q->set_layout_count;
        ci.pSets = q->set_layout_count ? dsls : NULL;
        if (q->push_size) {
            push.stages = q->push_stage_flags;
            push.offset = q->push_offset;
            push.size = q->push_size;
            ci.pushCnt = 1;
            ci.pPush = &push;
        }
        vrc = fn->cplay(de.h_ptr, &ci, NULL, &play);
        if (vrc != 0 || !play)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        id = vk_add_ent(cid, VK_K_PLAY, q->dev, NULL, play, 0, NULL);
        if (!id && fn->dplay) fn->dplay(de.h_ptr, play, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_CREATE_COMPUTE_PIPELINES: {
        const gm_req_vk_comp_pipe_t *q = (const gm_req_vk_comp_pipe_t *)body;
        vk_ent_t de, le, me;
        const vk_dev_fn_t *fn;
        vk_cpipe_ci_t ci;
        char entry[65];
        uint64_t pipe = 0, id;
        int32_t vrc;
        if (len != sizeof *q || vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_get_ent(cid, VK_K_PLAY, q->layout, &le) != 0 ||
            vk_get_ent(cid, VK_K_MOD, q->mod, &me) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->ccpipe) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        memcpy(entry, q->entry, 64); entry[64] = 0;
        memset(&ci, 0, sizeof ci);
        ci.sType = 29;
        ci.flags = q->flags;
        ci.stage.sType = 18;
        ci.stage.stage = q->stage_flags ? q->stage_flags : 0x20u;
        ci.stage.mod = me.h_u64;
        ci.stage.pName = entry[0] ? entry : "main";
        ci.layout = le.h_u64;
        ci.baseIdx = -1;
        vrc = fn->ccpipe(de.h_ptr, 0, 1, &ci, NULL, &pipe);
        if (vrc != 0 || !pipe)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        id = vk_add_ent(cid, VK_K_PIPE, q->dev, NULL, pipe, 0, NULL);
        if (!id && fn->dpipe) fn->dpipe(de.h_ptr, pipe, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_CREATE_DESC_POOL: {
        const gm_req_vk_desc_pool_t *q = (const gm_req_vk_desc_pool_t *)body;
        vk_ent_t de;
        const vk_dev_fn_t *fn;
        vk_dpool_ci_t ci;
        uint64_t dpool = 0, id;
        int32_t vrc;
        if (len != sizeof *q || q->size_count == 0 ||
            q->size_count > GM_VK_MAX_ITEMS ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_h(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0, 0);
        if (!fn->cdpool) return vk_ret_h(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0, 0);
        memset(&ci, 0, sizeof ci);
        ci.sType = 33;
        ci.flags = q->flags;
        ci.maxSets = q->max_sets;
        ci.szCnt = q->size_count;
        ci.pSz = q->sizes;
        vrc = fn->cdpool(de.h_ptr, &ci, NULL, &dpool);
        if (vrc != 0 || !dpool)
            return vk_ret_h(rbuf, rcap, rlen, GM_OK, vrc, 0);
        id = vk_add_ent(cid, VK_K_DPOOL, q->dev, NULL, dpool, 0, NULL);
        if (!id && fn->ddpool) fn->ddpool(de.h_ptr, dpool, NULL);
        return vk_ret_h(rbuf, rcap, rlen, id ? GM_OK : GM_ERR_QUOTA, 0, id);
    }
    case GM_OP_VK_ALLOC_DESC_SETS: {
        const gm_req_vk_alloc_dsets_t *q = (const gm_req_vk_alloc_dsets_t *)body;
        gm_resp_vk_handles_t r;
        vk_ent_t de, pe, le;
        const vk_dev_fn_t *fn;
        uint64_t lays[GM_VK_MAX_ITEMS], sets[GM_VK_MAX_ITEMS];
        vk_dset_ai_t ai;
        uint32_t i;
        memset(&r, 0, sizeof r);
        if (len != sizeof *q || q->count == 0 || q->count > GM_VK_MAX_ITEMS ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0 ||
            vk_get_ent(cid, VK_K_DPOOL, q->pool, &pe) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->adsets) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        for (i = 0; i < q->count; i++) {
            if (vk_get_ent(cid, VK_K_DSL, q->layouts[i], &le) != 0)
                return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
            lays[i] = le.h_u64;
        }
        memset(&ai, 0, sizeof ai);
        ai.sType = 34;
        ai.pool = pe.h_u64;
        ai.cnt = q->count;
        ai.pLays = lays;
        r.vk_rc = fn->adsets(de.h_ptr, &ai, sets);
        if (r.vk_rc != 0) {
            r.status = GM_OK;
            return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
        }
        for (i = 0; i < q->count; i++) {
            r.handles[i] = vk_add_ent(cid, VK_K_DSET, q->dev, NULL, sets[i],
                                      q->pool, NULL);
            if (!r.handles[i]) break;
            r.count++;
        }
        r.status = GM_OK;
        return vk_set_resp(rbuf, rcap, rlen, &r, sizeof r);
    }
    case GM_OP_VK_UPDATE_DESC_SETS: {
        const gm_req_vk_upd_dsets_t *q = (const gm_req_vk_upd_dsets_t *)body;
        const gm_vk_desc_write_t *qw;
        vk_ent_t de, se, be;
        const vk_dev_fn_t *fn;
        vk_dbuf_info_t bi[64];
        vk_wdesc_t wd[64];
        uint32_t i;
        if (len < sizeof *q || q->write_count == 0 || q->write_count > 64u ||
            len != sizeof *q + q->write_count * (uint32_t)sizeof(gm_vk_desc_write_t) ||
            vk_get_dev(cid, q->dev, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->udsets) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        qw = (const gm_vk_desc_write_t *)(const void *)(body + sizeof *q);
        memset(wd, 0, (size_t)q->write_count * sizeof(vk_wdesc_t));
        for (i = 0; i < q->write_count; i++) {
            if (vk_get_ent(cid, VK_K_DSET, qw[i].dst_set, &se) != 0 ||
                vk_get_ent(cid, VK_K_BUF, qw[i].buf, &be) != 0)
                return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
            bi[i].buf = be.h_u64;
            bi[i].offset = qw[i].offset;
            bi[i].range = qw[i].range;
            wd[i].sType = 35;
            wd[i].dstSet = se.h_u64;
            wd[i].dstBind = qw[i].dst_binding;
            wd[i].dstArr = qw[i].dst_array_elem;
            wd[i].cnt = 1;
            wd[i].type = qw[i].desc_type;
            wd[i].pBuf = &bi[i];
        }
        fn->udsets(de.h_ptr, q->write_count, wd, 0, NULL);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_CMD_BIND_PIPELINE: {
        const gm_req_vk_bind_pipe_t *q = (const gm_req_vk_bind_pipe_t *)body;
        vk_ent_t ce, pe, de;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_ent(cid, VK_K_CMD, q->cmd, &ce) != 0 ||
            vk_get_ent(cid, VK_K_PIPE, q->pipeline, &pe) != 0 ||
            vk_get_dev(cid, ce.parent, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->cbpipe) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        fn->cbpipe(ce.h_ptr, q->bind_point, pe.h_u64);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_CMD_BIND_DESC_SETS: {
        const gm_req_vk_bind_dsets_t *q = (const gm_req_vk_bind_dsets_t *)body;
        vk_ent_t ce, le, se, de;
        const vk_dev_fn_t *fn;
        uint64_t sets[GM_VK_MAX_ITEMS];
        uint32_t i;
        if (len != sizeof *q || q->set_count == 0 || q->set_count > GM_VK_MAX_ITEMS ||
            q->dyn_count > GM_VK_MAX_ITEMS ||
            vk_get_ent(cid, VK_K_CMD, q->cmd, &ce) != 0 ||
            vk_get_ent(cid, VK_K_PLAY, q->layout, &le) != 0 ||
            vk_get_dev(cid, ce.parent, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->cbdset) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        for (i = 0; i < q->set_count; i++) {
            if (vk_get_ent(cid, VK_K_DSET, q->sets[i], &se) != 0)
                return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
            sets[i] = se.h_u64;
        }
        fn->cbdset(ce.h_ptr, q->bind_point, le.h_u64, q->first_set,
                   q->set_count, sets, q->dyn_count,
                   q->dyn_count ? q->dyn_offsets : NULL);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_CMD_DISPATCH: {
        const gm_req_vk_dispatch_t *q = (const gm_req_vk_dispatch_t *)body;
        vk_ent_t ce, de;
        const vk_dev_fn_t *fn;
        if (len != sizeof *q || vk_get_ent(cid, VK_K_CMD, q->cmd, &ce) != 0 ||
            vk_get_dev(cid, ce.parent, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->cdisp) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        fn->cdisp(ce.h_ptr, q->x, q->y, q->z);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    case GM_OP_VK_CMD_COPY_BUFFER: {
        const gm_req_vk_copy_buf_t *q = (const gm_req_vk_copy_buf_t *)body;
        vk_ent_t ce, se, dste, de;
        const vk_dev_fn_t *fn;
        const gm_vk_buf_copy_t *reg;
        if (len < sizeof *q || q->region_count == 0 || q->region_count > 64u ||
            len != sizeof *q + q->region_count * (uint32_t)sizeof(gm_vk_buf_copy_t) ||
            vk_get_ent(cid, VK_K_CMD, q->cmd, &ce) != 0 ||
            vk_get_ent(cid, VK_K_BUF, q->src, &se) != 0 ||
            vk_get_ent(cid, VK_K_BUF, q->dst, &dste) != 0 ||
            vk_get_dev(cid, ce.parent, &de, &fn) != 0)
            return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_BAD_MSG, 0);
        if (!fn->ccopy) return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_NOT_SUPPORTED, 0);
        reg = (const gm_vk_buf_copy_t *)(const void *)(body + sizeof *q);
        fn->ccopy(ce.h_ptr, se.h_u64, dste.h_u64, q->region_count, reg);
        return vk_ret_rc(rbuf, rcap, rlen, GM_OK, 0);
    }
    default:
        return vk_ret_rc(rbuf, rcap, rlen, GM_ERR_UNKNOWN_OP, 0);
    }
}
