/* Guest Vulkan ICD: forwards Phase 1 Vulkan calls to hostd over net.c. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../proto/nvfwd.h"
#include "net.h"

#ifdef _WIN32
#include <windows.h>
#define VK_EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#define VK_EXPORT __attribute__((visibility("default")))
#endif
#define VK_ICD_MAGIC ((uintptr_t)0x01CDC0DEu)
#define VK_WHOLE_SZ UINT64_MAX
#define VK_CHUNK_MAX (16u * 1024u * 1024u)

#define VK_OK 0
#define VK_ERR_HOST_MEM (-1)
#define VK_ERR_DEV_MEM (-2)
#define VK_ERR_INIT (-3)
#define VK_ERR_DEV_LOST (-4)
#define VK_ERR_MAP (-5)

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;
typedef void (*PFN_vkVoid)(void);

typedef uint64_t VkDeviceMemory;
typedef uint64_t VkBuffer;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkShaderModule;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkSemaphore;
typedef uint64_t VkSampler;
typedef uint64_t VkImageView;
typedef uint64_t VkBufferView;

typedef struct vk_inst_s *VkInstance;
typedef struct vk_phys_s *VkPhysicalDevice;
typedef struct vk_dev_s *VkDevice;
typedef struct vk_queue_s *VkQueue;
typedef struct vk_cmd_s *VkCommandBuffer;

typedef struct vk_phys_s {
    uintptr_t magic;
    uint64_t remote;
} vk_phys_t;

typedef struct vk_inst_s {
    uintptr_t magic;
    uint64_t remote;
    uint32_t phys_cnt;
    vk_phys_t *phys[GM_VK_MAX_ITEMS];
} vk_inst_t;

typedef struct vk_queue_s {
    uintptr_t magic;
    uint64_t remote;
    uint32_t fam;
    uint32_t idx;
} vk_queue_t;

typedef struct vk_dev_s {
    uintptr_t magic;
    uint64_t remote;
    uint32_t q_cnt;
    vk_queue_t *qs[GM_VK_MAX_ITEMS];
} vk_dev_t;

typedef struct vk_cmd_s {
    uintptr_t magic;
    uint64_t remote;
} vk_cmd_t;

typedef struct vk_mem_s {
    uint64_t dev;
    uint64_t remote;
    uint64_t size;
    uint8_t *shadow;
    uint64_t map_off;
    uint64_t map_sz;
    int mapped;
} vk_mem_t;

/* Khronos 64-bit Vulkan C ABI structs for ICD entrypoints. */
typedef struct {
    int sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkAppInfo;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    const VkAppInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} VkInstCI;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} VkDevQCI;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDevQCI *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} VkDevCI;

typedef struct {
    int sType;
    const void *pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemAI;

typedef struct {
    int sType;
    const void *pNext;
    VkDeviceMemory memory;
    VkDeviceSize offset;
    VkDeviceSize size;
} VkMapRange;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufCI;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemReq;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCPoolCI;

typedef struct {
    int sType;
    const void *pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
} VkCmdAI;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    const void *pInheritanceInfo;
} VkCmdBI;

typedef struct {
    int sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const VkSemaphore *pWaitSemaphores;
    const VkFlags *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const VkSemaphore *pSignalSemaphores;
} VkSubInfo;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
} VkFenceCI;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t *pCode;
} VkShaderCI;

typedef struct {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const VkSampler *pImmutableSamplers;
} VkDslBind;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDslBind *pBindings;
} VkDslCI;

typedef struct {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushRng;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushRng *pPushConstantRanges;
} VkPipeLayCI;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    uint32_t stage;
    VkShaderModule module;
    const char *pName;
    const void *pSpecializationInfo;
} VkStageCI;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    VkStageCI stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkCompPipeCI;

typedef struct {
    uint32_t type;
    uint32_t descriptorCount;
} VkDPoolSz;

typedef struct {
    int sType;
    const void *pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDPoolSz *pPoolSizes;
} VkDPoolCI;

typedef struct {
    int sType;
    const void *pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDSetAI;

typedef struct {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescBuf;

typedef struct {
    int sType;
    const void *pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void *pImageInfo;
    const VkDescBuf *pBufferInfo;
    const VkBufferView *pTexelBufferView;
} VkWriteDSet;

typedef struct {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufCopy;

#ifdef _WIN32
void gm_log(const char *fmt, ...) { (void)fmt; }
static CRITICAL_SECTION vk_cs;
static INIT_ONCE vk_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK vk_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&vk_cs);
    return TRUE;
}
static void vk_lock(void) {
    InitOnceExecuteOnce(&vk_once, vk_cs_init, NULL, NULL);
    EnterCriticalSection(&vk_cs);
}
static void vk_unlock(void) { LeaveCriticalSection(&vk_cs); }
#else
static pthread_mutex_t vk_mu = PTHREAD_MUTEX_INITIALIZER;
static void vk_lock(void) { pthread_mutex_lock(&vk_mu); }
static void vk_unlock(void) { pthread_mutex_unlock(&vk_mu); }
#endif
static SOCKET vk_sock = INVALID_SOCKET;

static VkResult vk_call_raw(uint32_t op, uint32_t rlen, const void *req,
                            void **resp, uint32_t *rl) {
    int st;
    *resp = NULL;
    *rl = 0;
    vk_lock();
    if (vk_sock == INVALID_SOCKET) vk_sock = net_connect(net_host());
    if (vk_sock == INVALID_SOCKET) {
        vk_unlock();
        return VK_ERR_DEV_LOST;
    }
    st = net_call(vk_sock, op, rlen, req, resp, rl);
    if (st == NET_ERR) {
        net_close(vk_sock);
        vk_sock = INVALID_SOCKET;
        vk_unlock();
        return VK_ERR_DEV_LOST;
    }
    vk_unlock();
    if (st != 0) {
        free(*resp);
        *resp = NULL;
        *rl = 0;
        return VK_ERR_DEV_LOST;
    }
    return VK_OK;
}

static VkResult vk_call_fix(uint32_t op, uint32_t rlen, const void *req,
                            void *out, uint32_t out_sz) {
    void *resp = NULL;
    uint32_t rl = 0;
    VkResult rc = vk_call_raw(op, rlen, req, &resp, &rl);
    if (rc != VK_OK) return rc;
    if (!resp || rl < out_sz || out_sz < sizeof(gm_resp_vk_rc_t)) {
        free(resp);
        return VK_ERR_DEV_LOST;
    }
    memcpy(out, resp, out_sz);
    free(resp);
    return ((const gm_resp_vk_rc_t *)out)->vk_rc;
}

static VkResult vk_destroy_h2(uint32_t op, VkDevice dev, uint64_t h) {
    gm_req_vk_h2_t req;
    gm_resp_vk_rc_t rsp;
    if (!dev || !h) return VK_OK;
    req.dev = dev->remote;
    req.handle = h;
    return vk_call_fix(op, (uint32_t)sizeof req, &req, &rsp,
                       (uint32_t)sizeof rsp);
}

static void cpy_name(char *dst, size_t dsz, const char *src) {
    memset(dst, 0, dsz);
    if (src) snprintf(dst, dsz, "%s", src);
}

static VkResult vk_CreateInst(const VkInstCI *ci, const void *al,
                              VkInstance *pInst) {
    gm_req_vk_create_inst_t req;
    gm_resp_vk_create_inst_t rsp;
    vk_inst_t *inst;
    VkResult rc;
    (void)al;
    if (!pInst) return VK_ERR_INIT;
    memset(&req, 0, sizeof req);
    if (ci) {
        req.flags = ci->flags;
        if (ci->pApplicationInfo) {
            req.api_ver = ci->pApplicationInfo->apiVersion;
            req.app_ver = ci->pApplicationInfo->applicationVersion;
            req.engine_ver = ci->pApplicationInfo->engineVersion;
            cpy_name(req.app_name, sizeof req.app_name,
                     ci->pApplicationInfo->pApplicationName);
            cpy_name(req.engine_name, sizeof req.engine_name,
                     ci->pApplicationInfo->pEngineName);
        }
    }
    rc = vk_call_fix(GM_OP_VK_CREATE_INSTANCE, (uint32_t)sizeof req, &req,
                     &rsp, (uint32_t)sizeof rsp);
    if (rc != VK_OK) return rc;
    inst = (vk_inst_t *)calloc(1, sizeof *inst);
    if (!inst) return VK_ERR_HOST_MEM;
    inst->magic = VK_ICD_MAGIC;
    inst->remote = rsp.inst;
    *pInst = inst;
    return VK_OK;
}

static void vk_DestroyInst(VkInstance inst, const void *al) {
    gm_req_vk_h1_t req;
    gm_resp_vk_rc_t rsp;
    uint32_t i;
    (void)al;
    if (!inst) return;
    req.handle = inst->remote;
    (void)vk_call_fix(GM_OP_VK_DESTROY_INSTANCE, (uint32_t)sizeof req, &req,
                      &rsp, (uint32_t)sizeof rsp);
    for (i = 0; i < inst->phys_cnt; i++) free(inst->phys[i]);
    free(inst);
}

static VkResult vk_EnumPhys(VkInstance inst, uint32_t *pCnt,
                            VkPhysicalDevice *pDevs) {
    gm_req_vk_h1_t req;
    gm_resp_vk_handles_t rsp;
    uint32_t i, n;
    VkResult rc;
    if (!inst || !pCnt) return VK_ERR_INIT;
    if (inst->phys_cnt == 0) {
        req.handle = inst->remote;
        rc = vk_call_fix(GM_OP_VK_ENUM_PHYS_DEVS, (uint32_t)sizeof req, &req,
                         &rsp, (uint32_t)sizeof rsp);
        if (rc != VK_OK) return rc;
        n = rsp.count;
        if (n > GM_VK_MAX_ITEMS) n = GM_VK_MAX_ITEMS;
        for (i = 0; i < n; i++) {
            vk_phys_t *p = (vk_phys_t *)calloc(1, sizeof *p);
            if (!p) return VK_ERR_HOST_MEM;
            p->magic = VK_ICD_MAGIC;
            p->remote = rsp.handles[i];
            inst->phys[inst->phys_cnt++] = p;
        }
    }
    if (!pDevs) {
        *pCnt = inst->phys_cnt;
        return VK_OK;
    }
    n = *pCnt < inst->phys_cnt ? *pCnt : inst->phys_cnt;
    for (i = 0; i < n; i++) pDevs[i] = inst->phys[i];
    *pCnt = n;
    return n < inst->phys_cnt ? 5 : VK_OK; /* VK_INCOMPLETE = 5 */
}

static void vk_GetPhysProps(VkPhysicalDevice phys, void *pProps) {
    gm_req_vk_h1_t req;
    gm_resp_vk_phys_props_t rsp;
    if (!phys || !pProps) return;
    req.handle = phys->remote;
    if (vk_call_fix(GM_OP_VK_GET_PHYS_PROPS, (uint32_t)sizeof req, &req,
                    &rsp, (uint32_t)sizeof rsp) == VK_OK)
        memcpy(pProps, rsp.raw, sizeof rsp.raw);
}

static void vk_GetPhysMemProps(VkPhysicalDevice phys, void *pMem) {
    gm_req_vk_h1_t req;
    gm_resp_vk_mem_props_t rsp;
    if (!phys || !pMem) return;
    req.handle = phys->remote;
    if (vk_call_fix(GM_OP_VK_GET_PHYS_MEM_PROPS, (uint32_t)sizeof req, &req,
                    &rsp, (uint32_t)sizeof rsp) == VK_OK)
        memcpy(pMem, &rsp.mem, sizeof rsp.mem);
}

static void vk_GetPhysQProps(VkPhysicalDevice phys, uint32_t *pCnt,
                             gm_vk_queue_props_t *pProps) {
    gm_req_vk_h1_t req;
    gm_resp_vk_queue_props_t rsp;
    uint32_t n;
    if (!phys || !pCnt) return;
    req.handle = phys->remote;
    if (vk_call_fix(GM_OP_VK_GET_PHYS_QUEUE_PROPS, (uint32_t)sizeof req, &req,
                    &rsp, (uint32_t)sizeof rsp) != VK_OK) {
        *pCnt = 0;
        return;
    }
    if (rsp.count > GM_VK_MAX_ITEMS) rsp.count = GM_VK_MAX_ITEMS;
    if (!pProps) {
        *pCnt = rsp.count;
        return;
    }
    n = *pCnt < rsp.count ? *pCnt : rsp.count;
    memcpy(pProps, rsp.queues, n * sizeof(gm_vk_queue_props_t));
    *pCnt = n;
}

static void vk_GetPhysFeats(VkPhysicalDevice phys, void *pFeats) {
    (void)phys;
    if (pFeats) memset(pFeats, 0, 55 * sizeof(VkBool32));
}

static VkResult vk_EnumInstExt(const char *layer, uint32_t *pCnt, void *pExt) {
    (void)layer;
    (void)pExt;
    if (pCnt) *pCnt = 0;
    return VK_OK;
}

static VkResult vk_EnumInstLayer(uint32_t *pCnt, void *pLay) {
    (void)pLay;
    if (pCnt) *pCnt = 0;
    return VK_OK;
}

static VkResult vk_EnumInstVer(uint32_t *pVer) {
    if (!pVer) return VK_ERR_INIT;
    *pVer = (1u << 22) | (3u << 12);
    return VK_OK;
}

static VkResult vk_EnumDevExt(VkPhysicalDevice phys, const char *layer,
                              uint32_t *pCnt, void *pExt) {
    (void)phys;
    (void)layer;
    (void)pExt;
    if (pCnt) *pCnt = 0;
    return VK_OK;
}

static VkResult vk_CreateDev(VkPhysicalDevice phys, const VkDevCI *ci,
                             const void *al, VkDevice *pDev) {
    gm_req_vk_create_dev_t req;
    gm_resp_vk_handle_t rsp;
    vk_dev_t *dev;
    VkResult rc;
    uint32_t i, qc = 1;
    (void)al;
    if (!phys || !ci || !pDev) return VK_ERR_INIT;
    memset(&req, 0, sizeof req);
    req.phys = phys->remote;
    req.flags = ci->flags;
    if (ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos) {
        const VkDevQCI *qci = &ci->pQueueCreateInfos[0];
        req.queue_family = qci->queueFamilyIndex;
        qc = qci->queueCount;
        if (qc == 0) qc = 1;
        if (qc > GM_VK_MAX_ITEMS) qc = GM_VK_MAX_ITEMS;
        req.queue_count = qc;
        for (i = 0; i < qc; i++)
            req.priorities[i] = qci->pQueuePriorities ? qci->pQueuePriorities[i] : 1.0f;
    } else {
        req.queue_count = 1;
        req.priorities[0] = 1.0f;
    }
    rc = vk_call_fix(GM_OP_VK_CREATE_DEVICE, (uint32_t)sizeof req, &req,
                     &rsp, (uint32_t)sizeof rsp);
    if (rc != VK_OK) return rc;
    dev = (vk_dev_t *)calloc(1, sizeof *dev);
    if (!dev) return VK_ERR_HOST_MEM;
    dev->magic = VK_ICD_MAGIC;
    dev->remote = rsp.handle;
    *pDev = dev;
    return VK_OK;
}

static void vk_DestroyDev(VkDevice dev, const void *al) {
    gm_req_vk_h1_t req;
    gm_resp_vk_rc_t rsp;
    uint32_t i;
    (void)al;
    if (!dev) return;
    req.handle = dev->remote;
    (void)vk_call_fix(GM_OP_VK_DESTROY_DEVICE, (uint32_t)sizeof req, &req,
                      &rsp, (uint32_t)sizeof rsp);
    for (i = 0; i < dev->q_cnt; i++) free(dev->qs[i]);
    free(dev);
}

static void vk_GetDevQ(VkDevice dev, uint32_t fam, uint32_t idx, VkQueue *pQ) {
    gm_req_vk_get_queue_t req;
    gm_resp_vk_handle_t rsp;
    vk_queue_t *q;
    uint32_t i;
    if (!dev || !pQ) return;
    for (i = 0; i < dev->q_cnt; i++) {
        if (dev->qs[i]->fam == fam && dev->qs[i]->idx == idx) {
            *pQ = dev->qs[i];
            return;
        }
    }
    req.dev = dev->remote;
    req.queue_family = fam;
    req.queue_index = idx;
    if (vk_call_fix(GM_OP_VK_GET_DEVICE_QUEUE, (uint32_t)sizeof req, &req,
                    &rsp, (uint32_t)sizeof rsp) != VK_OK) {
        *pQ = NULL;
        return;
    }
    q = (vk_queue_t *)calloc(1, sizeof *q);
    if (!q) {
        *pQ = NULL;
        return;
    }
    q->magic = VK_ICD_MAGIC;
    q->remote = rsp.handle;
    q->fam = fam;
    q->idx = idx;
    if (dev->q_cnt < GM_VK_MAX_ITEMS) dev->qs[dev->q_cnt++] = q;
    *pQ = q;
}

static VkResult vk_AllocMem(VkDevice dev, const VkMemAI *ai, const void *al,
                            VkDeviceMemory *pMem) {
    gm_req_vk_alloc_mem_t req;
    gm_resp_vk_handle_t rsp;
    vk_mem_t *m;
    VkResult rc;
    (void)al;
    if (!dev || !ai || !pMem) return VK_ERR_DEV_MEM;
    req.dev = dev->remote;
    req.size = ai->allocationSize;
    req.mem_type_idx = ai->memoryTypeIndex;
    req.pad = 0;
    rc = vk_call_fix(GM_OP_VK_ALLOC_MEM, (uint32_t)sizeof req, &req, &rsp,
                     (uint32_t)sizeof rsp);
    if (rc != VK_OK) return rc;
    m = (vk_mem_t *)calloc(1, sizeof *m);
    if (!m) return VK_ERR_HOST_MEM;
    m->dev = dev->remote;
    m->remote = rsp.handle;
    m->size = ai->allocationSize;
    *pMem = (VkDeviceMemory)(uintptr_t)m;
    return VK_OK;
}

static void vk_FreeMem(VkDevice dev, VkDeviceMemory mem, const void *al) {
    vk_mem_t *m = (vk_mem_t *)(uintptr_t)mem;
    (void)al;
    if (!dev || !m) return;
    (void)vk_destroy_h2(GM_OP_VK_FREE_MEM, dev, m->remote);
    free(m->shadow);
    free(m);
}

static VkResult vk_upload_slice(vk_mem_t *m, uint64_t off, uint64_t sz) {
    uint64_t done = 0;
    while (done < sz) {
        uint64_t rem = sz - done;
        uint32_t chunk = rem > VK_CHUNK_MAX ? VK_CHUNK_MAX : (uint32_t)rem;
        uint32_t total = (uint32_t)sizeof(gm_req_vk_mem_xfer_t) + chunk;
        uint8_t *buf = (uint8_t *)malloc(total);
        gm_req_vk_mem_xfer_t *q;
        gm_resp_vk_rc_t rsp;
        VkResult rc;
        if (!buf) return VK_ERR_HOST_MEM;
        q = (gm_req_vk_mem_xfer_t *)buf;
        q->dev = m->dev;
        q->mem = m->remote;
        q->offset = off + done;
        q->size = chunk;
        memcpy(buf + sizeof *q, m->shadow + off + done, chunk);
        rc = vk_call_fix(GM_OP_VK_MEM_UPLOAD, total, buf, &rsp,
                         (uint32_t)sizeof rsp);
        free(buf);
        if (rc != VK_OK) return rc;
        done += chunk;
    }
    return VK_OK;
}

static VkResult vk_download_slice(vk_mem_t *m, uint64_t off, uint64_t sz) {
    uint64_t done = 0;
    while (done < sz) {
        uint64_t rem = sz - done;
        uint32_t chunk = rem > VK_CHUNK_MAX ? VK_CHUNK_MAX : (uint32_t)rem;
        gm_req_vk_mem_xfer_t req;
        void *resp = NULL;
        uint32_t rl = 0;
        gm_resp_vk_mem_dl_t *dl;
        VkResult rc;
        req.dev = m->dev;
        req.mem = m->remote;
        req.offset = off + done;
        req.size = chunk;
        rc = vk_call_raw(GM_OP_VK_MEM_DOWNLOAD, (uint32_t)sizeof req, &req,
                         &resp, &rl);
        if (rc != VK_OK) return rc;
        if (!resp || rl < sizeof(*dl)) {
            free(resp);
            return VK_ERR_DEV_LOST;
        }
        dl = (gm_resp_vk_mem_dl_t *)resp;
        if (dl->vk_rc != VK_OK) {
            rc = dl->vk_rc;
            free(resp);
            return rc;
        }
        if (dl->size > chunk || rl < sizeof(*dl) + dl->size) {
            free(resp);
            return VK_ERR_DEV_LOST;
        }
        memcpy(m->shadow + off + done, (const uint8_t *)resp + sizeof(*dl),
               (size_t)dl->size);
        free(resp);
        done += chunk;
    }
    return VK_OK;
}

static uint64_t norm_range(const vk_mem_t *m, uint64_t off, uint64_t sz) {
    if (off >= m->size) return 0;
    if (sz == VK_WHOLE_SZ || off + sz > m->size) return m->size - off;
    return sz;
}

static VkResult vk_MapMem(VkDevice dev, VkDeviceMemory mem, VkDeviceSize off,
                          VkDeviceSize sz, VkFlags flags, void **ppData) {
    vk_mem_t *m = (vk_mem_t *)(uintptr_t)mem;
    uint64_t actual;
    VkResult rc;
    (void)flags;
    if (!dev || !m || !ppData || off > m->size) return VK_ERR_MAP;
    actual = norm_range(m, off, sz);
    if (!m->shadow) {
        size_t alloc_sz = m->size ? (size_t)m->size : 1u;
        m->shadow = (uint8_t *)calloc(1, alloc_sz);
        if (!m->shadow) return VK_ERR_HOST_MEM;
    }
    if (actual > 0) {
        rc = vk_download_slice(m, off, actual);
        if (rc != VK_OK) return rc;
    }
    m->map_off = off;
    m->map_sz = actual;
    m->mapped = 1;
    *ppData = m->shadow + off;
    return VK_OK;
}

static void vk_UnmapMem(VkDevice dev, VkDeviceMemory mem) {
    vk_mem_t *m = (vk_mem_t *)(uintptr_t)mem;
    (void)dev;
    if (!m || !m->mapped) return;
    if (m->shadow && m->map_sz > 0)
        (void)vk_upload_slice(m, m->map_off, m->map_sz);
    m->mapped = 0;
}

static VkResult vk_FlushRanges(VkDevice dev, uint32_t cnt,
                               const VkMapRange *ranges) {
    uint32_t i;
    (void)dev;
    for (i = 0; i < cnt; i++) {
        vk_mem_t *m = (vk_mem_t *)(uintptr_t)ranges[i].memory;
        uint64_t sz;
        if (!m || !m->shadow) continue;
        sz = norm_range(m, ranges[i].offset, ranges[i].size);
        if (sz > 0) {
            VkResult rc = vk_upload_slice(m, ranges[i].offset, sz);
            if (rc != VK_OK) return rc;
        }
    }
    return VK_OK;
}

static VkResult vk_InvalRanges(VkDevice dev, uint32_t cnt,
                               const VkMapRange *ranges) {
    uint32_t i;
    (void)dev;
    for (i = 0; i < cnt; i++) {
        vk_mem_t *m = (vk_mem_t *)(uintptr_t)ranges[i].memory;
        uint64_t sz;
        if (!m || !m->shadow) continue;
        sz = norm_range(m, ranges[i].offset, ranges[i].size);
        if (sz > 0) {
            VkResult rc = vk_download_slice(m, ranges[i].offset, sz);
            if (rc != VK_OK) return rc;
        }
    }
    return VK_OK;
}

static VkResult vk_CreateBuf(VkDevice dev, const VkBufCI *ci, const void *al,
                             VkBuffer *pBuf) {
    gm_req_vk_create_buf_t req;
    gm_resp_vk_handle_t rsp;
    VkResult rc;
    (void)al;
    if (!dev || !ci || !pBuf) return VK_ERR_INIT;
    req.dev = dev->remote;
    req.size = ci->size;
    req.usage = ci->usage;
    req.sharing_mode = ci->sharingMode;
    req.flags = ci->flags;
    req.pad = 0;
    rc = vk_call_fix(GM_OP_VK_CREATE_BUFFER, (uint32_t)sizeof req, &req, &rsp,
                     (uint32_t)sizeof rsp);
    if (rc == VK_OK) *pBuf = rsp.handle;
    return rc;
}

static void vk_DestroyBuf(VkDevice dev, VkBuffer buf, const void *al) {
    (void)al;
    (void)vk_destroy_h2(GM_OP_VK_DESTROY_BUFFER, dev, buf);
}

static void vk_GetBufMemReq(VkDevice dev, VkBuffer buf, VkMemReq *pReq) {
    gm_req_vk_h2_t req;
    gm_resp_vk_mem_req_t rsp;
    if (!dev || !pReq) return;
    req.dev = dev->remote;
    req.handle = buf;
    if (vk_call_fix(GM_OP_VK_GET_BUF_MEM_REQ, (uint32_t)sizeof req, &req,
                    &rsp, (uint32_t)sizeof rsp) == VK_OK) {
        pReq->size = rsp.size;
        pReq->alignment = rsp.alignment;
        pReq->memoryTypeBits = rsp.mem_type_bits;
    }
}

static VkResult vk_BindBufMem(VkDevice dev, VkBuffer buf, VkDeviceMemory mem,
                              VkDeviceSize off) {
    gm_req_vk_bind_buf_t req;
    gm_resp_vk_rc_t rsp;
    vk_mem_t *m = (vk_mem_t *)(uintptr_t)mem;
    if (!dev || !m) return VK_ERR_INIT;
    req.dev = dev->remote;
    req.buf = buf;
    req.mem = m->remote;
    req.offset = off;
    return vk_call_fix(GM_OP_VK_BIND_BUF_MEM, (uint32_t)sizeof req, &req,
                       &rsp, (uint32_t)sizeof rsp);
}

static VkResult vk_CreateCPool(VkDevice dev, const VkCPoolCI *ci,
                               const void *al, VkCommandPool *pPool) {
    gm_req_vk_create_cpool_t req;
    gm_resp_vk_handle_t rsp;
    VkResult rc;
    (void)al;
    if (!dev || !ci || !pPool) return VK_ERR_INIT;
    req.dev = dev->remote;
    req.queue_family = ci->queueFamilyIndex;
    req.flags = ci->flags;
    rc = vk_call_fix(GM_OP_VK_CREATE_CMD_POOL, (uint32_t)sizeof req, &req,
                     &rsp, (uint32_t)sizeof rsp);
    if (rc == VK_OK) *pPool = rsp.handle;
    return rc;
}

static void vk_DestroyCPool(VkDevice dev, VkCommandPool pool, const void *al) {
    (void)al;
    (void)vk_destroy_h2(GM_OP_VK_DESTROY_CMD_POOL, dev, pool);
}

static VkResult vk_AllocCmds(VkDevice dev, const VkCmdAI *ai,
                             VkCommandBuffer *pCmds) {
    gm_req_vk_alloc_cmds_t req;
    gm_resp_vk_handles_t rsp;
    uint32_t i, n;
    VkResult rc;
    if (!dev || !ai || !pCmds) return VK_ERR_INIT;
    if (ai->commandBufferCount > GM_VK_MAX_ITEMS) return VK_ERR_HOST_MEM;
    req.dev = dev->remote;
    req.pool = ai->commandPool;
    req.level = ai->level;
    req.count = ai->commandBufferCount;
    rc = vk_call_fix(GM_OP_VK_ALLOC_CMD_BUFS, (uint32_t)sizeof req, &req,
                     &rsp, (uint32_t)sizeof rsp);
    if (rc != VK_OK) return rc;
    n = rsp.count < ai->commandBufferCount ? rsp.count : ai->commandBufferCount;
    for (i = 0; i < n; i++) {
        vk_cmd_t *c = (vk_cmd_t *)calloc(1, sizeof *c);
        if (!c) {
            while (i > 0) free(pCmds[--i]);
            return VK_ERR_HOST_MEM;
        }
        c->magic = VK_ICD_MAGIC;
        c->remote = rsp.handles[i];
        pCmds[i] = c;
    }
    return VK_OK;
}

static void vk_FreeCmds(VkDevice dev, VkCommandPool pool, uint32_t cnt,
                        const VkCommandBuffer *pCmds) {
    uint32_t i;
    (void)dev;
    (void)pool;
    if (!pCmds) return;
    for (i = 0; i < cnt; i++) free(pCmds[i]);
}

static VkResult vk_BeginCmd(VkCommandBuffer cmd, const VkCmdBI *bi) {
    gm_req_vk_begin_cmd_t req;
    gm_resp_vk_rc_t rsp;
    if (!cmd) return VK_ERR_INIT;
    req.cmd = cmd->remote;
    req.flags = bi ? bi->flags : 0;
    req.pad = 0;
    return vk_call_fix(GM_OP_VK_BEGIN_CMD_BUF, (uint32_t)sizeof req, &req,
                       &rsp, (uint32_t)sizeof rsp);
}

static VkResult vk_EndCmd(VkCommandBuffer cmd) {
    gm_req_vk_h1_t req;
    gm_resp_vk_rc_t rsp;
    if (!cmd) return VK_ERR_INIT;
    req.handle = cmd->remote;
    return vk_call_fix(GM_OP_VK_END_CMD_BUF, (uint32_t)sizeof req, &req, &rsp,
                       (uint32_t)sizeof rsp);
}

static VkResult vk_QueueSubmit(VkQueue q, uint32_t cnt,
                               const VkSubInfo *subs, VkFence fence) {
    gm_req_vk_submit_t req;
    gm_resp_vk_rc_t rsp;
    uint32_t i, j;
    if (!q) return VK_ERR_INIT;
    if (cnt == 0) {
        memset(&req, 0, sizeof req);
        req.queue = q->remote;
        req.fence = fence;
        return vk_call_fix(GM_OP_VK_QUEUE_SUBMIT, (uint32_t)sizeof req, &req,
                           &rsp, (uint32_t)sizeof rsp);
    }
    for (i = 0; i < cnt; i++) {
        uint32_t n = subs[i].commandBufferCount;
        if (n > GM_VK_MAX_ITEMS) return VK_ERR_HOST_MEM;
        memset(&req, 0, sizeof req);
        req.queue = q->remote;
        req.fence = (i + 1 == cnt) ? fence : 0;
        req.cmd_count = n;
        for (j = 0; j < n; j++) req.cmds[j] = subs[i].pCommandBuffers[j]->remote;
        VkResult rc = vk_call_fix(GM_OP_VK_QUEUE_SUBMIT, (uint32_t)sizeof req,
                                  &req, &rsp, (uint32_t)sizeof rsp);
        if (rc != VK_OK) return rc;
    }
    return VK_OK;
}

static VkResult vk_QueueWaitIdle(VkQueue q) {
    gm_req_vk_h1_t req;
    gm_resp_vk_rc_t rsp;
    if (!q) return VK_ERR_INIT;
    req.handle = q->remote;
    return vk_call_fix(GM_OP_VK_QUEUE_WAIT_IDLE, (uint32_t)sizeof req, &req,
                       &rsp, (uint32_t)sizeof rsp);
}

static VkResult vk_CreateFence(VkDevice dev, const VkFenceCI *ci,
                               const void *al, VkFence *pFence) {
    gm_req_vk_create_fence_t req;
    gm_resp_vk_handle_t rsp;
    VkResult rc;
    (void)al;
    if (!dev || !pFence) return VK_ERR_INIT;
    req.dev = dev->remote;
    req.flags = ci ? ci->flags : 0;
    req.pad = 0;
    rc = vk_call_fix(GM_OP_VK_CREATE_FENCE, (uint32_t)sizeof req, &req, &rsp,
                     (uint32_t)sizeof rsp);
    if (rc == VK_OK) *pFence = rsp.handle;
    return rc;
}

static VkResult vk_WaitFences(VkDevice dev, uint32_t cnt, const VkFence *pF,
                              VkBool32 waitAll, uint64_t timeout) {
    gm_req_vk_wait_fences_t req;
    gm_resp_vk_rc_t rsp;
    uint32_t i;
    if (!dev || !pF || cnt > GM_VK_MAX_ITEMS) return VK_ERR_INIT;
    memset(&req, 0, sizeof req);
    req.dev = dev->remote;
    req.timeout_ns = timeout;
    req.count = cnt;
    req.wait_all = waitAll;
    for (i = 0; i < cnt; i++) req.fences[i] = pF[i];
    return vk_call_fix(GM_OP_VK_WAIT_FENCES, (uint32_t)sizeof req, &req, &rsp,
                       (uint32_t)sizeof rsp);
}

static void vk_DestroyFence(VkDevice dev, VkFence fence, const void *al) {
    (void)al;
    (void)vk_destroy_h2(GM_OP_VK_DESTROY_FENCE, dev, fence);
}

static VkResult vk_ResetFences(VkDevice dev, uint32_t cnt, const VkFence *pF) {
    (void)dev;
    (void)cnt;
    (void)pF;
    return VK_OK;
}

static VkResult vk_CreateShader(VkDevice dev, const VkShaderCI *ci,
                                const void *al, VkShaderModule *pMod) {
    uint32_t total;
    uint8_t *buf;
    gm_req_vk_shader_t *q;
    gm_resp_vk_handle_t rsp;
    VkResult rc;
    (void)al;
    if (!dev || !ci || !pMod || ci->codeSize > VK_CHUNK_MAX) return VK_ERR_INIT;
    total = (uint32_t)(sizeof(*q) + ci->codeSize);
    buf = (uint8_t *)malloc(total);
    if (!buf) return VK_ERR_HOST_MEM;
    q = (gm_req_vk_shader_t *)buf;
    q->dev = dev->remote;
    q->code_size = (uint64_t)ci->codeSize;
    if (ci->codeSize > 0 && ci->pCode)
        memcpy(buf + sizeof(*q), ci->pCode, ci->codeSize);
    rc = vk_call_fix(GM_OP_VK_CREATE_SHADER_MOD, total, buf, &rsp,
                     (uint32_t)sizeof rsp);
    free(buf);
    if (rc == VK_OK) *pMod = rsp.handle;
    return rc;
}

static void vk_DestroyShader(VkDevice dev, VkShaderModule mod,
                             const void *al) {
    (void)al;
    (void)vk_destroy_h2(GM_OP_VK_DESTROY_SHADER_MOD, dev, mod);
}

static VkResult vk_CreateDsl(VkDevice dev, const VkDslCI *ci, const void *al,
                             VkDescriptorSetLayout *pDsl) {
    uint32_t i, n, total;
    uint8_t *buf;
    gm_req_vk_dsl_t *q;
    gm_vk_dsl_bind_t *b;
    gm_resp_vk_handle_t rsp;
    VkResult rc;
    (void)al;
    if (!dev || !ci || !pDsl || ci->bindingCount > GM_VK_MAX_ITEMS)
        return VK_ERR_INIT;
    n = ci->bindingCount;
    total = (uint32_t)(sizeof(*q) + n * sizeof(*b));
    buf = (uint8_t *)calloc(1, total);
    if (!buf) return VK_ERR_HOST_MEM;
    q = (gm_req_vk_dsl_t *)buf;
    q->dev = dev->remote;
    q->flags = ci->flags;
    q->bind_count = n;
    b = (gm_vk_dsl_bind_t *)(buf + sizeof(*q));
    for (i = 0; i < n; i++) {
        b[i].binding = ci->pBindings[i].binding;
        b[i].desc_type = ci->pBindings[i].descriptorType;
        b[i].desc_count = ci->pBindings[i].descriptorCount;
        b[i].stage_flags = ci->pBindings[i].stageFlags;
    }
    rc = vk_call_fix(GM_OP_VK_CREATE_DESC_SET_LAYOUT, total, buf, &rsp,
                     (uint32_t)sizeof rsp);
    free(buf);
    if (rc == VK_OK) *pDsl = rsp.handle;
    return rc;
}

static VkResult vk_CreatePipeLay(VkDevice dev, const VkPipeLayCI *ci,
                                 const void *al, VkPipelineLayout *pLay) {
    gm_req_vk_pipe_layout_t req;
    gm_resp_vk_handle_t rsp;
    uint32_t i, n;
    VkResult rc;
    (void)al;
    if (!dev || !ci || !pLay || ci->setLayoutCount > GM_VK_MAX_ITEMS)
        return VK_ERR_INIT;
    memset(&req, 0, sizeof req);
    req.dev = dev->remote;
    req.flags = ci->flags;
    n = ci->setLayoutCount;
    req.set_layout_count = n;
    for (i = 0; i < n; i++) req.set_layouts[i] = ci->pSetLayouts[i];
    if (ci->pushConstantRangeCount > 0 && ci->pPushConstantRanges) {
        req.push_stage_flags = ci->pPushConstantRanges[0].stageFlags;
        req.push_offset = ci->pPushConstantRanges[0].offset;
        req.push_size = ci->pPushConstantRanges[0].size;
    }
    rc = vk_call_fix(GM_OP_VK_CREATE_PIPELINE_LAYOUT, (uint32_t)sizeof req,
                     &req, &rsp, (uint32_t)sizeof rsp);
    if (rc == VK_OK) *pLay = rsp.handle;
    return rc;
}

static VkResult vk_CreateCompPipes(VkDevice dev, VkPipelineCache cache,
                                   uint32_t cnt, const VkCompPipeCI *ci,
                                   const void *al, VkPipeline *pPipes) {
    uint32_t i;
    (void)cache;
    (void)al;
    if (!dev || !ci || !pPipes) return VK_ERR_INIT;
    for (i = 0; i < cnt; i++) {
        gm_req_vk_comp_pipe_t req;
        gm_resp_vk_handle_t rsp;
        VkResult rc;
        memset(&req, 0, sizeof req);
        req.dev = dev->remote;
        req.layout = ci[i].layout;
        req.mod = ci[i].stage.module;
        req.flags = ci[i].flags;
        req.stage_flags = ci[i].stage.stage;
        cpy_name(req.entry, sizeof req.entry,
                 ci[i].stage.pName ? ci[i].stage.pName : "main");
        rc = vk_call_fix(GM_OP_VK_CREATE_COMPUTE_PIPELINES,
                         (uint32_t)sizeof req, &req, &rsp,
                         (uint32_t)sizeof rsp);
        if (rc != VK_OK) return rc;
        pPipes[i] = rsp.handle;
    }
    return VK_OK;
}

static VkResult vk_CreateDPool(VkDevice dev, const VkDPoolCI *ci,
                               const void *al, VkDescriptorPool *pPool) {
    gm_req_vk_desc_pool_t req;
    gm_resp_vk_handle_t rsp;
    uint32_t i, n;
    VkResult rc;
    (void)al;
    if (!dev || !ci || !pPool || ci->poolSizeCount > GM_VK_MAX_ITEMS)
        return VK_ERR_INIT;
    memset(&req, 0, sizeof req);
    req.dev = dev->remote;
    req.flags = ci->flags;
    req.max_sets = ci->maxSets;
    n = ci->poolSizeCount;
    req.size_count = n;
    for (i = 0; i < n; i++) {
        req.sizes[i].type = ci->pPoolSizes[i].type;
        req.sizes[i].count = ci->pPoolSizes[i].descriptorCount;
    }
    rc = vk_call_fix(GM_OP_VK_CREATE_DESC_POOL, (uint32_t)sizeof req, &req,
                     &rsp, (uint32_t)sizeof rsp);
    if (rc == VK_OK) *pPool = rsp.handle;
    return rc;
}

static VkResult vk_AllocDSets(VkDevice dev, const VkDSetAI *ai,
                              VkDescriptorSet *pSets) {
    gm_req_vk_alloc_dsets_t req;
    gm_resp_vk_handles_t rsp;
    uint32_t i, n;
    VkResult rc;
    if (!dev || !ai || !pSets || ai->descriptorSetCount > GM_VK_MAX_ITEMS)
        return VK_ERR_INIT;
    memset(&req, 0, sizeof req);
    req.dev = dev->remote;
    req.pool = ai->descriptorPool;
    n = ai->descriptorSetCount;
    req.count = n;
    for (i = 0; i < n; i++) req.layouts[i] = ai->pSetLayouts[i];
    rc = vk_call_fix(GM_OP_VK_ALLOC_DESC_SETS, (uint32_t)sizeof req, &req,
                     &rsp, (uint32_t)sizeof rsp);
    if (rc != VK_OK) return rc;
    n = rsp.count < n ? rsp.count : n;
    for (i = 0; i < n; i++) pSets[i] = rsp.handles[i];
    return VK_OK;
}

static void vk_UpdateDSets(VkDevice dev, uint32_t wCnt,
                           const VkWriteDSet *writes, uint32_t cCnt,
                           const void *copies) {
    uint32_t i, j, total_w = 0, total, idx = 0;
    uint8_t *buf;
    gm_req_vk_upd_dsets_t *q;
    gm_vk_desc_write_t *dw;
    gm_resp_vk_rc_t rsp;
    (void)cCnt;
    (void)copies;
    if (!dev || !writes || wCnt == 0) return;
    for (i = 0; i < wCnt; i++) {
        if (writes[i].pBufferInfo) total_w += writes[i].descriptorCount;
    }
    if (total_w == 0) return;
    total = (uint32_t)(sizeof(*q) + total_w * sizeof(*dw));
    buf = (uint8_t *)calloc(1, total);
    if (!buf) return;
    q = (gm_req_vk_upd_dsets_t *)buf;
    q->dev = dev->remote;
    q->write_count = total_w;
    dw = (gm_vk_desc_write_t *)(buf + sizeof(*q));
    for (i = 0; i < wCnt; i++) {
        if (!writes[i].pBufferInfo) continue;
        for (j = 0; j < writes[i].descriptorCount; j++) {
            dw[idx].dst_set = writes[i].dstSet;
            dw[idx].dst_binding = writes[i].dstBinding;
            dw[idx].dst_array_elem = writes[i].dstArrayElement + j;
            dw[idx].desc_type = writes[i].descriptorType;
            dw[idx].buf = writes[i].pBufferInfo[j].buffer;
            dw[idx].offset = writes[i].pBufferInfo[j].offset;
            dw[idx].range = writes[i].pBufferInfo[j].range;
            idx++;
        }
    }
    (void)vk_call_fix(GM_OP_VK_UPDATE_DESC_SETS, total, buf, &rsp,
                      (uint32_t)sizeof rsp);
    free(buf);
}

static void vk_CmdBindPipe(VkCommandBuffer cmd, uint32_t bp, VkPipeline p) {
    gm_req_vk_bind_pipe_t req;
    gm_resp_vk_rc_t rsp;
    if (!cmd) return;
    req.cmd = cmd->remote;
    req.pipeline = p;
    req.bind_point = bp;
    req.pad = 0;
    (void)vk_call_fix(GM_OP_VK_CMD_BIND_PIPELINE, (uint32_t)sizeof req, &req,
                      &rsp, (uint32_t)sizeof rsp);
}

static void vk_CmdBindDSets(VkCommandBuffer cmd, uint32_t bp,
                            VkPipelineLayout lay, uint32_t first, uint32_t cnt,
                            const VkDescriptorSet *sets, uint32_t dynCnt,
                            const uint32_t *dynOffs) {
    gm_req_vk_bind_dsets_t req;
    gm_resp_vk_rc_t rsp;
    uint32_t i;
    if (!cmd || cnt > GM_VK_MAX_ITEMS || dynCnt > GM_VK_MAX_ITEMS) return;
    memset(&req, 0, sizeof req);
    req.cmd = cmd->remote;
    req.layout = lay;
    req.bind_point = bp;
    req.first_set = first;
    req.set_count = cnt;
    req.dyn_count = dynCnt;
    for (i = 0; i < cnt; i++) req.sets[i] = sets[i];
    for (i = 0; i < dynCnt; i++) req.dyn_offsets[i] = dynOffs[i];
    (void)vk_call_fix(GM_OP_VK_CMD_BIND_DESC_SETS, (uint32_t)sizeof req, &req,
                      &rsp, (uint32_t)sizeof rsp);
}

static void vk_CmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y,
                           uint32_t z) {
    gm_req_vk_dispatch_t req;
    gm_resp_vk_rc_t rsp;
    if (!cmd) return;
    req.cmd = cmd->remote;
    req.x = x;
    req.y = y;
    req.z = z;
    req.pad = 0;
    (void)vk_call_fix(GM_OP_VK_CMD_DISPATCH, (uint32_t)sizeof req, &req, &rsp,
                      (uint32_t)sizeof rsp);
}

static void vk_CmdCopyBuf(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst,
                          uint32_t cnt, const VkBufCopy *regs) {
    uint32_t i, total;
    uint8_t *buf;
    gm_req_vk_copy_buf_t *q;
    gm_vk_buf_copy_t *r;
    gm_resp_vk_rc_t rsp;
    if (!cmd || !regs || cnt == 0 || cnt > GM_VK_MAX_ITEMS) return;
    total = (uint32_t)(sizeof(*q) + cnt * sizeof(*r));
    buf = (uint8_t *)calloc(1, total);
    if (!buf) return;
    q = (gm_req_vk_copy_buf_t *)buf;
    q->cmd = cmd->remote;
    q->src = src;
    q->dst = dst;
    q->region_count = cnt;
    r = (gm_vk_buf_copy_t *)(buf + sizeof(*q));
    for (i = 0; i < cnt; i++) {
        r[i].src_offset = regs[i].srcOffset;
        r[i].dst_offset = regs[i].dstOffset;
        r[i].size = regs[i].size;
    }
    (void)vk_call_fix(GM_OP_VK_CMD_COPY_BUFFER, total, buf, &rsp,
                      (uint32_t)sizeof rsp);
    free(buf);
}

static void vk_NoopDestroy(VkDevice dev, uint64_t h, const void *al) {
    (void)dev;
    (void)h;
    (void)al;
}

typedef struct {
    const char *name;
    PFN_vkVoid fn;
} vk_sym_t;

VK_EXPORT PFN_vkVoid vkGetInstanceProcAddr(VkInstance inst, const char *name);
VK_EXPORT PFN_vkVoid vkGetDeviceProcAddr(VkDevice dev, const char *name);

static const vk_sym_t vk_syms[] = {
    {"vkGetInstanceProcAddr", (PFN_vkVoid)vkGetInstanceProcAddr},
    {"vkGetDeviceProcAddr", (PFN_vkVoid)vkGetDeviceProcAddr},
    {"vkCreateInstance", (PFN_vkVoid)vk_CreateInst},
    {"vkDestroyInstance", (PFN_vkVoid)vk_DestroyInst},
    {"vkEnumerateInstanceExtensionProperties", (PFN_vkVoid)vk_EnumInstExt},
    {"vkEnumerateInstanceLayerProperties", (PFN_vkVoid)vk_EnumInstLayer},
    {"vkEnumerateInstanceVersion", (PFN_vkVoid)vk_EnumInstVer},
    {"vkEnumeratePhysicalDevices", (PFN_vkVoid)vk_EnumPhys},
    {"vkGetPhysicalDeviceProperties", (PFN_vkVoid)vk_GetPhysProps},
    {"vkGetPhysicalDeviceMemoryProperties", (PFN_vkVoid)vk_GetPhysMemProps},
    {"vkGetPhysicalDeviceQueueFamilyProperties", (PFN_vkVoid)vk_GetPhysQProps},
    {"vkGetPhysicalDeviceFeatures", (PFN_vkVoid)vk_GetPhysFeats},
    {"vkEnumerateDeviceExtensionProperties", (PFN_vkVoid)vk_EnumDevExt},
    {"vkCreateDevice", (PFN_vkVoid)vk_CreateDev},
    {"vkDestroyDevice", (PFN_vkVoid)vk_DestroyDev},
    {"vkGetDeviceQueue", (PFN_vkVoid)vk_GetDevQ},
    {"vkAllocateMemory", (PFN_vkVoid)vk_AllocMem},
    {"vkFreeMemory", (PFN_vkVoid)vk_FreeMem},
    {"vkMapMemory", (PFN_vkVoid)vk_MapMem},
    {"vkUnmapMemory", (PFN_vkVoid)vk_UnmapMem},
    {"vkFlushMappedMemoryRanges", (PFN_vkVoid)vk_FlushRanges},
    {"vkInvalidateMappedMemoryRanges", (PFN_vkVoid)vk_InvalRanges},
    {"vkCreateBuffer", (PFN_vkVoid)vk_CreateBuf},
    {"vkDestroyBuffer", (PFN_vkVoid)vk_DestroyBuf},
    {"vkGetBufferMemoryRequirements", (PFN_vkVoid)vk_GetBufMemReq},
    {"vkBindBufferMemory", (PFN_vkVoid)vk_BindBufMem},
    {"vkCreateCommandPool", (PFN_vkVoid)vk_CreateCPool},
    {"vkDestroyCommandPool", (PFN_vkVoid)vk_DestroyCPool},
    {"vkAllocateCommandBuffers", (PFN_vkVoid)vk_AllocCmds},
    {"vkFreeCommandBuffers", (PFN_vkVoid)vk_FreeCmds},
    {"vkBeginCommandBuffer", (PFN_vkVoid)vk_BeginCmd},
    {"vkEndCommandBuffer", (PFN_vkVoid)vk_EndCmd},
    {"vkQueueSubmit", (PFN_vkVoid)vk_QueueSubmit},
    {"vkQueueWaitIdle", (PFN_vkVoid)vk_QueueWaitIdle},
    {"vkCreateFence", (PFN_vkVoid)vk_CreateFence},
    {"vkWaitForFences", (PFN_vkVoid)vk_WaitFences},
    {"vkDestroyFence", (PFN_vkVoid)vk_DestroyFence},
    {"vkResetFences", (PFN_vkVoid)vk_ResetFences},
    {"vkCreateShaderModule", (PFN_vkVoid)vk_CreateShader},
    {"vkDestroyShaderModule", (PFN_vkVoid)vk_DestroyShader},
    {"vkCreateDescriptorSetLayout", (PFN_vkVoid)vk_CreateDsl},
    {"vkDestroyDescriptorSetLayout", (PFN_vkVoid)vk_NoopDestroy},
    {"vkCreatePipelineLayout", (PFN_vkVoid)vk_CreatePipeLay},
    {"vkDestroyPipelineLayout", (PFN_vkVoid)vk_NoopDestroy},
    {"vkCreateComputePipelines", (PFN_vkVoid)vk_CreateCompPipes},
    {"vkDestroyPipeline", (PFN_vkVoid)vk_NoopDestroy},
    {"vkCreateDescriptorPool", (PFN_vkVoid)vk_CreateDPool},
    {"vkDestroyDescriptorPool", (PFN_vkVoid)vk_NoopDestroy},
    {"vkAllocateDescriptorSets", (PFN_vkVoid)vk_AllocDSets},
    {"vkUpdateDescriptorSets", (PFN_vkVoid)vk_UpdateDSets},
    {"vkCmdBindPipeline", (PFN_vkVoid)vk_CmdBindPipe},
    {"vkCmdBindDescriptorSets", (PFN_vkVoid)vk_CmdBindDSets},
    {"vkCmdDispatch", (PFN_vkVoid)vk_CmdDispatch},
    {"vkCmdCopyBuffer", (PFN_vkVoid)vk_CmdCopyBuf},
};

static PFN_vkVoid vk_lookup(const char *name) {
    size_t i, n = sizeof(vk_syms) / sizeof(vk_syms[0]);
    if (!name) return NULL;
    for (i = 0; i < n; i++) {
        if (strcmp(vk_syms[i].name, name) == 0) return vk_syms[i].fn;
    }
    return NULL;
}

VK_EXPORT PFN_vkVoid vkGetInstanceProcAddr(VkInstance inst, const char *name) {
    (void)inst;
    return vk_lookup(name);
}

VK_EXPORT PFN_vkVoid vkGetDeviceProcAddr(VkDevice dev, const char *name) {
    (void)dev;
    return vk_lookup(name);
}

VK_EXPORT VkResult vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pVer) {
    if (!pVer) return VK_ERR_INIT;
    if (*pVer > 5u) *pVer = 5u;
    return VK_OK;
}

VK_EXPORT PFN_vkVoid vk_icdGetInstanceProcAddr(VkInstance inst,
                                               const char *name) {
    return vkGetInstanceProcAddr(inst, name);
}

VK_EXPORT PFN_vkVoid vk_icdGetPhysicalDeviceProcAddr(VkInstance inst,
                                                     const char *name) {
    (void)inst;
    return vk_lookup(name);
}
