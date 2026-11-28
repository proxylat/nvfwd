/* Fake libcudnn.so.9: cuDNN v7 conv+BN forwarder.
 * Exports cuDNN C symbols imported by the guest runtime; 36 conv+BN-path
 * symbols are real (descriptor shadow guest-side, conv + BN ops forwarded),
 * and the rest return CUDNN_STATUS_NOT_SUPPORTED so callers fall back. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "../proto/nvfwd.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define CDNN_EXPORT __declspec(dllexport)
typedef int (*gm_cudnn_call_fn)(uint32_t, const void *, uint32_t, void **, uint32_t *);
static int gm_cudnn_call(uint32_t op, const void *req, uint32_t n,
                         void **resp, uint32_t *rl) {
    static gm_cudnn_call_fn p_call = NULL;
    if (!p_call) {
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        if (!h) h = LoadLibraryA("nvcuda.dll");
        if (h) p_call = (gm_cudnn_call_fn)(void *)GetProcAddress(h, "gm_cudnn_call");
    }
    return p_call ? p_call(op, req, n, resp, rl) : -1;
}
#else
#define CDNN_EXPORT __attribute__((visibility("default")))
extern "C" int gm_cudnn_call(uint32_t op, const void *req, uint32_t n,
                             void **resp, uint32_t *rl);
#endif

/* cuDNN 9 status codes (cudnn_graph.h). */
#define CDNN_OK 0
#define CDNN_NOT_INIT 1001
#define CDNN_BAD_PARAM 2000
#define CDNN_NOT_SUPPORTED 3000

#define CDNN_VERSION 92801
#define CDNN_DIM_MAX 8

/* Opaque torch handles: private shadow structs. */
struct CdnnHandle { void *stream; };
struct CdnnTensor { int dtype, ndim; int dims[CDNN_DIM_MAX]; int strides[CDNN_DIM_MAX]; };
struct CdnnFilter { int dtype, format, ndim; int dims[CDNN_DIM_MAX]; };
struct CdnnConv { int ndim; int pad[CDNN_DIM_MAX]; int stride[CDNN_DIM_MAX]; int dilation[CDNN_DIM_MAX]; int mode, compute, groups, math; };

typedef struct CdnnHandle *cudnnHandle_t;
typedef struct CdnnTensor *cudnnTensorDescriptor_t;
typedef struct CdnnFilter *cudnnFilterDescriptor_t;
typedef struct CdnnConv *cudnnConvolutionDescriptor_t;
typedef void *cudaStream_t;

/* Torch's _v7 perf structs: {algo,status,time,memory,determinism,mathType,reserved[3]}. */
struct CdnnPerf { int algo, status; float time; size_t memory; int determinism, mathType, reserved[3]; };

static FILE *cdnn_lf = NULL;
static void cdnn_log(const char *tag, int v) {
    if (!cdnn_lf) {
        const char *e = getenv("GM_MISS_LOG");
        if (!e || !*e) return;
        cdnn_lf = fopen(e, "a");
        if (!cdnn_lf) return;
    }
    fprintf(cdnn_lf, "cudnn %s %d\n", tag, v);
    fflush(cdnn_lf);
}

/* --- handle / version (5) --- */
extern "C" CDNN_EXPORT int cudnnCreate(cudnnHandle_t *h) {
    if (!h) return CDNN_BAD_PARAM;
    cudnnHandle_t nh = (cudnnHandle_t)calloc(1, sizeof(struct CdnnHandle));
    if (!nh) return CDNN_NOT_INIT;
    *h = nh;
    cdnn_log("create", 0);
    return CDNN_OK;
}
extern "C" CDNN_EXPORT size_t cudnnGetVersion(void) { return CDNN_VERSION; }
extern "C" CDNN_EXPORT const char *cudnnGetErrorString(int s) {
    switch (s) {
    case CDNN_OK: return "CUDNN_STATUS_SUCCESS";
    case CDNN_NOT_INIT: return "CUDNN_STATUS_NOT_INITIALIZED";
    case CDNN_BAD_PARAM: return "CUDNN_STATUS_BAD_PARAM";
    default: return "CUDNN_STATUS_NOT_SUPPORTED";
    }
}
extern "C" CDNN_EXPORT int cudnnSetStream(cudnnHandle_t h, cudaStream_t s) {
    if (!h) return CDNN_BAD_PARAM;
    h->stream = s;
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnGetStream(cudnnHandle_t h, cudaStream_t *s) {
    if (!h || !s) return CDNN_BAD_PARAM;
    *s = h->stream;
    return CDNN_OK;
}

/* --- tensor descriptors (4) --- */
extern "C" CDNN_EXPORT int cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t *d) {
    if (!d) return CDNN_BAD_PARAM;
    *d = (cudnnTensorDescriptor_t)calloc(1, sizeof(struct CdnnTensor));
    return *d ? CDNN_OK : CDNN_NOT_INIT;
}
extern "C" CDNN_EXPORT int cudnnSetTensorNdDescriptor(cudnnTensorDescriptor_t d, int dtype,
        int nbDims, const int dimA[], const int strideA[]) {
    if (!d || !dimA || !strideA || nbDims < 1 || nbDims > CDNN_DIM_MAX) return CDNN_BAD_PARAM;
    d->dtype = dtype; d->ndim = nbDims;
    memcpy(d->dims, dimA, (size_t)nbDims * 4);
    memcpy(d->strides, strideA, (size_t)nbDims * 4);
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnGetTensorNdDescriptor(const cudnnTensorDescriptor_t d,
        int nbDimsReq, int *dtype, int *nbDims, int dimA[], int strideA[]) {
    if (!d || !dtype || !nbDims || !dimA || !strideA || nbDimsReq < d->ndim) return CDNN_BAD_PARAM;
    *dtype = d->dtype; *nbDims = d->ndim;
    memcpy(dimA, d->dims, (size_t)d->ndim * 4);
    memcpy(strideA, d->strides, (size_t)d->ndim * 4);
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t d) {
    free(d);
    return CDNN_OK;
}

/* --- filter descriptors (4) --- */
extern "C" CDNN_EXPORT int cudnnCreateFilterDescriptor(cudnnFilterDescriptor_t *d) {
    if (!d) return CDNN_BAD_PARAM;
    *d = (cudnnFilterDescriptor_t)calloc(1, sizeof(struct CdnnFilter));
    return *d ? CDNN_OK : CDNN_NOT_INIT;
}
extern "C" CDNN_EXPORT int cudnnSetFilterNdDescriptor(cudnnFilterDescriptor_t d, int dtype,
        int format, int nbDims, const int dimA[]) {
    if (!d || !dimA || nbDims < 1 || nbDims > CDNN_DIM_MAX) return CDNN_BAD_PARAM;
    d->dtype = dtype; d->format = format; d->ndim = nbDims;
    memcpy(d->dims, dimA, (size_t)nbDims * 4);
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnGetFilterNdDescriptor(const cudnnFilterDescriptor_t d,
        int nbDimsReq, int *dtype, int *format, int *nbDims, int dimA[]) {
    /* Signature mirrors cuDNN (requested-count second). */
    int n;
    if (!d || !dtype || !format || !nbDims || !dimA || nbDimsReq < d->ndim) return CDNN_BAD_PARAM;
    *format = d->format; *dtype = d->dtype; *nbDims = d->ndim;
    n = nbDimsReq < d->ndim ? nbDimsReq : d->ndim; /* == d->ndim given guard */
    memcpy(dimA, d->dims, (size_t)n * 4);
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnDestroyFilterDescriptor(cudnnFilterDescriptor_t d) {
    free(d);
    return CDNN_OK;
}

/* --- conv descriptors (5) --- */
extern "C" CDNN_EXPORT int cudnnCreateConvolutionDescriptor(cudnnConvolutionDescriptor_t *d) {
    if (!d) return CDNN_BAD_PARAM;
    *d = (cudnnConvolutionDescriptor_t)calloc(1, sizeof(struct CdnnConv));
    return *d ? CDNN_OK : CDNN_NOT_INIT;
}
extern "C" CDNN_EXPORT int cudnnSetConvolutionNdDescriptor(cudnnConvolutionDescriptor_t d,
        int arrayLength, const int padA[], const int strideA[], const int dilationA[],
        int mode, int computeType) {
    if (!d || !padA || !strideA || !dilationA || arrayLength < 1 || arrayLength > CDNN_DIM_MAX) return CDNN_BAD_PARAM;
    d->ndim = arrayLength; d->mode = mode; d->compute = computeType;
    memcpy(d->pad, padA, (size_t)arrayLength * 4);
    memcpy(d->stride, strideA, (size_t)arrayLength * 4);
    memcpy(d->dilation, dilationA, (size_t)arrayLength * 4);
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnSetConvolutionGroupCount(cudnnConvolutionDescriptor_t d, int n) {
    if (!d || n < 1) return CDNN_BAD_PARAM;
    d->groups = n;
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnSetConvolutionMathType(cudnnConvolutionDescriptor_t d, int m) {
    if (!d) return CDNN_BAD_PARAM;
    d->math = m;
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnDestroyConvolutionDescriptor(cudnnConvolutionDescriptor_t d) {
    free(d);
    return CDNN_OK;
}

/* --- local algo + workspace answers: algo 0 (IMPLICIT_GEMM), 0 bytes --- */
static int cdnn_algo(struct CdnnPerf *p, int req, int *ret) {
    if (!ret || !p || req < 1) return CDNN_BAD_PARAM;
    memset(p, 0, sizeof *p); /* algo=0, status=0, time=0, memory=0 */
    *ret = 1;
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnGetConvolutionForwardAlgorithm_v7(cudnnHandle_t h,
        const cudnnTensorDescriptor_t x, const cudnnFilterDescriptor_t w,
        const cudnnConvolutionDescriptor_t c, const cudnnTensorDescriptor_t y,
        int req, int *ret, struct CdnnPerf *p) {
    (void)h; (void)x; (void)w; (void)c; (void)y;
    return cdnn_algo(p, req, ret);
}
extern "C" CDNN_EXPORT int cudnnGetConvolutionBackwardDataAlgorithm_v7(cudnnHandle_t h,
        const cudnnFilterDescriptor_t w, const cudnnTensorDescriptor_t dy,
        const cudnnConvolutionDescriptor_t c, const cudnnTensorDescriptor_t dx,
        int req, int *ret, struct CdnnPerf *p) {
    (void)h; (void)w; (void)dy; (void)c; (void)dx;
    return cdnn_algo(p, req, ret);
}
extern "C" CDNN_EXPORT int cudnnGetConvolutionBackwardFilterAlgorithm_v7(cudnnHandle_t h,
        const cudnnTensorDescriptor_t x, const cudnnTensorDescriptor_t dy,
        const cudnnConvolutionDescriptor_t c, const cudnnFilterDescriptor_t dw,
        int req, int *ret, struct CdnnPerf *p) {
    (void)h; (void)x; (void)dy; (void)c; (void)dw;
    return cdnn_algo(p, req, ret);
}
static int cdnn_ws(size_t *n) {
    if (!n) return CDNN_BAD_PARAM;
    *n = 0;
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnGetConvolutionForwardWorkspaceSize(cudnnHandle_t h,
        const cudnnTensorDescriptor_t x, const cudnnFilterDescriptor_t w,
        const cudnnConvolutionDescriptor_t c, const cudnnTensorDescriptor_t y, int algo, size_t *n) {
    (void)h; (void)x; (void)w; (void)c; (void)y; (void)algo;
    return cdnn_ws(n);
}
extern "C" CDNN_EXPORT int cudnnGetConvolutionBackwardDataWorkspaceSize(cudnnHandle_t h,
        const cudnnFilterDescriptor_t w, const cudnnTensorDescriptor_t dy,
        const cudnnConvolutionDescriptor_t c, const cudnnTensorDescriptor_t dx, int algo, size_t *n) {
    (void)h; (void)w; (void)dy; (void)c; (void)dx; (void)algo;
    return cdnn_ws(n);
}
extern "C" CDNN_EXPORT int cudnnGetConvolutionBackwardFilterWorkspaceSize(cudnnHandle_t h,
        const cudnnTensorDescriptor_t x, const cudnnTensorDescriptor_t dy,
        const cudnnConvolutionDescriptor_t c, const cudnnFilterDescriptor_t dw, int algo, size_t *n) {
    (void)h; (void)x; (void)dy; (void)c; (void)dw; (void)algo;
    return cdnn_ws(n);
}

/* --- the 3 forwarded conv ops --- */
static void cdnn_fill_tensor(gm_req_cudnn_conv_t *q, int which,
        int dtype, int ndim, const int *dims, const int *strides, int format,
        uint64_t ptr) {
    int32_t *d, *s; int32_t *dt, *nd, *fm; uint64_t *pp;
    if (which == 0) { d = q->a_dims; s = q->a_strides; dt = &q->a_dtype; nd = &q->a_ndim; fm = &q->a_format; pp = &q->a; }
    else if (which == 1) { d = q->b_dims; s = q->b_strides; dt = &q->b_dtype; nd = &q->b_ndim; fm = &q->b_format; pp = &q->b; }
    else { d = q->c_dims; s = q->c_strides; dt = &q->c_dtype; nd = &q->c_ndim; fm = &q->c_format; pp = &q->c; }
    *dt = dtype; *nd = ndim; *fm = format; *pp = ptr;
    memcpy(d, dims, (size_t)ndim * 4);
    if (strides) memcpy(s, strides, (size_t)ndim * 4);
    else memset(s, 0, (size_t)ndim * 4);
}
/* Wire supports CUDNN_DATA_FLOAT (0), CUDNN_DATA_HALF (2), and CUDNN_DATA_BFLOAT16 (9). */
static int cdnn_dtype_ok(int dt) { return dt == 0 || dt == 2 || dt == 9; }
static int cdnn_conv_ok(int dt, int comp) {
    if (!cdnn_dtype_ok(dt)) return 0;
    return comp == 0 || (dt == 2 && comp == 2);
}

extern "C" CDNN_EXPORT int cudnnConvolutionForward(cudnnHandle_t h,
        const void *alpha, const cudnnTensorDescriptor_t x, const void *px,
        const cudnnFilterDescriptor_t w, const void *pw,
        const cudnnConvolutionDescriptor_t c, int algo,
        void *ws, size_t wsb, const void *beta,
        const cudnnTensorDescriptor_t y, void *py) {
    gm_req_cudnn_conv_t q;
    void *resp = NULL; uint32_t rl = 0;
    int st;
    if (!h) return CDNN_BAD_PARAM;
    if (!x || !w || !y || !c || !px || !pw || !py || !alpha || !beta) return CDNN_BAD_PARAM;
    if (!cdnn_conv_ok(x->dtype, c->compute) || w->dtype != x->dtype || y->dtype != x->dtype)
        return CDNN_NOT_SUPPORTED;
    if (wsb != 0 || ws != NULL || algo != 0) return CDNN_NOT_SUPPORTED;
    if (x->ndim != y->ndim || x->ndim != w->ndim || x->ndim < 3 || x->ndim > CDNN_DIM_MAX) return CDNN_NOT_SUPPORTED;
    if (c->ndim != x->ndim - 2) return CDNN_BAD_PARAM;
    memset(&q, 0, sizeof q);
    memcpy(&q.alpha, alpha, 4);
    memcpy(&q.beta, beta, 4);
    cdnn_fill_tensor(&q, 0, x->dtype, x->ndim, x->dims, x->strides, 0, (uint64_t)(uintptr_t)px);
    cdnn_fill_tensor(&q, 1, w->dtype, w->ndim, w->dims, NULL, w->format, (uint64_t)(uintptr_t)pw);
    cdnn_fill_tensor(&q, 2, y->dtype, y->ndim, y->dims, y->strides, 0, (uint64_t)(uintptr_t)py);
    memcpy(q.pad, c->pad, (size_t)c->ndim * 4);
    memcpy(q.stride, c->stride, (size_t)c->ndim * 4);
    memcpy(q.dilation, c->dilation, (size_t)c->ndim * 4);
    q.compute = c->compute; q.mode = c->mode; q.groups = c->groups; q.math = c->math;
    cdnn_log("fwd", x->dims[0]);
    st = gm_cudnn_call(GM_OP_CUDNN_FWD, &q, (uint32_t)sizeof q, &resp, &rl);
    if (st != 0 || !resp || rl < sizeof(gm_resp_cudnn_t)) { free(resp); return CDNN_NOT_SUPPORTED; }
    st = ((gm_resp_cudnn_t *)resp)->status;
    free(resp);
    return st == 0 ? CDNN_OK : CDNN_NOT_SUPPORTED;
}
extern "C" CDNN_EXPORT int cudnnConvolutionBackwardData(cudnnHandle_t h,
        const void *alpha, const cudnnFilterDescriptor_t w, const void *pw,
        const cudnnTensorDescriptor_t dy, const void *pdy,
        const cudnnConvolutionDescriptor_t c, int algo,
        void *ws, size_t wsb, const void *beta,
        const cudnnTensorDescriptor_t dx, void *pdx) {
    gm_req_cudnn_conv_t q;
    void *resp = NULL; uint32_t rl = 0;
    int st;
    if (!h) return CDNN_BAD_PARAM;
    if (!w || !dy || !dx || !c || !pw || !pdy || !pdx || !alpha || !beta) return CDNN_BAD_PARAM;
    if (!cdnn_conv_ok(w->dtype, c->compute) || dy->dtype != w->dtype || dx->dtype != w->dtype)
        return CDNN_NOT_SUPPORTED;
    if (wsb != 0 || ws != NULL || algo != 0) return CDNN_NOT_SUPPORTED;
    if (w->ndim != dy->ndim || w->ndim != dx->ndim || w->ndim < 3 || w->ndim > CDNN_DIM_MAX) return CDNN_NOT_SUPPORTED;
    if (c->ndim != w->ndim - 2) return CDNN_BAD_PARAM;
    memset(&q, 0, sizeof q);
    memcpy(&q.alpha, alpha, 4);
    memcpy(&q.beta, beta, 4);
    cdnn_fill_tensor(&q, 0, w->dtype, w->ndim, w->dims, NULL, w->format, (uint64_t)(uintptr_t)pw);
    cdnn_fill_tensor(&q, 1, dy->dtype, dy->ndim, dy->dims, dy->strides, 0, (uint64_t)(uintptr_t)pdy);
    cdnn_fill_tensor(&q, 2, dx->dtype, dx->ndim, dx->dims, dx->strides, 0, (uint64_t)(uintptr_t)pdx);
    memcpy(q.pad, c->pad, (size_t)c->ndim * 4);
    memcpy(q.stride, c->stride, (size_t)c->ndim * 4);
    memcpy(q.dilation, c->dilation, (size_t)c->ndim * 4);
    q.compute = c->compute; q.mode = c->mode; q.groups = c->groups; q.math = c->math;
    cdnn_log("bwdD", dy->dims[0]);
    st = gm_cudnn_call(GM_OP_CUDNN_BWD_DATA, &q, (uint32_t)sizeof q, &resp, &rl);
    if (st != 0 || !resp || rl < sizeof(gm_resp_cudnn_t)) { free(resp); return CDNN_NOT_SUPPORTED; }
    st = ((gm_resp_cudnn_t *)resp)->status;
    free(resp);
    return st == 0 ? CDNN_OK : CDNN_NOT_SUPPORTED;
}
extern "C" CDNN_EXPORT int cudnnConvolutionBackwardFilter(cudnnHandle_t h,
        const void *alpha, const cudnnTensorDescriptor_t x, const void *px,
        const cudnnTensorDescriptor_t dy, const void *pdy,
        const cudnnConvolutionDescriptor_t c, int algo,
        void *ws, size_t wsb, const void *beta,
        const cudnnFilterDescriptor_t dw, void *pdw) {
    gm_req_cudnn_conv_t q;
    void *resp = NULL; uint32_t rl = 0;
    int st;
    if (!h) return CDNN_BAD_PARAM;
    if (!x || !dy || !dw || !c || !px || !pdy || !pdw || !alpha || !beta) return CDNN_BAD_PARAM;
    if (!cdnn_conv_ok(x->dtype, c->compute) || dy->dtype != x->dtype || dw->dtype != x->dtype)
        return CDNN_NOT_SUPPORTED;
    if (wsb != 0 || ws != NULL || algo != 0) return CDNN_NOT_SUPPORTED;
    if (x->ndim != dy->ndim || x->ndim != dw->ndim || x->ndim < 3 || x->ndim > CDNN_DIM_MAX) return CDNN_NOT_SUPPORTED;
    if (c->ndim != x->ndim - 2) return CDNN_BAD_PARAM;
    memset(&q, 0, sizeof q);
    memcpy(&q.alpha, alpha, 4);
    memcpy(&q.beta, beta, 4);
    cdnn_fill_tensor(&q, 0, x->dtype, x->ndim, x->dims, x->strides, 0, (uint64_t)(uintptr_t)px);
    cdnn_fill_tensor(&q, 1, dy->dtype, dy->ndim, dy->dims, dy->strides, 0, (uint64_t)(uintptr_t)pdy);
    cdnn_fill_tensor(&q, 2, dw->dtype, dw->ndim, dw->dims, NULL, dw->format, (uint64_t)(uintptr_t)pdw);
    memcpy(q.pad, c->pad, (size_t)c->ndim * 4);
    memcpy(q.stride, c->stride, (size_t)c->ndim * 4);
    memcpy(q.dilation, c->dilation, (size_t)c->ndim * 4);
    q.compute = c->compute; q.mode = c->mode; q.groups = c->groups; q.math = c->math;
    cdnn_log("bwdF", x->dims[0]);
    st = gm_cudnn_call(GM_OP_CUDNN_BWD_FILTER, &q, (uint32_t)sizeof q, &resp, &rl);
    if (st != 0 || !resp || rl < sizeof(gm_resp_cudnn_t)) { free(resp); return CDNN_NOT_SUPPORTED; }
    st = ((gm_resp_cudnn_t *)resp)->status;
    free(resp);
    return st == 0 ? CDNN_OK : CDNN_NOT_SUPPORTED;
}

/* --- batchnorm path: descriptor derive is local; 3 compute ops forward ---
 * Same pattern as conv: fake descs never cross the wire (host re-derives
 * the bnScaleBiasMeanVar desc from x+mode); fp32 + bnOps==BN only, z/dz and
 * activation must be NULL, Ex workspace must be 0 (sizes come from op 86).
 * 9 symbols: Derive + ForwardTraining(Ex) + ForwardInference +
 * Backward(Ex) + 3 size queries. */
#define CDNN_BN_OPS_BN 0
#define CDNN_BN_PER_ACTIVATION 0
#define CDNN_BN_SPATIAL 1
#define CDNN_BN_SPATIAL_PERSISTENT 2

extern "C" CDNN_EXPORT int cudnnDeriveBNTensorDescriptor(
        cudnnTensorDescriptor_t derived, const cudnnTensorDescriptor_t x, int mode) {
    int i, s;
    if (!derived || !x) return CDNN_BAD_PARAM;
    if (mode < 0 || mode > 2) return CDNN_NOT_SUPPORTED;
    if (x->ndim < 2 || x->ndim > CDNN_DIM_MAX) return CDNN_NOT_SUPPORTED;
    derived->dtype = (x->dtype == 1) ? 1 : 0;
    derived->ndim = x->ndim;
    if (mode == CDNN_BN_PER_ACTIVATION) {
        memcpy(derived->dims, x->dims, (size_t)x->ndim * 4);
        derived->dims[0] = 1;
    } else {
        derived->dims[0] = 1; derived->dims[1] = x->dims[1];
        for (i = 2; i < x->ndim; i++) derived->dims[i] = 1;
    }
    s = 1; /* contiguous strides, innermost first */
    for (i = x->ndim - 1; i >= 0; i--) { derived->strides[i] = s; s *= derived->dims[i]; }
    return CDNN_OK;
}

/* Copy one guest tensor desc into wire slot a/b/c/d (which 0..3).
 * NULL desc or bad ndim marks the slot absent (host builds NULL). */
static void cdnn_bn_tensor(gm_req_cudnn_bn_t *q, int which,
        const cudnnTensorDescriptor_t d) {
    int32_t *dims, *str, *dt, *nd;
    if (which == 0) { dims = q->a_dims; str = q->a_strides; dt = &q->a_dtype; nd = &q->a_ndim; }
    else if (which == 1) { dims = q->b_dims; str = q->b_strides; dt = &q->b_dtype; nd = &q->b_ndim; }
    else if (which == 2) { dims = q->c_dims; str = q->c_strides; dt = &q->c_dtype; nd = &q->c_ndim; }
    else { dims = q->d_dims; str = q->d_strides; dt = &q->d_dtype; nd = &q->d_ndim; }
    if (!d || d->ndim < 1 || d->ndim > CDNN_DIM_MAX) { *nd = 0; *dt = 0; return; }
    *dt = d->dtype; *nd = d->ndim;
    memcpy(dims, d->dims, (size_t)d->ndim * 4);
    memcpy(str, d->strides, (size_t)d->ndim * 4);
}

/* Shared wire call: want = expected resp bytes (4 compute, 32 sizes). */
static int cdnn_bn_call(uint32_t op, gm_req_cudnn_bn_t *q, uint32_t want, void **rp) {
    void *resp = NULL; uint32_t rl = 0;
    int st = gm_cudnn_call(op, q, (uint32_t)sizeof *q, &resp, &rl);
    if (st != 0 || !resp || rl < want) { free(resp); return CDNN_NOT_SUPPORTED; }
    *rp = resp;
    return CDNN_OK;
}

/* One sizes round trip (op 86); host zeroes fields it cannot answer. */
static int cdnn_bn_sizes(int mode, const cudnnTensorDescriptor_t x,
        const cudnnTensorDescriptor_t y, const cudnnTensorDescriptor_t dy,
        const cudnnTensorDescriptor_t dx, uint64_t *f, uint64_t *b, uint64_t *r) {
    gm_req_cudnn_bn_t q;
    gm_resp_cudnn_bn_sizes_t *rp = NULL;
    memset(&q, 0, sizeof q);
    q.mode = mode; q.bnOps = CDNN_BN_OPS_BN;
    cdnn_bn_tensor(&q, 0, x);
    cdnn_bn_tensor(&q, 1, y);
    cdnn_bn_tensor(&q, 2, dy);
    cdnn_bn_tensor(&q, 3, dx);
    if (cdnn_bn_call(GM_OP_CUDNN_BN_SIZES, &q, sizeof *rp, (void **)&rp) != CDNN_OK)
        return CDNN_NOT_SUPPORTED;
    *f = rp->fwd_ws; *b = rp->bwd_ws; *r = rp->reserve;
    free(rp);
    return CDNN_OK;
}

extern "C" CDNN_EXPORT int cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
        cudnnHandle_t h, int mode, int bnOps,
        const cudnnTensorDescriptor_t x, const cudnnTensorDescriptor_t z,
        const cudnnTensorDescriptor_t y, const cudnnTensorDescriptor_t bn,
        const void *act, size_t *n) {
    uint64_t f = 0, b = 0, r = 0;
    int scr;
    if (!h || !x || !y || !bn || !n) return CDNN_BAD_PARAM;
    if ((z && z != y) || act || bnOps != CDNN_BN_OPS_BN) return CDNN_NOT_SUPPORTED;
    if (!cdnn_dtype_ok(x->dtype) || !cdnn_dtype_ok(y->dtype) || bn->dtype != 0)
        return CDNN_NOT_SUPPORTED;
    scr = cdnn_bn_sizes(mode, x, y, NULL, NULL, &f, &b, &r);
    if (scr != CDNN_OK) return CDNN_NOT_SUPPORTED;
    *n = (size_t)f;
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnGetBatchNormalizationBackwardExWorkspaceSize(
        cudnnHandle_t h, int mode, int bnOps,
        const cudnnTensorDescriptor_t x, const cudnnTensorDescriptor_t y,
        const cudnnTensorDescriptor_t dy, const cudnnTensorDescriptor_t dz,
        const cudnnTensorDescriptor_t dx, const cudnnTensorDescriptor_t dbn,
        const void *act, size_t *n) {
    uint64_t f = 0, b = 0, r = 0;
    int scr;
    if (!h || !x || !y || !dy || !dx || !dbn || !n) return CDNN_BAD_PARAM;
    if (dz || act || bnOps != CDNN_BN_OPS_BN) return CDNN_NOT_SUPPORTED;
    if (!cdnn_dtype_ok(x->dtype) || !cdnn_dtype_ok(y->dtype) ||
        !cdnn_dtype_ok(dy->dtype) || !cdnn_dtype_ok(dx->dtype) || dbn->dtype != 0)
        return CDNN_NOT_SUPPORTED;
    scr = cdnn_bn_sizes(mode, x, y, dy, dx, &f, &b, &r);
    if (scr != CDNN_OK) return CDNN_NOT_SUPPORTED;
    *n = (size_t)b;
    return CDNN_OK;
}
extern "C" CDNN_EXPORT int cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
        cudnnHandle_t h, int mode, int bnOps, const void *act,
        const cudnnTensorDescriptor_t x, size_t *n) {
    uint64_t f = 0, b = 0, r = 0;
    int scr;
    if (!h || !x || !n) return CDNN_BAD_PARAM;
    if (act || bnOps != CDNN_BN_OPS_BN) return CDNN_NOT_SUPPORTED;
    if (!cdnn_dtype_ok(x->dtype)) return CDNN_NOT_SUPPORTED;
    scr = cdnn_bn_sizes(mode, x, NULL, NULL, NULL, &f, &b, &r);
    if (scr != CDNN_OK) return CDNN_NOT_SUPPORTED;
    *n = (size_t)r;
    return CDNN_OK;
}

/* Tensor desc with supported dtype and a channel dim. */
static int cdnn_bn_dtype_ok(const cudnnTensorDescriptor_t d) {
    return d && cdnn_dtype_ok(d->dtype) && d->ndim >= 2 && d->ndim <= CDNN_DIM_MAX;
}

extern "C" CDNN_EXPORT int cudnnBatchNormalizationForwardTrainingEx(
        cudnnHandle_t h, int mode, int bnOps,
        const void *alpha, const void *beta,
        const cudnnTensorDescriptor_t x, const void *px,
        const cudnnTensorDescriptor_t z, const void *pz,
        const cudnnTensorDescriptor_t y, void *py,
        const cudnnTensorDescriptor_t bn, const void *scale, const void *bias,
        double avg, void *runMean, void *runVar, double eps,
        void *saveMean, void *saveInvVar,
        void *act, void *ws, size_t wsb, void *rsrv, size_t rsrvb) {
    gm_req_cudnn_bn_t q;
    gm_resp_cudnn_t *rp = NULL;
    int st;
    if (!h) return CDNN_BAD_PARAM;
    if (!x || !y || !bn || !px || !py || !alpha || !beta || !scale || !bias) return CDNN_BAD_PARAM;
    /* torch aliases zDesc=yDesc with (usually) NULL data = no-op fusion slot;
     * host always gets NULL z. Any real residual data stays fail-closed. */
    if ((z && z != y) || pz || act) {
        cdnn_log("bnFwdT-zrej", ((z && z != y) ? 1 : 0) + (pz ? 2 : 0) + (act ? 4 : 0));
        return CDNN_NOT_SUPPORTED;
    }
    if (bnOps != CDNN_BN_OPS_BN || ws || wsb) return CDNN_NOT_SUPPORTED;
    if (!cdnn_bn_dtype_ok(x) || !cdnn_bn_dtype_ok(y) || bn->dtype != 0) return CDNN_NOT_SUPPORTED;
    memset(&q, 0, sizeof q);
    memcpy(&q.alpha, alpha, 4);
    memcpy(&q.beta, beta, 4);
    q.epsilon = eps; q.avgFactor = avg;
    q.mode = mode; q.bnOps = bnOps; q.ex = 1; q.p_dtype = 0;
    cdnn_bn_tensor(&q, 0, x);
    cdnn_bn_tensor(&q, 1, y);
    q.p[0] = (uint64_t)(uintptr_t)px; q.p[1] = (uint64_t)(uintptr_t)py;
    q.p[2] = (uint64_t)(uintptr_t)scale; q.p[3] = (uint64_t)(uintptr_t)bias;
    q.p[4] = (uint64_t)(uintptr_t)runMean; q.p[5] = (uint64_t)(uintptr_t)runVar;
    q.p[6] = (uint64_t)(uintptr_t)saveMean; q.p[7] = (uint64_t)(uintptr_t)saveInvVar;
    q.rsrv = (uint64_t)(uintptr_t)rsrv; q.rsrv_bytes = (uint64_t)rsrvb;
    cdnn_log("bnFwdT", x->dims[0]);
    if (cdnn_bn_call(GM_OP_CUDNN_BN_FWD_TRAIN, &q, sizeof *rp, (void **)&rp) != CDNN_OK)
        return CDNN_NOT_SUPPORTED;
    st = rp->status;
    free(rp);
    return st == 0 ? CDNN_OK : CDNN_NOT_SUPPORTED;
}
extern "C" CDNN_EXPORT int cudnnBatchNormalizationForwardTraining(
        cudnnHandle_t h, int mode,
        const void *alpha, const void *beta,
        const cudnnTensorDescriptor_t x, const void *px,
        const cudnnTensorDescriptor_t y, void *py,
        const cudnnTensorDescriptor_t bn, const void *scale, const void *bias,
        double avg, void *runMean, void *runVar, double eps,
        void *saveMean, void *saveInvVar) {
    gm_req_cudnn_bn_t q;
    gm_resp_cudnn_t *rp = NULL;
    int st;
    if (!h) return CDNN_BAD_PARAM;
    if (!x || !y || !bn || !px || !py || !alpha || !beta || !scale || !bias) return CDNN_BAD_PARAM;
    if (!cdnn_bn_dtype_ok(x) || !cdnn_bn_dtype_ok(y) || bn->dtype != 0) return CDNN_NOT_SUPPORTED;
    memset(&q, 0, sizeof q);
    memcpy(&q.alpha, alpha, 4);
    memcpy(&q.beta, beta, 4);
    q.epsilon = eps; q.avgFactor = avg;
    q.mode = mode; q.bnOps = CDNN_BN_OPS_BN; q.ex = 0; q.p_dtype = 0;
    cdnn_bn_tensor(&q, 0, x);
    cdnn_bn_tensor(&q, 1, y);
    q.p[0] = (uint64_t)(uintptr_t)px; q.p[1] = (uint64_t)(uintptr_t)py;
    q.p[2] = (uint64_t)(uintptr_t)scale; q.p[3] = (uint64_t)(uintptr_t)bias;
    q.p[4] = (uint64_t)(uintptr_t)runMean; q.p[5] = (uint64_t)(uintptr_t)runVar;
    q.p[6] = (uint64_t)(uintptr_t)saveMean; q.p[7] = (uint64_t)(uintptr_t)saveInvVar;
    cdnn_log("bnFwdT", x->dims[0]);
    if (cdnn_bn_call(GM_OP_CUDNN_BN_FWD_TRAIN, &q, sizeof *rp, (void **)&rp) != CDNN_OK)
        return CDNN_NOT_SUPPORTED;
    st = rp->status;
    free(rp);
    return st == 0 ? CDNN_OK : CDNN_NOT_SUPPORTED;
}
extern "C" CDNN_EXPORT int cudnnBatchNormalizationForwardInference(
        cudnnHandle_t h, int mode,
        const void *alpha, const void *beta,
        const cudnnTensorDescriptor_t x, const void *px,
        const cudnnTensorDescriptor_t y, void *py,
        const cudnnTensorDescriptor_t bn, const void *scale, const void *bias,
        const void *estMean, const void *estVar, double eps) {
    gm_req_cudnn_bn_t q;
    gm_resp_cudnn_t *rp = NULL;
    int st;
    if (!h) return CDNN_BAD_PARAM;
    if (!x || !y || !bn || !px || !py || !alpha || !beta || !scale || !bias || !estMean || !estVar)
        return CDNN_BAD_PARAM;
    if (!cdnn_bn_dtype_ok(x) || !cdnn_bn_dtype_ok(y) || bn->dtype != 0) return CDNN_NOT_SUPPORTED;
    memset(&q, 0, sizeof q);
    memcpy(&q.alpha, alpha, 4);
    memcpy(&q.beta, beta, 4);
    q.epsilon = eps;
    q.mode = mode; q.bnOps = CDNN_BN_OPS_BN; q.ex = 0; q.p_dtype = 0;
    cdnn_bn_tensor(&q, 0, x);
    cdnn_bn_tensor(&q, 1, y);
    q.p[0] = (uint64_t)(uintptr_t)px; q.p[1] = (uint64_t)(uintptr_t)py;
    q.p[2] = (uint64_t)(uintptr_t)scale; q.p[3] = (uint64_t)(uintptr_t)bias;
    q.p[4] = (uint64_t)(uintptr_t)estMean; q.p[5] = (uint64_t)(uintptr_t)estVar;
    cdnn_log("bnFwdI", x->dims[0]);
    if (cdnn_bn_call(GM_OP_CUDNN_BN_FWD_INFER, &q, sizeof *rp, (void **)&rp) != CDNN_OK)
        return CDNN_NOT_SUPPORTED;
    st = rp->status;
    free(rp);
    return st == 0 ? CDNN_OK : CDNN_NOT_SUPPORTED;
}
extern "C" CDNN_EXPORT int cudnnBatchNormalizationBackwardEx(
        cudnnHandle_t h, int mode, int bnOps,
        const void *alphaD, const void *betaD, const void *alphaP, const void *betaP,
        const cudnnTensorDescriptor_t x, const void *px,
        const cudnnTensorDescriptor_t y, const void *py,
        const cudnnTensorDescriptor_t dy, const void *pdy,
        const cudnnTensorDescriptor_t dz, void *pdz,
        const cudnnTensorDescriptor_t dx, void *pdx,
        const cudnnTensorDescriptor_t dbn, const void *scale, const void *bias,
        void *dscale, void *dbias, double eps,
        const void *saveMean, const void *saveInvVar,
        void *act, void *ws, size_t wsb, void *rsrv, size_t rsrvb) {
    gm_req_cudnn_bn_t q;
    gm_resp_cudnn_t *rp = NULL;
    int st;
    if (!h) return CDNN_BAD_PARAM;
    /* torch omits y/py and bias for Ex bwd (unused without fused activation);
     * real cuDNN accepts NULL there. y desc NULL -> wire ndim 0 -> host NULL. */
    if (!x || !dy || !dx || !dbn || !px || !pdy || !pdx) return CDNN_BAD_PARAM;
    if (!alphaD || !betaD || !alphaP || !betaP || !scale || !dscale || !dbias) return CDNN_BAD_PARAM;
    if (dz || pdz || act) return CDNN_NOT_SUPPORTED;
    if (bnOps != CDNN_BN_OPS_BN || ws || wsb) return CDNN_NOT_SUPPORTED;
    if (!cdnn_bn_dtype_ok(x) || (y && !cdnn_bn_dtype_ok(y)) || !cdnn_bn_dtype_ok(dy) ||
        !cdnn_bn_dtype_ok(dx) || dbn->dtype != 0) return CDNN_NOT_SUPPORTED;
    memset(&q, 0, sizeof q);
    memcpy(&q.alpha, alphaD, 4);
    memcpy(&q.beta, betaD, 4);
    memcpy(&q.alpha2, alphaP, 4);
    memcpy(&q.beta2, betaP, 4);
    q.epsilon = eps;
    q.mode = mode; q.bnOps = bnOps; q.ex = 1; q.p_dtype = 0;
    cdnn_bn_tensor(&q, 0, x);
    cdnn_bn_tensor(&q, 1, y);
    cdnn_bn_tensor(&q, 2, dy);
    cdnn_bn_tensor(&q, 3, dx);
    q.p[0] = (uint64_t)(uintptr_t)px; q.p[1] = (uint64_t)(uintptr_t)py;
    q.p[2] = (uint64_t)(uintptr_t)pdy; q.p[3] = (uint64_t)(uintptr_t)pdx;
    q.p[4] = (uint64_t)(uintptr_t)scale; q.p[5] = (uint64_t)(uintptr_t)bias;
    q.p[6] = (uint64_t)(uintptr_t)dscale; q.p[7] = (uint64_t)(uintptr_t)dbias;
    q.p[8] = (uint64_t)(uintptr_t)saveMean; q.p[9] = (uint64_t)(uintptr_t)saveInvVar;
    q.rsrv = (uint64_t)(uintptr_t)rsrv; q.rsrv_bytes = (uint64_t)rsrvb;
    cdnn_log("bnBwd", x->dims[0]);
    if (cdnn_bn_call(GM_OP_CUDNN_BN_BWD, &q, sizeof *rp, (void **)&rp) != CDNN_OK)
        return CDNN_NOT_SUPPORTED;
    st = rp->status;
    free(rp);
    return st == 0 ? CDNN_OK : CDNN_NOT_SUPPORTED;
}
extern "C" CDNN_EXPORT int cudnnBatchNormalizationBackward(
        cudnnHandle_t h, int mode,
        const void *alphaD, const void *betaD, const void *alphaP, const void *betaP,
        const cudnnTensorDescriptor_t x, const void *px,
        const cudnnTensorDescriptor_t dy, const void *pdy,
        const cudnnTensorDescriptor_t dx, void *pdx,
        const cudnnTensorDescriptor_t dbn, const void *scale,
        void *dscale, void *dbias, double eps,
        const void *saveMean, const void *saveInvVar) {
    gm_req_cudnn_bn_t q;
    gm_resp_cudnn_t *rp = NULL;
    int st;
    if (!h) return CDNN_BAD_PARAM;
    if (!x || !dy || !dx || !dbn || !px || !pdy || !pdx) return CDNN_BAD_PARAM;
    if (!alphaD || !betaD || !alphaP || !betaP || !scale || !dscale || !dbias) return CDNN_BAD_PARAM;
    if (!cdnn_bn_dtype_ok(x) || !cdnn_bn_dtype_ok(dy) || !cdnn_bn_dtype_ok(dx) || dbn->dtype != 0)
        return CDNN_NOT_SUPPORTED;
    memset(&q, 0, sizeof q);
    memcpy(&q.alpha, alphaD, 4);
    memcpy(&q.beta, betaD, 4);
    memcpy(&q.alpha2, alphaP, 4);
    memcpy(&q.beta2, betaP, 4);
    q.epsilon = eps;
    q.mode = mode; q.bnOps = CDNN_BN_OPS_BN; q.ex = 0; q.p_dtype = 0;
    cdnn_bn_tensor(&q, 0, x);
    cdnn_bn_tensor(&q, 2, dy);
    cdnn_bn_tensor(&q, 3, dx);
    q.p[0] = (uint64_t)(uintptr_t)px;
    q.p[2] = (uint64_t)(uintptr_t)pdy; q.p[3] = (uint64_t)(uintptr_t)pdx;
    q.p[4] = (uint64_t)(uintptr_t)scale;
    q.p[6] = (uint64_t)(uintptr_t)dscale; q.p[7] = (uint64_t)(uintptr_t)dbias;
    q.p[8] = (uint64_t)(uintptr_t)saveMean; q.p[9] = (uint64_t)(uintptr_t)saveInvVar;
    cdnn_log("bnBwd", x->dims[0]);
    if (cdnn_bn_call(GM_OP_CUDNN_BN_BWD, &q, sizeof *rp, (void **)&rp) != CDNN_OK)
        return CDNN_NOT_SUPPORTED;
    st = rp->status;
    free(rp);
    return st == 0 ? CDNN_OK : CDNN_NOT_SUPPORTED;
}

/* --- remaining 50 status-returning symbols: fail closed --- */
#define CDNN_STUB(n) extern "C" CDNN_EXPORT int n(...) { return CDNN_NOT_SUPPORTED; }
CDNN_STUB(cudnnBackendCreateDescriptor)
CDNN_STUB(cudnnBackendDestroyDescriptor)
CDNN_STUB(cudnnBackendExecute)
CDNN_STUB(cudnnBackendFinalize)
CDNN_STUB(cudnnBackendGetAttribute)
CDNN_STUB(cudnnBackendSetAttribute)
CDNN_STUB(cudnnConvolutionBiasActivationForward)
CDNN_STUB(cudnnCreateActivationDescriptor)
CDNN_STUB(cudnnCreateCTCLossDescriptor)
CDNN_STUB(cudnnCreateDropoutDescriptor)
CDNN_STUB(cudnnCreatePoolingDescriptor)
CDNN_STUB(cudnnCreateRNNDataDescriptor)
CDNN_STUB(cudnnCreateRNNDescriptor)
CDNN_STUB(cudnnCreateSpatialTransformerDescriptor)
CDNN_STUB(cudnnCTCLoss)
CDNN_STUB(cudnnCTCLoss_v8)
CDNN_STUB(cudnnDestroyActivationDescriptor)
CDNN_STUB(cudnnDestroyCTCLossDescriptor)
CDNN_STUB(cudnnDestroyDropoutDescriptor)
CDNN_STUB(cudnnDestroyPoolingDescriptor)
CDNN_STUB(cudnnDestroyRNNDataDescriptor)
CDNN_STUB(cudnnDestroyRNNDescriptor)
CDNN_STUB(cudnnDestroySpatialTransformerDescriptor)
CDNN_STUB(cudnnDropoutGetStatesSize)
CDNN_STUB(cudnnFindConvolutionBackwardDataAlgorithmEx)
CDNN_STUB(cudnnFindConvolutionBackwardFilterAlgorithmEx)
CDNN_STUB(cudnnFindConvolutionForwardAlgorithmEx)
CDNN_STUB(cudnnGetCTCLossWorkspaceSize)
CDNN_STUB(cudnnGetCTCLossWorkspaceSize_v8)
CDNN_STUB(cudnnGetRNNTempSpaceSizes)
CDNN_STUB(cudnnGetRNNWeightParams)
CDNN_STUB(cudnnGetRNNWeightSpaceSize)
CDNN_STUB(cudnnPoolingForward)
CDNN_STUB(cudnnRestoreDropoutDescriptor)
CDNN_STUB(cudnnRNNBackwardData_v8)
CDNN_STUB(cudnnRNNBackwardWeights_v8)
CDNN_STUB(cudnnRNNForward)
CDNN_STUB(cudnnSetActivationDescriptor)
CDNN_STUB(cudnnSetCTCLossDescriptorEx)
CDNN_STUB(cudnnSetCTCLossDescriptor_v9)
CDNN_STUB(cudnnSetDropoutDescriptor)
CDNN_STUB(cudnnSetPooling2dDescriptor)
CDNN_STUB(cudnnSetRNNDataDescriptor)
CDNN_STUB(cudnnSetRNNDescriptor_v8)
CDNN_STUB(cudnnSetSpatialTransformerNdDescriptor)
CDNN_STUB(cudnnSpatialTfGridGeneratorBackward)
CDNN_STUB(cudnnSpatialTfGridGeneratorForward)
CDNN_STUB(cudnnSpatialTfSamplerBackward)
CDNN_STUB(cudnnSpatialTfSamplerForward)

/* --- 2 non-status returns: benign values --- */
extern "C" CDNN_EXPORT size_t cudnnGetCudartVersion(void) { return 12060; }
extern "C" CDNN_EXPORT const char *cudnnGetLastErrorString(void) { return ""; }
/* Library version query (libtorch_python.so imports it): type 0/1/2 ->
 * major/minor/patch of the faked 9.28.1. */
extern "C" CDNN_EXPORT int cudnnGetProperty(int type, int *val) {
    static const int v[3] = { 9, 28, 1 };
    if (!val || type < 0 || type > 2) return CDNN_BAD_PARAM;
    *val = v[type];
    return CDNN_OK;
}
