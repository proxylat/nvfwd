#ifndef CUDA_DYN_H
#define CUDA_DYN_H

/* Dynamic nvcuda loader: resolve cu* entries at runtime; if the driver
   library is absent, CUDA ops return 801. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "net_compat.h" /* HMODULE/LoadLibraryA + GM_NVCUDA_NAME per platform */

typedef int CUresult;
typedef unsigned long long CUdeviceptr;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;
typedef int CUjit_option;
typedef int CUdevice;

typedef CUresult (*cu_init_f)(unsigned);
typedef CUresult (*cu_count_f)(int *);
typedef CUresult (*cu_devget_f)(CUdevice *device, int ordinal);
typedef CUresult (*cu_ctxcreate_f)(void **pctx, unsigned int flags, CUdevice dev);
typedef CUresult (*cu_ctxdestroy_f)(void *ctx);
typedef CUresult (*cu_alloc_f)(CUdeviceptr *, unsigned long long);
typedef CUresult (*cu_free_f)(CUdeviceptr);
typedef CUresult (*cu_h2d_f)(CUdeviceptr, const void *, unsigned long long);
typedef CUresult (*cu_d2h_f)(void *, CUdeviceptr, unsigned long long);
typedef CUresult (*cu_modlod_f)(CUmodule *, const void *);
typedef CUresult (*cu_getfn_f)(CUfunction *, CUmodule, const char *);
typedef CUresult (*cu_launch_f)(CUfunction, unsigned, unsigned, unsigned,
                                unsigned, unsigned, unsigned, unsigned,
                                CUstream, void **, void **);
typedef CUresult (*cu_devattr_f)(int *pi, int attrib, CUdevice dev);
typedef CUresult (*cu_pctxretain_f)(void **pctx, CUdevice dev);
typedef CUresult (*cu_pctxreset_f)(CUdevice dev);
typedef CUresult (*cu_ctxsetcurrent_f)(void *ctx);
typedef CUresult (*cu_devname_f)(char *name, int len, CUdevice dev);
typedef CUresult (*cu_meminfo_f)(size_t *free, size_t *total);
typedef CUresult (*cu_devuuid_f)(void *id, CUdevice real_dev);

static cu_init_f p_cuInit = 0;
static cu_count_f p_cuDeviceGetCount = 0;
static cu_devget_f p_cuDeviceGet = 0;
static cu_ctxcreate_f p_cuCtxCreate_v2 = 0;
static cu_ctxdestroy_f p_cuCtxDestroy = 0;
static cu_alloc_f p_cuMemAlloc_v2 = 0;
static cu_free_f p_cuMemFree_v2 = 0;
static cu_h2d_f p_cuMemcpyHtoD_v2 = 0;
static cu_d2h_f p_cuMemcpyDtoH_v2 = 0;
static cu_modlod_f p_cuModuleLoadData = 0;
static cu_getfn_f p_cuModuleGetFunction = 0;
static cu_launch_f p_cuLaunchKernel = 0;
static cu_devattr_f p_cuDeviceGetAttribute = 0;
static cu_pctxretain_f p_cuDevicePrimaryCtxRetain = 0;
static cu_pctxreset_f p_cuDevicePrimaryCtxReset = 0;
static cu_ctxsetcurrent_f p_cuCtxSetCurrent = 0;
static cu_devname_f p_cuDeviceGetName = 0;
static cu_meminfo_f p_cuMemGetInfo_v2 = 0;
static cu_devuuid_f p_cuDeviceGetUuid = 0;
typedef CUresult (*cu_ctxsync_f)(void);
typedef CUresult (*cu_streamcreate_f)(CUstream *, unsigned int);
typedef CUresult (*cu_streamsync_f)(CUstream);
typedef CUresult (*cu_streamdestroy_f)(CUstream);
typedef CUresult (*cu_eventcreate_f)(CUevent *, unsigned int);
typedef CUresult (*cu_eventrecord_f)(CUevent, CUstream);
typedef CUresult (*cu_eventsync_f)(CUevent);
typedef CUresult (*cu_eventdestroy_f)(CUevent);
typedef CUresult (*cu_h2dasync_f)(CUdeviceptr, const void *, unsigned long long, CUstream);
typedef CUresult (*cu_d2hasync_f)(void *, CUdeviceptr, unsigned long long, CUstream);
typedef CUresult (*cu_d2dasync_f)(CUdeviceptr, CUdeviceptr, unsigned long long, CUstream);
typedef CUresult (*cu_memcpy2dasync_f)(const void *, CUstream);
typedef CUresult (*cu_memsetd8async_f)(CUdeviceptr, unsigned char, unsigned long long, CUstream);
typedef CUresult (*cu_funcattr_f)(int *, int, CUfunction);
typedef CUresult (*cu_funcsetattr_f)(CUfunction, int, int);
typedef CUresult (*cu_kgetattr_f)(int *, int, void *, CUdevice);
typedef CUresult (*cu_ksetattr_f)(int, int, void *, CUdevice);
typedef CUresult (*cu_mloadex_f)(CUmodule *, const void *, unsigned int, CUjit_option *, void **);
typedef CUresult (*cu_driverver_f)(int *);
typedef CUresult (*cu_luid_f)(char *, unsigned int *, CUdevice);
typedef CUresult (*cu_pcibus_f)(char *, int, CUdevice);
typedef void *CUlibrary;
typedef void *CUkernel;
/* CUlaunchConfig (CUDA 12, 64-bit): grid 0..11, block 12..23, shm 24..27,
 * stream 32..39, attrs 40..47, numAttrs 48..51. */
typedef struct { unsigned g[6]; unsigned shm; unsigned _p; void *stream; void *attrs; unsigned nattr; unsigned _p2; } gm_launch_config_t;
typedef CUresult (*cu_libload_f)(void **, const void *, int *, void **, unsigned, int *, void **, unsigned);
typedef CUresult (*cu_libgetk_f)(void **, void *, const char *);
typedef CUresult (*cu_launchex_f)(const void *, void *, void **, void **);
typedef CUresult (*cu_libgetkcount_f)(unsigned int *, void *);
typedef CUresult (*cu_libenumk_f)(void **, unsigned int, void *);
typedef CUresult (*cu_kgetname_f)(const char **, void *);
typedef CUresult (*cu_kgetfunc_f)(void **, void *);
typedef CUresult (*cu_kgetparaminfo_f)(void *, size_t, size_t *, size_t *);
typedef CUresult (*cu_fgetname_f)(const char **, void *);
typedef CUresult (*cu_fgetparaminfo_f)(void *, size_t, size_t *, size_t *);
typedef CUresult (*cu_libgetunified_f)(void **, void *, const char *);
typedef CUresult (*cu_kgetparamcount_f)(void *, size_t *);
typedef CUresult (*cu_fgetparamcount_f)(void *, size_t *);
typedef CUresult (*cu_libunload_f)(void *);
typedef CUresult (*cu_modunload_f)(void *);
/* Pinned host memory (ops 74-76): soft-loaded like the library path so old
 * drivers still boot; handlers return 801 while these stay NULL. */
typedef CUresult (*cu_streamwait_f)(CUstream, CUevent, unsigned int);
typedef CUresult (*cu_eventquery_f)(CUevent);
typedef CUresult (*cu_streamquery_f)(CUstream);
typedef CUresult (*cu_hostalloc_f)(void **, size_t, unsigned);
typedef CUresult (*cu_hostgetdev_f)(CUdeviceptr *, void *, unsigned);
typedef CUresult (*cu_hostfree_f)(void *);
typedef void *CUgraph;
typedef void *CUgraphExec;
typedef CUresult (*cu_stream_bcap_f)(CUstream, unsigned int);
typedef CUresult (*cu_stream_ecap_f)(CUstream, CUgraph *);
typedef CUresult (*cu_stream_iscap_f)(CUstream, unsigned int *);
typedef CUresult (*cu_graph_inst_flags_f)(CUgraphExec *, CUgraph,
                                          unsigned long long);
typedef CUresult (*cu_graph_inst_v2_f)(CUgraphExec *, CUgraph, void *, char *,
                                       size_t);
typedef CUresult (*cu_graph_launch_f)(CUgraphExec, CUstream);
typedef CUresult (*cu_graph_destroy_f)(CUgraph);
typedef CUresult (*cu_graph_exec_destroy_f)(CUgraphExec);
typedef struct {
    uint32_t result;
    uint32_t pad;
    void *err_node;
    void *from_node;
} gm_graph_upd_info_t;
typedef CUresult (*cu_graph_exec_upd_f)(CUgraphExec, CUgraph, void *,
                                        unsigned int *);
typedef CUresult (*cu_graph_exec_upd_v2_f)(CUgraphExec, CUgraph,
                                           gm_graph_upd_info_t *);
typedef struct { char bytes[16]; } gm_cu_uuid_t;

typedef void (*tools_getbuf_f)(void **ptr, unsigned long long *size);

typedef struct {
    uint64_t size;
    tools_getbuf_f get_unknown_buffer;
} gm_tools_table_t;

typedef int (*cu_get_export_table_f)(const void **tbl, const gm_cu_uuid_t *id);
static cu_get_export_table_f p_cuGetExportTable = 0;
static int cu_avail = 0;
static HMODULE cu_h = 0;
static cu_ctxsync_f p_cuCtxSynchronize = 0;
static cu_streamcreate_f p_cuStreamCreate = 0;
static cu_streamsync_f p_cuStreamSynchronize = 0;
static cu_streamdestroy_f p_cuStreamDestroy_v2 = 0;
static cu_eventcreate_f p_cuEventCreate = 0;
static cu_eventrecord_f p_cuEventRecord = 0;
static cu_eventsync_f p_cuEventSynchronize = 0;
static cu_eventdestroy_f p_cuEventDestroy_v2 = 0;
static cu_h2dasync_f p_cuMemcpyHtoDAsync_v2 = 0;
static cu_d2hasync_f p_cuMemcpyDtoHAsync_v2 = 0;
static cu_d2dasync_f p_cuMemcpyDtoDAsync_v2 = 0;
static cu_memcpy2dasync_f p_cuMemcpy2DAsync_v2 = 0;
static cu_memsetd8async_f p_cuMemsetD8Async = 0;
static cu_funcattr_f p_cuFuncGetAttribute = 0;
static cu_funcsetattr_f p_cuFuncSetAttribute = 0;
static cu_kgetattr_f p_cuKernelGetAttribute = 0;
static cu_ksetattr_f p_cuKernelSetAttribute = 0;
static cu_mloadex_f p_cuModuleLoadDataEx = 0;
static cu_driverver_f p_cuDriverGetVersion = 0;
static cu_luid_f p_cuDeviceGetLuid = 0;
static cu_pcibus_f p_cuDeviceGetPciBusId = 0;
static cu_libload_f p_cuLibraryLoadData = 0;
static cu_libgetk_f p_cuLibraryGetKernel = 0;
static cu_launchex_f p_cuLaunchKernelEx = 0;
static cu_libgetkcount_f p_cuLibraryGetKernelCount = 0;
static cu_libenumk_f p_cuLibraryEnumerateKernels = 0;
static cu_kgetname_f p_cuKernelGetName = 0;
static cu_kgetfunc_f p_cuKernelGetFunction = 0;
static cu_kgetparaminfo_f p_cuKernelGetParamInfo = 0;
static cu_fgetname_f p_cuFuncGetName = 0;
static cu_fgetparaminfo_f p_cuFuncGetParamInfo = 0;
static cu_libgetunified_f p_cuLibraryGetUnifiedFunction = 0;
static cu_kgetparamcount_f p_cuKernelGetParamCount = 0;
static cu_fgetparamcount_f p_cuFuncGetParamCount = 0;
static cu_libunload_f p_cuLibraryUnload = 0;
static cu_modunload_f p_cuModuleUnload = 0;
static cu_hostalloc_f p_cuMemHostAlloc = 0;
static cu_hostgetdev_f p_cuMemHostGetDevicePointer = 0;
static cu_hostfree_f p_cuMemFreeHost = 0;
#ifdef NVFWD_PROFILE
typedef CUresult (*cu_prof_f)(void);
static cu_prof_f p_cuProfilerStart = 0;
static cu_prof_f p_cuProfilerStop = 0;
#endif
/* Stream wait/query (ops 77-79): soft-loaded, handlers 801 while NULL. */
static cu_streamwait_f p_cuStreamWaitEvent = 0;
static cu_eventquery_f p_cuEventQuery = 0;
static cu_streamquery_f p_cuStreamQuery = 0;
/* CUDA Graph capture/replay (ops 92..98): soft-loaded. */
static cu_stream_bcap_f p_cuStreamBeginCapture = 0;
static cu_stream_ecap_f p_cuStreamEndCapture = 0;
static cu_stream_iscap_f p_cuStreamIsCapturing = 0;
static cu_graph_inst_flags_f p_cuGraphInstantiateWithFlags = 0;
static cu_graph_inst_v2_f p_cuGraphInstantiate_v2 = 0;
static cu_graph_launch_f p_cuGraphLaunch = 0;
static cu_graph_destroy_f p_cuGraphDestroy = 0;
static cu_graph_exec_destroy_f p_cuGraphExecDestroy = 0;
static cu_graph_exec_upd_f p_cuGraphExecUpdate = 0;
static cu_graph_exec_upd_v2_f p_cuGraphExecUpdate_v2 = 0;

/* 0 when all entries resolve, -1 otherwise. Retries LoadLibrary while the
   DLL is missing so INIT can succeed without a restart. */
static HMODULE cu_open_driver(void) {
  HMODULE h = 0;
#ifdef _WIN32
  char path[MAX_PATH];
  DWORD n = GetEnvironmentVariableA("GM_NVCUDA_PATH", path, sizeof path);
  if (n > 0 && n < (DWORD)sizeof path)
    h = LoadLibraryA(path);
  if (!h) {
    UINT sn = GetSystemDirectoryA(path, sizeof path);
    if (sn > 0 && sn < sizeof path) {
      int wn = snprintf(path + sn, sizeof path - sn, "\\%s", GM_NVCUDA_NAME);
      if (wn > 0 && (size_t)wn < sizeof path - sn)
        h = LoadLibraryA(path);
    }
  }
#else
  const char *envp = getenv("GM_NVCUDA_PATH");
  if (envp && *envp) h = LoadLibraryA(envp);
  if (!h) h = LoadLibraryA(GM_NVCUDA_PATH);
#endif
  if (!h) h = LoadLibraryA(GM_NVCUDA_NAME);
  return h;
}

static int cu_load(void) {
  if (cu_avail)
    return 0;
  if (!cu_h) {
    cu_h = cu_open_driver();
    if (!cu_h) {
      printf("cuda: %s not available, ops return 801\n", GM_NVCUDA_NAME);
      fflush(stdout);
      return -1;
    }
  }
  p_cuInit = (cu_init_f)(void *)GetProcAddress(cu_h, "cuInit");
  p_cuDeviceGetCount = (cu_count_f)(void *)GetProcAddress(cu_h, "cuDeviceGetCount");
  p_cuMemAlloc_v2 = (cu_alloc_f)(void *)GetProcAddress(cu_h, "cuMemAlloc_v2");
  p_cuMemFree_v2 = (cu_free_f)(void *)GetProcAddress(cu_h, "cuMemFree_v2");
  p_cuMemcpyHtoD_v2 = (cu_h2d_f)(void *)GetProcAddress(cu_h, "cuMemcpyHtoD_v2");
  p_cuMemcpyDtoH_v2 = (cu_d2h_f)(void *)GetProcAddress(cu_h, "cuMemcpyDtoH_v2");
  p_cuModuleLoadData = (cu_modlod_f)(void *)GetProcAddress(cu_h, "cuModuleLoadData");
  p_cuModuleGetFunction =
      (cu_getfn_f)(void *)GetProcAddress(cu_h, "cuModuleGetFunction");
  p_cuLaunchKernel = (cu_launch_f)(void *)GetProcAddress(cu_h, "cuLaunchKernel");
  p_cuDeviceGet = (cu_devget_f)(void *)GetProcAddress(cu_h, "cuDeviceGet");
  p_cuCtxCreate_v2 = (cu_ctxcreate_f)(void *)GetProcAddress(cu_h, "cuCtxCreate_v2");
  p_cuCtxDestroy = (cu_ctxdestroy_f)(void *)GetProcAddress(cu_h, "cuCtxDestroy");
  p_cuDeviceGetAttribute =
      (cu_devattr_f)(void *)GetProcAddress(cu_h, "cuDeviceGetAttribute");
  p_cuDevicePrimaryCtxRetain =
      (cu_pctxretain_f)(void *)GetProcAddress(cu_h, "cuDevicePrimaryCtxRetain");
  p_cuDevicePrimaryCtxReset =
      (cu_pctxreset_f)(void *)GetProcAddress(cu_h, "cuDevicePrimaryCtxReset");
  p_cuCtxSetCurrent =
      (cu_ctxsetcurrent_f)(void *)GetProcAddress(cu_h, "cuCtxSetCurrent");
  p_cuDeviceGetName =
      (cu_devname_f)(void *)GetProcAddress(cu_h, "cuDeviceGetName");
  p_cuMemGetInfo_v2 =
      (cu_meminfo_f)(void *)GetProcAddress(cu_h, "cuMemGetInfo_v2");
  p_cuDeviceGetUuid =
      (cu_devuuid_f)(void *)GetProcAddress(cu_h, "cuDeviceGetUuid");
  p_cuDriverGetVersion =
      (cu_driverver_f)(void *)GetProcAddress(cu_h, "cuDriverGetVersion");
  p_cuDeviceGetLuid =
      (cu_luid_f)(void *)GetProcAddress(cu_h, "cuDeviceGetLuid");
  p_cuDeviceGetPciBusId =
      (cu_pcibus_f)(void *)GetProcAddress(cu_h, "cuDeviceGetPCIBusId");
    p_cuCtxSynchronize =
        (cu_ctxsync_f)(void *)GetProcAddress(cu_h, "cuCtxSynchronize");
    p_cuStreamCreate =
        (cu_streamcreate_f)(void *)GetProcAddress(cu_h, "cuStreamCreate");
    p_cuStreamSynchronize =
        (cu_streamsync_f)(void *)GetProcAddress(cu_h, "cuStreamSynchronize");
    p_cuStreamDestroy_v2 =
        (cu_streamdestroy_f)(void *)GetProcAddress(cu_h, "cuStreamDestroy_v2");
    p_cuEventCreate =
        (cu_eventcreate_f)(void *)GetProcAddress(cu_h, "cuEventCreate");
    p_cuEventRecord =
        (cu_eventrecord_f)(void *)GetProcAddress(cu_h, "cuEventRecord");
    p_cuEventSynchronize =
        (cu_eventsync_f)(void *)GetProcAddress(cu_h, "cuEventSynchronize");
    p_cuEventDestroy_v2 =
        (cu_eventdestroy_f)(void *)GetProcAddress(cu_h, "cuEventDestroy_v2");
    p_cuMemcpyHtoDAsync_v2 =
        (cu_h2dasync_f)(void *)GetProcAddress(cu_h, "cuMemcpyHtoDAsync_v2");
    p_cuMemcpyDtoHAsync_v2 =
        (cu_d2hasync_f)(void *)GetProcAddress(cu_h, "cuMemcpyDtoHAsync_v2");
    p_cuMemcpyDtoDAsync_v2 =
        (cu_d2dasync_f)(void *)GetProcAddress(cu_h, "cuMemcpyDtoDAsync_v2");
    p_cuMemcpy2DAsync_v2 =
        (cu_memcpy2dasync_f)(void *)GetProcAddress(cu_h, "cuMemcpy2DAsync_v2");
    p_cuMemsetD8Async =
        (cu_memsetd8async_f)(void *)GetProcAddress(cu_h, "cuMemsetD8Async");
    p_cuFuncGetAttribute =
        (cu_funcattr_f)(void *)GetProcAddress(cu_h, "cuFuncGetAttribute");
    p_cuModuleLoadDataEx =
        (cu_mloadex_f)(void *)GetProcAddress(cu_h, "cuModuleLoadDataEx");
    p_cuGetExportTable =
        (cu_get_export_table_f)(void *)GetProcAddress(cu_h, "cuGetExportTable");
    /* Soft-loaded library APIs: unsupported drivers return 801 when NULL. */
    p_cuLibraryLoadData =
        (cu_libload_f)(void *)GetProcAddress(cu_h, "cuLibraryLoadData");
    p_cuLibraryGetKernel =
        (cu_libgetk_f)(void *)GetProcAddress(cu_h, "cuLibraryGetKernel");
    p_cuLaunchKernelEx =
        (cu_launchex_f)(void *)GetProcAddress(cu_h, "cuLaunchKernelEx");
    p_cuLibraryGetKernelCount =
        (cu_libgetkcount_f)(void *)GetProcAddress(cu_h, "cuLibraryGetKernelCount");
    p_cuLibraryEnumerateKernels =
        (cu_libenumk_f)(void *)GetProcAddress(cu_h, "cuLibraryEnumerateKernels");
    p_cuKernelGetName =
        (cu_kgetname_f)(void *)GetProcAddress(cu_h, "cuKernelGetName");
    p_cuKernelGetFunction =
        (cu_kgetfunc_f)(void *)GetProcAddress(cu_h, "cuKernelGetFunction");
    p_cuFuncSetAttribute =
        (cu_funcsetattr_f)(void *)GetProcAddress(cu_h, "cuFuncSetAttribute");
    p_cuKernelGetAttribute =
        (cu_kgetattr_f)(void *)GetProcAddress(cu_h, "cuKernelGetAttribute");
    p_cuKernelSetAttribute =
        (cu_ksetattr_f)(void *)GetProcAddress(cu_h, "cuKernelSetAttribute");
    p_cuKernelGetParamInfo =
        (cu_kgetparaminfo_f)(void *)GetProcAddress(cu_h, "cuKernelGetParamInfo");
    p_cuFuncGetName =
        (cu_fgetname_f)(void *)GetProcAddress(cu_h, "cuFuncGetName");
    p_cuFuncGetParamInfo =
        (cu_fgetparaminfo_f)(void *)GetProcAddress(cu_h, "cuFuncGetParamInfo");
    p_cuLibraryGetUnifiedFunction =
        (cu_libgetunified_f)(void *)GetProcAddress(cu_h, "cuLibraryGetUnifiedFunction");
    p_cuKernelGetParamCount =
        (cu_kgetparamcount_f)(void *)GetProcAddress(cu_h, "cuKernelGetParamCount");
    p_cuFuncGetParamCount =
        (cu_fgetparamcount_f)(void *)GetProcAddress(cu_h, "cuFuncGetParamCount");
    p_cuLibraryUnload =
        (cu_libunload_f)(void *)GetProcAddress(cu_h, "cuLibraryUnload");
    p_cuModuleUnload =
        (cu_modunload_f)(void *)GetProcAddress(cu_h, "cuModuleUnload");
    p_cuMemHostAlloc =
        (cu_hostalloc_f)(void *)GetProcAddress(cu_h, "cuMemHostAlloc");
    p_cuMemHostGetDevicePointer =
        (cu_hostgetdev_f)(void *)GetProcAddress(cu_h, "cuMemHostGetDevicePointer_v2");
    if (!p_cuMemHostGetDevicePointer)
        p_cuMemHostGetDevicePointer =
            (cu_hostgetdev_f)(void *)GetProcAddress(cu_h, "cuMemHostGetDevicePointer");
    p_cuMemFreeHost =
        (cu_hostfree_f)(void *)GetProcAddress(cu_h, "cuMemFreeHost");
#ifdef NVFWD_PROFILE
    p_cuProfilerStart =
        (cu_prof_f)(void *)GetProcAddress(cu_h, "cuProfilerStart");
    p_cuProfilerStop =
        (cu_prof_f)(void *)GetProcAddress(cu_h, "cuProfilerStop");
#endif
    p_cuStreamWaitEvent =
        (cu_streamwait_f)(void *)GetProcAddress(cu_h, "cuStreamWaitEvent");
    p_cuEventQuery =
        (cu_eventquery_f)(void *)GetProcAddress(cu_h, "cuEventQuery");
    p_cuStreamQuery =
        (cu_streamquery_f)(void *)GetProcAddress(cu_h, "cuStreamQuery");
    p_cuStreamBeginCapture =
        (cu_stream_bcap_f)(void *)GetProcAddress(cu_h, "cuStreamBeginCapture_v2");
    if (!p_cuStreamBeginCapture)
        p_cuStreamBeginCapture =
            (cu_stream_bcap_f)(void *)GetProcAddress(cu_h, "cuStreamBeginCapture");
    p_cuStreamEndCapture =
        (cu_stream_ecap_f)(void *)GetProcAddress(cu_h, "cuStreamEndCapture");
    p_cuStreamIsCapturing =
        (cu_stream_iscap_f)(void *)GetProcAddress(cu_h, "cuStreamIsCapturing");
    p_cuGraphInstantiateWithFlags =
        (cu_graph_inst_flags_f)(void *)GetProcAddress(
            cu_h, "cuGraphInstantiateWithFlags");
    p_cuGraphInstantiate_v2 =
        (cu_graph_inst_v2_f)(void *)GetProcAddress(cu_h, "cuGraphInstantiate_v2");
    if (!p_cuGraphInstantiate_v2)
        p_cuGraphInstantiate_v2 =
            (cu_graph_inst_v2_f)(void *)GetProcAddress(cu_h, "cuGraphInstantiate");
    p_cuGraphLaunch =
        (cu_graph_launch_f)(void *)GetProcAddress(cu_h, "cuGraphLaunch");
    p_cuGraphDestroy =
        (cu_graph_destroy_f)(void *)GetProcAddress(cu_h, "cuGraphDestroy");
    p_cuGraphExecDestroy =
        (cu_graph_exec_destroy_f)(void *)GetProcAddress(
            cu_h, "cuGraphExecDestroy");
    p_cuGraphExecUpdate =
        (cu_graph_exec_upd_f)(void *)GetProcAddress(cu_h, "cuGraphExecUpdate");
    p_cuGraphExecUpdate_v2 =
        (cu_graph_exec_upd_v2_f)(void *)GetProcAddress(
            cu_h, "cuGraphExecUpdate_v2");
  if (!p_cuInit || !p_cuDeviceGetCount || !p_cuMemAlloc_v2 || !p_cuMemFree_v2 ||
      !p_cuMemcpyHtoD_v2 || !p_cuMemcpyDtoH_v2 || !p_cuModuleLoadData ||
      !p_cuModuleGetFunction || (!p_cuLaunchKernel && !p_cuLaunchKernelEx) ||
      !p_cuDeviceGet ||
      !p_cuCtxCreate_v2 || !p_cuDeviceGetAttribute || !p_cuDevicePrimaryCtxRetain ||
      !p_cuCtxSetCurrent || !p_cuDeviceGetName || !p_cuMemGetInfo_v2 ||
      !p_cuDeviceGetUuid || !p_cuCtxSynchronize || !p_cuStreamCreate ||
        !p_cuStreamSynchronize || !p_cuStreamDestroy_v2 || !p_cuEventCreate ||
        !p_cuEventRecord || !p_cuEventSynchronize || !p_cuEventDestroy_v2 ||
        !p_cuMemcpyHtoDAsync_v2 || !p_cuMemcpyDtoHAsync_v2 || !p_cuMemsetD8Async ||
        !p_cuFuncGetAttribute || !p_cuModuleLoadDataEx) {
    printf("cuda: %s missing entry, ops return 801\n", GM_NVCUDA_NAME);
    fflush(stdout);
    FreeLibrary(cu_h);
    cu_h = 0;
    return -1;
  }
  cu_avail = 1;
  printf("cuda: loaded %s\n", GM_NVCUDA_NAME);
  fflush(stdout);
  CUresult cr = p_cuInit(0);
  if (cr != 0) { printf("cuda: cuInit failed: %d\n", cr); fflush(stdout); return -1; }
  CUdevice dev = 0;
  cr = p_cuDeviceGet(&dev, 0);
  if (cr != 0) { printf("cuda: cuDeviceGet failed: %d\n", cr); fflush(stdout); return -1; }
  return 0;
}

#endif
