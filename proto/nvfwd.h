#ifndef GPUMIXER_PROTO_H
#define GPUMIXER_PROTO_H

#include <stdint.h>

#define GPUMIXER_MAGIC 0x47505852u
#define NVFWD_WIRE_VER 1u
/* Default ports only: server takes --port/--bind; the guest takes
 * GPUMIXER_HOST from env and dial("host:port") overrides per call. */
#define GPUMIXER_PORT 27182

typedef enum {
    GM_OP_INIT = 1,
    GM_OP_DEVICE_GET_COUNT = 2,
} gm_op_t;

typedef struct {
    uint32_t magic;
    uint32_t op;
    uint32_t len;
} gm_header_t;

#define GM_FLAG_NO_REPLY 0x80000000u
#define GM_OP_MASK       0x7FFFFFFFu

/* Status codes carried in every response's status field. */
#define GM_OK 0
#define GM_ERR_UNKNOWN_OP -1
#define GM_ERR_BAD_MSG -2
#define GM_ERR_NOT_SUPPORTED 801 /* same value as CUDA_ERROR_NOT_SUPPORTED */
#define GM_ERR_QUOTA -3

/* Follow-on ops for the vectorAdd path. Values 1-2 above are frozen. */
#define GM_OP_MEM_ALLOC 3
#define GM_OP_MEMCPY_H2D 4
#define GM_OP_MEMCPY_D2H 5
#define GM_OP_MEM_FREE 6
#define GM_OP_LAUNCH_KERNELSTUB 7 /* stub: always GM_ERR_NOT_SUPPORTED */

/* Upper bound on one inline transfer; caps a guest-controlled len before malloc. */
#define GM_MAX_XFER_BYTES (64u * 1024u * 1024u)

/* Framing: header.len = sizeof(req struct) + inline payload bytes
   (payload only for MEMCPY_H2D requests and MEMCPY_D2H responses).
   Same-arch only, so no byte swapping in milestone one. */

typedef struct { uint32_t flags; } gm_req_init_t; /* flags must be 0 */
typedef struct { int32_t status; } gm_resp_init_t;

typedef struct { uint32_t reserved; } gm_req_device_get_count_t;
typedef struct { int32_t status; uint32_t count; } gm_resp_device_get_count_t;

typedef struct { uint64_t size; } gm_req_mem_alloc_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t handle; } gm_resp_mem_alloc_t;

typedef struct { uint64_t dst; uint64_t size; } gm_req_memcpy_h2d_t;
typedef struct { int32_t status; } gm_resp_memcpy_h2d_t;

typedef struct { uint64_t src; uint64_t size; } gm_req_memcpy_d2h_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t size; } gm_resp_memcpy_d2h_t;

typedef struct { uint64_t handle; } gm_req_mem_free_t;
typedef struct { int32_t status; } gm_resp_mem_free_t;

typedef struct { uint32_t reserved; } gm_req_launch_kernelstub_t;
typedef struct { int32_t status; } gm_resp_launch_kernelstub_t;

#ifdef __cplusplus
#define GM_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define GM_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

GM_STATIC_ASSERT(sizeof(gm_req_init_t) == 4, "gm_req_init_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_init_t) == 4, "gm_resp_init_t size");
GM_STATIC_ASSERT(sizeof(gm_req_device_get_count_t) == 4, "gm_req_device_get_count_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_device_get_count_t) == 8, "gm_resp_device_get_count_t size");
GM_STATIC_ASSERT(sizeof(gm_req_mem_alloc_t) == 8, "gm_req_mem_alloc_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_mem_alloc_t) == 16, "gm_resp_mem_alloc_t size");
GM_STATIC_ASSERT(sizeof(gm_req_memcpy_h2d_t) == 16, "gm_req_memcpy_h2d_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_memcpy_h2d_t) == 4, "gm_resp_memcpy_h2d_t size");
GM_STATIC_ASSERT(sizeof(gm_req_memcpy_d2h_t) == 16, "gm_req_memcpy_d2h_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_memcpy_d2h_t) == 16, "gm_resp_memcpy_d2h_t size");
GM_STATIC_ASSERT(sizeof(gm_req_mem_free_t) == 8, "gm_req_mem_free_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_mem_free_t) == 4, "gm_resp_mem_free_t size");
GM_STATIC_ASSERT(sizeof(gm_req_launch_kernelstub_t) == 4, "gm_req_launch_kernelstub_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_launch_kernelstub_t) == 4, "gm_resp_launch_kernelstub_t size");

/* Real-backend ops: load PTX, resolve a function, launch it. */
#define GM_OP_MODULE_LOAD 8
#define GM_OP_GET_FUNCTION 9
#define GM_OP_LAUNCH_KERNEL 10

#define GM_MAX_PTX_BYTES (1u << 20)
#define GM_FUNC_NAME_MAX 64u
#define GM_MAX_LAUNCH_ARGS 4096u

typedef struct {
    uint64_t size; /* PTX text bytes appended after this struct */
} gm_req_module_load_t;

typedef struct {
    int32_t status;
    uint64_t handle;
} gm_resp_module_load_t;

typedef struct {
    uint64_t module;
    char name[GM_FUNC_NAME_MAX];
} gm_req_get_function_t;

typedef struct {
    int32_t status;
    uint64_t function;
} gm_resp_get_function_t;

typedef struct {
    uint64_t function;
    uint32_t gx;
    uint32_t gy;
    uint32_t gz;
    uint32_t bx;
    uint32_t by;
    uint32_t bz;
    uint32_t args_size; /* flat 8-byte param slots appended after this struct */
} gm_req_launch_kernel_t;

typedef struct {
    int32_t status;
} gm_resp_launch_kernel_t;

GM_STATIC_ASSERT(sizeof(gm_req_module_load_t) == 8, "gm_req_module_load_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_module_load_t) == 16, "gm_resp_module_load_t size");
GM_STATIC_ASSERT(sizeof(gm_req_get_function_t) == 72, "gm_req_get_function_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_get_function_t) == 16, "gm_resp_get_function_t size");
GM_STATIC_ASSERT(sizeof(gm_req_launch_kernel_t) == 40, "gm_req_launch_kernel_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_launch_kernel_t) == 4, "gm_resp_launch_kernel_t size");

/* Device and context setup path for runtime clients (cudart). */
#define GM_OP_DEVICE_GET 11
#define GM_OP_DEVICE_GET_ATTRIBUTE 12
#define GM_OP_PRIMARY_CTX_RETAIN 13

typedef struct { int32_t ordinal; } gm_req_device_get_t;
typedef struct { int32_t status; int32_t device; } gm_resp_device_get_t;

typedef struct { int32_t device; int32_t attribute; } gm_req_device_get_attribute_t;
typedef struct { int32_t status; int32_t value; } gm_resp_device_get_attribute_t;

typedef struct { int32_t device; uint32_t flags; } gm_req_primary_ctx_retain_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t ctx; } gm_resp_primary_ctx_retain_t;

GM_STATIC_ASSERT(sizeof(gm_req_device_get_t) == 4, "gm_req_device_get_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_device_get_t) == 8, "gm_resp_device_get_t size");
GM_STATIC_ASSERT(sizeof(gm_req_device_get_attribute_t) == 8, "gm_req_device_get_attribute_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_device_get_attribute_t) == 8, "gm_resp_device_get_attribute_t size");
GM_STATIC_ASSERT(sizeof(gm_req_primary_ctx_retain_t) == 8, "gm_req_primary_ctx_retain_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_primary_ctx_retain_t) == 16, "gm_resp_primary_ctx_retain_t size");

/* Device name for runtime clients that print the card. */
#define GM_OP_DEVICE_GET_NAME 14

typedef struct { int32_t device; } gm_req_device_get_name_t;
typedef struct { int32_t status; char name[256]; } gm_resp_device_get_name_t;

GM_STATIC_ASSERT(sizeof(gm_req_device_get_name_t) == 4, "gm_req_device_get_name_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_device_get_name_t) == 260, "gm_resp_device_get_name_t size");

/* Total memory for runtime memory planning. */
#define GM_OP_DEVICE_TOTAL_MEM 15
#define GM_OP_DEVICE_GET_UUID 16

#define GM_OP_CTX_SET_CURRENT 17
#define GM_OP_CTX_SYNCHRONIZE 18
#define GM_OP_STREAM_CREATE 19
#define GM_OP_STREAM_SYNCHRONIZE 20
#define GM_OP_STREAM_DESTROY 21
#define GM_OP_EVENT_CREATE 22
#define GM_OP_EVENT_RECORD 23
#define GM_OP_EVENT_SYNCHRONIZE 24
#define GM_OP_EVENT_DESTROY 25
#define GM_OP_MEMCPY_H2D_ASYNC 26
#define GM_OP_MEMCPY_D2H_ASYNC 27
#define GM_OP_MEMSET_D8_ASYNC 28
#define GM_OP_FUNC_GET_ATTRIBUTE 29
#define GM_OP_MODULE_LOAD_DATA_EX 30
#define GM_OP_TOOLS_BUFFER 31

#define GM_OP_DRIVER_VERSION 32
#define GM_OP_DEVICE_GET_LUID 33
#define GM_OP_DEVICE_GET_PCI_BUS 34

typedef struct { int32_t status; int32_t version; } gm_resp_driver_version_t;
typedef struct { int32_t device; } gm_req_luid_t;
typedef struct { int32_t status; char luid[8]; uint32_t mask; } gm_resp_luid_t;
typedef struct { int32_t device; } gm_req_pci_t;
typedef struct { int32_t status; char id[16]; } gm_resp_pci_t;

GM_STATIC_ASSERT(sizeof(gm_resp_driver_version_t) == 8, "gm_resp_driver_version_t size");
GM_STATIC_ASSERT(sizeof(gm_req_luid_t) == 4, "gm_req_luid_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_luid_t) == 16, "gm_resp_luid_t size");
GM_STATIC_ASSERT(sizeof(gm_req_pci_t) == 4, "gm_req_pci_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_pci_t) == 20, "gm_resp_pci_t size");

/* Debug probe of a real export-table interface on the host (caps tables). */
#define GM_OP_DEBUG_IFACE 35

typedef struct { uint8_t guid[16]; int32_t slot_a; int32_t slot_b; } gm_req_debug_iface_t;
typedef struct {
    int32_t status;
    uint32_t size;      /* real table[0] in bytes, 0 if no table */
    int32_t sa_status;  /* slot_a call status, -9 skipped */
    uint32_t pad1;
    uint64_t a_out1;
    uint64_t a_out2;
    int32_t sb_status;  /* slot_b call status, -9 skipped */
    uint32_t pad2;
    uint64_t b_out1;
    uint64_t b_out2;
} gm_resp_debug_iface_t;
GM_STATIC_ASSERT(sizeof(gm_req_debug_iface_t) == 24, "gm_req_debug_iface_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_debug_iface_t) == 56, "gm_resp_debug_iface_t size");

/* Debug read of host memory (SEH-guarded). Used to identify pointers
 * returned by probed slots, e.g. strings or sub-tables. */
#define GM_OP_READMEM 36
typedef struct { uint64_t addr; uint32_t len; } gm_req_readmem_t;
typedef struct { int32_t status; uint32_t len; uint8_t data[64]; } gm_resp_readmem_t;
GM_STATIC_ASSERT(sizeof(gm_req_readmem_t) == 16, "gm_req_readmem_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_readmem_t) == 72, "gm_resp_readmem_t size");

/* d408 (g3) slot0 passthrough: forwards cudart's (time, version) challenge
 * to the real driver slot, which writes 16 bytes. Register-identical
 * passthrough: guest passes first two args by value, host substitutes
 * its own scratch for the guest out-pointer. has_ctx mirrors guest-side
 * current-ctx state: the token is ctx-sensitive (no-ctx calls return
 * per-call entropy), so server must call with the same ctx posture the
 * guest has (init-time: none; cublas-time: current). */
#define GM_OP_G3SLOT0 37
typedef struct { uint64_t t; uint32_t ver; uint32_t has_ctx; uint64_t guest_now; uint64_t guest_freq; } gm_req_g3slot0_t;
typedef struct { int32_t status; uint32_t _pad; uint8_t out[16]; } gm_resp_g3slot0_t;
GM_STATIC_ASSERT(sizeof(gm_req_g3slot0_t) == 32, "gm_req_g3slot0_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_g3slot0_t) == 24, "gm_resp_g3slot0_t size");

/* d408 real table fetch: cublas's post-s0 helper reads the iface table
 * entries as seed integers (never calls through them). The guest must see
 * the REAL driver addresses in the helper window or its token mismatches.
 * Shim swaps real addrs in at end of s0, shim addrs back at entry. */
#define GM_OP_G3TABLE 72
typedef struct { uint32_t want; uint32_t _pad; } gm_req_g3table_t;
typedef struct { int32_t status; uint32_t n; uint64_t tab[8]; } gm_resp_g3table_t;
GM_STATIC_ASSERT(sizeof(gm_req_g3table_t) == 8, "gm_req_g3table_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_g3table_t) == 72, "gm_resp_g3table_t size");

/* ---- Native probe ops (server runs these locally) ---- */
#define GM_OP_NATIVE_SLOT 45
#define GM_OP_NATIVE_GUID 46
#define GM_NATIVE_MAX 8192 /* 8KB per side: covers torch 4-6KB structs + margin */
typedef struct { unsigned char guid[16]; uint32_t slot; uint32_t n1; uint32_t n2; } gm_req_native_slot_t; /* + n1+n2 bytes */
typedef struct { int32_t status; uint32_t reserved; uint32_t n1; uint32_t n2; } gm_resp_native_slot_t; /* + n1+n2 bytes out */
typedef struct { uint32_t count; } gm_req_native_guid_t; /* + 16*count bytes */
typedef struct { int32_t status; uint32_t reserved; uint32_t count; } gm_resp_native_guid_t; /* + 8*count bytes tblsize */

/* Real export-table slot call: guest sends table guid + slot index, host
 * calls the real slot with two 64-byte scratch buffers and returns both.
 * Slots here are (out_ptr, out_len)-style: p1 gets 8 bytes, p2 gets 8 bytes.
 * p1 is often a driver pointer, meaningless in the guest, so the host also
 * tries a guarded 64-byte peek at *(scratch1) and ships it; the guest
 * materializes it and rewrites p1. Peek is 64 bytes. */
#define GM_OP_SLOT_CALL 38
#define GM_OP_GET_LOG 40 /* server -> guest: in-memory log ring */
typedef struct { uint8_t guid[16]; uint32_t slot; uint32_t _pad; uint8_t in1[64]; uint8_t in2[64]; } gm_req_slot_call_t;
/* _pad null-bits (shim->host): bit0 = p1 was NULL, bit1 = p2 was NULL.
 * bit2 = e1 pointee bundle: 64B appended after this struct (guest
 * p1[1] content); host rewrites s1[1]/s2[0] to host addresses and
 * appends 64B e1out to the response.
 * Host passes NULL for set bits, skips out-copyback/peek on NULL sides.
 * Old senders transmit _pad=0 -> both non-NULL, unchanged behavior. */
typedef struct {
    int32_t status;     /* slot fn return */
    int32_t peek_ok;    /* 1 if peek holds 64 valid bytes from *(out1) */
    uint8_t out1[64];
    uint8_t out2[64];
    uint8_t peek[64];
} gm_resp_slot_call_t;
GM_STATIC_ASSERT(sizeof(gm_req_slot_call_t) == 152, "gm_req_slot_call_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_slot_call_t) == 200, "gm_resp_slot_call_t size");

/* Big slot call: same semantics as SLOT_CALL but variable-length buffers
 * up to GM_SLOT_BIG_MAX each way. Covers a094s2 59KB, g4 7KB, s0/s3
 * stacks, fatbin pointers. Old 64B op stays for the fast path. */
#define GM_OP_SLOT_BIG 47
#define GM_SLOT_BIG_MAX (128u * 1024u)
typedef struct { unsigned char guid[16]; uint32_t slot; uint32_t _pad; uint32_t n1; uint32_t n2; } gm_req_slot_big_t; /* + n1+n2 bytes */
typedef struct { int32_t status; int32_t peek_ok; uint32_t n1; uint32_t n2; } gm_resp_slot_big_t; /* + n1+n2 bytes out */
/* Reserved wire op numbers (48-50), kept for wire compatibility. */
#define GM_OP_GET_TOOL 48
typedef struct { char name[64]; } gm_req_get_tool_t;
typedef struct { int32_t status; uint32_t size; } gm_resp_get_tool_t; /* + size bytes */
#define GM_OP_PUT_HOSTD 49
typedef struct { char name[64]; uint32_t size; } gm_req_put_hostd_t; /* + size bytes */
typedef struct { int32_t status; uint32_t written; } gm_resp_put_hostd_t;
#define GM_OP_RUN 50
#define GM_RUN_MAXOUT (16u * 1024u)
#define GM_OP_GET_EP 100
typedef struct {
    int32_t status;
    uint16_t port;
    uint16_t flags;
    uint32_t ipv4_be;
} gm_resp_get_ep_t;
typedef struct { char cmd[64]; char args[224]; } gm_req_run_t;
typedef struct { int32_t status; int32_t exitcode; uint32_t outlen; } gm_resp_run_t; /* + outlen bytes */
/* In-server mirrored-rewrite probe: guest sends slot bytes; host mirrors
 * and rebases guest-VA pointers to the host mirror and calls the slot
 * in-process.
 * flags bit0=rebase qwords in [gbase,gbase+n1), bit1=zero table entries
 * 52..63, bit2=ALIAS24 single mirror, bit3=TRUNC keep entry 0 only,
 * bit4=ZEROTAIL zero file-span [0xE400:0xE800). Reply: post-call mirrors. */
#define GM_OP_MSLOT 51
typedef struct { uint8_t guid[16]; uint32_t slot; uint32_t n1; uint32_t n2; uint32_t flags; } gm_req_mslot_t; /* + n1+n2 bytes */
typedef struct { int32_t status; uint32_t n1; uint32_t n2; } gm_resp_mslot_t; /* + n1+n2 bytes out */
/* MSLOT2: same as MSLOT with explicit guest VA bases.
 * g2 (0xc6) tables are array-of-pointers (tbl[N]=slot N, no size prefix);
 * all slot paths index tbl[slot] for g2 vs tbl[slot+1] otherwise. */
#define GM_OP_MSLOT2 53
typedef struct { uint8_t guid[16]; uint32_t slot; uint32_t n1; uint32_t n2; uint32_t flags; uint64_t gbase1; uint64_t gbase2; } gm_req_mslot2_t; /* + n1+n2 bytes; gbase1=guest VA of p1, gbase2=guest VA of p2 */
typedef gm_resp_mslot_t gm_resp_mslot2_t;
/* In-server device inventory. Empty req. Reply: text dump. */
#define GM_OP_DEVINFO 52
typedef struct { int32_t status; uint32_t outlen; } gm_resp_devinfo_t; /* + outlen bytes text */
GM_STATIC_ASSERT(sizeof(gm_req_slot_big_t) == 32, "gm_req_slot_big_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_slot_big_t) == 16, "gm_resp_slot_big_t size");
GM_STATIC_ASSERT(sizeof(gm_req_get_tool_t) == 64, "gm_req_get_tool_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_get_tool_t) == 8, "gm_resp_get_tool_t size");
GM_STATIC_ASSERT(sizeof(gm_req_put_hostd_t) == 68, "gm_req_put_hostd_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_put_hostd_t) == 8, "gm_resp_put_hostd_t size");
GM_STATIC_ASSERT(sizeof(gm_req_run_t) == 288, "gm_req_run_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_run_t) == 12, "gm_resp_run_t size");
GM_STATIC_ASSERT(sizeof(gm_req_mslot_t) == 32, "gm_req_mslot_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_mslot_t) == 12, "gm_resp_mslot_t size");
GM_STATIC_ASSERT(sizeof(gm_req_mslot2_t) == 48, "gm_req_mslot2_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_devinfo_t) == 8, "gm_resp_devinfo_t size");
/* Probe one single-arg table slot with a zeroed 24B scratch and return the
 * scratch. Used to learn cudart-table slot7's write-back. */
#define GM_OP_PROBE7 39
GM_STATIC_ASSERT(GM_OP_PROBE7 != GM_OP_GET_LOG, "op collision");
typedef struct { uint8_t guid[16]; int32_t slot; uint8_t in24[24]; } gm_req_probe7_t;
typedef struct { int32_t status; uint32_t _pad; uint8_t out[24]; } gm_resp_probe7_t;
GM_STATIC_ASSERT(sizeof(gm_req_probe7_t) == 44, "gm_req_probe7_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_probe7_t) == 32, "gm_resp_probe7_t size");

#define GM_MLOAD_EX_MAXOPT 8

typedef struct { int32_t device; } gm_req_device_total_mem_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t bytes; } gm_resp_device_total_mem_t;
typedef struct { uint32_t handle; } gm_req_device_get_uuid_t;
typedef struct { int32_t status; uint32_t reserved; uint8_t uuid[16]; } gm_resp_device_get_uuid_t;

GM_STATIC_ASSERT(sizeof(gm_req_device_total_mem_t) == 4, "gm_req_device_total_mem_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_device_total_mem_t) == 16, "gm_resp_device_total_mem_t size");
GM_STATIC_ASSERT(sizeof(gm_req_device_get_uuid_t) == 4, "gm_req_device_get_uuid_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_device_get_uuid_t) == 24, "gm_resp_device_get_uuid_t size");


typedef struct { uint64_t handle; } gm_req_ctx_set_current_t;
typedef struct { int32_t status; } gm_resp_ctx_set_current_t;
typedef struct { uint8_t ignored; } gm_req_ctx_synchronize_t;
typedef struct { int32_t status; } gm_resp_ctx_synchronize_t;
typedef struct { uint32_t flags; } gm_req_stream_create_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t handle; } gm_resp_stream_create_t;
typedef struct { uint64_t handle; } gm_req_stream_synchronize_t;
typedef struct { int32_t status; } gm_resp_stream_synchronize_t;
typedef struct { uint64_t handle; } gm_req_stream_destroy_t;
typedef struct { int32_t status; } gm_resp_stream_destroy_t;
typedef struct { uint32_t flags; } gm_req_event_create_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t handle; } gm_resp_event_create_t;
typedef struct { uint64_t event; uint64_t stream; } gm_req_event_record_t;
typedef struct { int32_t status; } gm_resp_event_record_t;
typedef struct { uint64_t handle; } gm_req_event_synchronize_t;
typedef struct { int32_t status; } gm_resp_event_synchronize_t;
typedef struct { uint64_t handle; } gm_req_event_destroy_t;
typedef struct { int32_t status; } gm_resp_event_destroy_t;
typedef struct { uint64_t dst; uint64_t size; uint64_t stream; } gm_req_memcpy_h2d_async_t;
typedef struct { int32_t status; } gm_resp_memcpy_h2d_async_t;
typedef struct { uint64_t src; uint64_t size; uint64_t stream; } gm_req_memcpy_d2h_async_t;
typedef struct { uint64_t dst; uint64_t size; uint64_t stream; uint32_t value; uint32_t reserved; } gm_req_memset_d8_async_t;
typedef struct { int32_t status; } gm_resp_memset_d8_async_t;
typedef struct { uint64_t function; int32_t attribute; int32_t reserved; } gm_req_func_get_attribute_t;
typedef struct { int32_t status; int32_t value; } gm_resp_func_get_attribute_t;
typedef struct { uint64_t size; uint32_t nopt; uint32_t reserved; uint32_t opts[GM_MLOAD_EX_MAXOPT]; uint64_t optvals[GM_MLOAD_EX_MAXOPT]; } gm_req_module_load_data_ex_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t handle; } gm_resp_module_load_data_ex_t;

GM_STATIC_ASSERT(sizeof(gm_req_ctx_set_current_t) == 8, "gm_req_ctx_set_current_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_ctx_set_current_t) == 4, "gm_resp_ctx_set_current_t size");
GM_STATIC_ASSERT(sizeof(gm_req_ctx_synchronize_t) == 1, "gm_req_ctx_synchronize_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_ctx_synchronize_t) == 4, "gm_resp_ctx_synchronize_t size");
GM_STATIC_ASSERT(sizeof(gm_req_stream_create_t) == 4, "gm_req_stream_create_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_stream_create_t) == 16, "gm_resp_stream_create_t size");
GM_STATIC_ASSERT(sizeof(gm_req_stream_synchronize_t) == 8, "gm_req_stream_synchronize_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_stream_synchronize_t) == 4, "gm_resp_stream_synchronize_t size");
GM_STATIC_ASSERT(sizeof(gm_req_stream_destroy_t) == 8, "gm_req_stream_destroy_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_stream_destroy_t) == 4, "gm_resp_stream_destroy_t size");
GM_STATIC_ASSERT(sizeof(gm_req_event_create_t) == 4, "gm_req_event_create_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_event_create_t) == 16, "gm_resp_event_create_t size");
GM_STATIC_ASSERT(sizeof(gm_req_event_record_t) == 16, "gm_req_event_record_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_event_record_t) == 4, "gm_resp_event_record_t size");
GM_STATIC_ASSERT(sizeof(gm_req_event_synchronize_t) == 8, "gm_req_event_synchronize_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_event_synchronize_t) == 4, "gm_resp_event_synchronize_t size");
GM_STATIC_ASSERT(sizeof(gm_req_event_destroy_t) == 8, "gm_req_event_destroy_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_event_destroy_t) == 4, "gm_resp_event_destroy_t size");
GM_STATIC_ASSERT(sizeof(gm_req_memcpy_h2d_async_t) == 24, "gm_req_memcpy_h2d_async_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_memcpy_h2d_async_t) == 4, "gm_resp_memcpy_h2d_async_t size");
GM_STATIC_ASSERT(sizeof(gm_req_memcpy_d2h_async_t) == 24, "gm_req_memcpy_d2h_async_t size");
GM_STATIC_ASSERT(sizeof(gm_req_memset_d8_async_t) == 32, "gm_req_memset_d8_async_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_memset_d8_async_t) == 4, "gm_resp_memset_d8_async_t size");
GM_STATIC_ASSERT(sizeof(gm_req_func_get_attribute_t) == 16, "gm_req_func_get_attribute_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_func_get_attribute_t) == 8, "gm_resp_func_get_attribute_t size");
GM_STATIC_ASSERT(sizeof(gm_req_module_load_data_ex_t) == 112, "gm_req_module_load_data_ex_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_module_load_data_ex_t) == 16, "gm_resp_module_load_data_ex_t size");

/* Real driver tools-buffer bytes for cudart version sniffing. */
typedef struct { uint32_t max_bytes; } gm_req_tools_buffer_t;
typedef struct { int32_t status; uint32_t n; } gm_resp_tools_buffer_t;

GM_STATIC_ASSERT(sizeof(gm_req_tools_buffer_t) == 4, "gm_req_tools_buffer_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_tools_buffer_t) == 8, "gm_resp_tools_buffer_t size");

/* Library-path ops (torch launches via cuLibraryLoadData/GetKernel +
 * cuLaunchKernelEx, not the legacy module path). Blobs are binary-safe
 * (fatbin, may contain NULs); capped at GM_MAX_XFER_BYTES. */
#define GM_OP_LIBRARY_LOAD 54
#define GM_OP_LIBRARY_GET_KERNEL 55
#define GM_OP_LAUNCH_KERNEL_EX 56

typedef struct { uint64_t size; } gm_req_library_load_t; /* + size bytes: fatbin blob from inner BA55ED50 header */
typedef struct { int32_t status; uint32_t reserved; uint64_t handle; } gm_resp_library_load_t;
typedef struct { uint64_t library; char name[GM_FUNC_NAME_MAX]; } gm_req_library_get_kernel_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t kernel; } gm_resp_library_get_kernel_t;
typedef struct {
    uint64_t kernel;  /* CUkernel fake (LIBRARY_GET_KERNEL) or CUfunction fake (GET_FUNCTION) */
    uint64_t stream;  /* fake stream handle, 0 = default */
    uint32_t gx, gy, gz, bx, by, bz, shm;
    uint32_t args_size; /* packed param bytes after sizes[] */
    uint32_t nparams;   /* u32 sizes[nparams] follow this struct, then args_size data bytes */
    uint32_t reserved;
} gm_req_launch_kernel_ex_t;
typedef struct { int32_t status; } gm_resp_launch_kernel_ex_t;

GM_STATIC_ASSERT(sizeof(gm_req_library_load_t) == 8, "gm_req_library_load_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_library_load_t) == 16, "gm_resp_library_load_t size");
GM_STATIC_ASSERT(sizeof(gm_req_library_get_kernel_t) == 72, "gm_req_library_get_kernel_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_library_get_kernel_t) == 16, "gm_resp_library_get_kernel_t size");
GM_STATIC_ASSERT(sizeof(gm_req_launch_kernel_ex_t) == 56, "gm_req_launch_kernel_ex_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_launch_kernel_ex_t) == 4, "gm_resp_launch_kernel_ex_t size");

/* Kernel-enumeration path: torch eager builds its kernel cache via these at
 * init; without them cudart leaves kernel handles NULL -> launch 801. */
#define GM_OP_LIB_GET_KERNEL_COUNT 57
#define GM_OP_LIB_ENUM_KERNELS 58
#define GM_OP_KERNEL_GET_NAME 59
#define GM_OP_KERNEL_GET_PARAM_INFO 60
#define GM_OP_FUNC_GET_NAME 61
#define GM_OP_FUNC_GET_PARAM_INFO 62
#define GM_OP_LIB_GET_UNIFIED_FUNC 63

typedef struct { uint64_t library; } gm_req_lib_get_kernel_count_t;
typedef struct { int32_t status; uint32_t count; } gm_resp_lib_get_kernel_count_t;

typedef struct { uint64_t library; uint32_t num; uint32_t reserved; } gm_req_lib_enum_kernels_t;
typedef struct { int32_t status; uint32_t count; } gm_resp_lib_enum_kernels_t; /* + count*8 fake handles */

typedef struct { uint64_t kernel; } gm_req_kernel_get_name_t;
typedef struct { int32_t status; uint32_t namelen; } gm_resp_kernel_get_name_t; /* + namelen bytes incl NUL */

typedef struct { uint64_t kernel; uint64_t index; } gm_req_kernel_get_param_info_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t offset; uint64_t size; } gm_resp_kernel_get_param_info_t;

typedef struct { uint64_t func; } gm_req_func_get_name_t;
typedef struct { int32_t status; uint32_t namelen; } gm_resp_func_get_name_t; /* + namelen bytes incl NUL */

typedef struct { uint64_t func; uint64_t index; } gm_req_func_get_param_info_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t offset; uint64_t size; } gm_resp_func_get_param_info_t;

typedef struct { uint64_t library; char name[GM_FUNC_NAME_MAX]; } gm_req_lib_get_unified_func_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t fptr; } gm_resp_lib_get_unified_func_t;

GM_STATIC_ASSERT(sizeof(gm_req_lib_get_kernel_count_t) == 8, "gm_req_lib_get_kernel_count_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_lib_get_kernel_count_t) == 8, "gm_resp_lib_get_kernel_count_t size");
GM_STATIC_ASSERT(sizeof(gm_req_lib_enum_kernels_t) == 16, "gm_req_lib_enum_kernels_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_lib_enum_kernels_t) == 8, "gm_resp_lib_enum_kernels_t size");
GM_STATIC_ASSERT(sizeof(gm_req_kernel_get_name_t) == 8, "gm_req_kernel_get_name_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_kernel_get_name_t) == 8, "gm_resp_kernel_get_name_t size");
GM_STATIC_ASSERT(sizeof(gm_req_kernel_get_param_info_t) == 16, "gm_req_kernel_get_param_info_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_kernel_get_param_info_t) == 24, "gm_resp_kernel_get_param_info_t size");
GM_STATIC_ASSERT(sizeof(gm_req_func_get_name_t) == 8, "gm_req_func_get_name_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_func_get_name_t) == 8, "gm_resp_func_get_name_t size");
GM_STATIC_ASSERT(sizeof(gm_req_func_get_param_info_t) == 16, "gm_req_func_get_param_info_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_func_get_param_info_t) == 24, "gm_resp_func_get_param_info_t size");
GM_STATIC_ASSERT(sizeof(gm_req_lib_get_unified_func_t) == 72, "gm_req_lib_get_unified_func_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_lib_get_unified_func_t) == 16, "gm_resp_lib_get_unified_func_t size");

/* Launch params count: the shim reads exactly N param slots (torch arrays
 * are not NULL-terminated; blind walk AVs). */
#define GM_OP_KERNEL_GET_PARAM_COUNT 64
#define GM_OP_FUNC_GET_PARAM_COUNT 65

typedef struct { uint64_t kernel; } gm_req_kernel_get_param_count_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t count; } gm_resp_kernel_get_param_count_t;

typedef struct { uint64_t func; } gm_req_func_get_param_count_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t count; } gm_resp_func_get_param_count_t;

GM_STATIC_ASSERT(sizeof(gm_req_kernel_get_param_count_t) == 8, "gm_req_kernel_get_param_count_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_kernel_get_param_count_t) == 16, "gm_resp_kernel_get_param_count_t size");
GM_STATIC_ASSERT(sizeof(gm_req_func_get_param_count_t) == 8, "gm_req_func_get_param_count_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_func_get_param_count_t) == 16, "gm_resp_func_get_param_count_t size");

/* Kernel resolution by symbol: torch's launch descriptor carries only a
 * short-name pointer (p1+0x1110 -> e.g. "fill_cuda"); the mangled CUkernel
 * symbol sits adjacent in .rdata. Torch never calls the enum APIs, so the
 * shim scans all host-loaded libs for the symbol. Name needs 512B
 * (torch mangled symbols are 100+ chars; GM_FUNC_NAME_MAX=64 is too small). */
#define GM_OP_LIB_FIND_KERNEL 66
#define GM_KERN_SYM_MAX 512u

typedef struct { char name[GM_KERN_SYM_MAX]; } gm_req_lib_find_kernel_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t kernel; uint64_t library; } gm_resp_lib_find_kernel_t;

GM_STATIC_ASSERT(sizeof(gm_req_lib_find_kernel_t) == 512, "gm_req_lib_find_kernel_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_lib_find_kernel_t) == 24, "gm_resp_lib_find_kernel_t size");

/* Unload path: without it server pins every fatbin blob (up to 64MB each)
 * plus driver-side objects until restart, then wedges at GM_MAP_MAX. */
#define GM_OP_LIBRARY_UNLOAD 67
#define GM_OP_MODULE_UNLOAD 68

typedef struct { uint64_t library; } gm_req_library_unload_t;
typedef struct { int32_t status; uint32_t reserved; } gm_resp_library_unload_t;

typedef struct { uint64_t module; } gm_req_module_unload_t;
typedef struct { int32_t status; uint32_t reserved; } gm_resp_module_unload_t;

GM_STATIC_ASSERT(sizeof(gm_req_library_unload_t) == 8, "gm_req_library_unload_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_library_unload_t) == 8, "gm_resp_library_unload_t size");
GM_STATIC_ASSERT(sizeof(gm_req_module_unload_t) == 8, "gm_req_module_unload_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_module_unload_t) == 8, "gm_resp_module_unload_t size");

/* Device-vs-us gate: server-local alloc/H2D/D2H/PTX-launch/verify with zero
 * guest involvement. PASS + torch 700 => torch side; FAIL => device side.
 * Empty req; reply is a text dump (same shape as DEVINFO output). */
#define GM_OP_SELFTEST 69

typedef struct { int32_t status; uint32_t outlen; } gm_resp_selftest_t; /* + outlen bytes text */

GM_STATIC_ASSERT(sizeof(gm_resp_selftest_t) == 8, "gm_resp_selftest_t size");

/* Test-only recovery: a faulted kernel poisons the primary ctx (sticky 700)
 * and every later call fails until restart. Reset the primary ctx + drop
 * all maps instead of needing `up`. All guest fakes die here; only call
 * between fresh guest processes. Counts double as a leak census. */
#define GM_OP_CTX_RESET 70

typedef struct { int32_t status; uint32_t libs, kerns, mems, mods, fns, streams, events; } gm_resp_ctx_reset_t;

GM_STATIC_ASSERT(sizeof(gm_resp_ctx_reset_t) == 32, "gm_resp_ctx_reset_t size");

/* Forensics fast path: launch a captured descriptor host-side with zero
 * guest involvement. Self-contained (ships its own lib blob) and temp-only
 * (lib/kernel freed before reply; live maps never mutated, only read for
 * fake->real remap). One round-trip per hypothesis instead of a full
 * deploy->run->forensics cycle. */
#define GM_OP_REPLAY_LAUNCH 71

typedef struct {
    uint32_t gx, gy, gz, bx, by, bz, shm;
    uint32_t nparams;
    uint64_t lib_size; /* fatbin blob bytes after sizes[]+data */
    char sym[GM_KERN_SYM_MAX];
} gm_req_replay_launch_t; /* + sizes[nparams] u32, + data bytes, + lib blob */

typedef struct {
    int32_t status;
    int32_t load_st, getk_st, launch_st, sync_st;
    uint32_t remap;
} gm_resp_replay_launch_t;

GM_STATIC_ASSERT(sizeof(gm_req_replay_launch_t) == 552, "gm_req_replay_launch_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_replay_launch_t) == 24, "gm_resp_replay_launch_t size");

/* Host-side GEMM: matrices stay on the host device, so one call replaces a
 * D2H/H2D roundtrip plus guest CPU math. Pointers are guest device fakes,
 * mapped to host CUdeviceptr by server. trans=0 means the matrix is stored
 * row-major in its logical shape (lda = row stride); trans=1 means the
 * stored matrix is the transpose (lda = row stride of that stored form).
 * Batched callers loop one op per slice. dtype 0 = f32, 1 = fp16, 2 = bf16;
 * fp16/bf16 run cublasGemmEx with CUBLAS_COMPUTE_32F (alpha/beta stay f32).
 * fp32 path is cublasSgemm, unchanged. */
#define GM_OP_GEMM 73

typedef struct {
    uint64_t a, b, c, d;        /* guest device fakes; c == d unless beta == 0 */
    uint64_t bias;              /* 0 = none, else m floats added per row of D */
    int64_t lda, ldb, ldc, ldd;
    uint32_t m, n, k;
    int32_t trans_a, trans_b;
    float alpha, beta;
    uint32_t dtype;             /* 0 = f32, 1 = fp16, 2 = bf16 */
    uint32_t out_row;           /* 1 = D row-major MxN, 0 = D col-major MxN */
} gm_req_gemm_t;

typedef struct { int32_t status; uint32_t pad; } gm_resp_gemm_t;

GM_STATIC_ASSERT(sizeof(gm_req_gemm_t) == 112, "gm_req_gemm_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_gemm_t) == 8, "gm_resp_gemm_t size");

/* Pinned host memory for torch's cudaHostAllocator path. Guest returns a
 * malloc'd shadow (torch dereferences it); the server buffer is registered
 * staging. Old server answers UNKNOWN/801 -> guest falls back to malloc. */
#define GM_OP_MEM_HOST_ALLOC 74
#define GM_OP_MEM_HOST_GET_DEV_PTR 75
#define GM_OP_MEM_HOST_FREE 76

typedef struct { uint64_t size; uint32_t flags; uint32_t reserved; } gm_req_mem_host_alloc_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t handle; } gm_resp_mem_host_alloc_t;
typedef struct { uint64_t handle; } gm_req_mem_host_get_dev_ptr_t;
typedef struct { int32_t status; uint32_t reserved; uint64_t dev; } gm_resp_mem_host_get_dev_ptr_t;
typedef struct { uint64_t handle; } gm_req_mem_host_free_t;
typedef struct { int32_t status; } gm_resp_mem_host_free_t;

/* Cross-stream ordering + polling for async stream launches. WAIT_EVENT
 * makes a stream wait on a real host event (replaces the guest no-op so
 * per-stream async replies stay ordered); QUERY ops pass the driver
 * status through (0 done, 600 not-ready). Exact sync points, unchanged:
 * STREAM/EVENT/CTX synchronize and sync D2H still block host-side. */
#define GM_OP_STREAM_WAIT_EVENT 77
#define GM_OP_EVENT_QUERY 78
#define GM_OP_STREAM_QUERY 79

typedef struct { uint64_t stream; uint64_t event; uint32_t flags; uint32_t reserved; } gm_req_stream_wait_event_t;
typedef struct { int32_t status; } gm_resp_stream_wait_event_t;
/* QUERY ops reuse the synchronize structs (same {handle}/{status} shape). */

GM_STATIC_ASSERT(sizeof(gm_req_mem_host_alloc_t) == 16, "gm_req_mem_host_alloc_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_mem_host_alloc_t) == 16, "gm_resp_mem_host_alloc_t size");
GM_STATIC_ASSERT(sizeof(gm_req_mem_host_get_dev_ptr_t) == 8, "gm_req_mem_host_get_dev_ptr_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_mem_host_get_dev_ptr_t) == 16, "gm_resp_mem_host_get_dev_ptr_t size");
GM_STATIC_ASSERT(sizeof(gm_req_mem_host_free_t) == 8, "gm_req_mem_host_free_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_mem_host_free_t) == 4, "gm_resp_mem_host_free_t size");
GM_STATIC_ASSERT(sizeof(gm_req_stream_wait_event_t) == 24, "gm_req_stream_wait_event_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_stream_wait_event_t) == 4, "gm_resp_stream_wait_event_t size");

/* cuDNN v7 conv path: one wire op per conv (fwd / bwd-data / bwd-filter).
 * Descriptors live guest-side; only device pointers, dims/strides/dtypes,
 * conv params and alpha/beta cross the wire.
 * a/b/c role per op: FWD=(x,w,y) BWD_DATA=(w,dy,dx) BWD_FILTER=(x,dy,dw).
 * Supports FLOAT(0), algo 0 (IMPLICIT_GEMM), and zero workspace; nonzero
 * workspace fails closed on the host. */
#define GM_OP_CUDNN_FWD 80
#define GM_OP_CUDNN_BWD_DATA 81
#define GM_OP_CUDNN_BWD_FILTER 82
#define GM_OP_CUDNN_BN_FWD_TRAIN 83
#define GM_OP_CUDNN_BN_FWD_INFER 84
#define GM_OP_CUDNN_BN_BWD 85
#define GM_OP_CUDNN_BN_SIZES 86

#define GM_CUDNN_DIM_MAX 8

typedef struct {
    float alpha, beta;
    uint64_t a, b, c;             /* guest device fakes */
    int32_t a_dtype, b_dtype, c_dtype, compute;
    int32_t a_ndim, b_ndim, c_ndim;
    int32_t a_dims[GM_CUDNN_DIM_MAX], a_strides[GM_CUDNN_DIM_MAX];
    int32_t b_dims[GM_CUDNN_DIM_MAX], b_strides[GM_CUDNN_DIM_MAX];
    int32_t c_dims[GM_CUDNN_DIM_MAX], c_strides[GM_CUDNN_DIM_MAX];
    int32_t a_format, b_format, c_format;
    int32_t pad[GM_CUDNN_DIM_MAX], stride[GM_CUDNN_DIM_MAX], dilation[GM_CUDNN_DIM_MAX];
    int32_t mode, groups, math, algo;
    uint64_t ws; uint64_t ws_bytes;
} gm_req_cudnn_conv_t;

typedef struct { int32_t status; } gm_resp_cudnn_t;

GM_STATIC_ASSERT(sizeof(gm_req_cudnn_conv_t) == 392, "gm_req_cudnn_conv_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_cudnn_t) == 4, "gm_resp_cudnn_t size");

/* cuDNN v7 batchnorm MVP (ops 83-86): same shadow-descriptor pattern as conv.
 * One struct for all four ops (descriptors + data pointers unioned; SIZES
 * ignores the pointers). a=x always; b=y (train/infer/bwd-Ex), c=dy, d=dx.
 * Slots with ndim==0 mean absent (host builds NULL). p[] roles per op:
 * TRAIN(83): {x,y,scale,bias,runMean,runVar,saveMean,saveInvVar,-,-} + rsrv;
 * INFER(84): {x,y,scale,bias,estMean,estVar,-,-,-,-};
 * BWD(85):   {x,y,dy,dx,scale,bias,dscale,dbias,saveMean,saveInvVar} + rsrv.
 * MVP constraints (fail closed 801 otherwise): all dtypes FLOAT(0);
 * bnOps==BN(0) (no fused activation, z/dz/act implicit NULL); Ex train/bwd
 * workspace must be 0/NULL (guest answers local 0); plain (non-Ex) variants
 * use ex==0 and ignore rsrv. Param desc (bnScaleBiasMeanVar) never crosses:
 * the host re-derives it with real cudnnDeriveBNTensorDescriptor from x+mode.
 * SIZES(86) returns host ground truth for fwd/bwd workspace + reserve in one
 * round trip; the host answers only the queries whose descs are present
 * (fwd needs a+b, bwd needs a+b+c+d, reserve needs a) and zeroes the rest. */
#define GM_CUDNN_BN_PTRS 10

typedef struct {
    float alpha, beta, alpha2, beta2;
    double epsilon, avgFactor;
    uint64_t p[GM_CUDNN_BN_PTRS];
    uint64_t rsrv;
    uint64_t rsrv_bytes;
    int32_t mode, bnOps, ex;
    int32_t p_dtype;
    int32_t a_dtype, b_dtype, c_dtype, d_dtype;
    int32_t a_ndim, b_ndim, c_ndim, d_ndim;
    int32_t a_dims[GM_CUDNN_DIM_MAX], a_strides[GM_CUDNN_DIM_MAX];
    int32_t b_dims[GM_CUDNN_DIM_MAX], b_strides[GM_CUDNN_DIM_MAX];
    int32_t c_dims[GM_CUDNN_DIM_MAX], c_strides[GM_CUDNN_DIM_MAX];
    int32_t d_dims[GM_CUDNN_DIM_MAX], d_strides[GM_CUDNN_DIM_MAX];
} gm_req_cudnn_bn_t;

typedef struct {
    int32_t status;
    uint32_t pad;
    uint64_t fwd_ws, bwd_ws, reserve;
} gm_resp_cudnn_bn_sizes_t;

GM_STATIC_ASSERT(sizeof(gm_req_cudnn_bn_t) == 432, "gm_req_cudnn_bn_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_cudnn_bn_sizes_t) == 32, "gm_resp_cudnn_bn_sizes_t size");

/* Host-side cublasLtMatmul (op 88): torch's Lt path without the CPU
 * roundtrip. Same stored-orientation convention as op 73 (trans=0 means
 * the matrix is stored row-major in its logical shape, trans=1 means the
 * stored matrix is the transpose; lda = row stride of the stored form)
 * with C sharing D's layout (ldc == ldd, same order) or fail-closed.
 * dtype: 0 = f32, 1 = fp16, 2 = bf16 (uniform A/B/C/D, COMPUTE_32F).
 * epilogue: 0/1 = none, 4 = BIAS (bias = m device floats, per row of D).
 * ws/ws_bytes must be 0/0: fixed default algo, no heuristic search. */
#define GM_OP_LTMATMUL 88

typedef struct {
    uint64_t a, b, c, d;          /* guest device fakes */
    uint64_t bias;                /* 0 = none, else m device floats */
    uint64_t ws;                  /* must be 0 */
    uint64_t ws_bytes;            /* must be 0 */
    int64_t lda, ldb, ldc, ldd;
    uint32_t m, n, k;
    int32_t trans_a, trans_b;
    float alpha, beta;
    uint32_t dtype;               /* 0..14 (GM_DTYPE_*) */
    uint32_t out_row;             /* 1 = D row-major MxN, 0 = D col-major MxN */
    uint32_t epilogue;            /* 0/1 = none, 4 = BIAS */
    uint32_t reserved;
    uint64_t a_scale;             /* 0 = none, else device scale ptr */
    uint64_t b_scale;             /* 0 = none, else device scale ptr */
    uint32_t scale_mode;          /* 0 = default (VEC32_UE8M0 for MX) */
    uint32_t scale_pad;
} gm_req_ltmatmul_t;

typedef struct { int32_t status; uint32_t pad; } gm_resp_ltmatmul_t;

GM_STATIC_ASSERT(sizeof(gm_req_ltmatmul_t) == 160, "gm_req_ltmatmul_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_ltmatmul_t) == 8, "gm_resp_ltmatmul_t size");

/* Extended dtype tags shared by GEMM (op 73), LTMATMUL (op 88), and
 * cuDNN tensor descriptors (ops 80-86). */
#define GM_DTYPE_F32        0u
#define GM_DTYPE_F16        1u
#define GM_DTYPE_BF16       2u
#define GM_DTYPE_FP8_E4M3   3u
#define GM_DTYPE_FP8_E5M2   4u
#define GM_DTYPE_FP6        5u
#define GM_DTYPE_FP4        6u
#define GM_DTYPE_F64        7u
#define GM_DTYPE_TF32       8u
#define GM_DTYPE_INT8       9u
#define GM_DTYPE_MXFP8_E4M3 10u
#define GM_DTYPE_MXFP8_E5M2 11u
#define GM_DTYPE_MXFP6_E3M2 12u
#define GM_DTYPE_MXFP4_E2M1 13u
#define GM_DTYPE_MXINT8     14u
#define GM_DTYPE_F16_F32    15u
#define GM_DTYPE_BF16_F32   16u

/* Safe read-only capability query (op 89): replaces unsafe SLOT_CALL/SLOT_BIG
 * probing during cudart init. Request may be 0 bytes (current client device)
 * or gm_req_cap_query_t (explicit device ordinal). */
#define GM_OP_CAP_QUERY 89

#define GM_CAP_LAUNCH_EX (1u << 0)
#define GM_CAP_LIB_LOAD  (1u << 1)
#define GM_CAP_FP16      (1u << 2)
#define GM_CAP_BF16      (1u << 3)
#define GM_CAP_FP8       (1u << 4)
#define GM_CAP_FP4_FP6   (1u << 5)
#define GM_CAP_CUBLAS    (1u << 6)
#define GM_CAP_CUDNN     (1u << 7)
#define GM_CAP_MASK_INFO (1u << 8)

/* Per-dtype capability bits for gm_resp_cap_query_t.cap_dtypes (1u << GM_DTYPE_*). */
#define GM_CAP_DT_F32        (1u << GM_DTYPE_F32)
#define GM_CAP_DT_F16        (1u << GM_DTYPE_F16)
#define GM_CAP_DT_BF16       (1u << GM_DTYPE_BF16)
#define GM_CAP_DT_FP8_E4M3   (1u << GM_DTYPE_FP8_E4M3)
#define GM_CAP_DT_FP8_E5M2   (1u << GM_DTYPE_FP8_E5M2)
#define GM_CAP_DT_FP6        (1u << GM_DTYPE_FP6)
#define GM_CAP_DT_FP4        (1u << GM_DTYPE_FP4)
#define GM_CAP_DT_F64        (1u << GM_DTYPE_F64)
#define GM_CAP_DT_TF32       (1u << GM_DTYPE_TF32)
#define GM_CAP_DT_INT8       (1u << GM_DTYPE_INT8)
#define GM_CAP_DT_MXFP8_E4M3 (1u << GM_DTYPE_MXFP8_E4M3)
#define GM_CAP_DT_MXFP8_E5M2 (1u << GM_DTYPE_MXFP8_E5M2)
#define GM_CAP_DT_MXFP6_E3M2 (1u << GM_DTYPE_MXFP6_E3M2)
#define GM_CAP_DT_MXFP4_E2M1 (1u << GM_DTYPE_MXFP4_E2M1)
#define GM_CAP_DT_MXINT8     (1u << GM_DTYPE_MXINT8)

typedef struct {
    int32_t device;
    uint32_t reserved;
} gm_req_cap_query_t;

typedef struct {
    int32_t status;
    int32_t driver_ver;
    int32_t sm_major;
    int32_t sm_minor;
    uint32_t dev_count;
    uint32_t flags;
    uint32_t wire_ver;
    int32_t sm_count;
    uint64_t vram_bytes;
    uint32_t max_grid[3];
    uint32_t max_block[3];
    int32_t warp_size;
    int32_t max_threads_block;
    int32_t max_shm_block;
    int32_t l2_cache_bytes;
    char name[64];
    uint32_t cap_dtypes;
    uint32_t cap_pad;
} gm_resp_cap_query_t;

GM_STATIC_ASSERT(sizeof(gm_req_cap_query_t) == 8, "gm_req_cap_query_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_cap_query_t) == 152, "gm_resp_cap_query_t size");

/* Persistent host-side module/library cache handshake (op 90). */
#define GM_OP_MOD_CACHE_QUERY 90
#define GM_MOD_KIND_MODULE  0u
#define GM_MOD_KIND_LIBRARY 1u

typedef struct {
    uint64_t fnv64;
    uint64_t size;
    uint32_t kind;
    uint32_t reserved;
} gm_req_mod_cache_t;

typedef struct {
    int32_t status;
    uint32_t hit;
    uint64_t handle;
} gm_resp_mod_cache_t;

GM_STATIC_ASSERT(sizeof(gm_req_mod_cache_t) == 24, "gm_req_mod_cache_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_mod_cache_t) == 16, "gm_resp_mod_cache_t size");

/* CUDA Graph capture/replay (ops 92..98). */
#define GM_OP_STREAM_BEGIN_CAPTURE 92
#define GM_OP_STREAM_END_CAPTURE   93
#define GM_OP_STREAM_IS_CAPTURING  94
#define GM_OP_GRAPH_INSTANTIATE    95
#define GM_OP_GRAPH_LAUNCH         96
#define GM_OP_GRAPH_DESTROY        97
#define GM_OP_GRAPH_EXEC_DESTROY   98
#define GM_OP_GRAPH_EXEC_UPDATE    99

typedef struct {
    uint64_t stream;
    uint32_t mode;
    uint32_t pad;
} gm_req_stream_begin_cap_t;
typedef struct { int32_t status; } gm_resp_stream_begin_cap_t;
typedef struct { uint64_t stream; } gm_req_stream_end_cap_t;
typedef struct {
    int32_t status;
    uint32_t reserved;
    uint64_t graph;
} gm_resp_stream_end_cap_t;
typedef struct { uint64_t stream; } gm_req_stream_is_cap_t;
typedef struct {
    int32_t status;
    uint32_t capture_status;
} gm_resp_stream_is_cap_t;
typedef struct { uint64_t graph; uint64_t flags; } gm_req_graph_inst_t;
typedef struct {
    int32_t status;
    uint32_t reserved;
    uint64_t exec;
} gm_resp_graph_inst_t;
typedef struct { uint64_t exec; uint64_t stream; } gm_req_graph_launch_t;
typedef struct { int32_t status; } gm_resp_graph_launch_t;
typedef struct { uint64_t graph; } gm_req_graph_destroy_t;
typedef struct { int32_t status; } gm_resp_graph_destroy_t;
typedef struct { uint64_t exec; } gm_req_graph_exec_destroy_t;
typedef struct { int32_t status; } gm_resp_graph_exec_destroy_t;
typedef struct { uint64_t exec; uint64_t graph; } gm_req_graph_exec_upd_t;
typedef struct { int32_t status; uint32_t result; } gm_resp_graph_exec_upd_t;

GM_STATIC_ASSERT(sizeof(gm_req_stream_begin_cap_t) == 16, "gm_req_stream_begin_cap_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_stream_begin_cap_t) == 4, "gm_resp_stream_begin_cap_t size");
GM_STATIC_ASSERT(sizeof(gm_req_stream_end_cap_t) == 8, "gm_req_stream_end_cap_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_stream_end_cap_t) == 16, "gm_resp_stream_end_cap_t size");
GM_STATIC_ASSERT(sizeof(gm_req_stream_is_cap_t) == 8, "gm_req_stream_is_cap_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_stream_is_cap_t) == 8, "gm_resp_stream_is_cap_t size");
GM_STATIC_ASSERT(sizeof(gm_req_graph_inst_t) == 16, "gm_req_graph_inst_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_graph_inst_t) == 16, "gm_resp_graph_inst_t size");
GM_STATIC_ASSERT(sizeof(gm_req_graph_launch_t) == 16, "gm_req_graph_launch_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_graph_launch_t) == 4, "gm_resp_graph_launch_t size");
GM_STATIC_ASSERT(sizeof(gm_req_graph_destroy_t) == 8, "gm_req_graph_destroy_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_graph_destroy_t) == 4, "gm_resp_graph_destroy_t size");
GM_STATIC_ASSERT(sizeof(gm_req_graph_exec_destroy_t) == 8, "gm_req_graph_exec_destroy_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_graph_exec_destroy_t) == 4, "gm_resp_graph_exec_destroy_t size");
GM_STATIC_ASSERT(sizeof(gm_req_graph_exec_upd_t) == 16, "gm_req_graph_exec_upd_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_graph_exec_upd_t) == 8, "gm_resp_graph_exec_upd_t size");

#define GM_OP_FUNC_SET_ATTRIBUTE 101

typedef struct {
    uint64_t function;
    int32_t attribute;
    int32_t value;
} gm_req_func_set_attribute_t;

typedef struct {
    int32_t status;
} gm_resp_func_set_attribute_t;

GM_STATIC_ASSERT(sizeof(gm_req_func_set_attribute_t) == 16, "gm_req_func_set_attribute_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_func_set_attribute_t) == 4, "gm_resp_func_set_attribute_t size");

#define GM_OP_MEMCPY_2D_D2D_ASYNC 102

typedef struct {
    uint64_t dst;
    uint64_t dpitch;
    uint64_t src;
    uint64_t spitch;
    uint64_t width;
    uint64_t height;
    uint64_t stream;
} gm_req_memcpy_2d_d2d_t;

typedef struct {
    int32_t status;
} gm_resp_memcpy_2d_d2d_t;

GM_STATIC_ASSERT(sizeof(gm_req_memcpy_2d_d2d_t) == 56, "gm_req_memcpy_2d_d2d_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_memcpy_2d_d2d_t) == 4, "gm_resp_memcpy_2d_d2d_t size");

/* ---- Vulkan API forwarding (Phase 1: ops 200-238) ------------------ */
#define GM_OP_VK_BASE 200

#define GM_OP_VK_CREATE_INSTANCE          200
#define GM_OP_VK_DESTROY_INSTANCE         201
#define GM_OP_VK_ENUM_PHYS_DEVS           202
#define GM_OP_VK_GET_PHYS_PROPS           203
#define GM_OP_VK_GET_PHYS_MEM_PROPS       204
#define GM_OP_VK_GET_PHYS_QUEUE_PROPS     205
#define GM_OP_VK_CREATE_DEVICE            206
#define GM_OP_VK_DESTROY_DEVICE           207
#define GM_OP_VK_GET_DEVICE_QUEUE         208

#define GM_OP_VK_ALLOC_MEM                209
#define GM_OP_VK_FREE_MEM                 210
#define GM_OP_VK_MEM_UPLOAD               211
#define GM_OP_VK_MEM_DOWNLOAD             212
#define GM_OP_VK_CREATE_BUFFER            213
#define GM_OP_VK_DESTROY_BUFFER           214
#define GM_OP_VK_GET_BUF_MEM_REQ          215
#define GM_OP_VK_BIND_BUF_MEM             216

#define GM_OP_VK_CREATE_CMD_POOL          217
#define GM_OP_VK_DESTROY_CMD_POOL         218
#define GM_OP_VK_ALLOC_CMD_BUFS           219
#define GM_OP_VK_BEGIN_CMD_BUF            220
#define GM_OP_VK_END_CMD_BUF              221
#define GM_OP_VK_QUEUE_SUBMIT             222
#define GM_OP_VK_QUEUE_WAIT_IDLE          223
#define GM_OP_VK_CREATE_FENCE             224
#define GM_OP_VK_WAIT_FENCES              225
#define GM_OP_VK_DESTROY_FENCE            226

#define GM_OP_VK_CREATE_SHADER_MOD        227
#define GM_OP_VK_DESTROY_SHADER_MOD       228
#define GM_OP_VK_CREATE_DESC_SET_LAYOUT   229
#define GM_OP_VK_CREATE_PIPELINE_LAYOUT   230
#define GM_OP_VK_CREATE_COMPUTE_PIPELINES 231
#define GM_OP_VK_CREATE_DESC_POOL         232
#define GM_OP_VK_ALLOC_DESC_SETS          233
#define GM_OP_VK_UPDATE_DESC_SETS         234
#define GM_OP_VK_CMD_BIND_PIPELINE        235
#define GM_OP_VK_CMD_BIND_DESC_SETS       236
#define GM_OP_VK_CMD_DISPATCH             237
#define GM_OP_VK_CMD_COPY_BUFFER          238

#define GM_OP_VK_MAX 238
#define GM_VK_MAX_ITEMS 16u

typedef struct { int32_t status; int32_t vk_rc; } gm_resp_vk_rc_t;
GM_STATIC_ASSERT(sizeof(gm_resp_vk_rc_t) == 8, "gm_resp_vk_rc_t size");

typedef struct {
    uint32_t api_ver;
    uint32_t flags;
    uint32_t app_ver;
    uint32_t engine_ver;
    char app_name[64];
    char engine_name[64];
} gm_req_vk_create_inst_t;
typedef struct { int32_t status; int32_t vk_rc; uint64_t inst; } gm_resp_vk_create_inst_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_create_inst_t) == 144, "gm_req_vk_create_inst_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vk_create_inst_t) == 16, "gm_resp_vk_create_inst_t size");

typedef struct { uint64_t handle; } gm_req_vk_h1_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_h1_t) == 8, "gm_req_vk_h1_t size");
typedef struct { uint64_t dev; uint64_t handle; } gm_req_vk_h2_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_h2_t) == 16, "gm_req_vk_h2_t size");

typedef struct {
    int32_t status;
    int32_t vk_rc;
    uint32_t count;
    uint32_t pad;
    uint64_t handles[GM_VK_MAX_ITEMS];
} gm_resp_vk_handles_t;
GM_STATIC_ASSERT(sizeof(gm_resp_vk_handles_t) == 144, "gm_resp_vk_handles_t size");

/* raw[824] matches VkPhysicalDeviceProperties layout (apiVersion at 0,
 * deviceName[256] at 20, pipelineCacheUUID[16] at 276). */
typedef struct {
    int32_t status;
    int32_t vk_rc;
    uint8_t raw[824];
} gm_resp_vk_phys_props_t;
GM_STATIC_ASSERT(sizeof(gm_resp_vk_phys_props_t) == 832, "gm_resp_vk_phys_props_t size");

typedef struct { uint32_t prop_flags; uint32_t heap_idx; } gm_vk_mem_type_t;
typedef struct { uint64_t size; uint32_t flags; uint32_t pad; } gm_vk_mem_heap_t;
typedef struct {
    uint32_t mem_type_count;
    gm_vk_mem_type_t mem_types[32];
    uint32_t mem_heap_count;
    gm_vk_mem_heap_t mem_heaps[16];
} gm_vk_mem_props_t;
typedef struct {
    int32_t status;
    int32_t vk_rc;
    gm_vk_mem_props_t mem;
} gm_resp_vk_mem_props_t;
GM_STATIC_ASSERT(sizeof(gm_vk_mem_props_t) == 520, "gm_vk_mem_props_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vk_mem_props_t) == 528, "gm_resp_vk_mem_props_t size");

typedef struct {
    uint32_t queue_flags;
    uint32_t queue_count;
    uint32_t ts_valid_bits;
    uint32_t gran[3];
} gm_vk_queue_props_t;
typedef struct {
    int32_t status;
    int32_t vk_rc;
    uint32_t count;
    uint32_t pad;
    gm_vk_queue_props_t queues[GM_VK_MAX_ITEMS];
} gm_resp_vk_queue_props_t;
GM_STATIC_ASSERT(sizeof(gm_vk_queue_props_t) == 24, "gm_vk_queue_props_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vk_queue_props_t) == 400, "gm_resp_vk_queue_props_t size");

typedef struct {
    uint64_t phys;
    uint32_t queue_family;
    uint32_t queue_count;
    float priorities[GM_VK_MAX_ITEMS];
    uint32_t flags;
    uint32_t pad;
} gm_req_vk_create_dev_t;
typedef struct { int32_t status; int32_t vk_rc; uint64_t handle; } gm_resp_vk_handle_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_create_dev_t) == 88, "gm_req_vk_create_dev_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vk_handle_t) == 16, "gm_resp_vk_handle_t size");

typedef struct {
    uint64_t dev;
    uint32_t queue_family;
    uint32_t queue_index;
} gm_req_vk_get_queue_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_get_queue_t) == 16, "gm_req_vk_get_queue_t size");

typedef struct {
    uint64_t dev;
    uint64_t size;
    uint32_t mem_type_idx;
    uint32_t pad;
} gm_req_vk_alloc_mem_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_alloc_mem_t) == 24, "gm_req_vk_alloc_mem_t size");

typedef struct {
    uint64_t dev;
    uint64_t mem;
    uint64_t offset;
    uint64_t size;
} gm_req_vk_mem_xfer_t; /* UPLOAD appends size bytes; DOWNLOAD returns resp + size bytes */
typedef struct {
    int32_t status;
    int32_t vk_rc;
    uint64_t size;
} gm_resp_vk_mem_dl_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_mem_xfer_t) == 32, "gm_req_vk_mem_xfer_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vk_mem_dl_t) == 16, "gm_resp_vk_mem_dl_t size");

typedef struct {
    uint64_t dev;
    uint64_t size;
    uint32_t usage;
    uint32_t sharing_mode;
    uint32_t flags;
    uint32_t pad;
} gm_req_vk_create_buf_t;
typedef struct {
    int32_t status;
    int32_t vk_rc;
    uint64_t size;
    uint64_t alignment;
    uint32_t mem_type_bits;
    uint32_t pad;
} gm_resp_vk_mem_req_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_create_buf_t) == 32, "gm_req_vk_create_buf_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vk_mem_req_t) == 32, "gm_resp_vk_mem_req_t size");

typedef struct {
    uint64_t dev;
    uint64_t buf;
    uint64_t mem;
    uint64_t offset;
} gm_req_vk_bind_buf_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_bind_buf_t) == 32, "gm_req_vk_bind_buf_t size");

typedef struct {
    uint64_t dev;
    uint32_t queue_family;
    uint32_t flags;
} gm_req_vk_create_cpool_t;
typedef struct {
    uint64_t dev;
    uint64_t pool;
    uint32_t level;
    uint32_t count;
} gm_req_vk_alloc_cmds_t;
typedef struct { uint64_t cmd; uint32_t flags; uint32_t pad; } gm_req_vk_begin_cmd_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_create_cpool_t) == 16, "gm_req_vk_create_cpool_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_alloc_cmds_t) == 24, "gm_req_vk_alloc_cmds_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_begin_cmd_t) == 16, "gm_req_vk_begin_cmd_t size");

typedef struct {
    uint64_t queue;
    uint64_t fence;
    uint32_t cmd_count;
    uint32_t pad;
    uint64_t cmds[GM_VK_MAX_ITEMS];
} gm_req_vk_submit_t;
typedef struct { uint64_t dev; uint32_t flags; uint32_t pad; } gm_req_vk_create_fence_t;
typedef struct {
    uint64_t dev;
    uint64_t timeout_ns;
    uint32_t count;
    uint32_t wait_all;
    uint64_t fences[GM_VK_MAX_ITEMS];
} gm_req_vk_wait_fences_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_submit_t) == 152, "gm_req_vk_submit_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_create_fence_t) == 16, "gm_req_vk_create_fence_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_wait_fences_t) == 152, "gm_req_vk_wait_fences_t size");

typedef struct { uint64_t dev; uint64_t code_size; } gm_req_vk_shader_t; /* + code_size bytes */
typedef struct {
    uint32_t binding;
    uint32_t desc_type;
    uint32_t desc_count;
    uint32_t stage_flags;
} gm_vk_dsl_bind_t;
typedef struct { uint64_t dev; uint32_t flags; uint32_t bind_count; } gm_req_vk_dsl_t;
typedef struct {
    uint64_t dev;
    uint32_t flags;
    uint32_t set_layout_count;
    uint64_t set_layouts[GM_VK_MAX_ITEMS];
    uint32_t push_stage_flags;
    uint32_t push_offset;
    uint32_t push_size;
    uint32_t pad;
} gm_req_vk_pipe_layout_t;
typedef struct {
    uint64_t dev;
    uint64_t layout;
    uint64_t mod;
    uint32_t flags;
    uint32_t stage_flags;
    char entry[64];
} gm_req_vk_comp_pipe_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_shader_t) == 16, "gm_req_vk_shader_t size");
GM_STATIC_ASSERT(sizeof(gm_vk_dsl_bind_t) == 16, "gm_vk_dsl_bind_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_dsl_t) == 16, "gm_req_vk_dsl_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_pipe_layout_t) == 160, "gm_req_vk_pipe_layout_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_comp_pipe_t) == 96, "gm_req_vk_comp_pipe_t size");

typedef struct { uint32_t type; uint32_t count; } gm_vk_pool_sz_t;
typedef struct {
    uint64_t dev;
    uint32_t flags;
    uint32_t max_sets;
    uint32_t size_count;
    uint32_t pad;
    gm_vk_pool_sz_t sizes[GM_VK_MAX_ITEMS];
} gm_req_vk_desc_pool_t;
typedef struct {
    uint64_t dev;
    uint64_t pool;
    uint32_t count;
    uint32_t pad;
    uint64_t layouts[GM_VK_MAX_ITEMS];
} gm_req_vk_alloc_dsets_t;
typedef struct {
    uint64_t dst_set;
    uint32_t dst_binding;
    uint32_t dst_array_elem;
    uint32_t desc_type;
    uint32_t pad;
    uint64_t buf;
    uint64_t offset;
    uint64_t range;
} gm_vk_desc_write_t;
typedef struct { uint64_t dev; uint32_t write_count; uint32_t pad; } gm_req_vk_upd_dsets_t;
GM_STATIC_ASSERT(sizeof(gm_vk_pool_sz_t) == 8, "gm_vk_pool_sz_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_desc_pool_t) == 152, "gm_req_vk_desc_pool_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_alloc_dsets_t) == 152, "gm_req_vk_alloc_dsets_t size");
GM_STATIC_ASSERT(sizeof(gm_vk_desc_write_t) == 48, "gm_vk_desc_write_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_upd_dsets_t) == 16, "gm_req_vk_upd_dsets_t size");

typedef struct { uint64_t cmd; uint64_t pipeline; uint32_t bind_point; uint32_t pad; } gm_req_vk_bind_pipe_t;
typedef struct {
    uint64_t cmd;
    uint64_t layout;
    uint32_t bind_point;
    uint32_t first_set;
    uint32_t set_count;
    uint32_t dyn_count;
    uint64_t sets[GM_VK_MAX_ITEMS];
    uint32_t dyn_offsets[GM_VK_MAX_ITEMS];
} gm_req_vk_bind_dsets_t;
typedef struct { uint64_t cmd; uint32_t x; uint32_t y; uint32_t z; uint32_t pad; } gm_req_vk_dispatch_t;
typedef struct { uint64_t src_offset; uint64_t dst_offset; uint64_t size; } gm_vk_buf_copy_t;
typedef struct {
    uint64_t cmd;
    uint64_t src;
    uint64_t dst;
    uint32_t region_count;
    uint32_t pad;
} gm_req_vk_copy_buf_t;
GM_STATIC_ASSERT(sizeof(gm_req_vk_bind_pipe_t) == 24, "gm_req_vk_bind_pipe_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_bind_dsets_t) == 224, "gm_req_vk_bind_dsets_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_dispatch_t) == 24, "gm_req_vk_dispatch_t size");
GM_STATIC_ASSERT(sizeof(gm_vk_buf_copy_t) == 24, "gm_vk_buf_copy_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vk_copy_buf_t) == 32, "gm_req_vk_copy_buf_t size");

/* Guest telemetry / NVML control ops (0x200..0x203). */
#define GM_OP_VT_HELLO        0x200u
#define GM_OP_VT_GET_GPU_INFO 0x201u
#define GM_OP_VT_PING         0x203u

#define GM_VT_PROTO_VER 1u

typedef struct {
    uint32_t proto_ver;
    int32_t gpu_idx;
    char guest_host[64];
} gm_req_vt_hello_t;

typedef struct {
    int32_t status;
    uint32_t proto_ver;
    uint32_t gpu_count;
    int32_t gpu_idx;
    uint32_t vendor_id;
    uint32_t device_id;
    uint64_t vram_total;
    uint32_t part_id;
    int32_t cuda_idx;
    int32_t vk_idx;
    uint32_t pad;
    char gpu_name[128];
} gm_resp_vt_hello_t;

typedef struct {
    int32_t gpu_idx;
    uint32_t pad;
} gm_req_vt_gpu_info_t;

typedef struct {
    int32_t status;
    int32_t gpu_idx;
    uint32_t vendor_id;
    uint32_t device_id;
    uint64_t vram_total;
    uint64_t vram_used;
    uint32_t temp_c;
    uint32_t gpu_util;
    uint32_t power_mw;
    uint32_t power_cap_mw;
    char drv_ver[32];
    char gpu_name[128];
} gm_resp_vt_gpu_info_t;

typedef struct {
    uint64_t seq;
} gm_req_vt_ping_t;

typedef struct {
    int32_t status;
    uint32_t pad;
    uint64_t seq;
    uint64_t host_uptime_ms;
} gm_resp_vt_ping_t;

GM_STATIC_ASSERT(sizeof(gm_req_vt_hello_t) == 72, "gm_req_vt_hello_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vt_hello_t) == 176, "gm_resp_vt_hello_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vt_gpu_info_t) == 8, "gm_req_vt_gpu_info_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vt_gpu_info_t) == 208, "gm_resp_vt_gpu_info_t size");
GM_STATIC_ASSERT(sizeof(gm_req_vt_ping_t) == 8, "gm_req_vt_ping_t size");
GM_STATIC_ASSERT(sizeof(gm_resp_vt_ping_t) == 24, "gm_resp_vt_ping_t size");

#endif
