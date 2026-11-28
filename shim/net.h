#ifndef GM_NET_H
#define GM_NET_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
#include <winsock2.h>
#else
#include "linux_compat.h" // SOCKET, WSAGetLastError, ioctlsocket
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Transport failure sentinel. Real op statuses are >= 0.
#define NET_ERR INT_MIN

// Last net_connect failure: stage + WSA/SO_ERROR code, for diagnostics.
extern int net_fail_stage;
extern int net_fail_wsa;
extern int net_probe_enum;
extern int net_probe_v6;
extern int net_probe_v6w;
extern int net_probe_wsa0;
extern int net_call_stage;
extern unsigned long net_call_ms;
extern int net_call_wsa;

// Wire response: gm_header_t{magic, op, 4+payload} + int32 status + payload.
const char *net_host(void); // GPUMIXER_HOST, or built-in default
SOCKET net_connect(const char *host_ip); // NULL/"" -> net_host()
// dial("host" | "host:port" | ":port" | NULL/""); TCP today, same signature
// a future dial_vsock() backend plugs into (no callers change).
SOCKET dial(const char *address);
int net_call(SOCKET s, uint32_t op, uint32_t req_bytes, const void *req,
             void **resp_out, uint32_t *resp_len_out); // malloc'd payload, caller frees
int net_call_iov(SOCKET s, uint32_t op,
                 const void *hdr_req, uint32_t hdr_req_len,
                 const void *payload, uint32_t payload_len);
int net_call_into(SOCKET s, uint32_t op, uint32_t req_bytes, const void *req,
                  void *hdr_out, uint32_t hdr_bytes,
                  void *pay_out, uint32_t pay_cap,
                  void **alloc_out, uint32_t *pay_len_out);
int net_send_async(SOCKET s, uint32_t op, uint32_t req_bytes, const void *req);
int net_flush(SOCKET s);
int net_toml_get(const char *key, char *out, size_t out_sz);
void net_close(SOCKET s);

#ifdef __cplusplus
}
#endif

#endif
