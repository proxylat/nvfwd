#ifndef GM_VT_HOST_H
#define GM_VT_HOST_H

#include "guard.h"
#include <stdint.h>
#ifdef _WIN32
#include <winsock2.h>
#else
#include "host_posix.h"
#endif

typedef int (*vt_reply_fn)(SOCKET s, uint32_t op, const void *rb, uint32_t rblen,
                           const void *extra, uint32_t elen);

const char *vt_op_name(uint32_t op);
int vt_host_handle(SOCKET s, gm_client_t *cl, uint32_t op,
                   const uint8_t *body, uint32_t len, vt_reply_fn reply_cb);

#endif
