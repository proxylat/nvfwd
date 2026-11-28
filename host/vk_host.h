#ifndef GM_VK_HOST_H
#define GM_VK_HOST_H

#include <stdint.h>
#include "guard.h"

const char *vk_op_name(uint32_t op);

int vk_host_dispatch(gm_client_t *cl, uint32_t op, const uint8_t *body,
                     uint32_t len, uint8_t *rbuf, uint32_t rcap,
                     uint32_t *rlen, void **xd_out, uint32_t *xdlen);

void vk_host_client_free(gm_client_t *cl);

#endif
