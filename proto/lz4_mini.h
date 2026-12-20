#ifndef NVFWD_LZ4_MINI_H
#define NVFWD_LZ4_MINI_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint32_t lz4m_read32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline void lz4m_write16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)(v >> 8);
}

static inline uint16_t lz4m_read16(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline int lz4m_write_len(uint8_t *dst, int dst_pos, int dst_cap, int len)
{
    while (len >= 255) {
        if (dst_pos >= dst_cap) return -1;
        dst[dst_pos++] = 255;
        len -= 255;
    }
    if (dst_pos >= dst_cap) return -1;
    dst[dst_pos++] = (uint8_t)len;
    return dst_pos;
}

/* Compress src[0..src_len) into dst[0..dst_cap) as a raw LZ4 block.
 * Returns compressed size (>0), or 0 if incompressible / dst_cap exceeded. */
static inline int lz4_mini_compress(const uint8_t *src, int src_len,
                                    uint8_t *dst, int dst_cap)
{
    enum { HASH_BITS = 12, HASH_SIZE = 1 << HASH_BITS, MINMATCH = 4,
           LASTLIT = 5, MFLIMIT = 12, MAX_DIST = 65535 };
    int32_t ht[HASH_SIZE];
    int ip = 0, anchor = 0, op = 0;
    int mflimit = src_len - MFLIMIT;
    int matchlimit = src_len - LASTLIT;

    if (!src || !dst || src_len <= 0 || dst_cap <= 0) return 0;
    if (src_len < MFLIMIT + 1) {
        int l = src_len;
        if (1 + (l >= 15 ? (l - 15) / 255 + 1 : 0) + l > dst_cap) return 0;
        dst[op++] = (uint8_t)((l >= 15 ? 15 : l) << 4);
        if (l >= 15) {
            op = lz4m_write_len(dst, op, dst_cap, l - 15);
            if (op < 0) return 0;
        }
        memcpy(dst + op, src, (size_t)l);
        return op + l;
    }

    for (int i = 0; i < HASH_SIZE; i++) ht[i] = -1;
    ht[(lz4m_read32(src) * 2654435761u) >> (32 - HASH_BITS)] = 0;
    ip = 1;

    while (ip < mflimit) {
        uint32_t h = (lz4m_read32(src + ip) * 2654435761u) >> (32 - HASH_BITS);
        int ref = ht[h];
        ht[h] = ip;
        if (ref < 0 || ip - ref > MAX_DIST ||
            lz4m_read32(src + ref) != lz4m_read32(src + ip)) {
            ip++;
            continue;
        }

        for (;;) {
            int lit_len = ip - anchor;
            int tok_pos = op++;
            int mlen = MINMATCH;
            if (op > dst_cap) return 0;
            if (lit_len >= 15) {
                dst[tok_pos] = (uint8_t)(15u << 4);
                op = lz4m_write_len(dst, op, dst_cap, lit_len - 15);
                if (op < 0) return 0;
            } else {
                dst[tok_pos] = (uint8_t)(lit_len << 4);
            }
            if (op + lit_len + 2 > dst_cap) return 0;
            if (lit_len > 0) memcpy(dst + op, src + anchor, (size_t)lit_len);
            op += lit_len;

            lz4m_write16(dst + op, (uint16_t)(ip - ref));
            op += 2;

            while (ip + mlen < matchlimit && src[ref + mlen] == src[ip + mlen])
                mlen++;
            ip += mlen;
            anchor = ip;

            {
                int ml_code = mlen - MINMATCH;
                if (ml_code >= 15) {
                    dst[tok_pos] |= 15u;
                    op = lz4m_write_len(dst, op, dst_cap, ml_code - 15);
                    if (op < 0) return 0;
                } else {
                    dst[tok_pos] |= (uint8_t)ml_code;
                }
            }

            if (ip >= mflimit) break;
            ht[(lz4m_read32(src + ip - 2) * 2654435761u) >> (32 - HASH_BITS)] = ip - 2;
            h = (lz4m_read32(src + ip) * 2654435761u) >> (32 - HASH_BITS);
            ref = ht[h];
            ht[h] = ip;
            if (ref < 0 || ip - ref > MAX_DIST ||
                lz4m_read32(src + ref) != lz4m_read32(src + ip)) {
                ip++;
                break;
            }
        }
    }

    {
        int last_lit = src_len - anchor;
        if (op + 1 + (last_lit >= 15 ? (last_lit - 15) / 255 + 1 : 0) + last_lit > dst_cap)
            return 0;
        if (last_lit >= 15) {
            dst[op++] = (uint8_t)(15u << 4);
            op = lz4m_write_len(dst, op, dst_cap, last_lit - 15);
            if (op < 0) return 0;
        } else {
            dst[op++] = (uint8_t)(last_lit << 4);
        }
        if (last_lit > 0) memcpy(dst + op, src + anchor, (size_t)last_lit);
        op += last_lit;
    }
    return op;
}

/* Decompress a raw LZ4 block from src[0..src_len) into dst[0..dst_cap).
 * Returns decompressed byte count, or -1 on error. */
static inline int lz4_mini_decompress(const uint8_t *src, int src_len,
                                      uint8_t *dst, int dst_cap)
{
    int ip = 0, op = 0;
    if (!src || !dst || src_len < 0 || dst_cap < 0) return -1;
    while (ip < src_len) {
        uint8_t tok = src[ip++];
        int lit_len = tok >> 4;
        int mlen, dist;
        if (lit_len == 15) {
            uint8_t s;
            do {
                if (ip >= src_len) return -1;
                s = src[ip++];
                lit_len += s;
            } while (s == 255);
        }
        if (ip + lit_len > src_len || op + lit_len > dst_cap) return -1;
        if (lit_len > 0) {
            memcpy(dst + op, src + ip, (size_t)lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip >= src_len) break;

        if (ip + 2 > src_len) return -1;
        dist = lz4m_read16(src + ip);
        ip += 2;
        if (dist <= 0 || dist > op) return -1;

        mlen = (int)(tok & 0x0fu) + 4;
        if ((tok & 0x0fu) == 15) {
            uint8_t s;
            do {
                if (ip >= src_len) return -1;
                s = src[ip++];
                mlen += s;
            } while (s == 255);
        }
        if (op + mlen > dst_cap) return -1;
        {
            int ref = op - dist;
            if (dist >= 8 && mlen >= 8) {
                while (mlen >= 8) {
                    memcpy(dst + op, dst + ref, 8);
                    op += 8; ref += 8; mlen -= 8;
                }
            }
            while (mlen-- > 0) dst[op++] = dst[ref++];
        }
    }
    return op;
}

#ifdef __cplusplus
}
#endif

#endif
