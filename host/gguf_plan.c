#include "gguf_plan.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GGUF_MAGIC 0x46554747u /* "GGUF" LE */
#define MAX_LAYERS 256u

static int rd_u8(FILE *fp, uint8_t *v) { return fread(v, 1, 1, fp) == 1 ? 0 : -1; }
static int rd_u32(FILE *fp, uint32_t *v) { return fread(v, 4, 1, fp) == 1 ? 0 : -1; }
static int rd_u64(FILE *fp, uint64_t *v) { return fread(v, 8, 1, fp) == 1 ? 0 : -1; }

static int rd_str(FILE *fp, char *buf, size_t cap)
{
    uint64_t len = 0;
    if (rd_u64(fp, &len) != 0) return -1;
    if (len > 16ULL * 1024ULL * 1024ULL) return -1;
    if (buf && cap > 0) {
        size_t keep = (len < cap - 1) ? (size_t)len : cap - 1;
        if (keep > 0 && fread(buf, 1, keep, fp) != keep) return -1;
        buf[keep] = '\0';
        if (len > keep && fseek(fp, (long)(len - keep), SEEK_CUR) != 0) return -1;
    } else if (len > 0) {
        if (fseek(fp, (long)len, SEEK_CUR) != 0) return -1;
    }
    return 0;
}

static size_t scalar_sz(uint32_t t)
{
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

static int skip_val(FILE *fp, uint32_t t)
{
    size_t s = scalar_sz(t);
    if (s > 0) return fseek(fp, (long)s, SEEK_CUR) == 0 ? 0 : -1;
    if (t == 8) return rd_str(fp, NULL, 0);
    if (t == 9) {
        uint32_t et = 0;
        uint64_t n = 0, i;
        if (rd_u32(fp, &et) != 0 || rd_u64(fp, &n) != 0) return -1;
        if (n > 10000000ULL) return -1;
        s = scalar_sz(et);
        if (s > 0) return fseek(fp, (long)(n * s), SEEK_CUR) == 0 ? 0 : -1;
        for (i = 0; i < n; i++) {
            if (skip_val(fp, et) != 0) return -1;
        }
        return 0;
    }
    return -1;
}

static int rd_u32_val(FILE *fp, uint32_t t, uint32_t *out)
{
    uint8_t u8 = 0;
    uint16_t u16 = 0;
    uint32_t u32 = 0;
    uint64_t u64 = 0;
    if (t == 0 || t == 1) {
        if (rd_u8(fp, &u8) != 0) return -1;
        *out = u8;
        return 0;
    }
    if (t == 2 || t == 3) {
        if (fread(&u16, 2, 1, fp) != 1) return -1;
        *out = u16;
        return 0;
    }
    if (t == 4 || t == 5) {
        if (rd_u32(fp, &u32) != 0) return -1;
        *out = u32;
        return 0;
    }
    if (t == 10 || t == 11) {
        if (rd_u64(fp, &u64) != 0) return -1;
        *out = (uint32_t)u64;
        return 0;
    }
    return skip_val(fp, t) == 0 ? 1 : -1;
}

static int ends_with(const char *s, const char *suf)
{
    size_t sl = strlen(s), fl = strlen(suf);
    return (sl >= fl && strcmp(s + sl - fl, suf) == 0);
}

static int ends_with_ci(const char *s, const char *suf)
{
    size_t sl = strlen(s), fl = strlen(suf), i;
    if (sl < fl) return 0;
    s += sl - fl;
    for (i = 0; i < fl; i++) {
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)suf[i]))
            return 0;
    }
    return 1;
}

static int parse_layer_idx(const char *name)
{
    static const char *const pfxs[] = {
        "blk.", "layers.", "layer.", "blocks.", "block.", "h."
    };
    unsigned i;
    if (!name || !*name) return -1;
    for (i = 0; i < (unsigned)(sizeof(pfxs) / sizeof(pfxs[0])); i++) {
        size_t plen = strlen(pfxs[i]);
        const char *p = name;
        while ((p = strstr(p, pfxs[i])) != NULL) {
            if ((p == name || p[-1] == '.' || p[-1] == '/') &&
                isdigit((unsigned char)p[plen])) {
                unsigned long idx = strtoul(p + plen, NULL, 10);
                if (idx < MAX_LAYERS) return (int)idx;
            }
            p += plen;
        }
    }
    return -1;
}

static void plan_budget(uint32_t n_layers, const uint64_t *layer_bytes,
                        uint64_t non_layer_bytes, uint64_t total_bytes,
                        uint64_t kv_per_layer, uint64_t vram_budget,
                        gm_gguf_plan_t *out)
{
    uint64_t scratch, used;
    uint32_t ngl = 0;

    /* Reserve compute scratch + output head overhead (~256 MiB, or 10% capped). */
    scratch = vram_budget / 10ULL;
    if (scratch < 192ULL * 1024ULL * 1024ULL) scratch = 192ULL * 1024ULL * 1024ULL;
    if (scratch > 384ULL * 1024ULL * 1024ULL) scratch = 384ULL * 1024ULL * 1024ULL;

    used = scratch;
    if (vram_budget > scratch) {
        for (uint32_t l = 0; l < n_layers && l < MAX_LAYERS; l++) {
            uint64_t need = layer_bytes[l] + kv_per_layer;
            if (used + need <= vram_budget) {
                used += need;
                ngl++;
            } else {
                break;
            }
        }
    }

    if (ngl == n_layers && used + non_layer_bytes <= vram_budget) {
        used += non_layer_bytes;
        ngl = 999u;
    }

    out->n_layers = n_layers;
    out->ngl = ngl;
    out->total_model_bytes = total_bytes;
    out->kv_vram_bytes = (uint64_t)(ngl > n_layers ? n_layers : ngl) * kv_per_layer;
    out->est_vram_bytes = (ngl == 0) ? 0ULL : used;
    out->est_ram_bytes = (total_bytes > (used > scratch ? used - scratch - out->kv_vram_bytes : 0))
        ? total_bytes - (used > scratch ? used - scratch - out->kv_vram_bytes : 0) : 0;
}

static void ggml_type_geom(uint32_t t, uint64_t *blck, uint64_t *tsize)
{
    switch (t) {
    case 0:  *blck = 1;   *tsize = 4;   break; /* F32 */
    case 1:  *blck = 1;   *tsize = 2;   break; /* F16 */
    case 2:  *blck = 32;  *tsize = 18;  break; /* Q4_0 */
    case 3:  *blck = 32;  *tsize = 20;  break; /* Q4_1 */
    case 6:  *blck = 32;  *tsize = 22;  break; /* Q5_0 */
    case 7:  *blck = 32;  *tsize = 24;  break; /* Q5_1 */
    case 8:  *blck = 32;  *tsize = 34;  break; /* Q8_0 */
    case 9:  *blck = 32;  *tsize = 36;  break; /* Q8_1 */
    case 10: *blck = 256; *tsize = 84;  break; /* Q2_K */
    case 11: *blck = 256; *tsize = 110; break; /* Q3_K */
    case 12: *blck = 256; *tsize = 144; break; /* Q4_K */
    case 13: *blck = 256; *tsize = 176; break; /* Q5_K */
    case 14: *blck = 256; *tsize = 210; break; /* Q6_K */
    case 15: *blck = 256; *tsize = 292; break; /* Q8_K */
    case 16: *blck = 256; *tsize = 66;  break; /* IQ2_XXS */
    case 17: *blck = 256; *tsize = 74;  break; /* IQ2_XS */
    case 18: *blck = 256; *tsize = 98;  break; /* IQ3_XXS */
    case 19: *blck = 256; *tsize = 54;  break; /* IQ1_S */
    case 20: *blck = 32;  *tsize = 18;  break; /* IQ4_NL */
    case 21: *blck = 256; *tsize = 110; break; /* IQ3_S */
    case 22: *blck = 256; *tsize = 82;  break; /* IQ2_S */
    case 23: *blck = 256; *tsize = 136; break; /* IQ4_XS */
    case 30: *blck = 1;   *tsize = 2;   break; /* BF16 */
    default: *blck = 32;  *tsize = 18;  break;
    }
}

static double kv_elem_bytes(gm_kv_type_t t)
{
    switch (t) {
    case GM_KV_F32:  return 4.0;
    case GM_KV_F16:  return 2.0;
    case GM_KV_Q8_0: return 1.0625;
    case GM_KV_Q4_0: return 0.5625;
    default:         return 2.0;
    }
}

static int plan_gguf(FILE *fp, uint64_t vram_budget, uint32_t n_ctx,
                     gm_kv_type_t ctk, gm_kv_type_t ctv, gm_gguf_plan_t *out)
{
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0, i;
    uint32_t n_layers = 0, n_head = 0, n_head_kv = 0;
    uint32_t n_embd = 0, key_len = 0, val_len = 0;
    uint64_t layer_bytes[MAX_LAYERS];
    uint64_t non_layer_bytes = 0, total_bytes = 0;
    uint64_t kv_per_layer;

    memset(layer_bytes, 0, sizeof layer_bytes);
    if (rd_u32(fp, &magic) != 0 || magic != GGUF_MAGIC ||
        rd_u32(fp, &ver) != 0 || ver < 2 || ver > 3 ||
        rd_u64(fp, &n_tensors) != 0 || rd_u64(fp, &n_kv) != 0)
        return -1;

    for (i = 0; i < n_kv; i++) {
        char key[256];
        uint32_t vtype = 0, val = 0;
        if (rd_str(fp, key, sizeof key) != 0 || rd_u32(fp, &vtype) != 0)
            return -1;
        if (ends_with(key, ".block_count")) {
            if (rd_u32_val(fp, vtype, &val) == 0) n_layers = val;
        } else if (ends_with(key, ".attention.head_count_kv")) {
            if (rd_u32_val(fp, vtype, &val) == 0) n_head_kv = val;
        } else if (ends_with(key, ".attention.head_count")) {
            if (rd_u32_val(fp, vtype, &val) == 0) n_head = val;
        } else if (ends_with(key, ".embedding_length")) {
            if (rd_u32_val(fp, vtype, &val) == 0) n_embd = val;
        } else if (ends_with(key, ".attention.key_length")) {
            if (rd_u32_val(fp, vtype, &val) == 0) key_len = val;
        } else if (ends_with(key, ".attention.value_length")) {
            if (rd_u32_val(fp, vtype, &val) == 0) val_len = val;
        } else {
            if (skip_val(fp, vtype) != 0) return -1;
        }
    }

    for (i = 0; i < n_tensors; i++) {
        char tname[128];
        uint32_t ndims = 0, ttype = 0, d;
        uint64_t nelem = 1, blck = 1, tsize = 1, tbytes, off = 0;
        int lidx;
        if (rd_str(fp, tname, sizeof tname) != 0 ||
            rd_u32(fp, &ndims) != 0 || ndims > 4)
            return -1;
        for (d = 0; d < ndims; d++) {
            uint64_t dim = 1;
            if (rd_u64(fp, &dim) != 0) return -1;
            nelem *= dim;
        }
        if (rd_u32(fp, &ttype) != 0 || rd_u64(fp, &off) != 0)
            return -1;
        ggml_type_geom(ttype, &blck, &tsize);
        tbytes = ((nelem + blck - 1ULL) / blck) * tsize;
        total_bytes += tbytes;

        lidx = parse_layer_idx(tname);
        if (lidx >= 0) {
            layer_bytes[lidx] += tbytes;
            if ((uint32_t)lidx + 1u > n_layers) n_layers = (uint32_t)lidx + 1u;
        } else {
            non_layer_bytes += tbytes;
        }
    }

    if (n_layers == 0) return -1;
    if (key_len == 0) key_len = (n_head > 0 && n_embd > 0) ? (n_embd / n_head) : 128u;
    if (val_len == 0) val_len = key_len;
    if (n_head_kv == 0) n_head_kv = n_head ? n_head : 8u;
    if (n_ctx == 0) n_ctx = 4096u;

    kv_per_layer = (uint64_t)((double)n_ctx * (double)n_head_kv *
        ((double)key_len * kv_elem_bytes(ctk) +
         (double)val_len * kv_elem_bytes(ctv)));

    plan_budget(n_layers, layer_bytes, non_layer_bytes, total_bytes,
                kv_per_layer, vram_budget, out);
    return 0;
}

static const char *skip_ws(const char *p)
{
    while (*p && isspace((unsigned char)*p)) p++;
    return p;
}

static const char *skip_json_str(const char *p)
{
    if (*p != '"') return p;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p += 2;
        else p++;
    }
    return (*p == '"') ? p + 1 : p;
}

static const char *skip_json_val(const char *p)
{
    int depth = 0;
    p = skip_ws(p);
    if (*p == '"') return skip_json_str(p);
    if (*p == '{' || *p == '[') {
        char open_c = *p++, close_c = (open_c == '{') ? '}' : ']';
        depth = 1;
        while (*p && depth > 0) {
            if (*p == '"') { p = skip_json_str(p); continue; }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p))
        p++;
    return p;
}

static int plan_safetensors(FILE *fp, uint64_t vram_budget, gm_gguf_plan_t *out)
{
    uint64_t hdr_len = 0;
    char *hdr = NULL;
    const char *p;
    uint64_t layer_bytes[MAX_LAYERS];
    uint64_t non_layer_bytes = 0, total_bytes = 0;
    uint32_t n_layers = 0;

    memset(layer_bytes, 0, sizeof layer_bytes);
    if (rd_u64(fp, &hdr_len) != 0 || hdr_len < 2 || hdr_len > 32ULL * 1024ULL * 1024ULL)
        return -1;
    hdr = (char *)malloc((size_t)hdr_len + 1u);
    if (!hdr) return -1;
    if (fread(hdr, 1, (size_t)hdr_len, fp) != (size_t)hdr_len) {
        free(hdr);
        return -1;
    }
    hdr[hdr_len] = '\0';

    p = skip_ws(hdr);
    if (*p != '{') { free(hdr); return -1; }
    p++;
    while (*p) {
        char tname[128];
        const char *kstart, *kend, *obj_end, *dp;
        size_t klen;
        p = skip_ws(p);
        if (*p == '}') break;
        if (*p == ',') { p++; continue; }
        if (*p != '"') break;
        kstart = p + 1;
        kend = skip_json_str(p);
        klen = (size_t)(kend - kstart - 1);
        if (klen >= sizeof tname) klen = sizeof tname - 1;
        memcpy(tname, kstart, klen);
        tname[klen] = '\0';
        p = skip_ws(kend);
        if (*p != ':') break;
        p = skip_ws(p + 1);
        obj_end = skip_json_val(p);

        if (strcmp(tname, "__metadata__") != 0 && *p == '{') {
            dp = strstr(p, "\"data_offsets\"");
            if (dp && dp < obj_end) {
                const char *lb = strchr(dp, '[');
                if (lb && lb < obj_end) {
                    char *e1 = NULL, *e2 = NULL;
                    uint64_t s_off = strtoull(lb + 1, &e1, 10);
                    if (e1) {
                        const char *cm = strchr(e1, ',');
                        if (cm && cm < obj_end) {
                            uint64_t e_off = strtoull(cm + 1, &e2, 10);
                            if (e_off > s_off) {
                                uint64_t tbytes = e_off - s_off;
                                int lidx = parse_layer_idx(tname);
                                total_bytes += tbytes;
                                if (lidx >= 0) {
                                    layer_bytes[lidx] += tbytes;
                                    if ((uint32_t)lidx + 1u > n_layers)
                                        n_layers = (uint32_t)lidx + 1u;
                                } else {
                                    non_layer_bytes += tbytes;
                                }
                            }
                        }
                    }
                }
            }
        }
        p = obj_end;
    }
    free(hdr);

    if (total_bytes == 0) return -1;
    if (n_layers == 0) {
        n_layers = 1;
        layer_bytes[0] = total_bytes;
        non_layer_bytes = 0;
    }
    plan_budget(n_layers, layer_bytes, non_layer_bytes, total_bytes, 0ULL,
                vram_budget, out);
    return 0;
}

static int pb_varint(FILE *fp, uint64_t *out)
{
    uint64_t v = 0;
    unsigned shift = 0;
    for (;;) {
        uint8_t b = 0;
        if (rd_u8(fp, &b) != 0) return -1;
        if (shift < 64) v |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) { *out = v; return 0; }
        shift += 7;
        if (shift > 70) return -1;
    }
}

static int pb_skip(FILE *fp, uint32_t wt)
{
    uint64_t v = 0;
    if (wt == 0) return pb_varint(fp, &v);
    if (wt == 1) return fseek(fp, 8, SEEK_CUR) == 0 ? 0 : -1;
    if (wt == 2) {
        if (pb_varint(fp, &v) != 0) return -1;
        return fseek(fp, (long)v, SEEK_CUR) == 0 ? 0 : -1;
    }
    if (wt == 5) return fseek(fp, 4, SEEK_CUR) == 0 ? 0 : -1;
    return -1;
}

static uint64_t onnx_dtype_bytes(uint64_t dt)
{
    switch (dt) {
    case 2: case 3: case 9: case 17: case 18: case 19: case 20: return 1;
    case 4: case 5: case 10: case 16: return 2;
    case 1: case 6: case 12: return 4;
    case 7: case 11: case 13: return 8;
    default: return 4;
    }
}

static int parse_onnx_tensor(FILE *fp, long end_pos, char *name, size_t ncap,
                             uint64_t *bytes_out)
{
    uint64_t nelem = 1, dt = 1, raw_bytes = 0;
    int has_dim = 0;
    name[0] = '\0';
    while (ftell(fp) < end_pos) {
        uint64_t tag = 0, val = 0;
        uint32_t fn, wt;
        if (pb_varint(fp, &tag) != 0) return -1;
        fn = (uint32_t)(tag >> 3);
        wt = (uint32_t)(tag & 7u);
        if (fn == 1 && wt == 0) {
            if (pb_varint(fp, &val) != 0) return -1;
            nelem *= val;
            has_dim = 1;
        } else if (fn == 1 && wt == 2) {
            long pend;
            if (pb_varint(fp, &val) != 0) return -1;
            pend = ftell(fp) + (long)val;
            while (ftell(fp) < pend) {
                uint64_t d = 1;
                if (pb_varint(fp, &d) != 0) return -1;
                nelem *= d;
                has_dim = 1;
            }
        } else if (fn == 2 && wt == 0) {
            if (pb_varint(fp, &dt) != 0) return -1;
        } else if (fn == 8 && wt == 2) {
            size_t keep;
            if (pb_varint(fp, &val) != 0) return -1;
            keep = (val < ncap - 1) ? (size_t)val : ncap - 1;
            if (keep > 0 && fread(name, 1, keep, fp) != keep) return -1;
            name[keep] = '\0';
            if (val > keep && fseek(fp, (long)(val - keep), SEEK_CUR) != 0) return -1;
        } else if (fn == 9 && wt == 2) {
            if (pb_varint(fp, &raw_bytes) != 0) return -1;
            if (fseek(fp, (long)raw_bytes, SEEK_CUR) != 0) return -1;
        } else {
            if (pb_skip(fp, wt) != 0) return -1;
        }
    }
    *bytes_out = raw_bytes ? raw_bytes : (has_dim ? nelem * onnx_dtype_bytes(dt) : 0ULL);
    return 0;
}

static int plan_onnx(FILE *fp, uint64_t vram_budget, gm_gguf_plan_t *out)
{
    uint64_t layer_bytes[MAX_LAYERS];
    uint64_t non_layer_bytes = 0, total_bytes = 0;
    uint32_t n_layers = 0;
    long file_sz = 0;

    memset(layer_bytes, 0, sizeof layer_bytes);
    if (fseek(fp, 0, SEEK_END) != 0) return -1;
    file_sz = ftell(fp);
    if (file_sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) return -1;

    while (ftell(fp) < file_sz) {
        uint64_t tag = 0, glen = 0;
        uint32_t fn, wt;
        if (pb_varint(fp, &tag) != 0) return -1;
        fn = (uint32_t)(tag >> 3);
        wt = (uint32_t)(tag & 7u);
        if (fn == 7 && wt == 2) {
            long gend;
            if (pb_varint(fp, &glen) != 0) return -1;
            gend = ftell(fp) + (long)glen;
            while (ftell(fp) < gend) {
                uint64_t gtag = 0, tlen = 0;
                uint32_t gfn, gwt;
                if (pb_varint(fp, &gtag) != 0) return -1;
                gfn = (uint32_t)(gtag >> 3);
                gwt = (uint32_t)(gtag & 7u);
                if (gfn == 5 && gwt == 2) {
                    char tname[128];
                    uint64_t tbytes = 0;
                    int lidx;
                    if (pb_varint(fp, &tlen) != 0) return -1;
                    if (parse_onnx_tensor(fp, ftell(fp) + (long)tlen,
                                          tname, sizeof tname, &tbytes) != 0)
                        return -1;
                    total_bytes += tbytes;
                    lidx = parse_layer_idx(tname);
                    if (lidx >= 0) {
                        layer_bytes[lidx] += tbytes;
                        if ((uint32_t)lidx + 1u > n_layers)
                            n_layers = (uint32_t)lidx + 1u;
                    } else {
                        non_layer_bytes += tbytes;
                    }
                } else {
                    if (pb_skip(fp, gwt) != 0) return -1;
                }
            }
            break;
        } else {
            if (pb_skip(fp, wt) != 0) return -1;
        }
    }

    if (total_bytes == 0) return -1;
    if (n_layers == 0) {
        n_layers = 1;
        layer_bytes[0] = total_bytes;
        non_layer_bytes = 0;
    }
    plan_budget(n_layers, layer_bytes, non_layer_bytes, total_bytes, 0ULL,
                vram_budget, out);
    return 0;
}

int gguf_plan_from_file(const char *path, uint64_t vram_budget,
                        uint32_t n_ctx, gm_kv_type_t ctk, gm_kv_type_t ctv,
                        gm_gguf_plan_t *out)
{
    FILE *fp;
    int rc;

    if (!path || !*path || !out) return -1;
    memset(out, 0, sizeof *out);

    fp = fopen(path, "rb");
    if (!fp) return -1;

    if (ends_with_ci(path, ".safetensors"))
        rc = plan_safetensors(fp, vram_budget, out);
    else if (ends_with_ci(path, ".onnx"))
        rc = plan_onnx(fp, vram_budget, out);
    else
        rc = plan_gguf(fp, vram_budget, n_ctx, ctk, ctv, out);

    fclose(fp);
    return rc;
}

static gm_kv_type_t parse_kv_type(const char *s)
{
    if (!s || !*s) return GM_KV_F16;
    if (strcmp(s, "q8_0") == 0) return GM_KV_Q8_0;
    if (strcmp(s, "q4_0") == 0) return GM_KV_Q4_0;
    if (strcmp(s, "f32") == 0)  return GM_KV_F32;
    return GM_KV_F16;
}

static int extract_flag_val(const char *args, const char *flag, char *out, size_t cap)
{
    const char *p = args;
    size_t fl = strlen(flag);
    if (!args || !flag || !out || cap == 0) return -1;
    while ((p = strstr(p, flag)) != NULL) {
        if ((p == args || isspace((unsigned char)p[-1])) &&
            (p[fl] == '\0' || isspace((unsigned char)p[fl]) || p[fl] == '=')) {
            const char *v = p + fl;
            if (*v == '=') v++;
            else while (*v && isspace((unsigned char)*v)) v++;
            if (!*v) return -1;
            if (*v == '"') {
                size_t i = 0;
                v++;
                while (*v && *v != '"' && i + 1 < cap) out[i++] = *v++;
                out[i] = '\0';
            } else {
                size_t i = 0;
                while (*v && !isspace((unsigned char)*v) && i + 1 < cap) out[i++] = *v++;
                out[i] = '\0';
            }
            return 0;
        }
        p += fl;
    }
    return -1;
}

int gguf_plan_from_args(const char *args, uint64_t vram_budget,
                        gm_gguf_plan_t *out)
{
    char mpath[512] = {0}, cbuf[32] = {0}, kbuf[32] = {0}, vbuf[32] = {0};
    uint32_t n_ctx = 4096u;
    gm_kv_type_t ctk = GM_KV_F16, ctv = GM_KV_F16;
    if (extract_flag_val(args, "-m", mpath, sizeof mpath) != 0 &&
        extract_flag_val(args, "--model", mpath, sizeof mpath) != 0 &&
        extract_flag_val(args, "--model-path", mpath, sizeof mpath) != 0 &&
        extract_flag_val(args, "--onnx", mpath, sizeof mpath) != 0)
        return -1;
    if (extract_flag_val(args, "-c", cbuf, sizeof cbuf) == 0 ||
        extract_flag_val(args, "--ctx-size", cbuf, sizeof cbuf) == 0) {
        unsigned long c = strtoul(cbuf, NULL, 10);
        if (c > 0) n_ctx = (uint32_t)c;
    }
    if (extract_flag_val(args, "-ctk", kbuf, sizeof kbuf) == 0 ||
        extract_flag_val(args, "--cache-type-k", kbuf, sizeof kbuf) == 0)
        ctk = parse_kv_type(kbuf);
    if (extract_flag_val(args, "-ctv", vbuf, sizeof vbuf) == 0 ||
        extract_flag_val(args, "--cache-type-v", vbuf, sizeof vbuf) == 0)
        ctv = parse_kv_type(vbuf);
    return gguf_plan_from_file(mpath, vram_budget, n_ctx, ctk, ctv, out);
}
