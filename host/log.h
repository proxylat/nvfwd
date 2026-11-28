#ifndef GM_LOG_H
#define GM_LOG_H

#include <stdarg.h>
#include <stdint.h>

enum gm_log_lvl {
    LOG_ERR = 0,
    LOG_INFO = 1,
    LOG_VERBOSE = 2,
    LOG_DEBUG = 3
};

typedef struct {
    const char *version;
    const char *bindip;
    unsigned port;
    int cu_avail;
    const char *dev_name;
    uint64_t vram_total;
    uint64_t vram_free;
    int cuda_ver;
} gm_banner_t;

int log_set_def(const char *s);
void log_init(int argc, char **argv);
void log_fini(void);
int log_level(void);
const char *log_level_name(int lvl);
void log_msg(int lvl, const char *fmt, ...);
void log_vmsg(int lvl, const char *fmt, va_list ap);
char *log_ring_snap(uint32_t *len_out);
void log_banner(const gm_banner_t *b);
void log_op_done(uint32_t cid, const char *name, uint32_t op, int32_t st,
                 double ms);
void log_stats(void);
void log_procs(void);

#endif
