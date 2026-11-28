/* CPU backend for GM_CPU=1 (no server): identity-mapped device memory,
 * canned device/context/stream calls, and in-process cublas/cublasLt
 * hooks serving matmul on CPU. Included by stubs.cpp for entry gates. */
#ifndef GM_CPU_H
#define GM_CPU_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void *gm_find_blas_mod(int want_lt);
int gm_cap_driver_ver(void);

int gm_cpu_on(void);
int gm_gpu_blas_on(void);
int gm_gpu_d2h(void *d, unsigned long long s, unsigned long long n);
int gm_gpu_h2d(unsigned long long d, const void *s, unsigned long long n);
void gm_cpu_note(void);
void gm_cpu_hooks_try(void);
int gm_cpu_launch_note(void);

int gm_cpu_alloc(unsigned long long *out, size_t n);
int gm_cpu_free(unsigned long long p);
int gm_cpu_h2d(unsigned long long d, const void *s, size_t n);
int gm_cpu_d2h(void *d, unsigned long long s, size_t n);
int gm_cpu_d2d(unsigned long long d, unsigned long long s, size_t n);
int gm_cpu_memset(unsigned long long d, unsigned v, size_t n, int w);
int gm_cpu_meminfo(size_t *fr, size_t *tot);
int gm_cpu_fake(void **p);

int gm_cpu_attr(int *pi, int attr);
int gm_cpu_name(char *n, int len);
unsigned gm_cap_dtypes(void);
int gm_cpu_cc(int *maj, int *min);
int gm_cpu_uuid(void *id);
int gm_cpu_luid(void *id, unsigned *mask);
int gm_cpu_pci(char *id, int len);
int gm_cpu_bypci(int *dev, const char *id);
int gm_cpu_pdev(int *dev);
int gm_cpu_func_attr(int *pi, int attr);
int gm_cpu_prio_range(int *lo, int *hi);
int gm_cpu_prio_get(int *p);
int gm_cpu_evt_ms(float *ms);
int gm_cpu_ptr_attr(void *data, int attr, unsigned long long ptr);
int gm_cpu_pool_get(void *value);
int gm_cpu_apiver(unsigned *v);
int gm_cpu_occ(int *n);
void gm_cpu_trace(const char *fmt, ...);
extern unsigned long long gm_cpu_ctx_fake;

#ifdef __cplusplus
}
#endif

#endif
