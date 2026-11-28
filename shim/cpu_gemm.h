/* Portable f32 GEMM core: C = alpha*A*B + beta*C, row-major C.
 * No OS calls; unit-testable on Linux. AVX2+FMA kernel selected at
 * runtime via gm_has_fma(); scalar fallback otherwise.
 * Strides are in floats. Bp is a packed KxN row-major copy of B. */
#ifndef GM_CPU_GEMM_H
#define GM_CPU_GEMM_H

#include <string.h>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

typedef struct { const float *p; int rs, cs; } gm_rmat;

static int gm_has_fma(void) {
    static int v = -1;
    if (v >= 0) return v;
    v = 0;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    {
        unsigned a, b, c1, d;
        if (__get_cpuid(1, &a, &b, &c1, &d) && (c1 & (1u << 28))) {
            unsigned e, f, g, h;
            if ((c1 & (1u << 12)) &&
                __get_cpuid_count(7, 0, &e, &f, &g, &h) && (f & (1u << 5)))
                v = 1;
        }
    }
#endif
    return v;
}

/* Pack B (KxN, arbitrary strides) into contiguous row-major Bp. */
static void gm_pack_b(int K, int N, gm_rmat B, float *Bp) {
    int k, j;
    for (k = 0; k < K; k++) {
        const float *br = B.p + (long)k * B.rs;
        float *dr = Bp + (long)k * N;
        if (B.cs == 1) {
            memcpy(dr, br, (size_t)N * sizeof(float));
        } else {
            for (j = 0; j < N; j++) dr[j] = br[(long)j * B.cs];
        }
    }
}

/* Scalar fallback (also the edge-row path shape). */
static void gm_kernel_ref(int N, int K, gm_rmat A, const float *Bp,
                          float *C, int ldc, float alpha, float beta,
                          int r0, int r1) {
    int i, j, k;
    int b0 = (beta == 0.0f);
    for (i = r0; i < r1; i++) {
        float *row = C + (long)i * ldc;
        const float *ar = A.p + (long)i * A.rs;
        for (j = 0; j < N; j++)
            row[j] = b0 ? 0.0f : beta * row[j];
        for (k = 0; k < K; k++) {
            float a = alpha * ar[(long)k * A.cs];
            const float *br = Bp + (long)k * N;
            for (j = 0; j < N; j++) row[j] += a * br[j];
        }
    }
}

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif
#include <immintrin.h>

/* Tiled FMA kernel: 4 rows x 64 cols in registers, k-blocked. Rows
 * [r0,r1) only (thread partition). C must be row-contiguous. */
static void gm_kernel_fma(int N, int K, gm_rmat A, const float *Bp,
                          float *C, int ldc, float alpha, float beta,
                          int r0, int r1) {
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 vb = _mm256_set1_ps(beta);
    const int b0 = (beta == 0.0f), a1 = (alpha == 1.0f);
    int i0, j0, k0, k, m, t;
    for (i0 = r0; i0 + 4 <= r1; i0 += 4) {
        for (j0 = 0; j0 + 64 <= N; j0 += 64) {
            __m256 c[4][8];
            for (m = 0; m < 4; m++)
                for (t = 0; t < 8; t++) c[m][t] = _mm256_setzero_ps();
            for (k0 = 0; k0 < K; k0 += 256) {
                int ke = k0 + 256 < K ? k0 + 256 : K;
                for (k = k0; k < ke; k++) {
                    const float *br = Bp + (long)k * N + j0;
                    __m256 b[8];
                    for (t = 0; t < 8; t++)
                        b[t] = _mm256_loadu_ps(br + t * 8);
                    for (m = 0; m < 4; m++) {
                        float av = A.p[(long)(i0 + m) * A.rs +
                                       (long)k * A.cs];
                        __m256 a = _mm256_set1_ps(av);
                        for (t = 0; t < 8; t++)
                            c[m][t] = _mm256_fmadd_ps(a, b[t], c[m][t]);
                    }
                }
            }
            for (m = 0; m < 4; m++) {
                float *row = C + (long)(i0 + m) * ldc + j0;
                for (t = 0; t < 8; t++) {
                    __m256 o = _mm256_loadu_ps(row + t * 8);
                    __m256 r = a1 ? c[m][t] : _mm256_mul_ps(va, c[m][t]);
                    if (!b0) r = _mm256_fmadd_ps(vb, o, r);
                    _mm256_storeu_ps(row + t * 8, r);
                }
            }
        }
        for (; j0 + 8 <= N; j0 += 8) {
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            for (k = 0; k < K; k++) {
                __m256 b = _mm256_loadu_ps(Bp + (long)k * N + j0);
                c0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(
                        A.p[(long)(i0 + 0) * A.rs + (long)k * A.cs]),
                    b, c0);
                c1 = _mm256_fmadd_ps(
                    _mm256_set1_ps(
                        A.p[(long)(i0 + 1) * A.rs + (long)k * A.cs]),
                    b, c1);
                c2 = _mm256_fmadd_ps(
                    _mm256_set1_ps(
                        A.p[(long)(i0 + 2) * A.rs + (long)k * A.cs]),
                    b, c2);
                c3 = _mm256_fmadd_ps(
                    _mm256_set1_ps(
                        A.p[(long)(i0 + 3) * A.rs + (long)k * A.cs]),
                    b, c3);
            }
            {
                float *r0p = C + (long)(i0 + 0) * ldc + j0;
                float *r1p = C + (long)(i0 + 1) * ldc + j0;
                float *r2p = C + (long)(i0 + 2) * ldc + j0;
                float *r3p = C + (long)(i0 + 3) * ldc + j0;
                __m256 o0 = _mm256_loadu_ps(r0p);
                __m256 o1 = _mm256_loadu_ps(r1p);
                __m256 o2 = _mm256_loadu_ps(r2p);
                __m256 o3 = _mm256_loadu_ps(r3p);
                __m256 s0 = a1 ? c0 : _mm256_mul_ps(va, c0);
                __m256 s1 = a1 ? c1 : _mm256_mul_ps(va, c1);
                __m256 s2 = a1 ? c2 : _mm256_mul_ps(va, c2);
                __m256 s3 = a1 ? c3 : _mm256_mul_ps(va, c3);
                if (!b0) {
                    s0 = _mm256_fmadd_ps(vb, o0, s0);
                    s1 = _mm256_fmadd_ps(vb, o1, s1);
                    s2 = _mm256_fmadd_ps(vb, o2, s2);
                    s3 = _mm256_fmadd_ps(vb, o3, s3);
                }
                _mm256_storeu_ps(r0p, s0);
                _mm256_storeu_ps(r1p, s1);
                _mm256_storeu_ps(r2p, s2);
                _mm256_storeu_ps(r3p, s3);
            }
        }
        for (; j0 < N; j0++) {
            for (m = 0; m < 4; m++) {
                float s = b0 ? 0.0f : beta * C[(long)(i0 + m) * ldc + j0];
                const float *ar = A.p + (long)(i0 + m) * A.rs;
                for (k = 0; k < K; k++)
                    s += alpha * ar[(long)k * A.cs] *
                         Bp[(long)k * N + j0];
                C[(long)(i0 + m) * ldc + j0] = s;
            }
        }
    }
    if (i0 < r1)
        gm_kernel_ref(N, K, A, Bp, C, ldc, alpha, beta, i0, r1);
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif
