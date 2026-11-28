/* Row-major wire GEMM -> column-major cublasSgemm call shape. */
#ifndef GM_GEMM_PLAN_H
#define GM_GEMM_PLAN_H

#include <stdint.h>
#include "../proto/nvfwd.h"

/* cublas op codes; avoids requiring cublas_v2.h at build time. */
#define GM_OP_N 0
#define GM_OP_T 1

typedef struct {
    int op_first, op_second;   /* cublas ops in call order */
    int m, n, k;               /* cublas dims */
    int ld_first, ld_second, ld_out;
    int first_is_b;            /* 1: call(B, A); 0: call(A, B) */
    int bias_first_is_bias;    /* bias gemm: A operand is bias (1) or ones (0) */
    int bm, bn, bld_first, bld_second;
} gm_gemm_plan_t;

/* Returns 0 on a representable request, -1 otherwise. Pure: no I/O. */
static int gm_gemm_plan(const gm_req_gemm_t *q, gm_gemm_plan_t *p)
{
    if (!q || !p) return -1;
    if (q->m == 0 || q->n == 0 || q->k == 0) return -1;
    if (q->trans_a < 0 || q->trans_a > 1) return -1;
    if (q->trans_b < 0 || q->trans_b > 1) return -1;
    if (q->out_row > 1) return -1;
    if (q->lda <= 0 || q->ldb <= 0 || q->ldd <= 0) return -1;
    if (q->m > 0x100000u || q->n > 0x100000u || q->k > 0x100000u) return -1;
    if (q->lda > 0x40000000 || q->ldb > 0x40000000 ||
        q->ldd > 0x40000000) return -1;

    if (q->out_row) {
        /* D row-major MxN is D^T (N x M) column-major: B^T * A^T.
         * wire trans=0: stored row-major, col-major view is already the
         * transpose, so op N; trans=1 needs op T. */
        p->op_first = q->trans_b ? GM_OP_T : GM_OP_N;
        p->op_second = q->trans_a ? GM_OP_T : GM_OP_N;
        p->m = (int)q->n;
        p->n = (int)q->m;
        p->k = (int)q->k;
        p->ld_first = (int)q->ldb;
        p->ld_second = (int)q->lda;
        p->first_is_b = 1;
        /* D^T += ones(N x 1) * bias(1 x M) */
        p->bias_first_is_bias = 0;
        p->bm = (int)q->n;
        p->bn = (int)q->m;
        p->bld_first = (int)q->n;
        p->bld_second = 1;
    } else {
        /* D col-major MxN: op(A) * op(B); a stored row-major logical
         * matrix is the transpose of its col-major view. */
        p->op_first = q->trans_a ? GM_OP_N : GM_OP_T;
        p->op_second = q->trans_b ? GM_OP_N : GM_OP_T;
        p->m = (int)q->m;
        p->n = (int)q->n;
        p->k = (int)q->k;
        p->ld_first = (int)q->lda;
        p->ld_second = (int)q->ldb;
        p->first_is_b = 0;
        /* D += bias(M x 1) * ones(1 x N) */
        p->bias_first_is_bias = 1;
        p->bm = (int)q->m;
        p->bn = (int)q->n;
        p->bld_first = (int)q->m;
        p->bld_second = 1;
    }
    p->ld_out = (int)q->ldd;
    return 0;
}

#endif
