#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifndef CF_BLOCK_K
#define CF_BLOCK_K 128
#endif
#ifndef CF_BLOCK_M
#define CF_BLOCK_M 8
#endif
#ifndef CF_BLOCK_N
#define CF_BLOCK_N 256
#endif
#ifndef CF_M1_BLOCK_N
#define CF_M1_BLOCK_N 512
#endif

#if CF_BLOCK_K < 1
#error CF_BLOCK_K_must_be_positive
#endif
#if CF_BLOCK_M < 1 || CF_BLOCK_M > 8
#error CF_BLOCK_M_must_be_between_1_and_8
#endif
#if CF_BLOCK_N < 1
#error CF_BLOCK_N_must_be_positive
#endif
#if CF_M1_BLOCK_N < 1
#error CF_M1_BLOCK_N_must_be_positive
#endif

static void zero_matrix(float *C, int M, int N) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            C[(size_t)i * (size_t)N + (size_t)j] = 0.0f;
        }
    }
}

static void gemm_scalar(const float *A, const float *B, float *C,
                        int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[(size_t)i * (size_t)K + (size_t)k] *
                       B[(size_t)k * (size_t)N + (size_t)j];
            }
            C[(size_t)i * (size_t)N + (size_t)j] = sum;
        }
    }
}

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

static void gemm_m1_sve(const float *A, const float *B, float *C,
                        int N, int K) {
    const int vl = (int)svcntw();
    for (int jb = 0; jb < N; jb += CF_M1_BLOCK_N) {
        const int jend = (N - jb < CF_M1_BLOCK_N) ? N : jb + CF_M1_BLOCK_N;
        for (int j = jb; j < jend; j += vl) {
            const svbool_t pg = svwhilelt_b32((uint64_t)j, (uint64_t)jend);
            svfloat32_t acc = svdup_f32(0.0f);
            for (int k = 0; k < K; ++k) {
                const svfloat32_t bv = svld1_f32(
                    pg, B + (size_t)k * (size_t)N + (size_t)j);
                acc = svmla_f32(acc, svdup_f32(A[(size_t)k]), bv);
            }
            svst1_f32(pg, C + (size_t)j, acc);
        }
    }
}

static void gemm_blocked_sve(const float *A, const float *B, float *C,
                             int M, int N, int K) {
    const size_t panel_capacity =
        (size_t)CF_BLOCK_K * (size_t)CF_BLOCK_N;
    float *panel = (float *)malloc(panel_capacity * sizeof(float));
    if (panel == NULL) {
        gemm_scalar(A, B, C, M, N, K);
        return;
    }

    zero_matrix(C, M, N);
    const int vl = (int)svcntw();

    for (int kb = 0; kb < K; kb += CF_BLOCK_K) {
        const int kend = (K - kb < CF_BLOCK_K) ? K : kb + CF_BLOCK_K;
        const int klen = kend - kb;

        for (int jb = 0; jb < N; jb += CF_BLOCK_N) {
            const int jend = (N - jb < CF_BLOCK_N) ? N : jb + CF_BLOCK_N;
            const int nlen = jend - jb;

            for (int kk = 0; kk < klen; ++kk) {
                const size_t src_base =
                    (size_t)(kb + kk) * (size_t)N + (size_t)jb;
                const size_t dst_base = (size_t)kk * (size_t)nlen;
                for (int jj = 0; jj < nlen; ++jj) {
                    panel[dst_base + (size_t)jj] = B[src_base + (size_t)jj];
                }
            }

            for (int ib = 0; ib < M; ib += CF_BLOCK_M) {
                const int iend = (M - ib < CF_BLOCK_M) ? M : ib + CF_BLOCK_M;
                const int rows = iend - ib;

                for (int j = jb; j < jend; j += vl) {
                    const svbool_t pg =
                        svwhilelt_b32((uint64_t)j, (uint64_t)jend);
                    const int panel_j = j - jb;

                    svfloat32_t acc0 = svdup_f32(0.0f);
                    svfloat32_t acc1 = svdup_f32(0.0f);
                    svfloat32_t acc2 = svdup_f32(0.0f);
                    svfloat32_t acc3 = svdup_f32(0.0f);
                    svfloat32_t acc4 = svdup_f32(0.0f);
                    svfloat32_t acc5 = svdup_f32(0.0f);
                    svfloat32_t acc6 = svdup_f32(0.0f);
                    svfloat32_t acc7 = svdup_f32(0.0f);

                    if (rows > 0) {
                        acc0 = svld1_f32(pg, C + (size_t)ib * (size_t)N + (size_t)j);
                    }
                    if (rows > 1) {
                        acc1 = svld1_f32(pg, C + (size_t)(ib + 1) * (size_t)N + (size_t)j);
                    }
                    if (rows > 2) {
                        acc2 = svld1_f32(pg, C + (size_t)(ib + 2) * (size_t)N + (size_t)j);
                    }
                    if (rows > 3) {
                        acc3 = svld1_f32(pg, C + (size_t)(ib + 3) * (size_t)N + (size_t)j);
                    }
                    if (rows > 4) {
                        acc4 = svld1_f32(pg, C + (size_t)(ib + 4) * (size_t)N + (size_t)j);
                    }
                    if (rows > 5) {
                        acc5 = svld1_f32(pg, C + (size_t)(ib + 5) * (size_t)N + (size_t)j);
                    }
                    if (rows > 6) {
                        acc6 = svld1_f32(pg, C + (size_t)(ib + 6) * (size_t)N + (size_t)j);
                    }
                    if (rows > 7) {
                        acc7 = svld1_f32(pg, C + (size_t)(ib + 7) * (size_t)N + (size_t)j);
                    }

                    for (int kk = 0; kk < klen; ++kk) {
                        const svfloat32_t bv = svld1_f32(
                            pg, panel + (size_t)kk * (size_t)nlen + (size_t)panel_j);
                        if (rows > 0) {
                            acc0 = svmla_f32(acc0,
                                svdup_f32(A[(size_t)ib * (size_t)K + (size_t)(kb + kk)]), bv);
                        }
                        if (rows > 1) {
                            acc1 = svmla_f32(acc1,
                                svdup_f32(A[(size_t)(ib + 1) * (size_t)K + (size_t)(kb + kk)]), bv);
                        }
                        if (rows > 2) {
                            acc2 = svmla_f32(acc2,
                                svdup_f32(A[(size_t)(ib + 2) * (size_t)K + (size_t)(kb + kk)]), bv);
                        }
                        if (rows > 3) {
                            acc3 = svmla_f32(acc3,
                                svdup_f32(A[(size_t)(ib + 3) * (size_t)K + (size_t)(kb + kk)]), bv);
                        }
                        if (rows > 4) {
                            acc4 = svmla_f32(acc4,
                                svdup_f32(A[(size_t)(ib + 4) * (size_t)K + (size_t)(kb + kk)]), bv);
                        }
                        if (rows > 5) {
                            acc5 = svmla_f32(acc5,
                                svdup_f32(A[(size_t)(ib + 5) * (size_t)K + (size_t)(kb + kk)]), bv);
                        }
                        if (rows > 6) {
                            acc6 = svmla_f32(acc6,
                                svdup_f32(A[(size_t)(ib + 6) * (size_t)K + (size_t)(kb + kk)]), bv);
                        }
                        if (rows > 7) {
                            acc7 = svmla_f32(acc7,
                                svdup_f32(A[(size_t)(ib + 7) * (size_t)K + (size_t)(kb + kk)]), bv);
                        }
                    }

                    if (rows > 0) {
                        svst1_f32(pg, C + (size_t)ib * (size_t)N + (size_t)j, acc0);
                    }
                    if (rows > 1) {
                        svst1_f32(pg, C + (size_t)(ib + 1) * (size_t)N + (size_t)j, acc1);
                    }
                    if (rows > 2) {
                        svst1_f32(pg, C + (size_t)(ib + 2) * (size_t)N + (size_t)j, acc2);
                    }
                    if (rows > 3) {
                        svst1_f32(pg, C + (size_t)(ib + 3) * (size_t)N + (size_t)j, acc3);
                    }
                    if (rows > 4) {
                        svst1_f32(pg, C + (size_t)(ib + 4) * (size_t)N + (size_t)j, acc4);
                    }
                    if (rows > 5) {
                        svst1_f32(pg, C + (size_t)(ib + 5) * (size_t)N + (size_t)j, acc5);
                    }
                    if (rows > 6) {
                        svst1_f32(pg, C + (size_t)(ib + 6) * (size_t)N + (size_t)j, acc6);
                    }
                    if (rows > 7) {
                        svst1_f32(pg, C + (size_t)(ib + 7) * (size_t)N + (size_t)j, acc7);
                    }
                }
            }
        }
    }

    free(panel);
}
#endif

void gemm_f32(const float *A, const float *B, float *C,
              int M, int N, int K) {
    if (M <= 0 || N <= 0) {
        return;
    }
    if (K <= 0) {
        zero_matrix(C, M, N);
        return;
    }

#if defined(__ARM_FEATURE_SVE)
    if (M == 1) {
        gemm_m1_sve(A, B, C, N, K);
    } else {
        gemm_blocked_sve(A, B, C, M, N, K);
    }
#else
    gemm_scalar(A, B, C, M, N, K);
#endif
}
