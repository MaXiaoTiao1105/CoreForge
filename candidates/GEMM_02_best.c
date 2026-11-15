#define CF_PACK_ALIGN_BYTES 32
#define CF_PACK_ALIGN_BYTES 32
#define CF_SVE_FIXED_DIM 256
#define CF_SVE_KC 256
#define CF_SVE_MR 6
#define CF_SVE_NR_VECTORS 4

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

#define INLINE static inline __attribute__((always_inline))

#define ACC4(ax, x0, x1, x2, x3)                                      \
  do {                                                                  \
    (x0) = svmla_f32_x(pg, (x0), (ax), b0);                             \
    (x1) = svmla_f32_x(pg, (x1), (ax), b1);                             \
    (x2) = svmla_f32_x(pg, (x2), (ax), b2);                             \
    (x3) = svmla_f32_x(pg, (x3), (ax), b3);                             \
  } while (0)

INLINE void kernel_mr6(const float *a0, const float *a1,
                       const float *a2, const float *a3,
                       const float *a4, const float *a5,
                       const float *packed, float *c0, float *c1,
                       float *c2, float *c3, float *c4, float *c5) {
  const svbool_t pg = svptrue_b32();
  const svfloat32_t zero = svdup_f32(0.0f);
  svfloat32_t c00 = zero, c01 = zero, c02 = zero, c03 = zero;
  svfloat32_t c10 = zero, c11 = zero, c12 = zero, c13 = zero;
  svfloat32_t c20 = zero, c21 = zero, c22 = zero, c23 = zero;
  svfloat32_t c30 = zero, c31 = zero, c32 = zero, c33 = zero;
  svfloat32_t c40 = zero, c41 = zero, c42 = zero, c43 = zero;
  svfloat32_t c50 = zero, c51 = zero, c52 = zero, c53 = zero;

  for (int k = 0; k < CF_SVE_KC; ++k) {
    const float *bp = packed + (size_t)k * 32u;
    const svfloat32_t b0 = svld1_f32(pg, bp + 0u);
    const svfloat32_t b1 = svld1_f32(pg, bp + 8u);
    const svfloat32_t b2 = svld1_f32(pg, bp + 16u);
    const svfloat32_t b3 = svld1_f32(pg, bp + 24u);
    svfloat32_t ax;

    ax = svdup_f32(a0[k]);
    ACC4(ax, c00, c01, c02, c03);
    ax = svdup_f32(a1[k]);
    ACC4(ax, c10, c11, c12, c13);
    ax = svdup_f32(a2[k]);
    ACC4(ax, c20, c21, c22, c23);
    ax = svdup_f32(a3[k]);
    ACC4(ax, c30, c31, c32, c33);
    ax = svdup_f32(a4[k]);
    ACC4(ax, c40, c41, c42, c43);
    ax = svdup_f32(a5[k]);
    ACC4(ax, c50, c51, c52, c53);
  }

  svst1_f32(pg, c0 + 0u, c00);
  svst1_f32(pg, c0 + 8u, c01);
  svst1_f32(pg, c0 + 16u, c02);
  svst1_f32(pg, c0 + 24u, c03);
  svst1_f32(pg, c1 + 0u, c10);
  svst1_f32(pg, c1 + 8u, c11);
  svst1_f32(pg, c1 + 16u, c12);
  svst1_f32(pg, c1 + 24u, c13);
  svst1_f32(pg, c2 + 0u, c20);
  svst1_f32(pg, c2 + 8u, c21);
  svst1_f32(pg, c2 + 16u, c22);
  svst1_f32(pg, c2 + 24u, c23);
  svst1_f32(pg, c3 + 0u, c30);
  svst1_f32(pg, c3 + 8u, c31);
  svst1_f32(pg, c3 + 16u, c32);
  svst1_f32(pg, c3 + 24u, c33);
  svst1_f32(pg, c4 + 0u, c40);
  svst1_f32(pg, c4 + 8u, c41);
  svst1_f32(pg, c4 + 16u, c42);
  svst1_f32(pg, c4 + 24u, c43);
  svst1_f32(pg, c5 + 0u, c50);
  svst1_f32(pg, c5 + 8u, c51);
  svst1_f32(pg, c5 + 16u, c52);
  svst1_f32(pg, c5 + 24u, c53);
}

INLINE void kernel_mr4(const float *a0, const float *a1,
                       const float *a2, const float *a3,
                       const float *packed, float *c0, float *c1,
                       float *c2, float *c3) {
  const svbool_t pg = svptrue_b32();
  const svfloat32_t zero = svdup_f32(0.0f);
  svfloat32_t c00 = zero, c01 = zero, c02 = zero, c03 = zero;
  svfloat32_t c10 = zero, c11 = zero, c12 = zero, c13 = zero;
  svfloat32_t c20 = zero, c21 = zero, c22 = zero, c23 = zero;
  svfloat32_t c30 = zero, c31 = zero, c32 = zero, c33 = zero;

  for (int k = 0; k < CF_SVE_KC; ++k) {
    const float *bp = packed + (size_t)k * 32u;
    const svfloat32_t b0 = svld1_f32(pg, bp + 0u);
    const svfloat32_t b1 = svld1_f32(pg, bp + 8u);
    const svfloat32_t b2 = svld1_f32(pg, bp + 16u);
    const svfloat32_t b3 = svld1_f32(pg, bp + 24u);
    svfloat32_t ax;

    ax = svdup_f32(a0[k]);
    ACC4(ax, c00, c01, c02, c03);
    ax = svdup_f32(a1[k]);
    ACC4(ax, c10, c11, c12, c13);
    ax = svdup_f32(a2[k]);
    ACC4(ax, c20, c21, c22, c23);
    ax = svdup_f32(a3[k]);
    ACC4(ax, c30, c31, c32, c33);
  }

  svst1_f32(pg, c0 + 0u, c00);
  svst1_f32(pg, c0 + 8u, c01);
  svst1_f32(pg, c0 + 16u, c02);
  svst1_f32(pg, c0 + 24u, c03);
  svst1_f32(pg, c1 + 0u, c10);
  svst1_f32(pg, c1 + 8u, c11);
  svst1_f32(pg, c1 + 16u, c12);
  svst1_f32(pg, c1 + 24u, c13);
  svst1_f32(pg, c2 + 0u, c20);
  svst1_f32(pg, c2 + 8u, c21);
  svst1_f32(pg, c2 + 16u, c22);
  svst1_f32(pg, c2 + 24u, c23);
  svst1_f32(pg, c3 + 0u, c30);
  svst1_f32(pg, c3 + 8u, c31);
  svst1_f32(pg, c3 + 16u, c32);
  svst1_f32(pg, c3 + 24u, c33);
}

#undef ACC4

static void scalar_gemm(const float *A, const float *B, float *C,
                        int M, int N, int K) {
  if (M <= 0 || N <= 0) return;

  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += A[(size_t)i * (size_t)K + (size_t)k] *
               B[(size_t)k * (size_t)N + (size_t)j];
      }
      C[(size_t)i * (size_t)N + (size_t)j] = acc;
    }
  }
}

static void packed_square_256(const float *A, const float *B, float *C) {
  _Alignas(CF_PACK_ALIGN_BYTES)
  float packed[CF_SVE_KC * 32u];

  for (int jc = 0; jc < CF_SVE_FIXED_DIM; jc += 32) {
    for (int k = 0; k < CF_SVE_KC; ++k) {
      memcpy(packed + (size_t)k * 32u,
             B + (size_t)k * CF_SVE_FIXED_DIM + (size_t)jc,
             32u * sizeof(float));
    }

    int ib = 0;
    for (; ib + 5 < CF_SVE_FIXED_DIM; ib += 6) {
      const float *a0 = A + (size_t)(ib + 0) * CF_SVE_FIXED_DIM;
      const float *a1 = A + (size_t)(ib + 1) * CF_SVE_FIXED_DIM;
      const float *a2 = A + (size_t)(ib + 2) * CF_SVE_FIXED_DIM;
      const float *a3 = A + (size_t)(ib + 3) * CF_SVE_FIXED_DIM;
      const float *a4 = A + (size_t)(ib + 4) * CF_SVE_FIXED_DIM;
      const float *a5 = A + (size_t)(ib + 5) * CF_SVE_FIXED_DIM;
      float *c0 = C + (size_t)(ib + 0) * CF_SVE_FIXED_DIM + (size_t)jc;
      float *c1 = C + (size_t)(ib + 1) * CF_SVE_FIXED_DIM + (size_t)jc;
      float *c2 = C + (size_t)(ib + 2) * CF_SVE_FIXED_DIM + (size_t)jc;
      float *c3 = C + (size_t)(ib + 3) * CF_SVE_FIXED_DIM + (size_t)jc;
      float *c4 = C + (size_t)(ib + 4) * CF_SVE_FIXED_DIM + (size_t)jc;
      float *c5 = C + (size_t)(ib + 5) * CF_SVE_FIXED_DIM + (size_t)jc;

      kernel_mr6(a0, a1, a2, a3, a4, a5, packed,
                 c0, c1, c2, c3, c4, c5);
    }

    {
      const float *a0 = A + (size_t)(ib + 0) * CF_SVE_FIXED_DIM;
      const float *a1 = A + (size_t)(ib + 1) * CF_SVE_FIXED_DIM;
      const float *a2 = A + (size_t)(ib + 2) * CF_SVE_FIXED_DIM;
      const float *a3 = A + (size_t)(ib + 3) * CF_SVE_FIXED_DIM;
      float *c0 = C + (size_t)(ib + 0) * CF_SVE_FIXED_DIM + (size_t)jc;
      float *c1 = C + (size_t)(ib + 1) * CF_SVE_FIXED_DIM + (size_t)jc;
      float *c2 = C + (size_t)(ib + 2) * CF_SVE_FIXED_DIM + (size_t)jc;
      float *c3 = C + (size_t)(ib + 3) * CF_SVE_FIXED_DIM + (size_t)jc;

      kernel_mr4(a0, a1, a2, a3, packed, c0, c1, c2, c3);
    }
  }
}

void gemm_f32(const float *A, const float *B, float *C,
              int M, int N, int K) {
  if (M <= 0 || N <= 0) return;

  if (K <= 0) {
    memset(C, 0, (size_t)M * (size_t)N * sizeof(float));
    return;
  }

  if (M == CF_SVE_FIXED_DIM && N == CF_SVE_FIXED_DIM &&
      K == CF_SVE_FIXED_DIM && svcntw() == 8u) {
    packed_square_256(A, B, C);
    return;
  }

  scalar_gemm(A, B, C, M, N, K);
}

#else

static void scalar_gemm(const float *A, const float *B, float *C,
                        int M, int N, int K) {
  if (M <= 0 || N <= 0) return;

  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += A[(size_t)i * (size_t)K + (size_t)k] *
               B[(size_t)k * (size_t)N + (size_t)j];
      }
      C[(size_t)i * (size_t)N + (size_t)j] = acc;
    }
  }
}

void gemm_f32(const float *A, const float *B, float *C,
              int M, int N, int K) {
  if (M <= 0 || N <= 0) return;

  if (K <= 0) {
    memset(C, 0, (size_t)M * (size_t)N * sizeof(float));
    return;
  }

  scalar_gemm(A, B, C, M, N, K);
}

#endif
