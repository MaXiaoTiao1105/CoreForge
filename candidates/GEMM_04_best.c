#define CF_KC 256
#define CF_MC 128
#define CF_MR 4
#define CF_NC 32
#define CF_NR_VECTORS 4
#include <stddef.h>
#include <stdint.h>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

#define CF_MR 4
#define CF_NR_VECTORS 4
#define CF_NC 32
#define CF_MC 128
#define CF_KC 256

#define FIXED_M 1024
#define FIXED_N 256
#define FIXED_K 256
#define FIXED_VL 8
#define FIXED_NPANELS (FIXED_N / CF_NC)
#define FIXED_GROUPS (CF_MC / CF_MR)
#define BP_FLOATS (FIXED_N * FIXED_K)
#define AP_FLOATS (CF_MC * FIXED_K)

/*
 * The confirmed workload is single-threaded. These buffers are deliberately
 * reused to avoid allocation overhead, but every invocation repacks its input.
 */
_Alignas(64) static float packed_b[BP_FLOATS];
_Alignas(64) static float packed_a[AP_FLOATS];

static void pack_b_fixed(const float *B) {
  const svbool_t pg = svptrue_b32();

  for (int jp = 0; jp < FIXED_NPANELS; ++jp) {
    const size_t col = (size_t)jp * CF_NC;
    float *dst_panel = packed_b + (size_t)jp * FIXED_K * CF_NC;

    for (int k = 0; k < FIXED_K; ++k) {
      const float *src = B + (size_t)k * FIXED_N + col;
      float *dst = dst_panel + (size_t)k * CF_NC;
      const svfloat32_t b0 = svld1_f32(pg, src + 0);
      const svfloat32_t b1 = svld1_f32(pg, src + 8);
      const svfloat32_t b2 = svld1_f32(pg, src + 16);
      const svfloat32_t b3 = svld1_f32(pg, src + 24);
      svst1_f32(pg, dst + 0, b0);
      svst1_f32(pg, dst + 8, b1);
      svst1_f32(pg, dst + 16, b2);
      svst1_f32(pg, dst + 24, b3);
    }
  }
}

static void pack_a_panel_fixed(const float *A, int ic) {
  for (int g = 0; g < FIXED_GROUPS; ++g) {
    const int row = ic + g * CF_MR;
    const float *a0 = A + (size_t)(row + 0) * FIXED_K;
    const float *a1 = A + (size_t)(row + 1) * FIXED_K;
    const float *a2 = A + (size_t)(row + 2) * FIXED_K;
    const float *a3 = A + (size_t)(row + 3) * FIXED_K;
    float *dst = packed_a + (size_t)g * FIXED_K * CF_MR;

    for (int k = 0; k < FIXED_K; ++k) {
      dst[0] = a0[k];
      dst[1] = a1[k];
      dst[2] = a2[k];
      dst[3] = a3[k];
      dst += CF_MR;
    }
  }
}

static inline __attribute__((always_inline)) void
kernel_fixed_mr4_nr4v(const float *ap, const float *bp,
                      float *c0, float *c1, float *c2, float *c3) {
  const svbool_t pg = svptrue_b32();
  const svfloat32_t zero = svdup_f32(0.0f);

  svfloat32_t c00 = zero;
  svfloat32_t c01 = zero;
  svfloat32_t c02 = zero;
  svfloat32_t c03 = zero;
  svfloat32_t c10 = zero;
  svfloat32_t c11 = zero;
  svfloat32_t c12 = zero;
  svfloat32_t c13 = zero;
  svfloat32_t c20 = zero;
  svfloat32_t c21 = zero;
  svfloat32_t c22 = zero;
  svfloat32_t c23 = zero;
  svfloat32_t c30 = zero;
  svfloat32_t c31 = zero;
  svfloat32_t c32 = zero;
  svfloat32_t c33 = zero;

  for (int k = 0; k < FIXED_K; ++k) {
    const svfloat32_t b0 = svld1_f32(pg, bp + 0);
    const svfloat32_t b1 = svld1_f32(pg, bp + 8);
    const svfloat32_t b2 = svld1_f32(pg, bp + 16);
    const svfloat32_t b3 = svld1_f32(pg, bp + 24);

    const svfloat32_t a0 = svdup_f32(ap[0]);
    c00 = svmla_f32_x(pg, c00, a0, b0);
    c01 = svmla_f32_x(pg, c01, a0, b1);
    c02 = svmla_f32_x(pg, c02, a0, b2);
    c03 = svmla_f32_x(pg, c03, a0, b3);

    const svfloat32_t a1 = svdup_f32(ap[1]);
    c10 = svmla_f32_x(pg, c10, a1, b0);
    c11 = svmla_f32_x(pg, c11, a1, b1);
    c12 = svmla_f32_x(pg, c12, a1, b2);
    c13 = svmla_f32_x(pg, c13, a1, b3);

    const svfloat32_t a2 = svdup_f32(ap[2]);
    c20 = svmla_f32_x(pg, c20, a2, b0);
    c21 = svmla_f32_x(pg, c21, a2, b1);
    c22 = svmla_f32_x(pg, c22, a2, b2);
    c23 = svmla_f32_x(pg, c23, a2, b3);

    const svfloat32_t a3 = svdup_f32(ap[3]);
    c30 = svmla_f32_x(pg, c30, a3, b0);
    c31 = svmla_f32_x(pg, c31, a3, b1);
    c32 = svmla_f32_x(pg, c32, a3, b2);
    c33 = svmla_f32_x(pg, c33, a3, b3);

    ap += CF_MR;
    bp += CF_NC;
  }

  svst1_f32(pg, c0 + 0, c00);
  svst1_f32(pg, c0 + 8, c01);
  svst1_f32(pg, c0 + 16, c02);
  svst1_f32(pg, c0 + 24, c03);

  svst1_f32(pg, c1 + 0, c10);
  svst1_f32(pg, c1 + 8, c11);
  svst1_f32(pg, c1 + 16, c12);
  svst1_f32(pg, c1 + 24, c13);

  svst1_f32(pg, c2 + 0, c20);
  svst1_f32(pg, c2 + 8, c21);
  svst1_f32(pg, c2 + 16, c22);
  svst1_f32(pg, c2 + 24, c23);

  svst1_f32(pg, c3 + 0, c30);
  svst1_f32(pg, c3 + 8, c31);
  svst1_f32(pg, c3 + 16, c32);
  svst1_f32(pg, c3 + 24, c33);
}

static void gemm_fixed_packed(const float *A, const float *B, float *C) {
  pack_b_fixed(B);

  for (int ic = 0; ic < FIXED_M; ic += CF_MC) {
    pack_a_panel_fixed(A, ic);

    for (int jp = 0; jp < FIXED_NPANELS; ++jp) {
      const size_t col = (size_t)jp * CF_NC;
      const float *bp = packed_b + (size_t)jp * FIXED_K * CF_NC;

      for (int g = 0; g < FIXED_GROUPS; ++g) {
        const int row = ic + g * CF_MR;
        const float *ap = packed_a + (size_t)g * FIXED_K * CF_MR;
        float *c0 = C + (size_t)(row + 0) * FIXED_N + col;
        float *c1 = C + (size_t)(row + 1) * FIXED_N + col;
        float *c2 = C + (size_t)(row + 2) * FIXED_N + col;
        float *c3 = C + (size_t)(row + 3) * FIXED_N + col;
        kernel_fixed_mr4_nr4v(ap, bp, c0, c1, c2, c3);
      }
    }
  }
}

/* Direct row-major SVE fallback for non-specialized dimensions or VL. */
static void gemm_sve_generic(const float *A, const float *B, float *C,
                             int M, int N, int K) {
  if (M <= 0 || N <= 0) return;

  const size_t n = (size_t)N;
  const size_t kdim = (size_t)K;
  const size_t vl = (size_t)svcntw();
  const size_t panel = 4u * vl;
  const svfloat32_t zero = svdup_f32(0.0f);

  for (int i = 0; i < M; i += 4) {
    const int mr = (M - i < 4) ? (M - i) : 4;

    for (size_t j = 0; j < n; j += panel) {
      const size_t rem = n - j;
      const int nr = (int)((rem + vl - 1u) / vl < 4u
                               ? (rem + vl - 1u) / vl
                               : 4u);
      const svbool_t p0 = svwhilelt_b32((uint64_t)j, (uint64_t)n);
      const svbool_t p1 = svwhilelt_b32((uint64_t)(j + vl), (uint64_t)n);
      const svbool_t p2 = svwhilelt_b32((uint64_t)(j + 2u * vl), (uint64_t)n);
      const svbool_t p3 = svwhilelt_b32((uint64_t)(j + 3u * vl), (uint64_t)n);

      svfloat32_t c00 = zero, c01 = zero, c02 = zero, c03 = zero;
      svfloat32_t c10 = zero, c11 = zero, c12 = zero, c13 = zero;
      svfloat32_t c20 = zero, c21 = zero, c22 = zero, c23 = zero;
      svfloat32_t c30 = zero, c31 = zero, c32 = zero, c33 = zero;

      for (int k = 0; k < K; ++k) {
        const float *bp = B + (size_t)k * n + j;
        const svfloat32_t b0 = svld1_f32(p0, bp);
        svfloat32_t b1 = zero, b2 = zero, b3 = zero;
        if (nr >= 2) b1 = svld1_f32(p1, bp + vl);
        if (nr >= 3) b2 = svld1_f32(p2, bp + 2u * vl);
        if (nr >= 4) b3 = svld1_f32(p3, bp + 3u * vl);

        const svfloat32_t a0 = svdup_f32(A[(size_t)i * kdim + (size_t)k]);
        c00 = svmla_f32_x(p0, c00, a0, b0);
        if (nr >= 2) c01 = svmla_f32_x(p1, c01, a0, b1);
        if (nr >= 3) c02 = svmla_f32_x(p2, c02, a0, b2);
        if (nr >= 4) c03 = svmla_f32_x(p3, c03, a0, b3);

        if (mr >= 2) {
          const svfloat32_t a1 =
              svdup_f32(A[(size_t)(i + 1) * kdim + (size_t)k]);
          c10 = svmla_f32_x(p0, c10, a1, b0);
          if (nr >= 2) c11 = svmla_f32_x(p1, c11, a1, b1);
          if (nr >= 3) c12 = svmla_f32_x(p2, c12, a1, b2);
          if (nr >= 4) c13 = svmla_f32_x(p3, c13, a1, b3);
        }
        if (mr >= 3) {
          const svfloat32_t a2 =
              svdup_f32(A[(size_t)(i + 2) * kdim + (size_t)k]);
          c20 = svmla_f32_x(p0, c20, a2, b0);
          if (nr >= 2) c21 = svmla_f32_x(p1, c21, a2, b1);
          if (nr >= 3) c22 = svmla_f32_x(p2, c22, a2, b2);
          if (nr >= 4) c23 = svmla_f32_x(p3, c23, a2, b3);
        }
        if (mr >= 4) {
          const svfloat32_t a3 =
              svdup_f32(A[(size_t)(i + 3) * kdim + (size_t)k]);
          c30 = svmla_f32_x(p0, c30, a3, b0);
          if (nr >= 2) c31 = svmla_f32_x(p1, c31, a3, b1);
          if (nr >= 3) c32 = svmla_f32_x(p2, c32, a3, b2);
          if (nr >= 4) c33 = svmla_f32_x(p3, c33, a3, b3);
        }
      }

#define STORE_GENERIC_ROW(ROW, X0, X1, X2, X3)                              \
      do {                                                                   \
        float *dp = C + (size_t)(ROW) * n + j;                              \
        svst1_f32(p0, dp, (X0));                                             \
        if (nr >= 2) svst1_f32(p1, dp + vl, (X1));                          \
        if (nr >= 3) svst1_f32(p2, dp + 2u * vl, (X2));                     \
        if (nr >= 4) svst1_f32(p3, dp + 3u * vl, (X3));                     \
      } while (0)

      STORE_GENERIC_ROW(i, c00, c01, c02, c03);
      if (mr >= 2) STORE_GENERIC_ROW(i + 1, c10, c11, c12, c13);
      if (mr >= 3) STORE_GENERIC_ROW(i + 2, c20, c21, c22, c23);
      if (mr >= 4) STORE_GENERIC_ROW(i + 3, c30, c31, c32, c33);

#undef STORE_GENERIC_ROW
    }
  }
}

void gemm_f32(const float *A, const float *B, float *C,
              int M, int N, int K) {
  if (M == FIXED_M && N == FIXED_N && K == FIXED_K && svcntw() == FIXED_VL) {
    gemm_fixed_packed(A, B, C);
    return;
  }
  gemm_sve_generic(A, B, C, M, N, K);
}

#else

void gemm_f32(const float *A, const float *B, float *C,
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

#endif
