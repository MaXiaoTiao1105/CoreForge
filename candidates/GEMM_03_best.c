#define CF_GEMV_K_UNROLL 4
#define CF_GEMV_NVECS 8
#define CF_BPACK_ALIGN 64u
#define CF_BPACK_KC 256
#define CF_BPACK_NC 256
#define CF_BPACK_M_MIN 8
#define CF_DECODE_NR_VECS 16u

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

#define INLINE_KERNEL static inline __attribute__((always_inline))

#define FIXED_ROW_FULL(RP, AX)                                               \
  do {                                                                        \
    svfloat32_t bv_ = svld1_f32(pall, (RP));                                  \
    c0 = svmla_f32_x(pall, c0, (AX), bv_);                                    \
    bv_ = svld1_f32(pall, (RP) + vl);                                         \
    c1 = svmla_f32_x(pall, c1, (AX), bv_);                                    \
    bv_ = svld1_f32(pall, (RP) + 2u * vl);                                    \
    c2 = svmla_f32_x(pall, c2, (AX), bv_);                                    \
    bv_ = svld1_f32(pall, (RP) + 3u * vl);                                    \
    c3 = svmla_f32_x(pall, c3, (AX), bv_);                                    \
    bv_ = svld1_f32(pall, (RP) + 4u * vl);                                    \
    c4 = svmla_f32_x(pall, c4, (AX), bv_);                                    \
    bv_ = svld1_f32(pall, (RP) + 5u * vl);                                    \
    c5 = svmla_f32_x(pall, c5, (AX), bv_);                                    \
    bv_ = svld1_f32(pall, (RP) + 6u * vl);                                    \
    c6 = svmla_f32_x(pall, c6, (AX), bv_);                                    \
    bv_ = svld1_f32(pall, (RP) + 7u * vl);                                    \
    c7 = svmla_f32_x(pall, c7, (AX), bv_);                                    \
  } while (0)

#define FIXED_TAIL_LOAD(Q, CV)                                                \
  do {                                                                        \
    const size_t off_ = (size_t)(Q) * vl;                                     \
    if (rem > off_) {                                                         \
      const svbool_t pg_ = svwhilelt_b32(                                     \
          (uint64_t)(j + off_), (uint64_t)n);                                 \
      (CV) = svld1_f32(pg_, dp + off_);                                       \
    }                                                                         \
  } while (0)

#define FIXED_TAIL_UPDATE(Q, CV, RP, AX)                                      \
  do {                                                                        \
    const size_t off_ = (size_t)(Q) * vl;                                     \
    if (rem > off_) {                                                         \
      const svbool_t pg_ = svwhilelt_b32(                                     \
          (uint64_t)(j + off_), (uint64_t)n);                                 \
      const svfloat32_t bv_ = svld1_f32(pg_, (RP) + off_);                    \
      (CV) = svmla_f32_x(pg_, (CV), (AX), bv_);                               \
    }                                                                         \
  } while (0)

#define FIXED_TAIL_ROW(RP, AX)                                                \
  do {                                                                        \
    FIXED_TAIL_UPDATE(0, c0, (RP), (AX));                                     \
    FIXED_TAIL_UPDATE(1, c1, (RP), (AX));                                     \
    FIXED_TAIL_UPDATE(2, c2, (RP), (AX));                                     \
    FIXED_TAIL_UPDATE(3, c3, (RP), (AX));                                     \
    FIXED_TAIL_UPDATE(4, c4, (RP), (AX));                                     \
    FIXED_TAIL_UPDATE(5, c5, (RP), (AX));                                     \
    FIXED_TAIL_UPDATE(6, c6, (RP), (AX));                                     \
    FIXED_TAIL_UPDATE(7, c7, (RP), (AX));                                     \
  } while (0)

#define FIXED_TAIL_STORE(Q, CV)                                               \
  do {                                                                        \
    const size_t off_ = (size_t)(Q) * vl;                                     \
    if (rem > off_) {                                                         \
      const svbool_t pg_ = svwhilelt_b32(                                     \
          (uint64_t)(j + off_), (uint64_t)n);                                 \
      svst1_f32(pg_, dp + off_, (CV));                                        \
    }                                                                         \
  } while (0)

static void gemv_fixed_1x4096(const float *A, const float *B, float *C,
                              size_t vl) {
  const size_t n = 4096u;
  const size_t panel = 8u * vl;
  const svbool_t pall = svptrue_b32();
  const svfloat32_t zero = svdup_f32(0.0f);

  {
    const svfloat32_t ax0 = svdup_f32(A[0]);
    const svfloat32_t ax1 = svdup_f32(A[1]);
    const svfloat32_t ax2 = svdup_f32(A[2]);
    const svfloat32_t ax3 = svdup_f32(A[3]);
    const float *r0 = B;
    const float *r1 = B + n;
    const float *r2 = B + 2u * n;
    const float *r3 = B + 3u * n;
    size_t j = 0;

    for (; n - j >= panel; j += panel) {
      float *dp = C + j;
      svfloat32_t c0 = zero, c1 = zero, c2 = zero, c3 = zero;
      svfloat32_t c4 = zero, c5 = zero, c6 = zero, c7 = zero;
      FIXED_ROW_FULL(r0 + j, ax0);
      FIXED_ROW_FULL(r1 + j, ax1);
      FIXED_ROW_FULL(r2 + j, ax2);
      FIXED_ROW_FULL(r3 + j, ax3);
      svst1_f32(pall, dp, c0);
      svst1_f32(pall, dp + vl, c1);
      svst1_f32(pall, dp + 2u * vl, c2);
      svst1_f32(pall, dp + 3u * vl, c3);
      svst1_f32(pall, dp + 4u * vl, c4);
      svst1_f32(pall, dp + 5u * vl, c5);
      svst1_f32(pall, dp + 6u * vl, c6);
      svst1_f32(pall, dp + 7u * vl, c7);
    }

    if (j < n) {
      const size_t rem = n - j;
      float *dp = C + j;
      svfloat32_t c0 = zero, c1 = zero, c2 = zero, c3 = zero;
      svfloat32_t c4 = zero, c5 = zero, c6 = zero, c7 = zero;
      FIXED_TAIL_ROW(r0 + j, ax0);
      FIXED_TAIL_ROW(r1 + j, ax1);
      FIXED_TAIL_ROW(r2 + j, ax2);
      FIXED_TAIL_ROW(r3 + j, ax3);
      FIXED_TAIL_STORE(0, c0);
      FIXED_TAIL_STORE(1, c1);
      FIXED_TAIL_STORE(2, c2);
      FIXED_TAIL_STORE(3, c3);
      FIXED_TAIL_STORE(4, c4);
      FIXED_TAIL_STORE(5, c5);
      FIXED_TAIL_STORE(6, c6);
      FIXED_TAIL_STORE(7, c7);
    }
  }

  for (size_t k = 4u; k < 4096u; k += 4u) {
    const svfloat32_t ax0 = svdup_f32(A[k]);
    const svfloat32_t ax1 = svdup_f32(A[k + 1u]);
    const svfloat32_t ax2 = svdup_f32(A[k + 2u]);
    const svfloat32_t ax3 = svdup_f32(A[k + 3u]);
    const float *r0 = B + k * n;
    const float *r1 = r0 + n;
    const float *r2 = r1 + n;
    const float *r3 = r2 + n;
    size_t j = 0;

    for (; n - j >= panel; j += panel) {
      float *dp = C + j;
      svfloat32_t c0 = svld1_f32(pall, dp);
      svfloat32_t c1 = svld1_f32(pall, dp + vl);
      svfloat32_t c2 = svld1_f32(pall, dp + 2u * vl);
      svfloat32_t c3 = svld1_f32(pall, dp + 3u * vl);
      svfloat32_t c4 = svld1_f32(pall, dp + 4u * vl);
      svfloat32_t c5 = svld1_f32(pall, dp + 5u * vl);
      svfloat32_t c6 = svld1_f32(pall, dp + 6u * vl);
      svfloat32_t c7 = svld1_f32(pall, dp + 7u * vl);
      FIXED_ROW_FULL(r0 + j, ax0);
      FIXED_ROW_FULL(r1 + j, ax1);
      FIXED_ROW_FULL(r2 + j, ax2);
      FIXED_ROW_FULL(r3 + j, ax3);
      svst1_f32(pall, dp, c0);
      svst1_f32(pall, dp + vl, c1);
      svst1_f32(pall, dp + 2u * vl, c2);
      svst1_f32(pall, dp + 3u * vl, c3);
      svst1_f32(pall, dp + 4u * vl, c4);
      svst1_f32(pall, dp + 5u * vl, c5);
      svst1_f32(pall, dp + 6u * vl, c6);
      svst1_f32(pall, dp + 7u * vl, c7);
    }

    if (j < n) {
      const size_t rem = n - j;
      float *dp = C + j;
      svfloat32_t c0 = zero, c1 = zero, c2 = zero, c3 = zero;
      svfloat32_t c4 = zero, c5 = zero, c6 = zero, c7 = zero;
      FIXED_TAIL_LOAD(0, c0);
      FIXED_TAIL_LOAD(1, c1);
      FIXED_TAIL_LOAD(2, c2);
      FIXED_TAIL_LOAD(3, c3);
      FIXED_TAIL_LOAD(4, c4);
      FIXED_TAIL_LOAD(5, c5);
      FIXED_TAIL_LOAD(6, c6);
      FIXED_TAIL_LOAD(7, c7);
      FIXED_TAIL_ROW(r0 + j, ax0);
      FIXED_TAIL_ROW(r1 + j, ax1);
      FIXED_TAIL_ROW(r2 + j, ax2);
      FIXED_TAIL_ROW(r3 + j, ax3);
      FIXED_TAIL_STORE(0, c0);
      FIXED_TAIL_STORE(1, c1);
      FIXED_TAIL_STORE(2, c2);
      FIXED_TAIL_STORE(3, c3);
      FIXED_TAIL_STORE(4, c4);
      FIXED_TAIL_STORE(5, c5);
      FIXED_TAIL_STORE(6, c6);
      FIXED_TAIL_STORE(7, c7);
    }
  }
}

#undef FIXED_ROW_FULL
#undef FIXED_TAIL_LOAD
#undef FIXED_TAIL_UPDATE
#undef FIXED_TAIL_ROW
#undef FIXED_TAIL_STORE

INLINE_KERNEL void kernel_mr4(
    const float *a0, const float *a1, const float *a2, const float *a3,
    const float *bp, size_t bstride,
    float *d0, float *d1, float *d2, float *d3,
    int kcount, size_t jb, size_t limit, size_t vl,
    int nr, int partial_last, int load_c) {
  const svbool_t pall = svptrue_b32();
  svbool_t p0 = pall, p1 = pall, p2 = pall, p3 = pall;

  if (partial_last) {
    const size_t last = jb + (size_t)(nr - 1) * vl;
    const svbool_t pt = svwhilelt_b32((uint64_t)last, (uint64_t)limit);
    if (nr == 1) p0 = pt;
    if (nr == 2) p1 = pt;
    if (nr == 3) p2 = pt;
    if (nr == 4) p3 = pt;
  }

  const svfloat32_t zero = svdup_f32(0.0f);
  svfloat32_t c00 = zero, c01 = zero, c02 = zero, c03 = zero;
  svfloat32_t c10 = zero, c11 = zero, c12 = zero, c13 = zero;
  svfloat32_t c20 = zero, c21 = zero, c22 = zero, c23 = zero;
  svfloat32_t c30 = zero, c31 = zero, c32 = zero, c33 = zero;

  if (load_c) {
    c00 = svld1_f32(p0, d0);
    c10 = svld1_f32(p0, d1);
    c20 = svld1_f32(p0, d2);
    c30 = svld1_f32(p0, d3);
    if (nr >= 2) {
      c01 = svld1_f32(p1, d0 + vl);
      c11 = svld1_f32(p1, d1 + vl);
      c21 = svld1_f32(p1, d2 + vl);
      c31 = svld1_f32(p1, d3 + vl);
    }
    if (nr >= 3) {
      c02 = svld1_f32(p2, d0 + 2u * vl);
      c12 = svld1_f32(p2, d1 + 2u * vl);
      c22 = svld1_f32(p2, d2 + 2u * vl);
      c32 = svld1_f32(p2, d3 + 2u * vl);
    }
    if (nr >= 4) {
      c03 = svld1_f32(p3, d0 + 3u * vl);
      c13 = svld1_f32(p3, d1 + 3u * vl);
      c23 = svld1_f32(p3, d2 + 3u * vl);
      c33 = svld1_f32(p3, d3 + 3u * vl);
    }
  }

  for (int k = 0; k < kcount; ++k) {
    const float *b = bp + (size_t)k * bstride + jb;
    const svfloat32_t b0 = svld1_f32(p0, b);
    svfloat32_t b1 = zero, b2 = zero, b3 = zero;
    if (nr >= 2) b1 = svld1_f32(p1, b + vl);
    if (nr >= 3) b2 = svld1_f32(p2, b + 2u * vl);
    if (nr >= 4) b3 = svld1_f32(p3, b + 3u * vl);

    const svfloat32_t x0 = svdup_f32(a0[k]);
    c00 = svmla_f32_x(p0, c00, x0, b0);
    if (nr >= 2) c01 = svmla_f32_x(p1, c01, x0, b1);
    if (nr >= 3) c02 = svmla_f32_x(p2, c02, x0, b2);
    if (nr >= 4) c03 = svmla_f32_x(p3, c03, x0, b3);

    const svfloat32_t x1 = svdup_f32(a1[k]);
    c10 = svmla_f32_x(p0, c10, x1, b0);
    if (nr >= 2) c11 = svmla_f32_x(p1, c11, x1, b1);
    if (nr >= 3) c12 = svmla_f32_x(p2, c12, x1, b2);
    if (nr >= 4) c13 = svmla_f32_x(p3, c13, x1, b3);

    const svfloat32_t x2 = svdup_f32(a2[k]);
    c20 = svmla_f32_x(p0, c20, x2, b0);
    if (nr >= 2) c21 = svmla_f32_x(p1, c21, x2, b1);
    if (nr >= 3) c22 = svmla_f32_x(p2, c22, x2, b2);
    if (nr >= 4) c23 = svmla_f32_x(p3, c23, x2, b3);

    const svfloat32_t x3 = svdup_f32(a3[k]);
    c30 = svmla_f32_x(p0, c30, x3, b0);
    if (nr >= 2) c31 = svmla_f32_x(p1, c31, x3, b1);
    if (nr >= 3) c32 = svmla_f32_x(p2, c32, x3, b2);
    if (nr >= 4) c33 = svmla_f32_x(p3, c33, x3, b3);
  }

  svst1_f32(p0, d0, c00);
  svst1_f32(p0, d1, c10);
  svst1_f32(p0, d2, c20);
  svst1_f32(p0, d3, c30);
  if (nr >= 2) {
    svst1_f32(p1, d0 + vl, c01);
    svst1_f32(p1, d1 + vl, c11);
    svst1_f32(p1, d2 + vl, c21);
    svst1_f32(p1, d3 + vl, c31);
  }
  if (nr >= 3) {
    svst1_f32(p2, d0 + 2u * vl, c02);
    svst1_f32(p2, d1 + 2u * vl, c12);
    svst1_f32(p2, d2 + 2u * vl, c22);
    svst1_f32(p2, d3 + 2u * vl, c32);
  }
  if (nr >= 4) {
    svst1_f32(p3, d0 + 3u * vl, c03);
    svst1_f32(p3, d1 + 3u * vl, c13);
    svst1_f32(p3, d2 + 3u * vl, c23);
    svst1_f32(p3, d3 + 3u * vl, c33);
  }
}

INLINE_KERNEL void kernel_mr1(
    const float *a0, const float *bp, size_t bstride, float *d0,
    int kcount, size_t jb, size_t limit, size_t vl,
    int nr, int partial_last, int load_c) {
  const svbool_t pall = svptrue_b32();
  svbool_t p0 = pall, p1 = pall, p2 = pall, p3 = pall;

  if (partial_last) {
    const size_t last = jb + (size_t)(nr - 1) * vl;
    const svbool_t pt = svwhilelt_b32((uint64_t)last, (uint64_t)limit);
    if (nr == 1) p0 = pt;
    if (nr == 2) p1 = pt;
    if (nr == 3) p2 = pt;
    if (nr == 4) p3 = pt;
  }

  const svfloat32_t zero = svdup_f32(0.0f);
  svfloat32_t c0 = zero, c1 = zero, c2 = zero, c3 = zero;
  if (load_c) {
    c0 = svld1_f32(p0, d0);
    if (nr >= 2) c1 = svld1_f32(p1, d0 + vl);
    if (nr >= 3) c2 = svld1_f32(p2, d0 + 2u * vl);
    if (nr >= 4) c3 = svld1_f32(p3, d0 + 3u * vl);
  }

  for (int k = 0; k < kcount; ++k) {
    const float *b = bp + (size_t)k * bstride + jb;
    const svfloat32_t ax = svdup_f32(a0[k]);
    const svfloat32_t b0 = svld1_f32(p0, b);
    c0 = svmla_f32_x(p0, c0, ax, b0);
    if (nr >= 2) {
      const svfloat32_t b1 = svld1_f32(p1, b + vl);
      c1 = svmla_f32_x(p1, c1, ax, b1);
    }
    if (nr >= 3) {
      const svfloat32_t b2 = svld1_f32(p2, b + 2u * vl);
      c2 = svmla_f32_x(p2, c2, ax, b2);
    }
    if (nr >= 4) {
      const svfloat32_t b3 = svld1_f32(p3, b + 3u * vl);
      c3 = svmla_f32_x(p3, c3, ax, b3);
    }
  }

  svst1_f32(p0, d0, c0);
  if (nr >= 2) svst1_f32(p1, d0 + vl, c1);
  if (nr >= 3) svst1_f32(p2, d0 + 2u * vl, c2);
  if (nr >= 4) svst1_f32(p3, d0 + 3u * vl, c3);
}

#define DECODE_FULL_STEP(Q, CV)                                               \
  do {                                                                        \
    const svfloat32_t bv = svld1_f32(pall, bp + (size_t)(Q) * vl);           \
    (CV) = svmla_f32_x(pall, (CV), ax, bv);                                   \
  } while (0)

#define DECODE_TAIL_STEP(Q, CV)                                               \
  do {                                                                        \
    const size_t qoff = (size_t)(Q) * vl;                                     \
    if (rem > qoff) {                                                         \
      const svbool_t pg = svwhilelt_b32(                                      \
          (uint64_t)(jb + qoff), (uint64_t)n);                                \
      const svfloat32_t bv = svld1_f32(pg, bp + qoff);                        \
      (CV) = svmla_f32_x(pg, (CV), ax, bv);                                   \
    }                                                                         \
  } while (0)

#define DECODE_TAIL_STORE(Q, CV)                                              \
  do {                                                                        \
    const size_t qoff = (size_t)(Q) * vl;                                     \
    if (rem > qoff) {                                                         \
      const svbool_t pg = svwhilelt_b32(                                      \
          (uint64_t)(jb + qoff), (uint64_t)n);                                \
      svst1_f32(pg, dp + qoff, (CV));                                         \
    }                                                                         \
  } while (0)

static void gemm_decode_m1(const float *A, const float *B, float *C,
                           int N, int K, size_t vl) {
  const size_t n = (size_t)N;
  const size_t panel = CF_DECODE_NR_VECS * vl;
  const svbool_t pall = svptrue_b32();

  for (size_t jb = 0; jb < n; jb += panel) {
    const size_t rem = n - jb;
    const svfloat32_t zero = svdup_f32(0.0f);
    svfloat32_t c0 = zero, c1 = zero, c2 = zero, c3 = zero;
    svfloat32_t c4 = zero, c5 = zero, c6 = zero, c7 = zero;
    svfloat32_t c8 = zero, c9 = zero, c10 = zero, c11 = zero;
    svfloat32_t c12 = zero, c13 = zero, c14 = zero, c15 = zero;

    if (rem >= panel) {
      for (int k = 0; k < K; ++k) {
        const float *bp = B + (size_t)k * n + jb;
        const svfloat32_t ax = svdup_f32(A[k]);
        DECODE_FULL_STEP(0, c0);
        DECODE_FULL_STEP(1, c1);
        DECODE_FULL_STEP(2, c2);
        DECODE_FULL_STEP(3, c3);
        DECODE_FULL_STEP(4, c4);
        DECODE_FULL_STEP(5, c5);
        DECODE_FULL_STEP(6, c6);
        DECODE_FULL_STEP(7, c7);
        DECODE_FULL_STEP(8, c8);
        DECODE_FULL_STEP(9, c9);
        DECODE_FULL_STEP(10, c10);
        DECODE_FULL_STEP(11, c11);
        DECODE_FULL_STEP(12, c12);
        DECODE_FULL_STEP(13, c13);
        DECODE_FULL_STEP(14, c14);
        DECODE_FULL_STEP(15, c15);
      }
      float *dp = C + jb;
      svst1_f32(pall, dp, c0);
      svst1_f32(pall, dp + vl, c1);
      svst1_f32(pall, dp + 2u * vl, c2);
      svst1_f32(pall, dp + 3u * vl, c3);
      svst1_f32(pall, dp + 4u * vl, c4);
      svst1_f32(pall, dp + 5u * vl, c5);
      svst1_f32(pall, dp + 6u * vl, c6);
      svst1_f32(pall, dp + 7u * vl, c7);
      svst1_f32(pall, dp + 8u * vl, c8);
      svst1_f32(pall, dp + 9u * vl, c9);
      svst1_f32(pall, dp + 10u * vl, c10);
      svst1_f32(pall, dp + 11u * vl, c11);
      svst1_f32(pall, dp + 12u * vl, c12);
      svst1_f32(pall, dp + 13u * vl, c13);
      svst1_f32(pall, dp + 14u * vl, c14);
      svst1_f32(pall, dp + 15u * vl, c15);
    } else {
      for (int k = 0; k < K; ++k) {
        const float *bp = B + (size_t)k * n + jb;
        const svfloat32_t ax = svdup_f32(A[k]);
        DECODE_TAIL_STEP(0, c0);
        DECODE_TAIL_STEP(1, c1);
        DECODE_TAIL_STEP(2, c2);
        DECODE_TAIL_STEP(3, c3);
        DECODE_TAIL_STEP(4, c4);
        DECODE_TAIL_STEP(5, c5);
        DECODE_TAIL_STEP(6, c6);
        DECODE_TAIL_STEP(7, c7);
        DECODE_TAIL_STEP(8, c8);
        DECODE_TAIL_STEP(9, c9);
        DECODE_TAIL_STEP(10, c10);
        DECODE_TAIL_STEP(11, c11);
        DECODE_TAIL_STEP(12, c12);
        DECODE_TAIL_STEP(13, c13);
        DECODE_TAIL_STEP(14, c14);
        DECODE_TAIL_STEP(15, c15);
      }
      float *dp = C + jb;
      DECODE_TAIL_STORE(0, c0);
      DECODE_TAIL_STORE(1, c1);
      DECODE_TAIL_STORE(2, c2);
      DECODE_TAIL_STORE(3, c3);
      DECODE_TAIL_STORE(4, c4);
      DECODE_TAIL_STORE(5, c5);
      DECODE_TAIL_STORE(6, c6);
      DECODE_TAIL_STORE(7, c7);
      DECODE_TAIL_STORE(8, c8);
      DECODE_TAIL_STORE(9, c9);
      DECODE_TAIL_STORE(10, c10);
      DECODE_TAIL_STORE(11, c11);
      DECODE_TAIL_STORE(12, c12);
      DECODE_TAIL_STORE(13, c13);
      DECODE_TAIL_STORE(14, c14);
      DECODE_TAIL_STORE(15, c15);
    }
  }
}

#undef DECODE_FULL_STEP
#undef DECODE_TAIL_STEP
#undef DECODE_TAIL_STORE

INLINE_KERNEL void call_tail_mr4(
    const float *a0, const float *a1, const float *a2, const float *a3,
    const float *bp, size_t bstride,
    float *d0, float *d1, float *d2, float *d3,
    int kcount, size_t jb, size_t limit, size_t vl,
    size_t rem, int load_c) {
  const int nr = (int)((rem + vl - 1u) / vl);
  const int partial = (rem % vl) != 0u;
  kernel_mr4(a0, a1, a2, a3, bp, bstride, d0, d1, d2, d3,
             kcount, jb, limit, vl, nr, partial, load_c);
}

INLINE_KERNEL void call_tail_mr1(
    const float *a0, const float *bp, size_t bstride, float *d0,
    int kcount, size_t jb, size_t limit, size_t vl,
    size_t rem, int load_c) {
  const int nr = (int)((rem + vl - 1u) / vl);
  const int partial = (rem % vl) != 0u;
  kernel_mr1(a0, bp, bstride, d0, kcount, jb, limit, vl,
             nr, partial, load_c);
}

static void gemm_direct(const float *A, const float *B, float *C,
                        int M, int N, int K, size_t vl) {
  const size_t n = (size_t)N;
  const size_t kdim = (size_t)K;
  const size_t panel = 4u * vl;
  int ib = 0;

  for (; ib + 3 < M; ib += 4) {
    const float *a0 = A + (size_t)(ib + 0) * kdim;
    const float *a1 = A + (size_t)(ib + 1) * kdim;
    const float *a2 = A + (size_t)(ib + 2) * kdim;
    const float *a3 = A + (size_t)(ib + 3) * kdim;
    float *d0 = C + (size_t)(ib + 0) * n;
    float *d1 = C + (size_t)(ib + 1) * n;
    float *d2 = C + (size_t)(ib + 2) * n;
    float *d3 = C + (size_t)(ib + 3) * n;
    size_t jb = 0;

    while (n - jb >= panel) {
      kernel_mr4(a0, a1, a2, a3, B, n,
                 d0 + jb, d1 + jb, d2 + jb, d3 + jb,
                 K, jb, n, vl, 4, 0, 0);
      jb += panel;
    }
    if (jb < n) {
      call_tail_mr4(a0, a1, a2, a3, B, n,
                    d0 + jb, d1 + jb, d2 + jb, d3 + jb,
                    K, jb, n, vl, n - jb, 0);
    }
  }

  for (; ib < M; ++ib) {
    const float *a0 = A + (size_t)ib * kdim;
    float *d0 = C + (size_t)ib * n;
    size_t jb = 0;
    while (n - jb >= panel) {
      kernel_mr1(a0, B, n, d0 + jb, K, jb, n, vl, 4, 0, 0);
      jb += panel;
    }
    if (jb < n) {
      call_tail_mr1(a0, B, n, d0 + jb, K, jb, n, vl, n - jb, 0);
    }
  }
}

static int gemm_packed(const float *A, const float *B, float *C,
                       int M, int N, int K, size_t vl) {
  const size_t max_stride =
      ((size_t)CF_BPACK_NC + vl - 1u) / vl * vl;
  const size_t panel_floats = (size_t)CF_BPACK_KC * max_stride;
  const size_t panel_bytes = panel_floats * sizeof(float);
  const size_t allocation_bytes = panel_bytes + (CF_BPACK_ALIGN - 1u);
  void *allocation = malloc(allocation_bytes);
  if (allocation == NULL) return 0;

  const uintptr_t raw = (uintptr_t)allocation;
  const uintptr_t aligned =
      (raw + (uintptr_t)(CF_BPACK_ALIGN - 1u)) &
      ~(uintptr_t)(CF_BPACK_ALIGN - 1u);
  float *packed = (float *)aligned;
  const size_t n = (size_t)N;
  const size_t kdim = (size_t)K;
  const size_t micro_panel = 4u * vl;

  for (int jc = 0; jc < N; jc += CF_BPACK_NC) {
    const int nc_i = (N - jc < CF_BPACK_NC) ? (N - jc) : CF_BPACK_NC;
    const size_t nc = (size_t)nc_i;
    const size_t packed_stride = (nc + vl - 1u) / vl * vl;

    for (int pc = 0; pc < K; pc += CF_BPACK_KC) {
      const int kc = (K - pc < CF_BPACK_KC) ? (K - pc) : CF_BPACK_KC;
      for (int k = 0; k < kc; ++k) {
        const float *src = B + (size_t)(pc + k) * n + (size_t)jc;
        float *dst = packed + (size_t)k * packed_stride;
        memcpy(dst, src, nc * sizeof(float));
      }

      const int load_c = (pc != 0);
      int ib = 0;
      for (; ib + 3 < M; ib += 4) {
        const float *a0 = A + (size_t)(ib + 0) * kdim + (size_t)pc;
        const float *a1 = A + (size_t)(ib + 1) * kdim + (size_t)pc;
        const float *a2 = A + (size_t)(ib + 2) * kdim + (size_t)pc;
        const float *a3 = A + (size_t)(ib + 3) * kdim + (size_t)pc;
        float *d0 = C + (size_t)(ib + 0) * n + (size_t)jc;
        float *d1 = C + (size_t)(ib + 1) * n + (size_t)jc;
        float *d2 = C + (size_t)(ib + 2) * n + (size_t)jc;
        float *d3 = C + (size_t)(ib + 3) * n + (size_t)jc;
        size_t jb = 0;

        while (nc - jb >= micro_panel) {
          kernel_mr4(a0, a1, a2, a3, packed, packed_stride,
                     d0 + jb, d1 + jb, d2 + jb, d3 + jb,
                     kc, jb, nc, vl, 4, 0, load_c);
          jb += micro_panel;
        }
        if (jb < nc) {
          call_tail_mr4(a0, a1, a2, a3, packed, packed_stride,
                        d0 + jb, d1 + jb, d2 + jb, d3 + jb,
                        kc, jb, nc, vl, nc - jb, load_c);
        }
      }

      for (; ib < M; ++ib) {
        const float *a0 = A + (size_t)ib * kdim + (size_t)pc;
        float *d0 = C + (size_t)ib * n + (size_t)jc;
        size_t jb = 0;
        while (nc - jb >= micro_panel) {
          kernel_mr1(a0, packed, packed_stride, d0 + jb,
                     kc, jb, nc, vl, 4, 0, load_c);
          jb += micro_panel;
        }
        if (jb < nc) {
          call_tail_mr1(a0, packed, packed_stride, d0 + jb,
                        kc, jb, nc, vl, nc - jb, load_c);
        }
      }
    }
  }

  free(allocation);
  return 1;
}

static void zero_output(float *C, int M, int N) {
  const size_t n = (size_t)N;
  for (int i = 0; i < M; ++i) {
    memset(C + (size_t)i * n, 0, n * sizeof(float));
  }
}

void gemm_f32(const float *A, const float *B, float *C,
              int M, int N, int K) {
  if (M <= 0 || N <= 0) return;
  if (K <= 0) {
    zero_output(C, M, N);
    return;
  }

  const size_t vl = (size_t)svcntw();
  if (M == 1 && N == 4096 && K == 4096) {
    gemv_fixed_1x4096(A, B, C, vl);
    return;
  }
  if (M == 1) {
    gemm_decode_m1(A, B, C, N, K, vl);
    return;
  }
  if (M >= CF_BPACK_M_MIN) {
    if (gemm_packed(A, B, C, M, N, K, vl)) return;
  }
  gemm_direct(A, B, C, M, N, K, vl);
}

#undef INLINE_KERNEL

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
