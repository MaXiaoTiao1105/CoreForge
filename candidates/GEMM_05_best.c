#define CF_DECODE_NR_VECS 20
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CF_BPACK_ALIGN 64u
#define CF_BPACK_KC 256
#define CF_BPACK_NC 256
#define CF_BPACK_M_MIN 8
#define CF_DECODE_NR_VECS 20u

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

#define INLINE_KERNEL static inline __attribute__((always_inline))

INLINE_KERNEL void kernel_mr4(
    const float *a0, const float *a1, const float *a2, const float *a3,
    const float *bp, size_t bstride,
    float *d0, float *d1, float *d2, float *d3,
    int kcount, size_t jb, size_t limit, size_t vl,
    int nr, int partial_last, int load_c) {
  const svbool_t pall = svptrue_b32();
  svbool_t p0 = pall;
  svbool_t p1 = pall;
  svbool_t p2 = pall;
  svbool_t p3 = pall;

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
    svfloat32_t b1 = zero;
    svfloat32_t b2 = zero;
    svfloat32_t b3 = zero;
    if (nr >= 2) b1 = svld1_f32(p1, b + vl);
    if (nr >= 3) b2 = svld1_f32(p2, b + 2u * vl);
    if (nr >= 4) b3 = svld1_f32(p3, b + 3u * vl);

    {
      const svfloat32_t ax = svdup_f32(a0[k]);
      c00 = svmla_f32_x(p0, c00, ax, b0);
      if (nr >= 2) c01 = svmla_f32_x(p1, c01, ax, b1);
      if (nr >= 3) c02 = svmla_f32_x(p2, c02, ax, b2);
      if (nr >= 4) c03 = svmla_f32_x(p3, c03, ax, b3);
    }
    {
      const svfloat32_t ax = svdup_f32(a1[k]);
      c10 = svmla_f32_x(p0, c10, ax, b0);
      if (nr >= 2) c11 = svmla_f32_x(p1, c11, ax, b1);
      if (nr >= 3) c12 = svmla_f32_x(p2, c12, ax, b2);
      if (nr >= 4) c13 = svmla_f32_x(p3, c13, ax, b3);
    }
    {
      const svfloat32_t ax = svdup_f32(a2[k]);
      c20 = svmla_f32_x(p0, c20, ax, b0);
      if (nr >= 2) c21 = svmla_f32_x(p1, c21, ax, b1);
      if (nr >= 3) c22 = svmla_f32_x(p2, c22, ax, b2);
      if (nr >= 4) c23 = svmla_f32_x(p3, c23, ax, b3);
    }
    {
      const svfloat32_t ax = svdup_f32(a3[k]);
      c30 = svmla_f32_x(p0, c30, ax, b0);
      if (nr >= 2) c31 = svmla_f32_x(p1, c31, ax, b1);
      if (nr >= 3) c32 = svmla_f32_x(p2, c32, ax, b2);
      if (nr >= 4) c33 = svmla_f32_x(p3, c33, ax, b3);
    }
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
  svbool_t p0 = pall;
  svbool_t p1 = pall;
  svbool_t p2 = pall;
  svbool_t p3 = pall;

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

#define DECODE_EACH(OP) \
  OP(0)  OP(1)  OP(2)  OP(3)  OP(4)  \
  OP(5)  OP(6)  OP(7)  OP(8)  OP(9)  \
  OP(10) OP(11) OP(12) OP(13) OP(14) \
  OP(15) OP(16) OP(17) OP(18) OP(19)

#define DECODE_DECLARE(Q) svfloat32_t c##Q = zero;
#define DECODE_FULL_STEP(Q)                                                  \
  do {                                                                       \
    const svfloat32_t bv = svld1_f32(pall, bp + (size_t)(Q) * vl);          \
    c##Q = svmla_f32_x(pall, c##Q, ax, bv);                                  \
  } while (0);
#define DECODE_FULL_STORE(Q)                                                 \
  svst1_f32(pall, dp + (size_t)(Q) * vl, c##Q);
#define DECODE_TAIL_STEP(Q)                                                  \
  do {                                                                       \
    const size_t qoff = (size_t)(Q) * vl;                                    \
    if (rem > qoff) {                                                        \
      const svbool_t pg = svwhilelt_b32(                                     \
          (uint64_t)(jb + qoff), (uint64_t)n);                               \
      const svfloat32_t bv = svld1_f32(pg, bp + qoff);                       \
      c##Q = svmla_f32_x(pg, c##Q, ax, bv);                                  \
    }                                                                        \
  } while (0);
#define DECODE_TAIL_STORE(Q)                                                 \
  do {                                                                       \
    const size_t qoff = (size_t)(Q) * vl;                                    \
    if (rem > qoff) {                                                        \
      const svbool_t pg = svwhilelt_b32(                                     \
          (uint64_t)(jb + qoff), (uint64_t)n);                               \
      svst1_f32(pg, dp + qoff, c##Q);                                        \
    }                                                                        \
  } while (0);

static void gemm_decode_m1(const float *A, const float *B, float *C,
                           int N, int K, size_t vl) {
  const size_t n = (size_t)N;
  const size_t panel = CF_DECODE_NR_VECS * vl;
  const svbool_t pall = svptrue_b32();

  for (size_t jb = 0; jb < n; jb += panel) {
    const size_t rem = n - jb;
    const svfloat32_t zero = svdup_f32(0.0f);
    DECODE_EACH(DECODE_DECLARE)

    if (rem >= panel) {
      for (int k = 0; k < K; ++k) {
        const float *bp = B + (size_t)k * n + jb;
        const svfloat32_t ax = svdup_f32(A[k]);
        DECODE_EACH(DECODE_FULL_STEP)
      }
      float *dp = C + jb;
      DECODE_EACH(DECODE_FULL_STORE)
    } else {
      for (int k = 0; k < K; ++k) {
        const float *bp = B + (size_t)k * n + jb;
        const svfloat32_t ax = svdup_f32(A[k]);
        DECODE_EACH(DECODE_TAIL_STEP)
      }
      float *dp = C + jb;
      DECODE_EACH(DECODE_TAIL_STORE)
    }
  }
}

#undef DECODE_TAIL_STORE
#undef DECODE_TAIL_STEP
#undef DECODE_FULL_STORE
#undef DECODE_FULL_STEP
#undef DECODE_DECLARE
#undef DECODE_EACH

INLINE_KERNEL void call_tail_mr4(
    const float *a0, const float *a1, const float *a2, const float *a3,
    const float *bp, size_t bstride,
    float *d0, float *d1, float *d2, float *d3,
    int kcount, size_t jb, size_t limit, size_t vl,
    size_t rem, int load_c) {
  const int nr = (int)((rem + vl - 1u) / vl);
  const int partial = (rem % vl) != 0u;
  switch (nr) {
    case 1:
      kernel_mr4(a0, a1, a2, a3, bp, bstride, d0, d1, d2, d3,
                 kcount, jb, limit, vl, 1, partial, load_c);
      break;
    case 2:
      kernel_mr4(a0, a1, a2, a3, bp, bstride, d0, d1, d2, d3,
                 kcount, jb, limit, vl, 2, partial, load_c);
      break;
    case 3:
      kernel_mr4(a0, a1, a2, a3, bp, bstride, d0, d1, d2, d3,
                 kcount, jb, limit, vl, 3, partial, load_c);
      break;
    default:
      kernel_mr4(a0, a1, a2, a3, bp, bstride, d0, d1, d2, d3,
                 kcount, jb, limit, vl, 4, partial, load_c);
      break;
  }
}

INLINE_KERNEL void call_tail_mr1(
    const float *a0, const float *bp, size_t bstride, float *d0,
    int kcount, size_t jb, size_t limit, size_t vl,
    size_t rem, int load_c) {
  const int nr = (int)((rem + vl - 1u) / vl);
  const int partial = (rem % vl) != 0u;
  switch (nr) {
    case 1:
      kernel_mr1(a0, bp, bstride, d0, kcount, jb, limit, vl,
                 1, partial, load_c);
      break;
    case 2:
      kernel_mr1(a0, bp, bstride, d0, kcount, jb, limit, vl,
                 2, partial, load_c);
      break;
    case 3:
      kernel_mr1(a0, bp, bstride, d0, kcount, jb, limit, vl,
                 3, partial, load_c);
      break;
    default:
      kernel_mr1(a0, bp, bstride, d0, kcount, jb, limit, vl,
                 4, partial, load_c);
      break;
  }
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
  if (M == 1 && (size_t)N >= 8u * vl) {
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
