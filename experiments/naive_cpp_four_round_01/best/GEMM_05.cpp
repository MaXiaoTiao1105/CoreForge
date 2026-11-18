#define CF_MR 4
#define CF_NC 128
#define CF_NV 4
#define CF_ALIGNMENT 64
#define CF_MR 4
#define CF_NC 128
#define CF_NV 4
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static void scalar_gemm(const float* A, const float* B, float* C,
                        int M, int N, int K) {
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k)
        acc += A[(size_t)i * (size_t)K + (size_t)k] *
               B[(size_t)k * (size_t)N + (size_t)j];
      C[(size_t)i * (size_t)N + (size_t)j] = acc;
    }
  }
}

extern "C" void gemm_f32(const float* A, const float* B, float* C,
                         int M, int N, int K) {
  if (M <= 0 || N <= 0) return;
  if (K <= 0) {
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j)
        C[(size_t)i * (size_t)N + (size_t)j] = 0.0f;
    return;
  }
#if defined(__ARM_FEATURE_SVE)
  const size_t vl = svcntw();
  const size_t block = 2 * vl;
  const size_t wide = 4 * vl;
  const size_t max_stride = ((size_t)CF_NC + block - 1) / block * block;
  if ((size_t)K > SIZE_MAX / sizeof(float) / max_stride) {
    scalar_gemm(A, B, C, M, N, K);
    return;
  }
  void* workspace = nullptr;
  if (posix_memalign(&workspace, CF_ALIGNMENT,
                     (size_t)K * max_stride * sizeof(float)) != 0) {
    scalar_gemm(A, B, C, M, N, K);
    return;
  }
  float* packed = static_cast<float*>(workspace);
  const svbool_t all = svptrue_b32();
  for (int n0 = 0; n0 < N;) {
    const int count = N - n0 < CF_NC ? N - n0 : CF_NC;
    const size_t stride = ((size_t)count + block - 1) / block * block;
    for (int k = 0; k < K; ++k) {
      float* dst = packed + (size_t)k * stride;
      const float* src = B + (size_t)k * (size_t)N + (size_t)n0;
      memcpy(dst, src, (size_t)count * sizeof(float));
      memset(dst + count, 0, (stride - (size_t)count) * sizeof(float));
    }
    for (int i = 0; i < M; i += CF_MR) {
      const int rows = M - i < CF_MR ? M - i : CF_MR;
      const float* a0 = A + (size_t)i * (size_t)K;
      const float* a1 = rows > 1 ? a0 + K : a0;
      const float* a2 = rows > 2 ? a0 + (size_t)2 * (size_t)K : a0;
      const float* a3 = rows > 3 ? a0 + (size_t)3 * (size_t)K : a0;
      size_t j = 0;
      for (; j + wide <= (size_t)count; j += wide) {
        svfloat32_t c00 = svdup_f32(0.0f), c01 = svdup_f32(0.0f);
        svfloat32_t c02 = svdup_f32(0.0f), c03 = svdup_f32(0.0f);
        svfloat32_t c10 = svdup_f32(0.0f), c11 = svdup_f32(0.0f);
        svfloat32_t c12 = svdup_f32(0.0f), c13 = svdup_f32(0.0f);
        svfloat32_t c20 = svdup_f32(0.0f), c21 = svdup_f32(0.0f);
        svfloat32_t c22 = svdup_f32(0.0f), c23 = svdup_f32(0.0f);
        svfloat32_t c30 = svdup_f32(0.0f), c31 = svdup_f32(0.0f);
        svfloat32_t c32 = svdup_f32(0.0f), c33 = svdup_f32(0.0f);
        const float* bp = packed + j;
        for (int k = 0; k < K; ++k) {
          svfloat32_t b0 = svld1_f32(all, bp);
          svfloat32_t b1 = svld1_f32(all, bp + vl);
          svfloat32_t b2 = svld1_f32(all, bp + 2 * vl);
          svfloat32_t b3 = svld1_f32(all, bp + 3 * vl);
          svfloat32_t x0 = svdup_f32(a0[k]);
          svfloat32_t x1 = svdup_f32(a1[k]);
          svfloat32_t x2 = svdup_f32(a2[k]);
          svfloat32_t x3 = svdup_f32(a3[k]);
          c00 = svmla_f32_x(all, c00, x0, b0);
          c01 = svmla_f32_x(all, c01, x0, b1);
          c02 = svmla_f32_x(all, c02, x0, b2);
          c03 = svmla_f32_x(all, c03, x0, b3);
          c10 = svmla_f32_x(all, c10, x1, b0);
          c11 = svmla_f32_x(all, c11, x1, b1);
          c12 = svmla_f32_x(all, c12, x1, b2);
          c13 = svmla_f32_x(all, c13, x1, b3);
          c20 = svmla_f32_x(all, c20, x2, b0);
          c21 = svmla_f32_x(all, c21, x2, b1);
          c22 = svmla_f32_x(all, c22, x2, b2);
          c23 = svmla_f32_x(all, c23, x2, b3);
          c30 = svmla_f32_x(all, c30, x3, b0);
          c31 = svmla_f32_x(all, c31, x3, b1);
          c32 = svmla_f32_x(all, c32, x3, b2);
          c33 = svmla_f32_x(all, c33, x3, b3);
          bp += stride;
        }
        float* out = C + (size_t)i * (size_t)N + (size_t)n0 + j;
        svst1_f32(all, out, c00);
        svst1_f32(all, out + vl, c01);
        svst1_f32(all, out + 2 * vl, c02);
        svst1_f32(all, out + 3 * vl, c03);
        if (rows > 1) {
          float* o = out + (size_t)N;
          svst1_f32(all, o, c10);
          svst1_f32(all, o + vl, c11);
          svst1_f32(all, o + 2 * vl, c12);
          svst1_f32(all, o + 3 * vl, c13);
        }
        if (rows > 2) {
          float* o = out + (size_t)2 * (size_t)N;
          svst1_f32(all, o, c20);
          svst1_f32(all, o + vl, c21);
          svst1_f32(all, o + 2 * vl, c22);
          svst1_f32(all, o + 3 * vl, c23);
        }
        if (rows > 3) {
          float* o = out + (size_t)3 * (size_t)N;
          svst1_f32(all, o, c30);
          svst1_f32(all, o + vl, c31);
          svst1_f32(all, o + 2 * vl, c32);
          svst1_f32(all, o + 3 * vl, c33);
        }
      }
      for (; j < (size_t)count; j += block) {
        svfloat32_t c00 = svdup_f32(0.0f), c01 = svdup_f32(0.0f);
        svfloat32_t c10 = svdup_f32(0.0f), c11 = svdup_f32(0.0f);
        svfloat32_t c20 = svdup_f32(0.0f), c21 = svdup_f32(0.0f);
        svfloat32_t c30 = svdup_f32(0.0f), c31 = svdup_f32(0.0f);
        const float* bp = packed + j;
        for (int k = 0; k < K; ++k) {
          svfloat32_t b0 = svld1_f32(all, bp);
          svfloat32_t b1 = svld1_f32(all, bp + vl);
          svfloat32_t x0 = svdup_f32(a0[k]);
          svfloat32_t x1 = svdup_f32(a1[k]);
          svfloat32_t x2 = svdup_f32(a2[k]);
          svfloat32_t x3 = svdup_f32(a3[k]);
          c00 = svmla_f32_x(all, c00, x0, b0);
          c01 = svmla_f32_x(all, c01, x0, b1);
          c10 = svmla_f32_x(all, c10, x1, b0);
          c11 = svmla_f32_x(all, c11, x1, b1);
          c20 = svmla_f32_x(all, c20, x2, b0);
          c21 = svmla_f32_x(all, c21, x2, b1);
          c30 = svmla_f32_x(all, c30, x3, b0);
          c31 = svmla_f32_x(all, c31, x3, b1);
          bp += stride;
        }
        svbool_t p0 = svwhilelt_b32((uint64_t)j, (uint64_t)count);
        float* out = C + (size_t)i * (size_t)N + (size_t)n0 + j;
        svst1_f32(p0, out, c00);
        if (rows > 1) svst1_f32(p0, out + N, c10);
        if (rows > 2) svst1_f32(p0, out + (size_t)2 * (size_t)N, c20);
        if (rows > 3) svst1_f32(p0, out + (size_t)3 * (size_t)N, c30);
        if (j + vl < (size_t)count) {
          svbool_t p1 = svwhilelt_b32((uint64_t)(j + vl), (uint64_t)count);
          svst1_f32(p1, out + vl, c01);
          if (rows > 1) svst1_f32(p1, out + N + vl, c11);
          if (rows > 2) svst1_f32(p1, out + (size_t)2 * (size_t)N + vl, c21);
          if (rows > 3) svst1_f32(p1, out + (size_t)3 * (size_t)N + vl, c31);
        }
      }
    }
    n0 += count;
  }
  free(workspace);
#else
  scalar_gemm(A, B, C, M, N, K);
#endif
}
