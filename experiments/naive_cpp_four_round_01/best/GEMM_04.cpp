#define CF_ALIGNMENT 64
#define CF_MC 64
#define CF_MR 4
#define CF_NC 32
#define CF_NR 8
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void scalar_fallback(const float *A, const float *B, float *C,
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

static inline void kernel_4x8(const float *a0, const float *a1,
                              const float *a2, const float *a3,
                              const float *packed, float *c0, float *c1,
                              float *c2, float *c3, int K, int cols) {
  float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
  float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
  float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
  float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
  for (int k = 0; k < K; ++k) {
    const float32x4_t b0 = vld1q_f32(packed + (size_t)k * 32);
    const float32x4_t b1 = vld1q_f32(packed + (size_t)k * 32 + 4);
    const float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
    c00 = vfmaq_n_f32(c00, b0, x0);
    c01 = vfmaq_n_f32(c01, b1, x0);
    c10 = vfmaq_n_f32(c10, b0, x1);
    c11 = vfmaq_n_f32(c11, b1, x1);
    c20 = vfmaq_n_f32(c20, b0, x2);
    c21 = vfmaq_n_f32(c21, b1, x2);
    c30 = vfmaq_n_f32(c30, b0, x3);
    c31 = vfmaq_n_f32(c31, b1, x3);
  }
  if (cols == 8) {
    vst1q_f32(c0, c00); vst1q_f32(c0 + 4, c01);
    vst1q_f32(c1, c10); vst1q_f32(c1 + 4, c11);
    vst1q_f32(c2, c20); vst1q_f32(c2 + 4, c21);
    vst1q_f32(c3, c30); vst1q_f32(c3 + 4, c31);
  } else {
    float tmp[4][8];
    vst1q_f32(tmp[0], c00); vst1q_f32(tmp[0] + 4, c01);
    vst1q_f32(tmp[1], c10); vst1q_f32(tmp[1] + 4, c11);
    vst1q_f32(tmp[2], c20); vst1q_f32(tmp[2] + 4, c21);
    vst1q_f32(tmp[3], c30); vst1q_f32(tmp[3] + 4, c31);
    memcpy(c0, tmp[0], (size_t)cols * sizeof(float));
    memcpy(c1, tmp[1], (size_t)cols * sizeof(float));
    memcpy(c2, tmp[2], (size_t)cols * sizeof(float));
    memcpy(c3, tmp[3], (size_t)cols * sizeof(float));
  }
}

extern "C" void gemm_f32(const float *A, const float *B, float *C,
                         int M, int N, int K) {
  if (M <= 0 || N <= 0) return;
  if (K <= 0) {
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j)
        C[(size_t)i * (size_t)N + (size_t)j] = 0.0f;
    return;
  }

  void *workspace = nullptr;
  if ((size_t)K > SIZE_MAX / (32 * sizeof(float)) ||
      posix_memalign(&workspace, 64, (size_t)K * 32 * sizeof(float)) != 0) {
    scalar_fallback(A, B, C, M, N, K);
    return;
  }
  float *packed = static_cast<float *>(workspace);

  for (int jc = 0; jc < N; ) {
    const int nc = N - jc < 32 ? N - jc : 32;
    for (int k = 0; k < K; ++k) {
      float *dst = packed + (size_t)k * 32;
      memcpy(dst, B + (size_t)k * (size_t)N + (size_t)jc,
             (size_t)nc * sizeof(float));
      if (nc < 32)
        memset(dst + nc, 0, (size_t)(32 - nc) * sizeof(float));
    }

    for (int ic = 0; ic < M; ) {
      const int mc = M - ic < 64 ? M - ic : 64;
      int i = ic;
      for (; i + 4 <= ic + mc; i += 4) {
        const float *a0 = A + (size_t)i * (size_t)K;
        const float *a1 = a0 + K;
        const float *a2 = a1 + K;
        const float *a3 = a2 + K;
        float *c0 = C + (size_t)i * (size_t)N + (size_t)jc;
        float *c1 = c0 + N;
        float *c2 = c1 + N;
        float *c3 = c2 + N;
        for (int j = 0; j < nc; j += 8) {
          const int cols = nc - j < 8 ? nc - j : 8;
          kernel_4x8(a0, a1, a2, a3, packed + j,
                     c0 + j, c1 + j, c2 + j, c3 + j, K, cols);
        }
      }
      for (; i < ic + mc; ++i) {
        const float *a = A + (size_t)i * (size_t)K;
        float *c = C + (size_t)i * (size_t)N + (size_t)jc;
        for (int j = 0; j < nc; ++j) {
          float acc = 0.0f;
          for (int k = 0; k < K; ++k)
            acc += a[k] * packed[(size_t)k * 32 + (size_t)j];
          c[j] = acc;
        }
      }
      ic += mc;
    }
    jc += nc;
  }
  free(workspace);
}
