#define CF_ALIGN 64
#define CF_MR 6
#define CF_NV 4
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static void scalar_gemm(const float* A, const float* B, float* C,
                        int M, int N, int K) {
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += A[static_cast<size_t>(i) * static_cast<size_t>(K) + k] *
               B[static_cast<size_t>(k) * static_cast<size_t>(N) + j];
      }
      C[static_cast<size_t>(i) * static_cast<size_t>(N) + j] = acc;
    }
  }
}

#if defined(__ARM_FEATURE_SVE)
__attribute__((noinline, noclone))
static float* allocate_panel(size_t ksize, size_t width) {
  size_t elements, bytes;
  if (__builtin_mul_overflow(ksize, width, &elements) ||
      __builtin_mul_overflow(elements, sizeof(float), &bytes))
    return nullptr;
  void* allocation = nullptr;
  if (posix_memalign(&allocation, 64, bytes) != 0) return nullptr;
  return static_cast<float*>(allocation);
}
#endif

extern "C" void gemm_f32(const float* A, const float* B, float* C,
                         int M, int N, int K) {
  if (M <= 0 || N <= 0) return;
  if (K <= 0) {
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j)
        C[static_cast<size_t>(i) * static_cast<size_t>(N) + j] = 0.0f;
    return;
  }
#if defined(__ARM_FEATURE_SVE)
  const size_t vl = svcntw();
  const size_t width = 4 * vl;
  const size_t ksize = static_cast<size_t>(K);
  const size_t ns = static_cast<size_t>(N);
  float* packed = allocate_panel(ksize, width);
  if (!packed) {
    scalar_gemm(A, B, C, M, N, K);
    return;
  }
  const svbool_t all = svptrue_b32();
  for (size_t col = 0; col < ns; col += width) {
    const size_t remaining = ns - col;
    const svbool_t p0 = svwhilelt_b32(uint64_t(0), static_cast<uint64_t>(remaining));
    const svbool_t p1 = svwhilelt_b32(static_cast<uint64_t>(vl), static_cast<uint64_t>(remaining));
    const svbool_t p2 = svwhilelt_b32(static_cast<uint64_t>(2 * vl), static_cast<uint64_t>(remaining));
    const svbool_t p3 = svwhilelt_b32(static_cast<uint64_t>(3 * vl), static_cast<uint64_t>(remaining));
    for (int k = 0; k < K; ++k) {
      const float* src = B + static_cast<size_t>(k) * ns + col;
      float* dst = packed + static_cast<size_t>(k) * width;
      svfloat32_t b0 = svld1_f32(p0, src);
      svfloat32_t b1 = svdup_f32(0.0f);
      svfloat32_t b2 = svdup_f32(0.0f);
      svfloat32_t b3 = svdup_f32(0.0f);
      if (remaining > vl) b1 = svld1_f32(p1, src + vl);
      if (remaining > 2 * vl) b2 = svld1_f32(p2, src + 2 * vl);
      if (remaining > 3 * vl) b3 = svld1_f32(p3, src + 3 * vl);
      svst1_f32(all, dst, b0);
      svst1_f32(all, dst + vl, b1);
      svst1_f32(all, dst + 2 * vl, b2);
      svst1_f32(all, dst + 3 * vl, b3);
    }
    for (int row = 0; row < M; row += 6) {
      const int rows = M - row < 6 ? M - row : 6;
      const float* a0 = A + static_cast<size_t>(row) * ksize;
      const float* a1 = rows > 1 ? a0 + ksize : a0;
      const float* a2 = rows > 2 ? a0 + 2 * ksize : a0;
      const float* a3 = rows > 3 ? a0 + 3 * ksize : a0;
      const float* a4 = rows > 4 ? a0 + 4 * ksize : a0;
      const float* a5 = rows > 5 ? a0 + 5 * ksize : a0;
#define DECL_ROW(R) \
      svfloat32_t c##R##0 = svdup_f32(0.0f), c##R##1 = svdup_f32(0.0f); \
      svfloat32_t c##R##2 = svdup_f32(0.0f), c##R##3 = svdup_f32(0.0f)
      DECL_ROW(0); DECL_ROW(1); DECL_ROW(2);
      DECL_ROW(3); DECL_ROW(4); DECL_ROW(5);
#undef DECL_ROW
      for (int k = 0; k < K; ++k) {
        const float* bp = packed + static_cast<size_t>(k) * width;
        svfloat32_t b0 = svld1_f32(all, bp);
        svfloat32_t b1 = svld1_f32(all, bp + vl);
        svfloat32_t b2 = svld1_f32(all, bp + 2 * vl);
        svfloat32_t b3 = svld1_f32(all, bp + 3 * vl);
#define UPDATE_ROW(R) do { \
        svfloat32_t x = svdup_f32(a##R[k]); \
        c##R##0 = svmla_f32_x(all, c##R##0, x, b0); \
        c##R##1 = svmla_f32_x(all, c##R##1, x, b1); \
        c##R##2 = svmla_f32_x(all, c##R##2, x, b2); \
        c##R##3 = svmla_f32_x(all, c##R##3, x, b3); \
      } while (0)
        UPDATE_ROW(0); UPDATE_ROW(1); UPDATE_ROW(2);
        UPDATE_ROW(3); UPDATE_ROW(4); UPDATE_ROW(5);
#undef UPDATE_ROW
      }
#define STORE_ROW(R) do { \
        if (rows > (R)) { \
          float* out = C + (static_cast<size_t>(row) + (R)) * ns + col; \
          svst1_f32(p0, out, c##R##0); \
          if (remaining > vl) svst1_f32(p1, out + vl, c##R##1); \
          if (remaining > 2 * vl) svst1_f32(p2, out + 2 * vl, c##R##2); \
          if (remaining > 3 * vl) svst1_f32(p3, out + 3 * vl, c##R##3); \
        } \
      } while (0)
      STORE_ROW(0); STORE_ROW(1); STORE_ROW(2);
      STORE_ROW(3); STORE_ROW(4); STORE_ROW(5);
#undef STORE_ROW
    }
  }
  std::free(packed);
#else
  scalar_gemm(A, B, C, M, N, K);
#endif
}
