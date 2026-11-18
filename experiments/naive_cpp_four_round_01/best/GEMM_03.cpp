#define CF_K_BLOCK 4
#define CF_N_VECTORS 4
#include <cstddef>
#include <cstdint>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

#define CF_K_BLOCK 4
#define CF_N_VECTORS 4

extern "C" void gemm_f32(const float *A, const float *B, float *C,
                         int M, int N, int K) {
  if (M <= 0 || N <= 0) return;
  const size_t n = static_cast<size_t>(N);
  const size_t kdim = K > 0 ? static_cast<size_t>(K) : 0;

  for (int i = 0; i < M; ++i) {
    float *crow = C + static_cast<size_t>(i) * n;
    if (K <= 0) {
      for (size_t j = 0; j < n; ++j) crow[j] = 0.0f;
      continue;
    }
    const float *arow = A + static_cast<size_t>(i) * kdim;

    for (size_t kb = 0; kb < kdim; kb += CF_K_BLOCK) {
      const size_t remaining = kdim - kb;
      const size_t kend = kb + (remaining < CF_K_BLOCK ? remaining : CF_K_BLOCK);
#if defined(__ARM_FEATURE_SVE)
      const size_t vl = svcntw();
      for (size_t j = 0; j < n; j += CF_N_VECTORS * vl) {
        const size_t j1 = j + vl;
        const size_t j2 = j + 2 * vl;
        const size_t j3 = j + 3 * vl;
        const svbool_t p0 = svwhilelt_b32(static_cast<uint64_t>(j), static_cast<uint64_t>(n));
        const svbool_t p1 = svwhilelt_b32(static_cast<uint64_t>(j1), static_cast<uint64_t>(n));
        const svbool_t p2 = svwhilelt_b32(static_cast<uint64_t>(j2), static_cast<uint64_t>(n));
        const svbool_t p3 = svwhilelt_b32(static_cast<uint64_t>(j3), static_cast<uint64_t>(n));
        const size_t o1 = j1 < n ? j1 : n;
        const size_t o2 = j2 < n ? j2 : n;
        const size_t o3 = j3 < n ? j3 : n;
        svfloat32_t c0 = svdup_f32(0.0f);
        svfloat32_t c1 = svdup_f32(0.0f);
        svfloat32_t c2 = svdup_f32(0.0f);
        svfloat32_t c3 = svdup_f32(0.0f);
        if (kb != 0) {
          c0 = svld1_f32(p0, crow + j);
          c1 = svld1_f32(p1, crow + o1);
          c2 = svld1_f32(p2, crow + o2);
          c3 = svld1_f32(p3, crow + o3);
        }

#define ACCUMULATE_ROW(KINDEX) do { \
          const size_t kk = (KINDEX); \
          const float *brow = B + kk * n; \
          const svfloat32_t av = svdup_f32(arow[kk]); \
          c0 = svmla_f32_x(p0, c0, av, svld1_f32(p0, brow + j)); \
          c1 = svmla_f32_x(p1, c1, av, svld1_f32(p1, brow + o1)); \
          c2 = svmla_f32_x(p2, c2, av, svld1_f32(p2, brow + o2)); \
          c3 = svmla_f32_x(p3, c3, av, svld1_f32(p3, brow + o3)); \
        } while (0)
        if (remaining >= CF_K_BLOCK) {
          ACCUMULATE_ROW(kb);
          ACCUMULATE_ROW(kb + 1);
          ACCUMULATE_ROW(kb + 2);
          ACCUMULATE_ROW(kb + 3);
        } else {
          for (size_t k = kb; k < kend; ++k) {
            ACCUMULATE_ROW(k);
          }
        }
#undef ACCUMULATE_ROW
        svst1_f32(p0, crow + j, c0);
        svst1_f32(p1, crow + o1, c1);
        svst1_f32(p2, crow + o2, c2);
        svst1_f32(p3, crow + o3, c3);
      }
#else
      for (size_t j = 0; j < n; ++j) {
        float acc = kb == 0 ? 0.0f : crow[j];
        if (remaining >= CF_K_BLOCK) {
          acc += arow[kb] * B[kb * n + j];
          acc += arow[kb + 1] * B[(kb + 1) * n + j];
          acc += arow[kb + 2] * B[(kb + 2) * n + j];
          acc += arow[kb + 3] * B[(kb + 3) * n + j];
        } else {
          for (size_t k = kb; k < kend; ++k)
            acc += arow[k] * B[k * n + j];
        }
        crow[j] = acc;
      }
#endif
    }
  }
}
