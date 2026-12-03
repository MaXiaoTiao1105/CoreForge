#include <stddef.h>

/* 正确、可重新出发的 FP32 row-major GEMM 起点版本。 */
extern "C" void gemm_f32(const float *A, const float *B, float *C,
              int M, int N, int K) {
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
