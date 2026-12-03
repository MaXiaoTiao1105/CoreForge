/* FP32 row-major GEMM; CF_BLOCK_N is supplied by the strategy grid. */
#include <stddef.h>
#ifndef CF_BLOCK_N
#define CF_BLOCK_N 64
#endif

void gemm_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) C[(size_t)i * N + j] = 0.0f;
        for (int jb = 0; jb < N; jb += CF_BLOCK_N) {
            int end = N - jb < CF_BLOCK_N ? N : jb + CF_BLOCK_N;
            for (int k = 0; k < K; ++k) {
                float a = A[(size_t)i * K + k];
                for (int j = jb; j < end; ++j)
                    C[(size_t)i * N + j] += a * B[(size_t)k * N + j];
            }
        }
    }
}
