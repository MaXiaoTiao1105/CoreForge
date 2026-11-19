#define CF_QUERY_BLOCK 8
#define CF_VALUE_D_TILE 8
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <arm_neon.h>

extern "C" void sdpa_f32(const float* Q, const float* K, const float* V,
                         const float* Mask, float* O, int B, int Hq, int Hkv,
                         int Lq, int Lkv, int D, int causal, int mask_len) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || Lq <= 0 || Lkv < 0 || D <= 0) return;
    const int heads_per_kv = Hq / Hkv;
    if (heads_per_kv <= 0) return;
    constexpr int QB = 8;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const std::size_t stride = static_cast<std::size_t>(Lkv);
    float* workspace = static_cast<float*>(std::malloc(sizeof(float) * QB * (stride ? stride : 1)));
    if (!workspace) return;

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < Hq; ++h) {
            const int kh = h / heads_per_kv;
            const std::size_t qo = (static_cast<std::size_t>(b) * Hq + h) * Lq * D;
            const std::size_t ko = (static_cast<std::size_t>(b) * Hkv + kh) * Lkv * D;
            for (int q0 = 0; q0 < Lq; q0 += QB) {
                const int nq = std::min(QB, Lq - q0);
                const int end = causal ? std::min(Lkv, q0 + nq) : Lkv;
                const float* qp[QB];
                int limits[QB];
                for (int r = 0; r < QB; ++r) {
                    qp[r] = Q + qo + static_cast<std::size_t>(q0 + std::min(r, nq - 1)) * D;
                    limits[r] = r < nq ? (causal ? std::min(Lkv, q0 + r + 1) : Lkv) : 0;
                }

                // Stage 1: score rows, with K reused across the query block.
                for (int key = 0; key < end; ++key) {
                    const float* kp = K + ko + static_cast<std::size_t>(key) * D;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                    float32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
                    int d = 0;
                    for (; d + 4 <= D; d += 4) {
                        const float32x4_t kv = vld1q_f32(kp + d);
                        a0 = vfmaq_f32(a0, kv, vld1q_f32(qp[0] + d));
                        a1 = vfmaq_f32(a1, kv, vld1q_f32(qp[1] + d));
                        a2 = vfmaq_f32(a2, kv, vld1q_f32(qp[2] + d));
                        a3 = vfmaq_f32(a3, kv, vld1q_f32(qp[3] + d));
                        a4 = vfmaq_f32(a4, kv, vld1q_f32(qp[4] + d));
                        a5 = vfmaq_f32(a5, kv, vld1q_f32(qp[5] + d));
                        a6 = vfmaq_f32(a6, kv, vld1q_f32(qp[6] + d));
                        a7 = vfmaq_f32(a7, kv, vld1q_f32(qp[7] + d));
                    }
                    float dots[QB] = {vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3),
                                      vaddvq_f32(a4), vaddvq_f32(a5), vaddvq_f32(a6), vaddvq_f32(a7)};
                    for (; d < D; ++d) {
                        const float kv = kp[d];
                        for (int r = 0; r < nq; ++r) dots[r] += qp[r][d] * kv;
                    }
                    const float mask = mask_len ? Mask[key] : 0.0f;
                    for (int r = 0; r < nq; ++r)
                        if (key < limits[r]) workspace[static_cast<std::size_t>(r) * stride + key] = dots[r] * scale + mask;
                }

                // Stage 2: stable softmax, in place; causal tail weights are zero.
                for (int r = 0; r < nq; ++r) {
                    float* row = workspace + static_cast<std::size_t>(r) * stride;
                    const int limit = limits[r];
                    float maximum = neg_inf;
                    for (int key = 0; key < limit; ++key) maximum = std::max(maximum, row[key]);
                    if (maximum == neg_inf) {
                        std::fill(row, row + end, 0.0f);
                        continue;
                    }
                    float sum = 0.0f;
                    for (int key = 0; key < limit; ++key) {
                        const float x = row[key] == neg_inf ? 0.0f : std::exp(row[key] - maximum);
                        row[key] = x;
                        sum += x;
                    }
                    const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
                    for (int key = 0; key < limit; ++key) row[key] *= inv;
                    std::fill(row + limit, row + end, 0.0f);
                }

                // Stage 3: retain eight consecutive output dimensions in registers.
                int d = 0;
                for (; d + 8 <= D; d += 8) {
                    float32x4_t a0 = vdupq_n_f32(0.0f), b0 = a0;
                    float32x4_t a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
                    float32x4_t a4 = a0, b4 = a0, a5 = a0, b5 = a0, a6 = a0, b6 = a0, a7 = a0, b7 = a0;
                    for (int key = 0; key < end; ++key) {
                        const float* vp = V + ko + static_cast<std::size_t>(key) * D + d;
                        const float32x4_t v0 = vld1q_f32(vp);
                        const float32x4_t v1 = vld1q_f32(vp + 4);
#define ACCUM(R) do { if (nq > (R)) { const float w = workspace[static_cast<std::size_t>(R) * stride + key]; if (w != 0.0f) { a##R = vfmaq_n_f32(a##R, v0, w); b##R = vfmaq_n_f32(b##R, v1, w); } } } while (0)
                        ACCUM(0); ACCUM(1); ACCUM(2); ACCUM(3);
                        ACCUM(4); ACCUM(5); ACCUM(6); ACCUM(7);
#undef ACCUM
                    }
#define STORE(R) do { if (nq > (R)) { float* dst = O + qo + static_cast<std::size_t>(q0 + (R)) * D + d; vst1q_f32(dst, a##R); vst1q_f32(dst + 4, b##R); } } while (0)
                    STORE(0); STORE(1); STORE(2); STORE(3);
                    STORE(4); STORE(5); STORE(6); STORE(7);
#undef STORE
                }
                for (; d < D; ++d) {
                    float accum[QB] = {};
                    for (int key = 0; key < end; ++key) {
                        const float v = V[ko + static_cast<std::size_t>(key) * D + d];
                        for (int r = 0; r < nq; ++r) {
                            const float w = workspace[static_cast<std::size_t>(r) * stride + key];
                            if (w != 0.0f) accum[r] += w * v;
                        }
                    }
                    for (int r = 0; r < nq; ++r)
                        O[qo + static_cast<std::size_t>(q0 + r) * D + d] = accum[r];
                }
            }
        }
    }
    std::free(workspace);
}
