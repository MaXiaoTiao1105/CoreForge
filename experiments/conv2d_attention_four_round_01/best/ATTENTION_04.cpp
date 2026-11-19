#define CF_KEY_BLOCK 256
#define CF_KEY_BLOCK 256

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

static bool run_gqa_sve(const float* Q, const float* K, const float* V, float* O,
                        int B, int Hq, int Hkv, int Lq, int Lkv, int D,
                        int causal, int mask_len) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || Lkv < 0 || Lq != 1 || D != 128 ||
        causal != 0 || mask_len != 0 || Hq / 4 != Hkv || Hq % 4 != 0) {
        return false;
    }

    constexpr int block_size = CF_KEY_BLOCK;
    const int lanes = static_cast<int>(svcntw());
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const svbool_t all = svptrue_b32();
    float scores[4][block_size];

    for (int batch = 0; batch < B; ++batch) {
        for (int kh = 0; kh < Hkv; ++kh) {
            const size_t qbase = (static_cast<size_t>(batch) * Hq + kh * 4) * D;
            const size_t kvbase = (static_cast<size_t>(batch) * Hkv + kh) * Lkv * D;
            float* out[4] = {O + qbase, O + qbase + D, O + qbase + 2 * D, O + qbase + 3 * D};
            float maxima[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
            float totals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int h = 0; h < 4; ++h) std::fill_n(out[h], D, 0.0f);

            for (int start = 0; start < Lkv; start += block_size) {
                const int count = std::min(block_size, Lkv - start);
                float block_max[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
                for (int k = 0; k < count; ++k) {
                    svfloat32_t a0 = svdup_f32(0.0f);
                    svfloat32_t a1 = svdup_f32(0.0f);
                    svfloat32_t a2 = svdup_f32(0.0f);
                    svfloat32_t a3 = svdup_f32(0.0f);
                    const float* kp = K + kvbase + static_cast<size_t>(start + k) * D;
                    for (int d = 0; d < D; d += lanes) {
                        const svbool_t pg = svwhilelt_b32(static_cast<uint64_t>(d), static_cast<uint64_t>(D));
                        const svfloat32_t kv = svld1_f32(pg, kp + d);
                        const svfloat32_t q0 = svld1_f32(pg, Q + qbase + d);
                        const svfloat32_t q1 = svld1_f32(pg, Q + qbase + D + d);
                        const svfloat32_t q2 = svld1_f32(pg, Q + qbase + 2 * D + d);
                        const svfloat32_t q3 = svld1_f32(pg, Q + qbase + 3 * D + d);
                        a0 = svmla_f32_x(all, a0, q0, kv);
                        a1 = svmla_f32_x(all, a1, q1, kv);
                        a2 = svmla_f32_x(all, a2, q2, kv);
                        a3 = svmla_f32_x(all, a3, q3, kv);
                    }
                    scores[0][k] = svaddv_f32(all, a0) * scale;
                    scores[1][k] = svaddv_f32(all, a1) * scale;
                    scores[2][k] = svaddv_f32(all, a2) * scale;
                    scores[3][k] = svaddv_f32(all, a3) * scale;
                    for (int h = 0; h < 4; ++h) block_max[h] = std::max(block_max[h], scores[h][k]);
                }

                float rescale[4];
                for (int h = 0; h < 4; ++h) {
                    const float next_max = std::max(maxima[h], block_max[h]);
                    if (next_max == neg_inf) {
                        rescale[h] = 1.0f;
                        for (int k = 0; k < count; ++k) scores[h][k] = 0.0f;
                        continue;
                    }
                    rescale[h] = maxima[h] == neg_inf ? 0.0f : std::exp(maxima[h] - next_max);
                    float total = totals[h] * rescale[h];
                    for (int k = 0; k < count; ++k) {
                        const float weight = std::exp(scores[h][k] - next_max);
                        scores[h][k] = weight;
                        total += weight;
                    }
                    totals[h] = total;
                    maxima[h] = next_max;
                }

                for (int d = 0; d < D; d += lanes) {
                    const svbool_t pg = svwhilelt_b32(static_cast<uint64_t>(d), static_cast<uint64_t>(D));
                    svfloat32_t o0 = svmul_n_f32_x(pg, svld1_f32(pg, out[0] + d), rescale[0]);
                    svfloat32_t o1 = svmul_n_f32_x(pg, svld1_f32(pg, out[1] + d), rescale[1]);
                    svfloat32_t o2 = svmul_n_f32_x(pg, svld1_f32(pg, out[2] + d), rescale[2]);
                    svfloat32_t o3 = svmul_n_f32_x(pg, svld1_f32(pg, out[3] + d), rescale[3]);
                    for (int k = 0; k < count; ++k) {
                        const svfloat32_t value = svld1_f32(pg, V + kvbase + static_cast<size_t>(start + k) * D + d);
                        o0 = svmla_f32_x(pg, o0, svdup_f32(scores[0][k]), value);
                        o1 = svmla_f32_x(pg, o1, svdup_f32(scores[1][k]), value);
                        o2 = svmla_f32_x(pg, o2, svdup_f32(scores[2][k]), value);
                        o3 = svmla_f32_x(pg, o3, svdup_f32(scores[3][k]), value);
                    }
                    svst1_f32(pg, out[0] + d, o0);
                    svst1_f32(pg, out[1] + d, o1);
                    svst1_f32(pg, out[2] + d, o2);
                    svst1_f32(pg, out[3] + d, o3);
                }
            }
            for (int h = 0; h < 4; ++h) {
                if (totals[h] != 0.0f) {
                    const float inverse = 1.0f / totals[h];
                    for (int d = 0; d < D; d += lanes) {
                        const svbool_t pg = svwhilelt_b32(static_cast<uint64_t>(d), static_cast<uint64_t>(D));
                        svst1_f32(pg, out[h] + d, svmul_n_f32_x(pg, svld1_f32(pg, out[h] + d), inverse));
                    }
                }
            }
        }
    }
    return true;
}
#endif

extern "C" void sdpa_f32(const float* Q, const float* K, const float* V,
                         const float* Mask, float* O, int B, int Hq, int Hkv,
                         int Lq, int Lkv, int D, int causal, int mask_len) {
#if defined(__ARM_FEATURE_SVE)
    if (run_gqa_sve(Q, K, V, O, B, Hq, Hkv, Lq, Lkv, D, causal, mask_len)) return;
#endif
    if (B <= 0 || Hkv <= 0 || Hq <= 0 || Lq <= 0 || Lkv < 0 || D <= 0) return;
    const int group = Hq / Hkv;
    if (group <= 0 || Hq % Hkv != 0) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int batch = 0; batch < B; ++batch) {
        for (int head = 0; head < Hq; ++head) {
            const int kvhead = head / group;
            const size_t kvbase = (static_cast<size_t>(batch) * Hkv + kvhead) * Lkv * D;
            for (int query = 0; query < Lq; ++query) {
                const size_t qbase = ((static_cast<size_t>(batch) * Hq + head) * Lq + query) * D;
                float* output = O + qbase;
                std::fill_n(output, D, 0.0f);
                float maximum = neg_inf;
                float total = 0.0f;
                const int keys = causal ? std::min(query + 1, Lkv) : Lkv;
                for (int key = 0; key < keys; ++key) {
                    const size_t offset = kvbase + static_cast<size_t>(key) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += Q[qbase + d] * K[offset + d];
                    const float score = dot * scale + (mask_len ? Mask[key] : 0.0f);
                    if (score == neg_inf) continue;
                    const float next_max = std::max(maximum, score);
                    const float old_scale = maximum == neg_inf ? 0.0f : std::exp(maximum - next_max);
                    const float weight = std::exp(score - next_max);
                    total = total * old_scale + weight;
                    for (int d = 0; d < D; ++d) output[d] = output[d] * old_scale + weight * V[offset + d];
                    maximum = next_max;
                }
                if (total != 0.0f) {
                    const float inverse = 1.0f / total;
                    for (int d = 0; d < D; ++d) output[d] *= inverse;
                }
            }
        }
    }
}
