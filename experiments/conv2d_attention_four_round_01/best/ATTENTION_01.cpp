#define CF_QUERY_BLOCK 4
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static void generic_sdpa(const float* Q, const float* K, const float* V,
                         const float* Mask, float* O, int B, int Hq, int Hkv,
                         int Lq, int Lkv, int D, int causal, int mask_len) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int heads_per_kv = Hq / Hkv;
    float* scores = static_cast<float*>(std::malloc(static_cast<std::size_t>(Lkv) * sizeof(float)));
    if (!scores && Lkv != 0) return;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < Hq; ++h) {
            const int kh = h / heads_per_kv;
            const std::size_t kvbase = (static_cast<std::size_t>(b) * Hkv + kh) * Lkv * D;
            for (int q = 0; q < Lq; ++q) {
                const std::size_t qo = ((static_cast<std::size_t>(b) * Hq + h) * Lq + q) * D;
                const int keys = causal ? std::min(q + 1, Lkv) : Lkv;
                float maximum = neg_inf;
                for (int k = 0; k < keys; ++k) {
                    const float* kp = K + kvbase + static_cast<std::size_t>(k) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += Q[qo + d] * kp[d];
                    const float x = dot * scale + (mask_len ? Mask[k] : 0.0f);
                    scores[k] = x;
                    maximum = std::max(maximum, x);
                }
                float* out = O + qo;
                std::fill_n(out, D, 0.0f);
                if (maximum == neg_inf) continue;
                float total = 0.0f;
                for (int k = 0; k < keys; ++k) {
                    scores[k] = std::exp(scores[k] - maximum);
                    total += scores[k];
                }
                for (int k = 0; k < keys; ++k) scores[k] /= total;
                for (int k = 0; k < keys; ++k) {
                    const float p = scores[k];
                    const float* vp = V + kvbase + static_cast<std::size_t>(k) * D;
                    for (int d = 0; d < D; ++d) out[d] += p * vp[d];
                }
            }
        }
    }
    std::free(scores);
}

#if defined(__ARM_FEATURE_SVE)
static void vector_exp_row(float* s, int len, float maximum, std::size_t vl) {
    for (std::size_t k = 0; k < static_cast<std::size_t>(len); k += vl) {
        const svbool_t pg = svwhilelt_b32(static_cast<uint64_t>(k), static_cast<uint64_t>(len));
        const svfloat32_t x = svsub_n_f32_x(pg, svld1_f32(pg, s + k), maximum);
        const svfloat32_t nf = svrintn_f32_x(pg, svmul_n_f32_x(pg, x, 1.4426950408889634f));
        const svint32_t ni = svcvt_s32_f32_x(pg, nf);
        svfloat32_t r = svmla_n_f32_x(pg, x, nf, -0.693145751953125f);
        r = svmla_n_f32_x(pg, r, nf, -1.428606765330187e-6f);
        svfloat32_t p = svdup_f32(1.0f / 720.0f);
        p = svmla_f32_x(pg, svdup_f32(1.0f / 120.0f), p, r);
        p = svmla_f32_x(pg, svdup_f32(1.0f / 24.0f), p, r);
        p = svmla_f32_x(pg, svdup_f32(1.0f / 6.0f), p, r);
        p = svmla_f32_x(pg, svdup_f32(0.5f), p, r);
        p = svmla_f32_x(pg, svdup_f32(1.0f), p, r);
        p = svmla_f32_x(pg, svdup_f32(1.0f), p, r);
        const svint32_t biased = svadd_n_s32_x(pg, ni, 127);
        const svint32_t bits = svlsl_n_s32_x(pg, biased, 23);
        const svfloat32_t power = svreinterpret_f32_s32(bits);
        svst1_f32(pg, s + k, svmul_f32_x(pg, p, power));
    }
}

static bool target_sdpa(const float* Q, const float* K, const float* V, float* O,
                        int B, int Hq, int Hkv, int Lq, int Lkv, int D) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int heads_per_kv = Hq / Hkv;
    const std::size_t vl = svcntw();
    float* kt = static_cast<float*>(std::malloc(static_cast<std::size_t>(D) * Lkv * sizeof(float)));
    float* scratch = static_cast<float*>(std::malloc(static_cast<std::size_t>(4) * Lkv * sizeof(float)));
    if (!kt || !scratch) {
        std::free(kt);
        std::free(scratch);
        return false;
    }
    float* s0 = scratch;
    float* s1 = s0 + Lkv;
    float* s2 = s1 + Lkv;
    float* s3 = s2 + Lkv;
    for (int b = 0; b < B; ++b) {
        for (int kh = 0; kh < Hkv; ++kh) {
            const std::size_t kvbase = (static_cast<std::size_t>(b) * Hkv + kh) * Lkv * D;
            const float* kb = K + kvbase;
            const float* vb = V + kvbase;
            for (int k = 0; k < Lkv; ++k)
                for (int d = 0; d < D; ++d)
                    kt[static_cast<std::size_t>(d) * Lkv + k] = kb[static_cast<std::size_t>(k) * D + d];
            for (int hi = 0; hi < heads_per_kv; ++hi) {
                const int h = kh * heads_per_kv + hi;
                const std::size_t headbase = (static_cast<std::size_t>(b) * Hq + h) * Lq * D;
                for (int q = 0; q < Lq; q += 4) {
                    const float* q0 = Q + headbase + static_cast<std::size_t>(q) * D;
                    const float* q1 = q0 + D;
                    const float* q2 = q1 + D;
                    const float* q3 = q2 + D;
                    for (std::size_t k = 0; k < static_cast<std::size_t>(Lkv); k += vl) {
                        const svbool_t pg = svwhilelt_b32(static_cast<uint64_t>(k), static_cast<uint64_t>(Lkv));
                        svfloat32_t a0 = svdup_f32(0.0f);
                        svfloat32_t a1 = svdup_f32(0.0f);
                        svfloat32_t a2 = svdup_f32(0.0f);
                        svfloat32_t a3 = svdup_f32(0.0f);
                        for (int d = 0; d < D; ++d) {
                            const svfloat32_t kval = svld1_f32(pg, kt + static_cast<std::size_t>(d) * Lkv + k);
                            a0 = svmla_f32_x(pg, a0, svdup_f32(q0[d]), kval);
                            a1 = svmla_f32_x(pg, a1, svdup_f32(q1[d]), kval);
                            a2 = svmla_f32_x(pg, a2, svdup_f32(q2[d]), kval);
                            a3 = svmla_f32_x(pg, a3, svdup_f32(q3[d]), kval);
                        }
                        svst1_f32(pg, s0 + k, a0);
                        svst1_f32(pg, s1 + k, a1);
                        svst1_f32(pg, s2 + k, a2);
                        svst1_f32(pg, s3 + k, a3);
                    }
                    for (int r = 0; r < 4; ++r) {
                        float* s = scratch + static_cast<std::size_t>(r) * Lkv;
                        float maximum = neg_inf;
                        for (int k = 0; k < Lkv; ++k) {
                            s[k] *= scale;
                            maximum = std::max(maximum, s[k]);
                        }
                        if (maximum == neg_inf) {
                            std::fill_n(s, Lkv, 0.0f);
                            continue;
                        }
                        bool safe = std::isfinite(maximum);
                        if (safe) {
                            for (int k = 0; k < Lkv; ++k) {
                                const float x = s[k] - maximum;
                                if (!(x >= -80.0f && x <= 0.0f)) {
                                    safe = false;
                                    break;
                                }
                            }
                        }
                        float total = 0.0f;
                        if (safe) {
                            vector_exp_row(s, Lkv, maximum, vl);
                            for (int k = 0; k < Lkv; ++k) total += s[k];
                        } else {
                            for (int k = 0; k < Lkv; ++k) {
                                s[k] = std::exp(s[k] - maximum);
                                total += s[k];
                            }
                        }
                        const float inv = 1.0f / total;
                        for (int k = 0; k < Lkv; ++k) s[k] *= inv;
                    }
                    float* o0 = O + headbase + static_cast<std::size_t>(q) * D;
                    float* o1 = o0 + D;
                    float* o2 = o1 + D;
                    float* o3 = o2 + D;
                    for (std::size_t d = 0; d < static_cast<std::size_t>(D); d += vl) {
                        const svbool_t pg = svwhilelt_b32(static_cast<uint64_t>(d), static_cast<uint64_t>(D));
                        svfloat32_t a0 = svdup_f32(0.0f);
                        svfloat32_t a1 = svdup_f32(0.0f);
                        svfloat32_t a2 = svdup_f32(0.0f);
                        svfloat32_t a3 = svdup_f32(0.0f);
                        for (int k = 0; k < Lkv; ++k) {
                            const svfloat32_t value = svld1_f32(pg, vb + static_cast<std::size_t>(k) * D + d);
                            a0 = svmla_f32_x(pg, a0, svdup_f32(s0[k]), value);
                            a1 = svmla_f32_x(pg, a1, svdup_f32(s1[k]), value);
                            a2 = svmla_f32_x(pg, a2, svdup_f32(s2[k]), value);
                            a3 = svmla_f32_x(pg, a3, svdup_f32(s3[k]), value);
                        }
                        svst1_f32(pg, o0 + d, a0);
                        svst1_f32(pg, o1 + d, a1);
                        svst1_f32(pg, o2 + d, a2);
                        svst1_f32(pg, o3 + d, a3);
                    }
                }
            }
        }
    }
    std::free(scratch);
    std::free(kt);
    return true;
}
#endif

extern "C" void sdpa_f32(const float* Q, const float* K, const float* V,
                         const float* Mask, float* O, int B, int Hq, int Hkv,
                         int Lq, int Lkv, int D, int causal, int mask_len) {
#if defined(__ARM_FEATURE_SVE)
    if (B == 1 && Hq == 12 && Hkv == 12 && Lq == 384 && Lkv == 384 &&
        D == 64 && causal == 0 && mask_len == 0) {
        if (target_sdpa(Q, K, V, O, B, Hq, Hkv, Lq, Lkv, D)) return;
    }
#endif
    generic_sdpa(Q, K, V, Mask, O, B, Hq, Hkv, Lq, Lkv, D, causal, mask_len);
}
