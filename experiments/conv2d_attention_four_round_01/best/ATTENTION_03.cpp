#define CF_KEY_BLOCK 4
#define CF_VALUE_VECTORS 4
#include <math.h>
#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

static void exp_scores_sve(float* scores, int keys, float maximum) {
    const uint64_t vl = svcntw();
    const svfloat32_t vmax = svdup_f32(maximum);
    for (uint64_t i = 0; i < (uint64_t)keys; i += vl) {
        const svbool_t pg = svwhilelt_b32(i, (uint64_t)keys);
        const svfloat32_t x = svsub_f32_x(pg, svld1_f32(pg, scores + i), vmax);
        const svfloat32_t ax = svabs_f32_x(pg, x);
        const svbool_t finite = svcmple_n_f32(pg, ax, FLT_MAX);
        if (svcntp_b32(pg, finite) != svcntp_b32(pg, pg)) {
            uint64_t end = i + vl;
            if (end > (uint64_t)keys) end = (uint64_t)keys;
            for (uint64_t j = i; j < end; ++j)
                scores[j] = expf(scores[j] - maximum);
            continue;
        }
        const svbool_t keep = svcmpge_n_f32(pg, x, -80.0f);
        const svfloat32_t xc = svmax_n_f32_x(pg, x, -80.0f);
        svfloat32_t nf = svmul_n_f32_x(pg, xc, 1.4426950408889634f);
        nf = svrinta_f32_x(pg, nf);
        svfloat32_t r = svmla_f32_x(pg, xc, nf, svdup_f32(-0.693145751953125f));
        r = svmla_f32_x(pg, r, nf, svdup_f32(-1.428606765330187e-6f));
        svfloat32_t p = svdup_f32(1.0f / 720.0f);
        p = svmla_f32_x(pg, svdup_f32(1.0f / 120.0f), p, r);
        p = svmla_f32_x(pg, svdup_f32(1.0f / 24.0f), p, r);
        p = svmla_f32_x(pg, svdup_f32(1.0f / 6.0f), p, r);
        p = svmla_f32_x(pg, svdup_f32(0.5f), p, r);
        p = svmla_f32_x(pg, svdup_f32(1.0f), p, r);
        p = svmla_f32_x(pg, svdup_f32(1.0f), p, r);
        svint32_t n = svcvt_s32_f32_x(pg, nf);
        n = svadd_n_s32_x(pg, n, 127);
        n = svlsl_n_s32_x(pg, n, 23);
        const svfloat32_t power = svreinterpret_f32_s32(n);
        const svfloat32_t result = svmul_f32_x(pg, p, power);
        svst1_f32(pg, scores + i, svsel_f32(keep, result, svdup_f32(0.0f)));
    }
}
#endif

extern "C" void sdpa_f32(const float* Q, const float* K, const float* V,
                         const float* Mask, float* O, int B, int Hq, int Hkv,
                         int Lq, int Lkv, int D, int causal, int mask_len) {
    const float scale = 1.0f / sqrtf((float)D);
    const float neg_inf = -INFINITY;
    const int queries_per_kv_head = Hq / Hkv;
    const size_t score_count = (Lkv > 0) ? (size_t)Lkv : (size_t)1;
    float* scores = (float*)malloc(score_count * sizeof(float));
    if (scores == NULL) return;

    for (int batch = 0; batch < B; ++batch) {
        for (int head = 0; head < Hq; ++head) {
            const int kv_head = head / queries_per_kv_head;
            const size_t kv_offset = ((size_t)batch * (size_t)Hkv + (size_t)kv_head) * (size_t)Lkv * (size_t)D;
            for (int query = 0; query < Lq; ++query) {
                const size_t q_offset = (((size_t)batch * (size_t)Hq + (size_t)head) * (size_t)Lq + (size_t)query) * (size_t)D;
                const float* q = Q + q_offset;
                const float* kbase = K + kv_offset;
                const float* vbase = V + kv_offset;
                float* output = O + q_offset;
                int keys = causal ? query + 1 : Lkv;
                if (keys > Lkv) keys = Lkv;
                float maximum = neg_inf;
                int key = 0;
#if defined(__ARM_FEATURE_SVE)
                if (D == 128) {
                    const uint64_t vl = svcntw();
                    const svbool_t all = svptrue_b32();
                    for (; key + 4 <= keys; key += 4) {
                        const float* k0 = kbase + (size_t)key * (size_t)D;
                        const float* k1 = k0 + D;
                        const float* k2 = k1 + D;
                        const float* k3 = k2 + D;
                        svfloat32_t a0 = svdup_f32(0.0f);
                        svfloat32_t a1 = svdup_f32(0.0f);
                        svfloat32_t a2 = svdup_f32(0.0f);
                        svfloat32_t a3 = svdup_f32(0.0f);
                        for (uint64_t d = 0; d < (uint64_t)D; d += vl) {
                            const svbool_t pg = svwhilelt_b32(d, (uint64_t)D);
                            const svfloat32_t qv = svld1_f32(pg, q + d);
                            a0 = svmla_f32_x(pg, a0, qv, svld1_f32(pg, k0 + d));
                            a1 = svmla_f32_x(pg, a1, qv, svld1_f32(pg, k1 + d));
                            a2 = svmla_f32_x(pg, a2, qv, svld1_f32(pg, k2 + d));
                            a3 = svmla_f32_x(pg, a3, qv, svld1_f32(pg, k3 + d));
                        }
                        float s0 = svaddv_f32(all, a0) * scale;
                        float s1 = svaddv_f32(all, a1) * scale;
                        float s2 = svaddv_f32(all, a2) * scale;
                        float s3 = svaddv_f32(all, a3) * scale;
                        if (mask_len) {
                            s0 += Mask[key]; s1 += Mask[key + 1];
                            s2 += Mask[key + 2]; s3 += Mask[key + 3];
                        }
                        scores[key] = s0; scores[key + 1] = s1;
                        scores[key + 2] = s2; scores[key + 3] = s3;
                        if (s0 > maximum) maximum = s0;
                        if (s1 > maximum) maximum = s1;
                        if (s2 > maximum) maximum = s2;
                        if (s3 > maximum) maximum = s3;
                    }
                }
#endif
                for (; key < keys; ++key) {
                    const float* krow = kbase + (size_t)key * (size_t)D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += q[d] * krow[d];
                    float score = dot * scale;
                    if (mask_len) score += Mask[key];
                    scores[key] = score;
                    if (score > maximum) maximum = score;
                }
                if (maximum == neg_inf) {
                    for (int d = 0; d < D; ++d) output[d] = 0.0f;
                    continue;
                }
                float total = 0.0f;
#if defined(__ARM_FEATURE_SVE)
                if (D == 128 && Lq == 1 && !causal && !mask_len && isfinite(maximum)) {
                    exp_scores_sve(scores, keys, maximum);
                    for (int i = 0; i < keys; ++i) total += scores[i];
                } else
#endif
                {
                    for (int i = 0; i < keys; ++i) {
                        scores[i] = expf(scores[i] - maximum);
                        total += scores[i];
                    }
                }
                const float inv_total = 1.0f / total;
                for (int i = 0; i < keys; ++i) scores[i] *= inv_total;
#if defined(__ARM_FEATURE_SVE)
                if (D == 128 && svcntw() == 8) {
                    const svbool_t pg = svptrue_b32();
#define DECL_ACC(n) svfloat32_t a##n = svdup_f32(0.0f);
                    DECL_ACC(0) DECL_ACC(1) DECL_ACC(2) DECL_ACC(3)
                    DECL_ACC(4) DECL_ACC(5) DECL_ACC(6) DECL_ACC(7)
                    DECL_ACC(8) DECL_ACC(9) DECL_ACC(10) DECL_ACC(11)
                    DECL_ACC(12) DECL_ACC(13) DECL_ACC(14) DECL_ACC(15)
#undef DECL_ACC
                    for (int i = 0; i < keys; ++i) {
                        const float* row = vbase + (size_t)i * (size_t)D;
                        const svfloat32_t w = svdup_f32(scores[i]);
#define UPDATE_ACC(n) a##n = svmla_f32_x(pg, a##n, w, svld1_f32(pg, row + (n) * 8));
                        UPDATE_ACC(0) UPDATE_ACC(1) UPDATE_ACC(2) UPDATE_ACC(3)
                        UPDATE_ACC(4) UPDATE_ACC(5) UPDATE_ACC(6) UPDATE_ACC(7)
                        UPDATE_ACC(8) UPDATE_ACC(9) UPDATE_ACC(10) UPDATE_ACC(11)
                        UPDATE_ACC(12) UPDATE_ACC(13) UPDATE_ACC(14) UPDATE_ACC(15)
#undef UPDATE_ACC
                    }
#define STORE_ACC(n) svst1_f32(pg, output + (n) * 8, a##n);
                    STORE_ACC(0) STORE_ACC(1) STORE_ACC(2) STORE_ACC(3)
                    STORE_ACC(4) STORE_ACC(5) STORE_ACC(6) STORE_ACC(7)
                    STORE_ACC(8) STORE_ACC(9) STORE_ACC(10) STORE_ACC(11)
                    STORE_ACC(12) STORE_ACC(13) STORE_ACC(14) STORE_ACC(15)
#undef STORE_ACC
                    continue;
                }
                if (D == 128) {
                    const uint64_t vl = svcntw();
                    const uint64_t end = (uint64_t)D;
                    for (uint64_t d = 0; d < end; d += 4 * vl) {
                        const uint64_t d1 = d + vl, d2 = d + 2 * vl, d3 = d + 3 * vl;
                        const uint64_t p1off = d1 < end ? d1 : end;
                        const uint64_t p2off = d2 < end ? d2 : end;
                        const uint64_t p3off = d3 < end ? d3 : end;
                        const svbool_t p0 = svwhilelt_b32(d, end);
                        const svbool_t p1 = svwhilelt_b32(d1, end);
                        const svbool_t p2 = svwhilelt_b32(d2, end);
                        const svbool_t p3 = svwhilelt_b32(d3, end);
                        svfloat32_t a0 = svdup_f32(0.0f), a1 = svdup_f32(0.0f);
                        svfloat32_t a2 = svdup_f32(0.0f), a3 = svdup_f32(0.0f);
                        for (int i = 0; i < keys; ++i) {
                            const float* row = vbase + (size_t)i * (size_t)D;
                            const svfloat32_t w = svdup_f32(scores[i]);
                            a0 = svmla_f32_x(p0, a0, w, svld1_f32(p0, row + d));
                            a1 = svmla_f32_x(p1, a1, w, svld1_f32(p1, row + p1off));
                            a2 = svmla_f32_x(p2, a2, w, svld1_f32(p2, row + p2off));
                            a3 = svmla_f32_x(p3, a3, w, svld1_f32(p3, row + p3off));
                        }
                        svst1_f32(p0, output + d, a0);
                        svst1_f32(p1, output + p1off, a1);
                        svst1_f32(p2, output + p2off, a2);
                        svst1_f32(p3, output + p3off, a3);
                    }
                    continue;
                }
#endif
                for (int d = 0; d < D; ++d) output[d] = 0.0f;
                for (int i = 0; i < keys; ++i) {
                    const float* row = vbase + (size_t)i * (size_t)D;
                    const float probability = scores[i];
                    for (int d = 0; d < D; ++d) output[d] += probability * row[d];
                }
            }
        }
    }
    free(scores);
}
