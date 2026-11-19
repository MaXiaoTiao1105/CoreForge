#define CF_EXP_POLY_DEGREE 6
#define CF_Q_TILE 4
#define CF_Q_TILE 4
#define CF_EXP_POLY_DEGREE 6
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

static inline float dot_one_sve(const float* q, const float* k, int d) {
    svfloat32_t acc = svdup_f32(0.0f);
    const svbool_t all = svptrue_b32();
    const int vl = (int)svcntw();
    for (int i = 0; i < d; i += vl) {
        svbool_t pg = svwhilelt_b32((uint64_t)i, (uint64_t)d);
        svfloat32_t qv = svld1_f32(pg, q + i);
        svfloat32_t kv = svld1_f32(pg, k + i);
        acc = svmla_f32_x(all, acc, qv, kv);
    }
    return svaddv_f32(all, acc);
}

static inline void dot_four_sve(const float* q0, const float* q1,
                                const float* q2, const float* q3,
                                const float* k, int d, float* out) {
    svfloat32_t a0 = svdup_f32(0.0f), a1 = svdup_f32(0.0f);
    svfloat32_t a2 = svdup_f32(0.0f), a3 = svdup_f32(0.0f);
    const svbool_t all = svptrue_b32();
    const int vl = (int)svcntw();
    for (int i = 0; i < d; i += vl) {
        svbool_t pg = svwhilelt_b32((uint64_t)i, (uint64_t)d);
        svfloat32_t kv = svld1_f32(pg, k + i);
        a0 = svmla_f32_x(all, a0, svld1_f32(pg, q0 + i), kv);
        a1 = svmla_f32_x(all, a1, svld1_f32(pg, q1 + i), kv);
        a2 = svmla_f32_x(all, a2, svld1_f32(pg, q2 + i), kv);
        a3 = svmla_f32_x(all, a3, svld1_f32(pg, q3 + i), kv);
    }
    out[0] = svaddv_f32(all, a0);
    out[1] = svaddv_f32(all, a1);
    out[2] = svaddv_f32(all, a2);
    out[3] = svaddv_f32(all, a3);
}

static inline svfloat32_t exp_approx_sve(svbool_t pg, svfloat32_t x) {
    const svfloat32_t cutoff = svdup_f32(-20.0f);
    const svbool_t low = svcmple_f32(pg, x, cutoff);
    x = svmax_f32_x(pg, x, cutoff);
    svfloat32_t q = svmul_f32_x(pg, x, svdup_f32(1.4426950408889634f));
    svint32_t n = svcvt_s32_f32_x(pg, q);
    svfloat32_t nf = svcvt_f32_s32_x(pg, n);
    svfloat32_t r = svmla_f32_x(pg, x, svdup_f32(-0.6931471805599453f), nf);
    svfloat32_t y = svadd_f32_x(pg, r, svdup_f32(0.34657359027997265f));
    svfloat32_t p = svdup_f32(0.001388888888888889f);
    p = svmla_f32_x(pg, svdup_f32(0.008333333333333333f), y, p);
    p = svmla_f32_x(pg, svdup_f32(0.041666666666666664f), y, p);
    p = svmla_f32_x(pg, svdup_f32(0.16666666666666666f), y, p);
    p = svmla_f32_x(pg, svdup_f32(0.5f), y, p);
    p = svmla_f32_x(pg, svdup_f32(1.0f), y, p);
    p = svmla_f32_x(pg, svdup_f32(1.0f), y, p);
    p = svmul_f32_x(pg, p, svdup_f32(0.7071067811865475f));
    svint32_t biased = svadd_n_s32_x(pg, n, 127);
    svuint32_t bits = svlsl_n_u32_x(pg, svreinterpret_u32_s32(biased), 23);
    p = svmul_f32_x(pg, p, svreinterpret_f32_u32(bits));
    return svsel_f32(low, svdup_f32(0.0f), p);
}

static inline void stable_softmax_sve(float* row, int length) {
    const int vl = (int)svcntw();
    float maximum = -INFINITY;
    for (int key = 0; key < length; key += vl) {
        svbool_t pg = svwhilelt_b32((uint64_t)key, (uint64_t)length);
        float part = svmaxv_f32(pg, svld1_f32(pg, row + key));
        if (part > maximum) maximum = part;
    }
    if (maximum == -INFINITY) {
        for (int key = 0; key < length; ++key) row[key] = 0.0f;
        return;
    }
    svfloat32_t maxv = svdup_f32(maximum);
    float total = 0.0f;
    for (int key = 0; key < length; key += vl) {
        svbool_t pg = svwhilelt_b32((uint64_t)key, (uint64_t)length);
        svfloat32_t values = svsub_f32_x(pg, svld1_f32(pg, row + key), maxv);
        svfloat32_t probabilities = exp_approx_sve(pg, values);
        svst1_f32(pg, row + key, probabilities);
        total += svaddv_f32(pg, probabilities);
    }
    svfloat32_t inv_total = svdup_f32(1.0f / total);
    for (int key = 0; key < length; key += vl) {
        svbool_t pg = svwhilelt_b32((uint64_t)key, (uint64_t)length);
        svfloat32_t p = svld1_f32(pg, row + key);
        svst1_f32(pg, row + key, svmul_f32_x(pg, p, inv_total));
    }
}

static inline void weighted_tile_sve(const float* v, float* accum,
                                     const float* probabilities, int active, int d) {
    const int vl = (int)svcntw();
    for (int i = 0; i < d; i += vl) {
        svbool_t pg = svwhilelt_b32((uint64_t)i, (uint64_t)d);
        svfloat32_t vv = svld1_f32(pg, v + i);
        for (int t = 0; t < active; ++t) {
            float* dst = accum + (size_t)t * (size_t)d + i;
            svfloat32_t av = svld1_f32(pg, dst);
            av = svmla_f32_x(pg, av, svdup_f32(probabilities[t]), vv);
            svst1_f32(pg, dst, av);
        }
    }
}
#else
static inline float dot_one_scalar(const float* q, const float* k, int d) {
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) sum += q[i] * k[i];
    return sum;
}
static inline void dot_four_scalar(const float* q0, const float* q1,
                                   const float* q2, const float* q3,
                                   const float* k, int d, float* out) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < d; ++i) {
        float kv = k[i];
        s0 += q0[i] * kv; s1 += q1[i] * kv;
        s2 += q2[i] * kv; s3 += q3[i] * kv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}
static inline void stable_softmax_scalar(float* row, int length) {
    float maximum = -INFINITY;
    for (int key = 0; key < length; ++key)
        if (row[key] > maximum) maximum = row[key];
    if (maximum == -INFINITY) {
        for (int key = 0; key < length; ++key) row[key] = 0.0f;
        return;
    }
    float total = 0.0f;
    for (int key = 0; key < length; ++key) {
        float p = expf(row[key] - maximum);
        row[key] = p; total += p;
    }
    for (int key = 0; key < length; ++key) row[key] /= total;
}
static inline void weighted_tile_scalar(const float* v, float* accum,
                                        const float* probabilities, int active, int d) {
    for (int i = 0; i < d; ++i)
        for (int t = 0; t < active; ++t)
            accum[(size_t)t * (size_t)d + i] += probabilities[t] * v[i];
}
#endif

extern "C" void sdpa_f32(const float* Q, const float* K, const float* V,
                         const float* Mask, float* O, int B, int Hq, int Hkv,
                         int Lq, int Lkv, int D, int causal, int mask_len) {
    const float scale = 1.0f / sqrtf((float)D);
    const int queries_per_kv_head = Hq / Hkv;
    float* scores = (float*)malloc((size_t)CF_Q_TILE * (size_t)Lkv * sizeof(float));
    float* accum = (float*)malloc((size_t)CF_Q_TILE * (size_t)D * sizeof(float));
    if (!scores || !accum) { free(scores); free(accum); return; }
    for (int batch = 0; batch < B; ++batch) {
        for (int head = 0; head < Hq; ++head) {
            int kv_head = head / queries_per_kv_head;
            size_t kv_offset = ((size_t)batch * Hkv + kv_head) * (size_t)Lkv * D;
            size_t q_offset = ((size_t)batch * Hq + head) * (size_t)Lq * D;
            for (int base = 0; base < Lq; base += CF_Q_TILE) {
                int tile = Lq - base < CF_Q_TILE ? Lq - base : CF_Q_TILE;
                const float* qptr[4];
                int visible[4], max_visible = 0;
                for (int t = 0; t < tile; ++t) {
                    qptr[t] = Q + q_offset + (size_t)(base + t) * D;
                    visible[t] = causal ? (base + t + 1 < Lkv ? base + t + 1 : Lkv) : Lkv;
                    if (visible[t] > max_visible) max_visible = visible[t];
                }
                for (int key = 0; key < max_visible; ++key) {
                    const float* kptr = K + kv_offset + (size_t)key * D;
                    float mask_value = mask_len ? Mask[key] : 0.0f;
                    float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (!causal) {
#if defined(__ARM_FEATURE_SVE)
                        if (tile == 4) dot_four_sve(qptr[0], qptr[1], qptr[2], qptr[3], kptr, D, dots);
                        else for (int t = 0; t < tile; ++t) dots[t] = dot_one_sve(qptr[t], kptr, D);
#else
                        if (tile == 4) dot_four_scalar(qptr[0], qptr[1], qptr[2], qptr[3], kptr, D, dots);
                        else for (int t = 0; t < tile; ++t) dots[t] = dot_one_scalar(qptr[t], kptr, D);
#endif
                        for (int t = 0; t < tile; ++t)
                            scores[(size_t)t * Lkv + key] = dots[t] * scale + mask_value;
                    } else {
                        for (int t = 0; t < tile; ++t) if (key < visible[t]) {
#if defined(__ARM_FEATURE_SVE)
                            float dot = dot_one_sve(qptr[t], kptr, D);
#else
                            float dot = dot_one_scalar(qptr[t], kptr, D);
#endif
                            scores[(size_t)t * Lkv + key] = dot * scale + mask_value;
                        }
                    }
                }
                for (int t = 0; t < tile; ++t) {
                    float* row = scores + (size_t)t * Lkv;
                    float* ar = accum + (size_t)t * D;
                    for (int i = 0; i < D; ++i) ar[i] = 0.0f;
#if defined(__ARM_FEATURE_SVE)
                    stable_softmax_sve(row, visible[t]);
#else
                    stable_softmax_scalar(row, visible[t]);
#endif
                }
                for (int key = 0; key < max_visible; ++key) {
                    const float* vptr = V + kv_offset + (size_t)key * D;
                    if (!causal) {
                        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int t = 0; t < tile; ++t) p[t] = scores[(size_t)t * Lkv + key];
#if defined(__ARM_FEATURE_SVE)
                        weighted_tile_sve(vptr, accum, p, tile, D);
#else
                        weighted_tile_scalar(vptr, accum, p, tile, D);
#endif
                    } else {
                        for (int t = 0; t < tile; ++t) if (key < visible[t]) {
                            float p = scores[(size_t)t * Lkv + key];
#if defined(__ARM_FEATURE_SVE)
                            weighted_tile_sve(vptr, accum + (size_t)t * D, &p, 1, D);
#else
                            weighted_tile_scalar(vptr, accum + (size_t)t * D, &p, 1, D);
#endif
                        }
                    }
                }
                for (int t = 0; t < tile; ++t) {
                    float* output = O + q_offset + (size_t)(base + t) * D;
                    const float* ar = accum + (size_t)t * D;
                    for (int i = 0; i < D; ++i) output[i] = ar[i];
                }
            }
        }
    }
    free(scores);
    free(accum);
}
