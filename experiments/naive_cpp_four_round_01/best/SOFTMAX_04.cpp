#include <arm_neon.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>

static void scalar_row(const float* x, float* y, int cols) {
  float maxv = x[0];
  for (int c = 1; c < cols; ++c) if (x[c] > maxv) maxv = x[c];
  double sum = 0.0;
  for (int c = 0; c < cols; ++c) {
    y[c] = std::exp(x[c] - maxv);
    sum += y[c];
  }
  float inv = static_cast<float>(1.0 / sum);
  for (int c = 0; c < cols; ++c) y[c] *= inv;
}

#if defined(__ARM_FEATURE_SVE)
static inline svbool_t sve_good(svbool_t pg, svfloat32_t d) {
  svbool_t lo = svcmpge_n_f32(pg, d, -87.0f);
  svbool_t hi = svcmple_n_f32(pg, d, 0.0f);
  return svand_b_z(pg, lo, hi);
}

static inline svfloat32_t sve_exp_bounded(svbool_t pg, svfloat32_t z) {
  svfloat32_t nf = svrintn_f32_x(pg, svmul_n_f32_x(pg, z, 1.4426950408889634f));
  svint32_t n = svcvt_s32_f32_x(pg, nf);
  svfloat32_t r = svmla_f32_x(pg, z, nf, svdup_f32(-0.693145751953125f));
  r = svmla_f32_x(pg, r, nf, svdup_f32(-1.428606765330187e-6f));
  svfloat32_t p = svdup_f32(1.0f / 720.0f);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 120.0f), p, r);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 24.0f), p, r);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 6.0f), p, r);
  p = svmla_f32_x(pg, svdup_f32(0.5f), p, r);
  p = svmla_f32_x(pg, svdup_f32(1.0f), p, r);
  p = svmla_f32_x(pg, svdup_f32(1.0f), p, r);
  svint32_t bits = svlsl_n_s32_x(pg, svadd_n_s32_x(pg, n, 127), 23);
  return svmul_f32_x(pg, p, svreinterpret_f32_s32(bits));
}

static inline svfloat32_t sve_exp_store(svbool_t pg, const float* x, float* y,
                                        float maxv, uint64_t count) {
  svfloat32_t d = svsub_f32_x(pg, svld1_f32(pg, x), svdup_f32(maxv));
  svbool_t good = sve_good(pg, d);
  svbool_t bad = svnot_b_z(pg, good);
  bool exceptional = svptest_any(pg, bad);
  svfloat32_t z = exceptional ? svsel_f32(good, d, svdup_f32(0.0f)) : d;
  svfloat32_t e = sve_exp_bounded(pg, z);
  svst1_f32(pg, y, e);
  if (__builtin_expect(exceptional, 0)) {
    for (uint64_t k = 0; k < count; ++k) {
      float v = x[k] - maxv;
      if (!(v >= -87.0f && v <= 0.0f)) y[k] = std::exp(v);
    }
    e = svld1_f32(pg, y);
  }
  return e;
}

extern "C" void softmax_f32(const float* X, float* Y, int rows, int cols) {
  if (cols <= 0 || rows <= 0) return;
  const uint64_t vl = svcntw();
  const svbool_t all = svptrue_b32();
  for (int row = 0; row < rows; ++row) {
    const float* x = X + static_cast<size_t>(row) * static_cast<size_t>(cols);
    float* y = Y + static_cast<size_t>(row) * static_cast<size_t>(cols);
    if (__builtin_expect(!std::isfinite(x[0]), 0)) {
      scalar_row(x, y, cols);
      continue;
    }
    svfloat32_t m0 = svdup_f32(x[0]);
    svfloat32_t m1 = m0, m2 = m0, m3 = m0;
    uint64_t c = 0, end = static_cast<uint64_t>(cols);
    for (; c + 4 * vl <= end; c += 4 * vl) {
      m0 = svmaxnm_f32_m(all, m0, svld1_f32(all, x + c));
      m1 = svmaxnm_f32_m(all, m1, svld1_f32(all, x + c + vl));
      m2 = svmaxnm_f32_m(all, m2, svld1_f32(all, x + c + 2 * vl));
      m3 = svmaxnm_f32_m(all, m3, svld1_f32(all, x + c + 3 * vl));
    }
    m0 = svmaxnm_f32_m(all, m0, m1);
    m2 = svmaxnm_f32_m(all, m2, m3);
    m0 = svmaxnm_f32_m(all, m0, m2);
    for (; c < end; c += vl) {
      svbool_t pg = svwhilelt_b32(c, end);
      m0 = svmaxnm_f32_m(pg, m0, svld1_f32(pg, x + c));
    }
    float maxv = svmaxnmv_f32(all, m0);
    if (__builtin_expect(!std::isfinite(maxv), 0)) {
      scalar_row(x, y, cols);
      continue;
    }
    svfloat32_t s0 = svdup_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    c = 0;
    for (; c + 4 * vl <= end; c += 4 * vl) {
      svfloat32_t mv = svdup_f32(maxv);
      svfloat32_t d0 = svsub_f32_x(all, svld1_f32(all, x + c), mv);
      svfloat32_t d1 = svsub_f32_x(all, svld1_f32(all, x + c + vl), mv);
      svfloat32_t d2 = svsub_f32_x(all, svld1_f32(all, x + c + 2 * vl), mv);
      svfloat32_t d3 = svsub_f32_x(all, svld1_f32(all, x + c + 3 * vl), mv);
      svbool_t b0 = svnot_b_z(all, sve_good(all, d0));
      svbool_t b1 = svnot_b_z(all, sve_good(all, d1));
      svbool_t b2 = svnot_b_z(all, sve_good(all, d2));
      svbool_t b3 = svnot_b_z(all, sve_good(all, d3));
      svbool_t bad = svorr_b_z(all, svorr_b_z(all, b0, b1), svorr_b_z(all, b2, b3));
      svfloat32_t e0, e1, e2, e3;
      if (__builtin_expect(svptest_any(all, bad), 0)) {
        e0 = sve_exp_store(all, x + c, y + c, maxv, vl);
        e1 = sve_exp_store(all, x + c + vl, y + c + vl, maxv, vl);
        e2 = sve_exp_store(all, x + c + 2 * vl, y + c + 2 * vl, maxv, vl);
        e3 = sve_exp_store(all, x + c + 3 * vl, y + c + 3 * vl, maxv, vl);
      } else {
        e0 = sve_exp_bounded(all, d0);
        e1 = sve_exp_bounded(all, d1);
        e2 = sve_exp_bounded(all, d2);
        e3 = sve_exp_bounded(all, d3);
        svst1_f32(all, y + c, e0);
        svst1_f32(all, y + c + vl, e1);
        svst1_f32(all, y + c + 2 * vl, e2);
        svst1_f32(all, y + c + 3 * vl, e3);
      }
      s0 = svadd_f32_m(all, s0, e0);
      s1 = svadd_f32_m(all, s1, e1);
      s2 = svadd_f32_m(all, s2, e2);
      s3 = svadd_f32_m(all, s3, e3);
    }
    for (; c < end; c += vl) {
      svbool_t pg = svwhilelt_b32(c, end);
      uint64_t count = end - c < vl ? end - c : vl;
      svfloat32_t e = sve_exp_store(pg, x + c, y + c, maxv, count);
      s0 = svadd_f32_m(pg, s0, e);
    }
    double sum = static_cast<double>(svaddv_f32(all, s0));
    sum += static_cast<double>(svaddv_f32(all, s1));
    sum += static_cast<double>(svaddv_f32(all, s2));
    sum += static_cast<double>(svaddv_f32(all, s3));
    float inv = static_cast<float>(1.0 / sum);
    c = 0;
    for (; c + 4 * vl <= end; c += 4 * vl) {
      svst1_f32(all, y + c, svmul_n_f32_x(all, svld1_f32(all, y + c), inv));
      svst1_f32(all, y + c + vl, svmul_n_f32_x(all, svld1_f32(all, y + c + vl), inv));
      svst1_f32(all, y + c + 2 * vl, svmul_n_f32_x(all, svld1_f32(all, y + c + 2 * vl), inv));
      svst1_f32(all, y + c + 3 * vl, svmul_n_f32_x(all, svld1_f32(all, y + c + 3 * vl), inv));
    }
    for (; c < end; c += vl) {
      svbool_t pg = svwhilelt_b32(c, end);
      svst1_f32(pg, y + c, svmul_n_f32_x(pg, svld1_f32(pg, y + c), inv));
    }
  }
}
#else
static inline float32x4_t exp_bounded(float32x4_t x) {
  int32x4_t n = vcvtnq_s32_f32(vmulq_n_f32(x, 1.4426950408889634f));
  float32x4_t nf = vcvtq_f32_s32(n);
  float32x4_t r = vfmsq_n_f32(x, nf, 0.693145751953125f);
  r = vfmsq_n_f32(r, nf, 1.428606765330187e-6f);
  float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  uint32x4_t bits = vshlq_n_u32(vreinterpretq_u32_s32(vaddq_s32(n, vdupq_n_s32(127))), 23);
  return vmulq_f32(p, vreinterpretq_f32_u32(bits));
}
static inline float32x4_t exp_checked(float32x4_t x) {
  uint32x4_t bad = vorrq_u32(vcltq_f32(x, vdupq_n_f32(-87.0f)), vmvnq_u32(vceqq_f32(x, x)));
  bad = vorrq_u32(bad, vcgtq_f32(x, vdupq_n_f32(0.0f)));
  if (__builtin_expect(vmaxvq_u32(bad) != 0, 0)) {
    float t[4];
    vst1q_f32(t, x);
    for (int i = 0; i < 4; ++i) t[i] = std::exp(t[i]);
    return vld1q_f32(t);
  }
  return exp_bounded(x);
}
extern "C" void softmax_f32(const float* X, float* Y, int rows, int cols) {
  if (cols <= 0 || rows <= 0) return;
  for (int row = 0; row < rows; ++row) {
    const float* x = X + static_cast<size_t>(row) * static_cast<size_t>(cols);
    float* y = Y + static_cast<size_t>(row) * static_cast<size_t>(cols);
    if (__builtin_expect(!std::isfinite(x[0]), 0)) { scalar_row(x, y, cols); continue; }
    float32x4_t m0 = vdupq_n_f32(x[0]), m1 = m0, m2 = m0, m3 = m0;
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
      m0 = vmaxnmq_f32(m0, vld1q_f32(x + c));
      m1 = vmaxnmq_f32(m1, vld1q_f32(x + c + 4));
      m2 = vmaxnmq_f32(m2, vld1q_f32(x + c + 8));
      m3 = vmaxnmq_f32(m3, vld1q_f32(x + c + 12));
    }
    m0 = vmaxnmq_f32(vmaxnmq_f32(m0, m1), vmaxnmq_f32(m2, m3));
    float maxv = vmaxnmvq_f32(m0);
    for (; c < cols; ++c) if (x[c] > maxv) maxv = x[c];
    if (__builtin_expect(!std::isfinite(maxv), 0)) { scalar_row(x, y, cols); continue; }
    float32x4_t mv = vdupq_n_f32(maxv);
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    c = 0;
    for (; c + 16 <= cols; c += 16) {
      float32x4_t e0 = exp_checked(vsubq_f32(vld1q_f32(x + c), mv));
      float32x4_t e1 = exp_checked(vsubq_f32(vld1q_f32(x + c + 4), mv));
      float32x4_t e2 = exp_checked(vsubq_f32(vld1q_f32(x + c + 8), mv));
      float32x4_t e3 = exp_checked(vsubq_f32(vld1q_f32(x + c + 12), mv));
      vst1q_f32(y + c, e0); vst1q_f32(y + c + 4, e1);
      vst1q_f32(y + c + 8, e2); vst1q_f32(y + c + 12, e3);
      s0 = vaddq_f32(s0, e0); s1 = vaddq_f32(s1, e1);
      s2 = vaddq_f32(s2, e2); s3 = vaddq_f32(s3, e3);
    }
    double sum = 0.0;
    float lanes[4];
    vst1q_f32(lanes, s0); for (int k = 0; k < 4; ++k) sum += lanes[k];
    vst1q_f32(lanes, s1); for (int k = 0; k < 4; ++k) sum += lanes[k];
    vst1q_f32(lanes, s2); for (int k = 0; k < 4; ++k) sum += lanes[k];
    vst1q_f32(lanes, s3); for (int k = 0; k < 4; ++k) sum += lanes[k];
    for (; c < cols; ++c) { y[c] = std::exp(x[c] - maxv); sum += y[c]; }
    float inv = static_cast<float>(1.0 / sum);
    float32x4_t iv = vdupq_n_f32(inv);
    c = 0;
    for (; c + 16 <= cols; c += 16) {
      vst1q_f32(y + c, vmulq_f32(vld1q_f32(y + c), iv));
      vst1q_f32(y + c + 4, vmulq_f32(vld1q_f32(y + c + 4), iv));
      vst1q_f32(y + c + 8, vmulq_f32(vld1q_f32(y + c + 8), iv));
      vst1q_f32(y + c + 12, vmulq_f32(vld1q_f32(y + c + 12), iv));
    }
    for (; c < cols; ++c) y[c] *= inv;
  }
}
#endif
