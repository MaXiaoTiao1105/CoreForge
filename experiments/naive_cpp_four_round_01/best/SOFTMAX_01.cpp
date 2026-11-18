#define CF_NORM_UNROLL 4
#define CF_UNROLL 2
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <float.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static inline void scalar_row(const float* x, float* y, int cols) {
  float maxv = x[0];
  for (int c = 1; c < cols; ++c)
    if (x[c] > maxv) maxv = x[c];
  double sum = 0.0;
  for (int c = 0; c < cols; ++c) {
    y[c] = expf(x[c] - maxv);
    sum += y[c];
  }
  const float inv = (float)(1.0 / sum);
  for (int c = 0; c < cols; ++c) y[c] *= inv;
}

#if defined(__ARM_FEATURE_SVE)
static inline svfloat32_t exp_approx(svbool_t pg, svfloat32_t t) {
  const svfloat32_t lower = svdup_f32(-87.0f);
  const svbool_t keep = svcmpge_f32(pg, t, lower);
  t = svmax_f32_x(pg, t, lower);

  svfloat32_t nf = svrintn_f32_x(pg, svmul_f32_x(pg, t, svdup_f32(1.4426950408889634f)));
  svfloat32_t rem = svmla_f32_x(pg, t, nf, svdup_f32(-0.693145751953125f));
  rem = svmla_f32_x(pg, rem, nf, svdup_f32(-1.428606765330187e-6f));

  svfloat32_t p = svdup_f32(1.0f / 720.0f);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 120.0f), p, rem);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 24.0f), p, rem);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 6.0f), p, rem);
  p = svmla_f32_x(pg, svdup_f32(0.5f), p, rem);
  p = svmla_f32_x(pg, svdup_f32(1.0f), p, rem);
  p = svmla_f32_x(pg, svdup_f32(1.0f), p, rem);

  svint32_t n = svcvt_s32_f32_x(pg, nf);
  svint32_t exponent = svlsl_n_s32_x(pg, svadd_s32_x(pg, n, svdup_s32(127)), 23);
  svfloat32_t scale = svreinterpret_f32_s32(exponent);
  svfloat32_t result = svmul_f32_x(pg, p, scale);
  return svsel_f32(keep, result, svdup_f32(0.0f));
}
#endif

extern "C" void softmax_f32(const float* X, float* Y, int rows, int cols) {
  if (cols <= 0 || rows <= 0) return;
  for (int r = 0; r < rows; ++r) {
    const float* x = X + (size_t)r * (size_t)cols;
    float* y = Y + (size_t)r * (size_t)cols;
#if defined(__ARM_FEATURE_SVE)
    const uint64_t width = svcntw();
    const uint64_t end = (uint64_t)cols;
    const svbool_t all = svptrue_b32();
    const svfloat32_t finite_limit = svdup_f32(FLT_MAX);
    svfloat32_t vmax0 = svdup_f32(-INFINITY);
    svfloat32_t vmax1 = svdup_f32(-INFINITY);
    svbool_t bad = svpfalse_b();
    uint64_t c = 0;
    for (; c + 2 * width <= end; c += 2 * width) {
      svfloat32_t v0 = svld1_f32(all, x + c);
      svfloat32_t v1 = svld1_f32(all, x + c + width);
      svbool_t valid0 = svcmple_f32(all, svabs_f32_x(all, v0), finite_limit);
      svbool_t valid1 = svcmple_f32(all, svabs_f32_x(all, v1), finite_limit);
      bad = svorr_b_z(all, bad, svnot_b_z(all, valid0));
      bad = svorr_b_z(all, bad, svnot_b_z(all, valid1));
      vmax0 = svmax_f32_m(all, vmax0, v0);
      vmax1 = svmax_f32_m(all, vmax1, v1);
    }
    for (; c < end; c += width) {
      svbool_t pg = svwhilelt_b32(c, end);
      svfloat32_t v = svld1_f32(pg, x + c);
      svbool_t valid = svcmple_f32(pg, svabs_f32_x(pg, v), finite_limit);
      bad = svorr_b_z(all, bad, svnot_b_z(pg, valid));
      vmax0 = svmax_f32_m(pg, vmax0, v);
    }
    if (svptest_any(all, bad)) {
      scalar_row(x, y, cols);
      continue;
    }
    const float maxv = svmaxv_f32(all, svmax_f32_x(all, vmax0, vmax1));
    const svfloat32_t maxvec = svdup_f32(maxv);
    svfloat32_t sum0 = svdup_f32(0.0f);
    svfloat32_t sum1 = svdup_f32(0.0f);
    c = 0;
    for (; c + 2 * width <= end; c += 2 * width) {
      svfloat32_t v0 = svld1_f32(all, x + c);
      svfloat32_t v1 = svld1_f32(all, x + c + width);
      svfloat32_t e0 = exp_approx(all, svsub_f32_x(all, v0, maxvec));
      svfloat32_t e1 = exp_approx(all, svsub_f32_x(all, v1, maxvec));
      svst1_f32(all, y + c, e0);
      svst1_f32(all, y + c + width, e1);
      sum0 = svadd_f32_m(all, sum0, e0);
      sum1 = svadd_f32_m(all, sum1, e1);
    }
    for (; c < end; c += width) {
      svbool_t pg = svwhilelt_b32(c, end);
      svfloat32_t v = svld1_f32(pg, x + c);
      svfloat32_t e = exp_approx(pg, svsub_f32_x(pg, v, maxvec));
      svst1_f32(pg, y + c, e);
      sum0 = svadd_f32_m(pg, sum0, e);
    }
    const float inv = 1.0f / svaddv_f32(all, svadd_f32_x(all, sum0, sum1));
    const svfloat32_t invvec = svdup_f32(inv);
    c = 0;
    for (; c + 4 * width <= end; c += 4 * width) {
      svfloat32_t v0 = svld1_f32(all, y + c);
      svfloat32_t v1 = svld1_f32(all, y + c + width);
      svfloat32_t v2 = svld1_f32(all, y + c + 2 * width);
      svfloat32_t v3 = svld1_f32(all, y + c + 3 * width);
      svst1_f32(all, y + c, svmul_f32_x(all, v0, invvec));
      svst1_f32(all, y + c + width, svmul_f32_x(all, v1, invvec));
      svst1_f32(all, y + c + 2 * width, svmul_f32_x(all, v2, invvec));
      svst1_f32(all, y + c + 3 * width, svmul_f32_x(all, v3, invvec));
    }
    for (; c < end; c += width) {
      svbool_t pg = svwhilelt_b32(c, end);
      svfloat32_t v = svld1_f32(pg, y + c);
      svst1_f32(pg, y + c, svmul_f32_x(pg, v, invvec));
    }
#else
    scalar_row(x, y, cols);
#endif
  }
}
