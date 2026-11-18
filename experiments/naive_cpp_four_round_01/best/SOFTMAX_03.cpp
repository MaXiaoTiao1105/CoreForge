#define CF_EXP_UNROLL 2
#include <arm_sve.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

static inline svfloat32_t exp_approx(svbool_t pg, svfloat32_t x) {
  // Values below the smallest normal exponential are immaterial to the
  // requested absolute tolerance; avoid invalid exponent bit construction.
  svbool_t valid = svcmpge_n_f32(pg, x, -87.33654475f);
  svfloat32_t z = svmax_n_f32_x(pg, x, -87.33654475f);
  svfloat32_t nf = svrintn_f32_x(pg, svmul_n_f32_x(pg, z, 1.4426950408889634f));
  svfloat32_t t = svmla_f32_x(pg, z, nf, svdup_f32(-0.693145751953125f));
  t = svmla_f32_x(pg, t, nf, svdup_f32(-1.428606765330187e-6f));

  svfloat32_t p = svdup_f32(1.0f / 120.0f);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 24.0f), p, t);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 6.0f), p, t);
  p = svmla_f32_x(pg, svdup_f32(0.5f), p, t);
  p = svmla_f32_x(pg, svdup_f32(1.0f), p, t);
  p = svmla_f32_x(pg, svdup_f32(1.0f), p, t);

  svint32_t n = svcvt_s32_f32_x(pg, nf);
  svint32_t exponent = svadd_n_s32_x(pg, n, 127);
  svuint32_t bits = svlsl_n_u32_x(pg, svreinterpret_u32_s32(exponent), 23);
  svfloat32_t result = svmul_f32_x(pg, p, svreinterpret_f32_u32(bits));
  return svsel_f32(valid, result, svdup_f32(0.0f));
}

extern "C" void softmax_f32(const float *X, float *Y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  const uint64_t vl = svcntw();
  const svbool_t all = svptrue_b32();
  const uint64_t end = static_cast<uint64_t>(cols);

  for (int r = 0; r < rows; ++r) {
    const float *x = X + static_cast<size_t>(r) * static_cast<size_t>(cols);
    float *y = Y + static_cast<size_t>(r) * static_cast<size_t>(cols);
    svfloat32_t vmax = svdup_f32(-INFINITY);
    for (uint64_t i = 0; i < end; i += vl) {
      svbool_t pg = svwhilelt_b32(i, end);
      svfloat32_t v = svld1_f32(pg, x + i);
      vmax = svmax_f32_m(pg, vmax, v);
    }
    float maxv = svmaxv_f32(all, vmax);
    if (!std::isfinite(maxv)) {
      // Preserve the scalar reference behavior for NaNs and infinities.
      maxv = x[0];
      for (int c = 1; c < cols; ++c) if (x[c] > maxv) maxv = x[c];
      double sum = 0.0;
      for (int c = 0; c < cols; ++c) {
        y[c] = std::exp(x[c] - maxv);
        sum += y[c];
      }
      float inv = static_cast<float>(1.0 / sum);
      for (int c = 0; c < cols; ++c) y[c] *= inv;
      continue;
    }

    svfloat32_t s0 = svdup_f32(0.0f), s1 = svdup_f32(0.0f);
    uint64_t i = 0;
    for (; i + 2 * vl <= end; i += 2 * vl) {
      svfloat32_t a = exp_approx(all, svsub_n_f32_x(all, svld1_f32(all, x + i), maxv));
      svfloat32_t b = exp_approx(all, svsub_n_f32_x(all, svld1_f32(all, x + i + vl), maxv));
      svst1_f32(all, y + i, a);
      svst1_f32(all, y + i + vl, b);
      s0 = svadd_f32_x(all, s0, a);
      s1 = svadd_f32_x(all, s1, b);
    }
    svfloat32_t sumv = svadd_f32_x(all, s0, s1);
    for (; i < end; i += vl) {
      svbool_t pg = svwhilelt_b32(i, end);
      svfloat32_t a = exp_approx(pg, svsub_n_f32_x(pg, svld1_f32(pg, x + i), maxv));
      svst1_f32(pg, y + i, a);
      sumv = svadd_f32_m(pg, sumv, a);
    }
    float inv = 1.0f / svaddv_f32(all, sumv);
    for (uint64_t j = 0; j < end; j += vl) {
      svbool_t pg = svwhilelt_b32(j, end);
      svfloat32_t v = svld1_f32(pg, y + j);
      svst1_f32(pg, y + j, svmul_n_f32_x(pg, v, inv));
    }
  }
}
