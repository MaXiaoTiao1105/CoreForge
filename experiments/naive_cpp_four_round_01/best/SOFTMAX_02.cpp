#include <arm_sve.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

// This is the parent's polynomial, with its original operation order.
static inline svfloat32_t exp_fast(svbool_t pg, svfloat32_t x) {
  const svfloat32_t z = svmul_n_f32_x(pg, x, 1.4426950408889634f);
  const svfloat32_t nf = svrintn_f32_x(pg, z);
  const svint32_t n = svcvt_s32_f32_x(pg, nf);
  svfloat32_t r = svmls_n_f32_x(pg, x, nf, 0.693145751953125f);
  r = svmls_n_f32_x(pg, r, nf, 1.428606765330187e-6f);
  svfloat32_t p = svdup_f32(1.0f / 720.0f);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 120.0f), p, r);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 24.0f), p, r);
  p = svmla_f32_x(pg, svdup_f32(1.0f / 6.0f), p, r);
  p = svmla_f32_x(pg, svdup_f32(0.5f), p, r);
  p = svmla_f32_x(pg, svdup_f32(1.0f), p, r);
  p = svmla_f32_x(pg, svdup_f32(1.0f), p, r);
  const svint32_t biased = svadd_n_s32_x(pg, n, 127);
  const svuint32_t bits = svlsl_n_u32_x(pg, svreinterpret_u32_s32(biased), 23);
  return svmul_f32_x(pg, p, svreinterpret_f32_u32(bits));
}

static inline svfloat32_t exp_checked(svbool_t pg, svfloat32_t x,
                                      float* dst, uint64_t count) {
  const svbool_t lower = svcmpge_n_f32(pg, x, -86.0f);
  const svbool_t upper = svcmple_n_f32(pg, x, 0.0f);
  const svbool_t good = svand_b_z(pg, lower, upper);
  const svbool_t bad = svnot_b_z(pg, good);
  if (svptest_any(pg, bad)) {
    svst1_f32(pg, dst, x);
    for (uint64_t i = 0; i < count; ++i) dst[i] = expf(dst[i]);
    return svld1_f32(pg, dst);
  }
  return exp_fast(pg, x);
}

template <bool Fast>
static inline svfloat32_t row_exp(svbool_t pg, svfloat32_t x,
                                  float* dst, uint64_t count) {
  if constexpr (Fast) return exp_fast(pg, x);
  else return exp_checked(pg, x, dst, count);
}

template <bool Pair, bool FastA, bool FastB>
static inline void exp_and_normalize(const float* x0, const float* x1,
                                     float* y0, float* y1, uint64_t end,
                                     uint64_t width, svbool_t all,
                                     svfloat32_t ma, svfloat32_t mb) {
  svfloat32_t a0 = svdup_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
  svfloat32_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  uint64_t c = 0;
#define EXP_BLOCK(OFFSET, SA, SB) do { \
    const uint64_t pos = c + (OFFSET) * width; \
    const svfloat32_t ea = row_exp<FastA>(all, svsub_f32_x(all, svld1_f32(all, x0 + pos), ma), y0 + pos, width); \
    svst1_f32(all, y0 + pos, ea); \
    SA = svadd_f32_x(all, SA, ea); \
    if constexpr (Pair) { \
      const svfloat32_t eb = row_exp<FastB>(all, svsub_f32_x(all, svld1_f32(all, x1 + pos), mb), y1 + pos, width); \
      svst1_f32(all, y1 + pos, eb); \
      SB = svadd_f32_x(all, SB, eb); \
    } \
  } while (0)
  for (; c + 4 * width <= end; c += 4 * width) {
    EXP_BLOCK(0, a0, b0);
    EXP_BLOCK(1, a1, b1);
    EXP_BLOCK(2, a2, b2);
    EXP_BLOCK(3, a3, b3);
  }
#undef EXP_BLOCK
  for (; c < end; c += width) {
    const svbool_t pg = svwhilelt_b32(c, end);
    const uint64_t count = end - c < width ? end - c : width;
    const svfloat32_t ea = row_exp<FastA>(pg, svsub_f32_x(pg, svld1_f32(pg, x0 + c), ma), y0 + c, count);
    svst1_f32(pg, y0 + c, ea);
    a0 = svadd_f32_m(pg, a0, ea);
    if constexpr (Pair) {
      const svfloat32_t eb = row_exp<FastB>(pg, svsub_f32_x(pg, svld1_f32(pg, x1 + c), mb), y1 + c, count);
      svst1_f32(pg, y1 + c, eb);
      b0 = svadd_f32_m(pg, b0, eb);
    }
  }
  const svfloat32_t suma = svadd_f32_x(all, svadd_f32_x(all, a0, a1), svadd_f32_x(all, a2, a3));
  const svfloat32_t ia = svdup_f32(1.0f / svaddv_f32(all, suma));
  svfloat32_t ib = svdup_f32(0.0f);
  if constexpr (Pair) {
    const svfloat32_t sumb = svadd_f32_x(all, svadd_f32_x(all, b0, b1), svadd_f32_x(all, b2, b3));
    ib = svdup_f32(1.0f / svaddv_f32(all, sumb));
  }
  c = 0;
#define NORM_BLOCK(OFFSET) do { \
    const uint64_t pos = c + (OFFSET) * width; \
    svst1_f32(all, y0 + pos, svmul_f32_x(all, svld1_f32(all, y0 + pos), ia)); \
    if constexpr (Pair) svst1_f32(all, y1 + pos, svmul_f32_x(all, svld1_f32(all, y1 + pos), ib)); \
  } while (0)
  for (; c + 4 * width <= end; c += 4 * width) {
    NORM_BLOCK(0); NORM_BLOCK(1); NORM_BLOCK(2); NORM_BLOCK(3);
  }
#undef NORM_BLOCK
  for (; c < end; c += width) {
    const svbool_t pg = svwhilelt_b32(c, end);
    svst1_f32(pg, y0 + c, svmul_f32_x(pg, svld1_f32(pg, y0 + c), ia));
    if constexpr (Pair) svst1_f32(pg, y1 + c, svmul_f32_x(pg, svld1_f32(pg, y1 + c), ib));
  }
}

template <bool Pair>
static inline void softmax_batch(const float* x0, const float* x1,
                                 float* y0, float* y1, uint64_t end,
                                 uint64_t width, svbool_t all) {
  svfloat32_t a0 = svdup_f32(-INFINITY), a1 = a0, a2 = a0, a3 = a0;
  svfloat32_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  // svmin maps to NaN-propagating FMIN, not numeric-min FMINNM;
  // svminv likewise propagates NaNs, so the finite test rejects them.
  svfloat32_t amin = svdup_f32(INFINITY), bmin = amin;
  uint64_t c = 0;
#define SCAN_BLOCK(OFFSET, AA, BB) do { \
    const uint64_t pos = c + (OFFSET) * width; \
    const svfloat32_t va = svld1_f32(all, x0 + pos); \
    AA = svmax_f32_x(all, AA, va); \
    amin = svmin_f32_x(all, amin, va); \
    if constexpr (Pair) { \
      const svfloat32_t vb = svld1_f32(all, x1 + pos); \
      BB = svmax_f32_x(all, BB, vb); \
      bmin = svmin_f32_x(all, bmin, vb); \
    } \
  } while (0)
  for (; c + 4 * width <= end; c += 4 * width) {
    SCAN_BLOCK(0, a0, b0); SCAN_BLOCK(1, a1, b1);
    SCAN_BLOCK(2, a2, b2); SCAN_BLOCK(3, a3, b3);
  }
#undef SCAN_BLOCK
  a0 = svmax_f32_x(all, svmax_f32_x(all, a0, a1), svmax_f32_x(all, a2, a3));
  if constexpr (Pair)
    b0 = svmax_f32_x(all, svmax_f32_x(all, b0, b1), svmax_f32_x(all, b2, b3));
  for (; c < end; c += width) {
    const svbool_t pg = svwhilelt_b32(c, end);
    const svfloat32_t va = svld1_f32(pg, x0 + c);
    a0 = svmax_f32_m(pg, a0, va);
    amin = svmin_f32_m(pg, amin, va);
    if constexpr (Pair) {
      const svfloat32_t vb = svld1_f32(pg, x1 + c);
      b0 = svmax_f32_m(pg, b0, vb);
      bmin = svmin_f32_m(pg, bmin, vb);
    }
  }
  const float maxa = svmaxv_f32(all, a0);
  const float mina = svminv_f32(all, amin);
  const bool fasta = isfinite(maxa) && isfinite(mina) && (mina - maxa >= -86.0f);
  const svfloat32_t ma = svdup_f32(maxa);
  svfloat32_t mb = svdup_f32(0.0f);
  bool fastb = false;
  if constexpr (Pair) {
    const float maxb = svmaxv_f32(all, b0);
    const float minb = svminv_f32(all, bmin);
    fastb = isfinite(maxb) && isfinite(minb) && (minb - maxb >= -86.0f);
    mb = svdup_f32(maxb);
  }
  if constexpr (Pair) {
    if (fasta) {
      if (fastb) exp_and_normalize<true, true, true>(x0, x1, y0, y1, end, width, all, ma, mb);
      else exp_and_normalize<true, true, false>(x0, x1, y0, y1, end, width, all, ma, mb);
    } else {
      if (fastb) exp_and_normalize<true, false, true>(x0, x1, y0, y1, end, width, all, ma, mb);
      else exp_and_normalize<true, false, false>(x0, x1, y0, y1, end, width, all, ma, mb);
    }
  } else {
    if (fasta) exp_and_normalize<false, true, false>(x0, x1, y0, y1, end, width, all, ma, mb);
    else exp_and_normalize<false, false, false>(x0, x1, y0, y1, end, width, all, ma, mb);
  }
}

extern "C" void softmax_f32(const float* X, float* Y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  const uint64_t width = svcntw();
  const uint64_t end = (uint64_t)cols;
  const svbool_t all = svptrue_b32();
  int row = 0;
  for (; row < rows - 1; row += 2) {
    const size_t offset = (size_t)row * (size_t)cols;
    softmax_batch<true>(X + offset, X + offset + cols,
                        Y + offset, Y + offset + cols, end, width, all);
  }
  if (row < rows) {
    const size_t offset = (size_t)row * (size_t)cols;
    softmax_batch<false>(X + offset, nullptr, Y + offset, nullptr, end, width, all);
  }
}
