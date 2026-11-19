#define CF_OC_TILE 4
#define CF_SPATIAL_TILE 8
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <cstring>

static void fallback(const float* X, const float* W, const float* Bias, float* Y,
                     int N, int Cin, int H, int Wi, int Cout, int K, int stride,
                     int padding, int dilation, int groups, int bias_count,
                     int Ho, int Wo) {
    const int cg = Cin / groups, og = Cout / groups;
    const size_t spatial = size_t(Ho) * size_t(Wo);
    const size_t red = size_t(cg) * size_t(K) * size_t(K);
    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < Cout; ++oc) {
            const int first = (oc / og) * cg;
            for (int oh = 0; oh < Ho; ++oh) {
                for (int ow = 0; ow < Wo; ++ow) {
                    float sum = 0.0f;
                    for (int ic = 0; ic < cg; ++ic) {
                        for (int kh = 0; kh < K; ++kh) {
                            const int64_t ih = int64_t(oh) * stride + int64_t(kh) * dilation - padding;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < K; ++kw) {
                                const int64_t iw = int64_t(ow) * stride + int64_t(kw) * dilation - padding;
                                if (iw < 0 || iw >= Wi) continue;
                                const size_t xi = ((size_t(n) * Cin + first + ic) * H + size_t(ih)) * Wi + size_t(iw);
                                const size_t wk = (size_t(ic) * K + kh) * K + kw;
                                sum += X[xi] * W[size_t(oc) * red + wk];
                            }
                        }
                    }
                    if (bias_count) sum += Bias[oc];
                    Y[(size_t(n) * Cout + oc) * spatial + size_t(oh) * Wo + ow] = sum;
                }
            }
        }
    }
}

static inline bool mul_overflow(size_t a, size_t b, size_t& out) {
    if (b && a > std::numeric_limits<size_t>::max() / b) return true;
    out = a * b;
    return false;
}

extern "C" void conv2d_f32(const float* X, const float* W, const float* Bias, float* Y,
                           int N, int Cin, int H, int W_in, int Cout, int K, int stride,
                           int padding, int dilation, int groups, int bias_count) {
    if (groups <= 0 || stride <= 0 || K <= 0 || N <= 0 || Cin <= 0 || Cout <= 0 || H <= 0 || W_in <= 0) return;
    const int64_t hn = int64_t(H) + 2LL * padding - int64_t(dilation) * (K - 1) - 1;
    const int64_t wn = int64_t(W_in) + 2LL * padding - int64_t(dilation) * (K - 1) - 1;
    if (hn < 0 || wn < 0) return;
    const int64_t ho64 = hn / stride + 1, wo64 = wn / stride + 1;
    if (ho64 > INT32_MAX || wo64 > INT32_MAX) return;
    const int Ho = int(ho64), Wo = int(wo64);
    const int cg = Cin / groups, og = Cout / groups;
    if (cg <= 0 || og <= 0) return;

    size_t spatial, red, kk, padded, elements, bytes;
    bool overflow = mul_overflow(size_t(Ho), size_t(Wo), spatial) ||
                    mul_overflow(size_t(K), size_t(K), kk) ||
                    mul_overflow(size_t(cg), kk, red);
    if (!overflow) {
        overflow = spatial > std::numeric_limits<size_t>::max() - 7;
        if (!overflow) {
            padded = (spatial + 7) & ~size_t(7);
            overflow = mul_overflow(red, padded, elements) || mul_overflow(elements, sizeof(float), bytes);
        }
    }
    void* allocation = nullptr;
    if (overflow || posix_memalign(&allocation, 16, bytes) != 0) {
        fallback(X, W, Bias, Y, N, Cin, H, W_in, Cout, K, stride, padding, dilation, groups, bias_count, Ho, Wo);
        return;
    }
    float* patch = static_cast<float*>(allocation);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            size_t r = 0;
            for (int ic = 0; ic < cg; ++ic) {
                const float* x = X + (size_t(n) * Cin + size_t(g) * cg + ic) * size_t(H) * W_in;
                for (int kh = 0; kh < K; ++kh) {
                    for (int kw = 0; kw < K; ++kw, ++r) {
                        float* row = patch + r * padded;
                        size_t p = 0;
                        for (int oh = 0; oh < Ho; ++oh) {
                            const int64_t ih = int64_t(oh) * stride + int64_t(kh) * dilation - padding;
                            for (int ow = 0; ow < Wo; ++ow, ++p) {
                                const int64_t iw = int64_t(ow) * stride + int64_t(kw) * dilation - padding;
                                row[p] = (ih >= 0 && ih < H && iw >= 0 && iw < W_in)
                                    ? x[size_t(ih) * W_in + size_t(iw)] : 0.0f;
                            }
                        }
                        for (; p < padded; ++p) row[p] = 0.0f;
                    }
                }
            }
            for (int oc = 0; oc < og; oc += 4) {
                const int valid = (og - oc < 4) ? og - oc : 4;
                const size_t base_oc = size_t(g) * og + oc;
                const float* w0 = W + base_oc * red;
                const float* w1 = W + (base_oc + (valid > 1 ? 1 : 0)) * red;
                const float* w2 = W + (base_oc + (valid > 2 ? 2 : 0)) * red;
                const float* w3 = W + (base_oc + (valid > 3 ? 3 : 0)) * red;
                float* y0 = Y + (size_t(n) * Cout + base_oc) * spatial;
                for (size_t p = 0; p < padded; p += 8) {
                    float32x4_t a00 = vdupq_n_f32(0), a01 = vdupq_n_f32(0);
                    float32x4_t a10 = vdupq_n_f32(0), a11 = vdupq_n_f32(0);
                    float32x4_t a20 = vdupq_n_f32(0), a21 = vdupq_n_f32(0);
                    float32x4_t a30 = vdupq_n_f32(0), a31 = vdupq_n_f32(0);
                    const float* pp = patch + p;
                    for (size_t k = 0; k < red; ++k, pp += padded) {
                        const float32x4_t x0 = vld1q_f32(pp);
                        const float32x4_t x1 = vld1q_f32(pp + 4);
                        const float b0 = w0[k], b1 = w1[k], b2 = w2[k], b3 = w3[k];
                        a00 = vfmaq_n_f32(a00, x0, b0); a01 = vfmaq_n_f32(a01, x1, b0);
                        a10 = vfmaq_n_f32(a10, x0, b1); a11 = vfmaq_n_f32(a11, x1, b1);
                        a20 = vfmaq_n_f32(a20, x0, b2); a21 = vfmaq_n_f32(a21, x1, b2);
                        a30 = vfmaq_n_f32(a30, x0, b3); a31 = vfmaq_n_f32(a31, x1, b3);
                    }
                    if (bias_count) {
                        float32x4_t b = vdupq_n_f32(Bias[base_oc]);
                        a00 = vaddq_f32(a00, b); a01 = vaddq_f32(a01, b);
                        if (valid > 1) { b = vdupq_n_f32(Bias[base_oc + 1]); a10 = vaddq_f32(a10, b); a11 = vaddq_f32(a11, b); }
                        if (valid > 2) { b = vdupq_n_f32(Bias[base_oc + 2]); a20 = vaddq_f32(a20, b); a21 = vaddq_f32(a21, b); }
                        if (valid > 3) { b = vdupq_n_f32(Bias[base_oc + 3]); a30 = vaddq_f32(a30, b); a31 = vaddq_f32(a31, b); }
                    }
                    if (p + 8 <= spatial) {
                        vst1q_f32(y0 + p, a00); vst1q_f32(y0 + p + 4, a01);
                        if (valid > 1) { vst1q_f32(y0 + spatial + p, a10); vst1q_f32(y0 + spatial + p + 4, a11); }
                        if (valid > 2) { vst1q_f32(y0 + 2 * spatial + p, a20); vst1q_f32(y0 + 2 * spatial + p + 4, a21); }
                        if (valid > 3) { vst1q_f32(y0 + 3 * spatial + p, a30); vst1q_f32(y0 + 3 * spatial + p + 4, a31); }
                    } else {
                        float tmp[8];
                        const size_t count = spatial - p;
                        vst1q_f32(tmp, a00); vst1q_f32(tmp + 4, a01); std::memcpy(y0 + p, tmp, count * sizeof(float));
                        if (valid > 1) { vst1q_f32(tmp, a10); vst1q_f32(tmp + 4, a11); std::memcpy(y0 + spatial + p, tmp, count * sizeof(float)); }
                        if (valid > 2) { vst1q_f32(tmp, a20); vst1q_f32(tmp + 4, a21); std::memcpy(y0 + 2 * spatial + p, tmp, count * sizeof(float)); }
                        if (valid > 3) { vst1q_f32(tmp, a30); vst1q_f32(tmp + 4, a31); std::memcpy(y0 + 3 * spatial + p, tmp, count * sizeof(float)); }
                    }
                }
            }
        }
    }
    std::free(allocation);
}
