#define CF_OC_TILE 4
#define CF_SPATIAL_TILE 16
#define CF_WORKSPACE_ALIGNMENT 64
#define CF_OC_TILE 4
#define CF_SPATIAL_TILE 16
#define CF_WORKSPACE_ALIGNMENT 64
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

static bool checked_mul(size_t a, size_t b, size_t &out) {
    if (b && a > std::numeric_limits<size_t>::max() / b) return false;
    out = a * b;
    return true;
}

static void fallback(const float* X, const float* W, const float* Bias, float* Y,
                     int N, int Cin, int H, int Wi, int Cout, int K,
                     int stride, int padding, int dilation, int groups,
                     int bias_count, int Ho, int Wo) {
    const int cg = Cin / groups, og = Cout / groups;
    const size_t spatial = static_cast<size_t>(Ho) * Wo;
    const size_t reduction = static_cast<size_t>(cg) * K * K;
    for (int g = 0; g < groups; ++g) {
        for (int n = 0; n < N; ++n) {
            for (size_t p = 0; p < spatial; p += 16) {
                const int valid = static_cast<int>((spatial - p < 16) ? spatial - p : 16);
                for (int ob = 0; ob < og; ob += 4) {
                    float sums[4][16] = {};
                    const int ocvalid = (og - ob < 4) ? og - ob : 4;
                    for (size_t k = 0; k < reduction; ++k) {
                        const int kw = static_cast<int>(k % K);
                        const int kh = static_cast<int>((k / K) % K);
                        const int ic = static_cast<int>(k / (static_cast<size_t>(K) * K));
                        float patch[16] = {};
                        for (int j = 0; j < valid; ++j) {
                            const size_t pos = p + j;
                            const int64_t ih = static_cast<int64_t>(pos / Wo) * stride + static_cast<int64_t>(kh) * dilation - padding;
                            const int64_t iw = static_cast<int64_t>(pos % Wo) * stride + static_cast<int64_t>(kw) * dilation - padding;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < Wi) {
                                const size_t xi = ((static_cast<size_t>(n) * Cin + g * cg + ic) * H + static_cast<size_t>(ih)) * Wi + static_cast<size_t>(iw);
                                patch[j] = X[xi];
                            }
                        }
                        for (int a = 0; a < ocvalid; ++a) {
                            const float w = W[static_cast<size_t>(g * og + ob + a) * reduction + k];
                            for (int j = 0; j < valid; ++j) sums[a][j] += patch[j] * w;
                        }
                    }
                    for (int a = 0; a < ocvalid; ++a) {
                        const int oc = g * og + ob + a;
                        float* dst = Y + (static_cast<size_t>(n) * Cout + oc) * spatial + p;
                        const float b = bias_count ? Bias[oc] : 0.0f;
                        for (int j = 0; j < valid; ++j) dst[j] = sums[a][j] + b;
                    }
                }
            }
        }
    }
}

#define ACC_ROW(a, weight) do { \
    a##0 = vfmaq_n_f32(a##0, x0, weight); \
    a##1 = vfmaq_n_f32(a##1, x1, weight); \
    a##2 = vfmaq_n_f32(a##2, x2, weight); \
    a##3 = vfmaq_n_f32(a##3, x3, weight); \
} while (0)

static inline void store_row(float* dst, int valid, float bias,
                             float32x4_t a, float32x4_t b,
                             float32x4_t c, float32x4_t d) {
    const float32x4_t vb = vdupq_n_f32(bias);
    a = vaddq_f32(a, vb); b = vaddq_f32(b, vb);
    c = vaddq_f32(c, vb); d = vaddq_f32(d, vb);
    if (valid == 16) {
        vst1q_f32(dst, a); vst1q_f32(dst + 4, b);
        vst1q_f32(dst + 8, c); vst1q_f32(dst + 12, d);
    } else {
        float tmp[16];
        vst1q_f32(tmp, a); vst1q_f32(tmp + 4, b);
        vst1q_f32(tmp + 8, c); vst1q_f32(tmp + 12, d);
        for (int j = 0; j < valid; ++j) dst[j] = tmp[j];
    }
}

static inline void kernel(const float* panel, const float* weights, size_t reduction,
                          float* out, size_t out_stride, int ocvalid, int valid,
                          const float* bias, int bias_count) {
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00=z,a01=z,a02=z,a03=z;
    float32x4_t a10=z,a11=z,a12=z,a13=z;
    float32x4_t a20=z,a21=z,a22=z,a23=z;
    float32x4_t a30=z,a31=z,a32=z,a33=z;
    for (size_t k = 0; k < reduction; ++k) {
        const float32x4_t x0 = vld1q_f32(panel);
        const float32x4_t x1 = vld1q_f32(panel + 4);
        const float32x4_t x2 = vld1q_f32(panel + 8);
        const float32x4_t x3 = vld1q_f32(panel + 12);
        ACC_ROW(a0, weights[0]);
        ACC_ROW(a1, weights[1]);
        ACC_ROW(a2, weights[2]);
        ACC_ROW(a3, weights[3]);
        panel += 16;
        weights += 4;
    }
    if (ocvalid > 0) store_row(out, valid, bias_count ? bias[0] : 0.0f, a00,a01,a02,a03);
    if (ocvalid > 1) store_row(out + out_stride, valid, bias_count ? bias[1] : 0.0f, a10,a11,a12,a13);
    if (ocvalid > 2) store_row(out + 2*out_stride, valid, bias_count ? bias[2] : 0.0f, a20,a21,a22,a23);
    if (ocvalid > 3) store_row(out + 3*out_stride, valid, bias_count ? bias[3] : 0.0f, a30,a31,a32,a33);
}
#undef ACC_ROW

// Each segment lies within one output row. A vld2q reads eight consecutive
// input floats, including the unused odd lanes, so its full range is checked.
static void lower_fast(const float* X, float* panel, int n, int Cin,
                       int H, int Wi, int Wo, size_t base, int valid) {
    int offsets[16], lengths[16], rows[16], cols[16];
    int count = 0;
    for (int j = 0; j < valid;) {
        const size_t pos = base + static_cast<size_t>(j);
        const int col = static_cast<int>(pos % static_cast<size_t>(Wo));
        const int len = (valid - j < Wo - col) ? valid - j : Wo - col;
        offsets[count] = j;
        lengths[count] = len;
        rows[count] = static_cast<int>(pos / static_cast<size_t>(Wo));
        cols[count] = col;
        ++count;
        j += len;
    }
    size_t k = 0;
    for (int ic = 0; ic < Cin; ++ic) {
        const float* channel = X + (static_cast<size_t>(n) * Cin + ic) * H * Wi;
        for (int kh = 0; kh < 3; ++kh) {
            for (int kw = 0; kw < 3; ++kw, ++k) {
                float* dst = panel + k * 16;
                for (int s = 0; s < count; ++s) {
                    const int64_t ih = static_cast<int64_t>(rows[s]) * 2 + kh;
                    const int64_t iw = static_cast<int64_t>(cols[s]) * 2 + kw;
                    const float* src = channel + static_cast<size_t>(ih) * Wi + static_cast<size_t>(iw);
                    int j = 0;
                    for (; j + 4 <= lengths[s] && iw + 2LL * j + 7 < Wi; j += 4) {
                        const float32x4x2_t v = vld2q_f32(src + 2 * j);
                        vst1q_f32(dst + offsets[s] + j, v.val[0]);
                    }
                    for (; j < lengths[s]; ++j) dst[offsets[s] + j] = src[2 * j];
                }
                for (int j = valid; j < 16; ++j) dst[j] = 0.0f;
            }
        }
    }
}

extern "C" void conv2d_f32(const float* X, const float* W, const float* Bias, float* Y,
                           int N, int Cin, int H, int W_in, int Cout, int K, int stride,
                           int padding, int dilation, int groups, int bias_count) {
    if (N <= 0 || Cin <= 0 || H <= 0 || W_in <= 0 || Cout <= 0 || K <= 0 ||
        stride <= 0 || dilation <= 0 || groups <= 0 || Cin % groups || Cout % groups) return;
    const int64_t hnum = static_cast<int64_t>(H) + 2LL * padding - static_cast<int64_t>(dilation) * (K - 1) - 1;
    const int64_t wnum = static_cast<int64_t>(W_in) + 2LL * padding - static_cast<int64_t>(dilation) * (K - 1) - 1;
    if (hnum < 0 || wnum < 0) return;
    const int64_t ho64 = hnum / stride + 1, wo64 = wnum / stride + 1;
    if (ho64 > std::numeric_limits<int>::max() || wo64 > std::numeric_limits<int>::max()) return;
    const int Ho = static_cast<int>(ho64), Wo = static_cast<int>(wo64);
    const int cg = Cin / groups, og = Cout / groups;
    const bool fast = groups == 1 && K == 3 && stride == 2 && padding == 0 && dilation == 1;
    size_t spatial, reduction, panels, blocks, weight_count, panel_count, weight_bytes, panel_bytes, t;
    bool ok = checked_mul(static_cast<size_t>(Ho), static_cast<size_t>(Wo), spatial)
           && checked_mul(static_cast<size_t>(cg), static_cast<size_t>(K), t)
           && checked_mul(t, static_cast<size_t>(K), reduction);
    if (!ok) {
        fallback(X,W,Bias,Y,N,Cin,H,W_in,Cout,K,stride,padding,dilation,groups,bias_count,Ho,Wo);
        return;
    }
    panels = spatial / 16 + (spatial % 16 != 0);
    blocks = static_cast<size_t>(og) / 4 + (og % 4 != 0);
    ok = checked_mul(blocks, reduction, t) && checked_mul(t, size_t(4), weight_count)
      && checked_mul(fast ? size_t(1) : panels, reduction, t) && checked_mul(t, size_t(16), panel_count)
      && checked_mul(weight_count, sizeof(float), weight_bytes)
      && checked_mul(panel_count, sizeof(float), panel_bytes);
    void* wp = nullptr;
    void* pp = nullptr;
    if (!ok || posix_memalign(&wp, CF_WORKSPACE_ALIGNMENT, weight_bytes) != 0 ||
        posix_memalign(&pp, CF_WORKSPACE_ALIGNMENT, panel_bytes) != 0) {
        std::free(wp); std::free(pp);
        fallback(X,W,Bias,Y,N,Cin,H,W_in,Cout,K,stride,padding,dilation,groups,bias_count,Ho,Wo);
        return;
    }
    float* packed_w = static_cast<float*>(wp);
    float* patches = static_cast<float*>(pp);
    for (int g = 0; g < groups; ++g) {
        for (size_t ob = 0; ob < blocks; ++ob) {
            float* dst = packed_w + ob * reduction * 4;
            for (size_t k = 0; k < reduction; ++k) {
                for (int a = 0; a < 4; ++a) {
                    const size_t oc = ob * 4 + a;
                    dst[k * 4 + a] = oc < static_cast<size_t>(og)
                        ? W[(static_cast<size_t>(g) * og + oc) * reduction + k] : 0.0f;
                }
            }
        }
        for (int n = 0; n < N; ++n) {
            if (fast) {
                for (size_t p = 0; p < panels; ++p) {
                    const size_t base = p * 16;
                    const int valid = static_cast<int>((spatial - base < 16) ? spatial - base : 16);
                    lower_fast(X, patches, n, Cin, H, W_in, Wo, base, valid);
                    for (size_t ob = 0; ob < blocks; ++ob) {
                        const size_t local_oc = ob * 4;
                        const int ocvalid = static_cast<int>((static_cast<size_t>(og) - local_oc < 4) ? static_cast<size_t>(og) - local_oc : 4);
                        const size_t oc = static_cast<size_t>(g) * og + local_oc;
                        float* out = Y + (static_cast<size_t>(n) * Cout + oc) * spatial + base;
                        const float* b = bias_count ? Bias + oc : nullptr;
                        kernel(patches, packed_w + ob * reduction * 4, reduction, out, spatial, ocvalid, valid, b, bias_count);
                    }
                }
            } else {
                for (size_t p = 0; p < panels; ++p) {
                    const size_t base = p * 16;
                    const int valid = static_cast<int>((spatial - base < 16) ? spatial - base : 16);
                    float* panel = patches + p * reduction * 16;
                    size_t k = 0;
                    for (int ic = 0; ic < cg; ++ic) {
                        const float* xchannel = X + (static_cast<size_t>(n) * Cin + g * cg + ic) * H * W_in;
                        for (int kh = 0; kh < K; ++kh) {
                            for (int kw = 0; kw < K; ++kw, ++k) {
                                float* row = panel + k * 16;
                                for (int j = 0; j < valid; ++j) {
                                    const size_t pos = base + j;
                                    const int64_t ih = static_cast<int64_t>(pos / Wo) * stride + static_cast<int64_t>(kh) * dilation - padding;
                                    const int64_t iw = static_cast<int64_t>(pos % Wo) * stride + static_cast<int64_t>(kw) * dilation - padding;
                                    row[j] = (ih >= 0 && ih < H && iw >= 0 && iw < W_in)
                                        ? xchannel[static_cast<size_t>(ih) * W_in + static_cast<size_t>(iw)] : 0.0f;
                                }
                                for (int j = valid; j < 16; ++j) row[j] = 0.0f;
                            }
                        }
                    }
                }
                for (size_t p = 0; p < panels; ++p) {
                    const size_t base = p * 16;
                    const int valid = static_cast<int>((spatial - base < 16) ? spatial - base : 16);
                    const float* panel = patches + p * reduction * 16;
                    for (size_t ob = 0; ob < blocks; ++ob) {
                        const size_t local_oc = ob * 4;
                        const int ocvalid = static_cast<int>((static_cast<size_t>(og) - local_oc < 4) ? static_cast<size_t>(og) - local_oc : 4);
                        const size_t oc = static_cast<size_t>(g) * og + local_oc;
                        float* out = Y + (static_cast<size_t>(n) * Cout + oc) * spatial + base;
                        const float* b = bias_count ? Bias + oc : nullptr;
                        kernel(panel, packed_w + ob * reduction * 4, reduction, out, spatial, ocvalid, valid, b, bias_count);
                    }
                }
            }
        }
    }
    std::free(pp);
    std::free(wp);
}
