#define CF_ALIGNMENT 64
#define CF_OC_TILE 4
#define CF_SPATIAL_TILE 16
#include <arm_neon.h>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <utility>

namespace {

static inline void kernel_4x16(const float* a, const float* b, int reduction,
                              float* y, size_t output_stride, int channels,
                              int positions, const float* bias) {
    float32x4_t c00 = vdupq_n_f32(0), c01 = c00, c02 = c00, c03 = c00;
    float32x4_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    float32x4_t c20 = c00, c21 = c00, c22 = c00, c23 = c00;
    float32x4_t c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    for (int r = 0; r < reduction; ++r) {
        const float32x4_t x0 = vld1q_f32(a);
        const float32x4_t x1 = vld1q_f32(a + 4);
        const float32x4_t x2 = vld1q_f32(a + 8);
        const float32x4_t x3 = vld1q_f32(a + 12);
        const float32x4_t w = vld1q_f32(b);
        c00 = vfmaq_laneq_f32(c00, x0, w, 0);
        c01 = vfmaq_laneq_f32(c01, x1, w, 0);
        c02 = vfmaq_laneq_f32(c02, x2, w, 0);
        c03 = vfmaq_laneq_f32(c03, x3, w, 0);
        c10 = vfmaq_laneq_f32(c10, x0, w, 1);
        c11 = vfmaq_laneq_f32(c11, x1, w, 1);
        c12 = vfmaq_laneq_f32(c12, x2, w, 1);
        c13 = vfmaq_laneq_f32(c13, x3, w, 1);
        c20 = vfmaq_laneq_f32(c20, x0, w, 2);
        c21 = vfmaq_laneq_f32(c21, x1, w, 2);
        c22 = vfmaq_laneq_f32(c22, x2, w, 2);
        c23 = vfmaq_laneq_f32(c23, x3, w, 2);
        c30 = vfmaq_laneq_f32(c30, x0, w, 3);
        c31 = vfmaq_laneq_f32(c31, x1, w, 3);
        c32 = vfmaq_laneq_f32(c32, x2, w, 3);
        c33 = vfmaq_laneq_f32(c33, x3, w, 3);
        a += 16;
        b += 4;
    }
#define STORE_CHANNEL(CH, A0, A1, A2, A3) do { \
    if (channels > (CH)) { \
        const float32x4_t bv = vdupq_n_f32(bias ? bias[CH] : 0.0f); \
        const float32x4_t t0 = vaddq_f32(A0, bv); \
        const float32x4_t t1 = vaddq_f32(A1, bv); \
        const float32x4_t t2 = vaddq_f32(A2, bv); \
        const float32x4_t t3 = vaddq_f32(A3, bv); \
        float* dst = y + static_cast<size_t>(CH) * output_stride; \
        if (positions == 16) { \
            vst1q_f32(dst, t0); vst1q_f32(dst + 4, t1); \
            vst1q_f32(dst + 8, t2); vst1q_f32(dst + 12, t3); \
        } else { \
            float tmp[16]; \
            vst1q_f32(tmp, t0); vst1q_f32(tmp + 4, t1); \
            vst1q_f32(tmp + 8, t2); vst1q_f32(tmp + 12, t3); \
            std::memcpy(dst, tmp, static_cast<size_t>(positions) * sizeof(float)); \
        } \
    } \
} while (0)
    STORE_CHANNEL(0, c00, c01, c02, c03);
    STORE_CHANNEL(1, c10, c11, c12, c13);
    STORE_CHANNEL(2, c20, c21, c22, c23);
    STORE_CHANNEL(3, c30, c31, c32, c33);
#undef STORE_CHANNEL
}

// Each segment is a compile-time constant contiguous part of a 14-wide row.
template<int PB, int LANE>
static inline void copy_fixed_segments(float* dst, const float* plane) {
    constexpr int p = PB * 16 + LANE;
    if constexpr (LANE < 16 && p < 196) {
        constexpr int available_row = 14 - p % 14;
        constexpr int available_panel = 16 - LANE;
        constexpr int available_output = 196 - p;
        constexpr int first = available_row < available_panel ? available_row : available_panel;
        constexpr int count = first < available_output ? first : available_output;
        constexpr int offset = (p / 14) * 16 + p % 14;
        std::memcpy(dst + LANE, plane + offset, count * sizeof(float));
        copy_fixed_segments<PB, LANE + count>(dst, plane);
    }
}

template<int PB>
static inline void lower_fixed_panel(const float* X, float* packed_input) {
    float* dst = packed_input + static_cast<size_t>(PB) * 2304 * 16;
    for (int ic = 0; ic < 256; ++ic) {
        const float* plane = X + static_cast<size_t>(ic) * 256;
        for (int kh = 0; kh < 3; ++kh) {
            for (int kw = 0; kw < 3; ++kw) {
                float* row = dst + static_cast<size_t>(ic * 9 + kh * 3 + kw) * 16;
                copy_fixed_segments<PB, 0>(row, plane + kh * 16 + kw);
                if constexpr (PB == 12) {
                    std::memset(row + 4, 0, 12 * sizeof(float));
                }
            }
        }
    }
}

template<size_t... PB>
static inline void lower_fixed(const float* X, float* packed_input,
                               std::index_sequence<PB...>) {
    (lower_fixed_panel<static_cast<int>(PB)>(X, packed_input), ...);
}

// Allocation-failure path: lower one patch element at a time and multiply it.
static void fallback(const float* X, const float* W, const float* Bias, float* Y,
                     int N, int Cin, int H, int Wi, int Cout, int K,
                     int stride, int padding, int dilation, int groups,
                     int bias_count, int Ho, int Wo) {
    const int ci = Cin / groups, co = Cout / groups;
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < groups; ++g)
            for (int oc = 0; oc < co; ++oc)
                for (int h = 0; h < Ho; ++h)
                    for (int w = 0; w < Wo; ++w) {
                        float sum = 0.0f;
                        const float* weights = W + static_cast<size_t>(g * co + oc) * ci * K * K;
                        int r = 0;
                        for (int ic = 0; ic < ci; ++ic)
                            for (int kh = 0; kh < K; ++kh)
                                for (int kw = 0; kw < K; ++kw, ++r) {
                                    const int ih = h * stride + kh * dilation - padding;
                                    const int iw = w * stride + kw * dilation - padding;
                                    const float patch = (ih >= 0 && ih < H && iw >= 0 && iw < Wi)
                                        ? X[((static_cast<size_t>(n) * Cin + g * ci + ic) * H + ih) * Wi + iw]
                                        : 0.0f;
                                    sum += patch * weights[r];
                                }
                        if (bias_count) sum += Bias[g * co + oc];
                        Y[((static_cast<size_t>(n) * Cout + g * co + oc) * Ho + h) * Wo + w] = sum;
                    }
}

} // namespace

extern "C" void conv2d_f32(const float* X, const float* W, const float* Bias, float* Y,
                           int N, int Cin, int H, int W_in, int Cout, int K,
                           int stride, int padding, int dilation, int groups, int bias_count) {
    const int Ho = (H + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    const int Wo = (W_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    if (N <= 0 || Ho <= 0 || Wo <= 0 || Cout <= 0) return;
    const int ci = Cin / groups;
    const int co = Cout / groups;
    const int reduction = ci * K * K;
    const int spatial = Ho * Wo;
    const int panels = (spatial + 15) / 16;
    const int opanels = (co + 3) / 4;
    const size_t input_count = static_cast<size_t>(panels) * reduction * 16;
    const size_t weight_count = static_cast<size_t>(opanels) * reduction * 4;
    void* allocation = nullptr;
    if (posix_memalign(&allocation, 64, (input_count + weight_count) * sizeof(float)) != 0) {
        fallback(X, W, Bias, Y, N, Cin, H, W_in, Cout, K, stride, padding,
                 dilation, groups, bias_count, Ho, Wo);
        return;
    }
    float* packed_input = static_cast<float*>(allocation);
    float* packed_weight = packed_input + input_count;
    const bool fixed = Cin == 256 && Cout == 256 && H == 16 && W_in == 16 &&
                       K == 3 && stride == 1 && padding == 0 && dilation == 1 && groups == 1;
    for (int g = 0; g < groups; ++g) {
        for (int ob = 0; ob < opanels; ++ob) {
            float* dst = packed_weight + static_cast<size_t>(ob) * reduction * 4;
            for (int r = 0; r < reduction; ++r) {
                for (int lane = 0; lane < 4; ++lane) {
                    const int oc = ob * 4 + lane;
                    dst[4 * r + lane] = oc < co
                        ? W[(static_cast<size_t>(g * co + oc) * reduction) + r] : 0.0f;
                }
            }
        }
        for (int n = 0; n < N; ++n) {
            if (fixed) {
                lower_fixed(X + static_cast<size_t>(n) * Cin * H * W_in,
                            packed_input, std::make_index_sequence<13>{});
            } else {
                for (int pb = 0; pb < panels; ++pb) {
                    float* dst = packed_input + static_cast<size_t>(pb) * reduction * 16;
                    const int start = pb * 16;
                    int r = 0;
                    for (int ic = 0; ic < ci; ++ic) {
                        const float* plane = X + (static_cast<size_t>(n) * Cin + g * ci + ic) * H * W_in;
                        for (int kh = 0; kh < K; ++kh) {
                            for (int kw = 0; kw < K; ++kw, ++r) {
                                float* row = dst + static_cast<size_t>(r) * 16;
                                for (int lane = 0; lane < 16; ++lane) {
                                    const int p = start + lane;
                                    if (p >= spatial) { row[lane] = 0.0f; continue; }
                                    const int ih = (p / Wo) * stride + kh * dilation - padding;
                                    const int iw = (p % Wo) * stride + kw * dilation - padding;
                                    row[lane] = (ih >= 0 && ih < H && iw >= 0 && iw < W_in)
                                        ? plane[static_cast<size_t>(ih) * W_in + iw] : 0.0f;
                                }
                            }
                        }
                    }
                }
            }
            for (int pb = 0; pb < panels; ++pb) {
                const int positions = spatial - pb * 16 < 16 ? spatial - pb * 16 : 16;
                const float* a = packed_input + static_cast<size_t>(pb) * reduction * 16;
                for (int ob = 0; ob < opanels; ++ob) {
                    const int channels = co - ob * 4 < 4 ? co - ob * 4 : 4;
                    const float* b = packed_weight + static_cast<size_t>(ob) * reduction * 4;
                    const int first_oc = g * co + ob * 4;
                    float* out = Y + (static_cast<size_t>(n) * Cout + first_oc) * spatial + pb * 16;
                    kernel_4x16(a, b, reduction, out, spatial, channels, positions,
                                bias_count ? Bias + first_oc : nullptr);
                }
            }
        }
    }
    std::free(allocation);
}
