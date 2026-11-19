#define CF_OC_TILE 4
#define CF_SPATIAL_TILE 16
#include <arm_neon.h>
#include <cstddef>

extern "C" void conv2d_f32(const float* X, const float* W, const float* Bias, float* Y,
                           int N, int Cin, int H, int W_in, int Cout, int K, int stride,
                           int padding, int dilation, int groups, int bias_count) {
    const int H_out = (H + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    const int W_out = (W_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

    if (K == 1 && stride == 1 && padding == 0 && groups == 1) {
        const int spatial = H * W_in;
        for (int n = 0; n < N; ++n) {
            const float* xn = X + static_cast<std::size_t>(n) * Cin * spatial;
            float* yn = Y + static_cast<std::size_t>(n) * Cout * spatial;
            int oc = 0;
            for (; oc + 4 <= Cout; oc += 4) {
                const float* w0 = W + static_cast<std::size_t>(oc) * Cin;
                const float* w1 = w0 + Cin;
                const float* w2 = w1 + Cin;
                const float* w3 = w2 + Cin;
                float* y0 = yn + static_cast<std::size_t>(oc) * spatial;
                float* y1 = y0 + spatial;
                float* y2 = y1 + spatial;
                float* y3 = y2 + spatial;
                int s = 0;
                for (; s + 16 <= spatial; s += 16) {
                    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
                    float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
                    float32x4_t a20 = a00, a21 = a00, a22 = a00, a23 = a00;
                    float32x4_t a30 = a00, a31 = a00, a32 = a00, a33 = a00;
                    const float* xp = xn + s;
                    for (int ic = 0; ic < Cin; ++ic, xp += spatial) {
                        const float32x4_t x0 = vld1q_f32(xp);
                        const float32x4_t x1 = vld1q_f32(xp + 4);
                        const float32x4_t x2 = vld1q_f32(xp + 8);
                        const float32x4_t x3 = vld1q_f32(xp + 12);
                        const float b0 = w0[ic], b1 = w1[ic], b2 = w2[ic], b3 = w3[ic];
                        a00 = vfmaq_n_f32(a00, x0, b0); a01 = vfmaq_n_f32(a01, x1, b0);
                        a02 = vfmaq_n_f32(a02, x2, b0); a03 = vfmaq_n_f32(a03, x3, b0);
                        a10 = vfmaq_n_f32(a10, x0, b1); a11 = vfmaq_n_f32(a11, x1, b1);
                        a12 = vfmaq_n_f32(a12, x2, b1); a13 = vfmaq_n_f32(a13, x3, b1);
                        a20 = vfmaq_n_f32(a20, x0, b2); a21 = vfmaq_n_f32(a21, x1, b2);
                        a22 = vfmaq_n_f32(a22, x2, b2); a23 = vfmaq_n_f32(a23, x3, b2);
                        a30 = vfmaq_n_f32(a30, x0, b3); a31 = vfmaq_n_f32(a31, x1, b3);
                        a32 = vfmaq_n_f32(a32, x2, b3); a33 = vfmaq_n_f32(a33, x3, b3);
                    }
                    if (bias_count) {
                        const float32x4_t b0 = vdupq_n_f32(Bias[oc]);
                        const float32x4_t b1 = vdupq_n_f32(Bias[oc + 1]);
                        const float32x4_t b2 = vdupq_n_f32(Bias[oc + 2]);
                        const float32x4_t b3 = vdupq_n_f32(Bias[oc + 3]);
                        a00 = vaddq_f32(a00, b0); a01 = vaddq_f32(a01, b0); a02 = vaddq_f32(a02, b0); a03 = vaddq_f32(a03, b0);
                        a10 = vaddq_f32(a10, b1); a11 = vaddq_f32(a11, b1); a12 = vaddq_f32(a12, b1); a13 = vaddq_f32(a13, b1);
                        a20 = vaddq_f32(a20, b2); a21 = vaddq_f32(a21, b2); a22 = vaddq_f32(a22, b2); a23 = vaddq_f32(a23, b2);
                        a30 = vaddq_f32(a30, b3); a31 = vaddq_f32(a31, b3); a32 = vaddq_f32(a32, b3); a33 = vaddq_f32(a33, b3);
                    }
                    vst1q_f32(y0 + s, a00); vst1q_f32(y0 + s + 4, a01); vst1q_f32(y0 + s + 8, a02); vst1q_f32(y0 + s + 12, a03);
                    vst1q_f32(y1 + s, a10); vst1q_f32(y1 + s + 4, a11); vst1q_f32(y1 + s + 8, a12); vst1q_f32(y1 + s + 12, a13);
                    vst1q_f32(y2 + s, a20); vst1q_f32(y2 + s + 4, a21); vst1q_f32(y2 + s + 8, a22); vst1q_f32(y2 + s + 12, a23);
                    vst1q_f32(y3 + s, a30); vst1q_f32(y3 + s + 4, a31); vst1q_f32(y3 + s + 8, a32); vst1q_f32(y3 + s + 12, a33);
                }
                for (; s < spatial; ++s) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int ic = 0; ic < Cin; ++ic) {
                        const float x = xn[static_cast<std::size_t>(ic) * spatial + s];
                        a0 += x * w0[ic]; a1 += x * w1[ic];
                        a2 += x * w2[ic]; a3 += x * w3[ic];
                    }
                    if (bias_count) { a0 += Bias[oc]; a1 += Bias[oc + 1]; a2 += Bias[oc + 2]; a3 += Bias[oc + 3]; }
                    y0[s] = a0; y1[s] = a1; y2[s] = a2; y3[s] = a3;
                }
            }
            for (; oc < Cout; ++oc) {
                const float* w = W + static_cast<std::size_t>(oc) * Cin;
                float* y = yn + static_cast<std::size_t>(oc) * spatial;
                for (int s = 0; s < spatial; ++s) {
                    float sum = 0.0f;
                    for (int ic = 0; ic < Cin; ++ic)
                        sum += xn[static_cast<std::size_t>(ic) * spatial + s] * w[ic];
                    if (bias_count) sum += Bias[oc];
                    y[s] = sum;
                }
            }
        }
        return;
    }

    const int channels_per_group = Cin / groups;
    const int outputs_per_group = Cout / groups;
    for (int n = 0; n < N; ++n) {
        for (int oc = 0; oc < Cout; ++oc) {
            const int first_channel = (oc / outputs_per_group) * channels_per_group;
            for (int oh = 0; oh < H_out; ++oh) {
                for (int ow = 0; ow < W_out; ++ow) {
                    float sum = 0.0f;
                    for (int ic = 0; ic < channels_per_group; ++ic) {
                        for (int kh = 0; kh < K; ++kh) {
                            const int ih = oh * stride + kh * dilation - padding;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < K; ++kw) {
                                const int iw = ow * stride + kw * dilation - padding;
                                if (iw < 0 || iw >= W_in) continue;
                                const int x_index = ((n * Cin + first_channel + ic) * H + ih) * W_in + iw;
                                const int w_index = ((oc * channels_per_group + ic) * K + kh) * K + kw;
                                sum += X[x_index] * W[w_index];
                            }
                        }
                    }
                    if (bias_count) sum += Bias[oc];
                    Y[((n * Cout + oc) * H_out + oh) * W_out + ow] = sum;
                }
            }
        }
    }
}
