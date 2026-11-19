#include <cstddef>
#include <cstdint>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

extern "C" void conv2d_f32(const float* X, const float* W, const float* Bias, float* Y,
                           int N, int Cin, int H, int W_in, int Cout, int K, int stride,
                           int padding, int dilation, int groups, int bias_count) {
#if defined(__ARM_FEATURE_SVE)
    if (K == 3 && stride == 1 && padding == 1 && dilation == 1 &&
        groups > 0 && Cin == groups && Cout == groups && H > 0 && W_in >= 2) {
        const std::size_t plane = static_cast<std::size_t>(H) * W_in;
        const uint64_t vl = svcntw();
        for (int n = 0; n < N; ++n) {
            for (int c = 0; c < Cin; ++c) {
                const float* x = X + (static_cast<std::size_t>(n) * Cin + c) * plane;
                float* y = Y + (static_cast<std::size_t>(n) * Cout + c) * plane;
                const float* w = W + static_cast<std::size_t>(c) * 9;
                const svfloat32_t w00 = svdup_f32(w[0]);
                const svfloat32_t w01 = svdup_f32(w[1]);
                const svfloat32_t w02 = svdup_f32(w[2]);
                const svfloat32_t w10 = svdup_f32(w[3]);
                const svfloat32_t w11 = svdup_f32(w[4]);
                const svfloat32_t w12 = svdup_f32(w[5]);
                const svfloat32_t w20 = svdup_f32(w[6]);
                const svfloat32_t w21 = svdup_f32(w[7]);
                const svfloat32_t w22 = svdup_f32(w[8]);
                const float bias = bias_count ? Bias[c] : 0.0f;

                auto edges = [&](int h) {
                    float* out = y + static_cast<std::size_t>(h) * W_in;
                    for (int edge = 0; edge < 2; ++edge) {
                        const int col = edge ? W_in - 1 : 0;
                        float sum = 0.0f;
                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = h + kh - 1;
                            if (ih < 0 || ih >= H) continue;
                            const float* row = x + static_cast<std::size_t>(ih) * W_in;
                            for (int kw = 0; kw < 3; ++kw) {
                                const int iw = col + kw - 1;
                                if (iw >= 0 && iw < W_in) sum += row[iw] * w[kh * 3 + kw];
                            }
                        }
                        if (bias_count) sum += bias;
                        out[col] = sum;
                    }
                };

                int h = 0;
                while (h < H) {
                    if (h >= 1 && h + 2 < H) {
                        edges(h);
                        edges(h + 1);
                        const float* r0 = x + static_cast<std::size_t>(h - 1) * W_in;
                        const float* r1 = r0 + W_in;
                        const float* r2 = r1 + W_in;
                        const float* r3 = r2 + W_in;
                        float* out0 = y + static_cast<std::size_t>(h) * W_in;
                        float* out1 = out0 + W_in;
                        for (uint64_t col = 1; col < static_cast<uint64_t>(W_in - 1); col += vl) {
                            const svbool_t pg = svwhilelt_b32(col, static_cast<uint64_t>(W_in - 1));
                            svfloat32_t a = svdup_f32(0.0f);
                            svfloat32_t b = svdup_f32(0.0f);
                            a = svmla_f32_x(pg, a, svld1_f32(pg, r0 + col - 1), w00);
                            a = svmla_f32_x(pg, a, svld1_f32(pg, r0 + col), w01);
                            a = svmla_f32_x(pg, a, svld1_f32(pg, r0 + col + 1), w02);

                            svfloat32_t v = svld1_f32(pg, r1 + col - 1);
                            a = svmla_f32_x(pg, a, v, w10);
                            b = svmla_f32_x(pg, b, v, w00);
                            v = svld1_f32(pg, r1 + col);
                            a = svmla_f32_x(pg, a, v, w11);
                            b = svmla_f32_x(pg, b, v, w01);
                            v = svld1_f32(pg, r1 + col + 1);
                            a = svmla_f32_x(pg, a, v, w12);
                            b = svmla_f32_x(pg, b, v, w02);

                            v = svld1_f32(pg, r2 + col - 1);
                            a = svmla_f32_x(pg, a, v, w20);
                            b = svmla_f32_x(pg, b, v, w10);
                            v = svld1_f32(pg, r2 + col);
                            a = svmla_f32_x(pg, a, v, w21);
                            b = svmla_f32_x(pg, b, v, w11);
                            v = svld1_f32(pg, r2 + col + 1);
                            a = svmla_f32_x(pg, a, v, w22);
                            b = svmla_f32_x(pg, b, v, w12);

                            b = svmla_f32_x(pg, b, svld1_f32(pg, r3 + col - 1), w20);
                            b = svmla_f32_x(pg, b, svld1_f32(pg, r3 + col), w21);
                            b = svmla_f32_x(pg, b, svld1_f32(pg, r3 + col + 1), w22);
                            if (bias_count) {
                                const svfloat32_t vb = svdup_f32(bias);
                                a = svadd_f32_x(pg, a, vb);
                                b = svadd_f32_x(pg, b, vb);
                            }
                            svst1_f32(pg, out0 + col, a);
                            svst1_f32(pg, out1 + col, b);
                        }
                        h += 2;
                    } else {
                        edges(h);
                        float* out = y + static_cast<std::size_t>(h) * W_in;
                        const float* mid = x + static_cast<std::size_t>(h) * W_in;
                        const float* top = h > 0 ? mid - W_in : nullptr;
                        const float* bot = h + 1 < H ? mid + W_in : nullptr;
                        for (uint64_t col = 1; col < static_cast<uint64_t>(W_in - 1); col += vl) {
                            const svbool_t pg = svwhilelt_b32(col, static_cast<uint64_t>(W_in - 1));
                            svfloat32_t acc = svdup_f32(0.0f);
                            if (top) {
                                acc = svmla_f32_x(pg, acc, svld1_f32(pg, top + col - 1), w00);
                                acc = svmla_f32_x(pg, acc, svld1_f32(pg, top + col), w01);
                                acc = svmla_f32_x(pg, acc, svld1_f32(pg, top + col + 1), w02);
                            }
                            acc = svmla_f32_x(pg, acc, svld1_f32(pg, mid + col - 1), w10);
                            acc = svmla_f32_x(pg, acc, svld1_f32(pg, mid + col), w11);
                            acc = svmla_f32_x(pg, acc, svld1_f32(pg, mid + col + 1), w12);
                            if (bot) {
                                acc = svmla_f32_x(pg, acc, svld1_f32(pg, bot + col - 1), w20);
                                acc = svmla_f32_x(pg, acc, svld1_f32(pg, bot + col), w21);
                                acc = svmla_f32_x(pg, acc, svld1_f32(pg, bot + col + 1), w22);
                            }
                            if (bias_count) acc = svadd_f32_x(pg, acc, svdup_f32(bias));
                            svst1_f32(pg, out + col, acc);
                        }
                        ++h;
                    }
                }
            }
        }
        return;
    }
#endif
    const int H_out = (H + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    const int W_out = (W_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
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
