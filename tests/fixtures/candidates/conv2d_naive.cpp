// Direct FP32 NCHW/OIHW cross-correlation with one scalar sum per output.
extern "C" void conv2d_f32(const float* X, const float* W, const float* Bias, float* Y,
                           int N, int Cin, int H, int W_in, int Cout, int K, int stride,
                           int padding, int dilation, int groups, int bias_count) {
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
