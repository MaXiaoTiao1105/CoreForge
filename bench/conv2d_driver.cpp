// Native single-thread FP32 cross-correlation correctness and full-call timing.
#include <ATen/ops/conv2d.h>
#include <ATen/ops/empty.h>
#include <c10/core/InferenceMode.h>
#include "allocated_output_driver.h"

using Kernel = void (*)(const float*, const float*, const float*, float*,
                        int, int, int, int, int, int, int, int, int, int, int);

int main(int argc, char** argv) {
    try {
        if (argc != 17) throw std::runtime_error("invalid Conv2D driver arguments");
        const std::string side = argv[1], mode = argv[2];
        const std::string inputs = argv[3], outputs = argv[4];
        const int n = std::stoi(argv[5]), cin = std::stoi(argv[6]);
        const int h = std::stoi(argv[7]), w = std::stoi(argv[8]), cout = std::stoi(argv[9]);
        const int kernel = std::stoi(argv[10]), stride = std::stoi(argv[11]), padding = std::stoi(argv[12]);
        const int dilation = std::stoi(argv[13]), groups = std::stoi(argv[14]), bias_count = std::stoi(argv[15]);
        if (n <= 0 || cin <= 0 || h <= 0 || w <= 0 || cout <= 0 || kernel <= 0 ||
            stride <= 0 || padding < 0 || dilation <= 0 || groups <= 0 ||
            cin % groups || cout % groups || (bias_count != 0 && bias_count != cout)) {
            throw std::runtime_error("invalid Conv2D geometry");
        }
        const int effective_kernel = dilation * (kernel - 1) + 1;
        if (h + 2 * padding < effective_kernel || w + 2 * padding < effective_kernel) {
            throw std::runtime_error("Conv2D kernel exceeds padded input");
        }
        const int oh = (h + 2 * padding - effective_kernel) / stride + 1;
        const int ow = (w + 2 * padding - effective_kernel) / stride + 1;
        at::set_num_threads(1);
        at::set_num_interop_threads(1);
        c10::InferenceMode inference(true);
        std::vector<float> x_values, weight_values, bias_values;
        const auto x = native_output::load(inputs, "X", {n, cin, h, w}, x_values);
        const auto weights = native_output::load(inputs, "W", {cout, cin / groups, kernel, kernel}, weight_values);
        std::optional<at::Tensor> bias;
        if (bias_count) bias = native_output::load(inputs, "Bias", {bias_count}, bias_values);

        if (side == "pytorch") {
            native_output::run(mode, outputs, "Y", [&] {
                return at::conv2d(x, weights, bias, {stride, stride},
                                  at::IntArrayRef{padding, padding}, {dilation, dilation}, groups);
            });
        } else if (side == "candidate") {
            const native_output::Library library(argv[16]);
            const auto entry = library.symbol<Kernel>("conv2d_f32");
            native_output::run(mode, outputs, "Y", [&] {
                auto output = at::empty({n, cout, oh, ow}, x.options());
                float* data = output.mutable_data_ptr<float>();
                if (mode == "correct") std::fill_n(data, output.numel(), std::numeric_limits<float>::quiet_NaN());
                entry(x_values.data(), weight_values.data(), bias_count ? bias_values.data() : nullptr, data,
                      n, cin, h, w, cout, kernel, stride, padding, dilation, groups, bias_count);
                return output;
            });
        } else {
            throw std::runtime_error("invalid driver side");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
