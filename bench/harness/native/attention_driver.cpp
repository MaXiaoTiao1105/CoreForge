// Native single-thread full-call timing for FP32 scaled dot-product attention.
#include <ATen/ops/empty.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/core/InferenceMode.h>
#include "allocated_output_driver.h"

using Kernel = void (*)(const float*, const float*, const float*, const float*, float*,
                        int, int, int, int, int, int, int, int);

int main(int argc, char** argv) {
    try {
        if (argc != 14) throw std::runtime_error("invalid SDPA driver arguments");
        const std::string side = argv[1], mode = argv[2];
        const std::string inputs = argv[3], outputs = argv[4];
        const int b = std::stoi(argv[5]), hq = std::stoi(argv[6]), hkv = std::stoi(argv[7]);
        const int lq = std::stoi(argv[8]), lkv = std::stoi(argv[9]), d = std::stoi(argv[10]);
        const int causal = std::stoi(argv[11]), mask_len = std::stoi(argv[12]);
        if (b <= 0 || hq <= 0 || hkv <= 0 || hq % hkv || lq <= 0 || lkv <= 0 || d <= 0 ||
            (causal != 0 && causal != 1) || (mask_len != 0 && mask_len != lkv) || (causal && mask_len)) {
            throw std::runtime_error("invalid SDPA geometry or masking");
        }
        at::set_num_threads(1);
        at::set_num_interop_threads(1);
        c10::InferenceMode inference(true);
        std::vector<float> q_values, k_values, v_values, mask_values;
        const auto q = native_output::load(inputs, "Q", {b, hq, lq, d}, q_values);
        const auto k = native_output::load(inputs, "K", {b, hkv, lkv, d}, k_values);
        const auto v = native_output::load(inputs, "V", {b, hkv, lkv, d}, v_values);
        std::optional<at::Tensor> mask;
        if (mask_len) mask = native_output::load(inputs, "Mask", {1, 1, 1, mask_len}, mask_values);

        if (side == "pytorch") {
            native_output::run(mode, outputs, "O", [&] {
                return at::scaled_dot_product_attention(q, k, v, mask, 0.0, causal, std::nullopt, hq != hkv);
            });
        } else if (side == "candidate") {
            const native_output::Library library(argv[13]);
            const auto entry = library.symbol<Kernel>("sdpa_f32");
            native_output::run(mode, outputs, "O", [&] {
                auto output = at::empty({b, hq, lq, d}, q.options());
                float* data = output.mutable_data_ptr<float>();
                if (mode == "correct") std::fill_n(data, output.numel(), std::numeric_limits<float>::quiet_NaN());
                entry(q_values.data(), k_values.data(), v_values.data(), mask_len ? mask_values.data() : nullptr,
                      data, b, hq, hkv, lq, lkv, d, causal, mask_len);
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
