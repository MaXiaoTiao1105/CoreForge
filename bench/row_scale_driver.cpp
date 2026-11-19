// KernelBench L1/12: the exact broadcast forward, output allocation included.
#include <ATen/ops/mul.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/unsqueeze.h>
#include <c10/core/InferenceMode.h>
#include "allocated_output_driver.h"

using Kernel = void (*)(const float*, const float*, float*, int, int);

int main(int argc, char** argv) {
    try {
        if (argc != 8) throw std::runtime_error("invalid row-scale driver arguments");
        const std::string side = argv[1], mode = argv[2], inputs = argv[3], outputs = argv[4];
        const int n = std::stoi(argv[5]), m = std::stoi(argv[6]);
        if (n <= 0 || m <= 0) throw std::runtime_error("invalid row-scale shape");
        at::set_num_threads(1);
        at::set_num_interop_threads(1);
        c10::InferenceMode inference(true);
        std::vector<float> av, bv;
        const auto a = native_output::load(inputs, "A", {n}, av);
        const auto b = native_output::load(inputs, "B", {n, m}, bv);
        if (side == "pytorch") {
            native_output::run(mode, outputs, "output", [&] { return at::mul(at::unsqueeze(a, 1), b); });
        } else if (side == "candidate") {
            const native_output::Library library(argv[7]);
            const auto entry = library.symbol<Kernel>("row_scale_f32");
            native_output::run(mode, outputs, "output", [&] {
                auto output = at::empty({n, m}, b.options());
                float* data = output.mutable_data_ptr<float>();
                if (mode == "correct") std::fill_n(data, output.numel(), std::numeric_limits<float>::quiet_NaN());
                entry(av.data(), bv.data(), data, n, m);
                return output;
            });
        } else throw std::runtime_error("invalid driver side");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
