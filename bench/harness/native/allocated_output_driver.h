// Common native timing for operators whose regular ATen entry allocates its result.
#pragma once
#include <ATen/core/Tensor.h>
#include <ATen/Parallel.h>
#include <ATen/ops/from_blob.h>
#include <algorithm>
#include <cmath>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <time.h>
#include <vector>
#include "perf_region.h"

namespace native_output {

inline at::Tensor load(const std::string& directory, const char* name,
                       at::IntArrayRef shape, std::vector<float>& values) {
    size_t count = 1;
    for (auto dimension : shape) count *= dimension;
    values.resize(count);
    std::ifstream input(directory + "/" + name + ".bin", std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(values.data()), count * sizeof(float))) {
        throw std::runtime_error(std::string("cannot read ") + name);
    }
    return at::from_blob(values.data(), shape, at::TensorOptions().dtype(at::kFloat));
}

class Library {
public:
    explicit Library(const char* path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(handle); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    template <class Kernel>
    Kernel symbol(const char* name) const {
        auto function = reinterpret_cast<Kernel>(dlsym(handle, name));
        if (!function) throw std::runtime_error(std::string("candidate has no ") + name + " entry");
        return function;
    }

private:
    void* handle;
};

inline int blas_threads() {
    for (const char* name : {"openblas_get_num_threads", "openblas_get_num_threads64_"}) {
        auto query = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, name));
        if (query) return query();
    }
    return -1;
}

inline void check_threads() {
    const int blas = blas_threads();
    if (at::get_num_threads() != 1 || at::get_num_interop_threads() != 1 || (blas != -1 && blas != 1)) {
        throw std::runtime_error("runtime thread count is not one");
    }
}

inline double now_seconds() {
    timespec time{};
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec + 1e-9 * time.tv_nsec;
}

template <class Call>
void run(const std::string& mode, const std::string& directory, const char* name, Call call) {
    check_threads();
    if (mode == "probe") {
        const double start = now_seconds();
        { auto output = call(); } // Include destruction, as in the sample loop.
        const double ns = (now_seconds() - start) * 1e9;
        if (!std::isfinite(ns) || ns <= 0) throw std::runtime_error("invalid probe sample");
        std::cout << std::setprecision(17) << "BENCH_SAMPLE ns_per_iter=" << ns << " iters=1\n";
    } else if (mode == "sample") {
        call();
        double start = now_seconds();
        call();
        const double single = std::max(now_seconds() - start, 1e-12);
        const int iterations = static_cast<int>(std::clamp(COREFORGE_TARGET_SEC / single + 1, 1.0, 1000000.0));
        for (int warmup = 0; warmup < 2; ++warmup) {
            for (int i = 0; i < iterations; ++i) call();
        }
        start = now_seconds();
        for (int i = 0; i < iterations; ++i) call();
        const double ns = (now_seconds() - start) * 1e9 / iterations;
        if (!std::isfinite(ns) || ns <= 0) throw std::runtime_error("invalid timing sample");
        std::cout << std::setprecision(17) << "BENCH_SAMPLE ns_per_iter=" << ns
                  << " iters=" << iterations << '\n';
    } else if (mode == "profile") {
        profile_region(call);
    } else if (mode != "correct") {
        throw std::runtime_error("invalid driver mode");
    }
    // Serialize the logical output outside the measured region, for either side.
    const at::Tensor output = call().contiguous();
    check_threads();
    std::ofstream file(directory + "/" + name + ".bin", std::ios::binary);
    if (!file.write(reinterpret_cast<const char*>(output.const_data_ptr<float>()), output.nbytes())) {
        throw std::runtime_error("cannot write output");
    }
    std::cout << "NATIVE_RUNTIME threads=" << at::get_num_threads()
              << " interop_threads=" << at::get_num_interop_threads()
              << " openblas_threads=" << blas_threads() << '\n';
}

}  // namespace native_output
