// Native GEMM correctness and timing driver. Python only prepares data/records.
// Usage: driver side mode input_dir output_dir M N K candidate.so
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>
#include "perf_region.h"

using Kernel = void (*)(const float*, const float*, float*, int, int, int);

static double now_sec() {
  timespec ts{};
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) throw std::runtime_error("clock failed");
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static std::vector<float> load(const std::string& path, size_t count) {
  std::vector<float> values(count);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(values.data()), count * sizeof(float)))
    throw std::runtime_error("cannot read input: " + path);
  return values;
}

static int blas_threads() {
  // OpenBLAS exposes this on the installed ARM build; -1 means unavailable.
  for (const char* name : {"openblas_get_num_threads", "openblas_get_num_threads64_"}) {
    auto query = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, name));
    if (query) return query();
  }
  return -1;
}

static void check_threads() {
  if (at::get_num_threads() != 1 || at::get_num_interop_threads() != 1 ||
      (blas_threads() != -1 && blas_threads() != 1))
    throw std::runtime_error("runtime thread count is not one");
}

template <class Call> static void sample(Call call) {
  call();
  double start = now_sec();
  call();
  const double single = std::max(now_sec() - start, 1e-12);
  const int iters = static_cast<int>(std::clamp(COREFORGE_TARGET_SEC / single + 1, 1.0, 1000000.0));
  for (int warmup = 0; warmup < 2; ++warmup)
    for (int i = 0; i < iters; ++i) call();
  start = now_sec();
  for (int i = 0; i < iters; ++i) call();
  const double ns = (now_sec() - start) * 1e9 / iters;
  if (!std::isfinite(ns) || ns <= 0) throw std::runtime_error("invalid timing sample");
  call(); // Output check is outside the timing interval, equally for both sides.
  std::cout << std::setprecision(17) << "BENCH_SAMPLE ns_per_iter=" << ns
            << " iters=" << iters << '\n';
}

int main(int argc, char** argv) {
  try {
    if (argc != 9) throw std::runtime_error("expected side mode input output M N K candidate.so");
    const std::string side = argv[1], mode = argv[2];
    if ((side != "candidate" && side != "pytorch") ||
        (mode != "correct" && mode != "sample" && mode != "profile")) throw std::runtime_error("invalid side or mode");
    const int m = std::stoi(argv[5]), n = std::stoi(argv[6]), k = std::stoi(argv[7]);
    if (m <= 0 || n <= 0 || k <= 0) throw std::runtime_error("invalid GEMM shape");
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
    c10::InferenceMode inference(true); // One guard outside all timed iterations.
    auto a = load(std::string(argv[3]) + "/A.bin", size_t(m) * k);
    auto b = load(std::string(argv[3]) + "/B.bin", size_t(k) * n);
    std::vector<float> c(size_t(m) * n);
    const auto options = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    auto ta = at::from_blob(a.data(), {m, k}, options);
    auto tb = at::from_blob(b.data(), {k, n}, options);
    auto tc = at::from_blob(c.data(), {m, n}, options);
    void* library = nullptr;
    Kernel kernel = nullptr;
    if (side == "candidate") {
      library = dlopen(argv[8], RTLD_NOW | RTLD_LOCAL);
      if (!library) throw std::runtime_error(dlerror());
      kernel = reinterpret_cast<Kernel>(dlsym(library, "gemm_f32"));
      if (!kernel) throw std::runtime_error("candidate has no gemm_f32 entry");
    }
    check_threads();
    auto candidate = [&] { kernel(a.data(), b.data(), c.data(), m, n, k); };
    auto pytorch = [&] { at::mm_out(tc, ta, tb); };
    if (mode == "correct") {
      if (side == "candidate") candidate(); else pytorch();
    } else if (mode == "profile") {
      if (side == "candidate") profile_region(candidate); else profile_region(pytorch);
    } else {
      if (side == "candidate") sample(candidate); else sample(pytorch);
    }
    check_threads();
    std::ofstream output(std::string(argv[4]) + "/C.bin", std::ios::binary);
    if (!output.write(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(float)))
      throw std::runtime_error("cannot write output");
    std::cout << "NATIVE_RUNTIME threads=" << at::get_num_threads()
              << " interop_threads=" << at::get_num_interop_threads()
              << " openblas_threads=" << blas_threads() << '\n';
    if (library) dlclose(library);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
