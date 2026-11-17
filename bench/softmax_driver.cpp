// Native FP32 softmax correctness and timing driver.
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

using Kernel = void (*)(const float*, float*, int, int);
static double now_sec() { timespec ts{}; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
static std::vector<float> load(const std::string& path, size_t count) {
  std::vector<float> v(count); std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(v.data()), count * sizeof(float))) throw std::runtime_error("cannot read input");
  return v;
}
static int blas_threads() {
  for (const char* name : {"openblas_get_num_threads", "openblas_get_num_threads64_"}) {
    auto q = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, name)); if (q) return q();
  }
  return -1;
}
static void check_threads() {
  if (at::get_num_threads() != 1 || at::get_num_interop_threads() != 1 ||
      (blas_threads() != -1 && blas_threads() != 1)) throw std::runtime_error("runtime thread count is not one");
}
template<class Call> static double sample(Call call) {
  call(); double start = now_sec(); call(); double single = std::max(now_sec() - start, 1e-12);
  int iters = static_cast<int>(std::clamp(COREFORGE_TARGET_SEC / single + 1, 1.0, 1000000.0));
  for (int w = 0; w < 2; ++w) for (int i = 0; i < iters; ++i) call();
  start = now_sec(); for (int i = 0; i < iters; ++i) call();
  double ns = (now_sec() - start) * 1e9 / iters; call();
  if (!std::isfinite(ns) || ns <= 0) throw std::runtime_error("invalid timing sample");
  std::cout << std::setprecision(17) << "BENCH_SAMPLE ns_per_iter=" << ns << " iters=" << iters << '\n'; return ns;
}
int main(int argc, char** argv) {
  try {
    if (argc != 8) throw std::runtime_error("expected side mode input output rows cols candidate.so");
    std::string side = argv[1], mode = argv[2];
    if ((side != "candidate" && side != "pytorch") || (mode != "correct" && mode != "sample" && mode != "profile")) throw std::runtime_error("invalid side or mode");
    int rows = std::stoi(argv[5]), cols = std::stoi(argv[6]);
    if (rows <= 0 || cols <= 0) throw std::runtime_error("invalid softmax shape");
    at::set_num_threads(1); at::set_num_interop_threads(1); c10::InferenceMode inference(true);
    auto x = load(std::string(argv[3]) + "/X.bin", size_t(rows) * cols); std::vector<float> y(size_t(rows) * cols);
    auto options = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    auto tx = at::from_blob(x.data(), {rows, cols}, options); auto ty = at::from_blob(y.data(), {rows, cols}, options);
    void* library = nullptr; Kernel kernel = nullptr;
    if (side == "candidate") { library = dlopen(argv[7], RTLD_NOW | RTLD_LOCAL); if (!library) throw std::runtime_error(dlerror()); kernel = reinterpret_cast<Kernel>(dlsym(library, "softmax_f32")); if (!kernel) throw std::runtime_error("candidate has no softmax_f32 entry"); }
    check_threads(); auto candidate = [&] { kernel(x.data(), y.data(), rows, cols); }; auto pytorch = [&] { at::softmax_out(ty, tx, 1); };
    if (mode == "correct") { if (side == "candidate") candidate(); else pytorch(); }
    else if (mode == "profile") { if (side == "candidate") profile_region(candidate); else profile_region(pytorch); }
    else { if (side == "candidate") sample(candidate); else sample(pytorch); }
    check_threads(); std::ofstream out(std::string(argv[4]) + "/Y.bin", std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(y.data()), y.size() * sizeof(float))) throw std::runtime_error("cannot write output");
    std::cout << "NATIVE_RUNTIME threads=" << at::get_num_threads() << " interop_threads=" << at::get_num_interop_threads() << " openblas_threads=" << blas_threads() << '\n';
    if (library) dlclose(library); return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
