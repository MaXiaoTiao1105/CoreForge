// ARM SVE hardware calibration probes compiled in the candidate shared-library context.
// The Python runner owns bounded subprocesses, environment fingerprints and JSON.
#include <arm_sve.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

static volatile float g_sink = 0.0f;
static double now_sec() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

extern "C" __attribute__((noinline)) int64_t cfwm_sve_vl() { return (int64_t)svcntw(); }

extern "C" __attribute__((noinline)) double cfwm_fma_4(int64_t iters) {
    svbool_t p0 = svptrue_b32();
    svfloat32_t mul = svdup_n_f32(1.000001f), add = svdup_n_f32(0.000001f);
    svfloat32_t c0 = svdup_n_f32(0.01f * 1);
    svfloat32_t c1 = svdup_n_f32(0.01f * 2);
    svfloat32_t c2 = svdup_n_f32(0.01f * 3);
    svfloat32_t c3 = svdup_n_f32(0.01f * 4);
    double t0 = now_sec();
    for (int64_t it = 0; it < iters; ++it) {
        c0 = svmla_f32_m(p0, c0, mul, add);
        c1 = svmla_f32_m(p0, c1, mul, add);
        c2 = svmla_f32_m(p0, c2, mul, add);
        c3 = svmla_f32_m(p0, c3, mul, add);
    }
    double dt = now_sec() - t0;
    svfloat32_t total = svdup_n_f32(0.0f);
    total = svadd_f32_m(p0, total, c0);
    total = svadd_f32_m(p0, total, c1);
    total = svadd_f32_m(p0, total, c2);
    total = svadd_f32_m(p0, total, c3);
    g_sink = svaddv_f32(p0, total);
    return (double)iters * 4.0 * (double)svcntw() * 2.0 / dt / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_fma_8(int64_t iters) {
    svbool_t p0 = svptrue_b32();
    svfloat32_t mul = svdup_n_f32(1.000001f), add = svdup_n_f32(0.000001f);
    svfloat32_t c0 = svdup_n_f32(0.01f * 1);
    svfloat32_t c1 = svdup_n_f32(0.01f * 2);
    svfloat32_t c2 = svdup_n_f32(0.01f * 3);
    svfloat32_t c3 = svdup_n_f32(0.01f * 4);
    svfloat32_t c4 = svdup_n_f32(0.01f * 5);
    svfloat32_t c5 = svdup_n_f32(0.01f * 6);
    svfloat32_t c6 = svdup_n_f32(0.01f * 7);
    svfloat32_t c7 = svdup_n_f32(0.01f * 8);
    double t0 = now_sec();
    for (int64_t it = 0; it < iters; ++it) {
        c0 = svmla_f32_m(p0, c0, mul, add);
        c1 = svmla_f32_m(p0, c1, mul, add);
        c2 = svmla_f32_m(p0, c2, mul, add);
        c3 = svmla_f32_m(p0, c3, mul, add);
        c4 = svmla_f32_m(p0, c4, mul, add);
        c5 = svmla_f32_m(p0, c5, mul, add);
        c6 = svmla_f32_m(p0, c6, mul, add);
        c7 = svmla_f32_m(p0, c7, mul, add);
    }
    double dt = now_sec() - t0;
    svfloat32_t total = svdup_n_f32(0.0f);
    total = svadd_f32_m(p0, total, c0);
    total = svadd_f32_m(p0, total, c1);
    total = svadd_f32_m(p0, total, c2);
    total = svadd_f32_m(p0, total, c3);
    total = svadd_f32_m(p0, total, c4);
    total = svadd_f32_m(p0, total, c5);
    total = svadd_f32_m(p0, total, c6);
    total = svadd_f32_m(p0, total, c7);
    g_sink = svaddv_f32(p0, total);
    return (double)iters * 8.0 * (double)svcntw() * 2.0 / dt / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_fma_12(int64_t iters) {
    svbool_t p0 = svptrue_b32();
    svfloat32_t mul = svdup_n_f32(1.000001f), add = svdup_n_f32(0.000001f);
    svfloat32_t c0 = svdup_n_f32(0.01f * 1);
    svfloat32_t c1 = svdup_n_f32(0.01f * 2);
    svfloat32_t c2 = svdup_n_f32(0.01f * 3);
    svfloat32_t c3 = svdup_n_f32(0.01f * 4);
    svfloat32_t c4 = svdup_n_f32(0.01f * 5);
    svfloat32_t c5 = svdup_n_f32(0.01f * 6);
    svfloat32_t c6 = svdup_n_f32(0.01f * 7);
    svfloat32_t c7 = svdup_n_f32(0.01f * 8);
    svfloat32_t c8 = svdup_n_f32(0.01f * 9);
    svfloat32_t c9 = svdup_n_f32(0.01f * 10);
    svfloat32_t c10 = svdup_n_f32(0.01f * 11);
    svfloat32_t c11 = svdup_n_f32(0.01f * 12);
    double t0 = now_sec();
    for (int64_t it = 0; it < iters; ++it) {
        c0 = svmla_f32_m(p0, c0, mul, add);
        c1 = svmla_f32_m(p0, c1, mul, add);
        c2 = svmla_f32_m(p0, c2, mul, add);
        c3 = svmla_f32_m(p0, c3, mul, add);
        c4 = svmla_f32_m(p0, c4, mul, add);
        c5 = svmla_f32_m(p0, c5, mul, add);
        c6 = svmla_f32_m(p0, c6, mul, add);
        c7 = svmla_f32_m(p0, c7, mul, add);
        c8 = svmla_f32_m(p0, c8, mul, add);
        c9 = svmla_f32_m(p0, c9, mul, add);
        c10 = svmla_f32_m(p0, c10, mul, add);
        c11 = svmla_f32_m(p0, c11, mul, add);
    }
    double dt = now_sec() - t0;
    svfloat32_t total = svdup_n_f32(0.0f);
    total = svadd_f32_m(p0, total, c0);
    total = svadd_f32_m(p0, total, c1);
    total = svadd_f32_m(p0, total, c2);
    total = svadd_f32_m(p0, total, c3);
    total = svadd_f32_m(p0, total, c4);
    total = svadd_f32_m(p0, total, c5);
    total = svadd_f32_m(p0, total, c6);
    total = svadd_f32_m(p0, total, c7);
    total = svadd_f32_m(p0, total, c8);
    total = svadd_f32_m(p0, total, c9);
    total = svadd_f32_m(p0, total, c10);
    total = svadd_f32_m(p0, total, c11);
    g_sink = svaddv_f32(p0, total);
    return (double)iters * 12.0 * (double)svcntw() * 2.0 / dt / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_fma_16(int64_t iters) {
    svbool_t p0 = svptrue_b32();
    svfloat32_t mul = svdup_n_f32(1.000001f), add = svdup_n_f32(0.000001f);
    svfloat32_t c0 = svdup_n_f32(0.01f * 1);
    svfloat32_t c1 = svdup_n_f32(0.01f * 2);
    svfloat32_t c2 = svdup_n_f32(0.01f * 3);
    svfloat32_t c3 = svdup_n_f32(0.01f * 4);
    svfloat32_t c4 = svdup_n_f32(0.01f * 5);
    svfloat32_t c5 = svdup_n_f32(0.01f * 6);
    svfloat32_t c6 = svdup_n_f32(0.01f * 7);
    svfloat32_t c7 = svdup_n_f32(0.01f * 8);
    svfloat32_t c8 = svdup_n_f32(0.01f * 9);
    svfloat32_t c9 = svdup_n_f32(0.01f * 10);
    svfloat32_t c10 = svdup_n_f32(0.01f * 11);
    svfloat32_t c11 = svdup_n_f32(0.01f * 12);
    svfloat32_t c12 = svdup_n_f32(0.01f * 13);
    svfloat32_t c13 = svdup_n_f32(0.01f * 14);
    svfloat32_t c14 = svdup_n_f32(0.01f * 15);
    svfloat32_t c15 = svdup_n_f32(0.01f * 16);
    double t0 = now_sec();
    for (int64_t it = 0; it < iters; ++it) {
        c0 = svmla_f32_m(p0, c0, mul, add);
        c1 = svmla_f32_m(p0, c1, mul, add);
        c2 = svmla_f32_m(p0, c2, mul, add);
        c3 = svmla_f32_m(p0, c3, mul, add);
        c4 = svmla_f32_m(p0, c4, mul, add);
        c5 = svmla_f32_m(p0, c5, mul, add);
        c6 = svmla_f32_m(p0, c6, mul, add);
        c7 = svmla_f32_m(p0, c7, mul, add);
        c8 = svmla_f32_m(p0, c8, mul, add);
        c9 = svmla_f32_m(p0, c9, mul, add);
        c10 = svmla_f32_m(p0, c10, mul, add);
        c11 = svmla_f32_m(p0, c11, mul, add);
        c12 = svmla_f32_m(p0, c12, mul, add);
        c13 = svmla_f32_m(p0, c13, mul, add);
        c14 = svmla_f32_m(p0, c14, mul, add);
        c15 = svmla_f32_m(p0, c15, mul, add);
    }
    double dt = now_sec() - t0;
    svfloat32_t total = svdup_n_f32(0.0f);
    total = svadd_f32_m(p0, total, c0);
    total = svadd_f32_m(p0, total, c1);
    total = svadd_f32_m(p0, total, c2);
    total = svadd_f32_m(p0, total, c3);
    total = svadd_f32_m(p0, total, c4);
    total = svadd_f32_m(p0, total, c5);
    total = svadd_f32_m(p0, total, c6);
    total = svadd_f32_m(p0, total, c7);
    total = svadd_f32_m(p0, total, c8);
    total = svadd_f32_m(p0, total, c9);
    total = svadd_f32_m(p0, total, c10);
    total = svadd_f32_m(p0, total, c11);
    total = svadd_f32_m(p0, total, c12);
    total = svadd_f32_m(p0, total, c13);
    total = svadd_f32_m(p0, total, c14);
    total = svadd_f32_m(p0, total, c15);
    g_sink = svaddv_f32(p0, total);
    return (double)iters * 16.0 * (double)svcntw() * 2.0 / dt / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_fma_24(int64_t iters) {
    svbool_t p0 = svptrue_b32();
    svfloat32_t mul = svdup_n_f32(1.000001f), add = svdup_n_f32(0.000001f);
    svfloat32_t c0 = svdup_n_f32(0.01f * 1);
    svfloat32_t c1 = svdup_n_f32(0.01f * 2);
    svfloat32_t c2 = svdup_n_f32(0.01f * 3);
    svfloat32_t c3 = svdup_n_f32(0.01f * 4);
    svfloat32_t c4 = svdup_n_f32(0.01f * 5);
    svfloat32_t c5 = svdup_n_f32(0.01f * 6);
    svfloat32_t c6 = svdup_n_f32(0.01f * 7);
    svfloat32_t c7 = svdup_n_f32(0.01f * 8);
    svfloat32_t c8 = svdup_n_f32(0.01f * 9);
    svfloat32_t c9 = svdup_n_f32(0.01f * 10);
    svfloat32_t c10 = svdup_n_f32(0.01f * 11);
    svfloat32_t c11 = svdup_n_f32(0.01f * 12);
    svfloat32_t c12 = svdup_n_f32(0.01f * 13);
    svfloat32_t c13 = svdup_n_f32(0.01f * 14);
    svfloat32_t c14 = svdup_n_f32(0.01f * 15);
    svfloat32_t c15 = svdup_n_f32(0.01f * 16);
    svfloat32_t c16 = svdup_n_f32(0.01f * 17);
    svfloat32_t c17 = svdup_n_f32(0.01f * 18);
    svfloat32_t c18 = svdup_n_f32(0.01f * 19);
    svfloat32_t c19 = svdup_n_f32(0.01f * 20);
    svfloat32_t c20 = svdup_n_f32(0.01f * 21);
    svfloat32_t c21 = svdup_n_f32(0.01f * 22);
    svfloat32_t c22 = svdup_n_f32(0.01f * 23);
    svfloat32_t c23 = svdup_n_f32(0.01f * 24);
    double t0 = now_sec();
    for (int64_t it = 0; it < iters; ++it) {
        c0 = svmla_f32_m(p0, c0, mul, add);
        c1 = svmla_f32_m(p0, c1, mul, add);
        c2 = svmla_f32_m(p0, c2, mul, add);
        c3 = svmla_f32_m(p0, c3, mul, add);
        c4 = svmla_f32_m(p0, c4, mul, add);
        c5 = svmla_f32_m(p0, c5, mul, add);
        c6 = svmla_f32_m(p0, c6, mul, add);
        c7 = svmla_f32_m(p0, c7, mul, add);
        c8 = svmla_f32_m(p0, c8, mul, add);
        c9 = svmla_f32_m(p0, c9, mul, add);
        c10 = svmla_f32_m(p0, c10, mul, add);
        c11 = svmla_f32_m(p0, c11, mul, add);
        c12 = svmla_f32_m(p0, c12, mul, add);
        c13 = svmla_f32_m(p0, c13, mul, add);
        c14 = svmla_f32_m(p0, c14, mul, add);
        c15 = svmla_f32_m(p0, c15, mul, add);
        c16 = svmla_f32_m(p0, c16, mul, add);
        c17 = svmla_f32_m(p0, c17, mul, add);
        c18 = svmla_f32_m(p0, c18, mul, add);
        c19 = svmla_f32_m(p0, c19, mul, add);
        c20 = svmla_f32_m(p0, c20, mul, add);
        c21 = svmla_f32_m(p0, c21, mul, add);
        c22 = svmla_f32_m(p0, c22, mul, add);
        c23 = svmla_f32_m(p0, c23, mul, add);
    }
    double dt = now_sec() - t0;
    svfloat32_t total = svdup_n_f32(0.0f);
    total = svadd_f32_m(p0, total, c0);
    total = svadd_f32_m(p0, total, c1);
    total = svadd_f32_m(p0, total, c2);
    total = svadd_f32_m(p0, total, c3);
    total = svadd_f32_m(p0, total, c4);
    total = svadd_f32_m(p0, total, c5);
    total = svadd_f32_m(p0, total, c6);
    total = svadd_f32_m(p0, total, c7);
    total = svadd_f32_m(p0, total, c8);
    total = svadd_f32_m(p0, total, c9);
    total = svadd_f32_m(p0, total, c10);
    total = svadd_f32_m(p0, total, c11);
    total = svadd_f32_m(p0, total, c12);
    total = svadd_f32_m(p0, total, c13);
    total = svadd_f32_m(p0, total, c14);
    total = svadd_f32_m(p0, total, c15);
    total = svadd_f32_m(p0, total, c16);
    total = svadd_f32_m(p0, total, c17);
    total = svadd_f32_m(p0, total, c18);
    total = svadd_f32_m(p0, total, c19);
    total = svadd_f32_m(p0, total, c20);
    total = svadd_f32_m(p0, total, c21);
    total = svadd_f32_m(p0, total, c22);
    total = svadd_f32_m(p0, total, c23);
    g_sink = svaddv_f32(p0, total);
    return (double)iters * 24.0 * (double)svcntw() * 2.0 / dt / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_fma_28(int64_t iters) {
    svbool_t p0 = svptrue_b32();
    svfloat32_t mul = svdup_n_f32(1.000001f), add = svdup_n_f32(0.000001f);
    svfloat32_t c0 = svdup_n_f32(0.01f * 1);
    svfloat32_t c1 = svdup_n_f32(0.01f * 2);
    svfloat32_t c2 = svdup_n_f32(0.01f * 3);
    svfloat32_t c3 = svdup_n_f32(0.01f * 4);
    svfloat32_t c4 = svdup_n_f32(0.01f * 5);
    svfloat32_t c5 = svdup_n_f32(0.01f * 6);
    svfloat32_t c6 = svdup_n_f32(0.01f * 7);
    svfloat32_t c7 = svdup_n_f32(0.01f * 8);
    svfloat32_t c8 = svdup_n_f32(0.01f * 9);
    svfloat32_t c9 = svdup_n_f32(0.01f * 10);
    svfloat32_t c10 = svdup_n_f32(0.01f * 11);
    svfloat32_t c11 = svdup_n_f32(0.01f * 12);
    svfloat32_t c12 = svdup_n_f32(0.01f * 13);
    svfloat32_t c13 = svdup_n_f32(0.01f * 14);
    svfloat32_t c14 = svdup_n_f32(0.01f * 15);
    svfloat32_t c15 = svdup_n_f32(0.01f * 16);
    svfloat32_t c16 = svdup_n_f32(0.01f * 17);
    svfloat32_t c17 = svdup_n_f32(0.01f * 18);
    svfloat32_t c18 = svdup_n_f32(0.01f * 19);
    svfloat32_t c19 = svdup_n_f32(0.01f * 20);
    svfloat32_t c20 = svdup_n_f32(0.01f * 21);
    svfloat32_t c21 = svdup_n_f32(0.01f * 22);
    svfloat32_t c22 = svdup_n_f32(0.01f * 23);
    svfloat32_t c23 = svdup_n_f32(0.01f * 24);
    svfloat32_t c24 = svdup_n_f32(0.01f * 25);
    svfloat32_t c25 = svdup_n_f32(0.01f * 26);
    svfloat32_t c26 = svdup_n_f32(0.01f * 27);
    svfloat32_t c27 = svdup_n_f32(0.01f * 28);
    double t0 = now_sec();
    for (int64_t it = 0; it < iters; ++it) {
        c0 = svmla_f32_m(p0, c0, mul, add);
        c1 = svmla_f32_m(p0, c1, mul, add);
        c2 = svmla_f32_m(p0, c2, mul, add);
        c3 = svmla_f32_m(p0, c3, mul, add);
        c4 = svmla_f32_m(p0, c4, mul, add);
        c5 = svmla_f32_m(p0, c5, mul, add);
        c6 = svmla_f32_m(p0, c6, mul, add);
        c7 = svmla_f32_m(p0, c7, mul, add);
        c8 = svmla_f32_m(p0, c8, mul, add);
        c9 = svmla_f32_m(p0, c9, mul, add);
        c10 = svmla_f32_m(p0, c10, mul, add);
        c11 = svmla_f32_m(p0, c11, mul, add);
        c12 = svmla_f32_m(p0, c12, mul, add);
        c13 = svmla_f32_m(p0, c13, mul, add);
        c14 = svmla_f32_m(p0, c14, mul, add);
        c15 = svmla_f32_m(p0, c15, mul, add);
        c16 = svmla_f32_m(p0, c16, mul, add);
        c17 = svmla_f32_m(p0, c17, mul, add);
        c18 = svmla_f32_m(p0, c18, mul, add);
        c19 = svmla_f32_m(p0, c19, mul, add);
        c20 = svmla_f32_m(p0, c20, mul, add);
        c21 = svmla_f32_m(p0, c21, mul, add);
        c22 = svmla_f32_m(p0, c22, mul, add);
        c23 = svmla_f32_m(p0, c23, mul, add);
        c24 = svmla_f32_m(p0, c24, mul, add);
        c25 = svmla_f32_m(p0, c25, mul, add);
        c26 = svmla_f32_m(p0, c26, mul, add);
        c27 = svmla_f32_m(p0, c27, mul, add);
    }
    double dt = now_sec() - t0;
    svfloat32_t total = svdup_n_f32(0.0f);
    total = svadd_f32_m(p0, total, c0);
    total = svadd_f32_m(p0, total, c1);
    total = svadd_f32_m(p0, total, c2);
    total = svadd_f32_m(p0, total, c3);
    total = svadd_f32_m(p0, total, c4);
    total = svadd_f32_m(p0, total, c5);
    total = svadd_f32_m(p0, total, c6);
    total = svadd_f32_m(p0, total, c7);
    total = svadd_f32_m(p0, total, c8);
    total = svadd_f32_m(p0, total, c9);
    total = svadd_f32_m(p0, total, c10);
    total = svadd_f32_m(p0, total, c11);
    total = svadd_f32_m(p0, total, c12);
    total = svadd_f32_m(p0, total, c13);
    total = svadd_f32_m(p0, total, c14);
    total = svadd_f32_m(p0, total, c15);
    total = svadd_f32_m(p0, total, c16);
    total = svadd_f32_m(p0, total, c17);
    total = svadd_f32_m(p0, total, c18);
    total = svadd_f32_m(p0, total, c19);
    total = svadd_f32_m(p0, total, c20);
    total = svadd_f32_m(p0, total, c21);
    total = svadd_f32_m(p0, total, c22);
    total = svadd_f32_m(p0, total, c23);
    total = svadd_f32_m(p0, total, c24);
    total = svadd_f32_m(p0, total, c25);
    total = svadd_f32_m(p0, total, c26);
    total = svadd_f32_m(p0, total, c27);
    g_sink = svaddv_f32(p0, total);
    return (double)iters * 28.0 * (double)svcntw() * 2.0 / dt / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_fma_30(int64_t iters) {
    svbool_t p0 = svptrue_b32();
    svfloat32_t mul = svdup_n_f32(1.000001f), add = svdup_n_f32(0.000001f);
    svfloat32_t c0 = svdup_n_f32(0.01f * 1);
    svfloat32_t c1 = svdup_n_f32(0.01f * 2);
    svfloat32_t c2 = svdup_n_f32(0.01f * 3);
    svfloat32_t c3 = svdup_n_f32(0.01f * 4);
    svfloat32_t c4 = svdup_n_f32(0.01f * 5);
    svfloat32_t c5 = svdup_n_f32(0.01f * 6);
    svfloat32_t c6 = svdup_n_f32(0.01f * 7);
    svfloat32_t c7 = svdup_n_f32(0.01f * 8);
    svfloat32_t c8 = svdup_n_f32(0.01f * 9);
    svfloat32_t c9 = svdup_n_f32(0.01f * 10);
    svfloat32_t c10 = svdup_n_f32(0.01f * 11);
    svfloat32_t c11 = svdup_n_f32(0.01f * 12);
    svfloat32_t c12 = svdup_n_f32(0.01f * 13);
    svfloat32_t c13 = svdup_n_f32(0.01f * 14);
    svfloat32_t c14 = svdup_n_f32(0.01f * 15);
    svfloat32_t c15 = svdup_n_f32(0.01f * 16);
    svfloat32_t c16 = svdup_n_f32(0.01f * 17);
    svfloat32_t c17 = svdup_n_f32(0.01f * 18);
    svfloat32_t c18 = svdup_n_f32(0.01f * 19);
    svfloat32_t c19 = svdup_n_f32(0.01f * 20);
    svfloat32_t c20 = svdup_n_f32(0.01f * 21);
    svfloat32_t c21 = svdup_n_f32(0.01f * 22);
    svfloat32_t c22 = svdup_n_f32(0.01f * 23);
    svfloat32_t c23 = svdup_n_f32(0.01f * 24);
    svfloat32_t c24 = svdup_n_f32(0.01f * 25);
    svfloat32_t c25 = svdup_n_f32(0.01f * 26);
    svfloat32_t c26 = svdup_n_f32(0.01f * 27);
    svfloat32_t c27 = svdup_n_f32(0.01f * 28);
    svfloat32_t c28 = svdup_n_f32(0.01f * 29);
    svfloat32_t c29 = svdup_n_f32(0.01f * 30);
    double t0 = now_sec();
    for (int64_t it = 0; it < iters; ++it) {
        c0 = svmla_f32_m(p0, c0, mul, add);
        c1 = svmla_f32_m(p0, c1, mul, add);
        c2 = svmla_f32_m(p0, c2, mul, add);
        c3 = svmla_f32_m(p0, c3, mul, add);
        c4 = svmla_f32_m(p0, c4, mul, add);
        c5 = svmla_f32_m(p0, c5, mul, add);
        c6 = svmla_f32_m(p0, c6, mul, add);
        c7 = svmla_f32_m(p0, c7, mul, add);
        c8 = svmla_f32_m(p0, c8, mul, add);
        c9 = svmla_f32_m(p0, c9, mul, add);
        c10 = svmla_f32_m(p0, c10, mul, add);
        c11 = svmla_f32_m(p0, c11, mul, add);
        c12 = svmla_f32_m(p0, c12, mul, add);
        c13 = svmla_f32_m(p0, c13, mul, add);
        c14 = svmla_f32_m(p0, c14, mul, add);
        c15 = svmla_f32_m(p0, c15, mul, add);
        c16 = svmla_f32_m(p0, c16, mul, add);
        c17 = svmla_f32_m(p0, c17, mul, add);
        c18 = svmla_f32_m(p0, c18, mul, add);
        c19 = svmla_f32_m(p0, c19, mul, add);
        c20 = svmla_f32_m(p0, c20, mul, add);
        c21 = svmla_f32_m(p0, c21, mul, add);
        c22 = svmla_f32_m(p0, c22, mul, add);
        c23 = svmla_f32_m(p0, c23, mul, add);
        c24 = svmla_f32_m(p0, c24, mul, add);
        c25 = svmla_f32_m(p0, c25, mul, add);
        c26 = svmla_f32_m(p0, c26, mul, add);
        c27 = svmla_f32_m(p0, c27, mul, add);
        c28 = svmla_f32_m(p0, c28, mul, add);
        c29 = svmla_f32_m(p0, c29, mul, add);
    }
    double dt = now_sec() - t0;
    svfloat32_t total = svdup_n_f32(0.0f);
    total = svadd_f32_m(p0, total, c0);
    total = svadd_f32_m(p0, total, c1);
    total = svadd_f32_m(p0, total, c2);
    total = svadd_f32_m(p0, total, c3);
    total = svadd_f32_m(p0, total, c4);
    total = svadd_f32_m(p0, total, c5);
    total = svadd_f32_m(p0, total, c6);
    total = svadd_f32_m(p0, total, c7);
    total = svadd_f32_m(p0, total, c8);
    total = svadd_f32_m(p0, total, c9);
    total = svadd_f32_m(p0, total, c10);
    total = svadd_f32_m(p0, total, c11);
    total = svadd_f32_m(p0, total, c12);
    total = svadd_f32_m(p0, total, c13);
    total = svadd_f32_m(p0, total, c14);
    total = svadd_f32_m(p0, total, c15);
    total = svadd_f32_m(p0, total, c16);
    total = svadd_f32_m(p0, total, c17);
    total = svadd_f32_m(p0, total, c18);
    total = svadd_f32_m(p0, total, c19);
    total = svadd_f32_m(p0, total, c20);
    total = svadd_f32_m(p0, total, c21);
    total = svadd_f32_m(p0, total, c22);
    total = svadd_f32_m(p0, total, c23);
    total = svadd_f32_m(p0, total, c24);
    total = svadd_f32_m(p0, total, c25);
    total = svadd_f32_m(p0, total, c26);
    total = svadd_f32_m(p0, total, c27);
    total = svadd_f32_m(p0, total, c28);
    total = svadd_f32_m(p0, total, c29);
    g_sink = svaddv_f32(p0, total);
    return (double)iters * 30.0 * (double)svcntw() * 2.0 / dt / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_fma_gflops(int64_t accumulators, int64_t iters) {
    switch (accumulators) {
        case 4: return cfwm_fma_4(iters); case 8: return cfwm_fma_8(iters);
        case 12: return cfwm_fma_12(iters); case 16: return cfwm_fma_16(iters);
        case 24: return cfwm_fma_24(iters); case 28: return cfwm_fma_28(iters);
        case 30: return cfwm_fma_30(iters); default: return 0.0;
    }
}

struct ProbeBuffers {
    float *ap = nullptr, *bp = nullptr, *cp = nullptr;
    int64_t vl = 0, step = 0;
    ProbeBuffers(int64_t mr, int64_t nr_vl, int64_t kc) {
        vl = (int64_t)svcntw(); step = nr_vl * vl;
        if (posix_memalign((void**)&ap, 64, (size_t)kc * (size_t)mr * sizeof(float)) != 0) std::abort();
        if (posix_memalign((void**)&bp, 64, (size_t)kc * (size_t)step * sizeof(float)) != 0) std::abort();
        if (posix_memalign((void**)&cp, 64, (size_t)mr * (size_t)step * sizeof(float)) != 0) std::abort();
        for (int64_t i = 0; i < kc * mr; ++i) ap[i] = 0.001f * (float)(i & 31);
        for (int64_t i = 0; i < kc * step; ++i) bp[i] = 0.001f * (float)((i * 3) & 31);
        std::memset(cp, 0, (size_t)mr * (size_t)step * sizeof(float));
    }
    ~ProbeBuffers() { if (cp) g_sink = cp[0]; std::free(ap); std::free(bp); std::free(cp); }
};

extern "C" __attribute__((noinline)) double cfwm_mk_4x2_u1(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(4, 2, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 2 * vl;
    const int64_t kc_eff = kc - kc % 1;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
        for (int64_t k = 0; k < kc_eff; k += 1) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 4 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 4 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 4 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 4 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
        }
            outer_a += 4 * 1;
            outer_b += step * 1;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 4.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_mk_4x2_u4(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(4, 2, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 2 * vl;
    const int64_t kc_eff = kc - kc % 4;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
        for (int64_t k = 0; k < kc_eff; k += 4) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 4 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 4 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 4 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 4 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
        }
        {
            svfloat32_t b1_0 = svld1_f32(p0, outer_b + 1 * step + 0 * vl);
            svfloat32_t b1_1 = svld1_f32(p0, outer_b + 1 * step + 1 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[1 * 4 + 0]);
            c00 = svmla_f32_m(p0, c00, b1_0, av);
            c01 = svmla_f32_m(p0, c01, b1_1, av);
            av = svdup_n_f32(outer_a[1 * 4 + 1]);
            c10 = svmla_f32_m(p0, c10, b1_0, av);
            c11 = svmla_f32_m(p0, c11, b1_1, av);
            av = svdup_n_f32(outer_a[1 * 4 + 2]);
            c20 = svmla_f32_m(p0, c20, b1_0, av);
            c21 = svmla_f32_m(p0, c21, b1_1, av);
            av = svdup_n_f32(outer_a[1 * 4 + 3]);
            c30 = svmla_f32_m(p0, c30, b1_0, av);
            c31 = svmla_f32_m(p0, c31, b1_1, av);
        }
        {
            svfloat32_t b2_0 = svld1_f32(p0, outer_b + 2 * step + 0 * vl);
            svfloat32_t b2_1 = svld1_f32(p0, outer_b + 2 * step + 1 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[2 * 4 + 0]);
            c00 = svmla_f32_m(p0, c00, b2_0, av);
            c01 = svmla_f32_m(p0, c01, b2_1, av);
            av = svdup_n_f32(outer_a[2 * 4 + 1]);
            c10 = svmla_f32_m(p0, c10, b2_0, av);
            c11 = svmla_f32_m(p0, c11, b2_1, av);
            av = svdup_n_f32(outer_a[2 * 4 + 2]);
            c20 = svmla_f32_m(p0, c20, b2_0, av);
            c21 = svmla_f32_m(p0, c21, b2_1, av);
            av = svdup_n_f32(outer_a[2 * 4 + 3]);
            c30 = svmla_f32_m(p0, c30, b2_0, av);
            c31 = svmla_f32_m(p0, c31, b2_1, av);
        }
        {
            svfloat32_t b3_0 = svld1_f32(p0, outer_b + 3 * step + 0 * vl);
            svfloat32_t b3_1 = svld1_f32(p0, outer_b + 3 * step + 1 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[3 * 4 + 0]);
            c00 = svmla_f32_m(p0, c00, b3_0, av);
            c01 = svmla_f32_m(p0, c01, b3_1, av);
            av = svdup_n_f32(outer_a[3 * 4 + 1]);
            c10 = svmla_f32_m(p0, c10, b3_0, av);
            c11 = svmla_f32_m(p0, c11, b3_1, av);
            av = svdup_n_f32(outer_a[3 * 4 + 2]);
            c20 = svmla_f32_m(p0, c20, b3_0, av);
            c21 = svmla_f32_m(p0, c21, b3_1, av);
            av = svdup_n_f32(outer_a[3 * 4 + 3]);
            c30 = svmla_f32_m(p0, c30, b3_0, av);
            c31 = svmla_f32_m(p0, c31, b3_1, av);
        }
            outer_a += 4 * 4;
            outer_b += step * 4;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 4.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_mk_4x4_u1(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(4, 4, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 4 * vl;
    const int64_t kc_eff = kc - kc % 1;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    int64_t rem2 = tail - 2 * vl;
    svbool_t q2 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem2 > 0 ? rem2 : 0));
    int64_t rem3 = tail - 3 * vl;
    svbool_t q3 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem3 > 0 ? rem3 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c02 = svld1_f32(q2, outer_c + 0 * step + 2 * vl);
    svfloat32_t c03 = svld1_f32(q3, outer_c + 0 * step + 3 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c12 = svld1_f32(q2, outer_c + 1 * step + 2 * vl);
    svfloat32_t c13 = svld1_f32(q3, outer_c + 1 * step + 3 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c22 = svld1_f32(q2, outer_c + 2 * step + 2 * vl);
    svfloat32_t c23 = svld1_f32(q3, outer_c + 2 * step + 3 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
    svfloat32_t c32 = svld1_f32(q2, outer_c + 3 * step + 2 * vl);
    svfloat32_t c33 = svld1_f32(q3, outer_c + 3 * step + 3 * vl);
        for (int64_t k = 0; k < kc_eff; k += 1) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t b0_2 = svld1_f32(p0, outer_b + 0 * step + 2 * vl);
            svfloat32_t b0_3 = svld1_f32(p0, outer_b + 0 * step + 3 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 4 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            c02 = svmla_f32_m(p0, c02, b0_2, av);
            c03 = svmla_f32_m(p0, c03, b0_3, av);
            av = svdup_n_f32(outer_a[0 * 4 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            c12 = svmla_f32_m(p0, c12, b0_2, av);
            c13 = svmla_f32_m(p0, c13, b0_3, av);
            av = svdup_n_f32(outer_a[0 * 4 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            c22 = svmla_f32_m(p0, c22, b0_2, av);
            c23 = svmla_f32_m(p0, c23, b0_3, av);
            av = svdup_n_f32(outer_a[0 * 4 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
            c32 = svmla_f32_m(p0, c32, b0_2, av);
            c33 = svmla_f32_m(p0, c33, b0_3, av);
        }
            outer_a += 4 * 1;
            outer_b += step * 1;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q2, outer_c + 0 * step + 2 * vl, c02);
        svst1_f32(q3, outer_c + 0 * step + 3 * vl, c03);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q2, outer_c + 1 * step + 2 * vl, c12);
        svst1_f32(q3, outer_c + 1 * step + 3 * vl, c13);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q2, outer_c + 2 * step + 2 * vl, c22);
        svst1_f32(q3, outer_c + 2 * step + 3 * vl, c23);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        svst1_f32(q2, outer_c + 3 * step + 2 * vl, c32);
        svst1_f32(q3, outer_c + 3 * step + 3 * vl, c33);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 4.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_mk_6x3_u1(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(6, 3, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 3 * vl;
    const int64_t kc_eff = kc - kc % 1;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    int64_t rem2 = tail - 2 * vl;
    svbool_t q2 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem2 > 0 ? rem2 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c02 = svld1_f32(q2, outer_c + 0 * step + 2 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c12 = svld1_f32(q2, outer_c + 1 * step + 2 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c22 = svld1_f32(q2, outer_c + 2 * step + 2 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
    svfloat32_t c32 = svld1_f32(q2, outer_c + 3 * step + 2 * vl);
    svfloat32_t c40 = svld1_f32(q0, outer_c + 4 * step + 0 * vl);
    svfloat32_t c41 = svld1_f32(q1, outer_c + 4 * step + 1 * vl);
    svfloat32_t c42 = svld1_f32(q2, outer_c + 4 * step + 2 * vl);
    svfloat32_t c50 = svld1_f32(q0, outer_c + 5 * step + 0 * vl);
    svfloat32_t c51 = svld1_f32(q1, outer_c + 5 * step + 1 * vl);
    svfloat32_t c52 = svld1_f32(q2, outer_c + 5 * step + 2 * vl);
        for (int64_t k = 0; k < kc_eff; k += 1) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t b0_2 = svld1_f32(p0, outer_b + 0 * step + 2 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 6 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            c02 = svmla_f32_m(p0, c02, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 6 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            c12 = svmla_f32_m(p0, c12, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 6 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            c22 = svmla_f32_m(p0, c22, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 6 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
            c32 = svmla_f32_m(p0, c32, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 6 + 4]);
            c40 = svmla_f32_m(p0, c40, b0_0, av);
            c41 = svmla_f32_m(p0, c41, b0_1, av);
            c42 = svmla_f32_m(p0, c42, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 6 + 5]);
            c50 = svmla_f32_m(p0, c50, b0_0, av);
            c51 = svmla_f32_m(p0, c51, b0_1, av);
            c52 = svmla_f32_m(p0, c52, b0_2, av);
        }
            outer_a += 6 * 1;
            outer_b += step * 1;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q2, outer_c + 0 * step + 2 * vl, c02);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q2, outer_c + 1 * step + 2 * vl, c12);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q2, outer_c + 2 * step + 2 * vl, c22);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        svst1_f32(q2, outer_c + 3 * step + 2 * vl, c32);
        svst1_f32(q0, outer_c + 4 * step + 0 * vl, c40);
        svst1_f32(q1, outer_c + 4 * step + 1 * vl, c41);
        svst1_f32(q2, outer_c + 4 * step + 2 * vl, c42);
        svst1_f32(q0, outer_c + 5 * step + 0 * vl, c50);
        svst1_f32(q1, outer_c + 5 * step + 1 * vl, c51);
        svst1_f32(q2, outer_c + 5 * step + 2 * vl, c52);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 6.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_mk_6x4_u1(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(6, 4, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 4 * vl;
    const int64_t kc_eff = kc - kc % 1;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    int64_t rem2 = tail - 2 * vl;
    svbool_t q2 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem2 > 0 ? rem2 : 0));
    int64_t rem3 = tail - 3 * vl;
    svbool_t q3 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem3 > 0 ? rem3 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c02 = svld1_f32(q2, outer_c + 0 * step + 2 * vl);
    svfloat32_t c03 = svld1_f32(q3, outer_c + 0 * step + 3 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c12 = svld1_f32(q2, outer_c + 1 * step + 2 * vl);
    svfloat32_t c13 = svld1_f32(q3, outer_c + 1 * step + 3 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c22 = svld1_f32(q2, outer_c + 2 * step + 2 * vl);
    svfloat32_t c23 = svld1_f32(q3, outer_c + 2 * step + 3 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
    svfloat32_t c32 = svld1_f32(q2, outer_c + 3 * step + 2 * vl);
    svfloat32_t c33 = svld1_f32(q3, outer_c + 3 * step + 3 * vl);
    svfloat32_t c40 = svld1_f32(q0, outer_c + 4 * step + 0 * vl);
    svfloat32_t c41 = svld1_f32(q1, outer_c + 4 * step + 1 * vl);
    svfloat32_t c42 = svld1_f32(q2, outer_c + 4 * step + 2 * vl);
    svfloat32_t c43 = svld1_f32(q3, outer_c + 4 * step + 3 * vl);
    svfloat32_t c50 = svld1_f32(q0, outer_c + 5 * step + 0 * vl);
    svfloat32_t c51 = svld1_f32(q1, outer_c + 5 * step + 1 * vl);
    svfloat32_t c52 = svld1_f32(q2, outer_c + 5 * step + 2 * vl);
    svfloat32_t c53 = svld1_f32(q3, outer_c + 5 * step + 3 * vl);
        for (int64_t k = 0; k < kc_eff; k += 1) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t b0_2 = svld1_f32(p0, outer_b + 0 * step + 2 * vl);
            svfloat32_t b0_3 = svld1_f32(p0, outer_b + 0 * step + 3 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 6 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            c02 = svmla_f32_m(p0, c02, b0_2, av);
            c03 = svmla_f32_m(p0, c03, b0_3, av);
            av = svdup_n_f32(outer_a[0 * 6 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            c12 = svmla_f32_m(p0, c12, b0_2, av);
            c13 = svmla_f32_m(p0, c13, b0_3, av);
            av = svdup_n_f32(outer_a[0 * 6 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            c22 = svmla_f32_m(p0, c22, b0_2, av);
            c23 = svmla_f32_m(p0, c23, b0_3, av);
            av = svdup_n_f32(outer_a[0 * 6 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
            c32 = svmla_f32_m(p0, c32, b0_2, av);
            c33 = svmla_f32_m(p0, c33, b0_3, av);
            av = svdup_n_f32(outer_a[0 * 6 + 4]);
            c40 = svmla_f32_m(p0, c40, b0_0, av);
            c41 = svmla_f32_m(p0, c41, b0_1, av);
            c42 = svmla_f32_m(p0, c42, b0_2, av);
            c43 = svmla_f32_m(p0, c43, b0_3, av);
            av = svdup_n_f32(outer_a[0 * 6 + 5]);
            c50 = svmla_f32_m(p0, c50, b0_0, av);
            c51 = svmla_f32_m(p0, c51, b0_1, av);
            c52 = svmla_f32_m(p0, c52, b0_2, av);
            c53 = svmla_f32_m(p0, c53, b0_3, av);
        }
            outer_a += 6 * 1;
            outer_b += step * 1;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q2, outer_c + 0 * step + 2 * vl, c02);
        svst1_f32(q3, outer_c + 0 * step + 3 * vl, c03);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q2, outer_c + 1 * step + 2 * vl, c12);
        svst1_f32(q3, outer_c + 1 * step + 3 * vl, c13);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q2, outer_c + 2 * step + 2 * vl, c22);
        svst1_f32(q3, outer_c + 2 * step + 3 * vl, c23);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        svst1_f32(q2, outer_c + 3 * step + 2 * vl, c32);
        svst1_f32(q3, outer_c + 3 * step + 3 * vl, c33);
        svst1_f32(q0, outer_c + 4 * step + 0 * vl, c40);
        svst1_f32(q1, outer_c + 4 * step + 1 * vl, c41);
        svst1_f32(q2, outer_c + 4 * step + 2 * vl, c42);
        svst1_f32(q3, outer_c + 4 * step + 3 * vl, c43);
        svst1_f32(q0, outer_c + 5 * step + 0 * vl, c50);
        svst1_f32(q1, outer_c + 5 * step + 1 * vl, c51);
        svst1_f32(q2, outer_c + 5 * step + 2 * vl, c52);
        svst1_f32(q3, outer_c + 5 * step + 3 * vl, c53);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 6.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_mk_8x2_u1(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(8, 2, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 2 * vl;
    const int64_t kc_eff = kc - kc % 1;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
    svfloat32_t c40 = svld1_f32(q0, outer_c + 4 * step + 0 * vl);
    svfloat32_t c41 = svld1_f32(q1, outer_c + 4 * step + 1 * vl);
    svfloat32_t c50 = svld1_f32(q0, outer_c + 5 * step + 0 * vl);
    svfloat32_t c51 = svld1_f32(q1, outer_c + 5 * step + 1 * vl);
    svfloat32_t c60 = svld1_f32(q0, outer_c + 6 * step + 0 * vl);
    svfloat32_t c61 = svld1_f32(q1, outer_c + 6 * step + 1 * vl);
    svfloat32_t c70 = svld1_f32(q0, outer_c + 7 * step + 0 * vl);
    svfloat32_t c71 = svld1_f32(q1, outer_c + 7 * step + 1 * vl);
        for (int64_t k = 0; k < kc_eff; k += 1) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 8 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 8 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 8 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 8 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 8 + 4]);
            c40 = svmla_f32_m(p0, c40, b0_0, av);
            c41 = svmla_f32_m(p0, c41, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 8 + 5]);
            c50 = svmla_f32_m(p0, c50, b0_0, av);
            c51 = svmla_f32_m(p0, c51, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 8 + 6]);
            c60 = svmla_f32_m(p0, c60, b0_0, av);
            c61 = svmla_f32_m(p0, c61, b0_1, av);
            av = svdup_n_f32(outer_a[0 * 8 + 7]);
            c70 = svmla_f32_m(p0, c70, b0_0, av);
            c71 = svmla_f32_m(p0, c71, b0_1, av);
        }
            outer_a += 8 * 1;
            outer_b += step * 1;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        svst1_f32(q0, outer_c + 4 * step + 0 * vl, c40);
        svst1_f32(q1, outer_c + 4 * step + 1 * vl, c41);
        svst1_f32(q0, outer_c + 5 * step + 0 * vl, c50);
        svst1_f32(q1, outer_c + 5 * step + 1 * vl, c51);
        svst1_f32(q0, outer_c + 6 * step + 0 * vl, c60);
        svst1_f32(q1, outer_c + 6 * step + 1 * vl, c61);
        svst1_f32(q0, outer_c + 7 * step + 0 * vl, c70);
        svst1_f32(q1, outer_c + 7 * step + 1 * vl, c71);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 8.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_mk_8x3_u1(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(8, 3, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 3 * vl;
    const int64_t kc_eff = kc - kc % 1;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    int64_t rem2 = tail - 2 * vl;
    svbool_t q2 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem2 > 0 ? rem2 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c02 = svld1_f32(q2, outer_c + 0 * step + 2 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c12 = svld1_f32(q2, outer_c + 1 * step + 2 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c22 = svld1_f32(q2, outer_c + 2 * step + 2 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
    svfloat32_t c32 = svld1_f32(q2, outer_c + 3 * step + 2 * vl);
    svfloat32_t c40 = svld1_f32(q0, outer_c + 4 * step + 0 * vl);
    svfloat32_t c41 = svld1_f32(q1, outer_c + 4 * step + 1 * vl);
    svfloat32_t c42 = svld1_f32(q2, outer_c + 4 * step + 2 * vl);
    svfloat32_t c50 = svld1_f32(q0, outer_c + 5 * step + 0 * vl);
    svfloat32_t c51 = svld1_f32(q1, outer_c + 5 * step + 1 * vl);
    svfloat32_t c52 = svld1_f32(q2, outer_c + 5 * step + 2 * vl);
    svfloat32_t c60 = svld1_f32(q0, outer_c + 6 * step + 0 * vl);
    svfloat32_t c61 = svld1_f32(q1, outer_c + 6 * step + 1 * vl);
    svfloat32_t c62 = svld1_f32(q2, outer_c + 6 * step + 2 * vl);
    svfloat32_t c70 = svld1_f32(q0, outer_c + 7 * step + 0 * vl);
    svfloat32_t c71 = svld1_f32(q1, outer_c + 7 * step + 1 * vl);
    svfloat32_t c72 = svld1_f32(q2, outer_c + 7 * step + 2 * vl);
        for (int64_t k = 0; k < kc_eff; k += 1) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t b0_2 = svld1_f32(p0, outer_b + 0 * step + 2 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 8 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            c02 = svmla_f32_m(p0, c02, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            c12 = svmla_f32_m(p0, c12, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            c22 = svmla_f32_m(p0, c22, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
            c32 = svmla_f32_m(p0, c32, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 4]);
            c40 = svmla_f32_m(p0, c40, b0_0, av);
            c41 = svmla_f32_m(p0, c41, b0_1, av);
            c42 = svmla_f32_m(p0, c42, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 5]);
            c50 = svmla_f32_m(p0, c50, b0_0, av);
            c51 = svmla_f32_m(p0, c51, b0_1, av);
            c52 = svmla_f32_m(p0, c52, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 6]);
            c60 = svmla_f32_m(p0, c60, b0_0, av);
            c61 = svmla_f32_m(p0, c61, b0_1, av);
            c62 = svmla_f32_m(p0, c62, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 7]);
            c70 = svmla_f32_m(p0, c70, b0_0, av);
            c71 = svmla_f32_m(p0, c71, b0_1, av);
            c72 = svmla_f32_m(p0, c72, b0_2, av);
        }
            outer_a += 8 * 1;
            outer_b += step * 1;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q2, outer_c + 0 * step + 2 * vl, c02);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q2, outer_c + 1 * step + 2 * vl, c12);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q2, outer_c + 2 * step + 2 * vl, c22);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        svst1_f32(q2, outer_c + 3 * step + 2 * vl, c32);
        svst1_f32(q0, outer_c + 4 * step + 0 * vl, c40);
        svst1_f32(q1, outer_c + 4 * step + 1 * vl, c41);
        svst1_f32(q2, outer_c + 4 * step + 2 * vl, c42);
        svst1_f32(q0, outer_c + 5 * step + 0 * vl, c50);
        svst1_f32(q1, outer_c + 5 * step + 1 * vl, c51);
        svst1_f32(q2, outer_c + 5 * step + 2 * vl, c52);
        svst1_f32(q0, outer_c + 6 * step + 0 * vl, c60);
        svst1_f32(q1, outer_c + 6 * step + 1 * vl, c61);
        svst1_f32(q2, outer_c + 6 * step + 2 * vl, c62);
        svst1_f32(q0, outer_c + 7 * step + 0 * vl, c70);
        svst1_f32(q1, outer_c + 7 * step + 1 * vl, c71);
        svst1_f32(q2, outer_c + 7 * step + 2 * vl, c72);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 8.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_mk_8x3_u2(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(8, 3, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 3 * vl;
    const int64_t kc_eff = kc - kc % 2;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    int64_t rem2 = tail - 2 * vl;
    svbool_t q2 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem2 > 0 ? rem2 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c02 = svld1_f32(q2, outer_c + 0 * step + 2 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c12 = svld1_f32(q2, outer_c + 1 * step + 2 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c22 = svld1_f32(q2, outer_c + 2 * step + 2 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
    svfloat32_t c32 = svld1_f32(q2, outer_c + 3 * step + 2 * vl);
    svfloat32_t c40 = svld1_f32(q0, outer_c + 4 * step + 0 * vl);
    svfloat32_t c41 = svld1_f32(q1, outer_c + 4 * step + 1 * vl);
    svfloat32_t c42 = svld1_f32(q2, outer_c + 4 * step + 2 * vl);
    svfloat32_t c50 = svld1_f32(q0, outer_c + 5 * step + 0 * vl);
    svfloat32_t c51 = svld1_f32(q1, outer_c + 5 * step + 1 * vl);
    svfloat32_t c52 = svld1_f32(q2, outer_c + 5 * step + 2 * vl);
    svfloat32_t c60 = svld1_f32(q0, outer_c + 6 * step + 0 * vl);
    svfloat32_t c61 = svld1_f32(q1, outer_c + 6 * step + 1 * vl);
    svfloat32_t c62 = svld1_f32(q2, outer_c + 6 * step + 2 * vl);
    svfloat32_t c70 = svld1_f32(q0, outer_c + 7 * step + 0 * vl);
    svfloat32_t c71 = svld1_f32(q1, outer_c + 7 * step + 1 * vl);
    svfloat32_t c72 = svld1_f32(q2, outer_c + 7 * step + 2 * vl);
        for (int64_t k = 0; k < kc_eff; k += 2) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t b0_2 = svld1_f32(p0, outer_b + 0 * step + 2 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 8 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            c02 = svmla_f32_m(p0, c02, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            c12 = svmla_f32_m(p0, c12, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            c22 = svmla_f32_m(p0, c22, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
            c32 = svmla_f32_m(p0, c32, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 4]);
            c40 = svmla_f32_m(p0, c40, b0_0, av);
            c41 = svmla_f32_m(p0, c41, b0_1, av);
            c42 = svmla_f32_m(p0, c42, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 5]);
            c50 = svmla_f32_m(p0, c50, b0_0, av);
            c51 = svmla_f32_m(p0, c51, b0_1, av);
            c52 = svmla_f32_m(p0, c52, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 6]);
            c60 = svmla_f32_m(p0, c60, b0_0, av);
            c61 = svmla_f32_m(p0, c61, b0_1, av);
            c62 = svmla_f32_m(p0, c62, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 7]);
            c70 = svmla_f32_m(p0, c70, b0_0, av);
            c71 = svmla_f32_m(p0, c71, b0_1, av);
            c72 = svmla_f32_m(p0, c72, b0_2, av);
        }
        {
            svfloat32_t b1_0 = svld1_f32(p0, outer_b + 1 * step + 0 * vl);
            svfloat32_t b1_1 = svld1_f32(p0, outer_b + 1 * step + 1 * vl);
            svfloat32_t b1_2 = svld1_f32(p0, outer_b + 1 * step + 2 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[1 * 8 + 0]);
            c00 = svmla_f32_m(p0, c00, b1_0, av);
            c01 = svmla_f32_m(p0, c01, b1_1, av);
            c02 = svmla_f32_m(p0, c02, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 1]);
            c10 = svmla_f32_m(p0, c10, b1_0, av);
            c11 = svmla_f32_m(p0, c11, b1_1, av);
            c12 = svmla_f32_m(p0, c12, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 2]);
            c20 = svmla_f32_m(p0, c20, b1_0, av);
            c21 = svmla_f32_m(p0, c21, b1_1, av);
            c22 = svmla_f32_m(p0, c22, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 3]);
            c30 = svmla_f32_m(p0, c30, b1_0, av);
            c31 = svmla_f32_m(p0, c31, b1_1, av);
            c32 = svmla_f32_m(p0, c32, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 4]);
            c40 = svmla_f32_m(p0, c40, b1_0, av);
            c41 = svmla_f32_m(p0, c41, b1_1, av);
            c42 = svmla_f32_m(p0, c42, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 5]);
            c50 = svmla_f32_m(p0, c50, b1_0, av);
            c51 = svmla_f32_m(p0, c51, b1_1, av);
            c52 = svmla_f32_m(p0, c52, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 6]);
            c60 = svmla_f32_m(p0, c60, b1_0, av);
            c61 = svmla_f32_m(p0, c61, b1_1, av);
            c62 = svmla_f32_m(p0, c62, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 7]);
            c70 = svmla_f32_m(p0, c70, b1_0, av);
            c71 = svmla_f32_m(p0, c71, b1_1, av);
            c72 = svmla_f32_m(p0, c72, b1_2, av);
        }
            outer_a += 8 * 2;
            outer_b += step * 2;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q2, outer_c + 0 * step + 2 * vl, c02);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q2, outer_c + 1 * step + 2 * vl, c12);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q2, outer_c + 2 * step + 2 * vl, c22);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        svst1_f32(q2, outer_c + 3 * step + 2 * vl, c32);
        svst1_f32(q0, outer_c + 4 * step + 0 * vl, c40);
        svst1_f32(q1, outer_c + 4 * step + 1 * vl, c41);
        svst1_f32(q2, outer_c + 4 * step + 2 * vl, c42);
        svst1_f32(q0, outer_c + 5 * step + 0 * vl, c50);
        svst1_f32(q1, outer_c + 5 * step + 1 * vl, c51);
        svst1_f32(q2, outer_c + 5 * step + 2 * vl, c52);
        svst1_f32(q0, outer_c + 6 * step + 0 * vl, c60);
        svst1_f32(q1, outer_c + 6 * step + 1 * vl, c61);
        svst1_f32(q2, outer_c + 6 * step + 2 * vl, c62);
        svst1_f32(q0, outer_c + 7 * step + 0 * vl, c70);
        svst1_f32(q1, outer_c + 7 * step + 1 * vl, c71);
        svst1_f32(q2, outer_c + 7 * step + 2 * vl, c72);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 8.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_mk_8x3_u4(int64_t reps, int64_t kc, int64_t tail) {
    ProbeBuffers buffers(8, 3, kc);
    int64_t vl = (int64_t)svcntw(); const int64_t step = 3 * vl;
    const int64_t kc_eff = kc - kc % 4;
    if (kc_eff <= 0) return 0.0;
    svbool_t p0 = svptrue_b32();
    int64_t rem0 = tail - 0 * vl;
    svbool_t q0 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem0 > 0 ? rem0 : 0));
    int64_t rem1 = tail - 1 * vl;
    svbool_t q1 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem1 > 0 ? rem1 : 0));
    int64_t rem2 = tail - 2 * vl;
    svbool_t q2 = svwhilelt_b32((uint64_t)0, (uint64_t)(rem2 > 0 ? rem2 : 0));
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) {
        const float *outer_a = buffers.ap;
        const float *outer_b = buffers.bp;
        float *outer_c = buffers.cp;
    svfloat32_t c00 = svld1_f32(q0, outer_c + 0 * step + 0 * vl);
    svfloat32_t c01 = svld1_f32(q1, outer_c + 0 * step + 1 * vl);
    svfloat32_t c02 = svld1_f32(q2, outer_c + 0 * step + 2 * vl);
    svfloat32_t c10 = svld1_f32(q0, outer_c + 1 * step + 0 * vl);
    svfloat32_t c11 = svld1_f32(q1, outer_c + 1 * step + 1 * vl);
    svfloat32_t c12 = svld1_f32(q2, outer_c + 1 * step + 2 * vl);
    svfloat32_t c20 = svld1_f32(q0, outer_c + 2 * step + 0 * vl);
    svfloat32_t c21 = svld1_f32(q1, outer_c + 2 * step + 1 * vl);
    svfloat32_t c22 = svld1_f32(q2, outer_c + 2 * step + 2 * vl);
    svfloat32_t c30 = svld1_f32(q0, outer_c + 3 * step + 0 * vl);
    svfloat32_t c31 = svld1_f32(q1, outer_c + 3 * step + 1 * vl);
    svfloat32_t c32 = svld1_f32(q2, outer_c + 3 * step + 2 * vl);
    svfloat32_t c40 = svld1_f32(q0, outer_c + 4 * step + 0 * vl);
    svfloat32_t c41 = svld1_f32(q1, outer_c + 4 * step + 1 * vl);
    svfloat32_t c42 = svld1_f32(q2, outer_c + 4 * step + 2 * vl);
    svfloat32_t c50 = svld1_f32(q0, outer_c + 5 * step + 0 * vl);
    svfloat32_t c51 = svld1_f32(q1, outer_c + 5 * step + 1 * vl);
    svfloat32_t c52 = svld1_f32(q2, outer_c + 5 * step + 2 * vl);
    svfloat32_t c60 = svld1_f32(q0, outer_c + 6 * step + 0 * vl);
    svfloat32_t c61 = svld1_f32(q1, outer_c + 6 * step + 1 * vl);
    svfloat32_t c62 = svld1_f32(q2, outer_c + 6 * step + 2 * vl);
    svfloat32_t c70 = svld1_f32(q0, outer_c + 7 * step + 0 * vl);
    svfloat32_t c71 = svld1_f32(q1, outer_c + 7 * step + 1 * vl);
    svfloat32_t c72 = svld1_f32(q2, outer_c + 7 * step + 2 * vl);
        for (int64_t k = 0; k < kc_eff; k += 4) {
        {
            svfloat32_t b0_0 = svld1_f32(p0, outer_b + 0 * step + 0 * vl);
            svfloat32_t b0_1 = svld1_f32(p0, outer_b + 0 * step + 1 * vl);
            svfloat32_t b0_2 = svld1_f32(p0, outer_b + 0 * step + 2 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[0 * 8 + 0]);
            c00 = svmla_f32_m(p0, c00, b0_0, av);
            c01 = svmla_f32_m(p0, c01, b0_1, av);
            c02 = svmla_f32_m(p0, c02, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 1]);
            c10 = svmla_f32_m(p0, c10, b0_0, av);
            c11 = svmla_f32_m(p0, c11, b0_1, av);
            c12 = svmla_f32_m(p0, c12, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 2]);
            c20 = svmla_f32_m(p0, c20, b0_0, av);
            c21 = svmla_f32_m(p0, c21, b0_1, av);
            c22 = svmla_f32_m(p0, c22, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 3]);
            c30 = svmla_f32_m(p0, c30, b0_0, av);
            c31 = svmla_f32_m(p0, c31, b0_1, av);
            c32 = svmla_f32_m(p0, c32, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 4]);
            c40 = svmla_f32_m(p0, c40, b0_0, av);
            c41 = svmla_f32_m(p0, c41, b0_1, av);
            c42 = svmla_f32_m(p0, c42, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 5]);
            c50 = svmla_f32_m(p0, c50, b0_0, av);
            c51 = svmla_f32_m(p0, c51, b0_1, av);
            c52 = svmla_f32_m(p0, c52, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 6]);
            c60 = svmla_f32_m(p0, c60, b0_0, av);
            c61 = svmla_f32_m(p0, c61, b0_1, av);
            c62 = svmla_f32_m(p0, c62, b0_2, av);
            av = svdup_n_f32(outer_a[0 * 8 + 7]);
            c70 = svmla_f32_m(p0, c70, b0_0, av);
            c71 = svmla_f32_m(p0, c71, b0_1, av);
            c72 = svmla_f32_m(p0, c72, b0_2, av);
        }
        {
            svfloat32_t b1_0 = svld1_f32(p0, outer_b + 1 * step + 0 * vl);
            svfloat32_t b1_1 = svld1_f32(p0, outer_b + 1 * step + 1 * vl);
            svfloat32_t b1_2 = svld1_f32(p0, outer_b + 1 * step + 2 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[1 * 8 + 0]);
            c00 = svmla_f32_m(p0, c00, b1_0, av);
            c01 = svmla_f32_m(p0, c01, b1_1, av);
            c02 = svmla_f32_m(p0, c02, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 1]);
            c10 = svmla_f32_m(p0, c10, b1_0, av);
            c11 = svmla_f32_m(p0, c11, b1_1, av);
            c12 = svmla_f32_m(p0, c12, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 2]);
            c20 = svmla_f32_m(p0, c20, b1_0, av);
            c21 = svmla_f32_m(p0, c21, b1_1, av);
            c22 = svmla_f32_m(p0, c22, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 3]);
            c30 = svmla_f32_m(p0, c30, b1_0, av);
            c31 = svmla_f32_m(p0, c31, b1_1, av);
            c32 = svmla_f32_m(p0, c32, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 4]);
            c40 = svmla_f32_m(p0, c40, b1_0, av);
            c41 = svmla_f32_m(p0, c41, b1_1, av);
            c42 = svmla_f32_m(p0, c42, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 5]);
            c50 = svmla_f32_m(p0, c50, b1_0, av);
            c51 = svmla_f32_m(p0, c51, b1_1, av);
            c52 = svmla_f32_m(p0, c52, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 6]);
            c60 = svmla_f32_m(p0, c60, b1_0, av);
            c61 = svmla_f32_m(p0, c61, b1_1, av);
            c62 = svmla_f32_m(p0, c62, b1_2, av);
            av = svdup_n_f32(outer_a[1 * 8 + 7]);
            c70 = svmla_f32_m(p0, c70, b1_0, av);
            c71 = svmla_f32_m(p0, c71, b1_1, av);
            c72 = svmla_f32_m(p0, c72, b1_2, av);
        }
        {
            svfloat32_t b2_0 = svld1_f32(p0, outer_b + 2 * step + 0 * vl);
            svfloat32_t b2_1 = svld1_f32(p0, outer_b + 2 * step + 1 * vl);
            svfloat32_t b2_2 = svld1_f32(p0, outer_b + 2 * step + 2 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[2 * 8 + 0]);
            c00 = svmla_f32_m(p0, c00, b2_0, av);
            c01 = svmla_f32_m(p0, c01, b2_1, av);
            c02 = svmla_f32_m(p0, c02, b2_2, av);
            av = svdup_n_f32(outer_a[2 * 8 + 1]);
            c10 = svmla_f32_m(p0, c10, b2_0, av);
            c11 = svmla_f32_m(p0, c11, b2_1, av);
            c12 = svmla_f32_m(p0, c12, b2_2, av);
            av = svdup_n_f32(outer_a[2 * 8 + 2]);
            c20 = svmla_f32_m(p0, c20, b2_0, av);
            c21 = svmla_f32_m(p0, c21, b2_1, av);
            c22 = svmla_f32_m(p0, c22, b2_2, av);
            av = svdup_n_f32(outer_a[2 * 8 + 3]);
            c30 = svmla_f32_m(p0, c30, b2_0, av);
            c31 = svmla_f32_m(p0, c31, b2_1, av);
            c32 = svmla_f32_m(p0, c32, b2_2, av);
            av = svdup_n_f32(outer_a[2 * 8 + 4]);
            c40 = svmla_f32_m(p0, c40, b2_0, av);
            c41 = svmla_f32_m(p0, c41, b2_1, av);
            c42 = svmla_f32_m(p0, c42, b2_2, av);
            av = svdup_n_f32(outer_a[2 * 8 + 5]);
            c50 = svmla_f32_m(p0, c50, b2_0, av);
            c51 = svmla_f32_m(p0, c51, b2_1, av);
            c52 = svmla_f32_m(p0, c52, b2_2, av);
            av = svdup_n_f32(outer_a[2 * 8 + 6]);
            c60 = svmla_f32_m(p0, c60, b2_0, av);
            c61 = svmla_f32_m(p0, c61, b2_1, av);
            c62 = svmla_f32_m(p0, c62, b2_2, av);
            av = svdup_n_f32(outer_a[2 * 8 + 7]);
            c70 = svmla_f32_m(p0, c70, b2_0, av);
            c71 = svmla_f32_m(p0, c71, b2_1, av);
            c72 = svmla_f32_m(p0, c72, b2_2, av);
        }
        {
            svfloat32_t b3_0 = svld1_f32(p0, outer_b + 3 * step + 0 * vl);
            svfloat32_t b3_1 = svld1_f32(p0, outer_b + 3 * step + 1 * vl);
            svfloat32_t b3_2 = svld1_f32(p0, outer_b + 3 * step + 2 * vl);
            svfloat32_t av;
            av = svdup_n_f32(outer_a[3 * 8 + 0]);
            c00 = svmla_f32_m(p0, c00, b3_0, av);
            c01 = svmla_f32_m(p0, c01, b3_1, av);
            c02 = svmla_f32_m(p0, c02, b3_2, av);
            av = svdup_n_f32(outer_a[3 * 8 + 1]);
            c10 = svmla_f32_m(p0, c10, b3_0, av);
            c11 = svmla_f32_m(p0, c11, b3_1, av);
            c12 = svmla_f32_m(p0, c12, b3_2, av);
            av = svdup_n_f32(outer_a[3 * 8 + 2]);
            c20 = svmla_f32_m(p0, c20, b3_0, av);
            c21 = svmla_f32_m(p0, c21, b3_1, av);
            c22 = svmla_f32_m(p0, c22, b3_2, av);
            av = svdup_n_f32(outer_a[3 * 8 + 3]);
            c30 = svmla_f32_m(p0, c30, b3_0, av);
            c31 = svmla_f32_m(p0, c31, b3_1, av);
            c32 = svmla_f32_m(p0, c32, b3_2, av);
            av = svdup_n_f32(outer_a[3 * 8 + 4]);
            c40 = svmla_f32_m(p0, c40, b3_0, av);
            c41 = svmla_f32_m(p0, c41, b3_1, av);
            c42 = svmla_f32_m(p0, c42, b3_2, av);
            av = svdup_n_f32(outer_a[3 * 8 + 5]);
            c50 = svmla_f32_m(p0, c50, b3_0, av);
            c51 = svmla_f32_m(p0, c51, b3_1, av);
            c52 = svmla_f32_m(p0, c52, b3_2, av);
            av = svdup_n_f32(outer_a[3 * 8 + 6]);
            c60 = svmla_f32_m(p0, c60, b3_0, av);
            c61 = svmla_f32_m(p0, c61, b3_1, av);
            c62 = svmla_f32_m(p0, c62, b3_2, av);
            av = svdup_n_f32(outer_a[3 * 8 + 7]);
            c70 = svmla_f32_m(p0, c70, b3_0, av);
            c71 = svmla_f32_m(p0, c71, b3_1, av);
            c72 = svmla_f32_m(p0, c72, b3_2, av);
        }
            outer_a += 8 * 4;
            outer_b += step * 4;
        }
        svst1_f32(q0, outer_c + 0 * step + 0 * vl, c00);
        svst1_f32(q1, outer_c + 0 * step + 1 * vl, c01);
        svst1_f32(q2, outer_c + 0 * step + 2 * vl, c02);
        svst1_f32(q0, outer_c + 1 * step + 0 * vl, c10);
        svst1_f32(q1, outer_c + 1 * step + 1 * vl, c11);
        svst1_f32(q2, outer_c + 1 * step + 2 * vl, c12);
        svst1_f32(q0, outer_c + 2 * step + 0 * vl, c20);
        svst1_f32(q1, outer_c + 2 * step + 1 * vl, c21);
        svst1_f32(q2, outer_c + 2 * step + 2 * vl, c22);
        svst1_f32(q0, outer_c + 3 * step + 0 * vl, c30);
        svst1_f32(q1, outer_c + 3 * step + 1 * vl, c31);
        svst1_f32(q2, outer_c + 3 * step + 2 * vl, c32);
        svst1_f32(q0, outer_c + 4 * step + 0 * vl, c40);
        svst1_f32(q1, outer_c + 4 * step + 1 * vl, c41);
        svst1_f32(q2, outer_c + 4 * step + 2 * vl, c42);
        svst1_f32(q0, outer_c + 5 * step + 0 * vl, c50);
        svst1_f32(q1, outer_c + 5 * step + 1 * vl, c51);
        svst1_f32(q2, outer_c + 5 * step + 2 * vl, c52);
        svst1_f32(q0, outer_c + 6 * step + 0 * vl, c60);
        svst1_f32(q1, outer_c + 6 * step + 1 * vl, c61);
        svst1_f32(q2, outer_c + 6 * step + 2 * vl, c62);
        svst1_f32(q0, outer_c + 7 * step + 0 * vl, c70);
        svst1_f32(q1, outer_c + 7 * step + 1 * vl, c71);
        svst1_f32(q2, outer_c + 7 * step + 2 * vl, c72);
        asm volatile("" : "+r"(outer_a), "+r"(outer_b), "+r"(outer_c) :: "memory");
    }
    const double flops = 2.0 * (double)reps * (double)kc_eff * 8.0 * (double)step;
    g_sink = buffers.cp[0];
    return flops / (now_sec() - t0) / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_microkernel_gflops(int64_t mr, int64_t nr_vl, int64_t unroll_k, int64_t reps, int64_t kc, int64_t tail) {
    if (mr == 4 && nr_vl == 2 && unroll_k == 1) return cfwm_mk_4x2_u1(reps, kc, tail);
    if (mr == 4 && nr_vl == 2 && unroll_k == 4) return cfwm_mk_4x2_u4(reps, kc, tail);
    if (mr == 4 && nr_vl == 4 && unroll_k == 1) return cfwm_mk_4x4_u1(reps, kc, tail);
    if (mr == 6 && nr_vl == 3 && unroll_k == 1) return cfwm_mk_6x3_u1(reps, kc, tail);
    if (mr == 6 && nr_vl == 4 && unroll_k == 1) return cfwm_mk_6x4_u1(reps, kc, tail);
    if (mr == 8 && nr_vl == 2 && unroll_k == 1) return cfwm_mk_8x2_u1(reps, kc, tail);
    if (mr == 8 && nr_vl == 3 && unroll_k == 1) return cfwm_mk_8x3_u1(reps, kc, tail);
    if (mr == 8 && nr_vl == 3 && unroll_k == 2) return cfwm_mk_8x3_u2(reps, kc, tail);
    if (mr == 8 && nr_vl == 3 && unroll_k == 4) return cfwm_mk_8x3_u4(reps, kc, tail);
    return 0.0;
}

extern "C" __attribute__((noinline)) double cfwm_cache_read_gbps(int64_t size_bytes, int64_t reps) {
    const int64_t vl = (int64_t)svcntw();
    const int64_t bytes = std::max<int64_t>(size_bytes, 4 * vl);
    const int64_t elems = bytes / 4;
    float *data = nullptr;
    if (posix_memalign((void**)&data, 64, (size_t)elems * sizeof(float)) != 0) std::abort();
    for (int64_t i = 0; i < elems; ++i) data[i] = 0.001f * (float)(i & 31);
    svbool_t p0 = svptrue_b32(); svfloat32_t sum = svdup_n_f32(0.0f);
    double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) for (int64_t i = 0; i + vl <= elems; i += vl)
        sum = svadd_f32_m(p0, sum, svld1_f32(p0, data + i));
    asm volatile("" : "+w"(sum) :: "memory");
    g_sink = svaddv_f32(p0, sum); std::free(data);
    return (double)reps * (double)(elems * 4) / (now_sec() - t0) / 1e9;
}

__attribute__((noinline, optimize("no-tree-vectorize")))
static double cfwm_stride_impl(int64_t mr, int64_t stride_bytes, int64_t reps) {
    const int64_t steps = 256; const int64_t stride = std::max<int64_t>(stride_bytes, 4);
    float *data = nullptr;
    if (posix_memalign((void**)&data, 4096, (size_t)mr * (size_t)stride * (size_t)steps + 4096) != 0) std::abort();
    for (int64_t i = 0; i < mr * stride * steps / 4; i += 16) data[i] = 0.001f;
    volatile float sum = 0.0f; double t0 = now_sec();
    for (int64_t r = 0; r < reps; ++r) for (int64_t k = 0; k < steps; ++k)
        for (int64_t row = 0; row < mr; ++row) sum += data[(size_t)k * (size_t)stride / 4 + (size_t)row * (size_t)stride / 4];
    g_sink = sum; std::free(data);
    return (now_sec() - t0) * 1e9 / ((double)reps * steps);
}
extern "C" __attribute__((noinline)) double cfwm_stride_ns_per_k(int64_t mr, int64_t stride_bytes, int64_t reps) { return cfwm_stride_impl(mr, stride_bytes, reps); }

extern "C" __attribute__((noinline)) double cfwm_b_strip_gbps(int64_t stride_bytes, int64_t kc,
                                                               int64_t nr_vl, int64_t reps) {
    const int64_t vl = (int64_t)svcntw();
    const int64_t width = std::max<int64_t>(1, nr_vl) * vl;
    const int64_t stride = std::max<int64_t>(stride_bytes, width * 4);
    const size_t stride_f = (size_t)stride / sizeof(float);
    const size_t elems = (size_t)kc * stride_f + (size_t)width + 64;
    float *data = nullptr;
    if (posix_memalign((void**)&data, 4096, elems * sizeof(float)) != 0) std::abort();
    for (size_t i = 0; i < elems; i += 16) data[i] = 0.001f;
    svbool_t p0 = svptrue_b32();
    svfloat32_t s0 = svdup_n_f32(0.0f), s1 = s0, s2 = s0;
    double t0 = now_sec();
    for (int64_t rep = 0; rep < reps; ++rep) {
        for (int64_t k = 0; k < kc; ++k) {
            const float *p = data + (size_t)k * stride_f;
            s0 = svadd_f32_m(p0, s0, svld1_f32(p0, p));
            if (nr_vl >= 2) s1 = svadd_f32_m(p0, s1, svld1_f32(p0, p + vl));
            if (nr_vl >= 3) s2 = svadd_f32_m(p0, s2, svld1_f32(p0, p + 2 * vl));
        }
        asm volatile("" : "+w"(s0), "+w"(s1), "+w"(s2) :: "memory");
    }
    const double dt = now_sec() - t0;
    g_sink = svaddv_f32(p0, svadd_f32_m(p0, svadd_f32_m(p0, s0, s1), s2));
    std::free(data);
    return (double)reps * (double)kc * (double)width * sizeof(float) / dt / 1e9;
}

extern "C" __attribute__((noinline)) double cfwm_cold_b_gbps(int64_t n, int64_t kc, int64_t nr_vl, int64_t sweeps) {
    const int64_t vl = (int64_t)svcntw(); const int64_t step = std::max<int64_t>(1, nr_vl) * vl;
    if (n <= step || kc <= 0) return 0.0;
    int64_t k_total = n >= 4096 ? 4096 : 2048;
    k_total = (k_total / kc) * kc; if (k_total < kc) k_total = kc;
    const size_t elems = (size_t)k_total * (size_t)n;
    float *data = nullptr; if (posix_memalign((void**)&data, 4096, elems * sizeof(float)) != 0) std::abort();
    for (size_t i = 0; i < elems; i += 16) data[i] = 0.001f;
    svbool_t p0 = svptrue_b32(); svfloat32_t s0 = svdup_n_f32(0.0f), s1 = s0, s2 = s0;
    const int64_t loops = std::max<int64_t>(1, sweeps); double t0 = now_sec();
    for (int64_t sw = 0; sw < loops; ++sw) for (int64_t k0 = 0; k0 < k_total; k0 += kc)
        for (int64_t j0 = 0; j0 + step <= n; j0 += step) for (int64_t k = 0; k < kc; ++k) {
            const float *p = data + (size_t)(k0 + k) * (size_t)n + (size_t)j0;
            s0 = svadd_f32_m(p0, s0, svld1_f32(p0, p));
            s1 = svadd_f32_m(p0, s1, svld1_f32(p0, p + vl));
            if (nr_vl >= 3) s2 = svadd_f32_m(p0, s2, svld1_f32(p0, p + 2 * vl));
        }
    asm volatile("" : "+w"(s0), "+w"(s1), "+w"(s2) :: "memory");
    g_sink = svaddv_f32(p0, svadd_f32_m(p0, svadd_f32_m(p0, s0, s1), s2)); std::free(data);
    const int64_t columns = (n / step) * step;
    return (double)loops * (double)k_total * (double)columns * 4.0 / (now_sec() - t0) / 1e9;
}
