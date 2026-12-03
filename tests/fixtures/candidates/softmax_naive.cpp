#include <math.h>
#include <stddef.h>

extern "C" void softmax_f32(const float *X, float *Y, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float *x = X + (size_t)r * (size_t)cols;
    float *y = Y + (size_t)r * (size_t)cols;
    float maxv = x[0];
    for (int c = 1; c < cols; ++c) if (x[c] > maxv) maxv = x[c];
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) { y[c] = expf(x[c] - maxv); sum += y[c]; }
    const float inv = (float)(1.0 / sum);
    for (int c = 0; c < cols; ++c) y[c] *= inv;
  }
}
