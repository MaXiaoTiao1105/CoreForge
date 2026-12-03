// Standard SDPA: scalar dot products, stable row softmax, then weighted V.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

extern "C" void sdpa_f32(const float* Q, const float* K, const float* V, const float* Mask, float* O,
                         int B, int Hq, int Hkv, int Lq, int Lkv, int D, int causal, int mask_len) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float negative_infinity = -std::numeric_limits<float>::infinity();
    const int queries_per_kv_head = Hq / Hkv;
    std::vector<float> scores(Lkv);
    for (int batch = 0; batch < B; ++batch) {
        for (int head = 0; head < Hq; ++head) {
            const int kv_head = head / queries_per_kv_head;
            const int kv_offset = (batch * Hkv + kv_head) * Lkv * D;
            for (int query = 0; query < Lq; ++query) {
                const int q_offset = ((batch * Hq + head) * Lq + query) * D;
                const int keys = causal ? std::min(query + 1, Lkv) : Lkv;
                float maximum = negative_infinity;
                for (int key = 0; key < keys; ++key) {
                    const int key_offset = kv_offset + key * D;
                    float dot = 0.0f;
                    for (int dimension = 0; dimension < D; ++dimension) {
                        dot += Q[q_offset + dimension] * K[key_offset + dimension];
                    }
                    scores[key] = dot * scale + (mask_len ? Mask[key] : 0.0f);
                    maximum = std::max(maximum, scores[key]);
                }
                float* output = O + q_offset;
                std::fill_n(output, D, 0.0f);
                if (maximum == negative_infinity) continue;

                float total = 0.0f;
                for (int key = 0; key < keys; ++key) {
                    scores[key] = std::exp(scores[key] - maximum);
                    total += scores[key];
                }
                for (int key = 0; key < keys; ++key) {
                    const float probability = scores[key] / total;
                    const int value_offset = kv_offset + key * D;
                    for (int dimension = 0; dimension < D; ++dimension) {
                        output[dimension] += probability * V[value_offset + dimension];
                    }
                }
            }
        }
    }
}
