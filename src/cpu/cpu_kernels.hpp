// CPU compute kernels (ARM64 NEON `sdot` fast paths with portable fallbacks).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/gguf.hpp"
#include "model/model.hpp"

namespace fenrir {
class ThreadPool;
}

namespace fenrir::cpu {

// Rows of activations quantized to Q8 blocks for the integer dot products.
struct QuantizedRows {
    int64_t k = 0;
    std::vector<int8_t> q;   // [rows][k]
    std::vector<float> d;    // [rows][k / 32] block scales
    std::vector<float> s;    // [rows][k / 32] d * sum(q)

    void quantize(const float* x, int rows, int64_t row_len, ThreadPool* pool);
    const int8_t* q_row(int r) const { return q.data() + static_cast<size_t>(r) * static_cast<size_t>(k); }
    const float* d_row(int r) const { return d.data() + static_cast<size_t>(r) * static_cast<size_t>(k / 32); }
    const float* s_row(int r) const { return s.data() + static_cast<size_t>(r) * static_cast<size_t>(k / 32); }
};

// True when `t` is computed with quantized (int8) activations.
bool uses_quantized_activations(GgmlType t);

// Dot product of one weight row of type `t` (length k) with an activation row
// given both in fp32 (`x`, used by F32/F16 weights) and as Q8 blocks
// (`xq`, `xd`, `xs`, used by every quantized type).
float vec_dot(GgmlType t, const void* w_row, int64_t k, const float* x, const int8_t* xq, const float* xd,
              const float* xs);

// The portable C++ kernels vec_dot() runs where ARM64 dotprod is unavailable,
// callable on every host so tests can check them against the NEON paths.
float vec_dot_portable(GgmlType t, const void* w_row, int64_t k, const float* x, const int8_t* xq, const float* xd,
                       const float* xs);

// y[t][m] = dot(W row m, x[t]) (+ bias[m]) for t < n_tokens and every row of
// `w` (ne[0] = K, ne[1] = M). `xq` must hold `x` quantized.
void matmul(const GgufTensor& w, const float* x, const QuantizedRows& xq, int n_tokens, float* y, const float* bias,
            ThreadPool& pool);

// out = x / rms(x) * w (w may be null: no weight). `out` may alias `x`.
void rmsnorm(const float* x, const float* w, float* out, int64_t n, float eps);

// Rotates the first n_rot dims of each head of one token in place.
// `cos_sin` is the token's row of Model::rope_table.
void rope(float* x, int n_heads, int head_dim, int n_rot, RopeStyle style, const float* cos_sin);

// out = silu(gate) * up
void swiglu(const float* gate, const float* up, float* out, int64_t n);

// Softmax attention of one query head over n_keys cached positions. Key and
// value rows are fp16 with `stride` elements between consecutive slots; key j
// lives in slot (first + j) % ring, so a sliding window can wrap around a
// ring buffer (first = 0 and ring >= n_keys for a plain cache). `scores`
// must hold n_keys floats.
void attention_head(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int64_t stride, int head_dim,
                    int first, int n_keys, int ring, float scale, float* scores, float* out);

int32_t argmax(const float* x, int64_t n);

}  // namespace fenrir::cpu
