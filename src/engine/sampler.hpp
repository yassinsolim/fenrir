// Token sampling: greedy, or temperature with top-k / top-p filtering.
#pragma once

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace fenrir {

struct SamplerParams {
    float temperature = 0.8f;  // <= 0 selects greedy decoding
    int top_k = 40;            // <= 0 keeps every token
    float top_p = 0.95f;       // >= 1 disables nucleus filtering
    uint64_t seed = 0;         // 0 draws a random seed
};

class Sampler {
public:
    explicit Sampler(const SamplerParams& params);

    bool greedy() const { return params_.temperature <= 0.0f; }
    uint64_t seed() const { return seed_; }

    // Applies top-k, then top-p on the softmax of the raw logits, then the
    // temperature, and draws from the remaining tokens.
    int32_t sample(const float* logits, int n_vocab);

private:
    SamplerParams params_;
    uint64_t seed_;
    std::mt19937_64 rng_;
    std::vector<std::pair<float, int32_t>> candidates_;
};

}  // namespace fenrir
