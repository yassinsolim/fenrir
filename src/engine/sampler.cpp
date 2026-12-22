#include "engine/sampler.hpp"

#include <algorithm>
#include <cmath>

namespace fenrir {
namespace {

uint64_t random_seed() {
    std::random_device rd;
    return (static_cast<uint64_t>(rd()) << 32) ^ rd();
}

}  // namespace

Sampler::Sampler(const SamplerParams& params)
    : params_(params), seed_(params.seed != 0 ? params.seed : random_seed()), rng_(seed_) {}

int32_t Sampler::sample(const float* logits, int n_vocab) {
    if (greedy()) {
        return static_cast<int32_t>(std::max_element(logits, logits + n_vocab) - logits);
    }
    auto& cand = candidates_;
    cand.resize(static_cast<size_t>(n_vocab));
    for (int i = 0; i < n_vocab; ++i) cand[static_cast<size_t>(i)] = {logits[i], i};
    const auto by_logit = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first;
    };

    bool sorted = false;
    if (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < cand.size()) {
        const auto k = static_cast<size_t>(params_.top_k);
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k), cand.end(), by_logit);
        cand.resize(k);
        sorted = true;
    }

    float max_logit = -INFINITY;
    for (const auto& c : cand) max_logit = std::max(max_logit, c.first);

    if (params_.top_p < 1.0f) {
        double total = 0.0;
        for (const auto& c : cand) total += std::exp(static_cast<double>(c.first - max_logit));
        const double target = static_cast<double>(params_.top_p) * total;
        // Grow a sorted prefix until it holds the nucleus; usually a few
        // hundred tokens even for 100K+ vocabularies.
        size_t prefix = sorted ? cand.size() : std::min<size_t>(cand.size(), 64);
        for (;;) {
            if (!sorted) {
                std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(prefix), cand.end(), by_logit);
            }
            double cum = 0.0;
            size_t cut = 0;
            for (size_t i = 0; i < prefix; ++i) {
                cum += std::exp(static_cast<double>(cand[i].first - max_logit));
                if (cum >= target) {
                    cut = i + 1;
                    break;
                }
            }
            if (cut > 0) {
                cand.resize(cut);
                break;
            }
            if (prefix == cand.size()) break;
            prefix = std::min(cand.size(), prefix * 4);
        }
    }

    const double inv_temp = 1.0 / static_cast<double>(params_.temperature);
    double total = 0.0;
    std::vector<double> weights(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        weights[i] = std::exp(static_cast<double>(cand[i].first - max_logit) * inv_temp);
        total += weights[i];
    }
    std::uniform_real_distribution<double> uniform(0.0, total);
    double r = uniform(rng_);
    for (size_t i = 0; i < cand.size(); ++i) {
        r -= weights[i];
        if (r <= 0.0) return cand[i].second;
    }
    return cand.back().second;
}

}  // namespace fenrir
