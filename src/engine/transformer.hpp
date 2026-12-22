// Transformer engine: model + backend + KV cache bookkeeping + generation loop.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "engine/backend.hpp"
#include "engine/sampler.hpp"
#include "model/model.hpp"

namespace fenrir {

struct TransformerOptions {
    std::string model_path;
    BackendKind backend = default_backend();
    BackendOptions backend_options;
};

struct GenerationParams {
    int max_tokens = 128;
    SamplerParams sampling;
    std::vector<std::string> stop;  // stop strings; the matched text is not emitted
    bool ignore_eos = false;
};

struct GenerationStats {
    int n_prompt = 0;      // prompt tokens
    int n_cached = 0;      // prompt tokens whose keys/values were reused
    int n_generated = 0;   // tokens produced, excluding the end-of-generation token
    int n_decode = 0;      // single-token forward passes
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    std::string finish_reason;  // "stop", "length" or "cancelled"

    double prefill_tps() const {
        return prefill_seconds > 0.0 ? (n_prompt - n_cached) / prefill_seconds : 0.0;
    }
    double decode_tps() const { return decode_seconds > 0.0 ? n_decode / decode_seconds : 0.0; }
};

class Transformer {
public:
    // Loads the model and creates the backend. Throws std::runtime_error.
    static std::unique_ptr<Transformer> load(const TransformerOptions& options);

    const Model& model() const { return *model_; }
    const ModelConfig& config() const { return model_->config(); }
    const Tokenizer& tokenizer() const { return model_->tokenizer(); }
    Backend& backend() { return *backend_; }
    const Backend& backend() const { return *backend_; }
    double load_seconds() const { return load_seconds_; }

    // Forgets the KV cache contents.
    void reset() { cached_.clear(); }

    // Evaluates `prompt`, reusing the longest prefix already in the KV cache,
    // then generates up to params.max_tokens tokens. `on_text` receives
    // complete UTF-8 text as it is produced; returning false cancels.
    GenerationStats generate(const std::vector<int32_t>& prompt, const GenerationParams& params,
                             const std::function<bool(std::string_view)>& on_text);

    // Benchmark helpers on synthetic tokens; both return elapsed seconds.
    // bench_prefill() resets the cache and evaluates n prompt tokens;
    // bench_decode() then runs n single-token steps.
    double bench_prefill(int n_tokens);
    double bench_decode(int n_tokens);

private:
    Transformer() = default;
    int32_t evaluate(const int32_t* tokens, int n, bool want_logits, Sampler* sampler);

    std::unique_ptr<Model> model_;
    std::unique_ptr<Backend> backend_;
    std::vector<int32_t> cached_;  // tokens whose keys/values are in the cache
    std::vector<float> logits_;
    double load_seconds_ = 0.0;
};

}  // namespace fenrir
