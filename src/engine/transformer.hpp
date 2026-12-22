// Transformer engine: model + backend + KV cache bookkeeping + generation loop.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/backend.hpp"
#include "engine/chat.hpp"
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
    // Emit control tokens as their text (e.g. "<|message|>") instead of
    // nothing, for chat formats whose replies they structure.
    bool render_special = false;
    // Polled before every prefill chunk and decode step; returning true stops
    // the request with finish_reason "cancelled" (e.g. the client left).
    std::function<bool()> should_cancel;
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
    // Loads the model and creates the backend: a GGUF file on the requested
    // backend, or a .basalt pack (detected by its magic) on the CPU Qwen4
    // engine. Throws std::runtime_error.
    static std::unique_ptr<Transformer> load(const TransformerOptions& options);

    const Tokenizer& tokenizer() const { return *tokenizer_; }
    const ChatTemplate& chat_template() const { return chat_template_; }
    // One-line model summary.
    const std::string& summary() const { return summary_; }
    // Model name for tables and logs.
    const std::string& name() const { return name_; }
    uint64_t file_bytes() const { return file_bytes_; }
    int n_vocab() const { return n_vocab_; }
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
    // Runs tokens at the end of the cache in max_batch chunks; with
    // want_logits, returns the token sampled from the last one's logits
    // (-1 otherwise). Returns nullopt, keeping the chunks already run, when
    // `should_cancel` fires before a chunk.
    std::optional<int32_t> evaluate(const int32_t* tokens, int n, bool want_logits, Sampler* sampler,
                                    const std::function<bool()>& should_cancel = {});

    std::unique_ptr<Model> model_;  // GGUF files only
    std::unique_ptr<Backend> backend_;
    const Tokenizer* tokenizer_ = nullptr;
    ChatTemplate chat_template_{ChatFormat::Plain};
    std::string summary_;
    std::string name_;
    uint64_t file_bytes_ = 0;
    int n_vocab_ = 0;
    std::vector<int32_t> cached_;  // tokens whose keys/values are in the cache
    std::vector<float> logits_;
    double load_seconds_ = 0.0;
};

}  // namespace fenrir
