#include "engine/transformer.hpp"

#include <algorithm>
#include <stdexcept>

#include "basalt/basalt_file.hpp"
#include "basalt/qwen4_engine.hpp"
#include "common/log.hpp"
#include "common/timer.hpp"
#include "opencl/opencl_backend.hpp"

namespace fenrir {
namespace {

// Streams generated text to a sink, holding back bytes that may still turn
// into a stop string or complete a multi-byte UTF-8 character.
class TextEmitter {
public:
    TextEmitter(const std::vector<std::string>& stops, const std::function<bool(std::string_view)>& sink)
        : stops_(stops), sink_(sink) {}

    // Returns false once generation must end: a stop string matched or the
    // sink cancelled.
    bool push(std::string_view bytes) {
        held_ += utf8_.push(bytes);
        return drain(false);
    }

    void finish() {
        if (stopped_ || cancelled_) return;
        held_ += utf8_.flush();
        drain(true);
    }

    bool stopped() const { return stopped_; }
    bool cancelled() const { return cancelled_; }

private:
    bool drain(bool final) {
        size_t hit = std::string::npos;
        for (const std::string& stop : stops_) {
            if (!stop.empty()) hit = std::min(hit, held_.find(stop));
        }
        if (hit != std::string::npos) {
            emit(std::string_view(held_).substr(0, hit));
            held_.clear();
            stopped_ = true;
            return false;
        }
        size_t keep = 0;
        if (!final) {
            for (const std::string& stop : stops_) {
                if (stop.empty()) continue;
                for (size_t len = std::min(stop.size() - 1, held_.size()); len > keep; --len) {
                    if (held_.compare(held_.size() - len, len, stop, 0, len) == 0) {
                        keep = len;
                        break;
                    }
                }
            }
        }
        const size_t n = held_.size() - keep;
        if (n == 0) return true;
        const bool ok = emit(std::string_view(held_).substr(0, n));
        held_.erase(0, n);
        return ok;
    }

    bool emit(std::string_view text) {
        if (text.empty() || !sink_ || sink_(text)) return true;
        cancelled_ = true;
        return false;
    }

    const std::vector<std::string>& stops_;
    const std::function<bool(std::string_view)>& sink_;
    Utf8Stream utf8_;
    std::string held_;
    bool stopped_ = false;
    bool cancelled_ = false;
};

}  // namespace

std::unique_ptr<Transformer> Transformer::load(const TransformerOptions& options) {
    const double t0 = now_seconds();
    std::unique_ptr<Transformer> tr(new Transformer());
    BackendOptions bo = options.backend_options;
    if (basalt::is_basalt_file(options.model_path)) {
        if (options.backend != BackendKind::Cpu) log::debug(".basalt packs run on the CPU engine");
        auto engine = std::make_unique<basalt::Qwen4Engine>(options.model_path, bo);
        tr->tokenizer_ = &engine->tokenizer();
        tr->chat_template_ = ChatTemplate(ChatFormat::Qwen35);
        tr->summary_ = engine->summary();
        const size_t slash = options.model_path.find_last_of('/');
        tr->name_ = slash == std::string::npos ? options.model_path : options.model_path.substr(slash + 1);
        if (tr->name_.size() > 7 && tr->name_.compare(tr->name_.size() - 7, 7, ".basalt") == 0) tr->name_.resize(tr->name_.size() - 7);
        tr->file_bytes_ = engine->file_bytes();
        tr->n_vocab_ = engine->config().n_vocab;
        tr->backend_ = std::move(engine);
    } else {
        tr->model_ = Model::load(options.model_path);
        const ModelConfig& config = tr->model_->config();
        bo.n_ctx = resolve_context(bo.n_ctx, config.n_ctx_train);
        if (config.n_ctx_train > 0 && bo.n_ctx > config.n_ctx_train) {
            log::warn("--ctx %d exceeds the %d positions %s was trained on", bo.n_ctx, config.n_ctx_train, config.name.c_str());
        }
        BackendKind kind = options.backend;
        if (kind == BackendKind::OpenCL) {
            if (const std::string why = opencl_unsupported_reason(*tr->model_); !why.empty()) {
                log::warn("%s; running on the CPU backend", why.c_str());
                kind = BackendKind::Cpu;
            }
        }
        tr->backend_ = create_backend(kind, *tr->model_, bo);
        tr->tokenizer_ = &tr->model_->tokenizer();
        tr->chat_template_ = ChatTemplate::detect(*tr->model_);
        tr->summary_ = tr->model_->summary();
        tr->name_ = config.name;
        tr->file_bytes_ = tr->model_->gguf().file_size();
        tr->n_vocab_ = config.n_vocab;
    }
    tr->logits_.resize(static_cast<size_t>(tr->n_vocab_));
    tr->load_seconds_ = now_seconds() - t0;
    return tr;
}

std::optional<int32_t> Transformer::evaluate(const int32_t* tokens, int n, bool want_logits, Sampler* sampler,
                                             const std::function<bool()>& should_cancel) {
    int32_t next = -1;
    const int batch = backend_->max_batch();
    const bool greedy = sampler == nullptr || sampler->greedy();
    try {
        for (int i = 0; i < n; i += batch) {
            if (should_cancel && should_cancel()) return std::nullopt;  // cached_ holds the chunks already run
            const int m = std::min(batch, n - i);
            const int pos = static_cast<int>(cached_.size());
            const bool last = want_logits && i + m == n;
            if (last && greedy) {
                next = backend_->forward_argmax(tokens + i, m, pos);
            } else {
                backend_->forward(tokens + i, m, pos, last ? logits_.data() : nullptr);
                if (last) next = sampler->sample(logits_.data(), n_vocab_);
            }
            cached_.insert(cached_.end(), tokens + i, tokens + i + m);
        }
    } catch (...) {
        cached_.clear();  // the backend may hold a partial pass: start the next prompt from scratch
        throw;
    }
    return next;
}

GenerationStats Transformer::generate(const std::vector<int32_t>& prompt, const GenerationParams& params,
                                      const std::function<bool(std::string_view)>& on_text) {
    GenerationStats st;
    st.n_prompt = static_cast<int>(prompt.size());
    st.finish_reason = "length";
    if (prompt.empty()) throw std::invalid_argument("empty prompt");
    const int n_ctx = backend_->n_ctx();
    if (st.n_prompt >= n_ctx) {
        throw std::runtime_error("prompt is " + std::to_string(st.n_prompt) + " tokens but the context holds " +
                                 std::to_string(n_ctx) + " (raise --ctx)");
    }

    size_t common = 0;
    while (common < cached_.size() && common < prompt.size() && cached_[common] == prompt[common]) ++common;
    if (common == prompt.size()) --common;  // the last prompt token must run to produce logits
    if (!backend_->can_rewind_to(cached_.size(), common)) {
        log::debug("the cache no longer holds the window before position %zu: replaying the prompt", common);
        common = 0;
        reset();
    }
    cached_.resize(common);
    st.n_cached = static_cast<int>(common);

    Sampler sampler(params.sampling);
    const double t0 = now_seconds();
    const std::optional<int32_t> first =
        evaluate(prompt.data() + common, static_cast<int>(prompt.size() - common), true, &sampler, params.should_cancel);
    st.prefill_seconds = now_seconds() - t0;
    if (!first) {
        st.finish_reason = "cancelled";
        return st;
    }
    int32_t next = *first;

    TextEmitter emitter(params.stop, on_text);
    const double t1 = now_seconds();
    bool cancelled = false;
    while (st.n_generated < params.max_tokens) {
        if (!params.ignore_eos && tokenizer().is_eog(next)) {
            st.finish_reason = "stop";
            break;
        }
        ++st.n_generated;
        const bool control = params.render_special && tokenizer().type(next) == TokenType::Control;
        if (!emitter.push(control ? tokenizer().text(next) : tokenizer().decode_token(next))) break;
        if (st.n_generated == params.max_tokens || static_cast<int>(cached_.size()) >= n_ctx) break;
        const int32_t token = next;
        const std::optional<int32_t> sampled = evaluate(&token, 1, true, &sampler, params.should_cancel);
        if (!sampled) {
            cancelled = true;
            break;
        }
        next = *sampled;
        ++st.n_decode;
    }
    emitter.finish();
    if (emitter.stopped()) st.finish_reason = "stop";
    if (cancelled || emitter.cancelled()) st.finish_reason = "cancelled";
    st.decode_seconds = now_seconds() - t1;
    return st;
}

double Transformer::bench_prefill(int n_tokens) {
    if (n_tokens <= 0 || n_tokens >= backend_->n_ctx()) throw std::invalid_argument("prefill length outside the context");
    reset();
    const int vocab = std::max(1, tokenizer().size());
    std::vector<int32_t> tokens(static_cast<size_t>(n_tokens));
    for (int i = 0; i < n_tokens; ++i) tokens[static_cast<size_t>(i)] = static_cast<int32_t>((i * 7919 + 13) % vocab);
    const double t0 = now_seconds();
    evaluate(tokens.data(), n_tokens, true, nullptr);
    return now_seconds() - t0;
}

double Transformer::bench_decode(int n_tokens) {
    if (static_cast<int>(cached_.size()) + n_tokens > backend_->n_ctx()) {
        throw std::invalid_argument("decode length outside the context");
    }
    int32_t token = cached_.empty() ? 0 : cached_.back();
    const double t0 = now_seconds();
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t in = token;
        token = *evaluate(&in, 1, true, nullptr);
    }
    return now_seconds() - t0;
}

}  // namespace fenrir
