#include "cpu/cpu_backend.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cpu_info.hpp"
#include "common/fp16.hpp"
#include "common/log.hpp"
#include "common/memory.hpp"
#include "common/thread_pool.hpp"
#include "cpu/cpu_kernels.hpp"
#include "model/model.hpp"

namespace fenrir {
namespace {

const float* bias_of(const GgufTensor* t) { return t != nullptr ? reinterpret_cast<const float*>(t->data) : nullptr; }
const float* f32_of(const GgufTensor* t) { return t != nullptr ? reinterpret_cast<const float*>(t->data) : nullptr; }

// Streamed layers prefetched ahead of the one being computed.
constexpr int kStreamLookahead = 1;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

class CpuBackend final : public Backend {
public:
    CpuBackend(const Model& model, const BackendOptions& options);

    BackendKind kind() const override { return BackendKind::Cpu; }

    std::string description() const override {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const char* isa = "ARM64 NEON sdot";
#elif defined(__aarch64__)
        const char* isa = "ARM64 NEON";
#else
        const char* isa = "portable";
#endif
        std::string s = std::string("CPU (") + isa + ", " + std::to_string(pool_.size()) + " threads";
        if (residency_.streaming) {
            s += ", " + std::to_string(c_.n_layer - residency_.resident_layers) + "/" + std::to_string(c_.n_layer) +
                 " layers streamed from storage";
        }
        return s + ")";
    }

    void forward(const int32_t* tokens, int n, int pos, float* logits) override {
        run_layers(tokens, n, pos);
        if (logits != nullptr) output(n - 1, 1, logits);
    }

    int32_t forward_argmax(const int32_t* tokens, int n, int pos) override {
        forward(tokens, n, pos, logits_.data());
        return cpu::argmax(logits_.data(), c_.n_vocab);
    }

    void forward_all(const int32_t* tokens, int n, int pos, float* logits) override {
        run_layers(tokens, n, pos);
        output(0, n, logits);
    }

    // A sliding-window layer's ring of kv_len_ slots keeps only the latest
    // positions: rewinding is safe while none of the window before target_len
    // was overwritten by the positions run since.
    bool can_rewind_to(size_t current_len, size_t target_len) const override {
        if (target_len == 0 || current_len <= target_len) return true;
        const size_t oldest = target_len > static_cast<size_t>(c_.n_swa) ? target_len - static_cast<size_t>(c_.n_swa) : 0;
        for (int il = 0; il < c_.n_layer; ++il) {
            if (c_.is_swa(il) && current_len - oldest > static_cast<size_t>(kv_len_[static_cast<size_t>(il)])) return false;
        }
        return true;
    }

    size_t decode_bytes() const override { return model_.decode_bytes(); }

    size_t memory_bytes() const override {
        size_t bytes = resident_weight_bytes_;
        bytes += (k_cache_.size() + v_cache_.size()) * sizeof(uint16_t);
        for (const std::vector<float>* v :
             {&x_, &xn_, &tmp_, &q_, &att_, &agate_, &k_, &v_, &gate_, &up_, &h_, &logits_, &scores_, &rope_}) {
            bytes += v->size() * sizeof(float);
        }
        return bytes;
    }

private:
    void run_layers(const int32_t* tokens, int n, int pos);
    // Q/K norms and RoPE of the batch, then its keys and values into the cache.
    void store_kv(int il, int n, int pos);
    void attention(int il, int n, int pos);
    // Logits of the residual-stream rows [row0, row0 + rows).
    void output(int row0, int rows, float* logits);
    // out = rmsnorm(x) * w per n_embd row (w may be null: no weight).
    void norm_rows(const float* x, const GgufTensor* w, float* out, int n, float eps);
    void add_rows(float* x, const float* y, int n);
    bool streamed(int il) const { return residency_.streaming && il >= residency_.resident_layers && il < c_.n_layer; }
    void prefetch_layer(int il) const;
    void release_layer(int il) const;

    const Model& model_;
    const ModelConfig& c_;
    ThreadPool pool_;
    std::vector<float> rope_;
    // Layer il caches kv_len_[il] positions from element kv_off_[il]; position
    // p sits in slot p % kv_len_[il], a ring for sliding-window layers.
    std::vector<size_t> kv_off_;
    std::vector<int> kv_len_;
    std::vector<uint16_t> k_cache_;  // fp16 [slot][kv_dim] per layer
    std::vector<uint16_t> v_cache_;
    std::vector<float> x_, xn_, tmp_, q_, att_, agate_, k_, v_, gate_, up_, h_, logits_, scores_;
    cpu::QuantizedRows qa_;
    WeightResidency residency_;
    size_t resident_weight_bytes_ = 0;
};

CpuBackend::CpuBackend(const Model& model, const BackendOptions& options)
    : model_(model), c_(model.config()), pool_(options.n_threads > 0 ? options.n_threads : default_thread_count()) {
    if (options.n_ctx <= 0 || options.max_batch <= 0) throw std::invalid_argument("n_ctx and max_batch must be > 0");
    n_ctx_ = options.n_ctx;
    max_batch_ = options.max_batch;
    const size_t b = static_cast<size_t>(max_batch_);
    const size_t d = static_cast<size_t>(c_.n_embd);
    const size_t qd = static_cast<size_t>(c_.q_dim());
    const size_t kvd = static_cast<size_t>(c_.kv_dim());
    const size_t ff = static_cast<size_t>(c_.n_ff);
    const auto n_layer = static_cast<size_t>(c_.n_layer);

    // Sliding-window layers keep a ring of n_swa + max_batch positions, which
    // holds the window of every token of one batch.
    kv_off_.resize(n_layer);
    kv_len_.resize(n_layer);
    size_t slots = 0;
    for (int il = 0; il < c_.n_layer; ++il) {
        int64_t len = n_ctx_;
        if (c_.is_swa(il)) len = std::min<int64_t>(len, static_cast<int64_t>(c_.n_swa) + max_batch_);
        kv_off_[static_cast<size_t>(il)] = slots * kvd;
        kv_len_[static_cast<size_t>(il)] = static_cast<int>(len);
        slots += static_cast<size_t>(len);
    }
    const size_t kv = slots * kvd;
    const bool gated = std::any_of(model.layers().begin(), model.layers().end(),
                                   [](const LayerWeights& l) { return l.attn_gate != nullptr; });

    std::vector<uint64_t> layer_bytes(n_layer);
    uint64_t largest_layer = 0;
    for (int il = 0; il < c_.n_layer; ++il) {
        layer_bytes[static_cast<size_t>(il)] = model.layer_bytes(il);
        largest_layer = std::max(largest_layer, layer_bytes[static_cast<size_t>(il)]);
    }

    MemoryPlan plan;
    plan.backend = "cpu";
    plan.n_ctx = n_ctx_;
    plan.weights = model.decode_bytes();
    // Weights stay in the GGUF mapping (never copied): demand-paged and
    // reclaimable, they only need a working set beside the KV cache.
    plan.weights_mapped = true;
    plan.weights_working_set = std::max(kMinWeightWorkingSet, largest_layer);
    plan.kv_cache = 2 * kv * sizeof(uint16_t);
    const size_t widest = std::max({d, qd, ff});
    plan.scratch = (b * (3 * d + (gated ? 3 : 2) * qd + 2 * kvd + 3 * ff) + static_cast<size_t>(c_.n_vocab) +
                    static_cast<size_t>(pool_.size() + c_.n_rot) * static_cast<size_t>(n_ctx_)) *
                       sizeof(float) +
                   b * widest * 2;  // Q8 activations with their block scales
    check_system_memory(plan);

    // Page-cache residency: when the weights outgrow what is left after the
    // KV cache, keep a prefix of layers cached and stream the rest.
    std::optional<uint64_t> budget;
    if (const std::optional<uint64_t> avail = available_memory_bytes()) {
        const uint64_t reserved = kMemoryHeadroom + plan.kv_cache + plan.scratch;
        budget = *avail > reserved ? *avail - reserved : 0;
    }
    residency_ = plan_weight_residency(layer_bytes, model.output().nbytes, budget, kStreamLookahead);
    if (residency_.streaming) {
        resident_weight_bytes_ = model.output().nbytes + largest_layer * (1 + kStreamLookahead);
        for (int il = 0; il < residency_.resident_layers; ++il) resident_weight_bytes_ += layer_bytes[static_cast<size_t>(il)];
        log::warn("cpu: %.1f GiB of weights exceed the %.1f GiB page-cache budget; layers 0-%d stay cached and %d "
                  "stream from storage every token",
                  static_cast<double>(plan.weights) / kGiB, static_cast<double>(budget.value_or(0)) / kGiB,
                  residency_.resident_layers - 1, c_.n_layer - residency_.resident_layers);
    } else {
        resident_weight_bytes_ = model.gguf().file_size();
        model.gguf().prefetch();
    }

    rope_ = model.rope_table(n_ctx_);
    k_cache_.assign(kv, 0);
    v_cache_.assign(kv, 0);

    x_.resize(b * d);
    xn_.resize(b * d);
    tmp_.resize(b * d);
    q_.resize(b * qd);
    att_.resize(b * qd);
    if (gated) agate_.resize(b * qd);
    k_.resize(b * kvd);
    v_.resize(b * kvd);
    gate_.resize(b * ff);
    up_.resize(b * ff);
    h_.resize(b * ff);
    logits_.resize(static_cast<size_t>(c_.n_vocab));
    scores_.resize(static_cast<size_t>(pool_.size()) * static_cast<size_t>(n_ctx_));
}

void CpuBackend::norm_rows(const float* x, const GgufTensor* w, float* out, int n, float eps) {
    const int64_t d = c_.n_embd;
    const float* wf = f32_of(w);
    pool_.parallel_for(n, 4, [&](int64_t t0, int64_t t1, int) {
        for (int64_t t = t0; t < t1; ++t) cpu::rmsnorm(x + t * d, wf, out + t * d, d, eps);
    });
}

void CpuBackend::add_rows(float* x, const float* y, int n) {
    const size_t count = static_cast<size_t>(n) * static_cast<size_t>(c_.n_embd);
    for (size_t i = 0; i < count; ++i) x[i] += y[i];
}

void CpuBackend::prefetch_layer(int il) const {
    if (!streamed(il)) return;
    for (const GgufTensor* t : model_.layers()[static_cast<size_t>(il)].tensors()) model_.gguf().prefetch(t->data, t->nbytes);
}

void CpuBackend::release_layer(int il) const {
    if (!streamed(il)) return;
    for (const GgufTensor* t : model_.layers()[static_cast<size_t>(il)].tensors()) {
        model_.gguf().release_pages(t->data, t->nbytes);
    }
}

void CpuBackend::store_kv(int il, int n, int pos) {
    const LayerWeights& l = model_.layers()[static_cast<size_t>(il)];
    const int qd = c_.q_dim();
    const int kvd = c_.kv_dim();
    const int hd = c_.head_dim;
    const int half = c_.n_rot / 2;
    const bool rotate = c_.has_rope(il);
    const int ring = kv_len_[static_cast<size_t>(il)];
    uint16_t* kc = k_cache_.data() + kv_off_[static_cast<size_t>(il)];
    uint16_t* vc = v_cache_.data() + kv_off_[static_cast<size_t>(il)];
    for (int t = 0; t < n; ++t) {
        float* qt = q_.data() + static_cast<size_t>(t) * static_cast<size_t>(qd);
        float* kt = k_.data() + static_cast<size_t>(t) * static_cast<size_t>(kvd);
        const float* vt = v_.data() + static_cast<size_t>(t) * static_cast<size_t>(kvd);
        if (l.q_norm != nullptr) {
            for (int h = 0; h < c_.n_head; ++h) cpu::rmsnorm(qt + h * hd, f32_of(l.q_norm), qt + h * hd, hd, c_.rms_eps);
        }
        if (l.k_norm != nullptr) {
            for (int h = 0; h < c_.n_head_kv; ++h) cpu::rmsnorm(kt + h * hd, f32_of(l.k_norm), kt + h * hd, hd, c_.rms_eps);
        }
        if (rotate) {
            const float* cs = rope_.data() + static_cast<size_t>(pos + t) * static_cast<size_t>(half) * 2;
            cpu::rope(qt, c_.n_head, hd, c_.n_rot, c_.rope_style, cs);
            cpu::rope(kt, c_.n_head_kv, hd, c_.n_rot, c_.rope_style, cs);
        }
        const size_t row = static_cast<size_t>((pos + t) % ring) * static_cast<size_t>(kvd);
        for (int i = 0; i < kvd; ++i) {
            kc[row + static_cast<size_t>(i)] = fp32_to_fp16(kt[i]);
            vc[row + static_cast<size_t>(i)] = fp32_to_fp16(vt[i]);
        }
    }
}

void CpuBackend::attention(int il, int n, int pos) {
    const int qd = c_.q_dim();
    const int kvd = c_.kv_dim();
    const int hd = c_.head_dim;
    const int group = c_.n_head / c_.n_head_kv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const bool swa = c_.is_swa(il);
    const int ring = kv_len_[static_cast<size_t>(il)];
    const uint16_t* kc = k_cache_.data() + kv_off_[static_cast<size_t>(il)];
    const uint16_t* vc = v_cache_.data() + kv_off_[static_cast<size_t>(il)];
    pool_.parallel_for(static_cast<int64_t>(n) * c_.n_head, 1, [&](int64_t b, int64_t e, int thread) {
        float* scores = scores_.data() + static_cast<size_t>(thread) * static_cast<size_t>(n_ctx_);
        for (int64_t i = b; i < e; ++i) {
            const int t = static_cast<int>(i / c_.n_head);
            const int h = static_cast<int>(i % c_.n_head);
            const int p = pos + t;
            // Sliding-window layers see the last n_swa positions (p - k < n_swa).
            const int first = swa ? std::max(0, p - c_.n_swa + 1) : 0;
            const size_t kv_off = static_cast<size_t>(h / group) * static_cast<size_t>(hd);
            const size_t q_off = static_cast<size_t>(t) * static_cast<size_t>(qd) + static_cast<size_t>(h) * static_cast<size_t>(hd);
            cpu::attention_head(q_.data() + q_off, kc + kv_off, vc + kv_off, kvd, hd, first % ring, p - first + 1, ring,
                                scale, scores, att_.data() + q_off);
        }
    });
}

void CpuBackend::run_layers(const int32_t* tokens, int n, int pos) {
    if (n <= 0 || n > max_batch_ || pos < 0 || pos + n > n_ctx_) {
        throw std::out_of_range("forward: " + std::to_string(n) + " tokens at position " + std::to_string(pos) +
                                " exceed the batch (" + std::to_string(max_batch_) + ") or context (" +
                                std::to_string(n_ctx_) + ")");
    }
    const int d = c_.n_embd;
    const int qd = c_.q_dim();
    const int ff = c_.n_ff;

    model_.embed(tokens, n, x_.data());
    if (c_.embed_norm) norm_rows(x_.data(), nullptr, x_.data(), n, c_.rms_eps);
    // Streamed layers are read ahead (the first ones while the cached layers
    // run) and dropped once computed.
    for (int i = 0; i < kStreamLookahead; ++i) prefetch_layer(residency_.resident_layers + i);

    for (int il = 0; il < c_.n_layer; ++il) {
        const LayerWeights& l = model_.layers()[static_cast<size_t>(il)];
        if (streamed(il)) prefetch_layer(il + kStreamLookahead);

        // Attention block.
        norm_rows(x_.data(), l.attn_norm, xn_.data(), n, c_.rms_eps);
        qa_.quantize(xn_.data(), n, d, &pool_);
        cpu::matmul(*l.wq, xn_.data(), qa_, n, q_.data(), bias_of(l.bq), pool_);
        cpu::matmul(*l.wk, xn_.data(), qa_, n, k_.data(), bias_of(l.bk), pool_);
        cpu::matmul(*l.wv, xn_.data(), qa_, n, v_.data(), bias_of(l.bv), pool_);
        if (l.attn_gate != nullptr) cpu::matmul(*l.attn_gate, xn_.data(), qa_, n, agate_.data(), nullptr, pool_);
        store_kv(il, n, pos);
        attention(il, n, pos);
        if (l.attn_gate != nullptr) {
            const size_t count = static_cast<size_t>(n) * static_cast<size_t>(qd);
            for (size_t i = 0; i < count; ++i) att_[i] /= 1.0f + std::exp(-agate_[i]);  // * sigmoid(gate)
        }
        qa_.quantize(att_.data(), n, qd, &pool_);
        cpu::matmul(*l.wo, att_.data(), qa_, n, tmp_.data(), bias_of(l.bo), pool_);
        if (l.post_attn_norm != nullptr) norm_rows(tmp_.data(), l.post_attn_norm, tmp_.data(), n, c_.post_norm_eps);
        add_rows(x_.data(), tmp_.data(), n);

        // Feed-forward block.
        norm_rows(x_.data(), l.ffn_norm, xn_.data(), n, c_.rms_eps);
        qa_.quantize(xn_.data(), n, d, &pool_);
        cpu::matmul(*l.w_gate, xn_.data(), qa_, n, gate_.data(), nullptr, pool_);
        cpu::matmul(*l.w_up, xn_.data(), qa_, n, up_.data(), nullptr, pool_);
        cpu::swiglu(gate_.data(), up_.data(), h_.data(), static_cast<int64_t>(n) * ff);
        qa_.quantize(h_.data(), n, ff, &pool_);
        cpu::matmul(*l.w_down, h_.data(), qa_, n, tmp_.data(), nullptr, pool_);
        if (l.post_ffn_norm != nullptr) norm_rows(tmp_.data(), l.post_ffn_norm, tmp_.data(), n, c_.post_norm_eps);
        add_rows(x_.data(), tmp_.data(), n);

        release_layer(il);
    }
}

void CpuBackend::output(int row0, int rows, float* logits) {
    const int64_t d = c_.n_embd;
    norm_rows(x_.data() + static_cast<size_t>(row0) * static_cast<size_t>(d), &model_.output_norm(), xn_.data(), rows,
              c_.rms_eps);
    qa_.quantize(xn_.data(), rows, d, &pool_);
    cpu::matmul(model_.output(), xn_.data(), qa_, rows, logits, nullptr, pool_);
    if (c_.logit_scale == 1.0f && c_.final_logit_softcap <= 0.0f) return;
    const float scale = c_.logit_scale;
    const float cap = c_.final_logit_softcap;
    const int64_t count = static_cast<int64_t>(rows) * c_.n_vocab;
    pool_.parallel_for(count, 4096, [&](int64_t i0, int64_t i1, int) {
        for (int64_t i = i0; i < i1; ++i) {
            const float v = logits[i] * scale;
            logits[i] = cap > 0.0f ? cap * std::tanh(v / cap) : v;
        }
    });
}

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(const Model& model, const BackendOptions& options) {
    return std::make_unique<CpuBackend>(model, options);
}

}  // namespace fenrir
