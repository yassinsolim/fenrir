#include "cpu/cpu_backend.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cpu_info.hpp"
#include "common/fp16.hpp"
#include "common/memory.hpp"
#include "common/thread_pool.hpp"
#include "cpu/cpu_kernels.hpp"
#include "model/model.hpp"

namespace fenrir {
namespace {

const float* bias_of(const GgufTensor* t) { return t != nullptr ? reinterpret_cast<const float*>(t->data) : nullptr; }
const float* f32_of(const GgufTensor* t) { return reinterpret_cast<const float*>(t->data); }

class CpuBackend final : public Backend {
public:
    CpuBackend(const Model& model, const BackendOptions& options)
        : model_(model),
          c_(model.config()),
          pool_(options.n_threads > 0 ? options.n_threads : default_thread_count()) {
        if (options.n_ctx <= 0 || options.max_batch <= 0) throw std::invalid_argument("n_ctx and max_batch must be > 0");
        n_ctx_ = options.n_ctx;
        max_batch_ = options.max_batch;
        const size_t b = static_cast<size_t>(max_batch_);
        const size_t kv = static_cast<size_t>(c_.n_layer) * static_cast<size_t>(n_ctx_) * static_cast<size_t>(c_.kv_dim());

        MemoryPlan plan;
        plan.backend = "cpu";
        plan.n_ctx = n_ctx_;
        plan.weights = model.decode_bytes();  // memory-mapped, resident while generating
        plan.kv_cache = 2 * kv * sizeof(uint16_t);
        const size_t widest = static_cast<size_t>(std::max({c_.n_embd, c_.q_dim(), c_.n_ff}));
        plan.scratch = (b * static_cast<size_t>(3 * c_.n_embd + 2 * c_.q_dim() + 2 * c_.kv_dim() + 3 * c_.n_ff) +
                        static_cast<size_t>(c_.n_vocab) +
                        static_cast<size_t>(pool_.size() + c_.n_rot) * static_cast<size_t>(n_ctx_)) *
                           sizeof(float) +
                       b * widest * 2;  // Q8 activations with their block scales
        check_system_memory(plan);

        rope_ = model.rope_table(n_ctx_);
        k_cache_.assign(kv, 0);
        v_cache_.assign(kv, 0);

        x_.resize(b * static_cast<size_t>(c_.n_embd));
        xn_.resize(b * static_cast<size_t>(c_.n_embd));
        tmp_.resize(b * static_cast<size_t>(c_.n_embd));
        q_.resize(b * static_cast<size_t>(c_.q_dim()));
        att_.resize(b * static_cast<size_t>(c_.q_dim()));
        k_.resize(b * static_cast<size_t>(c_.kv_dim()));
        v_.resize(b * static_cast<size_t>(c_.kv_dim()));
        gate_.resize(b * static_cast<size_t>(c_.n_ff));
        up_.resize(b * static_cast<size_t>(c_.n_ff));
        h_.resize(b * static_cast<size_t>(c_.n_ff));
        logits_.resize(static_cast<size_t>(c_.n_vocab));
        scores_.resize(static_cast<size_t>(pool_.size()) * static_cast<size_t>(n_ctx_));
        model.gguf().prefetch();
    }

    BackendKind kind() const override { return BackendKind::Cpu; }

    std::string description() const override {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const char* isa = "ARM64 NEON sdot";
#elif defined(__aarch64__)
        const char* isa = "ARM64 NEON";
#else
        const char* isa = "portable";
#endif
        return std::string("CPU (") + isa + ", " + std::to_string(pool_.size()) + " threads)";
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

    size_t decode_bytes() const override { return model_.decode_bytes(); }

    size_t memory_bytes() const override {
        size_t bytes = model_.gguf().file_size();
        bytes += (k_cache_.size() + v_cache_.size()) * sizeof(uint16_t);
        for (const std::vector<float>* v : {&x_, &xn_, &tmp_, &q_, &att_, &k_, &v_, &gate_, &up_, &h_, &logits_, &scores_}) {
            bytes += v->size() * sizeof(float);
        }
        return bytes;
    }

private:
    void run_layers(const int32_t* tokens, int n, int pos);
    // Logits of the residual-stream rows [row0, row0 + rows).
    void output(int row0, int rows, float* logits);
    void norm_rows(const float* x, const GgufTensor* w, float* out, int n);
    void add_rows(float* x, const float* y, int n);

    const Model& model_;
    const ModelConfig& c_;
    ThreadPool pool_;
    std::vector<float> rope_;
    std::vector<uint16_t> k_cache_;  // [layer][position][kv_dim] fp16
    std::vector<uint16_t> v_cache_;
    std::vector<float> x_, xn_, tmp_, q_, att_, k_, v_, gate_, up_, h_, logits_, scores_;
    cpu::QuantizedRows qa_;
};

void CpuBackend::norm_rows(const float* x, const GgufTensor* w, float* out, int n) {
    const int64_t d = c_.n_embd;
    pool_.parallel_for(n, 4, [&](int64_t t0, int64_t t1, int) {
        for (int64_t t = t0; t < t1; ++t) cpu::rmsnorm(x + t * d, f32_of(w), out + t * d, d, c_.rms_eps);
    });
}

void CpuBackend::add_rows(float* x, const float* y, int n) {
    const size_t count = static_cast<size_t>(n) * static_cast<size_t>(c_.n_embd);
    for (size_t i = 0; i < count; ++i) x[i] += y[i];
}

void CpuBackend::run_layers(const int32_t* tokens, int n, int pos) {
    if (n <= 0 || n > max_batch_ || pos < 0 || pos + n > n_ctx_) {
        throw std::out_of_range("forward: " + std::to_string(n) + " tokens at position " + std::to_string(pos) +
                                " exceed the batch (" + std::to_string(max_batch_) + ") or context (" +
                                std::to_string(n_ctx_) + ")");
    }
    const int d = c_.n_embd;
    const int qd = c_.q_dim();
    const int kvd = c_.kv_dim();
    const int ff = c_.n_ff;
    const int hd = c_.head_dim;
    const int half = c_.n_rot / 2;
    const int group = c_.n_head / c_.n_head_kv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    model_.embed(tokens, n, x_.data());

    for (int il = 0; il < c_.n_layer; ++il) {
        const LayerWeights& l = model_.layers()[static_cast<size_t>(il)];
        const size_t layer_off = static_cast<size_t>(il) * static_cast<size_t>(n_ctx_) * static_cast<size_t>(kvd);
        uint16_t* kc = k_cache_.data() + layer_off;
        uint16_t* vc = v_cache_.data() + layer_off;

        // Attention block.
        norm_rows(x_.data(), l.attn_norm, xn_.data(), n);
        qa_.quantize(xn_.data(), n, d, &pool_);
        cpu::matmul(*l.wq, xn_.data(), qa_, n, q_.data(), bias_of(l.bq), pool_);
        cpu::matmul(*l.wk, xn_.data(), qa_, n, k_.data(), bias_of(l.bk), pool_);
        cpu::matmul(*l.wv, xn_.data(), qa_, n, v_.data(), bias_of(l.bv), pool_);
        for (int t = 0; t < n; ++t) {
            const float* cs = rope_.data() + static_cast<size_t>(pos + t) * static_cast<size_t>(half) * 2;
            float* qt = q_.data() + static_cast<size_t>(t) * static_cast<size_t>(qd);
            float* kt = k_.data() + static_cast<size_t>(t) * static_cast<size_t>(kvd);
            const float* vt = v_.data() + static_cast<size_t>(t) * static_cast<size_t>(kvd);
            cpu::rope(qt, c_.n_head, hd, c_.n_rot, c_.rope_style, cs);
            cpu::rope(kt, c_.n_head_kv, hd, c_.n_rot, c_.rope_style, cs);
            const size_t row = static_cast<size_t>(pos + t) * static_cast<size_t>(kvd);
            for (int i = 0; i < kvd; ++i) {
                kc[row + static_cast<size_t>(i)] = fp32_to_fp16(kt[i]);
                vc[row + static_cast<size_t>(i)] = fp32_to_fp16(vt[i]);
            }
        }
        pool_.parallel_for(static_cast<int64_t>(n) * c_.n_head, 1, [&](int64_t b, int64_t e, int thread) {
            float* scores = scores_.data() + static_cast<size_t>(thread) * static_cast<size_t>(n_ctx_);
            for (int64_t i = b; i < e; ++i) {
                const int t = static_cast<int>(i / c_.n_head);
                const int h = static_cast<int>(i % c_.n_head);
                const size_t kv_off = static_cast<size_t>(h / group) * static_cast<size_t>(hd);
                const size_t q_off = static_cast<size_t>(t) * static_cast<size_t>(qd) + static_cast<size_t>(h) * static_cast<size_t>(hd);
                cpu::attention_head(q_.data() + q_off, kc + kv_off, vc + kv_off, kvd, hd, pos + t + 1, scale, scores,
                                    att_.data() + q_off);
            }
        });
        qa_.quantize(att_.data(), n, qd, &pool_);
        cpu::matmul(*l.wo, att_.data(), qa_, n, tmp_.data(), bias_of(l.bo), pool_);
        add_rows(x_.data(), tmp_.data(), n);

        // Feed-forward block.
        norm_rows(x_.data(), l.ffn_norm, xn_.data(), n);
        qa_.quantize(xn_.data(), n, d, &pool_);
        cpu::matmul(*l.w_gate, xn_.data(), qa_, n, gate_.data(), nullptr, pool_);
        cpu::matmul(*l.w_up, xn_.data(), qa_, n, up_.data(), nullptr, pool_);
        cpu::swiglu(gate_.data(), up_.data(), h_.data(), static_cast<int64_t>(n) * ff);
        qa_.quantize(h_.data(), n, ff, &pool_);
        cpu::matmul(*l.w_down, h_.data(), qa_, n, tmp_.data(), nullptr, pool_);
        add_rows(x_.data(), tmp_.data(), n);
    }
}

void CpuBackend::output(int row0, int rows, float* logits) {
    const int64_t d = c_.n_embd;
    norm_rows(x_.data() + static_cast<size_t>(row0) * static_cast<size_t>(d), &model_.output_norm(), xn_.data(), rows);
    qa_.quantize(xn_.data(), rows, d, &pool_);
    cpu::matmul(model_.output(), xn_.data(), qa_, rows, logits, nullptr, pool_);
}

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(const Model& model, const BackendOptions& options) {
    return std::make_unique<CpuBackend>(model, options);
}

}  // namespace fenrir
