#include "basalt/qwen4_engine.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "basalt/bpe_tokenizer.hpp"
#include "basalt/expert_cache.hpp"
#include "basalt/stq_kernels.hpp"
#include "common/cpu_info.hpp"
#include "common/fp16.hpp"
#include "common/log.hpp"
#include "common/memory.hpp"
#include "common/thread_pool.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace fenrir::basalt {
namespace {

constexpr int kMaxChunk = 64;    // prompt tokens per pass
constexpr int kMaxState = 256;   // largest Gated DeltaNet head size
constexpr int kPleHistory = 9;   // per-channel history of the layer-1 PLE conv (taps at t-9, t-6, t-3)
constexpr uint32_t kGgmlQ8_0 = 8;
constexpr uint32_t kGgmlIq4Nl = 20;
constexpr uint64_t kLoadPiece = 64ull << 20;  // unbuffered read size when loading sections

std::runtime_error pack_error(const std::string& what) { return std::runtime_error("basalt: " + what); }

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

float sum_squares(const float* x, int n) {
    float a[8] = {};
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int j = 0; j < 8; ++j) a[j] = std::fma(x[i + j], x[i + j], a[j]);
    }
    for (; i < n; ++i) a[0] = std::fma(x[i], x[i], a[0]);
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

float dot(const float* x, const float* y, int n) {
    float a[8] = {};
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int j = 0; j < 8; ++j) a[j] = std::fma(x[i + j], y[i + j], a[j]);
    }
    for (; i < n; ++i) a[0] = std::fma(x[i], y[i], a[0]);
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

// y = x * rsqrt(mean(x^2) + eps) * w, in place allowed.
void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
    const float inv = 1.0f / std::sqrt(sum_squares(x, n) / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// Partial NeoX rotation: pairs (i, i + half) for i < half.
void rope(float* x, const float* cos_row, const float* sin_row, int half) {
    for (int i = 0; i < half; ++i) {
        const float a = x[i], b = x[i + half];
        x[i] = a * cos_row[i] - b * sin_row[i];
        x[i + half] = a * sin_row[i] + b * cos_row[i];
    }
}

// q . k over fp16 keys (n a multiple of 8).
float dot_f16(const uint16_t* k, const float* q, int n) {
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    for (int i = 0; i < n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(k + i));
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(q + i));
        a1 = vfmaq_f32(a1, vcvt_high_f32_f16(h), vld1q_f32(q + i + 4));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
#else
    float a = 0.0f;
    for (int i = 0; i < n; ++i) a = std::fma(fp16_to_fp32(k[i]), q[i], a);
    return a;
#endif
}

// y += a * v over fp16 values (n a multiple of 8).
void axpy_f16(float a, const uint16_t* v, float* y, int n) {
#if defined(__aarch64__)
    const float32x4_t va = vdupq_n_f32(a);
    for (int i = 0; i < n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(v + i));
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vcvt_f32_f16(vget_low_f16(h)), va));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), vcvt_high_f32_f16(h), va));
    }
#else
    for (int i = 0; i < n; ++i) y[i] = std::fma(a, fp16_to_fp32(v[i]), y[i]);
#endif
}

// Order-preserving key of a float (larger float, larger key).
inline uint32_t order_key(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x80000000u) != 0 ? ~u : (u ^ 0x80000000u);
}

// Runs fn(i) for i in [0, n) on the pool; the first exception any call throws
// is rethrown after every call has finished.
template <class Fn>
void parallel_each(ThreadPool& pool, int n, const Fn& fn) {
    std::mutex mu;
    std::exception_ptr error;
    pool.parallel_for(n, 1, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b; i < e; ++i) {
            try {
                fn(static_cast<int>(i));
            } catch (...) {
                std::lock_guard<std::mutex> lock(mu);
                if (!error) error = std::current_exception();
            }
        }
    });
    if (error) std::rethrow_exception(error);
}

}  // namespace

// ---------------------------------------------------------------------------
// Configuration and free functions

Qwen4Config Qwen4Config::from_file(const BasaltFile& file) {
    const auto kv = [&file](const std::string& key) { return file.kv("qwen4exp." + key); };
    const auto uint_key = [&](const std::string& key) -> int {
        const MetaJson* v = kv(key);
        if (v == nullptr || !v->is_uint() || v->u > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw pack_error("meta.gguf_kv has no qwen4exp." + key);
        }
        return static_cast<int>(v->u);
    };
    const auto opt_uint = [&](const std::string& key, int fallback) {
        const MetaJson* v = kv(key);
        return v != nullptr && v->is_uint() ? uint_key(key) : fallback;
    };
    const auto float_key = [&](const std::string& key) -> float {
        const MetaJson* v = kv(key);
        if (v == nullptr || !v->is_number()) throw pack_error("meta.gguf_kv has no qwen4exp." + key);
        return static_cast<float>(v->as_double());
    };
    const auto uint_array = [&](const std::string& key, size_t count, uint64_t* out) {
        const MetaJson* v = kv(key);
        if (v == nullptr || !v->is_array() || v->count != count || v->items.size() != count) {
            throw pack_error("qwen4exp." + key + " must list " + std::to_string(count) + " integers");
        }
        for (size_t i = 0; i < count; ++i) {
            if (!v->items[i].is_uint()) throw pack_error("qwen4exp." + key + " must list integers");
            out[i] = v->items[i].u;
        }
    };

    const MetaJson* arch = file.kv("general.architecture");
    const std::string arch_name = arch != nullptr && arch->is_string() ? arch->s : std::string("(none)");
    if (arch_name != "qwen4exp") throw pack_error("unsupported architecture '" + arch_name + "' (supported: qwen4exp)");

    Qwen4Config c;
    c.n_layer = uint_key("block_count");
    c.n_embd = uint_key("embedding_length");
    c.n_ctx_train = opt_uint("context_length", 0);
    c.n_expert = uint_key("expert_count");
    c.n_expert_used = uint_key("expert_used_count");
    c.n_ff = uint_key("expert_feed_forward_length");
    c.n_ff_shexp = opt_uint("expert_shared_feed_forward_length", c.n_ff);
    if (const MetaJson* v = kv("expert_weights_norm"); v != nullptr && v->type == MetaJson::Type::Bool) c.norm_topk = v->b;
    c.n_head = uint_key("attention.head_count");
    c.n_head_kv = uint_key("attention.head_count_kv");
    c.head_dim = uint_key("attention.key_length");
    if (opt_uint("attention.value_length", c.head_dim) != c.head_dim) throw pack_error("key and value head sizes differ");
    c.attn_interval = uint_key("full_attention_interval");
    c.idx_n_head = uint_key("attention.indexer.head_count");
    c.idx_dim = uint_key("attention.indexer.key_length");
    c.idx_top_k = uint_key("attention.indexer.top_k");
    if (const MetaJson* v = kv("attention.compress_ratios"); v != nullptr && v->is_array()) {
        const size_t first = static_cast<size_t>(std::max(0, c.attn_interval - 1));
        if (first < v->items.size() && v->items[first].is_uint() && v->items[first].u > 0) {
            c.idx_block = static_cast<int>(v->items[first].u);
        }
    }
    c.hc = uint_key("hyper_connection.count");
    c.hc_lr = uint_key("hyper_connection.low_rank");
    c.rope_dim = uint_key("rope.dimension_count");
    c.rope_theta = float_key("rope.freq_base");
    c.rms_eps = float_key("attention.layer_norm_rms_epsilon");
    c.ssm_state = uint_key("ssm.state_size");
    c.ssm_k_heads = uint_key("ssm.group_count");
    c.ssm_v_heads = uint_key("ssm.time_step_rank");
    if (uint_key("ssm.conv_kernel") != 4) throw pack_error("only a 4-tap Gated DeltaNet conv is supported");
    if (opt_uint("ssm.inner_size", c.ssm_inner()) != c.ssm_inner()) throw pack_error("ssm.inner_size disagrees with the heads");
    if (const MetaJson* v = kv("ssm.output_gate_activation"); v != nullptr && v->is_string() && v->s != "sigmoid") {
        throw pack_error("unsupported Gated DeltaNet output gate '" + v->s + "'");
    }
    c.ple_dim = uint_key("embedding_length_per_layer_input");
    c.ple_eos = static_cast<int32_t>(uint_key("ple.eos_token_id"));
    if (opt_uint("ple.conv_kernel", 4) != 4 || opt_uint("ple.ngram_size", 3) != 3 || opt_uint("ple.heads_per_ngram", 8) != 8) {
        throw pack_error("only the 3-gram, 8-head, 4-tap per-layer embedding is supported");
    }
    if (const MetaJson* v = kv("ple.layers"); v != nullptr) {
        if (!v->is_array() || v->count != 1 || v->items.size() != 1 || !v->items[0].is_uint()) {
            throw pack_error("qwen4exp.ple.layers must name exactly one layer");
        }
        c.ple_layer = static_cast<int>(v->items[0].u);
    }
    uint_array("ple.layer_multipliers", 3, c.ple_mult);
    uint_array("ple.head_vocab_sizes", kPleRows, c.ple_vocab);
    uint_array("ple.head_offsets", kPleRows, c.ple_offset);
    c.n_vocab = static_cast<int>(file.head_i8().out);

    const auto require = [](bool ok, const char* what) {
        if (!ok) throw pack_error(std::string("unsupported shape: ") + what);
    };
    require(c.n_layer > 0 && c.ple_layer < c.n_layer, "layer count");
    require(c.n_embd > 0 && c.n_embd % kStqBlock == 0 && c.n_embd <= kStqMaxInputs, "embedding length (multiple of 128)");
    require(c.n_ff > 0 && c.n_ff % kStqBlock == 0 && c.n_ff <= kStqMaxInputs, "expert hidden size (multiple of 128)");
    require(c.n_ff_shexp > 0 && c.n_ff_shexp % 32 == 0, "shared expert hidden size");
    require(c.n_expert > 0 && c.n_expert <= 65536 && c.n_expert_used > 0 && c.n_expert_used <= c.n_expert, "experts");
    require(c.n_head > 0 && c.n_head_kv > 0 && c.n_head % c.n_head_kv == 0, "attention heads");
    require(c.head_dim > 0 && c.head_dim % 32 == 0, "attention head size (multiple of 32)");
    require(c.attn_interval > 0, "attention interval");
    require(c.idx_n_head > 0 && c.idx_dim > 0 && c.idx_dim % 32 == 0 && c.idx_block > 0 && c.idx_top_k > 0, "indexer");
    require(c.hc > 0 && c.hc <= 64 && c.hc_lr > 0 && c.hc_lr % 32 == 0, "hyper-connections");
    require(c.rope_dim > 0 && c.rope_dim % 2 == 0 && c.rope_dim <= c.head_dim && c.rope_dim <= c.idx_dim, "rotary dims");
    require(c.ssm_state > 0 && c.ssm_state <= kMaxState && c.ssm_state % 32 == 0 && c.ssm_k_heads > 0 && c.ssm_v_heads > 0,
            "Gated DeltaNet heads");
    require(c.ple_dim > 0 && c.ple_dim % 32 == 0, "per-layer embedding size (multiple of 32)");
    require(c.n_vocab > 0, "vocabulary");
    for (int i = 0; i < kPleRows; ++i) require(c.ple_vocab[i] > 0, "per-layer embedding vocabularies");
    return c;
}

void compute_ple_rows(int32_t token, int32_t prev0, int32_t prev1, const Qwen4Config& cfg, uint32_t rows[kPleRows]) {
    int64_t ctx[3];
    ctx[0] = token;
    bool cut = false;
    const int32_t preds[2] = {prev1, prev0};
    for (int s = 1; s < 3; ++s) {
        const int32_t t = cut ? -1 : preds[s - 1];
        cut = cut || t < 0 || t == cfg.ple_eos;
        ctx[s] = cut ? cfg.ple_eos : t;
    }
    const uint64_t mixed2 = (static_cast<uint64_t>(ctx[0]) * cfg.ple_mult[0]) ^ (static_cast<uint64_t>(ctx[1]) * cfg.ple_mult[1]);
    const uint64_t mixed3 = mixed2 ^ (static_cast<uint64_t>(ctx[2]) * cfg.ple_mult[2]);
    for (int h = 0; h < kPleRows / 2; ++h) {
        rows[h] = static_cast<uint32_t>(cfg.ple_offset[h] + mixed2 % cfg.ple_vocab[h]);
        rows[h + kPleRows / 2] = static_cast<uint32_t>(cfg.ple_offset[h + kPleRows / 2] + mixed3 % cfg.ple_vocab[h + kPleRows / 2]);
    }
}

void moe_route(const float* logits, int n_expert, int k, bool normalize, int32_t* ids, float* weights) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int e = 0; e < n_expert; ++e) mx = std::max(mx, logits[e]);
    std::vector<float> probs(static_cast<size_t>(n_expert));
    float sum = 0.0f;
    for (int e = 0; e < n_expert; ++e) {
        probs[static_cast<size_t>(e)] = std::exp(logits[e] - mx);
        sum += probs[static_cast<size_t>(e)];
    }
    const float inv = 1.0f / std::max(sum, 1e-20f);
    for (float& p : probs) p *= inv;
    float w_sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        int best = 0;
        float best_v = -1.0f;
        for (int e = 0; e < n_expert; ++e) {
            if (probs[static_cast<size_t>(e)] > best_v) {
                best_v = probs[static_cast<size_t>(e)];
                best = e;
            }
        }
        ids[j] = best;
        weights[j] = best_v;
        w_sum += best_v;
        probs[static_cast<size_t>(best)] = -2.0f;
    }
    if (normalize && w_sum > 0.0f) {
        const float r = 1.0f / w_sum;
        for (int j = 0; j < k; ++j) weights[j] *= r;
    }
}

void gdn_head_step(float* state, int h, int h_k, int h_v, int S, const float* conv, float decay, float beta,
                   const float* z, const float* gamma, float eps, float* y) {
    const int hk = h % h_k;
    const float* q_raw = conv + static_cast<size_t>(hk) * S;
    const float* k_raw = conv + static_cast<size_t>(h_k + hk) * S;
    const float* v = conv + static_cast<size_t>(2 * h_k + h) * S;
    float q[kMaxState], k[kMaxState], vhat[kMaxState], delta[kMaxState], o[kMaxState];
    const float q_inv = 1.0f / std::sqrt(sum_squares(q_raw, S) + eps);
    const float k_inv = 1.0f / std::sqrt(sum_squares(k_raw, S) + eps);
    for (int i = 0; i < S; ++i) {
        q[i] = q_raw[i] * q_inv;
        k[i] = k_raw[i] * k_inv;
        vhat[i] = 0.0f;
        o[i] = 0.0f;
    }
    const size_t row_stride = static_cast<size_t>(h_v) * static_cast<size_t>(S);
    float* col = state + static_cast<size_t>(h) * static_cast<size_t>(S);
    // v_hat = (decay * S)^T k, then the delta-rule update and o = S_new^T q.
    for (int r = 0; r < S; ++r) {
        const float* sr = col + static_cast<size_t>(r) * row_stride;
        const float kr = k[r];
        for (int j = 0; j < S; ++j) vhat[j] = std::fma(sr[j] * decay, kr, vhat[j]);
    }
    for (int j = 0; j < S; ++j) delta[j] = beta * (v[j] - vhat[j]);
    for (int r = 0; r < S; ++r) {
        float* sr = col + static_cast<size_t>(r) * row_stride;
        const float kr = k[r], qr = q[r];
        for (int j = 0; j < S; ++j) {
            const float s_new = std::fma(delta[j], kr, sr[j] * decay);
            sr[j] = s_new;
            o[j] = std::fma(s_new, qr, o[j]);
        }
    }
    const float o_scale = 1.0f / std::sqrt(static_cast<float>(S));
    for (int j = 0; j < S; ++j) o[j] *= o_scale;
    const float o_inv = 1.0f / std::sqrt(sum_squares(o, S) * (1.0f / static_cast<float>(S)) + eps);
    const float* zh = z + static_cast<size_t>(h) * S;
    float* yh = y + static_cast<size_t>(h) * S;
    for (int j = 0; j < S; ++j) yh[j] = (o[j] * o_inv) * gamma[j] * sigmoid(zh[j]);
}

// ---------------------------------------------------------------------------
// Weights, state and scratch

struct Qwen4Engine::I8Mat {
    const int8_t* w = nullptr;
    const float* s = nullptr;
    int rows = 0;
    int cols = 0;
};
struct Qwen4Engine::Fp8Mat {
    const uint8_t* w = nullptr;
    const uint16_t* s = nullptr;  // bf16
    int rows = 0;
    int cols = 0;
};
struct Qwen4Engine::Bf16Mat {
    const uint16_t* w = nullptr;
    int rows = 0;
    int cols = 0;
};
struct Qwen4Engine::HcWeights {
    const float* norm = nullptr;  // [hc * n_embd]
    Fp8Mat down;                  // [hc_lr][hc * n_embd]
    Fp8Mat up;                    // [hc * n_embd][hc_lr]
    Bf16Mat inject;               // [hc][hc * n_embd]
};

struct Qwen4Engine::Weights {
    // The blob layout of one routed expert: [gate | up | down | suh_g svh_g
    // suh_u svh_u suh_d svh_d] with the six fp16 vectors at the end.
    struct Expert {
        int gate_rate = 0;
        int up_rate = 0;
        int down_rate = 0;
        uint32_t up_off = 0;
        uint32_t down_off = 0;
        uint32_t vec_off = 0;
    };
    struct Layer {
        bool attention = false;
        int slot = 0;
        HcWeights hc_attn, hc_ffn;
        // Gated DeltaNet
        I8Mat qkv, gate, ssm_out;
        Bf16Mat alpha, beta;
        const float* conv1d = nullptr;  // [conv_dim][4]
        const float* dt_bias = nullptr;
        const float* ssm_a = nullptr;
        const float* ssm_norm = nullptr;
        // attention
        I8Mat wq, wk, wv, wo;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        Bf16Mat idx_k, idx_q;
        const float* idx_k_norm = nullptr;
        const float* idx_q_norm = nullptr;
        // MoE
        Bf16Mat router, shexp_gate;
        I8Mat sh_gate, sh_up, sh_down;
    };

    PageBuffer dense, dense_i8, hc_fp8, head_i8;
    std::vector<Layer> layers;
    HcWeights out_hc;
    I8Mat head;
    // layer-1 per-layer embedding
    Bf16Mat ple_key, ple_value;
    const float* ple_norm_key = nullptr;
    const float* ple_norm_query = nullptr;
    const float* ple_norm_conv = nullptr;
    const uint16_t* ple_conv = nullptr;  // fp16 [hc * n_embd][4]
    // tables read from the file per token
    uint64_t embd_offset = 0;
    uint64_t embd_row_bytes = 0;
    uint64_t ple_offset = 0;
    uint64_t ple_row_bytes = 0;
    uint64_t ple_rows = 0;
    std::vector<Expert> experts;  // per blob
    uint64_t mean_expert_bytes = 0;
};

struct Qwen4Engine::State {
    std::vector<std::vector<float>> gdn;   // per Gated DeltaNet layer: [S][h_v][S]
    std::vector<std::vector<float>> conv;  // per Gated DeltaNet layer: [conv_dim][3]
    std::vector<PageBuffer> k, v;          // per attention layer: fp16 [n_ctx][kv_dim]
    std::vector<std::vector<float>> idx_tail, idx_dead, idx_pooled;  // per attention layer
    std::vector<float> ple_hist;           // [hc * n_embd][kPleHistory]
    std::vector<float> rope_cos, rope_sin;  // [n_ctx][rope_dim / 2]
    int max_blocks = 0;
};

struct Qwen4Engine::Scratch {
    std::vector<float> r, xn, lo, up, mixed, inj, inj2, bo;
    std::vector<float> qkv, z, alpha, beta, conv_out, decay, beta_act, y;
    std::vector<float> qfull, q, gate, kcur, vcur, idx_raw, idx_q, attn, scores;
    std::vector<std::vector<int32_t>> cells;
    std::vector<float> router, sh_gate, sh_up, sh_out, sh_scalar;
    std::vector<int32_t> top_ids;
    std::vector<float> top_w;
    std::vector<StqAct> act_g, act_u, act_d;
    std::vector<float> y_g, y_u, part;
    std::vector<std::vector<int32_t>> by_expert;
    std::vector<float> ple_emb, ple_key, ple_val;
    std::vector<uint8_t> ple_raw, embd_raw;
    std::vector<uint64_t> ple_offsets;
};

// Reads the per-layer embedding rows of a chunk on its own thread while layer
// 0 runs.
class Qwen4Engine::PleReader {
public:
    explicit PleReader(const FileReader& file) : file_(file), thread_([this] { run(); }) {}
    ~PleReader() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }

    void start(const uint64_t* offsets, size_t n, size_t row_bytes, uint8_t* dst) {
        std::lock_guard<std::mutex> lock(mutex_);
        offsets_ = offsets;
        n_ = n;
        row_bytes_ = row_bytes;
        dst_ = dst;
        error_ = nullptr;
        pending_ = true;
        wake_.notify_all();
    }

    // Waits for the rows; rethrows a read error.
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return !pending_; });
        if (error_) {
            std::exception_ptr e = error_;
            error_ = nullptr;
            std::rethrow_exception(e);
        }
    }

    void wait_quiet() noexcept {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return !pending_; });
        error_ = nullptr;
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [this] { return stop_ || pending_; });
            if (stop_) return;
            const uint64_t* offsets = offsets_;
            const size_t n = n_, row_bytes = row_bytes_;
            uint8_t* dst = dst_;
            lock.unlock();
            std::exception_ptr err;
            try {
                for (size_t i = 0; i < n; ++i) file_.read(offsets[i], dst + i * row_bytes, row_bytes);
            } catch (...) {
                err = std::current_exception();
            }
            lock.lock();
            error_ = err;
            pending_ = false;
            done_.notify_all();
        }
    }

    const FileReader& file_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    const uint64_t* offsets_ = nullptr;
    size_t n_ = 0;
    size_t row_bytes_ = 0;
    uint8_t* dst_ = nullptr;
    std::exception_ptr error_;
    bool pending_ = false;
    bool stop_ = false;
    std::thread thread_;
};

// ---------------------------------------------------------------------------
// Loading

namespace {

// Bytes of the per-chunk scratch for `cap` tokens.
struct ScratchPlan {
    uint64_t floats = 0;
    uint64_t acts = 0;

    uint64_t bytes() const { return floats * sizeof(float) + acts * sizeof(StqAct); }
};

ScratchPlan plan_scratch(const Qwen4Config& c, int cap, int threads, int n_ctx) {
    const uint64_t t = static_cast<uint64_t>(cap);
    const uint64_t slots = t * static_cast<uint64_t>(c.n_expert_used);
    ScratchPlan p;
    p.floats += t * (3ull * c.hc_dim() + c.hc_lr + 2ull * c.n_embd + 2ull * c.hc);  // r, xn, up, lo, mixed, bo, inj*
    p.floats += t * (static_cast<uint64_t>(c.conv_dim()) + 2ull * c.ssm_inner() + 2ull * c.ssm_v_heads);
    p.floats += static_cast<uint64_t>(c.conv_dim()) + 2ull * c.ssm_v_heads;
    p.floats += t * (5ull * c.q_dim() + 2ull * c.kv_dim() + c.idx_dim + static_cast<uint64_t>(c.idx_n_head) * c.idx_dim);
    p.floats += static_cast<uint64_t>(threads) * static_cast<uint64_t>(n_ctx);
    p.floats += t * (static_cast<uint64_t>(c.n_expert) + 3ull * c.n_ff_shexp + c.n_embd + 1 + c.n_expert_used);
    p.floats += slots * (2ull * c.n_ff + c.n_embd);
    p.floats += t * (static_cast<uint64_t>(kPleRows) * c.ple_dim + c.hc_dim() + c.n_embd);
    p.acts = 3 * slots;
    return p;
}

}  // namespace

Qwen4Engine::Qwen4Engine(const std::string& path, const BackendOptions& options)
    : file_(std::make_unique<BasaltFile>(path)), reader_(std::make_unique<FileReader>(path)) {
    cfg_ = Qwen4Config::from_file(*file_);
    const Qwen4Config& c = cfg_;
    tokenizer_ = load_tokenizer(*file_);
    if (tokenizer_.size() > c.n_vocab) throw pack_error("the tokenizer has more tokens than the output head");

    n_ctx_ = resolve_context(options.n_ctx, c.n_ctx_train);
    max_batch_ = std::clamp(options.max_batch, 1, kMaxChunk);
    if (n_ctx_ < 1) throw std::invalid_argument("n_ctx must be > 0");
    pool_ = std::make_unique<ThreadPool>(options.n_threads > 0 ? options.n_threads : default_thread_count());

    // Sizes for the memory check, before anything large is allocated.
    const Section& s_dense = file_->section("dense");
    const Section& s_i8 = file_->section("dense_i8");
    const Section& s_fp8 = file_->section("hc_fp8");
    const Section& s_head = file_->section("head_i8");
    const Section& s_experts = file_->section("experts");
    resident_bytes_ = s_dense.bytes + s_i8.bytes + s_fp8.bytes + s_head.bytes;
    int n_attn = 0;
    for (int l = 0; l < c.n_layer; ++l) n_attn += c.is_attention(l) ? 1 : 0;
    const int n_gdn = c.n_layer - n_attn;
    const int max_blocks = n_ctx_ / c.idx_block + 2;
    const uint64_t state_bytes =
        static_cast<uint64_t>(n_gdn) * (static_cast<uint64_t>(c.ssm_state) * c.ssm_v_heads * c.ssm_state + 3ull * c.conv_dim()) * 4 +
        static_cast<uint64_t>(n_attn) * (4ull * static_cast<uint64_t>(n_ctx_) * c.kv_dim() +
                                         4ull * (static_cast<uint64_t>(c.idx_block) + max_blocks) * c.idx_dim) +
        static_cast<uint64_t>(c.hc_dim()) * kPleHistory * 4 + static_cast<uint64_t>(n_ctx_) * c.rope_dim * 4;
    const ScratchPlan scratch = plan_scratch(c, max_batch_, pool_->size(), n_ctx_);
    const uint64_t scratch_bytes = scratch.bytes() + static_cast<uint64_t>(c.n_vocab) * 4;
    const uint64_t budget = options.expert_cache_bytes > 0
                                ? options.expert_cache_bytes
                                : ExpertCache::auto_budget(available_memory_bytes(), resident_bytes_ + state_bytes + scratch_bytes,
                                                           file_->total_expert_bytes());
    MemoryPlan plan;
    plan.backend = "basalt";
    plan.n_ctx = n_ctx_;
    plan.weights = resident_bytes_;
    plan.kv_cache = state_bytes;
    plan.scratch = scratch_bytes + std::min<uint64_t>(budget, file_->total_expert_bytes() + (1ull << 24));
    check_system_memory(plan);

    // The resident sections, read without the page cache in parallel pieces.
    w_ = std::make_unique<Weights>();
    {
        struct Piece {
            PageBuffer* dst;
            uint64_t file_off;
            uint64_t buf_off;
            uint64_t bytes;
        };
        std::vector<Piece> pieces;
        const auto plan_section = [&](const Section& s, PageBuffer& buf) {
            buf = PageBuffer(FileReader::direct_capacity(static_cast<size_t>(s.bytes)));
            for (uint64_t off = 0; off < s.bytes; off += kLoadPiece) {
                pieces.push_back({&buf, s.offset + off, off, std::min(kLoadPiece, s.bytes - off)});
            }
        };
        plan_section(s_dense, w_->dense);
        plan_section(s_i8, w_->dense_i8);
        plan_section(s_fp8, w_->hc_fp8);
        plan_section(s_head, w_->head_i8);
        parallel_each(*pool_, static_cast<int>(pieces.size()), [&](int i) {
            const Piece& p = pieces[static_cast<size_t>(i)];
            const size_t lead = reader_->read_direct(p.file_off, static_cast<size_t>(p.bytes), p.dst->data() + p.buf_off);
            if (lead != 0) throw pack_error("section piece at " + std::to_string(p.file_off) + " is not block aligned");
        });
    }

    // Weight views with their shapes checked against the model.
    const auto dense = [&](const std::string& name, DenseKind kind, uint64_t elems, uint64_t elem_bytes) -> const uint8_t* {
        const auto it = file_->dense().find(name);
        if (it == file_->dense().end()) throw pack_error("dense tensor " + name + " is missing");
        const DenseTensor& t = it->second;
        if (t.kind != kind || t.bytes != elems * elem_bytes || t.offset % elem_bytes != 0 || t.offset + t.bytes > s_dense.bytes) {
            throw pack_error("dense tensor " + name + " has an unexpected type or size");
        }
        return w_->dense.data() + t.offset;
    };
    const auto f32 = [&](const std::string& name, uint64_t n) {
        return reinterpret_cast<const float*>(dense(name, DenseKind::F32, n, 4));
    };
    const auto bf16 = [&](const std::string& name, int rows, int cols) {
        const auto it = file_->dense().find(name);
        if (it != file_->dense().end() && (it->second.ne0 != static_cast<uint32_t>(cols) ||
                                           (it->second.ne1 != static_cast<uint32_t>(rows) && !(rows == 1 && it->second.ne1 <= 1)))) {
            throw pack_error("dense tensor " + name + " is not " + std::to_string(rows) + " x " + std::to_string(cols));
        }
        return Bf16Mat{reinterpret_cast<const uint16_t*>(dense(name, DenseKind::BF16, static_cast<uint64_t>(rows) * cols, 2)), rows,
                       cols};
    };
    const auto i8 = [&](const std::string& name, int rows, int cols) {
        const auto it = file_->dense_i8().find(name);
        if (it == file_->dense_i8().end()) throw pack_error("int8 tensor " + name + " is missing");
        const I8Tensor& t = it->second;
        const uint64_t n = static_cast<uint64_t>(rows) * cols;
        if (t.out != static_cast<uint32_t>(rows) || t.in != static_cast<uint32_t>(cols) || t.codes + n > s_i8.bytes ||
            t.scales % 4 != 0 || t.scales + 4ull * rows > s_i8.bytes) {
            throw pack_error("int8 tensor " + name + " is not " + std::to_string(rows) + " x " + std::to_string(cols));
        }
        return I8Mat{reinterpret_cast<const int8_t*>(w_->dense_i8.data() + t.codes),
                     reinterpret_cast<const float*>(w_->dense_i8.data() + t.scales), rows, cols};
    };
    const auto fp8 = [&](const std::string& name, int rows, int cols) {
        const auto it = file_->hc_fp8().find(name);
        if (it == file_->hc_fp8().end()) throw pack_error("fp8 tensor " + name + " is missing");
        const Fp8Tensor& t = it->second;
        const uint64_t n = static_cast<uint64_t>(rows) * cols;
        if (t.rows != static_cast<uint32_t>(rows) || t.cols != static_cast<uint32_t>(cols) || t.codes + n > s_fp8.bytes ||
            t.scales % 2 != 0 || t.scales + 2ull * rows > s_fp8.bytes) {
            throw pack_error("fp8 tensor " + name + " is not " + std::to_string(rows) + " x " + std::to_string(cols));
        }
        return Fp8Mat{w_->hc_fp8.data() + t.codes, reinterpret_cast<const uint16_t*>(w_->hc_fp8.data() + t.scales), rows, cols};
    };
    const auto hc_weights = [&](const std::string& prefix, bool inject) {
        HcWeights h;
        h.norm = f32(prefix + "norm.weight", static_cast<uint64_t>(c.hc_dim()));
        h.down = fp8(prefix + "down.weight", c.hc_lr, c.hc_dim());
        h.up = fp8(prefix + "up.weight", c.hc_dim(), c.hc_lr);
        if (inject) h.inject = bf16(prefix + "inject.weight", c.hc, c.hc_dim());
        return h;
    };

    const int n_embd = c.n_embd;
    w_->layers.resize(static_cast<size_t>(c.n_layer));
    int gdn_slot = 0, attn_slot = 0;
    for (int l = 0; l < c.n_layer; ++l) {
        Weights::Layer& L = w_->layers[static_cast<size_t>(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        L.attention = c.is_attention(l);
        L.slot = L.attention ? attn_slot++ : gdn_slot++;
        L.hc_attn = hc_weights(p + "hc_attn_", true);
        L.hc_ffn = hc_weights(p + "hc_ffn_", true);
        if (L.attention) {
            L.wq = i8(p + "attn_q.weight", 2 * c.q_dim(), n_embd);
            L.wk = i8(p + "attn_k.weight", c.kv_dim(), n_embd);
            L.wv = i8(p + "attn_v.weight", c.kv_dim(), n_embd);
            L.wo = i8(p + "attn_output.weight", n_embd, c.q_dim());
            L.q_norm = f32(p + "attn_q_norm.weight", static_cast<uint64_t>(c.head_dim));
            L.k_norm = f32(p + "attn_k_norm.weight", static_cast<uint64_t>(c.head_dim));
            L.idx_k = bf16(p + "indexer.k_proj.weight", c.idx_dim, n_embd);
            L.idx_q = bf16(p + "indexer.q_proj.weight", c.idx_n_head * c.idx_dim, n_embd);
            L.idx_k_norm = f32(p + "indexer.k_norm.weight", static_cast<uint64_t>(c.idx_dim));
            L.idx_q_norm = f32(p + "indexer.q_norm.weight", static_cast<uint64_t>(c.idx_dim));
        } else {
            L.qkv = i8(p + "attn_qkv.weight", c.conv_dim(), n_embd);
            L.gate = i8(p + "attn_gate.weight", c.ssm_inner(), n_embd);
            L.ssm_out = i8(p + "ssm_out.weight", n_embd, c.ssm_inner());
            L.alpha = bf16(p + "ssm_alpha.weight", c.ssm_v_heads, n_embd);
            L.beta = bf16(p + "ssm_beta.weight", c.ssm_v_heads, n_embd);
            L.conv1d = f32(p + "ssm_conv1d.weight", 4ull * c.conv_dim());
            L.dt_bias = f32(p + "ssm_dt.bias", static_cast<uint64_t>(c.ssm_v_heads));
            L.ssm_a = f32(p + "ssm_a", static_cast<uint64_t>(c.ssm_v_heads));
            L.ssm_norm = f32(p + "ssm_norm.weight", static_cast<uint64_t>(c.ssm_state));
        }
        L.router = bf16(p + "ffn_gate_inp.weight", c.n_expert, n_embd);
        L.shexp_gate = bf16(p + "ffn_gate_inp_shexp.weight", 1, n_embd);
        L.sh_gate = i8(p + "ffn_gate_shexp.weight", c.n_ff_shexp, n_embd);
        L.sh_up = i8(p + "ffn_up_shexp.weight", c.n_ff_shexp, n_embd);
        L.sh_down = i8(p + "ffn_down_shexp.weight", n_embd, c.n_ff_shexp);
    }
    w_->out_hc = hc_weights("output_hc_", false);
    {
        const HeadI8& h = file_->head_i8();
        if (h.in != static_cast<uint32_t>(n_embd)) throw pack_error("head_i8 does not take the embedding");
        w_->head = I8Mat{reinterpret_cast<const int8_t*>(w_->head_i8.data()),
                         reinterpret_cast<const float*>(w_->head_i8.data() + h.scales), c.n_vocab, n_embd};
    }
    {
        const std::string p = "blk." + std::to_string(c.ple_layer) + ".";
        const int ple_in = kPleRows * c.ple_dim;
        w_->ple_key = bf16(p + "ple_key.weight", c.hc_dim(), ple_in);
        w_->ple_value = bf16(p + "ple_value.weight", n_embd, ple_in);
        w_->ple_norm_key = f32(p + "ple_norm_key.weight", static_cast<uint64_t>(c.hc_dim()));
        w_->ple_norm_query = f32(p + "ple_norm_query.weight", static_cast<uint64_t>(c.hc_dim()));
        w_->ple_norm_conv = f32(p + "ple_norm_conv.weight", static_cast<uint64_t>(c.hc_dim()));
        w_->ple_conv = reinterpret_cast<const uint16_t*>(dense(p + "ple_conv1d.weight", DenseKind::F16, 4ull * c.hc_dim(), 2));
    }
    {
        const auto& tensors = file_->gguf_tensors();
        const auto te = tensors.find("token_embd.weight");
        const auto tp = tensors.find("per_layer_token_embd.weight");
        if (te == tensors.end() || tp == tensors.end()) throw pack_error("the gguf section lacks the embedding tables");
        const GgufTensorInfo& e = te->second;
        w_->embd_row_bytes = static_cast<uint64_t>(n_embd) / 32 * kQ8_0BlockBytes;
        if (e.type_id != kGgmlQ8_0 || e.ne0 != static_cast<uint64_t>(n_embd) || e.ne1 < static_cast<uint64_t>(tokenizer_.size()) ||
            e.bytes != e.ne1 * w_->embd_row_bytes) {
            throw pack_error("token_embd.weight is not a Q8_0 [vocab][n_embd] table");
        }
        w_->embd_offset = e.offset;
        const GgufTensorInfo& t = tp->second;
        w_->ple_row_bytes = static_cast<uint64_t>(c.ple_dim) / 32 * kIq4NlBlockBytes;
        if (t.type_id != kGgmlIq4Nl || t.ne0 != static_cast<uint64_t>(c.ple_dim) || t.bytes != t.ne1 * w_->ple_row_bytes) {
            throw pack_error("per_layer_token_embd.weight is not an IQ4_NL [rows][ple_dim] table");
        }
        w_->ple_offset = t.offset;
        w_->ple_rows = t.ne1;
    }

    // Routed experts.
    if (file_->expert_layers() != static_cast<uint32_t>(c.n_layer) || file_->expert_count() != static_cast<uint32_t>(c.n_expert)) {
        throw pack_error("experts.layout does not hold n_layer x n_expert blobs");
    }
    w_->experts.resize(file_->experts().size());
    for (size_t i = 0; i < file_->experts().size(); ++i) {
        const ExpertBlob& b = file_->experts()[i];
        Weights::Expert& g = w_->experts[i];
        g.gate_rate = stq_rate(b.gate_type);
        g.up_rate = stq_rate(b.up_type);
        g.down_rate = stq_rate(b.down_type);
        if (g.gate_rate == 0 || g.up_rate == 0 || g.down_rate == 0) {
            throw pack_error("expert " + std::to_string(i % c.n_expert) + " of layer " + std::to_string(i / c.n_expert) +
                             " is not STQ-PAIR1");
        }
        const uint64_t gate = stq_matrix_bytes(g.gate_rate, static_cast<uint64_t>(n_embd), static_cast<uint64_t>(c.n_ff));
        const uint64_t up = stq_matrix_bytes(g.up_rate, static_cast<uint64_t>(n_embd), static_cast<uint64_t>(c.n_ff));
        const uint64_t down = stq_matrix_bytes(g.down_rate, static_cast<uint64_t>(c.n_ff), static_cast<uint64_t>(n_embd));
        const uint64_t vecs = 6ull * (static_cast<uint64_t>(n_embd) + c.n_ff);
        if (gate + up + down + vecs != b.bytes || b.offset % 2 != 0) {
            throw pack_error("expert " + std::to_string(i % c.n_expert) + " of layer " + std::to_string(i / c.n_expert) +
                             " has " + std::to_string(b.bytes) + " bytes, its layout " +
                             std::to_string(gate + up + down + vecs));
        }
        g.up_off = static_cast<uint32_t>(gate);
        g.down_off = static_cast<uint32_t>(gate + up);
        g.vec_off = static_cast<uint32_t>(gate + up + down);
    }
    w_->mean_expert_bytes = file_->total_expert_bytes() / std::max<uint64_t>(1, file_->experts().size());
    cache_ = std::make_unique<ExpertCache>(*reader_, s_experts.offset, file_->experts(), static_cast<uint32_t>(c.n_expert), budget);

    // Recurrent state, KV cache and RoPE tables.
    st_ = std::make_unique<State>();
    st_->max_blocks = max_blocks;
    for (int l = 0; l < c.n_layer; ++l) {
        if (c.is_attention(l)) {
            const size_t kv_bytes = static_cast<size_t>(n_ctx_) * static_cast<size_t>(c.kv_dim()) * 2;
            st_->k.emplace_back(kv_bytes);
            st_->v.emplace_back(kv_bytes);
            st_->idx_tail.emplace_back(static_cast<size_t>(c.idx_block) * c.idx_dim, 0.0f);
            st_->idx_dead.emplace_back(static_cast<size_t>(c.idx_dim), 0.0f);
            st_->idx_pooled.emplace_back(static_cast<size_t>(max_blocks) * c.idx_dim, 0.0f);
        } else {
            st_->gdn.emplace_back(static_cast<size_t>(c.ssm_state) * c.ssm_v_heads * c.ssm_state, 0.0f);
            st_->conv.emplace_back(static_cast<size_t>(c.conv_dim()) * 3, 0.0f);
        }
    }
    st_->ple_hist.assign(static_cast<size_t>(c.hc_dim()) * kPleHistory, 0.0f);
    const int half = c.rope_dim / 2;
    st_->rope_cos.resize(static_cast<size_t>(n_ctx_) * half);
    st_->rope_sin.resize(static_cast<size_t>(n_ctx_) * half);
    for (int p = 0; p < n_ctx_; ++p) {
        for (int i = 0; i < half; ++i) {
            const double freq = std::pow(static_cast<double>(c.rope_theta), -static_cast<double>(2 * i) / c.rope_dim);
            const double ang = static_cast<double>(p) * freq;
            st_->rope_cos[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
            st_->rope_sin[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
        }
    }

    // Scratch for one chunk.
    sc_ = std::make_unique<Scratch>();
    const size_t T = static_cast<size_t>(max_batch_);
    const size_t slots = T * static_cast<size_t>(c.n_expert_used);
    Scratch& s = *sc_;
    s.r.resize(T * c.hc_dim());
    s.xn.resize(T * c.hc_dim());
    s.up.resize(T * c.hc_dim());
    s.lo.resize(T * c.hc_lr);
    s.mixed.resize(T * n_embd);
    s.bo.resize(T * n_embd);
    s.inj.resize(T * c.hc);
    s.inj2.resize(T * c.hc);
    s.qkv.resize(T * c.conv_dim());
    s.z.resize(T * c.ssm_inner());
    s.y.resize(T * c.ssm_inner());
    s.alpha.resize(T * c.ssm_v_heads);
    s.beta.resize(T * c.ssm_v_heads);
    s.conv_out.resize(static_cast<size_t>(c.conv_dim()));
    s.decay.resize(static_cast<size_t>(c.ssm_v_heads));
    s.beta_act.resize(static_cast<size_t>(c.ssm_v_heads));
    s.qfull.resize(T * 2 * c.q_dim());
    s.q.resize(T * c.q_dim());
    s.gate.resize(T * c.q_dim());
    s.attn.resize(T * c.q_dim());
    s.kcur.resize(T * c.kv_dim());
    s.vcur.resize(T * c.kv_dim());
    s.idx_raw.resize(T * c.idx_dim);
    s.idx_q.resize(T * c.idx_n_head * c.idx_dim);
    s.scores.resize(static_cast<size_t>(pool_->size()) * n_ctx_);
    s.cells.resize(T);
    s.router.resize(T * c.n_expert);
    s.sh_gate.resize(T * c.n_ff_shexp);
    s.sh_up.resize(T * c.n_ff_shexp);
    s.sh_out.resize(T * n_embd);
    s.sh_scalar.resize(T);
    s.top_ids.resize(slots);
    s.top_w.resize(slots);
    s.act_g.resize(slots);
    s.act_u.resize(slots);
    s.act_d.resize(slots);
    s.y_g.resize(slots * c.n_ff);
    s.y_u.resize(slots * c.n_ff);
    s.part.resize(slots * n_embd);
    s.by_expert.resize(static_cast<size_t>(c.n_expert));
    s.ple_emb.resize(T * kPleRows * c.ple_dim);
    s.ple_key.resize(T * c.hc_dim());
    s.ple_val.resize(T * n_embd);
    s.ple_raw.resize(T * kPleRows * w_->ple_row_bytes);
    s.ple_offsets.resize(T * kPleRows);
    s.embd_raw.resize(w_->embd_row_bytes);
    last_logits_.assign(static_cast<size_t>(c.n_vocab), 0.0f);

    ple_ = std::make_unique<PleReader>(*reader_);
    log::info("basalt: %s", description().c_str());
}

Qwen4Engine::~Qwen4Engine() = default;

// ---------------------------------------------------------------------------
// Descriptions and accounting

std::string Qwen4Engine::summary() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "qwen4exp %dL d%d moe %dx%d ff%d attn %d/%dx%d hc%d vocab %d (%.1f GiB pack)", cfg_.n_layer,
                  cfg_.n_embd, cfg_.n_expert, cfg_.n_expert_used, cfg_.n_ff, cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, cfg_.hc,
                  cfg_.n_vocab, static_cast<double>(file_->file_bytes()) / (1u << 30));
    return buf;
}

uint64_t Qwen4Engine::file_bytes() const { return file_->file_bytes(); }

std::string Qwen4Engine::description() const {
    const CacheStats cs = cache_->stats();
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "basalt CPU (%s), %d threads, chunk %d; resident %.0f MiB; expert cache %.0f MiB (%u of %zu blobs, "
                  "%.0f MiB streamed per uncached token)",
                  stq_neon_enabled() ? "NEON" : "portable", pool_->size(), max_batch_,
                  static_cast<double>(resident_bytes_) / (1 << 20), static_cast<double>(cs.slab_bytes) / (1 << 20), cs.slots_cap,
                  file_->experts().size(),
                  static_cast<double>(w_->mean_expert_bytes) * cfg_.n_layer * cfg_.n_expert_used / (1 << 20));
    return buf;
}

size_t Qwen4Engine::decode_bytes() const {
    return static_cast<size_t>(resident_bytes_ + w_->mean_expert_bytes * static_cast<uint64_t>(cfg_.n_layer) * cfg_.n_expert_used);
}

size_t Qwen4Engine::memory_bytes() const {
    uint64_t bytes = resident_bytes_ + cache_->slab_bytes();
    for (const auto& v : st_->gdn) bytes += v.size() * sizeof(float);
    for (const auto& v : st_->conv) bytes += v.size() * sizeof(float);
    for (const auto& b : st_->k) bytes += b.size();
    for (const auto& b : st_->v) bytes += b.size();
    for (const auto& v : st_->idx_pooled) bytes += v.size() * sizeof(float);
    bytes += plan_scratch(cfg_, max_batch_, pool_->size(), n_ctx_).bytes();
    return static_cast<size_t>(bytes);
}

std::optional<CacheStats> Qwen4Engine::expert_cache_stats() const { return cache_->stats(); }

void Qwen4Engine::reset_cache_stats() { cache_->reset_stats(); }

void Qwen4Engine::reset_state() {
    for (auto& v : sc_->by_expert) v.clear();
    for (auto& v : st_->gdn) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : st_->conv) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : st_->idx_tail) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : st_->idx_dead) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : st_->idx_pooled) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(st_->ple_hist.begin(), st_->ple_hist.end(), 0.0f);
    history_.clear();
    last_logits_valid_ = false;
    state_clean_ = true;
}

// ---------------------------------------------------------------------------
// Forward passes

void Qwen4Engine::forward(const int32_t* tokens, int n, int pos, float* logits) {
    evaluate(tokens, n, pos, logits != nullptr ? Logits::Last : Logits::None, logits);
}

int32_t Qwen4Engine::forward_argmax(const int32_t* tokens, int n, int pos) {
    evaluate(tokens, n, pos, Logits::Last, nullptr);
    return static_cast<int32_t>(std::max_element(last_logits_.begin(), last_logits_.end()) - last_logits_.begin());
}

void Qwen4Engine::forward_all(const int32_t* tokens, int n, int pos, float* logits) {
    evaluate(tokens, n, pos, Logits::All, logits);
}

void Qwen4Engine::evaluate(const int32_t* tokens, int n, int pos, Logits mode, float* out) {
    if (n <= 0 || pos < 0 || pos + n > n_ctx_) {
        throw std::invalid_argument("basalt: positions [" + std::to_string(pos) + ", " + std::to_string(pos + n) +
                                    ") outside the context of " + std::to_string(n_ctx_));
    }
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= cfg_.n_vocab) throw std::invalid_argument("basalt: token id " + std::to_string(tokens[i]) + " out of range");
    }
    if (pos > n_past()) {
        throw std::invalid_argument("basalt: position " + std::to_string(pos) + " skips past the " + std::to_string(n_past()) +
                                    " positions processed");
    }
    try {
        if (pos < n_past() || (pos == 0 && !state_clean_)) {
            // The same last tokens again: their state and logits are current.
            if (mode != Logits::All && pos + n == n_past() && std::equal(tokens, tokens + n, history_.begin() + pos) &&
                (mode == Logits::None || last_logits_valid_)) {
                if (mode == Logits::Last && out != nullptr) std::copy(last_logits_.begin(), last_logits_.end(), out);
                return;
            }
            // A recurrent state cannot be rewound: rebuild it from position 0.
            const std::vector<int32_t> prefix(history_.begin(), history_.begin() + pos);
            reset_state();
            if (pos > 0) log::debug("basalt: replaying %d tokens to rewind the recurrent state", pos);
            for (int i = 0; i < pos; i += max_batch_) {
                run_chunk(prefix.data() + i, std::min(max_batch_, pos - i), Logits::None, nullptr);
            }
        }
        for (int i = 0; i < n; i += max_batch_) {
            const int m = std::min(max_batch_, n - i);
            if (mode == Logits::All) {
                run_chunk(tokens + i, m, Logits::All, out + static_cast<size_t>(i) * static_cast<size_t>(cfg_.n_vocab));
            } else {
                run_chunk(tokens + i, m, i + m == n ? mode : Logits::None, out);
            }
        }
    } catch (...) {
        history_.clear();  // the state is partly updated: the next call starts over at position 0
        state_clean_ = false;
        last_logits_valid_ = false;
        throw;
    }
}

int Qwen4Engine::grain(int rows) const {
    const int per = rows / (pool_->size() * 4);
    return std::max(16, (per + 15) / 16 * 16);
}

void Qwen4Engine::gemm_i8(const I8Mat& m, const float* x, int ldx, float* y, int ldy, int n_tok) {
    pool_->parallel_for(m.rows, grain(m.rows), [&](int64_t b, int64_t e, int) {
        gemm_i8_rows(m.w, m.s, x, ldx, y, ldy, m.cols, static_cast<int>(b), static_cast<int>(e), n_tok);
    });
}

void Qwen4Engine::gemm_fp8(const Fp8Mat& m, const float* x, int ldx, float* y, int ldy, int n_tok) {
    pool_->parallel_for(m.rows, grain(m.rows), [&](int64_t b, int64_t e, int) {
        gemm_fp8_e4m3_rows(m.w, m.s, x, ldx, y, ldy, m.cols, static_cast<int>(b), static_cast<int>(e), n_tok);
    });
}

void Qwen4Engine::gemm_bf16(const Bf16Mat& m, const float* x, int ldx, float* y, int ldy, int n_tok) {
    pool_->parallel_for(m.rows, grain(m.rows), [&](int64_t b, int64_t e, int) {
        gemm_bf16_rows(m.w, x, ldx, y, ldy, m.cols, static_cast<int>(b), static_cast<int>(e), n_tok);
    });
}

void Qwen4Engine::run_chunk(const int32_t* tokens, int n_tok, Logits mode, float* out) {
    const Qwen4Config& c = cfg_;
    Scratch& s = *sc_;
    const int pos0 = n_past();
    const int n = c.n_embd, hd = c.hc_dim();
    state_clean_ = false;
    last_logits_valid_ = false;

    // Per-layer embedding rows: read on the reader thread while layer 0 runs.
    const auto token_at = [&](int p) { return p >= pos0 ? tokens[p - pos0] : history_[static_cast<size_t>(p)]; };
    for (int t = 0; t < n_tok; ++t) {
        const int p = pos0 + t;
        uint32_t rows[kPleRows];
        compute_ple_rows(tokens[t], p >= 2 ? token_at(p - 2) : -1, p >= 1 ? token_at(p - 1) : -1, c, rows);
        for (int h = 0; h < kPleRows; ++h) {
            if (rows[h] >= w_->ple_rows) throw pack_error("per-layer embedding row " + std::to_string(rows[h]) + " out of range");
            s.ple_offsets[static_cast<size_t>(t) * kPleRows + h] = w_->ple_offset + rows[h] * w_->ple_row_bytes;
        }
    }
    ple_->start(s.ple_offsets.data(), static_cast<size_t>(n_tok) * kPleRows, static_cast<size_t>(w_->ple_row_bytes),
                s.ple_raw.data());
    struct PleGuard {
        PleReader& reader;
        bool waited = false;
        ~PleGuard() {
            if (!waited) reader.wait_quiet();
        }
    } guard{*ple_};

    // Token embeddings (Q8_0 rows read from the pack), on every stream.
    for (int t = 0; t < n_tok; ++t) {
        reader_->read(w_->embd_offset + static_cast<uint64_t>(tokens[t]) * w_->embd_row_bytes, s.embd_raw.data(),
                      static_cast<size_t>(w_->embd_row_bytes));
        float* r = s.r.data() + static_cast<size_t>(t) * hd;
        dequant_q8_0_row(s.embd_raw.data(), r, n);
        for (int ch = 1; ch < c.hc; ++ch) std::copy(r, r + n, r + static_cast<size_t>(ch) * n);
    }

    for (int l = 0; l < c.n_layer; ++l) {
        const Weights::Layer& L = w_->layers[static_cast<size_t>(l)];
        if (l == c.ple_layer) {
            guard.waited = true;
            ple_->wait();
            run_ple(n_tok);
        }
        hc_read(L.hc_attn, s.r.data(), n_tok, s.mixed.data(), s.inj.data());
        if (L.attention) {
            attention_layer(l, n_tok, pos0);
        } else {
            gdn_layer(l, n_tok);
        }
        hc_write(s.bo.data(), s.inj.data(), n_tok);
        moe_layer(l, n_tok);
    }
    history_.insert(history_.end(), tokens, tokens + n_tok);

    if (mode == Logits::None) return;
    const int first = mode == Logits::All ? 0 : n_tok - 1;
    const int rows = n_tok - first;
    hc_read(w_->out_hc, s.r.data() + static_cast<size_t>(first) * hd, rows, s.mixed.data(), nullptr);
    float* dst = mode == Logits::All ? out : last_logits_.data();
    gemm_i8(w_->head, s.mixed.data(), n, dst, c.n_vocab, rows);
    const float* last = dst + static_cast<size_t>(rows - 1) * static_cast<size_t>(c.n_vocab);
    if (mode == Logits::All) {
        std::copy(last, last + c.n_vocab, last_logits_.begin());
    } else if (out != nullptr) {
        std::copy(last_logits_.begin(), last_logits_.end(), out);
    }
    last_logits_valid_ = true;
}

void Qwen4Engine::hc_read(const HcWeights& w, const float* r, int n_tok, float* mixed, float* inj) {
    const Qwen4Config& c = cfg_;
    Scratch& s = *sc_;
    const int n = c.n_embd, hc = c.hc, hd = c.hc_dim(), lr = c.hc_lr;
    float* xn = s.xn.data();
    float* lo = s.lo.data();
    float* up = s.up.data();
    pool_->parallel_for(static_cast<int64_t>(n_tok) * hc, 1, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b; i < e; ++i) {
            rms_norm(r + i * n, w.norm + (i % hc) * n, xn + i * n, n, c.rms_eps);
        }
    });
    gemm_fp8(w.down, xn, hd, lo, lr, n_tok);
    if (inj != nullptr) gemm_bf16(w.inject, xn, hd, inj, hc, n_tok);
    for (int i = 0; i < n_tok * lr; ++i) lo[i] = silu(lo[i] / static_cast<float>(hc));
    gemm_fp8(w.up, lo, lr, up, hd, n_tok);
    pool_->parallel_for(static_cast<int64_t>(n_tok) * n, 1024, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b; i < e; ++i) {
            const int64_t t = i / n, d = i % n;
            const float* xt = xn + t * hd;
            const float* ut = up + t * hd;
            float acc = 0.0f;
            for (int ch = 0; ch < hc; ++ch) acc += xt[ch * n + d] * sigmoid(ut[ch * n + d]);
            mixed[i] = acc / static_cast<float>(hc);
        }
    });
}

// R[c][d] += bo[d] * 2 sigmoid(inj[c] / hc) for every token.
void Qwen4Engine::hc_write(const float* bo, const float* inj, int n_tok) {
    const Qwen4Config& c = cfg_;
    const int n = c.n_embd, hc = c.hc, hd = c.hc_dim();
    float* r = sc_->r.data();
    pool_->parallel_for(static_cast<int64_t>(n_tok) * hc, 1, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b; i < e; ++i) {
            const int64_t t = i / hc, ch = i % hc;
            const float g = 2.0f / (1.0f + std::exp(-inj[i] / static_cast<float>(hc)));
            float* rr = r + t * hd + ch * n;
            const float* bt = bo + t * n;
            for (int d = 0; d < n; ++d) rr[d] = std::fma(bt[d], g, rr[d]);
        }
    });
}

void Qwen4Engine::run_ple(int n_tok) {
    const Qwen4Config& c = cfg_;
    Scratch& s = *sc_;
    const int n = c.n_embd, hc = c.hc, hd = c.hc_dim(), pd = c.ple_dim, pin = kPleRows * pd;
    for (int i = 0; i < n_tok * kPleRows; ++i) {
        dequant_iq4_nl_row(s.ple_raw.data() + static_cast<size_t>(i) * w_->ple_row_bytes, s.ple_emb.data() + static_cast<size_t>(i) * pd, pd);
    }
    gemm_bf16(w_->ple_key, s.ple_emb.data(), pin, s.ple_key.data(), hd, n_tok);
    gemm_bf16(w_->ple_value, s.ple_emb.data(), pin, s.ple_val.data(), n, n_tok);
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (int t = 0; t < n_tok; ++t) {
        float* r = s.r.data() + static_cast<size_t>(t) * hd;
        const float* key = s.ple_key.data() + static_cast<size_t>(t) * hd;
        const float* val = s.ple_val.data() + static_cast<size_t>(t) * n;
        float gate[64];
        for (int ch = 0; ch < hc; ++ch) {
            const float* kc = key + static_cast<size_t>(ch) * n;
            const float* rc = r + static_cast<size_t>(ch) * n;
            const float* wk = w_->ple_norm_key + static_cast<size_t>(ch) * n;
            const float* wq = w_->ple_norm_query + static_cast<size_t>(ch) * n;
            const float inv_k = 1.0f / std::sqrt(sum_squares(kc, n) / static_cast<float>(n) + c.rms_eps);
            const float inv_q = 1.0f / std::sqrt(sum_squares(rc, n) / static_cast<float>(n) + c.rms_eps);
            float dp = 0.0f;
            for (int d = 0; d < n; ++d) dp = std::fma(kc[d] * inv_k * wk[d], rc[d] * inv_q * wq[d], dp);
            const float sc = dp * inv_sqrt_n;
            const float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
            const float sign = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
            gate[ch] = sigmoid(sign * mag);
        }
        pool_->parallel_for(hc, 1, [&](int64_t b, int64_t e, int) {
            for (int64_t ch = b; ch < e; ++ch) {
                const float gc = gate[ch];
                float ss = 0.0f;
                for (int d = 0; d < n; ++d) {
                    const float g = val[d] * gc;
                    ss = std::fma(g, g, ss);
                }
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + c.rms_eps);
                for (int d = 0; d < n; ++d) {
                    const size_t idx = static_cast<size_t>(ch) * n + d;
                    const float g = val[d] * gc;
                    const float nrm = g * inv * w_->ple_norm_conv[idx];
                    float* hist = st_->ple_hist.data() + idx * kPleHistory;
                    const uint16_t* cw = w_->ple_conv + idx * 4;
                    const float sum = hist[0] * fp16_to_fp32(cw[0]) + hist[3] * fp16_to_fp32(cw[1]) +
                                      hist[6] * fp16_to_fp32(cw[2]) + nrm * fp16_to_fp32(cw[3]);
                    r[idx] = r[idx] + g + silu(sum);
                    for (int k = 0; k + 1 < kPleHistory; ++k) hist[k] = hist[k + 1];
                    hist[kPleHistory - 1] = nrm;
                }
            }
        });
    }
}

void Qwen4Engine::gdn_layer(int layer, int n_tok) {
    const Qwen4Config& c = cfg_;
    const Weights::Layer& L = w_->layers[static_cast<size_t>(layer)];
    Scratch& s = *sc_;
    const int n = c.n_embd, C = c.conv_dim(), inner = c.ssm_inner(), hv = c.ssm_v_heads, S = c.ssm_state;
    gemm_i8(L.qkv, s.mixed.data(), n, s.qkv.data(), C, n_tok);
    gemm_i8(L.gate, s.mixed.data(), n, s.z.data(), inner, n_tok);
    gemm_bf16(L.alpha, s.mixed.data(), n, s.alpha.data(), hv, n_tok);
    gemm_bf16(L.beta, s.mixed.data(), n, s.beta.data(), hv, n_tok);
    float* state = st_->gdn[static_cast<size_t>(L.slot)].data();
    float* hist = st_->conv[static_cast<size_t>(L.slot)].data();
    for (int t = 0; t < n_tok; ++t) {
        const float* x = s.qkv.data() + static_cast<size_t>(t) * C;
        float* h = s.conv_out.data();
        // Causal 4-tap conv1d + SiLU; the history keeps the raw inputs.
        pool_->parallel_for(C, 1024, [&](int64_t b, int64_t e, int) {
            for (int64_t ch = b; ch < e; ++ch) {
                float* hp = hist + ch * 3;
                const float* w4 = L.conv1d + ch * 4;
                const float v = std::fma(hp[0], w4[0], std::fma(hp[1], w4[1], std::fma(hp[2], w4[2], x[ch] * w4[3])));
                h[ch] = silu(v);
                hp[0] = hp[1];
                hp[1] = hp[2];
                hp[2] = x[ch];
            }
        });
        for (int hh = 0; hh < hv; ++hh) {
            const float v = s.alpha[static_cast<size_t>(t) * hv + hh] + L.dt_bias[hh];
            const float sp = v > 20.0f ? v : std::log(1.0f + std::exp(v));
            s.decay[static_cast<size_t>(hh)] = std::exp(sp * L.ssm_a[hh]);
            s.beta_act[static_cast<size_t>(hh)] = sigmoid(s.beta[static_cast<size_t>(t) * hv + hh]);
        }
        const float* z = s.z.data() + static_cast<size_t>(t) * inner;
        float* y = s.y.data() + static_cast<size_t>(t) * inner;
        pool_->parallel_for(hv, 1, [&](int64_t b, int64_t e, int) {
            for (int64_t hh = b; hh < e; ++hh) {
                gdn_head_step(state, static_cast<int>(hh), c.ssm_k_heads, hv, S, h, s.decay[static_cast<size_t>(hh)],
                              s.beta_act[static_cast<size_t>(hh)], z, L.ssm_norm, c.rms_eps, y);
            }
        });
    }
    gemm_i8(L.ssm_out, s.y.data(), inner, s.bo.data(), n, n_tok);
}

// Indexer key of position `pos`: blocks of idx_block raw keys (rounded through
// fp16) are mean-pooled, RMS-normed, scaled by gamma and rotated to the block
// start. Position 0 also fills the placeholder key of the block being built.
static void indexer_append(const Qwen4Config& c, float* tail, float* dead, float* pooled, const float* raw,
                           const float* gamma, const float* cos_tab, const float* sin_tab, int pos) {
    const int D = c.idx_dim, B = c.idx_block, half = c.rope_dim / 2;
    const int slot = pos % B;
    std::vector<float> incoming(static_cast<size_t>(D)), vals(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) incoming[static_cast<size_t>(d)] = fp16_to_fp32(fp32_to_fp16(raw[d]));
    if (slot < B - 1) std::copy(incoming.begin(), incoming.end(), tail + static_cast<size_t>(slot) * D);
    if (pos != 0 && slot != B - 1) return;
    for (int d = 0; d < D; ++d) {
        float sum = pos == 0 ? incoming[static_cast<size_t>(d)] : tail[d];
        for (int j = 1; j < B; ++j) sum += (pos == 0 || j == B - 1) ? incoming[static_cast<size_t>(d)] : tail[static_cast<size_t>(j) * D + d];
        vals[static_cast<size_t>(d)] = sum * (1.0f / static_cast<float>(B));
    }
    const float scale = 1.0f / std::sqrt(sum_squares(vals.data(), D) / static_cast<float>(D) + c.rms_eps);
    for (int d = 0; d < D; ++d) vals[static_cast<size_t>(d)] = scale * vals[static_cast<size_t>(d)] * gamma[d];
    const int b = pos / B;
    const int rope_pos = pos == 0 ? 0 : B * b;
    float* dst = pooled + static_cast<size_t>(b) * D;
    for (int d = 0; d < D; ++d) dst[d] = vals[static_cast<size_t>(d)];
    rope(dst, cos_tab + static_cast<size_t>(rope_pos) * half, sin_tab + static_cast<size_t>(rope_pos) * half, half);
    if (pos == 0) {
        std::copy(dst, dst + D, dead);
    } else {
        std::copy(dead, dead + D, pooled + static_cast<size_t>(b + 1) * D);
    }
}

// The cells (ascending) the query at `pos` attends once the context exceeds
// the indexer width: whole blocks by score (sum over indexer heads of
// relu(q . key)), ties to the lower block, the block being built always first
// (+1e9), the last block cut to fill the width exactly.
void Qwen4Engine::select_cells(int qi, const float* q_idx, int pos, std::vector<int32_t>& cells) const {
    const Qwen4Config& c = cfg_;
    const int n_kv = pos + 1, B = c.idx_block, D = c.idx_dim, width = c.idx_width();
    const int n_bid = n_kv / B;
    const float* pooled = st_->idx_pooled[static_cast<size_t>(qi)].data();
    const float* dead = st_->idx_dead[static_cast<size_t>(qi)].data();
    struct Block {
        uint32_t key;
        int32_t id;
    };
    std::vector<Block> blocks;
    blocks.reserve(static_cast<size_t>(n_bid) + 1);
    for (int b = 0; b <= n_bid; ++b) {
        const int cnt = b < n_bid ? B : n_kv - n_bid * B;
        if (cnt == 0) continue;
        const float* key = b == n_bid ? dead : pooled + static_cast<size_t>(b) * D;
        float score = 0.0f;
        for (int h = 0; h < c.idx_n_head; ++h) {
            const float d = dot(key, q_idx + static_cast<size_t>(h) * D, D);
            score += d > 0.0f ? d : 0.0f;
        }
        if (b == n_bid) score += 1e9f;
        blocks.push_back({order_key(score), b});
    }
    std::sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) { return a.key != b.key ? a.key > b.key : a.id < b.id; });
    std::vector<int> take(static_cast<size_t>(n_bid) + 1, 0);
    int left = width;
    for (const Block& blk : blocks) {
        if (left == 0) break;
        const int cnt = blk.id < n_bid ? B : n_kv - n_bid * B;
        take[static_cast<size_t>(blk.id)] = std::min(cnt, left);
        left -= take[static_cast<size_t>(blk.id)];
    }
    cells.clear();
    for (int b = 0; b <= n_bid; ++b) {
        for (int j = 0; j < take[static_cast<size_t>(b)]; ++j) cells.push_back(b * B + j);
    }
}

void Qwen4Engine::attention_layer(int layer, int n_tok, int pos0) {
    const Qwen4Config& c = cfg_;
    const Weights::Layer& L = w_->layers[static_cast<size_t>(layer)];
    Scratch& s = *sc_;
    const int n = c.n_embd, hdim = c.head_dim, qd = c.q_dim(), kvd = c.kv_dim(), D = c.idx_dim, half = c.rope_dim / 2;
    const int qi = L.slot;
    gemm_bf16(L.idx_k, s.mixed.data(), n, s.idx_raw.data(), D, n_tok);
    gemm_bf16(L.idx_q, s.mixed.data(), n, s.idx_q.data(), c.idx_n_head * D, n_tok);
    gemm_i8(L.wq, s.mixed.data(), n, s.qfull.data(), 2 * qd, n_tok);
    gemm_i8(L.wk, s.mixed.data(), n, s.kcur.data(), kvd, n_tok);
    gemm_i8(L.wv, s.mixed.data(), n, s.vcur.data(), kvd, n_tok);

    uint16_t* kc = reinterpret_cast<uint16_t*>(st_->k[static_cast<size_t>(qi)].data());
    uint16_t* vc = reinterpret_cast<uint16_t*>(st_->v[static_cast<size_t>(qi)].data());
    for (int t = 0; t < n_tok; ++t) {
        const int pos = pos0 + t;
        const float* cs = st_->rope_cos.data() + static_cast<size_t>(pos) * half;
        const float* sn = st_->rope_sin.data() + static_cast<size_t>(pos) * half;
        indexer_append(c, st_->idx_tail[static_cast<size_t>(qi)].data(), st_->idx_dead[static_cast<size_t>(qi)].data(),
                       st_->idx_pooled[static_cast<size_t>(qi)].data(), s.idx_raw.data() + static_cast<size_t>(t) * D,
                       L.idx_k_norm, st_->rope_cos.data(), st_->rope_sin.data(), pos);
        const float* qf = s.qfull.data() + static_cast<size_t>(t) * 2 * qd;
        float* q = s.q.data() + static_cast<size_t>(t) * qd;
        float* g = s.gate.data() + static_cast<size_t>(t) * qd;
        for (int h = 0; h < c.n_head; ++h) {
            std::copy(qf + static_cast<size_t>(h) * 2 * hdim, qf + static_cast<size_t>(h) * 2 * hdim + hdim, q + static_cast<size_t>(h) * hdim);
            std::copy(qf + static_cast<size_t>(h) * 2 * hdim + hdim, qf + static_cast<size_t>(h + 1) * 2 * hdim, g + static_cast<size_t>(h) * hdim);
            rms_norm(q + static_cast<size_t>(h) * hdim, L.q_norm, q + static_cast<size_t>(h) * hdim, hdim, c.rms_eps);
            rope(q + static_cast<size_t>(h) * hdim, cs, sn, half);
        }
        float* k = s.kcur.data() + static_cast<size_t>(t) * kvd;
        const float* v = s.vcur.data() + static_cast<size_t>(t) * kvd;
        for (int h = 0; h < c.n_head_kv; ++h) {
            rms_norm(k + static_cast<size_t>(h) * hdim, L.k_norm, k + static_cast<size_t>(h) * hdim, hdim, c.rms_eps);
            rope(k + static_cast<size_t>(h) * hdim, cs, sn, half);
        }
        float* iq = s.idx_q.data() + static_cast<size_t>(t) * c.idx_n_head * D;
        for (int h = 0; h < c.idx_n_head; ++h) {
            rms_norm(iq + static_cast<size_t>(h) * D, L.idx_q_norm, iq + static_cast<size_t>(h) * D, D, c.rms_eps);
            rope(iq + static_cast<size_t>(h) * D, cs, sn, half);
        }
        for (int i = 0; i < kvd; ++i) {
            kc[static_cast<size_t>(pos) * kvd + i] = fp32_to_fp16(k[i]);
            vc[static_cast<size_t>(pos) * kvd + i] = fp32_to_fp16(v[i]);
        }
    }

    const int width = c.idx_width();
    pool_->parallel_for(n_tok, 1, [&](int64_t b, int64_t e, int) {
        for (int64_t t = b; t < e; ++t) {
            const int pos = pos0 + static_cast<int>(t);
            if (pos + 1 > width) {
                select_cells(qi, s.idx_q.data() + static_cast<size_t>(t) * c.idx_n_head * D, pos, s.cells[static_cast<size_t>(t)]);
            }
        }
    });

    const float scale = 1.0f / std::sqrt(static_cast<float>(hdim));
    const int group = c.n_head / c.n_head_kv;
    pool_->parallel_for(static_cast<int64_t>(n_tok) * c.n_head, 1, [&](int64_t b, int64_t e, int thread) {
        float* scores = s.scores.data() + static_cast<size_t>(thread) * n_ctx_;
        for (int64_t i = b; i < e; ++i) {
            const int t = static_cast<int>(i / c.n_head), h = static_cast<int>(i % c.n_head);
            const int pos = pos0 + t;
            const bool sparse = pos + 1 > width;
            const std::vector<int32_t>& cells = s.cells[static_cast<size_t>(t)];
            const int count = sparse ? static_cast<int>(cells.size()) : pos + 1;
            const size_t head_off = static_cast<size_t>(h / group) * hdim;
            const float* q = s.q.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hdim;
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < count; ++j) {
                const size_t cell = static_cast<size_t>(sparse ? cells[static_cast<size_t>(j)] : j);
                scores[j] = dot_f16(kc + cell * kvd + head_off, q, hdim) * scale;
                mx = std::max(mx, scores[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < count; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                sum += scores[j];
            }
            float* o = s.attn.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hdim;
            std::fill(o, o + hdim, 0.0f);
            for (int j = 0; j < count; ++j) {
                const size_t cell = static_cast<size_t>(sparse ? cells[static_cast<size_t>(j)] : j);
                axpy_f16(scores[j], vc + cell * kvd + head_off, o, hdim);
            }
            const float* g = s.gate.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hdim;
            for (int d = 0; d < hdim; ++d) o[d] = (sum > 0.0f ? o[d] / sum : 0.0f) * sigmoid(g[d]);
        }
    });
    gemm_i8(L.wo, s.attn.data(), qd, s.bo.data(), n, n_tok);
}

void Qwen4Engine::moe_layer(int layer, int n_tok) {
    const Qwen4Config& c = cfg_;
    const Weights::Layer& L = w_->layers[static_cast<size_t>(layer)];
    Scratch& s = *sc_;
    const int n = c.n_embd, nf = c.n_ff, nfs = c.n_ff_shexp, k = c.n_expert_used, hc = c.hc, hd = c.hc_dim();
    hc_read(L.hc_ffn, s.r.data(), n_tok, s.mixed.data(), s.inj2.data());
    gemm_bf16(L.router, s.mixed.data(), n, s.router.data(), c.n_expert, n_tok);
    gemm_i8(L.sh_gate, s.mixed.data(), n, s.sh_gate.data(), nfs, n_tok);
    gemm_i8(L.sh_up, s.mixed.data(), n, s.sh_up.data(), nfs, n_tok);
    gemm_bf16(L.shexp_gate, s.mixed.data(), n, s.sh_scalar.data(), 1, n_tok);
    for (int t = 0; t < n_tok; ++t) {
        moe_route(s.router.data() + static_cast<size_t>(t) * c.n_expert, c.n_expert, k, c.norm_topk,
                  s.top_ids.data() + static_cast<size_t>(t) * k, s.top_w.data() + static_cast<size_t>(t) * k);
    }
    for (int i = 0; i < n_tok * nfs; ++i) {
        const float g = s.sh_gate[static_cast<size_t>(i)];
        s.sh_gate[static_cast<size_t>(i)] = (g * sigmoid(g)) * s.sh_up[static_cast<size_t>(i)];
    }
    gemm_i8(L.sh_down, s.sh_gate.data(), nfs, s.sh_out.data(), n, n_tok);

    // Routed experts, grouped by expert: each blob is pinned once per chunk.
    const int n_slots = n_tok * k;
    std::vector<int32_t> unique;
    // Empties the per-expert slot lists however the layer ends: an expert read
    // that throws must not leave stale slots for the next call.
    struct ClearLists {
        std::vector<std::vector<int32_t>>& by_expert;
        const std::vector<int32_t>& ids;
        ~ClearLists() {
            for (const int32_t e : ids) by_expert[static_cast<size_t>(e)].clear();
        }
    } clear_lists{s.by_expert, unique};
    for (int sl = 0; sl < n_slots; ++sl) {
        const int32_t e = s.top_ids[static_cast<size_t>(sl)];
        std::vector<int32_t>& list = s.by_expert[static_cast<size_t>(e)];
        if (list.empty()) unique.push_back(e);
        list.push_back(sl);
    }
    std::sort(unique.begin(), unique.end());
    const int group = std::max(1, std::min(static_cast<int>(unique.size()), static_cast<int>(cache_->capacity() / 2)));
    const size_t blob0 = static_cast<size_t>(layer) * c.n_expert;
    std::vector<const uint8_t*> blobs(unique.size(), nullptr);
    struct Release {
        ExpertCache& cache;
        int layer;
        const std::vector<int32_t>& ids;
        std::vector<const uint8_t*>& blobs;
        ~Release() {
            for (size_t i = 0; i < ids.size(); ++i) {
                if (blobs[i] != nullptr) cache.release(static_cast<uint32_t>(layer), static_cast<uint32_t>(ids[i]));
            }
        }
    } release{*cache_, layer, unique, blobs};
    struct Rows {
        const uint8_t* w;
        int n_in;
        int rate;
        int r0, r1;
        int n_acts;
        const StqAct* acts[kStqMaxBatch];
        float* ys[kStqMaxBatch];
    };
    std::vector<Rows> tasks;
    std::vector<std::pair<int, int>> slot_list;  // (unique index, slot)
    const int gu_rows = std::min(nf, 64), dn_rows = std::min(n, 128);

    for (int g0 = 0; g0 < static_cast<int>(unique.size()); g0 += group) {
        const int g1 = std::min(static_cast<int>(unique.size()), g0 + group);
        parallel_each(*pool_, g1 - g0, [&](int i) {
            blobs[static_cast<size_t>(g0 + i)] = cache_->acquire(static_cast<uint32_t>(layer), static_cast<uint32_t>(unique[static_cast<size_t>(g0 + i)]));
        });
        slot_list.clear();
        for (int u = g0; u < g1; ++u) {
            for (const int32_t sl : s.by_expert[static_cast<size_t>(unique[static_cast<size_t>(u)])]) slot_list.emplace_back(u, sl);
        }
        const auto geom = [&](int u) -> const Weights::Expert& { return w_->experts[blob0 + static_cast<size_t>(unique[static_cast<size_t>(u)])]; };
        const auto vecs = [&](int u) {
            return reinterpret_cast<const uint16_t*>(blobs[static_cast<size_t>(u)] + geom(u).vec_off);
        };

        // x_prep = H(suh * x) for gate and up.
        pool_->parallel_for(static_cast<int64_t>(slot_list.size()), 1, [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; ++i) {
                const auto [u, sl] = slot_list[static_cast<size_t>(i)];
                const uint16_t* v = vecs(u);
                const float* x = s.mixed.data() + static_cast<size_t>(sl / k) * n;
                stq_prep(x, v, n, s.act_g[static_cast<size_t>(sl)]);
                stq_prep(x, v + n + nf, n, s.act_u[static_cast<size_t>(sl)]);
            }
        });
        // inner GEMVs of gate and up, up to kStqMaxBatch slots per weight decode.
        tasks.clear();
        for (int u = g0; u < g1; ++u) {
            const Weights::Expert& ge = geom(u);
            const std::vector<int32_t>& list = s.by_expert[static_cast<size_t>(unique[static_cast<size_t>(u)])];
            for (size_t b0 = 0; b0 < list.size(); b0 += kStqMaxBatch) {
                const int m = static_cast<int>(std::min<size_t>(kStqMaxBatch, list.size() - b0));
                for (int which = 0; which < 2; ++which) {
                    for (int r0 = 0; r0 < nf; r0 += gu_rows) {
                        Rows task{};
                        task.w = blobs[static_cast<size_t>(u)] + (which == 0 ? 0 : ge.up_off);
                        task.n_in = n;
                        task.rate = which == 0 ? ge.gate_rate : ge.up_rate;
                        task.r0 = r0;
                        task.r1 = std::min(nf, r0 + gu_rows);
                        task.n_acts = m;
                        for (int j = 0; j < m; ++j) {
                            const size_t sl = static_cast<size_t>(list[b0 + static_cast<size_t>(j)]);
                            task.acts[j] = which == 0 ? &s.act_g[sl] : &s.act_u[sl];
                            task.ys[j] = (which == 0 ? s.y_g.data() : s.y_u.data()) + sl * nf;
                        }
                        tasks.push_back(task);
                    }
                }
            }
        }
        const auto run_tasks = [&] {
            pool_->parallel_for(static_cast<int64_t>(tasks.size()), 1, [&](int64_t b, int64_t e, int) {
                for (int64_t i = b; i < e; ++i) {
                    const Rows& r = tasks[static_cast<size_t>(i)];
                    stq_pair1_rows_batch(r.w, r.n_in, r.rate, r.acts, r.n_acts, r.ys, r.r0, r.r1);
                }
            });
        };
        run_tasks();
        // g = H(y_g) svh_g, u = H(y_u) svh_u, h = silu(g) u, then H(suh_d * h).
        pool_->parallel_for(static_cast<int64_t>(slot_list.size()), 1, [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; ++i) {
                const auto [u, sl] = slot_list[static_cast<size_t>(i)];
                const uint16_t* v = vecs(u);
                float* yg = s.y_g.data() + static_cast<size_t>(sl) * nf;
                float* yu = s.y_u.data() + static_cast<size_t>(sl) * nf;
                stq_fwht128(yg, v + n, yg, nf, false);
                stq_fwht128(yu, v + 2 * n + nf, yu, nf, false);
                for (int j = 0; j < nf; ++j) yg[j] = silu(yg[j]) * yu[j];
                stq_prep(yg, v + 2 * n + 2 * nf, nf, s.act_d[static_cast<size_t>(sl)]);
            }
        });
        tasks.clear();
        for (int u = g0; u < g1; ++u) {
            const Weights::Expert& ge = geom(u);
            const std::vector<int32_t>& list = s.by_expert[static_cast<size_t>(unique[static_cast<size_t>(u)])];
            for (size_t b0 = 0; b0 < list.size(); b0 += kStqMaxBatch) {
                const int m = static_cast<int>(std::min<size_t>(kStqMaxBatch, list.size() - b0));
                for (int r0 = 0; r0 < n; r0 += dn_rows) {
                    Rows task{};
                    task.w = blobs[static_cast<size_t>(u)] + ge.down_off;
                    task.n_in = nf;
                    task.rate = ge.down_rate;
                    task.r0 = r0;
                    task.r1 = std::min(n, r0 + dn_rows);
                    task.n_acts = m;
                    for (int j = 0; j < m; ++j) {
                        const size_t sl = static_cast<size_t>(list[b0 + static_cast<size_t>(j)]);
                        task.acts[j] = &s.act_d[sl];
                        task.ys[j] = s.part.data() + sl * n;
                    }
                    tasks.push_back(task);
                }
            }
        }
        run_tasks();
        // part = H(d_inner) svh_d.
        pool_->parallel_for(static_cast<int64_t>(slot_list.size()), 1, [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; ++i) {
                const auto [u, sl] = slot_list[static_cast<size_t>(i)];
                float* p = s.part.data() + static_cast<size_t>(sl) * n;
                stq_fwht128(p, vecs(u) + 2 * n + 3 * nf, p, n, false);
            }
        });
        for (int u = g0; u < g1; ++u) {
            cache_->release(static_cast<uint32_t>(layer), static_cast<uint32_t>(unique[static_cast<size_t>(u)]));
            blobs[static_cast<size_t>(u)] = nullptr;
        }
    }

    // bo = sum_k w_k part_k + sigmoid(shared gate) shared; R += bo * 2 sigmoid(inj / hc).
    pool_->parallel_for(n_tok, 1, [&](int64_t b, int64_t e, int) {
        for (int64_t t = b; t < e; ++t) {
            const float sg = sigmoid(s.sh_scalar[static_cast<size_t>(t)]);
            float g[64];
            for (int ch = 0; ch < hc; ++ch) {
                g[ch] = 2.0f / (1.0f + std::exp(-s.inj2[static_cast<size_t>(t) * hc + ch] * (1.0f / static_cast<float>(hc))));
            }
            const float* w = s.top_w.data() + t * k;
            float* r = s.r.data() + t * hd;
            const float* sh = s.sh_out.data() + t * n;
            for (int d = 0; d < n; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < k; ++j) acc = std::fma(w[j], s.part[(static_cast<size_t>(t) * k + j) * n + d], acc);
                const float bo = std::fma(sh[d], sg, acc);
                for (int ch = 0; ch < hc; ++ch) r[static_cast<size_t>(ch) * n + d] += bo * g[ch];
            }
        }
    });
}

}  // namespace fenrir::basalt
