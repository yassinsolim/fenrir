// The Qwen4-35B-A3B engine for .basalt packs (format v2/v3, one file) on CPU.
//
// Per token: the Q8_0 token embedding row is read from the pack, broadcast to
// the four hyper-connection streams, and run through 40 layers (30 Gated
// DeltaNet, 10 query-sparse attention), each followed by a 256-expert top-8
// MoE whose routed experts are STQ-PAIR1 blobs streamed through a bounded LRU
// cache. Layer 1 adds the per-layer n-gram embedding (16 IQ4_NL rows of an
// 11.5 GiB table, read from storage on a worker thread while layer 0 runs).
// The math follows the reference Metal engine: INT8 dense projections with
// fp32 activations, FP8 E4M3 hyper-connection mixes, BF16 routers, exact
// fp16 STQ-PAIR1 weights with 15-bit activations, fp16 KV cache.
//
// Resident: the dense, dense_i8, hc_fp8 and head_i8 sections (~2.4 GiB for
// Qwen4-35B-A3B), the recurrent states and KV cache, and the expert cache.
// Prompts run in chunks of up to max_batch() tokens: each dense weight is read
// once per chunk and each routed expert once per chunk and layer.
//
// The recurrent state cannot be rewound. forward() at a position before the
// last one processed replays the remembered tokens up to that position from a
// cleared state (unless the request repeats the last tokens, whose logits are
// kept), so callers may treat the engine like any KV-cache backend.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "basalt/basalt_file.hpp"
#include "basalt/cache_stats.hpp"
#include "engine/backend.hpp"
#include "model/tokenizer.hpp"

namespace fenrir {
class ThreadPool;
}

namespace fenrir::basalt {

class ExpertCache;

inline constexpr int kPleRows = 16;  // 8 hash heads for each of the 2-gram and 3-gram contexts

struct Qwen4Config {
    int n_layer = 0;
    int n_embd = 0;
    int n_vocab = 0;
    int n_ctx_train = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff = 0;        // routed expert hidden size
    int n_ff_shexp = 0;  // shared expert hidden size
    bool norm_topk = true;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int attn_interval = 4;  // layer l is attention when l % attn_interval == attn_interval - 1
    int idx_n_head = 0;     // attention indexer
    int idx_dim = 0;
    int idx_top_k = 0;
    int idx_block = 4;
    int hc = 0;     // hyper-connection streams
    int hc_lr = 0;  // hyper-connection low rank
    int rope_dim = 0;
    float rope_theta = 0.0f;
    float rms_eps = 1e-6f;
    int ssm_state = 0;  // Gated DeltaNet head size S
    int ssm_k_heads = 0;
    int ssm_v_heads = 0;
    int ple_layer = 1;
    int ple_dim = 0;
    int32_t ple_eos = -1;
    uint64_t ple_mult[3] = {};
    uint64_t ple_vocab[kPleRows] = {};
    uint64_t ple_offset[kPleRows] = {};

    bool is_attention(int layer) const { return layer % attn_interval == attn_interval - 1; }
    int hc_dim() const { return hc * n_embd; }
    int conv_dim() const { return (2 * ssm_k_heads + ssm_v_heads) * ssm_state; }
    int ssm_inner() const { return ssm_v_heads * ssm_state; }
    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
    // Cells one query attends once the context outgrows it (2051 for Qwen4).
    int idx_width() const { return idx_top_k + idx_block - 1; }

    // Reads the qwen4exp hyper-parameters of meta.gguf_kv; throws
    // std::runtime_error for other architectures or unsupported settings.
    static Qwen4Config from_file(const BasaltFile& file);
};

// Rows of the per-layer n-gram table for `token` after prev1 (the previous
// token) and prev0 (the one before): rows [0, 8) hash the 2-gram, [8, 16) the
// 3-gram. A missing (negative) or ple_eos predecessor cuts the context, and
// the cut slots read as ple_eos.
void compute_ple_rows(int32_t token, int32_t prev0, int32_t prev1, const Qwen4Config& cfg, uint32_t rows[kPleRows]);

// MoE routing: softmax over `logits`, the k largest probabilities (ties to the
// lower expert id) and, with `normalize`, those k rescaled to sum to 1.
void moe_route(const float* logits, int n_expert, int k, bool normalize, int32_t* ids, float* weights);

// One Gated DeltaNet decode step of value head h: `conv` holds the conv1d +
// SiLU outputs [q: h_k*S | k: h_k*S | v: h_v*S], the state is [S][h_v][S]
// (key index, head, value index) and is updated in place, and y[h*S .. h*S+S)
// receives rms_norm(S_new^T q / sqrt(S)) * gamma * sigmoid(z).
void gdn_head_step(float* state, int h, int h_k, int h_v, int S, const float* conv, float decay, float beta,
                   const float* z, const float* gamma, float eps, float* y);

class Qwen4Engine final : public Backend {
public:
    // Loads the pack. The memory check fails closed on Linux/Android, with
    // options.expert_cache_bytes == 0 sizing the expert cache from the free
    // memory left after the resident weights and state.
    Qwen4Engine(const std::string& path, const BackendOptions& options);
    ~Qwen4Engine() override;

    BackendKind kind() const override { return BackendKind::Cpu; }
    std::string description() const override;
    void forward(const int32_t* tokens, int n, int pos, float* logits) override;
    int32_t forward_argmax(const int32_t* tokens, int n, int pos) override;
    void forward_all(const int32_t* tokens, int n, int pos, float* logits) override;
    size_t decode_bytes() const override;
    size_t memory_bytes() const override;
    std::optional<CacheStats> expert_cache_stats() const override;

    const Qwen4Config& config() const { return cfg_; }
    const Tokenizer& tokenizer() const { return tokenizer_; }
    // One-line model summary.
    std::string summary() const;
    uint64_t file_bytes() const;
    // Positions in the recurrent state and KV cache.
    int n_past() const { return static_cast<int>(history_.size()); }
    // Clears the recurrent state and the KV cache.
    void reset_state();
    void reset_cache_stats();

    // Weight views (defined with the engine).
    struct I8Mat;
    struct Fp8Mat;
    struct Bf16Mat;
    struct HcWeights;

private:
    struct Weights;
    struct State;
    struct Scratch;
    class PleReader;
    enum class Logits { None, Last, All };

    void evaluate(const int32_t* tokens, int n, int pos, Logits mode, float* out);
    void run_chunk(const int32_t* tokens, int n_tok, Logits mode, float* out);
    void run_ple(int n_tok);
    // mixed[t] = mean over streams of RMSNorm(R[t]) * sigmoid(up(silu(down(.) / hc)));
    // inj[t] = inject(RMSNorm(R[t])) when non-null.
    void hc_read(const HcWeights& w, const float* r, int n_tok, float* mixed, float* inj);
    void hc_write(const float* bo, const float* inj, int n_tok);
    void gdn_layer(int layer, int n_tok);
    void attention_layer(int layer, int n_tok, int pos0);
    void moe_layer(int layer, int n_tok);
    void select_cells(int qi, const float* q_idx, int pos, std::vector<int32_t>& cells) const;
    void gemm_i8(const I8Mat& m, const float* x, int ldx, float* y, int ldy, int n_tok);
    void gemm_fp8(const Fp8Mat& m, const float* x, int ldx, float* y, int ldy, int n_tok);
    void gemm_bf16(const Bf16Mat& m, const float* x, int ldx, float* y, int ldy, int n_tok);
    int grain(int rows) const;

    std::unique_ptr<BasaltFile> file_;
    std::unique_ptr<FileReader> reader_;
    Qwen4Config cfg_;
    Tokenizer tokenizer_;
    std::unique_ptr<ThreadPool> pool_;
    std::unique_ptr<Weights> w_;
    std::unique_ptr<State> st_;
    std::unique_ptr<Scratch> sc_;
    std::unique_ptr<ExpertCache> cache_;
    std::unique_ptr<PleReader> ple_;
    std::vector<int32_t> history_;  // tokens in the state, by position
    std::vector<float> last_logits_;
    bool last_logits_valid_ = false;
    bool state_clean_ = true;  // no position has run since the last reset
    uint64_t resident_bytes_ = 0;
};

}  // namespace fenrir::basalt
