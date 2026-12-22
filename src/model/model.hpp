// Transformer model description: hyper-parameters, weight tensors and the
// tokenizer of a Llama / Qwen2 family GGUF file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model/gguf.hpp"
#include "model/tokenizer.hpp"

namespace fenrir {

enum class Arch { Llama, Qwen2 };

// Normal: rotate adjacent pairs (x[2i], x[2i+1]) as GGUF stores Llama Q/K.
// Neox:   rotate (x[i], x[i + n_rot/2]) as Qwen2 expects.
enum class RopeStyle { Normal, Neox };

struct ModelConfig {
    Arch arch = Arch::Llama;
    std::string arch_name;
    std::string name;
    int n_vocab = 0;
    int n_embd = 0;
    int n_layer = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_rot = 0;
    int n_ctx_train = 0;
    float rms_eps = 1e-5f;
    float rope_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    RopeStyle rope_style = RopeStyle::Normal;
    bool tied_embeddings = false;

    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
};

struct LayerWeights {
    const GgufTensor* attn_norm = nullptr;
    const GgufTensor* wq = nullptr;
    const GgufTensor* wk = nullptr;
    const GgufTensor* wv = nullptr;
    const GgufTensor* wo = nullptr;
    const GgufTensor* bq = nullptr;  // optional biases (Qwen2 has q/k/v biases)
    const GgufTensor* bk = nullptr;
    const GgufTensor* bv = nullptr;
    const GgufTensor* bo = nullptr;
    const GgufTensor* ffn_norm = nullptr;
    const GgufTensor* w_gate = nullptr;
    const GgufTensor* w_up = nullptr;
    const GgufTensor* w_down = nullptr;
};

class Model {
public:
    // Maps the GGUF file and validates every tensor the forward pass needs.
    static std::unique_ptr<Model> load(const std::string& path);

    const GgufFile& gguf() const { return *gguf_; }
    const ModelConfig& config() const { return config_; }
    const Tokenizer& tokenizer() const { return tokenizer_; }
    const GgufTensor& token_embd() const { return *token_embd_; }
    const GgufTensor& output_norm() const { return *output_norm_; }
    // The output projection; the token embedding itself when embeddings are tied.
    const GgufTensor& output() const { return *output_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }

    // Dequantizes the embedding rows of `tokens` into out[n][n_embd].
    void embed(const int32_t* tokens, int n, float* out) const;

    // RoPE rotation table for positions [0, n_ctx): entry (pos, i) holds
    // cos and sin of the angle of pair i at out[(pos * n_rot/2 + i) * 2 + {0,1}].
    // Includes Llama 3 frequency factors and linear scaling.
    std::vector<float> rope_table(int n_ctx) const;

    // Bytes of GGUF weight data one decode step reads: all layer matrices
    // plus the output projection.
    size_t decode_bytes() const;

    // One-line summary, e.g. "llama 30L d576 ff1536 h9/3 vocab 49152 (86.9 MiB)".
    std::string summary() const;

private:
    Model() = default;
    void load_config();
    void load_tensors();

    std::unique_ptr<GgufFile> gguf_;
    ModelConfig config_;
    Tokenizer tokenizer_;
    const GgufTensor* token_embd_ = nullptr;
    const GgufTensor* output_norm_ = nullptr;
    const GgufTensor* output_ = nullptr;
    const GgufTensor* rope_freqs_ = nullptr;
    std::vector<LayerWeights> layers_;
};

}  // namespace fenrir
