#include "model/model.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "common/log.hpp"

namespace fenrir {
namespace {

std::string shape_string(const GgufTensor& t) {
    std::string s = "[";
    for (uint32_t d = 0; d < t.n_dims; ++d) {
        if (d > 0) s += ", ";
        s += std::to_string(t.ne[d]);
    }
    return s + "]";
}

std::string basename_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = base.rfind(".gguf");
    if (dot != std::string::npos && dot + 5 == base.size()) base.resize(dot);
    return base;
}

}  // namespace

std::unique_ptr<Model> Model::load(const std::string& path) {
    std::unique_ptr<Model> model(new Model());
    model->gguf_ = GgufFile::open(path);
    model->load_config();
    model->tokenizer_ = Tokenizer::from_gguf(*model->gguf_);
    model->load_tensors();
    return model;
}

void Model::load_config() {
    const GgufFile& g = *gguf_;
    ModelConfig& c = config_;
    const auto arch = g.get_string("general.architecture");
    if (!arch) throw std::runtime_error(g.path() + ": general.architecture is missing");
    c.arch_name = std::string(*arch);
    if (c.arch_name == "llama") {
        c.arch = Arch::Llama;
        c.rope_style = RopeStyle::Normal;
    } else if (c.arch_name == "qwen2") {
        c.arch = Arch::Qwen2;
        c.rope_style = RopeStyle::Neox;
    } else if (c.arch_name == "muse-glimmer") {
        c.arch = Arch::MuseGlimmer;
        c.rope_style = RopeStyle::Normal;
    } else {
        throw std::runtime_error("unsupported architecture '" + c.arch_name + "' (supported: llama, qwen2, muse-glimmer)");
    }
    c.name = std::string(g.get_string("general.name").value_or(""));
    if (c.name.empty()) c.name = basename_of(g.path());

    const std::string p = c.arch_name + ".";
    const auto required = [&](const char* key) -> int {
        const auto v = g.get_int(p + key);
        if (!v || *v <= 0 || *v > (1 << 30)) throw std::runtime_error("missing or invalid metadata " + p + key);
        return static_cast<int>(*v);
    };
    c.n_embd = required("embedding_length");
    c.n_layer = required("block_count");
    c.n_ff = required("feed_forward_length");
    c.n_head = required("attention.head_count");
    if (g.has_key(p + "attention.head_count_kv") && !g.get_int(p + "attention.head_count_kv")) {
        throw std::runtime_error("per-layer attention.head_count_kv is not supported");
    }
    c.n_head_kv = static_cast<int>(g.get_int(p + "attention.head_count_kv").value_or(c.n_head));
    c.n_ctx_train = static_cast<int>(g.get_int(p + "context_length").value_or(4096));
    c.rms_eps = static_cast<float>(g.get_float(p + "attention.layer_norm_rms_epsilon").value_or(1e-5));
    c.rope_base = static_cast<float>(g.get_float(p + "rope.freq_base").value_or(10000.0));
    c.head_dim = static_cast<int>(g.get_int(p + "attention.key_length").value_or(c.n_embd / c.n_head));
    if (const auto vlen = g.get_int(p + "attention.value_length"); vlen && *vlen != c.head_dim) {
        throw std::runtime_error("attention.value_length != attention.key_length is not supported");
    }
    c.n_rot = static_cast<int>(g.get_int(p + "rope.dimension_count").value_or(c.head_dim));

    const std::string scaling = std::string(g.get_string(p + "rope.scaling.type").value_or("none"));
    if (scaling == "linear") {
        const double factor = g.get_float(p + "rope.scaling.factor").value_or(1.0);
        if (factor > 0.0) c.rope_freq_scale = static_cast<float>(1.0 / factor);
    } else if (scaling != "none") {
        log::warn("rope scaling '%s' is not supported; using unscaled RoPE (quality drops past the trained context)",
                  scaling.c_str());
    }
    if (const auto scale = g.get_float(p + "rope.scale_linear"); scale && *scale > 0.0) {
        c.rope_freq_scale = static_cast<float>(1.0 / *scale);
    }
    if (c.arch == Arch::MuseGlimmer) load_muse_glimmer_config();

    if (c.n_head_kv <= 0 || c.n_head % c.n_head_kv != 0) {
        throw std::runtime_error("head_count (" + std::to_string(c.n_head) + ") must be a multiple of head_count_kv (" +
                                 std::to_string(c.n_head_kv) + ")");
    }
    if (c.head_dim <= 0 || c.head_dim % 4 != 0 || c.head_dim > 256) {
        throw std::runtime_error("unsupported head dimension " + std::to_string(c.head_dim));
    }
    if (c.n_rot <= 0 || c.n_rot % 2 != 0 || c.n_rot > c.head_dim) {
        throw std::runtime_error("invalid rope.dimension_count " + std::to_string(c.n_rot));
    }
    for (const int dim : {c.n_embd, c.n_ff, c.q_dim()}) {
        if (dim % 32 != 0) throw std::runtime_error("model dimension " + std::to_string(dim) + " is not a multiple of 32");
    }
}

void Model::load_muse_glimmer_config() {
    const GgufFile& g = *gguf_;
    ModelConfig& c = config_;
    const std::string p = c.arch_name + ".";
    c.embed_norm = true;
    c.rope_swa_only = true;  // the full-attention layers carry no positional rotation
    const auto window = g.get_int(p + "attention.sliding_window");
    if (!window || *window <= 0 || *window > (1 << 30)) {
        throw std::runtime_error("missing or invalid metadata " + p + "attention.sliding_window");
    }
    c.n_swa = static_cast<int>(*window);

    // Per-layer flags, or a period n: layer i slides unless i % n == n - 1.
    const std::string pattern_key = p + "attention.sliding_window_pattern";
    c.swa_layers.assign(static_cast<size_t>(c.n_layer), 0);
    if (const std::vector<int32_t> flags = g.get_int_array(pattern_key); !flags.empty()) {
        if (flags.size() != static_cast<size_t>(c.n_layer)) {
            throw std::runtime_error(pattern_key + " has " + std::to_string(flags.size()) + " entries for " +
                                     std::to_string(c.n_layer) + " layers");
        }
        for (size_t i = 0; i < flags.size(); ++i) c.swa_layers[i] = flags[i] != 0 ? 1 : 0;
    } else {
        const int64_t period = g.get_int(pattern_key).value_or(4);
        if (period < 0) throw std::runtime_error("invalid metadata " + pattern_key);
        for (int il = 0; il < c.n_layer; ++il) {
            c.swa_layers[static_cast<size_t>(il)] = period == 0 || il % period < period - 1 ? 1 : 0;
        }
    }

    const auto scale = g.get_float(p + "logit_scale");
    if (!scale || !(*scale > 0.0) || !std::isfinite(*scale)) throw std::runtime_error("missing or invalid metadata " + p + "logit_scale");
    c.logit_scale = static_cast<float>(*scale);
    const double cap = g.get_float(p + "final_logit_softcapping").value_or(0.0);
    if (!(cap >= 0.0) || !std::isfinite(cap)) throw std::runtime_error("invalid metadata " + p + "final_logit_softcapping");
    c.final_logit_softcap = static_cast<float>(cap);
    // Only the sliding-window layers rotate, at their own base when given.
    if (const auto base = g.get_float(p + "rope.freq_base_swa"); base && *base > 0.0) c.rope_base = static_cast<float>(*base);
}

void Model::load_tensors() {
    const GgufFile& g = *gguf_;
    ModelConfig& c = config_;
    const auto get = [&](const std::string& name, bool required) -> const GgufTensor* {
        const GgufTensor* t = g.find_tensor(name);
        if (t == nullptr) {
            if (required) throw std::runtime_error("missing tensor " + name);
            return nullptr;
        }
        if (!t->supported()) {
            throw std::runtime_error("tensor " + name + " has type " + ggml_type_name(t->raw_type) +
                                     "; Fenrir supports F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, "
                                     "IQ3_XXS, IQ3_S and IQ2_S");
        }
        return t;
    };
    const auto matrix = [&](const std::string& name, int64_t cols, int64_t rows) {
        const GgufTensor* t = get(name, true);
        if (!t->is_matrix() || t->ne[0] != cols || (rows > 0 && t->ne[1] != rows)) {
            throw std::runtime_error("tensor " + name + " has shape " + shape_string(*t) + ", expected [" +
                                     std::to_string(cols) + ", " + std::to_string(rows) + "]");
        }
        return t;
    };
    const auto vector = [&](const std::string& name, int64_t n, bool required) -> const GgufTensor* {
        const GgufTensor* t = get(name, required);
        if (t == nullptr) return nullptr;
        if (t->n_elements() != n || t->type != GgmlType::F32) {
            throw std::runtime_error("tensor " + name + " must be F32 with " + std::to_string(n) + " elements (has " +
                                     ggml_type_name(t->raw_type) + " " + shape_string(*t) + ")");
        }
        return t;
    };

    token_embd_ = matrix("token_embd.weight", c.n_embd, -1);
    c.n_vocab = static_cast<int>(token_embd_->ne[1]);
    output_norm_ = vector("output_norm.weight", c.n_embd, true);
    if (g.find_tensor("output.weight") != nullptr) {
        output_ = matrix("output.weight", c.n_embd, c.n_vocab);
        c.tied_embeddings = false;
    } else {
        output_ = token_embd_;
        c.tied_embeddings = true;
    }
    rope_freqs_ = vector("rope_freqs.weight", c.n_rot / 2, false);
    if (tokenizer_.size() > c.n_vocab) {
        throw std::runtime_error("tokenizer has " + std::to_string(tokenizer_.size()) + " tokens but the embedding has " +
                                 std::to_string(c.n_vocab) + " rows");
    }

    const bool muse = c.arch == Arch::MuseGlimmer;
    layers_.resize(static_cast<size_t>(c.n_layer));
    for (int i = 0; i < c.n_layer; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        LayerWeights& l = layers_[static_cast<size_t>(i)];
        l.attn_norm = vector(b + "attn_norm.weight", c.n_embd, true);
        l.wq = matrix(b + "attn_q.weight", c.n_embd, c.q_dim());
        l.wk = matrix(b + "attn_k.weight", c.n_embd, c.kv_dim());
        l.wv = matrix(b + "attn_v.weight", c.n_embd, c.kv_dim());
        l.wo = matrix(b + "attn_output.weight", c.q_dim(), c.n_embd);
        l.bq = vector(b + "attn_q.bias", c.q_dim(), false);
        l.bk = vector(b + "attn_k.bias", c.kv_dim(), false);
        l.bv = vector(b + "attn_v.bias", c.kv_dim(), false);
        l.bo = vector(b + "attn_output.bias", c.n_embd, false);
        l.ffn_norm = vector(b + "ffn_norm.weight", c.n_embd, true);
        l.w_gate = matrix(b + "ffn_gate.weight", c.n_embd, c.n_ff);
        l.w_up = matrix(b + "ffn_up.weight", c.n_embd, c.n_ff);
        l.w_down = matrix(b + "ffn_down.weight", c.n_ff, c.n_embd);
        if (muse) {
            l.q_norm = vector(b + "attn_q_norm.weight", c.head_dim, true);
            l.k_norm = vector(b + "attn_k_norm.weight", c.head_dim, true);
            l.attn_gate = matrix(b + "attn_gate.weight", c.n_embd, c.q_dim());
            l.post_attn_norm = vector(b + "post_attention_norm.weight", c.n_embd, true);
            l.post_ffn_norm = vector(b + "post_ffw_norm.weight", c.n_embd, true);
        }
    }
}

std::vector<const GgufTensor*> LayerWeights::tensors() const {
    std::vector<const GgufTensor*> out;
    for (const GgufTensor* t : {attn_norm, wq, wk, wv, wo, bq, bk, bv, bo, q_norm, k_norm, attn_gate, post_attn_norm,
                                ffn_norm, w_gate, w_up, w_down, post_ffn_norm}) {
        if (t != nullptr) out.push_back(t);
    }
    return out;
}

void Model::embed(const int32_t* tokens, int n, float* out) const {
    const int64_t d = config_.n_embd;
    for (int i = 0; i < n; ++i) {
        const int32_t t = tokens[i];
        if (t < 0 || t >= config_.n_vocab) throw std::out_of_range("token id " + std::to_string(t) + " out of range");
        dequantize_row(token_embd_->type, token_embd_->row(t), out + static_cast<size_t>(i) * static_cast<size_t>(d), d);
    }
}

std::vector<float> Model::rope_table(int n_ctx) const {
    const int half = config_.n_rot / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half));
    const auto* factors = rope_freqs_ != nullptr ? reinterpret_cast<const float*>(rope_freqs_->data) : nullptr;
    for (int i = 0; i < half; ++i) {
        double f = std::pow(static_cast<double>(config_.rope_base), -2.0 * i / config_.n_rot);
        if (factors != nullptr) f /= static_cast<double>(factors[i]);
        inv_freq[static_cast<size_t>(i)] = f * static_cast<double>(config_.rope_freq_scale);
    }
    std::vector<float> table(static_cast<size_t>(n_ctx) * static_cast<size_t>(half) * 2);
    for (int p = 0; p < n_ctx; ++p) {
        float* row = table.data() + static_cast<size_t>(p) * static_cast<size_t>(half) * 2;
        for (int i = 0; i < half; ++i) {
            const double angle = static_cast<double>(p) * inv_freq[static_cast<size_t>(i)];
            row[2 * i] = static_cast<float>(std::cos(angle));
            row[2 * i + 1] = static_cast<float>(std::sin(angle));
        }
    }
    return table;
}

size_t Model::decode_bytes() const {
    size_t bytes = output_->nbytes;
    for (const LayerWeights& l : layers_) {
        bytes += l.wq->nbytes + l.wk->nbytes + l.wv->nbytes + l.wo->nbytes;
        bytes += l.w_gate->nbytes + l.w_up->nbytes + l.w_down->nbytes;
        if (l.attn_gate != nullptr) bytes += l.attn_gate->nbytes;
    }
    return bytes;
}

size_t Model::layer_bytes(int il) const {
    size_t bytes = 0;
    for (const GgufTensor* t : layers_.at(static_cast<size_t>(il)).tensors()) bytes += t->nbytes;
    return bytes;
}

std::string Model::summary() const {
    const ModelConfig& c = config_;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s (%s) %dL d%d ff%d heads %d/%d hd%d vocab %d%s, %.1f MiB", c.name.c_str(),
                  c.arch_name.c_str(), c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv, c.head_dim, c.n_vocab,
                  c.tied_embeddings ? " tied" : "", static_cast<double>(gguf_->file_size()) / (1024.0 * 1024.0));
    return buf;
}

}  // namespace fenrir
