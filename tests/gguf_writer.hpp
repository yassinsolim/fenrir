// Test helpers: an in-memory GGUF writer, random quantized tensors and a tiny
// synthetic Llama / Qwen2 / Muse Glimmer model that exercises every supported
// weight type.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/fp16.hpp"
#include "model/gguf.hpp"
#include "model/quant.hpp"

namespace fenrir::test {

class GgufWriter {
public:
    void add_u8(const std::string& k, uint8_t v) { scalar(k, GgufValueType::UInt8, &v, 1); }
    void add_i8(const std::string& k, int8_t v) { scalar(k, GgufValueType::Int8, &v, 1); }
    void add_u16(const std::string& k, uint16_t v) { scalar(k, GgufValueType::UInt16, &v, 2); }
    void add_i16(const std::string& k, int16_t v) { scalar(k, GgufValueType::Int16, &v, 2); }
    void add_u32(const std::string& k, uint32_t v) { scalar(k, GgufValueType::UInt32, &v, 4); }
    void add_i32(const std::string& k, int32_t v) { scalar(k, GgufValueType::Int32, &v, 4); }
    void add_u64(const std::string& k, uint64_t v) { scalar(k, GgufValueType::UInt64, &v, 8); }
    void add_i64(const std::string& k, int64_t v) { scalar(k, GgufValueType::Int64, &v, 8); }
    void add_f32(const std::string& k, float v) { scalar(k, GgufValueType::Float32, &v, 4); }
    void add_f64(const std::string& k, double v) { scalar(k, GgufValueType::Float64, &v, 8); }
    void add_bool(const std::string& k, bool v) {
        const uint8_t b = v ? 1 : 0;
        scalar(k, GgufValueType::Bool, &b, 1);
    }
    void add_string(const std::string& k, const std::string& v) {
        key(k, GgufValueType::String);
        str(v);
    }
    void add_string_array(const std::string& k, const std::vector<std::string>& v) {
        key(k, GgufValueType::Array);
        u32(static_cast<uint32_t>(GgufValueType::String));
        u64(v.size());
        for (const std::string& s : v) str(s);
    }
    void add_f32_array(const std::string& k, const std::vector<float>& v) {
        key(k, GgufValueType::Array);
        u32(static_cast<uint32_t>(GgufValueType::Float32));
        u64(v.size());
        bytes(v.data(), v.size() * 4);
    }
    void add_i32_array(const std::string& k, const std::vector<int32_t>& v) {
        key(k, GgufValueType::Array);
        u32(static_cast<uint32_t>(GgufValueType::Int32));
        u64(v.size());
        bytes(v.data(), v.size() * 4);
    }
    void add_bool_array(const std::string& k, const std::vector<bool>& v) {
        key(k, GgufValueType::Array);
        u32(static_cast<uint32_t>(GgufValueType::Bool));
        u64(v.size());
        for (const bool b : v) kv_.push_back(b ? 1 : 0);
    }
    // Array of `outer` arrays, each holding `inner` uint8 values.
    void add_nested_u8_array(const std::string& k, size_t outer, size_t inner) {
        key(k, GgufValueType::Array);
        u32(static_cast<uint32_t>(GgufValueType::Array));
        u64(outer);
        for (size_t i = 0; i < outer; ++i) {
            u32(static_cast<uint32_t>(GgufValueType::UInt8));
            u64(inner);
            for (size_t j = 0; j < inner; ++j) kv_.push_back(static_cast<uint8_t>(i + j));
        }
    }

    void add_tensor(const std::string& name, uint32_t raw_type, std::vector<int64_t> ne, std::vector<uint8_t> data) {
        tensors_.push_back({name, raw_type, std::move(ne), std::move(data)});
    }

    std::vector<uint8_t> serialize(uint32_t version = 3, size_t alignment = 32) const {
        std::vector<uint8_t> out;
        const auto put = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        const uint32_t magic = 0x46554747;
        const uint64_t nt = tensors_.size();
        put(&magic, 4);
        put(&version, 4);
        put(&nt, 8);
        put(&n_kv_, 8);
        out.insert(out.end(), kv_.begin(), kv_.end());
        uint64_t offset = 0;
        for (const Tensor& t : tensors_) {
            const uint64_t len = t.name.size();
            put(&len, 8);
            put(t.name.data(), t.name.size());
            const uint32_t nd = static_cast<uint32_t>(t.ne.size());
            put(&nd, 4);
            for (const int64_t e : t.ne) {
                const uint64_t u = static_cast<uint64_t>(e);
                put(&u, 8);
            }
            put(&t.raw_type, 4);
            put(&offset, 8);
            offset += (t.data.size() + alignment - 1) / alignment * alignment;
        }
        out.resize((out.size() + alignment - 1) / alignment * alignment, 0);
        for (const Tensor& t : tensors_) {
            out.insert(out.end(), t.data.begin(), t.data.end());
            out.resize((out.size() + alignment - 1) / alignment * alignment, 0);
        }
        return out;
    }

    void write(const std::string& path, uint32_t version = 3, size_t alignment = 32) const {
        const std::vector<uint8_t> data = serialize(version, alignment);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!f) throw std::runtime_error("cannot write " + path);
    }

private:
    struct Tensor {
        std::string name;
        uint32_t raw_type;
        std::vector<int64_t> ne;
        std::vector<uint8_t> data;
    };

    void bytes(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        kv_.insert(kv_.end(), b, b + n);
    }
    void u32(uint32_t v) { bytes(&v, 4); }
    void u64(uint64_t v) { bytes(&v, 8); }
    void str(const std::string& s) {
        u64(s.size());
        bytes(s.data(), s.size());
    }
    void key(const std::string& k, GgufValueType t) {
        str(k);
        u32(static_cast<uint32_t>(t));
        ++n_kv_;
    }
    void scalar(const std::string& k, GgufValueType t, const void* p, size_t n) {
        key(k, t);
        bytes(p, n);
    }

    std::vector<uint8_t> kv_;
    uint64_t n_kv_ = 0;
    std::vector<Tensor> tensors_;
};

// Random tensor data of `type` with weights of magnitude around `scale`.
inline std::vector<uint8_t> random_tensor(GgmlType type, int64_t cols, int64_t rows, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_real_distribution<float> mag(0.5f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255);
    const size_t n_bytes = ggml_row_bytes(type, cols) * static_cast<size_t>(rows);
    std::vector<uint8_t> data(n_bytes);
    const int64_t n_blocks = cols * rows / ggml_block_size(type);
    const auto h = [](float v) { return fp32_to_fp16(v); };
    switch (type) {
        case GgmlType::F32: {
            auto* p = reinterpret_cast<float*>(data.data());
            for (int64_t i = 0; i < cols * rows; ++i) p[i] = unit(rng) * scale;
            break;
        }
        case GgmlType::F16: {
            auto* p = reinterpret_cast<uint16_t*>(data.data());
            for (int64_t i = 0; i < cols * rows; ++i) p[i] = h(unit(rng) * scale);
            break;
        }
        case GgmlType::Q4_0: {
            auto* b = reinterpret_cast<BlockQ4_0*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                b[i].d = h(mag(rng) * scale / 8.0f);
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
        case GgmlType::Q4_1: {
            auto* b = reinterpret_cast<BlockQ4_1*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                const float d = mag(rng) * scale / 8.0f;
                b[i].d = h(d);
                b[i].m = h(-8.0f * d * mag(rng));
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
        case GgmlType::Q5_0: {
            auto* b = reinterpret_cast<BlockQ5_0*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                b[i].d = h(mag(rng) * scale / 16.0f);
                for (uint8_t& q : b[i].qh) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
        case GgmlType::Q5_1: {
            auto* b = reinterpret_cast<BlockQ5_1*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                const float d = mag(rng) * scale / 16.0f;
                b[i].d = h(d);
                b[i].m = h(-16.0f * d * mag(rng));
                for (uint8_t& q : b[i].qh) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
        case GgmlType::Q8_0: {
            auto* b = reinterpret_cast<BlockQ8_0*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                b[i].d = h(mag(rng) * scale / 127.0f);
                for (int8_t& q : b[i].qs) q = static_cast<int8_t>(byte(rng) - 128);
            }
            break;
        }
        case GgmlType::Q6_K: {
            auto* b = reinterpret_cast<BlockQ6_K*>(data.data());
            std::uniform_int_distribution<int> sc(-63, 63);
            for (int64_t i = 0; i < n_blocks; ++i) {
                for (uint8_t& q : b[i].ql) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].qh) q = static_cast<uint8_t>(byte(rng));
                for (int8_t& s : b[i].scales) s = static_cast<int8_t>(sc(rng));
                b[i].d = h(mag(rng) * scale / (63.0f * 32.0f));
            }
            break;
        }
        case GgmlType::Q4_K: {
            auto* b = reinterpret_cast<BlockQ4_K*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                b[i].d = h(mag(rng) * scale / (63.0f * 8.0f));
                b[i].dmin = h(mag(rng) * scale / (63.0f * 2.0f));
                for (uint8_t& q : b[i].scales) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
        case GgmlType::Q5_K: {
            auto* b = reinterpret_cast<BlockQ5_K*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                b[i].d = h(mag(rng) * scale / (63.0f * 16.0f));
                b[i].dmin = h(mag(rng) * scale / (63.0f * 2.0f));
                for (uint8_t& q : b[i].scales) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].qh) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
        case GgmlType::IQ3_XXS: {
            auto* b = reinterpret_cast<BlockIQ3_XXS*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                b[i].d = h(mag(rng) * scale / (8.0f * 62.0f));
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
        case GgmlType::IQ3_S: {
            auto* b = reinterpret_cast<BlockIQ3_S*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                b[i].d = h(mag(rng) * scale / (31.0f * 15.0f));
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].qh) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].signs) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].scales) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
        case GgmlType::IQ2_S: {
            auto* b = reinterpret_cast<BlockIQ2_S*>(data.data());
            for (int64_t i = 0; i < n_blocks; ++i) {
                b[i].d = h(mag(rng) * scale / (4.0f * 43.0f));
                for (uint8_t& q : b[i].qs) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].qh) q = static_cast<uint8_t>(byte(rng));
                for (uint8_t& q : b[i].scales) q = static_cast<uint8_t>(byte(rng));
            }
            break;
        }
    }
    return data;
}

inline GgufTensor view_tensor(const std::string& name, GgmlType type, int64_t cols, int64_t rows,
                              const std::vector<uint8_t>& data) {
    GgufTensor t;
    t.name = name;
    t.raw_type = static_cast<uint32_t>(type);
    t.type = type;
    t.n_dims = 2;
    t.ne[0] = cols;
    t.ne[1] = rows;
    t.data = data.data();
    t.nbytes = data.size();
    return t;
}

struct TinyModelSpec {
    std::string arch = "llama";
    int n_embd = 256;
    int n_layer = 2;
    int n_ff = 512;
    int n_head = 8;
    int n_head_kv = 2;
    int head_dim = 0;  // 0: n_embd / n_head
    bool tied = false;
    bool biases = false;
    bool rope_freqs = false;
    GgmlType embd_type = GgmlType::Q8_0;
    GgmlType output_type = GgmlType::Q6_K;
    // Types of wq, wk, wv, wo, gate, up, down (and attn_gate for Muse
    // Glimmer), cycled across layers.
    std::vector<GgmlType> layer_types = {GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4_1, GgmlType::Q5_0,
                                         GgmlType::Q5_1, GgmlType::Q6_K, GgmlType::Q4_0, GgmlType::F16,
                                         GgmlType::F32,  GgmlType::Q4_0, GgmlType::Q4_0, GgmlType::Q4_0,
                                         GgmlType::Q4_0, GgmlType::Q6_K};
    // Muse Glimmer: sliding window, per-layer pattern (true = sliding),
    // logit scale and final softcap.
    int n_swa = 0;
    std::vector<bool> swa_pattern;
    float logit_scale = 1.0f;
    float softcap = 0.0f;
    uint32_t seed = 42;
};

// Byte-level BPE vocabulary: 256 byte symbols, "Ġ"+letter merges, ChatML
// control tokens and unused padding up to `n_vocab`.
inline void add_tiny_tokenizer(GgufWriter& w, int n_vocab) {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const uint32_t cp = printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        tokens.push_back(s);
        types.push_back(1);
    }
    std::vector<std::string> merges;
    for (char c = 'a'; c <= 'z'; ++c) {
        tokens.push_back(std::string("\xC4\xA0") + c);  // "Ġ" + letter
        types.push_back(1);
        merges.push_back(std::string("\xC4\xA0 ") + c);
    }
    for (const char* special : {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}) {
        tokens.push_back(special);
        types.push_back(3);
    }
    while (static_cast<int>(tokens.size()) < n_vocab) {
        tokens.push_back("[PAD" + std::to_string(tokens.size()) + "]");
        types.push_back(5);
    }
    w.add_string("tokenizer.ggml.model", "gpt2");
    w.add_string("tokenizer.ggml.pre", "qwen2");
    w.add_string_array("tokenizer.ggml.tokens", tokens);
    w.add_i32_array("tokenizer.ggml.token_type", types);
    w.add_string_array("tokenizer.ggml.merges", merges);
    w.add_u32("tokenizer.ggml.bos_token_id", 282);
    w.add_u32("tokenizer.ggml.eos_token_id", 284);
    w.add_bool("tokenizer.ggml.add_bos_token", false);
}

inline void write_tiny_model(const std::string& path, const TinyModelSpec& s) {
    std::mt19937 rng(s.seed);
    GgufWriter w;
    const int n_vocab = 320;
    const int head_dim = s.head_dim > 0 ? s.head_dim : s.n_embd / s.n_head;
    const std::string a = s.arch;
    const bool muse = a == "muse-glimmer";
    w.add_string("general.architecture", a);
    w.add_string("general.name", "tiny-" + a);
    w.add_u32(a + ".block_count", static_cast<uint32_t>(s.n_layer));
    w.add_u32(a + ".context_length", 2048);
    w.add_u32(a + ".embedding_length", static_cast<uint32_t>(s.n_embd));
    w.add_u32(a + ".feed_forward_length", static_cast<uint32_t>(s.n_ff));
    w.add_u32(a + ".attention.head_count", static_cast<uint32_t>(s.n_head));
    w.add_u32(a + ".attention.head_count_kv", static_cast<uint32_t>(s.n_head_kv));
    w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32(a + ".rope.freq_base", 10000.0f);
    if (s.head_dim > 0) {
        w.add_u32(a + ".attention.key_length", static_cast<uint32_t>(head_dim));
        w.add_u32(a + ".attention.value_length", static_cast<uint32_t>(head_dim));
    }
    if (muse) {
        w.add_u32(a + ".attention.sliding_window", static_cast<uint32_t>(s.n_swa));
        w.add_bool_array(a + ".attention.sliding_window_pattern", s.swa_pattern);
        w.add_f32(a + ".logit_scale", s.logit_scale);
        w.add_f32(a + ".final_logit_softcapping", s.softcap);
    }
    add_tiny_tokenizer(w, n_vocab);

    std::uniform_real_distribution<float> norm_w(0.8f, 1.2f);
    std::uniform_real_distribution<float> bias(-0.1f, 0.1f);
    const auto vec = [&](const std::string& name, int n, bool is_norm) {
        std::vector<float> v(static_cast<size_t>(n));
        for (float& x : v) x = is_norm ? norm_w(rng) : bias(rng);
        std::vector<uint8_t> bytes(v.size() * 4);
        std::memcpy(bytes.data(), v.data(), bytes.size());
        w.add_tensor(name, 0, {n}, std::move(bytes));
    };
    const auto mat = [&](const std::string& name, GgmlType t, int cols, int rows, float scale) {
        w.add_tensor(name, static_cast<uint32_t>(t), {cols, rows}, random_tensor(t, cols, rows, rng, scale));
    };

    mat("token_embd.weight", s.embd_type, s.n_embd, n_vocab, 1.0f);
    vec("output_norm.weight", s.n_embd, true);
    if (!s.tied) mat("output.weight", s.output_type, s.n_embd, n_vocab, 0.2f);
    if (s.rope_freqs) {
        std::vector<float> ff(static_cast<size_t>(head_dim / 2));
        for (size_t i = 0; i < ff.size(); ++i) ff[i] = 1.0f + static_cast<float>(i % 4);
        std::vector<uint8_t> bytes(ff.size() * 4);
        std::memcpy(bytes.data(), ff.data(), bytes.size());
        w.add_tensor("rope_freqs.weight", 0, {static_cast<int64_t>(ff.size())}, std::move(bytes));
    }
    const int q_dim = s.n_head * head_dim;
    const int kv_dim = s.n_head_kv * head_dim;
    size_t ti = 0;
    const auto next_type = [&]() { return s.layer_types[ti++ % s.layer_types.size()]; };
    for (int l = 0; l < s.n_layer; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        vec(b + "attn_norm.weight", s.n_embd, true);
        vec(b + "ffn_norm.weight", s.n_embd, true);
        mat(b + "attn_q.weight", next_type(), s.n_embd, q_dim, 0.15f);
        mat(b + "attn_k.weight", next_type(), s.n_embd, kv_dim, 0.15f);
        mat(b + "attn_v.weight", next_type(), s.n_embd, kv_dim, 0.15f);
        mat(b + "attn_output.weight", next_type(), q_dim, s.n_embd, 0.15f);
        mat(b + "ffn_gate.weight", next_type(), s.n_embd, s.n_ff, 0.15f);
        mat(b + "ffn_up.weight", next_type(), s.n_embd, s.n_ff, 0.15f);
        mat(b + "ffn_down.weight", next_type(), s.n_ff, s.n_embd, 0.1f);
        if (s.biases) {
            vec(b + "attn_q.bias", q_dim, false);
            vec(b + "attn_k.bias", kv_dim, false);
            vec(b + "attn_v.bias", kv_dim, false);
        }
        if (muse) {
            vec(b + "attn_q_norm.weight", head_dim, true);
            vec(b + "attn_k_norm.weight", head_dim, true);
            mat(b + "attn_gate.weight", next_type(), s.n_embd, q_dim, 0.15f);
            vec(b + "post_attention_norm.weight", s.n_embd, true);
            vec(b + "post_ffw_norm.weight", s.n_embd, true);
        }
    }
    w.write(path);
}

}  // namespace fenrir::test
