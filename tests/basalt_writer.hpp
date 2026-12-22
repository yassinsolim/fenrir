// Test helpers: a .basalt container writer and a tiny synthetic Qwen4 MoE pack
// holding every section the engine reads, with random weights in the pack's
// formats (INT8 rows, FP8 E4M3 hyper-connection mixes, BF16 routers, STQ-PAIR1
// experts of mixed rates, Q8_0 / IQ4_NL embedding tables, a byte-level BPE).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "basalt/basalt_file.hpp"
#include "basalt/stq_kernels.hpp"
#include "common/fp16.hpp"

namespace fenrir::test {

// Sections in the order added, each at the next 2 MiB boundary (the file is
// sparse in between).
class BasaltWriter {
public:
    void add(const std::string& name, std::string bytes) { sections_.emplace_back(name, std::move(bytes)); }

    void write(const std::string& path) const {
        constexpr uint64_t kAlign = basalt::kBasaltSectionAlign;
        if (sections_.empty()) throw std::runtime_error("no sections");
        std::vector<uint64_t> offsets;
        uint64_t end = kAlign;
        for (const auto& s : sections_) {
            offsets.push_back(end);
            end += std::max<uint64_t>(1, (s.second.size() + kAlign - 1) / kAlign) * kAlign;
        }
        std::vector<uint8_t> head(basalt::kBasaltHeaderBytes, 0);
        basalt::FileHeader h{};
        std::memcpy(h.magic, basalt::kBasaltMagic, sizeof(h.magic));
        h.version = 3;
        h.n_sections = static_cast<uint32_t>(sections_.size());
        h.file_bytes = offsets.back() + sections_.back().second.size();
        std::memcpy(head.data(), &h, sizeof(h));
        for (size_t i = 0; i < sections_.size(); ++i) {
            basalt::SectionEntry e{};
            const std::string& name = sections_[i].first;
            std::memcpy(e.name, name.data(), std::min(name.size(), sizeof(e.name) - 1));
            e.offset = offsets[i];
            e.bytes = sections_[i].second.size();
            std::memcpy(head.data() + sizeof(h) + i * sizeof(e), &e, sizeof(e));
        }
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) throw std::runtime_error("cannot create " + path);
        bool ok = std::fwrite(head.data(), 1, head.size(), f) == head.size();
        for (size_t i = 0; ok && i < sections_.size(); ++i) {
            const std::string& b = sections_[i].second;
            ok = std::fseek(f, static_cast<long>(offsets[i]), SEEK_SET) == 0 && std::fwrite(b.data(), 1, b.size(), f) == b.size();
        }
        ok = std::fclose(f) == 0 && ok;
        if (!ok) throw std::runtime_error("cannot write " + path);
    }

private:
    std::vector<std::pair<std::string, std::string>> sections_;
};

// Shapes of the synthetic pack: every kind of layer, sparse attention from
// position 11 on (8 blocks of 4 cells, plus the block being built).
struct TinyQwen4 {
    int n_layer = 6;
    int attn_interval = 3;  // layers 2 and 5 attend, the others are Gated DeltaNet
    int n_embd = 128;
    int n_expert = 8;
    int n_expert_used = 3;
    int n_ff = 128;
    int n_ff_shexp = 64;
    int n_head = 4;
    int n_head_kv = 2;
    int head_dim = 32;
    int idx_n_head = 2;
    int idx_dim = 32;
    int idx_top_k = 8;
    int idx_block = 4;
    int hc = 4;
    int hc_lr = 32;
    int rope_dim = 16;
    int ssm_state = 32;
    int ssm_k_heads = 2;
    int ssm_v_heads = 4;
    int ple_dim = 32;
    int n_vocab = 264;  // output rows; the tokenizer holds 260 tokens
    int n_tokens = 260;  // 256 bytes, <|endoftext|>, <|im_start|>, <|im_end|>, "Ġt"
    int32_t eos = 258;
    // Write the routed experts as the last section, so truncating the file
    // cuts off expert reads only.
    bool experts_last = false;
};

namespace detail {

// Section bytes with 64-byte aligned pieces.
struct Pool {
    std::string bytes;
    uint64_t put(const void* p, size_t n) {
        bytes.resize((bytes.size() + 63) / 64 * 64, '\0');
        const uint64_t off = bytes.size();
        bytes.append(static_cast<const char*>(p), n);
        return off;
    }
};

inline uint16_t to_bf16(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return static_cast<uint16_t>(b >> 16);
}

inline std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

// The GPT-2 byte-level alphabet: the text of the token for byte b.
inline std::string byte_token(int b) {
    int n = 0;
    uint32_t cp = 0;
    for (int i = 0; i <= b; ++i) {
        const bool printable = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
        cp = printable ? static_cast<uint32_t>(i) : static_cast<uint32_t>(256 + n++);
    }
    std::string s;
    if (cp < 0x80) {
        s += static_cast<char>(cp);
    } else {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return s;
}

template <class T>
std::string json_list(const std::vector<T>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
    return out + "]";
}

}  // namespace detail

// Writes the synthetic Qwen4 pack described by `m` with weights drawn from `seed`.
inline void write_tiny_qwen4(const std::string& path, const TinyQwen4& m = {}, uint32_t seed = 7) {
    using detail::Pool;
    using detail::to_bf16;
    std::mt19937 rng(seed);
    const auto normal = [&rng](float sd) { return std::normal_distribution<float>(0.0f, sd)(rng); };
    const auto uniform = [&rng](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };
    const auto int_in = [&rng](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
    const int hd = m.hc * m.n_embd;
    const int conv = (2 * m.ssm_k_heads + m.ssm_v_heads) * m.ssm_state;
    const int inner = m.ssm_v_heads * m.ssm_state;
    const int q_dim = m.n_head * m.head_dim, kv_dim = m.n_head_kv * m.head_dim;
    const int ple_in = 16 * m.ple_dim;
    const float sd_embd = 1.0f / std::sqrt(static_cast<float>(m.n_embd));

    Pool dense, dense_i8, hc_fp8, head, experts, gguf;
    std::string index = "# dense index v3\n", i8_meta, fp8_meta;
    const auto row = [&index](const std::string& name, int kind, uint64_t off, uint64_t bytes, int ne0, int ne1) {
        index += name + " 0 " + std::to_string(kind) + " " + std::to_string(off) + " " + std::to_string(bytes) + " 0 0 " +
                 std::to_string(ne0) + " " + std::to_string(ne1) + "\n";
    };
    const auto f32 = [&](const std::string& name, const std::vector<float>& v) {
        row(name, 2, dense.put(v.data(), v.size() * 4), v.size() * 4, static_cast<int>(v.size()), 0);
    };
    const auto gamma = [&](const std::string& name, int n) {
        std::vector<float> v(static_cast<size_t>(n));
        for (float& x : v) x = 1.0f + normal(0.1f);
        f32(name, v);
    };
    const auto bf16 = [&](const std::string& name, int rows, int cols, float sd) {
        std::vector<uint16_t> w(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (uint16_t& x : w) x = to_bf16(normal(sd));
        row(name, 4, dense.put(w.data(), w.size() * 2), w.size() * 2, cols, rows);
    };
    const auto i8 = [&](const std::string& name, int rows, int cols) {
        std::vector<int8_t> w(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (int8_t& x : w) x = static_cast<int8_t>(int_in(-127, 127));
        std::vector<float> s(static_cast<size_t>(rows));
        for (float& x : s) x = uniform(0.8f, 1.2f) * std::sqrt(3.0f) / (127.0f * std::sqrt(static_cast<float>(cols)));
        const uint64_t codes = dense_i8.put(w.data(), w.size());
        const uint64_t scales = dense_i8.put(s.data(), s.size() * 4);
        i8_meta += (i8_meta.empty() ? "\"" : ",\"") + name + "\":{\"offset\":" + std::to_string(codes) +
                   ",\"scales_offset\":" + std::to_string(scales) + ",\"in\":" + std::to_string(cols) +
                   ",\"out\":" + std::to_string(rows) + "}";
    };
    const auto fp8 = [&](const std::string& name, int rows, int cols) {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (uint8_t& x : w) x = static_cast<uint8_t>((int_in(0, 1) << 7) | (int_in(4, 8) << 3) | int_in(0, 7));
        std::vector<uint16_t> s(static_cast<size_t>(rows));
        for (uint16_t& x : s) x = to_bf16(uniform(0.8f, 1.2f) / std::sqrt(2.0f * static_cast<float>(cols)));
        const uint64_t codes = hc_fp8.put(w.data(), w.size());
        const uint64_t scales = hc_fp8.put(s.data(), s.size() * 2);
        fp8_meta += (fp8_meta.empty() ? "\"" : ",\"") + name + "\":{\"codes\":" + std::to_string(codes) +
                    ",\"scales\":" + std::to_string(scales) + ",\"rows\":" + std::to_string(rows) +
                    ",\"cols\":" + std::to_string(cols) + "}";
    };
    const auto hc_block = [&](const std::string& p, bool inject) {
        gamma(p + "norm.weight", hd);
        fp8(p + "down.weight", m.hc_lr, hd);
        fp8(p + "up.weight", hd, m.hc_lr);
        if (inject) bf16(p + "inject.weight", m.hc, hd, 1.0f / std::sqrt(static_cast<float>(hd)));
    };

    for (int l = 0; l < m.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        hc_block(p + "hc_attn_", true);
        hc_block(p + "hc_ffn_", true);
        if (l % m.attn_interval == m.attn_interval - 1) {
            i8(p + "attn_q.weight", 2 * q_dim, m.n_embd);
            i8(p + "attn_k.weight", kv_dim, m.n_embd);
            i8(p + "attn_v.weight", kv_dim, m.n_embd);
            i8(p + "attn_output.weight", m.n_embd, q_dim);
            gamma(p + "attn_q_norm.weight", m.head_dim);
            gamma(p + "attn_k_norm.weight", m.head_dim);
            bf16(p + "indexer.k_proj.weight", m.idx_dim, m.n_embd, sd_embd);
            bf16(p + "indexer.q_proj.weight", m.idx_n_head * m.idx_dim, m.n_embd, sd_embd);
            gamma(p + "indexer.k_norm.weight", m.idx_dim);
            gamma(p + "indexer.q_norm.weight", m.idx_dim);
        } else {
            i8(p + "attn_qkv.weight", conv, m.n_embd);
            i8(p + "attn_gate.weight", inner, m.n_embd);
            i8(p + "ssm_out.weight", m.n_embd, inner);
            bf16(p + "ssm_alpha.weight", m.ssm_v_heads, m.n_embd, sd_embd);
            bf16(p + "ssm_beta.weight", m.ssm_v_heads, m.n_embd, sd_embd);
            std::vector<float> taps(static_cast<size_t>(conv) * 4), dt(static_cast<size_t>(m.ssm_v_heads)),
                a(static_cast<size_t>(m.ssm_v_heads));
            for (float& x : taps) x = normal(0.5f);
            for (float& x : dt) x = normal(0.5f);
            for (float& x : a) x = -std::exp(uniform(-1.0f, 0.5f));
            f32(p + "ssm_conv1d.weight", taps);
            f32(p + "ssm_dt.bias", dt);
            f32(p + "ssm_a", a);
            gamma(p + "ssm_norm.weight", m.ssm_state);
        }
        bf16(p + "ffn_gate_inp.weight", m.n_expert, m.n_embd, 2.0f * sd_embd);
        bf16(p + "ffn_gate_inp_shexp.weight", 1, m.n_embd, sd_embd);
        i8(p + "ffn_gate_shexp.weight", m.n_ff_shexp, m.n_embd);
        i8(p + "ffn_up_shexp.weight", m.n_ff_shexp, m.n_embd);
        i8(p + "ffn_down_shexp.weight", m.n_embd, m.n_ff_shexp);
    }
    hc_block("output_hc_", false);
    {
        const std::string p = "blk.1.";
        bf16(p + "ple_key.weight", hd, ple_in, 1.0f / std::sqrt(static_cast<float>(ple_in)));
        bf16(p + "ple_value.weight", m.n_embd, ple_in, 1.0f / std::sqrt(static_cast<float>(ple_in)));
        gamma(p + "ple_norm_key.weight", hd);
        gamma(p + "ple_norm_query.weight", hd);
        gamma(p + "ple_norm_conv.weight", hd);
        std::vector<uint16_t> taps(static_cast<size_t>(hd) * 4);
        for (uint16_t& x : taps) x = fp32_to_fp16(normal(0.3f));
        row(p + "ple_conv1d.weight", 5, dense.put(taps.data(), taps.size() * 2), taps.size() * 2, 4, hd);
    }

    // Output head: int8 codes at 0, fp32 row scales after them.
    uint64_t head_scales = 0;
    {
        std::vector<int8_t> w(static_cast<size_t>(m.n_vocab) * static_cast<size_t>(m.n_embd));
        for (int8_t& x : w) x = static_cast<int8_t>(int_in(-127, 127));
        std::vector<float> s(static_cast<size_t>(m.n_vocab));
        for (float& x : s) x = uniform(0.5f, 1.5f) * 4.0f / (127.0f * std::sqrt(static_cast<float>(m.n_embd)));
        head.put(w.data(), w.size());
        head_scales = head.put(s.data(), s.size() * 4);
    }

    // Embedding tables: Q8_0 token rows and the IQ4_NL n-gram rows of 16 heads.
    std::vector<uint64_t> ple_vocab(16), ple_offset(16);
    uint64_t ple_rows = 0;
    for (int h = 0; h < 16; ++h) {
        ple_offset[static_cast<size_t>(h)] = ple_rows;
        ple_vocab[static_cast<size_t>(h)] = 40 + 3 * static_cast<uint64_t>(h);
        ple_rows += ple_vocab[static_cast<size_t>(h)];
    }
    std::string table;
    for (int r = 0; r < m.n_vocab * m.n_embd / 32; ++r) {
        const uint16_t d = fp32_to_fp16(0.03f);
        table.append(reinterpret_cast<const char*>(&d), 2);
        for (int j = 0; j < 32; ++j) table.push_back(static_cast<char>(int_in(-127, 127)));
    }
    const uint64_t embd_off = gguf.put(table.data(), table.size()), embd_bytes = table.size();
    table.clear();
    for (uint64_t r = 0; r < ple_rows * static_cast<uint64_t>(m.ple_dim / 32); ++r) {
        const uint16_t d = fp32_to_fp16(0.05f);
        table.append(reinterpret_cast<const char*>(&d), 2);
        for (int j = 0; j < 16; ++j) table.push_back(static_cast<char>(int_in(0, 255)));
    }
    const uint64_t ple_off = gguf.put(table.data(), table.size()), ple_bytes = table.size();

    // Routed experts: [gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d], rates varying per blob.
    const auto type_of = [](int rate) { return std::to_string(basalt::kStqTypeBase + static_cast<uint32_t>(rate - 24) / 2); };
    const int gate_rates[4] = {32, 40, 44, 50}, up_rates[3] = {36, 42, 52}, down_rates[3] = {48, 56, 64};
    std::string layout = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " +
                         std::to_string(m.n_expert) + ")\n";
    for (int l = 0; l < m.n_layer; ++l) {
        const uint64_t layer_off = experts.bytes.size();
        std::string lines;
        uint64_t max_blob = 0;
        for (int e = 0; e < m.n_expert; ++e) {
            const int rg = gate_rates[(l + e) % 4], ru = up_rates[(3 * l + e) % 3], rd = down_rates[(l + 2 * e) % 3];
            const uint64_t mats = basalt::stq_matrix_bytes(rg, static_cast<uint64_t>(m.n_embd), static_cast<uint64_t>(m.n_ff)) +
                                  basalt::stq_matrix_bytes(ru, static_cast<uint64_t>(m.n_embd), static_cast<uint64_t>(m.n_ff)) +
                                  basalt::stq_matrix_bytes(rd, static_cast<uint64_t>(m.n_ff), static_cast<uint64_t>(m.n_embd));
            std::string blob;
            for (uint64_t i = 0; i < mats; ++i) blob.push_back(static_cast<char>(int_in(0, 255)));
            const int lens[6] = {m.n_embd, m.n_ff, m.n_embd, m.n_ff, m.n_ff, m.n_embd};
            for (int v = 0; v < 6; ++v) {
                const float scale = v % 2 == 0 ? 1.0f : 0.125f;  // suh, then svh
                for (int i = 0; i < lens[v]; ++i) {
                    const uint16_t x = fp32_to_fp16((int_in(0, 1) != 0 ? -1.0f : 1.0f) * uniform(0.5f, 1.5f) * scale);
                    blob.append(reinterpret_cast<const char*>(&x), 2);
                }
            }
            max_blob = std::max<uint64_t>(max_blob, blob.size());
            lines += "e " + std::to_string(l) + " " + std::to_string(e) + " " + type_of(rg) + " " + type_of(rd) + " " +
                     type_of(ru) + " " + std::to_string(blob.size()) + "\n";
            experts.bytes += blob;
        }
        layout += std::to_string(l) + " " + type_of(gate_rates[l % 4]) + " " + type_of(down_rates[l % 3]) + " " +
                  std::to_string(layer_off) + " " + std::to_string(max_blob) + " " + type_of(up_rates[(3 * l) % 3]) + "\n" + lines;
    }

    // Tokenizer: the 256 byte tokens (id = byte), three specials and one merge.
    std::vector<std::string> tokens;
    for (int b = 0; b < 256; ++b) tokens.push_back(detail::byte_token(b));
    tokens.insert(tokens.end(), {"<|endoftext|>", "<|im_start|>", "<|im_end|>", detail::byte_token(' ') + "t"});
    tokens.resize(static_cast<size_t>(m.n_tokens));
    std::string vocab = "{", token_list = "[", types = "[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        vocab += (i ? "," : "") + detail::json_string(tokens[i]) + ":" + std::to_string(i);
        token_list += (i ? "," : "") + detail::json_string(tokens[i]);
        types += (i ? "," : "") + std::string(i >= 256 && i < 259 ? "3" : "1");
    }
    vocab += "}";
    token_list += "]";
    types += "]";

    const std::string q = "\"qwen4exp.";
    const auto u = [](int v) { return std::to_string(v); };
    std::string kv = "\"general.architecture\":\"qwen4exp\"";
    kv += "," + q + "block_count\":" + u(m.n_layer) + "," + q + "embedding_length\":" + u(m.n_embd) + "," + q +
          "context_length\":4096," + q + "expert_count\":" + u(m.n_expert) + "," + q + "expert_used_count\":" +
          u(m.n_expert_used) + "," + q + "expert_feed_forward_length\":" + u(m.n_ff) + "," + q +
          "expert_shared_feed_forward_length\":" + u(m.n_ff_shexp) + "," + q + "expert_weights_norm\":true";
    kv += "," + q + "attention.head_count\":" + u(m.n_head) + "," + q + "attention.head_count_kv\":" + u(m.n_head_kv) + "," +
          q + "attention.key_length\":" + u(m.head_dim) + "," + q + "attention.value_length\":" + u(m.head_dim) + "," + q +
          "full_attention_interval\":" + u(m.attn_interval) + "," + q + "attention.indexer.head_count\":" + u(m.idx_n_head) +
          "," + q + "attention.indexer.key_length\":" + u(m.idx_dim) + "," + q + "attention.indexer.top_k\":" +
          u(m.idx_top_k) + "," + q + "attention.compress_ratios\":" +
          detail::json_list(std::vector<int>(static_cast<size_t>(m.attn_interval), m.idx_block));
    kv += "," + q + "hyper_connection.count\":" + u(m.hc) + "," + q + "hyper_connection.low_rank\":" + u(m.hc_lr) + "," + q +
          "rope.dimension_count\":" + u(m.rope_dim) + "," + q + "rope.freq_base\":10000.0," + q +
          "attention.layer_norm_rms_epsilon\":1e-06," + q + "ssm.state_size\":" + u(m.ssm_state) + "," + q +
          "ssm.group_count\":" + u(m.ssm_k_heads) + "," + q + "ssm.time_step_rank\":" + u(m.ssm_v_heads) + "," + q +
          "ssm.conv_kernel\":4," + q + "ssm.inner_size\":" + u(inner);
    kv += "," + q + "embedding_length_per_layer_input\":" + u(m.ple_dim) + "," + q + "ple.eos_token_id\":" + u(m.eos) + "," +
          q + "ple.layers\":[1]," + q +
          "ple.layer_multipliers\":[11400714819323198485,14029467366897019727,1609587929392839161]," + q +
          "ple.head_vocab_sizes\":" + detail::json_list(ple_vocab) + "," + q + "ple.head_offsets\":" +
          detail::json_list(ple_offset);
    kv += ",\"tokenizer.ggml.bos_token_id\":256,\"tokenizer.ggml.eos_token_id\":" + u(m.eos) +
          ",\"tokenizer.ggml.add_bos_token\":false,\"tokenizer.ggml.tokens\":" + token_list;
    const std::string meta =
        "{\"gguf_kv\":{" + kv + "},\"dense_i8\":{\"tensors\":{" + i8_meta + "}},\"hc_fp8\":{\"tensors\":{" + fp8_meta +
        "}},\"head_i8\":{\"in\":" + u(m.n_embd) + ",\"out\":" + u(m.n_vocab) + ",\"scales_offset\":" +
        std::to_string(head_scales) + "},\"tensors\":{\"token_embd.weight\":{\"type_id\":8,\"offset\":" +
        std::to_string(embd_off) + ",\"bytes\":" + std::to_string(embd_bytes) + ",\"shape\":[" + u(m.n_embd) + "," +
        u(m.n_vocab) + "]},\"per_layer_token_embd.weight\":{\"type_id\":20,\"offset\":" + std::to_string(ple_off) +
        ",\"bytes\":" + std::to_string(ple_bytes) + ",\"shape\":[" + u(m.ple_dim) + "," + std::to_string(ple_rows) + "]}}}";

    BasaltWriter w;
    w.add("meta", meta);
    w.add("dense", dense.bytes);
    w.add("dense.index", index);
    w.add("dense_i8", dense_i8.bytes);
    w.add("hc_fp8", hc_fp8.bytes);
    w.add("head_i8", head.bytes);
    if (!m.experts_last) w.add("experts", experts.bytes);
    w.add("experts.layout", layout);
    w.add("gguf", gguf.bytes);
    w.add("tokenizer/vocab.json", vocab);
    w.add("tokenizer/merges.txt", "#version: 0.2\n" + detail::byte_token(' ') + " t\n");
    w.add("tokenizer/token_type.json", types);
    if (m.experts_last) w.add("experts", experts.bytes);
    w.write(path);
}

}  // namespace fenrir::test
