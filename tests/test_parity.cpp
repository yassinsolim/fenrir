// Numerical parity: CPU kernels and OpenCL kernels against FP64 references,
// and whole-model forward passes against an independent FP64 transformer.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/stq_kernels.hpp"
#include "common/fp16.hpp"
#include "common/thread_pool.hpp"
#include "cpu/cpu_kernels.hpp"
#include "engine/backend.hpp"
#include "engine/transformer.hpp"
#include "gguf_writer.hpp"
#include "model/model.hpp"
#include "model/quant.hpp"
#include "opencl/kernels_cl.hpp"
#include "opencl/opencl_backend.hpp"
#include "opencl/opencl_context.hpp"
#include "opencl/repack.hpp"
#include "test_util.hpp"

using namespace fenrir;
using namespace fenrir::test;

namespace {

struct Stats {
    double max_abs = 0.0;
    double max_rel = 0.0;  // max_abs relative to max |reference|
    double cosine = 1.0;
};

Stats compare(const float* got, const double* ref, size_t n) {
    Stats s;
    double dot = 0.0, ng = 0.0, nr = 0.0, peak = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s.max_abs = std::max(s.max_abs, std::fabs(got[i] - ref[i]));
        peak = std::max(peak, std::fabs(ref[i]));
        dot += got[i] * ref[i];
        ng += static_cast<double>(got[i]) * got[i];
        nr += ref[i] * ref[i];
    }
    s.max_rel = peak > 0.0 ? s.max_abs / peak : s.max_abs;
    s.cosine = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-300);
    return s;
}

void expect(const Stats& s, double max_rel, double min_cos, const std::string& what) {
    std::printf("    %-44s max_abs %.3e  max_rel %.3e  cos %.9f\n", what.c_str(), s.max_abs, s.max_rel, s.cosine);
    if (!(s.max_rel <= max_rel) || !(s.cosine >= min_cos)) {
        fail(__FILE__, __LINE__, what + " exceeds tolerance (max_rel " + std::to_string(max_rel) + ", cos " +
                                     std::to_string(min_cos) + ")");
    }
}

std::vector<float> random_vector(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

// FP64 matrix-vector product with dequantized weights.
std::vector<double> ref_matvec(const GgufTensor& w, const double* x, const GgufTensor* bias = nullptr) {
    const int64_t k = w.ne[0];
    std::vector<double> y(static_cast<size_t>(w.ne[1]));
    std::vector<float> row(static_cast<size_t>(k));
    for (int64_t r = 0; r < w.ne[1]; ++r) {
        dequantize_row(w.type, w.row(r), row.data(), k);
        double s = 0.0;
        for (int64_t i = 0; i < k; ++i) s += static_cast<double>(row[static_cast<size_t>(i)]) * x[i];
        if (bias != nullptr) s += reinterpret_cast<const float*>(bias->data)[r];
        y[static_cast<size_t>(r)] = s;
    }
    return y;
}

// Independent FP64 Llama / Qwen2 / Muse Glimmer forward pass; returns the
// last token's logits. Muse Glimmer adds a weightless embedding RMSNorm,
// per-head Q/K RMSNorm, RoPE on the sliding-window layers only (which attend
// to the last n_swa positions), a sigmoid output gate on the attention,
// RMSNorms (eps 1e-8) on both block outputs, and a scaled, tanh-softcapped
// lm_head.
std::vector<double> reference_logits(const Model& model, const std::vector<int32_t>& tokens) {
    const ModelConfig& c = model.config();
    const bool muse = c.arch == Arch::MuseGlimmer;
    const int d = c.n_embd, hd = c.head_dim, qd = c.q_dim(), ff = c.n_ff;
    const int group = c.n_head / c.n_head_kv;
    const GgufTensor* freq_factors = model.gguf().find_tensor("rope_freqs.weight");
    const auto f32 = [](const GgufTensor* t) { return reinterpret_cast<const float*>(t->data); };
    const auto rmsnorm = [](const std::vector<double>& x, const float* w, double eps) {
        double ss = 0.0;
        for (double v : x) ss += v * v;
        const double s = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
        std::vector<double> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * s * (w != nullptr ? w[i] : 1.0f);
        return y;
    };
    const auto head_norm = [&](std::vector<double>& v, int n_heads, const GgufTensor* w) {
        for (int h = 0; h < n_heads; ++h) {
            const std::vector<double> head(v.begin() + h * hd, v.begin() + (h + 1) * hd);
            const std::vector<double> y = rmsnorm(head, f32(w), c.rms_eps);
            std::copy(y.begin(), y.end(), v.begin() + h * hd);
        }
    };
    const auto rope = [&](std::vector<double>& v, int n_heads, int pos) {
        const int half = c.n_rot / 2;
        for (int h = 0; h < n_heads; ++h) {
            for (int i = 0; i < half; ++i) {
                double theta = pos * std::pow(static_cast<double>(c.rope_base), -2.0 * i / c.n_rot);
                if (freq_factors != nullptr) theta /= f32(freq_factors)[i];
                theta *= c.rope_freq_scale;
                const size_t i0 = static_cast<size_t>(h * hd + (c.rope_style == RopeStyle::Normal ? 2 * i : i));
                const size_t i1 = static_cast<size_t>(h * hd + (c.rope_style == RopeStyle::Normal ? 2 * i + 1 : i + half));
                const double a = v[i0], b = v[i1];
                v[i0] = a * std::cos(theta) - b * std::sin(theta);
                v[i1] = a * std::sin(theta) + b * std::cos(theta);
            }
        }
    };
    std::vector<std::vector<std::vector<double>>> kc(static_cast<size_t>(c.n_layer)), vc(static_cast<size_t>(c.n_layer));
    std::vector<double> logits;
    std::vector<float> emb(static_cast<size_t>(d));
    for (size_t p = 0; p < tokens.size(); ++p) {
        model.embed(&tokens[p], 1, emb.data());
        std::vector<double> h(emb.begin(), emb.end());
        if (muse) h = rmsnorm(h, nullptr, c.rms_eps);
        for (int il = 0; il < c.n_layer; ++il) {
            const LayerWeights& l = model.layers()[static_cast<size_t>(il)];
            const bool swa = muse && c.swa_layers[static_cast<size_t>(il)] != 0;
            std::vector<double> xn = rmsnorm(h, f32(l.attn_norm), c.rms_eps);
            std::vector<double> q = ref_matvec(*l.wq, xn.data(), l.bq);
            std::vector<double> k = ref_matvec(*l.wk, xn.data(), l.bk);
            std::vector<double> v = ref_matvec(*l.wv, xn.data(), l.bv);
            if (muse) {
                head_norm(q, c.n_head, l.q_norm);
                head_norm(k, c.n_head_kv, l.k_norm);
            }
            if (!muse || swa) {
                rope(q, c.n_head, static_cast<int>(p));
                rope(k, c.n_head_kv, static_cast<int>(p));
            }
            kc[static_cast<size_t>(il)].push_back(k);
            vc[static_cast<size_t>(il)].push_back(v);
            // Sliding-window layers see the positions j with p - j < n_swa.
            const size_t first = swa && p + 1 > static_cast<size_t>(c.n_swa) ? p + 1 - static_cast<size_t>(c.n_swa) : 0;
            std::vector<double> att(static_cast<size_t>(qd), 0.0);
            for (int head = 0; head < c.n_head; ++head) {
                const int kvh = head / group;
                std::vector<double> scores(p + 1 - first);
                double mx = -1e300;
                for (size_t j = first; j <= p; ++j) {
                    double s = 0.0;
                    for (int e = 0; e < hd; ++e) s += q[static_cast<size_t>(head * hd + e)] * kc[static_cast<size_t>(il)][j][static_cast<size_t>(kvh * hd + e)];
                    scores[j - first] = s / std::sqrt(static_cast<double>(hd));
                    mx = std::max(mx, scores[j - first]);
                }
                double sum = 0.0;
                for (double& s : scores) sum += (s = std::exp(s - mx));
                for (size_t j = first; j <= p; ++j) {
                    for (int e = 0; e < hd; ++e) {
                        att[static_cast<size_t>(head * hd + e)] += scores[j - first] / sum * vc[static_cast<size_t>(il)][j][static_cast<size_t>(kvh * hd + e)];
                    }
                }
            }
            if (muse) {
                const std::vector<double> gate = ref_matvec(*l.attn_gate, xn.data());
                for (size_t i = 0; i < att.size(); ++i) att[i] *= 1.0 / (1.0 + std::exp(-gate[i]));
            }
            std::vector<double> o = ref_matvec(*l.wo, att.data(), l.bo);
            if (muse) o = rmsnorm(o, f32(l.post_attn_norm), 1e-8);
            for (int i = 0; i < d; ++i) h[static_cast<size_t>(i)] += o[static_cast<size_t>(i)];
            xn = rmsnorm(h, f32(l.ffn_norm), c.rms_eps);
            const std::vector<double> g = ref_matvec(*l.w_gate, xn.data());
            const std::vector<double> u = ref_matvec(*l.w_up, xn.data());
            std::vector<double> a(static_cast<size_t>(ff));
            for (size_t i = 0; i < a.size(); ++i) a[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
            std::vector<double> dn = ref_matvec(*l.w_down, a.data());
            if (muse) dn = rmsnorm(dn, f32(l.post_ffn_norm), 1e-8);
            for (int i = 0; i < d; ++i) h[static_cast<size_t>(i)] += dn[static_cast<size_t>(i)];
        }
        if (p + 1 == tokens.size()) {
            const std::vector<double> xn = rmsnorm(h, f32(&model.output_norm()), c.rms_eps);
            logits = ref_matvec(model.output(), xn.data());
            if (muse) {
                for (double& z : logits) {
                    z *= c.logit_scale;
                    if (c.final_logit_softcap > 0.0f) z = c.final_logit_softcap * std::tanh(z / c.final_logit_softcap);
                }
            }
        }
    }
    return logits;
}

std::vector<int32_t> random_tokens(size_t n, int vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, vocab - 1);
    std::vector<int32_t> t(n);
    for (int32_t& x : t) x = dist(rng);
    return t;
}

std::unique_ptr<cl::Context> try_opencl() {
    try {
        return cl::Context::create();
    } catch (const std::exception& e) {
        std::printf("    skipped: %s\n", e.what());
        return nullptr;
    }
}

int32_t argmax_d(const std::vector<double>& v) {
    return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

constexpr GgmlType kAllTypes[] = {GgmlType::Q4_0, GgmlType::Q4_1,    GgmlType::Q5_0,  GgmlType::Q5_1,
                                  GgmlType::Q8_0, GgmlType::Q4_K,    GgmlType::Q5_K,  GgmlType::Q6_K,
                                  GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::IQ2_S, GgmlType::F16,
                                  GgmlType::F32};

TransformerOptions tiny_transformer(const std::string& path) {
    TransformerOptions to;
    to.model_path = path;
    to.backend = BackendKind::Cpu;
    to.backend_options.n_ctx = 64;
    to.backend_options.max_batch = 4;
    to.backend_options.n_threads = 3;
    return to;
}

GenerationParams greedy(int max_tokens) {
    GenerationParams gp;
    gp.max_tokens = max_tokens;
    gp.sampling.temperature = 0.0f;
    gp.ignore_eos = true;
    return gp;
}

GenerationStats run_generate(Transformer& tr, const std::vector<int32_t>& prompt, const GenerationParams& gp,
                             std::string* text = nullptr) {
    return tr.generate(prompt, gp, [text](std::string_view piece) {
        if (text != nullptr) text->append(piece);
        return true;
    });
}

// The logits of `probe` at `pos`, straight from the backend: two caches that
// hold the same keys and values give the same bits.
std::vector<float> probe_logits(Transformer& tr, int pos, int32_t probe) {
    std::vector<float> out(static_cast<size_t>(tr.n_vocab()));
    tr.backend().forward(&probe, 1, pos, out.data());
    return out;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("cpu: Q4_0 sdot GEMV matches FP64 at Llama-3.2-3B FFN geometry") {
    std::mt19937 rng(1);
    const int64_t k = 3072, m = 8192;
    const std::vector<uint8_t> data = random_tensor(GgmlType::Q4_0, k, m, rng, 0.05f);
    const GgufTensor w = view_tensor("ffn_up", GgmlType::Q4_0, k, m, data);
    const std::vector<float> x = random_vector(static_cast<size_t>(k), rng);
    const std::vector<double> xd(x.begin(), x.end());
    const std::vector<double> ref = ref_matvec(w, xd.data());
    ThreadPool pool(4);
    cpu::QuantizedRows xq;
    xq.quantize(x.data(), 1, k, nullptr);
    std::vector<float> y(static_cast<size_t>(m));
    cpu::matmul(w, x.data(), xq, 1, y.data(), nullptr, pool);
    expect(compare(y.data(), ref.data(), y.size()), 2e-2, 0.9999, "Q4_0 8192x3072 vs FP64");
}

TEST_CASE("cpu: every weight type agrees with dequantize-then-dot") {
    std::mt19937 rng(2);
    ThreadPool pool(3);
    const int64_t k = 512, m = 96;
    const int n_tok = 3;
    for (const GgmlType type : kAllTypes) {
        const std::vector<uint8_t> data = random_tensor(type, k, m, rng, 0.1f);
        const GgufTensor w = view_tensor("w", type, k, m, data);
        const std::vector<float> x = random_vector(static_cast<size_t>(k * n_tok), rng);
        const std::vector<float> bias = random_vector(static_cast<size_t>(m), rng, 0.1f);
        cpu::QuantizedRows xq;
        xq.quantize(x.data(), n_tok, k, &pool);
        std::vector<float> y(static_cast<size_t>(m * n_tok));
        cpu::matmul(w, x.data(), xq, n_tok, y.data(), bias.data(), pool);
        const bool exact = type == GgmlType::F16 || type == GgmlType::F32;
        for (int t = 0; t < n_tok; ++t) {
            std::vector<double> xd(x.begin() + t * k, x.begin() + (t + 1) * k);
            std::vector<double> ref = ref_matvec(w, xd.data());
            for (int64_t r = 0; r < m; ++r) ref[static_cast<size_t>(r)] += bias[static_cast<size_t>(r)];
            expect(compare(y.data() + t * m, ref.data(), static_cast<size_t>(m)), exact ? 1e-5 : 2e-2,
                   exact ? 0.9999999 : 0.9999, std::string(ggml_type_name(type)) + " token " + std::to_string(t));
        }
    }
}

TEST_CASE("cpu: K-quant and IQ GEMV matches FP64 at Muse Glimmer 1.5 shapes, rows split across threads") {
    std::mt19937 rng(21);
    ThreadPool pool(4);
    // d_model 6656 (26 super-blocks per row) into the 4096-wide attention
    // and gate projections, ffn 19968 into d_model, with the real model's types.
    const struct {
        GgmlType type;
        int64_t k, m;
    } shapes[] = {{GgmlType::Q4_K, 6656, 512}, {GgmlType::Q5_K, 6656, 256}, {GgmlType::IQ3_XXS, 6656, 512},
                  {GgmlType::IQ2_S, 6656, 512}, {GgmlType::IQ3_S, 19968, 96}};
    for (const auto& sh : shapes) {
        const std::vector<uint8_t> data = random_tensor(sh.type, sh.k, sh.m, rng, 0.05f);
        const GgufTensor w = view_tensor("w", sh.type, sh.k, sh.m, data);
        const std::vector<float> x = random_vector(static_cast<size_t>(sh.k), rng);
        const std::vector<double> xd(x.begin(), x.end());
        const std::vector<double> ref = ref_matvec(w, xd.data());
        cpu::QuantizedRows xq;
        xq.quantize(x.data(), 1, sh.k, nullptr);
        std::vector<float> y(static_cast<size_t>(sh.m));
        cpu::matmul(w, x.data(), xq, 1, y.data(), nullptr, pool);
        expect(compare(y.data(), ref.data(), y.size()), 2e-2, 0.9999,
               std::string(ggml_type_name(sh.type)) + " " + std::to_string(sh.m) + "x" + std::to_string(sh.k) + " vs FP64");
    }
}

TEST_CASE("cpu: NEON dot kernels equal the portable kernels for every weight type") {
    std::mt19937 rng(9);
    const int64_t k = 1024, m = 24;
    for (const GgmlType type : kAllTypes) {
        const std::vector<uint8_t> data = random_tensor(type, k, m, rng, 0.1f);
        const GgufTensor w = view_tensor("w", type, k, m, data);
        const std::vector<float> x = random_vector(static_cast<size_t>(k), rng);
        cpu::QuantizedRows xq;
        xq.quantize(x.data(), 1, k, nullptr);
        std::vector<float> fast(static_cast<size_t>(m));
        std::vector<double> portable(static_cast<size_t>(m));
        for (int64_t r = 0; r < m; ++r) {
            fast[static_cast<size_t>(r)] = cpu::vec_dot(type, w.row(r), k, x.data(), xq.q_row(0), xq.d_row(0), xq.s_row(0));
            portable[static_cast<size_t>(r)] =
                cpu::vec_dot_portable(type, w.row(r), k, x.data(), xq.q_row(0), xq.d_row(0), xq.s_row(0));
        }
        expect(compare(fast.data(), portable.data(), fast.size()), 1e-5, 0.9999999,
               std::string(ggml_type_name(type)) + " vec_dot vs portable");
    }
}

TEST_CASE("cpu: rmsnorm, rope, swiglu and attention match FP64") {
    std::mt19937 rng(3);
    const int n = 768;
    const std::vector<float> x = random_vector(n, rng, 3.0f);
    const std::vector<float> w = random_vector(n, rng);
    std::vector<float> y(n);
    cpu::rmsnorm(x.data(), w.data(), y.data(), n, 1e-5f);
    double ss = 0.0;
    for (float v : x) ss += static_cast<double>(v) * v;
    std::vector<double> ref(n);
    for (int i = 0; i < n; ++i) ref[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] / std::sqrt(ss / n + 1e-5) * w[static_cast<size_t>(i)];
    expect(compare(y.data(), ref.data(), n), 1e-6, 0.9999999, "rmsnorm");

    const int heads = 3, hd = 64;
    for (const RopeStyle style : {RopeStyle::Normal, RopeStyle::Neox}) {
        const int n_rot = 48;  // partial rotation leaves the tail untouched
        std::vector<float> v = random_vector(static_cast<size_t>(heads * hd), rng);
        const std::vector<float> orig = v;
        const int pos = 1234;
        std::vector<float> cs(static_cast<size_t>(n_rot));
        std::vector<double> rv(orig.begin(), orig.end());
        for (int i = 0; i < n_rot / 2; ++i) {
            const double theta = pos * std::pow(10000.0, -2.0 * i / n_rot);
            cs[static_cast<size_t>(2 * i)] = static_cast<float>(std::cos(theta));
            cs[static_cast<size_t>(2 * i + 1)] = static_cast<float>(std::sin(theta));
            for (int h = 0; h < heads; ++h) {
                const int i0 = h * hd + (style == RopeStyle::Normal ? 2 * i : i);
                const int i1 = h * hd + (style == RopeStyle::Normal ? 2 * i + 1 : i + n_rot / 2);
                const double a = orig[static_cast<size_t>(i0)], b = orig[static_cast<size_t>(i1)];
                rv[static_cast<size_t>(i0)] = a * std::cos(theta) - b * std::sin(theta);
                rv[static_cast<size_t>(i1)] = a * std::sin(theta) + b * std::cos(theta);
            }
        }
        cpu::rope(v.data(), heads, hd, n_rot, style, cs.data());
        expect(compare(v.data(), rv.data(), v.size()), 1e-6, 0.9999999,
               style == RopeStyle::Normal ? "rope (adjacent pairs)" : "rope (neox halves)");
    }

    const std::vector<float> g = random_vector(n, rng, 2.0f);
    const std::vector<float> u = random_vector(n, rng, 2.0f);
    cpu::swiglu(g.data(), u.data(), y.data(), n);
    for (int i = 0; i < n; ++i) {
        const double gv = g[static_cast<size_t>(i)];
        ref[static_cast<size_t>(i)] = gv / (1.0 + std::exp(-gv)) * u[static_cast<size_t>(i)];
    }
    expect(compare(y.data(), ref.data(), n), 1e-6, 0.9999999, "swiglu");

    // Attention over 300 fp16 cached positions with a stride of two KV heads.
    const int keys = 300, stride = 2 * hd;
    std::vector<uint16_t> kc(static_cast<size_t>(keys * stride)), vc(static_cast<size_t>(keys * stride));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& h : kc) h = fp32_to_fp16(nd(rng));
    for (auto& h : vc) h = fp32_to_fp16(nd(rng));
    const std::vector<float> q = random_vector(hd, rng, 0.5f);
    std::vector<float> scores(keys), out(hd);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    cpu::attention_head(q.data(), kc.data() + hd, vc.data() + hd, stride, hd, 0, keys, keys, scale, scores.data(),
                        out.data());
    std::vector<double> s(keys), ref_out(hd, 0.0);
    double mx = -1e300, sum = 0.0;
    for (int j = 0; j < keys; ++j) {
        double dot = 0.0;
        for (int e = 0; e < hd; ++e) dot += q[static_cast<size_t>(e)] * fp16_to_fp32(kc[static_cast<size_t>(j * stride + hd + e)]);
        s[static_cast<size_t>(j)] = dot * scale;
        mx = std::max(mx, s[static_cast<size_t>(j)]);
    }
    for (double& v : s) sum += (v = std::exp(v - mx));
    for (int j = 0; j < keys; ++j) {
        for (int e = 0; e < hd; ++e) {
            ref_out[static_cast<size_t>(e)] += s[static_cast<size_t>(j)] / sum * fp16_to_fp32(vc[static_cast<size_t>(j * stride + hd + e)]);
        }
    }
    expect(compare(out.data(), ref_out.data(), hd), 1e-5, 0.9999999, "attention head (300 keys)");
}

TEST_CASE("opencl: gemm_launch tiles cover every token within the work-group's capacity") {
    for (const int64_t rows_pad : {128, 256, 3072, 8192, 128256}) {
        for (const int tokens : {2, 5, 11, 16, 33, 64, 100, 256}) {
            for (const size_t local_size : {size_t{128}, size_t{64}, size_t{1}}) {
                for (const unsigned cus : {1u, 6u, 10u}) {
                    const GemmLaunch g = gemm_launch(rows_pad, tokens, local_size, cus);
                    const size_t slots = g.local[1];
                    const size_t tiles = g.global[1] / slots;
                    const size_t tile = (static_cast<size_t>(tokens) + tiles - 1) / tiles;
                    CHECK_EQ(g.local[0] * slots, local_size);
                    CHECK_EQ(g.global[0], static_cast<size_t>(rows_pad));
                    CHECK_EQ(g.global[0] % g.local[0], size_t{0});
                    CHECK_EQ(g.global[1] % slots, size_t{0});
                    CHECK(tile <= slots * kGemmTokensPerItem);  // fits the work-items' accumulators
                    CHECK(tile <= kGemmSlots * kGemmTokensPerItem);  // and the local tile (GEMM_TT)
                    CHECK((tiles - 1) * tile < static_cast<size_t>(tokens));  // no empty tile
                }
            }
        }
    }
    // A large matrix keeps full 16-token tiles; a small one is spread over shorter tiles.
    CHECK_EQ(gemm_launch(8192, 64, 128, 6).global[1], size_t{16});
    CHECK_EQ(gemm_launch(128, 64, 128, 6).global[1], size_t{64});
}

TEST_CASE("opencl: every matrix kernel matches FP64 (GEMV split-K, GEMM tiles, bias, shards)") {
    const auto ctx = try_opencl();
    if (!ctx) return;
    std::printf("    device: %s\n", ctx->info().summary().c_str());
    ctx->build(kKernelSource, opencl_build_options(ctx->info(), 64));
    const struct {
        GpuFormat format;
        const char* gemv;
        const char* gemm;
    } kernels[] = {{GpuFormat::Q4_0, "gemv_q4_0_u4_f16", "gemm_q4_0_u4_f16"},
                   {GpuFormat::Q8A, "gemv_q8a", "gemm_q8a"},
                   {GpuFormat::Q6, "gemv_q6", "gemm_q6"},
                   {GpuFormat::F16, "gemv_f16", "gemm_f16"}};
    std::mt19937 rng(4);
    const int64_t m = 200;
    const int max_tokens = 64;
    // Half-precision Q4_0 arithmetic on cl_khr_fp16 devices; fp32 accumulation otherwise.
    const double base_tol = ctx->info().fp16 ? 3e-3 : 1e-4;
    for (const GgmlType type : {GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0,
                                GgmlType::Q6_K, GgmlType::F16, GgmlType::F32}) {
        // 25 blocks per row end in a partial 4-block GEMM step; Q6_K rows are whole 256-element super-blocks.
        const int64_t k = type == GgmlType::Q6_K ? 768 : 800;
        const std::vector<uint8_t> data = random_tensor(type, k, m, rng, 0.1f);
        const GgufTensor w = view_tensor("w", type, k, m, data);
        const GpuFormat format = gpu_format_for(type);
        // F32 matrices are stored as fp16 on the GPU, the only lossy repack.
        const double tol = type == GgmlType::F32 ? std::max(base_tol, 1e-3) : base_tol;
        const auto& names = *std::find_if(std::begin(kernels), std::end(kernels), [&](const auto& e) { return e.format == format; });
        cl::Kernel gemv = ctx->kernel(names.gemv);
        cl::Kernel gemm = ctx->kernel(names.gemm);

        // Activations as the GPU sees them: fp16. The reference uses the same rounded values.
        const std::vector<float> xf = random_vector(static_cast<size_t>(k * max_tokens), rng);
        std::vector<uint16_t> xh(xf.size());
        std::vector<double> xr(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) {
            xh[i] = fp32_to_fp16(xf[i]);
            xr[i] = fp16_to_fp32(xh[i]);
        }
        const std::vector<float> bias = random_vector(static_cast<size_t>(m), rng, 0.1f);
        std::vector<std::vector<double>> ref(max_tokens);
        for (int t = 0; t < max_tokens; ++t) {
            ref[static_cast<size_t>(t)] = ref_matvec(w, xr.data() + t * k);
            for (int64_t r = 0; r < m; ++r) ref[static_cast<size_t>(t)][static_cast<size_t>(r)] += bias[static_cast<size_t>(r)];
        }
        cl::Buffer x = ctx->buffer(xh.size() * 2);
        cl::Buffer b = ctx->buffer(bias.size() * 4);
        cl::Buffer y = ctx->buffer(static_cast<size_t>(m * max_tokens) * 4);
        ctx->write(x, xh.data(), xh.size() * 2);
        ctx->write(b, bias.data(), bias.size() * 4);

        // Two row shards (128 + 72 rows) writing into one output, as the backend does past the allocation cap.
        std::vector<PackedShard> shards;
        shards.push_back(repack_rows(w, 0, 128, nullptr));
        shards.push_back(repack_rows(w, 128, m - 128, nullptr));
        std::vector<std::vector<cl::Buffer>> bufs;
        for (const PackedShard& s : shards) {
            std::vector<cl::Buffer> comp;
            for (const std::vector<uint8_t>* host : {&s.qs, &s.d, &s.m, &s.hi, &s.sc}) {
                if (host->empty()) {
                    comp.emplace_back();
                    continue;
                }
                comp.push_back(ctx->buffer(host->size()));
                ctx->write(comp.back(), host->data(), host->size());
            }
            bufs.push_back(std::move(comp));
        }
        // GEMV with 1, 4 and 16 split-K slices; GEMM in every tile shape the backend launches: one
        // partial tile, several equal tiles, the full 32-token tile and a single token slot per row.
        const struct {
            int tokens;
            int split;  // GEMV split-K slices
            int tiles;  // GEMM token tiles
            int slots;  // GEMM token slots per row
            bool accumulate;
        } modes[] = {{1, 1, 0, 0, false}, {1, 4, 0, 0, false}, {1, 16, 0, 0, true},
                     {5, 0, 1, 4, false}, {11, 0, 1, 4, true}, {11, 0, 3, 2, false},
                     {37, 0, 10, 1, true}, {64, 0, 4, 4, false}, {64, 0, 8, 4, true}};
        for (const auto& mode : modes) {
            const bool batched = mode.tokens > 1;
            const cl::Kernel& kern = batched ? gemm : gemv;
            const std::vector<float> y0 = random_vector(static_cast<size_t>(m * mode.tokens), rng);
            if (mode.accumulate) ctx->write(y, y0.data(), y0.size() * 4);
            for (size_t si = 0; si < shards.size(); ++si) {
                const PackedShard& s = shards[si];
                const std::vector<cl::Buffer>& c = bufs[si];
                cl::cl_uint i = 0;
                switch (format) {
                    case GpuFormat::Q4_0: ctx->arg(kern, i++, c[0]); ctx->arg(kern, i++, c[1]); break;
                    case GpuFormat::Q8A: ctx->arg(kern, i++, c[0]); ctx->arg(kern, i++, c[1]); ctx->arg(kern, i++, c[2].get()); break;
                    case GpuFormat::Q6: ctx->arg(kern, i++, c[0]); ctx->arg(kern, i++, c[3]); ctx->arg(kern, i++, c[4]); ctx->arg(kern, i++, c[1]); break;
                    case GpuFormat::F16: ctx->arg(kern, i++, c[0]); break;
                }
                ctx->arg(kern, i++, x);
                ctx->arg(kern, i++, y);
                ctx->arg(kern, i++, b);
                ctx->arg(kern, i++, static_cast<int32_t>(s.rows));
                ctx->arg(kern, i++, static_cast<int32_t>(s.rows_pad));
                ctx->arg(kern, i++, static_cast<int32_t>(s.nb));
                ctx->arg(kern, i++, static_cast<int32_t>(s.row0));
                if (format == GpuFormat::Q8A) ctx->arg(kern, i++, static_cast<int32_t>(s.has_min ? 1 : 0));
                if (batched) {
                    ctx->arg(kern, i++, static_cast<int32_t>(mode.tokens));
                    ctx->arg(kern, i++, static_cast<int32_t>(m));
                }
                ctx->arg(kern, i++, static_cast<int32_t>(mode.accumulate ? 1 : 0));
                size_t wg = kMatmulLocalSize;  // power of two dividing rows_pad, as the backend picks
                while (wg > kern.max_work_group()) wg /= 2;
                const size_t split = static_cast<size_t>(batched ? mode.slots : mode.split);
                const size_t groups = batched ? static_cast<size_t>(mode.tiles) * split : split;
                const size_t global[2] = {static_cast<size_t>(s.rows_pad), groups};
                const size_t local[2] = {wg / split, split};
                ctx->launch(kern, 2, global, local);
            }
            std::vector<float> got(static_cast<size_t>(m * mode.tokens));
            ctx->read(y, got.data(), got.size() * 4);
            Stats worst;
            for (int t = 0; t < mode.tokens; ++t) {
                std::vector<double> want = ref[static_cast<size_t>(t)];
                if (mode.accumulate) {
                    for (int64_t r = 0; r < m; ++r) want[static_cast<size_t>(r)] += y0[static_cast<size_t>(t * m + r)];
                }
                const Stats s = compare(got.data() + t * m, want.data(), static_cast<size_t>(m));
                worst.max_abs = std::max(worst.max_abs, s.max_abs);
                worst.max_rel = std::max(worst.max_rel, s.max_rel);
                worst.cosine = std::min(worst.cosine, s.cosine);
            }
            const int tile = batched ? (mode.tokens + mode.tiles - 1) / mode.tiles : 1;
            expect(worst, tol, 0.99999,
                   std::string(batched ? names.gemm : names.gemv) + " " + ggml_type_name(type) +
                       (batched ? " T" + std::to_string(mode.tokens) + " tile " + std::to_string(tile) + "x" +
                                      std::to_string(mode.slots)
                                : " split " + std::to_string(mode.split)) +
                       (mode.accumulate ? " +=" : ""));
        }
    }
}

TEST_CASE("opencl: prefill attention matches FP64 (query tiles, key blocks, causal mask, GQA)") {
    const auto ctx = try_opencl();
    if (!ctx) return;
    const int hd = 64, n_head = 6, n_head_kv = 2, kv_dim = n_head_kv * hd, group = n_head / n_head_kv;
    ctx->build(kKernelSource, opencl_build_options(ctx->info(), hd));
    cl::Kernel kern = ctx->kernel("gqa_attention_prefill");
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    // (cached positions, new tokens): a partial query tile, tiles spanning a key block boundary,
    // and several 64-key blocks behind a short prompt.
    for (const auto& [pos0, n] : {std::pair<int, int>{0, 5}, {0, 20}, {100, 37}, {250, 9}}) {
        const int n_keys = pos0 + n;
        std::vector<float> q(static_cast<size_t>(n * n_head * hd));
        for (float& v : q) v = nd(rng);
        std::vector<uint16_t> kc(static_cast<size_t>(n_keys * kv_dim)), vc(kc.size());
        for (uint16_t& v : kc) v = fp32_to_fp16(nd(rng));
        for (uint16_t& v : vc) v = fp32_to_fp16(nd(rng));
        cl::Buffer bq = ctx->buffer(q.size() * 4), bk = ctx->buffer(kc.size() * 2), bv = ctx->buffer(vc.size() * 2);
        cl::Buffer bo = ctx->buffer(q.size() * 2);
        ctx->write(bq, q.data(), q.size() * 4);
        ctx->write(bk, kc.data(), kc.size() * 2);
        ctx->write(bv, vc.data(), vc.size() * 2);
        ctx->args(kern, bq, bk, bv, bo, n_head, group, kv_dim, pos0, scale, n);
        const size_t global[2] = {static_cast<size_t>(n_head) * kAttentionLocal,
                                  (static_cast<size_t>(n) + kAttentionTile - 1) / kAttentionTile};
        const size_t local[2] = {kAttentionLocal, 1};
        ctx->launch(kern, 2, global, local);
        std::vector<uint16_t> out(q.size());
        ctx->read(bo, out.data(), out.size() * 2);

        Stats worst;
        std::vector<float> got(static_cast<size_t>(hd));
        for (int t = 0; t < n; ++t) {
            for (int h = 0; h < n_head; ++h) {
                const size_t qo = (static_cast<size_t>(t) * n_head + h) * hd;
                const int kv_off = (h / group) * hd;
                const int keys = pos0 + t + 1;
                std::vector<double> s(static_cast<size_t>(keys)), want(static_cast<size_t>(hd), 0.0);
                double mx = -1e300, sum = 0.0;
                for (int j = 0; j < keys; ++j) {
                    double dot = 0.0;
                    for (int e = 0; e < hd; ++e) dot += q[qo + e] * fp16_to_fp32(kc[static_cast<size_t>(j * kv_dim + kv_off + e)]);
                    s[static_cast<size_t>(j)] = dot * scale;
                    mx = std::max(mx, s[static_cast<size_t>(j)]);
                }
                for (double& v : s) sum += (v = std::exp(v - mx));
                for (int j = 0; j < keys; ++j) {
                    for (int e = 0; e < hd; ++e) {
                        want[static_cast<size_t>(e)] += s[static_cast<size_t>(j)] / sum * fp16_to_fp32(vc[static_cast<size_t>(j * kv_dim + kv_off + e)]);
                    }
                }
                for (int e = 0; e < hd; ++e) got[static_cast<size_t>(e)] = fp16_to_fp32(out[qo + e]);
                const Stats st = compare(got.data(), want.data(), static_cast<size_t>(hd));
                worst.max_abs = std::max(worst.max_abs, st.max_abs);
                worst.max_rel = std::max(worst.max_rel, st.max_rel);
                worst.cosine = std::min(worst.cosine, st.cosine);
            }
        }
        // The output is stored as fp16.
        expect(worst, 2e-3, 0.99999, "prefill attention pos0 " + std::to_string(pos0) + " T " + std::to_string(n));
    }
}

namespace {

// FP64 normalized Walsh-Hadamard transform of every block of 128 values.
std::vector<double> fwht128_f64(std::vector<double> v) {
    for (size_t b = 0; b < v.size(); b += 128) {
        for (size_t len = 1; len < 128; len <<= 1) {
            for (size_t i = b; i < b + 128; i += len << 1) {
                for (size_t j = i; j < i + len; ++j) {
                    const double a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
            }
        }
        for (size_t i = b; i < b + 128; ++i) v[i] /= std::sqrt(128.0);
    }
    return v;
}

}  // namespace

TEST_CASE("opencl: STQ-PAIR1 Hadamard prep, tile GEMV and finish match FP64 at the pack rates") {
    const auto ctx = try_opencl();
    if (!ctx) return;
    ctx->build(kKernelSource, opencl_build_options(ctx->info(), 64));
    cl::Kernel had = ctx->kernel("stq_fwht128_f32");
    cl::Kernel gemv = ctx->kernel("gemv_stq_pair1_f32");
    if (had.max_work_group() < 128 || gemv.max_work_group() < 128) {
        std::printf("    skipped: the device runs fewer than 128 work-items per group\n");
        return;
    }
    std::mt19937 rng(21);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> mag(0.5f, 1.5f);
    std::bernoulli_distribution neg(0.5);
    const auto scales = [&](int n) {
        std::vector<uint16_t> v(static_cast<size_t>(n));
        for (uint16_t& h : v) h = fp32_to_fp16(neg(rng) ? -mag(rng) : mag(rng));
        return v;
    };
    for (const int rate : {24, 40, 42, 50, 52, 60, 62, 64}) {
        for (const auto& [n_in, n_out] : {std::pair<int, int>{2048, 512}, std::pair<int, int>{512, 2048}}) {
            std::vector<uint8_t> w(static_cast<size_t>(basalt::stq_matrix_bytes(rate, static_cast<uint64_t>(n_in),
                                                                                static_cast<uint64_t>(n_out))));
            for (uint8_t& b : w) b = static_cast<uint8_t>(byte(rng));
            const std::vector<float> x = random_vector(static_cast<size_t>(n_in), rng);
            const std::vector<uint16_t> suh = scales(n_in), svh = scales(n_out);

            // FP64 reference of y = H(inner * H(x * suh)) * svh with the exact fp16 weights.
            std::vector<double> xs(static_cast<size_t>(n_in));
            for (size_t i = 0; i < xs.size(); ++i) xs[i] = static_cast<double>(x[i]) * fp16_to_fp32(suh[i]);
            const std::vector<double> prep = fwht128_f64(xs);
            std::vector<float> inner(static_cast<size_t>(n_in) * static_cast<size_t>(n_out));
            basalt::stq_dequant(w.data(), n_in, n_out, rate, inner.data());
            std::vector<double> y_inner(static_cast<size_t>(n_out));
            for (int r = 0; r < n_out; ++r) {
                double acc = 0.0;
                for (int k = 0; k < n_in; ++k) acc += static_cast<double>(inner[static_cast<size_t>(r) * n_in + k]) * prep[static_cast<size_t>(k)];
                y_inner[static_cast<size_t>(r)] = acc;
            }
            std::vector<double> y = fwht128_f64(y_inner);
            for (size_t i = 0; i < y.size(); ++i) y[i] *= fp16_to_fp32(svh[i]);

            cl::Buffer bw = ctx->buffer(w.size()), bx = ctx->buffer(x.size() * 4), bp = ctx->buffer(x.size() * 4);
            cl::Buffer bsuh = ctx->buffer(suh.size() * 2), bsvh = ctx->buffer(svh.size() * 2);
            cl::Buffer by = ctx->buffer(static_cast<size_t>(n_out) * 4);
            ctx->write(bw, w.data(), w.size());
            ctx->write(bx, x.data(), x.size() * 4);
            ctx->write(bsuh, suh.data(), suh.size() * 2);
            ctx->write(bsvh, svh.data(), svh.size() * 2);
            const size_t local = 128;
            size_t global = static_cast<size_t>(n_in);
            ctx->args(had, bx, bsuh, bp, n_in, 1);
            ctx->launch(had, 1, &global, &local);
            global = static_cast<size_t>(n_out / 16) * 128;
            ctx->args(gemv, bw, bp, by, n_in, rate);
            ctx->launch(gemv, 1, &global, &local);
            std::vector<float> got_prep(static_cast<size_t>(n_in)), got_inner(static_cast<size_t>(n_out));
            ctx->read(bp, got_prep.data(), got_prep.size() * 4);
            ctx->read(by, got_inner.data(), got_inner.size() * 4);
            global = static_cast<size_t>(n_out);
            ctx->args(had, by, bsvh, by, n_out, 0);
            ctx->launch(had, 1, &global, &local);
            std::vector<float> got(static_cast<size_t>(n_out));
            ctx->read(by, got.data(), got.size() * 4);

            const std::string tag = "rate " + std::to_string(rate) + " " + std::to_string(n_out) + "x" + std::to_string(n_in);
            expect(compare(got_prep.data(), prep.data(), prep.size()), 1e-5, 0.9999999, tag + " prep");
            expect(compare(got_inner.data(), y_inner.data(), y_inner.size()), 1e-4, 0.999999, tag + " inner");
            expect(compare(got.data(), y.data(), y.size()), 1e-4, 0.999999, tag + " out");
        }
    }
}

TEST_CASE("opencl: embedding gather reproduces host dequantization for every format") {
    const auto ctx = try_opencl();
    if (!ctx) return;
    ctx->build(kKernelSource, opencl_build_options(ctx->info(), 64));
    std::mt19937 rng(12);
    const int64_t k = 256, m = 200;
    const std::vector<int32_t> tokens = {0, 5, 127, 128, 199, 64, 128};
    cl::Buffer tok = ctx->buffer(tokens.size() * 4);
    ctx->write(tok, tokens.data(), tokens.size() * 4);
    cl::Buffer x = ctx->buffer(tokens.size() * static_cast<size_t>(k) * 4);
    for (const GgmlType type : {GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0,
                                GgmlType::Q6_K, GgmlType::F16, GgmlType::F32}) {
        const std::vector<uint8_t> data = random_tensor(type, k, m, rng, 1.0f);
        const GgufTensor w = view_tensor("token_embd", type, k, m, data);
        const GpuFormat format = gpu_format_for(type);
        const char* name = format == GpuFormat::Q4_0 ? "embed_q4_0"
                           : format == GpuFormat::Q8A ? "embed_q8a"
                           : format == GpuFormat::Q6  ? "embed_q6"
                                                      : "embed_f16";
        cl::Kernel kern = ctx->kernel(name);
        std::vector<cl::Buffer> keep;
        const auto upload = [&](const std::vector<uint8_t>& host) -> cl::cl_mem {
            if (host.empty()) return nullptr;
            keep.push_back(ctx->buffer(host.size()));
            ctx->write(keep.back(), host.data(), host.size());
            return keep.back().get();
        };
        // Two shards, as the backend splits tables past the allocation cap.
        for (const auto& [row0, rows] : {std::pair<int64_t, int64_t>{0, 128}, {128, m - 128}}) {
            const PackedShard sh = repack_rows(w, row0, rows, nullptr);
            const cl::cl_mem qs = upload(sh.qs), d = upload(sh.d), mn = upload(sh.m), hi = upload(sh.hi),
                                sc = upload(sh.sc);
            const auto kk = static_cast<int32_t>(k), pad = static_cast<int32_t>(sh.rows_pad);
            const auto r0 = static_cast<int32_t>(row0), nr = static_cast<int32_t>(rows);
            switch (format) {
                case GpuFormat::Q4_0: ctx->args(kern, qs, d, tok, x, kk, pad, r0, nr); break;
                case GpuFormat::Q8A: ctx->args(kern, qs, d, mn, tok, x, kk, pad, r0, nr, int32_t{sh.has_min ? 1 : 0}); break;
                case GpuFormat::Q6: ctx->args(kern, qs, hi, sc, d, tok, x, kk, pad, r0, nr); break;
                case GpuFormat::F16: ctx->args(kern, qs, tok, x, kk, pad, r0, nr); break;
            }
            const size_t global[2] = {static_cast<size_t>(k / 32), tokens.size()};
            ctx->launch(kern, 2, global, nullptr);
        }
        std::vector<float> got(tokens.size() * static_cast<size_t>(k)), want(static_cast<size_t>(k));
        ctx->read(x, got.data(), got.size() * 4);
        int bad = 0;
        for (size_t t = 0; t < tokens.size(); ++t) {
            dequantize_row(type, w.row(tokens[t]), want.data(), k);
            for (int64_t i = 0; i < k; ++i) {
                float expect_v = want[static_cast<size_t>(i)];
                if (type == GgmlType::F32) expect_v = fp16_to_fp32(fp32_to_fp16(expect_v));  // stored as fp16
                const float g = got[t * static_cast<size_t>(k) + static_cast<size_t>(i)];
                if (std::fabs(g - expect_v) > 1e-6f * std::max(1.0f, std::fabs(expect_v))) ++bad;
            }
        }
        std::printf("    %-10s %-5s %d mismatching elements\n", name, ggml_type_name(type), bad);
        CHECK_EQ(bad, 0);
    }
}

TEST_CASE("model: CPU backend matches the FP64 reference (llama, mixed types, rope_freqs)") {
    TinyModelSpec spec;
    spec.rope_freqs = true;
    const std::string path = temp_path("tiny-llama.gguf");
    write_tiny_model(path, spec);
    const auto model = Model::load(path);
    const std::vector<int32_t> tokens = random_tokens(12, model->config().n_vocab, 5);
    const std::vector<double> ref = reference_logits(*model, tokens);

    BackendOptions bo;
    bo.n_ctx = 64;
    bo.max_batch = 16;
    bo.n_threads = 3;
    const auto cpu = create_backend(BackendKind::Cpu, *model, bo);
    std::vector<float> logits(static_cast<size_t>(model->config().n_vocab));
    cpu->forward(tokens.data(), static_cast<int>(tokens.size()), 0, logits.data());
    expect(compare(logits.data(), ref.data(), logits.size()), 2e-2, 0.9995, "cpu prefill logits vs FP64");
    CHECK_EQ(cpu::argmax(logits.data(), static_cast<int64_t>(logits.size())), argmax_d(ref));

    // Token-by-token decode reproduces the batched prefill exactly.
    const auto cpu2 = create_backend(BackendKind::Cpu, *model, bo);
    std::vector<float> step(logits.size());
    for (size_t i = 0; i < tokens.size(); ++i) cpu2->forward(&tokens[i], 1, static_cast<int>(i), step.data());
    std::vector<double> prefill(logits.begin(), logits.end());
    expect(compare(step.data(), prefill.data(), step.size()), 1e-6, 0.999999999, "cpu decode vs cpu prefill");

    // Resuming from a cached prefix equals one pass over all tokens.
    cpu2->forward(tokens.data(), 7, 0, nullptr);
    cpu2->forward(tokens.data() + 7, 5, 7, step.data());
    expect(compare(step.data(), prefill.data(), step.size()), 1e-6, 0.999999999, "cpu cached prefix + suffix");
}

TEST_CASE("model: CPU backend matches the FP64 reference (qwen2, biases, neox, tied embeddings)") {
    TinyModelSpec spec;
    spec.arch = "qwen2";
    spec.biases = true;
    spec.tied = true;
    spec.seed = 77;
    const std::string path = temp_path("tiny-qwen2.gguf");
    write_tiny_model(path, spec);
    const auto model = Model::load(path);
    CHECK(model->config().tied_embeddings);
    CHECK(model->config().rope_style == RopeStyle::Neox);
    const std::vector<int32_t> tokens = random_tokens(9, model->config().n_vocab, 6);
    const std::vector<double> ref = reference_logits(*model, tokens);
    BackendOptions bo;
    bo.n_ctx = 32;
    bo.max_batch = 4;  // forces three prefill chunks
    const auto cpu = create_backend(BackendKind::Cpu, *model, bo);
    std::vector<float> logits(static_cast<size_t>(model->config().n_vocab));
    cpu->forward(tokens.data(), 4, 0, nullptr);
    cpu->forward(tokens.data() + 4, 4, 4, nullptr);
    cpu->forward(tokens.data() + 8, 1, 8, logits.data());
    expect(compare(logits.data(), ref.data(), logits.size()), 2e-2, 0.9995, "cpu chunked prefill vs FP64");
    CHECK_EQ(cpu::argmax(logits.data(), static_cast<int64_t>(logits.size())), argmax_d(ref));
}

TEST_CASE("model: CPU backend matches the FP64 reference (muse-glimmer: SWA ring, QK norm, gate, post norms, softcap)") {
    TinyModelSpec spec;
    spec.arch = "muse-glimmer";
    spec.n_embd = 512;
    spec.n_layer = 4;
    spec.n_ff = 768;
    spec.n_head = 4;
    spec.n_head_kv = 2;
    spec.head_dim = 64;  // q_dim 256 != n_embd, like the real model's 4096 vs 6656
    // The real model's formats (Q4_K token_embd and output), cycled so every
    // layer mixes them differently.
    spec.embd_type = GgmlType::Q4_K;
    spec.output_type = GgmlType::Q4_K;
    spec.layer_types = {GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q4_K, GgmlType::IQ3_S, GgmlType::IQ2_S,
                        GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::IQ3_XXS, GgmlType::Q6_K};
    spec.n_swa = 5;
    spec.swa_pattern = {true, true, true, false};
    spec.logit_scale = 0.25f;
    spec.softcap = 3.0f;
    spec.seed = 1234;
    const std::string path = temp_path("tiny-muse-glimmer.gguf");
    write_tiny_model(path, spec);
    const auto model = Model::load(path);
    const ModelConfig& c = model->config();
    CHECK(c.arch == Arch::MuseGlimmer);
    CHECK_EQ(c.n_swa, 5);
    CHECK(c.is_swa(0) && c.is_swa(2) && !c.is_swa(3));
    CHECK(c.has_rope(1) && !c.has_rope(3));
    CHECK(c.embed_norm);
    CHECK_NEAR(c.logit_scale, 0.25, 0.0);
    CHECK_NEAR(c.final_logit_softcap, 3.0, 0.0);
    CHECK_EQ(c.q_dim(), 256);

    // 30 tokens: the 5-token window slides far past the 9-slot ring of the
    // sliding-window layers (n_swa + max_batch).
    const std::vector<int32_t> tokens = random_tokens(30, c.n_vocab, 17);
    const std::vector<int32_t> prompt(tokens.begin(), tokens.begin() + 24);
    const std::vector<double> ref_prompt = reference_logits(*model, prompt);
    const std::vector<double> ref = reference_logits(*model, tokens);

    BackendOptions bo;
    bo.n_ctx = 64;
    bo.max_batch = 4;
    bo.n_threads = 3;
    const auto cpu = create_backend(BackendKind::Cpu, *model, bo);
    std::vector<float> logits(static_cast<size_t>(c.n_vocab));
    for (int pos = 0; pos < 24; pos += 4) cpu->forward(prompt.data() + pos, 4, pos, pos + 4 == 24 ? logits.data() : nullptr);
    // Tighter than the other model tests: an attention that ignored the
    // window, or a missing gate, lands outside these bounds.
    expect(compare(logits.data(), ref_prompt.data(), logits.size()), 8e-3, 0.99999, "cpu chunked prefill vs FP64");
    CHECK_EQ(cpu::argmax(logits.data(), static_cast<int64_t>(logits.size())), argmax_d(ref_prompt));
    const std::vector<double> prefill(logits.begin(), logits.end());
    for (int pos = 24; pos < 30; ++pos) cpu->forward(&tokens[static_cast<size_t>(pos)], 1, pos, logits.data());
    expect(compare(logits.data(), ref.data(), logits.size()), 8e-3, 0.99999, "cpu decode past the window vs FP64");
    CHECK_EQ(cpu::argmax(logits.data(), static_cast<int64_t>(logits.size())), argmax_d(ref));
    for (const float z : logits) {
        if (!(std::fabs(z) < spec.softcap)) fail(__FILE__, __LINE__, "logit outside the softcap");
    }

    // A wider batch (ring of 21 slots, one pass) gives the same logits as the 4-token chunks.
    bo.max_batch = 16;
    const auto wide = create_backend(BackendKind::Cpu, *model, bo);
    wide->forward(prompt.data(), 16, 0, nullptr);
    wide->forward(prompt.data() + 16, 8, 16, logits.data());
    expect(compare(logits.data(), prefill.data(), logits.size()), 1e-6, 0.999999999, "16-token batches vs 4-token batches");

    // The rings keep only the latest positions: a rewind may reuse them while
    // the window before the target (with a position of margin) survived.
    CHECK(cpu->can_rewind_to(30, 26) && cpu->can_rewind_to(30, 0) && cpu->can_rewind_to(12, 30));
    CHECK(!cpu->can_rewind_to(30, 25) && !cpu->can_rewind_to(30, 12));
    CHECK(wide->can_rewind_to(28, 12) && !wide->can_rewind_to(29, 12));  // 21 slots

    // Transformer::generate() edits a prompt inside the window and far behind
    // it; either way the cache ends up equal to a fresh model's, bit for bit.
    const TransformerOptions to = tiny_transformer(path);
    const GenerationParams gp = greedy(1);  // the prompt alone fills the cache
    const std::vector<int32_t> a = random_tokens(32, c.n_vocab, 19);
    const std::vector<int32_t> other = random_tokens(10, c.n_vocab, 18);
    std::vector<int32_t> edit_near(a.begin(), a.begin() + 28);
    edit_near.insert(edit_near.end(), other.begin(), other.begin() + 4);
    std::vector<int32_t> edit_far(a.begin(), a.begin() + 12);
    edit_far.insert(edit_far.end(), other.begin() + 4, other.end());
    const auto fresh_probe = [&to, &gp](const std::vector<int32_t>& prompt, int32_t probe) {
        std::unique_ptr<Transformer> fresh = Transformer::load(to);
        CHECK_EQ(run_generate(*fresh, prompt, gp).n_cached, 0);
        return probe_logits(*fresh, static_cast<int>(prompt.size()), probe);
    };
    std::unique_ptr<Transformer> tr = Transformer::load(to);
    CHECK_EQ(run_generate(*tr, a, gp).n_cached, 0);
    CHECK_EQ(run_generate(*tr, edit_near, gp).n_cached, 28);  // positions 23-27 are still in the rings
    CHECK(same_bits(probe_logits(*tr, 32, a[0]), fresh_probe(edit_near, a[0])));
    CHECK_EQ(run_generate(*tr, edit_far, gp).n_cached, 0);  // positions 7-11 were overwritten: replayed from 0
    CHECK(same_bits(probe_logits(*tr, 18, a[1]), fresh_probe(edit_far, a[1])));
}

TEST_CASE("engine: a request cancelled mid-prefill keeps its finished chunks; the next one is exact") {
    TinyModelSpec spec;
    spec.seed = 4242;
    const std::string path = temp_path("tiny-llama-cancel.gguf");
    write_tiny_model(path, spec);
    const TransformerOptions to = tiny_transformer(path);  // 4-token chunks
    std::unique_ptr<Transformer> tr = Transformer::load(to);
    const std::vector<int32_t> prompt = random_tokens(20, tr->n_vocab(), 23);

    GenerationParams gp = greedy(4);
    int polls = 0;
    gp.should_cancel = [&polls] { return ++polls > 2; };  // two of the five chunks run
    bool emitted = false;
    GenerationStats st = tr->generate(prompt, gp, [&emitted](std::string_view) {
        emitted = true;
        return true;
    });
    CHECK_EQ(st.finish_reason, std::string("cancelled"));
    CHECK_EQ(st.n_generated, 0);
    CHECK_EQ(st.n_decode, 0);
    CHECK_EQ(polls, 3);
    CHECK(!emitted);

    // The next request reuses the two finished chunks and matches a fresh model.
    gp.should_cancel = nullptr;
    std::string text;
    st = run_generate(*tr, prompt, gp, &text);
    CHECK_EQ(st.n_cached, 8);
    CHECK_EQ(st.n_generated, 4);
    CHECK_EQ(st.finish_reason, std::string("length"));
    std::unique_ptr<Transformer> fresh = Transformer::load(to);
    std::string fresh_text;
    const GenerationStats fst = run_generate(*fresh, prompt, gp, &fresh_text);
    CHECK_EQ(text, fresh_text);
    const int end = st.n_prompt + st.n_decode;
    CHECK_EQ(end, fst.n_prompt + fst.n_decode);
    CHECK(same_bits(probe_logits(*tr, end, prompt[0]), probe_logits(*fresh, end, prompt[0])));

    // Cancelling between decode steps keeps the tokens already produced.
    polls = 0;
    gp.should_cancel = [&polls] { return ++polls > 2; };  // the last prompt token, then one decode step
    st = run_generate(*fresh, prompt, gp);
    CHECK_EQ(st.finish_reason, std::string("cancelled"));
    CHECK_EQ(st.n_generated, 2);
    CHECK_EQ(st.n_decode, 1);
    std::remove(path.c_str());
}

TEST_CASE("model: OpenCL backend matches the FP64 reference (prefill, decode, long context)") {
    if (!try_opencl()) return;
    for (const std::string arch : {"llama", "qwen2"}) {
        TinyModelSpec spec;
        spec.arch = arch;
        spec.biases = arch == "qwen2";
        spec.tied = arch == "qwen2";
        spec.rope_freqs = arch == "llama";
        // Untied Q4_0 table (embed_q4_0) and a tied Q6_K table shared with the output (embed_q6).
        spec.embd_type = arch == "llama" ? GgmlType::Q4_0 : GgmlType::Q6_K;
        spec.seed = 99;
        const std::string path = temp_path("tiny-gpu-" + arch + ".gguf");
        write_tiny_model(path, spec);
        const auto model = Model::load(path);
        const std::vector<int32_t> tokens = random_tokens(20, model->config().n_vocab, 8);
        const std::vector<double> ref = reference_logits(*model, tokens);
        BackendOptions bo;
        bo.n_ctx = 300;  // attention spans more than one 256-key chunk below
        bo.max_batch = 16;
        const auto gpu = create_backend(BackendKind::OpenCL, *model, bo);
        std::vector<float> prefill(static_cast<size_t>(model->config().n_vocab));
        gpu->forward(tokens.data(), 13, 0, nullptr);  // partial attention and GEMM tiles in both chunks
        gpu->forward(tokens.data() + 13, 7, 13, prefill.data());
        expect(compare(prefill.data(), ref.data(), prefill.size()), 2e-2, 0.9995, arch + ": opencl prefill vs FP64");
        CHECK_EQ(cpu::argmax(prefill.data(), static_cast<int64_t>(prefill.size())), argmax_d(ref));

        const auto gpu2 = create_backend(BackendKind::OpenCL, *model, bo);
        std::vector<float> step(prefill.size());
        for (size_t i = 0; i < tokens.size(); ++i) gpu2->forward(&tokens[i], 1, static_cast<int>(i), step.data());
        const std::vector<double> pre(prefill.begin(), prefill.end());
        expect(compare(step.data(), pre.data(), step.size()), 5e-3, 0.99999, arch + ": opencl decode vs opencl prefill");
        CHECK_EQ(gpu2->forward_argmax(&tokens[0], 1, static_cast<int>(tokens.size())),
                 [&] {
                     gpu->forward(&tokens[0], 1, static_cast<int>(tokens.size()), step.data());
                     return cpu::argmax(step.data(), static_cast<int64_t>(step.size()));
                 }());

        // Long context: prefill in 13-token chunks (partial query tiles across 64-key blocks), then
        // decode past the 256-key chunk of the single-token attention.
        const std::vector<int32_t> long_tokens = random_tokens(280, model->config().n_vocab, 9);
        const std::vector<double> long_ref = reference_logits(*model, long_tokens);
        const auto gpu3 = create_backend(BackendKind::OpenCL, *model, bo);
        int pos = 0;
        while (pos < 270) {
            const int n = std::min(13, 270 - pos);
            gpu3->forward(long_tokens.data() + pos, n, pos, nullptr);
            pos += n;
        }
        for (; pos < 280; ++pos) gpu3->forward(&long_tokens[static_cast<size_t>(pos)], 1, pos, step.data());
        expect(compare(step.data(), long_ref.data(), step.size()), 3e-2, 0.999, arch + ": opencl 280-token context vs FP64");
    }
}

int main() { return run_all(); }
