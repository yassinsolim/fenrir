// Numerical parity: CPU kernels and OpenCL kernels against FP64 references,
// and whole-model forward passes against an independent FP64 transformer.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "common/fp16.hpp"
#include "common/thread_pool.hpp"
#include "cpu/cpu_kernels.hpp"
#include "engine/backend.hpp"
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

// Independent FP64 Llama/Qwen2 forward pass; returns the last token's logits.
std::vector<double> reference_logits(const Model& model, const std::vector<int32_t>& tokens) {
    const ModelConfig& c = model.config();
    const int d = c.n_embd, hd = c.head_dim, qd = c.q_dim(), ff = c.n_ff;
    const int group = c.n_head / c.n_head_kv;
    const GgufTensor* freq_factors = model.gguf().find_tensor("rope_freqs.weight");
    const auto f32 = [](const GgufTensor* t) { return reinterpret_cast<const float*>(t->data); };
    const auto rmsnorm = [&](const std::vector<double>& x, const GgufTensor* w) {
        double ss = 0.0;
        for (double v : x) ss += v * v;
        const double s = 1.0 / std::sqrt(ss / d + c.rms_eps);
        std::vector<double> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * s * f32(w)[i];
        return y;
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
        for (int il = 0; il < c.n_layer; ++il) {
            const LayerWeights& l = model.layers()[static_cast<size_t>(il)];
            std::vector<double> xn = rmsnorm(h, l.attn_norm);
            std::vector<double> q = ref_matvec(*l.wq, xn.data(), l.bq);
            std::vector<double> k = ref_matvec(*l.wk, xn.data(), l.bk);
            std::vector<double> v = ref_matvec(*l.wv, xn.data(), l.bv);
            rope(q, c.n_head, static_cast<int>(p));
            rope(k, c.n_head_kv, static_cast<int>(p));
            kc[static_cast<size_t>(il)].push_back(k);
            vc[static_cast<size_t>(il)].push_back(v);
            std::vector<double> att(static_cast<size_t>(qd), 0.0);
            for (int head = 0; head < c.n_head; ++head) {
                const int kvh = head / group;
                std::vector<double> scores(p + 1);
                double mx = -1e300;
                for (size_t j = 0; j <= p; ++j) {
                    double s = 0.0;
                    for (int e = 0; e < hd; ++e) s += q[static_cast<size_t>(head * hd + e)] * kc[static_cast<size_t>(il)][j][static_cast<size_t>(kvh * hd + e)];
                    scores[j] = s / std::sqrt(static_cast<double>(hd));
                    mx = std::max(mx, scores[j]);
                }
                double sum = 0.0;
                for (double& s : scores) sum += (s = std::exp(s - mx));
                for (size_t j = 0; j <= p; ++j) {
                    for (int e = 0; e < hd; ++e) {
                        att[static_cast<size_t>(head * hd + e)] += scores[j] / sum * vc[static_cast<size_t>(il)][j][static_cast<size_t>(kvh * hd + e)];
                    }
                }
            }
            const std::vector<double> o = ref_matvec(*l.wo, att.data(), l.bo);
            for (int i = 0; i < d; ++i) h[static_cast<size_t>(i)] += o[static_cast<size_t>(i)];
            xn = rmsnorm(h, l.ffn_norm);
            const std::vector<double> g = ref_matvec(*l.w_gate, xn.data());
            const std::vector<double> u = ref_matvec(*l.w_up, xn.data());
            std::vector<double> a(static_cast<size_t>(ff));
            for (size_t i = 0; i < a.size(); ++i) a[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
            const std::vector<double> dn = ref_matvec(*l.w_down, a.data());
            for (int i = 0; i < d; ++i) h[static_cast<size_t>(i)] += dn[static_cast<size_t>(i)];
        }
        if (p + 1 == tokens.size()) {
            const std::vector<double> xn = rmsnorm(h, &model.output_norm());
            logits = ref_matvec(model.output(), xn.data());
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
    for (const GgmlType type : {GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0,
                                GgmlType::Q6_K, GgmlType::F16, GgmlType::F32}) {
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
    cpu::attention_head(q.data(), kc.data() + hd, vc.data() + hd, stride, hd, keys, scale, scores.data(), out.data());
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

TEST_CASE("opencl: every matrix kernel matches FP64 (GEMV, GEMM, bias, shards)") {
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
    const int64_t k = 768, m = 200;
    const int n_tok = 11;  // exercises a partial GEMM token tile
    // Half-precision Q4_0 arithmetic on cl_khr_fp16 devices; fp32 accumulation otherwise.
    const double base_tol = ctx->info().fp16 ? 3e-3 : 1e-4;
    for (const GgmlType type : {GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0,
                                GgmlType::Q6_K, GgmlType::F16, GgmlType::F32}) {
        const std::vector<uint8_t> data = random_tensor(type, k, m, rng, 0.1f);
        const GgufTensor w = view_tensor("w", type, k, m, data);
        const GpuFormat format = gpu_format_for(type);
        // F32 matrices are stored as fp16 on the GPU, the only lossy repack.
        const double tol = type == GgmlType::F32 ? std::max(base_tol, 1e-3) : base_tol;
        const auto& names = *std::find_if(std::begin(kernels), std::end(kernels), [&](const auto& e) { return e.format == format; });
        cl::Kernel gemv = ctx->kernel(names.gemv);
        cl::Kernel gemm = ctx->kernel(names.gemm);

        // Activations as the GPU sees them: fp16. The reference uses the same rounded values.
        const std::vector<float> xf = random_vector(static_cast<size_t>(k * n_tok), rng);
        std::vector<uint16_t> xh(xf.size());
        std::vector<double> xr(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) {
            xh[i] = fp32_to_fp16(xf[i]);
            xr[i] = fp16_to_fp32(xh[i]);
        }
        const std::vector<float> bias = random_vector(static_cast<size_t>(m), rng, 0.1f);
        cl::Buffer x = ctx->buffer(xh.size() * 2);
        cl::Buffer b = ctx->buffer(bias.size() * 4);
        cl::Buffer y = ctx->buffer(static_cast<size_t>(m * n_tok) * 4);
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
        // GEMV with 1, 4 and 16 split-K slices and GEMM, writing or accumulating into y.
        const struct {
            bool batched;
            int split;
            bool accumulate;
        } modes[] = {{false, 1, false}, {false, 4, false}, {false, 16, true}, {true, 1, false}, {true, 1, true}};
        for (const auto& mode : modes) {
            const cl::Kernel& kern = mode.batched ? gemm : gemv;
            const int tokens = mode.batched ? n_tok : 1;
            const std::vector<float> y0 = random_vector(static_cast<size_t>(m * tokens), rng);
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
                if (mode.batched) {
                    ctx->arg(kern, i++, static_cast<int32_t>(tokens));
                    ctx->arg(kern, i++, static_cast<int32_t>(m));
                }
                ctx->arg(kern, i++, static_cast<int32_t>(mode.accumulate ? 1 : 0));
                size_t wg = kMatmulLocalSize;  // power of two dividing rows_pad, as the backend picks
                while (wg > kern.max_work_group()) wg /= 2;
                const size_t split = static_cast<size_t>(mode.split);
                const size_t global[2] = {static_cast<size_t>(s.rows_pad),
                                          mode.batched ? static_cast<size_t>((tokens + 7) / 8) : split};
                const size_t local[2] = {mode.batched ? wg : wg / split, mode.batched ? 1 : split};
                ctx->launch(kern, 2, global, local);
            }
            std::vector<float> got(static_cast<size_t>(m * tokens));
            ctx->read(y, got.data(), got.size() * 4);
            for (int t = 0; t < tokens; t += mode.batched ? 5 : 1) {
                std::vector<double> ref = ref_matvec(w, xr.data() + t * k);
                for (int64_t r = 0; r < m; ++r) {
                    ref[static_cast<size_t>(r)] += bias[static_cast<size_t>(r)];
                    if (mode.accumulate) ref[static_cast<size_t>(r)] += y0[static_cast<size_t>(t * m + r)];
                }
                expect(compare(got.data() + t * m, ref.data(), static_cast<size_t>(m)), tol, 0.99999,
                       std::string(mode.batched ? names.gemm : names.gemv) + " " + ggml_type_name(type) +
                           (mode.batched ? "" : " split " + std::to_string(mode.split)) +
                           (mode.accumulate ? " +=" : "") + " t" + std::to_string(t));
            }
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
        gpu->forward(tokens.data(), 16, 0, nullptr);
        gpu->forward(tokens.data() + 16, 4, 16, prefill.data());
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

        // Long context: 280 positions crosses the 256-key attention chunk.
        const std::vector<int32_t> long_tokens = random_tokens(280, model->config().n_vocab, 9);
        const std::vector<double> long_ref = reference_logits(*model, long_tokens);
        const auto gpu3 = create_backend(BackendKind::OpenCL, *model, bo);
        for (int i = 0; i < 280; i += 16) {
            const int n = std::min(16, 280 - i);
            gpu3->forward(long_tokens.data() + i, n, i, i + n == 280 ? step.data() : nullptr);
        }
        expect(compare(step.data(), long_ref.data(), step.size()), 3e-2, 0.999, arch + ": opencl 280-token context vs FP64");
    }
}

int main() { return run_all(); }
