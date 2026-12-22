// fenrir-bench: hardware roofline, model pp/tg benchmark and CPU/OpenCL parity.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "basalt/basalt_file.hpp"
#include "basalt/stq_kernels.hpp"
#include "cli.hpp"
#include "common/cpu_info.hpp"
#include "common/fp16.hpp"
#include "common/log.hpp"
#include "common/thread_pool.hpp"
#include "common/timer.hpp"
#include "cpu/cpu_kernels.hpp"
#include "engine/transformer.hpp"
#include "model/quant.hpp"
#include "opencl/kernels_cl.hpp"
#include "opencl/opencl_backend.hpp"
#include "opencl/opencl_context.hpp"
#include "opencl/repack.hpp"

using namespace fenrir;

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: fenrir-bench                       hardware roofline (bandwidth, Q4_0 decode GEMV and prefill GEMM,\n"
                 "                                          STQ-PAIR1 expert GEMV)\n"
                 "       fenrir-bench -m model.gguf [opts]  prompt processing (pp) and generation (tg) speed\n"
                 "       fenrir-bench -m model.basalt [opts] the same for a .basalt pack, with expert cache hit rates\n"
                 "       fenrir-bench -m model.gguf --parity [--prompt TEXT] [-n N] [gates]\n"
                 "       fenrir-bench -m model.gguf --perplexity FILE [-c N] [-b N] [--chunks N]\n\n"
                 "%s"
                 "  -p, --n-prompt N       prompt tokens for pp (default: 256)\n"
                 "  -n, --n-gen N          tokens for tg, or parity decode steps (default: 64)\n"
                 "  -r, --repetitions N    runs per test (default: 3)\n"
                 "  --backend all          benchmark every available backend (default with -m)\n"
                 "\n"
                 "parity: OpenCL against the CPU backend, teacher-forced with the CPU's greedy tokens\n"
                 "  --parity               run the gate; exit status 0 = PASS, 2 = FAIL\n"
                 "  --prompt TEXT          prompt (every prompt position is compared too)\n"
                 "  --min-cos X            minimum cosine similarity of the logits per position (default: 0.995)\n"
                 "  --max-abs X            maximum |logit difference| per position (default: 2.0)\n"
                 "  --min-agree X          minimum fraction of positions with the same top-1 token (default: 0.85)\n"
                 "  --tie-margin X         top-1 may differ only where the CPU's top-2 gap is below X (default: 1.0)\n"
                 "\n"
                 "perplexity: llama-perplexity's method (BOS per chunk, second half of each chunk scored)\n"
                 "  --perplexity FILE      text file to score with the -c context (default 512 here)\n"
                 "  --chunks N             score at most N chunks (default: all)\n",
                 tools::kCommonUsage);
}

struct Parity {
    float max_abs = 0.0f;
    double cosine = 0.0;
};

Parity compare(const float* got, const double* ref, size_t n) {
    Parity p;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        p.max_abs = std::max(p.max_abs, static_cast<float>(std::fabs(got[i] - ref[i])));
        dot += got[i] * ref[i];
        ng += static_cast<double>(got[i]) * got[i];
        nr += ref[i] * ref[i];
    }
    p.cosine = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
    return p;
}

// Random STQ-PAIR1 matrix shaped like a Qwen4-35B-A3B routed-expert gate
// (512 x 2048 at rate 40, 2.5 bits per weight) with an already prepared
// activation, and its FP64 product with the exact fp16 weights.
struct StqProblem {
    static constexpr int kIn = 2048;
    static constexpr int kOut = 512;
    static constexpr int kRate = 40;
    std::vector<uint8_t> w;
    std::vector<float> x;
    std::vector<double> ref;

    StqProblem() {
        std::mt19937 rng(4321);
        std::uniform_int_distribution<int> byte(0, 255);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        w.resize(static_cast<size_t>(basalt::stq_matrix_bytes(kRate, kIn, kOut)));
        for (uint8_t& b : w) b = static_cast<uint8_t>(byte(rng));
        x.resize(kIn);
        for (float& v : x) v = nd(rng);
        std::vector<float> inner(static_cast<size_t>(kIn) * kOut);
        basalt::stq_dequant(w.data(), kIn, kOut, kRate, inner.data());
        ref.resize(kOut);
        for (int r = 0; r < kOut; ++r) {
            double acc = 0.0;
            for (int k = 0; k < kIn; ++k) acc += static_cast<double>(inner[static_cast<size_t>(r) * kIn + k]) * x[static_cast<size_t>(k)];
            ref[static_cast<size_t>(r)] = acc;
        }
    }
    double bytes() const { return static_cast<double>(w.size()); }
    int copies() const { return static_cast<int>((128ull << 20) / w.size()) + 1; }
};

// Random Q4_0 matrix shaped like a 7B FFN projection (M=11008, K=4096).
struct GemvProblem {
    static constexpr int kM = 11008;
    static constexpr int kK = 4096;
    std::vector<BlockQ4_0> w;
    std::vector<float> x;
    std::vector<uint16_t> x_half;
    std::vector<double> ref_f32x;   // reference with fp32 activations
    std::vector<double> ref_f16x;   // reference with fp16-rounded activations (what the GPU sees)
    GgufTensor tensor;

    GemvProblem() {
        std::mt19937 rng(1234);
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
        w.resize(static_cast<size_t>(kM) * kK / kQK);
        for (BlockQ4_0& b : w) {
            b.d = fp32_to_fp16(unit(rng) * 0.05f);
            for (uint8_t& q : b.qs) q = static_cast<uint8_t>(byte(rng));
        }
        x.resize(kK);
        x_half.resize(kK);
        for (int i = 0; i < kK; ++i) {
            x[static_cast<size_t>(i)] = unit(rng);
            x_half[static_cast<size_t>(i)] = fp32_to_fp16(x[static_cast<size_t>(i)]);
        }
        tensor.name = "bench.q4_0";
        tensor.raw_type = static_cast<uint32_t>(GgmlType::Q4_0);
        tensor.type = GgmlType::Q4_0;
        tensor.n_dims = 2;
        tensor.ne[0] = kK;
        tensor.ne[1] = kM;
        tensor.data = reinterpret_cast<const uint8_t*>(w.data());
        tensor.nbytes = w.size() * sizeof(BlockQ4_0);

        ref_f32x.resize(kM);
        ref_f16x.resize(kM);
        std::vector<float> row(kK);
        for (int r = 0; r < kM; ++r) {
            dequantize_row(GgmlType::Q4_0, tensor.row(r), row.data(), kK);
            double a = 0.0, b = 0.0;
            for (int i = 0; i < kK; ++i) {
                a += static_cast<double>(row[static_cast<size_t>(i)]) * x[static_cast<size_t>(i)];
                b += static_cast<double>(row[static_cast<size_t>(i)]) * fp16_to_fp32(x_half[static_cast<size_t>(i)]);
            }
            ref_f32x[static_cast<size_t>(r)] = a;
            ref_f16x[static_cast<size_t>(r)] = b;
        }
    }
    double bytes() const { return static_cast<double>(tensor.nbytes); }
    // Copies of the matrix cycled by the timing loops: a working set of at
    // least 128 MiB, so large last-level caches cannot serve repeated runs.
    int copies() const { return static_cast<int>((128ull << 20) / tensor.nbytes) + 1; }
};

void cpu_roofline(int threads) {
    ThreadPool pool(threads > 0 ? threads : default_thread_count());
    std::printf("== CPU (%d threads on performance cores)\n", pool.size());

    // Streaming read bandwidth over 512 MiB.
    const size_t n = 512ull * 1024 * 1024 / sizeof(float);
    std::vector<float> data(n, 1.0f);
    std::vector<double> partial(static_cast<size_t>(pool.size()) * 16, 0.0);
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        const double t0 = now_seconds();
        pool.parallel_for(static_cast<int64_t>(n), 1 << 20, [&](int64_t b, int64_t e, int t) {
            float acc[8] = {};
            for (int64_t i = b; i + 8 <= e; i += 8) {
                for (int j = 0; j < 8; ++j) acc[j] += data[static_cast<size_t>(i + j)];
            }
            double s = 0.0;
            for (float a : acc) s += a;
            partial[static_cast<size_t>(t) * 16] += s;
        });
        best = std::min(best, now_seconds() - t0);
    }
    volatile double sink = partial[0];  // keeps the reads observable
    (void)sink;
    std::printf("  read bandwidth           %7.2f GB/s\n", static_cast<double>(n * sizeof(float)) / best / 1e9);

    // Production Q4_0 GEMV (sdot over Q8 activations).
    const GemvProblem prob;
    cpu::QuantizedRows xq;
    xq.quantize(prob.x.data(), 1, GemvProblem::kK, nullptr);
    std::vector<float> y(GemvProblem::kM);
    cpu::matmul(prob.tensor, prob.x.data(), xq, 1, y.data(), nullptr, pool);
    const Parity p = compare(y.data(), prob.ref_f32x.data(), y.size());
    const std::vector<std::vector<BlockQ4_0>> copies(static_cast<size_t>(prob.copies() - 1), prob.w);
    std::vector<GgufTensor> tensors(static_cast<size_t>(prob.copies()), prob.tensor);
    for (size_t c = 1; c < tensors.size(); ++c) tensors[c].data = reinterpret_cast<const uint8_t*>(copies[c - 1].data());
    for (const GgufTensor& t : tensors) cpu::matmul(t, prob.x.data(), xq, 1, y.data(), nullptr, pool);
    const int iters = 30;
    const double t0 = now_seconds();
    for (int i = 0; i < iters; ++i) {
        cpu::matmul(tensors[static_cast<size_t>(i) % tensors.size()], prob.x.data(), xq, 1, y.data(), nullptr, pool);
    }
    const double dt = (now_seconds() - t0) / iters;
    std::printf("  Q4_0 GEMV %dx%d         %7.2f GB/s  (%.3f ms)  parity vs FP64: max_abs %.5f, cos %.6f\n",
                GemvProblem::kM, GemvProblem::kK, prob.bytes() / dt / 1e9, dt * 1e3, p.max_abs, p.cosine);

    // STQ-PAIR1 routed-expert GEMV (.basalt packs): 15-bit activations, exact integer decode.
    {
        const StqProblem sp;
        static basalt::StqAct act;
        basalt::stq_quantize(sp.x.data(), StqProblem::kIn, act);
        const std::vector<std::vector<uint8_t>> mats(static_cast<size_t>(sp.copies()), sp.w);
        std::vector<float> ys(StqProblem::kOut);
        const auto run = [&](const std::vector<uint8_t>& w) {
            pool.parallel_for(StqProblem::kOut, 64, [&](int64_t b, int64_t e, int) {
                basalt::stq_pair1_rows(w.data(), StqProblem::kIn, StqProblem::kRate, act, ys.data(), static_cast<int>(b),
                                       static_cast<int>(e));
            });
        };
        run(mats[0]);
        const Parity ps = compare(ys.data(), sp.ref.data(), ys.size());
        for (const auto& m : mats) run(m);
        const int stq_iters = 200;
        const double ts = now_seconds();
        for (int i = 0; i < stq_iters; ++i) run(mats[static_cast<size_t>(i) % mats.size()]);
        const double dts = (now_seconds() - ts) / stq_iters;
        std::printf("  STQ-PAIR1 GEMV %dx%d r%d  %7.2f GB/s  (%.3f ms, %.2f Gweights/s)  parity vs FP64: max_abs %.5f, cos %.6f  [%s]\n",
                    StqProblem::kOut, StqProblem::kIn, StqProblem::kRate, sp.bytes() / dts / 1e9, dts * 1e3,
                    static_cast<double>(StqProblem::kIn) * StqProblem::kOut / dts / 1e9, ps.max_abs, ps.cosine,
                    basalt::stq_neon_enabled() ? "NEON" : "portable");
    }
}

void opencl_roofline() {
    std::unique_ptr<cl::Context> ctx;
    try {
        ctx = cl::Context::create();
    } catch (const std::exception& e) {
        std::printf("== OpenCL: unavailable (%s)\n", e.what());
        return;
    }
    const cl::DeviceInfo& dev = ctx->info();
    std::printf("== OpenCL: %s\n", dev.name.c_str());
    std::printf("  library    %s\n  platform   %s\n  driver     %s\n  version    %s / %s\n", cl::loaded_library().c_str(),
                dev.platform.c_str(), dev.driver_version.c_str(), dev.device_version.c_str(), dev.c_version.c_str());
    std::printf("  CUs %u @ %u MHz, global %.2f GiB, max alloc %.2f GiB, local %llu KiB\n", dev.compute_units,
                dev.clock_mhz, static_cast<double>(dev.global_mem) / (1u << 30), static_cast<double>(dev.max_alloc) / (1u << 30),
                static_cast<unsigned long long>(dev.local_mem / 1024));
    std::printf("  cl_khr_fp16 %s, cl_khr_subgroups %s, cl_qcom_dot_product8 %s\n", dev.fp16 ? "yes" : "no",
                dev.subgroups ? "yes" : "no", dev.qcom_dot ? "yes" : "no");

    ctx->build(kKernelSource, opencl_build_options(dev, 64));

    // Streaming read bandwidth over 256 MiB.
    {
        const size_t bytes = std::min<size_t>(256ull << 20, dev.max_alloc);
        const auto n4 = static_cast<int32_t>(bytes / 16);
        std::vector<float> host(bytes / 4, 1.0f);
        cl::Buffer src = ctx->buffer(bytes, cl::CL_MEM_READ_ONLY);
        ctx->write(src, host.data(), bytes);
        const size_t global = static_cast<size_t>(std::max<cl::cl_uint>(1, dev.compute_units)) * 4096;
        cl::Buffer out = ctx->buffer(global * sizeof(float));
        cl::Kernel k = ctx->kernel("stream_read_f32");
        ctx->args(k, src, n4, out);
        const size_t local = std::min<size_t>(256, k.max_work_group());
        ctx->launch(k, 1, &global, &local);
        ctx->finish();
        const int iters = 20;
        const double t0 = now_seconds();
        for (int i = 0; i < iters; ++i) ctx->launch(k, 1, &global, &local);
        ctx->finish();
        const double dt = (now_seconds() - t0) / iters;
        std::printf("  read bandwidth           %7.2f GB/s\n", static_cast<double>(bytes) / dt / 1e9);
    }

    // Production Q4_0 kernels on the production repack: the decode GEMV and the prefill GEMM.
    {
        const GemvProblem prob;
        constexpr int kM = GemvProblem::kM;
        constexpr int kK = GemvProblem::kK;
        const PackedShard packed = repack_rows(prob.tensor, 0, kM, nullptr);
        std::vector<cl::Buffer> qs, d;
        for (int c = 0; c < prob.copies(); ++c) {
            qs.push_back(ctx->buffer(packed.qs.size(), cl::CL_MEM_READ_ONLY));
            d.push_back(ctx->buffer(packed.d.size(), cl::CL_MEM_READ_ONLY));
            ctx->write(qs.back(), packed.qs.data(), packed.qs.size());
            ctx->write(d.back(), packed.d.data(), packed.d.size());
        }
        const auto rows_pad = static_cast<int32_t>(packed.rows_pad);
        const auto nb = static_cast<int32_t>(packed.nb);
        const auto no_bias = static_cast<cl::cl_mem>(nullptr);

        cl::Buffer x = ctx->buffer(prob.x_half.size() * 2, cl::CL_MEM_READ_ONLY);
        cl::Buffer y = ctx->buffer(static_cast<size_t>(kM) * 4);
        ctx->write(x, prob.x_half.data(), prob.x_half.size() * 2);
        cl::Kernel k = ctx->kernel("gemv_q4_0_u4_f16");
        const size_t global = static_cast<size_t>(packed.rows_pad);
        size_t local = kMatmulLocalSize;
        while (local > k.max_work_group()) local /= 2;
        const auto launch = [&](size_t c) {
            ctx->args(k, qs[c], d[c], x, y, no_bias, kM, rows_pad, nb, 0, 0);
            ctx->launch(k, 1, &global, &local);
        };
        launch(0);
        std::vector<float> out(kM);
        ctx->read(y, out.data(), out.size() * 4);
        const Parity p = compare(out.data(), prob.ref_f16x.data(), out.size());
        for (size_t c = 0; c < qs.size(); ++c) launch(c);
        ctx->finish();
        const int iters = 60;
        const double t0 = now_seconds();
        for (int i = 0; i < iters; ++i) launch(static_cast<size_t>(i) % qs.size());
        ctx->finish();
        const double dt = (now_seconds() - t0) / iters;
        std::printf("  Q4_0 GEMV %dx%d         %7.2f GB/s  (%.3f ms)  parity vs FP64: max_abs %.5f, cos %.6f  [gemv_q4_0_u4_f16, wg %zu%s]\n",
                    kM, kK, prob.bytes() / dt / 1e9, dt * 1e3, p.max_abs, p.cosine, local,
                    dev.fp16 ? ", fp16 math" : ", fp32 math");

        // Prefill GEMM: a 64-token prompt chunk through the tiled kernel, launched as the backend does.
        constexpr int kTokens = 64;
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
        std::vector<uint16_t> xt(static_cast<size_t>(kTokens) * kK);
        for (uint16_t& h : xt) h = fp32_to_fp16(unit(rng));
        const int checked[] = {0, kTokens / 2, kTokens - 1};
        std::vector<std::vector<float>> xc;
        for (const int t : checked) {
            xc.emplace_back(kK);
            for (int i = 0; i < kK; ++i) xc.back()[static_cast<size_t>(i)] = fp16_to_fp32(xt[static_cast<size_t>(t) * kK + static_cast<size_t>(i)]);
        }
        std::vector<std::vector<double>> want(std::size(checked), std::vector<double>(kM));
        std::vector<float> row(kK);
        for (int r = 0; r < kM; ++r) {
            dequantize_row(GgmlType::Q4_0, prob.tensor.row(r), row.data(), kK);
            for (size_t c = 0; c < std::size(checked); ++c) {
                double s = 0.0;
                for (int i = 0; i < kK; ++i) s += static_cast<double>(row[static_cast<size_t>(i)]) * xc[c][static_cast<size_t>(i)];
                want[c][static_cast<size_t>(r)] = s;
            }
        }
        cl::Buffer xg = ctx->buffer(xt.size() * 2, cl::CL_MEM_READ_ONLY);
        cl::Buffer yg = ctx->buffer(static_cast<size_t>(kTokens) * kM * 4);
        ctx->write(xg, xt.data(), xt.size() * 2);
        cl::Kernel kg = ctx->kernel("gemm_q4_0_u4_f16");
        size_t gemm_local = kMatmulLocalSize;
        while (gemm_local > kg.max_work_group()) gemm_local /= 2;
        const GemmLaunch g = gemm_launch(packed.rows_pad, kTokens, gemm_local, dev.compute_units);
        const auto launch_gemm = [&](size_t c) {
            ctx->args(kg, qs[c], d[c], xg, yg, no_bias, kM, rows_pad, nb, 0, kTokens, kM, 0);
            ctx->launch(kg, 2, g.global, g.local);
        };
        launch_gemm(0);
        std::vector<float> got(static_cast<size_t>(kTokens) * kM);
        ctx->read(yg, got.data(), got.size() * 4);
        Parity pg{0.0f, 1.0};
        for (size_t c = 0; c < std::size(checked); ++c) {
            const Parity pc = compare(got.data() + static_cast<size_t>(checked[c]) * kM, want[c].data(), kM);
            pg.max_abs = std::max(pg.max_abs, pc.max_abs);
            pg.cosine = std::min(pg.cosine, pc.cosine);
        }
        for (size_t c = 0; c < qs.size(); ++c) launch_gemm(c);
        ctx->finish();
        const int gemm_iters = 10;
        const double t1 = now_seconds();
        for (int i = 0; i < gemm_iters; ++i) launch_gemm(static_cast<size_t>(i) % qs.size());
        ctx->finish();
        const double dt_gemm = (now_seconds() - t1) / gemm_iters;
        std::printf("  Q4_0 GEMM %dx%dx%d   %7.1f GFLOP/s (%.3f ms, %.1fx the GEMV per token)  parity vs FP64: max_abs %.5f, "
                    "cos %.6f  [gemm_q4_0_u4_f16, wg %zux%zu, %zu token tiles]\n",
                    kM, kK, kTokens, 2.0 * kM * kK * kTokens / dt_gemm / 1e9, dt_gemm * 1e3, dt * kTokens / dt_gemm,
                    pg.max_abs, pg.cosine, g.local[0], g.local[1], g.global[1] / g.local[1]);
    }

    // STQ-PAIR1 routed-expert GEMV (.basalt packs) on fp32 activations.
    {
        cl::Kernel k = ctx->kernel("gemv_stq_pair1_f32");
        if (k.max_work_group() < 128) {
            std::printf("  STQ-PAIR1 GEMV: skipped (work-groups of %zu < 128)\n", k.max_work_group());
            return;
        }
        const StqProblem sp;
        std::vector<cl::Buffer> mats;
        for (int c = 0; c < sp.copies(); ++c) {
            mats.push_back(ctx->buffer(sp.w.size(), cl::CL_MEM_READ_ONLY));
            ctx->write(mats.back(), sp.w.data(), sp.w.size());
        }
        cl::Buffer x = ctx->buffer(sp.x.size() * 4, cl::CL_MEM_READ_ONLY);
        cl::Buffer y = ctx->buffer(static_cast<size_t>(StqProblem::kOut) * 4);
        ctx->write(x, sp.x.data(), sp.x.size() * 4);
        const size_t global = static_cast<size_t>(StqProblem::kOut / 16) * 128;
        const size_t local = 128;
        const auto launch = [&](size_t c) {
            ctx->args(k, mats[c], x, y, StqProblem::kIn, StqProblem::kRate);
            ctx->launch(k, 1, &global, &local);
        };
        launch(0);
        std::vector<float> out(StqProblem::kOut);
        ctx->read(y, out.data(), out.size() * 4);
        const Parity p = compare(out.data(), sp.ref.data(), out.size());
        for (size_t c = 0; c < mats.size(); ++c) launch(c);
        ctx->finish();
        const int iters = 200;
        const double t0 = now_seconds();
        for (int i = 0; i < iters; ++i) launch(static_cast<size_t>(i) % mats.size());
        ctx->finish();
        const double dt = (now_seconds() - t0) / iters;
        std::printf("  STQ-PAIR1 GEMV %dx%d r%d  %7.2f GB/s  (%.3f ms)  parity vs FP64: max_abs %.5f, cos %.6f  "
                    "[gemv_stq_pair1_f32, wg 128]\n",
                    StqProblem::kOut, StqProblem::kIn, StqProblem::kRate, sp.bytes() / dt / 1e9, dt * 1e3, p.max_abs, p.cosine);
    }
}

struct Sample {
    double mean = 0.0;
    double stddev = 0.0;
};

Sample summarize(const std::vector<double>& v) {
    Sample s;
    for (double x : v) s.mean += x;
    s.mean /= static_cast<double>(v.size());
    for (double x : v) s.stddev += (x - s.mean) * (x - s.mean);
    s.stddev = v.size() > 1 ? std::sqrt(s.stddev / static_cast<double>(v.size() - 1)) : 0.0;
    return s;
}

// Routed-expert cache counters between two snapshots.
struct CacheDelta {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes = 0;

    void add(const basalt::CacheStats& before, const basalt::CacheStats& after) {
        hits += after.hits - before.hits;
        misses += after.misses - before.misses;
        bytes += after.bytes_read - before.bytes_read;
    }
    std::string summary(double tokens) const {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "hit rate %5.1f%%, %7.1f MiB/token streamed",
                      hits + misses > 0 ? 100.0 * static_cast<double>(hits) / static_cast<double>(hits + misses) : 0.0,
                      static_cast<double>(bytes) / (1024.0 * 1024.0) / std::max(1.0, tokens));
        return buf;
    }
};

void model_bench(const tools::CommonArgs& common, const std::vector<BackendKind>& kinds, int n_prompt, int n_gen, int reps) {
    const bool basalt_pack = basalt::is_basalt_file(common.model);
    std::printf("| %-28s | %9s | %-7s | %7s | %20s | %9s |\n", "model", "size", "backend", "test", "t/s", "GB/s");
    std::printf("| %.28s | %.9s | %.7s | %.7s | %.20s | %.9s |\n", "------------------------------", "----------",
                "--------", "--------", "---------------------", "----------");
    for (const BackendKind kind : kinds) {
        const char* label = basalt_pack ? "basalt" : backend_name(kind);
        TransformerOptions options;
        options.model_path = common.model;
        options.backend = kind;
        options.backend_options = tools::backend_options(common);
        std::unique_ptr<Transformer> tr;
        try {
            tr = Transformer::load(options);
        } catch (const std::exception& e) {
            std::printf("| %-28s | %9s | %-7s | skipped: %s\n", "", "", label, e.what());
            continue;
        }
        if (!basalt_pack && tr->backend().kind() != kind) {
            // The model has no kernels for the requested backend and fell back.
            std::printf("| %-28s | %9s | %-7s | skipped: the model runs on %s only\n", "", "", label,
                        backend_name(tr->backend().kind()));
            continue;
        }
        const std::string name = tr->name().substr(0, 28);
        const double size_mib = static_cast<double>(tr->file_bytes()) / (1024.0 * 1024.0);
        log::info("%s: %s", label, tr->backend().description().c_str());

        tr->bench_prefill(std::min(n_prompt, 16));  // warm-up: kernels, caches, page-in
        tr->bench_decode(4);

        const auto cache = [&tr] { return tr->backend().expert_cache_stats().value_or(basalt::CacheStats{}); };
        CacheDelta pp_cache, tg_cache;
        std::vector<double> pp, tg;
        for (int r = 0; r < reps; ++r) {
            const basalt::CacheStats c0 = cache();
            pp.push_back(n_prompt / tr->bench_prefill(n_prompt));
            pp_cache.add(c0, cache());
            tr->bench_prefill(1);
            const basalt::CacheStats c1 = cache();
            tg.push_back(n_gen / tr->bench_decode(n_gen));
            tg_cache.add(c1, cache());
        }
        const Sample spp = summarize(pp);
        const Sample stg = summarize(tg);
        const double gbps = stg.mean * static_cast<double>(tr->backend().decode_bytes()) / 1e9;
        char test[32];
        std::snprintf(test, sizeof(test), "pp%d", n_prompt);
        std::printf("| %-28s | %5.0f MiB | %-7s | %7s | %11.2f ± %6.2f | %9s |\n", name.c_str(), size_mib, label, test,
                    spp.mean, spp.stddev, "");
        std::snprintf(test, sizeof(test), "tg%d", n_gen);
        std::printf("| %-28s | %5.0f MiB | %-7s | %7s | %11.2f ± %6.2f | %9.2f |\n", name.c_str(), size_mib, label, test,
                    stg.mean, stg.stddev, gbps);
        if (const std::optional<basalt::CacheStats> cs = tr->backend().expert_cache_stats()) {
            std::printf("  experts pp%d: %s\n", n_prompt, pp_cache.summary(static_cast<double>(n_prompt) * reps).c_str());
            std::printf("  experts tg%d: %s\n", n_gen, tg_cache.summary(static_cast<double>(n_gen) * reps).c_str());
            std::printf("  expert cache: %u/%u blobs in %.0f MiB\n", cs->slots_used, cs->slots_cap,
                        static_cast<double>(cs->slab_bytes) / (1024.0 * 1024.0));
        }
        std::fflush(stdout);
    }
}

struct ParityGates {
    float min_cosine = 0.995f;
    float max_abs = 2.0f;
    float min_agree = 0.85f;
    float tie_margin = 1.0f;
};

// Runs the same tokens through the CPU (reference) and OpenCL backends and
// compares the logits of every prompt position and of `steps` decode steps
// that feed both backends the CPU's greedy token. The verdict is printed
// against explicit gates.
int parity(const tools::CommonArgs& common, const std::string& prompt, int steps, const ParityGates& gates) {
    if (basalt::is_basalt_file(common.model)) {
        throw std::invalid_argument("--parity compares the CPU and OpenCL backends of a GGUF model; .basalt packs run on "
                                    "the CPU engine only (use --perplexity to check one)");
    }
    const auto model = Model::load(common.model);
    BackendOptions bo = tools::backend_options(common);
    bo.n_ctx = std::min(resolve_context(bo.n_ctx, model->config().n_ctx_train), 2048);
    const auto cpu = create_backend(BackendKind::Cpu, *model, bo);
    const auto gpu = create_backend(BackendKind::OpenCL, *model, bo);
    log::info("reference: %s", cpu->description().c_str());
    log::info("candidate: %s", gpu->description().c_str());

    const Tokenizer& tk = model->tokenizer();
    std::vector<int32_t> tokens = tk.encode(prompt, tk.add_bos(), true);
    if (tokens.empty()) throw std::invalid_argument("empty --prompt");
    const auto n_vocab = static_cast<size_t>(model->config().n_vocab);
    const auto n_prompt = static_cast<int>(tokens.size());
    if (n_prompt + steps > bo.n_ctx) throw std::invalid_argument("prompt + steps exceed the context");

    int positions = 0, agree = 0, decisive = 0, ties = 0;
    double worst_cos = 1.0, worst_abs = 0.0;
    std::printf("%-6s %5s %8s %9s %9s %8s %10s %11s\n", "phase", "pos", "token", "cpu_top1", "gpu_top1", "margin",
                "max_abs", "cosine");
    const auto check = [&](const char* phase, int pos, const float* a, const float* b) {
        const Parity p = compare(b, std::vector<double>(a, a + n_vocab).data(), n_vocab);
        const int32_t ca = cpu::argmax(a, static_cast<int64_t>(n_vocab));
        const int32_t ga = cpu::argmax(b, static_cast<int64_t>(n_vocab));
        std::vector<float> top(a, a + n_vocab);
        std::nth_element(top.begin(), top.begin() + 1, top.end(), std::greater<float>());
        const double margin = static_cast<double>(top[0]) - static_cast<double>(top[1]);
        const char* note = "";
        if (ca == ga) {
            ++agree;
        } else if (margin < gates.tie_margin) {
            ++ties;
            note = "  near-tie";
        } else {
            ++decisive;
            note = "  MISMATCH";
        }
        ++positions;
        worst_cos = std::min(worst_cos, p.cosine);
        worst_abs = std::max(worst_abs, static_cast<double>(p.max_abs));
        std::printf("%-6s %5d %8d %9d %9d %8.3f %10.5f %11.7f%s\n", phase, pos, tokens[static_cast<size_t>(pos)], ca, ga,
                    margin, p.max_abs, p.cosine, note);
        return ca;
    };

    // Prompt: every position, through the batched (GEMM) path.
    std::vector<float> a(static_cast<size_t>(bo.max_batch) * n_vocab), b(a.size());
    int32_t next = 0;
    for (int i = 0; i < n_prompt; i += bo.max_batch) {
        const int m = std::min(bo.max_batch, n_prompt - i);
        cpu->forward_all(tokens.data() + i, m, i, a.data());
        gpu->forward_all(tokens.data() + i, m, i, b.data());
        for (int j = 0; j < m; ++j) next = check("prompt", i + j, a.data() + j * n_vocab, b.data() + j * n_vocab);
    }
    // Decode: one token at a time (GEMV path), both fed the CPU's greedy choice.
    for (int step = 0; step < steps; ++step) {
        const int pos = static_cast<int>(tokens.size());
        tokens.push_back(next);
        cpu->forward(&tokens.back(), 1, pos, a.data());
        gpu->forward(&tokens.back(), 1, pos, b.data());
        next = check("decode", pos, a.data(), b.data());
    }

    const double agreement = static_cast<double>(agree) / positions;
    const bool cos_ok = worst_cos >= gates.min_cosine;
    const bool abs_ok = worst_abs <= gates.max_abs;
    const bool agree_ok = agreement >= gates.min_agree;
    const bool margin_ok = decisive == 0;
    const bool pass = cos_ok && abs_ok && agree_ok && margin_ok;
    const auto verdict = [](bool ok) { return ok ? "PASS" : "FAIL"; };
    std::printf("\nparity gates: OpenCL vs CPU reference over %d positions (%d prompt + %d decode)\n", positions, n_prompt,
                steps);
    std::printf("  cosine      worst %.7f   >= %.7f   %s\n", worst_cos, gates.min_cosine, verdict(cos_ok));
    std::printf("  max_abs     worst %.5f     <= %.5f     %s\n", worst_abs, gates.max_abs, verdict(abs_ok));
    std::printf("  top-1       %d/%d agree (%.1f%%) >= %.1f%%   %s\n", agree, positions, 100.0 * agreement,
                100.0 * gates.min_agree, verdict(agree_ok));
    std::printf("  margin      %d disagreements with CPU top-2 gap >= %.3f (%d near-ties below it)   %s\n", decisive,
                gates.tie_margin, ties, verdict(margin_ok));
    std::printf("parity %s\n", verdict(pass));
    return pass ? 0 : 2;
}

// log p(token) from logits, computed like llama-perplexity's log_softmax.
double log_softmax(const float* logits, size_t n, int32_t token) {
    float max_logit = logits[0];
    for (size_t i = 1; i < n; ++i) max_logit = std::max(max_logit, logits[i]);
    double sum_exp = 0.0;
    for (size_t i = 0; i < n; ++i) sum_exp += std::exp(logits[i] - max_logit);
    return static_cast<double>(logits[token] - max_logit) - std::log(sum_exp);
}

// Perplexity over consecutive n_ctx-token chunks, scored exactly like
// llama.cpp's llama-perplexity: the text is tokenized once (with BOS when the
// model adds one), every chunk starts from an empty cache with its first
// token replaced by BOS (when the model adds one), and only positions
// [n_ctx/2, n_ctx - 1) are scored, each predicting the next token.
int perplexity(const tools::CommonArgs& common, const std::string& path, int max_chunks) {
    TransformerOptions options;
    options.model_path = common.model;
    options.backend = common.backend;
    options.backend_options = tools::backend_options(common);
    if (common.n_ctx > 0) options.backend_options.max_batch = std::min(options.backend_options.max_batch, common.n_ctx);
    const auto tr = Transformer::load(options);
    Backend* backend = &tr->backend();
    const int n_ctx = backend->n_ctx();
    log::info("%s: %s", tools::device_label(common), backend->description().c_str());

    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::stringstream text;
    text << file.rdbuf();
    const Tokenizer& tk = tr->tokenizer();
    const double t_tok = now_seconds();
    const std::vector<int32_t> tokens = tk.encode(text.str(), tk.add_bos(), false);
    log::info("tokenized %s: %zu tokens in %.2f s", path.c_str(), tokens.size(), now_seconds() - t_tok);
    if (tokens.size() < 2 * static_cast<size_t>(n_ctx)) {
        throw std::runtime_error("need at least " + std::to_string(2 * n_ctx) + " tokens for --ctx " +
                                 std::to_string(n_ctx) + ", the file has " + std::to_string(tokens.size()));
    }
    int n_chunk = static_cast<int>(tokens.size() / static_cast<size_t>(n_ctx));
    if (max_chunks > 0) n_chunk = std::min(n_chunk, max_chunks);
    const int first = n_ctx / 2;
    const auto n_vocab = static_cast<size_t>(tr->n_vocab());
    const int batch = backend->max_batch();
    std::printf("perplexity: %d chunks of %d tokens (scoring the last %d of each), batch %d, %s backend\n", n_chunk,
                n_ctx, n_ctx - first - 1, batch, tools::device_label(common));

    std::vector<float> logits(static_cast<size_t>(batch) * n_vocab);
    std::vector<int32_t> chunk(static_cast<size_t>(n_ctx));
    double nll = 0.0, nll2 = 0.0;
    int64_t count = 0;
    const double t0 = now_seconds();
    for (int c = 0; c < n_chunk; ++c) {
        const auto start = static_cast<size_t>(c) * static_cast<size_t>(n_ctx);
        std::copy(tokens.begin() + static_cast<std::ptrdiff_t>(start),
                  tokens.begin() + static_cast<std::ptrdiff_t>(start + static_cast<size_t>(n_ctx)), chunk.begin());
        if (tk.add_bos()) chunk[0] = tk.bos();
        for (int p0 = 0; p0 < n_ctx; p0 += batch) {
            const int m = std::min(batch, n_ctx - p0);
            if (p0 + m <= first) {  // nothing scored in this batch: fill the cache only
                backend->forward(chunk.data() + p0, m, p0, nullptr);
                continue;
            }
            backend->forward_all(chunk.data() + p0, m, p0, logits.data());
            for (int j = std::max(0, first - p0); j < m && p0 + j < n_ctx - 1; ++j) {
                const double v = -log_softmax(logits.data() + static_cast<size_t>(j) * n_vocab, n_vocab,
                                              chunk[static_cast<size_t>(p0 + j + 1)]);
                nll += v;
                nll2 += v * v;
                ++count;
            }
        }
        if (c == 0) log::info("%.2f s per chunk", now_seconds() - t0);
        std::printf("[%d]%.4f,", c + 1, std::exp(nll / static_cast<double>(count)));
        std::fflush(stdout);
    }
    std::printf("\n");
    const double mean = nll / static_cast<double>(count);
    const double ppl = std::exp(mean);
    const double var = nll2 / static_cast<double>(count) - mean * mean;
    const double err = var > 0.0 ? std::sqrt(var / static_cast<double>(count - 1)) * ppl : 0.0;
    std::printf("Final estimate: PPL = %.4f +/- %.5f\n", ppl, err);
    std::printf("perplexity: %lld tokens scored in %.2f s\n", static_cast<long long>(count), now_seconds() - t0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        tools::CommonArgs common;
        int n_prompt = 256;
        int n_gen = 64;
        int reps = 3;
        bool all_backends = true;
        bool run_parity = false;
        ParityGates gates;
        std::string ppl_file;
        int ppl_chunks = 0;
        bool ctx_given = false;
        std::string prompt = "The quick brown fox jumps over the lazy dog. Memory bandwidth limits token generation because";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--backend" && i + 1 < argc && std::string(argv[i + 1]) == "all") {
                ++i;
                all_backends = true;
                continue;
            }
            if (arg == "--backend") all_backends = false;
            if (arg == "-c" || arg == "--ctx") ctx_given = true;
            if (tools::parse_common(argc, argv, i, common)) continue;
            if (arg == "-p" || arg == "--n-prompt") {
                n_prompt = tools::to_int(tools::next_value(argc, argv, i), "-p");
            } else if (arg == "-n" || arg == "--n-gen") {
                n_gen = tools::to_int(tools::next_value(argc, argv, i), "-n");
            } else if (arg == "-r" || arg == "--repetitions") {
                reps = std::max(1, tools::to_int(tools::next_value(argc, argv, i), "-r"));
            } else if (arg == "--parity") {
                run_parity = true;
            } else if (arg == "--prompt") {
                prompt = tools::next_value(argc, argv, i);
            } else if (arg == "--min-cos") {
                gates.min_cosine = tools::to_float(tools::next_value(argc, argv, i), "--min-cos");
            } else if (arg == "--max-abs") {
                gates.max_abs = tools::to_float(tools::next_value(argc, argv, i), "--max-abs");
            } else if (arg == "--min-agree") {
                gates.min_agree = tools::to_float(tools::next_value(argc, argv, i), "--min-agree");
            } else if (arg == "--tie-margin") {
                gates.tie_margin = tools::to_float(tools::next_value(argc, argv, i), "--tie-margin");
            } else if (arg == "--perplexity") {
                ppl_file = tools::next_value(argc, argv, i);
            } else if (arg == "--chunks") {
                ppl_chunks = tools::to_int(tools::next_value(argc, argv, i), "--chunks");
            } else if (arg == "-h" || arg == "--help") {
                usage();
                return 0;
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        log::set_verbose(common.verbose);

        if (common.model.empty()) {
            cpu_roofline(common.threads);
            opencl_roofline();
            return 0;
        }
        if (run_parity) return parity(common, prompt, n_gen, gates);
        if (!ppl_file.empty()) {
            if (!ctx_given) common.n_ctx = 512;  // llama-perplexity's customary context
            return perplexity(common, ppl_file, ppl_chunks);
        }
        std::vector<BackendKind> kinds;
        if (basalt::is_basalt_file(common.model)) {
            kinds = {BackendKind::Cpu};  // one engine for .basalt packs
        } else if (all_backends) {
            kinds = {BackendKind::OpenCL, BackendKind::Cpu};
        } else {
            kinds = {common.backend};
        }
        model_bench(common, kinds, n_prompt, n_gen, reps);
        return 0;
    } catch (const std::exception& e) {
        log::error("%s", e.what());
        return 1;
    }
}
