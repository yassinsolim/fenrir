#include "opencl/opencl_backend.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cpu_info.hpp"
#include "common/log.hpp"
#include "common/memory.hpp"
#include "common/thread_pool.hpp"
#include "model/model.hpp"
#include "opencl/kernels_cl.hpp"
#include "opencl/opencl_context.hpp"
#include "opencl/repack.hpp"

namespace fenrir {
namespace {

size_t div_up(size_t a, size_t b) { return (a + b - 1) / b; }

}  // namespace

std::string opencl_build_options(const cl::DeviceInfo& device, int head_dim) {
    std::string options = device.c_major >= 2 ? "-cl-std=CL2.0" : "-cl-std=CL1.2";
    options += " -cl-mad-enable -cl-fast-relaxed-math -DHEAD_DIM=" + std::to_string(head_dim);
    if (device.fp16) options += " -DFENRIR_FP16";
    return options;
}

int gemv_split(int64_t rows, int64_t nb, size_t local_size) {
    const auto rows_pad = static_cast<size_t>((rows + kRowAlign - 1) / kRowAlign * kRowAlign);
    int split = 1;
    while (split < kGemvMaxSplit && split * 2 <= nb && rows_pad * static_cast<size_t>(split) < kGemvTargetItems &&
           local_size / static_cast<size_t>(split * 2) >= kGemvMinRows) {
        split *= 2;
    }
    return split;
}

GemmLaunch gemm_launch(int64_t rows_pad, int n_tokens, size_t local_size, unsigned compute_units) {
    const size_t slots = std::min(kGemmSlots, local_size);
    const size_t rows = local_size / slots;
    const size_t row_groups = static_cast<size_t>(rows_pad) / rows;
    const auto t = static_cast<size_t>(n_tokens);
    size_t tiles = div_up(t, slots * kGemmTokensPerItem);
    const size_t target = kGemmGroupsPerCu * std::max(1u, compute_units);
    if (row_groups * tiles < target) tiles = std::max(tiles, std::min(div_up(target, row_groups), div_up(t, kGemmMinTile)));
    tiles = div_up(t, div_up(t, tiles));  // equal tiles, none of them empty
    return {{static_cast<size_t>(rows_pad), tiles * slots}, {rows, slots}};
}

namespace {

constexpr size_t kReduceLocalMax = 256;  // NORM_WG_MAX / ARGMAX_WG_MAX in the kernel source
constexpr int kOutputRows = 16;          // tokens per logits read-back in forward_all()
constexpr int kFlushLayers = 4;          // submit queued work to the GPU every N layers
constexpr double kMiB = 1024.0 * 1024.0;

size_t pow2_floor(size_t v) {
    size_t p = 1;
    while (p * 2 <= v) p *= 2;
    return p;
}

struct GpuShard {
    int64_t row0 = 0;
    int64_t rows = 0;
    int64_t rows_pad = 0;
    cl::Buffer qs, d, m, hi, sc;
};

// A weight matrix in its GPU layout, split into row shards that each stay
// below CL_DEVICE_MAX_MEM_ALLOC_SIZE.
struct GpuMatrix {
    GpuFormat format = GpuFormat::Q4_0;
    bool has_min = false;
    int64_t k = 0;
    int64_t m = 0;
    int64_t nb = 0;
    int split = 1;  // GEMV split-K slices
    size_t bytes = 0;
    std::vector<GpuShard> shards;
};

struct GpuLayer {
    cl::Buffer attn_norm, ffn_norm, bq, bk, bv, bo;
    GpuMatrix wq, wk, wv, wo, gate, up, down;
    cl::Buffer k_cache, v_cache;  // fp16 [n_ctx][kv_dim]
};

// One kernel launch of the recorded single-token pass. Every step owns its
// kernel object, so buffer arguments are bound once at load; per token only
// the position argument (when the step has one) is updated.
struct Step {
    cl::Kernel kernel;
    cl::cl_uint dims = 1;
    size_t global[3] = {1, 1, 1};
    size_t local[3] = {1, 1, 1};
    bool driver_local = false;  // let the driver pick the work-group size
    int pos_arg = -1;           // argument index set to pos + pos_add before launching
    int pos_add = 0;
    bool flush = false;         // submit the queue after this step
};

const char* gemv_kernel_name(GpuFormat f) {
    switch (f) {
        case GpuFormat::Q4_0: return "gemv_q4_0_u4_f16";
        case GpuFormat::Q8A: return "gemv_q8a";
        case GpuFormat::Q6: return "gemv_q6";
        case GpuFormat::F16: return "gemv_f16";
    }
    return "";
}

const char* gemm_kernel_name(GpuFormat f) {
    switch (f) {
        case GpuFormat::Q4_0: return "gemm_q4_0_u4_f16";
        case GpuFormat::Q8A: return "gemm_q8a";
        case GpuFormat::Q6: return "gemm_q6";
        case GpuFormat::F16: return "gemm_f16";
    }
    return "";
}

const char* embed_kernel_name(GpuFormat f) {
    switch (f) {
        case GpuFormat::Q4_0: return "embed_q4_0";
        case GpuFormat::Q8A: return "embed_q8a";
        case GpuFormat::Q6: return "embed_q6";
        case GpuFormat::F16: return "embed_f16";
    }
    return "";
}

size_t format_index(GpuFormat f) { return static_cast<size_t>(f); }

class OpenClBackend final : public Backend {
public:
    OpenClBackend(const Model& model, const BackendOptions& options);

    BackendKind kind() const override { return BackendKind::OpenCL; }
    std::string description() const override { return "OpenCL " + ctx_->info().summary(); }
    void forward(const int32_t* tokens, int n, int pos, float* logits) override;
    int32_t forward_argmax(const int32_t* tokens, int n, int pos) override;
    void forward_all(const int32_t* tokens, int n, int pos, float* logits) override;
    size_t decode_bytes() const override { return decode_bytes_; }
    size_t memory_bytes() const override { return ctx_->allocated_bytes(); }

private:
    void plan_memory(const BackendOptions& options) const;
    void upload_matrix(const GgufTensor& t, GpuMatrix& out, ThreadPool& pool);
    cl::Buffer upload_vector(const GgufTensor* t);
    void release_host_copy(const GgufTensor& t) const;
    const GpuMatrix& embedding_table() const { return c_.tied_embeddings ? output_ : token_embd_; }

    void check_call(const int32_t* tokens, int n, int pos) const;

    // Argument binding and launch geometry shared by both paths.
    void bind_matmul(const cl::Kernel& k, const GpuMatrix& w, const GpuShard& s, const cl::Buffer& x,
                     const cl::Buffer& y, const cl::Buffer* bias, int n_tokens, bool accumulate) const;
    void matmul_geometry(const GpuMatrix& w, const GpuShard& s, int n_tokens, size_t* global, size_t* local) const;
    void bind_embed(const cl::Kernel& k, const GpuMatrix& table, const GpuShard& s) const;

    // Single-token pass: recorded once, replayed every decode step.
    void record_decode();
    Step& add_step(std::vector<Step>& steps, const char* kernel);
    void add_matmul_steps(std::vector<Step>& steps, const GpuMatrix& w, const cl::Buffer& x, const cl::Buffer& y,
                          const cl::Buffer* bias, bool accumulate);
    void run_steps(std::vector<Step>& steps, int pos);
    void upload_token(int32_t token);

    // Multi-token pass with per-call arguments.
    void run_batch(const int32_t* tokens, int n, int pos);
    void matmul(const GpuMatrix& w, const cl::Buffer& x, const cl::Buffer& y, const cl::Buffer* bias, int n_tokens,
                bool accumulate);
    void rmsnorm(const cl::Buffer& w, int rows, int x_row0);
    void output_rows(int row0, int rows);  // logits_ rows for residual rows [row0, row0 + rows)

    std::unique_ptr<cl::Context> ctx_;  // first member: destroyed after every buffer and kernel
    const Model& model_;
    const ModelConfig& c_;

    cl::Kernel k_gemv_[4], k_gemm_[4], k_embed_[4];  // indexed by GpuFormat
    cl::Kernel k_rmsnorm_, k_rope_, k_kv_update_, k_attn_prefill_, k_swiglu_;
    size_t matmul_local_ = kMatmulLocalSize;  // decode GEMV work-group
    size_t gemm_local_ = kMatmulLocalSize;    // prefill GEMM work-group
    size_t norm_local_ = kReduceLocalMax;
    size_t argmax_local_ = kReduceLocalMax;
    int output_rows_ = 1;

    std::vector<GpuLayer> layers_;
    cl::Buffer out_norm_;
    GpuMatrix output_;
    GpuMatrix token_embd_;  // only when the embeddings are not tied to output_
    cl::Buffer rope_;

    // Activations for up to max_batch tokens; xn_, att_ and h_ are fp16
    // because they feed the matrix kernels.
    cl::Buffer tokens_, x_, xn_, q_, k_, v_, att_, gate_, up_, h_, logits_, argmax_;
    size_t decode_bytes_ = 0;

    std::vector<Step> decode_layers_;  // embedding + every layer for one token
    std::vector<Step> decode_output_;  // final norm + output projection
    std::vector<Step> argmax_steps_;   // argmax over logits_ into argmax_
    int32_t staged_token_ = 0;         // host source of the non-blocking token upload
    bool synced_ = true;               // no queued command still reads host memory
};

OpenClBackend::OpenClBackend(const Model& model, const BackendOptions& options)
    : ctx_(cl::Context::create()), model_(model), c_(model.config()) {
    if (options.n_ctx <= 0 || options.max_batch <= 0) throw std::invalid_argument("n_ctx and max_batch must be > 0");
    n_ctx_ = options.n_ctx;
    max_batch_ = options.max_batch;
    output_rows_ = std::min(kOutputRows, max_batch_);
    const cl::DeviceInfo& dev = ctx_->info();
    log::info("opencl: %s", dev.summary().c_str());
    plan_memory(options);

    ctx_->build(kKernelSource, opencl_build_options(dev, c_.head_dim));
    for (const GpuFormat f : {GpuFormat::Q4_0, GpuFormat::Q8A, GpuFormat::Q6, GpuFormat::F16}) {
        k_gemv_[format_index(f)] = ctx_->kernel(gemv_kernel_name(f));
        k_gemm_[format_index(f)] = ctx_->kernel(gemm_kernel_name(f));
        k_embed_[format_index(f)] = ctx_->kernel(embed_kernel_name(f));
        matmul_local_ = std::min(matmul_local_, pow2_floor(k_gemv_[format_index(f)].max_work_group()));
        gemm_local_ = std::min(gemm_local_, pow2_floor(k_gemm_[format_index(f)].max_work_group()));
    }
    k_rmsnorm_ = ctx_->kernel("rmsnorm_f32");
    k_rope_ = ctx_->kernel("rope_f32");
    k_kv_update_ = ctx_->kernel("kv_cache_update");
    k_attn_prefill_ = ctx_->kernel("gqa_attention_prefill");
    k_swiglu_ = ctx_->kernel("swiglu_mul");
    norm_local_ = pow2_floor(std::min(kReduceLocalMax, k_rmsnorm_.max_work_group()));
    const cl::Kernel k_argmax = ctx_->kernel("argmax_f32");
    const cl::Kernel k_attn_decode = ctx_->kernel("gqa_attention_decode");
    argmax_local_ = pow2_floor(std::min(kReduceLocalMax, k_argmax.max_work_group()));
    if (k_attn_decode.max_work_group() < kAttentionLocal || k_attn_prefill_.max_work_group() < kAttentionLocal) {
        throw std::runtime_error("OpenCL device cannot run 64-wide attention work-groups");
    }

    ThreadPool pool(default_thread_count());
    const int64_t d = c_.n_embd;
    layers_.resize(static_cast<size_t>(c_.n_layer));
    for (int il = 0; il < c_.n_layer; ++il) {
        const LayerWeights& lw = model.layers()[static_cast<size_t>(il)];
        GpuLayer& l = layers_[static_cast<size_t>(il)];
        l.attn_norm = upload_vector(lw.attn_norm);
        l.ffn_norm = upload_vector(lw.ffn_norm);
        l.bq = upload_vector(lw.bq);
        l.bk = upload_vector(lw.bk);
        l.bv = upload_vector(lw.bv);
        l.bo = upload_vector(lw.bo);
        upload_matrix(*lw.wq, l.wq, pool);
        upload_matrix(*lw.wk, l.wk, pool);
        upload_matrix(*lw.wv, l.wv, pool);
        upload_matrix(*lw.wo, l.wo, pool);
        upload_matrix(*lw.w_gate, l.gate, pool);
        upload_matrix(*lw.w_up, l.up, pool);
        upload_matrix(*lw.w_down, l.down, pool);
        for (const GpuMatrix* mtx : {&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down}) decode_bytes_ += mtx->bytes;
        for (const GgufTensor* t : {lw.wq, lw.wk, lw.wv, lw.wo, lw.w_gate, lw.w_up, lw.w_down}) release_host_copy(*t);

        const size_t kv_bytes = static_cast<size_t>(n_ctx_) * static_cast<size_t>(c_.kv_dim()) * 2;
        l.k_cache = ctx_->buffer(kv_bytes);
        l.v_cache = ctx_->buffer(kv_bytes);
    }
    out_norm_ = upload_vector(&model.output_norm());
    upload_matrix(model.output(), output_, pool);
    decode_bytes_ += output_.bytes;
    release_host_copy(model.output());
    if (!c_.tied_embeddings) {  // tied models gather embeddings from output_ itself
        upload_matrix(model.token_embd(), token_embd_, pool);
        release_host_copy(model.token_embd());
    }

    const std::vector<float> table = model.rope_table(n_ctx_);
    rope_ = ctx_->buffer(table.size() * sizeof(float), cl::CL_MEM_READ_ONLY);
    ctx_->write(rope_, table.data(), table.size() * sizeof(float));

    const auto b = static_cast<size_t>(max_batch_);
    tokens_ = ctx_->buffer(b * sizeof(int32_t), cl::CL_MEM_READ_ONLY);
    x_ = ctx_->buffer(b * static_cast<size_t>(d) * 4);
    xn_ = ctx_->buffer(b * static_cast<size_t>(d) * 2);
    q_ = ctx_->buffer(b * static_cast<size_t>(c_.q_dim()) * 4);
    att_ = ctx_->buffer(b * static_cast<size_t>(c_.q_dim()) * 2);
    k_ = ctx_->buffer(b * static_cast<size_t>(c_.kv_dim()) * 4);
    v_ = ctx_->buffer(b * static_cast<size_t>(c_.kv_dim()) * 4);
    gate_ = ctx_->buffer(b * static_cast<size_t>(c_.n_ff) * 4);
    up_ = ctx_->buffer(b * static_cast<size_t>(c_.n_ff) * 4);
    h_ = ctx_->buffer(b * static_cast<size_t>(c_.n_ff) * 2);
    logits_ = ctx_->buffer(static_cast<size_t>(output_rows_) * static_cast<size_t>(c_.n_vocab) * 4);
    argmax_ = ctx_->buffer(4);
    record_decode();
    ctx_->finish();

    log::info("opencl: %.1f MiB on device (weights %.1f MiB/token, KV cache %.1f MiB), %zu kernels per token, "
              "work-groups: GEMV %zu, GEMM %zu",
              static_cast<double>(ctx_->allocated_bytes()) / kMiB, static_cast<double>(decode_bytes_) / kMiB,
              2.0 * c_.n_layer * n_ctx_ * c_.kv_dim() * 2 / kMiB, decode_layers_.size() + decode_output_.size() + 1,
              matmul_local_, gemm_local_);
}

void OpenClBackend::plan_memory(const BackendOptions& options) const {
    size_t weights = 0;
    const auto add = [&](const GgufTensor& t) { weights += packed_bytes(t.type, t.ne[0], t.ne[1]); };
    for (const LayerWeights& l : model_.layers()) {
        for (const GgufTensor* t : {l.wq, l.wk, l.wv, l.wo, l.w_gate, l.w_up, l.w_down}) add(*t);
    }
    add(model_.output());
    if (!c_.tied_embeddings) add(model_.token_embd());
    const size_t kv = 2ull * static_cast<size_t>(c_.n_layer) * static_cast<size_t>(options.n_ctx) *
                      static_cast<size_t>(c_.kv_dim()) * 2;
    const size_t b = static_cast<size_t>(options.max_batch);
    const size_t scratch = b * (static_cast<size_t>(c_.n_embd) * 6 + static_cast<size_t>(c_.q_dim()) * 6 +
                                static_cast<size_t>(c_.kv_dim()) * 8 + static_cast<size_t>(c_.n_ff) * 10 + 4) +
                           static_cast<size_t>(std::min(kOutputRows, options.max_batch)) *
                               static_cast<size_t>(c_.n_vocab) * 4 +
                           static_cast<size_t>(options.n_ctx) * static_cast<size_t>(c_.n_rot) * 4;
    // On Adreno the GPU allocates from system RAM, so the OS budget applies too.
    MemoryPlan plan;
    plan.backend = "opencl";
    plan.n_ctx = options.n_ctx;
    plan.weights = weights;
    plan.kv_cache = kv;
    plan.scratch = scratch;
    check_system_memory(plan);

    const size_t total = weights + kv + scratch;
    const uint64_t available = ctx_->info().global_mem;
    if (total > available) {
        throw std::runtime_error("model needs " + std::to_string(total / (1024 * 1024)) + " MiB on the GPU (weights " +
                                 std::to_string(weights / (1024 * 1024)) + ", KV cache " + std::to_string(kv / (1024 * 1024)) +
                                 ") but the device has " + std::to_string(available / (1024 * 1024)) +
                                 " MiB; lower --ctx or use a smaller model");
    }
}

void OpenClBackend::upload_matrix(const GgufTensor& t, GpuMatrix& out, ThreadPool& pool) {
    out.format = gpu_format_for(t.type);
    out.has_min = gpu_format_has_min(t.type);
    out.k = t.ne[0];
    out.m = t.ne[1];
    out.nb = out.k / 32;
    out.split = gemv_split(out.m, out.nb, matmul_local_);
    // Rows per shard: everything, unless one component would exceed the
    // device's maximum allocation (e.g. a 1 GiB cap on Adreno 740).
    int64_t rows_per_shard = out.m;
    const uint64_t cap = ctx_->info().max_alloc;
    if (packed_largest_component(t.type, out.k, out.m) > cap) {
        const size_t per_row = packed_largest_component(t.type, out.k, kRowAlign) / kRowAlign;
        rows_per_shard = static_cast<int64_t>(cap / per_row) / kRowAlign * kRowAlign;
        if (rows_per_shard <= 0) throw std::runtime_error("a row of " + t.name + " exceeds the device max allocation");
    }
    const auto put = [&](const std::vector<uint8_t>& host, cl::Buffer& dst) {
        if (host.empty()) return;
        dst = ctx_->buffer(host.size(), cl::CL_MEM_READ_ONLY);
        ctx_->write(dst, host.data(), host.size());
    };
    for (int64_t r0 = 0; r0 < out.m; r0 += rows_per_shard) {
        const int64_t rows = std::min(rows_per_shard, out.m - r0);
        const PackedShard packed = repack_rows(t, r0, rows, &pool);
        GpuShard shard;
        shard.row0 = r0;
        shard.rows = rows;
        shard.rows_pad = packed.rows_pad;
        put(packed.qs, shard.qs);
        put(packed.d, shard.d);
        put(packed.m, shard.m);
        put(packed.hi, shard.hi);
        put(packed.sc, shard.sc);
        out.bytes += packed.bytes();
        out.shards.push_back(std::move(shard));
    }
    if (out.shards.size() > 1) {
        log::debug("opencl: %s split into %zu shards below the %.0f MiB allocation cap", t.name.c_str(),
                   out.shards.size(), static_cast<double>(cap) / kMiB);
    }
}

cl::Buffer OpenClBackend::upload_vector(const GgufTensor* t) {
    if (t == nullptr) return {};
    cl::Buffer b = ctx_->buffer(t->nbytes, cl::CL_MEM_READ_ONLY);
    ctx_->write(b, t->data, t->nbytes);
    return b;
}

void OpenClBackend::release_host_copy(const GgufTensor& t) const { model_.gguf().release_pages(t.data, t.nbytes); }

void OpenClBackend::check_call(const int32_t* tokens, int n, int pos) const {
    if (n <= 0 || n > max_batch_ || pos < 0 || pos + n > n_ctx_) {
        throw std::out_of_range("forward: " + std::to_string(n) + " tokens at position " + std::to_string(pos) +
                                " exceed the batch (" + std::to_string(max_batch_) + ") or context (" +
                                std::to_string(n_ctx_) + ")");
    }
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= c_.n_vocab) {
            throw std::out_of_range("token id " + std::to_string(tokens[i]) + " out of range");
        }
    }
}

void OpenClBackend::bind_matmul(const cl::Kernel& k, const GpuMatrix& w, const GpuShard& s, const cl::Buffer& x,
                                const cl::Buffer& y, const cl::Buffer* bias, int n_tokens, bool accumulate) const {
    cl::cl_uint i = 0;
    switch (w.format) {
        case GpuFormat::Q4_0:
            ctx_->arg(k, i++, s.qs);
            ctx_->arg(k, i++, s.d);
            break;
        case GpuFormat::Q8A:
            ctx_->arg(k, i++, s.qs);
            ctx_->arg(k, i++, s.d);
            ctx_->arg(k, i++, s.m.get());
            break;
        case GpuFormat::Q6:
            ctx_->arg(k, i++, s.qs);
            ctx_->arg(k, i++, s.hi);
            ctx_->arg(k, i++, s.sc);
            ctx_->arg(k, i++, s.d);
            break;
        case GpuFormat::F16:
            ctx_->arg(k, i++, s.qs);
            break;
    }
    ctx_->arg(k, i++, x);
    ctx_->arg(k, i++, y);
    ctx_->arg(k, i++, bias != nullptr ? bias->get() : nullptr);
    ctx_->arg(k, i++, static_cast<int32_t>(s.rows));
    ctx_->arg(k, i++, static_cast<int32_t>(s.rows_pad));
    ctx_->arg(k, i++, static_cast<int32_t>(w.nb));
    ctx_->arg(k, i++, static_cast<int32_t>(s.row0));
    if (w.format == GpuFormat::Q8A) ctx_->arg(k, i++, static_cast<int32_t>(w.has_min ? 1 : 0));
    if (n_tokens > 1) {
        ctx_->arg(k, i++, static_cast<int32_t>(n_tokens));
        ctx_->arg(k, i++, static_cast<int32_t>(w.m));
    }
    ctx_->arg(k, i++, static_cast<int32_t>(accumulate ? 1 : 0));
}

void OpenClBackend::matmul_geometry(const GpuMatrix& w, const GpuShard& s, int n_tokens, size_t* global,
                                    size_t* local) const {
    if (n_tokens == 1) {  // split-K GEMV: (rows, slices) work-groups
        global[0] = static_cast<size_t>(s.rows_pad);
        global[1] = static_cast<size_t>(w.split);
        local[0] = matmul_local_ / static_cast<size_t>(w.split);
        local[1] = static_cast<size_t>(w.split);
    } else {  // tiled GEMM: (rows, token slots) work-groups, one token tile each
        const GemmLaunch g = gemm_launch(s.rows_pad, n_tokens, gemm_local_, ctx_->info().compute_units);
        std::copy(g.global, g.global + 2, global);
        std::copy(g.local, g.local + 2, local);
    }
}

void OpenClBackend::bind_embed(const cl::Kernel& k, const GpuMatrix& table, const GpuShard& s) const {
    const auto k_dim = static_cast<int32_t>(table.k);
    const auto rows_pad = static_cast<int32_t>(s.rows_pad);
    const auto row0 = static_cast<int32_t>(s.row0);
    const auto rows = static_cast<int32_t>(s.rows);
    switch (table.format) {
        case GpuFormat::Q4_0: ctx_->args(k, s.qs, s.d, tokens_, x_, k_dim, rows_pad, row0, rows); break;
        case GpuFormat::Q8A:
            ctx_->args(k, s.qs, s.d, s.m.get(), tokens_, x_, k_dim, rows_pad, row0, rows,
                       static_cast<int32_t>(table.has_min ? 1 : 0));
            break;
        case GpuFormat::Q6: ctx_->args(k, s.qs, s.hi, s.sc, s.d, tokens_, x_, k_dim, rows_pad, row0, rows); break;
        case GpuFormat::F16: ctx_->args(k, s.qs, tokens_, x_, k_dim, rows_pad, row0, rows); break;
    }
}

// ---------------------------------------------------------------------------
// Single-token pass
// ---------------------------------------------------------------------------

Step& OpenClBackend::add_step(std::vector<Step>& steps, const char* kernel) {
    steps.emplace_back();
    steps.back().kernel = ctx_->kernel(kernel);
    return steps.back();
}

void OpenClBackend::add_matmul_steps(std::vector<Step>& steps, const GpuMatrix& w, const cl::Buffer& x,
                                     const cl::Buffer& y, const cl::Buffer* bias, bool accumulate) {
    for (const GpuShard& s : w.shards) {
        Step& st = add_step(steps, gemv_kernel_name(w.format));
        bind_matmul(st.kernel, w, s, x, y, bias, 1, accumulate);
        st.dims = 2;
        matmul_geometry(w, s, 1, st.global, st.local);
    }
}

void OpenClBackend::record_decode() {
    const GpuMatrix& table = embedding_table();
    for (const GpuShard& s : table.shards) {
        Step& st = add_step(decode_layers_, embed_kernel_name(table.format));
        bind_embed(st.kernel, table, s);
        st.dims = 2;
        st.global[0] = static_cast<size_t>(table.nb);
        st.driver_local = true;
    }

    const auto norm_step = [&](std::vector<Step>& steps, const cl::Buffer& w) {
        Step& st = add_step(steps, "rmsnorm_f32");
        ctx_->args(st.kernel, x_, w, xn_, c_.n_embd, c_.rms_eps, 0);
        st.global[0] = norm_local_;
        st.local[0] = norm_local_;
    };
    const float scale = 1.0f / std::sqrt(static_cast<float>(c_.head_dim));
    const int group = c_.n_head / c_.n_head_kv;
    const int kv_dim = c_.kv_dim();
    for (size_t il = 0; il < layers_.size(); ++il) {
        const GpuLayer& l = layers_[il];
        norm_step(decode_layers_, l.attn_norm);
        add_matmul_steps(decode_layers_, l.wq, xn_, q_, &l.bq, false);
        add_matmul_steps(decode_layers_, l.wk, xn_, k_, &l.bk, false);
        add_matmul_steps(decode_layers_, l.wv, xn_, v_, &l.bv, false);

        Step& rope = add_step(decode_layers_, "rope_f32");
        ctx_->args(rope.kernel, q_, k_, rope_, 0, c_.n_head, c_.n_head_kv, c_.head_dim, c_.n_rot,
                   static_cast<int32_t>(c_.rope_style == RopeStyle::Neox ? 1 : 0));
        rope.pos_arg = 3;
        rope.dims = 3;
        rope.global[0] = static_cast<size_t>(c_.n_rot / 2);
        rope.global[1] = static_cast<size_t>(c_.n_head + c_.n_head_kv);
        rope.driver_local = true;

        Step& kv = add_step(decode_layers_, "kv_cache_update");
        ctx_->args(kv.kernel, k_, v_, l.k_cache, l.v_cache, 0, kv_dim);
        kv.pos_arg = 4;
        kv.dims = 2;
        kv.global[0] = static_cast<size_t>(kv_dim);
        kv.driver_local = true;

        Step& att = add_step(decode_layers_, "gqa_attention_decode");
        ctx_->args(att.kernel, q_, l.k_cache, l.v_cache, att_, group, kv_dim, 0, scale);
        att.pos_arg = 6;  // n_keys = pos + 1
        att.pos_add = 1;
        att.global[0] = static_cast<size_t>(c_.n_head) * kAttentionLocal;
        att.local[0] = kAttentionLocal;

        add_matmul_steps(decode_layers_, l.wo, att_, x_, &l.bo, true);  // x += attention output
        norm_step(decode_layers_, l.ffn_norm);
        add_matmul_steps(decode_layers_, l.gate, xn_, gate_, nullptr, false);
        add_matmul_steps(decode_layers_, l.up, xn_, up_, nullptr, false);

        Step& act = add_step(decode_layers_, "swiglu_mul");
        ctx_->args(act.kernel, gate_, up_, h_, c_.n_ff);
        act.global[0] = static_cast<size_t>(c_.n_ff);
        act.driver_local = true;

        add_matmul_steps(decode_layers_, l.down, h_, x_, nullptr, true);  // x += feed-forward output
        if ((il + 1) % kFlushLayers == 0) decode_layers_.back().flush = true;
    }

    norm_step(decode_output_, out_norm_);
    add_matmul_steps(decode_output_, output_, xn_, logits_, nullptr, false);

    Step& am = add_step(argmax_steps_, "argmax_f32");
    ctx_->args(am.kernel, logits_, c_.n_vocab, argmax_);
    am.global[0] = argmax_local_;
    am.local[0] = argmax_local_;
}

void OpenClBackend::run_steps(std::vector<Step>& steps, int pos) {
    for (Step& s : steps) {
        if (s.pos_arg >= 0) ctx_->arg(s.kernel, static_cast<cl::cl_uint>(s.pos_arg), static_cast<int32_t>(pos + s.pos_add));
        ctx_->launch(s.kernel, s.dims, s.global, s.driver_local ? nullptr : s.local);
        if (s.flush) ctx_->flush();
    }
}

void OpenClBackend::upload_token(int32_t token) {
    if (synced_) {
        // Nothing queued reads staged_token_, so it can be reused without a round trip.
        staged_token_ = token;
        ctx_->write_async(tokens_, &staged_token_, sizeof(staged_token_));
        synced_ = false;
    } else {
        ctx_->write(tokens_, &token, sizeof(token));
    }
}

// ---------------------------------------------------------------------------
// Multi-token pass
// ---------------------------------------------------------------------------

void OpenClBackend::matmul(const GpuMatrix& w, const cl::Buffer& x, const cl::Buffer& y, const cl::Buffer* bias,
                           int n_tokens, bool accumulate) {
    const cl::Kernel& k = n_tokens == 1 ? k_gemv_[format_index(w.format)] : k_gemm_[format_index(w.format)];
    for (const GpuShard& s : w.shards) {
        bind_matmul(k, w, s, x, y, bias, n_tokens, accumulate);
        size_t global[2], local[2];
        matmul_geometry(w, s, n_tokens, global, local);
        ctx_->launch(k, 2, global, local);
    }
}

void OpenClBackend::rmsnorm(const cl::Buffer& w, int rows, int x_row0) {
    ctx_->args(k_rmsnorm_, x_, w, xn_, c_.n_embd, c_.rms_eps, x_row0);
    const size_t global = static_cast<size_t>(rows) * norm_local_;
    ctx_->launch(k_rmsnorm_, 1, &global, &norm_local_);
}

void OpenClBackend::run_batch(const int32_t* tokens, int n, int pos) {
    ctx_->write(tokens_, tokens, static_cast<size_t>(n) * sizeof(int32_t));
    synced_ = true;  // the blocking write waited for everything queued before it
    const GpuMatrix& table = embedding_table();
    const cl::Kernel& embed = k_embed_[format_index(table.format)];
    const size_t embed_global[2] = {static_cast<size_t>(table.nb), static_cast<size_t>(n)};
    for (const GpuShard& s : table.shards) {
        bind_embed(embed, table, s);
        ctx_->launch(embed, 2, embed_global, nullptr);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(c_.head_dim));
    const int group = c_.n_head / c_.n_head_kv;
    const int kv_dim = c_.kv_dim();
    for (size_t il = 0; il < layers_.size(); ++il) {
        const GpuLayer& l = layers_[il];
        rmsnorm(l.attn_norm, n, 0);
        matmul(l.wq, xn_, q_, &l.bq, n, false);
        matmul(l.wk, xn_, k_, &l.bk, n, false);
        matmul(l.wv, xn_, v_, &l.bv, n, false);

        ctx_->args(k_rope_, q_, k_, rope_, pos, c_.n_head, c_.n_head_kv, c_.head_dim, c_.n_rot,
                   static_cast<int32_t>(c_.rope_style == RopeStyle::Neox ? 1 : 0));
        const size_t rope_global[3] = {static_cast<size_t>(c_.n_rot / 2), static_cast<size_t>(c_.n_head + c_.n_head_kv),
                                       static_cast<size_t>(n)};
        ctx_->launch(k_rope_, 3, rope_global, nullptr);

        ctx_->args(k_kv_update_, k_, v_, l.k_cache, l.v_cache, pos, kv_dim);
        const size_t kv_global[2] = {static_cast<size_t>(kv_dim), static_cast<size_t>(n)};
        ctx_->launch(k_kv_update_, 2, kv_global, nullptr);

        ctx_->args(k_attn_prefill_, q_, l.k_cache, l.v_cache, att_, c_.n_head, group, kv_dim, pos, scale, n);
        const size_t att_global[2] = {static_cast<size_t>(c_.n_head) * kAttentionLocal,
                                      div_up(static_cast<size_t>(n), kAttentionTile)};
        const size_t att_local[2] = {kAttentionLocal, 1};
        ctx_->launch(k_attn_prefill_, 2, att_global, att_local);

        matmul(l.wo, att_, x_, &l.bo, n, true);  // x += attention output
        rmsnorm(l.ffn_norm, n, 0);
        matmul(l.gate, xn_, gate_, nullptr, n, false);
        matmul(l.up, xn_, up_, nullptr, n, false);
        ctx_->args(k_swiglu_, gate_, up_, h_, n * c_.n_ff);
        const size_t ff_global = static_cast<size_t>(n) * static_cast<size_t>(c_.n_ff);
        ctx_->launch(k_swiglu_, 1, &ff_global, nullptr);
        matmul(l.down, h_, x_, nullptr, n, true);  // x += feed-forward output
        if ((il + 1) % kFlushLayers == 0) ctx_->flush();
    }
}

void OpenClBackend::output_rows(int row0, int rows) {
    rmsnorm(out_norm_, rows, row0);
    matmul(output_, xn_, logits_, nullptr, rows, false);
}

// ---------------------------------------------------------------------------
// Backend interface
// ---------------------------------------------------------------------------

void OpenClBackend::forward(const int32_t* tokens, int n, int pos, float* logits) {
    check_call(tokens, n, pos);
    if (n == 1) {
        upload_token(tokens[0]);
        run_steps(decode_layers_, pos);
        if (logits != nullptr) run_steps(decode_output_, pos);
    } else {
        run_batch(tokens, n, pos);
        if (logits != nullptr) output_rows(n - 1, 1);
    }
    if (logits == nullptr) {
        ctx_->flush();
        return;
    }
    ctx_->read(logits_, logits, static_cast<size_t>(c_.n_vocab) * sizeof(float));
    synced_ = true;
}

int32_t OpenClBackend::forward_argmax(const int32_t* tokens, int n, int pos) {
    check_call(tokens, n, pos);
    if (n == 1) {
        upload_token(tokens[0]);
        run_steps(decode_layers_, pos);
        run_steps(decode_output_, pos);
    } else {
        run_batch(tokens, n, pos);
        output_rows(n - 1, 1);
    }
    run_steps(argmax_steps_, pos);
    int32_t token = 0;
    ctx_->read(argmax_, &token, sizeof(token));
    synced_ = true;
    return token;
}

void OpenClBackend::forward_all(const int32_t* tokens, int n, int pos, float* logits) {
    if (n == 1) {
        forward(tokens, n, pos, logits);
        return;
    }
    check_call(tokens, n, pos);
    run_batch(tokens, n, pos);
    const auto n_vocab = static_cast<size_t>(c_.n_vocab);
    for (int t0 = 0; t0 < n; t0 += output_rows_) {
        const int rows = std::min(output_rows_, n - t0);
        output_rows(t0, rows);
        ctx_->read(logits_, logits + static_cast<size_t>(t0) * n_vocab, static_cast<size_t>(rows) * n_vocab * sizeof(float));
    }
    synced_ = true;
}

}  // namespace

std::string opencl_unsupported_reason(const Model& model) {
    const ModelConfig& c = model.config();
    if (c.arch != Arch::Llama && c.arch != Arch::Qwen2) return "the " + c.arch_name + " architecture has no OpenCL kernels";
    std::vector<const GgufTensor*> matrices = {&model.output()};
    if (!c.tied_embeddings) matrices.push_back(&model.token_embd());
    for (const LayerWeights& l : model.layers()) {
        matrices.insert(matrices.end(), {l.wq, l.wk, l.wv, l.wo, l.w_gate, l.w_up, l.w_down});
    }
    for (const GgufTensor* t : matrices) {
        if (!gpu_format_supported(t->type)) {
            return std::string(ggml_type_name(t->type)) + " weights (" + t->name + ") have no OpenCL layout";
        }
    }
    return {};
}

std::unique_ptr<Backend> make_opencl_backend(const Model& model, const BackendOptions& options) {
    if (const std::string why = opencl_unsupported_reason(model); !why.empty()) {
        throw std::runtime_error("opencl backend: " + why + " (use --backend cpu)");
    }
    return std::make_unique<OpenClBackend>(model, options);
}

}  // namespace fenrir
