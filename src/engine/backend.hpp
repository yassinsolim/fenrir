// Compute backend interface: a backend owns the device copy of the weights,
// the KV cache and scratch memory, and runs the transformer forward pass.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "basalt/cache_stats.hpp"

namespace fenrir {

class Model;

enum class BackendKind { Cpu, OpenCL };

const char* backend_name(BackendKind kind);
std::optional<BackendKind> parse_backend(std::string_view name);
// OpenCL on Android, CPU elsewhere.
BackendKind default_backend();

// Context length used when none is given: long enough for chat, small enough
// that the KV cache of a 3B-8B model stays in the hundreds of MiB.
inline constexpr int kDefaultContext = 4096;

struct BackendOptions {
    int n_ctx = kDefaultContext;  // KV cache positions
    int n_threads = 0;    // CPU worker threads; 0 = one per performance core
    int max_batch = 256;  // tokens per forward() call
    uint64_t expert_cache_bytes = 0;  // .basalt packs: routed-expert cache; 0 = sized from free memory
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual BackendKind kind() const = 0;
    // One-line device description for logs.
    virtual std::string description() const = 0;

    int n_ctx() const { return n_ctx_; }
    int max_batch() const { return max_batch_; }

    // Runs tokens[0..n) at positions [pos, pos + n), writing their keys and
    // values into the cache. Requires 0 < n <= max_batch() and
    // pos + n <= n_ctx(). When `logits` is non-null it receives the last
    // token's n_vocab logits.
    virtual void forward(const int32_t* tokens, int n, int pos, float* logits) = 0;

    // forward() followed by an argmax over the last token's logits, without
    // copying the logits off the device.
    virtual int32_t forward_argmax(const int32_t* tokens, int n, int pos) = 0;

    // forward() returning the logits of every token: `logits` receives n rows
    // of n_vocab floats (perplexity, parity checks).
    virtual void forward_all(const int32_t* tokens, int n, int pos, float* logits) = 0;

    // Whether the cache, after positions [0, current_len) ran, still holds
    // what positions from target_len on attend to, so the next forward() may
    // start at target_len < current_len. False when later positions overwrote
    // them (sliding-window rings): the caller must replay from position 0.
    virtual bool can_rewind_to(size_t current_len, size_t target_len) const {
        (void)current_len;
        (void)target_len;
        return true;
    }

    // Bytes of weights one decode step streams, in this backend's layout.
    virtual size_t decode_bytes() const = 0;
    // Memory held by this backend: weights it copied, KV cache and scratch.
    virtual size_t memory_bytes() const = 0;
    // Counters of the routed-expert cache of backends that stream MoE
    // weights from storage (.basalt packs); nullopt for the others.
    virtual std::optional<basalt::CacheStats> expert_cache_stats() const { return std::nullopt; }

protected:
    int n_ctx_ = 0;
    int max_batch_ = 0;
};

// The KV cache length to allocate: `requested` when positive, otherwise the
// model's trained context capped at kDefaultContext.
int resolve_context(int requested, int n_ctx_train);

// Throws std::runtime_error when the backend is unavailable.
std::unique_ptr<Backend> create_backend(BackendKind kind, const Model& model, const BackendOptions& options);

}  // namespace fenrir
