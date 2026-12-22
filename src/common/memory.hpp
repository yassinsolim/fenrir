// Load-time memory budget: refuses to allocate a model + KV cache that does
// not fit in the memory the OS reports as available.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace fenrir {

// Memory a backend keeps resident for one model at a given context length.
struct MemoryPlan {
    const char* backend = "";  // for the error message
    int n_ctx = 0;
    uint64_t weights = 0;   // weight bytes read every token
    uint64_t kv_cache = 0;  // KV cache bytes for n_ctx positions
    uint64_t scratch = 0;   // activations, logits and lookup tables
    // Weights read straight from a demand-paged file mapping (the CPU
    // backend) live in the reclaimable page cache and can stream from
    // storage: only `weights_working_set` of them must fit beside the KV
    // cache and scratch.
    bool weights_mapped = false;
    uint64_t weights_working_set = 0;

    uint64_t resident_weights() const {
        return weights_mapped && weights_working_set < weights ? weights_working_set : weights;
    }
    uint64_t total() const { return resident_weights() + kv_cache + scratch; }
};

// Memory left free for the OS, the GPU driver and other apps.
inline constexpr uint64_t kMemoryHeadroom = 1ull << 30;

// Smallest page-cache share memory-mapped weights may stream through.
inline constexpr uint64_t kMinWeightWorkingSet = 1ull << 30;

// "MemAvailable:" of /proc/meminfo text, in bytes.
std::optional<uint64_t> parse_meminfo_available(std::string_view meminfo);

// MemAvailable from /proc/meminfo on Linux and Android; nullopt on systems
// without it (macOS hosts skip the check).
std::optional<uint64_t> available_memory_bytes();

// Throws std::runtime_error, naming a --ctx that would fit, when the plan
// needs more than `available` minus kMemoryHeadroom.
void check_memory_plan(const MemoryPlan& plan, uint64_t available);

// Checks `plan` against an optional memory reading. When `require_available` is
// true (Linux/Android), a missing reading fails closed instead of allowing the
// allocation.
void check_memory_budget(const MemoryPlan& plan, std::optional<uint64_t> available, bool require_available);

// Runs check_memory_budget() against available_memory_bytes() (fail-closed on
// Linux/Android; deliberately skipped on macOS hosts).
void check_system_memory(const MemoryPlan& plan);

// Page-cache residency of memory-mapped layer weights that exceed the memory
// budget: layers [0, resident_layers) stay cached across tokens while the
// remaining ones stream from storage (prefetched ahead, dropped after use),
// so the cache never evicts the resident share.
struct WeightResidency {
    bool streaming = false;
    int resident_layers = 0;
};

// Plans residency for layers of `layer_bytes` plus `pinned` bytes read every
// token (output projection) within `budget` bytes of page cache, reserving
// room for `lookahead` streamed layers in flight. No budget (macOS) or a
// budget that holds everything keeps every layer resident.
WeightResidency plan_weight_residency(const std::vector<uint64_t>& layer_bytes, uint64_t pinned,
                                      std::optional<uint64_t> budget, int lookahead);

}  // namespace fenrir
