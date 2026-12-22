// Load-time memory budget: refuses to allocate a model + KV cache that does
// not fit in the memory the OS reports as available.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace fenrir {

// Memory a backend keeps resident for one model at a given context length.
struct MemoryPlan {
    const char* backend = "";  // for the error message
    int n_ctx = 0;
    uint64_t weights = 0;   // weight bytes read every token
    uint64_t kv_cache = 0;  // KV cache bytes for n_ctx positions
    uint64_t scratch = 0;   // activations, logits and lookup tables

    uint64_t total() const { return weights + kv_cache + scratch; }
};

// Memory left free for the OS, the GPU driver and other apps.
inline constexpr uint64_t kMemoryHeadroom = 1ull << 30;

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

}  // namespace fenrir
