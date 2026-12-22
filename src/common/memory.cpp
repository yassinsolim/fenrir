#include "common/memory.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>

#include "common/log.hpp"

namespace fenrir {
namespace {

std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

}  // namespace

std::optional<uint64_t> parse_meminfo_available(std::string_view meminfo) {
    constexpr std::string_view kKey = "MemAvailable:";
    size_t p = meminfo.find(kKey);
    while (p != std::string_view::npos && p != 0 && meminfo[p - 1] != '\n') p = meminfo.find(kKey, p + 1);
    if (p == std::string_view::npos) return std::nullopt;
    p += kKey.size();
    while (p < meminfo.size() && (meminfo[p] == ' ' || meminfo[p] == '\t')) ++p;
    uint64_t kib = 0;
    const char* begin = meminfo.data() + p;
    const auto [end, ec] = std::from_chars(begin, meminfo.data() + meminfo.size(), kib);
    if (ec != std::errc() || end == begin || kib > (UINT64_MAX >> 10)) return std::nullopt;
    return kib << 10;  // the kernel reports kB (KiB)
}

std::optional<uint64_t> available_memory_bytes() {
#if defined(__linux__)  // Linux and Android
    std::ifstream f("/proc/meminfo");
    if (!f) return std::nullopt;
    std::stringstream ss;
    ss << f.rdbuf();
    return parse_meminfo_available(ss.str());
#else
    return std::nullopt;
#endif
}

void check_memory_plan(const MemoryPlan& plan, uint64_t available) {
    const uint64_t budget = available > kMemoryHeadroom ? available - kMemoryHeadroom : 0;
    if (plan.total() <= budget) return;
    const std::string weights = plan.resident_weights() < plan.weights
                                    ? "weights " + mib(plan.resident_weights()) + " working set of " + mib(plan.weights) +
                                          " memory-mapped"
                                    : "weights " + mib(plan.weights);
    std::string msg = std::string(plan.backend) + " backend needs " + mib(plan.total()) + " (" + weights +
                      ", KV cache " + mib(plan.kv_cache) + " for --ctx " + std::to_string(plan.n_ctx) + ", scratch " +
                      mib(plan.scratch) + ") but only " + mib(budget) + " is available (MemAvailable " +
                      mib(available) + " minus " + mib(kMemoryHeadroom) + " headroom); ";
    const uint64_t per_position = plan.n_ctx > 0 ? plan.kv_cache / static_cast<uint64_t>(plan.n_ctx) : 0;
    const uint64_t fixed = plan.resident_weights() + plan.scratch;
    const uint64_t fit = per_position > 0 && budget > fixed ? (budget - fixed) / per_position / 256 * 256 : 0;
    if (fit >= 256) {
        msg += "use --ctx " + std::to_string(fit) + " or less";
    } else {
        msg += "use a smaller model";
    }
    throw std::runtime_error(msg);
}

void check_memory_budget(const MemoryPlan& plan, std::optional<uint64_t> available, bool require_available) {
    if (!available) {
        if (require_available) {
            throw std::runtime_error(std::string(plan.backend) +
                                     " backend cannot determine available memory from /proc/meminfo; refusing to "
                                     "allocate " +
                                     mib(plan.total()));
        }
        return;
    }
    log::debug("%s backend plans %llu MiB with %llu MiB available", plan.backend,
               static_cast<unsigned long long>(plan.total() >> 20), static_cast<unsigned long long>(*available >> 20));
    check_memory_plan(plan, *available);
}

void check_system_memory(const MemoryPlan& plan) {
#if defined(__linux__)  // Linux and Android: fail closed if /proc/meminfo cannot be read or parsed
    check_memory_budget(plan, available_memory_bytes(), /*require_available=*/true);
#else
    // macOS hosts intentionally skip the /proc/meminfo budget check.
    check_memory_budget(plan, available_memory_bytes(), /*require_available=*/false);
#endif
}

WeightResidency plan_weight_residency(const std::vector<uint64_t>& layer_bytes, uint64_t pinned,
                                      std::optional<uint64_t> budget, int lookahead) {
    WeightResidency r;
    const int n = static_cast<int>(layer_bytes.size());
    r.resident_layers = n;
    if (!budget) return r;
    uint64_t total = pinned;
    uint64_t largest = 0;
    for (const uint64_t b : layer_bytes) {
        total += b;
        largest = std::max(largest, b);
    }
    if (total <= *budget) return r;
    r.streaming = true;
    // The layer being computed plus `lookahead` prefetched ones.
    const uint64_t in_flight = largest * static_cast<uint64_t>(1 + std::max(lookahead, 0));
    uint64_t room = *budget > pinned + in_flight ? *budget - pinned - in_flight : 0;
    int k = 0;
    while (k < n && layer_bytes[static_cast<size_t>(k)] <= room) {
        room -= layer_bytes[static_cast<size_t>(k)];
        ++k;
    }
    r.resident_layers = k;
    return r;
}

}  // namespace fenrir
