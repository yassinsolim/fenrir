// Counters of the routed-expert cache of a .basalt engine.
#pragma once

#include <cstdint>

namespace fenrir::basalt {

struct CacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes_read = 0;  // streamed from storage on misses
    uint32_t slots_used = 0;
    uint32_t slots_cap = 0;
    uint64_t slab_bytes = 0;  // memory the cache holds

    double hit_rate() const { return hits + misses > 0 ? static_cast<double>(hits) / static_cast<double>(hits + misses) : 0.0; }
};

}  // namespace fenrir::basalt
