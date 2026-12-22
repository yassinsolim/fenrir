// Bounded LRU cache of the routed-expert blobs of a .basalt pack. The slab is
// allocated once (slots x the largest blob, never grown); a miss reads the
// blob's contiguous bytes from the experts section with an unbuffered pread
// into the least recently used unpinned slot. acquire() pins a blob until the
// matching release(), so worker threads computing different experts of one
// layer never evict each other's weights.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include "basalt/basalt_file.hpp"
#include "basalt/cache_stats.hpp"

namespace fenrir::basalt {

class ExpertCache {
public:
    // Margin left to the OS, other apps and the engine's own growth when the
    // budget is sized from free memory.
    static constexpr uint64_t kSafetyHeadroom = 3ull << 29;  // 1.5 GiB
    static constexpr uint64_t kMinAutoBudget = 256ull << 20;
    // Budget when the OS reports no free-memory figure (macOS hosts).
    static constexpr uint64_t kDefaultBudget = 2ull << 30;

    // The budget for expert_cache_mb == 0: `available` minus the bytes the
    // engine keeps resident minus kSafetyHeadroom, clamped to
    // [kMinAutoBudget, total_expert_bytes].
    static uint64_t auto_budget(std::optional<uint64_t> available, uint64_t resident_bytes, uint64_t total_expert_bytes);

    // `blobs[layer * n_expert + expert]`, offsets relative to the experts
    // section at `section_offset` of `file`. Holds budget_bytes / slot_bytes()
    // slots (at most one per blob); throws when the budget holds no slot.
    ExpertCache(const FileReader& file, uint64_t section_offset, std::vector<ExpertBlob> blobs, uint32_t n_expert,
                uint64_t budget_bytes);
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // The blob of (layer, expert), pinned until release(). On a miss the
    // calling thread reads it; a thread asking for a blob another thread is
    // reading waits for that read. Blocks while every slot is pinned.
    // Thread-safe; throws std::runtime_error when the read fails.
    const uint8_t* acquire(uint32_t layer, uint32_t expert);
    void release(uint32_t layer, uint32_t expert);

    uint32_t capacity() const { return static_cast<uint32_t>(slots_.size()); }
    uint64_t slot_bytes() const { return slot_bytes_; }
    uint64_t slab_bytes() const { return slab_.size(); }
    const ExpertBlob& blob(uint32_t layer, uint32_t expert) const { return blobs_[index(layer, expert)]; }

    CacheStats stats() const;
    void reset_stats();
    // Forgets every cached blob (all must be released).
    void clear();

private:
    enum class State : uint8_t { Empty, Loading, Ready };
    struct Slot {
        uint32_t key = 0;  // index into blobs_
        uint32_t pins = 0;
        State state = State::Empty;
        size_t lead = 0;  // offset of the blob's first byte in the slot
        int32_t prev = -1;
        int32_t next = -1;
    };

    size_t index(uint32_t layer, uint32_t expert) const;
    void unlink(int32_t s);
    void push_front(int32_t s);
    int32_t take_victim();

    const FileReader& file_;
    uint64_t section_offset_;
    std::vector<ExpertBlob> blobs_;
    uint32_t n_expert_;
    uint64_t slot_bytes_ = 0;
    PageBuffer slab_;

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<Slot> slots_;
    std::vector<int32_t> slot_of_;  // per blob: its slot, or -1
    std::vector<int32_t> free_;     // empty slots
    int32_t head_ = -1;             // most recently used
    int32_t tail_ = -1;             // least recently used
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t bytes_read_ = 0;
};

}  // namespace fenrir::basalt
