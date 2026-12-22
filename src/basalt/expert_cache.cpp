#include "basalt/expert_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace fenrir::basalt {

uint64_t ExpertCache::auto_budget(std::optional<uint64_t> available, uint64_t resident_bytes, uint64_t total_expert_bytes) {
    uint64_t budget = kDefaultBudget;
    if (available) {
        const uint64_t reserved = resident_bytes + kSafetyHeadroom;
        budget = *available > reserved ? *available - reserved : 0;
    }
    return std::min(std::max(budget, kMinAutoBudget), total_expert_bytes);
}

ExpertCache::ExpertCache(const FileReader& file, uint64_t section_offset, std::vector<ExpertBlob> blobs, uint32_t n_expert,
                         uint64_t budget_bytes)
    : file_(file), section_offset_(section_offset), blobs_(std::move(blobs)), n_expert_(n_expert) {
    if (blobs_.empty() || n_expert_ == 0 || blobs_.size() % n_expert_ != 0) {
        throw std::invalid_argument("expert cache: the blob table is not layers x experts");
    }
    uint64_t max_blob = 0;
    for (const ExpertBlob& b : blobs_) max_blob = std::max(max_blob, b.bytes);
    slot_bytes_ = FileReader::direct_capacity(static_cast<size_t>(max_blob));
    const uint64_t n_slots = std::min<uint64_t>(budget_bytes / slot_bytes_, blobs_.size());
    if (n_slots == 0) {
        throw std::runtime_error("expert cache budget of " + std::to_string(budget_bytes >> 20) +
                                 " MiB is smaller than one expert blob (" + std::to_string((slot_bytes_ + (1 << 20) - 1) >> 20) +
                                 " MiB)");
    }
    slab_ = PageBuffer(static_cast<size_t>(n_slots * slot_bytes_));
    slots_.resize(static_cast<size_t>(n_slots));
    slot_of_.assign(blobs_.size(), -1);
    clear();
}

size_t ExpertCache::index(uint32_t layer, uint32_t expert) const {
    const size_t i = static_cast<size_t>(layer) * n_expert_ + expert;
    if (expert >= n_expert_ || i >= blobs_.size()) {
        std::fprintf(stderr, "fenrir: expert cache: no expert %u of layer %u\n", expert, layer);
        std::abort();
    }
    return i;
}

void ExpertCache::unlink(int32_t s) {
    Slot& sl = slots_[static_cast<size_t>(s)];
    if (sl.prev >= 0) {
        slots_[static_cast<size_t>(sl.prev)].next = sl.next;
    } else if (head_ == s) {
        head_ = sl.next;
    }
    if (sl.next >= 0) {
        slots_[static_cast<size_t>(sl.next)].prev = sl.prev;
    } else if (tail_ == s) {
        tail_ = sl.prev;
    }
    sl.prev = sl.next = -1;
}

void ExpertCache::push_front(int32_t s) {
    Slot& sl = slots_[static_cast<size_t>(s)];
    sl.prev = -1;
    sl.next = head_;
    if (head_ >= 0) slots_[static_cast<size_t>(head_)].prev = s;
    head_ = s;
    if (tail_ < 0) tail_ = s;
}

// A free slot, else the least recently used ready slot nobody pins; -1 when
// every slot is pinned or loading.
int32_t ExpertCache::take_victim() {
    if (!free_.empty()) {
        const int32_t s = free_.back();
        free_.pop_back();
        return s;
    }
    for (int32_t s = tail_; s >= 0; s = slots_[static_cast<size_t>(s)].prev) {
        const Slot& sl = slots_[static_cast<size_t>(s)];
        if (sl.pins == 0 && sl.state == State::Ready) return s;
    }
    return -1;
}

const uint8_t* ExpertCache::acquire(uint32_t layer, uint32_t expert) {
    const size_t key = index(layer, expert);
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        const int32_t s = slot_of_[key];
        if (s >= 0) {
            Slot& sl = slots_[static_cast<size_t>(s)];
            if (sl.state == State::Loading) {
                changed_.wait(lock);
                continue;
            }
            ++sl.pins;
            ++hits_;
            unlink(s);
            push_front(s);
            return slab_.data() + static_cast<size_t>(s) * slot_bytes_ + sl.lead;
        }
        const int32_t v = take_victim();
        if (v < 0) {
            changed_.wait(lock);
            continue;
        }
        Slot& sl = slots_[static_cast<size_t>(v)];
        if (sl.state == State::Ready) {
            slot_of_[sl.key] = -1;
            unlink(v);
        }
        sl.key = static_cast<uint32_t>(key);
        sl.state = State::Loading;
        sl.pins = 1;
        slot_of_[key] = v;
        ++misses_;
        lock.unlock();

        uint8_t* dst = slab_.data() + static_cast<size_t>(v) * slot_bytes_;
        size_t lead = 0;
        try {
            lead = file_.read_direct(section_offset_ + blobs_[key].offset, static_cast<size_t>(blobs_[key].bytes), dst);
        } catch (...) {
            lock.lock();
            sl.state = State::Empty;
            sl.pins = 0;
            slot_of_[key] = -1;
            free_.push_back(v);
            changed_.notify_all();
            throw;
        }
        lock.lock();
        sl.lead = lead;
        sl.state = State::Ready;
        bytes_read_ += blobs_[key].bytes;
        push_front(v);
        changed_.notify_all();
        return dst + lead;
    }
}

void ExpertCache::release(uint32_t layer, uint32_t expert) {
    const size_t key = index(layer, expert);
    std::lock_guard<std::mutex> lock(mutex_);
    const int32_t s = slot_of_[key];
    if (s < 0 || slots_[static_cast<size_t>(s)].pins == 0) {
        std::fprintf(stderr, "fenrir: expert cache: release of expert %u of layer %u without acquire\n", expert, layer);
        std::abort();
    }
    if (--slots_[static_cast<size_t>(s)].pins == 0) changed_.notify_all();
}

CacheStats ExpertCache::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    CacheStats st;
    st.hits = hits_;
    st.misses = misses_;
    st.bytes_read = bytes_read_;
    st.slots_used = static_cast<uint32_t>(slots_.size() - free_.size());
    st.slots_cap = static_cast<uint32_t>(slots_.size());
    st.slab_bytes = slab_.size();
    return st;
}

void ExpertCache::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    hits_ = misses_ = bytes_read_ = 0;
}

void ExpertCache::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const Slot& sl : slots_) {
        if (sl.pins != 0 || sl.state == State::Loading) {
            std::fprintf(stderr, "fenrir: expert cache: clear() while a blob is pinned\n");
            std::abort();
        }
    }
    for (Slot& sl : slots_) sl = Slot{};
    std::fill(slot_of_.begin(), slot_of_.end(), -1);
    head_ = tail_ = -1;
    free_.clear();
    for (size_t s = slots_.size(); s-- > 0;) free_.push_back(static_cast<int32_t>(s));
}

}  // namespace fenrir::basalt
