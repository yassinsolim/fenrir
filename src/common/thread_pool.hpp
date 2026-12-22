// Persistent worker pool for data-parallel CPU kernels.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace fenrir {

class ThreadPool {
public:
    // fn(begin, end, thread_index); thread_index is in [0, size()).
    using Task = std::function<void(int64_t, int64_t, int)>;

    // `n_threads` includes the calling thread. Workers are pinned to the
    // performance cores on Linux/Android.
    explicit ThreadPool(int n_threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return n_threads_; }

    // Runs fn over [0, n) in chunks of `grain` items handed out dynamically, so
    // faster cores take more chunks. Blocks until every chunk is done. The
    // caller participates as thread 0. Not re-entrant.
    void parallel_for(int64_t n, int64_t grain, const Task& fn);

private:
    void worker_main(int index);
    void run_chunks(int thread_index);

    int n_threads_;
    std::vector<std::thread> workers_;

    const Task* task_ = nullptr;
    int64_t task_n_ = 0;
    int64_t task_grain_ = 1;

    std::atomic<uint64_t> generation_{0};
    std::atomic<int64_t> next_chunk_{0};
    std::atomic<int> pending_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    std::condition_variable wake_;
};

}  // namespace fenrir
