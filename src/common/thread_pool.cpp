#include "common/thread_pool.hpp"

#include <algorithm>

#include "common/cpu_info.hpp"
#include "common/timer.hpp"

namespace fenrir {
namespace {

inline void cpu_relax() {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

// Idle workers spin this long after a job before sleeping on the condition
// variable, so back-to-back kernels of one forward pass never pay a wake-up.
constexpr double kSpinSeconds = 0.002;

}  // namespace

ThreadPool::ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
    const std::vector<int> cpus = performance_cpus();
    const bool pin = static_cast<size_t>(n_threads_) <= cpus.size();
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int i = 1; i < n_threads_; ++i) {
        const int cpu = pin ? cpus[static_cast<size_t>(i)] : -1;
        workers_.emplace_back([this, i, cpu] {
            if (cpu >= 0) pin_current_thread(cpu);
            worker_main(i);
        });
    }
}

ThreadPool::~ThreadPool() {
    stop_.store(true);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        wake_.notify_all();
    }
    for (std::thread& t : workers_) t.join();
}

void ThreadPool::parallel_for(int64_t n, int64_t grain, const Task& fn) {
    if (n <= 0) return;
    grain = std::max<int64_t>(1, grain);
    if (n_threads_ == 1 || n <= grain) {
        fn(0, n, 0);
        return;
    }
    task_ = &fn;
    task_n_ = n;
    task_grain_ = grain;
    next_chunk_.store(0, std::memory_order_relaxed);
    pending_.store(n_threads_ - 1, std::memory_order_relaxed);
    generation_.fetch_add(1);  // seq_cst: publishes the task, ordered against sleepers_
    if (sleepers_.load() > 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        wake_.notify_all();
    }
    run_chunks(0);
    while (pending_.load(std::memory_order_acquire) != 0) cpu_relax();
    task_ = nullptr;
}

void ThreadPool::run_chunks(int thread_index) {
    const Task& fn = *task_;
    const int64_t n = task_n_;
    const int64_t grain = task_grain_;
    for (;;) {
        const int64_t begin = next_chunk_.fetch_add(grain, std::memory_order_relaxed);
        if (begin >= n) break;
        fn(begin, std::min(n, begin + grain), thread_index);
    }
}

void ThreadPool::worker_main(int index) {
    uint64_t seen = 0;
    for (;;) {
        uint64_t gen = generation_.load(std::memory_order_acquire);
        if (gen == seen && !stop_.load(std::memory_order_relaxed)) {
            const double spin_start = now_seconds();
            int spins = 0;
            while ((gen = generation_.load(std::memory_order_acquire)) == seen &&
                   !stop_.load(std::memory_order_relaxed)) {
                cpu_relax();
                if (++spins == 1024) {
                    spins = 0;
                    if (now_seconds() - spin_start > kSpinSeconds) break;
                }
            }
            if (gen == seen && !stop_.load()) {
                std::unique_lock<std::mutex> lock(mutex_);
                sleepers_.fetch_add(1);
                wake_.wait(lock, [&] { return generation_.load() != seen || stop_.load(); });
                sleepers_.fetch_sub(1);
                gen = generation_.load(std::memory_order_acquire);
            }
        }
        if (stop_.load()) return;
        seen = gen;
        run_chunks(index);
        pending_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

}  // namespace fenrir
