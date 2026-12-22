#include "common/cpu_info.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <utility>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sched.h>
#include <unistd.h>
#endif

namespace fenrir {

#if defined(__APPLE__)

std::vector<int> performance_cpus() {
    int count = 0;
    size_t len = sizeof(count);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &count, &len, nullptr, 0) != 0 || count <= 0) {
        count = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    }
    std::vector<int> cpus(static_cast<size_t>(count));
    std::iota(cpus.begin(), cpus.end(), 0);
    return cpus;
}

void pin_current_thread(int) {}

#else

namespace {

long read_max_freq_khz(int cpu) {
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq");
    long khz = -1;
    if (!(file >> khz)) return -1;
    return khz;
}

}  // namespace

std::vector<int> performance_cpus() {
    const long n_conf = sysconf(_SC_NPROCESSORS_CONF);
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool have_mask = sched_getaffinity(0, sizeof(allowed), &allowed) == 0;

    std::vector<std::pair<long, int>> freq_cpu;  // (max kHz, cpu)
    std::vector<int> all;
    for (int cpu = 0; cpu < n_conf && cpu < CPU_SETSIZE; ++cpu) {
        if (have_mask && !CPU_ISSET(cpu, &allowed)) continue;
        all.push_back(cpu);
        const long khz = read_max_freq_khz(cpu);
        if (khz > 0) freq_cpu.emplace_back(khz, cpu);
    }
    if (all.empty()) all.push_back(0);
    if (freq_cpu.size() != all.size()) return all;  // no reliable frequency data

    std::sort(freq_cpu.begin(), freq_cpu.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    const long slowest = freq_cpu.back().first;
    const bool heterogeneous = freq_cpu.front().first != slowest;
    std::vector<int> cpus;
    for (const auto& [khz, cpu] : freq_cpu) {
        if (!heterogeneous || khz > slowest) cpus.push_back(cpu);
    }
    return cpus;
}

void pin_current_thread(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

#endif

int default_thread_count() { return static_cast<int>(performance_cpus().size()); }

}  // namespace fenrir
