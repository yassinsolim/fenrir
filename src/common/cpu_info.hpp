// CPU topology helpers: performance-core discovery and thread pinning.
#pragma once

#include <vector>

namespace fenrir {

// Logical CPU ids of the performance cores, fastest first. On heterogeneous
// SoCs (big.LITTLE) the slowest cluster is left out; otherwise every core.
std::vector<int> performance_cpus();

// Default worker count for CPU compute: the number of performance cores.
int default_thread_count();

// Pins the calling thread to `cpu` (Linux/Android); no-op on other systems.
void pin_current_thread(int cpu);

}  // namespace fenrir
