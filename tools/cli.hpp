// Command-line helpers shared by fenrir-run, fenrir-bench and fenrir-serve.
#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

#include "basalt/basalt_file.hpp"
#include "engine/backend.hpp"

namespace fenrir::tools {

struct CommonArgs {
    std::string model;
    BackendKind backend = default_backend();
    int n_ctx = kDefaultContext;  // 0 = the trained context, capped at kDefaultContext
    int threads = 0;    // 0 = one per performance core
    int batch = 256;    // prompt tokens per forward pass
    int expert_cache_mb = 0;  // .basalt routed-expert cache; 0 = sized from free memory
    bool verbose = false;
};

inline const char* kCommonUsage =
    "  -m, --model PATH       GGUF model file (llama / qwen2 / muse-glimmer; Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,\n"
    "                         Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ2_S, F16, F32; K-quant and IQ models run\n"
    "                         on the CPU, memory-mapped and streamed from storage when RAM is short)\n"
    "                         or .basalt pack (Qwen4 MoE, STQ-PAIR1 experts streamed from storage; CPU)\n"
    "  --backend NAME         opencl | cpu (default: opencl on Android, cpu elsewhere)\n"
    "  -c, --ctx N            KV cache context length (default: 4096; 0 = trained length, at most 4096)\n"
    "  -t, --threads N        CPU threads (default: one per performance core)\n"
    "  -b, --batch N          prompt tokens per forward pass (default: 256; .basalt: at most 64)\n"
    "  --expert-cache-mb N    .basalt: routed-expert LRU cache in MiB (default: free memory minus 1.5 GiB\n"
    "                         after the resident weights)\n"
    "  -v, --verbose          verbose logging\n";

inline std::string next_value(int argc, char** argv, int& i) {
    if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
    return argv[++i];
}

inline int to_int(const std::string& s, const char* what) {
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') throw std::invalid_argument(std::string("invalid integer for ") + what + ": " + s);
    return static_cast<int>(v);
}

inline float to_float(const std::string& s, const char* what) {
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0') throw std::invalid_argument(std::string("invalid number for ") + what + ": " + s);
    return v;
}

// Consumes one common option at argv[i] (and its value); false if not one.
inline bool parse_common(int argc, char** argv, int& i, CommonArgs& a) {
    const std::string_view arg = argv[i];
    if (arg == "-m" || arg == "--model") {
        a.model = next_value(argc, argv, i);
    } else if (arg == "--backend") {
        const std::string name = next_value(argc, argv, i);
        const auto kind = parse_backend(name);
        if (!kind) throw std::invalid_argument("unknown backend '" + name + "' (use opencl or cpu)");
        a.backend = *kind;
    } else if (arg == "-c" || arg == "--ctx") {
        a.n_ctx = to_int(next_value(argc, argv, i), "--ctx");
    } else if (arg == "-t" || arg == "--threads") {
        a.threads = to_int(next_value(argc, argv, i), "--threads");
    } else if (arg == "-b" || arg == "--batch") {
        a.batch = to_int(next_value(argc, argv, i), "--batch");
    } else if (arg == "--expert-cache-mb") {
        a.expert_cache_mb = to_int(next_value(argc, argv, i), "--expert-cache-mb");
        if (a.expert_cache_mb < 0) throw std::invalid_argument("--expert-cache-mb must be >= 0");
    } else if (arg == "-v" || arg == "--verbose") {
        a.verbose = true;
    } else {
        return false;
    }
    return true;
}

// The device a model runs on, for messages before it loads: .basalt packs
// always run on the CPU engine.
inline const char* device_label(const CommonArgs& a) {
    return basalt::is_basalt_file(a.model) ? "cpu (.basalt)" : backend_name(a.backend);
}

inline BackendOptions backend_options(const CommonArgs& a) {
    BackendOptions o;
    o.n_ctx = a.n_ctx;
    o.n_threads = a.threads;
    o.max_batch = a.batch;
    o.expert_cache_bytes = static_cast<uint64_t>(a.expert_cache_mb) << 20;
    return o;
}

}  // namespace fenrir::tools
