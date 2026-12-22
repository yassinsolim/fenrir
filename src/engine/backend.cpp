#include "engine/backend.hpp"

#include <algorithm>

#include "cpu/cpu_backend.hpp"
#include "opencl/opencl_backend.hpp"

namespace fenrir {

const char* backend_name(BackendKind kind) { return kind == BackendKind::Cpu ? "cpu" : "opencl"; }

std::optional<BackendKind> parse_backend(std::string_view name) {
    if (name == "cpu") return BackendKind::Cpu;
    if (name == "opencl") return BackendKind::OpenCL;
    return std::nullopt;
}

int resolve_context(int requested, int n_ctx_train) {
    if (requested > 0) return requested;
    return n_ctx_train > 0 ? std::min(n_ctx_train, kDefaultContext) : kDefaultContext;
}

BackendKind default_backend() {
#if defined(__ANDROID__)
    return BackendKind::OpenCL;
#else
    return BackendKind::Cpu;
#endif
}

std::unique_ptr<Backend> create_backend(BackendKind kind, const Model& model, const BackendOptions& options) {
    if (kind == BackendKind::Cpu) return make_cpu_backend(model, options);
    return make_opencl_backend(model, options);
}

}  // namespace fenrir
