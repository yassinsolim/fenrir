// ARM64 NEON CPU backend: runs the full forward pass on the host, reading
// weights straight from the memory-mapped GGUF file. It is the reference the
// OpenCL backend is checked against.
#pragma once

#include <memory>

#include "engine/backend.hpp"

namespace fenrir {

std::unique_ptr<Backend> make_cpu_backend(const Model& model, const BackendOptions& options);

}  // namespace fenrir
