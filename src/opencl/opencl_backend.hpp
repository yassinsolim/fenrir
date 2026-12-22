// Adreno-first OpenCL backend: repacked coalesced weights, fp16 KV cache and
// the whole forward pass on the GPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "engine/backend.hpp"

namespace fenrir {

namespace cl {
struct DeviceInfo;
}

std::unique_ptr<Backend> make_opencl_backend(const Model& model, const BackendOptions& options);

// Compiler options for kKernelSource on `device`: OpenCL C standard, fast
// math, HEAD_DIM and FENRIR_FP16 (when the device has cl_khr_fp16).
std::string opencl_build_options(const cl::DeviceInfo& device, int head_dim);

// Work-group size of the matrix kernels (MATMUL_WG_MAX in the kernel source).
inline constexpr size_t kMatmulLocalSize = 128;

// Split-K GEMV: a matrix is computed by work-groups of
// (local_size / split rows) x (split slices of its 32-element blocks).
inline constexpr int kGemvMaxSplit = 16;
inline constexpr size_t kGemvTargetItems = 8192;  // work-items one GEMV launch aims for
inline constexpr size_t kGemvMinRows = 8;         // rows per work-group, keeps loads coalesced

// Slices for a `rows` x (nb blocks) matrix: 1 for large matrices, more for
// small ones so they still occupy the whole GPU.
int gemv_split(int64_t rows, int64_t nb, size_t local_size);

}  // namespace fenrir
