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

// Throws std::runtime_error for models opencl_unsupported_reason() rejects.
std::unique_ptr<Backend> make_opencl_backend(const Model& model, const BackendOptions& options);

// Why `model` cannot run on the OpenCL backend (an architecture or weight
// type without GPU kernels), or an empty string when it can.
std::string opencl_unsupported_reason(const Model& model);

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

// Prefill GEMM ("Prefill GEMM tiling" in kernels_cl.hpp): work-groups of
// (local_size / kGemmSlots rows) x (kGemmSlots token slots), each owning one
// tile of at most kGemmSlots * kGemmTokensPerItem tokens.
inline constexpr size_t kGemmSlots = 4;
inline constexpr size_t kGemmTokensPerItem = 4;   // GEMM_TPL in the kernel source
inline constexpr size_t kGemmMinTile = 4;         // shortest tile used to spread a small matrix
inline constexpr size_t kGemmGroupsPerCu = 16;    // work-groups per compute unit a launch aims for

struct GemmLaunch {
    size_t global[2];
    size_t local[2];
};

// Geometry for n_tokens (> 1) tokens of a matrix with rows_pad rows: tiles as
// long as the work-group can hold, shortened (down to kGemmMinTile tokens)
// while fewer than kGemmGroupsPerCu work-groups per compute unit would run.
GemmLaunch gemm_launch(int64_t rows_pad, int n_tokens, size_t local_size, unsigned compute_units);

// Attention work-groups (ATT_WG) and query tokens per prefill work-group (ATT_QT).
inline constexpr size_t kAttentionLocal = 64;
inline constexpr size_t kAttentionTile = 8;

}  // namespace fenrir
