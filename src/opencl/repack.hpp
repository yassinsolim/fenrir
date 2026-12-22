// GPU weight layouts and the host-side repacking from GGUF blocks.
//
// Every GPU format stores a matrix as 32-element blocks in "block-major,
// row-minor" order: component c of block b of row r lives at index
// (b * parts + c) * rows_pad + r. One work-item computes one output row, so the
// 64/128 lanes of an Adreno wave read consecutive 16-byte vectors: fully
// coalesced 128-bit loads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/gguf.hpp"

namespace fenrir {

class ThreadPool;

enum class GpuFormat {
    Q4_0,  // Q4_0 as-is:     uint4 nibbles + half scale                        (18 B / 32 weights)
    Q8A,   // Q4_1/Q5_x/Q8_0: 2 x uint4 int8 + half scale (+ half min)          (34-36 B / 32 weights)
    Q6,    // Q6_K:           uint4 low nibbles + uint2 high bits + char2 scales + half scale (28 B / 32)
    F16,   // F16/F32:        4 x uint4 of halves                               (64 B / 32 weights)
};

const char* gpu_format_name(GpuFormat f);
// True when `t` has a GPU layout (K-quants other than Q6_K and the IQ
// formats run on the CPU backend only).
bool gpu_format_supported(GgmlType t);
// The lossless GPU format for a GGUF type (F32 is stored as F16). Throws
// std::invalid_argument for types without one.
GpuFormat gpu_format_for(GgmlType t);
// True when the Q8A layout needs the min term (Q4_1 / Q5_1 sources).
bool gpu_format_has_min(GgmlType t);

// Host copy of one row shard of a repacked matrix.
struct PackedShard {
    GpuFormat format = GpuFormat::Q4_0;
    bool has_min = false;
    int64_t row0 = 0;      // first matrix row in this shard
    int64_t rows = 0;      // rows in this shard
    int64_t rows_pad = 0;  // padded row count (multiple of kRowAlign)
    int64_t nb = 0;        // 32-element blocks per row
    std::vector<uint8_t> qs;  // Q4_0/Q6: uint4 [nb][rows_pad]; Q8A: uint4 [2 nb][rows_pad]; F16: uint4 [4 nb][rows_pad]
    std::vector<uint8_t> d;   // half [nb][rows_pad] (Q4_0, Q8A, Q6)
    std::vector<uint8_t> m;   // half [nb][rows_pad] (Q8A with min)
    std::vector<uint8_t> hi;  // uint2 [nb][rows_pad] (Q6)
    std::vector<uint8_t> sc;  // char2 [nb][rows_pad] (Q6)

    size_t bytes() const { return qs.size() + d.size() + m.size() + hi.size() + sc.size(); }
};

// Rows are padded to a multiple of this so any work-group size up to 128 tiles them.
constexpr int64_t kRowAlign = 128;

// Bytes of the largest single component buffer for `rows` rows of `t`.
size_t packed_largest_component(GgmlType t, int64_t k, int64_t rows);
// Bytes of all components for `rows` rows of `t`.
size_t packed_bytes(GgmlType t, int64_t k, int64_t rows);

// Repacks rows [row0, row0 + rows) of the 2-D tensor `t`.
PackedShard repack_rows(const GgufTensor& t, int64_t row0, int64_t rows, ThreadPool* pool);

// Dequantizes one row of a packed shard (`r` is relative to the shard) back
// to fp32; the exact inverse the GPU kernels compute with.
void unpack_row(const PackedShard& s, int64_t r, float* out);

}  // namespace fenrir
