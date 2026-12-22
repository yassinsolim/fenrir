// GGML tensor element types and block formats used by GGUF files.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fenrir {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q6_K = 14,
};

// True for the element types Fenrir can load and compute with.
bool ggml_type_supported(uint32_t raw_type);
// Name of any ggml type id (supported or not), e.g. "Q4_K".
const char* ggml_type_name(uint32_t raw_type);
inline const char* ggml_type_name(GgmlType t) { return ggml_type_name(static_cast<uint32_t>(t)); }
// Elements per block (1 for F32/F16).
int64_t ggml_block_size(GgmlType t);
// Bytes per block.
size_t ggml_block_bytes(GgmlType t);
// Bytes for `n` elements; `n` must be a multiple of the block size.
size_t ggml_row_bytes(GgmlType t, int64_t n);

constexpr int kQK = 32;     // elements per Q4/Q5/Q8 block
constexpr int kQK_K = 256;  // elements per K-quant super-block

struct BlockQ4_0 {
    uint16_t d;       // fp16 scale
    uint8_t qs[16];   // element j in the low nibble of qs[j], element j+16 in the high nibble
};
struct BlockQ4_1 {
    uint16_t d;
    uint16_t m;       // fp16 minimum
    uint8_t qs[16];
};
struct BlockQ5_0 {
    uint16_t d;
    uint8_t qh[4];    // fifth bit of each element
    uint8_t qs[16];
};
struct BlockQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct BlockQ6_K {
    uint8_t ql[128];     // low 4 bits
    uint8_t qh[64];      // high 2 bits
    int8_t scales[16];   // one scale per 16 elements
    uint16_t d;          // fp16 super-block scale
};

static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block layout");
static_assert(sizeof(BlockQ4_1) == 20, "Q4_1 block layout");
static_assert(sizeof(BlockQ5_0) == 22, "Q5_0 block layout");
static_assert(sizeof(BlockQ5_1) == 24, "Q5_1 block layout");
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block layout");
static_assert(sizeof(BlockQ6_K) == 210, "Q6_K block layout");

// Dequantizes `n` elements (a multiple of the block size) to fp32.
void dequantize_row(GgmlType t, const void* src, float* dst, int64_t n);

// Reference quantizers (bit-identical to ggml's *_ref functions).
void quantize_row_q4_0(const float* src, BlockQ4_0* dst, int64_t n);
void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int64_t n);

// Activation quantization for the CPU integer dot products: per 32 elements,
// int8 values `q`, scale `d` and `s = d * sum(q)` (used by the min term of
// Q4_1/Q5_1). `n` must be a multiple of 32.
void quantize_activations_q8(const float* x, int64_t n, int8_t* q, float* d, float* s);

}  // namespace fenrir
