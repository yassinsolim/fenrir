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
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ3_XXS = 18,
    IQ3_S = 21,
    IQ2_S = 22,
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
// Q4_K / Q5_K: eight 32-element sub-blocks, each with a 6-bit scale and a
// 6-bit minimum: x = d * scale * q - dmin * min.
struct BlockQ4_K {
    uint16_t d;          // fp16 scale of the sub-block scales
    uint16_t dmin;       // fp16 scale of the sub-block minimums
    uint8_t scales[12];  // packed 6-bit scales and minimums (see k_scale_min)
    uint8_t qs[128];     // per 64 elements: 32 low nibbles, then the same bytes' high nibbles
};
struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];      // fifth bit: bit 2c (low half) and 2c+1 (high half) of chunk c
    uint8_t qs[128];
};
// IQ3_XXS: per 32 elements, eight indices into the 256-entry 3-bit grid
// (four magnitudes each) and one uint32 holding four 7-bit sign-pattern
// indices and a 4-bit scale: x = d * (0.5 + scale) / 2 * grid * sign.
struct BlockIQ3_XXS {
    uint16_t d;
    uint8_t qs[96];      // 64 grid indices, then 8 little-endian uint32 sign/scale words
};
// IQ3_S: 9-bit indices into the 512-entry grid, explicit sign bits and a
// 4-bit scale per 32 elements: x = d * (1 + 2 * scale) * grid * sign.
struct BlockIQ3_S {
    uint16_t d;
    uint8_t qs[64];      // low 8 bits of the grid indices
    uint8_t qh[8];       // ninth index bit, one byte per 32 elements
    uint8_t signs[32];   // one sign bit per element
    uint8_t scales[4];   // two 4-bit scales per byte
};
// IQ2_S: 10-bit indices into the 1024-entry grid (eight magnitudes each),
// explicit sign bits and a 4-bit scale per 16 elements:
// x = d * (0.5 + scale) / 4 * grid * sign.
struct BlockIQ2_S {
    uint16_t d;
    uint8_t qs[64];      // 32 low index bytes, then 32 sign bytes
    uint8_t qh[8];       // two high index bits per 8 elements
    uint8_t scales[8];   // per 32 elements: low nibble for the first 16, high for the last 16
};

static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block layout");
static_assert(sizeof(BlockQ4_1) == 20, "Q4_1 block layout");
static_assert(sizeof(BlockQ5_0) == 22, "Q5_0 block layout");
static_assert(sizeof(BlockQ5_1) == 24, "Q5_1 block layout");
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block layout");
static_assert(sizeof(BlockQ6_K) == 210, "Q6_K block layout");
static_assert(sizeof(BlockQ4_K) == 144, "Q4_K block layout");
static_assert(sizeof(BlockQ5_K) == 176, "Q5_K block layout");
static_assert(sizeof(BlockIQ3_XXS) == 98, "IQ3_XXS block layout");
static_assert(sizeof(BlockIQ3_S) == 110, "IQ3_S block layout");
static_assert(sizeof(BlockIQ2_S) == 82, "IQ2_S block layout");

// Scale and minimum of sub-block j (0..7) of a Q4_K / Q5_K block.
inline void k_scale_min(int j, const uint8_t* q, uint8_t& scale, uint8_t& min) {
    if (j < 4) {
        scale = q[j] & 63;
        min = q[j + 4] & 63;
    } else {
        scale = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        min = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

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
