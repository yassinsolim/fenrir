// CPU kernels of the .basalt Qwen4 engine: STQ-Trellis PAIR1 routed-expert
// matrices with their 128-point Hadamard transforms, the dense INT8 / FP8 /
// BF16 row GEMVs, and the IQ4_NL / Q8_0 row decoders of the embedding tables.
// Every kernel has an ARM64 NEON fast path and a portable scalar version; the
// scalar versions are always compiled so tests can hold the two against each
// other and against FP64.
//
// STQ-PAIR1 (rate n, even in [24, 64], n / 16 bits per weight, type id
// 192 + (n - 24) / 2): a matrix of n_in inputs and n_out outputs is
//   y = H(inner * H(x * suh)) * svh
// with H the normalized Hadamard transform per block of 128 values and suh /
// svh fp16 vectors stored in the expert blob. `inner` is a grid of 16x16 tiles
// stored pair-major, [n_out/32][n_in/16][2][n halfwords]: two output bands of
// one input tile sit next to each other. A tile is a tail-biting bit stream
// (little-endian uint32 words, most significant bit first); pair j of the 128
// pairs of a tile reads the 16-bit window ending at bit ((2j + 2) * n) >> 4 and
// decodes it into two weights through the rate's PAIR1 row (multiplier,
// rotation, two masks): each weight is the sum of the two fp16 halves of the
// masked product times 4096, an exact integer multiple of 1/4096. Pair j
// holds inputs in, in + 1 of output out, with in = 2 ((j / 4) % 4) + 8 (j % 2)
// and out = j / 16 + 8 ((j % 4) / 2).
//
// The CPU rows quantize the prepared activation H(x * suh) to 15-bit integers
// with one scale per 128 values (|q| <= 16384, d = amax / 16384) and decode the
// weights as exact integers, so the NEON and scalar kernels add the same
// integer products in the same order and return identical floats.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fenrir::basalt {

inline constexpr uint32_t kStqTypeBase = 192;
inline constexpr int kStqMinRate = 24;
inline constexpr int kStqMaxRate = 64;
inline constexpr int kStqBlock = 128;     // Hadamard block and activation scale block
inline constexpr int kStqMaxInputs = 8192;

inline bool stq_type_supported(uint32_t type) {
    return type >= kStqTypeBase && type <= kStqTypeBase + (kStqMaxRate - kStqMinRate) / 2;
}
// The halfword count n of an STQ-PAIR1 type id (0 for other types).
inline int stq_rate(uint32_t type) {
    return stq_type_supported(type) ? kStqMinRate + 2 * static_cast<int>(type - kStqTypeBase) : 0;
}
// Bytes of an n_in x n_out matrix at rate n: (n_in / 16) * (n_out / 16) tiles of 2n bytes.
inline uint64_t stq_matrix_bytes(int rate, uint64_t n_in, uint64_t n_out) {
    return n_in * n_out * static_cast<uint64_t>(rate) / 128;
}

// One row of the PAIR1 codebook (scale 4096 at every rate).
struct StqPairRow {
    uint32_t mult;
    uint32_t rot;    // 3 or 19
    uint32_t mask0;  // weight of input `in`
    uint32_t mask1;  // weight of input `in + 1`, applied to the product rotated left by `rot`
};
// The row of rate n; n must be even and in [24, 64].
const StqPairRow& stq_pair_row(int rate);

// The reference decode of one codeword, as fp16 bits: each weight is
// f16(f16(f16(lo) + f16(hi)) * 4096) of its masked product's halves.
void stq_decode_pair(uint16_t codeword, const StqPairRow& row, uint16_t& w0, uint16_t& w1);
// The same two weights as integers (weight * 4096): the exact sum of the two
// bit fields, rounded to fp16 precision like the reference addition.
void stq_decode_pair_int(uint16_t codeword, const StqPairRow& row, int32_t& w0, int32_t& w1);
// The inner matrix of an STQ-PAIR1 matrix, out[r * n_in + k] (row r = output).
// Every matrix has n_in and n_out multiples of 32 (the layout pairs bands).
void stq_dequant(const uint8_t* w, int n_in, int n_out, int rate, float* out);

// An activation quantized for the STQ rows: q15 values and one scale per 128.
struct StqAct {
    alignas(64) int16_t q[kStqMaxInputs];
    alignas(64) float d[kStqMaxInputs / kStqBlock];
    int n = 0;
};

// y = H(x * scale) per 128 values when `scale_before`, else y = H(x) * scale;
// `scale` is fp16, n a multiple of 128; y may alias x.
void stq_fwht128(const float* x, const uint16_t* scale_f16, float* y, int n, bool scale_before);
// The activation of a prepared input x_prep (n a multiple of 128).
void stq_quantize(const float* x_prep, int n, StqAct& act);
// stq_fwht128(x, suh, ., n, true) followed by stq_quantize, without the
// intermediate vector.
void stq_prep(const float* x, const uint16_t* suh_f16, int n, StqAct& act);
// y[r] = (inner row r) . act for rows [r0, r1) (multiples of 16); `w` is the
// whole matrix (n_out a multiple of 32), n_in a multiple of 128 and at most
// kStqMaxInputs.
void stq_pair1_rows(const uint8_t* w, int n_in, int rate, const StqAct& act, float* y, int r0, int r1);
// The same for up to kStqMaxBatch activations sharing one decode of the weights.
inline constexpr int kStqMaxBatch = 8;
void stq_pair1_rows_batch(const uint8_t* w, int n_in, int rate, const StqAct* const* acts, int n_acts, float* const* ys,
                          int r0, int r1);
// y = inner * x_prep for all n_out rows (quantizes x_prep first).
void stq_pair1_gemv(const uint8_t* w, int n_in, int n_out, int rate, const float* x_prep, float* y);

// Dense row-major GEMVs over `rows` rows of `cols` columns (cols a multiple of
// 32); callers split the rows across threads by offsetting W, the scales and y.
//   gemv_i8_row:       y[r] = scale[r] * sum_k W[r][k] * x[k]      (fp32 activations, exact products)
//   gemv_i8_row_q8:    the same with x quantized to int8 blocks of 32 (quantize_q8) and sdot
//   gemv_fp8_e4m3_row: y[r] = bf16(scale[r]) * sum_k e4m3(W[r][k]) * x[k]
//   gemv_bf16_row:     y[r] = sum_k bf16(W[r][k]) * x[k]
void gemv_i8_row(const int8_t* w, const float* row_scales, const float* x, float* y, int rows, int cols);
void quantize_q8(const float* x, int n, int8_t* xq, float* xd);
void gemv_i8_row_q8(const int8_t* w, const float* row_scales, const int8_t* xq, const float* xd, float* y, int rows,
                    int cols);
void gemv_fp8_e4m3_row(const uint8_t* w, const uint16_t* row_scales_bf16, const float* x, float* y, int rows, int cols);
void gemv_bf16_row(const uint16_t* w, const float* x, float* y, int rows, int cols);

// The same products for n_tok activations over rows [r0, r1) of the whole
// matrix `w`: x[t * ldx + k] in, y[t * ldy + r] out. Every token's sum is
// computed exactly as the single-vector GEMV computes it, so a batch of
// prompt tokens gets the same bits as one token at a time.
void gemm_i8_rows(const int8_t* w, const float* row_scales, const float* x, int ldx, float* y, int ldy, int cols, int r0,
                  int r1, int n_tok);
void gemm_fp8_e4m3_rows(const uint8_t* w, const uint16_t* row_scales_bf16, const float* x, int ldx, float* y, int ldy,
                        int cols, int r0, int r1, int n_tok);
void gemm_bf16_rows(const uint16_t* w, const float* x, int ldx, float* y, int ldy, int cols, int r0, int r1, int n_tok);

// E4M3FN (bias 7) to float through a 256-entry table; 0x7F / 0xFF decode as
// +-480 like the Metal kernels.
const float* fp8_e4m3_table();
inline float fp8_e4m3_to_f32(uint8_t b) { return fp8_e4m3_table()[b]; }

// One row of n values (n a multiple of 32).
void dequant_iq4_nl_row(const uint8_t* src, float* dst, int n);
void dequant_q8_0_row(const uint8_t* src, float* dst, int n);
inline constexpr size_t kIq4NlBlockBytes = 18;  // fp16 scale + 16 bytes of nibbles per 32 values
inline constexpr size_t kQ8_0BlockBytes = 34;   // fp16 scale + 32 int8 per 32 values

// The portable versions of the kernels with a NEON path, for tests.
namespace scalar {
void stq_fwht128(const float* x, const uint16_t* scale_f16, float* y, int n, bool scale_before);
void stq_quantize(const float* x_prep, int n, StqAct& act);
void stq_prep(const float* x, const uint16_t* suh_f16, int n, StqAct& act);
void stq_pair1_rows(const uint8_t* w, int n_in, int rate, const StqAct& act, float* y, int r0, int r1);
void gemv_i8_row(const int8_t* w, const float* row_scales, const float* x, float* y, int rows, int cols);
void quantize_q8(const float* x, int n, int8_t* xq, float* xd);
void gemv_i8_row_q8(const int8_t* w, const float* row_scales, const int8_t* xq, const float* xd, float* y, int rows,
                    int cols);
void gemv_fp8_e4m3_row(const uint8_t* w, const uint16_t* row_scales_bf16, const float* x, float* y, int rows, int cols);
void gemv_bf16_row(const uint16_t* w, const float* x, float* y, int rows, int cols);
}  // namespace scalar

// True when the NEON paths are compiled in.
bool stq_neon_enabled();

inline float bf16_to_f32(uint16_t v) {
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace fenrir::basalt
