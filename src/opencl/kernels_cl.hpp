// OpenCL C source of every Fenrir GPU kernel, compiled at model load with
//   -DHEAD_DIM=<head dim>  and  -DFENRIR_FP16 when the device has cl_khr_fp16.
//
// With FENRIR_FP16 the Q4_0 hot loops multiply in half precision (twice the
// ALU rate on Adreno); without it the same code runs in fp32, so the kernels
// also build on OpenCL 1.2 devices without half arithmetic. Activations and
// the KV cache are stored as half either way (vload_half / vstore_half_rte
// are core OpenCL).
#pragma once

namespace fenrir {

inline constexpr const char* kKernelSource = R"CLC(
#ifdef FENRIR_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef half real;
typedef half4 real4;
#define LOAD_X4(i, p) vload4((i), (p))
#else
typedef float real;
typedef float4 real4;
#define LOAD_X4(i, p) vload_half4((i), (p))
#endif

#define GEMM_TQ 8
#define MATMUL_WG_MAX 128
#define NORM_WG_MAX 256
#define ARGMAX_WG_MAX 256
#define ATT_WG 64
#define ATT_CHUNK 256
#define ATT_NACC ((HEAD_DIM + ATT_WG - 1) / ATT_WG)

inline float hsum4(const real4 a) {
    const float4 f = convert_float4(a);
    return (f.x + f.y) + (f.z + f.w);
}

inline float hsum8(const float8 a) {
    const float4 f = a.lo + a.hi;
    return (f.x + f.y) + (f.z + f.w);
}

// GEMV work-groups are (R rows) x (S split-K slices): slice s of row r sums
// blocks s, s + S, s + 2S, ... and the slices are added in local memory, so
// small matrices still launch enough work-items to hide memory latency.
// Lanes of one slice read consecutive rows: loads stay coalesced.
inline float splitk_sum(float sum, __local float* part) {
    const int S = get_local_size(1);
    if (S == 1) return sum;
    const int lr = get_local_id(0);
    const int R = get_local_size(0);
    const int s = get_local_id(1);
    part[lr + R * s] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s == 0) {
        for (int j = 1; j < S; ++j) sum += part[lr + R * j];
    }
    return sum;
}

// y[i] = v (+ bias[bias_i]), or y[i] += ... when accumulating into the residual stream.
inline void store_out(__global float* y, const size_t i, __global const float* bias, const int bias_i, float v,
                      const int accumulate) {
    if (bias) v += bias[bias_i];
    y[i] = accumulate ? y[i] + v : v;
}

// ---------------------------------------------------------------------------
// Q4_0: uint4 nibbles [nb][M_pad] + half scales [nb][M_pad].
// Byte j of a block holds element j (low nibble) and element j + 16 (high).
// ---------------------------------------------------------------------------

inline real4 q4_lo(const uint v) {
    return (real4)((real)(v & 15u), (real)((v >> 8) & 15u), (real)((v >> 16) & 15u), (real)((v >> 24) & 15u)) - (real)8;
}

inline real4 q4_hi(const uint v) {
    return (real4)((real)((v >> 4) & 15u), (real)((v >> 12) & 15u), (real)((v >> 20) & 15u), (real)(v >> 28)) - (real)8;
}

// Unscaled dot of one Q4_0 block with 32 activations.
inline float q4_0_dot(const uint4 w, __global const half* xb) {
    const real4 a = q4_lo(w.x) * LOAD_X4(0, xb) + q4_lo(w.y) * LOAD_X4(1, xb) + q4_lo(w.z) * LOAD_X4(2, xb) +
                    q4_lo(w.w) * LOAD_X4(3, xb) + q4_hi(w.x) * LOAD_X4(4, xb) + q4_hi(w.y) * LOAD_X4(5, xb) +
                    q4_hi(w.z) * LOAD_X4(6, xb) + q4_hi(w.w) * LOAD_X4(7, xb);
    return hsum4(a);
}

// Decode: global (M_pad, S), local (R, S); a wave reads consecutive uint4 per block.
__kernel void gemv_q4_0_u4_f16(__global const uint4* qs, __global const half* d, __global const half* x,
                               __global float* y, __global const float* bias,
                               const int M, const int M_pad, const int nb, const int row0, const int accumulate) {
    __local float part[MATMUL_WG_MAX];
    const int r = get_global_id(0);
    float sum = 0.0f;
    for (int b = get_local_id(1); b < nb; b += get_local_size(1)) {
        const size_t i = (size_t)b * M_pad + r;
        sum += vload_half(i, d) * q4_0_dot(qs[i], x + b * 32);
    }
    sum = splitk_sum(sum, part);
    if (get_local_id(1) == 0 && r < M) store_out(y, row0 + r, bias, row0 + r, sum, accumulate);
}

// Prefill: each work-item computes one row for GEMM_TQ tokens, so every
// weight block is fetched once per GEMM_TQ tokens.
__kernel void gemm_q4_0_u4_f16(__global const uint4* qs, __global const half* d, __global const half* x,
                               __global float* y, __global const float* bias,
                               const int M, const int M_pad, const int nb, const int row0,
                               const int T, const int ldy, const int accumulate) {
    const int r = get_global_id(0);
    const int t0 = get_global_id(1) * GEMM_TQ;
    if (r >= M) return;
    const int K = nb * 32;
    const int nt = min(GEMM_TQ, T - t0);
    float acc[GEMM_TQ];
    for (int t = 0; t < GEMM_TQ; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const size_t i = (size_t)b * M_pad + r;
        const uint4 w = qs[i];
        const float s = vload_half(i, d);
        const real4 w0 = q4_lo(w.x), w1 = q4_lo(w.y), w2 = q4_lo(w.z), w3 = q4_lo(w.w);
        const real4 w4 = q4_hi(w.x), w5 = q4_hi(w.y), w6 = q4_hi(w.z), w7 = q4_hi(w.w);
        __global const half* xb = x + (size_t)t0 * K + b * 32;
        for (int t = 0; t < GEMM_TQ; ++t) {
            if (t < nt) {
                __global const half* xt = xb + (size_t)t * K;
                const real4 a = w0 * LOAD_X4(0, xt) + w1 * LOAD_X4(1, xt) + w2 * LOAD_X4(2, xt) + w3 * LOAD_X4(3, xt) +
                                w4 * LOAD_X4(4, xt) + w5 * LOAD_X4(5, xt) + w6 * LOAD_X4(6, xt) + w7 * LOAD_X4(7, xt);
                acc[t] += s * hsum4(a);
            }
        }
    }
    for (int t = 0; t < GEMM_TQ; ++t) {
        if (t < nt) store_out(y, (size_t)(t0 + t) * ldy + row0 + r, bias, row0 + r, acc[t], accumulate);
    }
}

// ---------------------------------------------------------------------------
// Q8A (lossless home of Q4_1 / Q5_0 / Q5_1 / Q8_0): 32 int8 values as two
// uint4 [2 nb][M_pad], half scale d and optional half min m: w = d * q + m.
// ---------------------------------------------------------------------------

inline float q8a_half_dot(const uint4 w, __global const half* xb) {
    return dot(convert_float4(as_char4(w.x)), vload_half4(0, xb)) + dot(convert_float4(as_char4(w.y)), vload_half4(1, xb)) +
           dot(convert_float4(as_char4(w.z)), vload_half4(2, xb)) + dot(convert_float4(as_char4(w.w)), vload_half4(3, xb));
}

inline float sum32(__global const half* xb) {
    return hsum8(vload_half8(0, xb)) + hsum8(vload_half8(1, xb)) + hsum8(vload_half8(2, xb)) + hsum8(vload_half8(3, xb));
}

__kernel void gemv_q8a(__global const uint4* qs, __global const half* d, __global const half* m,
                       __global const half* x, __global float* y, __global const float* bias,
                       const int M, const int M_pad, const int nb, const int row0, const int has_min,
                       const int accumulate) {
    __local float part[MATMUL_WG_MAX];
    const int r = get_global_id(0);
    float sum = 0.0f;
    for (int b = get_local_id(1); b < nb; b += get_local_size(1)) {
        const size_t i = (size_t)b * M_pad + r;
        __global const half* xb = x + b * 32;
        const float q = q8a_half_dot(qs[(size_t)(2 * b) * M_pad + r], xb) +
                        q8a_half_dot(qs[(size_t)(2 * b + 1) * M_pad + r], xb + 16);
        sum += vload_half(i, d) * q;
        if (has_min) sum += vload_half(i, m) * sum32(xb);
    }
    sum = splitk_sum(sum, part);
    if (get_local_id(1) == 0 && r < M) store_out(y, row0 + r, bias, row0 + r, sum, accumulate);
}

__kernel void gemm_q8a(__global const uint4* qs, __global const half* d, __global const half* m,
                       __global const half* x, __global float* y, __global const float* bias,
                       const int M, const int M_pad, const int nb, const int row0, const int has_min,
                       const int T, const int ldy, const int accumulate) {
    const int r = get_global_id(0);
    const int t0 = get_global_id(1) * GEMM_TQ;
    if (r >= M) return;
    const int K = nb * 32;
    const int nt = min(GEMM_TQ, T - t0);
    float acc[GEMM_TQ];
    for (int t = 0; t < GEMM_TQ; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const size_t i = (size_t)b * M_pad + r;
        const uint4 wa = qs[(size_t)(2 * b) * M_pad + r];
        const uint4 wb = qs[(size_t)(2 * b + 1) * M_pad + r];
        const float4 w0 = convert_float4(as_char4(wa.x)), w1 = convert_float4(as_char4(wa.y));
        const float4 w2 = convert_float4(as_char4(wa.z)), w3 = convert_float4(as_char4(wa.w));
        const float4 w4 = convert_float4(as_char4(wb.x)), w5 = convert_float4(as_char4(wb.y));
        const float4 w6 = convert_float4(as_char4(wb.z)), w7 = convert_float4(as_char4(wb.w));
        const float s = vload_half(i, d);
        const float mn = has_min ? vload_half(i, m) : 0.0f;
        __global const half* xb = x + (size_t)t0 * K + b * 32;
        for (int t = 0; t < GEMM_TQ; ++t) {
            if (t < nt) {
                __global const half* xt = xb + (size_t)t * K;
                const float q = dot(w0, vload_half4(0, xt)) + dot(w1, vload_half4(1, xt)) + dot(w2, vload_half4(2, xt)) +
                                dot(w3, vload_half4(3, xt)) + dot(w4, vload_half4(4, xt)) + dot(w5, vload_half4(5, xt)) +
                                dot(w6, vload_half4(6, xt)) + dot(w7, vload_half4(7, xt));
                acc[t] += s * q;
                if (has_min) acc[t] += mn * sum32(xt);
            }
        }
    }
    for (int t = 0; t < GEMM_TQ; ++t) {
        if (t < nt) store_out(y, (size_t)(t0 + t) * ldy + row0 + r, bias, row0 + r, acc[t], accumulate);
    }
}

// ---------------------------------------------------------------------------
// Q6 (lossless Q6_K): per 32-element block, uint4 low nibbles (Q4_0 order),
// uint2 high bit pairs (.x: elements 0-15, .y: 16-31, element j at bits 2j),
// char2 sub-block scales and the half super-block scale:
// w = d * sc[j / 16] * (q - 32).
// ---------------------------------------------------------------------------

// Four 6-bit values: nibbles at bits 0/8/16/24 of `nib`, bit pairs at bits 0/2/4/6 of `hb`.
inline float4 q6_quad(const uint nib, const uint hb) {
    return (float4)((float)((nib & 15u) | ((hb & 3u) << 4)), (float)(((nib >> 8) & 15u) | (((hb >> 2) & 3u) << 4)),
                    (float)(((nib >> 16) & 15u) | (((hb >> 4) & 3u) << 4)),
                    (float)(((nib >> 24) & 15u) | (((hb >> 6) & 3u) << 4))) - 32.0f;
}

// Returns the dots of elements 0-15 and 16-31 with the activations.
inline float2 q6_dot(const uint4 lo, const uint2 hi, __global const half* xb) {
    const float s0 = dot(q6_quad(lo.x, hi.x), vload_half4(0, xb)) + dot(q6_quad(lo.y, hi.x >> 8), vload_half4(1, xb)) +
                     dot(q6_quad(lo.z, hi.x >> 16), vload_half4(2, xb)) + dot(q6_quad(lo.w, hi.x >> 24), vload_half4(3, xb));
    const float s1 = dot(q6_quad(lo.x >> 4, hi.y), vload_half4(4, xb)) + dot(q6_quad(lo.y >> 4, hi.y >> 8), vload_half4(5, xb)) +
                     dot(q6_quad(lo.z >> 4, hi.y >> 16), vload_half4(6, xb)) + dot(q6_quad(lo.w >> 4, hi.y >> 24), vload_half4(7, xb));
    return (float2)(s0, s1);
}

__kernel void gemv_q6(__global const uint4* qs, __global const uint2* hi, __global const char2* sc,
                      __global const half* d, __global const half* x, __global float* y, __global const float* bias,
                      const int M, const int M_pad, const int nb, const int row0, const int accumulate) {
    __local float part[MATMUL_WG_MAX];
    const int r = get_global_id(0);
    float sum = 0.0f;
    for (int b = get_local_id(1); b < nb; b += get_local_size(1)) {
        const size_t i = (size_t)b * M_pad + r;
        const float2 p = q6_dot(qs[i], hi[i], x + b * 32);
        const float2 s = convert_float2(sc[i]);
        sum += vload_half(i, d) * (s.x * p.x + s.y * p.y);
    }
    sum = splitk_sum(sum, part);
    if (get_local_id(1) == 0 && r < M) store_out(y, row0 + r, bias, row0 + r, sum, accumulate);
}

__kernel void gemm_q6(__global const uint4* qs, __global const uint2* hi, __global const char2* sc,
                      __global const half* d, __global const half* x, __global float* y, __global const float* bias,
                      const int M, const int M_pad, const int nb, const int row0, const int T, const int ldy,
                      const int accumulate) {
    const int r = get_global_id(0);
    const int t0 = get_global_id(1) * GEMM_TQ;
    if (r >= M) return;
    const int K = nb * 32;
    const int nt = min(GEMM_TQ, T - t0);
    float acc[GEMM_TQ];
    for (int t = 0; t < GEMM_TQ; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const size_t i = (size_t)b * M_pad + r;
        const uint4 lo = qs[i];
        const uint2 h = hi[i];
        const float2 s = convert_float2(sc[i]) * vload_half(i, d);
        const float4 w0 = q6_quad(lo.x, h.x) * s.x, w1 = q6_quad(lo.y, h.x >> 8) * s.x;
        const float4 w2 = q6_quad(lo.z, h.x >> 16) * s.x, w3 = q6_quad(lo.w, h.x >> 24) * s.x;
        const float4 w4 = q6_quad(lo.x >> 4, h.y) * s.y, w5 = q6_quad(lo.y >> 4, h.y >> 8) * s.y;
        const float4 w6 = q6_quad(lo.z >> 4, h.y >> 16) * s.y, w7 = q6_quad(lo.w >> 4, h.y >> 24) * s.y;
        __global const half* xb = x + (size_t)t0 * K + b * 32;
        for (int t = 0; t < GEMM_TQ; ++t) {
            if (t < nt) {
                __global const half* xt = xb + (size_t)t * K;
                acc[t] += dot(w0, vload_half4(0, xt)) + dot(w1, vload_half4(1, xt)) + dot(w2, vload_half4(2, xt)) +
                          dot(w3, vload_half4(3, xt)) + dot(w4, vload_half4(4, xt)) + dot(w5, vload_half4(5, xt)) +
                          dot(w6, vload_half4(6, xt)) + dot(w7, vload_half4(7, xt));
            }
        }
    }
    for (int t = 0; t < GEMM_TQ; ++t) {
        if (t < nt) store_out(y, (size_t)(t0 + t) * ldy + row0 + r, bias, row0 + r, acc[t], accumulate);
    }
}

// ---------------------------------------------------------------------------
// F16: 32 halves per block as four 16-byte vectors [4 nb][M_pad].
// ---------------------------------------------------------------------------

__kernel void gemv_f16(__global const half* w, __global const half* x, __global float* y, __global const float* bias,
                       const int M, const int M_pad, const int nb, const int row0, const int accumulate) {
    __local float part[MATMUL_WG_MAX];
    const int r = get_global_id(0);
    float sum = 0.0f;
    for (int b = get_local_id(1); b < nb; b += get_local_size(1)) {
        for (int j = 0; j < 4; ++j) {
            const float8 wv = vload_half8((size_t)(4 * b + j) * M_pad + r, w);
            const float8 xv = vload_half8(4 * b + j, x);
            sum += dot(wv.lo, xv.lo) + dot(wv.hi, xv.hi);
        }
    }
    sum = splitk_sum(sum, part);
    if (get_local_id(1) == 0 && r < M) store_out(y, row0 + r, bias, row0 + r, sum, accumulate);
}

__kernel void gemm_f16(__global const half* w, __global const half* x, __global float* y, __global const float* bias,
                       const int M, const int M_pad, const int nb, const int row0, const int T, const int ldy,
                       const int accumulate) {
    const int r = get_global_id(0);
    const int t0 = get_global_id(1) * GEMM_TQ;
    if (r >= M) return;
    const int K = nb * 32;
    const int nt = min(GEMM_TQ, T - t0);
    float acc[GEMM_TQ];
    for (int t = 0; t < GEMM_TQ; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float8 w0 = vload_half8((size_t)(4 * b + 0) * M_pad + r, w);
        const float8 w1 = vload_half8((size_t)(4 * b + 1) * M_pad + r, w);
        const float8 w2 = vload_half8((size_t)(4 * b + 2) * M_pad + r, w);
        const float8 w3 = vload_half8((size_t)(4 * b + 3) * M_pad + r, w);
        __global const half* xb = x + (size_t)t0 * K + b * 32;
        for (int t = 0; t < GEMM_TQ; ++t) {
            if (t < nt) {
                __global const half* xt = xb + (size_t)t * K;
                const float8 x0 = vload_half8(0, xt), x1 = vload_half8(1, xt), x2 = vload_half8(2, xt), x3 = vload_half8(3, xt);
                acc[t] += dot(w0.lo, x0.lo) + dot(w0.hi, x0.hi) + dot(w1.lo, x1.lo) + dot(w1.hi, x1.hi) +
                          dot(w2.lo, x2.lo) + dot(w2.hi, x2.hi) + dot(w3.lo, x3.lo) + dot(w3.hi, x3.hi);
            }
        }
    }
    for (int t = 0; t < GEMM_TQ; ++t) {
        if (t < nt) store_out(y, (size_t)(t0 + t) * ldy + row0 + r, bias, row0 + r, acc[t], accumulate);
    }
}

// ---------------------------------------------------------------------------
// Token embedding gather straight from a matrix in its GPU layout (the tied
// output projection, or the uploaded token_embd table). Work-item (b, t)
// writes block b of token t's row as fp32 into x[t][K]; rows outside this
// shard [row0, row0 + rows) are left to the launch for their own shard.
// ---------------------------------------------------------------------------

__kernel void embed_q4_0(__global const uint4* qs, __global const half* d, __global const int* tokens,
                         __global float* x, const int K, const int M_pad, const int row0, const int rows) {
    const int b = get_global_id(0);
    const int t = get_global_id(1);
    const int r = tokens[t] - row0;
    if (r < 0 || r >= rows) return;
    const size_t i = (size_t)b * M_pad + r;
    const uint4 w = qs[i];
    const float s = vload_half(i, d);
    __global float* out = x + (size_t)t * K + b * 32;
    vstore4(convert_float4(q4_lo(w.x)) * s, 0, out);
    vstore4(convert_float4(q4_lo(w.y)) * s, 1, out);
    vstore4(convert_float4(q4_lo(w.z)) * s, 2, out);
    vstore4(convert_float4(q4_lo(w.w)) * s, 3, out);
    vstore4(convert_float4(q4_hi(w.x)) * s, 4, out);
    vstore4(convert_float4(q4_hi(w.y)) * s, 5, out);
    vstore4(convert_float4(q4_hi(w.z)) * s, 6, out);
    vstore4(convert_float4(q4_hi(w.w)) * s, 7, out);
}

__kernel void embed_q8a(__global const uint4* qs, __global const half* d, __global const half* m,
                        __global const int* tokens, __global float* x, const int K, const int M_pad,
                        const int row0, const int rows, const int has_min) {
    const int b = get_global_id(0);
    const int t = get_global_id(1);
    const int r = tokens[t] - row0;
    if (r < 0 || r >= rows) return;
    const size_t i = (size_t)b * M_pad + r;
    const float s = vload_half(i, d);
    const float mn = has_min ? vload_half(i, m) : 0.0f;
    __global float* out = x + (size_t)t * K + b * 32;
    for (int h = 0; h < 2; ++h) {
        const uint4 w = qs[(size_t)(2 * b + h) * M_pad + r];
        vstore4(convert_float4(as_char4(w.x)) * s + mn, 4 * h + 0, out);
        vstore4(convert_float4(as_char4(w.y)) * s + mn, 4 * h + 1, out);
        vstore4(convert_float4(as_char4(w.z)) * s + mn, 4 * h + 2, out);
        vstore4(convert_float4(as_char4(w.w)) * s + mn, 4 * h + 3, out);
    }
}

__kernel void embed_q6(__global const uint4* qs, __global const uint2* hi, __global const char2* sc,
                       __global const half* d, __global const int* tokens, __global float* x, const int K,
                       const int M_pad, const int row0, const int rows) {
    const int b = get_global_id(0);
    const int t = get_global_id(1);
    const int r = tokens[t] - row0;
    if (r < 0 || r >= rows) return;
    const size_t i = (size_t)b * M_pad + r;
    const uint4 lo = qs[i];
    const uint2 h = hi[i];
    const float2 s = convert_float2(sc[i]) * vload_half(i, d);
    __global float* out = x + (size_t)t * K + b * 32;
    vstore4(q6_quad(lo.x, h.x) * s.x, 0, out);
    vstore4(q6_quad(lo.y, h.x >> 8) * s.x, 1, out);
    vstore4(q6_quad(lo.z, h.x >> 16) * s.x, 2, out);
    vstore4(q6_quad(lo.w, h.x >> 24) * s.x, 3, out);
    vstore4(q6_quad(lo.x >> 4, h.y) * s.y, 4, out);
    vstore4(q6_quad(lo.y >> 4, h.y >> 8) * s.y, 5, out);
    vstore4(q6_quad(lo.z >> 4, h.y >> 16) * s.y, 6, out);
    vstore4(q6_quad(lo.w >> 4, h.y >> 24) * s.y, 7, out);
}

__kernel void embed_f16(__global const half* w, __global const int* tokens, __global float* x, const int K,
                        const int M_pad, const int row0, const int rows) {
    const int b = get_global_id(0);
    const int t = get_global_id(1);
    const int r = tokens[t] - row0;
    if (r < 0 || r >= rows) return;
    __global float* out = x + (size_t)t * K + b * 32;
    for (int j = 0; j < 4; ++j) vstore8(vload_half8((size_t)(4 * b + j) * M_pad + r, w), j, out);
}

// ---------------------------------------------------------------------------
// Element-wise and normalization kernels.
// ---------------------------------------------------------------------------

// out[row] = x[x_row0 + row] / rms * w, one work-group per row, stored as half.
__kernel void rmsnorm_f32(__global const float* x, __global const float* w, __global half* out,
                          const int n, const float eps, const int x_row0) {
    __local float red[NORM_WG_MAX];
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    __global const float* xr = x + (size_t)(x_row0 + row) * n;
    float ss = 0.0f;
    for (int i = lid; i < n; i += lsz) {
        const float v = xr[i];
        ss += v * v;
    }
    red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float scale = rsqrt(red[0] / (float)n + eps);
    __global half* o = out + (size_t)row * n;
    for (int i = lid; i < n; i += lsz) vstore_half_rte(xr[i] * scale * w[i], i, o);
}

// Rotates pair i of head h of token t in place, for the n_head query heads
// followed by the n_head_kv key heads; global size (n_rot/2, n_head + n_head_kv, T).
// cos_sin holds (cos, sin) for every (position, pair).
__kernel void rope_f32(__global float* q, __global float* k, __global const float* cos_sin, const int pos0,
                       const int n_head, const int n_head_kv, const int head_dim, const int n_rot, const int neox) {
    const int i = get_global_id(0);
    const int h = get_global_id(1);
    const int t = get_global_id(2);
    const int half_rot = n_rot / 2;
    if (i >= half_rot) return;
    __global float* v = h < n_head ? q + ((size_t)t * n_head + h) * head_dim
                                   : k + ((size_t)t * n_head_kv + (h - n_head)) * head_dim;
    const float2 cs = vload2((size_t)(pos0 + t) * half_rot + i, cos_sin);
    const int i0 = neox ? i : 2 * i;
    const int i1 = neox ? i + half_rot : 2 * i + 1;
    const float a = v[i0];
    const float b = v[i1];
    v[i0] = a * cs.x - b * cs.y;
    v[i1] = a * cs.y + b * cs.x;
}

// Appends T tokens' keys and values to the fp16 cache at positions pos0...
__kernel void kv_cache_update(__global const float* k, __global const float* v, __global half* kc, __global half* vc,
                              const int pos0, const int kv_dim) {
    const int i = get_global_id(0);
    const int t = get_global_id(1);
    if (i >= kv_dim) return;
    const size_t src = (size_t)t * kv_dim + i;
    const size_t dst = (size_t)(pos0 + t) * kv_dim + i;
    vstore_half_rte(k[src], dst, kc);
    vstore_half_rte(v[src], dst, vc);
}

// out = silu(gate) * up, stored as half.
__kernel void swiglu_mul(__global const float* g, __global const float* u, __global half* out, const int n) {
    const int i = get_global_id(0);
    if (i >= n) return;
    const float gv = g[i];
    vstore_half_rte(gv / (1.0f + exp(-gv)) * u[i], i, out);
}

// Single work-group argmax; ties resolve to the lowest index.
__kernel void argmax_f32(__global const float* x, const int n, __global int* out) {
    __local float best_v[ARGMAX_WG_MAX];
    __local int best_i[ARGMAX_WG_MAX];
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = lid; i < n; i += lsz) {
        const float v = x[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    best_v[lid] = bv;
    best_i[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz / 2; s > 0; s >>= 1) {
        if (lid < s) {
            const float ov = best_v[lid + s];
            const int oi = best_i[lid + s];
            if (ov > best_v[lid] || (ov == best_v[lid] && oi < best_i[lid])) {
                best_v[lid] = ov;
                best_i[lid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out[0] = best_i[0];
}

// ---------------------------------------------------------------------------
// Grouped-query attention over the fp16 KV cache. One work-group of ATT_WG
// items per (query head, token); keys are processed in chunks of ATT_CHUNK
// with an online softmax, so any context length fits in local memory.
// ---------------------------------------------------------------------------

inline float wg_max(float v, __local float* red) {
    const int lid = get_local_id(0);
    red[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = ATT_WG / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] = fmax(red[lid], red[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float r = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

inline float wg_sum(float v, __local float* red) {
    const int lid = get_local_id(0);
    red[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = ATT_WG / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float r = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

inline void attend(__global const float* q, __global const half* kc, __global const half* vc, __global half* out,
                   const int kv_off, const int kv_dim, const int n_keys, const float scale,
                   __local float* s_q, __local float* s_p, __local float* red) {
    const int lid = get_local_id(0);
    for (int dd = lid; dd < HEAD_DIM; dd += ATT_WG) s_q[dd] = q[dd] * scale;
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[ATT_NACC];
    for (int a = 0; a < ATT_NACC; ++a) acc[a] = 0.0f;
    float m = 0.0f;
    float l = 0.0f;
    for (int c0 = 0; c0 < n_keys; c0 += ATT_CHUNK) {
        const int cn = min(ATT_CHUNK, n_keys - c0);
        float cmax = -FLT_MAX;
        for (int j = lid; j < cn; j += ATT_WG) {
            __global const half* kr = kc + (size_t)(c0 + j) * kv_dim + kv_off;
            float s = 0.0f;
            for (int dd = 0; dd < HEAD_DIM; dd += 4) s += dot(vload_half4(0, kr + dd), vload4(0, s_q + dd));
            s_p[j] = s;
            cmax = fmax(cmax, s);
        }
        cmax = wg_max(cmax, red);
        const float m_new = c0 == 0 ? cmax : fmax(m, cmax);
        float psum = 0.0f;
        for (int j = lid; j < cn; j += ATT_WG) {
            const float p = exp(s_p[j] - m_new);
            s_p[j] = p;
            psum += p;
        }
        psum = wg_sum(psum, red);
        const float alpha = c0 == 0 ? 0.0f : exp(m - m_new);
        l = l * alpha + psum;
        for (int a = 0; a < ATT_NACC; ++a) acc[a] *= alpha;
        for (int j = 0; j < cn; ++j) {
            const float p = s_p[j];
            __global const half* vr = vc + (size_t)(c0 + j) * kv_dim + kv_off;
            for (int a = 0; a < ATT_NACC; ++a) {
                const int dd = lid + a * ATT_WG;
                if (dd < HEAD_DIM) acc[a] += p * vload_half(dd, vr);
            }
        }
        m = m_new;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = 1.0f / l;
    for (int a = 0; a < ATT_NACC; ++a) {
        const int dd = lid + a * ATT_WG;
        if (dd < HEAD_DIM) vstore_half_rte(acc[a] * inv, dd, out);
    }
}

// Single token: one work-group per query head, attending to n_keys positions.
__kernel void gqa_attention_decode(__global const float* q, __global const half* kc, __global const half* vc,
                                   __global half* out, const int group, const int kv_dim, const int n_keys,
                                   const float scale) {
    __local float s_q[HEAD_DIM];
    __local float s_p[ATT_CHUNK];
    __local float red[ATT_WG];
    const int h = get_group_id(0);
    attend(q + (size_t)h * HEAD_DIM, kc, vc, out + (size_t)h * HEAD_DIM, (h / group) * HEAD_DIM, kv_dim, n_keys, scale,
           s_q, s_p, red);
}

// T tokens at positions pos0..: work-group (h, t) attends causally to pos0 + t + 1 keys.
__kernel void gqa_attention_prefill(__global const float* q, __global const half* kc, __global const half* vc,
                                    __global half* out, const int n_head, const int group, const int kv_dim,
                                    const int pos0, const float scale) {
    __local float s_q[HEAD_DIM];
    __local float s_p[ATT_CHUNK];
    __local float red[ATT_WG];
    const int h = get_group_id(0);
    const int t = get_group_id(1);
    const size_t off = ((size_t)t * n_head + h) * HEAD_DIM;
    attend(q + off, kc, vc, out + off, (h / group) * HEAD_DIM, kv_dim, pos0 + t + 1, scale, s_q, s_p, red);
}

// ---------------------------------------------------------------------------
// Benchmark: streaming read bandwidth.
// ---------------------------------------------------------------------------

__kernel void stream_read_f32(__global const float4* src, const int n4, __global float* out) {
    const int gid = get_global_id(0);
    const int gsz = get_global_size(0);
    float4 acc = (float4)(0.0f);
    for (int i = gid; i < n4; i += gsz) acc += src[i];
    out[gid] = (acc.x + acc.y) + (acc.z + acc.w);
}
)CLC";

}  // namespace fenrir
