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
typedef half8 real8;
#define LOAD_X4(i, p) vload4((i), (p))
#define LOAD_X8(i, p) vload8((i), (p))
#else
typedef float real;
typedef float4 real4;
typedef float8 real8;
#define LOAD_X4(i, p) vload_half4((i), (p))
#define LOAD_X8(i, p) vload_half8((i), (p))
#endif

#define MATMUL_WG_MAX 128
#define NORM_WG_MAX 256
#define ARGMAX_WG_MAX 256
#define ATT_WG 64
#define ATT_CHUNK 256
#define ATT_NACC ((HEAD_DIM + ATT_WG - 1) / ATT_WG)
#define ATT_QT 8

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
// Prefill GEMM tiling, shared by every weight format.
//
// A work-group of (R rows) x (TS token slots) work-items owns R consecutive
// output rows and one tile of tokens; the tiles are ceil(T / get_num_groups(1))
// tokens long, at most GEMM_TT. Work-item (r, ts) accumulates tile tokens
// ts, ts + TS, ts + 2 TS, ... of row r in registers, so TS * GEMM_TPL must
// cover the tile.
//
// The tile's activations are staged GEMM_KC columns at a time in local memory
// with coalesced 16-byte loads and then read by every work-item as broadcasts:
// a weight block is fetched once per tile and an activation once per
// work-group, instead of once per work-item from global memory.
// ---------------------------------------------------------------------------

#define GEMM_TPL 4   // tokens per work-item (keeps register footprint small on Adreno)
#define GEMM_TT 16   // tokens per work-group tile (kGemmSlots=4 * GEMM_TPL=4)
#define GEMM_KC 64   // activation columns staged per step (2 blocks, 2 KiB local mem)

// This work-group's tile as (first token, length); the length is <= 0 past the
// last token, which is the same for the whole work-group.
inline int2 gemm_tile(const int T) {
    const int tiles = get_num_groups(1);
    const int tile = (T + tiles - 1) / tiles;
    const int t0 = (int)get_group_id(1) * tile;
    return (int2)(t0, min(tile, T - t0));
}

// Stages x[t0 + t][k0 .. k0 + 32 nbc) for t < nt into xs[t][0 .. 32 nbc) (row
// stride GEMM_KC) once the previous step's activations are no longer read.
// The halves are moved as raw 16-byte vectors.
inline void gemm_stage(__global const half* x, __local half* xs, const int K, const int t0, const int nt,
                       const int k0, const int nbc) {
    const int lid = get_local_id(1) * get_local_size(0) + get_local_id(0);
    const int lsz = get_local_size(0) * get_local_size(1);
    __global const uint4* src = (__global const uint4*)(x + (size_t)t0 * K + k0);
    __local uint4* dst = (__local uint4*)xs;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lid; i < nt * (GEMM_KC / 8); i += lsz) {
        const int t = i / (GEMM_KC / 8);
        const int v = i % (GEMM_KC / 8);
        if (v < nbc * 4) dst[i] = src[(size_t)t * (K / 8) + v];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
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

// Prefill: see "Prefill GEMM tiling"; global (M_pad, tiles * TS), local (R, TS).
__kernel void gemm_q4_0_u4_f16(__global const uint4* qs, __global const half* d, __global const half* x,
                               __global float* y, __global const float* bias,
                               const int M, const int M_pad, const int nb, const int row0,
                               const int T, const int ldy, const int accumulate) {
    __local uint4 xs_raw[GEMM_TT * GEMM_KC / 8];
    __local half* xs = (__local half*)xs_raw;
    const int2 tile = gemm_tile(T);
    const int t0 = tile.x, nt = tile.y;
    if (nt <= 0) return;
    const int r = get_global_id(0);
    const int ts = get_local_id(1);
    const int TS = get_local_size(1);
    float acc[GEMM_TPL];
#pragma unroll
    for (int j = 0; j < GEMM_TPL; ++j) acc[j] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += GEMM_KC / 32) {
        const int nbc = min(GEMM_KC / 32, nb - b0);
        gemm_stage(x, xs, nb * 32, t0, nt, b0 * 32, nbc);
        for (int bb = 0; bb < nbc; ++bb) {
            const size_t i = (size_t)(b0 + bb) * M_pad + r;
            const uint4 w = qs[i];
            const float s = vload_half(i, d);
            const real8 w0 = (real8)(q4_lo(w.x), q4_lo(w.y));  // elements 0-7
            const real8 w1 = (real8)(q4_lo(w.z), q4_lo(w.w));  // 8-15
            const real8 w2 = (real8)(q4_hi(w.x), q4_hi(w.y));  // 16-23
            const real8 w3 = (real8)(q4_hi(w.z), q4_hi(w.w));  // 24-31
            __local const half* xb = xs + bb * 32;
#pragma unroll
            for (int j = 0; j < GEMM_TPL; ++j) {
                if (ts + j * TS < nt) {
                    __local const half* xt = xb + (ts + j * TS) * GEMM_KC;
                    const real8 a = w0 * LOAD_X8(0, xt) + w1 * LOAD_X8(1, xt) + w2 * LOAD_X8(2, xt) + w3 * LOAD_X8(3, xt);
                    acc[j] += s * hsum4(a.lo + a.hi);
                }
            }
        }
    }
    if (r < M) {
#pragma unroll
        for (int j = 0; j < GEMM_TPL; ++j) {
            const int t = ts + j * TS;
            if (t < nt) store_out(y, (size_t)(t0 + t) * ldy + row0 + r, bias, row0 + r, acc[j], accumulate);
        }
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
    __local uint4 xs_raw[GEMM_TT * GEMM_KC / 8];
    __local half* xs = (__local half*)xs_raw;
    const int2 tile = gemm_tile(T);
    const int t0 = tile.x, nt = tile.y;
    if (nt <= 0) return;
    const int r = get_global_id(0);
    const int ts = get_local_id(1);
    const int TS = get_local_size(1);
    float acc[GEMM_TPL];
#pragma unroll
    for (int j = 0; j < GEMM_TPL; ++j) acc[j] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += GEMM_KC / 32) {
        const int nbc = min(GEMM_KC / 32, nb - b0);
        gemm_stage(x, xs, nb * 32, t0, nt, b0 * 32, nbc);
        for (int bb = 0; bb < nbc; ++bb) {
            const int b = b0 + bb;
            const size_t i = (size_t)b * M_pad + r;
            const uint4 wa = qs[(size_t)(2 * b) * M_pad + r];
            const uint4 wb = qs[(size_t)(2 * b + 1) * M_pad + r];
            const float8 w0 = convert_float8(as_char8(wa.lo)), w1 = convert_float8(as_char8(wa.hi));
            const float8 w2 = convert_float8(as_char8(wb.lo)), w3 = convert_float8(as_char8(wb.hi));
            const float s = vload_half(i, d);
            const float mn = has_min ? vload_half(i, m) : 0.0f;
            __local const half* xb = xs + bb * 32;
#pragma unroll
            for (int j = 0; j < GEMM_TPL; ++j) {
                if (ts + j * TS < nt) {
                    __local const half* xt = xb + (ts + j * TS) * GEMM_KC;
                    const float8 x0 = vload_half8(0, xt), x1 = vload_half8(1, xt);
                    const float8 x2 = vload_half8(2, xt), x3 = vload_half8(3, xt);
                    acc[j] += s * hsum8(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
                    if (has_min) acc[j] += mn * hsum8(x0 + x1 + x2 + x3);
                }
            }
        }
    }
    if (r < M) {
#pragma unroll
        for (int j = 0; j < GEMM_TPL; ++j) {
            const int t = ts + j * TS;
            if (t < nt) store_out(y, (size_t)(t0 + t) * ldy + row0 + r, bias, row0 + r, acc[j], accumulate);
        }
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
    __local uint4 xs_raw[GEMM_TT * GEMM_KC / 8];
    __local half* xs = (__local half*)xs_raw;
    const int2 tile = gemm_tile(T);
    const int t0 = tile.x, nt = tile.y;
    if (nt <= 0) return;
    const int r = get_global_id(0);
    const int ts = get_local_id(1);
    const int TS = get_local_size(1);
    float acc[GEMM_TPL];
#pragma unroll
    for (int j = 0; j < GEMM_TPL; ++j) acc[j] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += GEMM_KC / 32) {
        const int nbc = min(GEMM_KC / 32, nb - b0);
        gemm_stage(x, xs, nb * 32, t0, nt, b0 * 32, nbc);
        for (int bb = 0; bb < nbc; ++bb) {
            const size_t i = (size_t)(b0 + bb) * M_pad + r;
            const uint4 lo = qs[i];
            const uint2 h = hi[i];
            const float2 s = convert_float2(sc[i]) * vload_half(i, d);
            const float8 w0 = (float8)(q6_quad(lo.x, h.x), q6_quad(lo.y, h.x >> 8)) * s.x;                // 0-7
            const float8 w1 = (float8)(q6_quad(lo.z, h.x >> 16), q6_quad(lo.w, h.x >> 24)) * s.x;         // 8-15
            const float8 w2 = (float8)(q6_quad(lo.x >> 4, h.y), q6_quad(lo.y >> 4, h.y >> 8)) * s.y;      // 16-23
            const float8 w3 = (float8)(q6_quad(lo.z >> 4, h.y >> 16), q6_quad(lo.w >> 4, h.y >> 24)) * s.y;  // 24-31
            __local const half* xb = xs + bb * 32;
#pragma unroll
            for (int j = 0; j < GEMM_TPL; ++j) {
                if (ts + j * TS < nt) {
                    __local const half* xt = xb + (ts + j * TS) * GEMM_KC;
                    acc[j] += hsum8(w0 * vload_half8(0, xt) + w1 * vload_half8(1, xt) + w2 * vload_half8(2, xt) +
                                    w3 * vload_half8(3, xt));
                }
            }
        }
    }
    if (r < M) {
#pragma unroll
        for (int j = 0; j < GEMM_TPL; ++j) {
            const int t = ts + j * TS;
            if (t < nt) store_out(y, (size_t)(t0 + t) * ldy + row0 + r, bias, row0 + r, acc[j], accumulate);
        }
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
    __local uint4 xs_raw[GEMM_TT * GEMM_KC / 8];
    __local half* xs = (__local half*)xs_raw;
    const int2 tile = gemm_tile(T);
    const int t0 = tile.x, nt = tile.y;
    if (nt <= 0) return;
    const int r = get_global_id(0);
    const int ts = get_local_id(1);
    const int TS = get_local_size(1);
    float acc[GEMM_TPL];
#pragma unroll
    for (int j = 0; j < GEMM_TPL; ++j) acc[j] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += GEMM_KC / 32) {
        const int nbc = min(GEMM_KC / 32, nb - b0);
        gemm_stage(x, xs, nb * 32, t0, nt, b0 * 32, nbc);
        for (int bb = 0; bb < nbc; ++bb) {
            const int b = b0 + bb;
            const float8 w0 = vload_half8((size_t)(4 * b + 0) * M_pad + r, w);
            const float8 w1 = vload_half8((size_t)(4 * b + 1) * M_pad + r, w);
            const float8 w2 = vload_half8((size_t)(4 * b + 2) * M_pad + r, w);
            const float8 w3 = vload_half8((size_t)(4 * b + 3) * M_pad + r, w);
            __local const half* xb = xs + bb * 32;
#pragma unroll
            for (int j = 0; j < GEMM_TPL; ++j) {
                if (ts + j * TS < nt) {
                    __local const half* xt = xb + (ts + j * TS) * GEMM_KC;
                    acc[j] += hsum8(w0 * vload_half8(0, xt) + w1 * vload_half8(1, xt) + w2 * vload_half8(2, xt) +
                                    w3 * vload_half8(3, xt));
                }
            }
        }
    }
    if (r < M) {
#pragma unroll
        for (int j = 0; j < GEMM_TPL; ++j) {
            const int t = ts + j * TS;
            if (t < nt) store_out(y, (size_t)(t0 + t) * ldy + row0 + r, bias, row0 + r, acc[j], accumulate);
        }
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
// Grouped-query attention over the fp16 KV cache with an online softmax, so
// any context length fits in local memory. Decode runs one work-group of
// ATT_WG items per query head over chunks of ATT_CHUNK keys; prefill runs one
// per (query head, tile of ATT_QT tokens) over blocks of ATT_WG keys.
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

// T tokens at positions pos0..: work-group (h, i) computes query head h for
// tokens [i * ATT_QT, i * ATT_QT + ATT_QT), each attending causally to the keys
// at positions <= its own. Keys and values stream through in blocks of ATT_WG
// and every block is read once per ATT_QT tokens instead of once per token.
// Score phase: work-item j owns key c0 + j; value phase: it owns dimensions
// j, j + ATT_WG, ... of every query in the tile.
__kernel void gqa_attention_prefill(__global const float* q, __global const half* kc, __global const half* vc,
                                    __global half* out, const int n_head, const int group, const int kv_dim,
                                    const int pos0, const float scale, const int T) {
    __local float s_q[ATT_QT * HEAD_DIM];     // scaled queries, zero past the last token
    __local float4 s_p4[ATT_WG * ATT_QT / 4];  // [key][query]: scores, then probabilities
    __local float s_m[ATT_QT];                // running max per query
    __local float s_l[ATT_QT];                // running sum per query
    __local float s_a[ATT_QT];                // rescale of the earlier blocks per query
    __local float* s_p = (__local float*)s_p4;
    const int lid = get_local_id(0);
    const int h = get_group_id(0);
    const int tq0 = get_group_id(1) * ATT_QT;
    const int nq = min(ATT_QT, T - tq0);
    const int kv_off = (h / group) * HEAD_DIM;
    const int last = pos0 + tq0 + nq - 1;  // position of the tile's last query

    for (int i = lid; i < ATT_QT * HEAD_DIM; i += ATT_WG) {
        const int qi = i / HEAD_DIM;
        s_q[i] = qi < nq ? q[((size_t)(tq0 + qi) * n_head + h) * HEAD_DIM + (i - qi * HEAD_DIM)] * scale : 0.0f;
    }
    if (lid < ATT_QT) {
        s_m[lid] = -FLT_MAX;
        s_l[lid] = 0.0f;
    }
    float o[ATT_QT * ATT_NACC];
#pragma unroll
    for (int i = 0; i < ATT_QT * ATT_NACC; ++i) o[i] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int c0 = 0; c0 <= last; c0 += ATT_WG) {
        const int key = c0 + lid;
        float sc[ATT_QT];
#pragma unroll
        for (int i = 0; i < ATT_QT; ++i) sc[i] = 0.0f;
        if (key <= last) {
            __global const half* kr = kc + (size_t)key * kv_dim + kv_off;
            for (int dd = 0; dd < HEAD_DIM; dd += 8) {
                const float8 k8 = vload_half8(0, kr + dd);
#pragma unroll
                for (int i = 0; i < ATT_QT; ++i) {
                    const float8 q8 = vload8(0, s_q + i * HEAD_DIM + dd);
                    sc[i] += dot(k8.lo, q8.lo) + dot(k8.hi, q8.hi);
                }
            }
        }
        // Query i (at position pos0 + tq0 + i) sees keys up to its own position.
#pragma unroll
        for (int i = 0; i < ATT_QT; ++i) s_p[lid * ATT_QT + i] = key <= pos0 + tq0 + i ? sc[i] : -FLT_MAX;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < ATT_QT) {
            float mx = -FLT_MAX;
            for (int j = 0; j < ATT_WG; ++j) mx = fmax(mx, s_p[j * ATT_QT + lid]);
            const float m_new = fmax(s_m[lid], mx);
            s_a[lid] = c0 == 0 ? 0.0f : exp(s_m[lid] - m_new);
            s_m[lid] = m_new;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int i = 0; i < ATT_QT; ++i) {
            const float s = s_p[lid * ATT_QT + i];
            s_p[lid * ATT_QT + i] = key <= pos0 + tq0 + i ? exp(s - s_m[i]) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < ATT_QT) {
            float sum = 0.0f;
            for (int j = 0; j < ATT_WG; ++j) sum += s_p[j * ATT_QT + lid];
            s_l[lid] = s_l[lid] * s_a[lid] + sum;
        }
#pragma unroll
        for (int i = 0; i < ATT_QT; ++i) {
#pragma unroll
            for (int a = 0; a < ATT_NACC; ++a) o[i * ATT_NACC + a] *= s_a[i];
        }
        const int kn = min(ATT_WG, last + 1 - c0);
        for (int j = 0; j < kn; ++j) {
            __global const half* vr = vc + (size_t)(c0 + j) * kv_dim + kv_off;
#pragma unroll
            for (int a = 0; a < ATT_NACC; ++a) {
                const int dd = lid + a * ATT_WG;
                const float v = dd < HEAD_DIM ? vload_half(dd, vr) : 0.0f;
#pragma unroll
                for (int i4 = 0; i4 < ATT_QT / 4; ++i4) {
                    const float4 p = s_p4[j * (ATT_QT / 4) + i4];
                    o[(4 * i4 + 0) * ATT_NACC + a] += p.x * v;
                    o[(4 * i4 + 1) * ATT_NACC + a] += p.y * v;
                    o[(4 * i4 + 2) * ATT_NACC + a] += p.z * v;
                    o[(4 * i4 + 3) * ATT_NACC + a] += p.w * v;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (int i = 0; i < ATT_QT; ++i) {
        if (i < nq) {
            const float inv = 1.0f / s_l[i];
            __global half* oi = out + ((size_t)(tq0 + i) * n_head + h) * HEAD_DIM;
#pragma unroll
            for (int a = 0; a < ATT_NACC; ++a) {
                const int dd = lid + a * ATT_WG;
                if (dd < HEAD_DIM) vstore_half_rte(o[i * ATT_NACC + a] * inv, dd, oi);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// STQ-PAIR1 routed-expert matrices of .basalt packs (port of the reference
// Metal kernels). A matrix W = diag(svh) H inner H diag(suh): stq_fwht128_f32
// prepares x_prep = H(suh * x) and finishes y = H(y_inner) * svh per block of
// 128 values; gemv_stq_pair1_f32 computes y_inner = inner * x_prep from the
// pair-major tiles [n_out/32][n_in/16][2][rate halfwords].
//
// Each 16-bit codeword decodes to two weights, each the fp16 sum of the two
// fp16 halves of the masked product times 4096. The halves have exponent
// fields 0..3 (mostly fp16 subnormals), so the sum is formed exactly in
// integer units of 2^-24 and rounded like the fp16 addition (ties to even):
// the same bits on every device, whatever its fp16 denormal support.
// ---------------------------------------------------------------------------

__constant uint4 kStqPairRows[21] = {
    (uint4)(0x58F41BF3u, 3u, 0x8ED78C13u, 0x8EEE8C03u),   (uint4)(0x58F41BF3u, 3u, 0x8ED78C13u, 0x8EEE8C03u),
    (uint4)(0x7AA2BE15u, 3u, 0x8ED78C13u, 0x8ECE8C03u),   (uint4)(0x7B229E11u, 3u, 0x8ED78C13u, 0x8ECE8C03u),
    (uint4)(0x3B22BE15u, 3u, 0x8ED78C13u, 0x8ECE8C03u),   (uint4)(0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu),
    (uint4)(0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu),  (uint4)(0x46C63E17u, 19u, 0x8E6E8F9Au, 0x8E258FFEu),
    (uint4)(0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu),  (uint4)(0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu),
    (uint4)(0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu),  (uint4)(0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu),
    (uint4)(0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu),  (uint4)(0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu),
    (uint4)(0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu),  (uint4)(0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu),
    (uint4)(0x82439F67u, 19u, 0x8E6E8F9Au, 0x8E258FAEu),  (uint4)(0xE2C7FC0Du, 19u, 0x8F408FB0u, 0x8F918F89u),
    (uint4)(0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u),  (uint4)(0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u),
    (uint4)(0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u),
};

#define STQ_INV_SQRT_128 0.08838834764831845f

// The 16-bit tail-biting window ending at bit `e` of a tile of `words` uint32 (MSB first).
inline uint stq_window16(__global const uint* tile, const int words, const int e) {
    const int hi = (e - 1) >> 5;
    const int s = ((hi + 1) << 5) - e;
    const uint w_hi = tile[hi];
    if (s == 0) return w_hi & 0xFFFFu;
    const uint w_lo = tile[hi == 0 ? words - 1 : hi - 1];
    return ((w_hi >> s) | (w_lo << (32 - s))) & 0xFFFFu;
}

// An fp16 half with exponent field <= 3, in units of 2^-24.
inline int stq_half_units(const uint raw, const uint mask_abs) {
    const int x = (int)(raw & mask_abs);
    const int u = x + (x > 2048 ? x - 2048 : 0);
    const int mag = u + (u > 4096 ? u - 4096 : 0);
    return (raw & 0x8000u) ? -mag : mag;
}

// A sum of two such halves rounded to fp16 precision, ties to even.
inline int stq_round_f16(const int v) {
    const int a = abs(v);
    int r = a;
    if (a >= 2048) {
        const int k = a < 4096 ? 1 : (a < 8192 ? 2 : 3);
        r = (a + ((1 << (k - 1)) - 1) + ((a >> k) & 1)) & ~((1 << k) - 1);
    }
    return v < 0 ? -r : r;
}

inline float2 stq_decode_pair(const uint cw, const uint4 pr) {
    const uint prod = cw * pr.x;
    const uint rot = pr.y == 19u ? ((prod << 19) | (prod >> 13)) : ((prod << 3) | (prod >> 29));
    const int w0 = stq_round_f16(stq_half_units(prod & 0xFFFFu, pr.z & 0x0FFFu) + stq_half_units(prod >> 16, (pr.z >> 16) & 0x0FFFu));
    const int w1 = stq_round_f16(stq_half_units(rot & 0xFFFFu, pr.w & 0x0FFFu) + stq_half_units(rot >> 16, (pr.w >> 16) & 0x0FFFu));
    return (float2)((float)w0, (float)w1) * (1.0f / 4096.0f);
}

// y = H(x * scale) (scale_before != 0) or y = H(x) * scale per block of 128;
// one work-group of 128 work-items per block, `scale` fp16. y may alias x.
__kernel void stq_fwht128_f32(__global const float* x, __global const half* scale, __global float* y, const int n,
                              const int scale_before) {
    __local float buf[128];
    const int tid = get_local_id(0);
    const int i = get_group_id(0) * 128 + tid;
    const float sc = vload_half(i, scale);
    const float v = x[i];
    buf[tid] = scale_before ? v * sc : v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int h = 1; h < 128; h <<= 1) {
        const float a = buf[tid];
        const float b = buf[tid ^ h];
        barrier(CLK_LOCAL_MEM_FENCE);
        buf[tid] = (tid & h) ? (b - a) : (a + b);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float r = buf[tid] * STQ_INV_SQRT_128;
    y[i] = scale_before ? r : r * sc;
}

// y_inner = inner * x_prep: one work-group of 128 work-items per band of 16
// output rows; work-item p decodes pair p of every input tile of the band
// (inputs in0, in0 + 1 of output out), and the 8 partial sums of a row meet in
// local memory.
__kernel void gemv_stq_pair1_f32(__global const uint* w, __global const float* x_prep, __global float* y, const int n_in,
                                 const int rate) {
    __local float partial[16][8];
    const int nt = get_group_id(0);
    const int tid = get_local_id(0);
    const int kt_n = n_in >> 4;
    const int words = rate >> 1;
    const uint4 pr = kStqPairRows[(rate - 24) >> 1];
    __global const uint* band = w + (size_t)(nt >> 1) * kt_n * 2 * words + (size_t)(nt & 1) * words;
    const int t = tid >> 2;
    const int j0 = (tid & 3) << 1;
    const int out = (t >> 2) + 8 * (j0 >> 2);
    const int in0 = (t & 3) * 2 + ((j0 & 2) ? 8 : 0);
    const int end_bit = ((2 * tid + 2) * rate) >> 4;
    float acc = 0.0f;
    for (int kt = 0; kt < kt_n; ++kt) {
        const float2 wp = stq_decode_pair(stq_window16(band + (size_t)kt * 2 * words, words, end_bit), pr);
        acc = fma(wp.x, x_prep[kt * 16 + in0], acc);
        acc = fma(wp.y, x_prep[kt * 16 + in0 + 1], acc);
    }
    partial[out][in0 >> 1] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) sum += partial[tid][i];
        y[nt * 16 + tid] = sum;
    }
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
