#include "basalt/stq_kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/fp16.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#define FENRIR_STQ_NEON 1
#else
#define FENRIR_STQ_NEON 0
#endif

// The NEON STQ rows decode weights with fp16 vector adds (Armv8.2-A FP16).
#if FENRIR_STQ_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define FENRIR_STQ_NEON_ROWS 1
#else
#define FENRIR_STQ_NEON_ROWS 0
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define FENRIR_STQ_SDOT 1
#else
#define FENRIR_STQ_SDOT 0
#endif

namespace fenrir::basalt {
namespace {

// PAIR1 codebook rows for n = 24, 26, ..., 64 (identical to the Metal and CPU
// tables of the reference engine).
constexpr StqPairRow kPairRows[21] = {
    {0x58F41BF3u, 3u, 0x8ED78C13u, 0x8EEE8C03u},   // n24
    {0x58F41BF3u, 3u, 0x8ED78C13u, 0x8EEE8C03u},   // n26
    {0x7AA2BE15u, 3u, 0x8ED78C13u, 0x8ECE8C03u},   // n28
    {0x7B229E11u, 3u, 0x8ED78C13u, 0x8ECE8C03u},   // n30
    {0x3B22BE15u, 3u, 0x8ED78C13u, 0x8ECE8C03u},   // n32
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},  // n34
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},  // n36
    {0x46C63E17u, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n38
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},  // n40
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n42
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n44
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n46
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n48
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n50
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n52
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n54
    {0x82439F67u, 19u, 0x8E6E8F9Au, 0x8E258FAEu},  // n56
    {0xE2C7FC0Du, 19u, 0x8F408FB0u, 0x8F918F89u},  // n58
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},  // n60
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},  // n62
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},  // n64
};

constexpr float kInvPairScale = 1.0f / 4096.0f;
constexpr float kMinAmax = 0x1p-100f;  // a block below it quantizes to exact zeros

// The Hadamard normalization, computed the same way on every path.
inline float had_scale() { return 1.0f / std::sqrt(static_cast<float>(kStqBlock)); }

inline uint32_t rotl32(uint32_t v, uint32_t r) { return (v << r) | (v >> (32 - r)); }

constexpr float fp8_e4m3_value(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0xFu;
    const uint32_t man = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0) {
        const float v = static_cast<float>(man) * (1.0f / 512.0f);
        return sign != 0 ? -v : v;
    }
    return std::bit_cast<float>(sign | ((exp + 120u) << 23) | (man << 20));
}

struct Fp8Table {
    float v[256];
    constexpr Fp8Table() : v() {
        for (int i = 0; i < 256; ++i) v[i] = fp8_e4m3_value(static_cast<uint8_t>(i));
    }
};
constexpr Fp8Table kFp8Table{};

constexpr int8_t kIq4NlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// halfSum: the fp16 sum of the two fp16 halves, times 4096, rounded to fp16.
uint16_t half_sum_scaled(uint32_t h) {
    const float lo = fp16_to_fp32(static_cast<uint16_t>(h & 0xFFFFu));
    const float hi = fp16_to_fp32(static_cast<uint16_t>(h >> 16));
    const uint16_t sum = fp32_to_fp16(lo + hi);
    return fp32_to_fp16(fp16_to_fp32(sum) * 4096.0f);
}

// An fp16 half with exponent field <= 3 (what the PAIR1 masks keep), as an
// exact integer multiple of 2^-24.
inline int32_t int_half_signed(uint16_t raw, uint16_t mask_abs) {
    const int32_t x = raw & mask_abs;
    const int32_t u = x + (x > 2048 ? x - 2048 : 0);
    const int32_t mag = u + (u > 4096 ? u - 4096 : 0);
    return (raw & 0x8000u) != 0 ? -mag : mag;
}

// A sum of two such halves (|s| < 16384 units of 2^-24) rounded to fp16
// precision, ties to even: what the fp16 addition of halfSum returns. Values
// from 2048 units up are fp16 normals with 2, 4 and 8 units per ulp.
inline int32_t round_f16_units(int32_t s) {
    const int32_t a = s < 0 ? -s : s;
    int32_t r = a;
    if (a >= 2048) {
        const int k = a < 4096 ? 1 : (a < 8192 ? 2 : 3);
        r = (a + ((1 << (k - 1)) - 1) + ((a >> k) & 1)) & ~((1 << k) - 1);
    }
    return s < 0 ? -r : r;
}

// The two weights (times 4096) of a codeword, as the reference decodes them.
inline void decode_pair_units(uint16_t codeword, const StqPairRow& p, int32_t& w0, int32_t& w1) {
    const uint32_t prod = static_cast<uint32_t>(codeword) * p.mult;
    const uint32_t rot = rotl32(prod, p.rot);
    w0 = round_f16_units(int_half_signed(static_cast<uint16_t>(prod), static_cast<uint16_t>(p.mask0 & 0x0FFFu)) +
                         int_half_signed(static_cast<uint16_t>(prod >> 16), static_cast<uint16_t>((p.mask0 >> 16) & 0x0FFFu)));
    w1 = round_f16_units(int_half_signed(static_cast<uint16_t>(rot), static_cast<uint16_t>(p.mask1 & 0x0FFFu)) +
                         int_half_signed(static_cast<uint16_t>(rot >> 16), static_cast<uint16_t>((p.mask1 >> 16) & 0x0FFFu)));
}

// The 16 bits ending at bit `e` of a tail-biting tile of n / 2 uint32 words.
inline uint32_t window16(const uint8_t* tile, int n, int e) {
    const int nw = n / 2;
    const int hi = (e - 1) / 32, lo = (hi + nw - 1) % nw;
    uint32_t a, b;
    std::memcpy(&a, tile + 4 * lo, 4);
    std::memcpy(&b, tile + 4 * hi, 4);
    const uint64_t v = (static_cast<uint64_t>(a) << 32) | b;
    return static_cast<uint32_t>(v >> ((hi + 1) * 32 - e)) & 0xFFFFu;
}

inline uint16_t tile_codeword(const uint8_t* tile, int n, int pair) {
    return static_cast<uint16_t>(window16(tile, n, ((2 * pair + 2) * n) >> 4));
}

// Pair-major tile (kt, nt): [n_out / 32][n_in / 16][2][n halfwords].
inline const uint8_t* tile_at(const uint8_t* w, int n, int n_in, int kt, int nt) {
    const int it = n_in / 16;
    return w + static_cast<size_t>((nt / 2) * it + kt) * 4 * static_cast<size_t>(n) +
           static_cast<size_t>(nt % 2) * 2 * static_cast<size_t>(n);
}

inline int pair_input(int j) { return 2 * ((j / 4) % 4) + 8 * (j % 2); }
inline int pair_output(int j) { return j / 16 + 8 * ((j % 4) / 2); }

// One tile's 256 weights as integers (weight * 4096), wq[16 * input + output].
void decode_tile_i32(const uint8_t* tile, int n, const StqPairRow& p, int32_t wq[256]) {
    for (int j = 0; j < 128; ++j) {
        int32_t w0, w1;
        decode_pair_units(tile_codeword(tile, n, j), p, w0, w1);
        const int in = pair_input(j), out = pair_output(j);
        wq[16 * in + out] = w0;
        wq[16 * (in + 1) + out] = w1;
    }
}

void check_rows(const char* who, int n_in, int rate, int r0, int r1) {
    if (rate < kStqMinRate || rate > kStqMaxRate || rate % 2 != 0 || n_in <= 0 || n_in % kStqBlock != 0 ||
        n_in > kStqMaxInputs || r0 < 0 || r0 > r1 || r0 % 16 != 0 || r1 % 16 != 0) {
        std::fprintf(stderr, "fenrir: %s: unsupported shape (n_in %d, rate %d, rows [%d, %d))\n", who, n_in, rate, r0, r1);
        std::abort();
    }
}

// ---------------------------------------------------------------------------
// Portable kernels

void fwht128_block(float* v) {
    for (int len = 1; len < kStqBlock; len <<= 1) {
        for (int i = 0; i < kStqBlock; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const float a = v[j], c = v[j + len];
                v[j] = a + c;
                v[j + len] = a - c;
            }
        }
    }
    const float scale = had_scale();
    for (int i = 0; i < kStqBlock; ++i) v[i] *= scale;
}

void quantize_block_scalar(const float* v, int16_t* q, float& d) {
    float amax = 0.0f;
    for (int i = 0; i < kStqBlock; ++i) amax = std::max(amax, std::fabs(v[i]));
    const bool live = amax >= kMinAmax;
    const float inv = live ? 16384.0f / amax : 0.0f;
    d = live ? amax / 16384.0f : 0.0f;
    for (int i = 0; i < kStqBlock; ++i) q[i] = static_cast<int16_t>(std::lrintf(v[i] * inv));
}

void stq_rows_scalar_one(const uint8_t* w, int n_in, int rate, const StqAct& a, float* y, int r0, int r1) {
    const int it = n_in / 16;
    const StqPairRow& p = stq_pair_row(rate);
    int32_t wq[256];
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        float acc[16] = {};
        for (int b = 0; b < it / 8; ++b) {
            // The NEON kernel's order: int32 sums over two tiles per lane, four
            // lanes of input pairs {0,1,4,5}, {2,3,6,7}, {8,9,12,13}, {10,11,14,15}.
            float blk[16][4] = {};
            for (int kh = 0; kh < 4; ++kh) {
                int32_t qacc[16][4] = {};
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const int kt = 8 * b + k;
                    decode_tile_i32(tile_at(w, rate, n_in, kt, band), rate, p, wq);
                    const int16_t* q = a.q + 16 * kt;
                    for (int o = 0; o < 16; ++o) {
                        qacc[o][0] += wq[16 * 0 + o] * q[0] + wq[16 * 1 + o] * q[1] + wq[16 * 4 + o] * q[4] +
                                      wq[16 * 5 + o] * q[5];
                        qacc[o][1] += wq[16 * 2 + o] * q[2] + wq[16 * 3 + o] * q[3] + wq[16 * 6 + o] * q[6] +
                                      wq[16 * 7 + o] * q[7];
                        qacc[o][2] += wq[16 * 8 + o] * q[8] + wq[16 * 9 + o] * q[9] + wq[16 * 12 + o] * q[12] +
                                      wq[16 * 13 + o] * q[13];
                        qacc[o][3] += wq[16 * 10 + o] * q[10] + wq[16 * 11 + o] * q[11] + wq[16 * 14 + o] * q[14] +
                                      wq[16 * 15 + o] * q[15];
                    }
                }
                for (int o = 0; o < 16; ++o) {
                    for (int lane = 0; lane < 4; ++lane) blk[o][lane] += static_cast<float>(qacc[o][lane]);
                }
            }
            const float d = a.d[b] * kInvPairScale;
            for (int o = 0; o < 16; ++o) {
                const float s = (blk[o][0] + blk[o][2]) + (blk[o][1] + blk[o][3]);
                acc[o] = std::fma(s, d, acc[o]);
            }
        }
        for (int o = 0; o < 16; ++o) y[16 * band + o] = acc[o];
    }
}

// ---------------------------------------------------------------------------
// NEON kernels

#if FENRIR_STQ_NEON

inline float32x4_t f16x4(const uint16_t* p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }

// The butterflies of fwht128_block on one block held in 32 registers: the
// same additions in the same order, then the same scale.
inline void fwht128_neon(float32x4_t r[32]) {
    alignas(16) static constexpr uint32_t kEvenMaskData[4] = {0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u};
    const uint32x4_t even = vld1q_u32(kEvenMaskData);
    for (int i = 0; i < 32; ++i) {
        float32x4_t v = r[i];
        const float32x4_t rev = vrev64q_f32(v);
        v = vbslq_f32(even, vaddq_f32(v, rev), vsubq_f32(rev, v));  // len 1: [a+b, a-b, c+d, c-d]
        const float32x2_t lo = vget_low_f32(v);
        const float32x2_t hi = vget_high_f32(v);
        r[i] = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));    // len 2
    }
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const float32x4_t a = r[j], c = r[j + len];
                r[j] = vaddq_f32(a, c);
                r[j + len] = vsubq_f32(a, c);
            }
        }
    }
    const float32x4_t scale = vdupq_n_f32(had_scale());
    for (int i = 0; i < 32; ++i) r[i] = vmulq_f32(r[i], scale);
}

inline void quantize_block_neon(const float32x4_t r[32], int16_t* q, float& d) {
    float32x4_t m = vabsq_f32(r[0]);
    for (int i = 1; i < 32; ++i) m = vmaxq_f32(m, vabsq_f32(r[i]));
    const float amax = vmaxvq_f32(m);
    const bool live = amax >= kMinAmax;
    const float32x4_t inv = vdupq_n_f32(live ? 16384.0f / amax : 0.0f);
    d = live ? amax / 16384.0f : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(r[2 * i], inv));
        const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(r[2 * i + 1], inv));
        vst1q_s16(q + 8 * i, vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
    }
}

#if FENRIR_STQ_NEON_ROWS

// Byte-shuffle tables that pull the 16-bit windows of the odd steps out of a
// 16-byte load: chunk u covers pairs 8u .. 8u + 7, lane half 0 holds output g
// (inputs {0,1,2,3,8,9,10,11} for even u, {4,5,6,7,12,13,14,15} for odd u)
// and half 1 output g + 8 with the same input order.
struct OddChunk {
    alignas(16) uint8_t bctl[2][16];
    alignas(16) int32_t bshr[2][4];  // negative right-shift counts for vshlq_u32
    int boff;                        // load offset; -1: the tile's wrapped first 16 bytes
};

struct OddTables {
    OddChunk c[16];
    int share;  // 2: one load serves both chunks of a group; 1: one load per chunk
};

constexpr int kLanePair[8] = {0, 4, 1, 5, 2, 6, 3, 7};

OddTables make_odd_tables(int n) {
    OddTables t{};
    const int bytes = 2 * n;
    const auto step_end = [&](int s) { return ((s + 1) * n) >> 4; };
    int pos[16][8][3], lo[16], hi[16];
    for (int u = 0; u < 16; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int r = kLanePair[m];
            const int s = 16 * u + 2 * r + 1;
            const int e = step_end(s), s0 = e - 16;
            const int sb = s0 >= 0 ? s0 / 8 : -((-s0 + 7) / 8), off = s0 - 8 * sb;
            for (int j = 0; j < 3; ++j) {
                const int sj = sb + 2 - j, fl = sj >= 0 ? sj / 4 : -((-sj + 3) / 4);
                const int p = (j == 0 && off == 0) ? -1 : 4 * (fl + 1) + 3 - (sj - 4 * fl);
                pos[u][m][j] = p;
                if (p >= 0) {
                    lo[u] = std::min(lo[u], p);
                    hi[u] = std::max(hi[u], p);
                }
            }
            t.c[u].bshr[m / 4][m % 4] = -(8 - off);
        }
    }
    const auto place = [&](int u0, int cnt, bool set) {
        int l = 1 << 30, h = -1;
        for (int u = u0; u < u0 + cnt; ++u) {
            l = std::min(l, lo[u]);
            h = std::max(h, hi[u]);
        }
        const int boff = l < 4 ? -1 : (l - 4 + 16 <= bytes ? l - 4 : bytes - 16);
        const int at = boff < 0 ? 0 : boff + 4;
        if ((l < 4 && u0 != 0) || l < at || h - at > 15) return false;
        for (int u = u0; set && u < u0 + cnt; ++u) {
            OddChunk& ch = t.c[u];
            ch.boff = boff;
            for (int m = 0; m < 8; ++m) {
                for (int j = 0; j < 4; ++j) {
                    ch.bctl[m / 4][4 * (m % 4) + j] =
                        static_cast<uint8_t>(j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
                }
            }
        }
        return true;
    };
    for (t.share = 2;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 16; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {
            std::fprintf(stderr, "fenrir: stq tables: no load window fits rate %d\n", n);
            std::abort();
        }
    }
    for (int u = 0; u < 16; u += t.share) place(u, t.share, true);
    return t;
}

const OddTables& odd_tables(int n) {
    struct All {
        OddTables t[kStqMaxRate + 1];
        All() {
            for (int r = kStqMinRate; r <= kStqMaxRate; r += 2) t[r] = make_odd_tables(r);
        }
    };
    static const All all;
    return all.t[n];
}

inline uint32x4_t extract4(uint8x16_t v, uint8x16_t bctl, int32x4_t bshr, uint32x4_t mask16) {
    const uint32x4_t shuf = vreinterpretq_u32_u8(vqtbl1q_u8(v, bctl));
    return vandq_u32(vshlq_u32(shuf, bshr), mask16);
}

// Four codewords to [w0[0..3], w1[0..3]] (integers, weight * 4096). The
// masked halves are fp16 numbers, so one pairwise fp16 add is halfSum with its
// rounding; times 4096 the weights are exact fp16 integers / 4096, converted
// to int16 exactly. Rotating by 19 equals rotating by 3 and swapping the
// halves, which only swaps the two addends of a weight, so the rot-19 rows
// use the rot-3 product with mask1's halves swapped.
inline int16x8_t decode4_w01(uint32x4_t cw, uint32x4_t v_mult, uint32x4_t v_m0, uint32x4_t v_m1) {
    const uint32x4_t prod = vmulq_u32(cw, v_mult);
    const uint32x4_t rot = vsliq_n_u32(vshrq_n_u32(prod, 29), prod, 3);
    const float16x8_t sums = vpaddq_f16(vreinterpretq_f16_u32(vandq_u32(prod, v_m0)),
                                        vreinterpretq_f16_u32(vandq_u32(rot, v_m1)));
    return vcvtq_n_s16_f16(vmulq_n_f16(sums, static_cast<float16_t>(4096.0f)), 12);
}

inline int32x4_t mac4_w01(int32x4_t acc, int16x8_t w01, int16x8_t q_eo) {
    acc = vmlal_s16(acc, vget_low_s16(w01), vget_low_s16(q_eo));
    return vmlal_high_s16(acc, w01, q_eo);
}

// Horizontal sums of four outputs' lanes in the scalar order (l0 + l2) + (l1 + l3).
inline float32x4_t reduce4_f32(const float32x4_t* x) {
    const float32x4_t b01 = vaddq_f32(vzip1q_f32(x[0], x[1]), vzip2q_f32(x[0], x[1]));
    const float32x4_t b23 = vaddq_f32(vzip1q_f32(x[2], x[3]), vzip2q_f32(x[2], x[3]));
    return vaddq_f32(vcombine_f32(vget_low_f32(b01), vget_low_f32(b23)),
                     vcombine_f32(vget_high_f32(b01), vget_high_f32(b23)));
}

// Deinterleaves the activations of the 8 tiles of block b into the order the
// decoded pairs meet them.
template <int NT>
inline void prep_block_q(const StqAct* const* a, int b, int16x8_t (&qa)[8][NT], int16x8_t (&qb)[8][NT]) {
    for (int k = 0; k < 8; ++k) {
        const int base = 16 * (8 * b + k);
        for (int t = 0; t < NT; ++t) {
            const int16x8_t q_lo = vld1q_s16(a[t]->q + base);
            const int16x8_t q_hi = vld1q_s16(a[t]->q + base + 8);
            const int32x4_t qe = vreinterpretq_s32_s16(vuzp1q_s16(q_lo, q_hi));
            const int32x4_t qo = vreinterpretq_s32_s16(vuzp2q_s16(q_lo, q_hi));
            qa[k][t] = vreinterpretq_s16_s32(vuzp1q_s32(qe, qo));  // [0,2,8,10 | 1,3,9,11]
            qb[k][t] = vreinterpretq_s16_s32(vuzp2q_s32(qe, qo));  // [4,6,12,14 | 5,7,13,15]
        }
    }
}

template <int NT, int SH, bool WRAP>
inline void accum_chunk_pair(const OddChunk& ch0, const OddChunk& ch1, const uint8_t* blk_base, size_t tile,
                             size_t tile_stride, const int16x8_t (&qa)[8][NT], const int16x8_t (&qb)[8][NT],
                             uint32x4_t v_mult, uint32x4_t v_m0, uint32x4_t v_m1, float32x4_t (&lo_out)[NT],
                             float32x4_t (&hi_out)[NT]) {
    const uint32x4_t mask16 = vdupq_n_u32(0xFFFFu);
    const uint8x16_t bctl0_lo = vld1q_u8(ch0.bctl[0]), bctl0_hi = vld1q_u8(ch0.bctl[1]);
    const int32x4_t bshr0_lo = vld1q_s32(ch0.bshr[0]), bshr0_hi = vld1q_s32(ch0.bshr[1]);
    const uint8x16_t bctl1_lo = vld1q_u8(ch1.bctl[0]), bctl1_hi = vld1q_u8(ch1.bctl[1]);
    const int32x4_t bshr1_lo = vld1q_s32(ch1.bshr[0]), bshr1_hi = vld1q_s32(ch1.bshr[1]);
    const int off0 = ch0.boff, off1 = ch1.boff;
    for (int t = 0; t < NT; ++t) {
        lo_out[t] = vdupq_n_f32(0.0f);
        hi_out[t] = vdupq_n_f32(0.0f);
    }
    for (int kh = 0; kh < 4; ++kh) {
        int32x4_t acc_lo[NT], acc_hi[NT];
        for (int t = 0; t < NT; ++t) {
            acc_lo[t] = vdupq_n_s32(0);
            acc_hi[t] = vdupq_n_s32(0);
        }
        for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
            const uint8_t* tp = blk_base + static_cast<size_t>(k) * tile_stride;
            uint8x16_t v0, v1;
            if constexpr (WRAP) {
                const uint8x16_t first = vextq_u8(vld1q_u8(tp + tile - 16), vld1q_u8(tp), 12);
                v0 = off0 < 0 ? first : vld1q_u8(tp + off0);
                v1 = (SH == 2) ? v0 : (off1 < 0 ? first : vld1q_u8(tp + off1));
            } else {
                v0 = vld1q_u8(tp + off0);
                v1 = (SH == 2) ? v0 : vld1q_u8(tp + off1);
            }
            const int16x8_t w0_lo = decode4_w01(extract4(v0, bctl0_lo, bshr0_lo, mask16), v_mult, v_m0, v_m1);
            const int16x8_t w0_hi = decode4_w01(extract4(v0, bctl0_hi, bshr0_hi, mask16), v_mult, v_m0, v_m1);
            for (int t = 0; t < NT; ++t) {
                acc_lo[t] = mac4_w01(acc_lo[t], w0_lo, qa[k][t]);
                acc_hi[t] = mac4_w01(acc_hi[t], w0_hi, qa[k][t]);
            }
            const int16x8_t w1_lo = decode4_w01(extract4(v1, bctl1_lo, bshr1_lo, mask16), v_mult, v_m0, v_m1);
            const int16x8_t w1_hi = decode4_w01(extract4(v1, bctl1_hi, bshr1_hi, mask16), v_mult, v_m0, v_m1);
            for (int t = 0; t < NT; ++t) {
                acc_lo[t] = mac4_w01(acc_lo[t], w1_lo, qb[k][t]);
                acc_hi[t] = mac4_w01(acc_hi[t], w1_hi, qb[k][t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            lo_out[t] = vaddq_f32(lo_out[t], vcvtq_f32_s32(acc_lo[t]));
            hi_out[t] = vaddq_f32(hi_out[t], vcvtq_f32_s32(acc_hi[t]));
        }
    }
}

// One 16-row band over one 128-input block: facc[t][q] holds outputs 4q .. 4q + 3.
template <int NT, int SH>
inline void accum_band_block(const OddTables& tb, const StqPairRow& p, const uint8_t* blk_base, size_t tile,
                             size_t tile_stride, const int16x8_t (&qa)[8][NT], const int16x8_t (&qb)[8][NT],
                             const StqAct* const* a, int b, float32x4_t (&facc)[NT][4]) {
    const uint32_t m1_raw = p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    const uint32x4_t v_mult = vdupq_n_u32(p.mult);
    const uint32x4_t v_m0 = vdupq_n_u32(p.mask0);
    const uint32x4_t v_m1 = vdupq_n_u32(m1_raw);
    float32x4_t blk[NT][16];
    for (int g = 0; g < 8; ++g) {
        const OddChunk& ch0 = tb.c[2 * g];
        const OddChunk& ch1 = tb.c[2 * g + 1];
        float32x4_t lo_out[NT], hi_out[NT];
        if (g == 0 && (ch0.boff < 0 || (SH == 1 && ch1.boff < 0))) {
            accum_chunk_pair<NT, SH, true>(ch0, ch1, blk_base, tile, tile_stride, qa, qb, v_mult, v_m0, v_m1, lo_out,
                                           hi_out);
        } else {
            accum_chunk_pair<NT, SH, false>(ch0, ch1, blk_base, tile, tile_stride, qa, qb, v_mult, v_m0, v_m1, lo_out,
                                            hi_out);
        }
        for (int t = 0; t < NT; ++t) {
            blk[t][g] = lo_out[t];
            blk[t][g + 8] = hi_out[t];
        }
    }
    for (int t = 0; t < NT; ++t) {
        const float32x4_t d = vdupq_n_f32(a[t]->d[b] * kInvPairScale);
        for (int q = 0; q < 4; ++q) facc[t][q] = vfmaq_f32(facc[t][q], reduce4_f32(blk[t] + 4 * q), d);
    }
}

template <int NT, int SH>
__attribute__((noinline)) void stq_rows_nt(int n, const uint8_t* w, int n_in, const StqAct* const* a, float* const* out,
                                           int r0, int r1) {
    const OddTables& tb = odd_tables(n);
    const StqPairRow& p = stq_pair_row(n);
    const int it = n_in / 16;
    const size_t tile = static_cast<size_t>(2) * static_cast<size_t>(n);
    const size_t tile_stride = static_cast<size_t>(4) * static_cast<size_t>(n);  // pair-major: two bands per input tile
    const int band0 = r0 / 16, band1 = r1 / 16;
    constexpr int kMaxGroupBands = 8;  // up to 128 output rows share one activation deinterleave
    for (int band = band0; band < band1;) {
        const int rem = band1 - band;
        const int n_bands = (band & 1) ? 1 : (rem >= kMaxGroupBands ? kMaxGroupBands : (rem >= 2 ? (rem & ~1) : 1));
        float32x4_t facc[kMaxGroupBands][NT][4];
        const uint8_t* band_base[kMaxGroupBands];
        for (int j = 0; j < n_bands; ++j) {
            const int bd = band + j;
            band_base[j] = w + static_cast<size_t>((bd / 2) * it) * tile_stride + static_cast<size_t>(bd % 2) * tile;
            for (int t = 0; t < NT; ++t) {
                for (int q = 0; q < 4; ++q) facc[j][t][q] = vdupq_n_f32(0.0f);
            }
        }
        for (int b = 0; b < it / 8; ++b) {
            const size_t blk_off = static_cast<size_t>(8 * b) * tile_stride;
            int16x8_t qa[8][NT], qb[8][NT];
            prep_block_q<NT>(a, b, qa, qb);
            for (int j = 0; j < n_bands; ++j) {
                accum_band_block<NT, SH>(tb, p, band_base[j] + blk_off, tile, tile_stride, qa, qb, a, b, facc[j]);
            }
        }
        for (int j = 0; j < n_bands; ++j) {
            for (int t = 0; t < NT; ++t) {
                for (int q = 0; q < 4; ++q) vst1q_f32(out[t] + 16 * (band + j) + 4 * q, facc[j][t][q]);
            }
        }
        band += n_bands;
    }
}

template <int SH>
void stq_rows_sh(int n, const uint8_t* w, int n_in, const StqAct* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: stq_rows_nt<1, SH>(n, w, n_in, a, out, r0, r1); break;
        case 2: stq_rows_nt<2, SH>(n, w, n_in, a, out, r0, r1); break;
        case 3: stq_rows_nt<3, SH>(n, w, n_in, a, out, r0, r1); break;
        case 4: stq_rows_nt<4, SH>(n, w, n_in, a, out, r0, r1); break;
        case 5: stq_rows_nt<5, SH>(n, w, n_in, a, out, r0, r1); break;
        case 6: stq_rows_nt<6, SH>(n, w, n_in, a, out, r0, r1); break;
        case 7: stq_rows_nt<7, SH>(n, w, n_in, a, out, r0, r1); break;
        default: stq_rows_nt<8, SH>(n, w, n_in, a, out, r0, r1); break;
    }
}

void stq_rows_neon(int n, const uint8_t* w, int n_in, const StqAct* const* a, int nt, float* const* out, int r0,
                   int r1) {
    if (odd_tables(n).share == 2) {
        stq_rows_sh<2>(n, w, n_in, a, nt, out, r0, r1);
    } else {
        stq_rows_sh<1>(n, w, n_in, a, nt, out, r0, r1);
    }
}

#endif  // FENRIR_STQ_NEON_ROWS
#endif  // FENRIR_STQ_NEON

}  // namespace

// ---------------------------------------------------------------------------
// Codebook

const StqPairRow& stq_pair_row(int rate) {
    if (rate < kStqMinRate || rate > kStqMaxRate || rate % 2 != 0) {
        std::fprintf(stderr, "fenrir: stq_pair_row: rate %d is not an even PAIR1 rate in [24, 64]\n", rate);
        std::abort();
    }
    return kPairRows[(rate - kStqMinRate) / 2];
}

void stq_decode_pair(uint16_t codeword, const StqPairRow& row, uint16_t& w0, uint16_t& w1) {
    const uint32_t product = static_cast<uint32_t>(codeword) * row.mult;
    w0 = half_sum_scaled(product & row.mask0);
    w1 = half_sum_scaled(rotl32(product, row.rot) & row.mask1);
}

void stq_decode_pair_int(uint16_t codeword, const StqPairRow& row, int32_t& w0, int32_t& w1) {
    decode_pair_units(codeword, row, w0, w1);
}

void stq_dequant(const uint8_t* w, int n_in, int n_out, int rate, float* out) {
    check_rows("stq_dequant", n_in, rate, 0, n_out);
    if (n_out % 32 != 0) {
        std::fprintf(stderr, "fenrir: stq_dequant: n_out %d is not a multiple of 32\n", n_out);
        std::abort();
    }
    const StqPairRow& p = stq_pair_row(rate);
    for (int nt = 0; nt < n_out / 16; ++nt) {
        for (int kt = 0; kt < n_in / 16; ++kt) {
            const uint8_t* tile = tile_at(w, rate, n_in, kt, nt);
            for (int j = 0; j < 128; ++j) {
                uint16_t w0, w1;
                stq_decode_pair(tile_codeword(tile, rate, j), p, w0, w1);
                const int in = 16 * kt + pair_input(j);
                const size_t row = static_cast<size_t>(16 * nt + pair_output(j)) * static_cast<size_t>(n_in);
                out[row + static_cast<size_t>(in)] = fp16_to_fp32(w0);
                out[row + static_cast<size_t>(in) + 1] = fp16_to_fp32(w1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Portable versions

namespace scalar {

void stq_fwht128(const float* x, const uint16_t* scale_f16, float* y, int n, bool scale_before) {
    float v[kStqBlock];
    for (int b = 0; b < n; b += kStqBlock) {
        for (int i = 0; i < kStqBlock; ++i) {
            v[i] = scale_before ? x[b + i] * fp16_to_fp32(scale_f16[b + i]) : x[b + i];
        }
        fwht128_block(v);
        for (int i = 0; i < kStqBlock; ++i) y[b + i] = scale_before ? v[i] : v[i] * fp16_to_fp32(scale_f16[b + i]);
    }
}

void stq_quantize(const float* x_prep, int n, StqAct& act) {
    act.n = n;
    for (int b = 0; b < n / kStqBlock; ++b) quantize_block_scalar(x_prep + b * kStqBlock, act.q + b * kStqBlock, act.d[b]);
}

void stq_prep(const float* x, const uint16_t* suh_f16, int n, StqAct& act) {
    act.n = n;
    float v[kStqBlock];
    for (int b = 0; b < n / kStqBlock; ++b) {
        for (int i = 0; i < kStqBlock; ++i) v[i] = x[b * kStqBlock + i] * fp16_to_fp32(suh_f16[b * kStqBlock + i]);
        fwht128_block(v);
        quantize_block_scalar(v, act.q + b * kStqBlock, act.d[b]);
    }
}

void stq_pair1_rows(const uint8_t* w, int n_in, int rate, const StqAct& act, float* y, int r0, int r1) {
    check_rows("stq_pair1_rows", n_in, rate, r0, r1);
    stq_rows_scalar_one(w, n_in, rate, act, y, r0, r1);
}

void gemv_i8_row(const int8_t* w, const float* row_scales, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const int8_t* wr = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float acc[4] = {};
        for (int c = 0; c < cols; c += 4) {
            for (int l = 0; l < 4; ++l) acc[l] = std::fma(static_cast<float>(wr[c + l]), x[c + l], acc[l]);
        }
        y[r] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * row_scales[r];
    }
}

void quantize_q8(const float* x, int n, int8_t* xq, float* xd) {
    for (int b = 0; b < n / 32; ++b) {
        const float* v = x + 32 * b;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        xd[b] = amax / 127.0f;
        for (int i = 0; i < 32; ++i) xq[32 * b + i] = static_cast<int8_t>(std::lrintf(v[i] * id));
    }
}

void gemv_i8_row_q8(const int8_t* w, const float* row_scales, const int8_t* xq, const float* xd, float* y, int rows,
                    int cols) {
    for (int r = 0; r < rows; ++r) {
        const int8_t* wr = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float acc = 0.0f;
        for (int b = 0; b < cols / 32; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 32; ++i) s += static_cast<int32_t>(wr[32 * b + i]) * xq[32 * b + i];
            acc = std::fma(static_cast<float>(s), xd[b], acc);
        }
        y[r] = acc * row_scales[r];
    }
}

void gemv_fp8_e4m3_row(const uint8_t* w, const uint16_t* row_scales_bf16, const float* x, float* y, int rows, int cols) {
    const float* lut = kFp8Table.v;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float acc[4] = {};
        for (int c = 0; c < cols; c += 4) {
            for (int l = 0; l < 4; ++l) acc[l] = std::fma(lut[wr[c + l]], x[c + l], acc[l]);
        }
        y[r] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * bf16_to_f32(row_scales_bf16[r]);
    }
}

void gemv_bf16_row(const uint16_t* w, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float acc[4] = {};
        for (int c = 0; c < cols; c += 4) {
            for (int l = 0; l < 4; ++l) acc[l] = std::fma(bf16_to_f32(wr[c + l]), x[c + l], acc[l]);
        }
        y[r] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
}

}  // namespace scalar

// ---------------------------------------------------------------------------
// Dispatch

bool stq_neon_enabled() { return FENRIR_STQ_NEON != 0; }

const float* fp8_e4m3_table() { return kFp8Table.v; }

void stq_fwht128(const float* x, const uint16_t* scale_f16, float* y, int n, bool scale_before) {
#if FENRIR_STQ_NEON
    for (int b = 0; b < n; b += kStqBlock) {
        float32x4_t r[32];
        for (int i = 0; i < 32; ++i) {
            const float32x4_t v = vld1q_f32(x + b + 4 * i);
            r[i] = scale_before ? vmulq_f32(v, f16x4(scale_f16 + b + 4 * i)) : v;
        }
        fwht128_neon(r);
        for (int i = 0; i < 32; ++i) {
            vst1q_f32(y + b + 4 * i, scale_before ? r[i] : vmulq_f32(r[i], f16x4(scale_f16 + b + 4 * i)));
        }
    }
#else
    scalar::stq_fwht128(x, scale_f16, y, n, scale_before);
#endif
}

void stq_quantize(const float* x_prep, int n, StqAct& act) {
#if FENRIR_STQ_NEON
    act.n = n;
    for (int b = 0; b < n / kStqBlock; ++b) {
        float32x4_t r[32];
        for (int i = 0; i < 32; ++i) r[i] = vld1q_f32(x_prep + b * kStqBlock + 4 * i);
        quantize_block_neon(r, act.q + b * kStqBlock, act.d[b]);
    }
#else
    scalar::stq_quantize(x_prep, n, act);
#endif
}

void stq_prep(const float* x, const uint16_t* suh_f16, int n, StqAct& act) {
#if FENRIR_STQ_NEON
    act.n = n;
    for (int b = 0; b < n / kStqBlock; ++b) {
        float32x4_t r[32];
        for (int i = 0; i < 32; ++i) {
            const int k = b * kStqBlock + 4 * i;
            r[i] = vmulq_f32(vld1q_f32(x + k), f16x4(suh_f16 + k));
        }
        fwht128_neon(r);
        quantize_block_neon(r, act.q + b * kStqBlock, act.d[b]);
    }
#else
    scalar::stq_prep(x, suh_f16, n, act);
#endif
}

void stq_pair1_rows(const uint8_t* w, int n_in, int rate, const StqAct& act, float* y, int r0, int r1) {
    const StqAct* acts[1] = {&act};
    float* ys[1] = {y};
    stq_pair1_rows_batch(w, n_in, rate, acts, 1, ys, r0, r1);
}

void stq_pair1_rows_batch(const uint8_t* w, int n_in, int rate, const StqAct* const* acts, int n_acts, float* const* ys,
                          int r0, int r1) {
    check_rows("stq_pair1_rows", n_in, rate, r0, r1);
    if (n_acts < 1 || n_acts > kStqMaxBatch) {
        std::fprintf(stderr, "fenrir: stq_pair1_rows: %d activations (1 to %d)\n", n_acts, kStqMaxBatch);
        std::abort();
    }
    if (r0 == r1) return;
#if FENRIR_STQ_NEON_ROWS
    stq_rows_neon(rate, w, n_in, acts, n_acts, ys, r0, r1);
#else
    for (int t = 0; t < n_acts; ++t) stq_rows_scalar_one(w, n_in, rate, *acts[t], ys[t], r0, r1);
#endif
}

void stq_pair1_gemv(const uint8_t* w, int n_in, int n_out, int rate, const float* x_prep, float* y) {
    if (n_out % 32 != 0) {
        std::fprintf(stderr, "fenrir: stq_pair1_gemv: n_out %d is not a multiple of 32\n", n_out);
        std::abort();
    }
    static thread_local StqAct act;
    stq_quantize(x_prep, n_in, act);
    stq_pair1_rows(w, n_in, rate, act, y, 0, n_out);
}

void gemv_i8_row(const int8_t* w, const float* row_scales, const float* x, float* y, int rows, int cols) {
    gemm_i8_rows(w, row_scales, x, cols, y, rows, cols, 0, rows, 1);
}

void quantize_q8(const float* x, int n, int8_t* xq, float* xd) {
#if FENRIR_STQ_NEON
    for (int b = 0; b < n / 32; ++b) {
        float32x4_t v[8];
        for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(x + 32 * b + 4 * i);
        float32x4_t m = vabsq_f32(v[0]);
        for (int i = 1; i < 8; ++i) m = vmaxq_f32(m, vabsq_f32(v[i]));
        const float amax = vmaxvq_f32(m);
        const float32x4_t id = vdupq_n_f32(amax > 0.0f ? 127.0f / amax : 0.0f);
        xd[b] = amax / 127.0f;
        for (int i = 0; i < 4; ++i) {
            const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(v[2 * i], id));
            const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(v[2 * i + 1], id));
            const int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            vst1_s8(xq + 32 * b + 8 * i, vqmovn_s16(q16));
        }
    }
#else
    scalar::quantize_q8(x, n, xq, xd);
#endif
}

void gemv_i8_row_q8(const int8_t* w, const float* row_scales, const int8_t* xq, const float* xd, float* y, int rows,
                    int cols) {
#if FENRIR_STQ_SDOT
    const int nb = cols / 32;
    const size_t stride = static_cast<size_t>(cols);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const int8_t* w0 = w + static_cast<size_t>(r) * stride;
        const int8_t* w1 = w0 + stride;
        const int8_t* w2 = w1 + stride;
        const int8_t* w3 = w2 + stride;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int b = 0; b < nb; ++b) {
            const int8x16_t x0 = vld1q_s8(xq + 32 * b);
            const int8x16_t x1 = vld1q_s8(xq + 32 * b + 16);
            const float d = xd[b];
            const int32x4_t z = vdupq_n_s32(0);
            const int32x4_t s0 = vdotq_s32(vdotq_s32(z, vld1q_s8(w0 + 32 * b), x0), vld1q_s8(w0 + 32 * b + 16), x1);
            const int32x4_t s1 = vdotq_s32(vdotq_s32(z, vld1q_s8(w1 + 32 * b), x0), vld1q_s8(w1 + 32 * b + 16), x1);
            const int32x4_t s2 = vdotq_s32(vdotq_s32(z, vld1q_s8(w2 + 32 * b), x0), vld1q_s8(w2 + 32 * b + 16), x1);
            const int32x4_t s3 = vdotq_s32(vdotq_s32(z, vld1q_s8(w3 + 32 * b), x0), vld1q_s8(w3 + 32 * b + 16), x1);
            a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(s0), d);
            a1 = vfmaq_n_f32(a1, vcvtq_f32_s32(s1), d);
            a2 = vfmaq_n_f32(a2, vcvtq_f32_s32(s2), d);
            a3 = vfmaq_n_f32(a3, vcvtq_f32_s32(s3), d);
        }
        y[r] = vaddvq_f32(a0) * row_scales[r];
        y[r + 1] = vaddvq_f32(a1) * row_scales[r + 1];
        y[r + 2] = vaddvq_f32(a2) * row_scales[r + 2];
        y[r + 3] = vaddvq_f32(a3) * row_scales[r + 3];
    }
    for (; r < rows; ++r) {
        const int8_t* wr = w + static_cast<size_t>(r) * stride;
        float32x4_t a = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + 32 * b), vld1q_s8(xq + 32 * b)),
                                          vld1q_s8(wr + 32 * b + 16), vld1q_s8(xq + 32 * b + 16));
            a = vfmaq_n_f32(a, vcvtq_f32_s32(s), xd[b]);
        }
        y[r] = vaddvq_f32(a) * row_scales[r];
    }
#else
    scalar::gemv_i8_row_q8(w, row_scales, xq, xd, y, rows, cols);
#endif
}

void gemv_fp8_e4m3_row(const uint8_t* w, const uint16_t* row_scales_bf16, const float* x, float* y, int rows, int cols) {
    gemm_fp8_e4m3_rows(w, row_scales_bf16, x, cols, y, rows, cols, 0, rows, 1);
}

void gemv_bf16_row(const uint16_t* w, const float* x, float* y, int rows, int cols) {
    gemm_bf16_rows(w, x, cols, y, rows, cols, 0, rows, 1);
}

#if FENRIR_STQ_NEON

namespace {

// Sixteen weights of a row as four fp32 vectors, per storage format.
struct LoadI8 {
    const int8_t* w;
    void operator()(size_t off, float32x4_t (&v)[4]) const {
        const int8x16_t q = vld1q_s8(w + off);
        const int16x8_t lo = vmovl_s8(vget_low_s8(q));
        const int16x8_t hi = vmovl_high_s8(q);
        v[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
        v[1] = vcvtq_f32_s32(vmovl_high_s16(lo));
        v[2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
        v[3] = vcvtq_f32_s32(vmovl_high_s16(hi));
    }
};

// E4M3 byte -> fp16 bits: sign to bit 15, exponent and mantissa shifted into
// fp16's fields, which reads as the E4M3 value / 256 (E4M3 subnormals land on
// fp16 subnormals); the caller folds the 256 into the row scale, a power of
// two that leaves every rounding unchanged.
struct LoadFp8 {
    const uint8_t* w;
    void operator()(size_t off, float32x4_t (&v)[4]) const {
        const uint16x8_t m7f = vdupq_n_u16(0x7F);
        const uint16x8_t m80 = vdupq_n_u16(0x80);
        const uint8x16_t b = vld1q_u8(w + off);
        const uint16x8_t lo = vmovl_u8(vget_low_u8(b));
        const uint16x8_t hi = vmovl_high_u8(b);
        const float16x8_t fl =
            vreinterpretq_f16_u16(vorrq_u16(vshlq_n_u16(vandq_u16(lo, m80), 8), vshlq_n_u16(vandq_u16(lo, m7f), 7)));
        const float16x8_t fh =
            vreinterpretq_f16_u16(vorrq_u16(vshlq_n_u16(vandq_u16(hi, m80), 8), vshlq_n_u16(vandq_u16(hi, m7f), 7)));
        v[0] = vcvt_f32_f16(vget_low_f16(fl));
        v[1] = vcvt_high_f32_f16(fl);
        v[2] = vcvt_f32_f16(vget_low_f16(fh));
        v[3] = vcvt_high_f32_f16(fh);
    }
};

struct LoadBf16 {
    const uint16_t* w;
    void operator()(size_t off, float32x4_t (&v)[4]) const {
        const uint16x8_t q0 = vld1q_u16(w + off);
        const uint16x8_t q1 = vld1q_u16(w + off + 8);
        v[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(q0), 16));
        v[1] = vreinterpretq_f32_u32(vshll_high_n_u16(q0, 16));
        v[2] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(q1), 16));
        v[3] = vreinterpretq_f32_u32(vshll_high_n_u16(q1, 16));
    }
};

// Row r's sums for up to four tokens: four fp32 lanes per token over groups of
// 16 columns, reduced as ((a0 + a1) + (a2 + a3)); `finish(t, sum)` stores one.
template <int NT, class Load, class Finish>
inline void row_dot_neon(const Load& load, size_t row_off, const float* const* xs, int cols, const Finish& finish) {
    float32x4_t a[NT][4];
    for (int t = 0; t < NT; ++t) {
        for (int i = 0; i < 4; ++i) a[t][i] = vdupq_n_f32(0.0f);
    }
    for (int c = 0; c < cols; c += 16) {
        float32x4_t w[4];
        load(row_off + static_cast<size_t>(c), w);
        for (int t = 0; t < NT; ++t) {
            const float* x = xs[t] + c;
            a[t][0] = vfmaq_f32(a[t][0], w[0], vld1q_f32(x));
            a[t][1] = vfmaq_f32(a[t][1], w[1], vld1q_f32(x + 4));
            a[t][2] = vfmaq_f32(a[t][2], w[2], vld1q_f32(x + 8));
            a[t][3] = vfmaq_f32(a[t][3], w[3], vld1q_f32(x + 12));
        }
    }
    for (int t = 0; t < NT; ++t) finish(t, vaddvq_f32(vaddq_f32(vaddq_f32(a[t][0], a[t][1]), vaddq_f32(a[t][2], a[t][3]))));
}

template <class Load, class Finish>
void gemm_rows_neon(const Load& load, const float* x, int ldx, int cols, int r0, int r1, int n_tok, const Finish& finish) {
    for (int r = r0; r < r1; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            const int nt = std::min(4, n_tok - t0);
            const float* xs[4];
            for (int t = 0; t < nt; ++t) xs[t] = x + static_cast<size_t>(t0 + t) * static_cast<size_t>(ldx);
            const auto fin = [&](int t, float sum) { finish(r, t0 + t, sum); };
            switch (nt) {
                case 4: row_dot_neon<4>(load, row_off, xs, cols, fin); break;
                case 3: row_dot_neon<3>(load, row_off, xs, cols, fin); break;
                case 2: row_dot_neon<2>(load, row_off, xs, cols, fin); break;
                default: row_dot_neon<1>(load, row_off, xs, cols, fin); break;
            }
        }
    }
}

}  // namespace

#endif  // FENRIR_STQ_NEON

void gemm_i8_rows(const int8_t* w, const float* row_scales, const float* x, int ldx, float* y, int ldy, int cols, int r0,
                  int r1, int n_tok) {
#if FENRIR_STQ_NEON
    gemm_rows_neon(LoadI8{w}, x, ldx, cols, r0, r1, n_tok, [&](int r, int t, float sum) {
        y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] = sum * row_scales[r];
    });
#else
    for (int t = 0; t < n_tok; ++t) {
        scalar::gemv_i8_row(w + static_cast<size_t>(r0) * static_cast<size_t>(cols), row_scales + r0,
                            x + static_cast<size_t>(t) * static_cast<size_t>(ldx),
                            y + static_cast<size_t>(t) * static_cast<size_t>(ldy) + r0, r1 - r0, cols);
    }
#endif
}

void gemm_fp8_e4m3_rows(const uint8_t* w, const uint16_t* row_scales_bf16, const float* x, int ldx, float* y, int ldy,
                        int cols, int r0, int r1, int n_tok) {
#if FENRIR_STQ_NEON
    gemm_rows_neon(LoadFp8{w}, x, ldx, cols, r0, r1, n_tok, [&](int r, int t, float sum) {
        y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] =
            (sum * 256.0f) * bf16_to_f32(row_scales_bf16[r]);
    });
#else
    for (int t = 0; t < n_tok; ++t) {
        scalar::gemv_fp8_e4m3_row(w + static_cast<size_t>(r0) * static_cast<size_t>(cols), row_scales_bf16 + r0,
                                  x + static_cast<size_t>(t) * static_cast<size_t>(ldx),
                                  y + static_cast<size_t>(t) * static_cast<size_t>(ldy) + r0, r1 - r0, cols);
    }
#endif
}

void gemm_bf16_rows(const uint16_t* w, const float* x, int ldx, float* y, int ldy, int cols, int r0, int r1, int n_tok) {
#if FENRIR_STQ_NEON
    gemm_rows_neon(LoadBf16{w}, x, ldx, cols, r0, r1, n_tok, [&](int r, int t, float sum) {
        y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] = sum;
    });
#else
    for (int t = 0; t < n_tok; ++t) {
        scalar::gemv_bf16_row(w + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                              x + static_cast<size_t>(t) * static_cast<size_t>(ldx),
                              y + static_cast<size_t>(t) * static_cast<size_t>(ldy) + r0, r1 - r0, cols);
    }
#endif
}

void dequant_iq4_nl_row(const uint8_t* src, float* dst, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kIq4NlBlockBytes;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        for (int j = 0; j < 16; ++j) {
            dst[32 * b + j] = d * static_cast<float>(kIq4NlValues[blk[2 + j] & 0x0F]);
            dst[32 * b + j + 16] = d * static_cast<float>(kIq4NlValues[blk[2 + j] >> 4]);
        }
    }
}

void dequant_q8_0_row(const uint8_t* src, float* dst, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kQ8_0BlockBytes;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        for (int j = 0; j < 32; ++j) dst[32 * b + j] = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
    }
}

}  // namespace fenrir::basalt
