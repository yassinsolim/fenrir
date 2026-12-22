#include "cpu/cpu_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/fp16.hpp"
#include "common/thread_pool.hpp"
#include "model/iq_tables.hpp"
#include "model/quant.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define FENRIR_SDOT 1
#else
#define FENRIR_SDOT 0
#endif

namespace fenrir::cpu {
namespace {

inline int32_t dot_i8(const int8_t* a, const int8_t* b, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; ++i) s += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return s;
}

// Applies eight sign bits to eight IQ grid magnitudes: out[j] = bit j of
// `signs` ? -mag[j] : mag[j].
inline void signed8(const uint8_t* mag, uint8_t signs, int8_t* out) {
    for (int j = 0; j < 8; ++j) {
        const int m = mag[j];
        out[j] = static_cast<int8_t>(((signs >> j) & 1) != 0 ? -m : m);
    }
}

// ---------------------------------------------------------------------------
// Portable kernels: plain C++ for every quantized type. vec_dot() uses them
// where ARM64 dotprod is unavailable; vec_dot_portable() exposes them to tests.

float dot_q4_0_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ4_0*>(wv);
    const int64_t nb = k / kQK;
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const int8_t* x = xq + b * kQK;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += ((w[b].qs[j] & 0x0F) - 8) * x[j] + ((w[b].qs[j] >> 4) - 8) * x[j + 16];
        }
        sum += static_cast<float>(isum) * fp16_to_fp32(w[b].d) * xd[b];
    }
    return sum;
}

float dot_q4_1_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd, const float* xs) {
    const auto* w = static_cast<const BlockQ4_1*>(wv);
    const int64_t nb = k / kQK;
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const int8_t* x = xq + b * kQK;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) isum += (w[b].qs[j] & 0x0F) * x[j] + (w[b].qs[j] >> 4) * x[j + 16];
        sum += static_cast<float>(isum) * fp16_to_fp32(w[b].d) * xd[b] + fp16_to_fp32(w[b].m) * xs[b];
    }
    return sum;
}

// Expands a 5-bit block into 32 int8 values (minus `offset`).
template <class Block>
inline void unpack_q5(const Block& blk, int offset, int8_t* out) {
    uint32_t qh;
    std::memcpy(&qh, blk.qh, sizeof(qh));
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<int8_t>(((blk.qs[j] & 0x0F) | (((qh >> j) & 1u) << 4)) - offset);
        out[j + 16] = static_cast<int8_t>(((blk.qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - offset);
    }
}

float dot_q5_0(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ5_0*>(wv);
    const int64_t nb = k / kQK;
    float sum = 0.0f;
    int8_t v[kQK];
    for (int64_t b = 0; b < nb; ++b) {
        unpack_q5(w[b], 16, v);
        sum += static_cast<float>(dot_i8(v, xq + b * kQK, kQK)) * fp16_to_fp32(w[b].d) * xd[b];
    }
    return sum;
}

float dot_q5_1(const void* wv, int64_t k, const int8_t* xq, const float* xd, const float* xs) {
    const auto* w = static_cast<const BlockQ5_1*>(wv);
    const int64_t nb = k / kQK;
    float sum = 0.0f;
    int8_t v[kQK];
    for (int64_t b = 0; b < nb; ++b) {
        unpack_q5(w[b], 0, v);
        sum += static_cast<float>(dot_i8(v, xq + b * kQK, kQK)) * fp16_to_fp32(w[b].d) * xd[b] +
               fp16_to_fp32(w[b].m) * xs[b];
    }
    return sum;
}

float dot_q8_0_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ8_0*>(wv);
    const int64_t nb = k / kQK;
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        sum += static_cast<float>(dot_i8(w[b].qs, xq + b * kQK, kQK)) * fp16_to_fp32(w[b].d) * xd[b];
    }
    return sum;
}

// Q4_K / Q5_K against Q8 activation blocks of 32: one activation block per
// sub-block, whose minimum term uses the block sum s = d * sum(q).
float dot_q4_k_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd, const float* xs) {
    const auto* w = static_cast<const BlockQ4_K*>(wv);
    const int64_t nsb = k / kQK_K;
    float sum = 0.0f;
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        const float dmin = fp16_to_fp32(w[s].dmin);
        for (int j = 0; j < 8; ++j) {
            const int64_t b = s * 8 + j;
            const int8_t* x = xq + b * kQK;
            const uint8_t* q = w[s].qs + 32 * (j / 2);
            const int shift = 4 * (j & 1);
            int32_t isum = 0;
            for (int l = 0; l < 32; ++l) isum += ((q[l] >> shift) & 0x0F) * x[l];
            uint8_t sc, mn;
            k_scale_min(j, w[s].scales, sc, mn);
            sum += d * static_cast<float>(sc) * xd[b] * static_cast<float>(isum) - dmin * static_cast<float>(mn) * xs[b];
        }
    }
    return sum;
}

float dot_q5_k_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd, const float* xs) {
    const auto* w = static_cast<const BlockQ5_K*>(wv);
    const int64_t nsb = k / kQK_K;
    float sum = 0.0f;
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        const float dmin = fp16_to_fp32(w[s].dmin);
        for (int j = 0; j < 8; ++j) {
            const int64_t b = s * 8 + j;
            const int8_t* x = xq + b * kQK;
            const uint8_t* q = w[s].qs + 32 * (j / 2);
            const int shift = 4 * (j & 1);
            int32_t isum = 0;
            for (int l = 0; l < 32; ++l) isum += (((q[l] >> shift) & 0x0F) | (((w[s].qh[l] >> j) & 1) << 4)) * x[l];
            uint8_t sc, mn;
            k_scale_min(j, w[s].scales, sc, mn);
            sum += d * static_cast<float>(sc) * xd[b] * static_cast<float>(isum) - dmin * static_cast<float>(mn) * xs[b];
        }
    }
    return sum;
}

// Q6_K against Q8 activation blocks of 32: each activation block covers two
// 16-element Q6_K sub-blocks with their own int8 scales.
float dot_q6_k_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ6_K*>(wv);
    const int64_t nsb = k / kQK_K;
    float sum = 0.0f;
    int8_t v[128];
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        const uint8_t* ql = w[s].ql;
        const uint8_t* qh = w[s].qh;
        const int8_t* sc = w[s].scales;
        for (int half = 0; half < 2; ++half, ql += 64, qh += 32, sc += 8) {
            const int64_t xb = s * 8 + half * 4;  // first activation block of this half
            for (int l = 0; l < 32; ++l) {
                v[l] = static_cast<int8_t>(((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                v[l + 32] = static_cast<int8_t>(((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                v[l + 64] = static_cast<int8_t>(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                v[l + 96] = static_cast<int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            for (int g = 0; g < 4; ++g) {
                const int8_t* x = xq + (xb + g) * kQK;
                const int32_t lo = dot_i8(v + g * 32, x, 16);
                const int32_t hi = dot_i8(v + g * 32 + 16, x + 16, 16);
                sum += d * xd[xb + g] * static_cast<float>(sc[2 * g] * lo + sc[2 * g + 1] * hi);
            }
        }
    }
    return sum;
}

float dot_iq3_xxs_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockIQ3_XXS*>(wv);
    const int64_t nsb = k / kQK_K;
    float sum = 0.0f;
    int8_t v[kQK];
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* qs = w[s].qs + 8 * ib;
            uint32_t aux;
            std::memcpy(&aux, w[s].qs + kQK_K / 4 + 4 * ib, sizeof(aux));
            for (int l = 0; l < 4; ++l) {
                uint8_t mag[8];
                std::memcpy(mag, &iq::kIq3xxsGrid[qs[2 * l]], 4);
                std::memcpy(mag + 4, &iq::kIq3xxsGrid[qs[2 * l + 1]], 4);
                signed8(mag, iq::kSignsIq2xs[(aux >> (7 * l)) & 127], v + 8 * l);
            }
            const int64_t b = s * 8 + ib;
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            sum += db * xd[b] * static_cast<float>(dot_i8(v, xq + b * kQK, kQK));
        }
    }
    return sum;
}

float dot_iq3_s_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockIQ3_S*>(wv);
    const int64_t nsb = k / kQK_K;
    float sum = 0.0f;
    int8_t v[kQK];
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* qs = w[s].qs + 8 * ib;
            const uint32_t qh = w[s].qh[ib];
            for (int l = 0; l < 4; ++l) {
                uint8_t mag[8];
                std::memcpy(mag, &iq::kIq3sGrid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)], 4);
                std::memcpy(mag + 4, &iq::kIq3sGrid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)], 4);
                signed8(mag, w[s].signs[4 * ib + l], v + 8 * l);
            }
            const int64_t b = s * 8 + ib;
            const int sc = (w[s].scales[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            const float db = d * static_cast<float>(1 + 2 * sc);
            sum += db * xd[b] * static_cast<float>(dot_i8(v, xq + b * kQK, kQK));
        }
    }
    return sum;
}

float dot_iq2_s_portable(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockIQ2_S*>(wv);
    const int64_t nsb = k / kQK_K;
    float sum = 0.0f;
    int8_t v[kQK];
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* qs = w[s].qs + 4 * ib;
            const uint8_t* signs = w[s].qs + kQK_K / 8 + 4 * ib;
            const uint32_t qh = w[s].qh[ib];
            for (int l = 0; l < 4; ++l) {
                uint8_t mag[8];
                std::memcpy(mag, &iq::kIq2sGrid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)], 8);
                signed8(mag, signs[l], v + 8 * l);
            }
            const int64_t b = s * 8 + ib;
            const int8_t* x = xq + b * kQK;
            const float dlo = d * (0.5f + static_cast<float>(w[s].scales[ib] & 0x0F)) * 0.25f;
            const float dhi = d * (0.5f + static_cast<float>(w[s].scales[ib] >> 4)) * 0.25f;
            sum += xd[b] * (dlo * static_cast<float>(dot_i8(v, x, 16)) + dhi * static_cast<float>(dot_i8(v + 16, x + 16, 16)));
        }
    }
    return sum;
}

float dot_f16_portable(const void* wv, int64_t k, const float* x) {
    const auto* w = static_cast<const uint16_t*>(wv);
    float sum = 0.0f;
    for (int64_t i = 0; i < k; ++i) sum += fp16_to_fp32(w[i]) * x[i];
    return sum;
}

float dot_f32_portable(const void* wv, int64_t k, const float* x) {
    const auto* w = static_cast<const float*>(wv);
    float sum = 0.0f;
    for (int64_t i = 0; i < k; ++i) sum += w[i] * x[i];
    return sum;
}

// ---------------------------------------------------------------------------
// ARM64 NEON kernels.

#if FENRIR_SDOT
inline int32_t dot16(int8x16_t a, int8x16_t b) { return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b)); }
inline int32x4_t dot32(int8x16_t lo, int8x16_t hi, const int8_t* x) {
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x)), hi, vld1q_s8(x + 16));
}

// v where the matching byte of `neg` is 0, -v where it is 0xFF.
inline int8x16_t apply_signs(uint8x16_t mag, int8x16_t neg) {
    return vsubq_s8(veorq_s8(vreinterpretq_s8_u8(mag), neg), neg);
}

// 0xFF / 0x00 sign masks of 16 elements from two sign bytes (bit j of byte
// i is element 8i + j).
inline int8x16_t sign_mask16(const uint8_t* signs) {
    static constexpr uint8_t kSpread[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static constexpr uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint16_t pair = static_cast<uint16_t>(signs[0] | (signs[1] << 8));
    const uint8x16_t spread = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(pair)), vld1q_u8(kSpread));
    return vreinterpretq_s8_u8(vtstq_u8(spread, vld1q_u8(kBits)));
}

float dot_q4_0(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ4_0*>(wv);
    const int64_t nb = k / kQK;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8x16_t q0 = vld1q_u8(w[b].qs);
        const uint8x16_t q1 = vld1q_u8(w[b + 1].qs);
        const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4)), s8);
        const int8x16_t h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8);
        const int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4)), s8);
        const int8x16_t h1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8);
        const int32x4_t p0 = dot32(l0, h0, xq + b * kQK);
        const int32x4_t p1 = dot32(l1, h1, xq + (b + 1) * kQK);
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(p0), fp16_to_fp32(w[b].d) * xd[b]);
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(p1), fp16_to_fp32(w[b + 1].d) * xd[b + 1]);
    }
    for (; b < nb; ++b) {
        const uint8x16_t q0 = vld1q_u8(w[b].qs);
        const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4)), s8);
        const int8x16_t h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8);
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(dot32(l0, h0, xq + b * kQK)), fp16_to_fp32(w[b].d) * xd[b]);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

float dot_q4_1(const void* wv, int64_t k, const int8_t* xq, const float* xd, const float* xs) {
    const auto* w = static_cast<const BlockQ4_1*>(wv);
    const int64_t nb = k / kQK;
    float sum = 0.0f;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t b = 0; b < nb; ++b) {
        const uint8x16_t q = vld1q_u8(w[b].qs);
        const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(q, m4));
        const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(dot32(lo, hi, xq + b * kQK)), fp16_to_fp32(w[b].d) * xd[b]);
        sum += fp16_to_fp32(w[b].m) * xs[b];
    }
    return sum + vaddvq_f32(acc);
}

float dot_q8_0(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ8_0*>(wv);
    const int64_t nb = k / kQK;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t b = 0; b < nb; ++b) {
        const int32x4_t p = dot32(vld1q_s8(w[b].qs), vld1q_s8(w[b].qs + 16), xq + b * kQK);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_fp32(w[b].d) * xd[b]);
    }
    return vaddvq_f32(acc);
}

float dot_q4_k(const void* wv, int64_t k, const int8_t* xq, const float* xd, const float* xs) {
    const auto* w = static_cast<const BlockQ4_K*>(wv);
    const int64_t nsb = k / kQK_K;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float32x4_t acc = vdupq_n_f32(0.0f);
    float mins = 0.0f;
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        const float dmin = fp16_to_fp32(w[s].dmin);
        const int8_t* x = xq + s * kQK_K;
        const float* bd = xd + s * 8;
        const float* bs = xs + s * 8;
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) k_scale_min(j, w[s].scales, sc[j], mn[j]);
        float msum = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const uint8x16_t q0 = vld1q_u8(w[s].qs + 32 * c);
            const uint8x16_t q1 = vld1q_u8(w[s].qs + 32 * c + 16);
            const int32x4_t lo = dot32(vreinterpretq_s8_u8(vandq_u8(q0, m4)), vreinterpretq_s8_u8(vandq_u8(q1, m4)), x + 64 * c);
            const int32x4_t hi = dot32(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), x + 64 * c + 32);
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(lo), d * static_cast<float>(sc[2 * c]) * bd[2 * c]);
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(hi), d * static_cast<float>(sc[2 * c + 1]) * bd[2 * c + 1]);
            msum += static_cast<float>(mn[2 * c]) * bs[2 * c] + static_cast<float>(mn[2 * c + 1]) * bs[2 * c + 1];
        }
        mins += dmin * msum;
    }
    return vaddvq_f32(acc) - mins;
}

float dot_q5_k(const void* wv, int64_t k, const int8_t* xq, const float* xd, const float* xs) {
    const auto* w = static_cast<const BlockQ5_K*>(wv);
    const int64_t nsb = k / kQK_K;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t b4 = vdupq_n_u8(0x10);
    float32x4_t acc = vdupq_n_f32(0.0f);
    float mins = 0.0f;
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        const float dmin = fp16_to_fp32(w[s].dmin);
        const int8_t* x = xq + s * kQK_K;
        const float* bd = xd + s * 8;
        const float* bs = xs + s * 8;
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) k_scale_min(j, w[s].scales, sc[j], mn[j]);
        const uint8x16_t h0 = vld1q_u8(w[s].qh);
        const uint8x16_t h1 = vld1q_u8(w[s].qh + 16);
        float msum = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const uint8x16_t bit_lo = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * c)));
            const uint8x16_t bit_hi = vdupq_n_u8(static_cast<uint8_t>(2u << (2 * c)));
            const uint8x16_t q0 = vld1q_u8(w[s].qs + 32 * c);
            const uint8x16_t q1 = vld1q_u8(w[s].qs + 32 * c + 16);
            const int8x16_t l0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, m4), vandq_u8(vtstq_u8(h0, bit_lo), b4)));
            const int8x16_t l1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, m4), vandq_u8(vtstq_u8(h1, bit_lo), b4)));
            const int8x16_t g0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(h0, bit_hi), b4)));
            const int8x16_t g1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(h1, bit_hi), b4)));
            const int32x4_t lo = dot32(l0, l1, x + 64 * c);
            const int32x4_t hi = dot32(g0, g1, x + 64 * c + 32);
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(lo), d * static_cast<float>(sc[2 * c]) * bd[2 * c]);
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(hi), d * static_cast<float>(sc[2 * c + 1]) * bd[2 * c + 1]);
            msum += static_cast<float>(mn[2 * c]) * bs[2 * c] + static_cast<float>(mn[2 * c + 1]) * bs[2 * c + 1];
        }
        mins += dmin * msum;
    }
    return vaddvq_f32(acc) - mins;
}

float dot_q6_k(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ6_K*>(wv);
    const int64_t nsb = k / kQK_K;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t s32 = vdupq_n_s8(32);
    float sum = 0.0f;
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        const uint8_t* ql = w[s].ql;
        const uint8_t* qh = w[s].qh;
        const int8_t* sc = w[s].scales;
        for (int half = 0; half < 2; ++half, ql += 64, qh += 32, sc += 8) {
            const int64_t xb = s * 8 + half * 4;  // first activation block of this half
            const uint8x16_t ql0 = vld1q_u8(ql);
            const uint8x16_t ql1 = vld1q_u8(ql + 16);
            const uint8x16_t ql2 = vld1q_u8(ql + 32);
            const uint8x16_t ql3 = vld1q_u8(ql + 48);
            const uint8x16_t qh0 = vld1q_u8(qh);
            const uint8x16_t qh1 = vld1q_u8(qh + 16);
            const auto make = [&](uint8x16_t lo4, uint8x16_t hi2) {
                return vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo4, vshlq_n_u8(hi2, 4))), s32);
            };
            const int8x16_t v[8] = {
                make(vandq_u8(ql0, m4), vandq_u8(qh0, m3)),
                make(vandq_u8(ql1, m4), vandq_u8(qh1, m3)),
                make(vandq_u8(ql2, m4), vandq_u8(vshrq_n_u8(qh0, 2), m3)),
                make(vandq_u8(ql3, m4), vandq_u8(vshrq_n_u8(qh1, 2), m3)),
                make(vshrq_n_u8(ql0, 4), vandq_u8(vshrq_n_u8(qh0, 4), m3)),
                make(vshrq_n_u8(ql1, 4), vandq_u8(vshrq_n_u8(qh1, 4), m3)),
                make(vshrq_n_u8(ql2, 4), vshrq_n_u8(qh0, 6)),
                make(vshrq_n_u8(ql3, 4), vshrq_n_u8(qh1, 6)),
            };
            for (int g = 0; g < 4; ++g) {
                const int8_t* x = xq + (xb + g) * kQK;
                const int32_t lo = dot16(v[2 * g], vld1q_s8(x));
                const int32_t hi = dot16(v[2 * g + 1], vld1q_s8(x + 16));
                sum += d * xd[xb + g] * static_cast<float>(sc[2 * g] * lo + sc[2 * g + 1] * hi);
            }
        }
    }
    return sum;
}

float dot_iq3_xxs(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockIQ3_XXS*>(wv);
    const int64_t nsb = k / kQK_K;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* qs = w[s].qs + 8 * ib;
            uint32_t aux;
            std::memcpy(&aux, w[s].qs + kQK_K / 4 + 4 * ib, sizeof(aux));
            const uint32_t g0[4] = {iq::kIq3xxsGrid[qs[0]], iq::kIq3xxsGrid[qs[1]], iq::kIq3xxsGrid[qs[2]], iq::kIq3xxsGrid[qs[3]]};
            const uint32_t g1[4] = {iq::kIq3xxsGrid[qs[4]], iq::kIq3xxsGrid[qs[5]], iq::kIq3xxsGrid[qs[6]], iq::kIq3xxsGrid[qs[7]]};
            const int8x16_t n0 = vreinterpretq_s8_u64(
                vcombine_u64(vcreate_u64(iq::kSigns64[aux & 127]), vcreate_u64(iq::kSigns64[(aux >> 7) & 127])));
            const int8x16_t n1 = vreinterpretq_s8_u64(
                vcombine_u64(vcreate_u64(iq::kSigns64[(aux >> 14) & 127]), vcreate_u64(iq::kSigns64[(aux >> 21) & 127])));
            const int8x16_t v0 = apply_signs(vreinterpretq_u8_u32(vld1q_u32(g0)), n0);
            const int8x16_t v1 = apply_signs(vreinterpretq_u8_u32(vld1q_u32(g1)), n1);
            const int64_t b = s * 8 + ib;
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(dot32(v0, v1, xq + b * kQK)), db * xd[b]);
        }
    }
    return vaddvq_f32(acc);
}

float dot_iq3_s(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockIQ3_S*>(wv);
    const int64_t nsb = k / kQK_K;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* qs = w[s].qs + 8 * ib;
            const uint32_t qh = w[s].qh[ib];
            uint32_t g[8];
            for (int e = 0; e < 8; ++e) g[e] = iq::kIq3sGrid[qs[e] | (((qh >> e) & 1u) << 8)];
            const int8x16_t v0 = apply_signs(vreinterpretq_u8_u32(vld1q_u32(g)), sign_mask16(w[s].signs + 4 * ib));
            const int8x16_t v1 = apply_signs(vreinterpretq_u8_u32(vld1q_u32(g + 4)), sign_mask16(w[s].signs + 4 * ib + 2));
            const int64_t b = s * 8 + ib;
            const int sc = (w[s].scales[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            const float db = d * static_cast<float>(1 + 2 * sc);
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(dot32(v0, v1, xq + b * kQK)), db * xd[b]);
        }
    }
    return vaddvq_f32(acc);
}

float dot_iq2_s(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockIQ2_S*>(wv);
    const int64_t nsb = k / kQK_K;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* qs = w[s].qs + 4 * ib;
            const uint8_t* signs = w[s].qs + kQK_K / 8 + 4 * ib;
            const uint32_t qh = w[s].qh[ib];
            const uint64_t g[4] = {iq::kIq2sGrid[qs[0] | ((qh << 8) & 0x300)], iq::kIq2sGrid[qs[1] | ((qh << 6) & 0x300)],
                                   iq::kIq2sGrid[qs[2] | ((qh << 4) & 0x300)], iq::kIq2sGrid[qs[3] | ((qh << 2) & 0x300)]};
            const int8x16_t v0 = apply_signs(vreinterpretq_u8_u64(vld1q_u64(g)), sign_mask16(signs));
            const int8x16_t v1 = apply_signs(vreinterpretq_u8_u64(vld1q_u64(g + 2)), sign_mask16(signs + 2));
            const int64_t b = s * 8 + ib;
            const int8_t* x = xq + b * kQK;
            const int32x4_t lo = vdotq_s32(vdupq_n_s32(0), v0, vld1q_s8(x));
            const int32x4_t hi = vdotq_s32(vdupq_n_s32(0), v1, vld1q_s8(x + 16));
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(lo), d * (0.5f + static_cast<float>(w[s].scales[ib] & 0x0F)) * 0.25f * xd[b]);
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(hi), d * (0.5f + static_cast<float>(w[s].scales[ib] >> 4)) * 0.25f * xd[b]);
        }
    }
    return vaddvq_f32(acc);
}
#endif  // FENRIR_SDOT

float dot_f16(const void* wv, int64_t k, const float* x) {
    const auto* w = static_cast<const uint16_t*>(wv);
    int64_t i = 0;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= k; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(w + i));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vcvt_high_f32_f16(h), vld1q_f32(x + i + 4));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < k; ++i) sum += fp16_to_fp32(w[i]) * x[i];
    return sum;
}

float dot_f32(const void* wv, int64_t k, const float* x) {
    const auto* w = static_cast<const float*>(wv);
    int64_t i = 0;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= k; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < k; ++i) sum += w[i] * x[i];
    return sum;
}

// q · fp16 row
inline float dot_f32_f16(const float* q, const uint16_t* k, int n) { return dot_f16(k, n, q); }

// out += p * fp16 row
inline void axpy_f16(float p, const uint16_t* v, float* out, int n) {
    int i = 0;
#if defined(__aarch64__)
    const float32x4_t pv = vdupq_n_f32(p);
    for (; i + 8 <= n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(v + i));
        vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), pv, vcvt_f32_f16(vget_low_f16(h))));
        vst1q_f32(out + i + 4, vfmaq_f32(vld1q_f32(out + i + 4), pv, vcvt_high_f32_f16(h)));
    }
#endif
    for (; i < n; ++i) out[i] += p * fp16_to_fp32(v[i]);
}

}  // namespace

void QuantizedRows::quantize(const float* x, int rows, int64_t row_len, ThreadPool* pool) {
    k = row_len;
    const size_t nb = static_cast<size_t>(row_len / kQK);
    q.resize(static_cast<size_t>(rows) * static_cast<size_t>(row_len));
    d.resize(static_cast<size_t>(rows) * nb);
    s.resize(static_cast<size_t>(rows) * nb);
    const auto body = [&](int64_t r0, int64_t r1, int) {
        for (int64_t r = r0; r < r1; ++r) {
            const size_t ri = static_cast<size_t>(r);
            quantize_activations_q8(x + ri * static_cast<size_t>(row_len), row_len,
                                    q.data() + ri * static_cast<size_t>(row_len), d.data() + ri * nb,
                                    s.data() + ri * nb);
        }
    };
    if (pool != nullptr && rows > 1) {
        pool->parallel_for(rows, 1, body);
    } else {
        body(0, rows, 0);
    }
}

bool uses_quantized_activations(GgmlType t) { return t != GgmlType::F32 && t != GgmlType::F16; }

float vec_dot_portable(GgmlType t, const void* w_row, int64_t k, const float* x, const int8_t* xq, const float* xd,
                       const float* xs) {
    switch (t) {
        case GgmlType::Q4_0: return dot_q4_0_portable(w_row, k, xq, xd);
        case GgmlType::Q4_1: return dot_q4_1_portable(w_row, k, xq, xd, xs);
        case GgmlType::Q5_0: return dot_q5_0(w_row, k, xq, xd);
        case GgmlType::Q5_1: return dot_q5_1(w_row, k, xq, xd, xs);
        case GgmlType::Q8_0: return dot_q8_0_portable(w_row, k, xq, xd);
        case GgmlType::Q4_K: return dot_q4_k_portable(w_row, k, xq, xd, xs);
        case GgmlType::Q5_K: return dot_q5_k_portable(w_row, k, xq, xd, xs);
        case GgmlType::Q6_K: return dot_q6_k_portable(w_row, k, xq, xd);
        case GgmlType::IQ3_XXS: return dot_iq3_xxs_portable(w_row, k, xq, xd);
        case GgmlType::IQ3_S: return dot_iq3_s_portable(w_row, k, xq, xd);
        case GgmlType::IQ2_S: return dot_iq2_s_portable(w_row, k, xq, xd);
        case GgmlType::F16: return dot_f16_portable(w_row, k, x);
        case GgmlType::F32: return dot_f32_portable(w_row, k, x);
    }
    return 0.0f;
}

float vec_dot(GgmlType t, const void* w_row, int64_t k, const float* x, const int8_t* xq, const float* xd,
              const float* xs) {
    switch (t) {
#if FENRIR_SDOT
        case GgmlType::Q4_0: return dot_q4_0(w_row, k, xq, xd);
        case GgmlType::Q4_1: return dot_q4_1(w_row, k, xq, xd, xs);
        case GgmlType::Q8_0: return dot_q8_0(w_row, k, xq, xd);
        case GgmlType::Q4_K: return dot_q4_k(w_row, k, xq, xd, xs);
        case GgmlType::Q5_K: return dot_q5_k(w_row, k, xq, xd, xs);
        case GgmlType::Q6_K: return dot_q6_k(w_row, k, xq, xd);
        case GgmlType::IQ3_XXS: return dot_iq3_xxs(w_row, k, xq, xd);
        case GgmlType::IQ3_S: return dot_iq3_s(w_row, k, xq, xd);
        case GgmlType::IQ2_S: return dot_iq2_s(w_row, k, xq, xd);
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
            return vec_dot_portable(t, w_row, k, x, xq, xd, xs);
#else
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
            return vec_dot_portable(t, w_row, k, x, xq, xd, xs);
#endif
        case GgmlType::F16: return dot_f16(w_row, k, x);
        case GgmlType::F32: return dot_f32(w_row, k, x);
    }
    return 0.0f;
}

void matmul(const GgufTensor& w, const float* x, const QuantizedRows& xq, int n_tokens, float* y, const float* bias,
            ThreadPool& pool) {
    const int64_t K = w.ne[0];
    const int64_t M = w.ne[1];
    const size_t row_bytes = w.row_bytes();
    // ~16 KiB of weights per chunk keeps a chunk's rows cache-resident across tokens.
    const int64_t grain = std::max<int64_t>(4, static_cast<int64_t>(16384 / row_bytes));
    const GgmlType type = w.type;
    pool.parallel_for(M, grain, [&](int64_t r0, int64_t r1, int) {
        for (int t = 0; t < n_tokens; ++t) {
            const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(K);
            const int8_t* qt = xq.q.empty() ? nullptr : xq.q_row(t);
            const float* dt = xq.d.empty() ? nullptr : xq.d_row(t);
            const float* st = xq.s.empty() ? nullptr : xq.s_row(t);
            float* yt = y + static_cast<size_t>(t) * static_cast<size_t>(M);
            for (int64_t r = r0; r < r1; ++r) {
                float v = vec_dot(type, w.data + static_cast<size_t>(r) * row_bytes, K, xt, qt, dt, st);
                if (bias != nullptr) v += bias[r];
                yt[r] = v;
            }
        }
    });
}

void rmsnorm(const float* x, const float* w, float* out, int64_t n, float eps) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n)) + eps);
    if (w == nullptr) {
        for (int64_t i = 0; i < n; ++i) out[i] = x[i] * scale;
        return;
    }
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * scale * w[i];
}

void rope(float* x, int n_heads, int head_dim, int n_rot, RopeStyle style, const float* cos_sin) {
    const int half = n_rot / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* v = x + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        for (int i = 0; i < half; ++i) {
            const int i0 = style == RopeStyle::Normal ? 2 * i : i;
            const int i1 = style == RopeStyle::Normal ? 2 * i + 1 : i + half;
            const float c = cos_sin[2 * i];
            const float s = cos_sin[2 * i + 1];
            const float a = v[i0];
            const float b = v[i1];
            v[i0] = a * c - b * s;
            v[i1] = a * s + b * c;
        }
    }
}

void swiglu(const float* gate, const float* up, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const float g = gate[i];
        out[i] = g / (1.0f + std::exp(-g)) * up[i];
    }
}

void attention_head(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int64_t stride, int head_dim,
                    int first, int n_keys, int ring, float scale, float* scores, float* out) {
    float max_score = -INFINITY;
    for (int j = 0, slot = first; j < n_keys; ++j) {
        const float s = dot_f32_f16(q, k_cache + static_cast<size_t>(slot) * static_cast<size_t>(stride), head_dim) * scale;
        scores[j] = s;
        max_score = std::max(max_score, s);
        if (++slot == ring) slot = 0;
    }
    double sum = 0.0;
    for (int j = 0; j < n_keys; ++j) {
        const float e = std::exp(scores[j] - max_score);
        scores[j] = e;
        sum += e;
    }
    const float inv = static_cast<float>(1.0 / sum);
    std::fill(out, out + head_dim, 0.0f);
    for (int j = 0, slot = first; j < n_keys; ++j) {
        axpy_f16(scores[j] * inv, v_cache + static_cast<size_t>(slot) * static_cast<size_t>(stride), out, head_dim);
        if (++slot == ring) slot = 0;
    }
}

int32_t argmax(const float* x, int64_t n) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; ++i) {
        if (x[i] > x[best]) best = i;
    }
    return static_cast<int32_t>(best);
}

}  // namespace fenrir::cpu
