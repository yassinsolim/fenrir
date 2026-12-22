#include "cpu/cpu_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/fp16.hpp"
#include "common/thread_pool.hpp"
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

#if FENRIR_SDOT
inline int32_t dot16(int8x16_t a, int8x16_t b) { return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b)); }
inline int32x4_t dot32(int8x16_t lo, int8x16_t hi, const int8_t* x) {
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x)), hi, vld1q_s8(x + 16));
}
#endif

inline int32_t dot_i8(const int8_t* a, const int8_t* b, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; ++i) s += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return s;
}

float dot_q4_0(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ4_0*>(wv);
    const int64_t nb = k / kQK;
#if FENRIR_SDOT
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
#else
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
#endif
}

float dot_q4_1(const void* wv, int64_t k, const int8_t* xq, const float* xd, const float* xs) {
    const auto* w = static_cast<const BlockQ4_1*>(wv);
    const int64_t nb = k / kQK;
    float sum = 0.0f;
#if FENRIR_SDOT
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
#else
    for (int64_t b = 0; b < nb; ++b) {
        const int8_t* x = xq + b * kQK;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) isum += (w[b].qs[j] & 0x0F) * x[j] + (w[b].qs[j] >> 4) * x[j + 16];
        sum += static_cast<float>(isum) * fp16_to_fp32(w[b].d) * xd[b] + fp16_to_fp32(w[b].m) * xs[b];
    }
    return sum;
#endif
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

float dot_q8_0(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ8_0*>(wv);
    const int64_t nb = k / kQK;
#if FENRIR_SDOT
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t b = 0; b < nb; ++b) {
        const int32x4_t p = dot32(vld1q_s8(w[b].qs), vld1q_s8(w[b].qs + 16), xq + b * kQK);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_fp32(w[b].d) * xd[b]);
    }
    return vaddvq_f32(acc);
#else
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        sum += static_cast<float>(dot_i8(w[b].qs, xq + b * kQK, kQK)) * fp16_to_fp32(w[b].d) * xd[b];
    }
    return sum;
#endif
}

// Q6_K against Q8 activation blocks of 32: each activation block covers two
// 16-element Q6_K sub-blocks with their own int8 scales.
float dot_q6_k(const void* wv, int64_t k, const int8_t* xq, const float* xd) {
    const auto* w = static_cast<const BlockQ6_K*>(wv);
    const int64_t nsb = k / kQK_K;
    float sum = 0.0f;
    for (int64_t s = 0; s < nsb; ++s) {
        const float d = fp16_to_fp32(w[s].d);
        const uint8_t* ql = w[s].ql;
        const uint8_t* qh = w[s].qh;
        const int8_t* sc = w[s].scales;
        for (int half = 0; half < 2; ++half, ql += 64, qh += 32, sc += 8) {
            const int64_t xb = s * 8 + half * 4;  // first activation block of this half
#if FENRIR_SDOT
            const uint8x16_t m4 = vdupq_n_u8(0x0F);
            const uint8x16_t m3 = vdupq_n_u8(0x03);
            const int8x16_t s32 = vdupq_n_s8(32);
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
#else
            int8_t v[128];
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
#endif
        }
    }
    return sum;
}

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

float vec_dot(GgmlType t, const void* w_row, int64_t k, const float* x, const int8_t* xq, const float* xd,
              const float* xs) {
    switch (t) {
        case GgmlType::Q4_0: return dot_q4_0(w_row, k, xq, xd);
        case GgmlType::Q4_1: return dot_q4_1(w_row, k, xq, xd, xs);
        case GgmlType::Q5_0: return dot_q5_0(w_row, k, xq, xd);
        case GgmlType::Q5_1: return dot_q5_1(w_row, k, xq, xd, xs);
        case GgmlType::Q8_0: return dot_q8_0(w_row, k, xq, xd);
        case GgmlType::Q6_K: return dot_q6_k(w_row, k, xq, xd);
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
                    int n_keys, float scale, float* scores, float* out) {
    float max_score = -INFINITY;
    for (int j = 0; j < n_keys; ++j) {
        const float s = dot_f32_f16(q, k_cache + static_cast<size_t>(j) * static_cast<size_t>(stride), head_dim) * scale;
        scores[j] = s;
        max_score = std::max(max_score, s);
    }
    double sum = 0.0;
    for (int j = 0; j < n_keys; ++j) {
        const float e = std::exp(scores[j] - max_score);
        scores[j] = e;
        sum += e;
    }
    const float inv = static_cast<float>(1.0 / sum);
    std::fill(out, out + head_dim, 0.0f);
    for (int j = 0; j < n_keys; ++j) {
        axpy_f16(scores[j] * inv, v_cache + static_cast<size_t>(j) * static_cast<size_t>(stride), out, head_dim);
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
