#include "model/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/fp16.hpp"
#include "model/iq_tables.hpp"

namespace fenrir {

bool ggml_type_supported(uint32_t raw_type) {
    switch (static_cast<GgmlType>(raw_type)) {
        case GgmlType::F32:
        case GgmlType::F16:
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
            return true;
    }
    return false;
}

const char* ggml_type_name(uint32_t raw_type) {
    static const char* const kNames[] = {
        "F32",     "F16",    "Q4_0",  "Q4_1",  "Q4_2",   "Q4_3",   "Q5_0",   "Q5_1",
        "Q8_0",    "Q8_1",   "Q2_K",  "Q3_K",  "Q4_K",   "Q5_K",   "Q6_K",   "Q8_K",
        "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S",  "IQ4_XS",
        "I8",      "I16",    "I32",   "I64",   "F64",    "IQ1_M",  "BF16",   "Q4_0_4_4",
        "Q4_0_4_8", "Q4_0_8_8", "TQ1_0", "TQ2_0", "IQ4_NL_4_4", "IQ4_NL_4_8", "IQ4_NL_8_8", "MXFP4",
    };
    if (raw_type < sizeof(kNames) / sizeof(kNames[0])) return kNames[raw_type];
    return "unknown";
}

int64_t ggml_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
            return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
            return kQK;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
            return kQK_K;
    }
    return 0;
}

size_t ggml_block_bytes(GgmlType t) {
    switch (t) {
        case GgmlType::F32: return 4;
        case GgmlType::F16: return 2;
        case GgmlType::Q4_0: return sizeof(BlockQ4_0);
        case GgmlType::Q4_1: return sizeof(BlockQ4_1);
        case GgmlType::Q5_0: return sizeof(BlockQ5_0);
        case GgmlType::Q5_1: return sizeof(BlockQ5_1);
        case GgmlType::Q8_0: return sizeof(BlockQ8_0);
        case GgmlType::Q4_K: return sizeof(BlockQ4_K);
        case GgmlType::Q5_K: return sizeof(BlockQ5_K);
        case GgmlType::Q6_K: return sizeof(BlockQ6_K);
        case GgmlType::IQ3_XXS: return sizeof(BlockIQ3_XXS);
        case GgmlType::IQ3_S: return sizeof(BlockIQ3_S);
        case GgmlType::IQ2_S: return sizeof(BlockIQ2_S);
    }
    return 0;
}

size_t ggml_row_bytes(GgmlType t, int64_t n) {
    return static_cast<size_t>(n / ggml_block_size(t)) * ggml_block_bytes(t);
}

namespace {

void dequantize_q4_0(const BlockQ4_0* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, y += kQK) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 16; ++j) {
            y[j] = static_cast<float>((x[i].qs[j] & 0x0F) - 8) * d;
            y[j + 16] = static_cast<float>((x[i].qs[j] >> 4) - 8) * d;
        }
    }
}

void dequantize_q4_1(const BlockQ4_1* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, y += kQK) {
        const float d = fp16_to_fp32(x[i].d);
        const float m = fp16_to_fp32(x[i].m);
        for (int j = 0; j < 16; ++j) {
            y[j] = static_cast<float>(x[i].qs[j] & 0x0F) * d + m;
            y[j + 16] = static_cast<float>(x[i].qs[j] >> 4) * d + m;
        }
    }
}

void dequantize_q5_0(const BlockQ5_0* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, y += kQK) {
        const float d = fp16_to_fp32(x[i].d);
        uint32_t qh;
        std::memcpy(&qh, x[i].qh, sizeof(qh));
        for (int j = 0; j < 16; ++j) {
            const int hi0 = static_cast<int>((qh >> j) & 1u) << 4;
            const int hi1 = static_cast<int>((qh >> (j + 16)) & 1u) << 4;
            y[j] = static_cast<float>(((x[i].qs[j] & 0x0F) | hi0) - 16) * d;
            y[j + 16] = static_cast<float>(((x[i].qs[j] >> 4) | hi1) - 16) * d;
        }
    }
}

void dequantize_q5_1(const BlockQ5_1* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, y += kQK) {
        const float d = fp16_to_fp32(x[i].d);
        const float m = fp16_to_fp32(x[i].m);
        uint32_t qh;
        std::memcpy(&qh, x[i].qh, sizeof(qh));
        for (int j = 0; j < 16; ++j) {
            const int hi0 = static_cast<int>((qh >> j) & 1u) << 4;
            const int hi1 = static_cast<int>((qh >> (j + 16)) & 1u) << 4;
            y[j] = static_cast<float>((x[i].qs[j] & 0x0F) | hi0) * d + m;
            y[j + 16] = static_cast<float>((x[i].qs[j] >> 4) | hi1) * d + m;
        }
    }
}

void dequantize_q8_0(const BlockQ8_0* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, y += kQK) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < kQK; ++j) y[j] = static_cast<float>(x[i].qs[j]) * d;
    }
}

void dequantize_q6_k(const BlockQ6_K* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        for (int half = 0; half < 2; ++half, y += 128, ql += 64, qh += 32, sc += 8) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
        }
    }
}

void dequantize_q4_k(const BlockQ4_K* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const float dmin = fp16_to_fp32(x[i].dmin);
        const uint8_t* q = x[i].qs;
        for (int c = 0; c < 4; ++c, q += 32, y += 64) {
            uint8_t sc, m;
            k_scale_min(2 * c, x[i].scales, sc, m);
            const float d1 = d * sc, m1 = dmin * m;
            k_scale_min(2 * c + 1, x[i].scales, sc, m);
            const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) y[l] = d1 * static_cast<float>(q[l] & 0x0F) - m1;
            for (int l = 0; l < 32; ++l) y[l + 32] = d2 * static_cast<float>(q[l] >> 4) - m2;
        }
    }
}

void dequantize_q5_k(const BlockQ5_K* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const float dmin = fp16_to_fp32(x[i].dmin);
        const uint8_t* q = x[i].qs;
        const uint8_t* qh = x[i].qh;
        for (int c = 0; c < 4; ++c, q += 32, y += 64) {
            uint8_t sc, m;
            k_scale_min(2 * c, x[i].scales, sc, m);
            const float d1 = d * sc, m1 = dmin * m;
            k_scale_min(2 * c + 1, x[i].scales, sc, m);
            const float d2 = d * sc, m2 = dmin * m;
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
            const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
            for (int l = 0; l < 32; ++l) y[l] = d1 * static_cast<float>((q[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) y[l + 32] = d2 * static_cast<float>((q[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        }
    }
}

// Writes the eight elements of one 8-element IQ group: magnitudes `grid`
// (little-endian bytes), signs from bit j of `signs`.
inline void iq_group(float scale, const uint8_t* grid, uint8_t signs, float* y) {
    for (int j = 0; j < 8; ++j) {
        y[j] = scale * static_cast<float>(grid[j]) * ((signs & iq::kMaskIq2xs[j]) ? -1.0f : 1.0f);
    }
}

void dequantize_iq3_xxs(const BlockIQ3_XXS* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* scales_and_signs = x[i].qs + kQK_K / 4;
        for (int ib = 0; ib < kQK_K / 32; ++ib, qs += 8) {
            uint32_t aux;
            std::memcpy(&aux, scales_and_signs + 4 * ib, sizeof(aux));
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l, y += 8) {
                uint8_t grid[8];
                std::memcpy(grid, &iq::kIq3xxsGrid[qs[2 * l]], 4);
                std::memcpy(grid + 4, &iq::kIq3xxsGrid[qs[2 * l + 1]], 4);
                iq_group(db, grid, iq::kSignsIq2xs[(aux >> (7 * l)) & 127], y);
            }
        }
    }
}

void dequantize_iq3_s(const BlockIQ3_S* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int ib = 0; ib < kQK_K / 32; ++ib) {
            const int sc = (x[i].scales[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            const float db = d * static_cast<float>(1 + 2 * sc);
            const uint8_t* qs = x[i].qs + 8 * ib;
            const uint32_t qh = x[i].qh[ib];
            for (int l = 0; l < 4; ++l, y += 8) {
                uint8_t grid[8];
                std::memcpy(grid, &iq::kIq3sGrid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)], 4);
                std::memcpy(grid + 4, &iq::kIq3sGrid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)], 4);
                iq_group(db, grid, x[i].signs[4 * ib + l], y);
            }
        }
    }
}

void dequantize_iq2_s(const BlockIQ2_S* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* signs = x[i].qs + kQK_K / 8;
        for (int ib = 0; ib < kQK_K / 32; ++ib, qs += 4, signs += 4) {
            const float db[2] = {d * (0.5f + static_cast<float>(x[i].scales[ib] & 0x0F)) * 0.25f,
                                 d * (0.5f + static_cast<float>(x[i].scales[ib] >> 4)) * 0.25f};
            const uint32_t qh = x[i].qh[ib];
            for (int l = 0; l < 4; ++l, y += 8) {
                uint8_t grid[8];
                std::memcpy(grid, &iq::kIq2sGrid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)], 8);
                iq_group(db[l / 2], grid, signs[l], y);
            }
        }
    }
}

}  // namespace

void dequantize_row(GgmlType t, const void* src, float* dst, int64_t n) {
    const int64_t nb = n / ggml_block_size(t);
    switch (t) {
        case GgmlType::F32:
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
            return;
        case GgmlType::F16: {
            const auto* h = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(h[i]);
            return;
        }
        case GgmlType::Q4_0: dequantize_q4_0(static_cast<const BlockQ4_0*>(src), dst, nb); return;
        case GgmlType::Q4_1: dequantize_q4_1(static_cast<const BlockQ4_1*>(src), dst, nb); return;
        case GgmlType::Q5_0: dequantize_q5_0(static_cast<const BlockQ5_0*>(src), dst, nb); return;
        case GgmlType::Q5_1: dequantize_q5_1(static_cast<const BlockQ5_1*>(src), dst, nb); return;
        case GgmlType::Q8_0: dequantize_q8_0(static_cast<const BlockQ8_0*>(src), dst, nb); return;
        case GgmlType::Q4_K: dequantize_q4_k(static_cast<const BlockQ4_K*>(src), dst, nb); return;
        case GgmlType::Q5_K: dequantize_q5_k(static_cast<const BlockQ5_K*>(src), dst, nb); return;
        case GgmlType::Q6_K: dequantize_q6_k(static_cast<const BlockQ6_K*>(src), dst, nb); return;
        case GgmlType::IQ3_XXS: dequantize_iq3_xxs(static_cast<const BlockIQ3_XXS*>(src), dst, nb); return;
        case GgmlType::IQ3_S: dequantize_iq3_s(static_cast<const BlockIQ3_S*>(src), dst, nb); return;
        case GgmlType::IQ2_S: dequantize_iq2_s(static_cast<const BlockIQ2_S*>(src), dst, nb); return;
    }
}

void quantize_row_q4_0(const float* x, BlockQ4_0* y, int64_t n) {
    const int64_t nb = n / kQK;
    for (int64_t i = 0; i < nb; ++i, x += kQK) {
        float amax = 0.0f;
        float max = 0.0f;
        for (int j = 0; j < kQK; ++j) {
            if (amax < std::fabs(x[j])) {
                amax = std::fabs(x[j]);
                max = x[j];
            }
        }
        const float d = max / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q0 = static_cast<uint8_t>(std::min(15, static_cast<int>(static_cast<int8_t>(x[j] * id + 8.5f))));
            const uint8_t q1 =
                static_cast<uint8_t>(std::min(15, static_cast<int>(static_cast<int8_t>(x[j + 16] * id + 8.5f))));
            y[i].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

void quantize_row_q8_0(const float* x, BlockQ8_0* y, int64_t n) {
    const int64_t nb = n / kQK;
    for (int64_t i = 0; i < nb; ++i, x += kQK) {
        float amax = 0.0f;
        for (int j = 0; j < kQK; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < kQK; ++j) y[i].qs[j] = static_cast<int8_t>(std::roundf(x[j] * id));
    }
}

void quantize_activations_q8(const float* x, int64_t n, int8_t* q, float* d, float* s) {
    const int64_t nb = n / kQK;
    for (int64_t b = 0; b < nb; ++b, x += kQK, q += kQK) {
        float amax = 0.0f;
        for (int j = 0; j < kQK; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float scale = amax / 127.0f;
        const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
        int sum = 0;
        for (int j = 0; j < kQK; ++j) {
            const int v = static_cast<int>(std::nearbyint(x[j] * inv));
            q[j] = static_cast<int8_t>(v);
            sum += v;
        }
        d[b] = scale;
        s[b] = scale * static_cast<float>(sum);
    }
}

}  // namespace fenrir
