#include "opencl/repack.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "common/fp16.hpp"
#include "common/thread_pool.hpp"
#include "model/quant.hpp"

namespace fenrir {
namespace {

int64_t pad_rows(int64_t rows) { return (rows + kRowAlign - 1) / kRowAlign * kRowAlign; }

struct ComponentSizes {
    size_t qs = 0, d = 0, m = 0, hi = 0, sc = 0;
};

ComponentSizes component_sizes(GgmlType t, int64_t k, int64_t rows_pad) {
    const size_t n = static_cast<size_t>(k / kQK) * static_cast<size_t>(rows_pad);  // blocks in the shard
    ComponentSizes z;
    switch (gpu_format_for(t)) {
        case GpuFormat::Q4_0:
            z.qs = n * 16;
            z.d = n * 2;
            break;
        case GpuFormat::Q8A:
            z.qs = n * 32;
            z.d = n * 2;
            z.m = gpu_format_has_min(t) ? n * 2 : 0;
            break;
        case GpuFormat::Q6:
            z.qs = n * 16;
            z.d = n * 2;
            z.hi = n * 8;
            z.sc = n * 2;
            break;
        case GpuFormat::F16:
            z.qs = n * 64;
            break;
    }
    return z;
}

// Writes 32 int8 values of block b as two consecutive-row uint4 vectors.
void store_q8a(PackedShard& s, int64_t b, int64_t r, const int8_t* v) {
    const auto rp = static_cast<size_t>(s.rows_pad);
    std::memcpy(s.qs.data() + ((static_cast<size_t>(2 * b) * rp) + static_cast<size_t>(r)) * 16, v, 16);
    std::memcpy(s.qs.data() + ((static_cast<size_t>(2 * b + 1) * rp) + static_cast<size_t>(r)) * 16, v + 16, 16);
}

void store_half(std::vector<uint8_t>& dst, size_t index, uint16_t h) { std::memcpy(dst.data() + index * 2, &h, 2); }
uint16_t load_half(const std::vector<uint8_t>& src, size_t index) {
    uint16_t h;
    std::memcpy(&h, src.data() + index * 2, 2);
    return h;
}

void repack_row(const GgufTensor& t, int64_t src_row, int64_t r, PackedShard& s) {
    const uint8_t* row = t.row(src_row);
    const auto rp = static_cast<size_t>(s.rows_pad);
    const auto rr = static_cast<size_t>(r);
    int8_t v[kQK];
    for (int64_t b = 0; b < s.nb; ++b) {
        const size_t bi = static_cast<size_t>(b) * rp + rr;  // index of (block b, row r)
        switch (t.type) {
            case GgmlType::Q4_0: {
                const auto& blk = reinterpret_cast<const BlockQ4_0*>(row)[b];
                std::memcpy(s.qs.data() + bi * 16, blk.qs, 16);
                store_half(s.d, bi, blk.d);
                break;
            }
            case GgmlType::Q4_1: {
                const auto& blk = reinterpret_cast<const BlockQ4_1*>(row)[b];
                for (int j = 0; j < 16; ++j) {
                    v[j] = static_cast<int8_t>(blk.qs[j] & 0x0F);
                    v[j + 16] = static_cast<int8_t>(blk.qs[j] >> 4);
                }
                store_q8a(s, b, r, v);
                store_half(s.d, bi, blk.d);
                store_half(s.m, bi, blk.m);
                break;
            }
            case GgmlType::Q5_0:
            case GgmlType::Q5_1: {
                const bool q51 = t.type == GgmlType::Q5_1;
                const uint8_t* qs = q51 ? reinterpret_cast<const BlockQ5_1*>(row)[b].qs : reinterpret_cast<const BlockQ5_0*>(row)[b].qs;
                const uint8_t* qhp = q51 ? reinterpret_cast<const BlockQ5_1*>(row)[b].qh : reinterpret_cast<const BlockQ5_0*>(row)[b].qh;
                uint32_t qh;
                std::memcpy(&qh, qhp, 4);
                const int offset = q51 ? 0 : 16;
                for (int j = 0; j < 16; ++j) {
                    v[j] = static_cast<int8_t>(((qs[j] & 0x0F) | (((qh >> j) & 1u) << 4)) - offset);
                    v[j + 16] = static_cast<int8_t>(((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - offset);
                }
                store_q8a(s, b, r, v);
                if (q51) {
                    const auto& blk = reinterpret_cast<const BlockQ5_1*>(row)[b];
                    store_half(s.d, bi, blk.d);
                    store_half(s.m, bi, blk.m);
                } else {
                    store_half(s.d, bi, reinterpret_cast<const BlockQ5_0*>(row)[b].d);
                }
                break;
            }
            case GgmlType::Q8_0: {
                const auto& blk = reinterpret_cast<const BlockQ8_0*>(row)[b];
                store_q8a(s, b, r, blk.qs);
                store_half(s.d, bi, blk.d);
                break;
            }
            case GgmlType::Q6_K: {
                // Block b is the (b % 8)-th 32-element slice of super-block b / 8.
                const auto& sb = reinterpret_cast<const BlockQ6_K*>(row)[b / 8];
                const int c = static_cast<int>(b % 8);
                const int half = c / 4;
                const int k = c % 4;
                uint8_t q[kQK];
                for (int l = 0; l < kQK; ++l) {
                    const uint8_t lo = static_cast<uint8_t>((sb.ql[64 * half + l + (k & 1) * 32] >> (4 * (k >> 1))) & 0x0F);
                    const uint8_t hi = static_cast<uint8_t>((sb.qh[32 * half + l] >> (2 * k)) & 0x03);
                    q[l] = static_cast<uint8_t>(lo | (hi << 4));
                }
                uint8_t nibbles[16];
                uint32_t hi_bits[2] = {0, 0};
                for (int j = 0; j < 16; ++j) {
                    nibbles[j] = static_cast<uint8_t>((q[j] & 0x0F) | ((q[j + 16] & 0x0F) << 4));
                    hi_bits[0] |= static_cast<uint32_t>(q[j] >> 4) << (2 * j);
                    hi_bits[1] |= static_cast<uint32_t>(q[j + 16] >> 4) << (2 * j);
                }
                std::memcpy(s.qs.data() + bi * 16, nibbles, 16);
                std::memcpy(s.hi.data() + bi * 8, hi_bits, 8);
                s.sc[bi * 2] = static_cast<uint8_t>(sb.scales[2 * c]);
                s.sc[bi * 2 + 1] = static_cast<uint8_t>(sb.scales[2 * c + 1]);
                store_half(s.d, bi, sb.d);
                break;
            }
            case GgmlType::F16:
            case GgmlType::F32: {
                uint16_t h[kQK];
                if (t.type == GgmlType::F16) {
                    std::memcpy(h, row + static_cast<size_t>(b) * kQK * 2, sizeof(h));
                } else {
                    const auto* f = reinterpret_cast<const float*>(row) + b * kQK;
                    for (int j = 0; j < kQK; ++j) h[j] = fp32_to_fp16(f[j]);
                }
                for (int j = 0; j < 4; ++j) {
                    std::memcpy(s.qs.data() + ((static_cast<size_t>(4 * b + j) * rp) + rr) * 16, h + 8 * j, 16);
                }
                break;
            }
            case GgmlType::Q4_K:
            case GgmlType::Q5_K:
            case GgmlType::IQ3_XXS:
            case GgmlType::IQ3_S:
            case GgmlType::IQ2_S:
                gpu_format_for(t.type);  // throws: no GPU layout
                break;
        }
    }
}

}  // namespace

const char* gpu_format_name(GpuFormat f) {
    switch (f) {
        case GpuFormat::Q4_0: return "q4_0";
        case GpuFormat::Q8A: return "q8a";
        case GpuFormat::Q6: return "q6";
        case GpuFormat::F16: return "f16";
    }
    return "?";
}

bool gpu_format_supported(GgmlType t) {
    switch (t) {
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q6_K:
        case GgmlType::F16:
        case GgmlType::F32:
            return true;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
            return false;
    }
    return false;
}

GpuFormat gpu_format_for(GgmlType t) {
    switch (t) {
        case GgmlType::Q4_0: return GpuFormat::Q4_0;
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0: return GpuFormat::Q8A;
        case GgmlType::Q6_K: return GpuFormat::Q6;
        case GgmlType::F16:
        case GgmlType::F32: return GpuFormat::F16;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
            break;
    }
    throw std::invalid_argument(std::string("the OpenCL backend has no GPU layout for ") + ggml_type_name(t) +
                                " weights");
}

bool gpu_format_has_min(GgmlType t) { return t == GgmlType::Q4_1 || t == GgmlType::Q5_1; }

size_t packed_largest_component(GgmlType t, int64_t k, int64_t rows) {
    const ComponentSizes z = component_sizes(t, k, pad_rows(rows));
    return std::max({z.qs, z.d, z.m, z.hi, z.sc});
}

size_t packed_bytes(GgmlType t, int64_t k, int64_t rows) {
    const ComponentSizes z = component_sizes(t, k, pad_rows(rows));
    return z.qs + z.d + z.m + z.hi + z.sc;
}

PackedShard repack_rows(const GgufTensor& t, int64_t row0, int64_t rows, ThreadPool* pool) {
    if (!t.is_matrix() || t.ne[0] % kQK != 0) throw std::invalid_argument("repack_rows: " + t.name + " is not a 2-D matrix");
    if (row0 < 0 || rows <= 0 || row0 + rows > t.ne[1]) throw std::out_of_range("repack_rows: row range");
    PackedShard s;
    s.format = gpu_format_for(t.type);
    s.has_min = gpu_format_has_min(t.type);
    s.row0 = row0;
    s.rows = rows;
    s.rows_pad = pad_rows(rows);
    s.nb = t.ne[0] / kQK;
    const ComponentSizes z = component_sizes(t.type, t.ne[0], s.rows_pad);
    s.qs.assign(z.qs, 0);
    s.d.assign(z.d, 0);
    s.m.assign(z.m, 0);
    s.hi.assign(z.hi, 0);
    s.sc.assign(z.sc, 0);
    const auto body = [&](int64_t r0, int64_t r1, int) {
        for (int64_t r = r0; r < r1; ++r) repack_row(t, row0 + r, r, s);
    };
    if (pool != nullptr) {
        pool->parallel_for(rows, 64, body);
    } else {
        body(0, rows, 0);
    }
    return s;
}

void unpack_row(const PackedShard& s, int64_t r, float* out) {
    const auto rp = static_cast<size_t>(s.rows_pad);
    const auto rr = static_cast<size_t>(r);
    for (int64_t b = 0; b < s.nb; ++b, out += kQK) {
        const size_t bi = static_cast<size_t>(b) * rp + rr;
        switch (s.format) {
            case GpuFormat::Q4_0: {
                const float d = fp16_to_fp32(load_half(s.d, bi));
                const uint8_t* q = s.qs.data() + bi * 16;
                for (int j = 0; j < 16; ++j) {
                    out[j] = static_cast<float>((q[j] & 0x0F) - 8) * d;
                    out[j + 16] = static_cast<float>((q[j] >> 4) - 8) * d;
                }
                break;
            }
            case GpuFormat::Q8A: {
                const float d = fp16_to_fp32(load_half(s.d, bi));
                const float m = s.has_min ? fp16_to_fp32(load_half(s.m, bi)) : 0.0f;
                int8_t v[kQK];
                std::memcpy(v, s.qs.data() + ((static_cast<size_t>(2 * b) * rp) + rr) * 16, 16);
                std::memcpy(v + 16, s.qs.data() + ((static_cast<size_t>(2 * b + 1) * rp) + rr) * 16, 16);
                for (int j = 0; j < kQK; ++j) out[j] = s.has_min ? static_cast<float>(v[j]) * d + m : static_cast<float>(v[j]) * d;
                break;
            }
            case GpuFormat::Q6: {
                const float d = fp16_to_fp32(load_half(s.d, bi));
                const uint8_t* lo = s.qs.data() + bi * 16;
                uint32_t hi[2];
                std::memcpy(hi, s.hi.data() + bi * 8, 8);
                const auto sc0 = static_cast<int8_t>(s.sc[bi * 2]);
                const auto sc1 = static_cast<int8_t>(s.sc[bi * 2 + 1]);
                for (int j = 0; j < 16; ++j) {
                    const int q0 = ((lo[j] & 0x0F) | (((hi[0] >> (2 * j)) & 3u) << 4)) - 32;
                    const int q1 = ((lo[j] >> 4) | (((hi[1] >> (2 * j)) & 3u) << 4)) - 32;
                    out[j] = d * static_cast<float>(sc0) * static_cast<float>(q0);
                    out[j + 16] = d * static_cast<float>(sc1) * static_cast<float>(q1);
                }
                break;
            }
            case GpuFormat::F16: {
                for (int j = 0; j < 4; ++j) {
                    uint16_t h[8];
                    std::memcpy(h, s.qs.data() + ((static_cast<size_t>(4 * b + j) * rp) + rr) * 16, 16);
                    for (int e = 0; e < 8; ++e) out[8 * j + e] = fp16_to_fp32(h[e]);
                }
                break;
            }
        }
    }
}

}  // namespace fenrir
