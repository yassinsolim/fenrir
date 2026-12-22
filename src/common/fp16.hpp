// IEEE-754 binary16 <-> binary32 conversion.
#pragma once

#include <cstdint>
#include <cstring>

namespace fenrir {

#if defined(__aarch64__)

inline float fp16_to_fp32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
}

inline uint16_t fp32_to_fp16(float f) {
    const __fp16 v = static_cast<__fp16>(f);
    uint16_t h;
    std::memcpy(&h, &v, sizeof(h));
    return h;
}

#else

namespace detail {
inline float bits_to_fp32(uint32_t w) {
    float f;
    std::memcpy(&f, &w, sizeof(f));
    return f;
}
inline uint32_t fp32_to_bits(float f) {
    uint32_t w;
    std::memcpy(&w, &f, sizeof(w));
    return w;
}
}  // namespace detail

// Exact conversion, including subnormals, infinities and NaN.
inline float fp16_to_fp32(uint16_t h) {
    const uint32_t w = static_cast<uint32_t>(h) << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const float normalized = detail::bits_to_fp32((two_w >> 4) + (0xE0u << 23)) * 0x1.0p-112f;
    const float denormalized = detail::bits_to_fp32((two_w >> 17) | (126u << 23)) - 0.5f;
    const uint32_t result =
        sign | (two_w < (1u << 27) ? detail::fp32_to_bits(denormalized) : detail::fp32_to_bits(normalized));
    return detail::bits_to_fp32(result);
}

// Round-to-nearest-even conversion.
inline uint16_t fp32_to_fp16(float f) {
    float base = (__builtin_fabsf(f) * 0x1.0p+112f) * 0x1.0p-110f;
    const uint32_t w = detail::fp32_to_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = detail::bits_to_fp32((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = detail::fp32_to_bits(base);
    const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return static_cast<uint16_t>((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

#endif

}  // namespace fenrir
