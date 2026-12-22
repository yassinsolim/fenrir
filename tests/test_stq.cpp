// .basalt engine tests: STQ-PAIR1 decode, Hadamard transforms and dense GEMVs
// against FP64 (NEON against the portable kernels bit for bit), the LRU expert
// cache, the PLE n-gram hash, the GDN recurrence, the MoE router and the Qwen4
// engine end to end on a synthetic pack (prefix reuse against a fresh engine).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "basalt/basalt_file.hpp"
#include "basalt/bpe_tokenizer.hpp"
#include "basalt/expert_cache.hpp"
#include "basalt/qwen4_engine.hpp"
#include "basalt/stq_kernels.hpp"
#include "basalt_writer.hpp"
#include "common/fp16.hpp"
#include "engine/chat.hpp"
#include "engine/transformer.hpp"
#include "test_util.hpp"

using namespace fenrir;
using namespace fenrir::basalt;
using namespace fenrir::test;

namespace {

struct Stats {
    double max_abs = 0.0;
    double max_rel = 0.0;  // max_abs relative to max |reference|
    double cosine = 1.0;
};

Stats compare(const float* got, const double* ref, size_t n) {
    Stats s;
    double dot = 0.0, ng = 0.0, nr = 0.0, peak = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s.max_abs = std::max(s.max_abs, std::fabs(got[i] - ref[i]));
        peak = std::max(peak, std::fabs(ref[i]));
        dot += got[i] * ref[i];
        ng += static_cast<double>(got[i]) * got[i];
        nr += ref[i] * ref[i];
    }
    s.max_rel = peak > 0.0 ? s.max_abs / peak : s.max_abs;
    s.cosine = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-300);
    return s;
}

void expect(const Stats& s, double max_rel, double min_cos, const std::string& what) {
    std::printf("    %-52s max_abs %.3e  max_rel %.3e  cos %.9f\n", what.c_str(), s.max_abs, s.max_rel, s.cosine);
    if (!(s.max_rel <= max_rel) || !(s.cosine >= min_cos)) {
        fail(__FILE__, __LINE__,
             what + " exceeds tolerance (max_rel " + std::to_string(max_rel) + ", cos " + std::to_string(min_cos) + ")");
    }
}

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

std::vector<float> random_vector(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

std::vector<uint8_t> random_bytes(size_t n, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> v(n);
    for (uint8_t& b : v) b = static_cast<uint8_t>(byte(rng));
    return v;
}

// fp16 sign/scale vector like an expert blob's suh / svh: +-[0.5, 1.5).
std::vector<uint16_t> random_scale_f16(size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> mag(0.5f, 1.5f);
    std::bernoulli_distribution neg(0.5);
    std::vector<uint16_t> v(n);
    for (uint16_t& h : v) h = fp32_to_fp16(neg(rng) ? -mag(rng) : mag(rng));
    return v;
}

// FP64 normalized Walsh-Hadamard transform of each 128-value block (Sylvester
// order: entry (-1)^popcount(r & c)).
std::vector<double> ref_fwht(const std::vector<double>& x) {
    std::vector<double> y(x.size());
    for (size_t b = 0; b < x.size(); b += 128) {
        for (int r = 0; r < 128; ++r) {
            double s = 0.0;
            for (int c = 0; c < 128; ++c) s += (__builtin_popcount(static_cast<unsigned>(r & c)) & 1 ? -1.0 : 1.0) * x[b + c];
            y[b + r] = s / std::sqrt(128.0);
        }
    }
    return y;
}

}  // namespace

// ---------------------------------------------------------------------------
// STQ-PAIR1

TEST_CASE("stq: every codeword of every rate decodes to the same weights as integers and as fp16") {
    int32_t max_abs = 0;
    for (int rate = kStqMinRate; rate <= kStqMaxRate; rate += 2) {
        const StqPairRow& row = stq_pair_row(rate);
        int mismatches = 0;
        for (uint32_t cw = 0; cw < 65536; ++cw) {
            uint16_t h0, h1;
            int32_t i0, i1;
            stq_decode_pair(static_cast<uint16_t>(cw), row, h0, h1);
            stq_decode_pair_int(static_cast<uint16_t>(cw), row, i0, i1);
            max_abs = std::max({max_abs, std::abs(i0), std::abs(i1)});
            if (fp16_to_fp32(h0) != static_cast<float>(i0) / 4096.0f || fp16_to_fp32(h1) != static_cast<float>(i1) / 4096.0f) {
                ++mismatches;
            }
        }
        if (mismatches != 0) fail(__FILE__, __LINE__, "rate " + std::to_string(rate) + ": " + std::to_string(mismatches) + " codewords differ");
    }
    std::printf("    21 rates x 65536 codewords, max |weight * 4096| = %d\n", max_abs);
    CHECK(max_abs <= 16376);  // the int16 lanes and the 8-product int32 sums of the NEON kernel cannot overflow
}

TEST_CASE("stq: fwht128 matches FP64 before and after the scale, is its own inverse, and NEON equals scalar") {
    std::mt19937 rng(7);
    const int n = 512;
    const std::vector<float> x = random_vector(n, rng);
    const std::vector<uint16_t> s = random_scale_f16(n, rng);
    for (const bool before : {true, false}) {
        std::vector<float> y(n), ys(n);
        stq_fwht128(x.data(), s.data(), y.data(), n, before);
        scalar::stq_fwht128(x.data(), s.data(), ys.data(), n, before);
        CHECK(same_bits(y.data(), ys.data(), n));
        std::vector<double> xd(n);
        for (int i = 0; i < n; ++i) xd[i] = before ? static_cast<double>(x[i]) * fp16_to_fp32(s[i]) : x[i];
        std::vector<double> ref = ref_fwht(xd);
        if (!before) {
            for (int i = 0; i < n; ++i) ref[i] *= fp16_to_fp32(s[i]);
        }
        expect(compare(y.data(), ref.data(), n), 1e-6, 0.99999999, before ? "H(x * suh) vs FP64" : "H(x) * svh vs FP64");
    }
    // H is orthonormal and symmetric: applying it twice returns the input.
    const std::vector<uint16_t> ones(n, fp32_to_fp16(1.0f));
    std::vector<float> once(n), twice(n);
    stq_fwht128(x.data(), ones.data(), once.data(), n, true);
    stq_fwht128(once.data(), ones.data(), twice.data(), n, true);
    std::vector<double> xd(x.begin(), x.end());
    expect(compare(twice.data(), xd.data(), n), 1e-6, 0.99999999, "H(H(x)) == x");
    // In place.
    std::vector<float> inplace = x;
    stq_fwht128(inplace.data(), s.data(), inplace.data(), n, true);
    std::vector<float> out(n);
    stq_fwht128(x.data(), s.data(), out.data(), n, true);
    CHECK(same_bits(inplace.data(), out.data(), n));
}

TEST_CASE("stq: pair1 rows match FP64 at every rate the packs use, NEON bit-exact with scalar") {
    std::mt19937 rng(11);
    for (const int rate : {24, 32, 40, 42, 44, 50, 52, 60, 62, 64}) {
        for (const auto& [n_in, n_out] : {std::pair<int, int>{2048, 512}, std::pair<int, int>{512, 2048}, std::pair<int, int>{256, 32}}) {
            const std::vector<uint8_t> w = random_bytes(stq_matrix_bytes(rate, n_in, n_out), rng);
            const std::vector<float> x = random_vector(static_cast<size_t>(n_in), rng);
            // the inner matrix in FP64 from the reference (fp16) decode
            std::vector<float> inner(static_cast<size_t>(n_in) * n_out);
            stq_dequant(w.data(), n_in, n_out, rate, inner.data());
            std::vector<double> ref(static_cast<size_t>(n_out));
            for (int r = 0; r < n_out; ++r) {
                double acc = 0.0;
                for (int k = 0; k < n_in; ++k) acc += static_cast<double>(inner[static_cast<size_t>(r) * n_in + k]) * x[k];
                ref[r] = acc;
            }
            StqAct act, act_s;
            stq_quantize(x.data(), n_in, act);
            scalar::stq_quantize(x.data(), n_in, act_s);
            CHECK(std::memcmp(act.q, act_s.q, sizeof(int16_t) * n_in) == 0);
            CHECK(std::memcmp(act.d, act_s.d, sizeof(float) * (n_in / 128)) == 0);
            std::vector<float> y(n_out), ys(n_out), yg(n_out);
            stq_pair1_rows(w.data(), n_in, rate, act, y.data(), 0, n_out);
            scalar::stq_pair1_rows(w.data(), n_in, rate, act_s, ys.data(), 0, n_out);
            stq_pair1_gemv(w.data(), n_in, n_out, rate, x.data(), yg.data());
            const bool exact = same_bits(y.data(), ys.data(), y.size()) && same_bits(y.data(), yg.data(), y.size());
            if (!exact) fail(__FILE__, __LINE__, "NEON and scalar STQ rows differ at rate " + std::to_string(rate));
            // q15 activations: relative error ~ 2^-15 of each block's amax
            expect(compare(y.data(), ref.data(), y.size()), 2e-4, 0.9999999,
                   "rate " + std::to_string(rate) + " " + std::to_string(n_out) + "x" + std::to_string(n_in) + " vs FP64");
            // row slices write the same values as the whole matrix
            std::vector<float> part(n_out, 0.0f);
            for (int r0 = 0; r0 < n_out; r0 += 16) {
                const int r1 = std::min(n_out, r0 + (r0 % 64 == 0 ? 64 : 16));
                stq_pair1_rows(w.data(), n_in, rate, act, part.data(), r0, r1);
                r0 = r1 - 16;
            }
            CHECK(same_bits(part.data(), y.data(), y.size()));
        }
    }
}

TEST_CASE("stq: batched rows (several activations per weight decode) equal single rows") {
    std::mt19937 rng(13);
    const int n_in = 2048, n_out = 256, rate = 40;
    const std::vector<uint8_t> w = random_bytes(stq_matrix_bytes(rate, n_in, n_out), rng);
    std::vector<StqAct> acts(5);
    std::vector<std::vector<float>> ys(5, std::vector<float>(n_out));
    std::vector<const StqAct*> ap;
    std::vector<float*> yp;
    for (int t = 0; t < 5; ++t) {
        const std::vector<float> x = random_vector(n_in, rng);
        stq_quantize(x.data(), n_in, acts[t]);
        ap.push_back(&acts[t]);
        yp.push_back(ys[t].data());
    }
    stq_pair1_rows_batch(w.data(), n_in, rate, ap.data(), 5, yp.data(), 0, n_out);
    for (int t = 0; t < 5; ++t) {
        std::vector<float> single(n_out);
        stq_pair1_rows(w.data(), n_in, rate, acts[t], single.data(), 0, n_out);
        CHECK(same_bits(single.data(), ys[t].data(), n_out));
    }
}

TEST_CASE("stq: fused prep equals transform then quantize; an all-zero block stays exact zeros") {
    std::mt19937 rng(17);
    const int n = 2048;
    std::vector<float> x = random_vector(n, rng);
    std::fill(x.begin() + 256, x.begin() + 384, 0.0f);
    const std::vector<uint16_t> suh = random_scale_f16(n, rng);
    StqAct fused, fused_s, split;
    stq_prep(x.data(), suh.data(), n, fused);
    scalar::stq_prep(x.data(), suh.data(), n, fused_s);
    std::vector<float> xp(n);
    stq_fwht128(x.data(), suh.data(), xp.data(), n, true);
    stq_quantize(xp.data(), n, split);
    CHECK(std::memcmp(fused.q, split.q, sizeof(int16_t) * n) == 0);
    CHECK(std::memcmp(fused.d, split.d, sizeof(float) * (n / 128)) == 0);
    CHECK(std::memcmp(fused.q, fused_s.q, sizeof(int16_t) * n) == 0);
    CHECK(std::memcmp(fused.d, fused_s.d, sizeof(float) * (n / 128)) == 0);
    CHECK_EQ(fused.d[2], 0.0f);
    int16_t peak = 0;
    for (int i = 0; i < n; ++i) peak = std::max<int16_t>(peak, static_cast<int16_t>(std::abs(fused.q[i])));
    CHECK_EQ(peak, int16_t{16384});
}

// ---------------------------------------------------------------------------
// Dense GEMVs

TEST_CASE("dense: INT8 rows (fp32 and Q8 activations), FP8 E4M3 and BF16 match FP64; NEON matches scalar") {
    std::mt19937 rng(19);
    for (const auto& [rows, cols] : {std::pair<int, int>{37, 2048}, std::pair<int, int>{256, 8192}, std::pair<int, int>{8, 512}}) {
        const std::vector<float> x = random_vector(static_cast<size_t>(cols), rng);
        const std::vector<uint8_t> raw = random_bytes(static_cast<size_t>(rows) * cols, rng);
        // INT8 with fp32 row scales
        std::vector<int8_t> wi(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) wi[i] = static_cast<int8_t>(std::max<int>(-127, static_cast<int8_t>(raw[i])));
        std::vector<float> scales(rows);
        for (float& s : scales) s = std::uniform_real_distribution<float>(0.001f, 0.01f)(rng);
        std::vector<double> ref(rows);
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += static_cast<double>(wi[static_cast<size_t>(r) * cols + c]) * x[c];
            ref[r] = acc * scales[r];
        }
        std::vector<float> y(rows), ys(rows);
        gemv_i8_row(wi.data(), scales.data(), x.data(), y.data(), rows, cols);
        scalar::gemv_i8_row(wi.data(), scales.data(), x.data(), ys.data(), rows, cols);
        const std::string shape = " " + std::to_string(rows) + "x" + std::to_string(cols);
        expect(compare(y.data(), ref.data(), rows), 1e-5, 0.9999999, "i8 fp32-act" + shape);
        expect(compare(ys.data(), ref.data(), rows), 1e-5, 0.9999999, "i8 fp32-act scalar" + shape);
        std::vector<int8_t> xq(cols), xq_s(cols);
        std::vector<float> xd(cols / 32), xd_s(cols / 32);
        quantize_q8(x.data(), cols, xq.data(), xd.data());
        scalar::quantize_q8(x.data(), cols, xq_s.data(), xd_s.data());
        CHECK(std::memcmp(xq.data(), xq_s.data(), xq.size()) == 0);
        CHECK(std::memcmp(xd.data(), xd_s.data(), xd.size() * 4) == 0);
        gemv_i8_row_q8(wi.data(), scales.data(), xq.data(), xd.data(), y.data(), rows, cols);
        scalar::gemv_i8_row_q8(wi.data(), scales.data(), xq.data(), xd.data(), ys.data(), rows, cols);
        expect(compare(y.data(), ref.data(), rows), 2e-2, 0.9999, "i8 q8-act (sdot)" + shape);
        expect(compare(ys.data(), ref.data(), rows), 2e-2, 0.9999, "i8 q8-act scalar" + shape);
        // FP8 E4M3 with bf16 row scales
        std::vector<uint16_t> s8(rows);
        for (uint16_t& s : s8) {
            const float v = std::uniform_real_distribution<float>(0.0005f, 0.002f)(rng);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            s = static_cast<uint16_t>(bits >> 16);
        }
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += static_cast<double>(fp8_e4m3_to_f32(raw[static_cast<size_t>(r) * cols + c])) * x[c];
            ref[r] = acc * bf16_to_f32(s8[r]);
        }
        gemv_fp8_e4m3_row(raw.data(), s8.data(), x.data(), y.data(), rows, cols);
        scalar::gemv_fp8_e4m3_row(raw.data(), s8.data(), x.data(), ys.data(), rows, cols);
        expect(compare(y.data(), ref.data(), rows), 1e-5, 0.9999999, "fp8 e4m3" + shape);
        expect(compare(ys.data(), ref.data(), rows), 1e-5, 0.9999999, "fp8 e4m3 scalar" + shape);
        // BF16
        std::vector<uint16_t> wb(static_cast<size_t>(rows) * cols);
        for (size_t i = 0; i < wb.size(); ++i) {
            const float v = std::normal_distribution<float>(0.0f, 0.02f)(rng);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            wb[i] = static_cast<uint16_t>(bits >> 16);
        }
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += static_cast<double>(bf16_to_f32(wb[static_cast<size_t>(r) * cols + c])) * x[c];
            ref[r] = acc;
        }
        gemv_bf16_row(wb.data(), x.data(), y.data(), rows, cols);
        scalar::gemv_bf16_row(wb.data(), x.data(), ys.data(), rows, cols);
        expect(compare(y.data(), ref.data(), rows), 1e-5, 0.9999999, "bf16" + shape);
        expect(compare(ys.data(), ref.data(), rows), 1e-5, 0.9999999, "bf16 scalar" + shape);
    }
}

TEST_CASE("dense: the E4M3 table decodes every byte like the reference bit layout") {
    for (int b = 0; b < 256; ++b) {
        const int sign = b >> 7, exp = (b >> 3) & 15, man = b & 7;
        const double mag = exp == 0 ? man / 512.0 : std::ldexp(1.0 + man / 8.0, exp - 7);
        CHECK_EQ(static_cast<double>(fp8_e4m3_to_f32(static_cast<uint8_t>(b))), sign ? -mag : mag);
    }
    CHECK_EQ(fp8_e4m3_to_f32(0x7F), 480.0f);
    // the NEON fp16 route through a 1-row GEMV against unit activations
    std::vector<uint8_t> all(256);
    for (int b = 0; b < 256; ++b) all[b] = static_cast<uint8_t>(b);
    const uint16_t one_bf16 = 0x3F80;
    for (int b = 0; b < 256; b += 16) {
        for (int i = 0; i < 16; ++i) {
            std::vector<float> e(16, 0.0f);
            e[i] = 1.0f;
            float y = 0.0f;
            gemv_fp8_e4m3_row(all.data() + b, &one_bf16, e.data(), &y, 1, 16);
            CHECK_EQ(y, fp8_e4m3_to_f32(static_cast<uint8_t>(b + i)));
        }
    }
}

TEST_CASE("dense: IQ4_NL and Q8_0 row decoders") {
    uint8_t iq[18];
    const uint16_t d = fp32_to_fp16(0.5f);
    std::memcpy(iq, &d, 2);
    for (int j = 0; j < 16; ++j) iq[2 + j] = static_cast<uint8_t>(j | ((15 - j) << 4));
    float out[32];
    dequant_iq4_nl_row(iq, out, 32);
    const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int j = 0; j < 16; ++j) {
        CHECK_EQ(out[j], 0.5f * kv[j]);
        CHECK_EQ(out[j + 16], 0.5f * kv[15 - j]);
    }
    uint8_t q8[34];
    const uint16_t d8 = fp32_to_fp16(0.25f);
    std::memcpy(q8, &d8, 2);
    for (int j = 0; j < 32; ++j) q8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(j - 16));
    dequant_q8_0_row(q8, out, 32);
    for (int j = 0; j < 32; ++j) CHECK_EQ(out[j], 0.25f * static_cast<float>(j - 16));
}

TEST_CASE("dense: multi-token rows equal the single-vector GEMVs bit for bit") {
    std::mt19937 rng(29);
    const int rows = 72, cols = 256, n_tok = 5, ldx = cols + 32, ldy = rows + 8;
    const std::vector<float> x = random_vector(static_cast<size_t>(n_tok) * ldx, rng);
    const std::vector<uint8_t> raw = random_bytes(static_cast<size_t>(rows) * cols, rng);
    std::vector<int8_t> wi(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) wi[i] = static_cast<int8_t>(std::max<int>(-127, static_cast<int8_t>(raw[i])));
    std::vector<float> scales(rows);
    for (float& v : scales) v = std::uniform_real_distribution<float>(0.001f, 0.01f)(rng);
    std::vector<uint16_t> s8(rows), wb(raw.size());
    for (uint16_t& v : s8) v = 0x3B80;  // bf16 0.00390625
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = static_cast<uint16_t>((raw[i] << 8) | 0x3C) & 0xBFFF;
    for (int kind = 0; kind < 3; ++kind) {
        std::vector<float> y(static_cast<size_t>(n_tok) * ldy, -1.0f), single(rows);
        // two row slices, as the engine's workers split a matrix
        for (const auto& [r0, r1] : {std::pair<int, int>{0, 16}, std::pair<int, int>{16, rows}}) {
            if (kind == 0) gemm_i8_rows(wi.data(), scales.data(), x.data(), ldx, y.data(), ldy, cols, r0, r1, n_tok);
            if (kind == 1) gemm_fp8_e4m3_rows(raw.data(), s8.data(), x.data(), ldx, y.data(), ldy, cols, r0, r1, n_tok);
            if (kind == 2) gemm_bf16_rows(wb.data(), x.data(), ldx, y.data(), ldy, cols, r0, r1, n_tok);
        }
        for (int t = 0; t < n_tok; ++t) {
            const float* xt = x.data() + static_cast<size_t>(t) * ldx;
            if (kind == 0) gemv_i8_row(wi.data(), scales.data(), xt, single.data(), rows, cols);
            if (kind == 1) gemv_fp8_e4m3_row(raw.data(), s8.data(), xt, single.data(), rows, cols);
            if (kind == 2) gemv_bf16_row(wb.data(), xt, single.data(), rows, cols);
            if (!same_bits(single.data(), y.data() + static_cast<size_t>(t) * ldy, rows)) {
                fail(__FILE__, __LINE__, "kind " + std::to_string(kind) + " token " + std::to_string(t) + " differs");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pack parsing

TEST_CASE("meta: values, escapes and u64 limits; arrays past 64 items counted, not kept; malformed input throws") {
    std::string big = "[";
    for (int i = 0; i < 1000; ++i) big += std::string(i ? "," : "") + "\"t" + std::to_string(i) + "\"";
    big += "]";
    const MetaJson v = parse_meta_json("{\"a\":" + big +
                                       ",\"b\":18446744073709551615,\"c\":-5,\"d\":1.5e3,\"e\":\"x\\\"\\u00e9\\ud83d\\ude00\","
                                       "\"f\":[{\"g\":[1,2]}],\"h\":true,\"i\":null}");
    CHECK(v.is_object());
    const MetaJson* a = v.get("a");
    CHECK(a != nullptr && a->is_array());
    CHECK_EQ(a->count, size_t{1000});
    CHECK_EQ(a->items.size(), MetaJson::kKeepItems);
    CHECK_EQ(a->items.back().s, std::string("t63"));
    CHECK(v.get("b")->is_uint() && v.get("b")->u == std::numeric_limits<uint64_t>::max());
    CHECK(v.get("c")->type == MetaJson::Type::Int && v.get("c")->neg && v.get("c")->u == 5);
    CHECK(v.get("d")->type == MetaJson::Type::Float && v.get("d")->f == 1500.0);
    CHECK_EQ(v.get("e")->s, std::string("x\"\xc3\xa9\xf0\x9f\x98\x80"));
    CHECK_EQ(v.get("f")->items[0].get("g")->count, size_t{2});
    CHECK(v.get("h")->type == MetaJson::Type::Bool && v.get("h")->b);
    CHECK(v.get("i")->type == MetaJson::Type::Null);
    CHECK(parse_meta_json("18446744073709551616").type == MetaJson::Type::Float);
    CHECK_THROWS(parse_meta_json(std::string(100, '[') + std::string(100, ']')));
    CHECK_THROWS(parse_meta_json("{\"a\":1,}"));
    CHECK_THROWS(parse_meta_json("[1] x"));
    CHECK_THROWS(parse_meta_json("\"open"));
}

TEST_CASE("pack: a synthetic Qwen4 pack parses; its tokenizer splits specials, applies merges and formats ChatML") {
    const std::string path = temp_path("tiny-qwen4.basalt");
    write_tiny_qwen4(path);
    CHECK(is_basalt_file(path));
    CHECK(!is_basalt_file(temp_path("does-not-exist.basalt")));
    const BasaltFile f(path);
    CHECK_EQ(f.version(), 3u);
    CHECK_EQ(f.expert_layers(), 6u);
    CHECK_EQ(f.expert_count(), 8u);
    const MetaJson* toks = f.kv("tokenizer.ggml.tokens");
    CHECK(toks != nullptr && toks->count == 260 && toks->items.size() == MetaJson::kKeepItems);
    const Qwen4Config c = Qwen4Config::from_file(f);
    CHECK_EQ(c.idx_width(), 11);
    CHECK_EQ(c.ple_mult[0], uint64_t{11400714819323198485ull});
    CHECK(!c.is_attention(1) && c.is_attention(2) && c.is_attention(5));

    const Tokenizer tk = load_tokenizer(f);
    CHECK_EQ(tk.size(), 260);
    CHECK_EQ(tk.decode_token(259), std::string(" t"));
    const std::string text = ChatTemplate(ChatFormat::Qwen35).render({{"user", "hi t"}});
    CHECK_EQ(text, std::string("<|im_start|>user\nhi t<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    const std::vector<int32_t> ids = tk.encode(text, false);
    const std::vector<int32_t> head = {257, 'u', 's', 'e', 'r', '\n', 'h', 'i', 259, 258, '\n', 257, 'a'};
    CHECK(ids.size() > head.size() && std::equal(head.begin(), head.end(), ids.begin()));
    CHECK(tk.is_eog(258));
    // without special parsing the literals are plain bytes
    CHECK_EQ(tk.encode("<|im_end|>", false, false).size(), size_t{10});
}

// ---------------------------------------------------------------------------
// Expert cache

namespace {

// A file with `layers` x `experts` blobs of known bytes and varied sizes after
// an unaligned lead-in.
struct BlobFile {
    std::string path;
    uint64_t section_offset = 3000;
    std::vector<ExpertBlob> blobs;
    std::vector<uint8_t> data;
};

BlobFile make_blob_file(const std::string& name, uint32_t layers, uint32_t experts) {
    BlobFile bf;
    bf.path = temp_path(name);
    uint64_t off = 0;
    for (uint32_t i = 0; i < layers * experts; ++i) {
        ExpertBlob b;
        b.offset = off;
        b.bytes = 2000 + 700 * (i % 5);
        off += b.bytes;
        bf.blobs.push_back(b);
    }
    bf.data.resize(bf.section_offset + off);
    for (size_t i = 0; i < bf.data.size(); ++i) bf.data[i] = static_cast<uint8_t>((i * 2654435761u) >> 13);
    std::FILE* f = std::fopen(bf.path.c_str(), "wb");
    CHECK(f != nullptr);
    if (f != nullptr) {
        CHECK_EQ(std::fwrite(bf.data.data(), 1, bf.data.size(), f), bf.data.size());
        std::fclose(f);
    }
    return bf;
}

}  // namespace

TEST_CASE("cache: LRU eviction, hit/miss and byte accounting, pinned slots, budget and auto-sizing") {
    const uint32_t layers = 2, experts = 4;
    const BlobFile bf = make_blob_file("experts.bin", layers, experts);
    const FileReader reader(bf.path);
    uint64_t max_blob = 0;
    for (const ExpertBlob& b : bf.blobs) max_blob = std::max(max_blob, b.bytes);
    const uint64_t slot = FileReader::direct_capacity(static_cast<size_t>(max_blob));
    const uint64_t budget = 3 * slot + slot / 2;
    ExpertCache cache(reader, bf.section_offset, bf.blobs, experts, budget);
    CHECK_EQ(cache.capacity(), 3u);
    CHECK(cache.slab_bytes() <= budget);
    const auto right = [&](uint32_t l, uint32_t e, const uint8_t* p) {
        const ExpertBlob& b = bf.blobs[l * experts + e];
        return std::memcmp(p, bf.data.data() + bf.section_offset + b.offset, static_cast<size_t>(b.bytes)) == 0;
    };
    const auto touch = [&](uint32_t l, uint32_t e) {
        const uint8_t* p = cache.acquire(l, e);
        const bool ok = right(l, e, p);
        cache.release(l, e);
        return ok;
    };
    const auto size = [&](uint32_t l, uint32_t e) { return bf.blobs[l * experts + e].bytes; };

    // A B C miss; A hits and moves to the front; D evicts B (least recent), B evicts C.
    CHECK(touch(0, 0));
    CHECK(touch(0, 1));
    CHECK(touch(0, 2));
    CHECK(touch(0, 0));
    CacheStats st = cache.stats();
    CHECK_EQ(st.hits, 1u);
    CHECK_EQ(st.misses, 3u);
    CHECK_EQ(st.slots_used, 3u);
    CHECK(touch(1, 3));
    CHECK(touch(0, 1));
    CHECK(touch(0, 0));
    CHECK(touch(1, 3));
    CHECK(touch(0, 1));
    st = cache.stats();
    CHECK_EQ(st.hits, 4u);
    CHECK_EQ(st.misses, 5u);
    CHECK(touch(0, 2));  // C was evicted: a miss that evicts A
    st = cache.stats();
    CHECK_EQ(st.misses, 6u);
    CHECK_EQ(st.bytes_read, size(0, 0) + 2 * size(0, 1) + 2 * size(0, 2) + size(1, 3));
    CHECK_NEAR(st.hit_rate(), 0.4, 1e-12);

    // Pinned slots are never evicted: with all three pinned, a fourth blob waits.
    const uint8_t* pc = cache.acquire(0, 2);
    const uint8_t* pb = cache.acquire(0, 1);
    const uint8_t* pd = cache.acquire(1, 3);
    std::atomic<bool> got{false};
    bool a_ok = false;
    std::thread waiter([&] {
        const uint8_t* pa = cache.acquire(0, 0);
        a_ok = right(0, 0, pa);
        got = true;
        cache.release(0, 0);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!got);
    cache.release(0, 1);  // the only unpinned slot: A replaces B
    waiter.join();
    CHECK(got && a_ok);
    CHECK(right(0, 2, pc) && right(1, 3, pd));
    (void)pb;
    const uint64_t misses = cache.stats().misses;
    CHECK(touch(0, 2) && touch(1, 3));  // still cached (and still pinned once)
    CHECK_EQ(cache.stats().misses, misses);
    cache.release(0, 2);
    cache.release(1, 3);

    // Eight threads hammering three slots: every pinned blob holds its own bytes.
    cache.reset_stats();
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    const int per_thread = 3000;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 rng(static_cast<uint32_t>(100 + t));
            for (int i = 0; i < per_thread; ++i) {
                const uint32_t l = rng() % layers, e = rng() % experts;
                const uint8_t* p = cache.acquire(l, e);
                if (!right(l, e, p)) ++bad;
                cache.release(l, e);
            }
        });
    }
    for (std::thread& th : threads) th.join();
    st = cache.stats();
    CHECK_EQ(bad.load(), 0);
    CHECK_EQ(st.hits + st.misses, uint64_t{8} * per_thread);
    CHECK(st.misses > 0 && st.slots_used <= st.slots_cap);
    CHECK(st.bytes_read >= st.misses * 2000 && st.bytes_read <= st.misses * max_blob);

    // Budgets: smaller than one slot throws; larger than every blob holds one slot each.
    CHECK_THROWS(ExpertCache(reader, bf.section_offset, bf.blobs, experts, slot - 1));
    const ExpertCache all(reader, bf.section_offset, bf.blobs, experts, 100 * slot);
    CHECK_EQ(all.capacity(), layers * experts);
    const uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
    CHECK_EQ(ExpertCache::auto_budget(std::nullopt, 2 * GiB, 100 * GiB), ExpertCache::kDefaultBudget);
    CHECK_EQ(ExpertCache::auto_budget(8 * GiB, 2 * GiB, 100 * GiB), 8 * GiB - 2 * GiB - ExpertCache::kSafetyHeadroom);
    CHECK_EQ(ExpertCache::auto_budget(3 * GiB, 2 * GiB, 100 * GiB), ExpertCache::kMinAutoBudget);
    CHECK_EQ(ExpertCache::auto_budget(64 * GiB, 2 * GiB, 100 * MiB), 100 * MiB);
    std::remove(bf.path.c_str());
}

// ---------------------------------------------------------------------------
// PLE hash, MoE router and Gated DeltaNet

TEST_CASE("ple: n-gram rows follow the reference hash; a missing or EOS predecessor cuts the context") {
    Qwen4Config c;
    c.ple_eos = 248046;
    c.ple_mult[0] = 11400714819323198485ull;
    c.ple_mult[1] = 14029467366897019727ull;
    c.ple_mult[2] = 1609587929392839161ull;
    uint64_t base = 0;
    for (int h = 0; h < kPleRows; ++h) {
        c.ple_vocab[h] = 700001 + 7919 * static_cast<uint64_t>(h);
        c.ple_offset[h] = base;
        base += c.ple_vocab[h];
    }
    // t1: the previous token, t2: the one before, already cut to EOS
    const auto ref = [&c](int64_t t0, int64_t t1, int64_t t2, uint32_t out[kPleRows]) {
        const uint64_t m2 = (static_cast<uint64_t>(t0) * c.ple_mult[0]) ^ (static_cast<uint64_t>(t1) * c.ple_mult[1]);
        const uint64_t m3 = m2 ^ (static_cast<uint64_t>(t2) * c.ple_mult[2]);
        for (int h = 0; h < kPleRows / 2; ++h) {
            out[h] = static_cast<uint32_t>(c.ple_offset[h] + m2 % c.ple_vocab[h]);
            out[h + 8] = static_cast<uint32_t>(c.ple_offset[h + 8] + m3 % c.ple_vocab[h + 8]);
        }
    };
    uint32_t rows[kPleRows], want[kPleRows], again[kPleRows];
    const auto same = [&] { return std::memcmp(rows, want, sizeof(rows)) == 0; };
    compute_ple_rows(1000, 2000, 3000, c, rows);  // prev0 = 2000 (t-2), prev1 = 3000 (t-1)
    ref(1000, 3000, 2000, want);
    CHECK(same());
    compute_ple_rows(1000, 2000, 3000, c, again);
    CHECK(std::memcmp(rows, again, sizeof(rows)) == 0);
    for (int h = 0; h < kPleRows; ++h) CHECK(rows[h] >= c.ple_offset[h] && rows[h] < c.ple_offset[h] + c.ple_vocab[h]);
    // the previous token missing or EOS: both contexts cut, whatever came before
    ref(1000, c.ple_eos, c.ple_eos, want);
    compute_ple_rows(1000, 2000, -1, c, rows);
    CHECK(same());
    compute_ple_rows(1000, 5, c.ple_eos, c, rows);
    CHECK(same());
    compute_ple_rows(1000, -1, -1, c, rows);
    CHECK(same());
    // the token before missing or EOS: the 3-gram is cut, the 2-gram kept
    ref(1000, 3000, c.ple_eos, want);
    compute_ple_rows(1000, -1, 3000, c, rows);
    CHECK(same());
    compute_ple_rows(1000, c.ple_eos, 3000, c, rows);
    CHECK(same());
    // the 2-gram rows ignore the token before, the 3-gram rows do not
    compute_ple_rows(1000, 2001, 3000, c, again);
    compute_ple_rows(1000, 2000, 3000, c, rows);
    CHECK(std::memcmp(rows, again, 8 * sizeof(uint32_t)) == 0);
    CHECK(std::memcmp(rows + 8, again + 8, 8 * sizeof(uint32_t)) != 0);
}

TEST_CASE("moe: router softmax, top-8 (ties to the lower expert) and renormalization match FP64") {
    std::mt19937 rng(23);
    for (int trial = 0; trial < 40; ++trial) {
        std::vector<float> logits = random_vector(256, rng, 2.0f);
        if (trial % 4 == 0) logits[200] = logits[17] = logits[3] = 9.0f;  // a three-way tie at the top
        double mx = -1e300, sum = 0.0;
        for (const float l : logits) mx = std::max(mx, static_cast<double>(l));
        std::vector<double> p(256);
        for (int e = 0; e < 256; ++e) sum += p[static_cast<size_t>(e)] = std::exp(logits[static_cast<size_t>(e)] - mx);
        for (double& v : p) v /= sum;
        std::vector<int> order(256);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[static_cast<size_t>(a)] > p[static_cast<size_t>(b)]; });
        double top = 0.0;
        for (int j = 0; j < 8; ++j) top += p[static_cast<size_t>(order[static_cast<size_t>(j)])];
        for (const bool norm : {true, false}) {
            int32_t ids[8];
            float w[8];
            moe_route(logits.data(), 256, 8, norm, ids, w);
            for (int j = 0; j < 8; ++j) {
                CHECK_EQ(ids[j], order[static_cast<size_t>(j)]);
                const double want = p[static_cast<size_t>(order[static_cast<size_t>(j)])] / (norm ? top : 1.0);
                CHECK_NEAR(w[j], want, 2e-6 * std::max(1.0, want));
            }
            if (trial % 4 == 0) CHECK(ids[0] == 3 && ids[1] == 17 && ids[2] == 200);
        }
    }
}

TEST_CASE("gdn: delta-rule head steps track an FP64 recurrence over 32 tokens") {
    std::mt19937 rng(37);
    const int h_k = 2, h_v = 4, S = 64;
    const float eps = 1e-6f;
    std::vector<float> state(static_cast<size_t>(S) * h_v * S, 0.0f);
    std::vector<double> rs(state.size(), 0.0);
    std::vector<float> gamma(S);
    for (float& g : gamma) g = 1.0f + std::normal_distribution<float>(0.0f, 0.1f)(rng);
    double worst = 0.0;
    for (int step = 0; step < 32; ++step) {
        const std::vector<float> conv = random_vector(static_cast<size_t>(2 * h_k + h_v) * S, rng);
        const std::vector<float> z = random_vector(static_cast<size_t>(h_v) * S, rng);
        std::vector<float> y(static_cast<size_t>(h_v) * S);
        for (int h = 0; h < h_v; ++h) {
            const float decay = std::exp(-std::uniform_real_distribution<float>(0.01f, 1.0f)(rng));
            const float beta = std::uniform_real_distribution<float>(0.1f, 0.9f)(rng);
            gdn_head_step(state.data(), h, h_k, h_v, S, conv.data(), decay, beta, z.data(), gamma.data(), eps, y.data());
            // FP64: S' = decay S, delta = beta (v - S'^T k), S_new = S' + k delta^T, o = S_new^T q / sqrt(S)
            const int hk = h % h_k;
            std::vector<double> q(S), k(S), v(S), o(S, 0.0), vhat(S, 0.0);
            double qq = 0.0, kk = 0.0;
            for (int i = 0; i < S; ++i) {
                q[static_cast<size_t>(i)] = conv[static_cast<size_t>(hk * S + i)];
                k[static_cast<size_t>(i)] = conv[static_cast<size_t>((h_k + hk) * S + i)];
                v[static_cast<size_t>(i)] = conv[static_cast<size_t>((2 * h_k + h) * S + i)];
                qq += q[static_cast<size_t>(i)] * q[static_cast<size_t>(i)];
                kk += k[static_cast<size_t>(i)] * k[static_cast<size_t>(i)];
            }
            for (int i = 0; i < S; ++i) {
                q[static_cast<size_t>(i)] /= std::sqrt(qq + eps);
                k[static_cast<size_t>(i)] /= std::sqrt(kk + eps);
            }
            const auto at = [&](int r, int j) -> double& { return rs[(static_cast<size_t>(r) * h_v + h) * S + j]; };
            for (int r = 0; r < S; ++r) {
                for (int j = 0; j < S; ++j) vhat[static_cast<size_t>(j)] += decay * at(r, j) * k[static_cast<size_t>(r)];
            }
            for (int r = 0; r < S; ++r) {
                for (int j = 0; j < S; ++j) {
                    at(r, j) = decay * at(r, j) + k[static_cast<size_t>(r)] * beta * (v[static_cast<size_t>(j)] - vhat[static_cast<size_t>(j)]);
                    o[static_cast<size_t>(j)] += at(r, j) * q[static_cast<size_t>(r)];
                }
            }
            double oo = 0.0;
            for (double& x : o) {
                x /= std::sqrt(static_cast<double>(S));
                oo += x * x;
            }
            const double inv = 1.0 / std::sqrt(oo / S + eps);
            std::vector<double> ref(S);
            for (int j = 0; j < S; ++j) {
                ref[static_cast<size_t>(j)] = o[static_cast<size_t>(j)] * inv * gamma[static_cast<size_t>(j)] /
                                              (1.0 + std::exp(-static_cast<double>(z[static_cast<size_t>(h * S + j)])));
            }
            const Stats st = compare(y.data() + static_cast<size_t>(h) * S, ref.data(), static_cast<size_t>(S));
            worst = std::max(worst, st.max_rel);
            if (!(st.max_rel < 1e-4) || !(st.cosine > 0.99999)) fail(__FILE__, __LINE__, "step " + std::to_string(step) + " head " + std::to_string(h));
        }
    }
    expect(compare(state.data(), rs.data(), state.size()), 1e-4, 0.99999, "state after 32 steps vs FP64");
    std::printf("    worst output max_rel over 32 steps x 4 heads: %.3e\n", worst);
}

// ---------------------------------------------------------------------------
// The engine on the synthetic pack

namespace {

constexpr int kTinyVocab = 264;

BackendOptions tiny_options(int max_batch, int threads, uint64_t cache_bytes) {
    BackendOptions o;
    o.n_ctx = 64;
    o.max_batch = max_batch;
    o.n_threads = threads;
    o.expert_cache_bytes = cache_bytes;
    return o;
}

std::vector<float> fresh_logits(const std::string& path, const std::vector<int32_t>& tokens, const BackendOptions& o) {
    Qwen4Engine e(path, o);
    std::vector<float> out(kTinyVocab);
    e.forward(tokens.data(), static_cast<int>(tokens.size()), 0, out.data());
    return out;
}

std::vector<int32_t> random_tokens(std::mt19937& rng, size_t n) {
    std::vector<int32_t> t(n);
    for (int32_t& x : t) x = std::uniform_int_distribution<int32_t>(0, 259)(rng);
    return t;
}

}  // namespace

TEST_CASE("engine: chunk size, threads and a 2-slot expert cache leave every logit bit unchanged") {
    const std::string path = temp_path("tiny-qwen4.basalt");
    write_tiny_qwen4(path);
    std::mt19937 rng(41);
    const std::vector<int32_t> p = random_tokens(rng, 24);  // past the 11-cell dense window
    const BackendOptions big = tiny_options(64, 3, 64ull << 20);
    const std::vector<float> ref = fresh_logits(path, p, big);
    float lo = ref[0], hi = ref[0];
    bool finite = true;
    for (const float v : ref) {
        finite = finite && std::isfinite(v);
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    CHECK(finite && hi > lo);
    std::printf("    logits of a 24-token prompt span [%.3f, %.3f]\n", lo, hi);

    const BackendOptions small = tiny_options(5, 1, 60000);  // two 28 KiB slots for 48 blobs
    Qwen4Engine step(path, small);
    std::vector<float> each(p.size() * kTinyVocab), out(kTinyVocab);
    for (size_t i = 0; i < p.size(); ++i) {
        step.forward(&p[i], 1, static_cast<int>(i), out.data());
        std::copy(out.begin(), out.end(), each.begin() + static_cast<std::ptrdiff_t>(i * kTinyVocab));
    }
    CHECK(same_bits(out.data(), ref.data(), kTinyVocab));
    const CacheStats cs = *step.expert_cache_stats();
    CHECK_EQ(cs.slots_cap, 2u);
    CHECK(cs.misses > cs.hits);
    Qwen4Engine chunked(path, small);
    std::vector<float> all(p.size() * kTinyVocab);
    chunked.forward_all(p.data(), static_cast<int>(p.size()), 0, all.data());
    CHECK(same_bits(all.data(), each.data(), all.size()));
    CHECK_EQ(chunked.n_past(), 24);
}

TEST_CASE("engine: repeated, extended, rewound, shortened and reset prompts match a fresh engine bit for bit") {
    const std::string path = temp_path("tiny-qwen4.basalt");
    write_tiny_qwen4(path);
    std::mt19937 rng(43);
    const BackendOptions o = tiny_options(64, 3, 64ull << 20);
    const std::vector<int32_t> p = random_tokens(rng, 24);
    const std::vector<float> lp = fresh_logits(path, p, o);
    Qwen4Engine e(path, o);
    std::vector<float> out(kTinyVocab);
    e.forward(p.data(), 24, 0, out.data());
    CHECK(same_bits(out.data(), lp.data(), kTinyVocab));
    // the same prompt again, from its last token or from the start: the kept logits
    std::fill(out.begin(), out.end(), 0.0f);
    e.forward(&p[23], 1, 23, out.data());
    CHECK(same_bits(out.data(), lp.data(), kTinyVocab));
    std::fill(out.begin(), out.end(), 0.0f);
    e.forward(p.data(), 24, 0, out.data());
    CHECK(same_bits(out.data(), lp.data(), kTinyVocab));
    CHECK_EQ(e.forward_argmax(&p[23], 1, 23),
             static_cast<int32_t>(std::max_element(lp.begin(), lp.end()) - lp.begin()));
    // a continuation runs the new tokens on the kept state
    std::vector<int32_t> pq = p;
    const std::vector<int32_t> more = random_tokens(rng, 5);
    pq.insert(pq.end(), more.begin(), more.end());
    e.forward(more.data(), 5, 24, out.data());
    CHECK(same_bits(out.data(), fresh_logits(path, pq, o).data(), kTinyVocab));
    CHECK_EQ(e.n_past(), 29);
    // a prompt that leaves the history at position 9 (the shared prefix is replayed)
    std::vector<int32_t> r(p.begin(), p.begin() + 9);
    const std::vector<int32_t> other = random_tokens(rng, 8);
    r.insert(r.end(), other.begin(), other.end());
    e.forward(r.data() + 9, static_cast<int>(r.size()) - 9, 9, out.data());
    CHECK(same_bits(out.data(), fresh_logits(path, r, o).data(), kTinyVocab));
    CHECK_EQ(e.n_past(), 17);
    // a shorter prompt (a prefix of the history): its last token again
    e.forward(&r[11], 1, 11, out.data());
    CHECK(same_bits(out.data(), fresh_logits(path, std::vector<int32_t>(r.begin(), r.begin() + 12), o).data(), kTinyVocab));
    // a new conversation at position 0, with and without reset_state()
    e.forward(p.data(), 24, 0, out.data());
    CHECK(same_bits(out.data(), lp.data(), kTinyVocab));
    e.reset_state();
    CHECK_EQ(e.n_past(), 0);
    e.forward(r.data(), static_cast<int>(r.size()), 0, out.data());
    CHECK(same_bits(out.data(), fresh_logits(path, r, o).data(), kTinyVocab));
    CHECK_THROWS(e.forward(p.data(), 1, 40, out.data()));  // skipping positions is refused
}

TEST_CASE("engine: an expert read that fails mid-layer leaves no stale routing; the retry matches a fresh engine") {
    const std::string path = temp_path("tiny-qwen4-experts-last.basalt");
    TinyQwen4 m;
    m.experts_last = true;
    write_tiny_qwen4(path, m);
    std::mt19937 rng(53);
    const BackendOptions o = tiny_options(64, 3, 64ull << 20);
    const std::vector<int32_t> p = random_tokens(rng, 24);
    const std::vector<float> ref = fresh_logits(path, p, o);
    uint64_t experts_at = 0;
    {
        const BasaltFile f(path);
        experts_at = f.section("experts").offset;
    }
    Qwen4Engine e(path, o);  // nothing cached yet: the first MoE layer reads its experts from the file
    std::vector<float> out(kTinyVocab);
    CHECK_EQ(::truncate(path.c_str(), static_cast<off_t>(experts_at)), 0);  // every expert read now fails
    CHECK_THROWS(e.forward(p.data(), static_cast<int>(p.size()), 0, out.data()));
    CHECK_EQ(e.n_past(), 0);
    write_tiny_qwen4(path, m);  // the same bytes again, in the file the engine holds open
    e.forward(p.data(), static_cast<int>(p.size()), 0, out.data());
    CHECK(same_bits(out.data(), ref.data(), kTinyVocab));
    // and a different request after the recovered one
    const std::vector<int32_t> q = random_tokens(rng, 17);
    e.forward(q.data(), static_cast<int>(q.size()), 0, out.data());
    CHECK(same_bits(out.data(), fresh_logits(path, q, o).data(), kTinyVocab));
    std::remove(path.c_str());
}

TEST_CASE("engine: chat turns through Transformer::generate reuse the prefix and match a fresh model") {
    const std::string path = temp_path("tiny-qwen4.basalt");
    write_tiny_qwen4(path);
    std::mt19937 rng(47);
    TransformerOptions to;
    to.model_path = path;
    to.backend_options = tiny_options(64, 2, 64ull << 20);
    GenerationParams gp;
    gp.max_tokens = 6;
    gp.sampling.temperature = 0.0f;
    gp.ignore_eos = true;
    const auto run = [&gp](Transformer& tr, const std::vector<int32_t>& prompt, int& cached) {
        std::string text;
        const GenerationStats st = tr.generate(prompt, gp, [&text](std::string_view piece) {
            text.append(piece);
            return true;
        });
        cached = st.n_cached;
        return text + "|" + std::to_string(st.n_generated);
    };
    const std::vector<int32_t> p = random_tokens(rng, 20);
    std::vector<int32_t> r(p.begin(), p.begin() + 9);
    const std::vector<int32_t> tail = random_tokens(rng, 6);
    r.insert(r.end(), tail.begin(), tail.end());

    std::unique_ptr<Transformer> tr = Transformer::load(to);
    CHECK(tr->backend().expert_cache_stats().has_value());
    int cached = -1;
    const std::string first = run(*tr, p, cached);
    CHECK_EQ(cached, 0);
    CHECK_EQ(run(*tr, p, cached), first);  // the same request again
    CHECK_EQ(cached, 19);
    const std::string second = run(*tr, r, cached);  // diverges at position 9
    CHECK_EQ(cached, 9);
    {
        std::unique_ptr<Transformer> fresh = Transformer::load(to);
        int unused = 0;
        CHECK_EQ(run(*fresh, r, unused), second);
    }
    tr->reset();  // /clear
    CHECK_EQ(run(*tr, p, cached), first);
    CHECK_EQ(cached, 0);
    std::remove(path.c_str());
}

int main() { return run_all(); }
