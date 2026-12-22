// GGUF parsing, quantization formats, GPU repacking and tokenizer tests.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "common/fp16.hpp"
#include "common/memory.hpp"
#include "gguf_writer.hpp"
#include "model/gguf.hpp"
#include "model/quant.hpp"
#include "model/tokenizer.hpp"
#include "opencl/repack.hpp"
#include "test_util.hpp"

using namespace fenrir;
using namespace fenrir::test;

namespace {

std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::unique_ptr<GgufFile> open_written(const GgufWriter& w, const std::string& name, uint32_t version = 3,
                                       size_t alignment = 32) {
    const std::string path = temp_path(name);
    w.write(path, version, alignment);
    return GgufFile::open(path);
}

void write_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
}

}  // namespace

TEST_CASE("gguf: parses every metadata type and tensor info (v3)") {
    GgufWriter w;
    w.add_string("general.architecture", "llama");
    w.add_u8("t.u8", 200);
    w.add_i8("t.i8", -5);
    w.add_u16("t.u16", 60000);
    w.add_i16("t.i16", -30000);
    w.add_u32("t.u32", 4000000000u);
    w.add_i32("t.i32", -123456);
    w.add_u64("t.u64", 1ull << 40);
    w.add_i64("t.i64", -(1ll << 40));
    w.add_f32("t.f32", 0.5f);
    w.add_f64("t.f64", 1e-6);
    w.add_bool("t.bool", true);
    w.add_string_array("t.strings", {"a", "", "\xE2\x96\x81z"});
    w.add_f32_array("t.floats", {1.0f, -2.5f});
    w.add_i32_array("t.ints", {7, -8, 9});
    w.add_nested_u8_array("t.nested", 3, 5);
    w.add_u32("t.after_nested", 99);
    w.add_tensor("vec", 0, {4}, f32_bytes({1, 2, 3, 4}));
    w.add_tensor("mat", 0, {2, 3}, f32_bytes({1, 2, 3, 4, 5, 6}));

    const auto g = open_written(w, "types.gguf");
    CHECK_EQ(g->version(), 3u);
    CHECK_EQ(std::string(*g->get_string("general.architecture")), std::string("llama"));
    CHECK_EQ(*g->get_int("t.u8"), 200);
    CHECK_EQ(*g->get_int("t.i8"), -5);
    CHECK_EQ(*g->get_int("t.u16"), 60000);
    CHECK_EQ(*g->get_int("t.i16"), -30000);
    CHECK_EQ(*g->get_int("t.u32"), 4000000000ll);
    CHECK_EQ(*g->get_int("t.i32"), -123456);
    CHECK_EQ(*g->get_int("t.u64"), 1ll << 40);
    CHECK_EQ(*g->get_int("t.i64"), -(1ll << 40));
    CHECK_NEAR(*g->get_float("t.f32"), 0.5, 0.0);
    CHECK_NEAR(*g->get_float("t.f64"), 1e-6, 1e-18);
    CHECK_NEAR(*g->get_float("t.u32"), 4e9, 0.0);  // integers read as floats too
    CHECK(*g->get_bool("t.bool"));
    CHECK(!g->get_int("t.f32"));       // floats are not integers
    CHECK(!g->get_string("t.u8"));     // type mismatch
    CHECK(!g->get_int("missing.key"));
    const auto strings = g->get_string_array("t.strings");
    CHECK_EQ(strings.size(), 3u);
    CHECK(strings[1].empty());
    CHECK(strings[2] == "\xE2\x96\x81z");
    CHECK(g->get_float_array("t.floats") == std::vector<float>({1.0f, -2.5f}));
    CHECK(g->get_int_array("t.ints") == std::vector<int32_t>({7, -8, 9}));
    CHECK_EQ(*g->get_int("t.after_nested"), 99);  // nested array skipped correctly

    const GgufTensor* vec = g->find_tensor("vec");
    const GgufTensor* mat = g->find_tensor("mat");
    CHECK(vec != nullptr && mat != nullptr);
    CHECK(g->find_tensor("nope") == nullptr);
    CHECK_EQ(mat->n_dims, 2u);
    CHECK_EQ(mat->ne[0], 2);
    CHECK_EQ(mat->ne[1], 3);
    CHECK_EQ(mat->nbytes, 24u);
    CHECK_EQ(reinterpret_cast<uintptr_t>(mat->data) % 32, 0u);
    CHECK_NEAR(reinterpret_cast<const float*>(mat->data)[5], 6.0, 0.0);
    CHECK_NEAR(reinterpret_cast<const float*>(vec->data)[3], 4.0, 0.0);
}

TEST_CASE("gguf: v2 header with custom alignment") {
    GgufWriter w;
    w.add_u32("general.alignment", 64);
    std::mt19937 rng(1);
    const std::vector<uint8_t> q = random_tensor(GgmlType::Q4_0, 64, 3, rng, 1.0f);
    w.add_tensor("a", 0, {3}, f32_bytes({1, 2, 3}));
    w.add_tensor("b", static_cast<uint32_t>(GgmlType::Q4_0), {64, 3}, q);
    const auto g = open_written(w, "v2.gguf", 2, 64);
    CHECK_EQ(g->version(), 2u);
    CHECK_EQ(g->alignment(), 64u);
    const GgufTensor* b = g->find_tensor("b");
    CHECK(b != nullptr);
    CHECK_EQ(b->type, GgmlType::Q4_0);
    CHECK_EQ(b->nbytes, q.size());
    CHECK_EQ((b->data - g->find_tensor("a")->data) % 64, 0);
    CHECK(std::memcmp(b->data, q.data(), q.size()) == 0);
    CHECK_EQ(b->row_bytes(), 36u);
}

TEST_CASE("gguf: rejects malformed files") {
    GgufWriter w;
    w.add_string("general.architecture", "llama");
    w.add_tensor("x", 0, {8}, f32_bytes(std::vector<float>(8, 1.0f)));
    std::vector<uint8_t> good = w.serialize();
    const std::string path = temp_path("bad.gguf");

    std::vector<uint8_t> bad = good;
    bad[0] = 'X';
    write_bytes(path, bad);
    CHECK_THROWS(GgufFile::open(path));

    bad = good;
    bad[4] = 1;  // GGUF v1
    write_bytes(path, bad);
    CHECK_THROWS(GgufFile::open(path));

    bad.assign(good.begin(), good.begin() + 40);  // truncated metadata
    write_bytes(path, bad);
    CHECK_THROWS(GgufFile::open(path));

    bad.assign(good.begin(), good.end() - 16);  // tensor data runs past the end
    write_bytes(path, bad);
    CHECK_THROWS(GgufFile::open(path));

    for (const uint64_t align : {uint64_t{0}, uint64_t{48}, uint64_t{1} << 21, uint64_t{1} << 62}) {
        GgufWriter wa;
        wa.add_u64("general.alignment", align);  // zero, not a power of two, too large
        write_bytes(path, wa.serialize());
        CHECK_THROWS(GgufFile::open(path));
    }

    CHECK_THROWS(GgufFile::open(temp_path("does-not-exist.gguf")));
}

TEST_CASE("quant: dequantizes hand-built blocks") {
    BlockQ4_0 q40{};
    q40.d = fp32_to_fp16(0.5f);
    q40.qs[0] = 0x9F;  // element 0 = 15 - 8, element 16 = 9 - 8
    float out[256];
    dequantize_row(GgmlType::Q4_0, &q40, out, 32);
    CHECK_NEAR(out[0], 3.5, 0.0);
    CHECK_NEAR(out[16], 0.5, 0.0);
    CHECK_NEAR(out[1], -4.0, 0.0);

    BlockQ4_1 q41{};
    q41.d = fp32_to_fp16(2.0f);
    q41.m = fp32_to_fp16(-1.0f);
    q41.qs[3] = 0x50;  // element 3 = 0, element 19 = 5
    dequantize_row(GgmlType::Q4_1, &q41, out, 32);
    CHECK_NEAR(out[3], -1.0, 0.0);
    CHECK_NEAR(out[19], 9.0, 0.0);

    BlockQ5_0 q50{};
    q50.d = fp32_to_fp16(1.0f);
    q50.qs[2] = 0x3F;      // element 2 low nibble 15, element 18 high nibble 3
    q50.qh[0] = 1u << 2;   // fifth bit of element 2
    q50.qh[2] = 1u << 2;   // fifth bit of element 18 (bit 18)
    dequantize_row(GgmlType::Q5_0, &q50, out, 32);
    CHECK_NEAR(out[2], 31 - 16, 0.0);
    CHECK_NEAR(out[18], 19 - 16, 0.0);
    CHECK_NEAR(out[0], -16, 0.0);

    BlockQ5_1 q51{};
    q51.d = fp32_to_fp16(0.25f);
    q51.m = fp32_to_fp16(1.0f);
    q51.qs[0] = 0x01;
    q51.qh[3] = 0x80;  // bit 31: element 31
    dequantize_row(GgmlType::Q5_1, &q51, out, 32);
    CHECK_NEAR(out[0], 1.25, 0.0);
    CHECK_NEAR(out[31], 16 * 0.25 + 1.0, 0.0);

    BlockQ8_0 q80{};
    q80.d = fp32_to_fp16(0.125f);
    q80.qs[31] = -128;
    dequantize_row(GgmlType::Q8_0, &q80, out, 32);
    CHECK_NEAR(out[31], -16.0, 0.0);

    BlockQ6_K q6{};
    q6.d = fp32_to_fp16(0.5f);
    for (int i = 0; i < 16; ++i) q6.scales[i] = static_cast<int8_t>(i + 1);
    q6.ql[0] = 0x21;         // element 0 low = 1, element 64 low = 2
    q6.qh[0] = 0x3 | (1 << 4);  // element 0 high = 3, element 64 high = 1
    q6.ql[64 + 33] = 0xF0;   // element 128 + 96 + 1 (= 225) low nibble 15 via high half of ql[l + 32]
    q6.qh[32 + 1] = 0xC0;    // element 225 high bits = 3
    dequantize_row(GgmlType::Q6_K, &q6, out, 256);
    CHECK_NEAR(out[0], 0.5 * 1 * ((1 | (3 << 4)) - 32), 0.0);
    CHECK_NEAR(out[64], 0.5 * 5 * ((2 | (1 << 4)) - 32), 0.0);
    CHECK_NEAR(out[225], 0.5 * 15 * ((15 | (3 << 4)) - 32), 0.0);
    CHECK_NEAR(out[1], 0.5 * 1 * -32, 0.0);
}

TEST_CASE("quant: Q4_0 and Q8_0 round trips stay within the quantization step") {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(4096);
    for (float& v : x) v = nd(rng);
    std::vector<BlockQ4_0> q4(x.size() / 32);
    std::vector<BlockQ8_0> q8(x.size() / 32);
    quantize_row_q4_0(x.data(), q4.data(), static_cast<int64_t>(x.size()));
    quantize_row_q8_0(x.data(), q8.data(), static_cast<int64_t>(x.size()));
    std::vector<float> y4(x.size()), y8(x.size());
    dequantize_row(GgmlType::Q4_0, q4.data(), y4.data(), static_cast<int64_t>(x.size()));
    dequantize_row(GgmlType::Q8_0, q8.data(), y8.data(), static_cast<int64_t>(x.size()));
    for (size_t b = 0; b < q4.size(); ++b) {
        const float d4 = std::fabs(fp16_to_fp32(q4[b].d));
        const float d8 = std::fabs(fp16_to_fp32(q8[b].d));
        for (size_t j = 0; j < 32; ++j) {
            const size_t i = b * 32 + j;
            // Q4_0 levels run from -8d to +7d (d takes the sign of the block's
            // extreme), so a value near +8d on the far side is clamped a full step.
            const float step4 = std::fabs(x[i]) > 7.5f * d4 ? d4 : 0.5f * d4;
            // Plus the fp16 rounding of the scale times |q| <= 8.
            if (std::fabs(x[i] - y4[i]) > step4 + 8.0f * d4 / 2048.0f + 1e-6f) {
                fail(__FILE__, __LINE__, "Q4_0 error too large at " + std::to_string(i));
                return;
            }
            if (std::fabs(x[i] - y8[i]) > d8 * 0.5f + 2e-3f * std::fabs(x[i]) + 1e-6f) {
                fail(__FILE__, __LINE__, "Q8_0 error too large at " + std::to_string(i));
                return;
            }
        }
    }
    // The largest-magnitude element of a Q4_0 block is represented exactly (up to fp16 scale rounding).
    BlockQ4_0 blk{};
    float v[32] = {};
    v[5] = -2.0f;
    quantize_row_q4_0(v, &blk, 32);
    float r[32];
    dequantize_row(GgmlType::Q4_0, &blk, r, 32);
    CHECK_NEAR(r[5], -2.0, 0.0);
}

TEST_CASE("repack: every GPU layout round-trips bit-exactly, including shards") {
    std::mt19937 rng(11);
    for (const GgmlType type : {GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0,
                                GgmlType::Q6_K, GgmlType::F16}) {
        const int64_t cols = 512;
        const int64_t rows = 300;  // not a multiple of the 128-row padding
        const std::vector<uint8_t> data = random_tensor(type, cols, rows, rng, 1.0f);
        const GgufTensor t = view_tensor("w", type, cols, rows, data);
        std::vector<float> want(cols), got(cols);
        for (const auto& [row0, n] : {std::pair<int64_t, int64_t>{0, rows}, {128, 172}, {7, 1}}) {
            const PackedShard s = repack_rows(t, row0, n, nullptr);
            CHECK_EQ(s.rows_pad % kRowAlign, 0);
            CHECK_EQ(s.bytes(), packed_bytes(type, cols, n));
            for (int64_t r = 0; r < n; ++r) {
                dequantize_row(type, t.row(row0 + r), want.data(), cols);
                unpack_row(s, r, got.data());
                if (std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) != 0) {
                    fail(__FILE__, __LINE__, std::string("repack mismatch for ") + ggml_type_name(type) + " row " +
                                                 std::to_string(row0 + r));
                    break;
                }
            }
        }
    }
    CHECK_EQ(gpu_format_for(GgmlType::Q4_0), GpuFormat::Q4_0);
    CHECK_EQ(gpu_format_for(GgmlType::Q4_1), GpuFormat::Q8A);
    CHECK_EQ(gpu_format_for(GgmlType::Q6_K), GpuFormat::Q6);
    CHECK_EQ(gpu_format_for(GgmlType::F32), GpuFormat::F16);
    // Q4_0 keeps 18 bytes per 32 weights; the coalesced layout adds only row padding.
    CHECK_EQ(packed_bytes(GgmlType::Q4_0, 4096, 11008), static_cast<size_t>(4096 / 32) * 11008 * 18);
}

namespace {

// Byte-level BPE vocabulary from the tiny-model helper.
Tokenizer tiny_bpe() {
    GgufWriter w;
    add_tiny_tokenizer(w, 320);
    const auto g = open_written(w, "tok-bpe.gguf");
    return Tokenizer::from_gguf(*g);
}

}  // namespace

TEST_CASE("tokenizer: byte-level BPE merges, special tokens and round trips") {
    const Tokenizer tk = tiny_bpe();
    CHECK(tk.kind() == Tokenizer::Kind::Bpe);
    CHECK_EQ(tk.size(), 320);
    CHECK(!tk.add_bos());
    CHECK(tk.is_eog(284));  // eos <|im_end|>
    CHECK(tk.is_eog(282));  // <|endoftext|> by text
    CHECK(!tk.is_eog(97));

    CHECK(tk.encode("a b", false) == std::vector<int32_t>({97, 257}));  // "a", "Ġb"
    CHECK(tk.encode("<|im_start|>x<|im_end|>", false) == std::vector<int32_t>({283, 120, 284}));
    const std::vector<int32_t> literal = tk.encode("<|im_end|>", false, /*parse_special=*/false);
    CHECK(literal.size() > 1);
    CHECK(tk.encode("q", true) == std::vector<int32_t>({282, 113}));  // explicit BOS request

    for (const std::string text : {"hello world", "  spaced\tout\n\nlines ", "h\xC3\xA9llo \xF0\x9F\x9A\x80 \xE6\x97\xA5\xE6\x9C\xAC",
                                   "x\r\ny", "numbers 1234 and 5.67"}) {
        const std::vector<int32_t> ids = tk.encode(text, false);
        CHECK(tk.decode(ids) == text);
    }
    CHECK(tk.decode_token(283).empty());  // control tokens render as nothing
    CHECK(tk.decode_token(300).empty());  // unused padding
}

TEST_CASE("tokenizer: BPE merges never cross pre-tokenizer word boundaries") {
    GgufWriter w;
    std::vector<std::string> tokens;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const uint32_t cp = printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        tokens.push_back(s);
    }
    tokens.push_back("a\xC4\xA0");  // 256: "aĠ" — would only form across a word boundary
    tokens.push_back("\xC4\xA0" "b");  // 257: "Ġb"
    tokens.push_back("12");         // 258
    w.add_string("tokenizer.ggml.model", "gpt2");
    w.add_string("tokenizer.ggml.pre", "llama-bpe");
    w.add_string_array("tokenizer.ggml.tokens", tokens);
    w.add_string_array("tokenizer.ggml.merges", {"a \xC4\xA0", "\xC4\xA0 b", "1 2"});
    const auto g = open_written(w, "tok-boundary.gguf");
    const Tokenizer tk = Tokenizer::from_gguf(*g);
    CHECK(tk.pre_split() == Tokenizer::PreSplit::Llama3);
    CHECK(tk.encode("a b", false) == std::vector<int32_t>({97, 257}));
    // Llama 3 groups up to three digits, so "1234" splits as "123" + "4".
    CHECK(tk.encode("1234", false) == std::vector<int32_t>({258, 51, 52}));
}

TEST_CASE("tokenizer: SentencePiece scores, space prefix and byte fallback") {
    std::vector<std::string> tokens = {"<unk>", "<s>", "</s>"};
    std::vector<int32_t> types = {2, 3, 3};
    std::vector<float> scores = {0, 0, 0};
    char name[8];
    for (int b = 0; b < 256; ++b) {
        std::snprintf(name, sizeof(name), "<0x%02X>", b);
        tokens.push_back(name);
        types.push_back(6);
        scores.push_back(0);
    }
    const auto add = [&](const std::string& t, float score) {
        tokens.push_back(t);
        types.push_back(1);
        scores.push_back(score);
        return static_cast<int32_t>(tokens.size() - 1);
    };
    const std::string sp = "\xE2\x96\x81";  // ▁
    add(sp, -1);
    for (const char* c : {"h", "e", "l", "o", "w", "r", "d"}) add(c, -2);
    add(sp + "h", -3);
    add("ll", -3);
    add("he", -5);
    add(sp + "he", -4);
    add(sp + "hell", -6);
    const int32_t hello = add(sp + "hello", -7);
    add("or", -3);
    add(sp + "w", -3);
    add(sp + "wor", -5);
    const int32_t world = add(sp + "world", -6);
    add("ld", -4);

    GgufWriter w;
    w.add_string("tokenizer.ggml.model", "llama");
    w.add_string_array("tokenizer.ggml.tokens", tokens);
    w.add_f32_array("tokenizer.ggml.scores", scores);
    w.add_i32_array("tokenizer.ggml.token_type", types);
    w.add_u32("tokenizer.ggml.bos_token_id", 1);
    w.add_u32("tokenizer.ggml.eos_token_id", 2);
    const auto g = open_written(w, "tok-spm.gguf");
    const Tokenizer tk = Tokenizer::from_gguf(*g);
    CHECK(tk.kind() == Tokenizer::Kind::Spm);
    CHECK(tk.add_bos());

    const std::vector<int32_t> ids = tk.encode("hello world", true);
    CHECK(ids == std::vector<int32_t>({1, hello, world}));
    CHECK(tk.decode({hello, world}) == " hello world");

    // "ü" is not in the vocabulary: SentencePiece falls back to its UTF-8 bytes.
    const std::vector<int32_t> fb = tk.encode("\xC3\xBC", false);
    CHECK(fb.size() == 3);  // "▁" + <0xC3> + <0xBC>
    CHECK(tk.decode(fb) == " \xC3\xBC");
    CHECK(tk.text(static_cast<int32_t>(fb[1])) == "<0xC3>");

    // Special tokens split the text and suppress the space prefix of what follows? No:
    // SentencePiece prefixes a space after every special token, as llama.cpp does.
    const std::vector<int32_t> with_special = tk.encode("</s>hello", false);
    CHECK(with_special == std::vector<int32_t>({2, hello}));
    CHECK(tk.is_eog(2));
}

TEST_CASE("tokenizer: Utf8Stream only releases complete characters") {
    Utf8Stream s;
    CHECK(s.push("ab\xF0\x9F").size() == 2);
    CHECK(s.push("\x9A") .empty());
    CHECK(s.push("\x80!") == "\xF0\x9F\x9A\x80!");
    CHECK(s.push("\xE6\x97").empty());
    CHECK(s.flush() == "\xE6\x97");
    CHECK(s.push("\xC3").empty());
    CHECK(s.push("\xA9") == "\xC3\xA9");
}

TEST_CASE("memory: budget parses /proc/meminfo and refuses oversized KV caches") {
    CHECK_EQ(*parse_meminfo_available("MemTotal:  16000000 kB\nMemFree: 1 kB\nMemAvailable:   8388608 kB\n"),
             uint64_t{8} << 30);
    CHECK(!parse_meminfo_available("MemTotal: 1 kB\n"));
    CHECK(!parse_meminfo_available("MemAvailable: lots kB\n"));

    MemoryPlan plan;
    plan.backend = "test";
    plan.n_ctx = 4096;
    plan.weights = uint64_t{2} << 30;
    plan.kv_cache = uint64_t{448} << 20;  // Llama-3.2-3B at 4096 positions
    plan.scratch = uint64_t{200} << 20;
    check_memory_plan(plan, uint64_t{8} << 30);  // fits

    plan.n_ctx = 131072;  // the trained context: ~14 GiB of fp16 KV cache
    plan.kv_cache = uint64_t{14} << 30;
    bool refused = false;
    try {
        check_memory_plan(plan, uint64_t{12} << 30);
    } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("--ctx") != std::string::npos;
    }
    CHECK(refused);

    // Unavailable memory reading must fail closed when required (Linux/Android)
    // and only skip when explicitly exempted (macOS).
    bool refused_unknown = false;
    try {
        check_memory_budget(plan, std::nullopt, true);
    } catch (const std::runtime_error& e) {
        refused_unknown = std::string(e.what()).find("/proc/meminfo") != std::string::npos;
    }
    CHECK(refused_unknown);
    check_memory_budget(plan, std::nullopt, false);
}

// llama.cpp's tokenizer vectors (models/ggml-vocab-*.gguf with .inp/.out), run when
// FENRIR_LLAMA_CPP_VOCAB_DIR points at a llama.cpp `models` directory.
TEST_CASE("tokenizer: matches llama.cpp reference vectors (optional)") {
    const char* dir = std::getenv("FENRIR_LLAMA_CPP_VOCAB_DIR");
    if (dir == nullptr || *dir == '\0') {
        std::printf("    skipped: set FENRIR_LLAMA_CPP_VOCAB_DIR=/path/to/llama.cpp/models\n");
        return;
    }
    const auto slurp = [](const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    for (const char* vocab : {"llama-spm", "llama-bpe", "qwen2", "gpt-2", "starcoder", "refact", "mpt", "command-r"}) {
        const std::string base = std::string(dir) + "/ggml-vocab-" + vocab + ".gguf";
        const std::string inp = slurp(base + ".inp");
        const std::string out = slurp(base + ".out");
        if (inp.empty() || out.empty()) {
            fail(__FILE__, __LINE__, "missing test vectors for " + base);
            continue;
        }
        const auto g = GgufFile::open(base);
        const Tokenizer tk = Tokenizer::from_gguf(*g);
        const std::string sep = "\n__ggml_vocab_test__\n";
        std::vector<std::string> inputs;
        for (size_t p = 0;;) {
            const size_t q = inp.find(sep, p);
            if (q == std::string::npos) break;
            inputs.push_back(inp.substr(p, q - p));
            p = q + sep.size();
        }
        std::stringstream lines(out);
        std::string want;
        int checked = 0;
        for (const std::string& text : inputs) {
            if (!std::getline(lines, want)) break;
            std::string got;
            for (const int32_t id : tk.encode(text, false, false)) got += " " + std::to_string(id);
            if (got != want) fail(__FILE__, __LINE__, std::string(vocab) + ": [" + text + "] want" + want + " got" + got);
            ++checked;
        }
        std::printf("    %-10s %d vectors\n", vocab, checked);
    }
}

int main() { return run_all(); }
