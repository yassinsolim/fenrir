#include "basalt/bpe_tokenizer.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "basalt/basalt_file.hpp"
#include "model/unicode.hpp"

namespace fenrir::basalt {
namespace {

// A forward-only scanner for the two flat JSON documents of the tokenizer
// sections; vocab.json alone holds 248K entries, so no document tree is built.
class Scan {
public:
    Scan(std::string_view text, const char* what) : s_(text), what_(what) {}

    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    bool eat(char c) {
        ws();
        if (p_ < s_.size() && s_[p_] == c) {
            ++p_;
            return true;
        }
        return false;
    }
    void expect(char c) {
        if (!eat(c)) fail(std::string("expected '") + c + "'");
    }
    bool at_end() {
        ws();
        return p_ == s_.size();
    }

    int64_t integer() {
        ws();
        bool neg = false;
        if (p_ < s_.size() && s_[p_] == '-') {
            neg = true;
            ++p_;
        }
        const size_t start = p_;
        int64_t v = 0;
        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') {
            if (v > (INT64_MAX - 9) / 10) fail("integer out of range");
            v = v * 10 + (s_[p_++] - '0');
        }
        if (p_ == start) fail("expected an integer");
        return neg ? -v : v;
    }

    // A JSON string, unescaped into `out`.
    void string(std::string& out) {
        expect('"');
        out.clear();
        for (;;) {
            if (p_ >= s_.size()) fail("unterminated string");
            const char c = s_[p_++];
            if (c == '"') return;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= s_.size()) fail("unterminated escape");
            const char e = s_[p_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && p_ + 1 < s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                        const size_t save = p_;
                        p_ += 2;
                        const uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo < 0xE000) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            p_ = save;
                        }
                    }
                    unicode::append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }

    [[noreturn]] void fail(const std::string& why) const {
        throw std::runtime_error(std::string(what_) + ": " + why + " at byte " + std::to_string(p_));
    }

private:
    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char h = s_[p_++];
            v <<= 4;
            if (h >= '0' && h <= '9') {
                v |= static_cast<uint32_t>(h - '0');
            } else if (h >= 'a' && h <= 'f') {
                v |= static_cast<uint32_t>(h - 'a' + 10);
            } else if (h >= 'A' && h <= 'F') {
                v |= static_cast<uint32_t>(h - 'A' + 10);
            } else {
                fail("bad \\u escape");
            }
        }
        return v;
    }

    std::string_view s_;
    const char* what_;
    size_t p_ = 0;
};

bool looks_like_control(std::string_view text) {
    return text.size() >= 4 && text.compare(0, 2, "<|") == 0 && text.compare(text.size() - 2, 2, "|>") == 0;
}

}  // namespace

Tokenizer build_tokenizer(std::string_view vocab_json, std::string_view merges_txt, std::string_view token_type_json,
                          int32_t bos, int32_t eos, bool add_bos) {
    std::vector<TokenType> types;
    {
        Scan sc(token_type_json, "tokenizer/token_type.json");
        sc.expect('[');
        if (!sc.eat(']')) {
            do {
                const int64_t t = sc.integer();
                types.push_back(t >= 1 && t <= 6 ? static_cast<TokenType>(t) : TokenType::Normal);
            } while (sc.eat(','));
            sc.expect(']');
        }
        if (!sc.at_end()) sc.fail("trailing data");
    }

    std::vector<std::string> tokens(types.size());
    std::vector<uint8_t> seen(types.size(), 0);
    {
        Scan sc(vocab_json, "tokenizer/vocab.json");
        sc.expect('{');
        std::string key;
        if (!sc.eat('}')) {
            do {
                sc.string(key);
                sc.expect(':');
                const int64_t id = sc.integer();
                if (id < 0 || static_cast<size_t>(id) >= tokens.size()) {
                    sc.fail("token id " + std::to_string(id) + " outside token_type.json's " +
                            std::to_string(tokens.size()) + " entries");
                }
                if (seen[static_cast<size_t>(id)] != 0) sc.fail("token id " + std::to_string(id) + " listed twice");
                seen[static_cast<size_t>(id)] = 1;
                tokens[static_cast<size_t>(id)] = key;
            } while (sc.eat(','));
            sc.expect('}');
        }
        if (!sc.at_end()) sc.fail("trailing data");
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (seen[i] == 0) {
            types[i] = TokenType::Unused;
        } else if (types[i] == TokenType::Control && !looks_like_control(tokens[i])) {
            types[i] = TokenType::UserDefined;
        }
    }

    std::vector<std::string_view> merges;
    merges.reserve(merges_txt.size() / 12);
    size_t pos = 0;
    while (pos < merges_txt.size()) {
        size_t nl = merges_txt.find('\n', pos);
        if (nl == std::string_view::npos) nl = merges_txt.size();
        std::string_view line = merges_txt.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (!line.empty() && line.rfind("#version", 0) != 0) merges.push_back(line);
        pos = nl + 1;
    }
    return Tokenizer::from_bpe(std::move(tokens), std::move(types), merges, Tokenizer::PreSplit::Qwen35, bos, eos,
                               add_bos);
}

Tokenizer load_tokenizer(const BasaltFile& file) {
    const std::string vocab = file.read_section("tokenizer/vocab.json");
    const std::string merges = file.read_section("tokenizer/merges.txt");
    const std::string types = file.read_section("tokenizer/token_type.json");
    const auto kv_int = [&file](const char* key, int64_t fallback) {
        const MetaJson* v = file.kv(key);
        return v != nullptr && v->type == MetaJson::Type::Int ? v->as_i64() : fallback;
    };
    const MetaJson* add_bos = file.kv("tokenizer.ggml.add_bos_token");
    return build_tokenizer(vocab, merges, types, static_cast<int32_t>(kv_int("tokenizer.ggml.bos_token_id", -1)),
                           static_cast<int32_t>(kv_int("tokenizer.ggml.eos_token_id", -1)),
                           add_bos != nullptr && add_bos->type == MetaJson::Type::Bool && add_bos->b);
}

}  // namespace fenrir::basalt
