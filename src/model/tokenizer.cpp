#include "model/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <queue>
#include <stdexcept>

#include "common/log.hpp"
#include "model/gguf.hpp"
#include "model/unicode.hpp"

namespace fenrir {
namespace {

constexpr std::string_view kSpmSpace = "\xE2\x96\x81";  // U+2581, SentencePiece's visible space

// GPT-2 byte-level alphabet: every byte maps to a printable code point.
struct ByteAlphabet {
    std::array<std::string, 256> byte_to_utf8;
    std::array<int16_t, 512> cp_to_byte;

    ByteAlphabet() {
        cp_to_byte.fill(-1);
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const uint32_t cp = printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
            unicode::append_utf8(byte_to_utf8[static_cast<size_t>(b)], cp);
            cp_to_byte[cp] = static_cast<int16_t>(b);
        }
    }
};

const ByteAlphabet& byte_alphabet() {
    static const ByteAlphabet alphabet;
    return alphabet;
}

// Character classes for the pre-tokenizer state machines; kNone marks
// positions outside the current segment.
enum : uint8_t { kLetter = 0, kNumber = 1, kSpace = 2, kOther = 3, kNone = 4 };

// Letter-case sets of the GPT-4o word rules.
enum : uint8_t {
    kCaseUpper = 1,  // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    kCaseLower = 2,  // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
};

struct CodepointText {
    std::vector<uint32_t> cps;
    std::vector<uint8_t> classes;
    std::vector<uint8_t> cases;   // kCaseUpper | kCaseLower bits (with_cases only)
    std::vector<size_t> offsets;  // byte offset of each code point, plus the total length

    // `marks_are_letters`: classify \p{M} as a letter, which turns the Qwen2
    // rules into the Qwen 3.5 ones ([\p{L}\p{M}]+ runs, marks never punctuation).
    // `with_cases`: also fill `cases` for the GPT-4o rules.
    CodepointText(std::string_view text, bool marks_are_letters, bool with_cases) {
        cps.reserve(text.size());
        offsets.reserve(text.size() + 1);
        if (with_cases) cases.reserve(text.size());
        for (size_t pos = 0; pos < text.size();) {
            offsets.push_back(pos);
            const uint32_t cp = unicode::decode_utf8(text, pos);
            cps.push_back(cp);
            uint8_t cl = static_cast<uint8_t>(unicode::classify(cp));
            const bool mark = cl == kOther && unicode::is_mark(cp);
            if (with_cases) {
                uint8_t c = 0;
                if (mark) {
                    c = kCaseUpper | kCaseLower;
                } else if (cl == kLetter) {
                    // Lu/Lt are upper only, Ll lower only, Lm/Lo both.
                    if (unicode::is_lowercase(cp)) {
                        c = kCaseLower;
                    } else if (unicode::is_uppercase(cp)) {
                        c = kCaseUpper;
                    } else {
                        c = kCaseUpper | kCaseLower;
                    }
                }
                cases.push_back(c);
            }
            if (marks_are_letters && mark) cl = kLetter;
            classes.push_back(cl);
        }
        offsets.push_back(text.size());
    }
    size_t size() const { return cps.size(); }
};

// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void split_gpt2(const CodepointText& t, size_t begin, size_t end, std::vector<size_t>& ends) {
    auto cls = [&](size_t i) -> uint8_t { return i < end ? t.classes[i] : kNone; };
    size_t pos = begin;
    while (pos < end) {
        const uint32_t c = t.cps[pos];
        if (c == '\'' && pos + 1 < end) {
            const uint32_t n1 = t.cps[pos + 1];
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                pos += 2;
                ends.push_back(pos);
                continue;
            }
            if (pos + 2 < end) {
                const uint32_t n2 = t.cps[pos + 2];
                if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                    pos += 3;
                    ends.push_back(pos);
                    continue;
                }
            }
        }
        const uint8_t c2 = c == ' ' ? cls(pos + 1) : cls(pos);
        if (c2 == kLetter || c2 == kNumber || c2 == kOther) {
            if (c == ' ') ++pos;
            while (cls(pos) == c2) ++pos;
            ends.push_back(pos);
            continue;
        }
        size_t n_space = 0;
        while (cls(pos + n_space) == kSpace) ++n_space;
        if (n_space > 1 && pos + n_space < end) {  // \s+(?!\S)
            pos += n_space - 1;
            ends.push_back(pos);
            continue;
        }
        if (n_space > 0) {
            pos += n_space;
            ends.push_back(pos);
            continue;
        }
        ends.push_back(++pos);
    }
}

// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max_digits}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
void split_llama3(const CodepointText& t, size_t begin, size_t end, size_t max_digits, std::vector<size_t>& ends) {
    auto cls = [&](size_t i) -> uint8_t { return i < end ? t.classes[i] : kNone; };
    auto cp = [&](size_t i) -> uint32_t { return i < end ? t.cps[i] : 0xFFFFFFFFu; };
    auto lower = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
    size_t pos = begin;
    while (pos < end) {
        const uint32_t c = t.cps[pos];
        const uint8_t cl = t.classes[pos];
        if (c == '\'' && pos + 1 < end) {
            const uint32_t n1 = lower(t.cps[pos + 1]);
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                pos += 2;
                ends.push_back(pos);
                continue;
            }
            if (pos + 2 < end) {
                const uint32_t n2 = lower(t.cps[pos + 2]);
                if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                    pos += 3;
                    ends.push_back(pos);
                    continue;
                }
            }
        }
        if (!(c == '\r' || c == '\n' || cl == kNumber) && (cl == kLetter || cls(pos + 1) == kLetter)) {
            ++pos;
            while (cls(pos) == kLetter) ++pos;
            ends.push_back(pos);
            continue;
        }
        if (cl == kNumber) {
            size_t first = pos;
            while (cls(pos) == kNumber) {
                if (++pos - first >= max_digits) {
                    ends.push_back(pos);
                    first = pos;
                }
            }
            if (pos > first) ends.push_back(pos);
            continue;
        }
        const uint8_t c2 = c == ' ' ? cls(pos + 1) : cl;
        if (c2 == kOther || c2 == kNone) {
            if (c == ' ') ++pos;
            while (cls(pos) == kOther) ++pos;
            while (cp(pos) == '\r' || cp(pos) == '\n') ++pos;
            ends.push_back(pos);
            continue;
        }
        size_t n_space = 0;
        size_t last_newline_end = 0;
        while (cls(pos + n_space) == kSpace) {
            const uint32_t w = t.cps[pos + n_space];
            if (w == '\r' || w == '\n') last_newline_end = pos + n_space + 1;
            ++n_space;
        }
        if (last_newline_end > 0) {  // \s*[\r\n]+
            pos = last_newline_end;
            ends.push_back(pos);
            continue;
        }
        if (n_space > 1 && pos + n_space < end) {  // \s+(?!\S)
            pos += n_space - 1;
            ends.push_back(pos);
            continue;
        }
        if (n_space > 0) {
            pos += n_space;
            ends.push_back(pos);
            continue;
        }
        ends.push_back(++pos);
    }
}

// GPT-4o (o200k), applied as an ordered alternation at each position:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
void split_gpt4o(const CodepointText& t, size_t begin, size_t end, std::vector<size_t>& ends) {
    constexpr size_t kNoMatch = static_cast<size_t>(-1);
    auto cls = [&](size_t i) -> uint8_t { return i < end ? t.classes[i] : kNone; };
    auto cp = [&](size_t i) -> uint32_t { return i < end ? t.cps[i] : 0xFFFFFFFFu; };
    auto upper = [&](size_t i) { return i < end && (t.cases[i] & kCaseUpper) != 0; };
    auto lower = [&](size_t i) { return i < end && (t.cases[i] & kCaseLower) != 0; };
    auto lower_ascii = [&](size_t i) -> uint32_t {
        const uint32_t c = cp(i);
        return (c >= 'A' && c <= 'Z') ? c + 32 : c;
    };
    // (?i:'s|'t|'re|'ve|'m|'ll|'d) at i: its length, or 0.
    auto contraction = [&](size_t i) -> size_t {
        if (cp(i) != '\'') return 0;
        const uint32_t a = lower_ascii(i + 1);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        const uint32_t b = lower_ascii(i + 2);
        return (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') ? 3 : 0;
    };
    // Upper*Lower+ from p with the regex's backtracking: the longest upper run
    // when a lower letter follows it, else the run cut after its last
    // caseless (upper and lower) character.
    auto upper_then_lower = [&](size_t p) -> size_t {
        size_t a = p;
        while (upper(a)) ++a;
        if (lower(a)) {
            while (lower(a)) ++a;
            return a;
        }
        for (size_t j = a; j > p; --j) {
            if (lower(j - 1)) return j;
        }
        return kNoMatch;
    };
    // Upper+Lower* from p.
    auto upper_run = [&](size_t p) -> size_t {
        size_t a = p;
        while (upper(a)) ++a;
        if (a == p) return kNoMatch;
        while (lower(a)) ++a;
        return a;
    };
    size_t pos = begin;
    while (pos < end) {
        const uint32_t c = t.cps[pos];
        const uint8_t cl = t.classes[pos];
        const bool prefix = c != '\r' && c != '\n' && cl != kLetter && cl != kNumber;
        size_t e = prefix ? upper_then_lower(pos + 1) : kNoMatch;
        if (e == kNoMatch) e = upper_then_lower(pos);
        if (e == kNoMatch && prefix) e = upper_run(pos + 1);
        if (e == kNoMatch) e = upper_run(pos);
        if (e != kNoMatch) {
            pos = e + contraction(e);
            ends.push_back(pos);
            continue;
        }
        if (cl == kNumber) {
            const size_t first = pos;
            while (cls(pos) == kNumber && pos - first < 3) ++pos;
            ends.push_back(pos);
            continue;
        }
        size_t o = kNoMatch;
        if (c == ' ' && cls(pos + 1) == kOther) {
            o = pos + 1;
        } else if (cl == kOther) {
            o = pos;
        }
        if (o != kNoMatch) {
            while (cls(o) == kOther) ++o;
            while (cp(o) == '\r' || cp(o) == '\n' || cp(o) == '/') ++o;
            pos = o;
            ends.push_back(pos);
            continue;
        }
        size_t n_space = 0;
        size_t last_newline_end = 0;
        while (cls(pos + n_space) == kSpace) {
            const uint32_t w = t.cps[pos + n_space];
            if (w == '\r' || w == '\n') last_newline_end = pos + n_space + 1;
            ++n_space;
        }
        if (last_newline_end > 0) {  // \s*[\r\n]+
            pos = last_newline_end;
        } else if (n_space > 1 && pos + n_space < end) {  // \s+(?!\S)
            pos += n_space - 1;
        } else if (n_space > 0) {  // \s+
            pos += n_space;
        } else {
            ++pos;
        }
        ends.push_back(pos);
    }
}

uint64_t merge_key(int32_t left, int32_t right) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) | static_cast<uint32_t>(right);
}

bool is_eog_text(std::string_view s) {
    static constexpr std::string_view kEogTexts[] = {
        "<|eot_id|>", "<|im_end|>", "<|end|>",   "<end_of_turn>", "<|endoftext|>", "<|eom_id|>",
        "<EOT>",      "_<EOT>",     "<|end_of_text|>", "<end_of_utterance>",
    };
    return std::find(std::begin(kEogTexts), std::end(kEogTexts), s) != std::end(kEogTexts);
}

}  // namespace

Tokenizer Tokenizer::from_gguf(const GgufFile& gguf) {
    Tokenizer tk;
    const auto model = gguf.get_string("tokenizer.ggml.model");
    if (!model) throw std::runtime_error("model has no tokenizer (tokenizer.ggml.model is missing)");
    if (*model == "llama") {
        tk.kind_ = Kind::Spm;
        tk.add_bos_ = true;
        tk.add_space_prefix_ = true;
        tk.bos_ = 1;
        tk.eos_ = 2;
        tk.unk_ = 0;
    } else if (*model == "gpt2") {
        tk.kind_ = Kind::Bpe;
    } else {
        throw std::runtime_error("unsupported tokenizer model '" + std::string(*model) + "' (supported: llama, gpt2)");
    }

    const std::vector<std::string_view> tokens = gguf.get_string_array("tokenizer.ggml.tokens");
    if (tokens.empty()) throw std::runtime_error("tokenizer.ggml.tokens is missing or empty");
    tk.texts_.assign(tokens.begin(), tokens.end());
    const size_t n = tk.texts_.size();

    tk.scores_ = gguf.get_float_array("tokenizer.ggml.scores");
    if (tk.scores_.size() != n) tk.scores_.assign(n, 0.0f);
    const std::vector<int32_t> types = gguf.get_int_array("tokenizer.ggml.token_type");
    tk.types_.assign(n, TokenType::Normal);
    if (types.size() == n) {
        for (size_t i = 0; i < n; ++i) {
            const int32_t t = types[i];
            tk.types_[i] = (t >= 1 && t <= 6) ? static_cast<TokenType>(t) : TokenType::Normal;
        }
    }

    if (tk.kind_ == Kind::Bpe) {
        const std::string_view pre = gguf.get_string("tokenizer.ggml.pre").value_or("default");
        if (pre == "llama3" || pre == "llama-v3" || pre == "llama-bpe" || pre == "falcon3" || pre == "pixtral") {
            tk.pre_split_ = PreSplit::Llama3;
            tk.ignore_merges_ = true;
            tk.add_bos_ = true;
        } else if (pre == "smaug-bpe" || pre == "dbrx") {
            tk.pre_split_ = PreSplit::Llama3;
        } else if (pre == "qwen2" || pre == "deepseek-r1-qwen" || pre == "megrez") {
            tk.pre_split_ = PreSplit::Qwen2;
        } else if (pre == "gpt-4o" || pre == "llama4" || pre == "kanana2" || pre == "talkie") {
            tk.pre_split_ = PreSplit::Gpt4o;
        } else if (pre == "inkling2") {  // Muse Glimmer: GPT-4o splitting, whole-word vocabulary hits skip merges
            tk.pre_split_ = PreSplit::Gpt4o;
            tk.ignore_merges_ = true;
        } else if (pre == "smollm" || pre == "starcoder" || pre == "refact" || pre == "command-r" ||
                   pre == "codeshell" || pre == "exaone" || pre == "minerva") {
            tk.pre_split_ = PreSplit::DigitsGpt2;
        } else {
            tk.pre_split_ = PreSplit::Gpt2;
            if (pre != "gpt2" && pre != "gpt-2" && pre != "mpt" && pre != "olmo" && pre != "jais" && pre != "default") {
                log::warn("unknown pre-tokenizer '%.*s'; using GPT-2 splitting", static_cast<int>(pre.size()),
                          pre.data());
            }
        }
    }

    if (const auto v = gguf.get_int("tokenizer.ggml.bos_token_id")) tk.bos_ = static_cast<int32_t>(*v);
    if (const auto v = gguf.get_int("tokenizer.ggml.eos_token_id")) tk.eos_ = static_cast<int32_t>(*v);
    if (const auto v = gguf.get_int("tokenizer.ggml.unknown_token_id")) tk.unk_ = static_cast<int32_t>(*v);
    if (const auto v = gguf.get_bool("tokenizer.ggml.add_bos_token")) tk.add_bos_ = *v;
    if (const auto v = gguf.get_bool("tokenizer.ggml.add_space_prefix")) tk.add_space_prefix_ = *v;
    const auto valid = [n](int32_t id) { return id >= 0 && static_cast<size_t>(id) < n; };
    if (!valid(tk.bos_)) tk.bos_ = -1;
    if (!valid(tk.eos_)) tk.eos_ = -1;
    if (!valid(tk.unk_)) tk.unk_ = -1;
    if (tk.add_bos_ && tk.bos_ < 0) tk.add_bos_ = false;

    tk.finalize();

    std::vector<int32_t> eog;
    for (const char* key : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
        if (const auto v = gguf.get_int(key)) eog.push_back(static_cast<int32_t>(*v));
    }
    tk.mark_eog(eog);

    if (tk.kind_ == Kind::Bpe) {
        const std::vector<std::string_view> merges = gguf.get_string_array("tokenizer.ggml.merges");
        if (merges.empty()) throw std::runtime_error("BPE tokenizer has no tokenizer.ggml.merges");
        tk.set_merges(merges);
    }
    return tk;
}

Tokenizer Tokenizer::from_bpe(std::vector<std::string> tokens, std::vector<TokenType> types,
                              const std::vector<std::string_view>& merges, PreSplit pre_split, int32_t bos, int32_t eos,
                              bool add_bos) {
    if (tokens.empty()) throw std::runtime_error("BPE vocabulary is empty");
    if (types.size() != tokens.size()) throw std::runtime_error("BPE vocabulary: token and type counts differ");
    if (merges.empty()) throw std::runtime_error("BPE vocabulary has no merges");
    Tokenizer tk;
    tk.kind_ = Kind::Bpe;
    tk.pre_split_ = pre_split;
    tk.texts_ = std::move(tokens);
    tk.types_ = std::move(types);
    tk.scores_.assign(tk.texts_.size(), 0.0f);
    const auto valid = [&tk](int32_t id) { return id >= 0 && static_cast<size_t>(id) < tk.texts_.size(); };
    tk.bos_ = valid(bos) ? bos : -1;
    tk.eos_ = valid(eos) ? eos : -1;
    tk.add_bos_ = add_bos && tk.bos_ >= 0;
    tk.finalize();
    tk.mark_eog({});
    tk.set_merges(merges);
    return tk;
}

void Tokenizer::mark_eog(const std::vector<int32_t>& extra) {
    const size_t n = texts_.size();
    eog_.assign(n, 0);
    for (const int32_t id : extra) {
        if (id >= 0 && static_cast<size_t>(id) < n) eog_[static_cast<size_t>(id)] = 1;
    }
    if (eos_ >= 0) eog_[static_cast<size_t>(eos_)] = 1;
    for (size_t i = 0; i < n; ++i) {
        if (is_eog_text(texts_[i])) eog_[i] = 1;
    }
}

void Tokenizer::set_merges(const std::vector<std::string_view>& merges) {
    merges_.clear();
    merges_.reserve(merges.size());
    std::string joined;
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string_view m = merges[rank];
        const size_t sp = m.find(' ', 1);
        if (sp == std::string_view::npos) continue;
        const auto left = find(m.substr(0, sp));
        const auto right = find(m.substr(sp + 1));
        joined.assign(m.substr(0, sp)).append(m.substr(sp + 1));
        const auto result = find(joined);
        if (!left || !right || !result) continue;
        merges_.emplace(merge_key(*left, *right), MergeResult{static_cast<int32_t>(rank), *result});
    }
}

void Tokenizer::finalize() {
    to_id_.clear();
    to_id_.reserve(texts_.size());
    for (size_t i = 0; i < texts_.size(); ++i) to_id_.emplace(texts_[i], static_cast<int32_t>(i));

    for (auto& v : specials_by_byte_) v.clear();
    for (size_t i = 0; i < texts_.size(); ++i) {
        const TokenType t = types_[i];
        if (texts_[i].empty()) continue;
        if (t == TokenType::Control || t == TokenType::UserDefined || t == TokenType::Unknown) {
            specials_by_byte_[static_cast<uint8_t>(texts_[i][0])].push_back(static_cast<int32_t>(i));
        }
    }
    for (auto& v : specials_by_byte_) {
        std::stable_sort(v.begin(), v.end(), [this](int32_t a, int32_t b) {
            return texts_[static_cast<size_t>(a)].size() > texts_[static_cast<size_t>(b)].size();
        });
    }

    byte_tokens_.fill(-1);
    char name[8];
    for (int b = 0; b < 256; ++b) {
        std::snprintf(name, sizeof(name), "<0x%02X>", b);
        if (const auto id = find(name)) byte_tokens_[static_cast<size_t>(b)] = *id;
    }
}

bool Tokenizer::is_eog(int32_t id) const {
    return id >= 0 && static_cast<size_t>(id) < eog_.size() && eog_[static_cast<size_t>(id)] != 0;
}

std::optional<int32_t> Tokenizer::find(std::string_view text) const {
    const auto it = to_id_.find(text);
    if (it == to_id_.end()) return std::nullopt;
    return it->second;
}

std::vector<Tokenizer::Fragment> Tokenizer::partition(std::string_view text, bool parse_special) const {
    std::vector<Fragment> frags;
    size_t start = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        int32_t hit = -1;
        for (const int32_t id : specials_by_byte_[static_cast<uint8_t>(text[pos])]) {
            if (!parse_special && types_[static_cast<size_t>(id)] != TokenType::UserDefined) continue;
            const std::string& s = texts_[static_cast<size_t>(id)];
            if (text.compare(pos, s.size(), s) == 0) {
                hit = id;
                break;
            }
        }
        if (hit < 0) {
            ++pos;
            continue;
        }
        if (pos > start) frags.push_back({text.substr(start, pos - start), -1});
        frags.push_back({{}, hit});
        pos += texts_[static_cast<size_t>(hit)].size();
        start = pos;
    }
    if (start < text.size()) frags.push_back({text.substr(start), -1});
    return frags;
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_bos && bos_ >= 0) out.push_back(bos_);
    bool prev_special = true;  // SPM prefixes a space at the start and after special tokens
    std::string spm_text;
    for (const Fragment& f : partition(text, parse_special)) {
        if (f.token >= 0) {
            out.push_back(f.token);
            prev_special = true;
            continue;
        }
        if (kind_ == Kind::Spm) {
            spm_text.clear();
            if (add_space_prefix_ && prev_special) spm_text.push_back(' ');
            spm_text.append(f.text);
            encode_spm(spm_text, out);
            prev_special = false;
        } else {
            encode_bpe(f.text, out);
        }
    }
    return out;
}

void Tokenizer::encode_spm(std::string_view raw, std::vector<int32_t>& out) const {
    std::string text;
    text.reserve(raw.size() + raw.size() / 2);
    for (const char c : raw) {
        if (c == ' ') {
            text.append(kSpmSpace);
        } else {
            text.push_back(c);
        }
    }

    struct Symbol {
        size_t offset;
        size_t length;
        int prev;
        int next;
    };
    std::vector<Symbol> syms;
    for (size_t pos = 0; pos < text.size();) {
        const size_t len = std::min(unicode::utf8_sequence_length(static_cast<uint8_t>(text[pos])), text.size() - pos);
        const int idx = static_cast<int>(syms.size());
        syms.push_back({pos, len, idx - 1, idx + 1});
        pos += len;
    }
    if (syms.empty()) return;
    syms.back().next = -1;

    struct Bigram {
        int left;
        int right;
        float score;
        size_t size;
    };
    const auto worse = [](const Bigram& a, const Bigram& b) {
        return a.score < b.score || (a.score == b.score && a.left > b.left);
    };
    std::priority_queue<Bigram, std::vector<Bigram>, decltype(worse)> queue(worse);
    const auto try_add = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const std::string_view piece(text.data() + syms[static_cast<size_t>(left)].offset,
                                     syms[static_cast<size_t>(left)].length + syms[static_cast<size_t>(right)].length);
        const auto id = find(piece);
        if (!id) return;
        queue.push({left, right, scores_[static_cast<size_t>(*id)], piece.size()});
    };
    for (int i = 1; i < static_cast<int>(syms.size()); ++i) try_add(i - 1, i);

    while (!queue.empty()) {
        const Bigram b = queue.top();
        queue.pop();
        Symbol& l = syms[static_cast<size_t>(b.left)];
        Symbol& r = syms[static_cast<size_t>(b.right)];
        if (l.length == 0 || r.length == 0 || l.length + r.length != b.size) continue;  // stale
        l.length += r.length;
        r.length = 0;
        l.next = r.next;
        if (r.next >= 0) syms[static_cast<size_t>(r.next)].prev = b.left;
        try_add(l.prev, b.left);
        try_add(b.left, l.next);
    }

    for (int i = 0; i != -1; i = syms[static_cast<size_t>(i)].next) {
        const Symbol& s = syms[static_cast<size_t>(i)];
        const std::string_view piece(text.data() + s.offset, s.length);
        if (const auto id = find(piece)) {
            out.push_back(*id);
            continue;
        }
        for (const char c : piece) {  // byte fallback
            const int32_t bt = byte_tokens_[static_cast<uint8_t>(c)];
            if (bt >= 0) {
                out.push_back(bt);
            } else if (unk_ >= 0) {
                out.push_back(unk_);
            }
        }
    }
}

void Tokenizer::encode_bpe(std::string_view text, std::vector<int32_t>& out) const {
    const CodepointText cpt(text, pre_split_ == PreSplit::Qwen35, pre_split_ == PreSplit::Gpt4o);
    const size_t n = cpt.size();
    std::vector<size_t> ends;
    ends.reserve(n / 3 + 1);
    switch (pre_split_) {
        case PreSplit::Gpt2:
            split_gpt2(cpt, 0, n, ends);
            break;
        case PreSplit::DigitsGpt2: {
            size_t seg = 0;
            for (size_t i = 0; i < n; ++i) {
                if (cpt.classes[i] != kNumber) continue;
                if (i > seg) split_gpt2(cpt, seg, i, ends);
                ends.push_back(i + 1);
                seg = i + 1;
            }
            if (seg < n) split_gpt2(cpt, seg, n, ends);
            break;
        }
        case PreSplit::Llama3:
            split_llama3(cpt, 0, n, 3, ends);
            break;
        case PreSplit::Qwen2:
        case PreSplit::Qwen35:
            split_llama3(cpt, 0, n, 1, ends);
            break;
        case PreSplit::Gpt4o:
            split_gpt4o(cpt, 0, n, ends);
            break;
    }
    size_t prev = 0;
    for (const size_t e : ends) {
        if (e <= prev) continue;
        const size_t b0 = cpt.offsets[prev];
        encode_bpe_word(text.substr(b0, cpt.offsets[e] - b0), out);
        prev = e;
    }
}

void Tokenizer::encode_bpe_word(std::string_view word, std::vector<int32_t>& out) const {
    const ByteAlphabet& alphabet = byte_alphabet();
    std::string enc;
    enc.reserve(word.size() * 2);
    for (const char c : word) enc.append(alphabet.byte_to_utf8[static_cast<uint8_t>(c)]);
    if (ignore_merges_) {
        if (const auto id = find(enc)) {
            out.push_back(*id);
            return;
        }
    }

    struct Symbol {
        int32_t token;  // -1: character missing from the vocabulary
        int prev;
        int next;
    };
    std::vector<Symbol> syms;
    syms.reserve(enc.size());
    for (size_t pos = 0; pos < enc.size();) {
        const size_t len = std::min(unicode::utf8_sequence_length(static_cast<uint8_t>(enc[pos])), enc.size() - pos);
        const auto id = find(std::string_view(enc).substr(pos, len));
        const int idx = static_cast<int>(syms.size());
        syms.push_back({id ? *id : -1, idx - 1, idx + 1});
        pos += len;
    }
    if (syms.empty()) return;
    syms.back().next = -1;

    struct Bigram {
        int32_t rank;
        int left;
        int right;
        int32_t left_token;
        int32_t right_token;
        int32_t result;
    };
    const auto worse = [](const Bigram& a, const Bigram& b) {
        return a.rank > b.rank || (a.rank == b.rank && a.left > b.left);
    };
    std::priority_queue<Bigram, std::vector<Bigram>, decltype(worse)> queue(worse);
    const auto try_add = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const int32_t a = syms[static_cast<size_t>(left)].token;
        const int32_t b = syms[static_cast<size_t>(right)].token;
        if (a < 0 || b < 0) return;
        const auto it = merges_.find(merge_key(a, b));
        if (it == merges_.end()) return;
        queue.push({it->second.rank, left, right, a, b, it->second.token});
    };
    for (int i = 1; i < static_cast<int>(syms.size()); ++i) try_add(i - 1, i);

    while (!queue.empty()) {
        const Bigram b = queue.top();
        queue.pop();
        Symbol& l = syms[static_cast<size_t>(b.left)];
        Symbol& r = syms[static_cast<size_t>(b.right)];
        if (l.token != b.left_token || r.token != b.right_token || l.next != b.right) continue;  // stale
        l.token = b.result;
        r.token = -2;  // merged away
        l.next = r.next;
        if (r.next >= 0) syms[static_cast<size_t>(r.next)].prev = b.left;
        try_add(l.prev, b.left);
        try_add(b.left, l.next);
    }

    for (int i = 0; i != -1; i = syms[static_cast<size_t>(i)].next) {
        const int32_t token = syms[static_cast<size_t>(i)].token;
        if (token >= 0) {
            out.push_back(token);
        } else if (unk_ >= 0) {
            out.push_back(unk_);
        }
    }
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= size()) return {};
    const std::string& text = texts_[static_cast<size_t>(id)];
    switch (types_[static_cast<size_t>(id)]) {
        case TokenType::UserDefined:
            return text;
        case TokenType::Control:
        case TokenType::Unknown:
        case TokenType::Unused:
            return {};
        case TokenType::Byte:
            if (kind_ == Kind::Spm && text.size() == 6 && text.compare(0, 3, "<0x") == 0) {
                return std::string(1, static_cast<char>(std::stoi(text.substr(3, 2), nullptr, 16)));
            }
            return text;
        case TokenType::Undefined:
        case TokenType::Normal:
            break;
    }
    std::string out;
    if (kind_ == Kind::Spm) {
        out.reserve(text.size());
        for (size_t pos = 0; pos < text.size();) {
            if (text.compare(pos, kSpmSpace.size(), kSpmSpace) == 0) {
                out.push_back(' ');
                pos += kSpmSpace.size();
            } else {
                out.push_back(text[pos++]);
            }
        }
        return out;
    }
    const ByteAlphabet& alphabet = byte_alphabet();
    for (size_t pos = 0; pos < text.size();) {
        const size_t start = pos;
        const uint32_t cp = unicode::decode_utf8(text, pos);
        if (cp < alphabet.cp_to_byte.size() && alphabet.cp_to_byte[cp] >= 0) {
            out.push_back(static_cast<char>(alphabet.cp_to_byte[cp]));
        } else {
            out.append(text, start, pos - start);
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (const int32_t id : ids) out += decode_token(id);
    return out;
}

std::string Utf8Stream::push(std::string_view bytes) {
    pending_.append(bytes);
    const size_t keep = unicode::utf8_incomplete_tail(pending_);
    std::string out = pending_.substr(0, pending_.size() - keep);
    pending_.erase(0, pending_.size() - keep);
    return out;
}

std::string Utf8Stream::flush() {
    std::string out;
    out.swap(pending_);
    return out;
}

}  // namespace fenrir
