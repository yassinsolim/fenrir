// SentencePiece-style (`llama`) and byte-level BPE (`gpt2`) tokenizers built
// from the vocabulary stored in a GGUF file.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/string_hash.hpp"

namespace fenrir {

class GgufFile;

// Values of `tokenizer.ggml.token_type`.
enum class TokenType : int32_t {
    Undefined = 0,
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
};

class Tokenizer {
public:
    enum class Kind { Spm, Bpe };
    // Pre-tokenizer splitting rules for BPE vocabularies.
    enum class PreSplit {
        Gpt2,        // 's|'t|...| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
        DigitsGpt2,  // every digit on its own, then Gpt2 (SmolLM, StarCoder)
        Llama3,      // Llama 3: case-insensitive contractions, \p{N}{1,3}
        Qwen2,       // Llama3 rules with single digits
        Qwen35,      // Qwen2 rules with \p{M} marks joined to letters (Qwen 3.5 / Qwen4)
        Gpt4o,       // o200k: words split on letter case, (?i) contraction suffixes, \p{N}{1,3}
    };

    static Tokenizer from_gguf(const GgufFile& gguf);

    // A byte-level BPE vocabulary from plain lists (the tokenizer sections of
    // a .basalt pack): `tokens` in id order with their `types`, and `merges`
    // as "left right" lines in rank order. `bos` / `eos` may be -1.
    static Tokenizer from_bpe(std::vector<std::string> tokens, std::vector<TokenType> types,
                              const std::vector<std::string_view>& merges, PreSplit pre_split, int32_t bos, int32_t eos,
                              bool add_bos);

    Kind kind() const { return kind_; }
    PreSplit pre_split() const { return pre_split_; }
    int32_t size() const { return static_cast<int32_t>(texts_.size()); }
    int32_t bos() const { return bos_; }
    int32_t eos() const { return eos_; }
    bool add_bos() const { return add_bos_; }
    bool is_eog(int32_t id) const;
    std::optional<int32_t> find(std::string_view text) const;
    const std::string& text(int32_t id) const { return texts_[static_cast<size_t>(id)]; }
    TokenType type(int32_t id) const { return types_[static_cast<size_t>(id)]; }

    // Tokenizes `text`. With `parse_special`, control-token texts such as
    // "<|im_start|>" become their single token ids.
    std::vector<int32_t> encode(std::string_view text, bool add_bos, bool parse_special = true) const;

    // Bytes of one token; may be a partial UTF-8 sequence for byte-level
    // vocabularies. Control tokens decode to an empty string.
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

private:
    struct Fragment {
        std::string_view text;  // raw text when token < 0
        int32_t token = -1;
    };
    struct MergeResult {
        int32_t rank;
        int32_t token;
    };

    void finalize();
    // Marks end-of-generation tokens: `extra` ids, EOS and the known end-of-turn texts.
    void mark_eog(const std::vector<int32_t>& extra);
    void set_merges(const std::vector<std::string_view>& merges);
    std::vector<Fragment> partition(std::string_view text, bool parse_special) const;
    void encode_spm(std::string_view text, std::vector<int32_t>& out) const;
    void encode_bpe(std::string_view text, std::vector<int32_t>& out) const;
    void encode_bpe_word(std::string_view word, std::vector<int32_t>& out) const;

    Kind kind_ = Kind::Spm;
    PreSplit pre_split_ = PreSplit::Gpt2;
    bool add_bos_ = false;
    bool add_space_prefix_ = false;
    bool ignore_merges_ = false;
    int32_t bos_ = -1;
    int32_t eos_ = -1;
    int32_t unk_ = -1;

    std::vector<std::string> texts_;
    std::vector<float> scores_;
    std::vector<TokenType> types_;
    std::vector<uint8_t> eog_;
    std::unordered_map<std::string, int32_t, StringHash, std::equal_to<>> to_id_;
    // Control/user-defined tokens matched literally, grouped by first byte, longest first.
    std::array<std::vector<int32_t>, 256> specials_by_byte_{};
    // SPM byte-fallback tokens "<0xXX>".
    std::array<int32_t, 256> byte_tokens_{};
    // BPE merges keyed by (left id << 32 | right id).
    std::unordered_map<uint64_t, MergeResult> merges_;
};

// Accumulates decoded token bytes and releases only complete UTF-8 text.
class Utf8Stream {
public:
    std::string push(std::string_view bytes);
    std::string flush();

private:
    std::string pending_;
};

}  // namespace fenrir
