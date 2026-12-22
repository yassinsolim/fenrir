// UTF-8 helpers and the Unicode character classes used by the pre-tokenizers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace fenrir::unicode {

enum class CharClass : uint8_t {
    Letter,      // \p{L}
    Number,      // \p{N}
    Whitespace,  // \s (Unicode White_Space)
    Other,       // everything else (punctuation, symbols, marks, controls)
};

CharClass classify(uint32_t cp);

// \p{M} (nonspacing, spacing and enclosing marks). classify() reports marks as
// Other; the Qwen 3.5 family pre-tokenizer groups them with letters.
bool is_mark(uint32_t cp);

// \p{Ll} (lowercase letters) and \p{Lu} or \p{Lt} (uppercase and titlecase
// letters); the GPT-4o pre-tokenizer splits words where the case changes.
bool is_lowercase(uint32_t cp);
bool is_uppercase(uint32_t cp);

// Decodes the UTF-8 sequence at s[pos] and advances `pos`. An invalid or
// truncated sequence decodes as U+FFFD and consumes one byte.
uint32_t decode_utf8(std::string_view s, size_t& pos);

void append_utf8(std::string& out, uint32_t cp);

// Byte length of the sequence introduced by `lead` (1 for invalid lead bytes).
size_t utf8_sequence_length(uint8_t lead);

// Bytes at the end of `s` that start a UTF-8 sequence not yet complete.
size_t utf8_incomplete_tail(std::string_view s);

}  // namespace fenrir::unicode
