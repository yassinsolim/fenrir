// The byte-level BPE tokenizer of a .basalt pack, built from its
// tokenizer/vocab.json, tokenizer/merges.txt and tokenizer/token_type.json
// sections with the Qwen 3.5 family pre-tokenizer. Chat prompts use
// ChatFormat::Qwen35 (<|im_start|>role\n...<|im_end|>\n); EOS is
// tokenizer.ggml.eos_token_id (<|im_end|>, 248046 in Qwen4 packs).
#pragma once

#include <string_view>

#include "model/tokenizer.hpp"

namespace fenrir::basalt {

class BasaltFile;

Tokenizer load_tokenizer(const BasaltFile& file);

// The vocabulary sections as text, for tests: vocab.json maps each token text
// to its id, token_type.json lists the GGUF token types in id order and
// merges.txt holds "left right" lines in rank order. Added tokens of type 3
// whose text does not look like <|...|> (<think>, <tool_call>, ...) become
// user-defined tokens, as GGUF conversion of the same vocabulary makes them,
// so they decode to their text.
Tokenizer build_tokenizer(std::string_view vocab_json, std::string_view merges_txt, std::string_view token_type_json,
                          int32_t bos, int32_t eos, bool add_bos);

}  // namespace fenrir::basalt
