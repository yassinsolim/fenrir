// Chat prompt formatting for the template families Fenrir's models use.
#pragma once

#include <string>
#include <vector>

namespace fenrir {

class Model;

struct ChatMessage {
    std::string role;  // "system", "user" or "assistant"
    std::string content;
};

enum class ChatFormat {
    ChatMl,  // <|im_start|>role ... <|im_end|> (Qwen2.5, SmolLM2)
    Qwen35,  // ChatML with Qwen 3.5 / Qwen4 thinking blocks, thinking off (empty <think></think>)
    Llama3,  // <|start_header_id|>role<|end_header_id|> ... <|eot_id|>
    Llama2,  // [INST] ... [/INST]
    Plain,   // "User: ...\nAssistant:" for models without a chat template
};

class ChatTemplate {
public:
    // Picks the format from the model's `tokenizer.chat_template` (or, when
    // absent, from its special tokens).
    static ChatTemplate detect(const Model& model);
    explicit ChatTemplate(ChatFormat format, std::string default_system = {}, bool llama3_dates = false);

    ChatFormat format() const { return format_; }
    const char* name() const;

    // Renders the conversation followed by the opening of the assistant turn.
    // The BOS token is not included; the tokenizer adds it when the model
    // asks for one.
    std::string render(const std::vector<ChatMessage>& messages) const;

private:
    ChatFormat format_;
    std::string default_system_;  // used when the conversation has no system message
    bool llama3_dates_ = false;   // Llama 3.1+ system header with knowledge/today dates
};

}  // namespace fenrir
