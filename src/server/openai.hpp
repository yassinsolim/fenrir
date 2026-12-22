// OpenAI chat-completions request parsing and tool-call JSON, shared by
// fenrir-serve and the tests.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "engine/chat.hpp"
#include "engine/transformer.hpp"
#include "server/json.hpp"

namespace fenrir::openai {

struct ChatRequest {
    std::vector<ChatMessage> messages;
    ChatOptions options;  // tools and reasoning effort
    GenerationParams gen;
    int max_tokens = -1;  // -1: until the context is full
    bool stream = false;
    bool include_usage = false;
};

// Text of a message `content`: a string, or the text parts of a part array.
std::string message_text(const json::Value& content);

// Parses a POST /v1/chat/completions body: messages (with assistant
// tool_calls / reasoning and tool results), tools, tool_choice,
// reasoning_effort and sampling. Returns an error message, empty on success.
std::string parse_chat_request(std::string_view body, ChatRequest& out);

// OpenAI `tool_calls` entries; streamed deltas carry an `index` counted from
// `first_index`.
json::Value tool_calls_json(const std::vector<ChatToolCall>& calls, size_t first_index, bool with_index);

}  // namespace fenrir::openai
