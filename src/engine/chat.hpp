// Chat prompt formatting for the template families Fenrir's models use, and
// the parser that splits a generated reply into content, reasoning and tool
// calls.
#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fenrir {

class Model;

// One function call of an assistant message.
struct ChatToolCall {
    std::string id;         // OpenAI tool_call id ("call_...")
    std::string name;
    std::string arguments;  // JSON object text
};

struct ChatMessage {
    ChatMessage() = default;
    ChatMessage(std::string r, std::string c) : role(std::move(r)), content(std::move(c)) {}

    std::string role;  // "system", "user", "assistant" or "tool"
    std::string content;
    std::string reasoning;                 // assistant: its reasoning, replayed where the format keeps it
    std::vector<ChatToolCall> tool_calls;  // assistant: the calls it made
    std::string tool_call_id;              // tool: the call this message answers
    std::string name;                      // tool: the function (else resolved from tool_call_id)
};

// A function the model may call (OpenAI `tools[].function`).
struct ChatTool {
    std::string name;
    std::string description;
    std::string parameters;  // JSON Schema object text; empty: no parameters
};

enum class ReasoningEffort { Low, Medium, High, XHigh };

const char* reasoning_effort_name(ReasoningEffort effort);
std::optional<ReasoningEffort> parse_reasoning_effort(std::string_view name);

struct ChatOptions {
    std::vector<ChatTool> tools;  // rendered for formats with tool calling
    // Formats with a reasoning control (Muse Glimmer); nullopt: the
    // template's default (Muse Glimmer: xhigh).
    std::optional<ReasoningEffort> reasoning_effort;
    std::string current_date;  // Muse Glimmer system header; empty: today (YYYY-MM-DD)
};

enum class ChatFormat {
    ChatMl,       // <|im_start|>role ... <|im_end|> (Qwen2.5, SmolLM2); <tool_call> JSON calls
    Qwen35,       // ChatML with Qwen 3.5 / Qwen4 thinking blocks, thinking off (empty <think></think>);
                  // <tool_call><function=...> calls
    Llama3,       // <|start_header_id|>role<|end_header_id|> ... <|eot_id|>
    Llama2,       // [INST] ... [/INST]
    MuseGlimmer,  // <|start|>role[ to=recipient]<|message|> ... <|eom|> / <|eot|>; <atem:function_calls>
    Plain,        // "User: ...\nAssistant:" for models without a chat template
};

class ChatTemplate {
public:
    // Picks the format from the model's `tokenizer.chat_template` (or, when
    // absent, from its special tokens).
    static ChatTemplate detect(const Model& model);
    explicit ChatTemplate(ChatFormat format, std::string default_system = {}, bool llama3_dates = false);

    ChatFormat format() const { return format_; }
    const char* name() const;
    // Formats whose prompt carries tool definitions and whose replies can
    // hold tool calls.
    bool supports_tools() const;
    // Formats with a reasoning-strength control in the prompt.
    bool supports_reasoning_effort() const { return format_ == ChatFormat::MuseGlimmer; }
    // Replies are structured by control tokens (<|message|>, <|eom|>), which
    // generation must therefore emit as text for ChatOutputParser.
    bool needs_control_tokens() const { return format_ == ChatFormat::MuseGlimmer; }

    // Renders the conversation followed by the opening of the assistant turn.
    // The BOS token is not included; the tokenizer adds it when the model
    // asks for one.
    std::string render(const std::vector<ChatMessage>& messages, const ChatOptions& options = {}) const;

private:
    std::string render_chatml(const std::vector<ChatMessage>& messages, const ChatOptions& options, bool qwen35) const;
    std::string render_muse(const std::vector<ChatMessage>& messages, const ChatOptions& options) const;

    ChatFormat format_;
    std::string default_system_;  // used when the conversation has no system message
    bool llama3_dates_ = false;   // Llama 3.1+ system header with knowledge/today dates
};

// Newly parsed parts of a reply.
struct ChatDelta {
    std::string content;
    std::string reasoning;
    std::vector<ChatToolCall> tool_calls;

    bool empty() const { return content.empty() && reasoning.empty() && tool_calls.empty(); }
};

// Incremental parser of a generated reply. Feed it the text as it streams
// (control tokens rendered as their text for formats that need them); it
// returns what became final: user-visible content, reasoning (Muse Glimmer
// to=self messages, <think> blocks) and tool calls (<atem:function_calls>,
// <tool_call> with JSON or <function=...> bodies). Raw markup never leaks
// into the content. Tool calls are recognised only when `tools` is non-empty;
// their schemas type the Muse Glimmer / XML argument values.
class ChatOutputParser {
public:
    ChatOutputParser(ChatFormat format, std::vector<ChatTool> tools);

    ChatDelta push(std::string_view text);
    // End of generation: releases held-back text and incomplete blocks.
    ChatDelta finish();

    const std::string& content() const { return content_; }
    const std::string& reasoning() const { return reasoning_; }
    const std::vector<ChatToolCall>& tool_calls() const { return tool_calls_; }

private:
    enum class Kind { Content, Reasoning, Tool };
    enum class State { Header, Body };

    void process(ChatDelta& out, bool final);
    void process_muse(ChatDelta& out, bool final);
    void process_tags(ChatDelta& out, bool final);
    void emit(ChatDelta& out, Kind kind, std::string_view text);
    void end_block(ChatDelta& out);
    void add_tool_call(ChatDelta& out, std::string name, std::string arguments);
    // Parses a <atem:function_calls> or <tool_call> body; false when it holds no call.
    bool parse_tool_body(ChatDelta& out, std::string_view body, std::string_view recipient);
    std::string typed_arguments(const std::string& tool, const std::vector<std::pair<std::string, std::string>>& args) const;

    ChatFormat format_;
    std::vector<ChatTool> tools_;
    std::unordered_map<std::string, std::unordered_map<std::string, bool>> string_params_;  // tool -> param -> is string
    std::string pending_;  // text not yet classified
    State state_ = State::Header;
    Kind kind_ = Kind::Content;
    std::string recipient_;  // Muse Glimmer: recipient of the current message
    std::string block_;      // body of the current tool block
    bool block_started_ = false;  // the current content/reasoning block emitted text
    bool skip_space_ = true;      // drop whitespace before the next content
    std::string held_space_;      // trailing whitespace of the current block, emitted once text follows
    std::string content_;
    std::string reasoning_;
    std::vector<ChatToolCall> tool_calls_;
    std::mt19937_64 rng_;
};

}  // namespace fenrir
