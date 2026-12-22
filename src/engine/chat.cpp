#include "engine/chat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <initializer_list>
#include <string_view>

#include "model/model.hpp"
#include "server/json.hpp"

namespace fenrir {
namespace {

constexpr std::string_view kSpace = " \t\r\n";

std::string trim(std::string_view s) {
    const size_t b = s.find_first_not_of(kSpace);
    if (b == std::string_view::npos) return {};
    const size_t e = s.find_last_not_of(kSpace);
    return std::string(s.substr(b, e - b + 1));
}

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    }
    return out;
}

void replace_all(std::string& s, std::string_view from, std::string_view to) {
    for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to);
}

std::string join(const std::vector<std::string>& parts, std::string_view sep) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out += sep;
        out += parts[i];
    }
    return out;
}

// Extracts the default system prompt hard-coded in a ChatML Jinja template,
// e.g. '<|im_start|>system\nYou are Qwen, ...<|im_end|>\n'.
std::string chatml_default_system(std::string_view tmpl) {
    for (const std::string_view marker : {std::string_view("<|im_start|>system\n"), std::string_view("<|im_start|>system\\n")}) {
        for (size_t p = tmpl.find(marker); p != std::string_view::npos; p = tmpl.find(marker, p + 1)) {
            const size_t start = p + marker.size();
            const size_t end = tmpl.find("<|im_end|>", start);
            if (end == std::string_view::npos) break;
            const std::string_view body = tmpl.substr(start, end - start);
            if (body.empty() || body.find_first_of("{}'\"+") != std::string_view::npos) continue;  // Jinja code
            std::string out;
            for (size_t i = 0; i < body.size(); ++i) {
                if (body[i] == '\\' && i + 1 < body.size() && body[i + 1] == 'n') {
                    out.push_back('\n');
                    ++i;
                } else {
                    out.push_back(body[i]);
                }
            }
            return out;
        }
    }
    return {};
}

std::string local_date(const char* format) {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_r(&now, &tm);
    char buf[32];
    std::strftime(buf, sizeof(buf), format, &tm);
    return buf;
}

// Python's str() of a JSON number: integers without a fraction, other values
// in their shortest round-trip form.
std::string python_number(double v) {
    char buf[40];
    if (std::isfinite(v) && std::floor(v) == v && std::fabs(v) < 9.0e15) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
        return buf;
    }
    for (int precision = 1; precision <= 17; ++precision) {
        std::snprintf(buf, sizeof(buf), "%.*g", precision, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    return buf;
}

// Parses JSON text into `out`; false on malformed input.
bool parse_json(std::string_view text, json::Value& out) {
    try {
        out = json::parse(text);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// The JSON object of a tool call's arguments (empty when they are not one).
json::Value arguments_object(const std::string& arguments) {
    json::Value v;
    if (!parse_json(arguments, v) || !v.is_object()) return json::Value::object();
    return v;
}

// `tool | tojson` of an OpenAI function tool.
std::string tool_json(const ChatTool& t) {
    json::Value fn = json::Value::object();
    fn.set("name", t.name);
    fn.set("description", t.description);
    json::Value params;
    if (!t.parameters.empty() && parse_json(t.parameters, params)) fn.set("parameters", std::move(params));
    json::Value tool = json::Value::object();
    tool.set("type", "function");
    tool.set("function", std::move(fn));
    return tool.dump_spaced();
}

// ---------------------------------------------------------------------------
// Muse Glimmer: the GGUF's chat template, rendered without a Jinja engine.

// esc(): caller text can never form "<|...|>" control sequences or media placeholders.
std::string muse_esc(std::string_view v) {
    std::string s(v);
    replace_all(s, "<|", "< |");
    replace_all(s, "<image>", "< image>");
    replace_all(s, "<video>", "< video>");
    return s;
}

std::string muse_esc_header(std::string_view v) {
    std::string s = muse_esc(v);
    std::replace(s.begin(), s.end(), '\r', ' ');
    std::replace(s.begin(), s.end(), '\n', ' ');
    return s;
}

std::string muse_esc_attr(std::string_view v) {
    std::string s = muse_esc_header(v);
    replace_all(s, "&", "&amp;");
    replace_all(s, "\"", "&quot;");
    replace_all(s, "'", "&#39;");
    replace_all(s, "<", "&lt;");
    replace_all(s, ">", "&gt;");
    return s;
}

std::string unescape_attr(std::string_view v) {
    std::string s(v);
    replace_all(s, "&lt;", "<");
    replace_all(s, "&gt;", ">");
    replace_all(s, "&quot;", "\"");
    replace_all(s, "&#39;", "'");
    replace_all(s, "&amp;", "&");
    return s;
}

int reasoning_strength(ReasoningEffort e) {
    switch (e) {
        case ReasoningEffort::Low: return 8;
        case ReasoningEffort::Medium: return 32;
        case ReasoningEffort::High: return 256;
        case ReasoningEffort::XHigh: return 512;
    }
    return 512;
}

// One function line: the schema gains "additionalProperties": false when it
// lacks the key, and missing parameters become an empty object schema.
std::string muse_function_line(const ChatTool& t) {
    std::string params = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    json::Value schema;
    if (!t.parameters.empty() && parse_json(t.parameters, schema)) {
        if (schema.is_object() && !schema.members().empty()) {
            params = schema.dump_spaced();
            if (schema.find("additionalProperties") == nullptr) {
                params.pop_back();
                params += ", \"additionalProperties\": false}";
            }
        } else if (!schema.is_object()) {
            params = schema.dump_spaced();
        }
    }
    return "\n{\"name\": " + muse_esc(json::Value(t.name).dump_spaced()) + ", \"description\": " +
           muse_esc(json::Value(t.description).dump_spaced()) + ", \"parameters\": " + muse_esc(params) + "}";
}

std::string muse_tool_definitions(const std::vector<ChatTool>& tools) {
    std::string s =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter "
        "name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note "
        "that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with "
        "regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
    for (const ChatTool& t : tools) s += muse_function_line(t);
    s += "\n\n";
    s += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its "
         "own message (one tool call per message) in consecutive messages, as shown below:\n"
         "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
         "`example_tool_name_1.example_function_name_1`)\n\n"
         "to=example_tool_name_1.example_function_name_1\n\n"
         "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
         "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n"
         "to=example_tool_name_2.example_function_name_2\n\n"
         "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
         "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
         "\"multiple\" lines\n</atem:parameter>\n"
         "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n"
         "Tool Use Constraints:\n"
         "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across "
         "separate messages in the same assistant turn, one per message.";
    return s;
}

std::string muse_recipients(const std::vector<ChatTool>& tools) {
    std::string s =
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
        "messages sent to the user before or between tool calls.\n";
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    if (!tools.empty()) {
        recipients.push_back("\"" + muse_esc_header("[func_name] (e.g., " + tools.front().name + ")") + "\"");
        s += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    s += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
         "waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    s += "\n# Valid recipients: " + join(recipients, ", ") + ".";
    return s;
}

std::string muse_atem(const ChatToolCall& call) {
    std::string s = "<atem:function_calls>\n<atem:invoke name=\"" + muse_esc_attr(call.name) + "\">\n";
    const json::Value args = arguments_object(call.arguments);
    for (const auto& [key, value] : args.members()) {
        s += "<atem:parameter name=\"" + muse_esc_attr(key) + "\">";
        if (value.is_bool()) {
            s += value.as_bool() ? "true" : "false";
        } else if (value.is_null()) {
            s += "null";
        } else if (value.is_object() || value.is_array()) {
            s += muse_esc(value.dump_spaced());
        } else if (value.is_number()) {
            s += python_number(value.as_number());
        } else {
            s += muse_esc(value.as_string());
        }
        s += "</atem:parameter>\n";
    }
    return s + "</atem:invoke>\n</atem:function_calls>";
}

// ---------------------------------------------------------------------------
// Qwen tool formats.

constexpr std::string_view kQwen35ToolInstructions =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- "
    "Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

// Jinja's `value | string` of a JSON argument (Python spelling of literals).
std::string jinja_string(const json::Value& v) {
    if (v.is_string()) return v.as_string();
    if (v.is_bool()) return v.as_bool() ? "True" : "False";
    if (v.is_null()) return "None";
    if (v.is_number()) return python_number(v.as_number());
    return v.dump_spaced();
}

// Longest suffix of `s` that is a proper prefix of one of `tags`.
size_t partial_tag(std::string_view s, std::initializer_list<std::string_view> tags) {
    size_t keep = 0;
    for (const std::string_view tag : tags) {
        for (size_t len = std::min(tag.size() - 1, s.size()); len > keep; --len) {
            if (s.substr(s.size() - len) == tag.substr(0, len)) {
                keep = len;
                break;
            }
        }
    }
    return keep;
}

// Earliest occurrence of any of `tags` in `s`: (position, tag index).
std::pair<size_t, size_t> find_first(std::string_view s, std::initializer_list<std::string_view> tags) {
    std::pair<size_t, size_t> best{std::string_view::npos, 0};
    size_t i = 0;
    for (const std::string_view tag : tags) {
        const size_t p = s.find(tag);
        if (p < best.first) best = {p, i};
        ++i;
    }
    return best;
}

// JSON Schema property that may hold a string (its value is kept verbatim).
bool schema_is_string(const json::Value& prop) {
    const json::Value* type = prop.find("type");
    if (type != nullptr) {
        if (type->is_string()) return type->as_string() == "string";
        for (const json::Value& t : type->items()) {
            if (t.as_string() == "string") return true;
        }
        return false;
    }
    if (const json::Value* values = prop.find("enum")) {
        return !values->items().empty() &&
               std::all_of(values->items().begin(), values->items().end(), [](const json::Value& e) { return e.is_string(); });
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        if (const json::Value* alts = prop.find(key)) {
            for (const json::Value& alt : alts->items()) {
                if (schema_is_string(alt)) return true;
            }
        }
    }
    return false;
}

constexpr std::string_view kMuseMessage = "<|message|>";
constexpr size_t kMuseMaxHeader = 256;

// True when `s`, reply text before any "<|message|>", can be (the start of) a
// message header "[<|eom|>][<|start|>]assistant[ to=RECIPIENT]".
bool muse_header_prefix(std::string_view s) {
    for (bool tag = true; tag;) {
        while (!s.empty() && kSpace.find(s.front()) != std::string_view::npos) s.remove_prefix(1);
        tag = false;
        for (const std::string_view t : {std::string_view("<|eom|>"), std::string_view("<|start|>")}) {
            if (s.substr(0, t.size()) == t) {
                s.remove_prefix(t.size());
                tag = true;
            }
        }
    }
    if (s.find('\n') != std::string_view::npos) return false;
    const auto prefix_or_start = [&](std::string_view word) {
        return s.substr(0, word.size()) == word.substr(0, std::min(word.size(), s.size()));
    };
    return prefix_or_start("assistant") || prefix_or_start("to=");
}

}  // namespace

const char* reasoning_effort_name(ReasoningEffort effort) {
    switch (effort) {
        case ReasoningEffort::Low: return "low";
        case ReasoningEffort::Medium: return "medium";
        case ReasoningEffort::High: return "high";
        case ReasoningEffort::XHigh: return "xhigh";
    }
    return "xhigh";
}

std::optional<ReasoningEffort> parse_reasoning_effort(std::string_view name) {
    if (name == "low" || name == "minimal") return ReasoningEffort::Low;
    if (name == "medium") return ReasoningEffort::Medium;
    if (name == "high") return ReasoningEffort::High;
    if (name == "xhigh" || name == "max") return ReasoningEffort::XHigh;
    return std::nullopt;
}

ChatTemplate::ChatTemplate(ChatFormat format, std::string default_system, bool llama3_dates)
    : format_(format), default_system_(std::move(default_system)), llama3_dates_(llama3_dates) {}

ChatTemplate ChatTemplate::detect(const Model& model) {
    const std::string_view tmpl = model.gguf().get_string("tokenizer.chat_template").value_or("");
    const Tokenizer& tk = model.tokenizer();
    if (tmpl.find("<atem:function_calls>") != std::string_view::npos && tmpl.find("<|eom|>") != std::string_view::npos) {
        return ChatTemplate(ChatFormat::MuseGlimmer);
    }
    if (tmpl.find("<|im_start|>") != std::string_view::npos) {
        return ChatTemplate(ChatFormat::ChatMl, chatml_default_system(tmpl));
    }
    if (tmpl.find("<|start_header_id|>") != std::string_view::npos) {
        return ChatTemplate(ChatFormat::Llama3, {}, tmpl.find("Cutting Knowledge Date") != std::string_view::npos);
    }
    if (tmpl.find("[INST]") != std::string_view::npos) return ChatTemplate(ChatFormat::Llama2);
    if (tmpl.empty()) {
        if (tk.find("<|start|>") && tk.find("<|message|>") && tk.find("<|eom|>")) return ChatTemplate(ChatFormat::MuseGlimmer);
        if (tk.find("<|im_start|>")) return ChatTemplate(ChatFormat::ChatMl);
        if (tk.find("<|start_header_id|>")) return ChatTemplate(ChatFormat::Llama3);
    }
    return ChatTemplate(ChatFormat::Plain);
}

const char* ChatTemplate::name() const {
    switch (format_) {
        case ChatFormat::ChatMl: return "chatml";
        case ChatFormat::Qwen35: return "qwen35";
        case ChatFormat::Llama3: return "llama3";
        case ChatFormat::Llama2: return "llama2";
        case ChatFormat::MuseGlimmer: return "muse-glimmer";
        case ChatFormat::Plain: return "plain";
    }
    return "plain";
}

bool ChatTemplate::supports_tools() const {
    return format_ == ChatFormat::ChatMl || format_ == ChatFormat::Qwen35 || format_ == ChatFormat::MuseGlimmer;
}

std::string ChatTemplate::render_chatml(const std::vector<ChatMessage>& messages, const ChatOptions& options,
                                        bool qwen35) const {
    std::string out;
    const bool has_system = !messages.empty() && messages[0].role == "system";
    size_t first = 0;
    if (!options.tools.empty()) {
        // The system turn carries the tool definitions (and absorbs the system message).
        out += "<|im_start|>system\n";
        if (qwen35) {
            out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const ChatTool& t : options.tools) out += "\n" + tool_json(t);
            out += "\n</tools>";
            out += kQwen35ToolInstructions;
            const std::string system = has_system ? trim(messages[0].content) : std::string();
            if (!system.empty()) out += "\n\n" + system;
        } else {
            const std::string system = has_system ? messages[0].content : default_system_;
            if (!system.empty()) out += system + "\n\n";
            out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
                   "function signatures within <tools></tools> XML tags:\n<tools>";
            for (const ChatTool& t : options.tools) out += "\n" + tool_json(t);
            out += "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
                   "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
                   "<args-json-object>}\n</tool_call>";
        }
        out += "<|im_end|>\n";
        first = has_system ? 1 : 0;
    } else if (!has_system && !default_system_.empty()) {
        out += "<|im_start|>system\n" + default_system_ + "<|im_end|>\n";
    }
    for (size_t i = first; i < messages.size(); ++i) {
        const ChatMessage& m = messages[i];
        if (m.role == "tool") {
            // A run of tool results forms one user turn.
            if (i == 0 || messages[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + (qwen35 ? trim(m.content) : m.content) + "\n</tool_response>";
            if (i + 1 == messages.size() || messages[i + 1].role != "tool") out += "<|im_end|>\n";
            continue;
        }
        if (!qwen35) {
            if (m.role != "assistant" || m.tool_calls.empty()) {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
                continue;
            }
            out += "<|im_start|>assistant";
            if (!m.content.empty()) out += "\n" + m.content;
            for (const ChatToolCall& call : m.tool_calls) {
                json::Value args;
                const std::string args_json = parse_json(call.arguments, args) ? args.dump_spaced() : call.arguments;
                out += "\n<tool_call>\n{\"name\": \"" + call.name + "\", \"arguments\": " + args_json + "}\n</tool_call>";
            }
            out += "<|im_end|>\n";
            continue;
        }
        // Qwen 3.5 with thinking off: every assistant turn, past or opened
        // here, carries an empty thinking block, so a later turn's prompt
        // extends this one token for token.
        const std::string content = trim(m.content);
        if (m.role != "assistant") {
            out += "<|im_start|>" + m.role + "\n" + content + "<|im_end|>\n";
            continue;
        }
        if (content.rfind("<think>", 0) == 0) {
            out += "<|im_start|>assistant\n" + content;
        } else {
            out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + content;
        }
        for (size_t c = 0; c < m.tool_calls.size(); ++c) {
            const ChatToolCall& call = m.tool_calls[c];
            out += c > 0 ? "\n" : (content.empty() ? "" : "\n\n");
            out += "<tool_call>\n<function=" + call.name + ">\n";
            const json::Value args = arguments_object(call.arguments);
            for (const auto& [key, value] : args.members()) {
                out += "<parameter=" + key + ">\n" + jinja_string(value) + "\n</parameter>\n";
            }
            out += "</function>\n</tool_call>";
        }
        out += "<|im_end|>\n";
    }
    out += qwen35 ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n";
    return out;
}

std::string ChatTemplate::render_muse(const std::vector<ChatMessage>& messages, const ChatOptions& options) const {
    size_t first = 0;
    std::string instructions;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
        instructions = muse_esc(messages[0].content);
        replace_all(instructions, "Reasoning effort", "Reasoning strength");
        replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
        replace_all(instructions, "reasoning effort", "reasoning strength");
        replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        first = 1;
    }
    std::vector<std::string> parts = {"You are an open source large language model trained by Meta Superintelligence Labs",
                                      "Knowledge cutoff: 2026-02-28."};
    parts.push_back("Current date: " + (options.current_date.empty() ? local_date("%Y-%m-%d") : options.current_date) + ".");
    if (!instructions.empty()) parts.push_back(instructions);
    if (!options.tools.empty()) parts.push_back(trim(muse_tool_definitions(options.tools)));
    if (lower(instructions).find("reasoning strength:") == std::string::npos) {
        const ReasoningEffort effort = options.reasoning_effort.value_or(ReasoningEffort::XHigh);
        parts.push_back("Reasoning strength: " + std::to_string(reasoning_strength(effort)) + ".");
    }
    parts.push_back(trim(muse_recipients(options.tools)));
    std::string out = "<|start|>system<|message|>" + join(parts, "\n\n") + "<|eot|>";

    for (size_t i = first; i < messages.size(); ++i) {
        const ChatMessage& m = messages[i];
        const bool next_same = i + 1 < messages.size() && messages[i + 1].role == m.role;
        if (m.role == "system" || m.role == "developer") {
            out += "<|start|>" + m.role + "<|message|>" + muse_esc(m.content) + "<|eot|>";
        } else if (m.role == "user") {
            out += "<|start|>user<|message|>" + muse_esc(m.content) + "<|eot|>";
        } else if (m.role == "tool") {
            std::string name = m.name;
            if (name.empty()) {
                name = m.tool_call_id;
                for (const ChatMessage& prior : messages) {
                    for (const ChatToolCall& call : prior.tool_calls) {
                        if (!m.tool_call_id.empty() && call.id == m.tool_call_id) name = call.name;
                    }
                }
            }
            if (name.empty()) name = "tool";
            out += "<|start|>tool " + muse_esc_header(name) + "<|message|><tool_output name=\"" + muse_esc_attr(name) +
                   "\">\n" + muse_esc(m.content) + "\n</tool_output><|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning.empty()) out += "<|start|>assistant to=self<|message|>" + muse_esc(m.reasoning) + "<|eom|>";
            const std::string body = muse_esc(m.content);
            if (!m.tool_calls.empty()) {
                if (!body.empty()) out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                for (size_t c = 0; c < m.tool_calls.size(); ++c) {
                    const bool last = c + 1 == m.tool_calls.size();
                    out += "<|start|>assistant to=" + muse_esc_header(m.tool_calls[c].name) + "<|message|>" +
                           muse_atem(m.tool_calls[c]) + (last && !next_same ? "<|eot|>" : "<|eom|>");
                }
            } else if (!body.empty() || m.reasoning.empty()) {
                out += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
            }
        }
    }
    return out + "<|start|>assistant";
}

std::string ChatTemplate::render(const std::vector<ChatMessage>& messages, const ChatOptions& options) const {
    if (format_ == ChatFormat::MuseGlimmer) return render_muse(messages, options);
    if (format_ == ChatFormat::ChatMl || format_ == ChatFormat::Qwen35) {
        return render_chatml(messages, options, format_ == ChatFormat::Qwen35);
    }
    // Formats without tool calling show tool results as user messages.
    const auto role_of = [](const ChatMessage& m) -> std::string { return m.role == "tool" ? "user" : m.role; };
    std::string out;
    const bool has_system = !messages.empty() && messages[0].role == "system";
    const size_t first = has_system ? 1 : 0;
    switch (format_) {
        case ChatFormat::Llama3: {
            const std::string system = has_system ? trim(messages[0].content) : std::string();
            if (llama3_dates_) {
                out += "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: " +
                       local_date("%d %b %Y") + "\n\n" + system + "<|eot_id|>";
            } else if (has_system) {
                out += "<|start_header_id|>system<|end_header_id|>\n\n" + system + "<|eot_id|>";
            }
            for (size_t i = first; i < messages.size(); ++i) {
                out += "<|start_header_id|>" + role_of(messages[i]) + "<|end_header_id|>\n\n" + trim(messages[i].content) +
                       "<|eot_id|>";
            }
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            break;
        }
        case ChatFormat::Llama2: {
            const std::string system = has_system ? trim(messages[0].content) : std::string();
            bool first_user = true;
            for (size_t i = first; i < messages.size(); ++i) {
                const ChatMessage& m = messages[i];
                if (m.role == "assistant") {
                    out += " " + trim(m.content) + " </s>";
                    continue;
                }
                if (!first_user) out += "<s>";
                out += "[INST] ";
                if (first_user && !system.empty()) out += "<<SYS>>\n" + system + "\n<</SYS>>\n\n";
                out += trim(m.content) + " [/INST]";
                first_user = false;
            }
            break;
        }
        case ChatFormat::Plain:
            for (const ChatMessage& m : messages) {
                if (m.role == "system") {
                    out += m.content + "\n\n";
                } else {
                    out += (m.role == "assistant" ? "Assistant: " : "User: ") + m.content + "\n";
                }
            }
            out += "Assistant:";
            break;
        case ChatFormat::ChatMl:
        case ChatFormat::Qwen35:
        case ChatFormat::MuseGlimmer:
            break;
    }
    return out;
}

// ---------------------------------------------------------------------------
// ChatOutputParser

ChatOutputParser::ChatOutputParser(ChatFormat format, std::vector<ChatTool> tools)
    : format_(format), tools_(std::move(tools)), rng_(std::random_device{}()) {
    for (const ChatTool& t : tools_) {
        auto& params = string_params_[t.name];
        json::Value schema;
        if (t.parameters.empty() || !parse_json(t.parameters, schema)) continue;
        if (const json::Value* props = schema.find("properties"); props != nullptr && props->is_object()) {
            for (const auto& [name, prop] : props->members()) params[name] = schema_is_string(prop);
        }
    }
    state_ = format_ == ChatFormat::MuseGlimmer ? State::Header : State::Body;
}

ChatDelta ChatOutputParser::push(std::string_view text) {
    pending_.append(text);
    ChatDelta out;
    process(out, false);
    return out;
}

ChatDelta ChatOutputParser::finish() {
    ChatDelta out;
    process(out, true);
    return out;
}

void ChatOutputParser::process(ChatDelta& out, bool final) {
    if (format_ == ChatFormat::MuseGlimmer) {
        process_muse(out, final);
    } else {
        process_tags(out, final);
    }
}

void ChatOutputParser::emit(ChatDelta& out, Kind kind, std::string_view text) {
    if (skip_space_) {
        const size_t b = text.find_first_not_of(kSpace);
        if (b == std::string_view::npos) return;
        text.remove_prefix(b);
        skip_space_ = false;
    }
    const size_t e = text.find_last_not_of(kSpace);
    if (e == std::string_view::npos) {
        held_space_.append(text);
        return;
    }
    std::string& total = kind == Kind::Reasoning ? reasoning_ : content_;
    std::string& delta = kind == Kind::Reasoning ? out.reasoning : out.content;
    std::string piece;
    if (!block_started_) {
        if (!total.empty()) piece = "\n\n";  // separates consecutive blocks of the same kind
        block_started_ = true;
    }
    piece += held_space_;
    piece.append(text.substr(0, e + 1));
    held_space_.assign(text.substr(e + 1));
    total += piece;
    delta += piece;
}

void ChatOutputParser::end_block(ChatDelta&) {
    held_space_.clear();
    block_started_ = false;
    skip_space_ = true;
}

void ChatOutputParser::add_tool_call(ChatDelta& out, std::string name, std::string arguments) {
    char id[32];
    std::snprintf(id, sizeof(id), "call_%016llx", static_cast<unsigned long long>(rng_()));
    ChatToolCall call{id, std::move(name), std::move(arguments)};
    tool_calls_.push_back(call);
    out.tool_calls.push_back(std::move(call));
}

std::string ChatOutputParser::typed_arguments(const std::string& tool,
                                              const std::vector<std::pair<std::string, std::string>>& args) const {
    json::Value obj = json::Value::object();
    const auto params = string_params_.find(tool);
    for (const auto& [key, raw] : args) {
        bool is_string = false;
        if (params != string_params_.end()) {
            if (const auto p = params->second.find(key); p != params->second.end()) is_string = p->second;
        }
        json::Value v;
        if (is_string || !parse_json(trim(raw), v)) v = json::Value(raw);
        obj.set(key, std::move(v));
    }
    return obj.dump();
}

bool ChatOutputParser::parse_tool_body(ChatDelta& out, std::string_view body, std::string_view recipient) {
    bool found = false;
    if (format_ == ChatFormat::MuseGlimmer) {
        // <atem:invoke name="N"> <atem:parameter name="P">V</atem:parameter> ... </atem:invoke>
        constexpr std::string_view kInvoke = "<atem:invoke name=\"";
        constexpr std::string_view kParam = "<atem:parameter name=\"";
        constexpr std::string_view kParamEnd = "</atem:parameter>";
        for (size_t p = body.find(kInvoke); p != std::string_view::npos; p = body.find(kInvoke, p)) {
            p += kInvoke.size();
            const size_t name_end = body.find("\">", p);
            if (name_end == std::string_view::npos) break;
            std::string name = unescape_attr(body.substr(p, name_end - p));
            p = name_end + 2;
            const size_t invoke_end = std::min(body.find("</atem:invoke>", p), body.find(kInvoke, p));
            const std::string_view inner = body.substr(p, invoke_end == std::string_view::npos ? std::string_view::npos : invoke_end - p);
            std::vector<std::pair<std::string, std::string>> args;
            for (size_t q = inner.find(kParam); q != std::string_view::npos; q = inner.find(kParam, q)) {
                q += kParam.size();
                const size_t key_end = inner.find("\">", q);
                if (key_end == std::string_view::npos) break;
                const size_t value_end = inner.find(kParamEnd, key_end + 2);
                std::string key = unescape_attr(inner.substr(q, key_end - q));
                args.emplace_back(std::move(key), std::string(inner.substr(key_end + 2, value_end == std::string_view::npos
                                                                                             ? std::string_view::npos
                                                                                             : value_end - key_end - 2)));
                if (value_end == std::string_view::npos) break;
                q = value_end + kParamEnd.size();
            }
            if (name.empty()) name = std::string(recipient);
            const std::string arguments = typed_arguments(name, args);
            add_tool_call(out, std::move(name), arguments);
            found = true;
            if (invoke_end == std::string_view::npos) break;
            p = invoke_end;
        }
        return found;
    }

    const std::string text = trim(body);
    json::Value call;
    if (!text.empty() && text.front() == '{' && parse_json(text, call) && call.is_object()) {
        const json::Value* name = call.find("name");
        if (name == nullptr || !name->is_string() || name->as_string().empty()) return false;
        std::string arguments = "{}";
        if (const json::Value* args = call.find("arguments"); args != nullptr) {
            json::Value parsed;
            if (args->is_object()) {
                arguments = args->dump();
            } else if (args->is_string() && parse_json(args->as_string(), parsed) && parsed.is_object()) {
                arguments = parsed.dump();
            }
        }
        add_tool_call(out, name->as_string(), arguments);
        return true;
    }
    // <function=NAME>\n<parameter=P>\nV\n</parameter>\n</function> (Qwen 3.5 / Qwen3-Coder)
    constexpr std::string_view kFunction = "<function=";
    constexpr std::string_view kParam = "<parameter=";
    constexpr std::string_view kParamEnd = "</parameter>";
    for (size_t p = text.find(kFunction); p != std::string::npos; p = text.find(kFunction, p)) {
        p += kFunction.size();
        const size_t name_end = text.find('>', p);
        if (name_end == std::string::npos) break;
        std::string name = trim(std::string_view(text).substr(p, name_end - p));
        p = name_end + 1;
        const size_t fn_end = std::min(text.find("</function>", p), text.find(kFunction, p));
        const std::string_view inner = std::string_view(text).substr(p, fn_end == std::string::npos ? std::string::npos : fn_end - p);
        std::vector<std::pair<std::string, std::string>> args;
        for (size_t q = inner.find(kParam); q != std::string_view::npos; q = inner.find(kParam, q)) {
            q += kParam.size();
            const size_t key_end = inner.find('>', q);
            if (key_end == std::string_view::npos) break;
            const size_t value_end = inner.find(kParamEnd, key_end + 1);
            std::string_view value = inner.substr(key_end + 1, value_end == std::string_view::npos ? std::string_view::npos
                                                                                                    : value_end - key_end - 1);
            if (!value.empty() && value.front() == '\n') value.remove_prefix(1);
            if (!value.empty() && value.back() == '\n') value.remove_suffix(1);
            args.emplace_back(trim(inner.substr(q, key_end - q)), std::string(value));
            if (value_end == std::string_view::npos) break;
            q = value_end + kParamEnd.size();
        }
        if (name.empty()) continue;
        const std::string arguments = typed_arguments(name, args);
        add_tool_call(out, std::move(name), arguments);
        found = true;
        if (fn_end == std::string::npos) break;
        p = fn_end;
    }
    return found;
}

void ChatOutputParser::process_muse(ChatDelta& out, bool final) {
    static constexpr std::initializer_list<std::string_view> kEnds = {"<|eom|>", "<|start|>", "<|eot|>", "<|end_of_text|>"};
    for (;;) {
        if (state_ == State::Header) {
            const size_t m = pending_.find(kMuseMessage);
            if (m == std::string::npos) {
                if (final) {
                    // A header the reply never finished, or a reply without any.
                    if (!muse_header_prefix(pending_)) emit(out, Kind::Content, pending_);
                    pending_.clear();
                } else if (pending_.size() > kMuseMaxHeader) {
                    recipient_ = "user";  // no header at all: plain text
                    kind_ = Kind::Content;
                    state_ = State::Body;
                    continue;
                }
                return;
            }
            // "[<|eom|>][<|start|>]assistant[ to=RECIPIENT]"
            std::string header = pending_.substr(0, m);
            pending_.erase(0, m + kMuseMessage.size());
            replace_all(header, "<|eom|>", "");
            replace_all(header, "<|start|>", "");
            std::string_view h = header;
            while (!h.empty() && kSpace.find(h.front()) != std::string_view::npos) h.remove_prefix(1);
            if (h.substr(0, 9) == "assistant") h.remove_prefix(9);
            const std::string rest = trim(h);
            recipient_ = rest.rfind("to=", 0) == 0 ? trim(std::string_view(rest).substr(3)) : std::string();
            if (recipient_.empty()) recipient_ = "user";
            if (recipient_ == "self") {
                kind_ = Kind::Reasoning;
            } else if (recipient_ == "user" || recipient_ == "commentary" || tools_.empty()) {
                kind_ = Kind::Content;
            } else {
                kind_ = Kind::Tool;
                block_.clear();
            }
            state_ = State::Body;
            continue;
        }
        const auto [end, which] = find_first(pending_, kEnds);
        const bool found = end != std::string::npos;
        const size_t take = found ? end : pending_.size() - (final ? 0 : partial_tag(pending_, kEnds));
        if (kind_ == Kind::Tool) {
            block_.append(pending_, 0, take);
        } else {
            emit(out, kind_, std::string_view(pending_).substr(0, take));
        }
        pending_.erase(0, take);
        if (!found && !final) return;
        // The message is complete.
        if (kind_ == Kind::Tool && !parse_tool_body(out, block_, recipient_)) {
            end_block(out);
            emit(out, Kind::Content, block_);
        }
        block_.clear();
        end_block(out);
        if (!found) return;
        if (which == 0) {
            pending_.erase(0, kEnds.begin()[0].size());  // <|eom|>: the next message's header follows
        } else if (which >= 2) {
            pending_.clear();  // end of the turn
            return;
        }
        state_ = State::Header;
    }
}

void ChatOutputParser::process_tags(ChatDelta& out, bool final) {
    const bool tools = !tools_.empty();
    for (;;) {
        if (kind_ == Kind::Content) {
            const auto [p, which] = tools ? find_first(pending_, {"<think>", "<tool_call>"}) : find_first(pending_, {"<think>"});
            if (p == std::string::npos) {
                const size_t keep = final ? 0 : (tools ? partial_tag(pending_, {"<think>", "<tool_call>"}) : partial_tag(pending_, {"<think>"}));
                emit(out, Kind::Content, std::string_view(pending_).substr(0, pending_.size() - keep));
                pending_.erase(0, pending_.size() - keep);
                return;
            }
            emit(out, Kind::Content, std::string_view(pending_).substr(0, p));
            pending_.erase(0, p + (which == 0 ? 7 : 11));
            end_block(out);
            kind_ = which == 0 ? Kind::Reasoning : Kind::Tool;
            block_.clear();
            continue;
        }
        if (kind_ == Kind::Reasoning) {
            const size_t p = pending_.find("</think>");
            const size_t take = p != std::string::npos ? p : pending_.size() - (final ? 0 : partial_tag(pending_, {"</think>"}));
            emit(out, Kind::Reasoning, std::string_view(pending_).substr(0, take));
            pending_.erase(0, take);
            if (p == std::string::npos) {
                if (final) end_block(out);
                return;
            }
            pending_.erase(0, 8);
            end_block(out);
            kind_ = Kind::Content;
            continue;
        }
        // Tool call body.
        const size_t p = pending_.find("</tool_call>");
        const size_t take = p != std::string::npos ? p : pending_.size() - (final ? 0 : partial_tag(pending_, {"</tool_call>"}));
        block_.append(pending_, 0, take);
        pending_.erase(0, take);
        if (p == std::string::npos && !final) return;
        if (p != std::string::npos) pending_.erase(0, 12);
        if (!parse_tool_body(out, block_, {})) emit(out, Kind::Content, "<tool_call>" + block_ + (p != std::string::npos ? "</tool_call>" : ""));
        block_.clear();
        end_block(out);
        kind_ = Kind::Content;
        if (p == std::string::npos) return;
    }
}

}  // namespace fenrir
