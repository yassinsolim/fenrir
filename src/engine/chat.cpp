#include "engine/chat.hpp"

#include <ctime>
#include <string_view>

#include "model/model.hpp"

namespace fenrir {
namespace {

std::string trim(std::string_view s) {
    const char* ws = " \t\r\n";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string_view::npos) return {};
    const size_t e = s.find_last_not_of(ws);
    return std::string(s.substr(b, e - b + 1));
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

std::string today() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_r(&now, &tm);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%d %b %Y", &tm);
    return buf;
}

}  // namespace

ChatTemplate::ChatTemplate(ChatFormat format, std::string default_system, bool llama3_dates)
    : format_(format), default_system_(std::move(default_system)), llama3_dates_(llama3_dates) {}

ChatTemplate ChatTemplate::detect(const Model& model) {
    const std::string_view tmpl = model.gguf().get_string("tokenizer.chat_template").value_or("");
    const Tokenizer& tk = model.tokenizer();
    if (tmpl.find("<|im_start|>") != std::string_view::npos) {
        return ChatTemplate(ChatFormat::ChatMl, chatml_default_system(tmpl));
    }
    if (tmpl.find("<|start_header_id|>") != std::string_view::npos) {
        return ChatTemplate(ChatFormat::Llama3, {}, tmpl.find("Cutting Knowledge Date") != std::string_view::npos);
    }
    if (tmpl.find("[INST]") != std::string_view::npos) return ChatTemplate(ChatFormat::Llama2);
    if (tmpl.empty()) {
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
        case ChatFormat::Plain: return "plain";
    }
    return "plain";
}

std::string ChatTemplate::render(const std::vector<ChatMessage>& messages) const {
    std::string out;
    const bool has_system = !messages.empty() && messages[0].role == "system";
    const size_t first = has_system ? 1 : 0;
    switch (format_) {
        case ChatFormat::ChatMl:
            if (!has_system && !default_system_.empty()) out += "<|im_start|>system\n" + default_system_ + "<|im_end|>\n";
            for (const ChatMessage& m : messages) out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            out += "<|im_start|>assistant\n";
            break;
        case ChatFormat::Qwen35:
            // The Qwen 3.5 family template with enable_thinking=false: every
            // assistant turn, past or opened here, carries an empty thinking
            // block, so a later turn's prompt extends this one token for token.
            if (!has_system && !default_system_.empty()) out += "<|im_start|>system\n" + default_system_ + "<|im_end|>\n";
            for (const ChatMessage& m : messages) {
                const std::string content = trim(m.content);
                if (m.role != "assistant") {
                    out += "<|im_start|>" + m.role + "\n" + content + "<|im_end|>\n";
                } else if (content.rfind("<think>", 0) == 0) {
                    out += "<|im_start|>assistant\n" + content + "<|im_end|>\n";
                } else {
                    out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + content + "<|im_end|>\n";
                }
            }
            out += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            break;
        case ChatFormat::Llama3: {
            const std::string system = has_system ? trim(messages[0].content) : std::string();
            if (llama3_dates_) {
                out += "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: " +
                       today() + "\n\n" + system + "<|eot_id|>";
            } else if (has_system) {
                out += "<|start_header_id|>system<|end_header_id|>\n\n" + system + "<|eot_id|>";
            }
            for (size_t i = first; i < messages.size(); ++i) {
                out += "<|start_header_id|>" + messages[i].role + "<|end_header_id|>\n\n" + trim(messages[i].content) +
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
    }
    return out;
}

}  // namespace fenrir
