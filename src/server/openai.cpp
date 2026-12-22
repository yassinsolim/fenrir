#include "server/openai.hpp"

#include <exception>
#include <utility>

namespace fenrir::openai {
namespace {

// JSON text of a tool call's `arguments` (OpenAI sends a string; some clients an object).
std::string arguments_text(const json::Value* args) {
    if (args == nullptr || args->is_null()) return "{}";
    if (args->is_string()) return args->as_string().empty() ? "{}" : args->as_string();
    return args->dump();
}

}  // namespace

std::string message_text(const json::Value& content) {
    if (content.is_string()) return content.as_string();
    std::string text;
    for (const json::Value& part : content.items()) {
        const json::Value* type = part.find("type");
        const json::Value* t = part.find("text");
        if (t != nullptr && (type == nullptr || type->as_string() == "text")) text += t->as_string();
    }
    return text;
}

std::string parse_chat_request(std::string_view body, ChatRequest& out) {
    json::Value req;
    try {
        req = json::parse(body);
    } catch (const std::exception& e) {
        return e.what();
    }
    if (!req.is_object()) return "request body must be a JSON object";
    const json::Value* messages = req.find("messages");
    if (messages == nullptr || !messages->is_array() || messages->items().empty()) {
        return "'messages' must be a non-empty array";
    }
    for (const json::Value& m : messages->items()) {
        const json::Value* role = m.find("role");
        const json::Value* content = m.find("content");
        if (role == nullptr || !role->is_string()) return "every message needs a string 'role'";
        std::string r = role->as_string();
        if (r == "developer") r = "system";
        if (r == "function") r = "tool";
        ChatMessage msg(r, content != nullptr ? message_text(*content) : std::string());
        for (const char* key : {"reasoning_content", "reasoning"}) {
            if (const json::Value* v = m.find(key); v != nullptr && v->is_string() && msg.reasoning.empty()) {
                msg.reasoning = v->as_string();
            }
        }
        if (const json::Value* calls = m.find("tool_calls"); calls != nullptr && calls->is_array()) {
            for (const json::Value& call : calls->items()) {
                const json::Value* fn = call.find("function");
                if (fn == nullptr || !fn->is_object()) return "every tool call needs a 'function' object";
                const json::Value* name = fn->find("name");
                if (name == nullptr || !name->is_string()) return "every tool call function needs a string 'name'";
                const json::Value* id = call.find("id");
                msg.tool_calls.push_back({id != nullptr ? id->as_string() : std::string(), name->as_string(),
                                          arguments_text(fn->find("arguments"))});
            }
        }
        if (const json::Value* v = m.find("tool_call_id"); v != nullptr && v->is_string()) msg.tool_call_id = v->as_string();
        if (const json::Value* v = m.find("name"); v != nullptr && v->is_string() && r == "tool") msg.name = v->as_string();
        out.messages.push_back(std::move(msg));
    }

    if (const json::Value* tools = req.find("tools"); tools != nullptr && tools->is_array()) {
        for (const json::Value& tool : tools->items()) {
            const json::Value* fn = tool.find("function");
            if (fn == nullptr) fn = &tool;  // bare function objects
            const json::Value* name = fn->find("name");
            if (name == nullptr || !name->is_string() || name->as_string().empty()) return "every tool needs a function 'name'";
            ChatTool t;
            t.name = name->as_string();
            if (const json::Value* d = fn->find("description"); d != nullptr) t.description = d->as_string();
            if (const json::Value* p = fn->find("parameters"); p != nullptr && p->is_object()) t.parameters = p->dump();
            out.options.tools.push_back(std::move(t));
        }
    }
    if (const json::Value* choice = req.find("tool_choice")) {
        if (choice->is_string()) {
            const std::string& c = choice->as_string();
            if (c == "none") {
                out.options.tools.clear();
            } else if (c == "required") {
                // Generation is not constrained to emit a call, so "required" cannot be honored.
                return "tool_choice 'required' is not supported; use 'auto', 'none', or a specific function";
            } else if (c != "auto") {
                return "tool_choice must be none, auto or a function";
            }
        } else if (choice->is_object()) {
            const json::Value* fn = choice->find("function");
            const json::Value* name = fn != nullptr ? fn->find("name") : nullptr;
            if (name == nullptr || !name->is_string()) return "tool_choice object needs function.name";
            // Offer only the named function.
            std::vector<ChatTool> picked;
            for (ChatTool& t : out.options.tools) {
                if (t.name == name->as_string()) picked.push_back(std::move(t));
            }
            if (picked.empty()) return "tool_choice names an unknown function '" + name->as_string() + "'";
            out.options.tools = std::move(picked);
        }
    }

    const json::Value* effort = req.find("reasoning_effort");
    if (const json::Value* r = req.find("reasoning"); effort == nullptr && r != nullptr && r->is_object()) {
        effort = r->find("effort");
    }
    if (effort != nullptr && !effort->is_null()) {
        const auto e = parse_reasoning_effort(effort->as_string());
        if (!e) return "reasoning_effort must be one of low, medium, high, xhigh";
        out.options.reasoning_effort = e;
    }

    SamplerParams& sp = out.gen.sampling;
    if (const json::Value* v = req.find("temperature"); v && v->is_number()) sp.temperature = static_cast<float>(v->as_number());
    if (const json::Value* v = req.find("top_p"); v && v->is_number()) sp.top_p = static_cast<float>(v->as_number());
    if (const json::Value* v = req.find("top_k"); v && v->is_number()) sp.top_k = static_cast<int>(v->as_number());
    if (const json::Value* v = req.find("seed"); v && v->is_number()) sp.seed = static_cast<uint64_t>(v->as_number());
    for (const char* key : {"max_tokens", "max_completion_tokens"}) {
        if (const json::Value* v = req.find(key); v && v->is_number()) out.max_tokens = static_cast<int>(v->as_number());
    }
    if (const json::Value* v = req.find("stop")) {
        if (v->is_string()) out.gen.stop.push_back(v->as_string());
        for (const json::Value& s : v->items()) {
            if (s.is_string()) out.gen.stop.push_back(s.as_string());
        }
    }
    if (const json::Value* v = req.find("stream")) out.stream = v->as_bool(false);
    if (const json::Value* so = req.find("stream_options")) {
        if (const json::Value* iu = so->find("include_usage")) out.include_usage = iu->as_bool(false);
    }
    return {};
}

json::Value tool_calls_json(const std::vector<ChatToolCall>& calls, size_t first_index, bool with_index) {
    json::Value arr = json::Value::array();
    for (size_t i = 0; i < calls.size(); ++i) {
        json::Value fn = json::Value::object();
        fn.set("name", calls[i].name);
        fn.set("arguments", calls[i].arguments);
        json::Value call = json::Value::object();
        if (with_index) call.set("index", static_cast<int64_t>(first_index + i));
        call.set("id", calls[i].id);
        call.set("type", "function");
        call.set("function", std::move(fn));
        arr.push_back(std::move(call));
    }
    return arr;
}

}  // namespace fenrir::openai
