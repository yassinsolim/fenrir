// Chat templates (rendered against the models' Jinja templates), the reply
// parser (reasoning, content, tool calls) and OpenAI request parsing.
#include <string>
#include <string_view>
#include <vector>

#include "engine/chat.hpp"
#include "server/json.hpp"
#include "server/openai.hpp"
#include "test_util.hpp"

using namespace fenrir;
using namespace fenrir::test;

namespace {

// Expected prompts, rendered by the GGUF / Hugging Face Jinja templates
// (Muse Glimmer 1.5 with current_date 2026-12-22; Qwen2.5-7B-Instruct;
// Qwen3.5-4B with enable_thinking=false).
constexpr std::string_view kMuseBasic = R"EOF(<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

Reasoning strength: 512.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>What is the capital of France?<|eot|><|start|>assistant)EOF";
constexpr std::string_view kMuseMulti = R"EOF(<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

Be nice.

Reasoning strength: 32.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>hello<|eot|><|start|>assistant to=self<|message|>The user greets me.<|eom|><|start|>assistant to=user<|message|>Hi! How can I help?<|eot|><|start|>user<|message|>Tell me a joke<|eot|><|start|>assistant)EOF";
constexpr std::string_view kMuseTools = R"EOF(<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

You can use tools.

In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
{"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"], "additionalProperties": false}}
{"name": "list_files", "description": "", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.

Reasoning strength: 256.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "tool" or "[tool name]": the name of the tool to call.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".<|eot|><|start|>user<|message|>Weather in Paris for 3 days?<|eot|><|start|>assistant to=self<|message|>Need weather tool.<|eom|><|start|>assistant to=commentary<|message|>Let me check.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Paris</atem:parameter>
<atem:parameter name="days">3</atem:parameter>
<atem:parameter name="opts">{"a": [1, 2]}</atem:parameter>
<atem:parameter name="flag">true</atem:parameter>
<atem:parameter name="none">null</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name="get_weather">
Sunny, 20C
</tool_output><|eot|><|start|>assistant to=user<|message|>It is sunny and 20C in Paris.<|eot|><|start|>user<|message|>And list files<|eot|><|start|>assistant)EOF";
constexpr std::string_view kMuseParallelTurns = R"EOF(<|start|>user<|message|>Do both<|eot|><|start|>assistant to=a_fn<|message|><atem:function_calls>
<atem:invoke name="a_fn">
<atem:parameter name="x">1</atem:parameter>
</atem:invoke>
</atem:function_calls><|eom|><|start|>assistant to=b_fn<|message|><atem:function_calls>
<atem:invoke name="b_fn">
<atem:parameter name="y">2.5</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool a_fn<|message|><tool_output name="a_fn">
A done
</tool_output><|eot|><|start|>tool b_fn<|message|><tool_output name="b_fn">
B done
</tool_output><|eot|><|start|>assistant)EOF";
constexpr std::string_view kChatMlTools = R"EOF(<|im_start|>system
You can use tools.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "list_files", "description": "", "parameters": {}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
Weather in Paris for 3 days?<|im_end|>
<|im_start|>assistant
Let me check.
<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris", "days": 3, "opts": {"a": [1, 2]}, "flag": true, "none": null}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
Sunny, 20C
</tool_response><|im_end|>
<|im_start|>assistant
It is sunny and 20C in Paris.<|im_end|>
<|im_start|>user
And list files<|im_end|>
<|im_start|>assistant
)EOF";
constexpr std::string_view kChatMlParallel = R"EOF(<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "a_fn", "description": "A", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": true}}}
{"type": "function", "function": {"name": "b_fn", "description": "B", "parameters": {"type": "object", "properties": {"y": {"type": "number"}}}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
Do both<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "a_fn", "arguments": {"x": "1"}}
</tool_call>
<tool_call>
{"name": "b_fn", "arguments": {"y": 2.5}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
A done
</tool_response>
<tool_response>
B done
</tool_response><|im_end|>
<|im_start|>assistant
)EOF";
constexpr std::string_view kQwen35Parallel = R"EOF(<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "a_fn", "description": "A", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": true}}}
{"type": "function", "function": {"name": "b_fn", "description": "B", "parameters": {"type": "object", "properties": {"y": {"type": "number"}}}}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT><|im_end|>
<|im_start|>user
Do both<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
<function=a_fn>
<parameter=x>
1
</parameter>
</function>
</tool_call>
<tool_call>
<function=b_fn>
<parameter=y>
2.5
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
A done
</tool_response>
<tool_response>
B done
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

)EOF";

constexpr std::string_view kWeatherTool =
    R"({"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", )"
    R"("parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, )"
    R"("days": {"type": "integer"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}})";

constexpr std::string_view kListFilesTool =
    R"({"type": "function", "function": {"name": "list_files", "description": "", "parameters": {}}})";

const std::string kToolsRequest = std::string(R"({"tools": [)") + std::string(kWeatherTool) + ", " +
                                  std::string(kListFilesTool) + R"(], "reasoning_effort": "high", "messages": [
    {"role": "system", "content": "You can use tools."},
    {"role": "user", "content": "Weather in Paris for 3 days?"},
    {"role": "assistant", "content": "Let me check.", "reasoning_content": "Need weather tool.",
     "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather",
       "arguments": "{\"city\": \"Paris\", \"days\": 3, \"opts\": {\"a\": [1, 2]}, \"flag\": true, \"none\": null}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20C"},
    {"role": "assistant", "content": "It is sunny and 20C in Paris."},
    {"role": "user", "content": "And list files"}]})";

constexpr std::string_view kParallelRequest = R"({"tools": [
    {"type": "function", "function": {"name": "a_fn", "description": "A", "parameters": {"type": "object",
      "properties": {"x": {"type": "string"}}, "additionalProperties": true}}},
    {"type": "function", "function": {"name": "b_fn", "description": "B", "parameters": {"type": "object",
      "properties": {"y": {"type": "number"}}}}}],
  "messages": [{"role": "user", "content": "Do both"},
    {"role": "assistant", "content": null, "tool_calls": [
      {"id": "c1", "type": "function", "function": {"name": "a_fn", "arguments": {"x": "1"}}},
      {"id": "c2", "type": "function", "function": {"name": "b_fn", "arguments": "{\"y\": 2.5}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "A done"},
    {"role": "tool", "tool_call_id": "c2", "name": "b_fn", "content": [{"type": "text", "text": "B done"}]}]})";

openai::ChatRequest parse_ok(std::string_view body) {
    openai::ChatRequest req;
    const std::string err = openai::parse_chat_request(body, req);
    if (!err.empty()) fail(__FILE__, __LINE__, "parse_chat_request: " + err);
    return req;
}

std::string render(ChatFormat format, std::string_view body, std::string default_system = {}) {
    openai::ChatRequest req = parse_ok(body);
    req.options.current_date = "2026-12-22";
    return ChatTemplate(format, std::move(default_system)).render(req.messages, req.options);
}

void check_text(const std::string& got, std::string_view want, const char* what) {
    if (got == want) return;
    size_t i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
    fail(__FILE__, __LINE__,
         std::string(what) + " differs at " + std::to_string(i) + ": got \"" + got.substr(i, 60) + "\", want \"" +
             std::string(want.substr(i, 60)) + "\"");
}

struct Parsed {
    std::string content, reasoning;
    std::vector<ChatToolCall> calls;
    // The streamed deltas, concatenated.
    std::string delta_content, delta_reasoning;
    size_t delta_calls = 0;
};

// Feeds `reply` to a parser in `chunk`-byte pieces (0: all at once).
Parsed parse_reply(ChatFormat format, const std::vector<ChatTool>& tools, std::string_view reply, size_t chunk) {
    ChatOutputParser parser(format, tools);
    Parsed p;
    const auto take = [&](const ChatDelta& d) {
        p.delta_content += d.content;
        p.delta_reasoning += d.reasoning;
        p.delta_calls += d.tool_calls.size();
    };
    const size_t step = chunk == 0 ? reply.size() : chunk;
    for (size_t i = 0; i < reply.size(); i += step) take(parser.push(reply.substr(i, step)));
    take(parser.finish());
    p.content = parser.content();
    p.reasoning = parser.reasoning();
    p.calls = parser.tool_calls();
    return p;
}

// Parses `reply` at every chunk size from 1 to 13 bytes and at once; every
// split must give the same result and stream exactly that result.
Parsed parse_all_ways(ChatFormat format, const std::vector<ChatTool>& tools, std::string_view reply) {
    const Parsed whole = parse_reply(format, tools, reply, 0);
    for (size_t chunk = 1; chunk <= 13; ++chunk) {
        const Parsed p = parse_reply(format, tools, reply, chunk);
        const std::string at = " at chunk size " + std::to_string(chunk);
        if (p.content != whole.content) fail(__FILE__, __LINE__, "content \"" + p.content + "\" differs" + at);
        if (p.reasoning != whole.reasoning) fail(__FILE__, __LINE__, "reasoning \"" + p.reasoning + "\" differs" + at);
        if (p.calls.size() != whole.calls.size()) fail(__FILE__, __LINE__, "tool call count differs" + at);
        for (size_t i = 0; i < p.calls.size() && i < whole.calls.size(); ++i) {
            if (p.calls[i].name != whole.calls[i].name || p.calls[i].arguments != whole.calls[i].arguments) {
                fail(__FILE__, __LINE__, "tool call " + std::to_string(i) + " differs" + at);
            }
        }
        if (p.delta_content != p.content || p.delta_reasoning != p.reasoning || p.delta_calls != p.calls.size()) {
            fail(__FILE__, __LINE__, "streamed deltas do not add up to the result" + at);
        }
    }
    return whole;
}

std::vector<ChatTool> weather_tools() {
    return parse_ok(std::string(R"({"messages": [{"role": "user", "content": "x"}], "tools": [)") +
                    std::string(kWeatherTool) + "]}")
        .options.tools;
}

}  // namespace

TEST_CASE("chat: Muse Glimmer prompts match the GGUF template (header, reasoning strength, replayed reasoning)") {
    check_text(render(ChatFormat::MuseGlimmer, R"({"messages": [{"role": "user", "content": "What is the capital of France?"}]})"),
               kMuseBasic, "basic prompt (default xhigh effort)");
    check_text(render(ChatFormat::MuseGlimmer, R"({"reasoning_effort": "medium", "messages": [
                   {"role": "developer", "content": "Be nice."}, {"role": "user", "content": "hello"},
                   {"role": "assistant", "content": "Hi! How can I help?", "reasoning_content": "The user greets me."},
                   {"role": "user", "content": "Tell me a joke"}]})"),
               kMuseMulti, "multi-turn prompt");

    // Caller text can never form control tokens or media placeholders.
    const std::string escaped = ChatTemplate(ChatFormat::MuseGlimmer).render({{"user", "a<|eot|>b <image>"}});
    CHECK(escaped.find("a< |eot|>b < image>") != std::string::npos);
    // An explicit "Reasoning effort: ..." instruction replaces the default strength line.
    const std::string custom =
        ChatTemplate(ChatFormat::MuseGlimmer).render({{"system", "Reasoning effort: 99."}, {"user", "q"}});
    CHECK(custom.find("Reasoning strength: 99.") != std::string::npos);
    CHECK(custom.find("Reasoning strength: 512.") == std::string::npos);
}

TEST_CASE("chat: Muse Glimmer tool definitions, atem calls and tool results match the GGUF template") {
    check_text(render(ChatFormat::MuseGlimmer, kToolsRequest), kMuseTools, "tools prompt");
    const std::string parallel = render(ChatFormat::MuseGlimmer, kParallelRequest);
    const size_t turns = parallel.find("<|eot|>") + 7;
    check_text(parallel.substr(turns), kMuseParallelTurns, "parallel tool calls and results");
}

TEST_CASE("chat: ChatML and Qwen 3.5 tool prompts match their Jinja templates") {
    const std::string qwen_system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    check_text(render(ChatFormat::ChatMl, kToolsRequest, qwen_system), kChatMlTools, "ChatML tools prompt");
    check_text(render(ChatFormat::ChatMl, kParallelRequest, qwen_system), kChatMlParallel, "ChatML parallel calls");
    check_text(render(ChatFormat::Qwen35, kParallelRequest), kQwen35Parallel, "Qwen 3.5 parallel calls");
    CHECK(ChatTemplate(ChatFormat::ChatMl).supports_tools());
    CHECK(ChatTemplate(ChatFormat::MuseGlimmer).supports_tools());
    CHECK(!ChatTemplate(ChatFormat::Llama3).supports_tools());
    CHECK(ChatTemplate(ChatFormat::MuseGlimmer).supports_reasoning_effort());
    CHECK(!ChatTemplate(ChatFormat::Qwen35).supports_reasoning_effort());
}

TEST_CASE("chat: Muse Glimmer replies split into reasoning, commentary and typed atem tool calls at any chunking") {
    const std::string reply =
        " to=self<|message|>The user wants the weather.\nUse the tool.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking the weather now.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">123 Main &amp; Co</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n"
        "<atem:parameter name=\"extra\">{\"a\": [1, 2]}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Lyon</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    const Parsed p = parse_all_ways(ChatFormat::MuseGlimmer, weather_tools(), reply);
    CHECK_EQ(p.reasoning, "The user wants the weather.\nUse the tool.");
    CHECK_EQ(p.content, "Checking the weather now.");
    CHECK_EQ(p.calls.size(), 2u);
    if (p.calls.size() == 2) {
        CHECK_EQ(p.calls[0].name, "get_weather");
        // "city" is a string in the schema and stays verbatim (entities are not decoded in values);
        // "days" and "extra" are JSON.
        CHECK_EQ(p.calls[0].arguments, R"({"city":"123 Main &amp; Co","days":3,"extra":{"a":[1,2]}})");
        CHECK_EQ(p.calls[1].arguments, R"({"city":"Lyon"})");
        CHECK(p.calls[0].id.rfind("call_", 0) == 0 && p.calls[0].id != p.calls[1].id);
    }

    // Final answers to the user; generation cut inside reasoning; a reply without any header.
    const Parsed answer = parse_all_ways(ChatFormat::MuseGlimmer, {},
                                         " to=self<|message|>Simple.<|eom|><|start|>assistant to=user<|message|>"
                                         "Paris is the capital.<|eot|>");
    CHECK_EQ(answer.reasoning, "Simple.");
    CHECK_EQ(answer.content, "Paris is the capital.");
    const Parsed cut = parse_all_ways(ChatFormat::MuseGlimmer, {}, " to=self<|message|>Still thinking about");
    CHECK_EQ(cut.reasoning, "Still thinking about");
    CHECK(cut.content.empty());
    CHECK_EQ(parse_all_ways(ChatFormat::MuseGlimmer, {}, "Plain answer.").content, "Plain answer.");
    CHECK(parse_all_ways(ChatFormat::MuseGlimmer, {}, " to=us").content.empty());  // an unfinished header

    // Without tools on offer, a message to a tool stays visible content.
    const Parsed no_tools = parse_all_ways(ChatFormat::MuseGlimmer, {},
                                           " to=get_weather<|message|><atem:function_calls></atem:function_calls><|eot|>");
    CHECK_EQ(no_tools.content, "<atem:function_calls></atem:function_calls>");
    CHECK(no_tools.calls.empty());
}

TEST_CASE("chat: <think> blocks and <tool_call> JSON / XML calls parse at any chunking") {
    const std::vector<ChatTool> tools = weather_tools();
    const Parsed json_call = parse_all_ways(
        ChatFormat::ChatMl, tools,
        "<think>\nLet me think.\n</think>\n\nI'll call it.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\": \"Paris\", \"days\": 2}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "\"{\\\"city\\\": \\\"Rome\\\"}\"}\n</tool_call>");
    CHECK_EQ(json_call.reasoning, "Let me think.");
    CHECK_EQ(json_call.content, "I'll call it.");
    CHECK_EQ(json_call.calls.size(), 2u);
    if (json_call.calls.size() == 2) {
        CHECK_EQ(json_call.calls[0].arguments, R"({"city":"Paris","days":2})");
        CHECK_EQ(json_call.calls[1].arguments, R"({"city":"Rome"})");
    }

    const Parsed xml_call = parse_all_ways(ChatFormat::Qwen35, tools,
                                           "Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n42\n"
                                           "</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>");
    CHECK_EQ(xml_call.content, "Checking.");
    CHECK_EQ(xml_call.calls.size(), 1u);
    if (!xml_call.calls.empty()) CHECK_EQ(xml_call.calls[0].arguments, R"({"city":"42","days":3})");

    // Malformed calls and calls without tools on offer stay visible content.
    const Parsed bad = parse_all_ways(ChatFormat::ChatMl, tools, "<tool_call>\n{not json}\n</tool_call>");
    CHECK(bad.calls.empty());
    CHECK_EQ(bad.content, "<tool_call>\n{not json}\n</tool_call>");
    const Parsed off = parse_all_ways(ChatFormat::ChatMl, {}, "<think>x</think>y <tool_call>{\"name\": \"f\"}</tool_call>");
    CHECK_EQ(off.reasoning, "x");
    CHECK_EQ(off.content, "y <tool_call>{\"name\": \"f\"}</tool_call>");
    CHECK(off.calls.empty());
    // Text that only resembles a tag is released once it cannot become one.
    CHECK_EQ(parse_all_ways(ChatFormat::ChatMl, tools, "a <thinking> b <tool c").content, "a <thinking> b <tool c");
}

TEST_CASE("openai: requests carry tools, tool_choice, reasoning effort, tool history and sampling") {
    const openai::ChatRequest req = parse_ok(kParallelRequest);
    CHECK_EQ(req.messages.size(), 4u);
    CHECK_EQ(req.options.tools.size(), 2u);
    CHECK(req.messages[1].content.empty());
    CHECK_EQ(req.messages[1].tool_calls.size(), 2u);
    CHECK_EQ(req.messages[1].tool_calls[0].arguments, R"({"x":"1"})");    // object arguments
    CHECK_EQ(req.messages[1].tool_calls[1].arguments, R"({"y": 2.5})");  // string arguments, kept verbatim
    CHECK_EQ(req.messages[2].tool_call_id, "c1");
    CHECK_EQ(req.messages[3].name, "b_fn");
    CHECK_EQ(req.messages[3].content, "B done");  // content parts

    const auto with = [](std::string_view extra) {
        return std::string(R"({"messages": [{"role": "developer", "content": "s"}, {"role": "user", "content": "u"}], "tools": [)") +
               std::string(kWeatherTool) + ", " + std::string(kListFilesTool) + "]" + std::string(extra) + "}";
    };
    openai::ChatRequest r = parse_ok(with(R"(, "tool_choice": "none", "reasoning_effort": "low", "temperature": 0,
        "max_completion_tokens": 64, "stop": ["END"], "stream": true, "stream_options": {"include_usage": true})"));
    CHECK(r.options.tools.empty());
    CHECK(r.options.reasoning_effort == ReasoningEffort::Low);
    CHECK_EQ(r.messages[0].role, "system");
    CHECK_EQ(r.gen.sampling.temperature, 0.0f);
    CHECK_EQ(r.max_tokens, 64);
    CHECK(r.gen.stop == std::vector<std::string>({"END"}));
    CHECK(r.stream && r.include_usage);
    r = parse_ok(with(R"(, "tool_choice": {"type": "function", "function": {"name": "list_files"}}, "reasoning": {"effort": "xhigh"})"));
    CHECK_EQ(r.options.tools.size(), 1u);
    CHECK_EQ(r.options.tools[0].name, "list_files");
    CHECK(r.options.reasoning_effort == ReasoningEffort::XHigh);
    CHECK_EQ(r.options.tools[0].parameters, "{}");

    for (const std::string& bad : {std::string("{}"), std::string(R"({"messages": []})"), std::string("[1]"),
                                   with(R"(, "reasoning_effort": "extreme")"), with(R"(, "tool_choice": "sometimes")"),
                                   with(R"(, "tool_choice": {"type": "function", "function": {"name": "nope"}})"),
                                   std::string(R"({"messages": [{"content": "no role"}]})")}) {
        openai::ChatRequest out;
        if (openai::parse_chat_request(bad, out).empty()) fail(__FILE__, __LINE__, "accepted " + bad);
    }
    {
        // "required" cannot be enforced, so it is refused rather than treated as "auto".
        openai::ChatRequest out;
        CHECK_EQ(openai::parse_chat_request(with(R"(, "tool_choice": "required")"), out),
                 "tool_choice 'required' is not supported; use 'auto', 'none', or a specific function");
    }

    const std::vector<ChatToolCall> calls = {{"call_1", "f", "{\"a\":1}"}, {"call_2", "g", "{}"}};
    CHECK_EQ(openai::tool_calls_json(calls, 0, false).dump(),
             R"([{"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},)"
             R"({"id":"call_2","type":"function","function":{"name":"g","arguments":"{}"}}])");
    CHECK_EQ(openai::tool_calls_json({calls[1]}, 1, true).dump(),
             R"([{"index":1,"id":"call_2","type":"function","function":{"name":"g","arguments":"{}"}}])");

    CHECK(parse_reasoning_effort("medium") == ReasoningEffort::Medium);
    CHECK(!parse_reasoning_effort("extreme"));
    CHECK_EQ(std::string(reasoning_effort_name(ReasoningEffort::High)), "high");
}

int main() { return run_all(); }
