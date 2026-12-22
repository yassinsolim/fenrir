// fenrir-run: command-line text generation and interactive terminal chat.
#include <signal.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "cli.hpp"
#include "common/log.hpp"
#include "common/timer.hpp"
#include "engine/chat.hpp"
#include "engine/transformer.hpp"
#include "server/json.hpp"
#include "server/openai.hpp"

using namespace fenrir;

namespace {

constexpr int kChatDefaultMaxTokens = 1024;

void usage() {
    std::fprintf(stderr,
                 "usage: fenrir-run -m model.gguf|model.basalt [-p \"prompt\"] [options]\n"
                 "       without -p (or with -I), fenrir-run starts an interactive chat\n\n"
                 "%s"
                 "  -p, --prompt TEXT      prompt text (one-shot generation)\n"
                 "  -f, --file PATH        read the prompt from a file\n"
                 "  -I, --interactive      interactive chat; -p/-f becomes the first message\n"
                 "  -n, --n-predict N      tokens to generate (default: 128; chat: 1024 per reply, until the\n"
                 "                         context is full for reasoning models)\n"
                 "  --chat                 wrap the prompt in the model's chat template (reasoning goes to stderr)\n"
                 "  --system TEXT          system message for --chat and interactive chat\n"
                 "  --reasoning-effort L   low | medium | high | xhigh, for models with a reasoning control\n"
                 "                         (Muse Glimmer; default: the template's, xhigh)\n"
                 "  --temp T               temperature; 0 = greedy (default: 0.8)\n"
                 "  --top-k N              top-k filter, 0 = off (default: 40)\n"
                 "  --top-p P              nucleus filter, 1 = off (default: 0.95)\n"
                 "  --seed N               sampling seed (default: random)\n"
                 "  --ignore-eos           keep generating past end-of-generation tokens\n"
                 "  --no-color             plain chat output (also: NO_COLOR, TERM=dumb, non-terminal stdout)\n",
                 tools::kCommonUsage);
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ---------------------------------------------------------------------------
// Interactive chat

volatile std::sig_atomic_t g_interrupted = 0;

void on_sigint(int) { g_interrupted = 1; }

// SIGINT without SA_RESTART: Ctrl+C cancels a reply and interrupts a pending
// read instead of killing the process.
void install_sigint_handler() {
    struct sigaction sa {};
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
}

bool color_wanted(bool no_color_flag) {
    if (no_color_flag) return false;
    if (const char* nc = std::getenv("NO_COLOR"); nc != nullptr && nc[0] != '\0') return false;
    if (const char* term = std::getenv("TERM"); term != nullptr && std::string_view(term) == "dumb") return false;
    return isatty(STDOUT_FILENO) != 0;
}

int terminal_columns() {
    winsize ws{};
    if (isatty(STDOUT_FILENO) && ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        return std::clamp(static_cast<int>(ws.ws_col), 32, 120);
    }
    return 80;
}

// ANSI SGR sequences that collapse to "" when color is off.
struct Palette {
    bool on = false;
    const char* reset() const { return on ? "\033[0m" : ""; }
    const char* bold() const { return on ? "\033[1m" : ""; }
    const char* dim() const { return on ? "\033[2m" : ""; }
    const char* accent() const { return on ? "\033[1;36m" : ""; }
    const char* label() const { return on ? "\033[36m" : ""; }
    const char* user() const { return on ? "\033[1;32m" : ""; }
    const char* good() const { return on ? "\033[32m" : ""; }
    const char* warn() const { return on ? "\033[33m" : ""; }
    const char* bad() const { return on ? "\033[31m" : ""; }
};

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

std::string strf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
std::string strf(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return buf;
}

enum class ReadStatus { Line, Eof, Interrupted };

// Reads one line from stdin without its newline.
ReadStatus read_line(std::string& out) {
    out.clear();
    char buf[4096];
    for (;;) {
        errno = 0;
        if (std::fgets(buf, sizeof(buf), stdin) == nullptr) {
            const bool interrupted = g_interrupted != 0 || errno == EINTR;
            clearerr(stdin);
            if (interrupted) return ReadStatus::Interrupted;
            return out.empty() ? ReadStatus::Eof : ReadStatus::Line;
        }
        out += buf;
        if (!out.empty() && out.back() == '\n') {
            out.pop_back();
            return ReadStatus::Line;
        }
    }
}

struct SessionTotals {
    int turns = 0;
    long prompt_tokens = 0;  // evaluated, not reused from the cache
    long cached_tokens = 0;
    long generated_tokens = 0;
    long decode_steps = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
};

class ChatRepl {
public:
    ChatRepl(Transformer& tr, Palette pal, std::string system, GenerationParams gen, int max_tokens,
             std::optional<ReasoningEffort> effort)
        : tr_(tr),
          tmpl_(tr.chat_template()),
          pal_(pal),
          system_(std::move(system)),
          gen_(std::move(gen)),
          max_tokens_(max_tokens),
          effort_(effort) {
        gen_.render_special = tmpl_.needs_control_tokens();
    }

    int run(const std::string& first_message) {
        print_header();
        if (!first_message.empty()) {
            std::printf("\n%s> %s%s\n", pal_.user(), pal_.reset(), first_message.c_str());
            turn(first_message);
        }
        bool armed_exit = false;  // a second Ctrl+C at an empty prompt quits
        for (;;) {
            std::string input;
            switch (read_input(input)) {
                case ReadStatus::Eof:
                    std::printf("\n");
                    return 0;
                case ReadStatus::Interrupted:
                    if (armed_exit) {
                        std::printf("\n");
                        return 0;
                    }
                    armed_exit = true;
                    std::printf("\n%s(Ctrl+C again, Ctrl+D or /quit to exit)%s\n", pal_.dim(), pal_.reset());
                    continue;
                case ReadStatus::Line:
                    break;
            }
            armed_exit = false;
            const std::string_view line = trim(input);
            if (line.empty()) continue;
            if (line.front() == '/') {
                if (!command(line)) return 0;
                continue;
            }
            turn(std::string(line));
        }
    }

private:
    // Prompts and reads one message; a trailing backslash continues it on
    // the next line.
    ReadStatus read_input(std::string& message) {
        message.clear();
        std::printf("\n%s> %s", pal_.user(), pal_.reset());
        std::fflush(stdout);
        g_interrupted = 0;
        for (;;) {
            std::string line;
            const ReadStatus st = read_line(line);
            if (st != ReadStatus::Line) return st;
            if (!stdin_tty_) std::printf("%s\n", line.c_str());  // keep piped transcripts readable
            const bool more = !line.empty() && line.back() == '\\';
            if (more) line.pop_back();
            message += line;
            if (!more) return ReadStatus::Line;
            message += '\n';
            std::printf("%s. %s", pal_.dim(), pal_.reset());
            std::fflush(stdout);
        }
    }

    void rule() const {
        std::printf("%s%s%s\n", pal_.dim(), std::string(static_cast<size_t>(std::min(terminal_columns(), 72)), '-').c_str(),
                    pal_.reset());
    }

    void field(const char* name, const std::string& value) const {
        std::printf("%s%-10s%s%s\n", pal_.label(), name, pal_.reset(), value.c_str());
    }

    std::string sampling_summary() const {
        const SamplerParams& sp = gen_.sampling;
        std::string s = sp.temperature <= 0.0f ? std::string("greedy") : strf("temp %.2f", static_cast<double>(sp.temperature));
        s += strf(" | top-p %.2f | top-k %d | max ", static_cast<double>(sp.top_p), sp.top_k);
        s += max_tokens_ > 0 ? std::to_string(max_tokens_) + " tokens" : std::string("until context is full");
        return s;
    }

    void print_header() const {
        std::printf("\n%sfenrir%s %schat%s\n", pal_.accent(), pal_.reset(), pal_.dim(), pal_.reset());
        rule();
        field("model", tr_.summary());
        field("backend", tr_.backend().description());
        field("context", strf("%d tokens | template %s | loaded in %.2f s", tr_.backend().n_ctx(), tmpl_.name(),
                                tr_.load_seconds()));
        field("sampling", sampling_summary());
        if (tmpl_.supports_reasoning_effort()) field("reasoning", reasoning_summary());
        if (!system_.empty()) field("system", system_);
        rule();
        std::printf("%s/help for commands | end a line with \\ to continue it | Ctrl+C stops a reply | Ctrl+D quits%s\n",
                    pal_.dim(), pal_.reset());
    }

    std::string reasoning_summary() const {
        return std::string(effort_ ? reasoning_effort_name(*effort_) : "xhigh (template default)") +
               " | replies show their reasoning dimmed";
    }

    void print_help() const {
        static const char* const kCommands[][2] = {
            {"/help", "show this help"},
            {"/clear", "forget the conversation and reset the KV cache"},
            {"/system [TEXT|-]", "show, set or (with -) remove the system prompt"},
            {"/reasoning [LEVEL]", "show or set the reasoning effort: low, medium, high or xhigh"},
            {"/temp [T]", "show or set the temperature (0 = greedy)"},
            {"/max-tokens [N]", "show or set the reply limit (0 = until the context is full)"},
            {"/compact", "replace the conversation with a summary written by the model"},
            {"/save PATH", "write the conversation to a JSON file (OpenAI messages)"},
            {"/load PATH", "continue a conversation saved with /save"},
            {"/stats", "session throughput, KV cache and memory"},
            {"/quit", "exit (also /exit, Ctrl+D)"},
        };
        for (const auto& c : kCommands) std::printf("  %s%-19s%s %s\n", pal_.label(), c[0], pal_.reset(), c[1]);
        std::printf("%s  End a line with \\ to write several lines; Ctrl+C stops a reply.%s\n", pal_.dim(), pal_.reset());
    }

    void note(const char* color, const std::string& text) const {
        std::printf("%s%s%s\n", color, text.c_str(), pal_.reset());
    }

    // Returns false to exit.
    bool command(std::string_view line) {
        const size_t sp = line.find_first_of(" \t");
        const std::string_view name = line.substr(0, sp);
        const std::string arg(sp == std::string_view::npos ? std::string_view() : trim(line.substr(sp + 1)));
        if (name == "/quit" || name == "/exit" || name == "/q") return false;
        if (name == "/help" || name == "/?") {
            print_help();
        } else if (name == "/clear") {
            tr_.reset();
            history_.clear();
            summary_.clear();
            kv_used_ = 0;
            note(pal_.good(), "conversation and KV cache cleared");
        } else if (name == "/reasoning") {
            if (!tmpl_.supports_reasoning_effort()) {
                note(pal_.dim(), std::string("the ") + tmpl_.name() + " chat template has no reasoning control");
            } else if (arg.empty()) {
                note(pal_.dim(), "reasoning effort " + reasoning_summary());
            } else if (const std::optional<ReasoningEffort> e = parse_reasoning_effort(arg)) {
                effort_ = e;
                note(pal_.good(), std::string("reasoning effort ") + reasoning_effort_name(*e) + "; it applies from the next message");
            } else {
                note(pal_.bad(), "usage: /reasoning low|medium|high|xhigh");
            }
        } else if (name == "/save") {
            save(arg);
        } else if (name == "/load") {
            load(arg);
        } else if (name == "/compact") {
            compact();
        } else if (name == "/system") {
            if (arg.empty()) {
                note(pal_.dim(), system_.empty() ? "no system prompt" : "system: " + system_);
            } else if (arg == "-") {
                system_.clear();
                note(pal_.good(), "system prompt removed");
            } else {
                system_ = arg;
                note(pal_.good(), "system prompt set; it applies from the next message");
            }
        } else if (name == "/temp") {
            if (arg.empty()) {
                note(pal_.dim(), strf("temperature %.2f", static_cast<double>(gen_.sampling.temperature)));
            } else {
                char* end = nullptr;
                const float t = std::strtof(arg.c_str(), &end);
                if (end == arg.c_str() || *end != '\0' || !std::isfinite(t) || t < 0.0f || t > 5.0f) {
                    note(pal_.bad(), "usage: /temp T with 0 <= T <= 5");
                } else {
                    gen_.sampling.temperature = t;
                    note(pal_.good(), t <= 0.0f ? std::string("temperature 0 (greedy)")
                                                : strf("temperature %.2f", static_cast<double>(t)));
                }
            }
        } else if (name == "/max-tokens") {
            if (arg.empty()) {
                note(pal_.dim(), max_tokens_ > 0 ? strf("max tokens %d", max_tokens_)
                                                 : std::string("max tokens: until the context is full"));
            } else {
                char* end = nullptr;
                const long n = std::strtol(arg.c_str(), &end, 10);
                if (end == arg.c_str() || *end != '\0' || n < 0 || n > 1 << 20) {
                    note(pal_.bad(), "usage: /max-tokens N with N >= 0 (0 = until the context is full)");
                } else {
                    max_tokens_ = static_cast<int>(n);
                    note(pal_.good(), max_tokens_ > 0 ? strf("max tokens %d", max_tokens_)
                                                      : std::string("max tokens: until the context is full"));
                }
            }
        } else if (name == "/stats") {
            print_stats();
        } else {
            note(pal_.warn(), "unknown command " + std::string(name) + " (/help lists commands)");
        }
        return true;
    }

    // The system prompt with the /compact summary of earlier turns.
    std::string system_message() const {
        if (summary_.empty()) return system_;
        return (system_.empty() ? std::string() : system_ + "\n\n") + "Summary of the conversation so far:\n" + summary_;
    }

    // The prompt's messages. Earlier replies leave their reasoning out: it
    // would crowd the context, and the model reasons afresh every turn.
    std::vector<ChatMessage> conversation() const {
        std::vector<ChatMessage> messages;
        messages.reserve(history_.size() + 1);
        if (const std::string system = system_message(); !system.empty()) messages.push_back({"system", system});
        for (const ChatMessage& m : history_) {
            messages.push_back(m);
            messages.back().reasoning.clear();
        }
        return messages;
    }

    ChatOptions chat_options() const {
        ChatOptions o;
        o.reasoning_effort = effort_;
        return o;
    }

    std::vector<int32_t> encode(const std::vector<ChatMessage>& messages, const ChatOptions& options) const {
        return tr_.tokenizer().encode(tmpl_.render(messages, options), tr_.tokenizer().add_bos(), true);
    }

    std::vector<int32_t> encode_conversation() const { return encode(conversation(), chat_options()); }

    // Streams a reply: reasoning dimmed, then the answer. Fills `parser`.
    struct Shown {
        enum class Part { None, Reasoning, Content } part = Part::None;
        bool newline = true;  // the last printed character ends a line
    };
    void show(const ChatDelta& d, Shown& shown) const {
        if (!d.reasoning.empty()) {
            if (shown.part == Shown::Part::Content) std::fputs("\n\n", stdout);
            if (shown.part != Shown::Part::Reasoning) std::fputs(pal_.dim(), stdout);
            shown.part = Shown::Part::Reasoning;
            std::fwrite(d.reasoning.data(), 1, d.reasoning.size(), stdout);
            shown.newline = d.reasoning.back() == '\n';
        }
        if (!d.content.empty()) {
            if (shown.part == Shown::Part::Reasoning) std::printf("%s\n\n", pal_.reset());
            shown.part = Shown::Part::Content;
            std::fwrite(d.content.data(), 1, d.content.size(), stdout);
            shown.newline = d.content.back() == '\n';
        }
        std::fflush(stdout);
    }

    void save(const std::string& path) const {
        if (path.empty()) {
            note(pal_.bad(), "usage: /save PATH");
            return;
        }
        json::Value messages = json::Value::array();
        std::vector<ChatMessage> all;
        if (const std::string system = system_message(); !system.empty()) all.push_back({"system", system});
        all.insert(all.end(), history_.begin(), history_.end());
        for (const ChatMessage& m : all) {
            json::Value msg = json::Value::object();
            msg.set("role", m.role);
            msg.set("content", m.content);
            if (!m.reasoning.empty()) msg.set("reasoning_content", m.reasoning);
            messages.push_back(std::move(msg));
        }
        json::Value doc = json::Value::object();
        doc.set("model", tr_.summary());
        if (effort_) doc.set("reasoning_effort", reasoning_effort_name(*effort_));
        doc.set("messages", std::move(messages));
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << doc.dump_spaced() << "\n";
        if (!out) {
            note(pal_.bad(), "cannot write " + path);
            return;
        }
        note(pal_.good(), strf("saved %zu messages to %s", all.size(), path.c_str()));
    }

    void load(const std::string& path) {
        if (path.empty()) {
            note(pal_.bad(), "usage: /load PATH");
            return;
        }
        std::string text;
        try {
            text = read_file(path);
        } catch (const std::exception& e) {
            note(pal_.bad(), e.what());
            return;
        }
        // A saved document, or a bare messages array.
        const size_t first = text.find_first_not_of(" \t\r\n");
        if (first != std::string::npos && text[first] == '[') text = "{\"messages\": " + text + "}";
        openai::ChatRequest req;
        if (const std::string err = openai::parse_chat_request(text, req); !err.empty()) {
            note(pal_.bad(), path + ": " + err);
            return;
        }
        std::vector<ChatMessage>& messages = req.messages;
        system_.clear();
        if (!messages.empty() && messages.front().role == "system") {
            system_ = messages.front().content;
            messages.erase(messages.begin());
        }
        history_ = std::move(messages);
        summary_.clear();
        if (req.options.reasoning_effort) effort_ = req.options.reasoning_effort;
        kv_used_ = 0;
        note(pal_.good(), strf("loaded %zu messages from %s", history_.size(), path.c_str()));
    }

    // Asks the model for a summary of the conversation, which then stands in
    // for it (in the system message) so the context starts nearly empty.
    void compact() {
        if (history_.empty()) {
            note(pal_.dim(), "nothing to compact");
            return;
        }
        std::vector<ChatMessage> messages = conversation();
        messages.push_back({"user",
                            "Write a concise summary of our conversation above for your own future reference: its "
                            "topics and every fact, decision and open question that matters, ending with what I asked "
                            "for most recently. Do not mention this request. Write only the summary."});
        ChatOptions options = chat_options();
        options.reasoning_effort = ReasoningEffort::Low;
        const std::vector<int32_t> tokens = encode(messages, options);
        const int n_ctx = tr_.backend().n_ctx();
        if (static_cast<int>(tokens.size()) + 64 >= n_ctx) {
            note(pal_.bad(), "the conversation no longer fits the context; /clear or /save it instead");
            return;
        }
        GenerationParams gen = gen_;
        gen.max_tokens = std::min(1024, n_ctx - static_cast<int>(tokens.size()));
        ChatOutputParser parser(tmpl_.format(), {});
        note(pal_.dim(), strf("summarizing %zu messages...", history_.size()));
        g_interrupted = 0;
        GenerationStats st;
        try {
            st = tr_.generate(tokens, gen, [&](std::string_view piece) {
                parser.push(piece);
                return g_interrupted == 0;
            });
        } catch (const std::exception& e) {
            note(pal_.bad(), std::string("error: ") + e.what());
            return;
        }
        parser.finish();
        if (st.finish_reason == "cancelled" || g_interrupted != 0 || parser.content().empty()) {
            g_interrupted = 0;
            note(pal_.warn(), "compaction stopped; the conversation is unchanged");
            return;
        }
        const size_t before = history_.size();
        summary_ = parser.content();
        history_.clear();
        kv_used_ = 0;
        note(pal_.dim(), summary_);
        note(pal_.good(), strf("compacted %zu messages into a %zu-character summary (%d tokens)", before, summary_.size(),
                               st.n_generated));
    }

    std::string kv_bar(int used, int total, int width) const {
        const double frac = total > 0 ? std::clamp(static_cast<double>(used) / total, 0.0, 1.0) : 0.0;
        const int filled = used > 0 ? std::max(1, static_cast<int>(std::lround(frac * width))) : 0;
        const char* color = frac < 0.6 ? pal_.good() : frac < 0.85 ? pal_.warn() : pal_.bad();
        std::string bar = "[";
        bar += color;
        bar.append(static_cast<size_t>(filled), '#');
        bar += pal_.reset();
        bar += pal_.dim();
        bar.append(static_cast<size_t>(width - filled), '-');
        bar += "]";
        return bar + strf(" %d/%d", used, total);
    }

    // Prints dim footer segments joined by " | ", wrapping at the terminal width.
    void footer(const std::vector<std::pair<std::string, int>>& parts) const {
        const int width = terminal_columns();
        std::string out = std::string(pal_.dim()) + "  ";
        int col = 2;
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto& [text, visible] = parts[i];
            if (i > 0) {
                if (col + 3 + visible > width) {
                    out += "\n  ";
                    col = 2;
                } else {
                    out += " | ";
                    col += 3;
                }
            }
            out += text;
            out += pal_.dim();  // segments may reset the color
            col += visible;
        }
        out += pal_.reset();
        std::printf("%s\n", out.c_str());
    }

    void turn(const std::string& message) {
        history_.push_back({"user", message});
        const int n_ctx = tr_.backend().n_ctx();
        const int reserve = std::min(n_ctx / 4, max_tokens_ > 0 ? max_tokens_ : 512);

        // Drop the oldest messages until the prompt leaves room for a reply.
        std::vector<int32_t> tokens = encode_conversation();
        int dropped = 0;
        while (static_cast<int>(tokens.size()) + reserve > n_ctx && history_.size() > 1) {
            history_.erase(history_.begin());
            ++dropped;
            if (history_.size() > 1 && history_.front().role == "assistant") {
                history_.erase(history_.begin());
                ++dropped;
            }
            tokens = encode_conversation();
        }
        if (static_cast<int>(tokens.size()) >= n_ctx) {
            note(pal_.bad(), strf("message is %zu tokens but the context holds %d (raise --ctx)", tokens.size(), n_ctx));
            history_.pop_back();
            return;
        }
        if (dropped > 0) note(pal_.dim(), strf("(dropped %d earlier message%s to fit the context)", dropped, dropped == 1 ? "" : "s"));

        const int room = n_ctx - static_cast<int>(tokens.size());
        GenerationParams gen = gen_;
        gen.max_tokens = max_tokens_ > 0 ? std::min(max_tokens_, room) : room;

        // A transient status line until the first token arrives, erased with
        // spaces so it also works on terminals without ANSI support.
        const std::string status = isatty(STDOUT_FILENO) != 0 ? strf("reading a %zu-token prompt...", tokens.size()) : "";
        bool spinner = !status.empty();
        std::printf("\n%s%s%s", pal_.dim(), status.c_str(), pal_.reset());
        std::fflush(stdout);
        const std::string erase = "\r" + std::string(status.size(), ' ') + "\r";

        ChatOutputParser parser(tmpl_.format(), {});
        Shown shown;
        const std::optional<basalt::CacheStats> cache0 = tr_.backend().expert_cache_stats();
        const double t0 = now_seconds();
        GenerationStats st;
        g_interrupted = 0;
        try {
            st = tr_.generate(tokens, gen, [&](std::string_view piece) {
                const ChatDelta d = parser.push(piece);
                if (spinner && !d.empty()) {
                    std::fputs(erase.c_str(), stdout);
                    spinner = false;
                }
                show(d, shown);
                return g_interrupted == 0;
            });
        } catch (const std::exception& e) {
            if (spinner) std::fputs(erase.c_str(), stdout);
            std::fputs(pal_.reset(), stdout);
            clearerr(stdout);
            note(pal_.bad(), std::string("error: ") + e.what());
            history_.pop_back();
            tr_.reset();
            kv_used_ = 0;
            return;
        }
        const ChatDelta rest = parser.finish();
        if (spinner && !rest.empty()) {
            std::fputs(erase.c_str(), stdout);
            spinner = false;
        }
        show(rest, shown);
        const double elapsed = now_seconds() - t0;
        if (spinner) std::fputs(erase.c_str(), stdout);
        if (shown.part == Shown::Part::Reasoning) std::fputs(pal_.reset(), stdout);
        clearerr(stdout);
        const bool cancelled = st.finish_reason == "cancelled" || g_interrupted != 0;
        g_interrupted = 0;

        if (!shown.newline) std::fputc('\n', stdout);
        if (cancelled) note(pal_.warn(), "[stopped]");
        if (parser.content().empty()) {
            history_.pop_back();  // nothing was answered
            if (!cancelled && !parser.reasoning().empty()) {
                note(pal_.warn(), "the reply ended while reasoning (/max-tokens or /reasoning low)");
            }
        } else {
            ChatMessage answer("assistant", parser.content());
            answer.reasoning = parser.reasoning();
            history_.push_back(std::move(answer));
        }

        kv_used_ = st.n_prompt + st.n_decode;
        totals_.turns += 1;
        totals_.prompt_tokens += st.n_prompt - st.n_cached;
        totals_.cached_tokens += st.n_cached;
        totals_.generated_tokens += st.n_generated;
        totals_.decode_steps += st.n_decode;
        totals_.prefill_seconds += st.prefill_seconds;
        totals_.decode_seconds += st.decode_seconds;

        std::vector<std::pair<std::string, int>> parts;
        auto add = [&parts](std::string text) {
            const int visible = static_cast<int>(text.size());
            parts.emplace_back(std::move(text), visible);
        };
        std::string prefill = strf("prefill %.1f tok/s (%d tok", st.prefill_tps(), st.n_prompt - st.n_cached);
        if (st.n_cached > 0) prefill += strf(", %d cached", st.n_cached);
        add(prefill + ")");
        add(strf("decode %.2f tok/s (%d tok)", st.decode_tps(), st.n_generated));
        if (const std::optional<basalt::CacheStats> cache1 = tr_.backend().expert_cache_stats(); cache0 && cache1) {
            const uint64_t hits = cache1->hits - cache0->hits, misses = cache1->misses - cache0->misses;
            add(strf("experts %.0f%% cached, %.0f MiB read", hits + misses > 0 ? 100.0 * hits / (hits + misses) : 0.0,
                     static_cast<double>(cache1->bytes_read - cache0->bytes_read) / (1024.0 * 1024.0)));
        }
        constexpr int kBarWidth = 12;
        const std::string bar = kv_bar(kv_used_, n_ctx, kBarWidth);
        parts.emplace_back("KV " + bar, 3 + kBarWidth + 2 + static_cast<int>(strf(" %d/%d", kv_used_, n_ctx).size()));
        add(strf("%.1f s", elapsed));
        footer(parts);
        if (!cancelled && st.finish_reason == "length") {
            note(pal_.warn(), gen.max_tokens == room ? "  context is full: /clear to start over or raise --ctx"
                                                     : "  reply hit the token limit (/max-tokens to raise it)");
        }
    }

    void print_stats() const {
        const int n_ctx = tr_.backend().n_ctx();
        const double prefill_tps = totals_.prefill_seconds > 0 ? totals_.prompt_tokens / totals_.prefill_seconds : 0.0;
        const double decode_tps = totals_.decode_seconds > 0 ? totals_.decode_steps / totals_.decode_seconds : 0.0;
        const double gbps = decode_tps * static_cast<double>(tr_.backend().decode_bytes()) / 1e9;
        field("turns", strf("%d (%zu messages in the conversation)", totals_.turns, history_.size()));
        field("prefill", strf("%ld tokens in %.2f s (%.1f tok/s), %ld reused from the cache", totals_.prompt_tokens,
                                totals_.prefill_seconds, prefill_tps, totals_.cached_tokens));
        field("decode", strf("%ld tokens in %.2f s (%.2f tok/s, %.1f GB/s effective)", totals_.generated_tokens,
                               totals_.decode_seconds, decode_tps, gbps));
        field("KV cache", kv_bar(kv_used_, n_ctx, 20) + pal_.reset());
        field("memory", strf("%.1f MiB held by the backend", static_cast<double>(tr_.backend().memory_bytes()) / (1024.0 * 1024.0)));
        if (const std::optional<basalt::CacheStats> cs = tr_.backend().expert_cache_stats()) {
            const long tokens = std::max(1L, totals_.prompt_tokens + totals_.decode_steps);
            field("experts", strf("LRU cache %u/%u blobs in %.0f MiB, hit rate %.1f%% (%llu hits, %llu misses)",
                                  cs->slots_used, cs->slots_cap, static_cast<double>(cs->slab_bytes) / (1024.0 * 1024.0),
                                  100.0 * cs->hit_rate(), static_cast<unsigned long long>(cs->hits),
                                  static_cast<unsigned long long>(cs->misses)));
            field("streamed", strf("%.1f MiB from storage since load, %.1f MiB per token this session",
                                   static_cast<double>(cs->bytes_read) / (1024.0 * 1024.0),
                                   static_cast<double>(cs->bytes_read) / (1024.0 * 1024.0) / static_cast<double>(tokens)));
        }
        field("template", tmpl_.name());
        if (tmpl_.supports_reasoning_effort()) field("reasoning", reasoning_summary());
        field("sampling", sampling_summary());
        field("system", system_.empty() ? std::string("(none)") : system_);
        if (!summary_.empty()) field("summary", strf("%zu characters from /compact stand in for earlier turns", summary_.size()));
    }

    Transformer& tr_;
    ChatTemplate tmpl_;
    Palette pal_;
    std::string system_;
    GenerationParams gen_;
    int max_tokens_;
    std::optional<ReasoningEffort> effort_;
    std::string summary_;  // /compact: summary of the turns it replaced
    std::vector<ChatMessage> history_;
    int kv_used_ = 0;
    SessionTotals totals_;
    bool stdin_tty_ = isatty(STDIN_FILENO) != 0;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        tools::CommonArgs common;
        std::string prompt;
        std::string system;
        bool chat = false;
        bool interactive = false;
        bool n_set = false;
        bool no_color = false;
        std::optional<ReasoningEffort> effort;
        GenerationParams gen;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (tools::parse_common(argc, argv, i, common)) continue;
            if (arg == "-p" || arg == "--prompt") {
                prompt = tools::next_value(argc, argv, i);
            } else if (arg == "-f" || arg == "--file") {
                prompt = read_file(tools::next_value(argc, argv, i));
            } else if (arg == "-n" || arg == "--n-predict") {
                gen.max_tokens = tools::to_int(tools::next_value(argc, argv, i), "-n");
                n_set = true;
            } else if (arg == "--chat") {
                chat = true;
            } else if (arg == "-I" || arg == "--interactive") {
                interactive = true;
            } else if (arg == "--system") {
                system = tools::next_value(argc, argv, i);
            } else if (arg == "--reasoning-effort") {
                effort = parse_reasoning_effort(tools::next_value(argc, argv, i));
                if (!effort) throw std::invalid_argument("--reasoning-effort must be low, medium, high or xhigh");
            } else if (arg == "--temp") {
                gen.sampling.temperature = tools::to_float(tools::next_value(argc, argv, i), "--temp");
            } else if (arg == "--top-k") {
                gen.sampling.top_k = tools::to_int(tools::next_value(argc, argv, i), "--top-k");
            } else if (arg == "--top-p") {
                gen.sampling.top_p = tools::to_float(tools::next_value(argc, argv, i), "--top-p");
            } else if (arg == "--seed") {
                gen.sampling.seed = std::stoull(tools::next_value(argc, argv, i));
            } else if (arg == "--ignore-eos") {
                gen.ignore_eos = true;
            } else if (arg == "--no-color") {
                no_color = true;
            } else if (arg == "-h" || arg == "--help") {
                usage();
                return 0;
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        if (common.model.empty()) {
            usage();
            return 1;
        }
        log::set_verbose(common.verbose);

        TransformerOptions options;
        options.model_path = common.model;
        options.backend = common.backend;
        options.backend_options = tools::backend_options(common);

        if (interactive || prompt.empty()) {
            Palette pal;
            pal.on = color_wanted(no_color);
            std::printf("%sloading %s on %s...%s\n", pal.dim(), common.model.c_str(), tools::device_label(common),
                        pal.reset());
            std::fflush(stdout);
            const auto tr = Transformer::load(options);
            install_sigint_handler();
            // Reasoning models think before they answer: by default a reply may
            // fill the context rather than stop mid-thought.
            const int max_tokens = n_set ? std::max(gen.max_tokens, 0)
                                   : tr->chat_template().supports_reasoning_effort() ? 0
                                                                                      : kChatDefaultMaxTokens;
            ChatRepl repl(*tr, pal, system, gen, max_tokens, effort);
            return repl.run(prompt);
        }

        const auto tr = Transformer::load(options);
        log::info("model: %s", tr->summary().c_str());
        log::info("backend: %s, loaded in %.2f s", tr->backend().description().c_str(), tr->load_seconds());

        std::string text = prompt;
        const ChatTemplate& tmpl = tr->chat_template();
        if (chat) {
            std::vector<ChatMessage> messages;
            if (!system.empty()) messages.push_back({"system", system});
            messages.push_back({"user", prompt});
            ChatOptions chat_options;
            chat_options.reasoning_effort = effort;
            text = tmpl.render(messages, chat_options);
            gen.render_special = tmpl.needs_control_tokens();
            log::debug("chat template: %s", tmpl.name());
        }
        const std::vector<int32_t> tokens = tr->tokenizer().encode(text, tr->tokenizer().add_bos(), true);

        // --chat: the answer goes to stdout, the reasoning (dimmed on a
        // terminal) to stderr.
        ChatOutputParser parser(tmpl.format(), {});
        const bool dim_reasoning = isatty(STDERR_FILENO) != 0 && color_wanted(no_color);
        bool reasoning_shown = false;
        const auto print = [&](const ChatDelta& d) {
            if (!d.reasoning.empty()) {
                if (!reasoning_shown && dim_reasoning) std::fputs("\033[2m", stderr);
                reasoning_shown = true;
                std::fwrite(d.reasoning.data(), 1, d.reasoning.size(), stderr);
                std::fflush(stderr);
            }
            if (!d.content.empty()) {
                std::fwrite(d.content.data(), 1, d.content.size(), stdout);
                std::fflush(stdout);
            }
        };
        const GenerationStats st = tr->generate(tokens, gen, [&](std::string_view piece) {
            if (chat) {
                print(parser.push(piece));
            } else {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            return true;
        });
        if (chat) print(parser.finish());
        if (reasoning_shown) std::fputs(dim_reasoning ? "\033[0m\n" : "\n", stderr);
        std::fputc('\n', stdout);
        std::fflush(stdout);

        const double gbps = st.decode_tps() * static_cast<double>(tr->backend().decode_bytes()) / 1e9;
        log::info("prompt: %d tokens in %.3f s (%.1f tok/s)", st.n_prompt - st.n_cached, st.prefill_seconds,
                  st.prefill_tps());
        log::info("decode: %d tokens in %.3f s (%.2f tok/s, %.1f GB/s effective weight bandwidth), finish: %s",
                  st.n_decode, st.decode_seconds, st.decode_tps(), gbps, st.finish_reason.c_str());
        if (const std::optional<basalt::CacheStats> cs = tr->backend().expert_cache_stats()) {
            log::info("experts: hit rate %.1f%% (%llu hits, %llu misses), %.1f MiB streamed, cache %u/%u blobs in %.0f MiB",
                      100.0 * cs->hit_rate(), static_cast<unsigned long long>(cs->hits),
                      static_cast<unsigned long long>(cs->misses), static_cast<double>(cs->bytes_read) / (1024.0 * 1024.0),
                      cs->slots_used, cs->slots_cap, static_cast<double>(cs->slab_bytes) / (1024.0 * 1024.0));
        }
        return 0;
    } catch (const std::exception& e) {
        log::error("%s", e.what());
        return 1;
    }
}
