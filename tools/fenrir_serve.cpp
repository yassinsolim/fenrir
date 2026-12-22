// fenrir-serve: OpenAI-compatible HTTP/1.1 + SSE server. The model loads on
// the first chat request (or POST /models/load) and unloads after
// --sleep-idle-seconds of inactivity (or POST /models/unload).
#include <signal.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "cli.hpp"
#include "common/log.hpp"
#include "common/timer.hpp"
#include "engine/chat.hpp"
#include "engine/transformer.hpp"
#include "server/http.hpp"
#include "server/json.hpp"
#include "server/openai.hpp"
#include "server/web_ui.hpp"

using namespace fenrir;

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: fenrir-serve -m model.gguf|model.basalt [options]\n\n"
                 "%s"
                 "  --host ADDR            listen address (default: 127.0.0.1)\n"
                 "  --port N               listen port (default: 8080)\n"
                 "  --alias NAME           model id reported to clients (default: file name)\n"
                 "  --sleep-idle-seconds N unload the model after N idle seconds, 0 = never (default: 300)\n"
                 "  --reasoning-effort L   default reasoning effort of requests without one: low | medium | high |\n"
                 "                         xhigh (models with a reasoning control; default: the template's)\n\n"
                 "endpoints: GET / (chat UI), GET /health, GET /v1/models, POST /v1/chat/completions,\n"
                 "           POST /models/load, POST /models/unload\n",
                 tools::kCommonUsage);
}

struct ServeOptions {
    tools::CommonArgs common;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string alias;
    int idle_seconds = 300;
    std::optional<ReasoningEffort> reasoning_effort;
};

std::string model_id_from_path(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    for (const std::string_view ext : {std::string_view(".gguf"), std::string_view(".basalt")}) {
        if (base.size() > ext.size() && base.compare(base.size() - ext.size(), ext.size(), ext) == 0) base.resize(base.size() - ext.size());
    }
    return base;
}

std::string random_id(const char* prefix) {
    static std::mt19937_64 rng{std::random_device{}()};
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%016llx", prefix, static_cast<unsigned long long>(rng()));
    return buf;
}

json::Value error_body(const std::string& message, const char* type) {
    json::Value err = json::Value::object();
    err.set("message", message);
    err.set("type", type);
    json::Value body = json::Value::object();
    body.set("error", std::move(err));
    return body;
}

// Owns the (lazily loaded) model and serializes generation.
class ModelHost {
public:
    explicit ModelHost(ServeOptions options) : options_(std::move(options)) {
        id_ = options_.alias.empty() ? model_id_from_path(options_.common.model) : options_.alias;
        backend_ = tools::device_label(options_.common);
    }

    const std::string& id() const { return id_; }
    int n_ctx() const { return options_.common.n_ctx; }
    std::optional<ReasoningEffort> reasoning_effort() const { return options_.reasoning_effort; }
    bool loaded() const { return loaded_.load(); }
    const char* backend() const { return backend_; }

    // Runs fn(transformer, chat template) under the generation lock, loading
    // the model first when needed.
    template <class Fn>
    void with_model(Fn&& fn) {
        std::lock_guard<std::mutex> lock(mutex_);
        busy_.store(true);
        struct Release {
            ModelHost* host;
            ~Release() {
                host->last_used_.store(now_seconds());
                host->busy_.store(false);
            }
        } release{this};
        if (!transformer_) load_locked();
        fn(*transformer_, transformer_->chat_template());
    }

    // Loads the model now instead of on the first chat request.
    void load() {
        with_model([](Transformer&, const ChatTemplate&) {});
    }

    void unload(const char* reason) {
        std::lock_guard<std::mutex> lock(mutex_);
        unload_locked(reason);
    }

    // Unloads the model once it has been idle for options_.idle_seconds.
    [[noreturn]] void idle_loop() {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            if (options_.idle_seconds <= 0 || !loaded_.load() || busy_.load()) continue;
            if (now_seconds() - last_used_.load() < options_.idle_seconds) continue;
            std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
            if (lock.owns_lock() && transformer_ && now_seconds() - last_used_.load() >= options_.idle_seconds) {
                unload_locked("idle timeout");
            }
        }
    }

private:
    void load_locked() {
        TransformerOptions options;
        options.model_path = options_.common.model;
        options.backend = options_.common.backend;
        options.backend_options = tools::backend_options(options_.common);
        transformer_ = Transformer::load(options);
        loaded_.store(true);
        log::info("loaded %s in %.2f s on %s (chat template: %s)", transformer_->summary().c_str(),
                  transformer_->load_seconds(), transformer_->backend().description().c_str(),
                  transformer_->chat_template().name());
    }

    void unload_locked(const char* reason) {
        if (!transformer_) return;
        transformer_.reset();
        loaded_.store(false);
        log::info("unloaded model (%s)", reason);
    }

    ServeOptions options_;
    std::string id_;
    const char* backend_ = "";
    std::mutex mutex_;
    std::unique_ptr<Transformer> transformer_;
    std::atomic<bool> loaded_{false};
    std::atomic<bool> busy_{false};
    std::atomic<double> last_used_{0.0};
};

json::Value usage_json(const GenerationStats& st) {
    json::Value usage = json::Value::object();
    usage.set("prompt_tokens", st.n_prompt);
    usage.set("completion_tokens", st.n_generated);
    usage.set("total_tokens", st.n_prompt + st.n_generated);
    json::Value details = json::Value::object();
    details.set("cached_tokens", st.n_cached);
    usage.set("prompt_tokens_details", std::move(details));
    return usage;
}

json::Value timings_json(const GenerationStats& st) {
    json::Value t = json::Value::object();
    t.set("cache_n", st.n_cached);
    t.set("prompt_n", st.n_prompt - st.n_cached);
    t.set("prompt_ms", st.prefill_seconds * 1e3);
    t.set("prompt_per_second", st.prefill_tps());
    t.set("predicted_n", st.n_decode);
    t.set("predicted_ms", st.decode_seconds * 1e3);
    t.set("predicted_per_second", st.decode_tps());
    return t;
}

json::Value chunk_json(const std::string& id, int64_t created, const std::string& model, json::Value delta,
                       const char* finish_reason) {
    json::Value choice = json::Value::object();
    choice.set("index", 0);
    choice.set("delta", std::move(delta));
    choice.set("finish_reason", finish_reason != nullptr ? json::Value(finish_reason) : json::Value());
    json::Value choices = json::Value::array();
    choices.push_back(std::move(choice));
    json::Value chunk = json::Value::object();
    chunk.set("id", id);
    chunk.set("object", "chat.completion.chunk");
    chunk.set("created", created);
    chunk.set("model", model);
    chunk.set("choices", std::move(choices));
    return chunk;
}

void handle_chat(const http::Request& req, http::Connection& conn, ModelHost& host) {
    openai::ChatRequest chat;
    if (const std::string err = openai::parse_chat_request(req.body, chat); !err.empty()) {
        conn.respond_json(400, error_body(err, "invalid_request_error").dump());
        return;
    }
    if (!chat.options.reasoning_effort) chat.options.reasoning_effort = host.reasoning_effort();
    const std::string id = random_id("chatcmpl-");
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    bool streaming = false;
    try {
        host.with_model([&](Transformer& tr, const ChatTemplate& tmpl) {
            if (!tmpl.supports_tools()) chat.options.tools.clear();
            const std::string prompt = tmpl.render(chat.messages, chat.options);
            const std::vector<int32_t> tokens = tr.tokenizer().encode(prompt, tr.tokenizer().add_bos(), true);
            const int room = tr.backend().n_ctx() - static_cast<int>(tokens.size());
            if (room <= 0) {
                conn.respond_json(400, error_body("prompt is " + std::to_string(tokens.size()) +
                                                      " tokens but the context holds " + std::to_string(tr.backend().n_ctx()),
                                                  "invalid_request_error")
                                           .dump());
                return;
            }
            chat.gen.max_tokens = chat.max_tokens < 0 ? room : std::min(chat.max_tokens, room);
            chat.gen.render_special = tmpl.needs_control_tokens();
            // A client that hangs up stops the request between prefill chunks
            // and decode steps, releasing the model for the next one.
            chat.gen.should_cancel = [&conn] { return conn.peer_closed(); };
            ChatOutputParser parser(tmpl.format(), chat.options.tools);
            const auto finish_reason = [&](const GenerationStats& st) -> const char* {
                if (!parser.tool_calls().empty()) return "tool_calls";
                return st.finish_reason == "length" ? "length" : "stop";
            };

            GenerationStats st;
            if (chat.stream) {
                streaming = true;
                if (!conn.begin_events()) return;
                json::Value role = json::Value::object();
                role.set("role", "assistant");
                role.set("content", "");
                bool alive = conn.send_event(chunk_json(id, created, host.id(), std::move(role), nullptr).dump());
                size_t calls_sent = 0;
                const auto send = [&](const ChatDelta& d) {
                    if (!alive) return;
                    if (!d.reasoning.empty()) {
                        json::Value delta = json::Value::object();
                        delta.set("reasoning_content", d.reasoning);
                        alive = alive && conn.send_event(chunk_json(id, created, host.id(), std::move(delta), nullptr).dump());
                    }
                    if (!d.content.empty()) {
                        json::Value delta = json::Value::object();
                        delta.set("content", d.content);
                        alive = alive && conn.send_event(chunk_json(id, created, host.id(), std::move(delta), nullptr).dump());
                    }
                    if (!d.tool_calls.empty()) {
                        json::Value delta = json::Value::object();
                        delta.set("tool_calls", openai::tool_calls_json(d.tool_calls, calls_sent, true));
                        calls_sent += d.tool_calls.size();
                        alive = alive && conn.send_event(chunk_json(id, created, host.id(), std::move(delta), nullptr).dump());
                    }
                };
                st = tr.generate(tokens, chat.gen, [&](std::string_view text) {
                    send(parser.push(text));
                    return alive;
                });
                send(parser.finish());
                if (alive) {
                    json::Value last = chunk_json(id, created, host.id(), json::Value::object(), finish_reason(st));
                    last.set("timings", timings_json(st));
                    conn.send_event(last.dump());
                    if (chat.include_usage) {
                        json::Value usage = json::Value::object();
                        usage.set("id", id);
                        usage.set("object", "chat.completion.chunk");
                        usage.set("created", created);
                        usage.set("model", host.id());
                        usage.set("choices", json::Value::array());
                        usage.set("usage", usage_json(st));
                        conn.send_event(usage.dump());
                    }
                    conn.send_event("[DONE]");
                }
            } else {
                st = tr.generate(tokens, chat.gen, [&](std::string_view piece) {
                    parser.push(piece);
                    return true;
                });
                parser.finish();
                json::Value message = json::Value::object();
                message.set("role", "assistant");
                if (parser.content().empty() && !parser.tool_calls().empty()) {
                    message.set("content", json::Value());
                } else {
                    message.set("content", parser.content());
                }
                if (!parser.reasoning().empty()) message.set("reasoning_content", parser.reasoning());
                if (!parser.tool_calls().empty()) message.set("tool_calls", openai::tool_calls_json(parser.tool_calls(), 0, false));
                json::Value choice = json::Value::object();
                choice.set("index", 0);
                choice.set("message", std::move(message));
                choice.set("finish_reason", finish_reason(st));
                json::Value choices = json::Value::array();
                choices.push_back(std::move(choice));
                json::Value resp = json::Value::object();
                resp.set("id", id);
                resp.set("object", "chat.completion");
                resp.set("created", created);
                resp.set("model", host.id());
                resp.set("choices", std::move(choices));
                resp.set("usage", usage_json(st));
                resp.set("timings", timings_json(st));
                conn.respond_json(200, resp.dump());
            }
            log::info("chat %s: prompt %d tokens (%d cached) at %.1f tok/s, generated %d tokens at %.2f tok/s, %s%s",
                      id.c_str(), st.n_prompt, st.n_cached, st.prefill_tps(), st.n_generated, st.decode_tps(),
                      finish_reason(st), parser.tool_calls().empty() ? "" : (", " + std::to_string(parser.tool_calls().size()) + " tool call(s)").c_str());
            if (const std::optional<basalt::CacheStats> cs = tr.backend().expert_cache_stats()) {
                log::info("chat %s: experts hit rate %.1f%% since load, %.0f MiB streamed, cache %u/%u blobs", id.c_str(),
                          100.0 * cs->hit_rate(), static_cast<double>(cs->bytes_read) / (1024.0 * 1024.0), cs->slots_used,
                          cs->slots_cap);
            }
        });
    } catch (const std::exception& e) {
        log::error("chat %s: %s", id.c_str(), e.what());
        if (streaming) {
            conn.send_event(error_body(e.what(), "server_error").dump());
        } else {
            conn.respond_json(500, error_body(e.what(), "server_error").dump());
        }
    }
}

void handle(const http::Request& req, http::Connection& conn, ModelHost& host) {
    const bool get = req.method == "GET";
    const bool post = req.method == "POST";
    if ((req.path == "/" || req.path == "/index.html") && get) {
        conn.respond(200, "text/html; charset=utf-8", web::chat_page());
    } else if (req.path == "/health" && get) {
        json::Value body = json::Value::object();
        body.set("status", "ok");
        body.set("loaded", host.loaded());
        body.set("model", host.id());
        body.set("backend", host.backend());
        conn.respond_json(200, body.dump());
    } else if ((req.path == "/v1/models" || req.path == "/models") && get) {
        json::Value model = json::Value::object();
        model.set("id", host.id());
        model.set("object", "model");
        model.set("created", static_cast<int64_t>(std::time(nullptr)));
        model.set("owned_by", "fenrir");
        model.set("context_length", host.n_ctx());
        json::Value meta = json::Value::object();
        meta.set("n_ctx", host.n_ctx());
        meta.set("backend", host.backend());
        model.set("meta", std::move(meta));
        json::Value status = json::Value::object();
        status.set("value", host.loaded() ? "loaded" : "unloaded");
        model.set("status", std::move(status));
        json::Value data = json::Value::array();
        data.push_back(std::move(model));
        json::Value body = json::Value::object();
        body.set("object", "list");
        body.set("data", std::move(data));
        conn.respond_json(200, body.dump());
    } else if (req.path == "/v1/chat/completions" && post) {
        handle_chat(req, conn, host);
    } else if (req.path == "/models/load" && post) {
        try {
            host.load();
        } catch (const std::exception& e) {
            conn.respond_json(500, error_body(e.what(), "server_error").dump());
            return;
        }
        json::Value body = json::Value::object();
        body.set("status", "ok");
        body.set("loaded", true);
        conn.respond_json(200, body.dump());
    } else if (req.path == "/models/unload" && post) {
        host.unload("unload request");
        json::Value body = json::Value::object();
        body.set("status", "ok");
        body.set("loaded", false);
        conn.respond_json(200, body.dump());
    } else if (req.path == "/" || req.path == "/index.html" || req.path == "/health" || req.path == "/v1/models" ||
               req.path == "/models" || req.path == "/v1/chat/completions" || req.path == "/models/load" ||
               req.path == "/models/unload") {
        conn.respond_json(405, error_body("method not allowed", "invalid_request_error").dump());
    } else {
        conn.respond_json(404, error_body("no route for " + req.method + " " + req.path, "invalid_request_error").dump());
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        ServeOptions options;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (tools::parse_common(argc, argv, i, options.common)) continue;
            if (arg == "--host") {
                options.host = tools::next_value(argc, argv, i);
            } else if (arg == "--port") {
                options.port = tools::to_int(tools::next_value(argc, argv, i), "--port");
            } else if (arg == "--alias") {
                options.alias = tools::next_value(argc, argv, i);
            } else if (arg == "--sleep-idle-seconds") {
                options.idle_seconds = tools::to_int(tools::next_value(argc, argv, i), "--sleep-idle-seconds");
            } else if (arg == "--reasoning-effort") {
                const std::string level = tools::next_value(argc, argv, i);
                options.reasoning_effort = parse_reasoning_effort(level);
                if (!options.reasoning_effort) throw std::invalid_argument("--reasoning-effort must be low, medium, high or xhigh");
            } else if (arg == "-h" || arg == "--help") {
                usage();
                return 0;
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        if (options.common.model.empty()) {
            usage();
            return 1;
        }
        log::set_verbose(options.common.verbose);
        signal(SIGPIPE, SIG_IGN);

        http::Server server(options.host, options.port);
        ModelHost host(options);
        std::thread([&host] { host.idle_loop(); }).detach();
        log::info("listening on http://%s:%d (chat UI at /; model '%s' loads on first request; idle unload %s)",
                  options.host.c_str(), options.port, host.id().c_str(),
                  options.idle_seconds > 0 ? (std::to_string(options.idle_seconds) + " s").c_str() : "off");
        server.run([&host](const http::Request& req, http::Connection& conn) { handle(req, conn, host); });
    } catch (const std::exception& e) {
        log::error("%s", e.what());
        return 1;
    }
}
