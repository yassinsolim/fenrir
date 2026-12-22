// Minimal blocking HTTP/1.1 server over POSIX sockets: one request per
// connection, Content-Length or chunked request bodies, and Server-Sent
// Events responses. The process is stopped with a signal; the OS reclaims
// every resource.
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fenrir::http {

struct Request {
    std::string method;
    std::string path;   // without the query string
    std::string query;
    std::vector<std::pair<std::string, std::string>> headers;  // names lower-cased
    std::string body;

    std::string_view header(std::string_view name) const;
};

class Connection {
public:
    explicit Connection(int fd) : fd_(fd) {}

    // Each send returns false once the peer is gone.
    bool send_all(std::string_view data);
    bool respond(int status, std::string_view content_type, std::string_view body);
    bool respond_json(int status, std::string_view json) { return respond(status, "application/json", json); }
    bool begin_events();                    // 200 + text/event-stream headers
    bool send_event(std::string_view data);  // "data: <data>\n\n"
    // True when the client has closed its end (checked without blocking).
    bool peer_closed() const;

private:
    int fd_;
};

const char* status_text(int status);

class Server {
public:
    using Handler = std::function<void(const Request&, Connection&)>;

    // Binds and listens; throws std::runtime_error on failure.
    Server(const std::string& host, int port);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    // Accepts connections forever, handling each on its own thread.
    [[noreturn]] void run(const Handler& handler);

private:
    int listen_fd_ = -1;
};

}  // namespace fenrir::http
