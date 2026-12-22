#include "server/http.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <charconv>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace fenrir::http {
namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 64 * 1024 * 1024;
constexpr int kReceiveTimeoutSeconds = 60;

#if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;  // SO_NOSIGPIPE is set on the socket instead
#endif

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

// Parses all of `s` as an unsigned number in `base`. Rejects empty input,
// signs, trailing junk and values that do not fit in size_t.
bool parse_size(std::string_view s, int base, size_t& out) {
    if (s.empty()) return false;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out, base);
    return ec == std::errc() && end == s.data() + s.size();
}

// Buffered reads from a socket.
class SocketReader {
public:
    explicit SocketReader(int fd) : fd_(fd) {}

    std::string& buffer() { return buf_; }

    bool more() {
        char tmp[16384];
        const ssize_t n = recv(fd_, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf_.append(tmp, static_cast<size_t>(n));
        return true;
    }

    // Ensures at least `n` buffered bytes.
    bool need(size_t n) {
        while (buf_.size() < n) {
            if (!more()) return false;
        }
        return true;
    }

private:
    int fd_;
    std::string buf_;
};

// Reads one request; on failure `status` is the HTTP error to report (0 when
// the client simply went away).
bool read_request(int fd, Connection& conn, Request& req, int& status) {
    SocketReader reader(fd);
    std::string& buf = reader.buffer();
    size_t header_end = 0;
    while ((header_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxHeaderBytes) {
            status = 431;
            return false;
        }
        if (!reader.more()) {
            status = buf.empty() ? 0 : 400;
            return false;
        }
    }

    const std::string_view head(buf.data(), header_end);
    const size_t line_end = std::min(head.find("\r\n"), head.size());
    const std::string_view line = head.substr(0, line_end);
    const size_t sp1 = line.find(' ');
    const size_t sp2 = line.rfind(' ');
    if (sp1 == std::string_view::npos || sp2 == sp1) {
        status = 400;
        return false;
    }
    req.method = std::string(line.substr(0, sp1));
    const std::string_view target = line.substr(sp1 + 1, sp2 - sp1 - 1);
    const size_t q = target.find('?');
    req.path = std::string(target.substr(0, q));
    if (q != std::string_view::npos) req.query = std::string(target.substr(q + 1));

    for (size_t p = line_end + 2; p < head.size();) {
        const size_t e = std::min(head.find("\r\n", p), head.size());
        const std::string_view h = head.substr(p, e - p);
        const size_t colon = h.find(':');
        if (colon != std::string_view::npos) {
            req.headers.emplace_back(lower(trim(h.substr(0, colon))), std::string(trim(h.substr(colon + 1))));
        }
        p = e + 2;
    }
    buf.erase(0, header_end + 4);

    if (lower(req.header("expect")) == "100-continue") conn.send_all("HTTP/1.1 100 Continue\r\n\r\n");

    if (lower(req.header("transfer-encoding")).find("chunked") != std::string::npos) {
        for (;;) {
            size_t eol;
            while ((eol = buf.find("\r\n")) == std::string::npos) {
                if (buf.size() > 64 || !reader.more()) {
                    status = 400;
                    return false;
                }
            }
            // chunk-size [; chunk-extension] CRLF
            const std::string_view size_line(buf.data(), eol);
            size_t size = 0;
            if (!parse_size(trim(size_line.substr(0, size_line.find(';'))), 16, size)) {
                status = 400;
                return false;
            }
            buf.erase(0, eol + 2);
            if (size == 0) break;
            if (size > kMaxBodyBytes || req.body.size() > kMaxBodyBytes - size) {
                status = 413;
                return false;
            }
            if (!reader.need(size + 2)) {
                status = 400;
                return false;
            }
            req.body.append(buf, 0, size);
            buf.erase(0, size + 2);
        }
        return true;
    }

    const std::string_view length = req.header("content-length");
    if (!length.empty()) {
        size_t n = 0;
        if (!parse_size(trim(length), 10, n)) {
            status = 400;
            return false;
        }
        if (n > kMaxBodyBytes) {
            status = 413;
            return false;
        }
        if (!reader.need(n)) {
            status = 400;
            return false;
        }
        req.body = buf.substr(0, n);
    }
    return true;
}

}  // namespace

std::string_view Request::header(std::string_view name) const {
    for (const auto& [k, v] : headers) {
        if (k == name) return v;
    }
    return {};
}

const char* status_text(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Unknown";
    }
}

bool Connection::send_all(std::string_view data) {
    while (!data.empty()) {
        const ssize_t n = send(fd_, data.data(), data.size(), kSendFlags);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}

bool Connection::respond(int status, std::string_view content_type, std::string_view body) {
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n";
    head += "Content-Type: ";
    head += content_type;
    head += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
    return send_all(head) && send_all(body);
}

bool Connection::begin_events() {
    return send_all(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\nConnection: close\r\n\r\n");
}

bool Connection::send_event(std::string_view data) {
    std::string frame;
    frame.reserve(data.size() + 8);
    frame += "data: ";
    frame += data;
    frame += "\n\n";
    return send_all(frame);
}

bool Connection::peer_closed() const {
    pollfd p{fd_, POLLIN, 0};
    if (poll(&p, 1, 0) <= 0) return false;
    if ((p.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
    char c;
    const ssize_t n = recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

Server::Server(const std::string& host, int port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    if (const int rc = getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res); rc != 0) {
        throw std::runtime_error("cannot resolve " + host + ": " + gai_strerror(rc));
    }
    std::string error = "no usable address";
    for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        const int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        const int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, 64) == 0) {
            listen_fd_ = fd;
            break;
        }
        error = std::strerror(errno);
        close(fd);
    }
    freeaddrinfo(res);
    if (listen_fd_ < 0) throw std::runtime_error("cannot listen on " + host + ":" + port_str + ": " + error);
}

Server::~Server() {
    if (listen_fd_ >= 0) close(listen_fd_);
}

void Server::run(const Handler& handler) {
    for (;;) {
        const int fd = accept(listen_fd_, nullptr, nullptr);
        if (fd < 0) continue;
        const int one = 1;
#if defined(SO_NOSIGPIPE)
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        timeval tv{};
        tv.tv_sec = kReceiveTimeoutSeconds;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        std::thread([fd, &handler] {
            Connection conn(fd);
            Request req;
            int status = 0;
            if (read_request(fd, conn, req, status)) {
                handler(req, conn);
            } else if (status != 0) {
                conn.respond_json(status, std::string("{\"error\":{\"message\":\"") + status_text(status) + "\"}}");
            }
            close(fd);
        }).detach();
    }
}

}  // namespace fenrir::http
