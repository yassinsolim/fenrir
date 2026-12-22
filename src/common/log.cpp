#include "common/log.hpp"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <mutex>

namespace fenrir::log {
namespace {

std::atomic<bool> g_verbose{false};
std::mutex g_mutex;

void emit(const char* level, const char* fmt, va_list args) {
    char buf[2048];
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    std::lock_guard<std::mutex> lock(g_mutex);
    std::fprintf(stderr, "fenrir: %s%s\n", level, buf);
}

}  // namespace

void set_verbose(bool on) { g_verbose.store(on); }
bool verbose() { return g_verbose.load(); }

void info(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    emit("", fmt, args);
    va_end(args);
}

void warn(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    emit("warning: ", fmt, args);
    va_end(args);
}

void error(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    emit("error: ", fmt, args);
    va_end(args);
}

void debug(const char* fmt, ...) {
    if (!verbose()) return;
    va_list args;
    va_start(args, fmt);
    emit("", fmt, args);
    va_end(args);
}

}  // namespace fenrir::log
