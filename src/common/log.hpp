// Engine logging: every line goes to stderr as `fenrir: [warning: |error: ]<text>`.
#pragma once

namespace fenrir::log {

void set_verbose(bool on);
bool verbose();

void info(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void warn(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void error(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
// Printed only when verbose logging is enabled.
void debug(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

}  // namespace fenrir::log
