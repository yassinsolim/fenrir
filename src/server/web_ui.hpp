// The browser chat UI fenrir-serve returns for GET /: one self-contained
// HTML page (inline CSS and JS, no external resources) that talks to the
// server's own OpenAI-compatible endpoints.
#pragma once

#include <string_view>

namespace fenrir::web {

// The complete page, UTF-8 encoded.
std::string_view chat_page();

}  // namespace fenrir::web
