#pragma once

#include <cstddef>
#include <functional>
#include <string_view>

namespace fenrir {

// Transparent hash so std::unordered_map<std::string, ...> can be queried with
// std::string_view without allocating.
struct StringHash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
};

}  // namespace fenrir
