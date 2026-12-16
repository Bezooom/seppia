#pragma once

#include "core/parse.h"

#include <cstddef>
#include <string_view>

namespace seppia::serve {

inline bool keys_match(std::string_view presented, std::string_view expected) noexcept {
    volatile unsigned char diff = (presented.size() == expected.size()) ? 0 : 1;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const unsigned char e = static_cast<unsigned char>(expected[i]);
        const unsigned char p =
            i < presented.size() ? static_cast<unsigned char>(presented[i]) : e;
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(p ^ e));
    }
    return diff == 0;
}

inline std::string_view presented_key(std::string_view x_api_key,
                                      std::string_view authorization) noexcept {
    const std::string_view direct = parse::trim_ascii(x_api_key);
    if (!direct.empty()) return direct;

    const std::string_view auth = parse::trim_ascii(authorization);
    static constexpr std::string_view k_scheme = "bearer";
    if (!parse::starts_with_icase(auth, k_scheme)) return {};
    const std::string_view rest = auth.substr(k_scheme.size());
    if (rest.empty() || (rest.front() != ' ' && rest.front() != '\t')) return {};
    return parse::trim_ascii(rest);
}

inline bool route_needs_key(std::string_view path) noexcept {
    return path.starts_with("/v1/") || path == "/sleep" || path == "/wake" || path == "/metrics";
}

}  // namespace seppia::serve
