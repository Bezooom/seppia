#pragma once

#include "core/parse.h"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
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

inline std::string_view presented_admin_key(std::string_view x_admin_key,
                                            std::string_view x_api_key,
                                            std::string_view authorization) noexcept {
    const std::string_view admin = parse::trim_ascii(x_admin_key);
    if (!admin.empty()) return admin;
    return presented_key(x_api_key, authorization);
}

inline bool is_loopback_host(std::string_view host) noexcept {
    const std::string_view trimmed = parse::trim_ascii(host);
    if (trimmed.empty()) return false;
    if (parse::iequals_ascii(trimmed, "localhost") || trimmed == "::1" || trimmed == "[::1]") {
        return true;
    }
    int octets = 0;
    std::size_t pos = 0;
    while (pos <= trimmed.size()) {
        if (octets >= 4) return false;
        const std::size_t dot = trimmed.find('.', pos);
        const std::string_view part =
            dot == std::string_view::npos ? trimmed.substr(pos) : trimmed.substr(pos, dot - pos);
        if (part.empty() || part.size() > 3) return false;
        for (const char c : part) {
            if (c < '0' || c > '9') return false;
        }
        int val = -1;
        const auto [ptr, ec] = std::from_chars(part.data(), part.data() + part.size(), val, 10);
        if (ec != std::errc{} || ptr != part.data() + part.size() || val < 0 || val > 255) {
            return false;
        }
        if (octets == 0 && val != 127) return false;
        ++octets;
        if (dot == std::string_view::npos) break;
        pos = dot + 1;
    }
    return octets == 4;
}

namespace detail {

inline bool parse_authority(std::string_view raw, int default_port, std::string& host_out,
                            int& port_out) noexcept {
    if (raw.empty()) return false;
    if (raw.find_first_of("/?#\\@ \t\r\n") != std::string_view::npos) return false;
    std::string_view host_part;
    std::string_view port_part;
    if (raw.front() == '[') {
        const std::size_t close = raw.find(']');
        if (close == std::string_view::npos || close <= 1) return false;
        host_part = raw.substr(1, close - 1);
        if (close + 1 < raw.size()) {
            if (raw[close + 1] != ':') return false;
            port_part = raw.substr(close + 2);
            if (port_part.empty()) return false;
        }
    } else {
        const std::size_t colon = raw.find(':');
        if (colon != std::string_view::npos) {
            if (raw.find(':', colon + 1) != std::string_view::npos) return false;
            host_part = raw.substr(0, colon);
            port_part = raw.substr(colon + 1);
            if (port_part.empty()) return false;
        } else {
            host_part = raw;
        }
    }
    if (host_part.empty()) return false;
    int port = default_port;
    if (!port_part.empty()) {
        for (const char c : port_part) {
            if (c < '0' || c > '9') return false;
        }
        const auto [ptr, ec] =
            std::from_chars(port_part.data(), port_part.data() + port_part.size(), port, 10);
        if (ec != std::errc{} || ptr != port_part.data() + port_part.size() || port < 1 ||
            port > 65535) {
            return false;
        }
    }
    try {
        host_out = parse::ascii_lower(host_part);
    } catch (...) {
        return false;
    }
    port_out = port;
    return true;
}

}  // namespace detail

inline bool is_same_origin_or_absent(std::string_view origin_hdr,
                                     std::string_view host_hdr) noexcept {
    const std::string_view origin = parse::trim_ascii(origin_hdr);
    if (origin.empty()) return true;
    const std::string_view host = parse::trim_ascii(host_hdr);
    if (host.empty() || parse::iequals_ascii(origin, "null")) return false;

    int default_port = 0;
    std::string_view origin_auth;
    if (parse::starts_with_icase(origin, "http://")) {
        default_port = 80;
        origin_auth = origin.substr(7);
    } else if (parse::starts_with_icase(origin, "https://")) {
        default_port = 443;
        origin_auth = origin.substr(8);
    } else {
        return false;
    }

    std::string origin_host;
    std::string req_host;
    int origin_port = 0;
    int req_port = 0;
    if (!detail::parse_authority(origin_auth, default_port, origin_host, origin_port)) {
        return false;
    }
    if (!detail::parse_authority(host, default_port, req_host, req_port)) return false;
    return origin_host == req_host && origin_port == req_port;
}

inline bool public_route_needs_key(std::string_view path) noexcept {
    return path.starts_with("/v1/") || path == "/metrics";
}

inline bool is_admin_route(std::string_view path) noexcept {
    return path == "/admin" || path.starts_with("/admin/") || path == "/metrics" ||
           path == "/sleep" || path == "/wake";
}

inline bool has_forbidden_query_key(std::string_view query) noexcept {
    std::size_t pos = 0;
    while (pos < query.size()) {
        const std::size_t amp = query.find('&', pos);
        const std::string_view pair =
            amp == std::string_view::npos ? query.substr(pos) : query.substr(pos, amp - pos);
        const std::size_t eq = pair.find('=');
        const std::string_view name =
            eq == std::string_view::npos ? pair : pair.substr(0, eq);
        if (parse::iequals_ascii(name, "api_key") ||
            parse::iequals_ascii(name, "admin_api_key") ||
            parse::iequals_ascii(name, "admin_key") ||
            parse::iequals_ascii(name, "key") ||
            parse::iequals_ascii(name, "token")) {
            return true;
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return false;
}

}  // namespace seppia::serve
