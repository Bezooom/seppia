#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::url {

struct FetchOptions {
    std::size_t max_bytes = 20u * 1024u * 1024u;
    int max_redirects = 3;
    int timeout_ms = 10000;
    bool allow_http = false;
};

struct ParsedUrl {
    std::string scheme;
    std::string host;
    uint16_t port = 0;
    std::string path_and_query;
};

struct FetchResult {
    std::vector<uint8_t> body;
    std::string content_type;
    std::string final_url;
};

[[nodiscard]] ParsedUrl parse(std::string_view raw, bool allow_http = false);
[[nodiscard]] bool is_private_ip(std::string_view ip) noexcept;
[[nodiscard]] bool is_blocked_host(std::string_view host) noexcept;
[[nodiscard]] std::vector<std::string> resolve(std::string_view host, uint16_t port);
[[nodiscard]] FetchResult fetch(std::string_view raw, const FetchOptions& opts = {});

namespace detail {

using ResolveFn = std::function<std::vector<std::string>(std::string_view, uint16_t)>;

[[nodiscard]] FetchResult fetch_with(std::string_view raw, const FetchOptions& opts,
                                     ResolveFn resolver);

}  // namespace detail

}  // namespace seppia::url
