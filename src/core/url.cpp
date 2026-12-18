#include "core/url.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::url {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t k_max_url_bytes = 8192;
constexpr std::size_t k_max_host_bytes = 253;
constexpr std::size_t k_max_header_bytes = 64u * 1024u;
constexpr std::size_t k_max_chunk_line_bytes = 4096;
constexpr std::size_t k_io_chunk_bytes = 16384;
constexpr std::size_t k_max_initial_reserve_bytes = 256u * 1024u;

uint32_t read_u32_be(const uint8_t* ptr) noexcept {
    return (static_cast<uint32_t>(ptr[0]) << 24) | (static_cast<uint32_t>(ptr[1]) << 16) |
           (static_cast<uint32_t>(ptr[2]) << 8) | static_cast<uint32_t>(ptr[3]);
}

bool is_private_ipv4(uint32_t ip) noexcept {
    if ((ip & 0xFF000000u) == 0x00000000u) return true;
    if ((ip & 0xFF000000u) == 0x0A000000u) return true;
    if ((ip & 0xFFC00000u) == 0x64400000u) return true;
    if ((ip & 0xFF000000u) == 0x7F000000u) return true;
    if ((ip & 0xFFFF0000u) == 0xA9FE0000u) return true;
    if ((ip & 0xFFF00000u) == 0xAC100000u) return true;
    if ((ip & 0xFFFFFF00u) == 0xC0000000u) return true;
    if ((ip & 0xFFFFFF00u) == 0xC0000200u) return true;
    if ((ip & 0xFFFF0000u) == 0xC0A80000u) return true;
    if ((ip & 0xFFFE0000u) == 0xC6120000u) return true;
    if ((ip & 0xFFFFFF00u) == 0xC6336400u) return true;
    if ((ip & 0xFFFFFF00u) == 0xCB007100u) return true;
    if ((ip & 0xF0000000u) == 0xE0000000u) return true;
    if ((ip & 0xF0000000u) == 0xF0000000u) return true;
    return false;
}

bool bytes_zero(const std::array<uint8_t, 16>& b, std::size_t begin, std::size_t end) noexcept {
    for (std::size_t i = begin; i < end; ++i) {
        if (b[i] != 0) return false;
    }
    return true;
}

bool is_private_ipv6(const std::array<uint8_t, 16>& b) noexcept {
    if (bytes_zero(b, 0, 12)) return true;
    if (bytes_zero(b, 0, 10) && b[10] == 0xFFu && b[11] == 0xFFu) {
        return is_private_ipv4(read_u32_be(b.data() + 12));
    }
    if (bytes_zero(b, 0, 8) && b[8] == 0xFFu && b[9] == 0xFFu && b[10] == 0 && b[11] == 0) {
        return true;
    }
    if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu &&
        (bytes_zero(b, 4, 12) || (b[4] == 0x00u && b[5] == 0x01u))) {
        return true;
    }
    if (b[0] == 0x01u && b[1] == 0x00u && bytes_zero(b, 2, 8)) return true;
    if (b[0] == 0x20u && b[1] == 0x01u && b[2] == 0x0Du && b[3] == 0xB8u) return true;
    if (b[0] == 0x20u && b[1] == 0x02u) return is_private_ipv4(read_u32_be(b.data() + 2));
    if ((b[0] & 0xFEu) == 0xFCu) return true;
    if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) return true;
    if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0xC0u) return true;
    if (b[0] == 0xFFu) return true;
    return false;
}

bool is_private_addr(const os::ResolvedAddr& addr) noexcept {
    return addr.is_ipv6 ? is_private_ipv6(addr.bytes) : is_private_ipv4(read_u32_be(addr.bytes.data()));
}

bool parse_ipv4_number(std::string_view part, uint64_t& out) noexcept {
    if (part.empty()) return false;
    int base = 10;
    if (part.size() >= 2 && part[0] == '0' && (part[1] == 'x' || part[1] == 'X')) {
        base = 16;
        part.remove_prefix(2);
    } else if (part.size() >= 2 && part[0] == '0') {
        base = 8;
        part.remove_prefix(1);
    }
    if (part.empty()) return false;
    uint64_t value = 0;
    for (const char ch : part) {
        uint64_t digit = 0;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<uint64_t>(ch - '0');
        } else if (base == 16 && ch >= 'a' && ch <= 'f') {
            digit = static_cast<uint64_t>(10 + (ch - 'a'));
        } else if (base == 16 && ch >= 'A' && ch <= 'F') {
            digit = static_cast<uint64_t>(10 + (ch - 'A'));
        } else {
            return false;
        }
        if (digit >= static_cast<uint64_t>(base)) return false;
        if (value > (0xFFFFFFFFull - digit) / static_cast<uint64_t>(base)) return false;
        value = value * static_cast<uint64_t>(base) + digit;
    }
    out = value;
    return true;
}

bool is_obfuscated_ipv4(std::string_view host) noexcept {
    if (host.empty()) return false;
    std::array<uint64_t, 4> parts{};
    std::size_t count = 0;
    std::size_t pos = 0;
    while (pos <= host.size()) {
        if (count >= 4) return false;
        const std::size_t dot = host.find('.', pos);
        const std::string_view piece =
            dot == std::string_view::npos ? host.substr(pos) : host.substr(pos, dot - pos);
        uint64_t num = 0;
        if (!parse_ipv4_number(piece, num)) return false;
        parts[count++] = num;
        if (dot == std::string_view::npos) break;
        pos = dot + 1;
    }
    if (count == 0) return false;
    for (std::size_t i = 0; i + 1 < count; ++i) {
        if (parts[i] > 255ull) return false;
    }
    const uint64_t max_last = (count == 1) ? 0xFFFFFFFFull
                              : (count == 2) ? 0xFFFFFFull
                              : (count == 3) ? 0xFFFFull
                                             : 0xFFull;
    if (parts[count - 1] > max_last) return false;
    return !os::parse_ip_literal(host).has_value();
}

bool last_label_all_digits(std::string_view host) noexcept {
    const std::size_t dot = host.rfind('.');
    const std::string_view tail = dot == std::string_view::npos ? host : host.substr(dot + 1);
    if (tail.empty()) return false;
    for (const char ch : tail) {
        if (ch < '0' || ch > '9') return false;
    }
    return true;
}

std::string_view strip_brackets(std::string_view s) noexcept {
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::string_view trim_ows(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

bool is_valid_dns_host(std::string_view host) noexcept {
    if (host.empty() || host.size() > k_max_host_bytes) return false;
    if (host.front() == '.') return false;
    std::size_t label_len = 0;
    for (std::size_t i = 0; i < host.size(); ++i) {
        const char ch = host[i];
        if (ch == '.') {
            if (label_len == 0) return false;
            if (host[i - 1] == '-') return false;
            label_len = 0;
            continue;
        }
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '-';
        if (!ok) return false;
        if (label_len == 0 && ch == '-') return false;
        ++label_len;
        if (label_len > 63) return false;
    }
    if (label_len > 0 && host.back() == '-') return false;
    return true;
}

uint16_t parse_port_str(std::string_view port_str) {
    if (port_str.empty() || port_str.size() > 5) {
        throw std::invalid_argument("url: invalid port");
    }
    for (const char ch : port_str) {
        if (ch < '0' || ch > '9') throw std::invalid_argument("url: invalid port");
    }
    uint32_t port = 0;
    const auto [ptr, ec] = std::from_chars(port_str.data(), port_str.data() + port_str.size(), port);
    if (ec != std::errc{} || ptr != port_str.data() + port_str.size() || port == 0 || port > 65535) {
        throw std::invalid_argument("url: port out of range");
    }
    return static_cast<uint16_t>(port);
}

std::string format_host_header(const ParsedUrl& u) {
    const bool is_v6 = u.host.find(':') != std::string::npos;
    std::string out = is_v6 ? ("[" + u.host + "]") : u.host;
    const uint16_t def_port = (u.scheme == "https") ? uint16_t{443} : uint16_t{80};
    if (u.port != def_port) {
        out += ':';
        out += std::to_string(u.port);
    }
    return out;
}

std::string canonical_url_string(const ParsedUrl& u) {
    return u.scheme + "://" + format_host_header(u) + u.path_and_query;
}

std::string resolve_redirect_target(const ParsedUrl& base, std::string_view location) {
    if (location.empty()) throw std::runtime_error("url: empty redirect location");
    const std::size_t colon = location.find(':');
    const std::size_t first_sep = location.find_first_of("/?#");
    if (location.find("://") != std::string_view::npos ||
        (colon != std::string_view::npos && (first_sep == std::string_view::npos || colon < first_sep))) {
        return std::string(location);
    }
    if (location.size() >= 2 && location[0] == '/' && location[1] == '/') {
        return base.scheme + ":" + std::string(location);
    }
    const std::string origin = base.scheme + "://" + format_host_header(base);
    if (location.front() == '/') return origin + std::string(location);
    if (location.front() == '?') {
        const std::size_t q = base.path_and_query.find('?');
        const std::string_view base_path =
            q == std::string::npos ? std::string_view(base.path_and_query)
                                   : std::string_view(base.path_and_query).substr(0, q);
        return origin + std::string(base_path) + std::string(location);
    }
    const std::size_t q = base.path_and_query.find('?');
    const std::string_view base_path =
        q == std::string::npos ? std::string_view(base.path_and_query)
                               : std::string_view(base.path_and_query).substr(0, q);
    const std::size_t slash = base_path.rfind('/');
    const std::string_view dir =
        slash == std::string_view::npos ? std::string_view("/") : base_path.substr(0, slash + 1);
    return origin + std::string(dir) + std::string(location);
}

int deadline_remaining_ms(Clock::time_point deadline) {
    const auto now = Clock::now();
    if (now >= deadline) throw std::runtime_error("url: request timed out");
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    if (ms <= 0) throw std::runtime_error("url: request timed out");
    if (ms > std::numeric_limits<int>::max()) return std::numeric_limits<int>::max();
    return static_cast<int>(ms);
}

struct Connection {
    os::SocketHandle fd = os::k_invalid_socket;
    bool use_tls = false;
    os::TlsStream tls;

    Connection() noexcept = default;
    ~Connection() noexcept {
        tls.close();
        os::close_socket(fd);
    }
    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;
    Connection(Connection&& other) noexcept
        : fd(std::exchange(other.fd, os::k_invalid_socket)),
          use_tls(std::exchange(other.use_tls, false)),
          tls(std::move(other.tls)) {}
    Connection& operator=(Connection&& other) noexcept {
        if (this != &other) {
            tls.close();
            os::close_socket(fd);
            fd = std::exchange(other.fd, os::k_invalid_socket);
            use_tls = std::exchange(other.use_tls, false);
            tls = std::move(other.tls);
        }
        return *this;
    }

    void write_all(std::span<const std::byte> data, Clock::time_point deadline) {
        if (use_tls) {
            tls.write_all(data, deadline_remaining_ms(deadline));
            return;
        }
        std::size_t sent = 0;
        while (sent < data.size()) {
            bool would_block = false;
            const int64_t n = os::send_nonblock(fd, data.subspan(sent), would_block);
            if (n > 0) {
                sent += static_cast<std::size_t>(n);
                continue;
            }
            if (n == 0) throw std::runtime_error("url: peer closed during write");
            if (!would_block) throw std::runtime_error("url: write failed");
            const int rem = deadline_remaining_ms(deadline);
            if (!os::wait_socket(fd, false, true, rem)) {
                throw std::runtime_error("url: write timed out");
            }
        }
    }

    int64_t read_some(std::span<std::byte> dst, Clock::time_point deadline) {
        if (use_tls) return tls.read_some(dst, deadline_remaining_ms(deadline));
        for (;;) {
            bool would_block = false;
            const int64_t n = os::recv_nonblock(fd, dst, would_block);
            if (n >= 0) return n;
            if (!would_block) throw std::runtime_error("url: read failed");
            const int rem = deadline_remaining_ms(deadline);
            if (!os::wait_socket(fd, true, false, rem)) {
                throw std::runtime_error("url: read timed out");
            }
        }
    }
};

struct HttpResponseHead {
    int status = 0;
    std::string location;
    std::string content_type;
    std::optional<uint64_t> content_length;
    bool is_chunked = false;
};

struct BufferedStream {
    Connection& conn;
    std::vector<uint8_t> buf;
    std::size_t pos = 0;

    std::size_t avail() const noexcept { return buf.size() - pos; }

    bool fill(Clock::time_point deadline) {
        if (pos > 0) {
            const std::size_t rem = avail();
            if (rem > 0) std::memmove(buf.data(), buf.data() + pos, rem);
            buf.resize(rem);
            pos = 0;
        }
        const std::size_t old_size = buf.size();
        buf.resize(old_size + k_io_chunk_bytes);
        const int64_t n = conn.read_some(
            std::span<std::byte>(reinterpret_cast<std::byte*>(buf.data() + old_size), k_io_chunk_bytes),
            deadline);
        buf.resize(old_size + static_cast<std::size_t>(std::max<int64_t>(0, n)));
        return n > 0;
    }

    std::string read_header_block(Clock::time_point deadline) {
        constexpr std::string_view k_delim = "\r\n\r\n";
        for (;;) {
            const std::string_view view(reinterpret_cast<const char*>(buf.data() + pos), avail());
            const std::size_t end = view.find(k_delim);
            if (end != std::string_view::npos) {
                std::string headers(view.substr(0, end));
                pos += end + k_delim.size();
                return headers;
            }
            if (avail() > k_max_header_bytes) {
                throw std::runtime_error("url: response headers exceed limit");
            }
            if (!fill(deadline)) throw std::runtime_error("url: incomplete HTTP response headers");
        }
    }

    std::string read_crlf_line(Clock::time_point deadline) {
        for (;;) {
            const std::string_view view(reinterpret_cast<const char*>(buf.data() + pos), avail());
            const std::size_t crlf = view.find("\r\n");
            if (crlf != std::string_view::npos) {
                std::string line(view.substr(0, crlf));
                pos += crlf + 2;
                return line;
            }
            if (avail() > k_max_chunk_line_bytes) {
                throw std::runtime_error("url: chunk header line exceeds limit");
            }
            if (!fill(deadline)) throw std::runtime_error("url: premature EOF in chunked body");
        }
    }

    void read_exact(std::size_t count, std::vector<uint8_t>& out, Clock::time_point deadline) {
        std::size_t remaining = count;
        while (remaining > 0) {
            if (avail() == 0 && !fill(deadline)) {
                throw std::runtime_error("url: premature EOF in response body");
            }
            const std::size_t take = std::min(remaining, avail());
            out.insert(out.end(), buf.begin() + static_cast<std::ptrdiff_t>(pos),
                       buf.begin() + static_cast<std::ptrdiff_t>(pos + take));
            pos += take;
            remaining -= take;
        }
    }

    void consume_crlf(Clock::time_point deadline) {
        while (avail() < 2) {
            if (!fill(deadline)) throw std::runtime_error("url: premature EOF after chunk");
        }
        if (buf[pos] != '\r' || buf[pos + 1] != '\n') {
            throw std::runtime_error("url: invalid chunk delimiter");
        }
        pos += 2;
    }
};

HttpResponseHead parse_response_head(std::string_view block) {
    HttpResponseHead head{};
    const std::size_t first_crlf = block.find("\r\n");
    const std::string_view status_line =
        first_crlf == std::string_view::npos ? block : block.substr(0, first_crlf);
    if (!parse::starts_with_icase(status_line, "HTTP/1.")) {
        throw std::runtime_error("url: unsupported HTTP response protocol");
    }
    const std::size_t sp1 = status_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 + 4 > status_line.size()) {
        throw std::runtime_error("url: malformed HTTP status line");
    }
    const std::string_view code_sv = status_line.substr(sp1 + 1, 3);
    int status = 0;
    const auto [cptr, cec] = std::from_chars(code_sv.data(), code_sv.data() + code_sv.size(), status);
    if (cec != std::errc{} || cptr != code_sv.data() + code_sv.size() || status < 100 || status > 599) {
        throw std::runtime_error("url: invalid HTTP status code");
    }
    head.status = status;

    std::size_t cursor = first_crlf == std::string_view::npos ? block.size() : first_crlf + 2;
    while (cursor < block.size()) {
        const std::size_t next = block.find("\r\n", cursor);
        const std::string_view line =
            next == std::string_view::npos ? block.substr(cursor) : block.substr(cursor, next - cursor);
        cursor = next == std::string_view::npos ? block.size() : next + 2;
        if (line.empty()) continue;
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            throw std::runtime_error("url: malformed HTTP response header");
        }
        const std::string_view name = line.substr(0, colon);
        const std::string_view val = trim_ows(line.substr(colon + 1));
        if (parse::iequals_ascii(name, "location")) {
            head.location = std::string(val);
        } else if (parse::iequals_ascii(name, "content-type")) {
            head.content_type = std::string(val);
        } else if (parse::iequals_ascii(name, "content-length")) {
            uint64_t len = 0;
            const auto [lptr, lec] = std::from_chars(val.data(), val.data() + val.size(), len);
            if (lec != std::errc{} || lptr != val.data() + val.size()) {
                throw std::runtime_error("url: invalid Content-Length header");
            }
            if (head.content_length.has_value() && *head.content_length != len) {
                throw std::runtime_error("url: conflicting Content-Length headers");
            }
            head.content_length = len;
        } else if (parse::iequals_ascii(name, "transfer-encoding")) {
            const std::string low = parse::ascii_lower(val);
            if (low.find("chunked") != std::string::npos) head.is_chunked = true;
        }
    }
    return head;
}

std::vector<uint8_t> read_chunked_body(BufferedStream& stream, std::size_t max_bytes,
                                       Clock::time_point deadline) {
    std::vector<uint8_t> out;
    for (;;) {
        const std::string line = stream.read_crlf_line(deadline);
        const std::size_t semi = line.find(';');
        const std::string_view size_sv = trim_ows(
            semi == std::string::npos ? std::string_view(line) : std::string_view(line).substr(0, semi));
        if (size_sv.empty()) throw std::runtime_error("url: empty chunk size");
        uint64_t chunk_len = 0;
        const auto [ptr, ec] = std::from_chars(size_sv.data(), size_sv.data() + size_sv.size(), chunk_len, 16);
        if (ec != std::errc{} || ptr != size_sv.data() + size_sv.size()) {
            throw std::runtime_error("url: invalid chunk size");
        }
        if (chunk_len == 0) return out;
        if (chunk_len > max_bytes || out.size() > max_bytes - static_cast<std::size_t>(chunk_len)) {
            throw std::runtime_error("url: response body exceeds max_bytes");
        }
        stream.read_exact(static_cast<std::size_t>(chunk_len), out, deadline);
        stream.consume_crlf(deadline);
    }
}

std::vector<uint8_t> read_response_body(BufferedStream& stream, const HttpResponseHead& head,
                                        std::size_t max_bytes, Clock::time_point deadline) {
    if (head.is_chunked) return read_chunked_body(stream, max_bytes, deadline);
    if (head.content_length.has_value()) {
        if (*head.content_length > max_bytes) {
            throw std::runtime_error("url: response Content-Length exceeds max_bytes");
        }
        const std::size_t want = static_cast<std::size_t>(*head.content_length);
        std::vector<uint8_t> out;
        out.reserve(std::min(want, k_max_initial_reserve_bytes));
        stream.read_exact(want, out, deadline);
        return out;
    }
    std::vector<uint8_t> out;
    for (;;) {
        if (stream.avail() > 0) {
            if (stream.avail() > max_bytes || out.size() > max_bytes - stream.avail()) {
                throw std::runtime_error("url: response body exceeds max_bytes");
            }
            out.insert(out.end(), stream.buf.begin() + static_cast<std::ptrdiff_t>(stream.pos),
                       stream.buf.end());
            stream.pos = stream.buf.size();
        }
        if (!stream.fill(deadline)) break;
    }
    return out;
}

Connection open_pinned_connection(const ParsedUrl& target, const std::vector<std::string>& pinned_ips,
                                  Clock::time_point deadline) {
    const bool is_ip_host = os::parse_ip_literal(target.host).has_value();
    std::string last_err = "url: connection failed";
    for (const std::string& ip : pinned_ips) {
        try {
            Connection conn;
            conn.fd = os::connect_tcp_ip(ip, target.port, deadline_remaining_ms(deadline));
            if (target.scheme == "https") {
                conn.use_tls = true;
                conn.tls = os::TlsStream::connect(conn.fd, target.host, is_ip_host,
                                                  deadline_remaining_ms(deadline));
            }
            return conn;
        } catch (const std::exception& e) {
            last_err = e.what();
            if (Clock::now() >= deadline) throw;
        }
    }
    throw std::runtime_error(last_err);
}

bool is_redirect_status(int status) noexcept {
    return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
}

void parse_authority(std::string_view authority, std::string_view scheme, std::string& host_out,
                     uint16_t& port_out) {
    if (authority.empty()) throw std::invalid_argument("url: empty host");
    if (authority.find('@') != std::string_view::npos) {
        throw std::invalid_argument("url: userinfo is forbidden");
    }
    if (authority.find('%') != std::string_view::npos) {
        throw std::invalid_argument("url: percent-encoding in authority is forbidden");
    }

    port_out = (scheme == "https") ? uint16_t{443} : uint16_t{80};
    if (authority.front() == '[') {
        const std::size_t close = authority.find(']');
        if (close == std::string_view::npos || close <= 1) {
            throw std::invalid_argument("url: malformed IPv6 literal");
        }
        const std::string_view inner = authority.substr(1, close - 1);
        const auto parsed_ip = os::parse_ip_literal(inner);
        if (!parsed_ip.has_value() || !parsed_ip->is_ipv6) {
            throw std::invalid_argument("url: invalid IPv6 address");
        }
        host_out = parsed_ip->literal;
        if (close + 1 < authority.size()) {
            if (authority[close + 1] != ':') {
                throw std::invalid_argument("url: unexpected trailing characters after IPv6 host");
            }
            port_out = parse_port_str(authority.substr(close + 2));
        }
        return;
    }

    if (authority.find('[') != std::string_view::npos ||
        authority.find(']') != std::string_view::npos) {
        throw std::invalid_argument("url: misplaced brackets in host");
    }
    const std::size_t colon = authority.find(':');
    if (colon != std::string_view::npos) {
        if (authority.find(':', colon + 1) != std::string_view::npos) {
            throw std::invalid_argument("url: unbracketed IPv6 literal");
        }
        host_out = parse::ascii_lower(authority.substr(0, colon));
        port_out = parse_port_str(authority.substr(colon + 1));
    } else {
        host_out = parse::ascii_lower(authority);
    }
    if (!is_valid_dns_host(host_out)) {
        throw std::invalid_argument("url: invalid hostname");
    }
}

}  // namespace

ParsedUrl parse(std::string_view raw, bool allow_http) {
    if (raw.empty() || raw.size() > k_max_url_bytes) {
        throw std::invalid_argument("url: empty or oversized URL");
    }
    for (const unsigned char ch : raw) {
        if (ch <= 0x1Fu || ch == 0x7Fu || ch == ' ' || ch == '\\') {
            throw std::invalid_argument("url: invalid control or whitespace character");
        }
    }
    const std::size_t sep = raw.find("://");
    if (sep == std::string_view::npos || sep == 0) {
        throw std::invalid_argument("url: missing scheme");
    }
    const std::string scheme = parse::ascii_lower(raw.substr(0, sep));
    if (scheme != "https" && !(allow_http && scheme == "http")) {
        throw std::invalid_argument("url: unsupported scheme");
    }

    const std::string_view after_scheme = raw.substr(sep + 3);
    const std::size_t frag = after_scheme.find('#');
    const std::string_view no_frag =
        frag == std::string_view::npos ? after_scheme : after_scheme.substr(0, frag);
    const std::size_t auth_end = no_frag.find_first_of("/?");
    const std::string_view authority =
        auth_end == std::string_view::npos ? no_frag : no_frag.substr(0, auth_end);
    const std::string_view rest =
        auth_end == std::string_view::npos ? std::string_view{} : no_frag.substr(auth_end);

    std::string host;
    uint16_t port = 0;
    parse_authority(authority, scheme, host, port);

    std::string path_and_query;
    if (rest.empty()) {
        path_and_query = "/";
    } else if (rest.front() == '?') {
        path_and_query = "/";
        path_and_query += rest;
    } else {
        path_and_query = std::string(rest);
    }

    return ParsedUrl{scheme, std::move(host), port, std::move(path_and_query)};
}

bool is_private_ip(std::string_view ip) noexcept {
    const std::string_view unbracketed = strip_brackets(ip);
    const auto parsed = os::parse_ip_literal(unbracketed);
    if (!parsed.has_value()) return true;
    return is_private_addr(*parsed);
}

bool is_blocked_host(std::string_view host) noexcept {
    const std::string_view unbracketed = strip_brackets(host);
    if (unbracketed.empty()) return true;
    if (const auto parsed = os::parse_ip_literal(unbracketed); parsed.has_value()) {
        return is_private_addr(*parsed);
    }
    std::string_view norm = unbracketed;
    while (!norm.empty() && norm.back() == '.') norm.remove_suffix(1);
    if (norm.empty()) return true;
    if (parse::iequals_ascii(norm, "localhost") || parse::ends_with_icase(norm, ".localhost") ||
        parse::ends_with_icase(norm, ".local") || parse::ends_with_icase(norm, ".internal")) {
        return true;
    }
    if (is_obfuscated_ipv4(norm) || last_label_all_digits(norm)) return true;
    return false;
}

std::vector<std::string> resolve(std::string_view host, uint16_t port) {
    if (is_blocked_host(host)) {
        throw std::runtime_error("url: host is private or forbidden");
    }
    const std::string_view unbracketed = strip_brackets(host);
    if (const auto lit = os::parse_ip_literal(unbracketed); lit.has_value()) {
        if (is_private_addr(*lit)) throw std::runtime_error("url: IP address is private");
        return {lit->literal};
    }
    const std::vector<os::ResolvedAddr> addrs = os::resolve_host(unbracketed, port);
    if (addrs.empty()) throw std::runtime_error("url: DNS returned zero addresses");

    std::vector<std::string> pinned;
    pinned.reserve(addrs.size());
    for (const os::ResolvedAddr& addr : addrs) {
        if (is_private_addr(addr)) {
            throw std::runtime_error("url: host resolved to a private or reserved IP");
        }
        pinned.push_back(addr.literal);
    }
    return pinned;
}

namespace detail {

FetchResult fetch_with(std::string_view raw, const FetchOptions& opts, ResolveFn resolver) {
    if (opts.timeout_ms <= 0) throw std::invalid_argument("url: timeout_ms must be positive");
    if (opts.max_redirects < 0) throw std::invalid_argument("url: max_redirects must be non-negative");
    if (opts.max_bytes == 0) throw std::invalid_argument("url: max_bytes must be positive");
    if (!resolver) throw std::invalid_argument("url: resolver must not be empty");

    const auto deadline = Clock::now() + std::chrono::milliseconds(opts.timeout_ms);
    std::string current_raw(raw);

    for (int hop = 0;; ++hop) {
        const ParsedUrl target = parse(current_raw, opts.allow_http);
        if (is_blocked_host(target.host)) {
            throw std::runtime_error("url: host is private or forbidden");
        }
        const std::vector<std::string> pinned_ips = resolver(target.host, target.port);
        if (pinned_ips.empty()) {
            throw std::runtime_error("url: DNS returned zero addresses");
        }

        Connection conn = open_pinned_connection(target, pinned_ips, deadline);
        const std::string request = "GET " + target.path_and_query + " HTTP/1.1\r\n" +
                                    "Host: " + format_host_header(target) + "\r\n" +
                                    "User-Agent: seppia/1.0\r\n" +
                                    "Accept: image/*,*/*;q=0.8\r\n" +
                                    "Accept-Encoding: identity\r\n" +
                                    "Connection: close\r\n\r\n";
        conn.write_all(std::span<const std::byte>(
                           reinterpret_cast<const std::byte*>(request.data()), request.size()),
                       deadline);

        BufferedStream stream{conn, {}, 0};
        const std::string header_block = stream.read_header_block(deadline);
        const HttpResponseHead head = parse_response_head(header_block);

        if (is_redirect_status(head.status)) {
            if (hop >= opts.max_redirects) {
                throw std::runtime_error("url: too many redirects");
            }
            current_raw = resolve_redirect_target(target, head.location);
            continue;
        }
        if (head.status < 200 || head.status >= 300) {
            throw std::runtime_error("url: upstream returned HTTP " + std::to_string(head.status));
        }

        FetchResult result{};
        result.body = read_response_body(stream, head, opts.max_bytes, deadline);
        result.content_type = head.content_type;
        result.final_url = canonical_url_string(target);
        return result;
    }
}

}  // namespace detail

FetchResult fetch(std::string_view raw, const FetchOptions& opts) {
    return detail::fetch_with(raw, opts, [](std::string_view host, uint16_t port) {
        return resolve(host, port);
    });
}

}  // namespace seppia::url
