#include "core/os.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mstcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/epoll.h>
#include <sys/eventfd.h>
#elif defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/event.h>
#include <sys/time.h>
#endif
#endif

namespace seppia::os {
namespace {

#ifdef _WIN32

struct WsaInit {
    WsaInit() {
        WSADATA data{};
        if (WSAStartup(MAKEWORD(2, 2), &data) != 0) {
            throw std::runtime_error("os::net: WSAStartup failed");
        }
    }
    ~WsaInit() noexcept { (void)WSACleanup(); }
};

void ensure_wsa() {
    static WsaInit init;
    (void)init;
}

SOCKET to_native(SocketHandle fd) noexcept {
    return fd == k_invalid_socket ? INVALID_SOCKET : static_cast<SOCKET>(fd);
}

SocketHandle from_native(SOCKET sock) noexcept {
    return sock == INVALID_SOCKET ? k_invalid_socket : static_cast<SocketHandle>(sock);
}

bool set_nonblocking(SocketHandle fd) noexcept {
    u_long mode = 1;
    return ioctlsocket(to_native(fd), FIONBIO, &mode) == 0;
}

#else

int to_native(SocketHandle fd) noexcept {
    return fd == k_invalid_socket ? -1 : static_cast<int>(fd);
}

SocketHandle from_native(int fd) noexcept {
    return fd < 0 ? k_invalid_socket : static_cast<SocketHandle>(fd);
}

bool set_nonblocking(SocketHandle fd) noexcept {
    const int s = to_native(fd);
    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) return false;
    if (::fcntl(s, F_SETFL, flags | O_NONBLOCK) != 0) return false;
    const int fd_flags = ::fcntl(s, F_GETFD, 0);
    if (fd_flags >= 0) (void)::fcntl(s, F_SETFD, fd_flags | FD_CLOEXEC);
    return true;
}

#endif

int extract_port(const sockaddr_storage& ss) noexcept {
    if (ss.ss_family == AF_INET) {
        const auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
        return static_cast<int>(ntohs(sin->sin_port));
    }
    if (ss.ss_family == AF_INET6) {
        const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
        return static_cast<int>(ntohs(sin6->sin6_port));
    }
    return 0;
}

}  // namespace

SocketHandle listen_tcp(std::string_view host, int port, int backlog, int& bound_port_out) {
    bound_port_out = 0;
    if (port < 0 || port > 65535) return k_invalid_socket;
#ifdef _WIN32
    try {
        ensure_wsa();
    } catch (...) {
        return k_invalid_socket;
    }
#endif
    const std::string host_str(host);
    const std::string port_str = std::to_string(port);
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_PASSIVE;

    addrinfo* res = nullptr;
    const char* node = host_str.empty() ? nullptr : host_str.c_str();
    if (::getaddrinfo(node, port_str.c_str(), &hints, &res) != 0 || res == nullptr) {
        return k_invalid_socket;
    }

    SocketHandle chosen = k_invalid_socket;
    for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
#ifdef _WIN32
        const SocketHandle fd =
            from_native(::socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol));
#else
        int type = cur->ai_socktype;
#if defined(SOCK_NONBLOCK) && defined(SOCK_CLOEXEC)
        type |= SOCK_NONBLOCK | SOCK_CLOEXEC;
#endif
        const SocketHandle fd = from_native(::socket(cur->ai_family, type, cur->ai_protocol));
#endif
        if (fd == k_invalid_socket) continue;

        if (!set_nonblocking(fd)) {
            close_socket(fd);
            continue;
        }
        const int yes = 1;
#ifdef _WIN32
        (void)::setsockopt(to_native(fd), SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                           reinterpret_cast<const char*>(&yes), sizeof(yes));
#else
        (void)::setsockopt(to_native(fd), SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif
        if (cur->ai_family == AF_INET6) {
            const int v6only = (host_str == "::") ? 0 : 1;
#ifdef _WIN32
            (void)::setsockopt(to_native(fd), IPPROTO_IPV6, IPV6_V6ONLY,
                               reinterpret_cast<const char*>(&v6only), sizeof(v6only));
#else
            (void)::setsockopt(to_native(fd), IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
#endif
        }
        if (::bind(to_native(fd), cur->ai_addr,
                   static_cast<int>(cur->ai_addrlen)) != 0) {
            close_socket(fd);
            continue;
        }
        const int eff_backlog = backlog > 0 ? backlog : 512;
        if (::listen(to_native(fd), eff_backlog) != 0) {
            close_socket(fd);
            continue;
        }
        sockaddr_storage ss{};
        socklen_t ss_len = sizeof(ss);
        if (::getsockname(to_native(fd), reinterpret_cast<sockaddr*>(&ss), &ss_len) == 0) {
            bound_port_out = extract_port(ss);
        } else {
            bound_port_out = port;
        }
        chosen = fd;
        break;
    }
    ::freeaddrinfo(res);
    return chosen;
}

SocketHandle accept_nonblock(SocketHandle listen_fd) {
    if (listen_fd == k_invalid_socket) return k_invalid_socket;
    sockaddr_storage ss{};
    socklen_t ss_len = sizeof(ss);
#if defined(__linux__)
    const int fd = ::accept4(to_native(listen_fd), reinterpret_cast<sockaddr*>(&ss), &ss_len,
                             SOCK_NONBLOCK | SOCK_CLOEXEC);
    return from_native(fd);
#elif defined(_WIN32)
    const SOCKET fd = ::accept(to_native(listen_fd), reinterpret_cast<sockaddr*>(&ss), &ss_len);
    const SocketHandle out = from_native(fd);
    if (out != k_invalid_socket && !set_nonblocking(out)) {
        close_socket(out);
        return k_invalid_socket;
    }
    return out;
#else
    const int fd = ::accept(to_native(listen_fd), reinterpret_cast<sockaddr*>(&ss), &ss_len);
    const SocketHandle out = from_native(fd);
    if (out != k_invalid_socket && !set_nonblocking(out)) {
        close_socket(out);
        return k_invalid_socket;
    }
    return out;
#endif
}

int64_t recv_nonblock(SocketHandle fd, std::span<std::byte> dst, bool& would_block) {
    would_block = false;
    if (fd == k_invalid_socket) return -1;
    if (dst.empty()) return 0;
#ifdef _WIN32
    const int chunk = static_cast<int>(
        std::min<std::size_t>(dst.size(), static_cast<std::size_t>(std::numeric_limits<int>::max())));
    const int n = ::recv(to_native(fd), reinterpret_cast<char*>(dst.data()), chunk, 0);
    if (n < 0) {
        const int err = WSAGetLastError();
        if (err == WSAEWOULDBLOCK) {
            would_block = true;
            return -1;
        }
        return -1;
    }
    return static_cast<int64_t>(n);
#else
    for (;;) {
        const ssize_t n = ::recv(to_native(fd), dst.data(), dst.size(), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                would_block = true;
                return -1;
            }
            return -1;
        }
        return static_cast<int64_t>(n);
    }
#endif
}

int64_t send_nonblock(SocketHandle fd, std::span<const std::byte> src, bool& would_block) {
    would_block = false;
    if (fd == k_invalid_socket) return -1;
    if (src.empty()) return 0;
#ifdef _WIN32
    const int chunk = static_cast<int>(
        std::min<std::size_t>(src.size(), static_cast<std::size_t>(std::numeric_limits<int>::max())));
    const int n = ::send(to_native(fd), reinterpret_cast<const char*>(src.data()), chunk, 0);
    if (n < 0) {
        const int err = WSAGetLastError();
        if (err == WSAEWOULDBLOCK) {
            would_block = true;
            return -1;
        }
        return -1;
    }
    return static_cast<int64_t>(n);
#else
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    for (;;) {
        const ssize_t n = ::send(to_native(fd), src.data(), src.size(), flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                would_block = true;
                return -1;
            }
            return -1;
        }
        return static_cast<int64_t>(n);
    }
#endif
}

void close_socket(SocketHandle fd) noexcept {
    if (fd == k_invalid_socket) return;
#ifdef _WIN32
    (void)::closesocket(to_native(fd));
#else
    (void)::close(to_native(fd));
#endif
}

void set_tcp_options(SocketHandle fd, int keepalive_idle_s, int keepalive_interval_s,
                     int keepalive_probes, int user_timeout_ms) noexcept {
    if (fd == k_invalid_socket) return;
    const int yes = 1;
#ifdef _WIN32
    const SOCKET s = to_native(fd);
    (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&yes), sizeof(yes));
    (void)::setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, reinterpret_cast<const char*>(&yes), sizeof(yes));
    tcp_keepalive ka{};
    ka.onoff = 1;
    ka.keepalivetime = static_cast<u_long>(std::max(1, keepalive_idle_s)) * 1000UL;
    ka.keepaliveinterval = static_cast<u_long>(std::max(1, keepalive_interval_s)) * 1000UL;
    DWORD bytes_returned = 0;
    (void)::WSAIoctl(s, SIO_KEEPALIVE_VALS, &ka, sizeof(ka), nullptr, 0, &bytes_returned, nullptr,
                     nullptr);
    (void)keepalive_probes;
    (void)user_timeout_ms;
#else
    const int s = to_native(fd);
    (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    (void)::setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes));
#if defined(__linux__)
    const int idle = std::max(1, keepalive_idle_s);
    const int intvl = std::max(1, keepalive_interval_s);
    const int cnt = std::max(1, keepalive_probes);
    const unsigned int timeout = static_cast<unsigned int>(std::max(1, user_timeout_ms));
    (void)::setsockopt(s, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    (void)::setsockopt(s, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
    (void)::setsockopt(s, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
    (void)::setsockopt(s, IPPROTO_TCP, TCP_USER_TIMEOUT, &timeout, sizeof(timeout));
#elif defined(__APPLE__)
    const int idle = std::max(1, keepalive_idle_s);
    (void)::setsockopt(s, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#ifdef SO_NOSIGPIPE
    (void)::setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
    (void)keepalive_interval_s;
    (void)keepalive_probes;
    (void)user_timeout_ms;
#else
    (void)keepalive_idle_s;
    (void)keepalive_interval_s;
    (void)keepalive_probes;
    (void)user_timeout_ms;
#endif
#endif
}

int recommended_reactor_shards() noexcept {
    const unsigned int cores = std::thread::hardware_concurrency();
    if (cores <= 4) return 1;
    if (cores <= 12) return 2;
    return 4;
}

std::optional<ResolvedAddr> parse_ip_literal(std::string_view text) noexcept {
    if (text.empty() || text.size() > 64) return std::nullopt;
    if (text.find('\0') != std::string_view::npos || text.find('%') != std::string_view::npos) {
        return std::nullopt;
    }
    char buf[65]{};
    std::memcpy(buf, text.data(), text.size());
    buf[text.size()] = '\0';

    try {
        in_addr in4{};
        if (::inet_pton(AF_INET, buf, &in4) == 1) {
            char out[INET_ADDRSTRLEN]{};
            if (::inet_ntop(AF_INET, &in4, out, sizeof(out)) == nullptr) return std::nullopt;
            ResolvedAddr addr{};
            addr.is_ipv6 = false;
            std::memcpy(addr.bytes.data(), &in4, 4);
            addr.literal = out;
            return addr;
        }
        in6_addr in6{};
        if (::inet_pton(AF_INET6, buf, &in6) == 1) {
            char out[INET6_ADDRSTRLEN]{};
            if (::inet_ntop(AF_INET6, &in6, out, sizeof(out)) == nullptr) return std::nullopt;
            ResolvedAddr addr{};
            addr.is_ipv6 = true;
            std::memcpy(addr.bytes.data(), &in6, 16);
            addr.literal = out;
            return addr;
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::vector<ResolvedAddr> resolve_host(std::string_view host, uint16_t port) {
    if (host.empty() || host.find('\0') != std::string_view::npos) {
        throw std::runtime_error("os::resolve_host: invalid host");
    }
#ifdef _WIN32
    ensure_wsa();
#endif
    const std::string host_str(host);
    const std::string port_str = std::to_string(port);
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    addrinfo* raw_res = nullptr;
    if (::getaddrinfo(host_str.c_str(), port_str.c_str(), &hints, &raw_res) != 0 ||
        raw_res == nullptr) {
        throw std::runtime_error("os::resolve_host: DNS resolution failed");
    }
    std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> res(raw_res, &::freeaddrinfo);

    std::vector<ResolvedAddr> out;
    for (addrinfo* cur = res.get(); cur != nullptr; cur = cur->ai_next) {
        ResolvedAddr addr{};
        if (cur->ai_family == AF_INET) {
            const auto* sin = reinterpret_cast<const sockaddr_in*>(cur->ai_addr);
            char txt[INET_ADDRSTRLEN]{};
            if (::inet_ntop(AF_INET, &sin->sin_addr, txt, sizeof(txt)) == nullptr) continue;
            addr.is_ipv6 = false;
            std::memcpy(addr.bytes.data(), &sin->sin_addr, 4);
            addr.literal = txt;
        } else if (cur->ai_family == AF_INET6) {
            const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(cur->ai_addr);
            char txt[INET6_ADDRSTRLEN]{};
            if (::inet_ntop(AF_INET6, &sin6->sin6_addr, txt, sizeof(txt)) == nullptr) continue;
            addr.is_ipv6 = true;
            std::memcpy(addr.bytes.data(), &sin6->sin6_addr, 16);
            addr.literal = txt;
        } else {
            continue;
        }
        const bool dup = std::any_of(out.begin(), out.end(), [&](const ResolvedAddr& existing) {
            return existing.literal == addr.literal;
        });
        if (!dup) out.push_back(std::move(addr));
    }
    return out;
}

bool wait_socket(SocketHandle fd, bool want_read, bool want_write, int timeout_ms) noexcept {
    if (fd == k_invalid_socket || timeout_ms < 0) return false;
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = to_native(fd);
    if (want_read) pfd.events |= POLLRDNORM;
    if (want_write) pfd.events |= POLLWRNORM;
    return ::WSAPoll(&pfd, 1, timeout_ms) > 0;
#else
    pollfd pfd{};
    pfd.fd = to_native(fd);
    if (want_read) pfd.events |= POLLIN;
    if (want_write) pfd.events |= POLLOUT;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        const int rem = now >= deadline
                            ? 0
                            : static_cast<int>(
                                  std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
                                      .count());
        const int rc = ::poll(&pfd, 1, rem);
        if (rc < 0 && errno == EINTR) {
            if (now >= deadline) return false;
            continue;
        }
        return rc > 0;
    }
#endif
}

SocketHandle connect_tcp_ip(std::string_view ip_literal, uint16_t port, int timeout_ms) {
    if (ip_literal.empty() || ip_literal.find('\0') != std::string_view::npos) {
        throw std::runtime_error("os::connect_tcp_ip: invalid IP literal");
    }
    if (timeout_ms <= 0) throw std::runtime_error("os::connect_tcp_ip: timed out");
#ifdef _WIN32
    ensure_wsa();
#endif
    const std::string ip_str(ip_literal);
    const std::string port_str = std::to_string(port);
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_NUMERICHOST;

    addrinfo* raw_res = nullptr;
    if (::getaddrinfo(ip_str.c_str(), port_str.c_str(), &hints, &raw_res) != 0 ||
        raw_res == nullptr) {
        throw std::runtime_error("os::connect_tcp_ip: invalid numeric IP");
    }
    std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> res(raw_res, &::freeaddrinfo);

#ifdef _WIN32
    const SocketHandle fd =
        from_native(::socket(res->ai_family, res->ai_socktype, res->ai_protocol));
#else
    int type = res->ai_socktype;
#if defined(SOCK_NONBLOCK) && defined(SOCK_CLOEXEC)
    type |= SOCK_NONBLOCK | SOCK_CLOEXEC;
#endif
    const SocketHandle fd = from_native(::socket(res->ai_family, type, res->ai_protocol));
#endif
    if (fd == k_invalid_socket) {
        throw std::runtime_error("os::connect_tcp_ip: socket creation failed");
    }
    if (!set_nonblocking(fd)) {
        close_socket(fd);
        throw std::runtime_error("os::connect_tcp_ip: nonblocking setup failed");
    }

    const int rc = ::connect(to_native(fd), res->ai_addr, static_cast<int>(res->ai_addrlen));
    if (rc != 0) {
#ifdef _WIN32
        const int err = WSAGetLastError();
        const bool in_progress = (err == WSAEWOULDBLOCK || err == WSAEINPROGRESS);
#else
        const bool in_progress = (errno == EINPROGRESS);
#endif
        if (!in_progress) {
            close_socket(fd);
            throw std::runtime_error("os::connect_tcp_ip: connect failed");
        }
        if (!wait_socket(fd, false, true, timeout_ms)) {
            close_socket(fd);
            throw std::runtime_error("os::connect_tcp_ip: connect timed out");
        }
        int so_err = 0;
        socklen_t so_len = sizeof(so_err);
#ifdef _WIN32
        const int opt_rc = ::getsockopt(to_native(fd), SOL_SOCKET, SO_ERROR,
                                        reinterpret_cast<char*>(&so_err), &so_len);
#else
        const int opt_rc = ::getsockopt(to_native(fd), SOL_SOCKET, SO_ERROR, &so_err, &so_len);
#endif
        if (opt_rc != 0 || so_err != 0) {
            close_socket(fd);
            throw std::runtime_error("os::connect_tcp_ip: peer connect failed");
        }
    }

    set_tcp_options(fd);
    return fd;
}

#if defined(__linux__)

struct NetReactor::Impl {
    int epfd = -1;
    int efd = -1;
    std::atomic<bool> wake_pending{false};
    std::unordered_map<SocketHandle, uint64_t> fd_to_tag;
    std::unordered_map<uint64_t, SocketHandle> tag_to_fd;
    std::vector<epoll_event> scratch;

    static constexpr uint64_t k_wake_tag = std::numeric_limits<uint64_t>::max();

    Impl() {
        epfd = ::epoll_create1(EPOLL_CLOEXEC);
        if (epfd < 0) throw std::runtime_error("os::NetReactor: epoll_create1 failed");
        efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (efd < 0) {
            ::close(epfd);
            epfd = -1;
            throw std::runtime_error("os::NetReactor: eventfd failed");
        }
        epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.u64 = k_wake_tag;
        if (::epoll_ctl(epfd, EPOLL_CTL_ADD, efd, &ev) != 0) {
            ::close(efd);
            ::close(epfd);
            efd = -1;
            epfd = -1;
            throw std::runtime_error("os::NetReactor: epoll_ctl(eventfd) failed");
        }
    }

    ~Impl() noexcept {
        if (efd >= 0) ::close(efd);
        if (epfd >= 0) ::close(epfd);
    }

    static uint32_t to_epoll_events(NetEventMask mask) noexcept {
        uint32_t ev = EPOLLRDHUP;
        if (has_mask(mask, NetEventMask::readable)) ev |= EPOLLIN;
        if (has_mask(mask, NetEventMask::writable)) ev |= EPOLLOUT;
        return ev;
    }

    static NetEventMask from_epoll_events(uint32_t ev) noexcept {
        NetEventMask m = NetEventMask::none;
        if (ev & EPOLLIN) m = m | NetEventMask::readable;
        if (ev & EPOLLOUT) m = m | NetEventMask::writable;
        if (ev & (EPOLLHUP | EPOLLRDHUP)) m = m | NetEventMask::hangup;
        if (ev & EPOLLERR) m = m | NetEventMask::error;
        return m;
    }

    bool add(SocketHandle fd, uint64_t tag, NetEventMask mask) {
        if (fd == k_invalid_socket || tag == k_wake_tag) return false;
        epoll_event ev{};
        ev.events = to_epoll_events(mask);
        ev.data.u64 = tag;
        if (::epoll_ctl(epfd, EPOLL_CTL_ADD, to_native(fd), &ev) != 0) return false;
        fd_to_tag[fd] = tag;
        tag_to_fd[tag] = fd;
        return true;
    }

    bool modify(SocketHandle fd, uint64_t tag, NetEventMask mask) {
        if (fd == k_invalid_socket || tag == k_wake_tag) return false;
        epoll_event ev{};
        ev.events = to_epoll_events(mask);
        ev.data.u64 = tag;
        if (::epoll_ctl(epfd, EPOLL_CTL_MOD, to_native(fd), &ev) != 0) return false;
        if (const auto it = fd_to_tag.find(fd); it != fd_to_tag.end() && it->second != tag) {
            tag_to_fd.erase(it->second);
        }
        fd_to_tag[fd] = tag;
        tag_to_fd[tag] = fd;
        return true;
    }

    void remove(SocketHandle fd) noexcept {
        if (fd == k_invalid_socket) return;
        (void)::epoll_ctl(epfd, EPOLL_CTL_DEL, to_native(fd), nullptr);
        if (const auto it = fd_to_tag.find(fd); it != fd_to_tag.end()) {
            tag_to_fd.erase(it->second);
            fd_to_tag.erase(it);
        }
    }

    int wait(std::span<NetEvent> out, int timeout_ms) {
        const std::size_t cap = std::max<std::size_t>(1, out.size() + 1);
        if (scratch.size() < cap) scratch.resize(cap);
        int n = 0;
        for (;;) {
            n = ::epoll_wait(epfd, scratch.data(), static_cast<int>(cap), timeout_ms);
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        if (n <= 0) return n < 0 ? -1 : 0;
        int written = 0;
        bool saw_wake = false;
        for (int i = 0; i < n; ++i) {
            const uint64_t tag = scratch[static_cast<std::size_t>(i)].data.u64;
            if (tag == k_wake_tag) {
                saw_wake = true;
                continue;
            }
            if (static_cast<std::size_t>(written) >= out.size()) break;
            const auto it = tag_to_fd.find(tag);
            const SocketHandle fd = (it != tag_to_fd.end()) ? it->second : k_invalid_socket;
            out[static_cast<std::size_t>(written++)] = NetEvent{
                fd,
                tag,
                from_epoll_events(scratch[static_cast<std::size_t>(i)].events),
            };
        }
        if (saw_wake) {
            // Drain eventfd before releasing wake_pending fence to avoid lost wakeups.
            uint64_t val = 0;
            while (::read(efd, &val, sizeof(val)) == sizeof(val)) {
            }
            wake_pending.store(false, std::memory_order_seq_cst);
        }
        return written;
    }

    void wake() noexcept {
        if (efd < 0) return;
        if (!wake_pending.exchange(true, std::memory_order_seq_cst)) {
            const uint64_t one = 1;
            const ssize_t r = ::write(efd, &one, sizeof(one));
            (void)r;
        }
    }
};

#elif defined(__APPLE__) || defined(__FreeBSD__)

struct NetReactor::Impl {
    int kq = -1;
    std::atomic<bool> wake_pending{false};
    std::unordered_map<SocketHandle, std::pair<uint64_t, NetEventMask>> regs;
    std::vector<struct kevent> scratch;

    static constexpr uintptr_t k_wake_ident = 1;

    Impl() {
        kq = ::kqueue();
        if (kq < 0) throw std::runtime_error("os::NetReactor: kqueue failed");
        (void)::fcntl(kq, F_SETFD, FD_CLOEXEC);
        struct kevent ev{};
        EV_SET(&ev, k_wake_ident, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        if (::kevent(kq, &ev, 1, nullptr, 0, nullptr) != 0) {
            ::close(kq);
            kq = -1;
            throw std::runtime_error("os::NetReactor: kevent(EVFILT_USER) failed");
        }
    }

    ~Impl() noexcept {
        if (kq >= 0) ::close(kq);
    }

    bool apply(SocketHandle fd, uint64_t tag, NetEventMask mask) {
        if (fd == k_invalid_socket) return false;
        struct kevent changes[2];
        int n = 0;
        const uint16_t rflags = has_mask(mask, NetEventMask::readable) ? (EV_ADD | EV_ENABLE)
                                                                       : (EV_ADD | EV_DISABLE);
        const uint16_t wflags = has_mask(mask, NetEventMask::writable) ? (EV_ADD | EV_ENABLE)
                                                                       : (EV_ADD | EV_DISABLE);
        EV_SET(&changes[n++], static_cast<uintptr_t>(to_native(fd)), EVFILT_READ, rflags, 0, 0,
               reinterpret_cast<void*>(static_cast<uintptr_t>(tag)));
        EV_SET(&changes[n++], static_cast<uintptr_t>(to_native(fd)), EVFILT_WRITE, wflags, 0, 0,
               reinterpret_cast<void*>(static_cast<uintptr_t>(tag)));
        if (::kevent(kq, changes, n, nullptr, 0, nullptr) != 0) return false;
        regs[fd] = {tag, mask};
        return true;
    }

    bool add(SocketHandle fd, uint64_t tag, NetEventMask mask) { return apply(fd, tag, mask); }
    bool modify(SocketHandle fd, uint64_t tag, NetEventMask mask) { return apply(fd, tag, mask); }

    void remove(SocketHandle fd) noexcept {
        if (fd == k_invalid_socket) return;
        struct kevent changes[2];
        EV_SET(&changes[0], static_cast<uintptr_t>(to_native(fd)), EVFILT_READ, EV_DELETE, 0, 0,
               nullptr);
        EV_SET(&changes[1], static_cast<uintptr_t>(to_native(fd)), EVFILT_WRITE, EV_DELETE, 0, 0,
               nullptr);
        (void)::kevent(kq, changes, 2, nullptr, 0, nullptr);
        regs.erase(fd);
    }

    int wait(std::span<NetEvent> out, int timeout_ms) {
        const std::size_t cap = std::max<std::size_t>(1, out.size() + 1);
        if (scratch.size() < cap) scratch.resize(cap);
        timespec ts{};
        timespec* tsp = nullptr;
        if (timeout_ms >= 0) {
            ts.tv_sec = timeout_ms / 1000;
            ts.tv_nsec = static_cast<long>(timeout_ms % 1000) * 1000000L;
            tsp = &ts;
        }
        int n = 0;
        for (;;) {
            n = ::kevent(kq, nullptr, 0, scratch.data(), static_cast<int>(cap), tsp);
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        if (n <= 0) return n < 0 ? -1 : 0;
        int written = 0;
        bool saw_wake = false;
        for (int i = 0; i < n; ++i) {
            const struct kevent& k = scratch[static_cast<std::size_t>(i)];
            if (k.filter == EVFILT_USER) {
                saw_wake = true;
                continue;
            }
            if (static_cast<std::size_t>(written) >= out.size()) break;
            NetEventMask m = NetEventMask::none;
            if (k.filter == EVFILT_READ) m = m | NetEventMask::readable;
            if (k.filter == EVFILT_WRITE) m = m | NetEventMask::writable;
            if (k.flags & EV_EOF) m = m | NetEventMask::hangup;
            if (k.flags & EV_ERROR) m = m | NetEventMask::error;
            out[static_cast<std::size_t>(written++)] = NetEvent{
                static_cast<SocketHandle>(k.ident),
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k.udata)),
                m,
            };
        }
        if (saw_wake) wake_pending.store(false, std::memory_order_seq_cst);
        return written;
    }

    void wake() noexcept {
        if (kq < 0) return;
        if (!wake_pending.exchange(true, std::memory_order_seq_cst)) {
            struct kevent ev{};
            EV_SET(&ev, k_wake_ident, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
            (void)::kevent(kq, &ev, 1, nullptr, 0, nullptr);
        }
    }
};

#elif defined(_WIN32)

struct NetReactor::Impl {
    struct Entry {
        SocketHandle fd = k_invalid_socket;
        uint64_t tag = 0;
        NetEventMask mask = NetEventMask::none;
    };

    SocketHandle wake_read = k_invalid_socket;
    SocketHandle wake_write = k_invalid_socket;
    std::atomic<bool> wake_pending{false};
    std::vector<Entry> entries;
    std::vector<WSAPOLLFD> pfds;

    Impl() {
        ensure_wsa();
        int port = 0;
        const SocketHandle listener = listen_tcp("127.0.0.1", 0, 1, port);
        if (listener == k_invalid_socket || port <= 0) {
            throw std::runtime_error("os::NetReactor: win32 wakeup listener failed");
        }
        const SOCKET writer = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (writer == INVALID_SOCKET) {
            close_socket(listener);
            throw std::runtime_error("os::NetReactor: win32 wakeup writer failed");
        }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<u_short>(port));
        if (::connect(writer, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::closesocket(writer);
            close_socket(listener);
            throw std::runtime_error("os::NetReactor: win32 wakeup connect failed");
        }
        SocketHandle reader = k_invalid_socket;
        for (int tries = 0; tries < 64 && reader == k_invalid_socket; ++tries) {
            reader = accept_nonblock(listener);
            if (reader == k_invalid_socket) std::this_thread::yield();
        }
        close_socket(listener);
        if (reader == k_invalid_socket) {
            ::closesocket(writer);
            throw std::runtime_error("os::NetReactor: win32 wakeup accept failed");
        }
        wake_read = reader;
        wake_write = from_native(writer);
        (void)set_nonblocking(wake_write);
        set_tcp_options(wake_read);
        set_tcp_options(wake_write);
    }

    ~Impl() noexcept {
        close_socket(wake_read);
        close_socket(wake_write);
    }

    bool add(SocketHandle fd, uint64_t tag, NetEventMask mask) {
        if (fd == k_invalid_socket) return false;
        for (const Entry& e : entries) {
            if (e.fd == fd) return false;
        }
        entries.push_back(Entry{fd, tag, mask});
        return true;
    }

    bool modify(SocketHandle fd, uint64_t tag, NetEventMask mask) {
        if (fd == k_invalid_socket) return false;
        for (Entry& e : entries) {
            if (e.fd == fd) {
                e.tag = tag;
                e.mask = mask;
                return true;
            }
        }
        return false;
    }

    void remove(SocketHandle fd) noexcept {
        entries.erase(
            std::remove_if(entries.begin(), entries.end(),
                           [fd](const Entry& e) { return e.fd == fd; }),
            entries.end());
    }

    int wait(std::span<NetEvent> out, int timeout_ms) {
        pfds.clear();
        pfds.reserve(entries.size() + 1);
        WSAPOLLFD w{};
        w.fd = to_native(wake_read);
        w.events = POLLRDNORM;
        pfds.push_back(w);
        for (const Entry& e : entries) {
            WSAPOLLFD p{};
            p.fd = to_native(e.fd);
            if (has_mask(e.mask, NetEventMask::readable)) p.events |= POLLRDNORM;
            if (has_mask(e.mask, NetEventMask::writable)) p.events |= POLLWRNORM;
            pfds.push_back(p);
        }
        const int n = ::WSAPoll(pfds.data(), static_cast<ULONG>(pfds.size()), timeout_ms);
        if (n <= 0) return n < 0 ? -1 : 0;
        if (pfds[0].revents != 0) {
            std::byte buf[64];
            bool wb = false;
            while (recv_nonblock(wake_read, buf, wb) > 0) {
            }
            wake_pending.store(false, std::memory_order_seq_cst);
        }
        int written = 0;
        for (std::size_t i = 0; i < entries.size() && static_cast<std::size_t>(written) < out.size();
             ++i) {
            const SHORT rev = pfds[i + 1].revents;
            if (rev == 0) continue;
            NetEventMask m = NetEventMask::none;
            if (rev & (POLLRDNORM | POLLIN)) m = m | NetEventMask::readable;
            if (rev & (POLLWRNORM | POLLOUT)) m = m | NetEventMask::writable;
            if (rev & POLLHUP) m = m | NetEventMask::hangup;
            if (rev & (POLLERR | POLLNVAL)) m = m | NetEventMask::error;
            out[static_cast<std::size_t>(written++)] = NetEvent{entries[i].fd, entries[i].tag, m};
        }
        return written;
    }

    void wake() noexcept {
        if (wake_write == k_invalid_socket) return;
        if (!wake_pending.exchange(true, std::memory_order_seq_cst)) {
            const std::byte b{1};
            bool wb = false;
            (void)send_nonblock(wake_write, std::span<const std::byte>(&b, 1), wb);
        }
    }
};

#else

struct NetReactor::Impl {
    struct Entry {
        SocketHandle fd = k_invalid_socket;
        uint64_t tag = 0;
        NetEventMask mask = NetEventMask::none;
    };

    int pipe_fd[2] = {-1, -1};
    std::atomic<bool> wake_pending{false};
    std::vector<Entry> entries;
    std::vector<pollfd> pfds;

    Impl() {
        if (::pipe(pipe_fd) != 0) throw std::runtime_error("os::NetReactor: pipe failed");
        (void)set_nonblocking(from_native(pipe_fd[0]));
        (void)set_nonblocking(from_native(pipe_fd[1]));
    }

    ~Impl() noexcept {
        if (pipe_fd[0] >= 0) ::close(pipe_fd[0]);
        if (pipe_fd[1] >= 0) ::close(pipe_fd[1]);
    }

    bool add(SocketHandle fd, uint64_t tag, NetEventMask mask) {
        if (fd == k_invalid_socket) return false;
        for (const Entry& e : entries) {
            if (e.fd == fd) return false;
        }
        entries.push_back(Entry{fd, tag, mask});
        return true;
    }

    bool modify(SocketHandle fd, uint64_t tag, NetEventMask mask) {
        if (fd == k_invalid_socket) return false;
        for (Entry& e : entries) {
            if (e.fd == fd) {
                e.tag = tag;
                e.mask = mask;
                return true;
            }
        }
        return false;
    }

    void remove(SocketHandle fd) noexcept {
        entries.erase(
            std::remove_if(entries.begin(), entries.end(),
                           [fd](const Entry& e) { return e.fd == fd; }),
            entries.end());
    }

    int wait(std::span<NetEvent> out, int timeout_ms) {
        pfds.clear();
        pfds.reserve(entries.size() + 1);
        pfds.push_back(pollfd{pipe_fd[0], POLLIN, 0});
        for (const Entry& e : entries) {
            short ev = 0;
            if (has_mask(e.mask, NetEventMask::readable)) ev |= POLLIN;
            if (has_mask(e.mask, NetEventMask::writable)) ev |= POLLOUT;
            pfds.push_back(pollfd{to_native(e.fd), ev, 0});
        }
        int n = 0;
        for (;;) {
            n = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), timeout_ms);
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        if (n <= 0) return n < 0 ? -1 : 0;
        if (pfds[0].revents != 0) {
            char buf[64];
            while (::read(pipe_fd[0], buf, sizeof(buf)) > 0) {
            }
            wake_pending.store(false, std::memory_order_seq_cst);
        }
        int written = 0;
        for (std::size_t i = 0; i < entries.size() && static_cast<std::size_t>(written) < out.size();
             ++i) {
            const short rev = pfds[i + 1].revents;
            if (rev == 0) continue;
            NetEventMask m = NetEventMask::none;
            if (rev & POLLIN) m = m | NetEventMask::readable;
            if (rev & POLLOUT) m = m | NetEventMask::writable;
            if (rev & POLLHUP) m = m | NetEventMask::hangup;
            if (rev & (POLLERR | POLLNVAL)) m = m | NetEventMask::error;
            out[static_cast<std::size_t>(written++)] = NetEvent{entries[i].fd, entries[i].tag, m};
        }
        return written;
    }

    void wake() noexcept {
        if (pipe_fd[1] < 0) return;
        if (!wake_pending.exchange(true, std::memory_order_seq_cst)) {
            const char b = 1;
            const ssize_t r = ::write(pipe_fd[1], &b, 1);
            (void)r;
        }
    }
};

#endif

NetReactor::NetReactor() : impl_(std::make_unique<Impl>()) {}
NetReactor::~NetReactor() noexcept = default;
NetReactor::NetReactor(NetReactor&& other) noexcept = default;
NetReactor& NetReactor::operator=(NetReactor&& other) noexcept = default;

bool NetReactor::add(SocketHandle fd, uint64_t tag, NetEventMask mask) {
    return impl_ && impl_->add(fd, tag, mask);
}

bool NetReactor::modify(SocketHandle fd, uint64_t tag, NetEventMask mask) {
    return impl_ && impl_->modify(fd, tag, mask);
}

void NetReactor::remove(SocketHandle fd) noexcept {
    if (impl_) impl_->remove(fd);
}

int NetReactor::wait(std::span<NetEvent> out, int timeout_ms) {
    return impl_ ? impl_->wait(out, timeout_ms) : -1;
}

void NetReactor::wake() noexcept {
    if (impl_) impl_->wake();
}

}  // namespace seppia::os
