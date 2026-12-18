#include "core/os.h"
#include "core/url.h"
#include "inkling2_chat_fixture.h"
#include "serve/openai.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void test_parse_valid_and_adversarial() {
    {
        const url::ParsedUrl u = url::parse("HTTPS://Example.COM/img/cat.png?w=64#frag");
        SEPPIA_TEST_EQ(u.scheme, std::string("https"));
        SEPPIA_TEST_EQ(u.host, std::string("example.com"));
        SEPPIA_TEST_EQ(u.port, uint16_t{443});
        SEPPIA_TEST_EQ(u.path_and_query, std::string("/img/cat.png?w=64"));
    }
    {
        const url::ParsedUrl u = url::parse("https://cdn.example.org:8443");
        SEPPIA_TEST_EQ(u.host, std::string("cdn.example.org"));
        SEPPIA_TEST_EQ(u.port, uint16_t{8443});
        SEPPIA_TEST_EQ(u.path_and_query, std::string("/"));
    }
    {
        const url::ParsedUrl u = url::parse("https://example.org?a=1#x");
        SEPPIA_TEST_EQ(u.path_and_query, std::string("/?a=1"));
    }
    {
        const url::ParsedUrl u = url::parse("https://[2606:2800:220:1:248:1893:25c8:1946]:8443/p");
        SEPPIA_TEST_EQ(u.host, std::string("2606:2800:220:1:248:1893:25c8:1946"));
        SEPPIA_TEST_EQ(u.port, uint16_t{8443});
        SEPPIA_TEST_EQ(u.path_and_query, std::string("/p"));
    }
    {
        const url::ParsedUrl u = url::parse("https://[::1]/test");
        SEPPIA_TEST_EQ(u.host, std::string("::1"));
        SEPPIA_TEST_EQ(u.port, uint16_t{443});
    }
    {
        const url::ParsedUrl u = url::parse("http://example.com/a", true);
        SEPPIA_TEST_EQ(u.scheme, std::string("http"));
        SEPPIA_TEST_EQ(u.port, uint16_t{80});
        SEPPIA_TEST_EQ(u.path_and_query, std::string("/a"));
    }

    const std::vector<std::string> bad_default = {
        "",
        "http://example.com/a.png",
        "file:///etc/passwd",
        "ftp://example.com/a.png",
        "gopher://127.0.0.1:70/",
        "data:image/png;base64,AAAA",
        "javascript:alert(1)",
        "https://",
        "https:///path",
        "https://:443/path",
        "https://user:pass@example.com/a.png",
        "https://evil@127.0.0.1/a.png",
        "https://example.com@127.0.0.1/a.png",
        "https://example.com\\@127.0.0.1/a.png",
        "https://127.0.0.1%00.example.com/a.png",
        "https://example.com/a\r\nInjected: 1",
        "https://example.com/a\nInjected: 1",
        "https://example.com/a b",
        "https://example.com/\t",
        std::string("https://example.com/a\0b", 23),
        "https://example.com:0/a",
        "https://example.com:65536/a",
        "https://example.com:abc/a",
        "https://example.com:/a",
        "https://::1/a",
        "https://[]/a",
        "https://[::1/a",
        "https://[::1]extra/a",
        "https://[fe80::1%25eth0]/a",
        "https://[not-an-ip]/a",
        "https://..example.com/a",
        "https://-bad.example.com/a",
        "https://example.com/" + std::string(9000, 'a'),
    };
    for (const std::string& raw : bad_default) {
        SEPPIA_TEST_THROWS((void)url::parse(raw), std::invalid_argument);
    }

    for (const char* bad_even_http :
         {"file:///etc/passwd", "ftp://example.com/a", "gopher://127.0.0.1/", "data:text/plain,x"}) {
        SEPPIA_TEST_THROWS((void)url::parse(bad_even_http, true), std::invalid_argument);
    }
}

void test_is_private_ip_and_blocked_host() {
    const std::vector<const char*> private_ips = {
        "0.0.0.0", "0.1.2.3", "0.255.255.255",
        "10.0.0.0", "10.0.0.1", "10.255.255.255",
        "100.64.0.0", "100.64.0.1", "100.127.255.255",
        "127.0.0.0", "127.0.0.1", "127.255.255.255",
        "169.254.0.0", "169.254.169.254", "169.254.255.255",
        "172.16.0.0", "172.20.1.2", "172.31.255.255",
        "192.0.0.0", "192.0.0.255",
        "192.0.2.0", "192.0.2.1", "192.0.2.255",
        "192.168.0.0", "192.168.1.1", "192.168.255.255",
        "198.18.0.0", "198.19.255.255",
        "198.51.100.0", "198.51.100.255",
        "203.0.113.0", "203.0.113.255",
        "224.0.0.0", "224.0.0.1", "239.255.255.255",
        "240.0.0.0", "255.255.255.255",
        "::", "::1", "[::1]",
        "fc00::", "fc00::1", "fd12:3456:789a::1",
        "fe80::1", "febf::ffff", "fec0::1",
        "ff00::1", "ff02::1",
        "::ffff:127.0.0.1", "[::ffff:127.0.0.1]", "::ffff:7f00:1",
        "::ffff:169.254.169.254", "::ffff:10.0.0.1", "::ffff:172.16.0.1",
        "::ffff:192.168.1.1", "::ffff:100.64.0.1", "::ffff:0.0.0.0",
        "::127.0.0.1",
        "64:ff9b::127.0.0.1", "64:ff9b::8.8.8.8", "64:ff9b:1::1",
        "100::", "100::1",
        "2001:db8::", "2001:db8::1",
        "2002:7f00:1::1", "2002:a9fe:a9fe::1",
        "2130706433", "0x7f000001", "0177.0.0.1", "127.1", "127.0.1",
        "localhost", "metadata.google.internal", "",
    };
    for (const char* ip : private_ips) {
        SEPPIA_TEST_CHECK(url::is_private_ip(ip));
    }

    const std::vector<const char*> public_ips = {
        "1.1.1.1", "8.8.8.8", "9.255.255.255", "11.0.0.1", "93.184.216.34",
        "100.63.255.255", "100.128.0.0", "126.255.255.255", "128.0.0.1",
        "169.253.255.255", "169.255.0.1", "172.15.255.255", "172.32.0.0",
        "192.0.1.1", "192.167.255.255", "192.169.0.1",
        "198.17.255.255", "198.20.0.0", "223.255.255.255",
        "2606:2800:220:1:248:1893:25c8:1946",
        "[2606:2800:220:1:248:1893:25c8:1946]",
        "2001:4860:4860::8888",
        "::ffff:93.184.216.34",
        "::ffff:8.8.8.8",
    };
    for (const char* ip : public_ips) {
        SEPPIA_TEST_CHECK(!url::is_private_ip(ip));
    }

    const std::vector<const char*> blocked_hosts = {
        "localhost", "LOCALHOST", "localhost.", "sub.localhost", "api.localhost.",
        "printer.local", "box.local.", "metadata.google.internal", "metadata.google.internal.",
        "svc.cluster.internal", "127.0.0.1", "169.254.169.254", "::1", "::ffff:127.0.0.1",
        "2130706433", "0x7f000001", "0177.0.0.1", "017700000001", "127.1", "127.0.1",
        "2852039166", "0xa9fea9fe", "0251.0376.0251.0376", "010.0.0.1", "", ".",
    };
    for (const char* host : blocked_hosts) {
        SEPPIA_TEST_CHECK(url::is_blocked_host(host));
    }

    for (const char* ok_host :
         {"example.com", "cdn.openrouter.ai", "upload.wikimedia.org", "93.184.216.34",
          "2606:2800:220:1:248:1893:25c8:1946"}) {
        SEPPIA_TEST_CHECK(!url::is_blocked_host(ok_host));
    }
}

void test_resolve_blocks_private_and_pins_public() {
    for (const char* bad :
         {"localhost", "metadata.google.internal", "127.0.0.1", "169.254.169.254", "::1",
          "::ffff:127.0.0.1", "2130706433", "0x7f000001", "0177.0.0.1", "nonexistent.invalid"}) {
        SEPPIA_TEST_THROWS((void)url::resolve(bad, 443), std::runtime_error);
    }

    const auto v4 = url::resolve("93.184.216.34", 443);
    SEPPIA_TEST_EQ(v4.size(), std::size_t{1});
    SEPPIA_TEST_EQ(v4[0], std::string("93.184.216.34"));

    const auto v6 = url::resolve("2606:2800:220:1:248:1893:25c8:1946", 443);
    SEPPIA_TEST_EQ(v6.size(), std::size_t{1});
    SEPPIA_TEST_EQ(v6[0], std::string("2606:2800:220:1:248:1893:25c8:1946"));
}

class MockHttpServer {
  public:
    MockHttpServer() {
        listen_fd_ = os::listen_tcp("127.0.0.1", 0, 64, port_);
        SEPPIA_TEST_CHECK(listen_fd_ != os::k_invalid_socket);
        SEPPIA_TEST_CHECK(port_ > 0);
        worker_ = std::thread([this] {
            try {
                run();
            } catch (...) {
            }
        });
    }

    ~MockHttpServer() {
        stop_.store(true, std::memory_order_release);
        try {
            const os::SocketHandle wake = os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(port_), 200);
            os::close_socket(wake);
        } catch (...) {
        }
        if (worker_.joinable()) worker_.join();
        os::close_socket(listen_fd_);
    }

    uint16_t port() const noexcept { return static_cast<uint16_t>(port_); }

  private:
    static void send_str(os::SocketHandle fd, std::string_view s) {
        std::size_t off = 0;
        while (off < s.size()) {
            bool wb = false;
            const int64_t n = os::send_nonblock(
                fd,
                std::span<const std::byte>(reinterpret_cast<const std::byte*>(s.data() + off),
                                           s.size() - off),
                wb);
            if (n > 0) {
                off += static_cast<std::size_t>(n);
                continue;
            }
            if (!wb) break;
            if (!os::wait_socket(fd, false, true, 500)) break;
        }
    }

    void handle_client(os::SocketHandle cfd) {
        std::string req;
        std::byte buf[4096];
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (req.find("\r\n\r\n") == std::string::npos && req.size() < 16384) {
            bool wb = false;
            const int64_t n = os::recv_nonblock(cfd, buf, wb);
            if (n > 0) {
                req.append(reinterpret_cast<const char*>(buf), static_cast<std::size_t>(n));
                continue;
            }
            if (n == 0 || !wb) break;
            if (std::chrono::steady_clock::now() >= deadline) break;
            (void)os::wait_socket(cfd, true, false, 100);
        }
        if (req.find("\r\n\r\n") == std::string::npos) {
            os::close_socket(cfd);
            return;
        }

        const std::size_t sp1 = req.find(' ');
        const std::size_t sp2 = sp1 == std::string::npos ? std::string::npos : req.find(' ', sp1 + 1);
        const std::string path =
            (sp1 != std::string::npos && sp2 != std::string::npos) ? req.substr(sp1 + 1, sp2 - sp1 - 1) : "/";

        const std::string expected_host = "Host: mock-cdn.test:" + std::to_string(port_) + "\r\n";
        const bool host_ok = req.find(expected_host) != std::string::npos;

        if (path == "/ok") {
            const std::string body = host_ok ? "PNG_OK_PAYLOAD" : "BAD_HOST";
            send_str(cfd, "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
        } else if (path == "/chunked") {
            send_str(cfd, "HTTP/1.1 200 OK\r\nContent-Type: image/webp\r\nTransfer-Encoding: chunked\r\n\r\n"
                          "5\r\nHELLO\r\n6;ext=1\r\n_WORLD\r\n0\r\n\r\n");
        } else if (path == "/eof") {
            send_str(cfd, "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nConnection: close\r\n\r\nEOF_BODY");
        } else if (path == "/cl-too-big") {
            send_str(cfd, "HTTP/1.1 200 OK\r\nContent-Length: 1048576\r\nConnection: close\r\n\r\nSMALL");
        } else if (path == "/stream-too-big") {
            send_str(cfd, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + std::string(4096, 'X'));
        } else if (path == "/chunked-too-big") {
            send_str(cfd, "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n80\r\n" +
                              std::string(128, 'Z') + "\r\n0\r\n\r\n");
        } else if (path == "/redir-1") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: /redir-2\r\nConnection: close\r\n\r\n");
        } else if (path == "/redir-2") {
            send_str(cfd, "HTTP/1.1 301 Moved Permanently\r\nLocation: //mock-cdn.test:" +
                              std::to_string(port_) + "/ok\r\nConnection: close\r\n\r\n");
        } else if (path == "/redir-loop") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: /redir-loop\r\nConnection: close\r\n\r\n");
        } else if (path == "/redir-metadata") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest/meta-data/\r\n\r\n");
        } else if (path == "/redir-loopback") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:" +
                              std::to_string(port_) + "/ok\r\n\r\n");
        } else if (path == "/redir-ipv6-loopback") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: http://[::1]:" +
                              std::to_string(port_) + "/ok\r\n\r\n");
        } else if (path == "/redir-localhost") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: http://localhost:" +
                              std::to_string(port_) + "/ok\r\n\r\n");
        } else if (path == "/redir-internal") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: http://metadata.google.internal/\r\n\r\n");
        } else if (path == "/redir-obfuscated") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: http://2130706433/ok\r\n\r\n");
        } else if (path == "/redir-file") {
            send_str(cfd, "HTTP/1.1 302 Found\r\nLocation: file:///etc/passwd\r\n\r\n");
        } else if (path == "/stall") {
            for (int i = 0; i < 40 && !stop_.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        } else {
            send_str(cfd, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
        os::close_socket(cfd);
    }

    void run() {
        while (!stop_.load(std::memory_order_acquire)) {
            if (!os::wait_socket(listen_fd_, true, false, 100)) continue;
            for (;;) {
                const os::SocketHandle cfd = os::accept_nonblock(listen_fd_);
                if (cfd == os::k_invalid_socket) break;
                if (stop_.load(std::memory_order_acquire)) {
                    os::close_socket(cfd);
                    break;
                }
                handle_client(cfd);
            }
        }
    }

    os::SocketHandle listen_fd_ = os::k_invalid_socket;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread worker_;
};

url::detail::ResolveFn make_mock_resolver() {
    return [](std::string_view host, uint16_t port) -> std::vector<std::string> {
        if (host == "mock-cdn.test") return {"127.0.0.1"};
        return url::resolve(host, port);
    };
}

std::string body_str(const std::vector<uint8_t>& b) {
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

void test_loopback_http_fetch_and_ssrf_redirects() {
    MockHttpServer srv;
    const std::string base = "http://mock-cdn.test:" + std::to_string(srv.port());
    const auto resolver = make_mock_resolver();

    SEPPIA_TEST_THROWS((void)url::fetch(base + "/ok"), std::invalid_argument);

    url::FetchOptions opts{};
    opts.allow_http = true;
    opts.timeout_ms = 5000;

    {
        const url::FetchResult r = url::detail::fetch_with(base + "/ok", opts, resolver);
        SEPPIA_TEST_EQ(body_str(r.body), std::string("PNG_OK_PAYLOAD"));
        SEPPIA_TEST_EQ(r.content_type, std::string("image/png"));
        SEPPIA_TEST_EQ(r.final_url, base + "/ok");
    }
    {
        const url::FetchResult r = url::detail::fetch_with(base + "/chunked", opts, resolver);
        SEPPIA_TEST_EQ(body_str(r.body), std::string("HELLO_WORLD"));
        SEPPIA_TEST_EQ(r.content_type, std::string("image/webp"));
    }
    {
        const url::FetchResult r = url::detail::fetch_with(base + "/eof", opts, resolver);
        SEPPIA_TEST_EQ(body_str(r.body), std::string("EOF_BODY"));
        SEPPIA_TEST_EQ(r.content_type, std::string("image/jpeg"));
    }
    {
        const url::FetchResult r = url::detail::fetch_with(base + "/redir-1", opts, resolver);
        SEPPIA_TEST_EQ(body_str(r.body), std::string("PNG_OK_PAYLOAD"));
        SEPPIA_TEST_EQ(r.final_url, base + "/ok");
    }

    {
        url::FetchOptions cap_opts = opts;
        cap_opts.max_bytes = 64;
        SEPPIA_TEST_THROWS((void)url::detail::fetch_with(base + "/cl-too-big", cap_opts, resolver),
                           std::runtime_error);
        SEPPIA_TEST_THROWS((void)url::detail::fetch_with(base + "/stream-too-big", cap_opts, resolver),
                           std::runtime_error);
        SEPPIA_TEST_THROWS((void)url::detail::fetch_with(base + "/chunked-too-big", cap_opts, resolver),
                           std::runtime_error);
    }

    SEPPIA_TEST_THROWS((void)url::detail::fetch_with(base + "/redir-loop", opts, resolver),
                       std::runtime_error);
    SEPPIA_TEST_THROWS((void)url::detail::fetch_with(base + "/not-found", opts, resolver),
                       std::runtime_error);

    for (const char* ssrf_path :
         {"/redir-metadata", "/redir-loopback", "/redir-ipv6-loopback", "/redir-localhost",
          "/redir-internal", "/redir-obfuscated"}) {
        SEPPIA_TEST_THROWS((void)url::detail::fetch_with(base + ssrf_path, opts, resolver),
                           std::runtime_error);
    }
    SEPPIA_TEST_THROWS((void)url::detail::fetch_with(base + "/redir-file", opts, resolver),
                       std::invalid_argument);

    {
        url::FetchOptions tls_opts{};
        tls_opts.allow_http = false;
        tls_opts.timeout_ms = 500;
        const std::string https_url = "https://mock-cdn.test:" + std::to_string(srv.port()) + "/ok";
        SEPPIA_TEST_THROWS((void)url::detail::fetch_with(https_url, tls_opts, resolver),
                           std::runtime_error);
    }

    {
        url::FetchOptions fast_opts = opts;
        fast_opts.timeout_ms = 150;
        const auto t0 = std::chrono::steady_clock::now();
        SEPPIA_TEST_THROWS((void)url::detail::fetch_with(base + "/stall", fast_opts, resolver),
                           std::runtime_error);
        const auto dt_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
                .count();
        SEPPIA_TEST_CHECK(dt_ms < 1500);
    }
}

void test_openai_image_url_integration() {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    FakeConfig cfg;
    cfg.model_id = "inkling-vision-url";
    cfg.has_vision = true;
    cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode(
            std::string(models::inkling2::k_message_model) +
                std::string(models::inkling2::k_content_text) + "ok" +
                std::string(models::inkling2::k_end_message) +
                std::string(models::inkling2::k_end_sampling),
            true);
    };
    test::TestServer ts(cfg, fmt);

    constexpr const char* k_png_1x1 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    auto make_img_req = [&](std::string_view uri) {
        return Json{
            {"model", "inkling-vision-url"},
            {"messages",
             Json::array({{{"role", "user"},
                           {"content",
                            Json::array({{{"type", "text"}, {"text", "describe"}},
                                         {{"type", "image_url"},
                                          {"image_url", {{"url", std::string(uri)}}}}})}}})},
        };
    };

    const Json ok = test::post_json(ts.cli, "/v1/chat/completions", make_img_req(k_png_1x1), 200);
    SEPPIA_TEST_EQ(ok.at("choices")[0].at("message").at("content").get<std::string>(), "ok");
    SEPPIA_TEST_EQ(ts.engine.calls().back().image_count, 1);

    const std::vector<const char*> rejected_urls = {
        "http://example.com/a.png",
        "file:///etc/passwd",
        "ftp://example.com/a.png",
        "gopher://127.0.0.1/",
        "https://127.0.0.1/a.png",
        "https://169.254.169.254/latest/meta-data/",
        "https://localhost/a.png",
        "https://metadata.google.internal/a.png",
        "https://[::1]/a.png",
        "https://[::ffff:127.0.0.1]/a.png",
        "https://user:pass@example.com/a.png",
        "https://2130706433/a.png",
        "https://0x7f000001/a.png",
        "https://0177.0.0.1/a.png",
    };
    for (const char* bad_url : rejected_urls) {
        const Json err = test::post_json(ts.cli, "/v1/chat/completions", make_img_req(bad_url), 400);
        test::check_openai_error(err, "invalid_request_error", 400, "messages");
        const std::string msg = err.at("error").at("message").get<std::string>();
        SEPPIA_TEST_CHECK(msg.find("127.0.0.1") == std::string::npos);
        SEPPIA_TEST_CHECK(msg.find("169.254.169.254") == std::string::npos);
        SEPPIA_TEST_CHECK(msg.find("metadata.google.internal") == std::string::npos);
    }
}

void test_multithreaded_url_stress() {
    MockHttpServer srv;
    const std::string ok_url = "http://mock-cdn.test:" + std::to_string(srv.port()) + "/ok";
    const auto resolver = make_mock_resolver();
    url::FetchOptions fetch_opts{};
    fetch_opts.allow_http = true;
    fetch_opts.timeout_ms = 5000;

    constexpr int k_threads = 16;
    std::barrier gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 200; ++i) {
                    const url::ParsedUrl u =
                        url::parse("https://cdn.example.com:8443/img/" + std::to_string(t) + "/" +
                                   std::to_string(i) + ".png?q=1");
                    if (u.port != 8443 || u.host != "cdn.example.com") {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!url::is_private_ip("169.254.169.254") ||
                        !url::is_private_ip("::ffff:127.0.0.1") ||
                        url::is_private_ip("93.184.216.34") ||
                        !url::is_blocked_host("metadata.google.internal") ||
                        url::is_blocked_host("cdn.example.com")) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const auto pinned = url::resolve("93.184.216.34", 443);
                    if (pinned.size() != 1 || pinned[0] != "93.184.216.34") {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                for (int i = 0; i < 4; ++i) {
                    const url::FetchResult r = url::detail::fetch_with(ok_url, fetch_opts, resolver);
                    if (body_str(r.body) != "PNG_OK_PAYLOAD") {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

}  // namespace

int main() {
    return seppia::test::run("core_url", [] {
        test_parse_valid_and_adversarial();
        test_is_private_ip_and_blocked_host();
        test_resolve_blocks_private_and_pins_public();
        test_loopback_http_fetch_and_ssrf_redirects();
        test_openai_image_url_integration();
        test_multithreaded_url_stress();
    });
}
