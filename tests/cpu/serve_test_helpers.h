#pragma once

#include "engine/fake.h"
#include "serve/http.h"
#include "test_support.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <string>
#include <utility>
#include <vector>

namespace seppia::test {

struct NamedSseEvent {
    std::string event;
    nlohmann::json data;
};

inline std::vector<NamedSseEvent> parse_named_sse(const std::string& body) {
    std::vector<NamedSseEvent> out;
    std::string cur_event;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.starts_with("event: ")) {
            cur_event = line.substr(7);
        } else if (line.starts_with("data: ")) {
            out.push_back(NamedSseEvent{cur_event, nlohmann::json::parse(line.substr(6))});
        }
    }
    return out;
}

struct TestServer {
    FakeEngine engine;
    serve::Server server;
    httplib::Client cli;

    TestServer(FakeConfig cfg, const text::ChatFormat& fmt, serve::ServerOptions opts = {})
        : engine(std::move(cfg)), server(engine, fmt, std::move(opts)), cli("127.0.0.1", bind_port()) {
        server.start();
        cli.set_read_timeout(5, 0);
    }

    ~TestServer() { server.stop(); }

  private:
    int bind_port() {
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        return server.port();
    }
};

}  // namespace seppia::test
