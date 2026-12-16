#pragma once

#include "serve/chat.h"
#include "serve/metrics.h"
#include "serve/router.h"

#include <cstdint>
#include <memory>
#include <string>

namespace seppia::serve {

enum class ServerPhase : uint8_t {
    loading,
    ready,
    draining,
    stopped,
};

class Server {
  public:
    Server(ModelRouter& router, ServerOptions options = {});
    ~Server() noexcept;

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    bool bind(const std::string& host, int port);
    int port() const noexcept;
    int admin_port() const noexcept;
    bool listen();
    void start();
    void set_ready(bool ready) noexcept;
    void begin_drain(double timeout_s = 30.0) noexcept;
    void stop() noexcept;

    ServerPhase phase() const noexcept;
    ServerStats stats() const noexcept;
    Metrics& metrics() noexcept;
    const std::string& model_id() const noexcept;
    int max_model_len() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::serve
