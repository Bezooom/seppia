#pragma once

#include "seppia/engine.h"
#include "serve/telemetry.h"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli {

struct HudRequest {
    std::string id;
    std::string time;
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int prefilled_tokens = 0;
    int completion_tokens = 0;
    double prefill_s = 0.0;
    double tok_s = 0.0;
    double ttft_s = 0.0;
    double accept = 0.0;
    std::string finish;
};

struct HudMessage {
    std::string time;
    std::string level;
    std::string text;
};

struct HudInFlight {
    bool active = false;
    bool prefilled = false;
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int prefill_done = 0;
    int prefill_total = 0;
    int generated_tokens = 0;
    double elapsed_s = 0.0;
    double prefill_s = 0.0;
    double rate_tok_s = 0.0;
};

struct HudState {
    LiveStats stats{};
    serve::telemetry::Snapshot tel{};
    std::string url;
    std::string key_mode = "none";
    std::string lang = "en";
    bool structured_outputs = true;
    HudInFlight in_flight{};
    std::vector<HudMessage> messages;
    std::vector<HudRequest> recent;
    std::size_t total = 0;
    std::size_t truncated = 0;
    std::size_t cancelled = 0;
    double median_tok_s = 0.0;
};

std::string format_hud(const HudState& state, bool color, std::size_t rows, int term_cols = 0);

class HudTracker {
  public:
    void feed(std::string_view word, std::string_view fields);
    void note_accept(double accept);
    void tick(double elapsed_s);

    HudState& state() { return state_; }
    const HudState& state() const { return state_; }

  private:
    struct Pending {
        int reused = 0;
        int prefilled = 0;
        double prefill_s = 0.0;
    };

    void reset_in_flight();

    HudState state_;
    std::vector<double> speeds_;
    std::map<std::string, Pending> pending_;
    double last_accept_ = 0.0;
    double rate_tok_s_ = 0.0;
    double prefill_mark_s_ = 0.0;
};

class LoadProgressHud {
  public:
    explicit LoadProgressHud(bool enabled, std::string default_label = {});
    ~LoadProgressHud();

    LoadProgressHud(const LoadProgressHud&) = delete;
    LoadProgressHud& operator=(const LoadProgressHud&) = delete;

    void stop();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Hud {
  public:
    using Refresh = std::function<void(HudState&)>;

    Hud();
    ~Hud();

    Hud(const Hud&) = delete;
    Hud& operator=(const Hud&) = delete;

    void start(Refresh refresh, std::size_t rows);
    void stop();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
