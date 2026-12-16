#pragma once

#include "serve/router.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace seppia::serve {

enum class RejectReason : uint8_t {
    bad_request = 0,
    unauthorized,
    unknown_model,
    not_found,
    length_required,
    payload_too_large,
    header_too_large,
    rate_limited,
    server_busy,
    draining,
    internal_error,
    count,
};

struct LatencyHistogram {
    static constexpr std::size_t k_bucket_count = 13;
    static constexpr std::array<double, k_bucket_count> k_bounds_s = {
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
    };

    std::array<std::atomic<uint64_t>, k_bucket_count + 1> buckets{};
    std::atomic<uint64_t> sum_us{0};

    void observe(double value_s) noexcept;
};

class Metrics {
  public:
    Metrics() = default;
    Metrics(const Metrics&) = delete;
    Metrics& operator=(const Metrics&) = delete;

    void register_model(std::string_view model_id);
    void observe_ttft(double seconds) noexcept { ttft_.observe(seconds); }
    void observe_itl(double seconds) noexcept { itl_.observe(seconds); }
    void observe_queue_wait(double seconds) noexcept { queue_wait_.observe(seconds); }

    void record_rejection(int http_code, RejectReason reason) noexcept;
    void record_tokens(std::string_view model_id, int prompt_tokens, int reused_tokens,
                       int generated_tokens);

    std::string render_prometheus(const ModelRouter* router = nullptr,
                                  std::span<const int> gpu_devices = {}) const;

    static std::string escape_label(std::string_view raw);

  private:
    struct ModelCounters {
        std::atomic<uint64_t> prefix_hits_tokens{0};
        std::atomic<uint64_t> prefix_queries_tokens{0};
        std::atomic<uint64_t> prompt_tokens{0};
        std::atomic<uint64_t> generated_tokens{0};
    };

    ModelCounters* find_or_fallback(std::string_view model_id) const;

    LatencyHistogram ttft_;
    LatencyHistogram itl_;
    LatencyHistogram queue_wait_;
    std::array<std::atomic<uint64_t>, static_cast<std::size_t>(RejectReason::count)> rejections_{};

    mutable std::mutex models_mu_;
    std::unordered_map<std::string, std::unique_ptr<ModelCounters>> model_counters_;
    mutable ModelCounters fallback_counters_;
};

}  // namespace seppia::serve
