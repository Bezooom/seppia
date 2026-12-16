#pragma once

#include "seppia/engine.h"
#include "serve/protocol.h"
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
    forbidden,
    unknown_model,
    not_found,
    conflict,
    length_required,
    payload_too_large,
    header_too_large,
    rate_limit,
    server_busy,
    draining,
    internal_error,
    count,
};

struct Histogram {
    static constexpr std::size_t k_max_buckets = 16;

    explicit Histogram(std::span<const double> bounds_in) noexcept;

    void observe(double value_s) noexcept;
    double quantile(double q) const noexcept;
    uint64_t count() const noexcept;
    double sum_s() const noexcept;
    std::span<const double> bounds() const noexcept { return bounds_; }
    uint64_t bucket_at(std::size_t idx) const noexcept;

  private:
    std::span<const double> bounds_;
    std::array<std::atomic<uint64_t>, k_max_buckets + 1> buckets_{};
    std::atomic<uint64_t> sum_us_{0};
};

struct RuntimeLimitMetrics {
    int max_queue = 64;
    int max_batch = 1;
    int max_connections = 1024;
    int rpm_limit = 0;
    int tpm_limit = 0;
};

class Metrics {
  public:
    Metrics();
    Metrics(const Metrics&) = delete;
    Metrics& operator=(const Metrics&) = delete;

    void register_model(std::string_view model_id);

    void observe_ttft(double seconds) noexcept { ttft_.observe(seconds); }
    void observe_tpot(double seconds) noexcept { tpot_.observe(seconds); }
    void observe_itl(double seconds) noexcept { itl_.observe(seconds); }
    void observe_queue_wait(double seconds) noexcept { queue_wait_.observe(seconds); }
    void observe_e2e(double seconds) noexcept { e2e_.observe(seconds); }

    const Histogram& ttft_histogram() const noexcept { return ttft_; }
    const Histogram& tpot_histogram() const noexcept { return tpot_; }
    const Histogram& itl_histogram() const noexcept { return itl_; }
    const Histogram& queue_wait_histogram() const noexcept { return queue_wait_; }
    const Histogram& e2e_histogram() const noexcept { return e2e_; }

    void set_draining(bool draining) noexcept {
        draining_.store(draining, std::memory_order_release);
    }
    bool is_draining() const noexcept { return draining_.load(std::memory_order_acquire); }

    void set_runtime_limits(const RuntimeLimitMetrics& limits) noexcept;
    void set_running(std::string_view model_id, int running);
    void set_waiting(std::string_view model_id, int waiting);
    int running_peak(std::string_view model_id) const;
    int waiting_peak(std::string_view model_id) const;

    void record_rejection(int http_code, RejectReason reason) noexcept;
    void record_request(std::string_view model_id, ApiProtocol protocol, FinishReason finish);
    void record_cancellation(std::string_view model_id, CancelReason reason);
    void record_tokens(std::string_view model_id, int prompt_tokens, int reused_tokens,
                       int generated_tokens, ReuseMode reuse = ReuseMode::extend);
    void record_spec(std::string_view model_id, int draft_tokens, int accepted_tokens,
                     double accept_rate);
    void record_preemptions(std::string_view model_id, uint64_t delta);

    std::string render_prometheus(const ModelRouter* router = nullptr,
                                  std::span<const int> gpu_devices = {}) const;

    static std::string escape_label(std::string_view raw);

  private:
    static constexpr std::size_t k_proto_count = 4;
    static constexpr std::size_t k_finish_count = 4;
    static constexpr std::size_t k_cancel_src_count = 4;

    struct ModelCounters {
        std::atomic<uint64_t> prefix_hits_l1{0};
        std::atomic<uint64_t> prefix_hits_l2{0};
        std::atomic<uint64_t> prefix_hits_l3{0};
        std::atomic<uint64_t> prefix_queries_tokens{0};
        std::atomic<uint64_t> prompt_tokens{0};
        std::atomic<uint64_t> generated_tokens{0};
        std::atomic<uint64_t> spec_draft_tokens{0};
        std::atomic<uint64_t> spec_accepted_tokens{0};
        std::atomic<uint64_t> spec_accept_rate_milli{0};
        std::atomic<uint64_t> preemptions{0};
        std::atomic<int> running_peak{0};
        std::atomic<int> waiting_peak{0};
        std::array<std::atomic<uint64_t>, k_proto_count * k_finish_count> requests{};
        std::array<std::atomic<uint64_t>, k_cancel_src_count> cancellations{};
    };

    ModelCounters* find_or_fallback(std::string_view model_id) const;
    static void atomic_fetch_max(std::atomic<int>& dst, int val) noexcept;

    Histogram ttft_;
    Histogram tpot_;
    Histogram itl_;
    Histogram queue_wait_;
    Histogram e2e_;
    std::atomic<bool> draining_{false};
    std::atomic<int> lim_max_queue_{64};
    std::atomic<int> lim_max_batch_{1};
    std::atomic<int> lim_max_connections_{1024};
    std::atomic<int> lim_rpm_{0};
    std::atomic<int> lim_tpm_{0};
    std::array<std::atomic<uint64_t>, static_cast<std::size_t>(RejectReason::count)> rejections_{};

    mutable std::mutex models_mu_;
    std::unordered_map<std::string, std::unique_ptr<ModelCounters>> model_counters_;
    mutable ModelCounters fallback_counters_;
};

}  // namespace seppia::serve
