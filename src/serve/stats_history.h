#pragma once

#include "core/log.h"
#include "engine/scheduler.h"
#include "seppia/engine.h"
#include "serve/async_server.h"
#include "serve/metrics.h"
#include "serve/openai.h"
#include "serve/telemetry.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::serve {

struct GpuHistorySample {
    int device_index = 0;
    std::optional<uint64_t> vram_used_bytes;
    std::optional<uint64_t> vram_total_bytes;
    std::optional<int> util_pct;
    std::optional<int> mem_util_pct;
    std::optional<int> temp_c;
    std::optional<double> power_w;
    uint64_t throttle_mask = 0;
};

struct HistorySample {
    int64_t ts_ms = 0;
    std::string ts_utc;
    std::vector<GpuHistorySample> gpus;
    std::optional<uint64_t> vram_used_bytes;
    std::optional<uint64_t> vram_total_bytes;
    std::optional<int> gpu_util_pct;
    std::optional<int> gpu_mem_util_pct;
    std::optional<int> gpu_temp_c;
    std::optional<double> gpu_power_w;
    uint64_t ram_used_bytes = 0;
    uint64_t ram_total_bytes = 0;
    std::optional<double> cpu_pct;
    double decode_tok_s = 0.0;
    double prefill_tok_s = 0.0;
    double spec_accept_rate = 0.0;
    int kv_used_tokens = 0;
    int kv_max_tokens = 0;
    double kv_l1_ratio = 0.0;
    double kv_l2_ratio = 0.0;
    double kv_l3_ratio = 0.0;
    int running = 0;
    int waiting = 0;
    int batch_size = 0;
};

struct RequestRecord {
    std::string ts_utc;
    std::string job_id;
    std::string request_id;
    std::string trace_id;
    std::string model;
    std::string protocol;
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int generated_tokens = 0;
    double queue_wait_s = 0.0;
    double ttft_s = 0.0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double e2e_s = 0.0;
    double decode_tok_s = 0.0;
    double prefill_tok_s = 0.0;
    double spec_accept_rate = 0.0;
    std::string reuse;
    std::string finish;
};

struct MinMaxBucket {
    uint64_t count = 0;
    double ttft_min_s = 0.0;
    double ttft_max_s = 0.0;
    double decode_tok_s_min = 0.0;
    double decode_tok_s_max = 0.0;
    double prefill_tok_s_min = 0.0;
    double prefill_tok_s_max = 0.0;

    void observe(const RequestRecord& r) noexcept;
};

Json stats_json(const LiveStats& stats, const SchedulerStats& queue,
                const telemetry::Snapshot* tel_opt = nullptr);

RequestRecord build_request_record(const Job& job, std::string_view model_id,
                                   std::string_view protocol, const GenerateStats& stats,
                                   int output_tokens, double e2e_s, double ttft_s,
                                   double spec_rate, const std::optional<std::string>& finish_str);

class StatsHistory {
  public:
    static constexpr std::size_t k_default_capacity = 240;
    static constexpr std::size_t k_max_capacity = 4096;
    static constexpr std::size_t k_recent_requests_cap = 100;
    static constexpr std::size_t k_max_sse_subscribers = 16;
    static constexpr std::size_t k_sse_subscriber_queue_cap = 64;

    explicit StatsHistory(std::size_t capacity = k_default_capacity, int interval_ms = 1000);
    ~StatsHistory() noexcept;

    StatsHistory(const StatsHistory&) = delete;
    StatsHistory& operator=(const StatsHistory&) = delete;

    std::size_t capacity() const noexcept { return capacity_; }
    double interval_s() const noexcept { return static_cast<double>(interval_ms_) / 1000.0; }

    void start_sampler(std::function<HistorySample()> sample_fn, int interval_ms = 1000);
    void stop_sampler() noexcept;

    void record_sample(HistorySample sample);
    void record_request(RequestRecord record);
    void record_log(const log::Entry& entry);

    bool attach_sse(AsyncResponseHandle handle,
                    std::vector<std::pair<std::string, std::string>> headers, int max_events = 0);
    std::size_t sse_subscriber_count() const;
    void close_all_sse() noexcept;

    Json history_json(const Metrics* metrics = nullptr) const;

  private:
    struct SseSubscriber {
        std::mutex mu;
        std::deque<std::string> frames;
        AsyncResponseHandle handle;
        int max_events = 0;
        int emitted = 0;
        bool closed = false;
    };

    void broadcast_sse(std::string_view event_name, std::string_view json_payload);
    void remove_subscriber(const std::shared_ptr<SseSubscriber>& sub);

    const std::size_t capacity_;
    int interval_ms_ = 1000;

    mutable std::mutex history_mu_;
    std::deque<HistorySample> samples_;
    std::deque<RequestRecord> recent_requests_;
    MinMaxBucket cold_minmax_{};
    MinMaxBucket hot_minmax_{};
    std::string last_error_;

    mutable std::mutex sse_broker_mu_;
    std::vector<std::shared_ptr<SseSubscriber>> subscribers_;

    std::mutex sampler_mu_;
    std::condition_variable sampler_cv_;
    bool stop_sampler_ = false;
    std::thread sampler_thread_;
};

}  // namespace seppia::serve
