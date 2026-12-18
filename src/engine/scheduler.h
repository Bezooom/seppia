#pragma once

#include "seppia/engine.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace seppia {

using Clock = std::chrono::steady_clock;

struct JobBatch {
    std::vector<int32_t> tokens;
    std::vector<TokenLogprob> logprobs;
    std::optional<std::string> failure;
    int failure_status = 500;
    bool end = false;

    bool empty() const noexcept {
        return tokens.empty() && logprobs.empty() && !failure.has_value() && !end;
    }
};

struct JobSpec {
    std::vector<int32_t> prompt_ids;
    std::vector<PromptImage> images;
    std::array<int, 4> checkpoint_splits{0, 0, 0, 0};
    int checkpoint_split_count = 0;
    uint64_t tenant_ns = 0;
    int max_new_tokens = 0;
    Sampling sampling{};
    std::string request_id;
    std::string prefix_hash_hex;
    std::string trace_id;
    std::string span_id;
    std::string model_id;
};

struct JobSnapshot {
    std::string job_id;
    std::string request_id;
    std::string trace_id;
    std::string model_id;
    std::string phase;
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int prefill_done = 0;
    int prefill_total = 0;
    int generated_tokens = 0;
    double elapsed_s = 0.0;
    double queue_wait_s = 0.0;
    double tok_s = 0.0;
    bool cancel_requested = false;
};

class Job {
  public:
    static constexpr std::size_t k_max_buffered_tokens = 512;

    explicit Job(JobSpec spec);
    Job(std::vector<int32_t>&& prompt_ids, int max_new_tokens, Sampling sampling);

    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    const std::string id;
    const std::string request_id;
    const std::string prefix_hash_hex;
    const std::string trace_id;
    const std::string span_id;
    const std::string model_id;
    const std::vector<int32_t> prompt_ids;
    const std::vector<PromptImage> images;
    const std::array<int, 4> checkpoint_splits;
    const int checkpoint_split_count;
    const uint64_t tenant_ns;
    const int max_new_tokens;
    const Sampling sampling;
    const Clock::time_point submitted_at;

    void cancel(CancelReason reason = CancelReason::client_disconnect) noexcept {
        if (reason == CancelReason::none) return;
        uint8_t expected = 0;
        cancel_reason_.compare_exchange_strong(expected, static_cast<uint8_t>(reason),
                                               std::memory_order_acq_rel,
                                               std::memory_order_acquire);
    }

    bool is_cancelled() const noexcept {
        return cancel_reason_.load(std::memory_order_acquire) != 0;
    }

    CancelReason cancel_reason() const noexcept {
        return static_cast<CancelReason>(cancel_reason_.load(std::memory_order_acquire));
    }

    CancelToken cancel_token() const noexcept { return CancelToken{&cancel_reason_}; }

    void set_wake_callback(std::function<void()> cb);

    std::optional<Clock::time_point> started_at() const;
    int reused_tokens() const noexcept { return reused_tokens_.load(std::memory_order_acquire); }
    int cache_created_tokens() const noexcept {
        return cache_created_tokens_.load(std::memory_order_acquire);
    }
    bool prefill_done() const noexcept { return prefill_done_.load(std::memory_order_acquire); }
    int prefill_done_tokens() const noexcept {
        return prefill_done_tokens_.load(std::memory_order_acquire);
    }
    int prefill_total_tokens() const noexcept {
        return prefill_total_tokens_.load(std::memory_order_acquire);
    }
    int generated_tokens() const noexcept {
        return generated_tokens_.load(std::memory_order_acquire);
    }

    GenerateStats wait_stats() const;
    std::optional<GenerateStats> try_stats() const;
    JobBatch take(Clock::duration timeout);
    JobBatch try_take();

  private:
    friend class Scheduler;

    void mark_started();
    void record_prefill_progress(int done, int total) noexcept;
    void record_prefill(int reused, int created);
    void record_generated(int count) noexcept;
    void record_stats(const GenerateStats& stats);
    void push(std::span<const int32_t> tokens, std::span<TokenLogprob> logprobs = {});
    bool push_bounded(std::span<const int32_t> tokens, std::span<TokenLogprob> logprobs = {});
    void fail(std::string message, int status = 500);
    void finish();

    JobBatch drain_locked();
    JobSnapshot snapshot(bool is_active, Clock::time_point now) const;

    std::atomic<uint8_t> cancel_reason_{0};
    std::atomic<int> reused_tokens_{0};
    std::atomic<int> cache_created_tokens_{0};
    std::atomic<bool> prefill_done_{false};
    std::atomic<int> prefill_done_tokens_{0};
    std::atomic<int> prefill_total_tokens_{0};
    std::atomic<int> generated_tokens_{0};
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    std::function<void()> wake_cb_;
    std::deque<int32_t> tokens_;
    std::deque<TokenLogprob> logprobs_;
    std::optional<std::string> failure_;
    int failure_status_ = 500;
    std::optional<Clock::time_point> started_at_;
    std::optional<Clock::time_point> first_token_at_;
    std::optional<GenerateStats> stats_;
    bool end_ = false;
    bool finished_ = false;
};

struct SchedulerStats {
    int waiting = 0;
    int running = 0;
    int max_queue = 0;
};

class Scheduler {
  public:
    Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    bool submit(std::shared_ptr<Job> job);
    void withdraw(const std::shared_ptr<Job>& job,
                  CancelReason reason = CancelReason::client_disconnect);
    bool cancel_by_id(std::string_view id, CancelReason reason = CancelReason::admin_cancel);
    std::vector<JobSnapshot> in_flight() const;
    void set_max_queue(int max_queue) noexcept;
    int max_queue() const noexcept { return max_queue_.load(std::memory_order_acquire); }
    SchedulerStats stats() const;
    void close();

  private:
    void worker_loop();
    void run_job(Job& job);

    Engine& engine_;
    const std::vector<int32_t> stop_list_;
    const std::unordered_set<int32_t> stop_set_;
    const int max_slots_;
    std::atomic<int> max_queue_{0};
    std::mutex close_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> waiting_;
    std::vector<std::shared_ptr<Job>> active_;
    bool closed_ = false;
    std::vector<std::thread> workers_;
};

}  // namespace seppia
