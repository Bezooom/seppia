#include "engine/scheduler.h"

#include "core/log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <iterator>
#include <random>
#include <span>
#include <string>
#include <utility>

namespace seppia {
namespace {

std::string random_hex32() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return std::string(buf, 32);
}

}  // namespace

Job::Job(std::vector<int32_t>&& prompt_ids_in, int max_new_tokens_in, Sampling sampling_in,
         std::vector<PromptImage>&& images_in, std::array<int, 4> checkpoint_splits_in,
         int checkpoint_split_count_in, uint64_t tenant_ns_in, std::string request_id_in,
         std::string prefix_hash_hex_in)
    : id("chatcmpl-" + random_hex32()),
      request_id(std::move(request_id_in)),
      prefix_hash_hex(std::move(prefix_hash_hex_in)),
      prompt_ids(std::move(prompt_ids_in)),
      images(std::move(images_in)),
      checkpoint_splits(checkpoint_splits_in),
      checkpoint_split_count(std::clamp(checkpoint_split_count_in, 0, 4)),
      tenant_ns(tenant_ns_in),
      max_new_tokens(max_new_tokens_in),
      sampling(std::move(sampling_in)),
      submitted_at(Clock::now()) {}

void Job::set_wake_callback(std::function<void()> cb) {
    bool should_fire = false;
    std::function<void()> fire_cb;
    {
        std::lock_guard lock(mu_);
        wake_cb_ = std::move(cb);
        should_fire = wake_cb_ && (!tokens_.empty() || !logprobs_.empty() || failure_.has_value() ||
                                   end_ || finished_ ||
                                   prefill_done_.load(std::memory_order_acquire));
        if (should_fire) fire_cb = wake_cb_;
    }
    if (should_fire && fire_cb) fire_cb();
}

std::optional<Clock::time_point> Job::started_at() const {
    std::lock_guard lock(mu_);
    return started_at_;
}

GenerateStats Job::wait_stats() const {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return finished_; });
    if (stats_.has_value()) return *stats_;
    GenerateStats fallback{};
    fallback.prompt_tokens = static_cast<int>(prompt_ids.size());
    fallback.reused_tokens = reused_tokens_.load(std::memory_order_acquire);
    fallback.cache_created_tokens = cache_created_tokens_.load(std::memory_order_acquire);
    return fallback;
}

std::optional<GenerateStats> Job::try_stats() const {
    std::lock_guard lock(mu_);
    if (stats_.has_value()) return stats_;
    if (!finished_) return std::nullopt;
    GenerateStats fallback{};
    fallback.prompt_tokens = static_cast<int>(prompt_ids.size());
    fallback.reused_tokens = reused_tokens_.load(std::memory_order_acquire);
    fallback.cache_created_tokens = cache_created_tokens_.load(std::memory_order_acquire);
    return fallback;
}

JobBatch Job::drain_locked() {
    JobBatch batch;
    batch.tokens.assign(tokens_.begin(), tokens_.end());
    tokens_.clear();
    batch.logprobs.assign(std::make_move_iterator(logprobs_.begin()),
                          std::make_move_iterator(logprobs_.end()));
    logprobs_.clear();
    batch.failure = std::exchange(failure_, std::nullopt);
    batch.end = std::exchange(end_, false);
    return batch;
}

JobBatch Job::take(Clock::duration timeout) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, timeout, [&] {
        return !tokens_.empty() || !logprobs_.empty() || failure_.has_value() || end_;
    });
    return drain_locked();
}

JobBatch Job::try_take() {
    std::lock_guard lock(mu_);
    return drain_locked();
}

void Job::mark_started() {
    std::lock_guard lock(mu_);
    started_at_ = Clock::now();
}

void Job::record_prefill(int reused, int created) {
    reused_tokens_.store(reused > 0 ? reused : 0, std::memory_order_release);
    cache_created_tokens_.store(created > 0 ? created : 0, std::memory_order_release);
    prefill_done_.store(true, std::memory_order_release);
    std::function<void()> cb;
    {
        std::lock_guard lock(mu_);
        cb = wake_cb_;
    }
    cv_.notify_all();
    if (cb) cb();
}

void Job::record_stats(const GenerateStats& stats) {
    std::lock_guard lock(mu_);
    stats_ = stats;
    reused_tokens_.store(stats.reused_tokens > 0 ? stats.reused_tokens : 0,
                         std::memory_order_release);
    cache_created_tokens_.store(stats.cache_created_tokens > 0 ? stats.cache_created_tokens : 0,
                                std::memory_order_release);
}

void Job::push(std::span<const int32_t> tokens, std::span<TokenLogprob> logprobs) {
    (void)push_bounded(tokens, logprobs);
}

bool Job::push_bounded(std::span<const int32_t> tokens, std::span<TokenLogprob> logprobs) {
    if (tokens.empty() && logprobs.empty()) return true;
    std::function<void()> cb;
    bool overflow = false;
    {
        std::lock_guard lock(mu_);
        if (tokens_.size() + tokens.size() > k_max_buffered_tokens ||
            logprobs_.size() + logprobs.size() > k_max_buffered_tokens) {
            overflow = true;
            cancel_.store(true, std::memory_order_release);
            if (!failure_.has_value()) failure_ = "slow_loris_cancel";
        } else {
            tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
            logprobs_.insert(logprobs_.end(), std::make_move_iterator(logprobs.begin()),
                             std::make_move_iterator(logprobs.end()));
        }
        cb = wake_cb_;
    }
    cv_.notify_all();
    if (cb) cb();
    return !overflow;
}

void Job::fail(std::string message) {
    std::function<void()> cb;
    {
        std::lock_guard lock(mu_);
        failure_ = std::move(message);
        cb = wake_cb_;
    }
    cv_.notify_all();
    if (cb) cb();
}

void Job::finish() {
    std::function<void()> cb;
    {
        std::lock_guard lock(mu_);
        end_ = true;
        finished_ = true;
        cb = wake_cb_;
    }
    cv_.notify_all();
    if (cb) cb();
}

Scheduler::Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue)
    : engine_(engine),
      stop_list_(std::move(stop_ids)),
      stop_set_(stop_list_.begin(), stop_list_.end()),
      max_slots_(std::clamp(engine.max_batch_slots(), 1, 64)),
      max_queue_(std::max(0, max_queue)) {
    workers_.reserve(static_cast<std::size_t>(max_slots_));
    for (int i = 0; i < max_slots_; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
    if (!job) return false;
    {
        std::lock_guard lock(mu_);
        const int in_flight =
            static_cast<int>(waiting_.size()) + static_cast<int>(active_.size());
        if (closed_ || in_flight >= max_slots_ + max_queue_) return false;
        waiting_.push_back(std::move(job));
    }
    cv_.notify_one();
    return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
    if (!job) return;
    job->cancel();
    bool removed = false;
    {
        std::lock_guard lock(mu_);
        auto it = std::find(waiting_.begin(), waiting_.end(), job);
        if (it != waiting_.end()) {
            waiting_.erase(it);
            removed = true;
        }
    }
    if (removed) job->finish();
}

SchedulerStats Scheduler::stats() const {
    std::lock_guard lock(mu_);
    return SchedulerStats{
        static_cast<int>(waiting_.size()),
        static_cast<int>(active_.size()),
        max_queue_,
    };
}

void Scheduler::close() {
    std::lock_guard close_lock(close_mu_);
    std::deque<std::shared_ptr<Job>> drained;
    {
        std::lock_guard lock(mu_);
        closed_ = true;
        drained.swap(waiting_);
        for (auto& job : active_) {
            if (job) job->cancel();
        }
    }
    for (auto& job : drained) {
        job->cancel();
        job->fail("server shutting down");
        job->finish();
    }
    cv_.notify_all();
    for (std::thread& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

void Scheduler::worker_loop() {
    try {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
                if (closed_) return;
                job = waiting_.front();
                waiting_.pop_front();
                active_.push_back(job);
            }
            try {
                run_job(*job);
            } catch (const std::exception& e) {
                log::error(std::string("scheduler worker exception: ") + e.what());
                job->fail(std::string("generation failed: ") + e.what());
            } catch (...) {
                log::error("scheduler worker exception: unknown");
                job->fail("generation failed: unknown exception");
            }
            job->finish();
            {
                std::lock_guard lock(mu_);
                auto it = std::find(active_.begin(), active_.end(), job);
                if (it != active_.end()) active_.erase(it);
            }
        }
    } catch (const std::exception& e) {
        log::error(std::string("scheduler fatal worker error: ") + e.what());
    } catch (...) {
        log::error("scheduler fatal worker error: unknown");
    }
}

void Scheduler::run_job(Job& job) {
    if (job.is_cancelled()) return;
    job.mark_started();
    const double queue_wait_s =
        std::chrono::duration<double>(job.started_at().value_or(Clock::now()) - job.submitted_at)
            .count();

    {
        char started[128];
        std::snprintf(started, sizeof(started), "id=%s prompt=%zu", job.id.c_str(),
                      job.prompt_ids.size());
        log::emit("start", started);
    }

    int emitted = 0;
    std::vector<int32_t> batch;
    batch.reserve(16);
    std::vector<TokenLogprob> lp_batch;
    std::vector<TokenLogprob> pending_lp;
    std::size_t lp_idx = 0;
    auto last_report = std::chrono::steady_clock::now();
    const bool want_lp = job.sampling.logprobs;
    if (want_lp) lp_batch.reserve(16);
    std::function<void(std::span<const TokenLogprob>)> on_token_logprobs;
    if (want_lp) {
        on_token_logprobs = [&](std::span<const TokenLogprob> rows) {
            pending_lp.insert(pending_lp.end(), rows.begin(), rows.end());
        };
    }
    const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
        batch.clear();
        lp_batch.clear();
        if (tokens.size() > batch.capacity()) batch.reserve(tokens.size());
        if (want_lp && tokens.size() > lp_batch.capacity()) lp_batch.reserve(tokens.size());
        bool keep_going = true;
        for (int32_t tok : tokens) {
            if (job.is_cancelled()) {
                keep_going = false;
                break;
            }
            batch.push_back(tok);
            ++emitted;
            const bool is_stop = stop_set_.contains(tok);
            const bool have_lp =
                want_lp && lp_idx < pending_lp.size() && pending_lp[lp_idx].token_id == tok;
            if (is_stop) {
                if (have_lp) ++lp_idx;
                keep_going = false;
                break;
            }
            if (have_lp) {
                lp_batch.push_back(std::move(pending_lp[lp_idx]));
                ++lp_idx;
            }
            if (emitted >= job.max_new_tokens || job.is_cancelled()) {
                keep_going = false;
                break;
            }
        }
        if (!batch.empty() && keep_going) {
            const auto now = std::chrono::steady_clock::now();
            if (now - last_report >= std::chrono::milliseconds(200)) {
                last_report = now;
                char progress[96];
                std::snprintf(progress, sizeof(progress), "id=%s generated=%d", job.id.c_str(),
                              emitted);
                log::progress("decode", progress);
            }
        }
        if (want_lp) {
            if (keep_going) {
                pending_lp.erase(pending_lp.begin(),
                                 pending_lp.begin() + static_cast<std::ptrdiff_t>(lp_idx));
            } else {
                pending_lp.clear();
            }
            lp_idx = 0;
        }
        if (!batch.empty() && job.sampling.constraint != nullptr) {
            job.sampling.constraint->commit();
        }
        if (!job.push_bounded(batch, lp_batch)) {
            keep_going = false;
        }
        return keep_going;
    };

    try {
        const Prompt prompt{job.prompt_ids, job.images, job.checkpoint_splits,
                            job.checkpoint_split_count, job.tenant_ns};
        const auto on_prefill = [&](int reused, int created) {
            job.record_prefill(reused, created);
            char done[128];
            std::snprintf(done, sizeof(done), "id=%s reused=%d created=%d", job.id.c_str(), reused,
                          created);
            log::progress("prefilled", done);
        };
        GenerateStats st = engine_.generate(
            prompt, job.max_new_tokens, job.sampling, stop_list_, on_tokens, job.cancel_token(),
            on_prefill, on_token_logprobs);
        st.queue_wait_s = queue_wait_s;
        job.record_stats(st);
        char fields[256];
        std::snprintf(fields, sizeof(fields),
                      "id=%s reuse=%.*s reused=%d prefilled=%d generated=%d prefill_s=%.3f decode_s=%.3f",
                      job.id.c_str(),
                      static_cast<int>(name_of(st.reuse).size()), name_of(st.reuse).data(),
                      st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.generated_tokens,
                      st.prefill_s, st.decode_s);
        log::emit("request", fields);
    } catch (const std::exception& e) {
        log::error(std::string("generation failed: ") + e.what());
        job.fail(std::string("generation failed: ") + e.what());
    } catch (...) {
        log::error("generation failed: unknown exception");
        job.fail("generation failed: unknown exception");
    }
}

}  // namespace seppia
