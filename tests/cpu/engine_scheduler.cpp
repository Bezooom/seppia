#include "engine/fake.h"
#include "engine/scheduler.h"
#include "test_support.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace {

using namespace seppia;

std::vector<int32_t> drain_job(Job& job, std::optional<std::string>* out_failure = nullptr) {
    std::vector<int32_t> tokens;
    for (;;) {
        JobBatch b = job.take(std::chrono::milliseconds(200));
        tokens.insert(tokens.end(), b.tokens.begin(), b.tokens.end());
        if (b.failure.has_value() && out_failure != nullptr) *out_failure = std::move(b.failure);
        if (b.end) break;
    }
    return tokens;
}

void test_zero_copy_prompt_move() {
    std::vector<int32_t> prompt(65536, 42);
    const int32_t* original_ptr = prompt.data();
    auto job = std::make_shared<Job>(std::move(prompt), 16, Sampling{});
    SEPPIA_TEST_EQ(job->prompt_ids.data(), original_ptr);
    SEPPIA_TEST_EQ(job->prompt_ids.size(), std::size_t{65536});
}

void test_fifo_and_bounded_queue() {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started_first = false;
    bool release_first = false;

    std::mutex order_mu;
    std::vector<int32_t> order;

    FakeConfig cfg;
    cfg.responder = [&](const Prompt& p) {
        const int32_t tag = p.ids.empty() ? -1 : p.ids[0];
        if (tag == 1) {
            std::unique_lock lk(gate_mu);
            started_first = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_first; });
        }
        {
            std::lock_guard lk(order_mu);
            order.push_back(tag);
        }
        return std::vector<int32_t>{tag * 10, 999};
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 8, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));

    {
        std::unique_lock lk(gate_mu);
        gate_cv.wait(lk, [&] { return started_first; });
    }

    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{});
    auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 8, Sampling{});
    auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 8, Sampling{});

    SEPPIA_TEST_CHECK(sched.submit(j2));
    SEPPIA_TEST_CHECK(sched.submit(j3));
    SEPPIA_TEST_CHECK(!sched.submit(j4));

    const SchedulerStats st = sched.stats();
    SEPPIA_TEST_CHECK(st.running);
    SEPPIA_TEST_EQ(st.waiting, 2);
    SEPPIA_TEST_EQ(st.max_queue, 2);

    {
        std::lock_guard lk(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();

    const auto out1 = drain_job(*j1);
    const auto out2 = drain_job(*j2);
    const auto out3 = drain_job(*j3);

    SEPPIA_TEST_EQ(out1.size(), std::size_t{2});
    SEPPIA_TEST_EQ(out1[0], 10);
    SEPPIA_TEST_EQ(out2[0], 20);
    SEPPIA_TEST_EQ(out3[0], 30);

    SEPPIA_TEST_EQ(order.size(), std::size_t{3});
    SEPPIA_TEST_EQ(order[0], 1);
    SEPPIA_TEST_EQ(order[1], 2);
    SEPPIA_TEST_EQ(order[2], 3);
}

void test_mid_run_cancel_token() {
    FakeConfig cfg;
    cfg.token_delay_s = 0.015;
    cfg.default_tokens.assign(50, 77);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 1);

    auto job = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3}, 50, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(job));

    int received = 0;
    for (;;) {
        JobBatch b = job->take(std::chrono::milliseconds(100));
        received += static_cast<int>(b.tokens.size());
        if (received >= 2) sched.withdraw(job);
        if (b.end) break;
    }

    SEPPIA_TEST_CHECK(received >= 2);
    SEPPIA_TEST_CHECK(received < 50);

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(calls[0].cancelled);
    SEPPIA_TEST_CHECK(calls[0].finish == FinishReason::cancelled);
}

void test_close_fails_waiting_jobs() {
    std::mutex mu;
    std::condition_variable cv;
    bool running = false;

    FakeConfig cfg;
    cfg.token_delay_s = 0.02;
    cfg.default_tokens.assign(100, 5);
    cfg.on_start = [&] {
        std::lock_guard lk(mu);
        running = true;
        cv.notify_all();
    };
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 100, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 100, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return running; });
    }
    SEPPIA_TEST_CHECK(sched.submit(j2));
    sched.close();

    std::optional<std::string> err;
    (void)drain_job(*j2, &err);
    SEPPIA_TEST_CHECK(err.has_value());
    SEPPIA_TEST_CHECK(err->find("shutting down") != std::string::npos);
}

void test_logprob_batch_atomicity_and_stop_filter() {
    FakeConfig cfg;
    cfg.chunk_tokens = 2;
    cfg.default_tokens = {11, 12, 999, 14, 15};
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 1);

    Sampling sampling;
    sampling.logprobs = true;
    auto job = std::make_shared<Job>(std::vector<int32_t>{1}, 8, sampling);
    SEPPIA_TEST_CHECK(sched.submit(job));

    std::vector<int32_t> tokens;
    std::vector<TokenLogprob> logprobs;
    for (;;) {
        const JobBatch b = job->take(std::chrono::milliseconds(200));
        tokens.insert(tokens.end(), b.tokens.begin(), b.tokens.end());
        logprobs.insert(logprobs.end(), b.logprobs.begin(), b.logprobs.end());
        if (b.end) break;
    }

    SEPPIA_TEST_EQ(tokens.size(), std::size_t{3});
    SEPPIA_TEST_EQ(tokens[0], 11);
    SEPPIA_TEST_EQ(tokens[1], 12);
    SEPPIA_TEST_EQ(tokens[2], 999);
    SEPPIA_TEST_EQ(logprobs.size(), std::size_t{2});
    for (const TokenLogprob& lp : logprobs) {
        SEPPIA_TEST_CHECK(lp.token_id != 999);
    }
    SEPPIA_TEST_EQ(logprobs[0].token_id, 11);
    SEPPIA_TEST_EQ(logprobs[1].token_id, 12);
}

void test_logprob_stop_token_never_pops_prior_row() {
    // Engine skips the logprob row for the stop token (Qwen4 parity): the
    // scheduler must NOT pop the previous token's row from the batch.
    {
        FakeConfig cfg;
        cfg.chunk_tokens = 1;
        cfg.default_tokens = {11, 12, 999, 14, 15};
        cfg.logprob_fn = [](int32_t tok, int top_k) {
            TokenLogprob row;
            row.token_id = tok;
            row.logprob = -0.5f;
            if (top_k > 0) row.top.push_back(TokenLogprob::Alt{tok, -0.25f});
            return row;
        };
        FakeEngine engine(std::move(cfg));
        Scheduler sched(engine, {999}, 1);

        Sampling sampling;
        sampling.logprobs = true;
        sampling.logprobs_top_k = 1;
        auto job = std::make_shared<Job>(std::vector<int32_t>{1}, 8, sampling);
        SEPPIA_TEST_CHECK(sched.submit(job));

        std::vector<int32_t> tokens;
        std::vector<TokenLogprob> logprobs;
        for (;;) {
            const JobBatch b = job->take(std::chrono::milliseconds(200));
            tokens.insert(tokens.end(), b.tokens.begin(), b.tokens.end());
            logprobs.insert(logprobs.end(), b.logprobs.begin(), b.logprobs.end());
            if (b.end) break;
        }

        SEPPIA_TEST_EQ(tokens.size(), std::size_t{3});
        SEPPIA_TEST_EQ(tokens[2], 999);
        SEPPIA_TEST_EQ(logprobs.size(), std::size_t{2});
        SEPPIA_TEST_EQ(logprobs[0].token_id, 11);
        SEPPIA_TEST_EQ(logprobs[1].token_id, 12);
    }
    // Stop token mid-chunk: rows for prior tokens in earlier chunks must
    // survive and the stop token must never append a row of its own.
    {
        FakeConfig cfg;
        cfg.chunk_tokens = 2;
        cfg.default_tokens = {11, 12, 999, 14, 15};
        cfg.logprob_fn = [](int32_t tok, int top_k) {
            TokenLogprob row;
            row.token_id = tok;
            row.logprob = -0.5f;
            if (top_k > 0) row.top.push_back(TokenLogprob::Alt{tok, -0.25f});
            return row;
        };
        FakeEngine engine(std::move(cfg));
        Scheduler sched(engine, {999}, 1);

        Sampling sampling;
        sampling.logprobs = true;
        sampling.logprobs_top_k = 1;
        auto job = std::make_shared<Job>(std::vector<int32_t>{1}, 8, sampling);
        SEPPIA_TEST_CHECK(sched.submit(job));

        std::vector<int32_t> tokens;
        std::vector<TokenLogprob> logprobs;
        for (;;) {
            const JobBatch b = job->take(std::chrono::milliseconds(200));
            tokens.insert(tokens.end(), b.tokens.begin(), b.tokens.end());
            logprobs.insert(logprobs.end(), b.logprobs.begin(), b.logprobs.end());
            if (b.end) break;
        }

        SEPPIA_TEST_EQ(tokens.size(), std::size_t{3});
        SEPPIA_TEST_EQ(logprobs.size(), std::size_t{2});
        SEPPIA_TEST_EQ(logprobs[0].token_id, 11);
        SEPPIA_TEST_EQ(logprobs[1].token_id, 12);
    }
}

void test_multi_batch_emit_and_buffer_reuse() {
    FakeConfig cfg;
    cfg.chunk_tokens = 24;
    cfg.default_tokens.clear();
    for (int32_t i = 1; i <= 70; ++i) cfg.default_tokens.push_back(i);
    cfg.default_tokens.push_back(999);
    cfg.default_tokens.push_back(71);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 1);

    auto job = std::make_shared<Job>(std::vector<int32_t>{1, 2}, 100, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(job));

    const std::vector<int32_t> out = drain_job(*job);
    SEPPIA_TEST_EQ(out.size(), std::size_t{71});
    for (std::size_t i = 0; i < 70; ++i) {
        SEPPIA_TEST_EQ(out[i], static_cast<int32_t>(i + 1));
    }
    SEPPIA_TEST_EQ(out[70], 999);
}

void test_wake_callback_reentrancy_and_late_bind() {
    FakeConfig cfg;
    cfg.chunk_tokens = 2;
    cfg.default_tokens = {10, 20, 30, 999};
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 2);

    auto job = std::make_shared<Job>(std::vector<int32_t>{1, 2}, 16, Sampling{});
    std::atomic<int> wake_hits{0};
    std::vector<int32_t> collected;
    std::mutex col_mu;
    std::condition_variable col_cv;
    bool finished = false;
    job->set_wake_callback([&] {
        wake_hits.fetch_add(1, std::memory_order_acq_rel);
        (void)job->is_cancelled();
        for (;;) {
            const JobBatch batch = job->try_take();
            if (batch.tokens.empty() && !batch.end) break;
            std::lock_guard lk(col_mu);
            collected.insert(collected.end(), batch.tokens.begin(), batch.tokens.end());
            if (batch.end) {
                finished = true;
                col_cv.notify_all();
                break;
            }
        }
    });
    SEPPIA_TEST_CHECK(sched.submit(job));
    {
        std::unique_lock lk(col_mu);
        SEPPIA_TEST_CHECK(col_cv.wait_for(lk, std::chrono::seconds(5), [&] { return finished; }));
    }
    SEPPIA_TEST_CHECK(wake_hits.load(std::memory_order_acquire) >= 1);
    SEPPIA_TEST_EQ(collected.size(), std::size_t{4});

    std::atomic<int> late_hits{0};
    job->set_wake_callback([&] { late_hits.fetch_add(1, std::memory_order_acq_rel); });
    SEPPIA_TEST_EQ(late_hits.load(std::memory_order_acquire), 1);
}

}  // namespace

int main() {
    return seppia::test::run("engine_scheduler", [] {
        test_zero_copy_prompt_move();
        test_fifo_and_bounded_queue();
        test_mid_run_cancel_token();
        test_close_fails_waiting_jobs();
        test_logprob_batch_atomicity_and_stop_filter();
        test_logprob_stop_token_never_pops_prior_row();
        test_multi_batch_emit_and_buffer_reuse();
        test_wake_callback_reentrancy_and_late_bind();
    });
}
