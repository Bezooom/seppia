#include "engine/fake.h"
#include "qwen4_chat_fixture.h"
#include "serve/router.h"
#include "test_support.h"

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

serve::ModelSpec make_spec(std::string id, std::vector<int> devices = {0}, int max_len = 4096) {
    serve::ModelSpec spec;
    spec.id = std::move(id);
    spec.device_indices = std::move(devices);
    spec.max_model_len = max_len;
    return spec;
}

serve::LoadedModel make_fake_loaded(const serve::ModelSpec& spec, const text::ChatFormat& fmt,
                                    std::size_t vram_bytes = std::size_t{1} << 28) {
    FakeConfig cfg;
    cfg.model_id = spec.id;
    cfg.max_ctx_tokens = spec.max_model_len > 0 ? spec.max_model_len : 4096;
    cfg.device_index = spec.device_indices.empty() ? 0 : spec.device_indices.front();
    cfg.resident_vram_bytes = vram_bytes;
    cfg.supports_ram_park = true;
    return serve::LoadedModel{std::make_unique<FakeEngine>(std::move(cfg)), fmt};
}

void test_card_exclusivity_and_lru_eviction() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::atomic<int> live_opens{0};
    std::atomic<int> max_concurrent_opens{0};
    std::atomic<int> open_calls{0};

    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    opts.queue_timeout_s = 5.0;

    std::vector<serve::ModelSpec> specs = {
        make_spec("model-a", {0}),
        make_spec("model-b", {0}),
    };
    serve::ModelRouter router(specs, opts, [&](const serve::ModelSpec& spec) {
        const int cur = live_opens.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = max_concurrent_opens.load(std::memory_order_relaxed);
        while (cur > prev && !max_concurrent_opens.compare_exchange_weak(prev, cur)) {
        }
        open_calls.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        live_opens.fetch_sub(1, std::memory_order_acq_rel);
        return make_fake_loaded(spec, fmt);
    });

    {
        auto acq = router.acquire("model-a");
        SEPPIA_TEST_CHECK(acq.status.ok() && acq.lease);
        SEPPIA_TEST_EQ(router.ready_count(), 1);
    }
    {
        auto acq = router.acquire("model-b");
        SEPPIA_TEST_CHECK(acq.status.ok() && acq.lease);
        SEPPIA_TEST_EQ(router.ready_count(), 1);
        SEPPIA_TEST_CHECK(router.is_ready("model-b"));
        SEPPIA_TEST_CHECK(!router.is_ready("model-a"));
    }
    SEPPIA_TEST_EQ(max_concurrent_opens.load(std::memory_order_acquire), 1);
    SEPPIA_TEST_EQ(open_calls.load(std::memory_order_acquire), 2);

    serve::RouterOptions lru_opts;
    lru_opts.max_loaded_models = 2;
    std::vector<serve::ModelSpec> lru_specs = {
        make_spec("m0", {0}),
        make_spec("m1", {1}),
        make_spec("m2", {2}),
    };
    serve::ModelRouter lru_router(
        lru_specs, lru_opts, [&](const serve::ModelSpec& spec) { return make_fake_loaded(spec, fmt); });
    SEPPIA_TEST_CHECK(lru_router.load("m0").ok());
    SEPPIA_TEST_CHECK(lru_router.load("m1").ok());
    {
        auto touch = lru_router.acquire("m0");
        SEPPIA_TEST_CHECK(touch.status.ok());
    }
    SEPPIA_TEST_CHECK(lru_router.load("m2").ok());
    SEPPIA_TEST_CHECK(lru_router.is_ready("m0"));
    SEPPIA_TEST_CHECK(!lru_router.is_ready("m1"));
    SEPPIA_TEST_CHECK(lru_router.is_ready("m2"));
}

void test_anti_thrash_cancel_timeout_and_lease_lifetime() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    opts.queue_timeout_s = 0.08;

    serve::ModelRouter router(
        {make_spec("m-a", {0}), make_spec("m-b", {0})}, opts,
        [&](const serve::ModelSpec& spec) { return make_fake_loaded(spec, fmt); });

    auto held = router.acquire("m-a");
    SEPPIA_TEST_CHECK(held.status.ok() && held.lease);

    std::atomic<uint8_t> cancel_flag{0};
    std::thread cancel_trigger([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                          std::memory_order_release);
    });
    auto cancelled_acq = router.acquire("m-b", CancelToken{&cancel_flag});
    cancel_trigger.join();
    SEPPIA_TEST_CHECK(!cancelled_acq.status.ok());

    auto timed_out = router.acquire("m-b");
    SEPPIA_TEST_EQ(timed_out.status.error, serve::RouterError::queue_timeout);

    std::atomic<bool> swap_started{false};
    std::atomic<bool> swap_done{false};
    std::thread swapper([&] {
        swap_started.store(true, std::memory_order_release);
        serve::RouterOptions slow_opts;
        slow_opts.max_loaded_models = 1;
        slow_opts.queue_timeout_s = 5.0;
        const auto res = router.load("m-b");
        SEPPIA_TEST_CHECK(res.ok());
        swap_done.store(true, std::memory_order_release);
    });
    while (!swap_started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    SEPPIA_TEST_CHECK(!swap_done.load(std::memory_order_acquire));
    SEPPIA_TEST_EQ(held.lease->model_id, std::string("m-a"));
    held.lease.release();
    swapper.join();
    SEPPIA_TEST_CHECK(swap_done.load(std::memory_order_acquire));
    SEPPIA_TEST_CHECK(router.is_ready("m-b"));
    SEPPIA_TEST_CHECK(!router.is_ready("m-a"));
}

void test_factory_throw_rollback() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::atomic<bool> should_throw{true};
    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    serve::ModelRouter router({make_spec("flaky", {0})}, opts, [&](const serve::ModelSpec& spec) {
        if (should_throw.load(std::memory_order_acquire)) {
            throw std::runtime_error("simulated load failure");
        }
        return make_fake_loaded(spec, fmt);
    });

    const auto fail_res = router.load("flaky");
    SEPPIA_TEST_EQ(fail_res.error, serve::RouterError::load_failed);
    const auto snap1 = router.find("flaky");
    SEPPIA_TEST_CHECK(snap1.has_value());
    SEPPIA_TEST_EQ(snap1->state, serve::ModelState::unloaded);

    should_throw.store(false, std::memory_order_release);
    const auto ok_res = router.load("flaky");
    SEPPIA_TEST_CHECK(ok_res.ok());
    SEPPIA_TEST_CHECK(router.is_ready("flaky"));
}

void test_ram_park_and_watchdog() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::atomic<std::size_t> fake_avail_bytes{std::size_t{64} << 30};

    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    opts.ram_park_budget_bytes = std::size_t{2} << 30;
    opts.ram_floor_bytes = std::size_t{8} << 30;
    opts.park_monitor_interval_ms = 20;
    opts.mem_avail_fn = [&]() noexcept { return fake_avail_bytes.load(std::memory_order_acquire); };

    if (!os::supports_vmm_ram_parking()) {
        SEPPIA_TEST_THROWS(
            serve::ModelRouter(
                {make_spec("p-a", {0}), make_spec("p-b", {0})}, opts,
                [&](const serve::ModelSpec& spec) {
                    return make_fake_loaded(spec, fmt, std::size_t{512} << 20);
                }),
            std::invalid_argument);
        return;
    }

    serve::ModelRouter router(
        {make_spec("p-a", {0}), make_spec("p-b", {0})}, opts,
        [&](const serve::ModelSpec& spec) {
            return make_fake_loaded(spec, fmt, std::size_t{512} << 20);
        });

    SEPPIA_TEST_CHECK(router.load("p-a").ok());
    SEPPIA_TEST_CHECK(router.load("p-b").ok());
    if (os::supports_vmm_ram_parking()) {
        const auto sa = router.find("p-a");
        SEPPIA_TEST_CHECK(sa.has_value());
        SEPPIA_TEST_EQ(sa->state, serve::ModelState::parked);
        SEPPIA_TEST_CHECK(router.parked_bytes() > 0);

        SEPPIA_TEST_CHECK(router.wake("p-a").ok());
        SEPPIA_TEST_CHECK(router.is_ready("p-a"));
        const auto sb = router.find("p-b");
        SEPPIA_TEST_CHECK(sb.has_value() && sb->state == serve::ModelState::parked);

        fake_avail_bytes.store(std::size_t{2} << 30, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (router.parked_bytes() > 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        SEPPIA_TEST_EQ(router.parked_bytes(), std::size_t{0});
        const auto sb2 = router.find("p-b");
        SEPPIA_TEST_CHECK(sb2.has_value() && sb2->state == serve::ModelState::unloaded);
    }
}

void test_validate_router_options_wddm_and_duplicates() {
    {
        std::vector<serve::ModelSpec> specs = {make_spec("a"), make_spec("a")};
        serve::RouterOptions opts;
        SEPPIA_TEST_THROWS(serve::validate_router_options(specs, opts, true), std::invalid_argument);
    }
    {
        std::vector<serve::ModelSpec> specs = {make_spec("a")};
        serve::RouterOptions opts;
        opts.ram_park_budget_bytes = std::size_t{1} << 30;
        SEPPIA_TEST_THROWS(serve::validate_router_options(specs, opts, false), std::invalid_argument);
    }
}

void test_concurrent_16_thread_tsan_hammer() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::RouterOptions opts;
    opts.max_loaded_models = 2;
    opts.queue_timeout_s = 5.0;

    serve::ModelRouter router(
        {make_spec("c0", {0}), make_spec("c1", {1}), make_spec("c2", {0})}, opts,
        [&](const serve::ModelSpec& spec) { return make_fake_loaded(spec, fmt); });

    constexpr int k_threads = 16;
    std::barrier gate(k_threads);
    std::atomic<int> ok_leases{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    static constexpr const char* k_ids[3] = {"c0", "c1", "c2"};
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int iter = 0; iter < 6; ++iter) {
                const char* id = k_ids[(t + iter) % 3];
                auto acq = router.acquire(id);
                if (acq.status.ok() && acq.lease) {
                    SEPPIA_TEST_EQ(acq.lease->model_id, std::string(id));
                    ok_leases.fetch_add(1, std::memory_order_relaxed);
                }
                (void)router.list();
            }
        });
    }
    for (auto& th : workers) th.join();
    SEPPIA_TEST_CHECK(ok_leases.load(std::memory_order_acquire) > 0);
    router.close();
}

}  // namespace

int main() {
    return seppia::test::run("serve_router", [] {
        test_card_exclusivity_and_lru_eviction();
        test_anti_thrash_cancel_timeout_and_lease_lifetime();
        test_factory_throw_rollback();
        test_ram_park_and_watchdog();
        test_validate_router_options_wddm_and_duplicates();
        test_concurrent_16_thread_tsan_hammer();
    });
}
