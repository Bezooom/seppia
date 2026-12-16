#include "core/log.h"
#include "core/perf.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

struct LogStateGuard {
    LogStateGuard() {
        log::set_entry_sink(nullptr);
        log::set_format(log::Format::text);
        log::set_zdr(false);
        log::init(log::Level::info);
    }
    ~LogStateGuard() {
        log::set_entry_sink(nullptr);
        log::set_format(log::Format::text);
        log::set_zdr(false);
    }
};

void test_json_format_and_scoped_context() {
    LogStateGuard guard;
    log::set_format(log::Format::json);
    SEPPIA_TEST_EQ(log::format(), log::Format::json);

    std::atomic<int> sink_calls{0};
    std::string last_trace;
    std::string last_req;
    std::string last_ts_utc;
    std::mutex sink_mu;

    log::set_entry_sink([&](const log::Entry& e) {
        const auto snap = log::recent(8);
        SEPPIA_TEST_CHECK(!snap.empty());
        std::lock_guard lk(sink_mu);
        ++sink_calls;
        last_trace = e.trace_id;
        last_req = e.request_id;
        last_ts_utc = e.ts_utc;
    });

    {
        log::ScopedContext ctx(log::LogContext{
            .request_id = "req-abc",
            .trace_id = "0123456789abcdef0123456789abcdef",
            .span_id = "0123456789abcdef",
            .model = "qwen4-test",
        });
        log::info("structured line");
    }

    SEPPIA_TEST_CHECK(sink_calls.load() >= 1);
    {
        std::lock_guard lk(sink_mu);
        SEPPIA_TEST_EQ(last_req, std::string("req-abc"));
        SEPPIA_TEST_EQ(last_trace, std::string("0123456789abcdef0123456789abcdef"));
        SEPPIA_TEST_CHECK(last_ts_utc.size() == 24 && last_ts_utc.back() == 'Z');
        SEPPIA_TEST_CHECK(last_ts_utc[10] == 'T');
    }

    log::info("outside context");
    {
        std::lock_guard lk(sink_mu);
        SEPPIA_TEST_CHECK(last_req.empty());
        SEPPIA_TEST_CHECK(last_trace.empty());
    }
}

void test_zdr_redaction_and_ring_capacity() {
    LogStateGuard guard;
    const std::string raw =
        "auth failed Authorization: Bearer sk-supersecret12345 X-Admin-Key: topsecret "
        "X-API-Key: k999 Cookie: sid=xyz [json.exception.parse_error.101] unexpected token 'secret'";
    const std::string red = log::sanitize_error_for_log(raw);
    SEPPIA_TEST_CHECK(red.find("sk-supersecret") == std::string::npos);
    SEPPIA_TEST_CHECK(red.find("topsecret") == std::string::npos);
    SEPPIA_TEST_CHECK(red.find("k999") == std::string::npos);
    SEPPIA_TEST_CHECK(red.find("sid=xyz") == std::string::npos);
    SEPPIA_TEST_CHECK(red.find("secret") == std::string::npos);

    log::set_zdr(true);
    SEPPIA_TEST_CHECK(log::is_zdr());
    log::error("bad header Authorization: Bearer sk-leak999");
    const auto rec = log::recent(4);
    SEPPIA_TEST_CHECK(!rec.empty());
    SEPPIA_TEST_CHECK(rec.back().message.find("sk-leak999") == std::string::npos);

    log::set_zdr(false);
    log::clear_recent();
    constexpr std::size_t k_cap = 512;
    for (std::size_t i = 0; i < k_cap + 40; ++i) {
        log::info("fill-" + std::to_string(i));
    }
    const auto all = log::recent(k_cap + 100);
    SEPPIA_TEST_EQ(all.size(), k_cap);
}

void test_multithreaded_logging_and_perf_fallback_cap() {
    LogStateGuard guard;
    log::set_format(log::Format::json);
    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::vector<std::thread> workers;
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            log::ScopedContext ctx(log::LogContext{
                .request_id = "req-" + std::to_string(t),
                .trace_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                .span_id = "bbbbbbbbbbbbbbbb",
                .model = "mt-model",
            });
            for (int i = 0; i < 40; ++i) {
                log::info("mt-msg-" + std::to_string(i));
            }
        });
    }
    for (auto& th : workers) th.join();

    perf::EnginePerf ep;
    for (std::size_t i = 0; i < perf::k_max_perf_note_tags + 15; ++i) {
        ep.record_fallback("tag_" + std::to_string(i));
    }
    const auto fb = ep.snapshot_fallbacks();
    SEPPIA_TEST_CHECK(fb.size() <= perf::k_max_perf_note_tags + 1);
    bool saw_other = false;
    for (const auto& [k, v] : fb) {
        if (k == "other") {
            saw_other = true;
            SEPPIA_TEST_EQ(v, uint64_t{15});
        }
    }
    SEPPIA_TEST_CHECK(saw_other);
}

}  // namespace

int main() {
    return seppia::test::run("core_log_json", [] {
        test_json_format_and_scoped_context();
        test_zdr_redaction_and_ring_capacity();
        test_multithreaded_logging_and_perf_fallback_cap();
    });
}
