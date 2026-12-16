#include "serve/trace.h"
#include "test_support.h"

#include <barrier>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia::serve;

void test_valid_traceparent_propagation() {
    const std::string incoming = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    const TraceContext tc = parse_or_create_traceparent(incoming);
    SEPPIA_TEST_CHECK(tc.from_header);
    SEPPIA_TEST_EQ(trace_id_hex(tc), std::string("4bf92f3577b34da6a3ce929d0e0e4736"));
    SEPPIA_TEST_CHECK(span_id_hex(tc) != std::string("00f067aa0ba902b7"));
    SEPPIA_TEST_EQ(span_id_hex(tc).size(), std::size_t{16});
    SEPPIA_TEST_EQ(tc.trace_flags, uint8_t{1});

    const std::string formatted = format_traceparent(tc);
    SEPPIA_TEST_EQ(formatted.size(), std::size_t{55});
    SEPPIA_TEST_CHECK(formatted.starts_with("00-4bf92f3577b34da6a3ce929d0e0e4736-"));
    SEPPIA_TEST_CHECK(formatted.ends_with("-01"));
}

void test_invalid_traceparent_generates_fresh() {
    const char* bad_inputs[] = {
        "",
        "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
        "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
        "00-short-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
        "not-a-traceparent",
    };
    for (const char* raw : bad_inputs) {
        const TraceContext tc = parse_or_create_traceparent(raw);
        SEPPIA_TEST_CHECK(!tc.from_header);
        const std::string tid = trace_id_hex(tc);
        const std::string sid = span_id_hex(tc);
        SEPPIA_TEST_EQ(tid.size(), std::size_t{32});
        SEPPIA_TEST_EQ(sid.size(), std::size_t{16});
        SEPPIA_TEST_CHECK(tid != std::string(32, '0'));
        SEPPIA_TEST_CHECK(sid != std::string(16, '0'));
        SEPPIA_TEST_EQ(format_traceparent(tc).size(), std::size_t{55});
    }
}

void test_concurrent_uniqueness() {
    constexpr int k_threads = 8;
    constexpr int k_per_thread = 64;
    std::barrier gate(k_threads);
    std::mutex mu;
    std::set<std::string> tids;
    std::set<std::string> sids;
    std::vector<std::thread> workers;
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&] {
            gate.arrive_and_wait();
            std::vector<std::string> local_t;
            std::vector<std::string> local_s;
            for (int i = 0; i < k_per_thread; ++i) {
                const TraceContext tc = parse_or_create_traceparent("");
                local_t.push_back(trace_id_hex(tc));
                local_s.push_back(span_id_hex(tc));
            }
            std::lock_guard lk(mu);
            tids.insert(local_t.begin(), local_t.end());
            sids.insert(local_s.begin(), local_s.end());
        });
    }
    for (auto& th : workers) th.join();
    SEPPIA_TEST_EQ(tids.size(), static_cast<std::size_t>(k_threads * k_per_thread));
    SEPPIA_TEST_EQ(sids.size(), static_cast<std::size_t>(k_threads * k_per_thread));
}

}  // namespace

int main() {
    return seppia::test::run("serve_trace", [] {
        test_valid_traceparent_propagation();
        test_invalid_traceparent_generates_fresh();
        test_concurrent_uniqueness();
    });
}
