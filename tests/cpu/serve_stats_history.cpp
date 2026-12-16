#include "engine/fake.h"
#include "models/common/model.h"
#include "qwen4_chat_fixture.h"
#include "serve/http.h"
#include "serve/metrics.h"
#include "serve/stats_history.h"
#include "serve/telemetry.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <barrier>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void test_finish_reason_precedence_186() {
    using models::finish_reason_of;
    SEPPIA_TEST_EQ(finish_reason_of(true, true, false, false), FinishReason::stop);
    SEPPIA_TEST_EQ(finish_reason_of(true, false, true, false), FinishReason::length);
    SEPPIA_TEST_EQ(finish_reason_of(true, false, false, true), FinishReason::ctx_limit);
    SEPPIA_TEST_EQ(finish_reason_of(true, false, false, false), FinishReason::cancelled);
    SEPPIA_TEST_EQ(finish_reason_of(false, true, true, true), FinishReason::stop);
    SEPPIA_TEST_EQ(finish_reason_of(false, false, true, true), FinishReason::length);
    SEPPIA_TEST_EQ(finish_reason_of(false, false, false, true), FinishReason::ctx_limit);
    SEPPIA_TEST_EQ(finish_reason_of(false, false, false, false), FinishReason::ctx_limit);
}

void test_throttle_mask_decode_and_stats_json_186() {
    serve::telemetry::GpuMetrics gm{};
    serve::telemetry::decode_throttle_mask(0x0ULL, gm);
    SEPPIA_TEST_CHECK(!gm.throttle_thermal && !gm.throttle_power && !gm.throttle_sw_thermal &&
                      !gm.throttle_hw_slowdown);

    serve::telemetry::decode_throttle_mask(0x04ULL | 0x08ULL | 0x20ULL | 0x40ULL, gm);
    SEPPIA_TEST_CHECK(gm.throttle_power);
    SEPPIA_TEST_CHECK(gm.throttle_hw_slowdown);
    SEPPIA_TEST_CHECK(gm.throttle_sw_thermal);
    SEPPIA_TEST_CHECK(gm.throttle_thermal);

    LiveStats st{};
    st.model_id = "qwen4-test";
    st.max_ctx_tokens = 32768;
    st.used_ctx_tokens = 4096;
    st.kv_vmm_committed_bytes = std::size_t{2} << 30;
    st.kv_vmm_reserved_bytes = std::size_t{8} << 30;
    st.drafter_workspace_bytes = std::size_t{64} << 20;
    st.perf_gates.decode_graph = "ON";
    st.perf_gates.spec_graph = "ON";
    st.perf_gates.l2_hints = "ON";
    st.perf_gates.moe_mma = "ON";
    st.active_loras.push_back(
        LoraAdapterInfo{"adapter-a", "/loras/a.safetensors", 0.75f, LoraMode::folded});

    serve::telemetry::Snapshot tel{};
    tel.gpu = gm;
    tel.gpu.ecc_corrected = 3;
    tel.gpu.ecc_uncorrected = 0;
    tel.gpu.mem_util_pct = 55;

    const Json j = serve::stats_json(st, SchedulerStats{1, 2}, &tel);
    SEPPIA_TEST_EQ(j.at("kv").at("vmm_committed_bytes").get<std::size_t>(), st.kv_vmm_committed_bytes);
    SEPPIA_TEST_EQ(j.at("kv").at("vmm_reserved_bytes").get<std::size_t>(), st.kv_vmm_reserved_bytes);
    SEPPIA_TEST_EQ(j.at("drafter").at("workspace_bytes").get<std::size_t>(),
                   st.drafter_workspace_bytes);
    SEPPIA_TEST_EQ(j.at("perf_gates").at("decode_graph").get<std::string>(), std::string("ON"));
    SEPPIA_TEST_EQ(j.at("perf_gates").at("moe_mma").get<std::string>(), std::string("ON"));
    SEPPIA_TEST_EQ(j.at("active_loras").size(), std::size_t{1});
    SEPPIA_TEST_EQ(j.at("active_loras")[0].at("id").get<std::string>(), std::string("adapter-a"));
    SEPPIA_TEST_EQ(j.at("gpu").at("ecc_corrected").get<uint64_t>(), uint64_t{3});
    SEPPIA_TEST_CHECK(j.at("gpu").at("throttle").at("thermal").get<bool>());
}

void test_stats_history_ring_and_histograms() {
    serve::StatsHistory zero_cap(0);
    serve::HistorySample hs{};
    hs.ts_ms = 1000;
    zero_cap.record_sample(hs);
    SEPPIA_TEST_EQ(zero_cap.history_json().at("samples").size(), std::size_t{0});

    serve::StatsHistory hist(16);
    for (int i = 0; i < 40; ++i) {
        serve::HistorySample s{};
        s.ts_ms = 1000 + i * 1000;
        s.decode_tok_s = 100.0 + static_cast<double>(i);
        hist.record_sample(std::move(s));
    }
    for (int i = 0; i < 130; ++i) {
        serve::RequestRecord r{};
        r.job_id = "job-" + std::to_string(i);
        r.model = "m1";
        r.ttft_s = 0.05 + 0.001 * static_cast<double>(i);
        r.decode_tok_s = 80.0 + static_cast<double>(i);
        r.prefill_tok_s = 1000.0;
        r.reuse = (i % 2 == 0) ? "extend" : "none";
        r.reused_tokens = (i % 2 == 0) ? 16 : 0;
        r.finish = "stop";
        hist.record_request(std::move(r));
    }

    serve::Metrics metrics;
    metrics.register_model("m1");
    for (int i = 1; i <= 100; ++i) {
        metrics.observe_ttft(0.01 * static_cast<double>(i));
        metrics.observe_tpot(0.005 * static_cast<double>(i % 5 + 1));
        metrics.observe_e2e(0.1 * static_cast<double>(i % 10 + 1));
    }
    const double p50 = metrics.ttft_histogram().quantile(0.50);
    const double p95 = metrics.ttft_histogram().quantile(0.95);
    SEPPIA_TEST_CHECK(p50 > 0.0 && p95 >= p50);

    const Json hj = hist.history_json(&metrics);
    SEPPIA_TEST_EQ(hj.at("samples").size(), std::size_t{16});
    SEPPIA_TEST_EQ(hj.at("recent_requests").size(), serve::StatsHistory::k_recent_requests_cap);
    SEPPIA_TEST_CHECK(hj.at("percentiles").at("ttft_s").at("p95").get<double>() > 0.0);
    SEPPIA_TEST_CHECK(hj.at("minmax").at("hot").at("count").get<uint64_t>() == 65);
    SEPPIA_TEST_CHECK(hj.at("minmax").at("cold").at("count").get<uint64_t>() == 65);

    constexpr int k_threads = 6;
    std::barrier gate(k_threads);
    std::vector<std::thread> workers;
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < 30; ++i) {
                serve::HistorySample s{};
                s.ts_ms = t * 1000 + i;
                hist.record_sample(std::move(s));
                if (i % 5 == 0) (void)hist.history_json(&metrics);
            }
        });
    }
    for (auto& th : workers) th.join();
}

void test_public_hud_and_history_endpoints() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ServerOptions opts;
    opts.model_id = "hud-model";
    opts.stats_history_capacity = 32;
    opts.stats_history_interval_ms = 50;
    test::TestServer ts(test::make_reply_cfg("hud-model", fmt, "</think>ok<|im_end|>"), fmt, opts);

    const auto hud = test::get_raw(ts.cli, "/hud?lang=fr", 200);
    SEPPIA_TEST_CHECK(hud.body.find("\"readOnly\":true") != std::string::npos);
    SEPPIA_TEST_CHECK(hud.body.find("\"locale\":\"fr\"") != std::string::npos);

    const auto hist = test::get_json(ts.cli, "/v1/stats/history", 200);
    SEPPIA_TEST_CHECK(hist.contains("samples") && hist.at("samples").is_array());
    SEPPIA_TEST_CHECK(hist.contains("recent_requests") && hist.at("recent_requests").is_array());
}

}  // namespace

int main() {
    return seppia::test::run("serve_stats_history", [] {
        test_finish_reason_precedence_186();
        test_throttle_mask_decode_and_stats_json_186();
        test_stats_history_ring_and_histograms();
        test_public_hud_and_history_endpoints();
    });
}
