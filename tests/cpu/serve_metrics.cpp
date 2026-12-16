#include "engine/fake.h"
#include "qwen4_chat_fixture.h"
#include "serve/http.h"
#include "serve/metrics.h"
#include "serve/router.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void validate_prometheus_004(const std::string& body) {
    SEPPIA_TEST_CHECK(!body.empty());
    std::istringstream iss(body);
    std::string line;
    int metric_lines = 0;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '#') {
            SEPPIA_TEST_CHECK(line.starts_with("# HELP ") || line.starts_with("# TYPE "));
            continue;
        }
        const std::size_t sp = line.rfind(' ');
        SEPPIA_TEST_CHECK(sp != std::string::npos);
        const std::string_view name_and_labels(line.data(), sp);
        const std::string_view val_sv(line.data() + sp + 1, line.size() - sp - 1);
        SEPPIA_TEST_CHECK(!name_and_labels.empty());
        SEPPIA_TEST_CHECK(std::isalpha(static_cast<unsigned char>(name_and_labels[0])) ||
                          name_and_labels[0] == '_');
        SEPPIA_TEST_CHECK(!val_sv.empty());
        SEPPIA_TEST_CHECK(val_sv.find("nan") == std::string_view::npos);
        SEPPIA_TEST_CHECK(val_sv.find("NaN") == std::string_view::npos);
        ++metric_lines;
    }
    SEPPIA_TEST_CHECK(metric_lines > 10);
}

void test_metrics_unit_and_cardinality_bound() {
    serve::Metrics m;
    m.register_model("m1");
    m.observe_ttft(0.05);
    m.observe_ttft(-1.0);
    m.observe_ttft(std::numeric_limits<double>::quiet_NaN());
    m.observe_ttft(std::numeric_limits<double>::infinity());
    m.observe_itl(0.012);
    m.observe_queue_wait(0.002);
    m.record_tokens("m1", 100, 40, 20);
    for (int i = 0; i < 500; ++i) {
        m.record_rejection(404, serve::RejectReason::unknown_model);
    }

    const std::string text = m.render_prometheus(nullptr, {});
    validate_prometheus_004(text);
    SEPPIA_TEST_CHECK(text.find("seppia_ttft_seconds_count 1") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("seppia_requests_rejected_total") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("500") != std::string::npos);

    constexpr int k_threads = 16;
    std::barrier gate(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < 50; ++i) {
                m.observe_ttft(0.01 * static_cast<double>((t + i) % 10));
                m.observe_itl(0.005);
                m.record_tokens("m1", 10, 2, 1);
                if (i % 10 == 0) (void)m.render_prometheus(nullptr, {});
            }
        });
    }
    for (auto& th : workers) th.join();
    validate_prometheus_004(m.render_prometheus(nullptr, {}));
}

void test_probes_auth_admin_split_and_drain() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool hold_next = false;
    bool entered_hold = false;
    bool release_hold = false;

    FakeConfig cfg;
    cfg.model_id = "metrics-model";
    cfg.max_ctx_tokens = 8192;
    cfg.supports_ram_park = true;
    cfg.responder = [&](const Prompt&) {
        std::unique_lock lk(gate_mu);
        if (hold_next) {
            hold_next = false;
            entered_hold = true;
            gate_cv.notify_all();
            gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_hold; });
        }
        return fmt.tokenizer().encode("</think>secret-prompt-free<|im_end|>", true);
    };

    serve::ServerOptions opts;
    opts.model_id = "metrics-model";
    opts.api_key = "top-secret-key";
    opts.admin_api_key = "admin-secret-key";
    opts.initially_ready = false;
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;

    FakeEngine eng(std::move(cfg));
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    SEPPIA_TEST_CHECK(server.admin_port() > 0);
    SEPPIA_TEST_CHECK(server.admin_port() != server.port());

    httplib::Client pub("127.0.0.1", server.port());
    httplib::Client adm("127.0.0.1", server.admin_port());
    pub.set_read_timeout(5, 0);
    adm.set_read_timeout(5, 0);
    const httplib::Headers auth_bearer{{"Authorization", "Bearer top-secret-key"}};
    const httplib::Headers auth_xkey{{"x-api-key", "top-secret-key"}};
    const httplib::Headers admin_auth{{"X-Admin-Key", "admin-secret-key"}};

    {
        const auto live = test::get_json(pub, "/livez", 200);
        SEPPIA_TEST_EQ(live.at("status").get<std::string>(), "ok");

        const auto r_ready = test::get_raw(pub, "/ready", 503);
        SEPPIA_TEST_EQ(r_ready.get_header_value("Retry-After"), "2");
        const auto j_ready = Json::parse(r_ready.body);
        SEPPIA_TEST_EQ(j_ready.at("status").get<std::string>(), "loading");
        SEPPIA_TEST_CHECK(!j_ready.at("ready").get<bool>());

        const auto r_readyz = test::get_raw(pub, "/readyz", 503);
        SEPPIA_TEST_EQ(Json::parse(r_readyz.body).at("status").get<std::string>(), "loading");
    }

    server.set_ready(true);
    {
        const auto j_ready = test::get_json(pub, "/ready", 200);
        SEPPIA_TEST_EQ(j_ready.at("status").get<std::string>(), "ok");
        SEPPIA_TEST_CHECK(j_ready.at("ready").get<bool>());
        const auto j_readyz = test::get_json(pub, "/readyz", 200);
        SEPPIA_TEST_CHECK(j_readyz.at("ready").get<bool>());
    }

    (void)test::get_raw(pub, "/metrics", 404);
    (void)test::post_raw(pub, "/sleep", "{}", 404, auth_bearer);
    (void)test::post_raw(pub, "/wake", "{}", 404, auth_bearer);
    (void)test::post_raw(pub, "/v1/models/load", "{}", 404, auth_bearer);
    (void)test::post_raw(pub, "/admin/cache/flush", "{}", 404, admin_auth);

    (void)test::get_raw(adm, "/metrics", 401);
    (void)test::get_raw(adm, "/metrics", 401, auth_bearer);
    (void)test::post_raw(adm, "/admin/cache/flush", "{}", 401);
    (void)test::post_raw(pub, "/v1/completions", R"({"model":"metrics-model","prompt":"hi"})", 401);

    const auto comp = test::post_json(
        pub, "/v1/completions",
        {{"model", "metrics-model"}, {"prompt", "PII_CANARY_TOKEN_999"}}, 200, auth_xkey);
    SEPPIA_TEST_EQ(comp.at("object").get<std::string>(), "text_completion");

    const auto clr = test::post_json(adm, "/admin/cache/flush", {{"tier", "l1_vram"}}, 200, admin_auth);
    SEPPIA_TEST_EQ(clr.at("status").get<std::string>(), "ok");
    SEPPIA_TEST_EQ(eng.clear_cache_count(), 1);

    const auto prom = test::get_raw(adm, "/metrics", 200, admin_auth);
    validate_prometheus_004(prom.body);
    SEPPIA_TEST_CHECK(prom.body.find("PII_CANARY_TOKEN_999") == std::string::npos);
    SEPPIA_TEST_CHECK(prom.body.find("seppia_tokens_prompt_total") != std::string::npos);
    SEPPIA_TEST_CHECK(prom.body.find("tier=\"l1_vram\"") != std::string::npos);

    {
        std::lock_guard lk(gate_mu);
        hold_next = true;
    }
    std::atomic<int> inflight_status{0};
    std::thread inflight([&] {
        httplib::Client c("127.0.0.1", server.port());
        c.set_read_timeout(5, 0);
        const auto r = c.Post("/v1/chat/completions", auth_bearer,
                              test::chat_req("metrics-model", "in-flight").dump(),
                              "application/json");
        inflight_status.store(r ? r->status : 0, std::memory_order_release);
    });
    {
        std::unique_lock lk(gate_mu);
        SEPPIA_TEST_CHECK(
            gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return entered_hold; }));
    }

    std::thread drainer([&] { server.begin_drain(5.0); });
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (server.phase() != serve::ServerPhase::draining &&
           std::chrono::steady_clock::now() < drain_deadline) {
        std::this_thread::yield();
    }
    SEPPIA_TEST_EQ(server.phase(), serve::ServerPhase::draining);

    const auto draining = test::get_raw(pub, "/ready", 503);
    SEPPIA_TEST_EQ(Json::parse(draining.body).at("status").get<std::string>(), "draining");
    const auto reject_503 = test::post_raw(
        pub, "/v1/chat/completions", test::chat_req("metrics-model", "hi").dump(), 503, auth_bearer);
    SEPPIA_TEST_EQ(reject_503.get_header_value("Retry-After"), "2");

    {
        std::lock_guard lk(gate_mu);
        release_hold = true;
    }
    gate_cv.notify_all();
    inflight.join();
    drainer.join();
    SEPPIA_TEST_EQ(inflight_status.load(std::memory_order_acquire), 200);
    server.stop();
}

}  // namespace

int main() {
    return seppia::test::run("serve_metrics", [] {
        test_metrics_unit_and_cardinality_bound();
        test_probes_auth_admin_split_and_drain();
    });
}
