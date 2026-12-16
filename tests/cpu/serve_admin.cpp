#include "core/os.h"
#include "engine/fake.h"
#include "qwen4_chat_fixture.h"
#include "serve/admin.h"
#include "serve/http.h"
#include "serve/router.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void write_minimal_safetensors(const std::filesystem::path& p) {
    const std::string hdr = R"({"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})";
    const uint64_t len = static_cast<uint64_t>(hdr.size());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&len), sizeof(len));
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    const char zeros[2] = {0, 0};
    f.write(zeros, 2);
}

void test_rate_limiter_deterministic_clock() {
    int64_t now_ms = 1000;
    serve::RateLimiter rl(2, 100, [&] { return now_ms; });
    SEPPIA_TEST_CHECK(rl.try_admit(40).allowed);
    SEPPIA_TEST_CHECK(rl.try_admit(40).allowed);
    const auto rej_rpm = rl.try_admit(10);
    SEPPIA_TEST_CHECK(!rej_rpm.allowed);
    SEPPIA_TEST_CHECK(rej_rpm.retry_after_s >= 1);

    now_ms += 60000;
    SEPPIA_TEST_CHECK(rl.try_admit(90).allowed);
    const auto rej_tpm = rl.try_admit(20);
    SEPPIA_TEST_CHECK(!rej_tpm.allowed);
}

void test_lora_path_jail_security() {
    const auto root = std::filesystem::temp_directory_path() / "seppia_lora_jail_test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "valid_dir");
    write_minimal_safetensors(root / "good.safetensors");
    write_minimal_safetensors(root / "valid_dir" / "adapter_model.safetensors");
    {
        std::ofstream bad(root / "corrupt.safetensors", std::ios::binary | std::ios::trunc);
        bad << "not-a-safetensors";
    }
    const auto outside = std::filesystem::temp_directory_path() / "seppia_lora_outside.safetensors";
    write_minimal_safetensors(outside);

    const auto canon_root = std::filesystem::weakly_canonical(root);
    std::filesystem::path out;
    int status = 0;
    std::string err;

    SEPPIA_TEST_CHECK(!serve::resolve_lora_path({}, "good.safetensors", out, status, err));
    SEPPIA_TEST_EQ(status, 403);

    SEPPIA_TEST_CHECK(serve::resolve_lora_path(canon_root, "good.safetensors", out, status, err));
    SEPPIA_TEST_CHECK(serve::resolve_lora_path(canon_root, "valid_dir", out, status, err));

    SEPPIA_TEST_CHECK(!serve::resolve_lora_path(canon_root, "../seppia_lora_outside.safetensors",
                                                out, status, err));
    SEPPIA_TEST_EQ(status, 403);

    SEPPIA_TEST_CHECK(!serve::resolve_lora_path(canon_root, outside.string(), out, status, err));
    SEPPIA_TEST_EQ(status, 403);

    SEPPIA_TEST_CHECK(!serve::resolve_lora_path(canon_root, "corrupt.safetensors", out, status, err));
    SEPPIA_TEST_EQ(status, 400);

    std::filesystem::remove_all(root);
    std::filesystem::remove(outside);
}

void test_admin_auth_cors_csrf_body_cap_and_controls() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const auto lora_root = std::filesystem::temp_directory_path() / "seppia_admin_lora_test";
    std::filesystem::remove_all(lora_root);
    std::filesystem::create_directories(lora_root);
    write_minimal_safetensors(lora_root / "a1.safetensors");

    std::atomic<int> reload_count{0};
    serve::ModelSpec spec;
    spec.id = "admin-m1";
    spec.device_indices = {0};
    spec.max_model_len = 4096;

    auto make_loaded = [&](const serve::ModelSpec& s) -> serve::LoadedModel {
        ++reload_count;
        FakeConfig cfg = test::make_reply_cfg(s.id, fmt, "</think>hello stop_here world<|im_end|>");
        cfg.supports_ram_park = true;
        return serve::LoadedModel{std::make_unique<FakeEngine>(std::move(cfg)), fmt};
    };

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.max_queue_per_model = 8;
    serve::ModelRouter router({spec}, ropts, make_loaded);
    SEPPIA_TEST_CHECK(router.load("admin-m1").ok());

    serve::ServerOptions opts;
    opts.model_id = "admin-m1";
    opts.api_key = "public-key-1";
    opts.admin_api_key = "admin-key-9";
    opts.cors_origin = "*";
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;
    opts.lora_dir = lora_root;
    opts.stats_history_capacity = 32;
    opts.stats_history_interval_ms = 50;

    serve::Server server(router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    SEPPIA_TEST_CHECK(server.admin_port() > 0 && server.admin_port() != server.port());

    httplib::Client pub("127.0.0.1", server.port());
    httplib::Client adm("127.0.0.1", server.admin_port());
    pub.set_read_timeout(5, 0);
    adm.set_read_timeout(5, 0);
    const httplib::Headers pub_hdr{{"Authorization", "Bearer public-key-1"}};
    const httplib::Headers adm_hdr{{"X-Admin-Key", "admin-key-9"}};

    (void)test::get_raw(pub, "/admin/limits", 404, adm_hdr);
    (void)test::get_raw(pub, "/v1/logs", 404, pub_hdr);
    (void)test::get_raw(adm, "/v1/stats", 401);
    (void)test::get_raw(adm, "/v1/stats", 401, pub_hdr);
    (void)test::get_raw(adm, "/v1/stats?admin_key=admin-key-9", 401, adm_hdr);
    (void)test::get_raw(adm, "/v1/stats?api_key=admin-key-9", 401, adm_hdr);

    const auto adm_html = test::get_raw(adm, "/admin?lang=ja", 200);
    SEPPIA_TEST_CHECK(adm_html.body.find("\"locale\":\"ja\"") != std::string::npos);
    SEPPIA_TEST_CHECK(adm_html.get_header_value("Access-Control-Allow-Origin").empty());

    const auto st = test::get_raw(adm, "/v1/stats", 200, adm_hdr);
    SEPPIA_TEST_CHECK(st.get_header_value("Access-Control-Allow-Origin").empty());

    const httplib::Headers evil_csrf{{"X-Admin-Key", "admin-key-9"},
                                     {"Origin", "https://evil.example"}};
    (void)test::post_raw(adm, "/admin/cache/flush", R"({"tier":"all"})", 403, evil_csrf);

    const std::string big_body(serve::k_admin_max_body_bytes + 32, 'x');
    (void)test::post_raw(adm, "/admin/cache/flush", big_body, 413, adm_hdr);

    (void)test::post_raw(adm, "/admin/cache/flush", R"({"tier":"bogus"})", 400, adm_hdr);
    const auto fl = test::post_json(adm, "/admin/cache/flush", {{"tier", "l1_vram"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(fl.at("status").get<std::string>(), std::string("ok"));

    const auto lim0 = test::get_json(adm, "/admin/limits", 200, adm_hdr);
    SEPPIA_TEST_EQ(lim0.at("rpm_limit").get<int>(), 0);

    const auto bad_lim = adm.Patch("/admin/limits", adm_hdr, R"({"max_queue":-1})", "application/json");
    SEPPIA_TEST_CHECK(bad_lim != nullptr && bad_lim->status == 400);

    const auto ok_lim = adm.Patch("/admin/limits", adm_hdr,
                                  R"({"max_queue":12,"max_connections":512,"rpm_limit":1,"tpm_limit":100000})",
                                  "application/json");
    SEPPIA_TEST_CHECK(ok_lim != nullptr && ok_lim->status == 200);
    const Json lim1 = Json::parse(ok_lim->body);
    SEPPIA_TEST_EQ(lim1.at("max_queue").get<int>(), 12);
    SEPPIA_TEST_EQ(lim1.at("rpm_limit").get<int>(), 1);

    const auto first_chat = test::post_json(
        pub, "/v1/chat/completions",
        test::chat_req("admin-m1", "hi", {{"stop", Json::array({"stop_here"})}}), 200, pub_hdr);
    SEPPIA_TEST_EQ(first_chat.at("choices")[0].at("finish_reason").get<std::string>(),
                   std::string("stop"));

    const auto rl429 = test::post_raw(pub, "/v1/chat/completions",
                                      test::chat_req("admin-m1", "second").dump(), 429, pub_hdr);
    SEPPIA_TEST_CHECK(!rl429.get_header_value("Retry-After").empty());

    const auto clear_rl = adm.Patch("/admin/limits", adm_hdr, R"({"rpm_limit":0,"tpm_limit":0})",
                                    "application/json");
    SEPPIA_TEST_CHECK(clear_rl != nullptr && clear_rl->status == 200);

    const auto dr = test::post_json(adm, "/admin/drain", {{"wait", true}, {"timeout_s", 1.0}}, 200,
                                    adm_hdr);
    SEPPIA_TEST_EQ(dr.at("phase").get<std::string>(), std::string("draining"));
    SEPPIA_TEST_CHECK(!dr.at("timed_out").get<bool>());
    const auto prom_dr = test::get_raw(adm, "/metrics", 200, adm_hdr);
    SEPPIA_TEST_CHECK(prom_dr.body.find("seppia_server_draining 1") != std::string::npos);

    const auto resm = test::post_json(adm, "/admin/resume", Json::object(), 200, adm_hdr);
    SEPPIA_TEST_EQ(resm.at("phase").get<std::string>(), std::string("ready"));
    const auto prom_ok = test::get_raw(adm, "/metrics", 200, adm_hdr);
    SEPPIA_TEST_CHECK(prom_ok.body.find("seppia_server_draining 0") != std::string::npos);

    const auto mlist = test::get_json(adm, "/v1/models", 200, adm_hdr);
    SEPPIA_TEST_EQ(mlist.at("data").size(), std::size_t{1});

    const auto lload = test::post_json(
        adm, "/admin/lora/load",
        {{"adapter_id", "a1"}, {"path", "a1.safetensors"}, {"strength", 0.5}}, 200, adm_hdr);
    SEPPIA_TEST_CHECK(lload.at("status").get<std::string>() == "ok");
    const auto lunload = test::post_json(
        adm, "/admin/lora/unload", {{"adapter_id", "a1"}}, 200, adm_hdr);
    SEPPIA_TEST_CHECK(lunload.at("status").get<std::string>() == "ok");

    const auto ev = test::get_raw(adm, "/admin/events?n=1", 200, adm_hdr);
    SEPPIA_TEST_CHECK(ev.body.find("event: ") != std::string::npos);

    server.stop();
    std::filesystem::remove_all(lora_root);
}

void test_admin_cancel_inflight_sync_and_sse() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::mutex mu;
    std::condition_variable cv;
    bool in_gen = false;

    FakeConfig cfg;
    cfg.model_id = "cancel-m1";
    cfg.max_ctx_tokens = 4096;
    cfg.token_delay_s = 0.002;
    cfg.responder = [&](const Prompt&) {
        {
            std::lock_guard lk(mu);
            in_gen = true;
        }
        cv.notify_all();
        std::string rep = "</think>";
        for (int i = 0; i < 400; ++i) rep += " tok";
        rep += "<|im_end|>";
        return fmt.tokenizer().encode(rep, true);
    };

    serve::ServerOptions opts;
    opts.model_id = "cancel-m1";
    opts.admin_api_key = "adm-cancel";
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;

    FakeEngine eng(std::move(cfg));
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client adm("127.0.0.1", server.admin_port());
    adm.set_read_timeout(5, 0);
    const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-cancel"}};

    std::atomic<int> sync_status{0};
    std::string sync_body;
    std::thread sync_req([&] {
        httplib::Client c("127.0.0.1", server.port());
        c.set_read_timeout(5, 0);
        const auto r = c.Post("/v1/chat/completions",
                              test::chat_req("cancel-m1", "hold").dump(), "application/json");
        if (r) {
            sync_status.store(r->status, std::memory_order_release);
            sync_body = r->body;
        }
    });

    {
        std::unique_lock lk(mu);
        SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return in_gen; }));
    }

    std::string active_id;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (active_id.empty() && std::chrono::steady_clock::now() < deadline) {
        const auto reqs = test::get_json(adm, "/admin/requests", 200, adm_hdr);
        if (!reqs.at("requests").empty()) {
            active_id = reqs.at("requests")[0].at("job_id").get<std::string>();
        } else {
            std::this_thread::yield();
        }
    }
    if (active_id.empty()) {
        server.stop();
        sync_req.join();
    }
    SEPPIA_TEST_CHECK(!active_id.empty());

    const auto cancel_res =
        test::post_json(adm, "/admin/requests/" + active_id + "/cancel", Json::object(), 200,
                        adm_hdr);
    SEPPIA_TEST_EQ(cancel_res.at("status").get<std::string>(), std::string("cancelled"));
    sync_req.join();

    SEPPIA_TEST_EQ(sync_status.load(std::memory_order_acquire), 503);
    const Json err_json = Json::parse(sync_body);
    SEPPIA_TEST_EQ(err_json.at("error").at("code").get<std::string>(),
                   std::string("request_cancelled"));

    const auto prom = test::get_raw(adm, "/metrics", 200, adm_hdr);
    SEPPIA_TEST_CHECK(prom.body.find("seppia_requests_cancelled_total{model=\"cancel-m1\",source=\"admin\"} 1") !=
                      std::string::npos);

    const auto park_ok =
        test::post_json(adm, "/admin/cache/park", Json{{"model", "cancel-m1"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(park_ok.at("status").get<std::string>(), std::string("ok"));
    SEPPIA_TEST_EQ(park_ok.at("model").get<std::string>(), std::string("cancel-m1"));
    SEPPIA_TEST_CHECK(park_ok.contains("parked"));

    const auto park_bad =
        test::post_json(adm, "/admin/cache/park", Json{{"model", "no-such-model"}}, 404, adm_hdr);
    SEPPIA_TEST_CHECK(park_bad.contains("error"));

    server.stop();
}

}  // namespace

int main() {
    return seppia::test::run("serve_admin", [] {
        test_rate_limiter_deterministic_clock();
        test_lora_path_jail_security();
        test_admin_auth_cors_csrf_body_cap_and_controls();
        test_admin_cancel_inflight_sync_and_sse();
    });
}
