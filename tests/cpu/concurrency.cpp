#include "core/log.h"
#include "core/os.h"
#include "core/pack_v3.h"
#include "core/perf.h"
#include "pack_v3_writer.h"
#include "engine/fake.h"
#include "engine/kv_pool.h"
#include "engine/scheduler.h"
#include "image/image.h"
#include "inkling2_chat_fixture.h"
#include "kernels/common/attr_cache.h"
#include "kernels/common/format_predicates.h"
#include "models/common/model.h"
#include "models/common/mtp_window.h"
#include "models/common/probe_helpers.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/load_host.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/probe.h"
#include "models/nemochonk/prompt.h"
#include "models/qwen4/ple.h"
#include "qwen4_chat_fixture.h"
#include "serve/http.h"
#include "serve/telemetry.h"
#include "serve_test_helpers.h"
#include "test_support.h"
#include "text/grammar.h"
#include "tier/disk.h"
#include "tier/slab.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

constexpr auto k_sync_timeout = std::chrono::seconds(10);

class StartGate {
  public:
    explicit StartGate(int target_count) : target_(target_count) {}

    void arrive_and_wait() {
        std::unique_lock lock(mu_);
        if (++arrived_ >= target_) {
            cv_.notify_all();
            return;
        }
        cv_.wait(lock, [&] { return arrived_ >= target_; });
    }

  private:
    const int target_;
    int arrived_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
};

void join_all(std::vector<std::thread>& threads) {
    for (std::thread& t : threads) {
        if (t.joinable()) t.join();
    }
}

template <class Fn>
void run_concurrent_pair(Fn&& fn) {
    StartGate gate(2);
    auto run = [&] {
        gate.arrive_and_wait();
        fn();
    };
    std::thread a(run);
    std::thread b(run);
    a.join();
    b.join();
}

httplib::Client make_client(int port, int read_timeout_s = 30) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(10, 0);
    cli.set_read_timeout(read_timeout_s, 0);
    return cli;
}

text::ChatFormat make_inkling2_test_format() { return test::make_inkling2_test_format(); }

void test_kernel_attr_cache_stress() {
    using kernels::KernelAttrKind;
    using kernels::detail::KernelAttrCache;
    using kernels::detail::k_carveout_default;
    using kernels::detail::k_carveout_unset;

    constexpr int k_threads = 16;
    constexpr std::array<int, 4> k_smem_sizes = {32768, 65536, 98304, 131072};
    constexpr std::array<int, 4> k_carveouts = {k_carveout_default, 0, 50, 100};
    std::array<int, 8> dummy_kernels{};

    {
        KernelAttrCache<64, 4> cache;
        std::mutex rec_mu;
        std::map<std::pair<int, const void*>, std::vector<int>> smem_history;
        std::map<std::pair<int, const void*>, int> last_carveout;
        std::map<std::pair<int, const void*>, int> cluster_calls;
        std::atomic<int> total_calls{0};

        auto recorder = [&](int dev, const void* fn, KernelAttrKind kind, int value) {
            total_calls.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock(rec_mu);
            const auto key = std::make_pair(dev, fn);
            if (kind == KernelAttrKind::max_dynamic_smem) {
                auto& hist = smem_history[key];
                if (!hist.empty()) SEPPIA_TEST_CHECK(value > hist.back());
                hist.push_back(value);
            } else if (kind == KernelAttrKind::preferred_carveout) {
                last_carveout[key] = value;
            } else {
                SEPPIA_TEST_EQ(value, 1);
                ++cluster_calls[key];
            }
        };

        StartGate gate(k_threads);
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                for (int iter = 0; iter < 256; ++iter) {
                    const int dev = (iter / 16) & 3;
                    const void* fn = &dummy_kernels[static_cast<std::size_t>((iter / 4) & 3)];
                    const int smem =
                        k_smem_sizes[static_cast<std::size_t>((t + iter) % k_smem_sizes.size())];
                    const int carve =
                        k_carveouts[static_cast<std::size_t>((t * 3 + iter) % k_carveouts.size())];
                    cache.configure(dev, fn, smem, carve, ((t + iter) & 1) == 0, recorder);
                }
            });
        }
        join_all(workers);

        for (int dev = 0; dev < 4; ++dev) {
            for (std::size_t k = 0; k < 4; ++k) {
                const auto key = std::make_pair(dev, static_cast<const void*>(&dummy_kernels[k]));
                const auto hist_it = smem_history.find(key);
                SEPPIA_TEST_CHECK(hist_it != smem_history.end() && !hist_it->second.empty());
                SEPPIA_TEST_EQ(hist_it->second.back(), 131072);
                SEPPIA_TEST_EQ(cluster_calls[key], 1);
            }
        }

        const int calls_before_probe = total_calls.load(std::memory_order_acquire);
        for (int dev = 0; dev < 4; ++dev) {
            for (std::size_t k = 0; k < 4; ++k) {
                const void* fn = &dummy_kernels[k];
                const auto key = std::make_pair(dev, fn);
                for (const int smem : k_smem_sizes) {
                    cache.configure(dev, fn, smem, last_carveout.at(key), true, recorder);
                }
            }
        }
        SEPPIA_TEST_EQ(total_calls.load(std::memory_order_acquire), calls_before_probe);
    }

    {
        KernelAttrCache<16, 4> small_cache;
        std::array<int, 32> overflow_kernels{};
        std::mutex rec_mu;
        std::unordered_set<const void*> seen;
        std::atomic<int> calls{0};

        auto recorder = [&](int dev, const void* fn, KernelAttrKind kind, int value) {
            SEPPIA_TEST_EQ(dev, 0);
            SEPPIA_TEST_CHECK(kind == KernelAttrKind::max_dynamic_smem);
            SEPPIA_TEST_EQ(value, 65536);
            calls.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock(rec_mu);
            seen.insert(fn);
        };

        StartGate gate(k_threads);
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                for (int pass = 0; pass < 4; ++pass) {
                    for (std::size_t i = 0; i < overflow_kernels.size(); ++i) {
                        const std::size_t idx =
                            (i + static_cast<std::size_t>(t)) % overflow_kernels.size();
                        small_cache.configure(0, &overflow_kernels[idx], 65536, k_carveout_unset,
                                              false, recorder);
                    }
                }
            });
        }
        join_all(workers);

        SEPPIA_TEST_EQ(seen.size(), overflow_kernels.size());
        SEPPIA_TEST_CHECK(calls.load(std::memory_order_acquire) >=
                          static_cast<int>(overflow_kernels.size()));
    }

    {
        KernelAttrCache<16, 4> edge_cache;
        int edge_calls = 0;
        int last_val = -999;
        auto recorder = [&](int, const void*, KernelAttrKind, int val) {
            ++edge_calls;
            last_val = val;
        };

        edge_cache.configure(0, nullptr, 65536, 100, true, recorder);
        edge_cache.configure(0, &dummy_kernels[0], -1, k_carveout_unset, false, recorder);
        SEPPIA_TEST_EQ(edge_calls, 0);

        for (int bad_dev : {-1, 4, kernels::k_max_cuda_devices}) {
            edge_cache.configure(bad_dev, &dummy_kernels[0], 65536, k_carveout_unset, false, recorder);
        }
        SEPPIA_TEST_EQ(edge_calls, 3);

        for (int pass = 0; pass < 2; ++pass) {
            edge_cache.configure(0, &dummy_kernels[1], 65536, k_carveout_unset, false, recorder);
            edge_cache.configure(1, &dummy_kernels[1], 65536, k_carveout_unset, false, recorder);
        }
        SEPPIA_TEST_EQ(edge_calls, 5);

        const int int_max = (std::numeric_limits<int>::max)();
        for (int smem : {0, 0, int_max, int_max}) {
            edge_cache.configure(0, &dummy_kernels[3], smem, k_carveout_unset, false, recorder);
        }
        SEPPIA_TEST_EQ(edge_calls, 7);
        SEPPIA_TEST_EQ(last_val, int_max);

        for (int carve : {k_carveout_default, k_carveout_default, k_carveout_unset - 1, int_max,
                          k_carveout_default}) {
            edge_cache.configure(0, &dummy_kernels[4], -1, carve, false, recorder);
        }
        SEPPIA_TEST_EQ(edge_calls, 10);

        bool threw = false;
        try {
            edge_cache.configure(2, &dummy_kernels[2], 65536, k_carveout_unset, false,
                                 [](int, const void*, KernelAttrKind, int) {
                                     throw std::runtime_error("injected failure");
                                 });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
        edge_cache.configure(2, &dummy_kernels[2], 65536, k_carveout_unset, false, recorder);
        edge_cache.configure(2, &dummy_kernels[2], 65536, k_carveout_unset, false, recorder);
        SEPPIA_TEST_EQ(edge_calls, 11);
    }
}

void run_grammar_stress_for_format(const text::ChatFormat& fmt, bool is_qwen) {
    text::GrammarEngine engine(fmt);
    const std::vector<int32_t> prefill = fmt.no_thinking_prefill();
    const int vocab_size = static_cast<int>(fmt.tokenizer().vocab_size());
    const int bitmask_words = (vocab_size + 31) / 32;
    const int32_t lbrace = fmt.tokenizer().encode("{", false)[0];

    const nlohmann::ordered_json tools = nlohmann::ordered_json::parse(R"([
        {"type":"function","function":{"name":"get_weather","parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        {"type":"function","function":{"name":"calc","parameters":{
            "type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}}}
    ])");

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            std::vector<uint32_t> mask(static_cast<std::size_t>(bitmask_words), 0u);
            gate.arrive_and_wait();
            try {
                for (int iter = 0; iter < 4; ++iter) {
                    const int mode = (t + iter) % 4;
                    std::shared_ptr<TokenConstraint> c;
                    if (mode == 0) {
                        c = engine.create_constraint({text::ResponseFormatKind::json_object, "", false},
                                                     prefill);
                    } else if (mode == 1) {
                        const std::string k = "k" + std::to_string(t);
                        c = engine.create_constraint(
                            {text::ResponseFormatKind::json_schema,
                             R"({"type":"object","properties":{")" + k +
                                 R"(":{"type":"integer"}},"required":[")" + k +
                                 R"("],"additionalProperties":false})",
                             true},
                            prefill);
                    } else if (mode == 2) {
                        text::ToolChoice tc{};
                        tc.kind = (t & 1) ? text::ToolChoiceKind::required : text::ToolChoiceKind::named;
                        tc.function_name = "get_weather";
                        c = engine.create_tool_constraint(tc, tools, (iter & 1) == 0, is_qwen, prefill);
                    } else {
                        auto inner = engine.create_constraint(
                            {text::ResponseFormatKind::json_object, "", false}, {});
                        c = engine.wrap_thinking_guard(
                            text::ThinkingGuardOptions{4 + (t % 3), 8}, {}, std::move(inner));
                    }

                    if (!c) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    const int mark = c->checkpoint();
                    (void)c->fill_bitmask(mask.data(), bitmask_words);
                    (void)c->try_accept(lbrace);
                    c->rollback_to(mark);
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_grammar_engine_concurrent_stress() {
    run_grammar_stress_for_format(test::make_qwen4_chat_format(), true);
    run_grammar_stress_for_format(make_inkling2_test_format(), false);
}

std::string collect_sse_text(const std::string& body) {
    std::string out;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") continue;
        const Json ev = Json::parse(payload);
        if (ev.contains("choices") && !ev["choices"].empty()) {
            const Json& delta = ev["choices"][0].at("delta");
            if (delta.contains("content") && delta["content"].is_string()) {
                out += delta["content"].get<std::string>();
            }
        } else if (ev.contains("delta") && ev["delta"].is_object() &&
                   ev["delta"].contains("text") && ev["delta"]["text"].is_string()) {
            out += ev["delta"]["text"].get<std::string>();
        } else if (ev.contains("type") && ev["type"] == "response.output_text.delta" &&
                   ev.contains("delta") && ev["delta"].is_string()) {
            out += ev["delta"].get<std::string>();
        }
    }
    return out;
}

void test_serve_http_sse_concurrent_stress() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "qwen4-concurrency";
    cfg.max_ctx_tokens = 65536;
    cfg.token_delay_s = 0.0;
    cfg.chunk_tokens = 2;
    cfg.responder = [&](const Prompt& p) {
        const std::string rendered = fmt.tokenizer().decode(p.ids);
        if (rendered.find("TOOL_REQ") != std::string::npos) {
            return fmt.tokenizer().encode(
                "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n"
                "Rome\n</parameter>\n</function>\n</tool_call><|im_end|>",
                true);
        }
        if (rendered.find("JSON_REQ") != std::string::npos) {
            return fmt.tokenizer().encode("</think>\n\n{\"ok\":true}<|im_end|>", true);
        }
        const std::size_t tag_pos = rendered.find("TAG_");
        std::string tag = "NONE";
        if (tag_pos != std::string::npos) {
            std::size_t end_pos = tag_pos;
            while (end_pos < rendered.size() &&
                   (std::isalnum(static_cast<unsigned char>(rendered[end_pos])) ||
                    rendered[end_pos] == '_')) {
                ++end_pos;
            }
            tag = rendered.substr(tag_pos, end_pos - tag_pos);
        }
        return fmt.tokenizer().encode("thought</think>\n\nreply:" + tag + "<|im_end|>", true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 32;
    opts.model_id = "qwen4-concurrency";
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, std::move(opts));
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    const Json tools = Json::parse(R"([
        {"type":"function","function":{"name":"get_weather","parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}
    ])");
    const Json schema_rf = Json::parse(R"({
        "type":"json_schema","json_schema":{"name":"status","strict":true,"schema":{
            "type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],
            "additionalProperties":false}}})");

    constexpr int k_clients = 10;
    StartGate gate(k_clients);
    std::atomic<int> failures{0};
    std::mutex ids_mu;
    std::vector<std::string> completion_ids;

    (void)make_client(port).Get("/health");

    std::vector<std::thread> clients;
    clients.reserve(k_clients);
    for (int t = 0; t < k_clients; ++t) {
        clients.emplace_back([&, t] {
            httplib::Client cli = make_client(port);
            gate.arrive_and_wait();
            auto fail = [&] { failures.fetch_add(1, std::memory_order_relaxed); };
            auto post_ok = [&](const char* path, const Json& body) -> std::optional<std::string> {
                const auto res = cli.Post(path, body.dump(), "application/json");
                if (!res || res->status != 200) {
                    fail();
                    return std::nullopt;
                }
                return res->body;
            };

            if (t >= 8) {
                constexpr std::array<const char*, 4> k_paths = {
                    "/v1/stats", "/v1/logs", "/health", "/v1/models"};
                for (int i = 0; i < 12; ++i) {
                    for (const char* path : k_paths) {
                        const auto r = cli.Get(path);
                        if (!r || r->status != 200) { fail(); return; }
                        if (std::string_view(path) == "/v1/stats") {
                            const Json s = Json::parse(r->body);
                            if (!s.contains("model") || !s.contains("queue")) { fail(); return; }
                        }
                    }
                    const auto r_opt = cli.Options("/v1/chat/completions");
                    if (!r_opt || r_opt->status != 204) { fail(); return; }
                }
                return;
            }

            for (int iter = 0; iter < 3; ++iter) {
                const std::string tag = "TAG_" + std::to_string(t) + "_" + std::to_string(iter);
                const int kind = (t + iter) % 6;
                const Json user_msg = Json::array({{{"role", "user"}, {"content", tag}}});

                if (kind == 0) {
                    const auto body = post_ok("/v1/chat/completions", {
                        {"model", "qwen4-concurrency"}, {"stream", false},
                        {"presence_penalty", 0.5}, {"frequency_penalty", 0.25},
                        {"repetition_penalty", 1.05}, {"logit_bias", {{"0", -10.0}, {"1", 1.5}}},
                        {"messages", user_msg},
                    });
                    if (!body) return;
                    const Json j = Json::parse(*body);
                    const auto content =
                        j.at("choices").at(0).at("message").at("content").get<std::string>();
                    if (content.find("reply:" + tag) == std::string::npos) { fail(); return; }
                    std::lock_guard lock(ids_mu);
                    completion_ids.push_back(j.at("id").get<std::string>());
                } else if (kind == 1) {
                    const auto body = post_ok("/v1/chat/completions", {
                        {"model", "qwen4-concurrency"}, {"stream", true},
                        {"stream_options", {{"include_usage", true}}}, {"messages", user_msg},
                    });
                    if (!body || body->find("data: [DONE]") == std::string::npos ||
                        collect_sse_text(*body).find("reply:" + tag) == std::string::npos) {
                        fail();
                        return;
                    }
                } else if (kind == 2) {
                    const auto body = post_ok("/v1/chat/completions", {
                        {"model", "qwen4-concurrency"}, {"stream", false},
                        {"response_format", schema_rf},
                        {"messages", Json::array({{{"role", "user"}, {"content", "JSON_REQ"}}})},
                    });
                    if (!body) return;
                    const auto content = Json::parse(*body)
                                             .at("choices").at(0).at("message").at("content")
                                             .get<std::string>();
                    if (content.find("\"ok\"") == std::string::npos) { fail(); return; }
                } else if (kind == 3) {
                    const auto body = post_ok("/v1/chat/completions", {
                        {"model", "qwen4-concurrency"}, {"stream", false},
                        {"tools", tools}, {"tool_choice", "required"},
                        {"parallel_tool_calls", false},
                        {"messages", Json::array({{{"role", "user"}, {"content", "TOOL_REQ"}}})},
                    });
                    if (!body) return;
                    const Json j = Json::parse(*body);
                    const Json& msg = j.at("choices").at(0).at("message");
                    if (!msg.contains("tool_calls") || msg.at("tool_calls").empty()) {
                        fail();
                        return;
                    }
                } else if (kind == 4) {
                    const bool is_stream = (iter & 1) != 0;
                    const auto body = post_ok("/v1/messages", {
                        {"model", "qwen4-concurrency"}, {"stream", is_stream},
                        {"max_tokens", 32},
                        {"thinking", {{"type", "enabled"}, {"budget_tokens", 8}}},
                        {"messages", user_msg},
                    });
                    if (!body) return;
                    const std::string text = is_stream ? collect_sse_text(*body) : *body;
                    if (text.find("reply:" + tag) == std::string::npos) { fail(); return; }
                    if (!post_ok("/v1/messages/count_tokens",
                                 {{"model", "qwen4-concurrency"}, {"messages", user_msg}})) {
                        return;
                    }
                } else {
                    const bool is_stream = (iter & 1) == 0;
                    const auto body = post_ok("/v1/responses", {
                        {"model", "qwen4-concurrency"}, {"stream", is_stream}, {"input", tag},
                    });
                    if (!body) return;
                    const std::string text = is_stream ? collect_sse_text(*body) : *body;
                    if (text.find("reply:" + tag) == std::string::npos) { fail(); return; }
                }
            }
        });
    }
    join_all(clients);
    server.stop();

    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    std::unordered_set<std::string> unique_ids(completion_ids.begin(), completion_ids.end());
    SEPPIA_TEST_EQ(unique_ids.size(), completion_ids.size());
    SEPPIA_TEST_CHECK(!completion_ids.empty());

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{24});
    int with_bias = 0;
    int without_bias = 0;
    for (const auto& c : calls) {
        if (!c.sampling.logit_bias.empty()) {
            SEPPIA_TEST_EQ(c.sampling.logit_bias.size(), std::size_t{2});
            ++with_bias;
        } else {
            ++without_bias;
        }
    }
    SEPPIA_TEST_CHECK(with_bias > 0 && without_bias > 0);
}

void test_serve_backpressure_and_shutdown() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();

    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool started_first = false;
        bool release_first = false;

        FakeConfig cfg;
        cfg.model_id = "qwen4-queue";
        cfg.token_delay_s = 0.0;
        cfg.responder = [&](const Prompt&) {
            std::unique_lock lock(gate_mu);
            if (!started_first) {
                started_first = true;
                gate_cv.notify_all();
                gate_cv.wait_for(lock, k_sync_timeout, [&] { return release_first; });
            }
            return fmt.tokenizer().encode("</think>\n\nok<|im_end|>", true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.max_queue = 2;
        opts.model_id = "qwen4-queue";
        auto router = test::make_single_model_router(engine, fmt, opts);
        serve::Server server(*router, std::move(opts));
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        const int port = server.port();

        constexpr int k_clients = 8;
        std::atomic<int> ok_count{0};
        std::atomic<int> busy_count{0};
        std::atomic<int> bad_count{0};
        std::mutex busy_mu;
        std::condition_variable busy_cv;

        const Json req_body = {
            {"model", "qwen4-queue"}, {"stream", false},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };

        std::thread first_client([&] {
            httplib::Client cli = make_client(port);
            const auto res = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
            ((res && res->status == 200) ? ok_count : bad_count)
                .fetch_add(1, std::memory_order_relaxed);
        });

        bool first_started = false;
        {
            std::unique_lock lock(gate_mu);
            first_started = gate_cv.wait_for(lock, k_sync_timeout, [&] { return started_first; });
        }

        StartGate gate(k_clients - 1);
        std::vector<std::thread> rest;
        rest.reserve(k_clients - 1);
        for (int i = 1; i < k_clients; ++i) {
            rest.emplace_back([&] {
                httplib::Client cli = make_client(port);
                gate.arrive_and_wait();
                const auto res =
                    cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
                if (res && res->status == 200) {
                    ok_count.fetch_add(1, std::memory_order_relaxed);
                } else {
                    {
                        std::lock_guard lock(busy_mu);
                        ((res && res->status == 503) ? busy_count : bad_count)
                            .fetch_add(1, std::memory_order_relaxed);
                    }
                    busy_cv.notify_all();
                }
            });
        }

        {
            std::unique_lock lock(busy_mu);
            busy_cv.wait_for(lock, k_sync_timeout, [&] {
                return busy_count.load(std::memory_order_acquire) > 0 ||
                       bad_count.load(std::memory_order_acquire) > 0;
            });
        }
        {
            std::lock_guard lock(gate_mu);
            release_first = true;
        }
        gate_cv.notify_all();

        first_client.join();
        join_all(rest);
        server.stop();

        SEPPIA_TEST_CHECK(first_started);
        SEPPIA_TEST_EQ(bad_count.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(busy_count.load(std::memory_order_acquire) >= 1);
        SEPPIA_TEST_CHECK(ok_count.load(std::memory_order_acquire) >= 1);
        SEPPIA_TEST_EQ(ok_count.load(std::memory_order_acquire) +
                           busy_count.load(std::memory_order_acquire),
                       k_clients);
    }

    {
        std::mutex start_mu;
        std::condition_variable start_cv;
        int started_jobs = 0;

        FakeConfig cfg;
        cfg.model_id = "qwen4-stop";
        cfg.token_delay_s = 0.005;
        cfg.chunk_tokens = 1;
        cfg.on_start = [&] {
            std::lock_guard lock(start_mu);
            ++started_jobs;
            start_cv.notify_all();
        };
        cfg.responder = [&](const Prompt&) {
            std::string long_text = "</think>\n\n";
            for (int i = 0; i < 60; ++i) long_text += "word ";
            long_text += "<|im_end|>";
            return fmt.tokenizer().encode(long_text, true);
        };

        FakeEngine engine(std::move(cfg));
        serve::ServerOptions opts;
        opts.max_queue = 8;
        opts.model_id = "qwen4-stop";
        auto router = test::make_single_model_router(engine, fmt, opts);
        serve::Server server(*router, std::move(opts));
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        const int port = server.port();

        const Json stream_req = {
            {"model", "qwen4-stop"}, {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "stream"}}})},
        };

        std::atomic<bool> saw_disconnect_chunk{false};
        std::thread disconnect_client([&] {
            httplib::Client cli = make_client(port, 15);
            int chunks = 0;
            (void)cli.Post(
                "/v1/chat/completions", httplib::Headers{}, stream_req.dump(), "application/json",
                [&](const char*, std::size_t) -> bool {
                    if (++chunks >= 2) {
                        saw_disconnect_chunk.store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                });
        });

        bool job1_started = false;
        {
            std::unique_lock lock(start_mu);
            job1_started =
                start_cv.wait_for(lock, k_sync_timeout, [&] { return started_jobs >= 1; });
        }
        disconnect_client.join();
        SEPPIA_TEST_CHECK(job1_started);
        SEPPIA_TEST_CHECK(saw_disconnect_chunk.load(std::memory_order_acquire));

        std::vector<std::thread> active_clients;
        active_clients.reserve(4);
        for (int i = 0; i < 4; ++i) {
            active_clients.emplace_back([&, i] {
                httplib::Client cli = make_client(port, 15);
                Json body = stream_req;
                body["stream"] = (i % 2) == 0;
                (void)cli.Post("/v1/chat/completions", body.dump(), "application/json");
            });
        }

        bool job2_started = false;
        {
            std::unique_lock lock(start_mu);
            job2_started =
                start_cv.wait_for(lock, k_sync_timeout, [&] { return started_jobs >= 2; });
        }

        run_concurrent_pair([&] { server.stop(); });
        join_all(active_clients);
        SEPPIA_TEST_CHECK(job2_started);
    }

    {
        FakeConfig cfg;
        cfg.token_delay_s = 0.0;
        cfg.default_tokens.assign(20, 77);
        FakeEngine engine(std::move(cfg));
        Scheduler sched(engine, {}, 8);

        constexpr int k_threads = 8;
        StartGate gate(k_threads);
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                for (int i = 0; i < 8; ++i) {
                    auto job = std::make_shared<Job>(std::vector<int32_t>{t + 1, i + 1}, 16,
                                                     Sampling{});
                    if (sched.submit(job)) {
                        if ((t + i) % 3 == 0) sched.withdraw(job);
                        for (;;) {
                            if (job->take(std::chrono::milliseconds(50)).end) break;
                        }
                    }
                    (void)sched.stats();
                }
            });
        }
        join_all(workers);
        run_concurrent_pair([&] { sched.close(); });
    }
}

void test_log_and_telemetry_stress() {
    log::init(log::Level::off);
    log::clear_recent();

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < 40; ++i) {
                const int op = (t + i) % 5;
                if (op == 0) {
                    log::info("concurrency info " + std::to_string(t));
                } else if (op == 1) {
                    log::warn("concurrency warn " + std::to_string(t));
                } else if (op == 2) {
                    log::set_level((i & 1) ? log::Level::off : log::Level::error);
                    if (i % 10 == 0) log::emit("conc", "t=" + std::to_string(t));
                } else if (op == 3) {
                    const std::vector<log::Entry> snap = log::recent(64);
                    for (std::size_t k = 1; k < snap.size(); ++k) {
                        if (snap[k].seq <= snap[k - 1].seq) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                } else {
                    const serve::telemetry::Snapshot s = serve::telemetry::sample();
                    if (s.system.ram_total_bytes == 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    join_all(workers);

    log::set_level(log::Level::info);
    log::clear_recent();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_resolve_seed_stress() {
    SEPPIA_TEST_EQ(models::resolve_seed(uint64_t{42}), uint64_t{42});
    SEPPIA_TEST_EQ(models::resolve_seed(uint64_t{0}), uint64_t{0});

    constexpr int k_threads = 8;
    constexpr int k_draws = 1000;
    std::array<std::vector<uint64_t>, k_threads> per_thread;

    StartGate gate(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            auto& out = per_thread[static_cast<std::size_t>(t)];
            out.reserve(k_draws);
            gate.arrive_and_wait();
            for (int i = 0; i < k_draws; ++i) out.push_back(models::resolve_seed(std::nullopt));
        });
    }
    join_all(workers);

    std::unordered_set<uint64_t> all;
    all.reserve(k_threads * k_draws);
    for (const auto& vec : per_thread) {
        for (const uint64_t s : vec) all.insert(s);
    }
    SEPPIA_TEST_EQ(all.size(), static_cast<std::size_t>(k_threads * k_draws));
}

void test_disk_tier_concurrent_stress() {
    test::TempDir tmp("seppia_conc_disk");

    tier::Fingerprint fp{};
    fp.model_hash = 0x123456789ABCDEF0ULL;
    fp.kv_format = kv::Format::int8;
    auto store = tier::disk::open(tmp.path(), 16384, fp);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            std::vector<std::byte> payload(1024, static_cast<std::byte>(t + 1));
            std::vector<std::byte> out(1024);
            for (int i = 0; i < 12; ++i) {
                tier::Entry entry{};
                entry.tokens = {100 + t, 200 + i, 300 + t * 16 + i};
                const auto id = store->park_bytes(entry, payload);
                if (id.has_value()) {
                    if (store->restore_bytes(*id, out)) {
                        for (std::byte b : out) {
                            if (b != static_cast<std::byte>(t + 1)) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                    if ((i & 3) == 0) store->remove(*id);
                }
                const std::array<int32_t, 3> query = {100 + t, 200 + i, 300 + t * 16 + i};
                (void)store->find_prefix(query, 2);
                const tier::Stats st = store->stats();
                if (!st.disk.has_value() || st.disk->used_bytes > st.disk->budget_bytes) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_thinking_guard_concurrent_stress() {
    const text::ChatFormat qfmt = test::make_qwen4_chat_format();
    const text::ChatFormat ifmt = make_inkling2_test_format();
    text::GrammarEngine qengine(qfmt);
    text::GrammarEngine iengine(ifmt);
    const int32_t q_open = *qfmt.tokenizer().token_id("<think>");
    const int32_t q_close = *qfmt.tokenizer().token_id("</think>");
    const int32_t i_open = *ifmt.tokenizer().token_id(models::inkling2::k_content_thinking);
    const int32_t i_close = *ifmt.tokenizer().token_id(models::inkling2::k_end_message);

    auto collect_plain = [](const text::ChatFormat& fmt) {
        std::vector<int32_t> ids;
        const auto& tok = fmt.tokenizer();
        for (int32_t id = 0; id < static_cast<int32_t>(tok.vocab_size()) && ids.size() < 16; ++id) {
            if (!tok.is_special(id) && !tok.is_added(id)) ids.push_back(id);
        }
        return ids;
    };
    const std::vector<int32_t> q_pool = collect_plain(qfmt);
    const std::vector<int32_t> i_pool = collect_plain(ifmt);
    auto build_close_seq = [](const text::ChatFormat& fmt, int32_t close_id) {
        std::vector<int32_t> seq =
            fmt.tokenizer().encode("\n\n" + std::string(text::k_default_thinking_loop_note), false);
        seq.push_back(close_id);
        return seq;
    };
    const std::vector<int32_t> q_close_seq = build_close_seq(qfmt, q_close);
    const std::vector<int32_t> i_close_seq = build_close_seq(ifmt, i_close);

    perf::state().reset();
    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                const bool use_qwen = (t & 1) == 0;
                text::GrammarEngine& eng = use_qwen ? qengine : iengine;
                const std::vector<int32_t>& pool = use_qwen ? q_pool : i_pool;
                const std::vector<int32_t>& close_seq = use_qwen ? q_close_seq : i_close_seq;
                const int32_t open_tok = use_qwen ? q_open : i_open;
                const int32_t close_tok = use_qwen ? q_close : i_close;
                const int ngram = 8 + (t % 5);

                for (int iter = 0; iter < 16; ++iter) {
                    const std::vector<int32_t> prefill =
                        (iter & 1) == 0 ? std::vector<int32_t>{open_tok} : std::vector<int32_t>{};
                    auto c = eng.wrap_thinking_guard(
                        text::ThinkingGuardOptions{64, ngram}, prefill, nullptr);
                    if (!c) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    const int start_mark = c->checkpoint();
                    if (prefill.empty()) {
                        if (!c->try_accept(open_tok)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    for (int i = 0; i < ngram; ++i) {
                        if (!c->try_accept(pool[static_cast<std::size_t>(i)])) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    for (int i = 0; i < ngram - 1; ++i) {
                        if (!c->try_accept(pool[static_cast<std::size_t>(i)])) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    const int pre_cut = c->checkpoint();
                    if (!c->try_accept(pool[static_cast<std::size_t>(ngram - 1)]) ||
                        !c->is_active()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    c->rollback_to(pre_cut);
                    if (c->is_active()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    if ((iter & 3) == 0) {
                        if (!c->try_accept(pool[static_cast<std::size_t>(ngram - 1)]) ||
                            !c->is_active() || !c->try_accept(close_seq[0])) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        const int mid_note = c->checkpoint();
                        for (std::size_t k = 1; k < close_seq.size(); ++k) {
                            if (!c->try_accept(close_seq[k])) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                                return;
                            }
                        }
                        if (c->is_active()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        c->rollback_to(mid_note);
                        if (!c->is_active()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        for (std::size_t k = 1; k < close_seq.size(); ++k) {
                            if (!c->try_accept(close_seq[k])) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                                return;
                            }
                        }
                        if (c->is_active()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        c->commit();
                    } else {
                        if (!c->try_accept(pool[static_cast<std::size_t>(15)]) ||
                            c->is_active() || !c->try_accept(close_tok)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        c->commit();
                    }
                    c->rollback_to(start_mark);
                    if (c->is_active()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    {
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        const auto it = perf::state().notes.find("thinking_loop_cut");
        SEPPIA_TEST_CHECK(it != perf::state().notes.end());
        SEPPIA_TEST_EQ(it->second.count, static_cast<std::size_t>(k_threads * 4));
    }
    perf::state().reset();
}

void test_ple_prefetch_worker_concurrent_stress() {
    namespace q4 = seppia::models::qwen4;
    constexpr int k_workers = 8;
    StartGate gate(k_workers);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_workers);
    for (int t = 0; t < k_workers; ++t) {
        threads.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                q4::PlePrefetchWorker worker;
                std::array<int, 2> slot_val{0, 0};
                bool prev_canceled = false;
                for (int step = 0; step < 64; ++step) {
                    const int s = step & 1;
                    const int expect = t * 1000 + step + 1;
                    q4::PlePrefetchJob job{};
                    job.slot = s;
                    job.before_gather = [&slot_val, s] {
                        slot_val[static_cast<std::size_t>(s)] = -1;
                    };
                    job.after_gather = [&slot_val, s, expect] {
                        slot_val[static_cast<std::size_t>(s)] = expect;
                    };
                    worker.submit(std::move(job));
                    if (step > 0) {
                        const int prev_s = (step - 1) & 1;
                        worker.wait_slot(prev_s);
                        if (!prev_canceled &&
                            slot_val[static_cast<std::size_t>(prev_s)] != t * 1000 + step) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    prev_canceled = false;
                    if ((step & 15) == 15) {
                        worker.cancel_pending();
                        prev_canceled = true;
                    }
                }
                worker.drain();
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(threads);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_r5_perf_engine_notes_and_pack_stress() {
    test::TempDir tmp("seppia_r5_mt_pack");
    std::vector<std::byte> sec0(65536, std::byte{0x11});
    std::vector<std::byte> sec1(65536, std::byte{0x22});
    std::vector<std::byte> sec2(65536, std::byte{0x33});
    const auto p1 = tmp.child("mt-01.seppia");
    test::write_pack_v3_fixture(p1, {{"s0", sec0, 0}, {"s1", sec1, 1}, {"s2", sec2, 2}});
    const pack::PackFile pf(p1);

    perf::state().reset();
    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                for (int i = 0; i < 8; ++i) {
                    perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
                    perf::state().note("req_note", "transient");
                    if ((t + i) % 4 == 0) perf::state().reset_request();
                    const std::string w = perf::state().format_warnings();
                    (void)w;
                    (void)os::fd_limit_info();
                    const std::string sec_name = "s" + std::to_string((t + i) % 3);
                    if (!pf.verify_section(sec_name)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    pf.part_file(static_cast<uint8_t>((t + i) % 3)).advise_dontneed();
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);

    perf::state().reset();
    perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
    perf::state().note("ephemeral_tag", "gone_after_req");
    perf::state().reset_request();
    const std::string after_req = perf::state().format_warnings();
    SEPPIA_TEST_CHECK(after_req.find("loader_buffered_io") != std::string::npos);
    SEPPIA_TEST_CHECK(after_req.find("ephemeral_tag") == std::string::npos);
    perf::state().reset();
    SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());
}

void test_request_scope_16_thread_and_overflow() {
    perf::EnginePerf ep;
    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                perf::RequestScope outer(&ep);
                perf::state().note("outer_key", "v");
                try {
                    perf::RequestScope inner(&ep);
                    static constexpr std::array<const char*, 20> k_keys = {
                        "k0",  "k1",  "k2",  "k3",  "k4",  "k5",  "k6",  "k7",  "k8",  "k9",
                        "k10", "k11", "k12", "k13", "k14", "k15", "k16", "k17", "k18", "k19",
                    };
                    for (const char* k : k_keys) {
                        perf::state().note(k, "d");
                    }
                    if (inner.dropped_notes != 4) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (t % 2 == 0) throw std::runtime_error("unwind");
                } catch (const std::runtime_error&) {
                }
                if (outer.note_count != 1 || outer.dropped_notes != 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                (void)perf::format_warnings(outer);
                (void)serve::telemetry::sample(t % 4);
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(threads);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_os_direct_io_and_stream_parser_concurrent_stress() {
    test::TempDir tmp("seppia_conc_os_stream");
    const std::filesystem::path file_path = tmp.child("direct_stress.bin");
    constexpr std::size_t k_file_bytes = 256 * 1024;
    std::vector<std::byte> payload(k_file_bytes);
    for (std::size_t i = 0; i < k_file_bytes; ++i) {
        payload[i] = static_cast<std::byte>((i * 131u + 17u) & 0xFFu);
    }
    {
        os::DirectWriter writer(file_path, k_file_bytes);
        writer.write_at(0, payload.data(), payload.size());
        writer.flush_range(0, payload.size());
        writer.close();
    }

    const os::MappedFile mf(file_path);
    SEPPIA_TEST_EQ(mf.size(), k_file_bytes);

    const text::ChatFormat qfmt = test::make_qwen4_chat_format();
    const text::ChatFormat ifmt = make_inkling2_test_format();
    const std::vector<int32_t> q_tokens = qfmt.tokenizer().encode(
        "<think>plan</think>\n\nhello<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>",
        true);
    const std::vector<int32_t> i_tokens = ifmt.tokenizer().encode(
        "<|message_model|><|content_thinking|>plan<|end_message|>"
        "<|message_model|><|content_text|>hello<|end_message|>"
        "<|message_model|><|content_invoke_tool_json|>{\"name\":\"get_weather\","
        "\"args\":{\"city\":\"Rome\"}}<|end_message|><|end_sampling|>",
        true);

    constexpr int k_threads = 8;
    std::barrier sync_point(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            struct BarrierGuard {
                std::barrier<>& b;
                bool active = true;
                ~BarrierGuard() noexcept {
                    if (active) b.arrive_and_drop();
                }
            } barrier_guard{sync_point};

            constexpr std::size_t k_buf_bytes = 16 * 1024;
            void* raw_buf = os::alloc_host(k_buf_bytes);
            struct BufGuard {
                void* ptr;
                std::size_t bytes;
                ~BufGuard() noexcept { os::free_host(ptr, bytes); }
            } buf_guard{raw_buf, k_buf_bytes};
            auto* dst = static_cast<std::byte*>(raw_buf);
            std::vector<std::byte> cached_buf(4096);

            sync_point.arrive_and_wait();
            try {
                for (int iter = 0; iter < 16; ++iter) {
                    const std::size_t page_slot =
                        static_cast<std::size_t>((t * 5 + iter * 3) % 12);
                    const std::size_t off = page_slot * k_buf_bytes;
                    std::memset(dst, 0, k_buf_bytes);
                    mf.read_direct(off, dst, k_buf_bytes);
                    if (std::memcmp(dst, payload.data() + off, k_buf_bytes) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }

                    std::array<os::DirectReadOp, 4> batch{};
                    for (std::size_t k = 0; k < batch.size(); ++k) {
                        const std::size_t op_off =
                            ((page_slot * 4 + k * 7) % 60) * std::size_t{4096};
                        batch[k] = os::DirectReadOp{op_off, dst + k * 4096, 4096};
                    }
                    std::memset(dst, 0, k_buf_bytes);
                    mf.read_direct_batch(batch);
                    for (std::size_t k = 0; k < batch.size(); ++k) {
                        if (std::memcmp(dst + k * 4096,
                                        payload.data() + batch[k].aligned_offset_bytes,
                                        4096) != 0) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }

                    const std::size_t cached_off = off + 137;
                    mf.read_cached(cached_off, cached_buf.data(), cached_buf.size());
                    if (std::memcmp(cached_buf.data(), payload.data() + cached_off,
                                    cached_buf.size()) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    (void)mf.is_cached(off, k_buf_bytes);
                }

                sync_point.arrive_and_wait();
                for (int iter = 0; iter < 4; ++iter) {
                    os::AsyncPrefaulter pf;
                    pf.start({os::PrefaultRange{mf.data(), mf.size()}});
                    (void)pf.active();
                    (void)pf.prefaulted_bytes();
                    pf.stop();
                    if (pf.active()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }

                sync_point.arrive_and_wait();
                barrier_guard.active = false;
                for (int iter = 0; iter < 12; ++iter) {
                    const bool use_qwen = ((t + iter) & 1) == 0;
                    const text::ChatFormat& fmt = use_qwen ? qfmt : ifmt;
                    const nlohmann::ordered_json msgs = nlohmann::ordered_json::array(
                        {{{"role", "user"},
                          {"content", "msg_" + std::to_string(t) + "_" + std::to_string(iter)}}});
                    const text::RenderedPrompt rp = fmt.render(msgs, nullptr, text::ChatOptions{});
                    if (rp.ids.empty()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    text::StreamParser sp = fmt.parser({});
                    std::vector<text::Delta> deltas;
                    const auto& toks = use_qwen ? q_tokens : i_tokens;
                    for (const int32_t tok : toks) {
                        if (sp.finished()) break;
                        sp.feed(tok, deltas);
                    }
                    sp.finish(deltas);
                    const text::Completion comp = sp.result();
                    if (comp.reasoning_content != "plan" || comp.content != "hello" ||
                        comp.tool_calls.size() != 1 || comp.tool_calls[0].name != "get_weather" ||
                        comp.tool_calls[0].arguments.find("Rome") == std::string::npos) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_perf_engine_notes_and_nvml_load_stress() {
    constexpr int k_threads = 16;
    perf::State ps{};
    perf::set_console_echo(false);
    log::set_console_echo(false);

    {
        StartGate gate(k_threads);
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                try {
                    constexpr std::array<const char*, 4> k_eng_tags{
                        "engine_tag_0", "engine_tag_1", "engine_tag_2", "engine_tag_3"};
                    constexpr std::array<const char*, 4> k_req_tags{
                        "req_tag_0", "req_tag_1", "req_tag_2", "req_tag_3"};
                    for (int i = 0; i < 128; ++i) {
                        if ((t & 3) == 0) {
                            ps.note_engine(k_eng_tags[static_cast<std::size_t>(i & 3)],
                                           "engine_reason");
                        } else if ((t & 3) == 1) {
                            ps.note(k_req_tags[static_cast<std::size_t>(i & 3)], "req_reason");
                        } else if ((t & 3) == 2) {
                            if ((i & 7) == 0) ps.reset_request();
                            (void)ps.format_warnings();
                        } else {
                            perf::Summary sum{};
                            sum.kv_format = "fp8";
                            sum.reuse_mode = "none";
                            ps.emit(sum);
                        }
                        (void)os::load_nvml_library();
                    }
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        join_all(workers);
        SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(ps.format_warnings().find("engine_tag_0") != std::string::npos);
    }

    {
        StartGate gate(k_threads);
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                try {
                    for (int i = 0; i < 64; ++i) {
                        if (t == 0 && (i & 7) == 0) {
                            ps.reset();
                        } else {
                            ps.note_engine("phase2_tag", "phase2_reason");
                            (void)ps.format_warnings();
                        }
                    }
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        join_all(workers);
        SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    }

    ps.reset();
    SEPPIA_TEST_CHECK(ps.format_warnings().empty());
    perf::set_console_echo(true);
    log::set_console_echo(true);
}

void test_kv_l123_tier_concurrent_stress() {
    test::TempDir tmp("seppia_conc_kv_l123");
    tier::Fingerprint fp{};
    fp.model_hash = 0x5E991A1234567890ULL;
    fp.kv_format = kv::Format::fp8;
    auto disk = tier::disk::open(tmp.path(), 8192, fp);

    KvPoolConfig pool_cfg{};
    pool_cfg.page_tokens = 16;
    pool_cfg.min_prefix_align_tokens = 16;
    pool_cfg.max_slots = 8;
    pool_cfg.reserved_max_pages = 128;
    pool_cfg.mapped_pages = 128;
    pool_cfg.grow_step_pages = 32;
    pool_cfg.checkpoint_slots = 4;
    pool_cfg.branch_mode = models::BranchMode::checkpointed;
    pool_cfg.isolation = tier::CacheIsolation::tenant;
    KvPool pool(pool_cfg);

    std::mutex slab_mu;
    tier::Slab slab(2048, 256);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                const uint64_t tenant = static_cast<uint64_t>(1 + (t % 3));
                const std::byte tag = static_cast<std::byte>(t + 1);
                std::vector<std::byte> blob(512, tag);
                std::vector<std::byte> out(512);
                for (int i = 0; i < 16; ++i) {
                    std::vector<int32_t> toks(32);
                    for (int k = 0; k < 32; ++k) {
                        toks[static_cast<std::size_t>(k)] = 500 + t * 64 + (i % 4) * 8 + k;
                    }
                    const KvMatchResult m = pool.match_prefix(toks, {}, tenant);
                    const int need = std::max(0, 2 - static_cast<int>(m.page_ids.size()));
                    const int32_t sid =
                        pool.admit_slot(static_cast<uint64_t>(t * 100 + i + 1), m, need, tenant);
                    if (sid >= 0) {
                        (void)pool.seal_pages(sid, toks);
                        (void)pool.attach_checkpoint(sid, toks);
                        pool.release_slot(sid);
                    }

                    tier::Entry entry{};
                    entry.tokens = toks;
                    entry.tenant_ns = tenant;
                    std::vector<tier::SlabEvicted> evicted;
                    uint64_t slab_id = 0;
                    {
                        std::lock_guard lock(slab_mu);
                        if (auto alloc = slab.alloc(entry, blob.size(), &evicted)) {
                            slab_id = alloc->id;
                        }
                        if (slab.usage().used_bytes > slab.budget_bytes()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (slab_id != 0) (void)pool.attach_tier_entry(toks, {}, tenant, slab_id);

                    for (const tier::SlabEvicted& ev : evicted) {
                        pool.detach_tier_entry(ev.id);
                        if (!ev.superseded && ev.meta) {
                            if (auto did = disk->park_bytes(ev.meta->entry, blob)) {
                                const uint64_t wrapped = *did | (uint64_t{1} << 63);
                                (void)pool.attach_tier_entry(ev.meta->entry.tokens,
                                                             ev.meta->entry.image_digests,
                                                             ev.meta->entry.tenant_ns, wrapped);
                                if (disk->restore_bytes(*did, out) && out.size() != blob.size()) {
                                    failures.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                        }
                    }

                    (void)disk->find_prefix(toks, 16, tenant);
                    (void)disk->list_entries();
                    const tier::Stats ds = disk->stats();
                    if (!ds.disk.has_value() || ds.disk->used_bytes > ds.disk->budget_bytes) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (t == 0 && (i % 7) == 0) {
                        disk->clear(tier::TierMask::l3_disk);
                        pool.clear_tier_entries();
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    pool.verify_invariants();
}

void test_wave2a_host_predicates_and_perf_notes_stress() {
    constexpr int k_threads = 16;
    constexpr int k_iters = 256;
    constexpr std::array<const char*, 6> k_notes = {
        "gqa_i8tc_fallback",
        "mtp_batch_graph_fallback",
        "mtp_batch_slot_chunk_fallback",
        "mtp_batch_observe_fallback",
        "mtp_batch_embed_host",
        "unpinned_host",
    };

    alignas(16) uint8_t dummy_data[64]{};
    alignas(16) float dummy_scales[4]{1.0f, 1.0f, 1.0f, 1.0f};
    gpu::Facts sm86{};
    sm86.cc_major = 8;
    sm86.cc_minor = 6;

    weights::Dense w_q8{};
    w_q8.data = dummy_data;
    w_q8.scales = dummy_scales;
    w_q8.rows = 2048;
    w_q8.cols = 2048;
    w_q8.format = weights::DenseFormat::q8_0;
    w_q8.layout = weights::DenseLayout::row_major;

    perf::RequestScope scope;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < k_iters; ++i) {
                if (!kernels::supports_q8_tc_gemm_shape(w_q8, sm86)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                if (!kernels::wgemm_q8_supported_shape(
                        kernels::ExpertFormat::q6_k, kernels::GateUpLayout::interleaved, true,
                        (i % 64) + 1, 512, 2048)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                const int m = (i % 64) + 1;
                const bool s8 = kernels::supports_s8tc_decode_shape(
                    kernels::ExpertFormat::iq4_xs, kernels::ExpertFormat::iq4_xs,
                    kernels::GateUpLayout::interleaved, m, 2048, 512, 256, 8);
                if (s8 != (m > 1)) failures.fetch_add(1, std::memory_order_relaxed);
                const int b = models::bucket_mtp_batch_slots((i % 16) + 1);
                if (b < 1 || b > 16) failures.fetch_add(1, std::memory_order_relaxed);
                perf::state().note(k_notes[static_cast<std::size_t>((t + i) % k_notes.size())],
                                   "wave2a_stress");
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_nemochonk_concurrent_host_paths() {
    namespace nc = seppia::models::nemochonk;
    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    nlohmann::json params = {
        {"dim", 3072},
        {"n_layers", 72},
        {"hybrid_layer_pattern", std::string(nc::k_nano_pattern)},
        {"n_heads", 16},
        {"n_kv_heads", 1},
        {"head_dim", 256},
        {"hidden_dim", 12288},
        {"vocab_size", 262144},
        {"norm_eps", 1e-5},
        {"residual", {{"wide_residual", {{"num_residuals", 3}, {"max_forget", 0.1}}}}},
        {"gdp", {{"n_qk_heads", 24}, {"n_v_heads", 24}, {"qk_head_dim", 128}, {"v_head_dim", 64},
                 {"num_householder", 3}, {"conv_kernel_size", 4}}},
        {"dsa", {{"n_heads", 4}, {"head_dim", 128}, {"top_k", 2048}}},
        {"moe", {{"num_experts", 512}, {"num_experts_per_tok", 10}, {"latent_size", 768},
                 {"expert_hidden_dim", 4096}, {"routed_scaling_factor", 3.16},
                 {"router_bias_space", "score"}}},
    };
    const std::vector<uint8_t> img(16 * 16 * 3, 128);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                for (int i = 0; i < 16; ++i) {
                    const nc::Schedule sched = nc::parse_hybrid_pattern(nc::k_nano_pattern);
                    if (sched.num_blocks() != 40) failures.fetch_add(1, std::memory_order_relaxed);
                    const models::JsonProbeView view{params, params};
                    if (!nc::family().matches_json(view)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const nc::ArchConfig ac = nc::parse_arch_json(view);
                    if (ac.moe_latent_dim != 768) failures.fetch_add(1, std::memory_order_relaxed);
                    const auto mk = nc::map_safetensors_key("layers.0.attention.wq.weight", sched);
                    if (!mk.has_value()) failures.fetch_add(1, std::memory_order_relaxed);
                    if (!nc::is_bf16_excluded_from_mxfp8("token_embd.weight")) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const auto& d = nc::chat_dialect();
                    if (d.tool_framing != text::ToolFraming::control_token_json) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const auto rz = image::resize_bicubic_opencv(img, 16, 16, 28, 28);
                    if (rz.size() != 28 * 28 * 3) failures.fetch_add(1, std::memory_order_relaxed);
                    (void)t;
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

}  // namespace

int main() {
    return seppia::test::run("concurrency", [] {
        test_kernel_attr_cache_stress();
        test_grammar_engine_concurrent_stress();
        test_thinking_guard_concurrent_stress();
        test_serve_http_sse_concurrent_stress();
        test_serve_backpressure_and_shutdown();
        test_log_and_telemetry_stress();
        test_resolve_seed_stress();
        test_disk_tier_concurrent_stress();
        test_kv_l123_tier_concurrent_stress();
        test_ple_prefetch_worker_concurrent_stress();
        test_r5_perf_engine_notes_and_pack_stress();
        test_request_scope_16_thread_and_overflow();
        test_os_direct_io_and_stream_parser_concurrent_stress();
        test_perf_engine_notes_and_nvml_load_stress();
        test_wave2a_host_predicates_and_perf_notes_stress();
        test_nemochonk_concurrent_host_paths();
    });
}
