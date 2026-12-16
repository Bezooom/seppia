#include "cli/args.h"
#include "engine/options.h"
#include "models/common/registry.h"
#include "serve/admin.h"
#include "serve/i18n.h"
#include "serve/openai.h"
#include "serve/protocol.h"
#include "serve/stats_history.h"
#include "serve/trace.h"
#include "seppia/gpu.h"
#include "seppia/memory_plan.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "inkling2_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <exception>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#endif

namespace {

using namespace seppia;
using Json = serve::Json;

#ifndef _WIN32
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool k_sanitized_build = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
constexpr bool k_sanitized_build = true;
#else
constexpr bool k_sanitized_build = false;
#endif
#else
constexpr bool k_sanitized_build = false;
#endif
#endif

void exercise_hot_stack_paths() {
    {
        cli::ServeFlags flags;
        cli::ArgParser ap("seppia serve", "stack headroom test");
        cli::add_flags(ap, flags);
        std::vector<std::string> raw = {
            "seppia",
            "/tmp/fake-model",
            "--profile",
            "auto",
            "--quant",
            "dense=int8,kv=k8v4",
            "--ctx",
            "auto:65536",
            "--drafter",
            "suffix",
            "--kv-host-budget",
            "auto",
            "--vram-budget",
            "20g",
            "--port",
            "8080",
            "--max-queue",
            "8",
        };
        std::vector<char*> argv;
        argv.reserve(raw.size());
        for (std::string& s : raw) argv.push_back(s.data());
        ap.parse_or_throw(static_cast<int>(argv.size()), argv.data());
        const Options opt = cli::build_engine_options(ap, flags.engine, false);
        SEPPIA_TEST_EQ(opt.vram_budget_bytes, std::size_t{20} << 30);
        SEPPIA_TEST_EQ(opt.overrides.ctx->tokens, 65536);
        cli::check_flags(ap, flags, 4096);
    }

    {
        gpu::Facts facts{};
        facts.cc_major = 8;
        facts.cc_minor = 9;
        facts.sms = 128;
        facts.vram_bytes = std::size_t{24} << 30;
        facts.has_fp8 = true;
        facts.has_l2_evict_first = true;
        facts.has_coop_launch = true;

        const gpu::Profile prof = gpu::pick(facts, gpu::Preset::auto_pick);
        SEPPIA_TEST_CHECK(prof.prefill_chunk_tokens > 0);

        const auto parsed_tier = parse_ctx_limit("auto:131072");
        SEPPIA_TEST_EQ(parsed_tier.tokens, 131072);
    }

    {
        const text::ChatFormat fmt_i2 = test::make_inkling2_test_format();
        const text::ChatFormat fmt_q4 = test::make_qwen4_chat_format();

        const Json chat_body = {
            {"model", "seppia-test"},
            {"messages",
             Json::array({
                 {{"role", "system"}, {"content", "You are concise."}},
                 {{"role", "user"}, {"content", "Summarize stack headroom."}},
             })},
            {"max_tokens", 128},
            {"temperature", 0.2},
            {"stream", true},
            {"response_format",
             {{"type", "json_schema"},
              {"json_schema",
               {{"name", "summary"},
                {"schema",
                 {{"type", "object"},
                  {"properties", {{"ok", {{"type", "boolean"}}}}},
                  {"required", Json::array({"ok"})}}}}}}},
        };

        const serve::ChatRequest req_i2 = serve::parse_request(chat_body, fmt_i2, 8192);
        SEPPIA_TEST_CHECK(!req_i2.prompt_ids.empty());
        SEPPIA_TEST_CHECK(req_i2.response_format.is_constrained());

        const serve::ChatRequest req_q4 = serve::parse_request(chat_body, fmt_q4, 8192);
        SEPPIA_TEST_CHECK(!req_q4.prompt_ids.empty());

        const Json anth_body = {
            {"model", "seppia-test"},
            {"max_tokens", 64},
            {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})},
        };
        const Json anth_chat = serve::anthropic_to_chat_body(anth_body);
        SEPPIA_TEST_CHECK(anth_chat.contains("messages"));

        const Json resp_body = {
            {"model", "seppia-test"},
            {"input", "hello"},
            {"max_output_tokens", 64},
        };
        const Json resp_chat = serve::responses_to_chat_body(resp_body);
        SEPPIA_TEST_CHECK(resp_chat.contains("messages"));

        text::GrammarEngine ge(fmt_i2);
        auto constraint = ge.create_constraint(req_i2.response_format, req_i2.prefill_ids);
        SEPPIA_TEST_CHECK(constraint != nullptr);
    }

    {
        models::DetectedModel det{};
        det.family = models::ArchFamily::qwen4;
        ModelConfig& cfg = det.config;
        cfg.hidden = 2048;
        cfg.num_layers = 40;
        cfg.full_visits = 10;
        cfg.q_heads = 16;
        cfg.kv_heads = 2;
        cfg.head_dim = 256;
        cfg.inter_size = 512;
        cfg.shared_inter_size = 512;
        cfg.experts = 256;
        cfg.top_k = 8;
        cfg.vocab_size = 248320;
        cfg.hc_count = 4;
        SEPPIA_TEST_EQ(cfg.num_layers, 40);

        gpu::ModelFootprint fp{};
        fp.static_dense_bytes = std::size_t{1500} << 20;
        fp.embed_bytes = std::size_t{500} << 20;
        fp.decode_scratch_bytes = std::size_t{128} << 20;
        fp.prefill_peak_bytes = std::size_t{256} << 20;
        fp.graph_overhead_bytes = std::size_t{128} << 20;
        fp.default_kv_format = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {
            .page_tokens = 16, .bytes_per_page = std::size_t{160} << 10, .fixed_bytes = 0};
        fp.moe_layers.reserve(static_cast<std::size_t>(cfg.num_layers));
        for (int l = 0; l < cfg.num_layers; ++l) {
            fp.moe_layers.push_back(gpu::LayerExpertFootprint{
                .layer = l,
                .experts = cfg.experts,
                .top_k = cfg.top_k,
                .expert_slab_bytes = std::size_t{1} << 20,
                .size_class_id = 0,
            });
        }

        gpu::DeviceSnapshot dev{};
        dev.device_id = 0;
        dev.total_vram_bytes = std::size_t{24} << 30;
        dev.cuda_free_bytes = std::size_t{20} << 30;
        dev.is_blas_prewarmed = true;

        gpu::HostSnapshot host{};
        host.mem = HostMemInfo{std::size_t{64} << 30, std::size_t{48} << 30,
                               std::size_t{48} << 30, 0};
        host.pin_limit_bytes = default_host_pin_limit_bytes(host.mem.total_bytes, false);
        host.pin_headroom_bytes = std::size_t{2} << 30;

        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 65536};
        req.kv_grow = true;
        req.max_decode_m = 4;
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        const gpu::MemoryPlan plan = gpu::plan_memory(devs, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.expert_layers.size(), static_cast<std::size_t>(cfg.num_layers));
    }
    {
        const serve::TraceContext tc = serve::parse_or_create_traceparent("");
        SEPPIA_TEST_EQ(serve::format_traceparent(tc).size(), std::size_t{55});
        SEPPIA_TEST_EQ(serve::resolve_locale("", "", "ja-JP,ja;q=0.9", "en"), std::string_view("ja"));
        serve::RateLimiter rl(100, 10000);
        SEPPIA_TEST_CHECK(rl.try_admit(64).allowed);
        serve::StatsHistory sh(64);
        serve::HistorySample hs{};
        hs.ts_ms = 1000;
        hs.decode_tok_s = 40.0;
        sh.record_sample(std::move(hs));
        SEPPIA_TEST_EQ(sh.history_json().at("samples").size(), std::size_t{1});
    }
}

void run_on_1mib_stack() {
    std::exception_ptr err;
#ifdef _WIN32
    std::thread th([&] {
        try {
            exercise_hot_stack_paths();
        } catch (...) {
            err = std::current_exception();
        }
    });
    th.join();
#else
    struct State {
        std::exception_ptr err;
    } st;
    pthread_attr_t attr{};
    SEPPIA_TEST_EQ(::pthread_attr_init(&attr), 0);
    const std::size_t stack_bytes =
        k_sanitized_build ? (std::size_t{2} << 20) : (std::size_t{1} << 20);
    SEPPIA_TEST_EQ(::pthread_attr_setstacksize(&attr, stack_bytes), 0);
    pthread_t tid{};
    auto entry = [](void* raw) -> void* {
        auto* s = static_cast<State*>(raw);
        try {
            exercise_hot_stack_paths();
        } catch (...) {
            s->err = std::current_exception();
        }
        return nullptr;
    };
    const int rc = ::pthread_create(&tid, &attr, entry, &st);
    ::pthread_attr_destroy(&attr);
    SEPPIA_TEST_EQ(rc, 0);
    SEPPIA_TEST_EQ(::pthread_join(tid, nullptr), 0);
    err = st.err;
#endif
    if (err) std::rethrow_exception(err);
}

}  // namespace

int main() {
    return seppia::test::run("stack_headroom", [] { run_on_1mib_stack(); });
}
