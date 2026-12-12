#include "cli/bench_suite.h"
#include "core/os.h"
#include "engine/fake.h"
#include "inkling2_chat_fixture.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void write_sample_suite(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    test::write_text_file(dir / "short.jsonl",
                          R"JSON({"id":"s1","category":"mt_bench","prompt":"Hello 1","max_tokens":32}
{"id":"s2","category":"mt_bench","prompt":"Hello 2","max_tokens":32}
{"id":"s3","category":"qa","prompt":"What is 2+2?","max_tokens":32}
)JSON");
    test::write_text_file(dir / "code.jsonl",
                          R"JSON({"id":"c1","category":"code (HumanEval)","prompt":"def add(a, b):","max_tokens":48}
)JSON");
    test::write_text_file(dir / "agent.jsonl",
                          R"JSON({"id":"a1","max_tokens":32,"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Check bug"},{"role":"assistant","content":"The correct answer is (B)."},{"role":"user","content":"Fix line 4"}]}
)JSON");
    std::string ctx(24000, 'x');
    ctx.replace(0, 5, "HEAD_");
    ctx.replace(ctx.size() - 5, 5, "_TAIL");
    const Json long_row = {
        {"id", "l1"},
        {"domain", "Code Repository Understanding"},
        {"question", "Which option matches?"},
        {"choices", {{"D", "opt d"}, {"B", "opt b"}, {"A", "opt a"}, {"C", "opt c"}}},
        {"answer", "B"},
        {"context", ctx},
        {"max_tokens", 32},
    };
    test::write_text_file(dir / "long.jsonl", long_row.dump() + "\n");
}

void test_cache_dir_precedence() {
    test::ScopedEnv env_cache("LLM_SERVING_BENCH_CACHE", "/tmp/env-bench-cache");
    test::ScopedEnv env_home("HOME", "/tmp/env-home");
    test::ScopedEnv env_profile("USERPROFILE", nullptr);
    test::ScopedEnv env_drive("HOMEDRIVE", nullptr);
    test::ScopedEnv env_hpath("HOMEPATH", nullptr);

    SEPPIA_TEST_EQ(bench::cache_dir("/tmp/explicit-bench"), std::filesystem::path("/tmp/explicit-bench"));
    SEPPIA_TEST_EQ(bench::cache_dir(), std::filesystem::path("/tmp/env-bench-cache"));

    os::unset_env("LLM_SERVING_BENCH_CACHE");
    SEPPIA_TEST_EQ(bench::cache_dir(), std::filesystem::path("/tmp/env-home/.cache/llm-serving-bench"));

    os::unset_env("HOME");
    SEPPIA_TEST_THROWS(bench::cache_dir(), std::runtime_error);
}

void test_ensure_suite_download_and_cache_hit() {
    test::TempDir tmp("bench_cache");
    const std::filesystem::path dir = tmp.child("nested/cache");
    const bench::SuiteMask mask{false, true, true, true, true};

    std::vector<std::string> fetched_urls;
    const auto fake_fetch = [&](const std::string& url, const std::filesystem::path& dst) {
        fetched_urls.push_back(url);
        SEPPIA_TEST_CHECK(dst.filename().string().find(".part.") != std::string::npos);
        test::write_text_file(dst, "{\"ok\":true}\n");
    };

    const std::filesystem::path resolved = bench::ensure_suite(dir, mask, fake_fetch);
    SEPPIA_TEST_EQ(resolved, dir);
    SEPPIA_TEST_EQ(fetched_urls.size(), std::size_t{4});
    SEPPIA_TEST_CHECK(fetched_urls[0] == std::string(bench::k_base_url) + "/short.jsonl");
    SEPPIA_TEST_CHECK(std::filesystem::exists(dir / "short.jsonl"));
    SEPPIA_TEST_CHECK(std::filesystem::exists(dir / "long.jsonl"));

    fetched_urls.clear();
    bench::ensure_suite(dir, mask, fake_fetch);
    SEPPIA_TEST_EQ(fetched_urls.size(), std::size_t{0});

    test::TempDir offline_tmp("bench_offline");
    const auto fail_fetch = [&](const std::string&, const std::filesystem::path& dst) {
        test::write_text_file(dst, "partial");
        throw std::runtime_error("network unreachable");
    };
    SEPPIA_TEST_THROWS(bench::ensure_suite(offline_tmp.path(), mask, fail_fetch), std::runtime_error);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(offline_tmp.child("short.jsonl")));
    for (const auto& entry : std::filesystem::directory_iterator(offline_tmp.path())) {
        SEPPIA_TEST_CHECK(entry.path().filename().string().find(".part.") == std::string::npos);
    }
}

void test_parsers_and_loader() {
    const bench::SuiteMask all = bench::parse_suite("v3");
    SEPPIA_TEST_CHECK(!all.smoke && all.run_short && all.run_code && all.run_agent && all.run_long);

    const bench::SuiteMask subset = bench::parse_suite("short,agent");
    SEPPIA_TEST_CHECK(subset.run_short && !subset.run_code && subset.run_agent && !subset.run_long);

    const bench::SuiteMask smoke = bench::parse_suite("smoke");
    SEPPIA_TEST_CHECK(smoke.smoke && !smoke.run_short);

    SEPPIA_TEST_THROWS(bench::parse_suite("bogus"), std::invalid_argument);

    const auto def_len = bench::parse_lengths("");
    SEPPIA_TEST_EQ(def_len.size(), std::size_t{6});
    SEPPIA_TEST_EQ(def_len[4].label, std::string("224K"));
    SEPPIA_TEST_EQ(def_len[4].tokens, 229376);

    const auto custom_len = bench::parse_lengths("4096,32768,12K");
    SEPPIA_TEST_EQ(custom_len.size(), std::size_t{3});
    SEPPIA_TEST_EQ(custom_len[0].label, std::string("4K"));
    SEPPIA_TEST_EQ(custom_len[0].tokens, 4096);
    SEPPIA_TEST_EQ(custom_len[1].label, std::string("32K"));
    SEPPIA_TEST_EQ(custom_len[1].tokens, 32768);
    SEPPIA_TEST_EQ(custom_len[2].label, std::string("12K"));
    SEPPIA_TEST_EQ(custom_len[2].tokens, 12288);

    SEPPIA_TEST_THROWS(bench::parse_lengths("0"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bench::parse_lengths("abc"), std::invalid_argument);

    test::TempDir tmp("bench_load");
    write_sample_suite(tmp.path());
    const bench::SuiteData data = bench::load_suite(tmp.path(), all);
    SEPPIA_TEST_EQ(data.short_prompts.size(), std::size_t{3});
    SEPPIA_TEST_EQ(data.code_prompts.size(), std::size_t{1});
    SEPPIA_TEST_EQ(data.agent_sessions.size(), std::size_t{1});
    SEPPIA_TEST_EQ(data.agent_sessions[0].messages.size(), std::size_t{4});
    SEPPIA_TEST_EQ(data.long_items.size(), std::size_t{1});
    SEPPIA_TEST_EQ(data.long_items[0].choices.size(), std::size_t{4});
    SEPPIA_TEST_EQ(data.long_items[0].choices[0].first, std::string("A"));
    SEPPIA_TEST_EQ(data.long_items[0].choices[3].first, std::string("D"));

    const std::string truncated = bench::long_prompt(data.long_items[0], 200);
    SEPPIA_TEST_CHECK(truncated.find("HEAD_") != std::string::npos);
    SEPPIA_TEST_CHECK(truncated.find("_TAIL") != std::string::npos);
    SEPPIA_TEST_CHECK(truncated.find("(B) opt b") != std::string::npos);

    SEPPIA_TEST_EQ(bench::parse_answer("The correct answer is (B)."), std::string("B"));
    SEPPIA_TEST_EQ(bench::parse_answer("Thus, the correct answer is D"), std::string("D"));
    SEPPIA_TEST_EQ(bench::parse_answer("still thinking..."), std::string(""));
}

void test_runner_with_fake_engine() {
    test::TempDir tmp("bench_run");
    write_sample_suite(tmp.path());
    const bench::SuiteMask mask = bench::parse_suite("v3");
    const bench::SuiteData data = bench::load_suite(tmp.path(), mask);
    const text::ChatFormat fmt = test::make_inkling2_test_format();

    FakeConfig cfg;
    cfg.model_id = "fake-bench-model";
    cfg.max_ctx_tokens = 8192;
    cfg.has_vision = false;
    cfg.token_delay_s = 0.0005;
    cfg.initial_stats.gpu_name = "RTX 4090 Fake";
    cfg.initial_stats.vram_used_bytes = std::size_t{12} * 1024 * 1024 * 1024ULL;
    cfg.responder = [&](const Prompt&) {
        std::string reply;
        reply.append(models::inkling2::k_message_model).append(models::inkling2::k_content_text);
        reply.append("The correct answer is (B).").append(models::inkling2::k_end_message);
        return fmt.tokenizer().encode(reply, true);
    };
    FakeEngine engine(std::move(cfg));

    bench::RunConfig rc;
    rc.limit = 1;
    rc.runs = 2;
    rc.windows = bench::parse_lengths("4096,32768");

    std::vector<bench::ShortPrompt> combined = data.short_prompts;
    combined.insert(combined.end(), data.code_prompts.begin(), data.code_prompts.end());
    const bench::ShortResult sr = bench::run_short(engine, fmt, combined, rc);
    SEPPIA_TEST_EQ(sr.categories.size(), std::size_t{3});
    SEPPIA_TEST_EQ(sr.total_prompts, 3);
    SEPPIA_TEST_CHECK(sr.decode_tok_s > 0.0);

    const bench::AgentResult ar = bench::run_agent(engine, fmt, data.agent_sessions, rc);
    SEPPIA_TEST_EQ(ar.session_count, 1);
    SEPPIA_TEST_EQ(ar.turn_count, 2);
    SEPPIA_TEST_EQ(ar.followup_count, 1);
    SEPPIA_TEST_CHECK(ar.decode_tok_s > 0.0);
    SEPPIA_TEST_CHECK(ar.followup_reused_ratio > 0.0);

    const bench::LongResult lr = bench::run_long(engine, fmt, data.long_items[0], rc);
    SEPPIA_TEST_EQ(lr.windows.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(lr.windows[0].fitted);
    SEPPIA_TEST_EQ(lr.windows[0].runs, 2);
    SEPPIA_TEST_CHECK(lr.windows[0].prefill_tok_s > 0.0);
    SEPPIA_TEST_CHECK(lr.windows[0].decode_at_depth_tok_s > 0.0);
    SEPPIA_TEST_NEAR(lr.windows[0].peak_vram_mib, 12288.0, 0.1);
    SEPPIA_TEST_EQ(lr.windows[0].answer, std::string("B"));
    SEPPIA_TEST_CHECK(lr.windows[0].correct.has_value() && *lr.windows[0].correct);
    SEPPIA_TEST_CHECK(!lr.windows[1].fitted);
    SEPPIA_TEST_EQ(lr.windows[1].status, std::string("does not fit"));

    bench::SuiteReport report;
    report.model_id = std::string(engine.model_id());
    report.gpu_name = engine.live_stats().gpu_name;
    report.max_ctx_tokens = engine.max_ctx_tokens();
    report.bench_dir = tmp.path();
    report.short_result = sr;
    report.agent_result = ar;
    report.long_result = lr;

    const nlohmann::ordered_json j = bench::report_json(report);
    SEPPIA_TEST_EQ(j.at("short").at("total_prompts").get<int>(), 3);
    SEPPIA_TEST_EQ(j.at("agent").at("turn_count").get<int>(), 2);
    SEPPIA_TEST_EQ(j.at("long").at("32K").get<std::string>(), std::string("does not fit"));
    SEPPIA_TEST_CHECK(j.at("long").at("4K").at("correct").get<bool>());

    FakeConfig big_cfg;
    big_cfg.model_id = "fake-bench-big";
    big_cfg.max_ctx_tokens = 131072;
    big_cfg.has_vision = false;
    big_cfg.token_delay_s = 0.0;
    big_cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode("The correct answer is (B).", true);
    };
    FakeEngine big_engine(std::move(big_cfg));
    bench::RunConfig cap_rc;
    cap_rc.runs = 1;
    cap_rc.repeat_long = 1;
    cap_rc.windows = bench::parse_lengths("32768,65536");
    const bench::LongResult cap_lr = bench::run_long(big_engine, fmt, data.long_items[0], cap_rc);
    SEPPIA_TEST_EQ(cap_lr.windows.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(cap_lr.windows[0].fitted);
    SEPPIA_TEST_CHECK(!cap_lr.windows[1].fitted);
    SEPPIA_TEST_CHECK(cap_lr.windows[1].status.find("exceeds corpus") != std::string::npos);
}

}  // namespace

int main() {
    return seppia::test::run("cli_bench_suite", [] {
        test_cache_dir_precedence();
        test_ensure_suite_download_and_cache_hit();
        test_parsers_and_loader();
        test_runner_with_fake_engine();
    });
}
