#include "cli/args.h"
#include "cli/bench_suite.h"
#include "cli/commands.h"
#include "seppia/engine.h"
#include "models/common/registry.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::cli {
namespace {

const std::vector<std::pair<std::string, std::string>> k_bench_prompts = {
    {"chat", "Explain how a hash map handles collisions, with a short Python example."},
    {"code", "Write a Python module implementing an LRU cache with O(1) get/put, type hints and unit tests."},
};

void warmup_engine(Engine& engine, const text::ChatFormat& fmt, const std::string& effort,
                   const bench::LongItem* long_item) {
    const std::vector<int32_t> stop = fmt.stop_ids();
    text::ChatOptions chat_opts;
    if (!effort.empty()) chat_opts.reasoning_effort = effort;
    Sampling greedy;
    greedy.temperature = 0.0f;

    const auto hi = fmt.render(nlohmann::ordered_json::array({{{"role", "user"}, {"content", "Say hi."}}}),
                               nlohmann::ordered_json(), chat_opts);
    engine.generate(Prompt{hi.ids, {}}, 8, greedy, stop, [](std::span<const int32_t>) { return true; });

    if (long_item != nullptr && engine.max_ctx_tokens() >= 4096) {
        const std::string p = bench::long_prompt(*long_item, 12000);
        const auto probe = fmt.render(nlohmann::ordered_json::array({{{"role", "user"}, {"content", p}}}),
                                      nlohmann::ordered_json(), chat_opts);
        if (static_cast<int>(probe.ids.size()) + 8 < engine.max_ctx_tokens()) {
            engine.generate(Prompt{probe.ids, {}}, 8, greedy, stop,
                            [](std::span<const int32_t>) { return true; });
        }
    }
}

int run_smoke(Engine& engine, const text::ChatFormat& fmt, int tokens, int runs,
              double temperature, const std::string& effort,
              const std::filesystem::path& json_out) {
    const text::Tokenizer& tok = fmt.tokenizer();
    const std::vector<int32_t> stop = fmt.stop_ids();

    nlohmann::ordered_json report = nlohmann::ordered_json::object();
    for (const auto& [name, prompt_text] : k_bench_prompts) {
        text::ChatOptions chat_opts;
        if (!effort.empty()) chat_opts.reasoning_effort = effort;
        const nlohmann::ordered_json messages =
            nlohmann::ordered_json::array({{{"role", "user"}, {"content", prompt_text}}});
        const std::vector<int32_t> ids = fmt.render(messages, nlohmann::ordered_json(), chat_opts).ids;

        std::vector<double> rates;
        GenerateStats last{};
        for (int r = 0; r < runs; ++r) {
            std::vector<int32_t> out_ids;
            Sampling sampling;
            sampling.temperature = static_cast<float>(temperature);
            sampling.seed = static_cast<uint64_t>(r);
            last = engine.generate(
                Prompt{ids, {}}, tokens, sampling, stop,
                [&](std::span<const int32_t> chunk) {
                    out_ids.insert(out_ids.end(), chunk.begin(), chunk.end());
                    return true;
                });
            const double tok_s =
                last.decode_s > 0.0 ? static_cast<double>(std::max(0, last.generated_tokens - 1)) / last.decode_s : 0.0;
            rates.push_back(tok_s);
            if (r == 0) {
                if (out_ids.size() > 120) out_ids.resize(120);
                std::printf("--- %s: %s\n", name.c_str(), tok.decode_lossy(out_ids).c_str());
                std::fflush(stdout);
            }
        }

        const double med = bench::median(rates);
        nlohmann::ordered_json entry;
        entry["decode_tok_s"] = med;
        entry["runs"] = rates;
        if (last.spec_rounds > 0) {
            const double tpv = static_cast<double>(last.spec_accepted_tokens + last.spec_rounds) /
                               static_cast<double>(last.spec_rounds);
            entry["spec"] = {
                {"rounds", last.spec_rounds},
                {"accepted_tokens", last.spec_accepted_tokens},
                {"tokens_per_verify", tpv},
            };
        }
        report[name] = std::move(entry);

        std::printf("%s: decode %.1f tok/s", name.c_str(), med);
        if (last.spec_rounds > 0) {
            std::printf(", %.2f tok/verify",
                        static_cast<double>(last.spec_accepted_tokens + last.spec_rounds) /
                            static_cast<double>(last.spec_rounds));
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    if (!json_out.empty()) bench::write_json(json_out, report);
    std::printf("%s\n", report.dump().c_str());
    return 0;
}

}

int bench(int argc, char** argv) {
    BenchFlags f;
    ArgParser ap("seppia bench", "End-to-end llm-serving-bench v3.3 and throughput benchmark.");
    add_flags(ap, f);
    ap.parse(argc, argv);

    try {
        check_flags(f);
    } catch (const std::invalid_argument& e) {
        std::cerr << "seppia bench: error: " << e.what() << "\n";
        return 2;
    }

    try {
        const bench::SuiteMask mask = bench::parse_suite(f.suite_spec);
        const std::vector<bench::WindowSpec> windows = bench::parse_lengths(f.lengths_spec);
        const Options options = build_engine_options(ap, f.engine);
        if (options.model_path.empty()) {
            std::cerr << ap.usage() << "seppia bench: error: MODEL path is required\n";
            return 2;
        }
        if (f.engine.gpu_plan) return run_gpu_plan_dry_run(options, !f.json_out.empty());

        std::filesystem::path resolved_dir;
        bench::SuiteData suite_data;
        if (!mask.smoke) {
            resolved_dir = bench::ensure_suite(f.bench_dir, mask);
            suite_data = bench::load_suite(resolved_dir, mask);
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto engine = open_engine(options);
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const LiveStats live = engine->live_stats();
        std::printf("load+capture %.1fs, GPU %.2f GB (%s, ctx=%d)\n", load_s,
                    static_cast<double>(live.vram_used_bytes) / 1e9, live.gpu_name.c_str(),
                    engine->max_ctx_tokens());
        std::fflush(stdout);

        const text::ChatFormat fmt = models::load_chat_format(options.model_path);
        if (mask.smoke) {
            return run_smoke(*engine, fmt, f.tokens, f.runs, f.temperature, f.effort, f.json_out);
        }

        const bench::LongItem* warmup_long = suite_data.long_items.empty() ? nullptr : &suite_data.long_items[0];
        warmup_engine(*engine, fmt, f.effort, mask.run_long ? warmup_long : nullptr);

        bench::RunConfig cfg;
        cfg.temperature = f.temperature;
        cfg.effort = f.effort;
        cfg.limit = f.limit;
        cfg.max_tokens_override = ap.given("--tokens") ? f.tokens : 0;
        cfg.runs = f.runs;
        cfg.repeat_long = f.repeat_long;
        cfg.windows = windows;

        bench::SuiteReport report;
        report.model_id = std::string(engine->model_id());
        report.gpu_name = live.gpu_name;
        report.max_ctx_tokens = engine->max_ctx_tokens();
        report.bench_dir = resolved_dir;

        if (mask.run_short || mask.run_code) {
            std::vector<bench::ShortPrompt> combined;
            combined.reserve(suite_data.short_prompts.size() + suite_data.code_prompts.size());
            combined.insert(combined.end(), suite_data.short_prompts.begin(), suite_data.short_prompts.end());
            combined.insert(combined.end(), suite_data.code_prompts.begin(), suite_data.code_prompts.end());
            report.short_result = bench::run_short(*engine, fmt, combined, cfg);
        }
        if (mask.run_agent) {
            report.agent_result = bench::run_agent(*engine, fmt, suite_data.agent_sessions, cfg);
        }
        if (mask.run_long && !suite_data.long_items.empty()) {
            report.long_result = bench::run_long(*engine, fmt, suite_data.long_items[0], cfg);
        }

        bench::print_report(report);
        if (!f.json_out.empty()) {
            bench::write_json(f.json_out, bench::report_json(report));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia bench: %s\n", e.what());
        return 1;
    }
}

}
