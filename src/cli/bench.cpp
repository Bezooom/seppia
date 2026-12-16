#include "cli/args.h"
#include "cli/bench_suite.h"
#include "cli/commands.h"
#include "core/parse.h"
#include "seppia/engine.h"
#include "models/common/registry.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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

std::vector<int> parse_concurrency_list(std::string_view spec) {
    std::vector<int> out;
    for (std::string_view part : parse::split(spec, ',')) {
        const std::string_view t = parse::trim_ascii(part);
        if (t.empty()) continue;
        const int c = parse::number<int>("--concurrency", spec, t);
        if (c < 1 || c > 256) throw std::invalid_argument("--concurrency entries must be in 1..256");
        out.push_back(c);
    }
    if (out.empty()) throw std::invalid_argument("--concurrency list is empty");
    return out;
}

int run_concurrent_bench(Engine& engine, const text::ChatFormat& fmt, const BenchFlags& f) {
    const std::vector<int32_t> stop = fmt.stop_ids();
    text::ChatOptions chat_opts;
    if (!f.effort.empty()) chat_opts.reasoning_effort = f.effort;

    const std::array<std::string, 4> base_prompts = {
        "Explain how a B-tree works in database indexes with a concise example.",
        "Write a clean C++20 ring buffer template with push and pop methods.",
        "Summarize the trade-offs between TCP and QUIC for HTTP/3.",
        "Explain why memory bandwidth limits autoregressive LLM decode throughput.",
    };
    std::vector<std::vector<int32_t>> rendered;
    rendered.reserve(base_prompts.size());
    for (const std::string& p : base_prompts) {
        std::string text_p = p;
        if (f.mixed_prefill && rendered.size() == 3) {
            for (int k = 0; k < 24; ++k) text_p += " Add concrete engineering details and edge cases.";
        }
        const auto msgs = nlohmann::ordered_json::array({{{"role", "user"}, {"content", text_p}}});
        rendered.push_back(fmt.render(msgs, nlohmann::ordered_json(), chat_opts).ids);
    }

    if (f.par_test) {
        std::vector<std::vector<int32_t>> ref_outs(rendered.size());
        Sampling greedy{};
        greedy.temperature = 0.0f;
        for (std::size_t i = 0; i < rendered.size(); ++i) {
            engine.generate(Prompt{rendered[i], {}}, f.tokens, greedy, stop,
                            [&](std::span<const int32_t> ch) {
                                ref_outs[i].insert(ref_outs[i].end(), ch.begin(), ch.end());
                                return true;
                            });
        }
        std::vector<std::vector<int32_t>> par_outs(rendered.size());
        std::vector<std::thread> threads;
        for (std::size_t i = 0; i < rendered.size(); ++i) {
            threads.emplace_back([&, i] {
                engine.generate(Prompt{rendered[i], {}}, f.tokens, greedy, stop,
                                [&](std::span<const int32_t> ch) {
                                    par_outs[i].insert(par_outs[i].end(), ch.begin(), ch.end());
                                    return true;
                                });
            });
        }
        for (std::thread& th : threads) th.join();
        int mismatches = 0;
        for (std::size_t i = 0; i < rendered.size(); ++i) {
            if (par_outs[i] != ref_outs[i]) {
                ++mismatches;
                std::size_t first_diff = 0;
                const std::size_t n = std::min(ref_outs[i].size(), par_outs[i].size());
                while (first_diff < n && ref_outs[i][first_diff] == par_outs[i][first_diff]) {
                    ++first_diff;
                }
                const int32_t rt = first_diff < ref_outs[i].size() ? ref_outs[i][first_diff] : -1;
                const int32_t pt = first_diff < par_outs[i].size() ? par_outs[i][first_diff] : -1;
                std::fprintf(stderr,
                             "par-test mismatch on prompt %zu at tok %zu (ref=%d, par=%d; len %zu vs %zu)\n",
                             i, first_diff, rt, pt, ref_outs[i].size(), par_outs[i].size());
            }
        }
        std::printf("par-test: %zu prompts, %d mismatches\n", rendered.size(), mismatches);
        std::fflush(stdout);
        if (mismatches > 0) return 1;
        if (f.concurrency.empty()) return 0;
    }

    const std::vector<int> levels = parse_concurrency_list(f.concurrency);
    nlohmann::ordered_json report = nlohmann::ordered_json::object();
    double c1_tok_s = 0.0;
    for (int conc : levels) {
        const int total_reqs = f.requests > 0 ? std::max(f.requests, conc) : conc;
        std::atomic<int> next_req{0};
        std::vector<GenerateStats> req_stats(static_cast<std::size_t>(total_reqs));
        const auto wall_t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(conc));
        std::exception_ptr first_err;
        std::mutex err_mu;
        for (int w = 0; w < conc; ++w) {
            workers.emplace_back([&, w] {
                try {
                    for (;;) {
                        const int idx = next_req.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= total_reqs) break;
                        Sampling s{};
                        s.temperature = static_cast<float>(f.temperature);
                        s.seed = static_cast<uint64_t>(idx + 1);
                        const auto& ids =
                            rendered[static_cast<std::size_t>((idx + w) % rendered.size())];
                        req_stats[static_cast<std::size_t>(idx)] = engine.generate(
                            Prompt{ids, {}}, f.tokens, s, stop,
                            [](std::span<const int32_t>) { return true; });
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        for (std::thread& th : workers) th.join();
        if (first_err) std::rethrow_exception(first_err);
        const double wall_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
        int64_t total_gen = 0;
        int64_t total_spec_rounds = 0;
        int64_t total_spec_acc = 0;
        std::vector<double> ttfts;
        for (const GenerateStats& gs : req_stats) {
            total_gen += gs.generated_tokens;
            total_spec_rounds += gs.spec_rounds;
            total_spec_acc += gs.spec_accepted_tokens;
            ttfts.push_back(gs.ttft_s * 1000.0);
        }
        const double agg_tok_s = wall_s > 0.0 ? static_cast<double>(total_gen) / wall_s : 0.0;
        if (conc == 1) c1_tok_s = agg_tok_s;
        const double scaling = (c1_tok_s > 0.0) ? (agg_tok_s / c1_tok_s) : 1.0;
        const double ttft_med = bench::median(ttfts);
        std::printf("C=%-2d reqs=%-3d wall=%.2fs agg=%.1f tok/s (%.2fx) ttft_med=%.1fms spec_rounds=%lld\n",
                    conc, total_reqs, wall_s, agg_tok_s, scaling, ttft_med,
                    static_cast<long long>(total_spec_rounds));
        std::fflush(stdout);
        report["C=" + std::to_string(conc)] = {
            {"concurrency", conc},
            {"requests", total_reqs},
            {"wall_s", wall_s},
            {"generated_tokens", total_gen},
            {"agg_tok_s", agg_tok_s},
            {"scaling", scaling},
            {"ttft_med_ms", ttft_med},
            {"spec_rounds", total_spec_rounds},
            {"spec_accepted_tokens", total_spec_acc},
        };
    }
    if (!f.json_out.empty()) bench::write_json(f.json_out, report);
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

        const bool run_conc = !f.concurrency.empty() || f.par_test;
        std::filesystem::path resolved_dir;
        bench::SuiteData suite_data;
        if (!mask.smoke && !run_conc) {
            resolved_dir = bench::ensure_suite(f.bench_dir, mask);
            suite_data = bench::load_suite(resolved_dir, mask);
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto engine = open_engine(options);
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const LiveStats live = engine->live_stats();
        std::printf("load+capture %.1fs, GPU %.2f GB (%s, ctx=%d, max_slots=%d)\n", load_s,
                    static_cast<double>(live.vram_used_bytes) / 1e9, live.gpu_name.c_str(),
                    engine->max_ctx_tokens(), engine->max_batch_slots());
        std::fflush(stdout);

        const text::ChatFormat fmt = models::load_chat_format(options.model_path);
        if (run_conc) {
            return run_concurrent_bench(*engine, fmt, f);
        }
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
