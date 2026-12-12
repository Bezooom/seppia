#include "l1_common.h"

#include "engine/validate.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

constexpr double k_tie_margin_logits = 0.25;

void verify_greedy_parity(const Options& plain_opt, std::span<const int32_t> prompt,
                          const std::vector<int32_t>& spec_tokens,
                          const std::vector<int32_t>& plain_tokens,
                          std::unique_ptr<validate::LogitsSession>& session) {
    SEPPIA_TEST_EQ(spec_tokens.size(), plain_tokens.size());
    if (spec_tokens == plain_tokens) return;

    if (!session) session = std::make_unique<validate::LogitsSession>(plain_opt);
    std::vector<float> logits = session->prefill_logits(prompt);
    int non_argmax = 0;
    double max_gap = 0.0;
    for (std::size_t k = 0; k < spec_tokens.size(); ++k) {
        if (k > 0) {
            logits = session->decode_logits(spec_tokens[k - 1], static_cast<int>(prompt.size() + k - 1));
        }
        const auto best_it = std::max_element(logits.begin(), logits.end());
        const int32_t best = static_cast<int32_t>(best_it - logits.begin());
        if (best == spec_tokens[k]) continue;
        const double gap = static_cast<double>(*best_it) -
                           static_cast<double>(logits[static_cast<std::size_t>(spec_tokens[k])]);
        ++non_argmax;
        max_gap = std::max(max_gap, gap);
        SEPPIA_TEST_CHECK(gap <= k_tie_margin_logits);
    }
    SEPPIA_TEST_CHECK(non_argmax <= 1);
    std::printf("  note: %d near-tie step(s), max_gap=%.4f <= %.2f logits\n",
                non_argmax, max_gap, k_tie_margin_logits);
}

}  // namespace

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    return seppia::test::run("model_drafter", [&] {
        const std::vector<int32_t> prompt = make_random_ids(501, 128);
        const std::vector<int32_t> suffix = make_random_ids(502, 24);
        const Sampling greedy = greedy_sampling();

        Options plain_opt = make_base_options(*model_path, 4096, true, false);
        plain_opt.overrides.drafter = draft::Kind::none;
        GenOut plain1;
        bool has_plain1 = false;

        std::unique_ptr<Engine> spec_engine;
        {
            Options opt = make_base_options(*model_path, 4096, true, false);
            opt.overrides.drafter = std::nullopt;
            spec_engine = open_engine(opt);
        }
        const draft::Kind auto_drafter = spec_engine->live_stats().drafter;
        if (auto_drafter != draft::Kind::none) {
            const GenOut spec1 = run_generate(*spec_engine, prompt, 32, greedy);
            SEPPIA_TEST_EQ(spec1.tokens.size(), std::size_t{32});
            SEPPIA_TEST_EQ(spec1.stats.finish, FinishReason::length);
            SEPPIA_TEST_CHECK(spec1.stats.spec_rounds > 0);
            SEPPIA_TEST_CHECK(spec1.stats.spec_accepted_tokens > 0);
            const double accept_rate = static_cast<double>(spec1.stats.spec_accepted_tokens) /
                                       static_cast<double>(spec1.stats.spec_rounds);
            SEPPIA_TEST_CHECK(accept_rate >= 0.3);

            std::vector<int32_t> follow = prompt;
            follow.insert(follow.end(), spec1.tokens.begin(), spec1.tokens.end());
            follow.insert(follow.end(), suffix.begin(), suffix.end());
            const GenOut spec2 = run_generate(*spec_engine, follow, 16, greedy);
            SEPPIA_TEST_EQ(spec2.tokens.size(), std::size_t{16});
            SEPPIA_TEST_EQ(spec2.stats.reuse, ReuseMode::extend);
            SEPPIA_TEST_CHECK(spec2.stats.reused_tokens >= static_cast<int>(prompt.size()));
            spec_engine.reset();

            GenOut plain2;
            {
                auto plain_engine = open_engine(plain_opt);
                plain1 = run_generate(*plain_engine, prompt, 32, greedy);
                has_plain1 = true;
                plain2 = run_generate(*plain_engine, follow, 16, greedy);
            }

            std::unique_ptr<validate::LogitsSession> logits_session;
            verify_greedy_parity(plain_opt, prompt, spec1.tokens, plain1.tokens, logits_session);
            verify_greedy_parity(plain_opt, follow, spec2.tokens, plain2.tokens, logits_session);
            logits_session.reset();
            std::printf(
                "PASS model_drafter: %s == plain greedy (%d rounds, %d accepted, %.2f/rnd, next-turn reuse=%s)\n",
                std::string(draft::name_of(auto_drafter)).c_str(),
                spec1.stats.spec_rounds, spec1.stats.spec_accepted_tokens, accept_rate,
                std::string(name_of(spec2.stats.reuse)).c_str());
        } else {
            spec_engine.reset();
            std::printf("INFO model_drafter: no native neural drafter for %s; testing suffix/dflash2\n",
                        model_path->filename().string().c_str());
        }

        std::vector<int32_t> rep_prompt = make_random_ids(601, 48);
        const std::vector<int32_t> block = make_random_ids(602, 40);
        for (int r = 0; r < 3; ++r) {
            rep_prompt.insert(rep_prompt.end(), block.begin(), block.end());
        }
        rep_prompt.insert(rep_prompt.end(), block.begin(), block.begin() + 12);

        for (kv::Format kv_fmt : {kv::Format::k8v4, kv::Format::seal2}) {
            Options suf_opt = make_base_options(*model_path, 4096, true, false);
            suf_opt.overrides.kv = kv_fmt;
            suf_opt.overrides.drafter = draft::Kind::suffix;
            auto suf_engine = open_engine(suf_opt);
            const GenOut suf1 = run_generate(*suf_engine, rep_prompt, 48, greedy);
            SEPPIA_TEST_EQ(suf1.tokens.size(), std::size_t{48});
            SEPPIA_TEST_CHECK(suf1.stats.spec_rounds > 0);

            std::vector<int32_t> rep_turn2 = rep_prompt;
            rep_turn2.push_back(42);
            const GenOut suf2 = run_generate(*suf_engine, rep_turn2, 16, greedy);
            SEPPIA_TEST_EQ(suf2.tokens.size(), std::size_t{16});
            SEPPIA_TEST_CHECK(suf2.stats.reuse == ReuseMode::checkpoint ||
                              suf2.stats.reuse == ReuseMode::extend);

            Sampling topk_sp{};
            topk_sp.temperature = 0.7f;
            topk_sp.top_k = 8;
            topk_sp.seed = 42;
            const GenOut suf_topk = run_generate(*suf_engine, rep_prompt, 32, topk_sp);
            SEPPIA_TEST_EQ(suf_topk.tokens.size(), std::size_t{32});
            SEPPIA_TEST_CHECK(suf_topk.stats.spec_rounds > 0);
            suf_engine.reset();

            Options kv_plain_opt = make_base_options(*model_path, 4096, true, false);
            kv_plain_opt.overrides.kv = kv_fmt;
            kv_plain_opt.overrides.drafter = draft::Kind::none;
            GenOut kv_plain1, kv_plain2;
            {
                auto kv_plain_engine = open_engine(kv_plain_opt);
                kv_plain1 = run_generate(*kv_plain_engine, rep_prompt, 48, greedy);
                kv_plain2 = run_generate(*kv_plain_engine, rep_turn2, 16, greedy);
            }
            std::unique_ptr<validate::LogitsSession> kv_session;
            verify_greedy_parity(kv_plain_opt, rep_prompt, suf1.tokens, kv_plain1.tokens,
                                 kv_session);
            verify_greedy_parity(kv_plain_opt, rep_turn2, suf2.tokens, kv_plain2.tokens,
                                 kv_session);
            kv_session.reset();
            std::printf("PASS model_drafter: suffix wide+reuse+topk (%s, %d rounds, reuse=%s)\n",
                        std::string(kv::name_of(kv_fmt)).c_str(), suf1.stats.spec_rounds,
                        std::string(name_of(suf2.stats.reuse)).c_str());
        }

        if (const auto dflash_path = find_dflash2(*model_path); dflash_path.has_value()) {
            Options df_opt = make_base_options(*model_path, 4096, true, false);
            df_opt.overrides.drafter = draft::Kind::dflash2;
            df_opt.drafter.weights_path = *dflash_path;
            auto df_engine = open_engine(df_opt);
            const GenOut df_greedy = run_generate(*df_engine, prompt, 32, greedy);
            SEPPIA_TEST_EQ(df_greedy.tokens.size(), std::size_t{32});
            SEPPIA_TEST_CHECK(df_greedy.stats.spec_rounds > 0);
            SEPPIA_TEST_CHECK(df_greedy.stats.spec_accepted_tokens > 0);

            Sampling topk_sp{};
            topk_sp.temperature = 0.7f;
            topk_sp.top_k = 8;
            topk_sp.seed = 123;
            const GenOut df_topk1 = run_generate(*df_engine, prompt, 32, topk_sp);
            const GenOut df_topk2 = run_generate(*df_engine, prompt, 32, topk_sp);
            SEPPIA_TEST_EQ(df_topk1.tokens.size(), std::size_t{32});
            SEPPIA_TEST_CHECK(df_topk1.stats.spec_rounds > 0);
            SEPPIA_TEST_CHECK(df_topk1.tokens == df_topk2.tokens);
            df_engine.reset();

            if (!has_plain1) {
                auto plain_engine = open_engine(plain_opt);
                plain1 = run_generate(*plain_engine, prompt, 32, greedy);
                has_plain1 = true;
            }
            std::unique_ptr<validate::LogitsSession> logits_session;
            verify_greedy_parity(plain_opt, prompt, df_greedy.tokens, plain1.tokens,
                                 logits_session);
            logits_session.reset();
            std::printf("PASS model_drafter: dflash2 tree greedy+topk (%d rounds, %d accepted)\n",
                        df_greedy.stats.spec_rounds, df_greedy.stats.spec_accepted_tokens);
        }
    });
}
