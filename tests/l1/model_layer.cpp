#include "l1_common.h"

#include "models/common/registry.h"

#include <cstdio>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    return seppia::test::run("model_layer", [&] {
        Options opt = make_base_options(*model_path, 1024, false, false);
        auto engine = open_engine(opt);

        const LiveStats stats = engine->live_stats();
        SEPPIA_TEST_CHECK(!stats.model_id.empty());
        SEPPIA_TEST_CHECK(!stats.precision_name.empty());
        SEPPIA_TEST_CHECK(stats.gpu_cc > 0);
        SEPPIA_TEST_CHECK(stats.gpu_sms > 0);
        SEPPIA_TEST_CHECK(stats.vram_used_bytes > 0);
        SEPPIA_TEST_CHECK(stats.max_ctx_tokens > 0);

        const int vocab_size = models::detect_model(*model_path).config.vocab_size;
        SEPPIA_TEST_CHECK(vocab_size > 0);

        const std::vector<int32_t> prompt = make_random_ids(101, 64);
        const GenOut g1 = run_generate(*engine, prompt, 16, greedy_sampling());
        SEPPIA_TEST_EQ(g1.tokens.size(), std::size_t{16});
        SEPPIA_TEST_EQ(g1.stats.prompt_tokens, 64);
        SEPPIA_TEST_EQ(g1.stats.generated_tokens, 16);
        for (int32_t tok : g1.tokens) {
            SEPPIA_TEST_CHECK(tok >= 0 && tok < vocab_size);
        }

        const GenOut g2 = run_generate(*engine, prompt, 16, greedy_sampling());
        SEPPIA_TEST_CHECK(g1.tokens == g2.tokens);

        Sampling sampled;
        sampled.temperature = 0.8f;
        sampled.top_k = 40;
        sampled.top_p = 0.95f;
        sampled.seed = 42;
        const GenOut s1 = run_generate(*engine, make_random_ids(102, 48), 8, sampled);
        SEPPIA_TEST_EQ(s1.tokens.size(), std::size_t{8});
        for (int32_t tok : s1.tokens) {
            SEPPIA_TEST_CHECK(tok >= 0 && tok < vocab_size);
        }

        std::printf("PASS model_layer: %s (%s) max_ctx=%d first_tok=%d\n",
                    stats.model_id.c_str(), stats.precision_name.c_str(),
                    stats.max_ctx_tokens, g1.tokens[0]);
    });
}
