#include "l1_common.h"

#include "core/perf.h"
#include "gguf_writer.h"
#include "models/common/registry.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

constexpr int k_hidden = 256;
constexpr int k_num_layers = 2;
constexpr int k_full_interval = 2;
constexpr int k_q_heads = 4;
constexpr int k_kv_heads = 2;
constexpr int k_head_dim = 256;
constexpr int k_rotary_dim = 64;
constexpr int k_hc_count = 4;
constexpr int k_hc_lowrank = 64;
constexpr int k_hc_dim = k_hc_count * k_hidden;
constexpr int k_gdn_k_heads = 2;
constexpr int k_gdn_v_heads = 4;
constexpr int k_gdn_head_dim = 128;
constexpr int k_gdn_conv_k = 4;
constexpr int k_gdn_key_dim = k_gdn_k_heads * k_gdn_head_dim;
constexpr int k_gdn_val_dim = k_gdn_v_heads * k_gdn_head_dim;
constexpr int k_gdn_qkv_dim = 2 * k_gdn_key_dim + k_gdn_val_dim;
constexpr int k_idx_q_heads = 4;
constexpr int k_idx_kv_heads = 1;
constexpr int k_idx_head_dim = 128;
constexpr int k_idx_budget = 64;
constexpr int k_idx_compress = 4;
constexpr int k_experts = 8;
constexpr int k_top_k = 2;
constexpr int k_inter = 128;
constexpr int k_shared_inter = 128;
constexpr int k_vocab = 256;

void write_tiny_qwen4_gguf(const std::filesystem::path& path) {
    test::GgufWriter w;
    w.header(0, 25);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.embedding_length", k_hidden);
    w.kv_u32("qwen4exp.block_count", k_num_layers);
    w.kv_u32("qwen4exp.attention.head_count", k_q_heads);
    w.kv_u32("qwen4exp.attention.head_count_kv", k_kv_heads);
    w.kv_u32("qwen4exp.attention.key_length", k_head_dim);
    w.kv_u32("qwen4exp.expert_feed_forward_length", k_inter);
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length", k_shared_inter);
    w.kv_u32("qwen4exp.expert_count", k_experts);
    w.kv_u32("qwen4exp.expert_used_count", k_top_k);
    w.kv_u32("qwen4exp.vocab_size", k_vocab);
    w.kv_u32("qwen4exp.rope.dimension_count", k_rotary_dim);
    w.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32("qwen4exp.full_attention_interval", k_full_interval);
    w.kv_u32("qwen4exp.hyper_connection.count", k_hc_count);
    w.kv_u32("qwen4exp.hyper_connection.low_rank", k_hc_lowrank);
    w.kv_u32("qwen4exp.ssm.group_count", k_gdn_k_heads);
    w.kv_u32("qwen4exp.ssm.time_step_rank", k_gdn_v_heads);
    w.kv_u32("qwen4exp.ssm.state_size", k_gdn_head_dim);
    w.kv_u32("qwen4exp.ssm.conv_kernel", k_gdn_conv_k);
    w.kv_u32("qwen4exp.attention.indexer.head_count", k_idx_q_heads);
    w.kv_u32("qwen4exp.attention.indexer.key_length", k_idx_head_dim);
    w.kv_u32("qwen4exp.attention.indexer.top_k", k_idx_budget);
    const std::array<uint32_t, 2> compress_ratios{0u, static_cast<uint32_t>(k_idx_compress)};
    w.kv_u32_array("qwen4exp.attention.compress_ratios", compress_ratios);

    uint64_t seed = 0x5E991A4201ULL;
    w.add_det_bf16_tensor("token_embd.weight", {k_hidden, k_vocab}, seed, 0.08f);
    w.add_det_bf16_tensor("output.weight", {k_hidden, k_vocab}, seed, 0.08f);

    auto add_hc = [&](const std::string& pfx, bool with_inject) {
        w.add_det_f32_tensor(pfx + "_norm.weight", {k_hc_dim}, seed, 0.05f, 1.0f);
        w.add_det_bf16_tensor(pfx + "_up.weight", {k_hc_lowrank, k_hc_dim}, seed, 0.05f);
        w.add_det_bf16_tensor(pfx + "_down.weight", {k_hc_dim, k_hc_lowrank}, seed, 0.05f);
        if (with_inject) {
            w.add_det_bf16_tensor(pfx + "_inject.weight", {k_hc_dim, k_hc_count}, seed, 0.05f);
        }
    };

    add_hc("output_hc", false);

    for (int il = 0; il < k_num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        add_hc(gp + "hc_attn", true);
        add_hc(gp + "hc_ffn", true);

        const bool is_full = ((il + 1) % k_full_interval) == 0;
        if (is_full) {
            w.add_det_bf16_tensor(gp + "attn_q.weight", {k_hidden, k_q_heads * k_head_dim * 2}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "attn_k.weight", {k_hidden, k_kv_heads * k_head_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "attn_v.weight", {k_hidden, k_kv_heads * k_head_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "attn_output.weight", {k_q_heads * k_head_dim, k_hidden}, seed, 0.05f);
            w.add_det_f32_tensor(gp + "attn_q_norm.weight", {k_head_dim}, seed, 0.05f, 1.0f);
            w.add_det_f32_tensor(gp + "attn_k_norm.weight", {k_head_dim}, seed, 0.05f, 1.0f);
            w.add_det_bf16_tensor(gp + "indexer.q_proj.weight", {k_hidden, k_idx_q_heads * k_idx_head_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "indexer.k_proj.weight", {k_hidden, k_idx_kv_heads * k_idx_head_dim}, seed, 0.05f);
            w.add_det_f32_tensor(gp + "indexer.q_norm.weight", {k_idx_head_dim}, seed, 0.05f, 1.0f);
            w.add_det_f32_tensor(gp + "indexer.k_norm.weight", {k_idx_head_dim}, seed, 0.05f, 1.0f);
        } else {
            w.add_det_bf16_tensor(gp + "attn_qkv.weight", {k_hidden, k_gdn_qkv_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "attn_gate.weight", {k_hidden, k_gdn_val_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "ssm_beta.weight", {k_hidden, k_gdn_v_heads}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "ssm_alpha.weight", {k_hidden, k_gdn_v_heads}, seed, 0.05f);
            w.add_det_f32_tensor(gp + "ssm_conv1d.weight", {k_gdn_conv_k, k_gdn_qkv_dim}, seed, 0.05f);
            w.add_det_f32_tensor(gp + "ssm_a", {k_gdn_v_heads}, seed, 0.1f, -0.5f);
            w.add_det_f32_tensor(gp + "ssm_dt.bias", {k_gdn_v_heads}, seed, 0.05f);
            w.add_det_f32_tensor(gp + "ssm_norm.weight", {k_gdn_head_dim}, seed, 0.05f, 1.0f);
            w.add_det_bf16_tensor(gp + "ssm_out.weight", {k_gdn_val_dim, k_hidden}, seed, 0.05f);
        }

        w.add_det_bf16_tensor(gp + "ffn_gate_inp.weight", {k_hidden, k_experts}, seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_gate_up_exps.weight", {k_hidden, 2 * k_inter, k_experts}, seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_down_exps.weight", {k_inter, k_hidden, k_experts}, seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_gate_shexp.weight", {k_hidden, k_shared_inter}, seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_up_shexp.weight", {k_hidden, k_shared_inter}, seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_down_shexp.weight", {k_shared_inter, k_hidden}, seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_gate_inp_shexp.weight", {k_hidden, 1}, seed, 0.05f);
    }

    w.emit_tensors(32);
    w.write_to(path);
}

std::vector<int32_t> make_small_ids(uint64_t seed, int count) {
    std::vector<int32_t> ids(static_cast<std::size_t>(count));
    uint64_t s = seed;
    for (int32_t& id : ids) {
        s = math::splitmix64(s);
        id = static_cast<int32_t>(s % static_cast<uint64_t>(k_vocab));
    }
    return ids;
}

class AllOnesConstraint final : public TokenConstraint {
  public:
    bool is_active() const noexcept override { return true; }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        for (int i = 0; i < word_count; ++i) dst_words[i] = 0xFFFFFFFFu;
        return true;
    }

    bool try_accept(int32_t) override { return true; }
    void accept(int32_t) override { ++accepted_; }
    int checkpoint() const override { return accepted_; }
    void rollback_to(int mark) override { accepted_ = mark; }

  private:
    int accepted_ = 0;
};

Options make_tiny_options(const std::filesystem::path& model_path, bool use_cuda_graphs) {
    Options opt = make_base_options(model_path, 512, use_cuda_graphs, false);
    opt.overrides.kv = kv::Format::fp8;
    opt.overrides.prefill_chunk_tokens = 128;
    opt.tier.host_mode = tier::HostMode::disabled;
    opt.tier.min_park_tokens = 32;
    opt.tier.host_budget_bytes = std::size_t{64} << 20;
    return opt;
}

void verify_graph_and_perf_contract(const std::filesystem::path& model_path) {
    const std::vector<int32_t> prompt = make_small_ids(1101, 48);
    const Sampling greedy = greedy_sampling();

    GenOut eager;
    {
        auto engine = open_engine(make_tiny_options(model_path, false));
        eager = run_generate(*engine, prompt, 24, greedy);
    }

    GenOut graphed;
    bool decode_graph_seen = false;
    bool decode_graph_off = true;
    std::size_t note_count = 0;
    {
        perf::state().reset();
        auto engine = open_engine(make_tiny_options(model_path, true));
        graphed = run_generate(*engine, prompt, 24, greedy);
        decode_graph_seen = perf::state().decode_graph.seen;
        decode_graph_off = perf::state().decode_graph.off;
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        note_count = perf::state().notes.size();
    }

    SEPPIA_TEST_EQ(eager.tokens.size(), std::size_t{24});
    SEPPIA_TEST_EQ(graphed.tokens.size(), std::size_t{24});
    for (int32_t tok : graphed.tokens) {
        SEPPIA_TEST_CHECK(tok >= 0 && tok < k_vocab);
    }
    SEPPIA_TEST_CHECK(eager.tokens == graphed.tokens);
    SEPPIA_TEST_CHECK(decode_graph_seen && !decode_graph_off);
    SEPPIA_TEST_EQ(note_count, std::size_t{0});
}

void verify_reuse_invariance(const std::filesystem::path& model_path) {
    const std::vector<int32_t> prompt_a = make_small_ids(1201, 80);
    const std::vector<int32_t> prompt_b = make_small_ids(1202, 48);
    const std::vector<int32_t> prompt_other = make_small_ids(1203, 32);
    const std::vector<int32_t> suffix = make_small_ids(1204, 12);
    const Sampling greedy = greedy_sampling();

    Options opt = make_tiny_options(model_path, true);
    auto engine = open_engine(opt);

    const GenOut ref_a = run_generate(*engine, prompt_a, 12, greedy);
    SEPPIA_TEST_EQ(ref_a.stats.reuse, ReuseMode::none);

    std::vector<int32_t> follow_a = prompt_a;
    follow_a.insert(follow_a.end(), ref_a.tokens.begin(), ref_a.tokens.begin() + 2);
    follow_a.insert(follow_a.end(), suffix.begin(), suffix.end());

    (void)run_generate(*engine, prompt_other, 4, greedy);
    (void)run_generate(*engine, prompt_a, 0, greedy);
    const GenOut ext_out = run_generate(*engine, follow_a, 16, greedy);
    SEPPIA_TEST_EQ(ext_out.stats.reuse, ReuseMode::extend);
    SEPPIA_TEST_EQ(ext_out.stats.reused_tokens, static_cast<int>(prompt_a.size()));

    (void)run_generate(*engine, prompt_other, 4, greedy);
    const GenOut gen_a = run_generate(*engine, prompt_a, 24, greedy);
    SEPPIA_TEST_EQ(gen_a.tokens.size(), std::size_t{24});
    const GenOut ckpt_out = run_generate(*engine, follow_a, 16, greedy);
    SEPPIA_TEST_EQ(ckpt_out.stats.reuse, ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(ckpt_out.stats.reused_tokens, static_cast<int>(prompt_a.size()));
    SEPPIA_TEST_CHECK(ckpt_out.tokens == ext_out.tokens);
    engine.reset();

    GenOut none_out;
    {
        auto fresh = open_engine(opt);
        none_out = run_generate(*fresh, follow_a, 16, greedy);
        SEPPIA_TEST_EQ(none_out.stats.reuse, ReuseMode::none);
    }
    SEPPIA_TEST_CHECK(none_out.tokens == ext_out.tokens);
    SEPPIA_TEST_CHECK(none_out.tokens == ckpt_out.tokens);

    opt.tier.host_mode = tier::HostMode::fixed_bytes;
    auto park_engine = open_engine(opt);
    const GenOut pa = run_generate(*park_engine, prompt_a, 24, greedy);
    SEPPIA_TEST_CHECK(std::equal(ref_a.tokens.begin(), ref_a.tokens.end(), pa.tokens.begin()));
    (void)run_generate(*park_engine, prompt_b, 6, greedy);
    const GenOut park_exact = run_generate(*park_engine, prompt_a, 12, greedy);
    SEPPIA_TEST_EQ(park_exact.stats.reuse, ReuseMode::parked);
    SEPPIA_TEST_EQ(park_exact.stats.reused_tokens, static_cast<int>(prompt_a.size()));
    SEPPIA_TEST_CHECK(park_exact.tokens == ref_a.tokens);

    (void)run_generate(*park_engine, prompt_b, 6, greedy);
    const GenOut park_out = run_generate(*park_engine, follow_a, 16, greedy);
    SEPPIA_TEST_EQ(park_out.stats.reuse, ReuseMode::parked);
    SEPPIA_TEST_EQ(park_out.stats.reused_tokens, static_cast<int>(prompt_a.size()));
    SEPPIA_TEST_CHECK(park_out.tokens == none_out.tokens);
}

void verify_suffix_and_constraint_parity(const std::filesystem::path& model_path) {
    const Sampling greedy = greedy_sampling();
    std::vector<int32_t> rep_prompt = make_small_ids(1301, 24);
    const std::vector<int32_t> block = make_small_ids(1302, 24);
    for (int r = 0; r < 3; ++r) {
        rep_prompt.insert(rep_prompt.end(), block.begin(), block.end());
    }
    rep_prompt.insert(rep_prompt.end(), block.begin(), block.begin() + 8);

    std::vector<int32_t> turn2 = rep_prompt;
    turn2.push_back(17);

    GenOut plain1, plain2, constrained;
    {
        auto plain_engine = open_engine(make_tiny_options(model_path, true));
        plain1 = run_generate(*plain_engine, rep_prompt, 32, greedy);
        plain2 = run_generate(*plain_engine, turn2, 16, greedy);

        Sampling constrained_sp = greedy;
        constrained_sp.constraint = std::make_shared<AllOnesConstraint>();
        constrained = run_generate(*plain_engine, rep_prompt, 32, constrained_sp);
    }
    SEPPIA_TEST_CHECK(constrained.tokens == plain1.tokens);

    Options suf_opt = make_tiny_options(model_path, true);
    suf_opt.overrides.drafter = draft::Kind::suffix;
    perf::state().reset();
    auto suf_engine = open_engine(suf_opt);
    const GenOut suf1 = run_generate(*suf_engine, rep_prompt, 32, greedy);
    SEPPIA_TEST_EQ(suf1.tokens.size(), std::size_t{32});
    SEPPIA_TEST_CHECK(suf1.stats.spec_rounds > 0);
    SEPPIA_TEST_CHECK(suf1.tokens == plain1.tokens);
    SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);

    const GenOut suf2 = run_generate(*suf_engine, turn2, 16, greedy);
    SEPPIA_TEST_EQ(suf2.tokens.size(), std::size_t{16});
    SEPPIA_TEST_CHECK(suf2.stats.reuse == ReuseMode::checkpoint ||
                      suf2.stats.reuse == ReuseMode::extend);
    SEPPIA_TEST_CHECK(suf2.tokens == plain2.tokens);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;

    return seppia::test::run("model_contract", [] {
        test::TempDir tmp("seppia_tiny_qwen4_contract");
        const std::filesystem::path gguf_path = tmp.child("tiny_qwen4.gguf");
        write_tiny_qwen4_gguf(gguf_path);

        const models::DetectedModel det = models::detect_model(gguf_path);
        SEPPIA_TEST_CHECK(det.family == models::ArchFamily::qwen4);
        SEPPIA_TEST_EQ(det.config.num_layers, k_num_layers);
        SEPPIA_TEST_EQ(det.config.vocab_size, k_vocab);

        verify_graph_and_perf_contract(gguf_path);
        verify_reuse_invariance(gguf_path);
        verify_suffix_and_constraint_parity(gguf_path);

        std::printf("PASS model_contract: qwen4 synthetic 2L (graph+spec_graph+reuse+park+suffix+constraint)\n");
    });
}
