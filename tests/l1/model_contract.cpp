#include "l1_common.h"

#include "core/perf.h"
#include "gguf_writer.h"
#include "kernels/common/quant_blocks.cuh"
#include "models/common/registry.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

constexpr uint32_t k_ggml_f16 = 1u;
constexpr uint32_t k_ggml_q8_0 = 8u;
constexpr uint32_t k_ggml_q4_k = 12u;
constexpr uint32_t k_ggml_q6_k = 14u;

enum class ExpertLayoutMode : uint8_t {
    merged_bf16 = 0,
    mixed_quant = 1,
    mixed_float_quant = 2,
};

void fill_det_u8(std::span<uint8_t> dst, uint64_t& seed) {
    for (uint8_t& b : dst) {
        seed = math::splitmix64(seed);
        b = static_cast<uint8_t>(seed & 0xFFu);
    }
}

template <class BlockT, int k_qk, class FillFn>
std::vector<std::byte> make_det_blocks(int rows, int cols, FillFn&& fill) {
    const std::size_t blocks =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / k_qk);
    std::vector<std::byte> out(blocks * sizeof(BlockT));
    for (std::size_t b = 0; b < blocks; ++b) {
        BlockT blk{};
        fill(blk);
        std::memcpy(out.data() + b * sizeof(blk), &blk, sizeof(blk));
    }
    return out;
}

std::vector<std::byte> make_det_q4k(int rows, int cols, uint64_t& seed) {
    return make_det_blocks<kernels::BlockQ4_K, 256>(rows, cols, [&](kernels::BlockQ4_K& blk) {
        blk.d = f32_to_f16(0.006f + 0.003f * std::abs(test::GgufWriter::det_unit_f32(seed)));
        blk.dmin = f32_to_f16(0.004f + 0.002f * std::abs(test::GgufWriter::det_unit_f32(seed)));
        fill_det_u8(blk.scales, seed);
        fill_det_u8(blk.qs, seed);
    });
}

std::vector<std::byte> make_det_q6k(int rows, int cols, uint64_t& seed) {
    return make_det_blocks<kernels::BlockQ6_K, 256>(rows, cols, [&](kernels::BlockQ6_K& blk) {
        blk.d = f32_to_f16(0.002f + 0.001f * std::abs(test::GgufWriter::det_unit_f32(seed)));
        fill_det_u8(blk.ql, seed);
        fill_det_u8(blk.qh, seed);
        for (int8_t& s : blk.scales) {
            seed = math::splitmix64(seed);
            s = static_cast<int8_t>(static_cast<int>(seed % 31u) - 15);
        }
    });
}

std::vector<std::byte> make_det_q8_0(int rows, int cols, uint64_t& seed) {
    return make_det_blocks<kernels::BlockQ8_0, 32>(rows, cols, [&](kernels::BlockQ8_0& blk) {
        blk.d = f32_to_f16(0.0005f + 0.0003f * std::abs(test::GgufWriter::det_unit_f32(seed)));
        for (int8_t& q : blk.qs) {
            seed = math::splitmix64(seed);
            q = static_cast<int8_t>(static_cast<int>(seed % 255u) - 127);
        }
    });
}

std::vector<std::byte> make_det_f16(int rows, int cols, uint64_t& seed) {
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    std::vector<uint16_t> vals(elems);
    for (uint16_t& v : vals) v = f32_to_f16(test::GgufWriter::det_unit_f32(seed) * 0.05f);
    std::vector<std::byte> out(elems * sizeof(uint16_t));
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

void write_tiny_qwen4_gguf(const std::filesystem::path& path,
                           ExpertLayoutMode mode = ExpertLayoutMode::merged_bf16) {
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
        if (mode == ExpertLayoutMode::merged_bf16) {
            w.add_det_bf16_tensor(gp + "ffn_gate_up_exps.weight", {k_hidden, 2 * k_inter, k_experts},
                                  seed, 0.05f);
        } else {
            const std::array<uint64_t, 3> exp_ne{k_hidden, k_inter, k_experts};
            const int total_rows = k_inter * k_experts;
            if (mode == ExpertLayoutMode::mixed_quant) {
                w.add_tensor(gp + "ffn_gate_exps.weight", exp_ne, k_ggml_q4_k,
                             make_det_q4k(total_rows, k_hidden, seed));
                w.add_tensor(gp + "ffn_up_exps.weight", exp_ne,
                             il == 0 ? k_ggml_q6_k : k_ggml_q8_0,
                             il == 0 ? make_det_q6k(total_rows, k_hidden, seed)
                                     : make_det_q8_0(total_rows, k_hidden, seed));
            } else if (il == 0) {
                w.add_det_f32_tensor(gp + "ffn_gate_exps.weight", {k_hidden, k_inter, k_experts},
                                     seed, 0.05f);
                w.add_tensor(gp + "ffn_up_exps.weight", exp_ne, k_ggml_q8_0,
                             make_det_q8_0(total_rows, k_hidden, seed));
            } else {
                w.add_tensor(gp + "ffn_gate_exps.weight", exp_ne, k_ggml_f16,
                             make_det_f16(total_rows, k_hidden, seed));
                w.add_det_bf16_tensor(gp + "ffn_up_exps.weight", {k_hidden, k_inter, k_experts},
                                      seed, 0.05f);
            }
        }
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

void verify_mixed_gate_up_experts(const std::filesystem::path& model_path) {
    verify_graph_and_perf_contract(model_path);

    const std::vector<int32_t> prompt = make_small_ids(1401, 48);
    const Sampling greedy = greedy_sampling();

    GenOut gpu_out;
    {
        auto engine = open_engine(make_tiny_options(model_path, true));
        gpu_out = run_generate(*engine, prompt, 24, greedy);
    }

    GenOut host_out;
    {
        Options host_opt = make_tiny_options(model_path, true);
        host_opt.moe_host_bytes = std::size_t{64} << 20;
        auto engine = open_engine(host_opt);
        host_out = run_generate(*engine, prompt, 24, greedy);
    }

    SEPPIA_TEST_EQ(gpu_out.tokens.size(), std::size_t{24});
    SEPPIA_TEST_EQ(host_out.tokens.size(), std::size_t{24});
    SEPPIA_TEST_CHECK(host_out.tokens == gpu_out.tokens);
}

struct StShardWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::size_t begin = 0;
        std::size_t end = 0;
    };
    std::vector<Entry> entries;
    std::vector<std::byte> payload;

    void add(const std::string& name, const std::string& dtype, std::vector<int64_t> shape,
             const void* data, std::size_t bytes) {
        const std::size_t begin = payload.size();
        payload.resize(begin + bytes);
        if (bytes > 0) std::memcpy(payload.data() + begin, data, bytes);
        entries.push_back(Entry{name, dtype, std::move(shape), begin, begin + bytes});
    }

    void add_bf16(const std::string& name, std::vector<int64_t> shape, uint64_t& seed,
                  float scale = 0.05f, float offset = 0.0f) {
        std::size_t elems = 1;
        for (int64_t d : shape) elems *= static_cast<std::size_t>(d);
        std::vector<uint16_t> vals(elems);
        for (uint16_t& v : vals) {
            v = f32_to_bf16(test::GgufWriter::det_unit_f32(seed) * scale + offset);
        }
        add(name, "BF16", std::move(shape), vals.data(), vals.size() * sizeof(uint16_t));
    }

    void add_f32(const std::string& name, std::vector<int64_t> shape, uint64_t& seed,
                 float scale = 0.05f, float offset = 0.0f) {
        std::size_t elems = 1;
        for (int64_t d : shape) elems *= static_cast<std::size_t>(d);
        std::vector<float> vals(elems);
        for (float& v : vals) v = test::GgufWriter::det_unit_f32(seed) * scale + offset;
        add(name, "F32", std::move(shape), vals.data(), vals.size() * sizeof(float));
    }

    void add_fp8_block(const std::string& base, int rows, int cols, uint64_t& seed) {
        const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        std::vector<uint8_t> codes(elems);
        for (uint8_t& c : codes) {
            seed = math::splitmix64(seed);
            uint8_t b = static_cast<uint8_t>(seed & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;
            c = b;
        }
        add(base + ".weight", "F8_E4M3", {rows, cols}, codes.data(), codes.size());
        const int rb = rows / 128;
        const int cb = cols / 128;
        std::vector<float> sc(static_cast<std::size_t>(rb) * static_cast<std::size_t>(cb));
        for (float& s : sc) {
            s = 0.002f + 0.001f * std::abs(test::GgufWriter::det_unit_f32(seed));
        }
        add(base + ".weight_scale_inv", "F32", {rb, cb}, sc.data(), sc.size() * sizeof(float));
    }

    void write_to(const std::filesystem::path& path) const {
        std::string hdr = "{";
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const Entry& e = entries[i];
            if (i > 0) hdr += ",";
            hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (std::size_t j = 0; j < e.shape.size(); ++j) {
                if (j > 0) hdr += ",";
                hdr += std::to_string(e.shape[j]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(e.begin) + "," +
                   std::to_string(e.end) + "]}";
        }
        hdr += "}";
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        std::ofstream out(path, std::ios::binary);
        SEPPIA_TEST_CHECK(out.good());
        out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
        SEPPIA_TEST_CHECK(out.good());
    }
};

void write_tiny_qwen4_fp8_safetensors(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    constexpr int k_ple_ngram = 3;
    constexpr int k_ple_per_ngram = 2;
    constexpr int k_ple_heads = (k_ple_ngram - 1) * k_ple_per_ngram;
    constexpr int k_ple_hd = 64;
    constexpr int k_ple_embed = k_ple_heads * k_ple_hd;
    constexpr int k_ple_vocab_base = 16;
    constexpr int k_ple_rows = 128;

    {
        std::ofstream cfg(dir / "config.json");
        SEPPIA_TEST_CHECK(cfg.good());
        cfg << "{\n"
               "  \"model_type\": \"qwen4_moe\",\n"
               "  \"architectures\": [\"Qwen4MoeForConditionalGeneration\"],\n"
               "  \"text_config\": {\n"
               "    \"model_type\": \"qwen4_moe_text\",\n"
               "    \"hidden_size\": " << k_hidden << ",\n"
               "    \"num_hidden_layers\": " << k_num_layers << ",\n"
               "    \"num_attention_heads\": " << k_q_heads << ",\n"
               "    \"num_key_value_heads\": " << k_kv_heads << ",\n"
               "    \"head_dim\": " << k_head_dim << ",\n"
               "    \"vocab_size\": " << k_vocab << ",\n"
               "    \"rms_norm_eps\": 1e-6,\n"
               "    \"rope_theta\": 10000000.0,\n"
               "    \"partial_rotary_factor\": 0.25,\n"
               "    \"full_attention_interval\": " << k_full_interval << ",\n"
               "    \"hc_count\": " << k_hc_count << ",\n"
               "    \"hc_lowrank\": " << k_hc_lowrank << ",\n"
               "    \"linear_num_key_heads\": " << k_gdn_k_heads << ",\n"
               "    \"linear_num_value_heads\": " << k_gdn_v_heads << ",\n"
               "    \"linear_key_head_dim\": " << k_gdn_head_dim << ",\n"
               "    \"linear_conv_kernel_dim\": " << k_gdn_conv_k << ",\n"
               "    \"indexer_n_heads\": " << k_idx_q_heads << ",\n"
               "    \"indexer_kv_heads\": " << k_idx_kv_heads << ",\n"
               "    \"indexer_head_dim\": " << k_idx_head_dim << ",\n"
               "    \"indexer_budget\": " << k_idx_budget << ",\n"
               "    \"indexer_compress_ratio\": " << k_idx_compress << ",\n"
               "    \"num_experts\": " << k_experts << ",\n"
               "    \"num_experts_per_tok\": " << k_top_k << ",\n"
               "    \"moe_intermediate_size\": " << k_inter << ",\n"
               "    \"shared_expert_intermediate_size\": " << k_shared_inter << ",\n"
               "    \"ple_layer_ids\": [2],\n"
               "    \"ple_embed_dim\": " << k_ple_embed << ",\n"
               "    \"ngram_size\": " << k_ple_ngram << ",\n"
               "    \"heads_per_ngram\": " << k_ple_per_ngram << ",\n"
               "    \"ple_conv_kernel_size\": 4,\n"
               "    \"ngram_vocab_size_base\": " << k_ple_vocab_base << ",\n"
               "    \"make_ngram_vocab_size_divisible_by\": 64,\n"
               "    \"eos_token_id\": 2,\n"
               "    \"tie_word_embeddings\": false\n"
               "  }\n"
               "}\n";
    }

    uint64_t seed = 0x5E991AF801ULL;
    StShardWriter s1;
    StShardWriter s2;
    const std::string hp = "model.language_model.";
    s1.add_bf16(hp + "embed_tokens.weight", {k_vocab, k_hidden}, seed, 0.08f);
    s1.add_bf16("lm_head.weight", {k_vocab, k_hidden}, seed, 0.08f);

    auto add_hc = [&](const std::string& pfx, bool with_inject) {
        s1.add_bf16(pfx + "hc_norm.weight", {k_hc_dim}, seed, 0.02f, 0.0f);
        s1.add_bf16(pfx + "input_mix_weight_up.weight", {k_hc_dim, k_hc_lowrank}, seed, 0.05f);
        s1.add_bf16(pfx + "input_mix_weight_down.weight", {k_hc_lowrank, k_hc_dim}, seed, 0.05f);
        if (with_inject) {
            s1.add_bf16(pfx + "block_inject_weight.weight", {k_hc_count, k_hc_dim}, seed, 0.05f);
        }
    };
    add_hc(hp + "hyper_connection_mixer.", false);

    for (int il = 0; il < k_num_layers; ++il) {
        const std::string lp = hp + "layers." + std::to_string(il) + ".";
        add_hc(lp + "attn_hyper_connection.", true);
        add_hc(lp + "mlp_hyper_connection.", true);
        if (il == 0) {
            const std::string gdn = lp + "linear_attn.";
            s1.add_bf16(gdn + "in_proj_qkv.weight", {k_gdn_qkv_dim, k_hidden}, seed, 0.05f);
            s1.add_bf16(gdn + "in_proj_z.weight", {k_gdn_val_dim, k_hidden}, seed, 0.05f);
            s1.add_bf16(gdn + "in_proj_b.weight", {k_gdn_v_heads, k_hidden}, seed, 0.05f);
            s1.add_bf16(gdn + "in_proj_a.weight", {k_gdn_v_heads, k_hidden}, seed, 0.05f);
            s1.add_bf16(gdn + "conv1d.weight", {k_gdn_qkv_dim, 1, k_gdn_conv_k}, seed, 0.05f);
            s1.add_f32(gdn + "A_log", {k_gdn_v_heads}, seed, 0.2f, -1.0f);
            s1.add_bf16(gdn + "dt_bias", {k_gdn_v_heads}, seed, 0.1f, 0.0f);
            s1.add_bf16(gdn + "norm.weight", {k_gdn_head_dim}, seed, 0.05f, 1.0f);
            s1.add_bf16(gdn + "out_proj.weight", {k_hidden, k_gdn_val_dim}, seed, 0.05f);
        } else {
            const std::string sa = lp + "self_attn.";
            s1.add_bf16(sa + "q_proj.weight", {k_q_heads * k_head_dim * 2, k_hidden}, seed, 0.05f);
            s1.add_bf16(sa + "k_proj.weight", {k_kv_heads * k_head_dim, k_hidden}, seed, 0.05f);
            s1.add_bf16(sa + "v_proj.weight", {k_kv_heads * k_head_dim, k_hidden}, seed, 0.05f);
            s1.add_bf16(sa + "o_proj.weight", {k_hidden, k_q_heads * k_head_dim}, seed, 0.05f);
            s1.add_bf16(sa + "q_norm.weight", {k_head_dim}, seed, 0.02f, 0.0f);
            s1.add_bf16(sa + "k_norm.weight", {k_head_dim}, seed, 0.02f, 0.0f);
            s1.add_bf16(sa + "indexer.index_qk_proj.weight",
                        {(k_idx_q_heads + k_idx_kv_heads) * k_idx_head_dim, k_hidden}, seed, 0.05f);
            s1.add_bf16(sa + "indexer.q_layernorm.weight", {k_idx_head_dim}, seed, 0.02f, 0.0f);
            s1.add_bf16(sa + "indexer.k_layernorm.weight", {k_idx_head_dim}, seed, 0.02f, 0.0f);

            const std::string ple = lp + "ple.";
            s1.add_bf16(ple + "key_proj.weight", {k_hc_dim, k_ple_embed}, seed, 0.05f);
            s1.add_bf16(ple + "value_proj.weight", {k_hidden, k_ple_embed}, seed, 0.05f);
            s1.add_bf16(ple + "norm_key.weight", {k_hc_dim}, seed, 0.02f, 0.0f);
            s1.add_bf16(ple + "norm_query.weight", {k_hc_dim}, seed, 0.02f, 0.0f);
            s1.add_bf16(ple + "norm_conv.weight", {k_hc_dim}, seed, 0.02f, 0.0f);
            s1.add_bf16(ple + "conv1d.weight", {k_hc_dim, 1, 4}, seed, 0.05f);

            const std::string pe = ple + "ple_embedding.";
            const std::array<int64_t, k_ple_ngram> mults{1000003, 1000033, 1000037};
            const std::array<int64_t, k_ple_heads> vocs{17, 19, 23, 29};
            const std::array<int64_t, k_ple_heads> offs{0, 17, 36, 59};
            s1.add(pe + "layer_multipliers", "I64", {k_ple_ngram}, mults.data(),
                   mults.size() * sizeof(int64_t));
            s1.add(pe + "ngram_heads_vocab_sizes", "I64", {k_ple_heads}, vocs.data(),
                   vocs.size() * sizeof(int64_t));
            s1.add(pe + "ngram_heads_offsets", "I64", {k_ple_heads}, offs.data(),
                   offs.size() * sizeof(int64_t));
            const uint16_t ple_sc = 0x3ba8u;
            s1.add(pe + "ngram_embedding.weight_scale", "BF16", {1}, &ple_sc, sizeof(ple_sc));
            std::vector<uint8_t> sh0(static_cast<std::size_t>(k_ple_rows / 2) * k_ple_hd);
            std::vector<uint8_t> sh1(static_cast<std::size_t>(k_ple_rows / 2) * k_ple_hd);
            for (uint8_t& c : sh0) {
                seed = math::splitmix64(seed);
                c = static_cast<uint8_t>(seed & 0x7Eu);
            }
            for (uint8_t& c : sh1) {
                seed = math::splitmix64(seed);
                c = static_cast<uint8_t>(seed & 0x7Eu);
            }
            s1.add(pe + "ngram_embedding.shard_0.weight", "F8_E4M3", {k_ple_rows / 2, k_ple_hd},
                   sh0.data(), sh0.size());
            s2.add(pe + "ngram_embedding.shard_1.weight", "F8_E4M3", {k_ple_rows / 2, k_ple_hd},
                   sh1.data(), sh1.size());
        }

        const std::string mp = lp + "mlp.";
        s1.add_bf16(mp + "gate.weight", {k_experts, k_hidden}, seed, 0.05f);
        for (int e = 0; e < k_experts; ++e) {
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            s1.add_fp8_block(ep + "gate_proj", k_inter, k_hidden, seed);
            s1.add_fp8_block(ep + "up_proj", k_inter, k_hidden, seed);
            s1.add_fp8_block(ep + "down_proj", k_hidden, k_inter, seed);
        }
        s1.add_bf16(mp + "shared_expert.gate_proj.weight", {k_shared_inter, k_hidden}, seed, 0.05f);
        s1.add_bf16(mp + "shared_expert.up_proj.weight", {k_shared_inter, k_hidden}, seed, 0.05f);
        s1.add_bf16(mp + "shared_expert.down_proj.weight", {k_hidden, k_shared_inter}, seed, 0.05f);
        s1.add_bf16(mp + "shared_expert_gate.weight", {1, k_hidden}, seed, 0.05f);
    }

    s1.write_to(dir / "model-00001-of-00002.safetensors");
    s2.write_to(dir / "model-00002-of-00002.safetensors");
    {
        std::string idx = "{\"weight_map\":{";
        bool first = true;
        auto emit = [&](const StShardWriter& sh, const char* fname) {
            for (const auto& e : sh.entries) {
                if (!first) idx += ",";
                first = false;
                idx += "\"" + e.name + "\":\"" + fname + "\"";
            }
        };
        emit(s1, "model-00001-of-00002.safetensors");
        emit(s2, "model-00002-of-00002.safetensors");
        idx += "}}";
        std::ofstream out(dir / "model.safetensors.index.json", std::ios::binary);
        SEPPIA_TEST_CHECK(out.good());
        out.write(idx.data(), static_cast<std::streamsize>(idx.size()));
    }
}

void verify_fp8_safetensors_contract(const std::filesystem::path& model_dir) {
    const models::DetectedModel det = models::detect_model(model_dir);
    SEPPIA_TEST_CHECK(det.family == models::ArchFamily::qwen4);
    SEPPIA_TEST_EQ(det.config.num_layers, k_num_layers);
    SEPPIA_TEST_EQ(det.config.ple_layer_idx, 1);

    const std::vector<int32_t> prompt = make_small_ids(1501, 48);
    const Sampling greedy = greedy_sampling();

    auto make_fp8_opt = [&](bool graphs, weights::DenseFormat dense_fmt, std::size_t moe_host = 0) {
        Options opt = make_tiny_options(model_dir, graphs);
        opt.overrides.dense = dense_fmt;
        opt.moe_host_bytes = moe_host;
        return opt;
    };

    GenOut bf16_eager, bf16_graph, bf16_host;
    {
        auto engine = open_engine(make_fp8_opt(false, weights::DenseFormat::bf16));
        bf16_eager = run_generate(*engine, prompt, 24, greedy);
    }
    {
        perf::state().reset();
        auto engine = open_engine(make_fp8_opt(true, weights::DenseFormat::bf16));
        bf16_graph = run_generate(*engine, prompt, 24, greedy);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        SEPPIA_TEST_EQ(perf::state().notes.size(), std::size_t{0});
        SEPPIA_TEST_EQ(perf::state().engine_notes.size(), std::size_t{0});
    }
    {
        auto engine = open_engine(make_fp8_opt(true, weights::DenseFormat::bf16, std::size_t{64} << 20));
        bf16_host = run_generate(*engine, prompt, 24, greedy);
    }
    SEPPIA_TEST_EQ(bf16_graph.tokens.size(), std::size_t{24});
    SEPPIA_TEST_CHECK(bf16_eager.tokens == bf16_graph.tokens);
    SEPPIA_TEST_CHECK(bf16_host.tokens == bf16_graph.tokens);

    {
        perf::state().reset();
        auto engine = open_engine(make_fp8_opt(true, weights::DenseFormat::fp8));
        const GenOut fp8_graph = run_generate(*engine, prompt, 24, greedy);
        SEPPIA_TEST_EQ(fp8_graph.tokens.size(), std::size_t{24});
        for (int32_t tok : fp8_graph.tokens) {
            SEPPIA_TEST_CHECK(tok >= 0 && tok < k_vocab);
        }
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        SEPPIA_TEST_EQ(perf::state().notes.size(), std::size_t{0});
        SEPPIA_TEST_EQ(perf::state().engine_notes.size(), std::size_t{0});
    }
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

        const std::filesystem::path mixed_quant_path = tmp.child("tiny_qwen4_mixed_quant.gguf");
        write_tiny_qwen4_gguf(mixed_quant_path, ExpertLayoutMode::mixed_quant);
        verify_mixed_gate_up_experts(mixed_quant_path);

        const std::filesystem::path mixed_float_path = tmp.child("tiny_qwen4_mixed_float.gguf");
        write_tiny_qwen4_gguf(mixed_float_path, ExpertLayoutMode::mixed_float_quant);
        verify_mixed_gate_up_experts(mixed_float_path);

        const std::filesystem::path fp8_dir = tmp.child("tiny_qwen4_fp8");
        write_tiny_qwen4_fp8_safetensors(fp8_dir);
        verify_fp8_safetensors_contract(fp8_dir);

        std::printf(
            "PASS model_contract: qwen4 synthetic 2L "
            "(graph+spec_graph+reuse+park+suffix+constraint+mixed_gate_up+fp8_safetensors)\n");
    });
}
