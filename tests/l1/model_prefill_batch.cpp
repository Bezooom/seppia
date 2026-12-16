#include "l1_common.h"

#include "core/perf.h"
#include "gguf_writer.h"
#include "kernels/common/quant_blocks.cuh"
#include "models/common/registry.h"
#include "models/qwen4/qwen4.h"
#include "seppia/gpu.h"
#include "seppia/weights_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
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
constexpr int k_ple_ngram = 3;
constexpr int k_ple_heads_per_ngram = 2;
constexpr int k_ple_n_heads = (k_ple_ngram - 1) * k_ple_heads_per_ngram;
constexpr int k_ple_head_dim = 32;
constexpr int k_ple_embed_dim = k_ple_n_heads * k_ple_head_dim;
constexpr int k_ple_conv_k = 4;
constexpr int k_ple_total_rows = 127 + 131 + 137 + 139;
constexpr int k_page_tokens = 16;
constexpr float k_bf16_ulp_tol = 4e-3f;

void write_synthetic_qwen4_gguf(const std::filesystem::path& path, bool include_ple,
                                bool include_mtp) {
    test::GgufWriter w;
    const uint64_t kv_count = 25u + (include_ple ? 10u : 0u);
    w.header(0, kv_count);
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

    if (include_ple) {
        const std::array<uint32_t, 1> ple_layers{0u};
        const std::array<uint32_t, 3> ple_mults{1315423911u, 2654435761u, 1000003u};
        const std::array<uint32_t, 4> ple_offs{0u, 127u, 258u, 395u};
        const std::array<uint32_t, 4> ple_vocs{127u, 131u, 137u, 139u};
        w.kv_u32_array("qwen4exp.ple.layers", ple_layers);
        w.kv_u32("qwen4exp.ple.ngram_size", k_ple_ngram);
        w.kv_u32("qwen4exp.ple.heads_per_ngram", k_ple_heads_per_ngram);
        w.kv_u32("qwen4exp.ple.conv_kernel", k_ple_conv_k);
        w.kv_u32("qwen4exp.ple.eos_token_id", 255u);
        w.kv_u32("qwen4exp.ple.image_token_id", 254u);
        w.kv_u32("qwen4exp.embedding_length_per_layer_input", k_ple_head_dim);
        w.kv_u32_array("qwen4exp.ple.layer_multipliers", ple_mults);
        w.kv_u32_array("qwen4exp.ple.head_offsets", ple_offs);
        w.kv_u32_array("qwen4exp.ple.head_vocab_sizes", ple_vocs);
    }

    uint64_t seed = 0x5E991A7701ULL;
    w.add_det_bf16_tensor("token_embd.weight", {k_hidden, k_vocab}, seed, 0.08f);
    w.add_det_bf16_tensor("output.weight", {k_hidden, k_vocab}, seed, 0.08f);
    if (include_ple) {
        constexpr uint32_t k_ggml_q8_0 = 8u;
        const std::size_t n_blocks =
            static_cast<std::size_t>(k_ple_total_rows) * static_cast<std::size_t>(k_ple_head_dim / 32);
        std::vector<std::byte> ple_q8(n_blocks * sizeof(kernels::BlockQ8_0));
        for (std::size_t b = 0; b < n_blocks; ++b) {
            kernels::BlockQ8_0 blk{};
            blk.d = f32_to_f16(0.001f + 0.0005f * std::abs(test::GgufWriter::det_unit_f32(seed)));
            for (int8_t& q : blk.qs) {
                seed = math::splitmix64(seed);
                q = static_cast<int8_t>(static_cast<int>(seed % 255u) - 127);
            }
            std::memcpy(ple_q8.data() + b * sizeof(blk), &blk, sizeof(blk));
        }
        const std::array<uint64_t, 2> ple_ne{static_cast<uint64_t>(k_ple_head_dim),
                                             static_cast<uint64_t>(k_ple_total_rows)};
        w.add_tensor("per_layer_token_embd.weight", ple_ne, k_ggml_q8_0, ple_q8);
    }

    auto add_hc = [&](const std::string& pfx, bool with_inject) {
        w.add_det_f32_tensor(pfx + "_norm.weight", {k_hc_dim}, seed, 0.05f, 1.0f);
        w.add_det_bf16_tensor(pfx + "_up.weight", {k_hc_lowrank, k_hc_dim}, seed, 0.05f);
        w.add_det_bf16_tensor(pfx + "_down.weight", {k_hc_dim, k_hc_lowrank}, seed, 0.05f);
        if (with_inject) {
            w.add_det_bf16_tensor(pfx + "_inject.weight", {k_hc_dim, k_hc_count}, seed, 0.05f);
        }
    };

    auto add_moe = [&](const std::string& gp) {
        w.add_det_bf16_tensor(gp + "ffn_gate_inp.weight", {k_hidden, k_experts}, seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_gate_up_exps.weight", {k_hidden, 2 * k_inter, k_experts},
                              seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_down_exps.weight", {k_inter, k_hidden, k_experts}, seed,
                              0.05f);
        w.add_det_bf16_tensor(gp + "ffn_gate_shexp.weight", {k_hidden, k_shared_inter}, seed,
                              0.05f);
        w.add_det_bf16_tensor(gp + "ffn_up_shexp.weight", {k_hidden, k_shared_inter}, seed, 0.05f);
        w.add_det_bf16_tensor(gp + "ffn_down_shexp.weight", {k_shared_inter, k_hidden}, seed,
                              0.05f);
        w.add_det_bf16_tensor(gp + "ffn_gate_inp_shexp.weight", {k_hidden, 1}, seed, 0.05f);
    };

    add_hc("output_hc", false);

    for (int il = 0; il < k_num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        add_hc(gp + "hc_attn", true);
        add_hc(gp + "hc_ffn", true);

        if (include_ple && il == 0) {
            w.add_det_bf16_tensor(gp + "ple_key.weight", {k_ple_embed_dim, k_hc_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "ple_value.weight", {k_ple_embed_dim, k_hidden}, seed,
                                  0.05f);
            w.add_det_f32_tensor(gp + "ple_norm_key.weight", {k_hc_dim}, seed, 0.05f, 1.0f);
            w.add_det_f32_tensor(gp + "ple_norm_query.weight", {k_hc_dim}, seed, 0.05f, 1.0f);
            w.add_det_f32_tensor(gp + "ple_norm_conv.weight", {k_hc_dim}, seed, 0.05f, 1.0f);
            w.add_det_f32_tensor(gp + "ple_conv1d.weight", {k_ple_conv_k, k_hc_dim}, seed, 0.05f);
        }

        const bool is_full = ((il + 1) % k_full_interval) == 0;
        if (is_full) {
            w.add_det_bf16_tensor(gp + "attn_q.weight", {k_hidden, k_q_heads * k_head_dim * 2},
                                  seed, 0.05f);
            w.add_det_bf16_tensor(gp + "attn_k.weight", {k_hidden, k_kv_heads * k_head_dim}, seed,
                                  0.05f);
            w.add_det_bf16_tensor(gp + "attn_v.weight", {k_hidden, k_kv_heads * k_head_dim}, seed,
                                  0.05f);
            w.add_det_bf16_tensor(gp + "attn_output.weight", {k_q_heads * k_head_dim, k_hidden},
                                  seed, 0.05f);
            w.add_det_f32_tensor(gp + "attn_q_norm.weight", {k_head_dim}, seed, 0.05f, 1.0f);
            w.add_det_f32_tensor(gp + "attn_k_norm.weight", {k_head_dim}, seed, 0.05f, 1.0f);
            w.add_det_bf16_tensor(gp + "indexer.q_proj.weight",
                                  {k_hidden, k_idx_q_heads * k_idx_head_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "indexer.k_proj.weight",
                                  {k_hidden, k_idx_kv_heads * k_idx_head_dim}, seed, 0.05f);
            w.add_det_f32_tensor(gp + "indexer.q_norm.weight", {k_idx_head_dim}, seed, 0.05f, 1.0f);
            w.add_det_f32_tensor(gp + "indexer.k_norm.weight", {k_idx_head_dim}, seed, 0.05f, 1.0f);
        } else {
            w.add_det_bf16_tensor(gp + "attn_qkv.weight", {k_hidden, k_gdn_qkv_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "attn_gate.weight", {k_hidden, k_gdn_val_dim}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "ssm_beta.weight", {k_hidden, k_gdn_v_heads}, seed, 0.05f);
            w.add_det_bf16_tensor(gp + "ssm_alpha.weight", {k_hidden, k_gdn_v_heads}, seed, 0.05f);
            w.add_det_f32_tensor(gp + "ssm_conv1d.weight", {k_gdn_conv_k, k_gdn_qkv_dim}, seed,
                                 0.05f);
            w.add_det_f32_tensor(gp + "ssm_a", {k_gdn_v_heads}, seed, 0.1f, -0.5f);
            w.add_det_f32_tensor(gp + "ssm_dt.bias", {k_gdn_v_heads}, seed, 0.05f);
            w.add_det_f32_tensor(gp + "ssm_norm.weight", {k_gdn_head_dim}, seed, 0.05f, 1.0f);
            w.add_det_bf16_tensor(gp + "ssm_out.weight", {k_gdn_val_dim, k_hidden}, seed, 0.05f);
        }

        add_moe(gp);
    }

    if (include_mtp) {
        const std::string mp = "blk." + std::to_string(k_num_layers) + ".";
        w.add_det_f32_tensor(mp + "nextn.enorm.weight", {k_hidden}, seed, 0.05f, 1.0f);
        w.add_det_f32_tensor(mp + "nextn.hnorm.weight", {k_hc_dim}, seed, 0.05f, 1.0f);
        w.add_det_bf16_tensor(mp + "nextn.eh_proj.weight", {2 * k_hidden, k_hidden}, seed, 0.05f);
        add_hc(mp + "nextn.hc_head", false);
        add_hc(mp + "hc_attn", true);
        add_hc(mp + "hc_ffn", true);
        w.add_det_bf16_tensor(mp + "attn_q.weight", {k_hidden, k_q_heads * k_head_dim * 2}, seed,
                              0.05f);
        w.add_det_bf16_tensor(mp + "attn_k.weight", {k_hidden, k_kv_heads * k_head_dim}, seed,
                              0.05f);
        w.add_det_bf16_tensor(mp + "attn_v.weight", {k_hidden, k_kv_heads * k_head_dim}, seed,
                              0.05f);
        w.add_det_bf16_tensor(mp + "attn_output.weight", {k_q_heads * k_head_dim, k_hidden}, seed,
                              0.05f);
        w.add_det_f32_tensor(mp + "attn_q_norm.weight", {k_head_dim}, seed, 0.05f, 1.0f);
        w.add_det_f32_tensor(mp + "attn_k_norm.weight", {k_head_dim}, seed, 0.05f, 1.0f);
        add_moe(mp);
    }

    w.emit_tensors(32);
    w.write_to(path);
}

std::vector<int32_t> make_small_ids(uint64_t seed, int count) {
    std::vector<int32_t> ids(static_cast<std::size_t>(count));
    uint64_t s = seed;
    for (int32_t& id : ids) {
        s = math::splitmix64(s);
        id = static_cast<int32_t>(s % static_cast<uint64_t>(k_vocab - 4));
    }
    return ids;
}

std::unique_ptr<models::ModelRuntime> open_synthetic_runtime(const std::filesystem::path& path,
                                                             kv::Format kv_fmt, int max_slots,
                                                             int total_pages, int prefill_chunk) {
    const models::DetectedModel det = models::detect_model(path);
    const gpu::Facts facts = gpu::read(0);
    gpu::Overrides ov{};
    ov.kv = kv_fmt;
    ov.prefill_chunk_tokens = prefill_chunk;
    ov.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, total_pages * k_page_tokens};
    ov.drafter = draft::Kind::none;
    ov.vision_mode = gpu::VisionMode::off;
    gpu::Profile profile = gpu::pick(facts, gpu::Preset::auto_pick, ov, det.config);
    profile.prefill_chunk_tokens = prefill_chunk;
    profile.precision.kv = kv_fmt;

    models::RuntimeConfig rcfg{};
    rcfg.model_path = path;
    rcfg.model = det.config;
    rcfg.facts = facts;
    rcfg.profile = profile;
    rcfg.policy = weights::resolve(profile.precision.dense, false, {}, det.config);
    rcfg.max_ctx_tokens = total_pages * k_page_tokens;
    rcfg.cap_ctx_tokens = total_pages * k_page_tokens;
    rcfg.use_cuda_graphs = false;
    rcfg.use_pruned_unembed = false;
    rcfg.kv_grow = false;

    auto rt = models::open_model(rcfg, edit::Plan{});
    models::PoolConfig pcfg{};
    pcfg.max_slots = max_slots;
    pcfg.reserved_kv_pages = total_pages;
    pcfg.initial_kv_pages = total_pages;
    pcfg.checkpoint_slots = 0;
    pcfg.max_spec_verify_rows = 0;
    rt->init_batch_pool(pcfg);
    return rt;
}

std::vector<int32_t> make_page_range(int start_page, int num_pages) {
    std::vector<int32_t> pages(static_cast<std::size_t>(num_pages));
    for (int i = 0; i < num_pages; ++i) pages[static_cast<std::size_t>(i)] = start_page + i;
    return pages;
}

int32_t argmax_of(std::span<const float> logits) {
    const auto it = std::max_element(logits.begin(), logits.end());
    return static_cast<int32_t>(it - logits.begin());
}

float max_abs_diff(std::span<const float> a, std::span<const float> b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    float best = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        best = std::max(best, std::fabs(a[i] - b[i]));
    }
    return best;
}

std::vector<int32_t> greedy_decode_slot(models::ModelRuntime& rt, int32_t slot_id,
                                        int32_t first_token, int start_pos, int steps) {
    std::vector<int32_t> out;
    out.reserve(static_cast<std::size_t>(steps));
    out.push_back(first_token);
    int32_t cur_tok = first_token;
    int cur_pos = start_pos;
    models::SlotSampling greedy{};
    greedy.params.temperature = 0.0f;
    for (int step = 1; step < steps; ++step) {
        models::SlotInput si{};
        si.slot_id = slot_id;
        si.token_id = cur_tok;
        si.seq_tokens = cur_pos;
        si.offset_rows = 0;
        si.draft_tokens = 0;
        const models::BatchRequest breq{
            .bucket_slots = 1,
            .verify_bucket_rows = 0,
            .active_slots = 1,
            .total_rows = 1,
            .slots = std::span<const models::SlotInput>(&si, 1),
            .sampling = std::span<const models::SlotSampling>(&greedy, 1),
            .draft_token_ids = {},
            .bitmasks_host = nullptr,
            .bitmask_stride_words = 0,
            .record_taps = false,
            .allow_graph = false,
        };
        const models::BatchResult bres = rt.step_batch(breq);
        SEPPIA_TEST_EQ(bres.slot_errors.size(), std::size_t{1});
        SEPPIA_TEST_EQ(static_cast<int>(bres.slot_errors[0]),
                       static_cast<int>(models::SlotError::none));
        cur_tok = bres.sampled_tokens[0];
        out.push_back(cur_tok);
        ++cur_pos;
    }
    return out;
}

void verify_core_logit_and_greedy_parity(const std::filesystem::path& gguf_path) {
    const std::array<int, 4> lengths{94, 96, 91, 95};
    const std::array<int32_t, 4> slot_ids{3, 1, 2, 0};
    std::array<std::vector<int32_t>, 4> prompts;
    std::array<std::vector<int32_t>, 4> pages;
    int next_page = 0;
    for (std::size_t b = 0; b < 4; ++b) {
        prompts[b] = make_small_ids(2001u + b, lengths[b]);
        const int need = math::ceil_div(lengths[b] + 32, k_page_tokens);
        pages[b] = make_page_range(next_page, need);
        next_page += need;
    }

    auto rt_seq = open_synthetic_runtime(gguf_path, kv::Format::fp8, 4, next_page + 8, 512);
    auto rt_pack = open_synthetic_runtime(gguf_path, kv::Format::fp8, 4, next_page + 8, 512);
    SEPPIA_TEST_CHECK(rt_pack->batch_spec().supports_packed_prefill());
    SEPPIA_TEST_CHECK(rt_pack->batch_spec().packed_prefill_cap_tokens >= 376);

    std::array<std::vector<float>, 4> seq_logits;
    std::array<std::vector<int32_t>, 4> seq_gen;
    for (std::size_t b = 0; b < 4; ++b) {
        rt_seq->reset_slot(slot_ids[b]);
        const models::PrefillRequest req{
            .tokens = prompts[b],
            .images = {},
            .start_pos = 0,
            .record_taps = false,
            .cancel = {},
            .slot_id = slot_ids[b],
            .page_ids = pages[b],
            .total_seq_tokens = lengths[b],
            .wants_logits = true,
        };
        const models::PrefillResult res = rt_seq->prefill(req);
        SEPPIA_TEST_CHECK(res.last_logits_dev != nullptr);
        seq_logits[b].resize(k_vocab);
        rt_seq->copy_logits_to_host(res.last_logits_dev, seq_logits[b]);
        seq_gen[b] = greedy_decode_slot(*rt_seq, slot_ids[b], argmax_of(seq_logits[b]), lengths[b],
                                        16);
    }

    perf::state().reset();
    std::vector<models::PrefillRequest> batch_reqs;
    for (std::size_t b = 0; b < 4; ++b) {
        rt_pack->reset_slot(slot_ids[b]);
        batch_reqs.push_back(models::PrefillRequest{
            .tokens = prompts[b],
            .images = {},
            .start_pos = 0,
            .record_taps = false,
            .cancel = {},
            .slot_id = slot_ids[b],
            .page_ids = pages[b],
            .total_seq_tokens = lengths[b],
            .wants_logits = true,
        });
    }
    const std::vector<models::PrefillResult> pack_res = rt_pack->prefill_batch(batch_reqs);
    SEPPIA_TEST_EQ(pack_res.size(), std::size_t{4});
    {
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        for (const auto& [tag, note] : perf::state().notes) {
            SEPPIA_TEST_CHECK(tag != "packed_prefill_fallback");
            (void)note;
        }
    }

    std::array<std::vector<float>, 4> pack_logits;
    float max_diff = 0.0f;
    for (std::size_t b = 0; b < 4; ++b) {
        SEPPIA_TEST_CHECK(pack_res[b].last_logits_dev != nullptr);
        pack_logits[b].resize(k_vocab);
        rt_pack->copy_logits_to_host(pack_res[b].last_logits_dev, pack_logits[b]);
        const float diff = max_abs_diff(seq_logits[b], pack_logits[b]);
        max_diff = std::max(max_diff, diff);
        const int32_t a_got = argmax_of(pack_logits[b]);
        const int32_t a_seq = argmax_of(seq_logits[b]);
        SEPPIA_TEST_EQ(a_got, a_seq);
        SEPPIA_TEST_CHECK(diff <= k_bf16_ulp_tol);
    }
    for (std::size_t b = 0; b < 4; ++b) {
        const std::vector<int32_t> pack_gen =
            greedy_decode_slot(*rt_pack, slot_ids[b], argmax_of(pack_logits[b]), lengths[b], 16);
        SEPPIA_TEST_CHECK(pack_gen == seq_gen[b]);
    }
    std::printf(
        "PASS core_logit_and_greedy_parity (4 slots, permuted IDs, max_diff=%.6f, 16-tok greedy)\n",
        max_diff);
}

void verify_sealed_kv_direct_bf16_parity(const std::filesystem::path& gguf_path) {
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42}) {
        const std::vector<int32_t> p0_prefix = make_small_ids(3001, 32);
        const std::vector<int32_t> p0_tail = make_small_ids(3002, 40);
        const std::vector<int32_t> p2 = make_small_ids(3003, 48);
        const std::vector<int32_t> p3 = make_small_ids(3004, 64);

        const std::vector<int32_t> pages0 = make_page_range(0, 8);
        const std::vector<int32_t> pages2 = make_page_range(8, 8);
        const std::vector<int32_t> pages3 = make_page_range(16, 8);

        auto rt_seq = open_synthetic_runtime(gguf_path, fmt, 4, 32, 512);
        auto rt_pack = open_synthetic_runtime(gguf_path, fmt, 4, 32, 512);

        rt_seq->reset_slot(0);
        rt_seq->reset_slot(2);
        rt_seq->reset_slot(3);
        (void)rt_seq->prefill(models::PrefillRequest{
            .tokens = p0_prefix,
            .start_pos = 0,
            .slot_id = 0,
            .page_ids = pages0,
            .total_seq_tokens = 32,
            .wants_logits = false,
        });
        const models::PrefillResult r_seq2 = rt_seq->prefill(models::PrefillRequest{
            .tokens = p2,
            .start_pos = 0,
            .slot_id = 2,
            .page_ids = pages2,
            .total_seq_tokens = 48,
            .wants_logits = true,
        });
        const models::PrefillResult r_seq0 = rt_seq->prefill(models::PrefillRequest{
            .tokens = p0_tail,
            .start_pos = 32,
            .slot_id = 0,
            .page_ids = pages0,
            .total_seq_tokens = 72,
            .wants_logits = true,
        });
        const models::PrefillResult r_seq3 = rt_seq->prefill(models::PrefillRequest{
            .tokens = p3,
            .start_pos = 0,
            .slot_id = 3,
            .page_ids = pages3,
            .total_seq_tokens = 64,
            .wants_logits = true,
        });

        std::array<std::vector<float>, 3> ref_logits;
        ref_logits[0].resize(k_vocab);
        ref_logits[1].resize(k_vocab);
        ref_logits[2].resize(k_vocab);
        rt_seq->copy_logits_to_host(r_seq2.last_logits_dev, ref_logits[0]);
        rt_seq->copy_logits_to_host(r_seq0.last_logits_dev, ref_logits[1]);
        rt_seq->copy_logits_to_host(r_seq3.last_logits_dev, ref_logits[2]);
        const auto gen_seq2 = greedy_decode_slot(*rt_seq, 2, argmax_of(ref_logits[0]), 48, 8);
        const auto gen_seq0 = greedy_decode_slot(*rt_seq, 0, argmax_of(ref_logits[1]), 72, 8);
        const auto gen_seq3 = greedy_decode_slot(*rt_seq, 3, argmax_of(ref_logits[2]), 64, 8);

        rt_pack->reset_slot(0);
        rt_pack->reset_slot(2);
        rt_pack->reset_slot(3);
        (void)rt_pack->prefill(models::PrefillRequest{
            .tokens = p0_prefix,
            .start_pos = 0,
            .slot_id = 0,
            .page_ids = pages0,
            .total_seq_tokens = 32,
            .wants_logits = false,
        });
        const std::array<models::PrefillRequest, 3> breqs{{
            models::PrefillRequest{
                .tokens = p2,
                .start_pos = 0,
                .slot_id = 2,
                .page_ids = pages2,
                .total_seq_tokens = 48,
                .wants_logits = true,
            },
            models::PrefillRequest{
                .tokens = p0_tail,
                .start_pos = 32,
                .slot_id = 0,
                .page_ids = pages0,
                .total_seq_tokens = 72,
                .wants_logits = true,
            },
            models::PrefillRequest{
                .tokens = p3,
                .start_pos = 0,
                .slot_id = 3,
                .page_ids = pages3,
                .total_seq_tokens = 64,
                .wants_logits = true,
            },
        }};
        const std::vector<models::PrefillResult> pres = rt_pack->prefill_batch(breqs);
        SEPPIA_TEST_EQ(pres.size(), std::size_t{3});

        std::array<std::vector<float>, 3> got_logits;
        for (std::size_t i = 0; i < 3; ++i) {
            got_logits[i].resize(k_vocab);
            rt_pack->copy_logits_to_host(pres[i].last_logits_dev, got_logits[i]);
            const float diff = max_abs_diff(ref_logits[i], got_logits[i]);
            SEPPIA_TEST_EQ(argmax_of(got_logits[i]), argmax_of(ref_logits[i]));
            SEPPIA_TEST_CHECK(diff <= k_bf16_ulp_tol);
        }
        SEPPIA_TEST_CHECK(greedy_decode_slot(*rt_pack, 2, argmax_of(got_logits[0]), 48, 8) ==
                          gen_seq2);
        SEPPIA_TEST_CHECK(greedy_decode_slot(*rt_pack, 0, argmax_of(got_logits[1]), 72, 8) ==
                          gen_seq0);
        SEPPIA_TEST_CHECK(greedy_decode_slot(*rt_pack, 3, argmax_of(got_logits[2]), 64, 8) ==
                          gen_seq3);
    }
    std::printf("PASS sealed_kv_direct_bf16_parity (seal4 + seal42, mixed start_pos=0 and >0)\n");
}

void verify_mixed_sparse_prefix_cache(const std::filesystem::path& gguf_path) {
    const std::vector<int32_t> slot1_prefix = make_small_ids(4001, 64);
    const std::vector<int32_t> slot1_tail = make_small_ids(4002, 48);
    const std::vector<int32_t> slot2_dense = make_small_ids(4003, 48);
    const std::vector<int32_t> pages1 = make_page_range(0, 10);
    const std::vector<int32_t> pages2 = make_page_range(10, 6);

    auto rt_seq = open_synthetic_runtime(gguf_path, kv::Format::fp8, 4, 24, 512);
    auto rt_pack = open_synthetic_runtime(gguf_path, kv::Format::fp8, 4, 24, 512);

    rt_seq->reset_slot(1);
    rt_seq->reset_slot(2);
    (void)rt_seq->prefill(models::PrefillRequest{
        .tokens = slot1_prefix,
        .start_pos = 0,
        .slot_id = 1,
        .page_ids = pages1,
        .total_seq_tokens = 64,
        .wants_logits = false,
    });
    const models::PrefillResult r_seq1 = rt_seq->prefill(models::PrefillRequest{
        .tokens = slot1_tail,
        .start_pos = 64,
        .slot_id = 1,
        .page_ids = pages1,
        .total_seq_tokens = 112,
        .wants_logits = true,
    });
    const models::PrefillResult r_seq2 = rt_seq->prefill(models::PrefillRequest{
        .tokens = slot2_dense,
        .start_pos = 0,
        .slot_id = 2,
        .page_ids = pages2,
        .total_seq_tokens = 48,
        .wants_logits = true,
    });
    std::vector<float> ref1(k_vocab), ref2(k_vocab);
    rt_seq->copy_logits_to_host(r_seq1.last_logits_dev, ref1);
    rt_seq->copy_logits_to_host(r_seq2.last_logits_dev, ref2);

    rt_pack->reset_slot(1);
    rt_pack->reset_slot(2);
    (void)rt_pack->prefill(models::PrefillRequest{
        .tokens = slot1_prefix,
        .start_pos = 0,
        .slot_id = 1,
        .page_ids = pages1,
        .total_seq_tokens = 64,
        .wants_logits = false,
    });
    const std::array<models::PrefillRequest, 2> breqs{{
        models::PrefillRequest{
            .tokens = slot1_tail,
            .start_pos = 64,
            .slot_id = 1,
            .page_ids = pages1,
            .total_seq_tokens = 112,
            .wants_logits = true,
        },
        models::PrefillRequest{
            .tokens = slot2_dense,
            .start_pos = 0,
            .slot_id = 2,
            .page_ids = pages2,
            .total_seq_tokens = 48,
            .wants_logits = true,
        },
    }};
    const std::vector<models::PrefillResult> pres = rt_pack->prefill_batch(breqs);
    SEPPIA_TEST_EQ(pres.size(), std::size_t{2});
    std::vector<float> got1(k_vocab), got2(k_vocab);
    rt_pack->copy_logits_to_host(pres[0].last_logits_dev, got1);
    rt_pack->copy_logits_to_host(pres[1].last_logits_dev, got2);
    const float diff1 = max_abs_diff(ref1, got1);
    const float diff2 = max_abs_diff(ref2, got2);
    SEPPIA_TEST_EQ(argmax_of(got1), argmax_of(ref1));
    SEPPIA_TEST_EQ(argmax_of(got2), argmax_of(ref2));
    SEPPIA_TEST_CHECK(diff1 <= k_bf16_ulp_tol);
    SEPPIA_TEST_CHECK(diff2 <= k_bf16_ulp_tol);
    std::printf("PASS mixed_sparse_prefix_cache (sparse pos=64+48 + dense pos=0+48)\n");
}

void verify_back_to_back_multichunk_ple_uva_and_async(const std::filesystem::path& gguf_path) {
    constexpr std::array<int, 3> k_chunks{40, 80, 45};
    constexpr int k_total_len = 40 + 80 + 45;
    std::array<std::vector<int32_t>, 4> prompts;
    std::array<std::vector<int32_t>, 4> pages;
    int next_page = 0;
    for (std::size_t b = 0; b < 4; ++b) {
        prompts[b] = make_small_ids(5001u + b, k_total_len);
        const int need = math::ceil_div(k_total_len + 16, k_page_tokens);
        pages[b] = make_page_range(next_page, need);
        next_page += need;
    }

    auto rt_seq = open_synthetic_runtime(gguf_path, kv::Format::fp8, 4, next_page + 8, 512);
    auto rt_pack = open_synthetic_runtime(gguf_path, kv::Format::fp8, 4, next_page + 8, 512);

    std::array<std::vector<float>, 4> ref_logits;
    for (std::size_t b = 0; b < 4; ++b) {
        rt_seq->reset_slot(static_cast<int32_t>(b));
        const models::PrefillResult res = rt_seq->prefill(models::PrefillRequest{
            .tokens = prompts[b],
            .start_pos = 0,
            .slot_id = static_cast<int32_t>(b),
            .page_ids = pages[b],
            .total_seq_tokens = k_total_len,
            .wants_logits = true,
        });
        ref_logits[b].resize(k_vocab);
        rt_seq->copy_logits_to_host(res.last_logits_dev, ref_logits[b]);
    }

    for (int32_t s = 0; s < 4; ++s) rt_pack->reset_slot(s);
    int pos = 0;
    std::vector<models::PrefillResult> final_res;
    for (std::size_t ci = 0; ci < k_chunks.size(); ++ci) {
        const int chunk = k_chunks[ci];
        const bool is_last = (ci + 1 == k_chunks.size());
        std::vector<models::PrefillRequest> breqs;
        breqs.reserve(4);
        for (std::size_t b = 0; b < 4; ++b) {
            breqs.push_back(models::PrefillRequest{
                .tokens = std::span<const int32_t>(prompts[b].data() + pos,
                                                   static_cast<std::size_t>(chunk)),
                .start_pos = pos,
                .slot_id = static_cast<int32_t>(b),
                .page_ids = pages[b],
                .total_seq_tokens = pos + chunk,
                .wants_logits = is_last,
            });
        }
        final_res = rt_pack->prefill_batch(breqs);
        pos += chunk;
    }

    SEPPIA_TEST_EQ(final_res.size(), std::size_t{4});
    float max_diff = 0.0f;
    for (std::size_t b = 0; b < 4; ++b) {
        std::vector<float> got(k_vocab);
        rt_pack->copy_logits_to_host(final_res[b].last_logits_dev, got);
        const float diff = max_abs_diff(ref_logits[b], got);
        max_diff = std::max(max_diff, diff);
        SEPPIA_TEST_EQ(argmax_of(got), argmax_of(ref_logits[b]));
        SEPPIA_TEST_CHECK(diff <= 8e-3f);
    }
    std::printf(
        "PASS back_to_back_multichunk_ple_uva_and_async (160 UVA -> 320 async -> 180 UVA, max_diff=%.6f)\n",
        max_diff);
}

void verify_multimodal_slot0_plus_text_mtp(const std::filesystem::path& gguf_path) {
    const std::array<int, 3> lengths{140, 150, 135};
    std::array<std::vector<int32_t>, 3> prompts;
    std::array<std::vector<int32_t>, 3> pages;
    const std::vector<int32_t> slot0_pages = make_page_range(0, 6);
    int next_page = 6;
    for (std::size_t i = 0; i < 3; ++i) {
        prompts[i] = make_small_ids(6001u + i, lengths[i]);
        const int need = math::ceil_div(lengths[i] + 16, k_page_tokens);
        pages[i] = make_page_range(next_page, need);
        next_page += need;
    }

    auto make_mtp_settings = [] {
        draft::Settings st{};
        st.max_tokens = 3;
        st.max_tokens_explicit = true;
        st.min_confidence = 0.0f;
        st.min_confidence_explicit = true;
        return st;
    };

    auto rt_clean = open_synthetic_runtime(gguf_path, kv::Format::fp8, 4, next_page + 8, 512);
    SEPPIA_TEST_CHECK(rt_clean->has_native_mtp());
    auto mtp_clean = rt_clean->make_native_drafter(draft::Kind::mtp, make_mtp_settings(), 512);
    SEPPIA_TEST_CHECK(mtp_clean != nullptr);
    rt_clean->bind_drafter(mtp_clean.get());
    mtp_clean->init_slots(4, 0, rt_clean->stream());

    std::array<std::vector<float>, 3> ref_logits;
    std::array<int32_t, 3> ref_anchors{};
    for (std::size_t i = 0; i < 3; ++i) {
        const int32_t sid = static_cast<int32_t>(i + 1);
        rt_clean->reset_slot(sid);
        mtp_clean->reset_slot(sid, rt_clean->stream());
        const models::PrefillResult res = rt_clean->prefill(
            models::PrefillRequest{
                .tokens = prompts[i],
                .start_pos = 0,
                .record_taps = true,
                .slot_id = sid,
                .page_ids = pages[i],
                .total_seq_tokens = lengths[i],
                .wants_logits = true,
            },
            mtp_clean.get());
        ref_logits[i].resize(k_vocab);
        rt_clean->copy_logits_to_host(res.last_logits_dev, ref_logits[i]);
        ref_anchors[i] = argmax_of(ref_logits[i]);
    }
    std::array<draft::ProposeSlot, 3> prop_slots{};
    for (std::size_t i = 0; i < 3; ++i) {
        prop_slots[i] = draft::ProposeSlot{
            .slot_id = static_cast<int32_t>(i + 1),
            .anchor_token_id = ref_anchors[i],
            .token_pos = lengths[i],
            .max_draft_tokens = 3,
            .temperature = 0.0f,
            .top_k = 0,
            .top_p = 1.0f,
            .rng_seed = 42,
            .rng_counter = 0,
        };
    }
    std::vector<int32_t> ref_draft_toks(9, -1);
    std::vector<float> ref_draft_confs(9, 0.0f);
    std::vector<int32_t> ref_draft_counts(3, 0);
    mtp_clean->propose_slots(draft::Source::neural, prop_slots, ref_draft_toks, ref_draft_confs,
                             ref_draft_counts, 3, rt_clean->stream());

    auto rt_pack = open_synthetic_runtime(gguf_path, kv::Format::fp8, 4, next_page + 8, 512);
    auto mtp_pack = rt_pack->make_native_drafter(draft::Kind::mtp, make_mtp_settings(), 512);
    SEPPIA_TEST_CHECK(mtp_pack != nullptr);
    rt_pack->bind_drafter(mtp_pack.get());
    mtp_pack->init_slots(4, 0, rt_pack->stream());

    rt_pack->reset_slot(0);
    mtp_pack->reset_slot(0, rt_pack->stream());
    const std::vector<int32_t> slot0_prefix = make_small_ids(6099, 16);
    const std::vector<int32_t> slot0_tail = make_small_ids(6100, 16);
    (void)rt_pack->prefill(
        models::PrefillRequest{
            .tokens = slot0_prefix,
            .start_pos = 0,
            .record_taps = false,
            .slot_id = 0,
            .page_ids = slot0_pages,
            .total_seq_tokens = 16,
            .wants_logits = false,
        },
        mtp_pack.get());
    const auto dummy_rgb = std::make_shared<std::vector<uint8_t>>(64u * 64u * 3u, 0u);
    const std::array<PromptImage, 1> past_img{PromptImage{4, 64, 64, dummy_rgb}};
    (void)rt_pack->prefill(
        models::PrefillRequest{
            .tokens = slot0_tail,
            .images = past_img,
            .start_pos = 16,
            .record_taps = false,
            .slot_id = 0,
            .page_ids = slot0_pages,
            .total_seq_tokens = 32,
            .wants_logits = false,
        },
        mtp_pack.get());

    std::vector<models::PrefillRequest> breqs;
    for (std::size_t i = 0; i < 3; ++i) {
        const int32_t sid = static_cast<int32_t>(i + 1);
        rt_pack->reset_slot(sid);
        mtp_pack->reset_slot(sid, rt_pack->stream());
        breqs.push_back(models::PrefillRequest{
            .tokens = prompts[i],
            .start_pos = 0,
            .record_taps = true,
            .slot_id = sid,
            .page_ids = pages[i],
            .total_seq_tokens = lengths[i],
            .wants_logits = true,
        });
    }
    const std::vector<models::PrefillResult> pres = rt_pack->prefill_batch(breqs, mtp_pack.get());
    SEPPIA_TEST_EQ(pres.size(), std::size_t{3});

    for (std::size_t i = 0; i < 3; ++i) {
        std::vector<float> got(k_vocab);
        rt_pack->copy_logits_to_host(pres[i].last_logits_dev, got);
        const float diff = max_abs_diff(ref_logits[i], got);
        SEPPIA_TEST_EQ(argmax_of(got), ref_anchors[i]);
        SEPPIA_TEST_CHECK(diff <= k_bf16_ulp_tol);
    }

    std::vector<int32_t> pack_draft_toks(9, -1);
    std::vector<float> pack_draft_confs(9, 0.0f);
    std::vector<int32_t> pack_draft_counts(3, 0);
    mtp_pack->propose_slots(draft::Source::neural, prop_slots, pack_draft_toks, pack_draft_confs,
                            pack_draft_counts, 3, rt_pack->stream());

    SEPPIA_TEST_CHECK(pack_draft_counts == ref_draft_counts);
    for (int i = 0; i < 3; ++i) {
        SEPPIA_TEST_CHECK(pack_draft_counts[static_cast<std::size_t>(i)] > 0);
        for (int j = 0; j < pack_draft_counts[static_cast<std::size_t>(i)]; ++j) {
            SEPPIA_TEST_EQ(pack_draft_toks[static_cast<std::size_t>(i * 3 + j)],
                           ref_draft_toks[static_cast<std::size_t>(i * 3 + j)]);
        }
    }
    std::printf("PASS multimodal_slot0_plus_text_mtp (rope_delta isolation + host_tok_stage fence)\n");
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;

    return seppia::test::run("model_prefill_batch", [] {
        models::qwen4::register_family();
        test::TempDir tmp("seppia_prefill_batch");
        const std::filesystem::path gguf_full = tmp.child("tiny_qwen4_ple_mtp.gguf");
        write_synthetic_qwen4_gguf(gguf_full, true, true);

        verify_core_logit_and_greedy_parity(gguf_full);
        verify_sealed_kv_direct_bf16_parity(gguf_full);
        verify_mixed_sparse_prefix_cache(gguf_full);
        verify_back_to_back_multichunk_ple_uva_and_async(gguf_full);
        verify_multimodal_slot0_plus_text_mtp(gguf_full);
    });
}
