#include "gguf_writer.h"
#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/perf.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"
#include "seppia/gpu.h"
#include "seppia/memory_plan.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;

namespace {

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        if (!path.empty()) std::filesystem::remove(path, ec);
    }
};

ModelConfig make_tiny_qwen4_config() {
    ModelConfig m = ModelConfig::qwen4_35b_a3b();
    m.num_layers = 1;
    m.full_attn_interval = 1;
    m.hidden = 256;
    m.q_heads = 16;
    m.kv_heads = 2;
    m.head_dim = 256;
    m.indexer_q_heads = 4;
    m.indexer_kv_heads = 1;
    m.indexer_head_dim = 64;
    m.experts = 8;
    m.top_k = 2;
    m.inter_size = 128;
    m.shared_inter_size = 128;
    m.vocab_size = 1024;
    m.hc_count = 4;
    m.hc_lowrank = 64;
    m.rotary_dim = 64;
    m.ple_layer_idx = -1;
    m.ple_embed_dim = 0;
    m.ple_vocab_base = 0;
    m.num_nextn_predict_layers = 1;
    m.has_mtp = true;
    return m;
}

void write_tiny_qwen4_mtp_gguf(const std::filesystem::path& path, const ModelConfig& m) {
    test::GgufWriter w;
    w.header(0, 22);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.embedding_length", static_cast<uint32_t>(m.hidden));
    w.kv_u32("qwen4exp.block_count", static_cast<uint32_t>(m.num_layers));
    w.kv_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(m.q_heads));
    w.kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(m.kv_heads));
    w.kv_u32("qwen4exp.attention.key_length", static_cast<uint32_t>(m.head_dim));
    w.kv_u32("qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(m.inter_size));
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length",
             static_cast<uint32_t>(m.shared_inter_size));
    w.kv_u32("qwen4exp.expert_count", static_cast<uint32_t>(m.experts));
    w.kv_u32("qwen4exp.expert_used_count", static_cast<uint32_t>(m.top_k));
    w.kv_u32("qwen4exp.vocab_size", static_cast<uint32_t>(m.vocab_size));
    w.kv_u32("qwen4exp.rope.dimension_count", static_cast<uint32_t>(m.rotary_dim));
    w.kv_f32("qwen4exp.rope.freq_base", m.rope_theta);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", m.rms_norm_eps);
    w.kv_u32("qwen4exp.full_attention_interval", static_cast<uint32_t>(m.full_attn_interval));
    w.kv_u32("qwen4exp.hyper_connection.count", static_cast<uint32_t>(m.hc_count));
    w.kv_u32("qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(m.hc_lowrank));
    w.kv_u32("qwen4exp.indexer.head_count", static_cast<uint32_t>(m.indexer_q_heads));
    w.kv_u32("qwen4exp.indexer.head_count_kv", static_cast<uint32_t>(m.indexer_kv_heads));
    w.kv_u32("qwen4exp.indexer.key_length", static_cast<uint32_t>(m.indexer_head_dim));
    w.kv_u32("qwen4exp.nextn_predict_layers", 1u);
    w.kv_u32("qwen4exp.context_length", 4096u);

    uint64_t seed = 0x517CC1B727220A95ULL;
    const uint64_t H = static_cast<uint64_t>(m.hidden);
    const uint64_t HC = static_cast<uint64_t>(m.hc_count);
    const uint64_t HD = HC * H;
    const uint64_t LR = static_cast<uint64_t>(m.hc_lowrank);
    const uint64_t V = static_cast<uint64_t>(m.vocab_size);
    const uint64_t QH = static_cast<uint64_t>(m.q_heads);
    const uint64_t KVH = static_cast<uint64_t>(m.kv_heads);
    const uint64_t D = static_cast<uint64_t>(m.head_dim);
    const uint64_t E = static_cast<uint64_t>(m.experts);
    const uint64_t MI = static_cast<uint64_t>(m.inter_size);
    const uint64_t SI = static_cast<uint64_t>(m.shared_inter_size);

    auto add_hc = [&](const std::string& pfx, bool with_inject) {
        w.add_det_f32_tensor(pfx + "_norm.weight", {HD}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(pfx + "_up.weight", {LR, HD}, seed, 0.04f);
        w.add_det_bf16_tensor(pfx + "_down.weight", {HD, LR}, seed, 0.04f);
        if (with_inject) {
            w.add_det_bf16_tensor(pfx + "_inject.weight", {HD, HC}, seed, 0.04f);
        }
    };

    w.add_det_bf16_tensor("token_embd.weight", {H, V}, seed, 0.15f);
    w.add_det_bf16_tensor("output.weight", {H, V}, seed, 0.15f);
    add_hc("output_hc", false);

    auto add_full_layer = [&](int il, bool with_indexer) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        add_hc(gp + "hc_attn", true);
        add_hc(gp + "hc_ffn", true);
        const uint64_t total_qkv = QH * D * 2 + 2 * KVH * D;
        w.add_det_bf16_tensor(gp + "attn_qkv.weight", {H, total_qkv}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "attn_output.weight", {QH * D, H}, seed, 0.04f);
        w.add_det_f32_tensor(gp + "attn_q_norm.weight", {D}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "attn_k_norm.weight", {D}, seed, 0.1f, 1.0f);
        if (with_indexer) {
            w.add_det_bf16_tensor(
                gp + "indexer.q_proj.weight",
                {H, static_cast<uint64_t>(m.indexer_q_heads * m.indexer_head_dim)}, seed, 0.04f);
            w.add_det_bf16_tensor(
                gp + "indexer.k_proj.weight",
                {H, static_cast<uint64_t>(m.indexer_kv_heads * m.indexer_head_dim)}, seed, 0.04f);
            w.add_det_f32_tensor(gp + "indexer.q_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
            w.add_det_f32_tensor(gp + "indexer.k_norm.weight",
                                 {static_cast<uint64_t>(m.indexer_head_dim)}, seed, 0.1f, 1.0f);
        }
        w.add_det_bf16_tensor(gp + "ffn_gate_inp.weight", {H, E}, seed, 0.08f);
        w.add_det_bf16_tensor(gp + "ffn_gate_exps.weight", {H, MI, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_up_exps.weight", {H, MI, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_down_exps.weight", {MI, H, E}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_shexp.weight", {H, SI}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_up_shexp.weight", {H, SI}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_down_shexp.weight", {SI, H}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_inp_shexp.weight", {H, 1}, seed, 0.04f);
    };

    add_full_layer(0, true);
    const std::string mp = "blk.1.";
    w.add_det_f32_tensor(mp + "nextn.enorm.weight", {H}, seed, 0.1f, 1.0f);
    w.add_det_f32_tensor(mp + "nextn.hnorm.weight", {HD}, seed, 0.1f, 1.0f);
    w.add_det_bf16_tensor(mp + "nextn.eh_proj.weight", {2 * H, H}, seed, 0.04f);
    add_hc(mp + "nextn.hc_head", false);
    add_full_layer(1, false);

    w.emit_tensors();
    w.write_to(path);
}

models::RuntimeConfig make_runtime_cfg(const std::filesystem::path& gguf_path,
                                       const GpuContext& ctx, const ModelConfig& m,
                                       bool embed_host) {
    models::RuntimeConfig cfg{};
    cfg.model_path = gguf_path;
    cfg.model = m;
    cfg.facts = ctx.facts;
    gpu::Overrides ov{};
    ov.dense = weights::DenseFormat::bf16;
    ov.kv = kv::Format::bf16;
    ov.is_embed_host = embed_host;
    cfg.profile = gpu::pick(ctx.facts, gpu::Preset::auto_pick, ov, m);
    cfg.policy.wproj.assign(static_cast<std::size_t>(m.num_layers), weights::DenseFormat::bf16);
    cfg.policy.wo.assign(static_cast<std::size_t>(m.num_layers), weights::DenseFormat::bf16);
    cfg.policy.w13_expert.assign(static_cast<std::size_t>(m.num_layers),
                                 weights::ExpertFormat::bf16);
    cfg.policy.w2_expert.assign(static_cast<std::size_t>(m.num_layers),
                                weights::ExpertFormat::bf16);
    cfg.policy.head = weights::DenseFormat::bf16;
    cfg.policy.embed = weights::DenseFormat::bf16;
    cfg.policy.is_embed_host = embed_host;
    cfg.max_ctx_tokens = 128;
    cfg.cap_ctx_tokens = 128;
    cfg.use_cuda_graphs = true;
    cfg.use_pruned_unembed = false;
    cfg.enable_spec = true;
    return cfg;
}

bool has_note(std::string_view tag) {
    for (const auto& [k, cnt] : perf::state().snapshot_notes()) {
        if (k == tag && cnt > 0) return true;
    }
    return false;
}

void run_mtp_batch_tests(const GpuContext& ctx, const std::filesystem::path& gguf_path,
                         const ModelConfig& m, bool fast) {
    const int hd = m.hc_count * m.hidden;
    Rng rng(202612184ULL);

    models::RuntimeConfig cfg = make_runtime_cfg(gguf_path, ctx, m, false);
    q4::Qwen4Runtime rt(cfg, edit::Plan{});
    rt.init_batch_pool(models::PoolConfig{.max_slots = 8, .reserved_kv_pages = 8, .initial_kv_pages = 8});
    const Stream stream = rt.stream();
    SEPPIA_TEST_CHECK(rt.has_native_mtp());

    draft::Settings st{};
    st.max_tokens = 4;
    st.max_tokens_explicit = true;
    st.min_confidence = 0.0f;
    st.min_confidence_explicit = true;

    auto mtp = std::make_unique<q4::MtpDrafter>(rt, st, 64);
    SEPPIA_TEST_CHECK(mtp != nullptr);

    mtp->init_slots(8, 0, stream);
    const std::array<int, 3> warm_buckets = {1, 4, 8};
    mtp->warm_slots(warm_buckets, 4, stream);

    std::vector<std::vector<int32_t>> prompts(8);
    std::vector<DeviceArray<uint16_t>> taps;
    taps.reserve(8);
    for (int s = 0; s < 8; ++s) {
        const int len = 4 + (s % 4) * 2;
        prompts[static_cast<std::size_t>(s)].resize(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) {
            prompts[static_cast<std::size_t>(s)][static_cast<std::size_t>(i)] =
                1 + ((s * 31 + i * 17) % (m.vocab_size - 1));
        }
        taps.emplace_back(to_bf16(randn_bf16(rng, static_cast<std::size_t>(len) * hd, 0.4)));
    }

    auto compute_solo_ref = [&](int slot_idx, int32_t anchor, int pos, float temp, uint64_t seed,
                                int top_k, float top_p, int start_pos, int64_t rope_delta) {
        auto solo_u = std::make_unique<q4::MtpDrafter>(rt, st, 64);
        solo_u->set_sampling(top_k, top_p);
        solo_u->reset(stream);
        solo_u->note_prompt(prompts[static_cast<std::size_t>(slot_idx)],
                            taps[static_cast<std::size_t>(slot_idx)].get(), start_pos, stream);
        (void)rope_delta;
        const draft::Proposal p = solo_u->propose(anchor, pos, temp, seed, stream);
        int32_t cnt = p.host_count >= 0 ? p.host_count : p.max_tokens;
        if (p.host_count < 0 && p.count_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(&cnt, p.count_dev, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        std::vector<int32_t> out(static_cast<std::size_t>(cnt));
        if (cnt > 0) {
            CUDA_CHECK(cudaMemcpyAsync(out.data(), p.tokens_dev,
                                       static_cast<std::size_t>(cnt) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return out;
    };

    auto compute_paged_solo_ref = [&](int slot_idx, int32_t anchor, int pos) {
        auto solo_p = std::make_unique<q4::MtpDrafter>(rt, st, 64);
        solo_p->init_slots(8, 0, stream);
        solo_p->reset_slot(slot_idx, stream);
        solo_p->observe_slot(slot_idx, 0, prompts[static_cast<std::size_t>(slot_idx)],
                             taps[static_cast<std::size_t>(slot_idx)].get(), stream);
        draft::ProposeSlot ps{};
        ps.slot_id = slot_idx;
        ps.anchor_token_id = anchor;
        ps.token_pos = pos;
        ps.max_draft_tokens = 4;
        std::vector<int32_t> ot(4, -1), oc(1, 0);
        std::vector<float> ocf(4, 0.0f);
        solo_p->propose_slots(draft::Source::neural, std::span<const draft::ProposeSlot>(&ps, 1),
                              ot, ocf, oc, 4, stream);
        ot.resize(static_cast<std::size_t>(std::max(0, oc[0])));
        return ot;
    };

    for (const auto& active_ids : std::vector<std::vector<int>>{
             {0}, {2}, {1, 3}, {0, 1, 2, 3}, {1, 3, 7}, {0, 1, 2, 3, 4, 5, 6, 7}}) {
        if (fast && active_ids.size() == 8) continue;
        for (bool stochastic : {false, true}) {
            for (int id : active_ids) {
                mtp->reset_slot(id, stream);
                mtp->observe_slot(id, 0, prompts[static_cast<std::size_t>(id)],
                                  taps[static_cast<std::size_t>(id)].get(), stream);
            }
            std::vector<draft::ProposeSlot> reqs;
            reqs.reserve(active_ids.size());
            for (int id : active_ids) {
                const auto& pr = prompts[static_cast<std::size_t>(id)];
                draft::ProposeSlot ps{};
                ps.slot_id = id;
                ps.anchor_token_id = 1 + ((id * 53 + 7) % (m.vocab_size - 1));
                ps.token_pos = static_cast<int>(pr.size());
                ps.max_draft_tokens = 4;
                ps.temperature = stochastic ? 0.7f : 0.0f;
                ps.top_k = stochastic ? 16 : 0;
                ps.top_p = stochastic ? 0.9f : 1.0f;
                ps.rng_seed = 0xABCDEF00ULL + static_cast<uint64_t>(id) * 97ULL;
                ps.rng_counter = 5;
                reqs.push_back(ps);
            }

            const draft::BatchProposeHandle h =
                mtp->propose_slots_begin(draft::Source::neural, reqs, 4, stream);
            SEPPIA_TEST_CHECK(h.draft_tokens_dev != nullptr);
            std::vector<int32_t> dev_toks(
                static_cast<std::size_t>(reqs.size()) *
                    static_cast<std::size_t>(h.draft_stride_tokens),
                -1);
            CUDA_CHECK(cudaMemcpyAsync(dev_toks.data(), h.draft_tokens_dev,
                                       dev_toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                       stream));
            std::vector<int32_t> out_toks(reqs.size() * 4u, -1);
            std::vector<float> out_confs(reqs.size() * 4u, 0.0f);
            std::vector<int32_t> out_cnts(reqs.size(), 0);
            mtp->propose_slots_end(h, out_toks, out_confs, out_cnts, 4, stream);

            for (std::size_t bi = 0; bi < reqs.size(); ++bi) {
                const auto& r = reqs[bi];
                const int bidx = h.request_to_batch_idx[bi];
                SEPPIA_TEST_CHECK(bidx >= 0);
                if (!stochastic) {
                    const auto ref = compute_paged_solo_ref(r.slot_id, r.anchor_token_id, r.token_pos);
                    SEPPIA_TEST_EQ(out_cnts[bi], static_cast<int32_t>(ref.size()));
                    for (int j = 0; j < out_cnts[bi]; ++j) {
                        const int32_t got_tok = out_toks[bi * 4u + static_cast<std::size_t>(j)];
                        const int32_t ref_tok = ref[static_cast<std::size_t>(j)];
                        SEPPIA_TEST_EQ(got_tok, ref_tok);
                        SEPPIA_TEST_EQ(
                            dev_toks[static_cast<std::size_t>(bidx) *
                                         static_cast<std::size_t>(h.draft_stride_tokens) +
                                     static_cast<std::size_t>(j)],
                            ref_tok);
                    }
                    if (active_ids.size() <= 4 && r.slot_id <= 3) {
                        const auto solo_ref = compute_solo_ref(
                            r.slot_id, r.anchor_token_id, r.token_pos, 0.0f, 0, 0, 1.0f, 0, 0);
                        SEPPIA_TEST_EQ(out_cnts[bi], static_cast<int32_t>(solo_ref.size()));
                        for (int j = 0; j < out_cnts[bi]; ++j) {
                            SEPPIA_TEST_EQ(out_toks[bi * 4u + static_cast<std::size_t>(j)],
                                           solo_ref[static_cast<std::size_t>(j)]);
                        }
                    }
                } else {
                    SEPPIA_TEST_EQ(out_cnts[bi], 4);
                    for (int j = 0; j < out_cnts[bi]; ++j) {
                        const int32_t got_tok = out_toks[bi * 4u + static_cast<std::size_t>(j)];
                        SEPPIA_TEST_CHECK(got_tok >= 0 && got_tok < m.vocab_size);
                        SEPPIA_TEST_EQ(
                            dev_toks[static_cast<std::size_t>(bidx) *
                                         static_cast<std::size_t>(h.draft_stride_tokens) +
                                     static_cast<std::size_t>(j)],
                            got_tok);
                    }
                }
            }
        }
    }

    {
        mtp->reset_slot(1, stream);
        mtp->observe_slot(1, 4096, prompts[1], taps[1].get(), stream);
        draft::ProposeSlot ps{};
        ps.slot_id = 1;
        ps.anchor_token_id = 77;
        ps.token_pos = 4096 + static_cast<int>(prompts[1].size());
        ps.max_draft_tokens = 4;
        std::vector<int32_t> out_toks(4, -1), out_cnts(1, 0);
        std::vector<float> out_confs(4, 0.0f);
        mtp->propose_slots(draft::Source::neural, std::span<const draft::ProposeSlot>(&ps, 1),
                           out_toks, out_confs, out_cnts, 4, stream);
        const auto ref =
            compute_solo_ref(1, 77, ps.token_pos, 0.0f, 0, 0, 1.0f, 4096, 0);
        SEPPIA_TEST_EQ(out_cnts[0], static_cast<int32_t>(ref.size()));
        for (int j = 0; j < out_cnts[0]; ++j) {
            SEPPIA_TEST_EQ(out_toks[static_cast<std::size_t>(j)],
                           ref[static_cast<std::size_t>(j)]);
        }
    }

    {
        perf::state().reset_request();
        const std::array<int, 4> ids = {0, 1, 2, 3};
        std::array<int, 4> pos{};
        for (int i = 0; i < 4; ++i) {
            mtp->reset_slot(ids[static_cast<std::size_t>(i)], stream);
            mtp->observe_slot(ids[static_cast<std::size_t>(i)], 0,
                              prompts[static_cast<std::size_t>(i)],
                              taps[static_cast<std::size_t>(i)].get(), stream);
            pos[static_cast<std::size_t>(i)] =
                static_cast<int>(prompts[static_cast<std::size_t>(i)].size());
        }
        DeviceArray<uint16_t> round_taps(to_bf16(randn_bf16(rng, static_cast<std::size_t>(8) * hd, 0.4)));
        for (int round = 0; round < 6; ++round) {
            std::vector<draft::ProposeSlot> reqs(4);
            for (int i = 0; i < 4; ++i) {
                reqs[static_cast<std::size_t>(i)] = draft::ProposeSlot{
                    .slot_id = ids[static_cast<std::size_t>(i)],
                    .anchor_token_id = 10 + round * 7 + i,
                    .token_pos = pos[static_cast<std::size_t>(i)],
                    .max_draft_tokens = 3,
                };
            }
            const auto h = mtp->propose_slots_begin(draft::Source::neural, reqs, 3, stream);
            mtp->consume_pending_device_draft(h, stream);

            std::vector<draft::ObserveSlot> obs(4);
            std::vector<int32_t> acc_toks;
            int row_off = 0;
            for (int i = 0; i < 4; ++i) {
                const int committed = (i & 1) ? 2 : 1;
                obs[static_cast<std::size_t>(i)] = draft::ObserveSlot{
                    .slot_id = ids[static_cast<std::size_t>(i)],
                    .start_pos = pos[static_cast<std::size_t>(i)] + 1,
                    .offset_rows = row_off,
                    .accepted_tokens = committed,
                };
                for (int j = 0; j < committed; ++j) {
                    acc_toks.push_back(20 + round * 11 + i * 3 + j);
                }
                row_off += committed;
                pos[static_cast<std::size_t>(i)] += committed;
            }
            mtp->observe_slots(obs, acc_toks, round_taps.get(), hd, stream);
        }
        SEPPIA_TEST_CHECK(!has_note("mtp_batch_graph_fallback"));
    }

    {
        draft::ProposeSlot ps{.slot_id = 0, .anchor_token_id = 5, .token_pos = 12, .max_draft_tokens = 2};
        (void)mtp->propose_slots_begin(draft::Source::neural,
                                       std::span<const draft::ProposeSlot>(&ps, 1), 2, stream);
        const auto h2 = mtp->propose_slots_begin(draft::Source::neural,
                                                 std::span<const draft::ProposeSlot>(&ps, 1), 2,
                                                 stream);
        mtp->reset_slot(0, stream);
        (void)h2;
    }

    {
        mtp->resize_ctx(96);
        mtp->reset(stream);
        mtp->note_prompt(prompts[0], taps[0].get(), 0, stream);
        mtp->save_checkpoint(stream);
        const auto spans = mtp->checkpoint_read_spans();
        SEPPIA_TEST_CHECK(!spans.empty());
        mtp->restore_checkpoint(stream);
    }

    {
        perf::state().reset_request();
        mtp->init_slots(8, 0, stream);
        for (int s = 0; s < 8; ++s) {
            mtp->observe_slot(s, 0, prompts[static_cast<std::size_t>(s)],
                              taps[static_cast<std::size_t>(s)].get(), stream);
        }
        std::vector<draft::ProposeSlot> over_reqs(20);
        for (int i = 0; i < 20; ++i) {
            over_reqs[static_cast<std::size_t>(i)] = draft::ProposeSlot{
                .slot_id = (i == 0) ? -1 : ((i == 1) ? 99 : (i % 8)),
                .anchor_token_id = 15 + i,
                .token_pos = static_cast<int>(prompts[static_cast<std::size_t>(i % 8)].size()),
                .max_draft_tokens = 2,
            };
        }
        std::vector<int32_t> ot(20u * 2u, -1), oc(20u, -1);
        std::vector<float> ocf(20u * 2u, 0.0f);
        mtp->propose_slots(draft::Source::neural, over_reqs, ot, ocf, oc, 2, stream);
        SEPPIA_TEST_CHECK(has_note("mtp_batch_slot_chunk_fallback"));
        SEPPIA_TEST_EQ(oc[0], 0);
        SEPPIA_TEST_EQ(oc[1], 0);
        SEPPIA_TEST_EQ(oc[2], 2);
    }

    {
        mtp->reset_slot(2, stream);
        mtp->observe_slot(2, 0, prompts[2], taps[2].get(), stream);
        draft::ProposeSlot near_end{
            .slot_id = 2,
            .anchor_token_id = 33,
            .token_pos = mtp->max_ctx() - 1,
            .max_draft_tokens = 4,
        };
        std::vector<int32_t> ot(4, -1), oc(1, -1);
        std::vector<float> ocf(4, 0.0f);
        mtp->propose_slots(draft::Source::neural, std::span<const draft::ProposeSlot>(&near_end, 1),
                           ot, ocf, oc, 4, stream);
        SEPPIA_TEST_CHECK(oc[0] <= 2);
    }

    {
        perf::state().reset_request();
        mtp->warm_slots(warm_buckets, 4, stream, std::size_t{1} << 40);
        SEPPIA_TEST_CHECK(has_note("graph_warm_clamped"));
    }

    {
        draft::Settings hyb_st = st;
        auto hyb = rt.make_native_drafter(draft::Kind::hybrid, hyb_st, 64);
        hyb->init_slots(4, 4, stream);
        hyb->observe_slot(0, 0, prompts[0], taps[0].get(), stream);
        draft::ProposeSlot ps{
            .slot_id = 0,
            .anchor_token_id = 42,
            .token_pos = static_cast<int>(prompts[0].size()),
            .max_draft_tokens = 3,
        };
        const auto h =
            hyb->propose_slots_begin(draft::Source::neural,
                                     std::span<const draft::ProposeSlot>(&ps, 1), 3, stream);
        SEPPIA_TEST_CHECK(h.draft_tokens_dev != nullptr);
        std::vector<int32_t> ot(3, -1), oc(1, 0);
        std::vector<float> ocf(3, 0.0f);
        hyb->propose_slots_end(h, ot, ocf, oc, 3, stream);
        SEPPIA_TEST_EQ(oc[0], 3);
    }

    {
        perf::state().reset_request();
#ifdef _WIN32
        _putenv_s("SEPPIA_HOST_PIN_LIMIT_MB", "0");
#else
        setenv("SEPPIA_HOST_PIN_LIMIT_MB", "0", 1);
#endif
        models::RuntimeConfig host_cfg = make_runtime_cfg(gguf_path, ctx, m, true);
        q4::Qwen4Runtime rt_host(host_cfg, edit::Plan{});
#ifdef _WIN32
        _putenv_s("SEPPIA_HOST_PIN_LIMIT_MB", "");
#else
        unsetenv("SEPPIA_HOST_PIN_LIMIT_MB");
#endif
        rt_host.init_batch_pool(models::PoolConfig{.max_slots = 2, .reserved_kv_pages = 4, .initial_kv_pages = 4});
        auto d_host = rt_host.make_native_drafter(draft::Kind::mtp, st, 64);
        d_host->init_slots(2, 0, rt_host.stream());
        d_host->observe_slot(0, 0, prompts[0], taps[0].get(), rt_host.stream());
        draft::ProposeSlot ps{
            .slot_id = 0,
            .anchor_token_id = 12,
            .token_pos = static_cast<int>(prompts[0].size()),
            .max_draft_tokens = 2,
        };
        std::vector<int32_t> ot(2, -1), oc(1, 0);
        std::vector<float> ocf(2, 0.0f);
        d_host->propose_slots(draft::Source::neural, std::span<const draft::ProposeSlot>(&ps, 1),
                              ot, ocf, oc, 2, rt_host.stream());
        SEPPIA_TEST_CHECK(has_note("mtp_batch_embed_host"));
        SEPPIA_TEST_EQ(oc[0], 2);
    }

    {
        perf::state().reset_request();
#ifdef _WIN32
        _putenv_s("SEPPIA_HOST_PIN_LIMIT_MB", "0");
#else
        setenv("SEPPIA_HOST_PIN_LIMIT_MB", "0", 1);
#endif
        auto d_unpin = rt.make_native_drafter(draft::Kind::mtp, st, 64);
        d_unpin->init_slots(2, 0, stream);
#ifdef _WIN32
        _putenv_s("SEPPIA_HOST_PIN_LIMIT_MB", "");
#else
        unsetenv("SEPPIA_HOST_PIN_LIMIT_MB");
#endif
        SEPPIA_TEST_CHECK(has_note("unpinned_host"));
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    const bool fast = (argc > 1 && std::strcmp(argv[1], "--fast") == 0);
    return seppia::test::run("qwen4_mtp_batch", [&] {
        GpuContext ctx;
        const ModelConfig m = make_tiny_qwen4_config();
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        TempFileGuard tmp{std::filesystem::temp_directory_path() /
                          ("seppia_tiny_qwen4_mtp_" + std::to_string(stamp) + ".gguf")};
        write_tiny_qwen4_mtp_gguf(tmp.path, m);

        run_mtp_batch_tests(ctx, tmp.path, m, true);
        CUDA_CHECK(cudaDeviceSynchronize());

        VramScope vram;
        run_mtp_batch_tests(ctx, tmp.path, m, fast);
        vram.check_clean("qwen4_mtp_batch");
        std::printf("PASS qwen4_mtp_batch (fast=%d, VramScope clean)\n", int(fast));
    });
}
