#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "models/common/weight_helpers.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {
kernels::gdn::Shape batch_gdn_shape(const ModelConfig& model, std::size_t num_gdn_layers,
                                    std::size_t l2_bytes, kernels::gdn::HeadMap head_map) noexcept {
    kernels::gdn::Shape shape{
        .k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads,
        .v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads,
        .head_dim = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim,
        .conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model.rms_norm_eps,
        .head_map = head_map,
    };
    const std::size_t total_b =
        num_gdn_layers * (shape.recurrent_state_elems() + shape.conv_state_elems()) * sizeof(float);
    shape.persist_state_l2 = l2_bytes > 0 && total_b * 10u <= l2_bytes * 9u;
    return shape;
}


void shift_ple_prev(std::array<int32_t, k_max_ple_ngram - 1>& prev, int n_prev,
                    std::span<const int32_t> tokens) noexcept {
    if (n_prev <= 0 || tokens.empty()) return;
    const int clamped = std::min(n_prev, k_max_ple_ngram - 1);
    const int take = std::min(clamped, static_cast<int>(tokens.size()));
    const int keep = clamped - take;
    for (int i = 0; i < keep; ++i) {
        prev[static_cast<std::size_t>(i)] = prev[static_cast<std::size_t>(i + take)];
    }
    for (int i = 0; i < take; ++i) {
        prev[static_cast<std::size_t>(keep + i)] =
            tokens[tokens.size() - static_cast<std::size_t>(take - i)];
    }
}

}  // namespace

std::size_t Qwen4Runtime::measure_batch_scratch_bytes(int max_rows) const {
    if (max_rows <= 0) return 4096;
    nn::Ctx m = nn::Ctx::measure();
    BatchRequest dummy{};
    dummy.bucket_slots = std::min(max_rows, state_->max_slots);
    dummy.verify_bucket_rows = max_rows > dummy.bucket_slots ? max_rows : 0;
    dummy.active_slots = dummy.bucket_slots;
    dummy.total_rows = max_rows;
    BatchGraphKey key{};
    key.bucket_slots = dummy.bucket_slots;
    key.verify_bucket_rows = dummy.verify_bucket_rows;
    key.record_taps = num_taps_ > 0;
    key.kv_format = state_->kv_fmt;
    key.sparse_qsa = true;
    key.use_uva_ple = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    emit_batch_full(m, dummy, key);
    return std::max(m.total_bytes(), std::size_t{4096});
}

void Qwen4Runtime::emit_batch_full(nn::Ctx& c, const BatchRequest& req,
                                   const BatchGraphKey& key) const {
    const int B = key.bucket_slots;
    const int R = key.verify_bucket_rows > 0 ? key.verify_bucket_rows : key.bucket_slots;
    const bool is_spec = key.verify_bucket_rows > 0;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int full_iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int idx_q_heads = model_.indexer_q_heads > 0 ? model_.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = idx_budget / idx_ratio;
    const kernels::attn::GqaShape gqa_shape{q_heads, kv_heads, head_dim};
    const SlotInput* const slots_dev = state_->batch_sampler.slot_inputs_dev();
    const bool sealed = kv::is_sealed(state_->kv_fmt);

    if (!c.is_measuring()) {
        kernels::attn::patch_block_tables(state_->dev_block_tables, state_->max_pages_per_slot,
                                          slots_dev, B, c.stream);
    }

    auto hc_state = c.alloc<__nv_bfloat16>(R, hc_dim);
    auto hc_norm = c.alloc<__nv_bfloat16>(R, hc_dim);
    {
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{state_->dev_batch_embed_stage, R, hidden};
        } else {
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            emb_out = emb(c, state_->dev_batch_tokens, R);
        }
        if (!c.is_measuring()) {
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, R, hidden, hc_count,
                                          c.stream);
        }
    }

    uint16_t* const taps_out = (key.record_taps && num_taps_ > 0) ? state_->dev_batch_taps : nullptr;
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;

    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        if (lw.has_ple && state_->has_ple && lw.ple.valid()) {
            const PleParams& pp = weights_->ple_table.params();
            auto psc = c.scope();
            auto ple_emb = c.alloc<__nv_bfloat16>(R, pp.embed_dim);
            if (!c.is_measuring()) {
                if (key.use_uva_ple && weights_->ple_uva_dev_ptr != nullptr) {
                    kernels_q4::ple_uva_gather_dequant_slots(
                        weights_->ple_table.storage(), weights_->ple_uva_dev_ptr,
                        weights_->ple_dev_params, state_->dev_batch_tokens,
                        state_->dev_slot_ple_prev, k_max_ple_ngram, slots_dev, B, R, ple_emb.data,
                        c.stream);
                } else {
                    const weights::Storage st = weights_->ple_table.storage();
                    void* const raw_dev =
                        state_->ple_dev_raw[static_cast<std::size_t>(state_->ple_active_slot)]
                            .data();
                    if (const auto dfmt = model::storage_to_dense(st); dfmt.has_value()) {
                        weights::Dense raw_d{raw_dev, nullptr, nullptr, nullptr,
                                             R * pp.n_heads, pp.head_dim, 0, *dfmt};
                        kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
                    } else {
                        kernels_q4::dequant_ple_scalar(raw_dev, st, weights_->ple_table.fp8_scale(),
                                                       R * pp.embed_dim, ple_emb.data, c.stream);
                    }
                }
            }
            const QuantAct qx_ple = prepare_prefill_act(c, ple_emb, {&lw.ple.key, &lw.ple.value});
            auto pk = run_linear_bf16(c, lw.ple.key, ple_emb, &qx_ple);
            auto pv = run_linear_bf16(c, lw.ple.value, ple_emb, &qx_ple);
            auto pq = c.alloc<__nv_bfloat16>(R, hc_dim);
            auto pg = c.alloc<__nv_bfloat16>(R, hc_dim);
            auto pgn = c.alloc<__nv_bfloat16>(R, hc_dim);
            if (!c.is_measuring()) {
                kernels_q4::grouped_rms_norm_bf16(pk.data, lw.ple.norm_key, pk.data, R, hc_count,
                                                  hidden, model_.rms_norm_eps, c.stream);
                kernels_q4::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, pq.data, R,
                                                  hc_count, hidden, model_.rms_norm_eps, c.stream);
                kernels_q4::ple_gate_value(pk.data, pq.data, pv.data, pg.data, R, hc_count, hidden,
                                           c.stream);
                kernels_q4::grouped_rms_norm_bf16(pg.data, lw.ple.norm_conv, pgn.data, R, hc_count,
                                                  hidden, model_.rms_norm_eps, c.stream);
                if (is_spec) {
                    kernels_q4::ple_dilated_conv1d_deferred_slots(
                        pgn.data, pg.data, lw.ple.conv_w, state_->ple_conv,
                        state_->ple_conv_slot_stride, hc_state.data, state_->batch_ple_conv_in_stash,
                        slots_dev, B, hc_dim, pp.conv_k, pp.ngram_size, c.stream);
                } else {
                    kernels_q4::ple_dilated_conv1d_slots(
                        pgn.data, pg.data, lw.ple.conv_w, state_->ple_conv,
                        state_->ple_conv_slot_stride, hc_state.data, slots_dev, B, hc_dim,
                        pp.conv_k, pp.ngram_size, c.stream);
                }
            }
            hc_norm_valid = false;
            hc_q8_valid = false;
        }

        const int prev_slot =
            (il > 0) ? tap_slot_[static_cast<std::size_t>(il - 1)] : -1;
        uint16_t* const attn_taps = (prev_slot >= 0) ? taps_out : nullptr;

        {
            auto sc = c.scope();
            auto inj = c.alloc<float>(R, hc_count);
            bool x_q8_ready = false;
            auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                                hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                              : nn::Tensor<const __nv_bfloat16>{},
                                inj.data, hc_q8_valid, false, attn_taps, num_taps_, prev_slot,
                                x_q8_ready);
            auto attn_out = c.alloc<__nv_bfloat16>(R, hidden);
            if (!lw.full_attn) {
                auto gsc = c.scope();
                const int gdn_idx = gdn_index(il, full_iv);
                const auto gi = static_cast<std::size_t>(gdn_idx);
                const kernels::gdn::Shape gshape =
                    batch_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes,
                                    lw.gdn.head_map);
                const int qkv_dim = gshape.qkv_dim();
                const int val_dim = gshape.value_dim();
                const int key_dim = gshape.key_dim();
                const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
                const bool merged_qkvz_ba = merged_qkvz && lw.gdn.qkv_z_has_ba;
                const bool merged_ba = (lw.gdn.ba.data != nullptr);
                const QuantAct qx_gdn = prepare_prefill_act(
                    c, x,
                    {merged_qkvz ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                     merged_qkvz ? nullptr : &lw.gdn.z,
                     merged_qkvz_ba ? nullptr : (merged_ba ? &lw.gdn.ba : &lw.gdn.b),
                     (merged_qkvz_ba || merged_ba) ? nullptr : &lw.gdn.a});
                const __nv_bfloat16* qkv_in = nullptr;
                const __nv_bfloat16* z_in = nullptr;
                int qkv_stride = qkv_dim;
                int z_stride = val_dim;
                int ba_stride = merged_ba ? (2 * gshape.v_heads) : gshape.v_heads;
                nn::Tensor<__nv_bfloat16> ba{};
                nn::Tensor<__nv_bfloat16> b_t{};
                nn::Tensor<__nv_bfloat16> a_t{};
                if (merged_qkvz) {
                    auto qkvz = run_linear_bf16(c, lw.gdn.qkv_z, x, &qx_gdn);
                    const int rs = qkv_dim + val_dim + (merged_qkvz_ba ? 2 * gshape.v_heads : 0);
                    qkv_in = qkvz.data;
                    z_in = qkvz.data ? (qkvz.data + qkv_dim) : nullptr;
                    qkv_stride = rs;
                    z_stride = rs;
                    if (merged_qkvz_ba) {
                        ba = {qkvz.data ? (qkvz.data + qkv_dim + val_dim) : nullptr, R,
                              2 * gshape.v_heads};
                        ba_stride = rs;
                        if (is_spec && !c.is_measuring()) {
                            CUDA_CHECK(cudaMemcpy2DAsync(
                                state_->batch_gdn_ba_stash[gi],
                                static_cast<std::size_t>(2 * gshape.v_heads) * sizeof(__nv_bfloat16),
                                ba.data, static_cast<std::size_t>(rs) * sizeof(__nv_bfloat16),
                                static_cast<std::size_t>(2 * gshape.v_heads) * sizeof(__nv_bfloat16),
                                static_cast<std::size_t>(R), cudaMemcpyDeviceToDevice, c.stream));
                        }
                    }
                } else {
                    auto qkv = run_linear_bf16(c, lw.gdn.qkv, x, &qx_gdn);
                    auto z = run_linear_bf16(c, lw.gdn.z, x, &qx_gdn);
                    qkv_in = qkv.data;
                    z_in = z.data;
                }
                if (!merged_qkvz_ba) {
                    if (merged_ba) {
                        if (is_spec) {
                            __nv_bfloat16* const ba_ptr =
                                gi < state_->batch_gdn_ba_stash.size()
                                    ? state_->batch_gdn_ba_stash[gi]
                                    : nullptr;
                            ba = {ba_ptr, R, 2 * gshape.v_heads};
                            run_linear_bf16(c, lw.gdn.ba, x, ba, &qx_gdn);
                        } else {
                            ba = run_linear_bf16(c, lw.gdn.ba, x, &qx_gdn);
                        }
                    } else if (is_spec) {
                        const int max_rows =
                            std::max(state_->max_slots, state_->fitted_spec_verify_rows);
                        __nv_bfloat16* const ba_ptr =
                            gi < state_->batch_gdn_ba_stash.size()
                                ? state_->batch_gdn_ba_stash[gi]
                                : nullptr;
                        b_t = {ba_ptr, R, gshape.v_heads};
                        a_t = {ba_ptr ? (ba_ptr + static_cast<std::size_t>(max_rows) *
                                                      static_cast<std::size_t>(gshape.v_heads))
                                      : nullptr,
                               R, gshape.v_heads};
                        run_linear_bf16(c, lw.gdn.b, x, b_t, &qx_gdn);
                        run_linear_bf16(c, lw.gdn.a, x, a_t, &qx_gdn);
                    } else {
                        b_t = run_linear_bf16(c, lw.gdn.b, x, &qx_gdn);
                        a_t = run_linear_bf16(c, lw.gdn.a, x, &qx_gdn);
                    }
                }
                __nv_bfloat16* const qkv_stash_ptr =
                    gi < state_->batch_gdn_qkv_stash.size() ? state_->batch_gdn_qkv_stash[gi]
                                                            : nullptr;
                nn::Tensor<__nv_bfloat16> qkv_conv =
                    is_spec ? nn::Tensor<__nv_bfloat16>{qkv_stash_ptr, R, qkv_dim}
                            : c.alloc<__nv_bfloat16>(R, qkv_dim);
                auto core_out = c.alloc<__nv_bfloat16>(R, val_dim);
                if (!c.is_measuring()) {
                    const __nv_bfloat16* const a_ptr =
                        (merged_ba || merged_qkvz_ba) ? (ba.data + gshape.v_heads) : a_t.data;
                    const __nv_bfloat16* const b_ptr =
                        (merged_ba || merged_qkvz_ba) ? ba.data : b_t.data;
                    if (is_spec) {
                        kernels::gdn::conv1d_silu_deferred_slots(
                            qkv_in, qkv_stride, lw.gdn.conv_w, state_->gdn_conv[gi],
                            state_->gdn_conv_slot_stride, qkv_conv.data,
                            state_->batch_gdn_conv_in_stash[gi], slots_dev, B, qkv_dim,
                            gshape.conv_k, c.stream);
                        kernels::gdn::recurrent_step_deferred_norm_gated_slots(
                            gshape, qkv_conv.data, qkv_conv.data + key_dim,
                            qkv_conv.data + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                            lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, state_->gdn_rec[gi],
                            state_->gdn_rec_slot_stride, z_in, z_stride, lw.gdn.norm_w,
                            core_out.data, nullptr, nullptr, state_->batch_gdn_norm_counters,
                            slots_dev, B, R, c.stream, ba_stride);
                    } else {
                        kernels::gdn::conv1d_silu_slots(
                            qkv_in, qkv_stride, lw.gdn.conv_w, state_->gdn_conv[gi],
                            state_->gdn_conv_slot_stride, qkv_conv.data, slots_dev, B, qkv_dim,
                            gshape.conv_k, c.stream);
                        kernels::gdn::recurrent_step_fused_norm_gated_slots(
                            gshape, qkv_conv.data, qkv_conv.data + key_dim,
                            qkv_conv.data + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                            lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, state_->gdn_rec[gi],
                            state_->gdn_rec_slot_stride, z_in, z_stride, lw.gdn.norm_w,
                            core_out.data, nullptr, nullptr, state_->batch_gdn_norm_counters,
                            slots_dev, B, c.stream, ba_stride);
                    }
                }
                run_linear_bf16(c, lw.gdn.out, core_out, attn_out);
            } else {
                auto qsc = c.scope();
                const int full_idx = full_attn_index(il, full_iv);
                const auto fi = static_cast<std::size_t>(full_idx);
                const int qg_dim = q_heads * head_dim * 2;
                const int kv_dim = kv_heads * head_dim;
                const int idx_q_dim = idx_q_heads * idx_hd;
                const int idx_k_dim = idx_kv_heads * idx_hd;
                const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
                const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
                const QuantAct qx_qsa = prepare_prefill_act(
                    c, x,
                    {merged_qkv ? &lw.qsa.qkv : &lw.qsa.q,
                     merged_qkv ? nullptr : &lw.qsa.k,
                     merged_qkv ? nullptr : &lw.qsa.v,
                     merged_idx_qk ? &lw.qsa.idx_qk : (key.sparse_qsa ? &lw.qsa.idx_q : nullptr),
                     merged_idx_qk ? nullptr : &lw.qsa.idx_k});
                const __nv_bfloat16* qg_ptr = nullptr;
                const __nv_bfloat16* k_src_ptr = nullptr;
                const __nv_bfloat16* v_src_ptr = nullptr;
                int qg_rs = qg_dim;
                int k_rs = kv_dim;
                int v_rs = kv_dim;
                auto k_buf = c.alloc<__nv_bfloat16>(R, kv_dim);
                auto v_buf = c.alloc<__nv_bfloat16>(R, kv_dim);
                if (merged_qkv) {
                    auto qkv = run_linear_bf16(c, lw.qsa.qkv, x, &qx_qsa);
                    const int s = qg_dim + 2 * kv_dim;
                    qg_ptr = qkv.data;
                    k_src_ptr = qkv.data ? (qkv.data + qg_dim) : nullptr;
                    v_src_ptr = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
                    qg_rs = s;
                    k_rs = s;
                    v_rs = s;
                } else {
                    auto qg = run_linear_bf16(c, lw.qsa.q, x, &qx_qsa);
                    run_linear_bf16(c, lw.qsa.k, x, k_buf, &qx_qsa);
                    run_linear_bf16(c, lw.qsa.v, x, v_buf, &qx_qsa);
                    qg_ptr = qg.data;
                    k_src_ptr = k_buf.data;
                    v_src_ptr = v_buf.data;
                }
                nn::Tensor<__nv_bfloat16> q_idx{};
                nn::Tensor<__nv_bfloat16> k_idx{state_->batch_qsa_k_idx_stash[fi], R, idx_k_dim};
                const __nv_bfloat16* idx_src_ptr = nullptr;
                int idx_src_rs = idx_q_dim;
                if (merged_idx_qk) {
                    auto qki = run_linear_bf16(c, lw.qsa.idx_qk, x, &qx_qsa);
                    idx_src_ptr = qki.data;
                    idx_src_rs = idx_q_dim + idx_k_dim;
                    if (key.sparse_qsa) q_idx = c.alloc<__nv_bfloat16>(R, idx_q_dim);
                } else {
                    if (key.sparse_qsa) {
                        q_idx = run_linear_bf16(c, lw.qsa.idx_q, x, &qx_qsa);
                        idx_src_ptr = q_idx.data;
                    }
                    run_linear_bf16(c, lw.qsa.idx_k, x, k_idx, &qx_qsa);
                }
                auto q_buf = c.alloc<__nv_bfloat16>(R, q_heads * head_dim);
                nn::Tensor<int32_t> sel_blocks{};
                nn::Workspace sel_ws{};
                if (key.sparse_qsa && top_blocks > 0) {
                    sel_blocks = c.alloc<int32_t>(R, top_blocks);
                    sel_ws = c.alloc_ws(kernels::attn::qsa_index_select_slots_scratch_bytes(
                        R, state_->max_qsa_blocks));
                }
                auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_paged_scratch_bytes(R, gqa_shape));
                auto gqa_out = c.alloc<__nv_bfloat16>(R, q_heads * head_dim);
                if (!c.is_measuring()) {
                    kernels_q4::qsa_qkv_prep_slots_bf16(
                        qg_ptr, qg_rs, k_src_ptr, k_rs, v_src_ptr, v_rs, lw.qsa.q_norm,
                        lw.qsa.k_norm, q_buf.data, k_buf.data, v_buf.data, slots_dev, B, R, q_heads,
                        kv_heads, head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta,
                        true, c.stream);
                    const bool copy_k_idx = merged_idx_qk;
                    if (key.sparse_qsa || copy_k_idx) {
                        kernels_q4::qsa_idx_prep_slots_bf16(
                            idx_src_ptr, idx_src_rs, lw.qsa.idx_q_norm,
                            key.sparse_qsa ? q_idx.data : nullptr,
                            copy_k_idx ? k_idx.data : nullptr, slots_dev, B, R, idx_q_heads,
                            idx_kv_heads, idx_hd, rotary_dim, model_.rms_norm_eps,
                            model_.rope_theta, key.sparse_qsa, copy_k_idx, c.stream);
                    }
                    kernels::attn::GqaPackKvSlots pk{};
                    pk.format = state_->kv_fmt;
                    pk.k = k_buf.data;
                    pk.v = v_buf.data;
                    pk.slots_dev = slots_dev;
                    pk.bucket_slots = B;
                    pk.max_rows = R;
                    pk.block_tables = state_->dev_block_tables;
                    pk.max_pages_per_slot = state_->max_pages_per_slot;
                    pk.k_cache = state_->kv_k[full_idx];
                    pk.v_cache = state_->kv_v[full_idx];
                    pk.k_page_stride_bytes = state_->kv_k_page_stride;
                    pk.v_page_stride_bytes = state_->kv_v_page_stride;
                    pk.k_sink_base = state_->kv_k_sink[full_idx];
                    pk.v_sink_base = state_->kv_v_sink[full_idx];
                    pk.sink_slot_stride_bytes = state_->sink_slot_stride;
                    pk.k_win_base = state_->kv_k_win[full_idx];
                    pk.v_win_base = state_->kv_v_win[full_idx];
                    pk.win_slot_stride_bytes = state_->win_slot_stride;
                    pk.seal_kv_stash = (is_spec && sealed) ? state_->batch_seal_kv_stash[fi] : nullptr;
                    pk.shape = gqa_shape;
                    kernels::attn::gqa_pack_kv_slots(pk, c.stream);

                    if (key.sparse_qsa && top_blocks > 0) {
                        kernels::attn::QsaIndexSelectSlots sel{};
                        sel.q_idx = q_idx.data;
                        sel.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                        sel.block_tables = state_->dev_block_tables;
                        sel.max_pages_per_slot = state_->max_pages_per_slot;
                        sel.slots_dev = slots_dev;
                        sel.bucket_slots = B;
                        sel.max_rows = R;
                        sel.q_heads = idx_q_heads;
                        sel.head_dim = idx_hd;
                        sel.compress_ratio = idx_ratio;
                        sel.budget_tokens = idx_budget;
                        sel.max_blocks = state_->max_qsa_blocks;
                        sel.read_only_verify = is_spec;
                        sel.scratch = sel_ws.data;
                        sel.scratch_bytes = sel_ws.bytes;
                        sel.selected_blocks = sel_blocks.data;
                        sel.selected_counts = nullptr;
                        sel.sort_output = false;
                        kernels::attn::qsa_index_select_slots(sel, c.stream);
                    }

                    kernels::attn::GqaDecodePaged dec{};
                    dec.q = q_buf.data;
                    dec.gate = qg_ptr ? (qg_ptr + head_dim) : nullptr;
                    dec.gate_head_stride = 2 * head_dim;
                    dec.gate_row_stride = qg_rs;
                    dec.format = state_->kv_fmt;
                    dec.k_cache = state_->kv_k[full_idx];
                    dec.v_cache = state_->kv_v[full_idx];
                    dec.aux_cache = state_->kv_aux[full_idx];
                    dec.k_page_stride_bytes = state_->kv_k_page_stride;
                    dec.v_page_stride_bytes = state_->kv_v_page_stride;
                    dec.aux_page_stride_bytes = state_->kv_aux_page_stride;
                    dec.k_sink_base = state_->kv_k_sink[full_idx];
                    dec.v_sink_base = state_->kv_v_sink[full_idx];
                    dec.sink_slot_stride_bytes = state_->sink_slot_stride;
                    dec.k_win_base = state_->kv_k_win[full_idx];
                    dec.v_win_base = state_->kv_v_win[full_idx];
                    dec.win_slot_stride_bytes = state_->win_slot_stride;
                    dec.seal_kv_stash = (is_spec && sealed) ? state_->batch_seal_kv_stash[fi] : nullptr;
                    dec.block_tables = state_->dev_block_tables;
                    dec.max_pages_per_slot = state_->max_pages_per_slot;
                    dec.slots_dev = slots_dev;
                    dec.bucket_slots = B;
                    dec.max_rows = R;
                    dec.selected_blocks = (key.sparse_qsa && top_blocks > 0) ? sel_blocks.data : nullptr;
                    dec.top_blocks = (key.sparse_qsa && top_blocks > 0) ? top_blocks : 0;
                    dec.compress_ratio = idx_ratio;
                    dec.budget_tokens = idx_budget;
                    dec.read_only_verify = is_spec;
                    dec.scratch = dec_ws.data;
                    dec.scratch_bytes = dec_ws.bytes;
                    dec.out = gqa_out.data;
                    dec.shape = gqa_shape;
                    dec.sms = cfg_.facts.sms;
                    kernels::attn::gqa_decode_paged(dec, c.stream);
                }
                run_linear_bf16(c, lw.qsa.o, gqa_out, attn_out);
            }
            hc_q8_valid = false;
            if (!c.is_measuring()) {
                kernels_q4::hc_post_combine(hc_state.data, nullptr, attn_out.data, nullptr, nullptr,
                                            inj.data, lw.hc_mlp.norm, hc_norm.data, R, hidden,
                                            hc_count, model_.rms_norm_eps, c.stream);
            }
            hc_norm_valid = true;
        }

        {
            auto sc = c.scope();
            auto inj = c.alloc<float>(R, hc_count);
            bool x_q8_ready = false;
            auto x = run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj.data, false, false, nullptr, 0,
                                -1, x_q8_ready);
            const float* const next_nw = next_layer_norm_w(il, model_.num_layers, true);
            bool next_q8 = false;
            const edit::Visit mlp_edit = edit_plan_.mlp_at(il);
            const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
            run_moe_and_combine(c, lw, x, x_q8_ready, hc_state, inj.data, next_nw,
                                next_nw ? hc_norm : nn::Tensor<__nv_bfloat16>{}, false, next_q8,
                                false, cvec_dir);
            hc_norm_valid = (next_nw != nullptr);
            hc_q8_valid = false;
        }
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (last_slot >= 0) ? taps_out : nullptr;
    bool dummy_q8 = false;
    auto final_h = run_hc_mix(c, weights_->hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, false, false, head_taps, num_taps_, last_slot, dummy_q8);
    make_lm_head().forward(c, final_h, {state_->dev_batch_logits, R, model_.vocab_size});

    if (!c.is_measuring()) {
        state_->batch_sampler.emit_apply_and_sample(state_->dev_batch_logits, model_.vocab_size,
                                                    req, c.stream);
        const int32_t* const accepted_dev = state_->batch_sampler.slot_accepted_tokens_dev();
        if (is_spec && state_->num_gdn > 0) {
            kernels::gdn::HeadMap hm = kernels::gdn::HeadMap::grouped;
            for (const LayerWeights& lw : weights_->layers) {
                if (!lw.full_attn) {
                    hm = lw.gdn.head_map;
                    break;
                }
            }
            const kernels::gdn::Shape gshape =
                batch_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, hm);
            kernels::gdn::commit_all_layers_slots(gshape, state_->dev_batch_gdn_commit_descs,
                                                  state_->num_gdn, slots_dev, accepted_dev, B,
                                                  c.stream);
        }
        if (is_spec && state_->has_ple && state_->batch_ple_conv_in_stash != nullptr) {
            kernels_q4::ple_dilated_conv1d_commit_slots(
                state_->batch_ple_conv_in_stash, state_->ple_conv, state_->ple_conv_slot_stride,
                hc_dim, slots_dev, accepted_dev, B, c.stream);
        }
        if (state_->num_full > 0) {
            kernels::attn::QsaIndexAppendSlots qas{};
            qas.layers = state_->num_full;
            qas.tail_slot_stride_elems = state_->qsa_tail_slot_stride;
            qas.block_tables = state_->dev_block_tables;
            qas.max_pages_per_slot = state_->max_pages_per_slot;
            qas.slots_dev = slots_dev;
            qas.slot_accepted_dev = accepted_dev;
            qas.bucket_slots = B;
            qas.norm_eps = model_.rms_norm_eps;
            qas.rotary_dim = rotary_dim;
            qas.rope_theta = model_.rope_theta;
            qas.head_dim = idx_hd;
            qas.compress_ratio = idx_ratio;
            for (int il = 0; il < model_.num_layers; ++il) {
                const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
                if (!lw.full_attn) continue;
                const int f = full_attn_index(il, full_iv);
                qas.k_raw[f] = state_->batch_qsa_k_idx_stash[static_cast<std::size_t>(f)];
                qas.k_norm_weight[f] = lw.qsa.idx_k_norm;
                qas.k_raw_tail_base[f] = state_->qsa_k_tail[f];
                qas.k_pool_fp8[f] = state_->qsa_k_pool[f];
            }
            kernels::attn::qsa_index_append_slots(qas, c.stream);

            if (sealed) {
                if (is_spec) {
                    kernels::attn::GqaSealCommitSlots sc{};
                    sc.layers = state_->num_full;
                    sc.slots_dev = slots_dev;
                    sc.slot_accepted_dev = accepted_dev;
                    sc.bucket_slots = B;
                    sc.sink_slot_stride_bytes = state_->sink_slot_stride;
                    sc.win_slot_stride_bytes = state_->win_slot_stride;
                    sc.shape = gqa_shape;
                    for (int f = 0; f < state_->num_full; ++f) {
                        sc.seal_kv_stash[f] = state_->batch_seal_kv_stash[static_cast<std::size_t>(f)];
                        sc.k_sink_base[f] = state_->kv_k_sink[f];
                        sc.v_sink_base[f] = state_->kv_v_sink[f];
                        sc.k_win_base[f] = state_->kv_k_win[f];
                        sc.v_win_base[f] = state_->kv_v_win[f];
                    }
                    kernels::attn::gqa_seal_commit_slots(sc, c.stream);
                }
                kernels::attn::GqaSealStepSlots ss{};
                ss.format = state_->kv_fmt;
                ss.layers = state_->num_full;
                ss.slots_dev = slots_dev;
                ss.slot_accepted_dev = accepted_dev;
                ss.bucket_slots = B;
                ss.block_tables = state_->dev_block_tables;
                ss.max_pages_per_slot = state_->max_pages_per_slot;
                ss.k_page_stride_bytes = state_->kv_k_page_stride;
                ss.v_page_stride_bytes = state_->kv_v_page_stride;
                ss.aux_page_stride_bytes = state_->kv_aux_page_stride;
                ss.win_slot_stride_bytes = state_->win_slot_stride;
                ss.shape = gqa_shape;
                for (int f = 0; f < state_->num_full; ++f) {
                    ss.k_cache[f] = state_->kv_k[f];
                    ss.v_cache[f] = state_->kv_v[f];
                    ss.aux_cache[f] = state_->kv_aux[f];
                    ss.k_win_base[f] = state_->kv_k_win[f];
                    ss.v_win_base[f] = state_->kv_v_win[f];
                }
                kernels::attn::gqa_seal_step_slots(ss, c.stream);
            }
        }
    }
}

BatchResult Qwen4Runtime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "qwen4::step_batch: init_batch_pool not called");
    const int B = req.bucket_slots;
    const int R = req.verify_bucket_rows > 0 ? req.verify_bucket_rows : B;
    SEPPIA_CHECK(B >= 1 && B <= state_->max_slots && R >= B && R <= state_->batch_logits_rows,
                 "qwen4::step_batch: bucket dimensions out of range");

    Stream s = stream_.get();
    state_->batch_sampler.stage_request(req, s);

    std::memset(state_->host_batch_tokens_pinned, 0, static_cast<std::size_t>(R) * sizeof(int32_t));
    int max_seq_end = 0;
    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        if (si.slot_id < 0) continue;
        state_->host_batch_tokens_pinned[si.offset_rows] = si.token_id;
        const int draft_base = si.offset_rows - b;
        for (int j = 0; j < si.draft_tokens; ++j) {
            state_->host_batch_tokens_pinned[si.offset_rows + 1 + j] =
                req.draft_token_ids[static_cast<std::size_t>(draft_base + j)];
        }
        max_seq_end = std::max(max_seq_end, si.seq_tokens + 1 + si.draft_tokens);
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                               static_cast<std::size_t>(R) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));

    if (weights_->embed_on_host && state_->dev_batch_embed_stage != nullptr) {
        const std::size_t rb = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        const auto* base = static_cast<const std::byte*>(weights_->embed.data);
        for (int r = 0; r < R; ++r) {
            const int32_t id = std::clamp(state_->host_batch_tokens_pinned[r], 0,
                                          model_.vocab_size - 1);
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_batch_embed_stage + static_cast<std::size_t>(r) * model_.hidden,
                base + static_cast<std::size_t>(id) * rb, rb, cudaMemcpyHostToDevice, s));
        }
    }

    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (ple_uva) {
        const int n_prev = std::min(k_max_ple_ngram - 1,
                                    std::max(0, weights_->ple_table.params().ngram_size - 1));
        for (int b = 0; b < req.active_slots; ++b) {
            const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            if (si.slot_id < 0) continue;
            int32_t* dst = state_->host_slot_ple_prev_pinned +
                           static_cast<std::size_t>(si.slot_id) * k_max_ple_ngram;
            const auto& src = state_->host_slot_ple_prev[static_cast<std::size_t>(si.slot_id)];
            for (int i = 0; i < n_prev; ++i) dst[i] = src[static_cast<std::size_t>(i)];
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_slot_ple_prev, state_->host_slot_ple_prev_pinned,
            static_cast<std::size_t>(state_->max_slots) * k_max_ple_ngram * sizeof(int32_t),
            cudaMemcpyHostToDevice, s));
    } else if (state_->has_ple) {
        const PleParams& pp = weights_->ple_table.params();
        const int n_prev = std::min(k_max_ple_ngram - 1, std::max(0, pp.ngram_size - 1));
        std::vector<int32_t> row_ids(static_cast<std::size_t>(R) * static_cast<std::size_t>(pp.n_heads),
                                     0);
        for (int b = 0; b < req.active_slots; ++b) {
            const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            if (si.slot_id < 0) continue;
            const int cnt = 1 + si.draft_tokens;
            const auto& prev = state_->host_slot_ple_prev[static_cast<std::size_t>(si.slot_id)];
            hash_tokens(
                pp,
                std::span<const int32_t>(state_->host_batch_tokens_pinned + si.offset_rows,
                                         static_cast<std::size_t>(cnt)),
                std::span<const int32_t>(prev.data(), static_cast<std::size_t>(n_prev)),
                std::span<int32_t>(
                    row_ids.data() + static_cast<std::size_t>(si.offset_rows) * pp.n_heads,
                    static_cast<std::size_t>(cnt) * pp.n_heads));
        }
        if (state_->ple_host_in_flight[0]) {
            cuda::sync_stage(state_->ple_host_done[0]);
            state_->ple_host_in_flight[0] = false;
        }
        weights_->ple_table.gather_rows_raw(row_ids, state_->ple_host_ring[0].data());
        state_->ple_dev_raw[0].copy_from_host_async(
            state_->ple_host_ring[0].data(), row_ids.size() * state_->ple_row_bytes, s);
        state_->ple_active_slot = 0;
    }

    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int top_blocks = idx_budget / idx_ratio;
    const bool sparse_qsa = top_blocks > 0 && (max_seq_end / idx_ratio) > top_blocks;

    BatchGraphKey key{};
    key.sampler = state_->batch_sampler.select_graph_key(req, false, false);
    key.bucket_slots = B;
    key.verify_bucket_rows = req.verify_bucket_rows;
    key.record_taps = req.record_taps && num_taps_ > 0;
    key.kv_format = state_->kv_fmt;
    key.sparse_qsa = sparse_qsa;
    key.moe_cache_active = weights_->moe_cache_live_slots > 0;
    key.use_uva_ple = ple_uva;

    bool was_capture = false;
    const bool use_graph = req.allow_graph && graphs_enabled_ && !key.sampler.has_modifiers &&
                           (!state_->has_ple || ple_uva);
    if (use_graph) {
        const auto r = model::capture_or_replay(batch_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), s);
            emit_batch_full(c, req, key);
        });
        was_capture = (r.status == model::GraphReplay::captured);
        if (r.status == model::GraphReplay::fallback) {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), s);
            emit_batch_full(c, req, key);
        }
        model::record_graph_result(
            req.is_spec_verify() ? perf::state().spec_graph : perf::state().decode_graph, r);
    } else {
        if (!graphs_enabled_) {
            (req.is_spec_verify() ? perf::state().spec_graph : perf::state().decode_graph)
                .hit(false, "disabled by config", false);
        } else if (req.allow_graph) {
            perf::state().note("batch_graph_bypass",
                               key.sampler.has_modifiers ? "per-slot penalties/biases active"
                                                         : "PLE without UVA");
        }
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit_batch_full(c, req, key);
    }

    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        if (si.slot_id >= 0 && si.new_page_id >= 0 && si.new_logical_page >= 0 &&
            si.new_logical_page < state_->max_pages_per_slot) {
            auto& pages = state_->host_slot_pages[static_cast<std::size_t>(si.slot_id)];
            if (static_cast<int>(pages.size()) <= si.new_logical_page) {
                pages.resize(static_cast<std::size_t>(si.new_logical_page + 1), -1);
            }
            pages[static_cast<std::size_t>(si.new_logical_page)] = si.new_page_id;
        }
    }

    BatchResult res =
        state_->batch_sampler.download_and_commit(req, s, state_->dev_batch_logits, model_.vocab_size);
    res.was_graph_capture = was_capture;
    if (key.record_taps && state_->dev_batch_taps != nullptr) {
        res.verified_taps_bf16_dev = state_->dev_batch_taps;
        res.tap_row_stride_elems = num_taps_ * model_.hidden;
    }

    if (state_->has_ple) {
        const int n_prev = std::min(k_max_ple_ngram - 1,
                                    std::max(0, weights_->ple_table.params().ngram_size - 1));
        for (int b = 0; b < req.active_slots; ++b) {
            const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            const int acc = b < static_cast<int>(res.slot_accepted_tokens.size())
                                ? res.slot_accepted_tokens[static_cast<std::size_t>(b)]
                                : 0;
            if (si.slot_id < 0 || acc <= 0) continue;
            shift_ple_prev(state_->host_slot_ple_prev[static_cast<std::size_t>(si.slot_id)], n_prev,
                           std::span<const int32_t>(state_->host_batch_tokens_pinned + si.offset_rows,
                                                    static_cast<std::size_t>(acc)));
        }
    }
    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        const int acc = b < static_cast<int>(res.slot_accepted_tokens.size())
                            ? res.slot_accepted_tokens[static_cast<std::size_t>(b)]
                            : 0;
        if (si.slot_id >= 0 && acc > 0) {
            state_->host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
        }
    }
    return res;
}

}  // namespace seppia::models::qwen4
