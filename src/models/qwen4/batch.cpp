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
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {

std::size_t Qwen4Runtime::measure_batch_scratch_bytes(int max_rows) const {
    if (max_rows <= 0) return 4096;
    auto measure_one = [&](models::HeadPath head_path, uint16_t top_k) {
        nn::Ctx ctx = nn::Ctx::measure();
        BatchRequest dummy{};
        dummy.bucket_slots = std::min(max_rows, state_->max_slots);
        dummy.verify_bucket_rows = max_rows > dummy.bucket_slots ? max_rows : 0;
        dummy.active_slots = dummy.bucket_slots;
        dummy.total_rows = max_rows;
        BatchGraphKey key{};
        key.sampler.head_path = head_path;
        key.sampler.pruned_top_k = top_k;
        key.bucket_slots = dummy.bucket_slots;
        key.verify_bucket_rows = dummy.verify_bucket_rows;
        key.record_taps = num_taps_ > 0;
        key.kv_format = state_->kv_fmt;
        key.sparse_qsa = true;
        key.use_uva_ple = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
        emit_batch_full(ctx, dummy, key);
        return ctx.total_bytes();
    };
    std::size_t peak = measure_one(models::HeadPath::dense_logits, 0);
    if (can_use_pruned_unembed()) {
        peak = std::max(peak, measure_one(models::HeadPath::pruned_argmax, 1));
        peak = std::max(
            peak, measure_one(models::HeadPath::pruned_topk,
                              static_cast<uint16_t>(kernels::head::pruned::k_max_top_k)));
    }
    if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, max_rows,
                                               kernels::head::pruned::k_max_top_k)) {
        peak = std::max(
            peak, measure_one(models::HeadPath::s8tc_q6k_topk,
                              static_cast<uint16_t>(kernels::head::pruned::k_max_top_k)));
    }
    return std::max(peak, std::size_t{4096});
}

void Qwen4Runtime::emit_batch_full(nn::Ctx& c, const BatchRequest& req,
                                   const BatchGraphKey& key) const {
    const int bucket_slots = key.bucket_slots;
    const int batch_rows = key.verify_bucket_rows > 0 ? key.verify_bucket_rows : key.bucket_slots;
    const bool is_spec = key.verify_bucket_rows > 0;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int full_attn_interval =
        model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int idx_q_heads = model_.indexer_q_heads > 0 ? model_.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_head_dim = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = idx_budget / idx_ratio;
    const kernels::attn::GqaShape gqa_shape{q_heads, kv_heads, head_dim};
    const SlotInput* const slots_dev = state_->batch_sampler.slot_inputs_dev();
    const bool is_sealed = kv::is_sealed(state_->kv_fmt);
    const uint8_t cur_parity = key.gdn_stash_parity & 1u;
    const uint8_t prev_parity = cur_parity ^ 1u;
    const bool l2_persist_on =
        cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;

    if (!c.is_measuring()) {
        kernels::attn::patch_block_tables(state_->dev_block_tables, state_->max_pages_per_slot,
                                          slots_dev, bucket_slots, c.stream);
    }

    auto hc_state = c.alloc<__nv_bfloat16>(batch_rows, hc_dim);
    auto hc_norm = c.alloc<__nv_bfloat16>(batch_rows, hc_dim);
    {
        auto embed_scope = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{state_->dev_batch_embed_stage, batch_rows, hidden};
        } else {
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            emb_out = emb(c, state_->dev_batch_tokens, batch_rows);
        }
        if (!c.is_measuring()) {
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, batch_rows, hidden, hc_count,
                                          c.stream);
        }
    }

    uint16_t* const taps_out = (key.record_taps && num_taps_ > 0) ? state_->dev_batch_taps : nullptr;
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;

    for (int layer_idx = 0; layer_idx < model_.num_layers; ++layer_idx) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(layer_idx)];
        if (lw.has_ple && state_->has_ple && lw.ple.valid()) {
            const PleParams& pp = weights_->ple_table.params();
            auto ple_scope = c.scope();
            auto ple_emb = c.alloc<__nv_bfloat16>(batch_rows, pp.embed_dim);
            if (!c.is_measuring()) {
                if (key.use_uva_ple && weights_->ple_uva_dev_ptr != nullptr) {
                    kernels_q4::ple_uva_gather_dequant_slots(
                        weights_->ple_table.storage(), weights_->ple_uva_dev_ptr,
                        weights_->ple_dev_params, state_->dev_batch_tokens,
                        state_->dev_slot_ple_prev, k_max_ple_ngram, slots_dev, bucket_slots,
                        batch_rows, ple_emb.data, c.stream);
                } else {
                    const weights::Storage st = weights_->ple_table.storage();
                    void* const raw_dev =
                        state_->ple_dev_raw[static_cast<std::size_t>(state_->ple_active_slot)]
                            .data();
                    if (const auto dfmt = model::storage_to_dense(st); dfmt.has_value()) {
                        weights::Dense raw_d{raw_dev, nullptr, nullptr, nullptr,
                                             batch_rows * pp.n_heads, pp.head_dim, 0, *dfmt};
                        kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
                    } else {
                        kernels_q4::dequant_ple_scalar(raw_dev, st, weights_->ple_table.fp8_scale(),
                                                       batch_rows * pp.embed_dim, ple_emb.data,
                                                       c.stream);
                    }
                }
            }
            const QuantAct qx_ple = prepare_prefill_act(c, ple_emb, {&lw.ple.key, &lw.ple.value});
            auto pk = run_linear_bf16(c, lw.ple.key, ple_emb, &qx_ple);
            auto pv = run_linear_bf16(c, lw.ple.value, ple_emb, &qx_ple);
            auto pq = c.alloc<__nv_bfloat16>(batch_rows, hc_dim);
            auto pg = c.alloc<__nv_bfloat16>(batch_rows, hc_dim);
            auto pgn = c.alloc<__nv_bfloat16>(batch_rows, hc_dim);
            if (!c.is_measuring()) {
                kernels_q4::grouped_rms_norm_bf16(pk.data, lw.ple.norm_key, pk.data, batch_rows,
                                                  hc_count, hidden, model_.rms_norm_eps, c.stream);
                kernels_q4::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, pq.data,
                                                  batch_rows, hc_count, hidden, model_.rms_norm_eps,
                                                  c.stream);
                kernels_q4::ple_gate_value(pk.data, pq.data, pv.data, pg.data, batch_rows, hc_count,
                                           hidden, c.stream);
                kernels_q4::grouped_rms_norm_bf16(pg.data, lw.ple.norm_conv, pgn.data, batch_rows,
                                                  hc_count, hidden, model_.rms_norm_eps, c.stream);
                if (is_spec) {
                    kernels_q4::ple_dilated_conv1d_deferred_slots(
                        pgn.data, pg.data, lw.ple.conv_w, state_->ple_conv,
                        state_->ple_conv_slot_stride, hc_state.data, state_->batch_ple_conv_in_stash,
                        slots_dev, bucket_slots, hc_dim, pp.conv_k, pp.ngram_size, c.stream);
                } else {
                    kernels_q4::ple_dilated_conv1d_slots(
                        pgn.data, pg.data, lw.ple.conv_w, state_->ple_conv,
                        state_->ple_conv_slot_stride, hc_state.data, slots_dev, bucket_slots,
                        hc_dim, pp.conv_k, pp.ngram_size, c.stream);
                }
            }
            hc_norm_valid = false;
            hc_q8_valid = false;
        }

        const int prev_tap_slot =
            (layer_idx > 0) ? tap_slot_[static_cast<std::size_t>(layer_idx - 1)] : -1;
        uint16_t* const attn_taps = (prev_tap_slot >= 0) ? taps_out : nullptr;

        {
            auto attn_scope = c.scope();
            auto inj = c.alloc<float>(batch_rows, hc_count);
            bool want_attn_q8 = false;
            if (!lw.full_attn) {
                const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
                const bool merged_qkvz_ba = merged_qkvz && lw.gdn.qkv_z_has_ba;
                const bool merged_ba = (lw.gdn.ba.data != nullptr);
                want_attn_q8 = any_dp4a_weight(
                    batch_rows,
                    {merged_qkvz ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                     merged_qkvz ? nullptr : &lw.gdn.z,
                     merged_qkvz_ba ? nullptr : (merged_ba ? &lw.gdn.ba : &lw.gdn.b),
                     (merged_qkvz_ba || merged_ba) ? nullptr : &lw.gdn.a});
            } else {
                const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
                const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
                want_attn_q8 = any_dp4a_weight(
                    batch_rows,
                    {merged_qkv ? &lw.qsa.qkv : &lw.qsa.q,
                     merged_qkv ? nullptr : &lw.qsa.k,
                     merged_qkv ? nullptr : &lw.qsa.v,
                     merged_idx_qk ? &lw.qsa.idx_qk : (key.sparse_qsa ? &lw.qsa.idx_q : nullptr),
                     merged_idx_qk ? nullptr : &lw.qsa.idx_k});
            }
            bool x_q8_ready = false;
            auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                                hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                              : nn::Tensor<const __nv_bfloat16>{},
                                inj.data, hc_q8_valid, want_attn_q8, attn_taps, num_taps_,
                                prev_tap_slot, x_q8_ready);
            auto attn_out = c.alloc<__nv_bfloat16>(batch_rows, hidden);
            if (!lw.full_attn) {
                auto gdn_scope = c.scope();
                const auto gdn_layer_idx =
                    static_cast<std::size_t>(gdn_index(layer_idx, full_attn_interval));
                const kernels::gdn::Shape gshape =
                    make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes,
                                   lw.gdn.head_map, bucket_slots, l2_persist_on);
                const int qkv_dim = gshape.qkv_dim();
                const int val_dim = gshape.value_dim();
                const int key_dim = gshape.key_dim();
                const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
                const bool merged_qkvz_ba = merged_qkvz && lw.gdn.qkv_z_has_ba;
                const bool merged_ba = (lw.gdn.ba.data != nullptr);
                const bool q8_x =
                    x_q8_ready ||
                    (want_attn_q8 &&
                     [&]() {
                         if (!c.is_measuring()) {
                             bool needs_sum = false;
                             for (const weights::Dense* w :
                                  {merged_qkvz ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                   merged_qkvz ? nullptr : &lw.gdn.z,
                                   merged_qkvz_ba ? nullptr : (merged_ba ? &lw.gdn.ba : &lw.gdn.b),
                                   (merged_qkvz_ba || merged_ba) ? nullptr : &lw.gdn.a}) {
                                 if (w != nullptr && w->data != nullptr &&
                                     kernels::dense::can_prepare_q8_1(*w, batch_rows) &&
                                     kernels::dense::q8_1_needs_sum(w->format)) {
                                     needs_sum = true;
                                 }
                             }
                             kernels::dense::prepare_q8_1(x.data, batch_rows, x.cols, needs_sum,
                                                          c.stream, 0);
                         }
                         return true;
                     }());
                const QuantAct qx_gdn =
                    q8_x ? QuantAct{}
                         : prepare_prefill_act(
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
                const auto& cur_ba_stash = state_->batch_gdn_ba_stash[cur_parity];
                const auto& cur_qkv_stash = state_->batch_gdn_qkv_stash[cur_parity];
                const auto& cur_conv_in_stash = state_->batch_gdn_conv_in_stash[cur_parity];
                if (merged_qkvz) {
                    auto qkvz = run_linear_bf16_prepared(c, lw.gdn.qkv_z, x, q8_x, &qx_gdn);
                    const int row_stride =
                        qkv_dim + val_dim + (merged_qkvz_ba ? 2 * gshape.v_heads : 0);
                    qkv_in = qkvz.data;
                    z_in = qkvz.data ? (qkvz.data + qkv_dim) : nullptr;
                    qkv_stride = row_stride;
                    z_stride = row_stride;
                    if (merged_qkvz_ba) {
                        ba = {qkvz.data ? (qkvz.data + qkv_dim + val_dim) : nullptr, batch_rows,
                              2 * gshape.v_heads};
                        ba_stride = row_stride;
                        if (is_spec && !c.is_measuring()) {
                            kernels_q4::copy_strided_bf16(ba.data, row_stride,
                                                          cur_ba_stash[gdn_layer_idx],
                                                          2 * gshape.v_heads, batch_rows,
                                                          2 * gshape.v_heads, c.stream);
                        }
                    }
                } else {
                    auto qkv = run_linear_bf16_prepared(c, lw.gdn.qkv, x, q8_x, &qx_gdn);
                    auto z = run_linear_bf16_prepared(c, lw.gdn.z, x, q8_x, &qx_gdn);
                    qkv_in = qkv.data;
                    z_in = z.data;
                }
                if (!merged_qkvz_ba) {
                    if (merged_ba) {
                        if (is_spec) {
                            __nv_bfloat16* const ba_ptr =
                                gdn_layer_idx < cur_ba_stash.size() ? cur_ba_stash[gdn_layer_idx]
                                                                    : nullptr;
                            ba = {ba_ptr, batch_rows, 2 * gshape.v_heads};
                            run_linear_bf16_prepared(c, lw.gdn.ba, x, ba, q8_x, &qx_gdn);
                        } else {
                            ba = run_linear_bf16_prepared(c, lw.gdn.ba, x, q8_x, &qx_gdn);
                        }
                    } else if (is_spec) {
                        const int max_rows =
                            std::max(state_->max_slots, state_->fitted_spec_verify_rows);
                        __nv_bfloat16* const ba_ptr =
                            gdn_layer_idx < cur_ba_stash.size() ? cur_ba_stash[gdn_layer_idx]
                                                                : nullptr;
                        b_t = {ba_ptr, batch_rows, gshape.v_heads};
                        a_t = {ba_ptr ? (ba_ptr + static_cast<std::size_t>(max_rows) *
                                                      static_cast<std::size_t>(gshape.v_heads))
                                      : nullptr,
                               batch_rows, gshape.v_heads};
                        run_linear_bf16_prepared(c, lw.gdn.b, x, b_t, q8_x, &qx_gdn);
                        run_linear_bf16_prepared(c, lw.gdn.a, x, a_t, q8_x, &qx_gdn);
                    } else {
                        b_t = run_linear_bf16_prepared(c, lw.gdn.b, x, q8_x, &qx_gdn);
                        a_t = run_linear_bf16_prepared(c, lw.gdn.a, x, q8_x, &qx_gdn);
                    }
                }
                __nv_bfloat16* const qkv_stash_ptr =
                    gdn_layer_idx < cur_qkv_stash.size() ? cur_qkv_stash[gdn_layer_idx] : nullptr;
                nn::Tensor<__nv_bfloat16> qkv_conv =
                    is_spec ? nn::Tensor<__nv_bfloat16>{qkv_stash_ptr, batch_rows, qkv_dim}
                            : c.alloc<__nv_bfloat16>(batch_rows, qkv_dim);
                auto core_out = c.alloc<__nv_bfloat16>(batch_rows, val_dim);
                bool out_q8_ready = false;
                if (!c.is_measuring()) {
                    const __nv_bfloat16* const a_ptr =
                        (merged_ba || merged_qkvz_ba) ? (ba.data + gshape.v_heads) : a_t.data;
                    const __nv_bfloat16* const b_ptr =
                        (merged_ba || merged_qkvz_ba) ? ba.data : b_t.data;
                    const bool want_out_q8 =
                        kernels::dense::can_prepare_q8_1(lw.gdn.out, batch_rows) &&
                        !kernels::dense::q8_1_needs_sum(lw.gdn.out.format);
                    const kernels::dense::Q8Scratch q8 =
                        want_out_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
                    if (is_spec) {
                        const auto& prev_qkv_stash = state_->batch_gdn_qkv_stash[prev_parity];
                        const auto& prev_conv_in_stash =
                            state_->batch_gdn_conv_in_stash[prev_parity];
                        const auto& prev_ba_stash = state_->batch_gdn_ba_stash[prev_parity];
                        kernels::gdn::conv1d_silu_deferred_slots(
                            qkv_in, qkv_stride, lw.gdn.conv_w, state_->gdn_conv[gdn_layer_idx],
                            state_->gdn_conv_slot_stride, qkv_conv.data,
                            cur_conv_in_stash[gdn_layer_idx], slots_dev, bucket_slots, qkv_dim,
                            gshape.conv_k, prev_conv_in_stash[gdn_layer_idx],
                            state_->dev_prev_gdn_offsets, state_->dev_prev_gdn_accepted, c.stream);
                        const int max_rows =
                            std::max(state_->max_slots, state_->fitted_spec_verify_rows);
                        const __nv_bfloat16* const prev_b = prev_ba_stash[gdn_layer_idx];
                        const __nv_bfloat16* const prev_a =
                            (merged_ba || merged_qkvz_ba)
                                ? (prev_b + gshape.v_heads)
                                : (prev_b + static_cast<std::size_t>(max_rows) *
                                                static_cast<std::size_t>(gshape.v_heads));
                        const kernels::gdn::DeferredCommitInputs deferred_in{
                            .prev_qkv = prev_qkv_stash[gdn_layer_idx],
                            .prev_a = prev_a,
                            .prev_b = prev_b,
                            .prev_slot_offsets = state_->dev_prev_gdn_offsets,
                            .prev_slot_accepted = state_->dev_prev_gdn_accepted,
                            .prev_qkv_stride = qkv_dim,
                            .prev_ba_stride =
                                (merged_ba || merged_qkvz_ba) ? (2 * gshape.v_heads) : gshape.v_heads,
                        };
                        out_q8_ready = kernels::gdn::recurrent_step_deferred_norm_gated_slots(
                            gshape, qkv_conv.data, qkv_conv.data + key_dim,
                            qkv_conv.data + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                            lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp,
                            state_->gdn_rec[gdn_layer_idx], state_->gdn_rec_slot_stride, z_in,
                            z_stride, lw.gdn.norm_w, core_out.data, want_out_q8 ? q8.qs : nullptr,
                            want_out_q8 ? q8.ds : nullptr, state_->batch_gdn_norm_counters,
                            slots_dev, bucket_slots, batch_rows, c.stream, ba_stride, deferred_in);
                    } else {
                        kernels::gdn::conv1d_silu_slots(
                            qkv_in, qkv_stride, lw.gdn.conv_w, state_->gdn_conv[gdn_layer_idx],
                            state_->gdn_conv_slot_stride, qkv_conv.data, slots_dev, bucket_slots,
                            qkv_dim, gshape.conv_k, c.stream);
                        out_q8_ready = kernels::gdn::recurrent_step_fused_norm_gated_slots(
                            gshape, qkv_conv.data, qkv_conv.data + key_dim,
                            qkv_conv.data + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                            lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp,
                            state_->gdn_rec[gdn_layer_idx], state_->gdn_rec_slot_stride, z_in,
                            z_stride, lw.gdn.norm_w, core_out.data, want_out_q8 ? q8.qs : nullptr,
                            want_out_q8 ? q8.ds : nullptr, state_->batch_gdn_norm_counters,
                            slots_dev, bucket_slots, c.stream, ba_stride);
                    }
                }
                run_linear_bf16_prepared(c, lw.gdn.out, core_out, attn_out, out_q8_ready);
            } else {
                auto qsa_scope = c.scope();
                const int full_idx = full_attn_index(layer_idx, full_attn_interval);
                const auto full_layer_idx = static_cast<std::size_t>(full_idx);
                const int qg_dim = q_heads * head_dim * 2;
                const int kv_dim = kv_heads * head_dim;
                const int idx_q_dim = idx_q_heads * idx_head_dim;
                const int idx_k_dim = idx_kv_heads * idx_head_dim;
                const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
                const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
                const bool q8_x =
                    x_q8_ready ||
                    (want_attn_q8 &&
                     [&]() {
                         if (!c.is_measuring()) {
                             bool needs_sum = false;
                             for (const weights::Dense* w :
                                  {merged_qkv ? &lw.qsa.qkv : &lw.qsa.q,
                                   merged_qkv ? nullptr : &lw.qsa.k,
                                   merged_qkv ? nullptr : &lw.qsa.v,
                                   merged_idx_qk ? &lw.qsa.idx_qk
                                                 : (key.sparse_qsa ? &lw.qsa.idx_q : nullptr),
                                   merged_idx_qk ? nullptr : &lw.qsa.idx_k}) {
                                 if (w != nullptr && w->data != nullptr &&
                                     kernels::dense::can_prepare_q8_1(*w, batch_rows) &&
                                     kernels::dense::q8_1_needs_sum(w->format)) {
                                     needs_sum = true;
                                 }
                             }
                             kernels::dense::prepare_q8_1(x.data, batch_rows, x.cols, needs_sum,
                                                          c.stream, 0);
                         }
                         return true;
                     }());
                const QuantAct qx_qsa =
                    q8_x ? QuantAct{}
                         : prepare_prefill_act(
                               c, x,
                               {merged_qkv ? &lw.qsa.qkv : &lw.qsa.q,
                                merged_qkv ? nullptr : &lw.qsa.k,
                                merged_qkv ? nullptr : &lw.qsa.v,
                                merged_idx_qk ? &lw.qsa.idx_qk
                                              : (key.sparse_qsa ? &lw.qsa.idx_q : nullptr),
                                merged_idx_qk ? nullptr : &lw.qsa.idx_k});
                const __nv_bfloat16* qg_ptr = nullptr;
                const __nv_bfloat16* k_src_ptr = nullptr;
                const __nv_bfloat16* v_src_ptr = nullptr;
                int qg_stride = qg_dim;
                int k_stride = kv_dim;
                int v_stride = kv_dim;
                auto k_buf = c.alloc<__nv_bfloat16>(batch_rows, kv_dim);
                auto v_buf = c.alloc<__nv_bfloat16>(batch_rows, kv_dim);
                if (merged_qkv) {
                    auto qkv = run_linear_bf16_prepared(c, lw.qsa.qkv, x, q8_x, &qx_qsa);
                    const int row_stride = qg_dim + 2 * kv_dim;
                    qg_ptr = qkv.data;
                    k_src_ptr = qkv.data ? (qkv.data + qg_dim) : nullptr;
                    v_src_ptr = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
                    qg_stride = row_stride;
                    k_stride = row_stride;
                    v_stride = row_stride;
                } else {
                    auto qg = run_linear_bf16_prepared(c, lw.qsa.q, x, q8_x, &qx_qsa);
                    run_linear_bf16_prepared(c, lw.qsa.k, x, k_buf, q8_x, &qx_qsa);
                    run_linear_bf16_prepared(c, lw.qsa.v, x, v_buf, q8_x, &qx_qsa);
                    qg_ptr = qg.data;
                    k_src_ptr = k_buf.data;
                    v_src_ptr = v_buf.data;
                }
                nn::Tensor<__nv_bfloat16> q_idx{};
                nn::Tensor<__nv_bfloat16> k_idx{state_->batch_qsa_k_idx_stash[full_layer_idx],
                                                batch_rows, idx_k_dim};
                const __nv_bfloat16* idx_src_ptr = nullptr;
                int idx_src_stride = idx_q_dim;
                if (merged_idx_qk) {
                    auto qki = run_linear_bf16_prepared(c, lw.qsa.idx_qk, x, q8_x, &qx_qsa);
                    idx_src_ptr = qki.data;
                    idx_src_stride = idx_q_dim + idx_k_dim;
                    if (key.sparse_qsa) q_idx = c.alloc<__nv_bfloat16>(batch_rows, idx_q_dim);
                } else {
                    if (key.sparse_qsa) {
                        q_idx = run_linear_bf16_prepared(c, lw.qsa.idx_q, x, q8_x, &qx_qsa);
                        idx_src_ptr = q_idx.data;
                    }
                    run_linear_bf16_prepared(c, lw.qsa.idx_k, x, k_idx, q8_x, &qx_qsa);
                }
                auto q_buf = c.alloc<__nv_bfloat16>(batch_rows, q_heads * head_dim);
                nn::Tensor<int32_t> sel_blocks{};
                nn::Workspace sel_ws{};
                if (key.sparse_qsa && top_blocks > 0) {
                    sel_blocks = c.alloc<int32_t>(batch_rows, top_blocks);
                    sel_ws = c.alloc_ws(kernels::attn::qsa_index_select_slots_scratch_bytes(
                        batch_rows, state_->max_qsa_blocks));
                }
                auto dec_ws =
                    c.alloc_ws(kernels::attn::gqa_decode_paged_scratch_bytes(batch_rows, gqa_shape));
                auto gqa_out = c.alloc<__nv_bfloat16>(batch_rows, q_heads * head_dim);
                if (!c.is_measuring()) {
                    kernels_q4::qsa_qkv_prep_slots_bf16(
                        qg_ptr, qg_stride, k_src_ptr, k_stride, v_src_ptr, v_stride, lw.qsa.q_norm,
                        lw.qsa.k_norm, q_buf.data, k_buf.data, v_buf.data, slots_dev, bucket_slots,
                        batch_rows, q_heads, kv_heads, head_dim, rotary_dim, model_.rms_norm_eps,
                        model_.rope_theta, true, c.stream);
                    const bool copy_k_idx = merged_idx_qk;
                    if (key.sparse_qsa || copy_k_idx) {
                        kernels_q4::qsa_idx_prep_slots_bf16(
                            idx_src_ptr, idx_src_stride, lw.qsa.idx_q_norm,
                            key.sparse_qsa ? q_idx.data : nullptr,
                            copy_k_idx ? k_idx.data : nullptr, slots_dev, bucket_slots, batch_rows,
                            idx_q_heads, idx_kv_heads, idx_head_dim, rotary_dim,
                            model_.rms_norm_eps, model_.rope_theta, key.sparse_qsa, copy_k_idx,
                            c.stream);
                    }
                    kernels::attn::GqaPackKvSlots pack_args{};
                    pack_args.format = state_->kv_fmt;
                    pack_args.k = k_buf.data;
                    pack_args.v = v_buf.data;
                    pack_args.slots_dev = slots_dev;
                    pack_args.bucket_slots = bucket_slots;
                    pack_args.max_rows = batch_rows;
                    pack_args.block_tables = state_->dev_block_tables;
                    pack_args.max_pages_per_slot = state_->max_pages_per_slot;
                    pack_args.k_cache = state_->kv_k[full_idx];
                    pack_args.v_cache = state_->kv_v[full_idx];
                    pack_args.k_page_stride_bytes = state_->kv_k_page_stride;
                    pack_args.v_page_stride_bytes = state_->kv_v_page_stride;
                    pack_args.k_sink_base = state_->kv_k_sink[full_idx];
                    pack_args.v_sink_base = state_->kv_v_sink[full_idx];
                    pack_args.sink_slot_stride_bytes = state_->sink_slot_stride;
                    pack_args.k_win_base = state_->kv_k_win[full_idx];
                    pack_args.v_win_base = state_->kv_v_win[full_idx];
                    pack_args.win_slot_stride_bytes = state_->win_slot_stride;
                    pack_args.seal_kv_stash =
                        (is_spec && is_sealed) ? state_->batch_seal_kv_stash[full_layer_idx]
                                               : nullptr;
                    pack_args.shape = gqa_shape;
                    kernels::attn::gqa_pack_kv_slots(pack_args, c.stream);

                    if (key.sparse_qsa && top_blocks > 0) {
                        kernels::attn::QsaIndexSelectSlots select_args{};
                        select_args.q_idx = q_idx.data;
                        select_args.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                        select_args.block_tables = state_->dev_block_tables;
                        select_args.max_pages_per_slot = state_->max_pages_per_slot;
                        select_args.slots_dev = slots_dev;
                        select_args.bucket_slots = bucket_slots;
                        select_args.max_rows = batch_rows;
                        select_args.q_heads = idx_q_heads;
                        select_args.head_dim = idx_head_dim;
                        select_args.compress_ratio = idx_ratio;
                        select_args.budget_tokens = idx_budget;
                        select_args.max_blocks = state_->max_qsa_blocks;
                        select_args.read_only_verify = is_spec;
                        select_args.scratch = sel_ws.data;
                        select_args.scratch_bytes = sel_ws.bytes;
                        select_args.selected_blocks = sel_blocks.data;
                        select_args.selected_counts = nullptr;
                        select_args.sort_output = false;
                        kernels::attn::qsa_index_select_slots(select_args, c.stream);
                    }

                    kernels::attn::GqaDecodePaged decode_args{};
                    decode_args.q = q_buf.data;
                    decode_args.gate = qg_ptr ? (qg_ptr + head_dim) : nullptr;
                    decode_args.gate_head_stride = 2 * head_dim;
                    decode_args.gate_row_stride = qg_stride;
                    decode_args.format = state_->kv_fmt;
                    decode_args.k_cache = state_->kv_k[full_idx];
                    decode_args.v_cache = state_->kv_v[full_idx];
                    decode_args.aux_cache = state_->kv_aux[full_idx];
                    decode_args.k_page_stride_bytes = state_->kv_k_page_stride;
                    decode_args.v_page_stride_bytes = state_->kv_v_page_stride;
                    decode_args.aux_page_stride_bytes = state_->kv_aux_page_stride;
                    decode_args.k_sink_base = state_->kv_k_sink[full_idx];
                    decode_args.v_sink_base = state_->kv_v_sink[full_idx];
                    decode_args.sink_slot_stride_bytes = state_->sink_slot_stride;
                    decode_args.k_win_base = state_->kv_k_win[full_idx];
                    decode_args.v_win_base = state_->kv_v_win[full_idx];
                    decode_args.win_slot_stride_bytes = state_->win_slot_stride;
                    decode_args.seal_kv_stash =
                        (is_spec && is_sealed) ? state_->batch_seal_kv_stash[full_layer_idx]
                                               : nullptr;
                    decode_args.block_tables = state_->dev_block_tables;
                    decode_args.max_pages_per_slot = state_->max_pages_per_slot;
                    decode_args.slots_dev = slots_dev;
                    decode_args.bucket_slots = bucket_slots;
                    decode_args.max_rows = batch_rows;
                    decode_args.selected_blocks =
                        (key.sparse_qsa && top_blocks > 0) ? sel_blocks.data : nullptr;
                    decode_args.top_blocks = (key.sparse_qsa && top_blocks > 0) ? top_blocks : 0;
                    decode_args.compress_ratio = idx_ratio;
                    decode_args.budget_tokens = idx_budget;
                    decode_args.read_only_verify = is_spec;
                    decode_args.scratch = dec_ws.data;
                    decode_args.scratch_bytes = dec_ws.bytes;
                    decode_args.out = gqa_out.data;
                    decode_args.shape = gqa_shape;
                    decode_args.sms = cfg_.facts.sms;
                    kernels::attn::gqa_decode_paged(decode_args, c.stream);
                }
                run_linear_bf16(c, lw.qsa.o, gqa_out, attn_out);
            }
            hc_q8_valid = false;
            if (!c.is_measuring()) {
                const bool emit_mlp_q8 = hc_down_is_dp4a(lw.hc_mlp, batch_rows);
                const kernels::dense::Q8Scratch q8 =
                    emit_mlp_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
                hc_q8_valid = kernels_q4::hc_post_combine(
                    hc_state.data, nullptr, attn_out.data, nullptr, nullptr, inj.data,
                    lw.hc_mlp.norm, hc_norm.data, batch_rows, hidden, hc_count, model_.rms_norm_eps,
                    c.stream, emit_mlp_q8 ? q8.qs : nullptr, emit_mlp_q8 ? q8.ds : nullptr);
            }
            hc_norm_valid = true;
        }

        {
            auto mlp_scope = c.scope();
            auto inj = c.alloc<float>(batch_rows, hc_count);
            const bool want_mlp_q8 =
                any_dp4a_weight(batch_rows, {&lw.moe.shared_gate, &lw.moe.shared_up}) ||
                (batch_rows <= kernels::moe::k_s8tc_max_decode_m &&
                 kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, batch_rows,
                                                          nn::moe_shape(model_)));
            bool x_q8_ready = false;
            auto x = run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj.data, hc_q8_valid, want_mlp_q8,
                                nullptr, 0, -1, x_q8_ready);
            const float* const next_norm_w = next_layer_norm_w(layer_idx, model_.num_layers, true);
            const bool want_next_q8 =
                (next_norm_w != nullptr) &&
                hc_down_is_dp4a(
                    (layer_idx + 1 < model_.num_layers)
                        ? weights_->layers[static_cast<std::size_t>(layer_idx + 1)].hc_attn
                        : weights_->hc_head,
                    batch_rows);
            bool next_q8 = false;
            const edit::Visit mlp_edit = edit_plan_.mlp_at(layer_idx);
            const float* const steer_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
            run_moe_and_combine(c, lw, x, x_q8_ready, hc_state, inj.data, next_norm_w,
                                next_norm_w ? hc_norm : nn::Tensor<__nv_bfloat16>{}, want_next_q8,
                                next_q8, false, steer_dir);
            hc_norm_valid = (next_norm_w != nullptr);
            hc_q8_valid = hc_norm_valid && next_q8;
        }
    }

    const int last_tap_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (last_tap_slot >= 0) ? taps_out : nullptr;
    bool unused_q8 = false;
    auto final_h = run_hc_mix(c, weights_->hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, hc_q8_valid, false, head_taps, num_taps_, last_tap_slot,
                              unused_q8);

    const models::HeadPath head_path = key.sampler.head_path;
    const int requested_top_k = static_cast<int>(key.sampler.pruned_top_k);
    if (head_path == models::HeadPath::pruned_argmax) {
        auto head_scope = c.scope();
        auto argmax_ids = c.alloc<int32_t>(batch_rows, 1);
        constexpr int k_strip_rows = kernels::head::pruned::k_max_batch_rows;
        const int max_chunk = std::min(k_strip_rows, batch_rows);
        const bool need_wide_ws = max_chunk > kernels::head::pruned::k_max_rows;
        auto wide_ws_buf = need_wide_ws
                               ? c.alloc_ws(kernels::head::pruned::workspace_bytes(
                                     max_chunk, model_.vocab_size))
                               : nn::Workspace{};
        if (!c.is_measuring()) {
            if (batch_rows > 1) {
                kernels_q4::zero_inactive_rows_bf16(final_h.data, slots_dev, bucket_slots,
                                                    batch_rows, model_.hidden, c.stream);
            }
            const kernels::head::pruned::Workspace pws =
                need_wide_ws ? kernels::head::pruned::Workspace{wide_ws_buf.data, wide_ws_buf.bytes}
                             : state_->pruned_unembed.ws;
            for (int row = 0; row < batch_rows; row += k_strip_rows) {
                const int chunk_rows = std::min(k_strip_rows, batch_rows - row);
                kernels::head::pruned::argmax(
                    final_h.data +
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(model_.hidden),
                    chunk_rows, state_->pruned_unembed.weights, state_->pruned_unembed.index,
                    argmax_ids.data + row, pws, c.stream, nullptr, 0.0f);
            }
            state_->batch_sampler.emit_sample_argmax(argmax_ids.data, req, c.stream);
        }
    } else if (head_path == models::HeadPath::pruned_topk) {
        auto head_scope = c.scope();
        auto topk_ids = c.alloc<int32_t>(batch_rows, requested_top_k);
        auto topk_vals = c.alloc<float>(batch_rows, requested_top_k);
        constexpr int k_strip_rows = kernels::head::pruned::k_max_batch_rows;
        const int max_chunk = std::min(k_strip_rows, batch_rows);
        const bool need_wide_ws = max_chunk > kernels::head::pruned::k_max_rows;
        auto wide_ws_buf = need_wide_ws
                               ? c.alloc_ws(kernels::head::pruned::workspace_bytes(
                                     max_chunk, model_.vocab_size))
                               : nn::Workspace{};
        if (!c.is_measuring()) {
            if (batch_rows > 1) {
                kernels_q4::zero_inactive_rows_bf16(final_h.data, slots_dev, bucket_slots,
                                                    batch_rows, model_.hidden, c.stream);
            }
            const kernels::head::pruned::Workspace pws =
                need_wide_ws ? kernels::head::pruned::Workspace{wide_ws_buf.data, wide_ws_buf.bytes}
                             : state_->pruned_unembed.ws;
            for (int row = 0; row < batch_rows; row += k_strip_rows) {
                const int chunk_rows = std::min(k_strip_rows, batch_rows - row);
                const std::size_t topk_offset =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(requested_top_k);
                kernels::head::pruned::topk(
                    final_h.data +
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(model_.hidden),
                    chunk_rows, requested_top_k, state_->pruned_unembed.weights,
                    state_->pruned_unembed.index, topk_ids.data + topk_offset,
                    topk_vals.data + topk_offset, pws, c.stream, nullptr, false);
            }
            state_->batch_sampler.emit_sample_topk(topk_ids.data, topk_vals.data, requested_top_k,
                                                   req, c.stream);
        }
    } else if (head_path == models::HeadPath::s8tc_q6k_topk) {
        auto head_scope = c.scope();
        auto topk_ws = c.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
            batch_rows, weights_->lm_head.cols, model_.vocab_size, requested_top_k));
        if (requested_top_k == 1) {
            auto argmax_ids = c.alloc<int32_t>(batch_rows, 1);
            if (!c.is_measuring()) {
                kernels::dense::s8tc_q6k_topk(final_h.data, batch_rows, weights_->lm_head,
                                              model_.vocab_size, 1, argmax_ids.data, nullptr,
                                              topk_ws.data, topk_ws.bytes, cfg_.facts,
                                              cfg_.profile.precision.paths, c.stream);
                state_->batch_sampler.emit_sample_argmax(argmax_ids.data, req, c.stream);
            }
        } else {
            auto topk_ids = c.alloc<int32_t>(batch_rows, requested_top_k);
            auto topk_vals = c.alloc<float>(batch_rows, requested_top_k);
            if (!c.is_measuring()) {
                kernels::dense::s8tc_q6k_topk(final_h.data, batch_rows, weights_->lm_head,
                                              model_.vocab_size, requested_top_k, topk_ids.data,
                                              topk_vals.data, topk_ws.data, topk_ws.bytes,
                                              cfg_.facts, cfg_.profile.precision.paths, c.stream);
                state_->batch_sampler.emit_sample_topk(topk_ids.data, topk_vals.data,
                                                       requested_top_k, req, c.stream);
            }
        }
    } else {
        make_lm_head().forward(c, final_h,
                               {state_->dev_batch_logits, batch_rows, model_.vocab_size});
        if (!c.is_measuring()) {
            state_->batch_sampler.emit_apply_and_sample(state_->dev_batch_logits, model_.vocab_size,
                                                        req, c.stream, key.sampler.has_modifiers);
        }
    }
}

void Qwen4Runtime::emit_batch_commit(const BatchCommitGraphKey& key, Stream stream) const {
    const int bucket_slots = key.bucket_slots;
    const bool is_spec = key.is_spec;
    const bool is_sealed = kv::is_sealed(key.kv_format);
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int full_attn_interval =
        model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int rotary_dim = model_.effective_rotary_dim();
    const int idx_head_dim = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const kernels::attn::GqaShape gqa_shape{model_.q_heads, model_.kv_heads, model_.head_dim};
    const SlotInput* const slots_dev = state_->batch_sampler.slot_inputs_dev();
    const int32_t* const accepted_dev = state_->batch_sampler.slot_accepted_tokens_dev();

    if (is_spec && key.has_ple && state_->batch_ple_conv_in_stash != nullptr) {
        kernels_q4::ple_dilated_conv1d_commit_slots(
            state_->batch_ple_conv_in_stash, state_->ple_conv, state_->ple_conv_slot_stride, hc_dim,
            slots_dev, accepted_dev, bucket_slots, stream);
    }
    if (state_->num_full > 0) {
        kernels::attn::QsaIndexAppendSlots append_args{};
        append_args.layers = state_->num_full;
        append_args.tail_slot_stride_elems = state_->qsa_tail_slot_stride;
        append_args.block_tables = state_->dev_block_tables;
        append_args.max_pages_per_slot = state_->max_pages_per_slot;
        append_args.slots_dev = slots_dev;
        append_args.slot_accepted_dev = accepted_dev;
        append_args.bucket_slots = bucket_slots;
        append_args.norm_eps = model_.rms_norm_eps;
        append_args.rotary_dim = rotary_dim;
        append_args.rope_theta = model_.rope_theta;
        append_args.head_dim = idx_head_dim;
        append_args.compress_ratio = idx_ratio;
        for (int layer_idx = 0; layer_idx < model_.num_layers; ++layer_idx) {
            const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(layer_idx)];
            if (!lw.full_attn) continue;
            const int full_idx = full_attn_index(layer_idx, full_attn_interval);
            append_args.k_raw[full_idx] =
                state_->batch_qsa_k_idx_stash[static_cast<std::size_t>(full_idx)];
            append_args.k_norm_weight[full_idx] = lw.qsa.idx_k_norm;
            append_args.k_raw_tail_base[full_idx] = state_->qsa_k_tail[full_idx];
            append_args.k_pool_fp8[full_idx] = state_->qsa_k_pool[full_idx];
        }
        kernels::attn::qsa_index_append_slots(append_args, stream);

        if (is_sealed) {
            if (is_spec) {
                kernels::attn::GqaSealCommitSlots seal_commit_args{};
                seal_commit_args.layers = state_->num_full;
                seal_commit_args.slots_dev = slots_dev;
                seal_commit_args.slot_accepted_dev = accepted_dev;
                seal_commit_args.bucket_slots = bucket_slots;
                seal_commit_args.sink_slot_stride_bytes = state_->sink_slot_stride;
                seal_commit_args.win_slot_stride_bytes = state_->win_slot_stride;
                seal_commit_args.shape = gqa_shape;
                for (int full_idx = 0; full_idx < state_->num_full; ++full_idx) {
                    seal_commit_args.seal_kv_stash[full_idx] =
                        state_->batch_seal_kv_stash[static_cast<std::size_t>(full_idx)];
                    seal_commit_args.k_sink_base[full_idx] = state_->kv_k_sink[full_idx];
                    seal_commit_args.v_sink_base[full_idx] = state_->kv_v_sink[full_idx];
                    seal_commit_args.k_win_base[full_idx] = state_->kv_k_win[full_idx];
                    seal_commit_args.v_win_base[full_idx] = state_->kv_v_win[full_idx];
                }
                kernels::attn::gqa_seal_commit_slots(seal_commit_args, stream);
            }
            kernels::attn::GqaSealStepSlots seal_step_args{};
            seal_step_args.format = key.kv_format;
            seal_step_args.layers = state_->num_full;
            seal_step_args.slots_dev = slots_dev;
            seal_step_args.slot_accepted_dev = accepted_dev;
            seal_step_args.bucket_slots = bucket_slots;
            seal_step_args.block_tables = state_->dev_block_tables;
            seal_step_args.max_pages_per_slot = state_->max_pages_per_slot;
            seal_step_args.k_page_stride_bytes = state_->kv_k_page_stride;
            seal_step_args.v_page_stride_bytes = state_->kv_v_page_stride;
            seal_step_args.aux_page_stride_bytes = state_->kv_aux_page_stride;
            seal_step_args.win_slot_stride_bytes = state_->win_slot_stride;
            seal_step_args.shape = gqa_shape;
            for (int full_idx = 0; full_idx < state_->num_full; ++full_idx) {
                seal_step_args.k_cache[full_idx] = state_->kv_k[full_idx];
                seal_step_args.v_cache[full_idx] = state_->kv_v[full_idx];
                seal_step_args.aux_cache[full_idx] = state_->kv_aux[full_idx];
                seal_step_args.k_win_base[full_idx] = state_->kv_k_win[full_idx];
                seal_step_args.v_win_base[full_idx] = state_->kv_v_win[full_idx];
            }
            kernels::attn::gqa_seal_step_slots(seal_step_args, stream);
        }
    }
}

void Qwen4Runtime::warm_batch_graphs(std::span<const int> slot_buckets,
                                     std::span<const int> verify_row_buckets,
                                     std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !state_->batch_pool_initialized) return;
    const bool use_uva_ple = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (state_->has_ple && !use_uva_ple) return;

    constexpr std::size_t k_graph_warm_min_free_bytes = std::size_t{256} << 20;
    const std::size_t stop_floor_bytes = std::max(vram_floor_bytes, k_graph_warm_min_free_bytes);
    auto has_warm_headroom = [&]() -> bool {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (free_bytes < stop_floor_bytes) {
            perf::state().note("graph_warm_clamped",
                               "qwen4: stopped boot batch graph pre-warm at VRAM floor");
            return false;
        }
        return true;
    };

    Stream stream = stream_.get();
    Stream commit_stream = state_->aux_stream ? state_->aux_stream.get() : stream;
    const bool has_taps = drafter_ != nullptr && drafter_->has_taps() && num_taps_ > 0;
    const int max_slot_rows =
        drafter_ != nullptr ? std::max(1, 1 + drafter_->max_tokens()) : 16;

    std::array<SlotInput, k_max_active_slots> dummy_slots{};
    std::array<SlotSampling, k_max_active_slots> greedy_sampling{};
    std::array<SlotSampling, k_max_active_slots> stochastic_sampling{};
    std::array<SlotSampling, k_max_active_slots> topk_sampling{};
    for (int i = 0; i < k_max_active_slots; ++i) {
        dummy_slots[static_cast<std::size_t>(i)].slot_id = i;
        stochastic_sampling[static_cast<std::size_t>(i)].params.temperature = 0.7f;
        stochastic_sampling[static_cast<std::size_t>(i)].params.top_p = 0.95f;
        stochastic_sampling[static_cast<std::size_t>(i)].has_gumbel_coupling = true;
        topk_sampling[static_cast<std::size_t>(i)].params.temperature = 0.7f;
        topk_sampling[static_cast<std::size_t>(i)].params.top_p = 0.95f;
        topk_sampling[static_cast<std::size_t>(i)].params.top_k = 20;
        topk_sampling[static_cast<std::size_t>(i)].has_gumbel_coupling = true;
    }

    auto warm_one_forward = [&](int bucket_slots, int verify_rows,
                                const std::array<SlotSampling, k_max_active_slots>& sampling_src,
                                bool record_taps, uint8_t gdn_parity) -> bool {
        const int batch_rows = verify_rows > 0 ? verify_rows : bucket_slots;
        if (batch_rows > state_->batch_logits_rows) return true;
        BatchRequest dummy_req{};
        dummy_req.bucket_slots = bucket_slots;
        dummy_req.verify_bucket_rows = verify_rows;
        dummy_req.active_slots = bucket_slots;
        dummy_req.total_rows = batch_rows;
        dummy_req.slots = std::span<const SlotInput>(dummy_slots.data(),
                                                     static_cast<std::size_t>(bucket_slots));
        dummy_req.sampling = std::span<const SlotSampling>(sampling_src.data(),
                                                           static_cast<std::size_t>(bucket_slots));
        dummy_req.record_taps = record_taps;
        dummy_req.allow_graph = true;

        const bool supports_s8tc_q6k =
            kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, batch_rows, 1);
        BatchGraphKey key{};
        key.sampler = state_->batch_sampler.select_graph_key(
            dummy_req, state_->pruned_unembed.ready, supports_s8tc_q6k);
        key.bucket_slots = bucket_slots;
        key.verify_bucket_rows = verify_rows;
        key.record_taps = record_taps;
        key.kv_format = state_->kv_fmt;
        key.sparse_qsa = false;
        key.moe_cache_active = weights_->moe_cache_live_slots > 0;
        key.use_uva_ple = use_uva_ple;
        key.gdn_stash_parity = gdn_parity;
        if (batch_graphs_.contains(key)) return true;
        if (!has_warm_headroom()) return false;
        const auto replay = model::capture_only(batch_graphs_, key, stream, [&] {
            nn::Ctx ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                        state_->decode_scratch.capacity_bytes(), stream);
            emit_batch_full(ctx, dummy_req, key);
        });
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("graph_warm_capture_failed",
                               replay.error ? replay.error : "qwen4: boot forward capture fallback");
        }
        return true;
    };

    auto warm_one_commit = [&](int bucket_slots, bool is_spec) -> bool {
        BatchCommitGraphKey commit_key{};
        commit_key.bucket_slots = bucket_slots;
        commit_key.is_spec = is_spec;
        commit_key.kv_format = state_->kv_fmt;
        commit_key.has_ple = state_->has_ple;
        if (batch_commit_graphs_.contains(commit_key)) return true;
        if (!has_warm_headroom()) return false;
        const auto replay = model::capture_only(batch_commit_graphs_, commit_key, commit_stream,
                                                [&] { emit_batch_commit(commit_key, commit_stream); });
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("graph_warm_capture_failed",
                               replay.error ? replay.error : "qwen4: boot commit capture fallback");
        }
        return true;
    };

    constexpr std::size_t k_warm_graph_cap = 120;
    auto bucket_verify_limit = [&](int bucket_slots) -> int {
        const int suffix_or_neural_max =
            bucket_slots > 1 ? std::max(bucket_slots * max_slot_rows, 32) : max_slot_rows;
        return std::min(state_->fitted_spec_verify_rows, suffix_or_neural_max);
    };

    for (int bucket_slots : slot_buckets) {
        if (bucket_slots < 1 || bucket_slots > state_->max_slots) continue;
        if (state_->fitted_spec_verify_rows > 0) {
            if (!warm_one_commit(bucket_slots, true)) return;
        }
        if (!warm_one_commit(bucket_slots, false)) return;
        if (!warm_one_forward(bucket_slots, 0, greedy_sampling, has_taps, 0)) return;
        if (has_taps && !warm_one_forward(bucket_slots, 0, greedy_sampling, false, 0)) return;
        if (state_->fitted_spec_verify_rows > 0) {
            const int bucket_max_rows = bucket_verify_limit(bucket_slots);
            for (int verify_rows : verify_row_buckets) {
                if (verify_rows < bucket_slots || verify_rows > bucket_max_rows) continue;
                for (uint8_t parity : {uint8_t{0}, uint8_t{1}}) {
                    if (batch_graphs_.entries.size() >= k_warm_graph_cap) return;
                    if (!warm_one_forward(bucket_slots, verify_rows, greedy_sampling, has_taps,
                                          parity)) {
                        return;
                    }
                }
            }
        }
    }

    if (has_taps && state_->fitted_spec_verify_rows > 0) {
        for (int bucket_slots : slot_buckets) {
            if (bucket_slots < 1 || bucket_slots > state_->max_slots) continue;
            const int bucket_max_rows = bucket_verify_limit(bucket_slots);
            for (int verify_rows : verify_row_buckets) {
                if (verify_rows < bucket_slots || verify_rows > bucket_max_rows) continue;
                for (uint8_t parity : {uint8_t{0}, uint8_t{1}}) {
                    if (batch_graphs_.entries.size() >= k_warm_graph_cap) return;
                    if (!warm_one_forward(bucket_slots, verify_rows, greedy_sampling, false,
                                          parity)) {
                        return;
                    }
                }
            }
        }
    }

    for (int bucket_slots : slot_buckets) {
        if (bucket_slots < 2 || bucket_slots > state_->max_slots) continue;
        if (batch_graphs_.entries.size() >= k_warm_graph_cap) break;
        if (!warm_one_forward(bucket_slots, 0, stochastic_sampling, has_taps, 0)) return;
        if (state_->pruned_unembed.ready && batch_graphs_.entries.size() < k_warm_graph_cap) {
            if (!warm_one_forward(bucket_slots, 0, topk_sampling, has_taps, 0)) return;
        }
        if (state_->fitted_spec_verify_rows > 0) {
            const int bucket_max_rows = bucket_verify_limit(bucket_slots);
            for (int verify_rows : verify_row_buckets) {
                if (batch_graphs_.entries.size() >= k_warm_graph_cap) break;
                if (verify_rows < bucket_slots || verify_rows > bucket_max_rows) continue;
                for (uint8_t parity : {uint8_t{0}, uint8_t{1}}) {
                    if (batch_graphs_.entries.size() >= k_warm_graph_cap) break;
                    if (!warm_one_forward(bucket_slots, verify_rows, stochastic_sampling, has_taps,
                                          parity)) {
                        return;
                    }
                    if (state_->pruned_unembed.ready &&
                        batch_graphs_.entries.size() < k_warm_graph_cap) {
                        if (!warm_one_forward(bucket_slots, verify_rows, topk_sampling, has_taps,
                                              parity)) {
                            return;
                        }
                    }
                }
            }
        }
    }
}

BatchResult Qwen4Runtime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "qwen4::step_batch: init_batch_pool not called");
    sync_pending_draft_prompt();
    BatchRequest effective_req = req;
    effective_req.bucket_slots = std::min(
        models::pick_slot_bucket(std::max(req.active_slots, req.bucket_slots), state_->max_slots),
        state_->max_slots);
    const int bucket_slots = effective_req.bucket_slots;
    const int batch_rows =
        effective_req.verify_bucket_rows > 0 ? effective_req.verify_bucket_rows : bucket_slots;
    SEPPIA_CHECK(effective_req.active_slots >= 0 && effective_req.active_slots <= bucket_slots &&
                     bucket_slots >= 1 && bucket_slots <= state_->max_slots &&
                     batch_rows >= bucket_slots && batch_rows <= state_->batch_logits_rows,
                 "qwen4::step_batch: bucket dimensions out of range");

    Stream stream = stream_.get();
    const bool is_spec_step = effective_req.is_spec_verify();
    uint8_t cur_gdn_parity = 0;
    if (!is_spec_step || state_->num_gdn <= 0) {
        flush_pending_gdn_commits(stream);
    } else {
        cur_gdn_parity = state_->batch_gdn_stash_parity & 1u;
        if (state_->pending_batch_gdn.active) {
            bool all_present = (cur_gdn_parity == (state_->pending_batch_gdn.parity ^ 1u));
            for (int pi = 0; all_present && pi < state_->pending_batch_gdn.bucket_slots; ++pi) {
                const int32_t sid =
                    state_->pending_batch_gdn.slots[static_cast<std::size_t>(pi)].slot_id;
                const int32_t acc =
                    state_->pending_batch_gdn.accepted[static_cast<std::size_t>(pi)];
                if (sid < 0 || acc <= 0) continue;
                bool found = false;
                for (int bi = 0; bi < req.active_slots; ++bi) {
                    if (req.slots[static_cast<std::size_t>(bi)].slot_id == sid) {
                        found = true;
                        break;
                    }
                }
                if (!found) all_present = false;
            }
            if (!all_present) {
                flush_pending_gdn_commits(stream);
            }
        }
        std::memset(state_->host_prev_gdn_offsets_pinned, 0,
                    static_cast<std::size_t>(bucket_slots) * sizeof(int32_t));
        std::memset(state_->host_prev_gdn_accepted_pinned, 0,
                    static_cast<std::size_t>(bucket_slots) * sizeof(int32_t));
        if (state_->pending_batch_gdn.active) {
            for (int bi = 0; bi < req.active_slots; ++bi) {
                const int32_t sid = req.slots[static_cast<std::size_t>(bi)].slot_id;
                if (sid < 0) continue;
                for (int pi = 0; pi < state_->pending_batch_gdn.bucket_slots; ++pi) {
                    const SlotInput& ps =
                        state_->pending_batch_gdn.slots[static_cast<std::size_t>(pi)];
                    const int32_t acc =
                        state_->pending_batch_gdn.accepted[static_cast<std::size_t>(pi)];
                    if (ps.slot_id == sid && acc > 0) {
                        state_->host_prev_gdn_offsets_pinned[bi] = ps.offset_rows;
                        state_->host_prev_gdn_accepted_pinned[bi] = acc;
                        break;
                    }
                }
            }
            state_->pending_batch_gdn.active = false;
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_prev_gdn_offsets,
                                   state_->host_prev_gdn_offsets_pinned,
                                   static_cast<std::size_t>(bucket_slots) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_prev_gdn_accepted,
                                   state_->host_prev_gdn_accepted_pinned,
                                   static_cast<std::size_t>(bucket_slots) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }

    const std::size_t per_slot_gdn_bytes =
        (static_cast<std::size_t>(state_->gdn_rec_slot_stride) +
         static_cast<std::size_t>(state_->num_gdn) *
             static_cast<std::size_t>(state_->gdn_conv_slot_stride)) *
        sizeof(float);
    const bool suspend_l2 =
        state_->l2_persist_window_bytes > 0 && bucket_slots > 1 &&
        static_cast<std::size_t>(bucket_slots) * per_slot_gdn_bytes * 10u >
            cfg_.facts.l2_bytes * 9u;
    std::optional<cuda::L2PersistSuspendGuard> l2_suspend;
    if (suspend_l2) {
        l2_suspend.emplace(stream, state_->aux_stream ? state_->aux_stream.get() : nullptr);
    }

    state_->batch_sampler.stage_request(effective_req, stream);

    std::memset(state_->host_batch_tokens_pinned, 0,
                static_cast<std::size_t>(batch_rows) * sizeof(int32_t));
    int max_seq_end_tokens = 0;
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        if (slot_input.slot_id < 0) continue;
        state_->host_batch_tokens_pinned[slot_input.offset_rows] = slot_input.token_id;
        const int draft_base = slot_input.offset_rows - slot_idx;
        for (int draft_idx = 0; draft_idx < slot_input.draft_tokens; ++draft_idx) {
            state_->host_batch_tokens_pinned[slot_input.offset_rows + 1 + draft_idx] =
                req.draft_token_ids[static_cast<std::size_t>(draft_base + draft_idx)];
        }
        max_seq_end_tokens =
            std::max(max_seq_end_tokens, slot_input.seq_tokens + 1 + slot_input.draft_tokens);
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                               static_cast<std::size_t>(batch_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    if (weights_->embed_on_host && state_->dev_batch_embed_stage != nullptr) {
        const std::size_t embed_row_bytes =
            static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        const auto* embed_base = static_cast<const std::byte*>(weights_->embed.data);
        if (state_->host_batch_embed_stage_pinned != nullptr) {
            auto* stage_dst = reinterpret_cast<std::byte*>(state_->host_batch_embed_stage_pinned);
            for (int row = 0; row < batch_rows; ++row) {
                const int32_t token_id = std::clamp(state_->host_batch_tokens_pinned[row], 0,
                                                    model_.vocab_size - 1);
                std::memcpy(stage_dst + static_cast<std::size_t>(row) * embed_row_bytes,
                            embed_base + static_cast<std::size_t>(token_id) * embed_row_bytes,
                            embed_row_bytes);
            }
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_batch_embed_stage, state_->host_batch_embed_stage_pinned,
                static_cast<std::size_t>(batch_rows) * embed_row_bytes, cudaMemcpyHostToDevice,
                stream));
        } else {
            for (int row = 0; row < batch_rows; ++row) {
                const int32_t token_id = std::clamp(state_->host_batch_tokens_pinned[row], 0,
                                                    model_.vocab_size - 1);
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->dev_batch_embed_stage + static_cast<std::size_t>(row) * model_.hidden,
                    embed_base + static_cast<std::size_t>(token_id) * embed_row_bytes,
                    embed_row_bytes, cudaMemcpyHostToDevice, stream));
            }
        }
    }

    const bool use_uva_ple = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (use_uva_ple) {
        const int prev_token_count = std::min(
            k_max_ple_ngram - 1, std::max(0, weights_->ple_table.params().ngram_size - 1));
        for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
            const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
            if (slot_input.slot_id < 0) continue;
            int32_t* dst = state_->host_slot_ple_prev_pinned +
                           static_cast<std::size_t>(slot_input.slot_id) * k_max_ple_ngram;
            const auto& src =
                state_->host_slot_ple_prev[static_cast<std::size_t>(slot_input.slot_id)];
            for (int i = 0; i < prev_token_count; ++i) dst[i] = src[static_cast<std::size_t>(i)];
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_slot_ple_prev, state_->host_slot_ple_prev_pinned,
            static_cast<std::size_t>(state_->max_slots) * k_max_ple_ngram * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
    } else if (state_->has_ple) {
        const PleParams& pp = weights_->ple_table.params();
        const int prev_token_count = std::min(k_max_ple_ngram - 1, std::max(0, pp.ngram_size - 1));
        std::vector<int32_t> row_ids(
            static_cast<std::size_t>(batch_rows) * static_cast<std::size_t>(pp.n_heads), 0);
        for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
            const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
            if (slot_input.slot_id < 0) continue;
            const int slot_rows = 1 + slot_input.draft_tokens;
            const auto& prev =
                state_->host_slot_ple_prev[static_cast<std::size_t>(slot_input.slot_id)];
            hash_tokens(
                pp,
                std::span<const int32_t>(state_->host_batch_tokens_pinned + slot_input.offset_rows,
                                         static_cast<std::size_t>(slot_rows)),
                std::span<const int32_t>(prev.data(), static_cast<std::size_t>(prev_token_count)),
                std::span<int32_t>(
                    row_ids.data() + static_cast<std::size_t>(slot_input.offset_rows) * pp.n_heads,
                    static_cast<std::size_t>(slot_rows) * pp.n_heads));
        }
        if (state_->ple_host_in_flight[0]) {
            cuda::sync_stage(state_->ple_host_done[0]);
            state_->ple_host_in_flight[0] = false;
        }
        weights_->ple_table.gather_rows_raw(row_ids, state_->ple_host_ring[0].data());
        state_->ple_dev_raw[0].copy_from_host_async(
            state_->ple_host_ring[0].data(), row_ids.size() * state_->ple_row_bytes, stream);
        state_->ple_active_slot = 0;
    }

    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int top_blocks = idx_budget / idx_ratio;
    const bool sparse_qsa = top_blocks > 0 && (max_seq_end_tokens / idx_ratio) > top_blocks;

    const bool supports_s8tc_q6k =
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, batch_rows, 1);
    BatchGraphKey key{};
    key.sampler = state_->batch_sampler.select_graph_key(effective_req, state_->pruned_unembed.ready,
                                                         supports_s8tc_q6k);
    key.bucket_slots = bucket_slots;
    key.verify_bucket_rows = effective_req.verify_bucket_rows;
    key.record_taps = effective_req.record_taps && num_taps_ > 0;
    key.kv_format = state_->kv_fmt;
    key.sparse_qsa = sparse_qsa;
    key.moe_cache_active = weights_->moe_cache_live_slots > 0;
    key.use_uva_ple = use_uva_ple;
    key.gdn_stash_parity = is_spec_step ? cur_gdn_parity : 0;

    bool was_capture = false;
    const bool use_graph =
        effective_req.allow_graph && graphs_enabled_ && (!state_->has_ple || use_uva_ple);
    auto run_full = [&]() {
        nn::Ctx ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                    state_->decode_scratch.capacity_bytes(), stream);
        emit_batch_full(ctx, effective_req, key);
    };
    if (use_graph) {
        const auto replay = model::capture_or_replay(batch_graphs_, key, stream, run_full);
        was_capture = (replay.status == model::GraphReplay::captured);
        if (replay.status == model::GraphReplay::fallback) run_full();
        model::record_graph_result(
            effective_req.is_spec_verify() ? perf::state().spec_graph : perf::state().decode_graph,
            replay);
    } else {
        if (!graphs_enabled_) {
            (effective_req.is_spec_verify() ? perf::state().spec_graph : perf::state().decode_graph)
                .hit(false, "disabled by config", false);
        } else if (effective_req.allow_graph) {
            perf::state().note("batch_graph_bypass", "PLE without UVA");
        }
        run_full();
    }

    BatchCommitGraphKey commit_key{};
    commit_key.bucket_slots = bucket_slots;
    commit_key.is_spec = effective_req.is_spec_verify();
    commit_key.kv_format = state_->kv_fmt;
    commit_key.has_ple = state_->has_ple;
    if (state_->aux_stream) {
        Stream aux_stream = state_->aux_stream.get();
        state_->ev_batch_verify_done.record(stream);
        state_->ev_batch_verify_done.wait(aux_stream);
        if (use_graph) {
            const auto commit_replay =
                model::capture_or_replay(batch_commit_graphs_, commit_key, aux_stream,
                                         [&] { emit_batch_commit(commit_key, aux_stream); });
            if (commit_replay.status == model::GraphReplay::fallback) {
                emit_batch_commit(commit_key, aux_stream);
            }
        } else {
            emit_batch_commit(commit_key, aux_stream);
        }
        state_->ev_batch_commit_done.record(aux_stream);
        state_->batch_commit_pending = true;
    } else {
        emit_batch_commit(commit_key, stream);
    }

    const float* const logits_for_logprobs =
        (key.sampler.head_path == models::HeadPath::dense_logits) ? state_->dev_batch_logits
                                                                  : nullptr;
    BatchResult result = state_->batch_sampler.download_and_commit(
        effective_req, stream, logits_for_logprobs, model_.vocab_size);
    result.was_graph_capture = was_capture;
    if (key.record_taps && state_->dev_batch_taps != nullptr) {
        result.verified_taps_bf16_dev = state_->dev_batch_taps;
        result.tap_row_stride_elems = num_taps_ * model_.hidden;
    }

    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        if (slot_input.slot_id >= 0 && slot_input.new_page_id >= 0 &&
            slot_input.new_logical_page >= 0 &&
            slot_input.new_logical_page < state_->max_pages_per_slot) {
            auto& pages = state_->host_slot_pages[static_cast<std::size_t>(slot_input.slot_id)];
            if (static_cast<int>(pages.size()) <= slot_input.new_logical_page) {
                pages.resize(static_cast<std::size_t>(slot_input.new_logical_page + 1), -1);
            }
            pages[static_cast<std::size_t>(slot_input.new_logical_page)] = slot_input.new_page_id;
        }
    }

    if (is_spec_step && state_->num_gdn > 0) {
        PendingBatchGdnCommit next_pending{};
        next_pending.parity = cur_gdn_parity;
        next_pending.bucket_slots = bucket_slots;
        next_pending.active_count = req.active_slots;
        for (const LayerWeights& lw : weights_->layers) {
            if (!lw.full_attn) {
                next_pending.head_map = lw.gdn.head_map;
                break;
            }
        }
        bool any_accepted = false;
        for (int b = 0; b < bucket_slots; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            if (b < req.active_slots) {
                next_pending.slots[bu] = req.slots[bu];
                const int32_t acc =
                    b < static_cast<int>(result.slot_accepted_tokens.size())
                        ? result.slot_accepted_tokens[bu]
                        : 0;
                next_pending.accepted[bu] = acc;
                if (next_pending.slots[bu].slot_id >= 0 && acc > 0) any_accepted = true;
            } else {
                next_pending.slots[bu] = SlotInput{};
                next_pending.slots[bu].slot_id = -1;
                next_pending.accepted[bu] = 0;
            }
        }
        if (any_accepted) {
            next_pending.active = true;
            state_->pending_batch_gdn = next_pending;
            state_->batch_gdn_stash_parity = cur_gdn_parity ^ 1u;
        }
    }

    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        const int accepted_tokens =
            slot_idx < static_cast<int>(result.slot_accepted_tokens.size())
                ? result.slot_accepted_tokens[static_cast<std::size_t>(slot_idx)]
                : 0;
        if (slot_input.slot_id < 0 || accepted_tokens <= 0) continue;
        if (state_->has_ple) {
            shift_slot_ple_prev(
                slot_input.slot_id,
                std::span<const int32_t>(state_->host_batch_tokens_pinned + slot_input.offset_rows,
                                         static_cast<std::size_t>(accepted_tokens)));
        }
        state_->host_slot_pos[static_cast<std::size_t>(slot_input.slot_id)] =
            slot_input.seq_tokens + accepted_tokens;
    }
    return result;
}

}  // namespace seppia::models::qwen4
