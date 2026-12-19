#include "models/qwen35/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/nvfp4_decode.h"
#include "kernels/norm/norm.h"
#include "models/common/head_policy.h"
#include "models/common/hybrid_ops.h"
#include "models/common/weight_helpers.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

bool any_dp4a_weight(int tokens, std::initializer_list<const weights::Dense*> ws) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_batch_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && w->data != nullptr && kernels::dense::can_prepare_q8_1(*w, tokens)) {
            return true;
        }
    }
    return false;
}

kernels::dense::Q8Scratch q8_scratch_if(bool enabled, int slot = 0) {
    return enabled ? kernels::dense::q8_1_scratch(slot) : kernels::dense::Q8Scratch{};
}

void* offset_bytes(void* p, int slot, int64_t stride) noexcept {
    if (p == nullptr || slot == 0 || stride == 0) return p;
    return static_cast<std::byte*>(p) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

bool prepare_shared_q8(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                       std::initializer_list<const weights::Dense*> ws) {
    if (c.is_measuring() || x.rows <= 0 || x.rows > kernels::dense::k_max_batch_decode_m) {
        return false;
    }
    int n_dp4a = 0;
    bool needs_sum = false;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || w->data == nullptr || !kernels::dense::can_prepare_q8_1(*w, x.rows)) {
            continue;
        }
        ++n_dp4a;
        needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
    }
    if (n_dp4a < 2) return false;
    kernels::dense::prepare_q8_1(x.data, x.rows, x.cols, needs_sum, c.stream);
    return true;
}

bool layer_wants_input_q8(const LayerWeights& lw, int tokens) noexcept {
    if (lw.full_attn) {
        return any_dp4a_weight(tokens, {&lw.attn.qkv, &lw.attn.q, &lw.attn.k, &lw.attn.v});
    }
    return any_dp4a_weight(tokens, {&lw.gdn.qkv_z, &lw.gdn.qkv, &lw.gdn.z, &lw.gdn.ba, &lw.gdn.b,
                                    &lw.gdn.a});
}

std::size_t dense_l2_warm_bytes(const weights::Dense& d) noexcept {
    if (d.data == nullptr || d.rows <= 0 || d.cols <= 0) return 0;
    if (d.layout == weights::DenseLayout::s8tc_16x32) {
        return kernels::dense::s8tc_matrix_bytes(d.format, d.rows, d.cols);
    }
    if (d.layout != weights::DenseLayout::row_major) return 0;
    const weights::FormatSpec spec = weights::dense_spec(d.format);
    if ((d.format == weights::DenseFormat::q8_0 && d.scales != nullptr) || spec.allows_tail_cols) {
        return static_cast<std::size_t>(d.rows) * static_cast<std::size_t>(d.cols);
    }
    if (spec.qk <= 0 || spec.block_bytes == 0 || (d.cols % spec.qk) != 0) return 0;
    return static_cast<std::size_t>(d.rows) * static_cast<std::size_t>(d.cols / spec.qk) *
           spec.block_bytes;
}

std::pair<const void*, std::size_t> next_layer_dense_prefetch(const Weights& weights,
                                                              const MoeWeights& mw) noexcept {
    const std::size_t n_layers = weights.layers.size();
    for (std::size_t i = 0; i < n_layers; ++i) {
        if (&weights.layers[i].moe != &mw) continue;
        const weights::Dense* target = nullptr;
        if (i + 1 < n_layers) {
            const LayerWeights& next = weights.layers[i + 1];
            if (next.full_attn) {
                target = next.attn.has_fused_qkv() ? &next.attn.qkv : &next.attn.q;
            } else {
                target = (next.gdn.qkv_z.data != nullptr) ? &next.gdn.qkv_z : &next.gdn.qkv;
            }
        } else {
            target = &weights.lm_head;
        }
        if (target != nullptr) {
            const std::size_t bytes = dense_l2_warm_bytes(*target);
            if (bytes > 0) return {target->data, bytes};
        }
        break;
    }
    return {nullptr, 0};
}

}  // namespace

void Qwen35Runtime::run_dense_proj(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                                   const weights::Dense& w, nn::Tensor<__nv_bfloat16> out,
                                   bool x_q8_ready, int q8_slot) const {
    const int m = x.rows;
    if (m <= 0) return;
    if (x_q8_ready && kernels::dense::can_prepare_q8_1(w, m)) {
        if (!c.is_measuring()) {
            kernels::dense::gemv_bf16_prepared(x.data, m, w.cols, w, out.data, cfg_.facts,
                                               cfg_.profile.precision.paths, c.stream, q8_slot);
        }
        return;
    }
    const nn::Linear lin{w, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
    lin.forward(c, x, out);
}

void Qwen35Runtime::run_linear_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_idx,
                                     nn::Tensor<const __nv_bfloat16> x_norm,
                                     nn::Tensor<__nv_bfloat16> h,
                                     nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                                     const BatchStepSlots* bs, bool is_solo_deferred,
                                     const kernels::TreeSpec* solo_tree_spec, bool x_q8_ready,
                                     bool& post_q8_ready,
                                     std::span<const PrefillSlotSlice> pf_slices) const {
    auto sc = c.scope();
    const int tokens = x_norm.rows;
    const int hidden = model_.hidden;
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int conv_k = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int val_dim = v_heads * head_dim;
    const GdnWeights& gw = lw.gdn;
    const auto gi = static_cast<std::size_t>(gdn_idx);

    const bool has_qkvz = gw.qkv_z.data != nullptr;
    const bool has_ba = gw.ba.data != nullptr;

    nn::Tensor<__nv_bfloat16> qkvz_buf{};
    nn::Tensor<__nv_bfloat16> qkv_buf{};
    nn::Tensor<__nv_bfloat16> z_buf{};
    nn::Tensor<__nv_bfloat16> ba_buf{};
    nn::Tensor<__nv_bfloat16> b_buf{};
    nn::Tensor<__nv_bfloat16> a_buf{};

    const int qkvz_cols = qkv_dim + val_dim + (gw.qkv_z_has_ba ? 2 * v_heads : 0);
    if (has_qkvz) {
        qkvz_buf = c.alloc<__nv_bfloat16>(tokens, qkvz_cols);
    } else {
        qkv_buf = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
        z_buf = c.alloc<__nv_bfloat16>(tokens, val_dim);
    }
    if (!gw.qkv_z_has_ba) {
        if (has_ba) {
            ba_buf = c.alloc<__nv_bfloat16>(tokens, 2 * v_heads);
        } else {
            b_buf = c.alloc<__nv_bfloat16>(tokens, v_heads);
            a_buf = c.alloc<__nv_bfloat16>(tokens, v_heads);
        }
    }

    const bool shared_q8 =
        x_q8_ready || prepare_shared_q8(c, x_norm, {&gw.qkv_z, &gw.qkv, &gw.z, &gw.ba, &gw.b, &gw.a});

    if (has_qkvz) {
        run_dense_proj(c, x_norm, gw.qkv_z, qkvz_buf, shared_q8);
    } else {
        run_dense_proj(c, x_norm, gw.qkv, qkv_buf, shared_q8);
        run_dense_proj(c, x_norm, gw.z, z_buf, shared_q8);
    }
    if (!gw.qkv_z_has_ba) {
        if (has_ba) {
            run_dense_proj(c, x_norm, gw.ba, ba_buf, shared_q8);
        } else {
            run_dense_proj(c, x_norm, gw.b, b_buf, shared_q8);
            run_dense_proj(c, x_norm, gw.a, a_buf, shared_q8);
        }
    }

    const __nv_bfloat16* qkv_ptr = has_qkvz ? qkvz_buf.data : qkv_buf.data;
    const int qkv_stride = has_qkvz ? qkvz_cols : qkv_dim;
    const __nv_bfloat16* z_ptr = has_qkvz ? (qkvz_buf.data + qkv_dim) : z_buf.data;
    const int z_stride = has_qkvz ? qkvz_cols : val_dim;
    const __nv_bfloat16* b_ptr =
        gw.qkv_z_has_ba ? (qkvz_buf.data + qkv_dim + val_dim)
                        : (has_ba ? ba_buf.data : b_buf.data);
    const __nv_bfloat16* a_ptr =
        gw.qkv_z_has_ba ? (qkvz_buf.data + qkv_dim + val_dim + v_heads)
                        : (has_ba ? (ba_buf.data + v_heads) : a_buf.data);
    const int ba_stride = gw.qkv_z_has_ba ? qkvz_cols : (has_ba ? 2 * v_heads : v_heads);

    auto gated_out = c.alloc<__nv_bfloat16>(tokens, val_dim);
    auto o_out = c.alloc<__nv_bfloat16>(tokens, hidden);
    const bool want_out_q8 = !is_prefill && kernels::dense::can_prepare_q8_1(gw.out, tokens);
    const auto out_q8 = q8_scratch_if(want_out_q8);
    bool out_q8_ready = false;

    const auto shape = make_gdn_shape(
        model_, static_cast<std::size_t>(state_->num_gdn), cfg_.facts.l2_bytes, gw.head_map,
        bs != nullptr ? bs->bucket_slots : 1,
        cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state);

    if (is_prefill) {
        auto gdn_raw_out = c.alloc<__nv_bfloat16>(tokens, val_dim);
        int max_slice_toks = tokens;
        if (!pf_slices.empty()) {
            max_slice_toks = 0;
            for (const PrefillSlotSlice& sl : pf_slices) {
                max_slice_toks = std::max(max_slice_toks, sl.tokens);
            }
        }
        auto gdn_ws =
            c.alloc_ws(kernels::gdn::prefill_conv_workspace_bytes(shape, std::max(1, max_slice_toks)));
        if (!c.is_measuring()) {
            const int bank = state_->pending_gdn.cur_bank & 1;
            const auto bu = static_cast<std::size_t>(bank);
            const auto run_slice = [&](int slot_id, int tok_off, int tok_cnt) {
                float* conv_st =
                    state_->gdn_conv[bu][gi] +
                    static_cast<std::size_t>(slot_id) * state_->gdn_conv_slot_stride_elems;
                float* rec_st =
                    state_->gdn_rec[gi] +
                    static_cast<std::size_t>(slot_id) * state_->gdn_rec_slot_stride_elems;
                const kernels::gdn::PrefillConvArgs pa{
                    .qkv = qkv_ptr + static_cast<std::size_t>(tok_off) * qkv_stride,
                    .qkv_stride = qkv_stride,
                    .conv_w = gw.conv_w,
                    .conv_state_in = conv_st,
                    .conv_state_out = conv_st,
                    .a = a_ptr + static_cast<std::size_t>(tok_off) * ba_stride,
                    .b = b_ptr + static_cast<std::size_t>(tok_off) * ba_stride,
                    .ba_stride = ba_stride,
                    .a_log = gw.a_log,
                    .dt_bias = gw.dt_bias,
                    .a_is_neg_exp = gw.a_is_neg_exp,
                    .state_in = rec_st,
                    .state_out = rec_st,
                    .out = gdn_raw_out.data + static_cast<std::size_t>(tok_off) * val_dim,
                    .tokens = tok_cnt,
                    .sms = cfg_.facts.sms,
                    .workspace = gdn_ws.data,
                    .workspace_bytes = gdn_ws.bytes,
                };
                kernels::gdn::prefill_conv(shape, pa, c.stream);
                const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
                float* conv_other =
                    state_->gdn_conv[static_cast<std::size_t>(bank ^ 1)][gi] +
                    static_cast<std::size_t>(slot_id) * state_->gdn_conv_slot_stride_elems;
                CUDA_CHECK(cudaMemcpyAsync(conv_other, conv_st, conv_b, cudaMemcpyDeviceToDevice,
                                           c.stream));
            };
            if (pf_slices.empty()) {
                run_slice(0, 0, tokens);
            } else {
                for (const PrefillSlotSlice& sl : pf_slices) {
                    if (sl.tokens > 0) run_slice(sl.slot_id, sl.offset, sl.tokens);
                }
            }
            kernels::gdn::rms_norm_gated_sigmoid_strided(
                gdn_raw_out.data, z_ptr, z_stride, gw.norm_w, tokens, v_heads, head_dim,
                model_.rms_norm_eps, gated_out.data, c.stream, kernels::gdn::GateAct::silu);
        }
    } else if (bs != nullptr) {
        if (!c.is_measuring()) {
            kernels::gdn::DeferredBanks banks{};
            for (int b = 0; b < 2; ++b) {
                const auto bu = static_cast<std::size_t>(b);
                banks.conv_state[b] = state_->gdn_conv[bu][gi];
                banks.qkv_conv[b] = state_->gdn_qkv_conv_stash[bu][gi];
                banks.conv_in[b] = state_->gdn_conv_in_stash[bu][gi];
                banks.a[b] = state_->gdn_a_stash[bu][gi];
                banks.b[b] = state_->gdn_b_stash[bu][gi];
            }
            banks.qkv_stride = qkv_dim;
            banks.ba_stride = v_heads;
            banks.cur_bank_dev = &state_->dev_step_in->cur_gdn_bank;
            banks.prev_slot_offsets = state_->dev_step_in->prev_slot_offsets;
            banks.prev_slot_accepted = state_->dev_step_in->prev_slot_accepted;
            banks.prev_slot_commits = state_->dev_step_in->prev_slot_commits;

            out_q8_ready = kernels::gdn::conv1d_recurrent_deferred_norm_gated_slots(
                shape, qkv_ptr, qkv_stride, gw.conv_w, state_->gdn_conv_slot_stride_elems, a_ptr,
                b_ptr, gw.a_log, gw.dt_bias, gw.a_is_neg_exp, state_->gdn_rec[gi],
                state_->gdn_rec_slot_stride_elems, z_ptr, z_stride, gw.norm_w, gated_out.data,
                out_q8.qs, out_q8.ds, state_->dev_gdn_head_counters, bs->slots_dev,
                bs->bucket_slots, tokens, banks, c.stream, ba_stride, bs->slot_trees_dev);
        }
    } else if (is_solo_deferred) {
        if (!c.is_measuring()) {
            kernels::gdn::DeferredBanks banks{};
            for (int b = 0; b < 2; ++b) {
                const auto bu = static_cast<std::size_t>(b);
                banks.conv_state[b] = state_->gdn_conv[bu][gi];
                banks.qkv_conv[b] = state_->gdn_qkv_conv_stash[bu][gi];
                banks.conv_in[b] = state_->gdn_conv_in_stash[bu][gi];
                banks.a[b] = state_->gdn_a_stash[bu][gi];
                banks.b[b] = state_->gdn_b_stash[bu][gi];
            }
            banks.qkv_stride = qkv_dim;
            banks.ba_stride = v_heads;
            banks.cur_bank_dev = &state_->dev_step_in->cur_gdn_bank;
            banks.prev_tree_commit = &state_->dev_step_in->prev_tree_commit;

            out_q8_ready = kernels::gdn::conv1d_recurrent_deferred_norm_gated_q8(
                shape, qkv_ptr, qkv_stride, gw.conv_w, a_ptr, b_ptr, gw.a_log, gw.dt_bias,
                gw.a_is_neg_exp, state_->gdn_rec[gi], z_ptr, z_stride, gw.norm_w, gated_out.data,
                out_q8.qs, out_q8.ds, state_->dev_gdn_head_counters, tokens, solo_tree_spec, banks,
                c.stream, ba_stride);
        }
    } else {
        auto qkv_conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
        if (!c.is_measuring()) {
            const int bank = state_->pending_gdn.cur_bank & 1;
            const auto bu = static_cast<std::size_t>(bank);
            float* conv_st = state_->gdn_conv[bu][gi];
            float* rec_st = state_->gdn_rec[gi];
            if (tokens == 1 && !has_qkvz && !has_ba) {
                out_q8_ready = kernels::gdn::recurrent_step_conv_norm_gated_q8(
                    shape, qkv_ptr, gw.conv_w, conv_st, a_ptr, b_ptr, gw.a_log, gw.dt_bias,
                    gw.a_is_neg_exp, rec_st, rec_st, z_ptr, gw.norm_w, gated_out.data, out_q8.qs,
                    out_q8.ds, state_->dev_gdn_head_counters, c.stream);
            } else {
                kernels::gdn::conv1d_silu_strided(qkv_ptr, qkv_stride, gw.conv_w, conv_st, conv_st,
                                                  qkv_conv.data, tokens, qkv_dim, conv_k, c.stream);
                const int key_dim = k_heads * head_dim;
                out_q8_ready = kernels::gdn::recurrent_step_fused_norm_gated_q8(
                    shape, qkv_conv.data, qkv_conv.data + key_dim, qkv_conv.data + 2 * key_dim,
                    qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr, gw.a_log, gw.dt_bias, gw.a_is_neg_exp,
                    rec_st, rec_st, z_ptr, z_stride, gw.norm_w, gated_out.data, out_q8.qs,
                    out_q8.ds, state_->dev_gdn_head_counters, tokens, c.stream, nullptr, -1, -1,
                    ba_stride);
            }
            const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[static_cast<std::size_t>(bank ^ 1)][gi],
                                       conv_st, conv_b, cudaMemcpyDeviceToDevice, c.stream));
        }
    }

    run_dense_proj(c, gated_out, gw.out, o_out, out_q8_ready);

    const bool want_post_q8 =
        !is_prefill &&
        any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up, &lw.moe.shared_gate_inp});
    const auto post_q8 = q8_scratch_if(want_post_q8);
    if (!c.is_measuring()) {
        post_q8_ready = hybrid_ops::hc_post_combine(
            h.data, nullptr, o_out.data, nullptr, nullptr, nullptr, lw.post_norm,
            post_norm_out.data, tokens, hidden, 1, model_.rms_norm_eps, c.stream, post_q8.qs,
            post_q8.ds, nullptr);
    }
}

void Qwen35Runtime::run_full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_idx,
                                        nn::Tensor<const __nv_bfloat16> x_norm,
                                        nn::Tensor<__nv_bfloat16> h,
                                        nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                                        int64_t pos0, const int64_t* pos_dev, int kv_len,
                                        const int32_t* block_table, const BatchStepSlots* bs,
                                        const kernels::TreeSpec* solo_tree_spec,
                                        const int32_t* mrope_thw_dev, bool x_q8_ready,
                                        bool& post_q8_ready,
                                        std::span<const PrefillSlotSlice> pf_slices) const {
    auto sc = c.scope();
    const int tokens = x_norm.rows;
    const int hidden = model_.hidden;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int q_rows = q_heads * head_dim * 2;
    const int kv_rows = kv_heads * head_dim;
    const auto fi = static_cast<std::size_t>(full_idx);
    const FullAttnWeights& aw = lw.attn;
    const kernels::attn::GqaShape gqa_shape{q_heads, kv_heads, head_dim};
    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const bool use_mrope = (mrope_thw_dev != nullptr);

    nn::Tensor<__nv_bfloat16> qkv_buf{};
    nn::Tensor<__nv_bfloat16> qg_buf{};
    nn::Tensor<__nv_bfloat16> k_buf{};
    nn::Tensor<__nv_bfloat16> v_buf{};

    const int qkv_cols = q_rows + 2 * kv_rows;
    if (aw.has_fused_qkv()) {
        qkv_buf = c.alloc<__nv_bfloat16>(tokens, qkv_cols);
        run_dense_proj(c, x_norm, aw.qkv, qkv_buf, x_q8_ready);
    } else {
        qg_buf = c.alloc<__nv_bfloat16>(tokens, q_rows);
        k_buf = c.alloc<__nv_bfloat16>(tokens, kv_rows);
        v_buf = c.alloc<__nv_bfloat16>(tokens, kv_rows);
        const bool shared_q8 = x_q8_ready || prepare_shared_q8(c, x_norm, {&aw.q, &aw.k, &aw.v});
        run_dense_proj(c, x_norm, aw.q, qg_buf, shared_q8);
        run_dense_proj(c, x_norm, aw.k, k_buf, shared_q8);
        run_dense_proj(c, x_norm, aw.v, v_buf, shared_q8);
    }

    const __nv_bfloat16* qg_ptr = aw.has_fused_qkv() ? qkv_buf.data : qg_buf.data;
    const int qg_stride = aw.has_fused_qkv() ? qkv_cols : q_rows;
    const __nv_bfloat16* k_src = aw.has_fused_qkv() ? (qkv_buf.data + q_rows) : k_buf.data;
    const int k_stride = aw.has_fused_qkv() ? qkv_cols : kv_rows;
    const __nv_bfloat16* v_src =
        aw.has_fused_qkv() ? (qkv_buf.data + q_rows + kv_rows) : v_buf.data;
    const int v_stride = aw.has_fused_qkv() ? qkv_cols : kv_rows;

    auto q_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    auto k_out = c.alloc<__nv_bfloat16>(tokens, kv_rows);
    auto v_out = c.alloc<__nv_bfloat16>(tokens, kv_rows);
    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    auto o_out = c.alloc<__nv_bfloat16>(tokens, hidden);

    const bool direct_store = !sealed && !use_mrope && !is_prefill &&
                              (fmt == kv::Format::bf16 || fmt == kv::Format::fp8 ||
                               fmt == kv::Format::int8);

    std::size_t attn_ws_bytes = 0;
    if (is_prefill) {
        attn_ws_bytes = kernels::attn::gqa_prefill_scratch_bytes(fmt, std::max(1, kv_len),
                                                                 gqa_shape);
    } else if (bs != nullptr) {
        attn_ws_bytes = kernels::attn::gqa_decode_paged_scratch_bytes(tokens, gqa_shape);
    } else if (tokens <= kernels::attn::k_gqa_max_m) {
        attn_ws_bytes = kernels::attn::gqa_decode_scratch_bytes(tokens, gqa_shape);
    }
    auto attn_ws = c.alloc_ws(attn_ws_bytes);

    const bool want_o_q8 = !is_prefill && kernels::dense::can_prepare_q8_1(aw.o, tokens);
    const auto o_q8 = q8_scratch_if(want_o_q8);
    bool o_q8_ready = false;

    if (!c.is_measuring()) {
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        if (is_prefill) {
            if (pf_slices.empty()) {
                const int64_t rope_pos0 = pos0 + state_->rope_pos_delta[0];
                hybrid_ops::qsa_qkv_prep_bf16(
                    qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, aw.q_norm, aw.k_norm,
                    q_out.data, k_out.data, v_out.data, tokens, q_heads, kv_heads, head_dim,
                    rotary_dim, model_.rms_norm_eps, model_.rope_theta, rope_pos0, nullptr,
                    !use_mrope, c.stream);
                if (use_mrope) {
                    hybrid_ops::apply_imrope_neox_bf16(q_out.data, k_out.data, mrope_thw_dev,
                                                       tokens, q_heads, kv_heads, head_dim,
                                                       rotary_dim, model_.rope_theta, c.stream);
                }
                const int32_t* bt = block_table != nullptr ? block_table : state_->dev_block_tables;
                kernels::attn::gqa_pack_kv_paged(
                    {.format = fmt,
                     .k = k_out.data,
                     .v = v_out.data,
                     .tokens = tokens,
                     .pos0 = pos0,
                     .block_table = bt,
                     .max_pages = state_->max_pages_per_slot,
                     .k_cache = state_->k_cache[fi],
                     .v_cache = state_->v_cache[fi],
                     .aux_cache = state_->aux_cache[fi],
                     .k_page_stride_bytes = state_->k_page_stride_bytes,
                     .v_page_stride_bytes = state_->v_page_stride_bytes,
                     .aux_page_stride_bytes = state_->aux_page_stride_bytes,
                     .k_sink = state_->k_sink[fi],
                     .v_sink = state_->v_sink[fi],
                     .k_win = state_->k_win[fi],
                     .v_win = state_->v_win[fi],
                     .shape = gqa_shape},
                    c.stream);
                kernels::attn::gqa_prefill(
                    {.q = q_out.data,
                     .gate = qg_ptr + head_dim,
                     .gate_head_stride = 2 * head_dim,
                     .gate_row_stride = qg_stride,
                     .format = fmt,
                     .k_cache = state_->k_cache[fi],
                     .v_cache = state_->v_cache[fi],
                     .aux_cache = state_->aux_cache[fi],
                     .k_sink = state_->k_sink[fi],
                     .v_sink = state_->v_sink[fi],
                     .k_win = state_->k_win[fi],
                     .v_win = state_->v_win[fi],
                     .tokens = tokens,
                     .pos0 = static_cast<int>(pos0),
                     .pos_dev = nullptr,
                     .kv_len = kv_len,
                     .scale = attn_scale,
                     .out = attn_out.data,
                     .shape = gqa_shape,
                     .scratch = attn_ws.data,
                     .scratch_bytes = attn_ws.bytes,
                     .block_table = bt,
                     .max_pages = state_->max_pages_per_slot,
                     .k_page_stride_bytes = state_->k_page_stride_bytes,
                     .v_page_stride_bytes = state_->v_page_stride_bytes,
                     .aux_page_stride_bytes = state_->aux_page_stride_bytes},
                    c.stream);
            } else {
                for (const PrefillSlotSlice& sl : pf_slices) {
                    if (sl.tokens <= 0) continue;
                    const __nv_bfloat16* sqg = qg_ptr + static_cast<std::size_t>(sl.offset) * qg_stride;
                    const __nv_bfloat16* sk = k_src + static_cast<std::size_t>(sl.offset) * k_stride;
                    const __nv_bfloat16* sv = v_src + static_cast<std::size_t>(sl.offset) * v_stride;
                    __nv_bfloat16* dq =
                        q_out.data + static_cast<std::size_t>(sl.offset) * (q_heads * head_dim);
                    __nv_bfloat16* dk = k_out.data + static_cast<std::size_t>(sl.offset) * kv_rows;
                    __nv_bfloat16* dv = v_out.data + static_cast<std::size_t>(sl.offset) * kv_rows;
                    __nv_bfloat16* dout =
                        attn_out.data + static_cast<std::size_t>(sl.offset) * (q_heads * head_dim);
                    const int64_t slice_rope_pos0 =
                        static_cast<int64_t>(sl.start_pos) +
                        state_->rope_pos_delta[static_cast<std::size_t>(sl.slot_id)];
                    hybrid_ops::qsa_qkv_prep_bf16(
                        sqg, qg_stride, sk, k_stride, sv, v_stride, aw.q_norm, aw.k_norm, dq, dk,
                        dv, sl.tokens, q_heads, kv_heads, head_dim, rotary_dim,
                        model_.rms_norm_eps, model_.rope_theta, slice_rope_pos0, nullptr,
                        !use_mrope, c.stream);
                    if (use_mrope) {
                        hybrid_ops::apply_imrope_neox_bf16(
                            dq, dk, mrope_thw_dev + static_cast<std::size_t>(sl.offset) * 3u,
                            sl.tokens, q_heads, kv_heads, head_dim, rotary_dim, model_.rope_theta,
                            c.stream);
                    }
                    const int32_t* bt =
                        sl.block_table != nullptr
                            ? sl.block_table
                            : (state_->dev_block_tables +
                               static_cast<std::size_t>(sl.slot_id) * state_->max_pages_per_slot);
                    void* ks = offset_bytes(state_->k_sink[fi], sl.slot_id,
                                            state_->sink_slot_stride_bytes);
                    void* vs = offset_bytes(state_->v_sink[fi], sl.slot_id,
                                            state_->sink_slot_stride_bytes);
                    void* kw =
                        offset_bytes(state_->k_win[fi], sl.slot_id, state_->win_slot_stride_bytes);
                    void* vw =
                        offset_bytes(state_->v_win[fi], sl.slot_id, state_->win_slot_stride_bytes);
                    kernels::attn::gqa_pack_kv_paged(
                        {.format = fmt,
                         .k = dk,
                         .v = dv,
                         .tokens = sl.tokens,
                         .pos0 = sl.start_pos,
                         .block_table = bt,
                         .max_pages = state_->max_pages_per_slot,
                         .k_cache = state_->k_cache[fi],
                         .v_cache = state_->v_cache[fi],
                         .aux_cache = state_->aux_cache[fi],
                         .k_page_stride_bytes = state_->k_page_stride_bytes,
                         .v_page_stride_bytes = state_->v_page_stride_bytes,
                         .aux_page_stride_bytes = state_->aux_page_stride_bytes,
                         .k_sink = ks,
                         .v_sink = vs,
                         .k_win = kw,
                         .v_win = vw,
                         .shape = gqa_shape},
                        c.stream);
                    kernels::attn::gqa_prefill(
                        {.q = dq,
                         .gate = sqg + head_dim,
                         .gate_head_stride = 2 * head_dim,
                         .gate_row_stride = qg_stride,
                         .format = fmt,
                         .k_cache = state_->k_cache[fi],
                         .v_cache = state_->v_cache[fi],
                         .aux_cache = state_->aux_cache[fi],
                         .k_sink = ks,
                         .v_sink = vs,
                         .k_win = kw,
                         .v_win = vw,
                         .tokens = sl.tokens,
                         .pos0 = sl.start_pos,
                         .pos_dev = nullptr,
                         .kv_len = sl.start_pos + sl.tokens,
                         .scale = attn_scale,
                         .out = dout,
                         .shape = gqa_shape,
                         .scratch = attn_ws.data,
                         .scratch_bytes = attn_ws.bytes,
                         .block_table = bt,
                         .max_pages = state_->max_pages_per_slot,
                         .k_page_stride_bytes = state_->k_page_stride_bytes,
                         .v_page_stride_bytes = state_->v_page_stride_bytes,
                         .aux_page_stride_bytes = state_->aux_page_stride_bytes},
                        c.stream);
                }
            }
        } else if (bs != nullptr) {
            hybrid_ops::QsaDirectKvStore dks{};
            if (direct_store) {
                dks = hybrid_ops::QsaDirectKvStore{
                    .k_cache = state_->k_cache[fi],
                    .v_cache = state_->v_cache[fi],
                    .aux_cache = state_->aux_cache[fi],
                    .kv_fmt = fmt,
                    .block_tables = state_->dev_block_tables,
                    .max_pages_per_slot = state_->max_pages_per_slot,
                    .k_page_stride_bytes = state_->k_page_stride_bytes,
                    .v_page_stride_bytes = state_->v_page_stride_bytes,
                    .aux_page_stride_bytes = state_->aux_page_stride_bytes,
                };
            }
            hybrid_ops::qsa_qkv_prep_slots_bf16(
                qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, aw.q_norm, aw.k_norm,
                q_out.data, k_out.data, v_out.data, bs->slots_dev, bs->bucket_slots, tokens,
                q_heads, kv_heads, head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta,
                true, c.stream, direct_store ? &dks : nullptr, bs->slot_trees_dev,
                bs->slot_rope_deltas_dev);
            if (!direct_store) {
                kernels::attn::gqa_pack_kv_slots(
                    {.format = fmt,
                     .k = k_out.data,
                     .v = v_out.data,
                     .slots_dev = bs->slots_dev,
                     .bucket_slots = bs->bucket_slots,
                     .max_rows = tokens,
                     .block_tables = state_->dev_block_tables,
                     .max_pages_per_slot = state_->max_pages_per_slot,
                     .k_cache = state_->k_cache[fi],
                     .v_cache = state_->v_cache[fi],
                     .aux_cache = state_->aux_cache[fi],
                     .k_page_stride_bytes = state_->k_page_stride_bytes,
                     .v_page_stride_bytes = state_->v_page_stride_bytes,
                     .aux_page_stride_bytes = state_->aux_page_stride_bytes,
                     .k_sink_base = state_->k_sink[fi],
                     .v_sink_base = state_->v_sink[fi],
                     .sink_slot_stride_bytes = state_->sink_slot_stride_bytes,
                     .k_win_base = state_->k_win[fi],
                     .v_win_base = state_->v_win[fi],
                     .win_slot_stride_bytes = state_->win_slot_stride_bytes,
                     .seal_kv_stash = state_->seal_kv_stash[fi],
                     .shape = gqa_shape},
                    c.stream);
            }
            o_q8_ready = kernels::attn::gqa_decode_paged(
                {.q = q_out.data,
                 .gate = qg_ptr + head_dim,
                 .gate_head_stride = 2 * head_dim,
                 .gate_row_stride = qg_stride,
                 .format = fmt,
                 .k_cache = state_->k_cache[fi],
                 .v_cache = state_->v_cache[fi],
                 .aux_cache = state_->aux_cache[fi],
                 .k_page_stride_bytes = state_->k_page_stride_bytes,
                 .v_page_stride_bytes = state_->v_page_stride_bytes,
                 .aux_page_stride_bytes = state_->aux_page_stride_bytes,
                 .k_sink_base = state_->k_sink[fi],
                 .v_sink_base = state_->v_sink[fi],
                 .sink_slot_stride_bytes = state_->sink_slot_stride_bytes,
                 .k_win_base = state_->k_win[fi],
                 .v_win_base = state_->v_win[fi],
                 .win_slot_stride_bytes = state_->win_slot_stride_bytes,
                 .seal_kv_stash = state_->seal_kv_stash[fi],
                 .block_tables = state_->dev_block_tables,
                 .max_pages_per_slot = state_->max_pages_per_slot,
                 .slots_dev = bs->slots_dev,
                 .slot_trees = bs->slot_trees_dev,
                 .bucket_slots = bs->bucket_slots,
                 .max_rows = tokens,
                 .scale = attn_scale,
                 .scratch = attn_ws.data,
                 .scratch_bytes = attn_ws.bytes,
                 .out = attn_out.data,
                 .q8_qs = o_q8.qs,
                 .q8_ds = o_q8.ds,
                 .shape = gqa_shape,
                 .sms = cfg_.facts.sms},
                c.stream);
        } else {
            const int32_t* bt = block_table != nullptr ? block_table : state_->dev_block_tables;
            hybrid_ops::QsaDirectKvStore dks{};
            if (direct_store) {
                dks = hybrid_ops::QsaDirectKvStore{
                    .k_cache = state_->k_cache[fi],
                    .v_cache = state_->v_cache[fi],
                    .aux_cache = state_->aux_cache[fi],
                    .kv_fmt = fmt,
                    .kv_pos0 = pos0,
                    .kv_pos_dev = pos_dev,
                    .block_tables = bt,
                    .max_pages_per_slot = state_->max_pages_per_slot,
                    .k_page_stride_bytes = state_->k_page_stride_bytes,
                    .v_page_stride_bytes = state_->v_page_stride_bytes,
                    .aux_page_stride_bytes = state_->aux_page_stride_bytes,
                };
            }
            const int64_t rope_pos0 = pos_dev != nullptr ? int64_t{0} : (pos0 + state_->rope_pos_delta[0]);
            hybrid_ops::qsa_qkv_prep_bf16(
                qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, aw.q_norm, aw.k_norm,
                q_out.data, k_out.data, v_out.data, tokens, q_heads, kv_heads, head_dim, rotary_dim,
                model_.rms_norm_eps, model_.rope_theta, rope_pos0,
                pos_dev != nullptr ? (pos_dev + 1) : nullptr, true, c.stream,
                solo_tree_spec != nullptr ? solo_tree_spec->depth : nullptr,
                direct_store ? &dks : nullptr);
            if (!direct_store) {
                kernels::attn::gqa_pack_kv(
                    {.format = fmt,
                     .k = k_out.data,
                     .v = v_out.data,
                     .tokens = tokens,
                     .pos0 = pos0,
                     .pos_dev = pos_dev,
                     .k_cache = state_->k_cache[fi],
                     .v_cache = state_->v_cache[fi],
                     .aux_cache = state_->aux_cache[fi],
                     .k_sink = state_->k_sink[fi],
                     .v_sink = state_->v_sink[fi],
                     .k_win = state_->k_win[fi],
                     .v_win = state_->v_win[fi],
                     .block_table = bt,
                     .max_pages = state_->max_pages_per_slot,
                     .shape = gqa_shape},
                    c.stream);
            }
            if (tokens <= kernels::attn::k_gqa_max_m) {
                o_q8_ready = kernels::attn::gqa_decode(
                    {.q = q_out.data,
                     .gate = qg_ptr + head_dim,
                     .gate_head_stride = 2 * head_dim,
                     .gate_row_stride = qg_stride,
                     .m = tokens,
                     .format = fmt,
                     .k_cache = state_->k_cache[fi],
                     .v_cache = state_->v_cache[fi],
                     .aux_cache = state_->aux_cache[fi],
                     .k_sink = state_->k_sink[fi],
                     .v_sink = state_->v_sink[fi],
                     .k_win = state_->k_win[fi],
                     .v_win = state_->v_win[fi],
                     .pos0 = pos0,
                     .pos_dev = pos_dev,
                     .max_ctx_tokens = state_->max_ctx,
                     .scale = attn_scale,
                     .scratch = attn_ws.data,
                     .scratch_bytes = attn_ws.bytes,
                     .out = attn_out.data,
                     .q8_qs = o_q8.qs,
                     .q8_ds = o_q8.ds,
                     .tree_attn_mask =
                         solo_tree_spec != nullptr ? solo_tree_spec->attn_mask : nullptr,
                     .block_table = bt,
                     .max_pages = state_->max_pages_per_slot,
                     .shape = gqa_shape,
                     .sms = cfg_.facts.sms},
                    c.stream);
            } else {
                kernels::attn::gqa_prefill(
                    {.q = q_out.data,
                     .gate = qg_ptr + head_dim,
                     .gate_head_stride = 2 * head_dim,
                     .gate_row_stride = qg_stride,
                     .format = fmt,
                     .k_cache = state_->k_cache[fi],
                     .v_cache = state_->v_cache[fi],
                     .aux_cache = state_->aux_cache[fi],
                     .k_sink = state_->k_sink[fi],
                     .v_sink = state_->v_sink[fi],
                     .k_win = state_->k_win[fi],
                     .v_win = state_->v_win[fi],
                     .tokens = tokens,
                     .pos0 = pos_dev != nullptr ? 0 : static_cast<int>(pos0),
                     .pos_dev = pos_dev,
                     .kv_len = pos_dev != nullptr ? 0 : (static_cast<int>(pos0) + tokens),
                     .scale = attn_scale,
                     .out = attn_out.data,
                     .shape = gqa_shape,
                     .block_table = bt,
                     .max_pages = state_->max_pages_per_slot,
                     .k_page_stride_bytes = state_->k_page_stride_bytes,
                     .v_page_stride_bytes = state_->v_page_stride_bytes,
                     .aux_page_stride_bytes = state_->aux_page_stride_bytes},
                    c.stream);
            }
        }
    }

    run_dense_proj(c, attn_out, aw.o, o_out, o_q8_ready);

    const bool want_post_q8 =
        !is_prefill &&
        any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up, &lw.moe.shared_gate_inp});
    const auto post_q8 = q8_scratch_if(want_post_q8);
    if (!c.is_measuring()) {
        post_q8_ready = hybrid_ops::hc_post_combine(
            h.data, nullptr, o_out.data, nullptr, nullptr, nullptr, lw.post_norm,
            post_norm_out.data, tokens, hidden, 1, model_.rms_norm_eps, c.stream, post_q8.qs,
            post_q8.ds, nullptr);
    }
}

void Qwen35Runtime::run_moe_block(nn::Ctx& c, const MoeWeights& mw,
                                  nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> h,
                                  const float* next_norm_w, nn::Tensor<__nv_bfloat16> next_norm_out,
                                  bool is_prefill, const int32_t* active_rows_dev,
                                  bool want_next_q8, bool& next_q8_ready,
                                  const float* cvec_dir) const {
    auto sc = c.scope();
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int sh_inter = model_.shared_inter_size > 0 ? model_.shared_inter_size : k_shared_inter;
    const auto shape = nn::moe_shape(model_);
    const auto mpol = nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths);
    const kernels::moe::cache::Table& cache = mw.cache;

    auto shared_gate_logit = c.alloc<__nv_bfloat16>(tokens, 1);
    auto shared_out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto sh_g = c.alloc<__nv_bfloat16>(tokens, sh_inter);
    auto sh_u = c.alloc<__nv_bfloat16>(tokens, sh_inter);

    auto run_shared = [&](bool skip_gate_logit) {
        if (!skip_gate_logit) {
            run_dense_proj(c, x, mw.shared_gate_inp, shared_gate_logit, false);
        }
        const bool fused_mx_swiglu =
            !kernels::dense::supports_block_gemm_120a(mw.shared_gate, tokens, cfg_.facts,
                                                      cfg_.profile.precision.paths) &&
            kernels::dense::supports_mx_mma_pair(mw.shared_gate, mw.shared_up, tokens, cfg_.facts,
                                                 cfg_.profile.precision.paths);
        const bool fused_fp8_swiglu =
            !fused_mx_swiglu && kernels::dense::supports_fp8_a16(mw.shared_gate, tokens) &&
            kernels::dense::supports_fp8_a16(mw.shared_up, tokens);
        if (fused_mx_swiglu) {
            auto sw_sc = c.scope();
            const std::size_t ws_b = kernels::dense::mx_mma_scratch_bytes(
                mw.shared_gate.rows, mw.shared_gate.cols, tokens, cfg_.facts, true);
            auto ws = ws_b > 0 ? c.alloc_ws(ws_b) : nn::Workspace{};
            if (!c.is_measuring()) {
                const kernels::dense::MxMmaWorkspace mws{ws.data, ws.bytes};
                kernels::dense::mx_mma_gate_up_bf16(x.data, tokens, mw.shared_gate, mw.shared_up,
                                                    sh_g.data, cfg_.facts,
                                                    cfg_.profile.precision.paths, c.stream, mws);
            }
        } else if (fused_fp8_swiglu) {
            auto sw_sc = c.scope();
            const std::size_t ws_b = kernels::dense::fp8_a16_scratch_bytes(
                mw.shared_gate.rows, mw.shared_gate.cols, tokens, cfg_.facts, true);
            auto ws = ws_b > 0 ? c.alloc_ws(ws_b) : nn::Workspace{};
            if (!c.is_measuring()) {
                const kernels::dense::Fp8A16Workspace fws{ws.data, ws.bytes};
                kernels::dense::fp8_a16_swiglu_bf16(x.data, tokens, mw.shared_gate, mw.shared_up,
                                                    sh_g.data, sh_inter, fws, cfg_.facts,
                                                    cfg_.profile.precision.paths, c.stream);
            }
        } else {
            run_dense_proj(c, x, mw.shared_gate, sh_g, false);
            run_dense_proj(c, x, mw.shared_up, sh_u, false);
            if (!c.is_measuring()) {
                kernels::norm::swiglu_split(sh_g.data, sh_u.data, sh_g.data,
                                            static_cast<std::size_t>(tokens) * sh_inter, c.stream);
            }
        }
        run_dense_proj(c, sh_g, mw.shared_down, shared_out, false);
    };

    const bool use_spill_moe = (weights_->spill_moe != nullptr && mw.spill_index >= 0);
    const bool spill_staged_prefill =
        use_spill_moe && state_->active_spill_prefill != nullptr &&
        state_->active_spill_prefill->is_staged();
    const bool can_s8tc = kernels::moe::supports_fused_s8tc_decode(mw.experts, tokens, shape);
    const bool can_nvfp4 = kernels::moe::supports_nvfp4_bf16tc_decode(mw.experts, tokens, shape);
    const bool use_prefill_path =
        use_spill_moe
            ? (is_prefill && (spill_staged_prefill || c.is_measuring() ||
                              tokens > k_spill_max_decode_rows))
            : use_prefill_moe_path(is_prefill, tokens, can_s8tc, can_nvfp4, cache.active(),
                                   weights_->moe_cache_live_slots, cache.fetch_scratch_slots,
                                   shape.experts, shape.top_k);

    if (!use_prefill_path) {
        auto top_idx = c.alloc<int32_t>(tokens, shape.top_k);
        auto top_wts = c.alloc<float>(tokens, shape.top_k);
        auto slot_idx = (cache.is_backed() || use_spill_moe)
                            ? c.alloc<int32_t>(tokens, shape.top_k)
                            : nn::Tensor<int32_t>{};
        auto up_act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        auto moe_acc = c.alloc<float>(tokens, hidden);

        if (c.is_measuring()) {
            run_shared(false);
            if (cache.is_backed() && weights_->moe_cache_floor_slots < shape.experts &&
                !fits_moe_decode_cache(true, weights_->moe_cache_floor_slots,
                                       cache.fetch_scratch_slots, shape.experts, tokens,
                                       shape.top_k)) {
                auto pf_sc = c.scope();
                auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
                const nn::MoE moe{mw.experts, mw.router_w, nullptr, &cfg_.facts,
                                  &cfg_.profile.precision.paths, shape};
                moe.prefill(c, x, nullptr, moe_bf16, {}, &cache, RouterScore::softmax);
            }
            return;
        }

        const bool piggyback_gate = (mw.shared_gate_inp.format == weights::DenseFormat::bf16 &&
                                     mw.shared_gate_inp.data != nullptr);
        Stream main_stream = c.stream;
        const bool fork_shared = static_cast<bool>(state_->aux_stream);
        auto launch_forked_shared = [&]() {
            state_->fork_event.record(main_stream);
            state_->fork_event.wait(state_->aux_stream.get());
            c.stream = state_->aux_stream.get();
            run_shared(piggyback_gate);
            state_->join_event.record(state_->aux_stream.get());
            c.stream = main_stream;
        };
        if (fork_shared && !use_spill_moe) {
            launch_forked_shared();
        }

        kernels::dense::router(
            {.x_bf16 = x.data,
             .m = tokens,
             .w_bf16 = mw.router_w,
             .idx = top_idx.data,
             .wts = top_wts.data,
             .hidden = shape.hidden,
             .experts = shape.experts,
             .top_k = shape.top_k,
             .workspace = {state_->router_scratch, state_->router_scratch_bytes,
                           state_->router_counters, state_->router_counter_bytes},
             .score = RouterScore::softmax,
             .extra_row_w_bf16 = piggyback_gate ? mw.shared_gate_inp.data : nullptr,
             .extra_row_out_bf16 = piggyback_gate ? shared_gate_logit.data : nullptr},
            cfg_.facts, cfg_.profile.precision.paths, c.stream);
        if (active_rows_dev != nullptr && tokens > 1 && !cache.active()) {
            hybrid_ops::mask_inactive_router_rows(top_idx.data, top_wts.data, tokens, shape.top_k,
                                                  active_rows_dev, c.stream);
        }
        const bool use_pdl = cfg_.profile.precision.paths.pdl == gpu::PdlMode::on;
        if (use_spill_moe) {
            weights_->spill_moe->record_layer_ring(mw.spill_index, tokens, top_idx.data,
                                                   slot_idx.data,
                                                   reinterpret_cast<const uint16_t*>(x.data),
                                                   c.stream, use_pdl);
            if (fork_shared) {
                launch_forked_shared();
            }
        } else if (cache.active()) {
            kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k, slot_idx.data,
                                       c.stream, use_pdl);
            kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream, use_pdl);
        }

        const int32_t* exec_idx = (use_spill_moe || cache.active()) ? slot_idx.data : top_idx.data;
        const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
        const kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                          state_->moe_counters, state_->moe_counter_bytes};
        const float* moe_slots_f32 = nullptr;
        bool shared_ran = false;

        if (can_s8tc) {
            moe_slots_f32 = kernels::moe::up_down_s8tc_slots(
                x_u16, tokens, exec_idx, top_wts.data, mw.experts, mws, mpol, c.stream, shape);
        } else if (can_nvfp4) {
            moe_slots_f32 = kernels::moe::up_down_nvfp4_slots(
                x_u16, tokens, exec_idx, top_wts.data, mw.experts, mws, mpol, c.stream, shape);
        } else {
            auto* act_u16 = reinterpret_cast<uint16_t*>(up_act.data);
            if (use_spill_moe && tokens > kernels::moe::k_max_decode_m) {
                for (int r0 = 0; r0 < tokens; r0 += kernels::moe::k_max_decode_m) {
                    const int chunk_m = std::min(kernels::moe::k_max_decode_m, tokens - r0);
                    const std::size_t p_off =
                        static_cast<std::size_t>(r0) * static_cast<std::size_t>(shape.top_k);
                    kernels::moe::up(x_u16 + static_cast<std::size_t>(r0) * shape.hidden, chunk_m,
                                     exec_idx + p_off, mw.experts, act_u16 + p_off * shape.inter,
                                     mpol, c.stream, shape, nullptr, &mws);
                    kernels::moe::down(act_u16 + p_off * shape.inter, chunk_m, exec_idx + p_off,
                                       top_wts.data + p_off, mw.experts, nullptr, nullptr,
                                       moe_acc.data + static_cast<std::size_t>(r0) * shape.hidden,
                                       nullptr, mws, mpol, c.stream, shape);
                }
            } else {
                kernels::moe::up(x_u16, tokens, exec_idx, mw.experts, act_u16, mpol, c.stream, shape,
                                 nullptr, &mws);
                kernels::moe::down(act_u16, tokens, exec_idx, top_wts.data, mw.experts, nullptr,
                                   nullptr, moe_acc.data, nullptr, mws, mpol, c.stream, shape);
            }
            if (use_spill_moe) {
                if (!fork_shared) {
                    run_shared(piggyback_gate);
                    shared_ran = true;
                }
                const auto [next_ptr, next_bytes] = next_layer_dense_prefetch(*weights_, mw);
                weights_->spill_moe->record_layer_merge(mw.spill_index, tokens, top_idx.data,
                                                        top_wts.data, moe_acc.data, false, next_ptr,
                                                        next_bytes, c.stream, use_pdl);
            }
        }

        if (fork_shared) {
            state_->join_event.wait(main_stream);
        } else if (!shared_ran) {
            run_shared(piggyback_gate);
        }

        const auto next_q8 = q8_scratch_if(want_next_q8 && next_norm_w != nullptr &&
                                           next_norm_out.data != nullptr &&
                                           tokens <= kernels::dense::k_max_batch_decode_m);
        next_q8_ready =
            moe_slots_f32 != nullptr
                ? hybrid_ops::hc_post_combine_moe_slots(
                      h.data, moe_slots_f32, exec_idx, shape.top_k, shape.experts, shared_out.data,
                      shared_gate_logit.data, nullptr, next_norm_w, next_norm_out.data, tokens,
                      hidden, 1, model_.rms_norm_eps, c.stream, next_q8.qs, next_q8.ds, cvec_dir)
                : hybrid_ops::hc_post_combine(
                      h.data, moe_acc.data, nullptr, shared_out.data, shared_gate_logit.data,
                      nullptr, next_norm_w, next_norm_out.data, tokens, hidden, 1,
                      model_.rms_norm_eps, c.stream, next_q8.qs, next_q8.ds, cvec_dir);
        return;
    }

    run_shared(false);
    auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
    const nn::MoE moe{mw.experts, mw.router_w, nullptr, &cfg_.facts, &cfg_.profile.precision.paths,
                      shape};
    const kernels::moe::cache::Table* cache_ptr =
        (!use_spill_moe && cache.is_backed()) ? &cache : nullptr;
    nn::PrefillMissStage spill_stage{};
    const nn::PrefillMissStage* spill_stage_ptr = nullptr;
    nn::Tensor<int32_t> spill_top_idx{};
    if (use_spill_moe) {
        if (!c.is_measuring() && spill_staged_prefill) {
            spill_stage =
                state_->active_spill_prefill->stage_layer(mw.spill_index, c.stream);
        }
        spill_stage_ptr = &spill_stage;
        spill_top_idx = c.alloc<int32_t>(tokens, shape.top_k);
    }
    moe.prefill(c, x, nullptr, moe_bf16, {}, cache_ptr, RouterScore::softmax, nullptr,
                spill_stage_ptr, use_spill_moe ? spill_top_idx.data : nullptr);
    if (!c.is_measuring() && spill_staged_prefill) {
        state_->active_spill_prefill->record_pe128(mw.spill_index, tokens, spill_top_idx.data,
                                                   c.stream);
    }
    if (!c.is_measuring()) {
        next_q8_ready = hybrid_ops::hc_post_combine(
            h.data, nullptr, moe_bf16.data, shared_out.data, shared_gate_logit.data, nullptr,
            next_norm_w, next_norm_out.data, tokens, hidden, 1, model_.rms_norm_eps, c.stream,
            nullptr, nullptr, cvec_dir);
    }
}

void Qwen35Runtime::seal_step_all_layers(int m, const int32_t* block_table, Stream stream) const {
    if (!kv::is_sealed(state_->kv_fmt) || state_->num_full <= 0) return;
    const int n_full = state_->num_full;
    kernels::attn::GqaSealStep st{};
    st.format = state_->kv_fmt;
    st.pos = state_->dev_step_in ? state_->dev_step_in->pos : nullptr;
    st.m = m;
    st.layers = n_full;
    st.block_table = block_table;
    st.max_pages = state_->max_pages_per_slot;
    st.shape = kernels::attn::GqaShape{model_.q_heads, model_.kv_heads, model_.head_dim};
    std::copy_n(state_->k_cache.data(), n_full, st.k_cache);
    std::copy_n(state_->v_cache.data(), n_full, st.v_cache);
    std::copy_n(state_->aux_cache.data(), n_full, st.aux_cache);
    std::copy_n(state_->k_win.data(), n_full, st.k_win);
    std::copy_n(state_->v_win.data(), n_full, st.v_win);
    kernels::attn::gqa_seal_step(st, stream);
}

void Qwen35Runtime::forward_step(nn::Ctx& c, const StepGraphKey& key, const BatchStepSlots* bs) {
    auto sc = c.scope();
    const int tokens = static_cast<int>(key.bucket_rows);
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);
    const bool is_solo_deferred =
        (key.mode == StepKind::solo_verify_only || key.mode == StepKind::solo_drafter_mega);
    const bool is_solo_mega = (key.mode == StepKind::solo_drafter_mega);
    const kernels::TreeSpec* const solo_tree_spec =
        (is_solo_mega && tokens <= kernels::k_max_tree_nodes) ? state_->dev_tree_spec : nullptr;

    auto h = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto x_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto post_norm_buf = c.alloc<__nv_bfloat16>(tokens, hidden);

    if (!c.is_measuring()) {
        if (bs != nullptr && !weights_->embed_on_host) {
            if (key.batch_tree() && bs->slot_trees_dev != nullptr) {
                hybrid_ops::patch_batch_tree_specs(
                    state_->dev_step_in->tokens, state_->dev_batch_trees, bs->slots_dev,
                    bs->bucket_slots, &state_->dev_step_in->dev_draft_slot_trees,
                    state_->dev_step_in->draft_src_idx, tokens, c.stream);
            } else {
                hybrid_ops::patch_batch_draft_tokens(
                    state_->dev_step_in->tokens, state_->sampler.draft_token_ids_dev_mut(),
                    bs->slots_dev, bs->bucket_slots, &state_->dev_step_in->dev_draft_tokens,
                    &state_->dev_step_in->dev_draft_stride, state_->dev_step_in->draft_src_idx,
                    tokens, c.stream);
            }
        }
        if (weights_->embed_on_host) {
            CUDA_CHECK(cudaMemcpyAsync(h.data, state_->dev_embed_stage,
                                       static_cast<std::size_t>(tokens) * hidden *
                                           sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, c.stream));
        } else {
            const int32_t* const tok_dev =
                (solo_tree_spec != nullptr) ? solo_tree_spec->tokens : state_->dev_step_in->tokens;
            const nn::Embedding emb{weights_->embed, nullptr, &cfg_.profile.precision.paths};
            emb.forward(c, tok_dev, tokens, h);
        }
        if (bs != nullptr) {
            hybrid_ops::zero_inactive_rows_bf16(h.data, bs->slots_dev, bs->bucket_slots, tokens,
                                                hidden, c.stream);
        }
    }

    bool x_q8_ready = false;
    if (!c.is_measuring()) {
        const auto q8 = q8_scratch_if(layer_wants_input_q8(weights_->layers[0], tokens));
        x_q8_ready = hybrid_ops::grouped_rms_norm_bf16(
            h.data, weights_->layers[0].input_norm, x_norm.data, tokens, 1, hidden,
            model_.rms_norm_eps, c.stream, q8.qs, q8.ds);
    }

    const int32_t* active_rows_dev =
        (key.mode == StepKind::batch_verify && bs != nullptr) ? &state_->dev_step_in->active_rows
                                                              : nullptr;
    const int bg_proj_after_layer =
        (!c.is_measuring() && key.draft_ctx_proj() && num_taps_ > 0 && state_->dev_taps != nullptr &&
         can_overlap_draft_ctx_proj(tokens))
            ? (drafter_->last_tap_layer() + 1)
            : -1;
    bool bg_proj_launched = false;

    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];

        bool post_q8_ready = false;
        if (lw.full_attn) {
            run_full_attn_layer(c, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf,
                                false, 0, state_->dev_step_in->pos, 0, state_->dev_block_tables,
                                bs, solo_tree_spec, nullptr, x_q8_ready, post_q8_ready);
        } else {
            run_linear_layer(c, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, false,
                             bs, is_solo_deferred, solo_tree_spec, x_q8_ready, post_q8_ready);
        }

        const bool has_next = (il + 1 < model_.num_layers);
        const float* next_norm_w =
            has_next ? weights_->layers[static_cast<std::size_t>(il + 1)].input_norm
                     : weights_->final_norm;
        const bool want_next_q8 =
            has_next &&
            layer_wants_input_q8(weights_->layers[static_cast<std::size_t>(il + 1)], tokens);
        const float* cvec_dir =
            (key.has_cvec_steer() && static_cast<std::size_t>(il) < state_->cvec_dirs.size())
                ? state_->cvec_dirs[static_cast<std::size_t>(il)]
                : nullptr;
        run_moe_block(c, lw.moe, post_norm_buf, h, next_norm_w, x_norm, false, active_rows_dev,
                      want_next_q8, x_q8_ready, cvec_dir);

        if (!c.is_measuring() && num_taps_ > 0 && state_->dev_taps != nullptr &&
            tap_slot_[static_cast<std::size_t>(il)] >= 0) {
            const int slot = tap_slot_[static_cast<std::size_t>(il)];
            const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
            const std::size_t dst_stride = static_cast<std::size_t>(num_taps_) * row_bytes;
            CUDA_CHECK(cudaMemcpy2DAsync(
                reinterpret_cast<std::byte*>(state_->dev_taps) +
                    static_cast<std::size_t>(slot) * row_bytes,
                dst_stride, h.data, row_bytes, row_bytes, static_cast<std::size_t>(tokens),
                cudaMemcpyDeviceToDevice, c.stream));
        }
        if (il == bg_proj_after_layer) {
            state_->draft_fork_event.record(c.stream);
            state_->draft_fork_event.wait(state_->draft_bg_stream.get());
            drafter_->emit_graph_context_proj(state_->dev_taps, tokens,
                                              state_->draft_bg_stream.get());
            state_->draft_join_event.record(state_->draft_bg_stream.get());
            bg_proj_launched = true;
        }
    }

    if (!c.is_measuring() && bs == nullptr) {
        seal_step_all_layers(tokens, state_->dev_block_tables, c.stream);
    }

    if (!c.is_measuring() && state_->dev_final_h != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_final_h, h.data,
                                   static_cast<std::size_t>(tokens) * hidden *
                                       sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, c.stream));
    }

    if (key.head_kind == StepHeadKind::prefill_last) {
        auto last_x = c.alloc<__nv_bfloat16>(1, hidden);
        if (!c.is_measuring()) {
            hybrid_ops::select_last_row_bf16(x_norm.data, &state_->dev_step_in->active_rows, tokens,
                                             hidden, last_x.data, c.stream);
        }
        const nn::LmHead head{weights_->lm_head, &cfg_.facts, &cfg_.profile.precision.paths};
        head.forward(c, last_x, nn::Tensor<float>{state_->dev_batch_logits, 1, model_.vocab_size});
    } else if (key.head_kind == StepHeadKind::pruned_argmax ||
               key.head_kind == StepHeadKind::pruned_topk) {
        const int want_k = (key.head_kind == StepHeadKind::pruned_argmax) ? 1 : k_graph_top_k;
        const auto hp = models::select_head_path(models::HeadQuery{
            .m = tokens,
            .top_k = want_k,
            .pruned_max_m = kernels::head::pruned::k_max_batch_rows,
            .pruned_max_k = k_graph_top_k,
            .has_pruned = state_->pruned_unembed.ready,
            .has_s8tc_q6k = kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, tokens,
                                                                   want_k),
        });
        if (hp == models::HeadPath::pruned_argmax || hp == models::HeadPath::pruned_topk) {
            constexpr int k_strip_rows = kernels::head::pruned::k_max_batch_rows;
            const int max_chunk = std::min(k_strip_rows, tokens);
            const bool need_wide_ws = max_chunk > kernels::head::pruned::k_max_rows;
            auto wide_ws = need_wide_ws ? c.alloc_ws(kernels::head::pruned::workspace_bytes(
                                              max_chunk, model_.vocab_size))
                                        : nn::Workspace{};
            if (!c.is_measuring()) {
                if (bs != nullptr && tokens > 1) {
                    hybrid_ops::zero_inactive_rows_bf16(x_norm.data, bs->slots_dev,
                                                        bs->bucket_slots, tokens, hidden, c.stream);
                }
                const kernels::head::pruned::Workspace pws =
                    need_wide_ws ? kernels::head::pruned::Workspace{wide_ws.data, wide_ws.bytes}
                                 : state_->pruned_unembed.ws;
                for (int off = 0; off < tokens; off += k_strip_rows) {
                    const int slice_m = std::min(k_strip_rows, tokens - off);
                    const __nv_bfloat16* const row_x =
                        x_norm.data + static_cast<std::size_t>(off) * hidden;
                    if (want_k == 1) {
                        kernels::head::pruned::argmax(
                            row_x, slice_m, state_->pruned_unembed.weights,
                            state_->pruned_unembed.index, state_->dev_step_out->argmax_tokens + off,
                            pws, c.stream, nullptr, 0.0f);
                    } else {
                        kernels::head::pruned::topk(
                            row_x, slice_m, want_k, state_->pruned_unembed.weights,
                            state_->pruned_unembed.index,
                            state_->dev_topk_ids + static_cast<std::size_t>(off) * want_k,
                            state_->dev_topk_vals + static_cast<std::size_t>(off) * want_k, pws,
                            c.stream, nullptr, false);
                    }
                }
            }
        } else if (hp == models::HeadPath::s8tc_q6k_topk) {
            auto sk_ws = c.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
                tokens, hidden, model_.vocab_size, want_k));
            if (!c.is_measuring()) {
                int32_t* ids_out =
                    (want_k == 1) ? state_->dev_step_out->argmax_tokens : state_->dev_topk_ids;
                kernels::dense::s8tc_q6k_topk(x_norm.data, tokens, weights_->lm_head,
                                              model_.vocab_size, want_k, ids_out,
                                              state_->dev_topk_vals, sk_ws.data, sk_ws.bytes,
                                              cfg_.facts, cfg_.profile.precision.paths, c.stream);
            }
        } else {
            const nn::LmHead head{weights_->lm_head, &cfg_.facts, &cfg_.profile.precision.paths};
            head.forward(c, x_norm,
                         nn::Tensor<float>{state_->dev_batch_logits, tokens, model_.vocab_size});
        }
    } else {
        const nn::LmHead head{weights_->lm_head, &cfg_.facts, &cfg_.profile.precision.paths};
        head.forward(c, x_norm,
                     nn::Tensor<float>{state_->dev_batch_logits, tokens, model_.vocab_size});
    }

    if (!c.is_measuring() && key.mode == StepKind::batch_verify &&
        key.head_kind != StepHeadKind::prefill_last) {
        BatchRequest eff_req{};
        eff_req.bucket_slots = static_cast<int>(key.bucket_slots);
        eff_req.verify_bucket_rows = tokens;
        eff_req.active_slots = static_cast<int>(key.bucket_slots);
        eff_req.total_rows = tokens;
        const kernels::TreeSpec* trees_dev = (bs != nullptr) ? bs->slot_trees_dev : nullptr;
        if (key.head_kind == StepHeadKind::pruned_argmax) {
            state_->sampler.emit_sample_argmax(state_->dev_step_out->argmax_tokens, eff_req,
                                               c.stream, trees_dev);
        } else if (key.head_kind == StepHeadKind::pruned_topk) {
            state_->sampler.emit_sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                             k_graph_top_k, eff_req, c.stream, trees_dev);
        } else {
            static const uint32_t k_bitmask_sentinel = 0u;
            if (key.has_bitmask()) {
                eff_req.bitmasks_host = &k_bitmask_sentinel;
                eff_req.bitmask_stride_words = state_->sampler.bitmask_stride_words();
            }
            state_->sampler.emit_apply_and_sample(state_->dev_batch_logits, model_.vocab_size,
                                                  eff_req, c.stream, key.has_modifiers(),
                                                  trees_dev);
        }
        if (bs != nullptr && state_->num_full > 0) {
            const int n_full = state_->num_full;
            const kernels::attn::GqaShape gshape{model_.q_heads, model_.kv_heads, model_.head_dim};
            const kernels::SlotTreeCommit* const commits_dev =
                (trees_dev != nullptr) ? state_->sampler.slot_tree_commits_dev() : nullptr;
            if (!kv::is_sealed(state_->kv_fmt)) {
                if (commits_dev != nullptr) {
                    kernels::attn::GqaCompactKvSlots cargs{
                        .format = state_->kv_fmt,
                        .layers = n_full,
                        .slots_dev = bs->slots_dev,
                        .slot_commits_dev = commits_dev,
                        .bucket_slots = bs->bucket_slots,
                        .block_tables = state_->dev_block_tables,
                        .max_pages_per_slot = state_->max_pages_per_slot,
                        .k_page_stride_bytes = state_->k_page_stride_bytes,
                        .v_page_stride_bytes = state_->v_page_stride_bytes,
                        .aux_page_stride_bytes = state_->aux_page_stride_bytes,
                        .shape = gshape,
                    };
                    std::copy_n(state_->k_cache.data(), n_full, cargs.k_cache);
                    std::copy_n(state_->v_cache.data(), n_full, cargs.v_cache);
                    std::copy_n(state_->aux_cache.data(), n_full, cargs.aux_cache);
                    kernels::attn::gqa_compact_kv_slots(cargs, c.stream);
                }
            } else {
                kernels::attn::GqaSealCommitSlots scargs{
                    .layers = n_full,
                    .slots_dev = bs->slots_dev,
                    .slot_accepted_dev = state_->sampler.slot_accepted_tokens_dev(),
                    .slot_commits_dev = commits_dev,
                    .bucket_slots = bs->bucket_slots,
                    .sink_slot_stride_bytes = state_->sink_slot_stride_bytes,
                    .win_slot_stride_bytes = state_->win_slot_stride_bytes,
                    .shape = gshape,
                };
                std::copy_n(state_->seal_kv_stash.data(), n_full, scargs.seal_kv_stash);
                std::copy_n(state_->k_sink.data(), n_full, scargs.k_sink_base);
                std::copy_n(state_->v_sink.data(), n_full, scargs.v_sink_base);
                std::copy_n(state_->k_win.data(), n_full, scargs.k_win_base);
                std::copy_n(state_->v_win.data(), n_full, scargs.v_win_base);
                kernels::attn::gqa_seal_commit_slots(scargs, c.stream);
                kernels::attn::GqaSealStepSlots ssargs{
                    .format = state_->kv_fmt,
                    .layers = n_full,
                    .slots_dev = bs->slots_dev,
                    .slot_accepted_dev = state_->sampler.slot_accepted_tokens_dev(),
                    .bucket_slots = bs->bucket_slots,
                    .block_tables = state_->dev_block_tables,
                    .max_pages_per_slot = state_->max_pages_per_slot,
                    .k_page_stride_bytes = state_->k_page_stride_bytes,
                    .v_page_stride_bytes = state_->v_page_stride_bytes,
                    .aux_page_stride_bytes = state_->aux_page_stride_bytes,
                    .win_slot_stride_bytes = state_->win_slot_stride_bytes,
                    .shape = gshape,
                };
                std::copy_n(state_->k_cache.data(), n_full, ssargs.k_cache);
                std::copy_n(state_->v_cache.data(), n_full, ssargs.v_cache);
                std::copy_n(state_->aux_cache.data(), n_full, ssargs.aux_cache);
                std::copy_n(state_->k_win.data(), n_full, ssargs.k_win_base);
                std::copy_n(state_->v_win.data(), n_full, ssargs.v_win_base);
                kernels::attn::gqa_seal_step_slots(ssargs, c.stream);
            }
        }
    }

    if (!c.is_measuring() && is_solo_mega && solo_tree_spec != nullptr) {
        auto* out_dev = state_->dev_step_out;
        if (key.head_kind == StepHeadKind::pruned_argmax) {
            kernels::head::verify_accept_tree_greedy(
                out_dev->argmax_tokens, solo_tree_spec, &out_dev->solo_out.accept,
                &out_dev->tree_commit, out_dev->solo_out.emitted, c.stream);
        } else {
            hybrid_ops::verify_accept_tree_topk_dev(
                state_->dev_topk_ids, state_->dev_topk_vals, k_graph_top_k, solo_tree_spec,
                &state_->dev_step_in->solo_args, &out_dev->solo_out.accept, &out_dev->tree_commit,
                out_dev->solo_out.emitted, c.stream);
        }
        if (bg_proj_launched) {
            state_->draft_join_event.wait(c.stream);
            bg_proj_launched = false;
        }
        if (num_taps_ > 0 && state_->dev_taps != nullptr) {
            hybrid_ops::compact_rows_u16(state_->dev_taps, num_taps_ * hidden,
                                         &out_dev->tree_commit, c.stream);
        }
        if (state_->num_full > 0 && !kv::is_sealed(state_->kv_fmt)) {
            const int n_full = state_->num_full;
            kernels::attn::GqaCompactKv ckv{
                .format = state_->kv_fmt,
                .pos0 = 0,
                .pos_dev = &state_->dev_step_in->solo_args.commit_pos0,
                .layers = n_full,
                .block_table = state_->dev_block_tables,
                .max_pages = state_->max_pages_per_slot,
                .shape = kernels::attn::GqaShape{model_.q_heads, model_.kv_heads, model_.head_dim},
            };
            std::copy_n(state_->k_cache.data(), n_full, ckv.k_cache);
            std::copy_n(state_->v_cache.data(), n_full, ckv.v_cache);
            std::copy_n(state_->aux_cache.data(), n_full, ckv.aux_cache);
            kernels::attn::gqa_compact_kv(ckv, &out_dev->tree_commit, c.stream);
        }
    }

    if (bg_proj_launched) {
        state_->draft_join_event.wait(c.stream);
    }

    if (!c.is_measuring() && state_->step_io.is_mapped && state_->dev_step_out != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->step_io.out_mapped_dev(), state_->dev_step_out,
                                   sizeof(StepOutDev), cudaMemcpyDefault, c.stream));
    }
}

void Qwen35Runtime::run_prefill_chunk(std::span<const int32_t> tokens,
                                      std::span<const PrefillSlotSlice> slices,
                                      const uint16_t* vision_embeds_dev,
                                      std::span<const int32_t> vision_dst_rows,
                                      const int32_t* mrope_thw_dev, bool wants_logits,
                                      bool record_taps, draft::Drafter* active_drafter) {
    const int n_tok = static_cast<int>(tokens.size());
    if (n_tok <= 0) return;

    int max_kv_len = n_tok;
    for (const PrefillSlotSlice& sl : slices) {
        max_kv_len = std::max(max_kv_len, sl.start_pos + sl.tokens);
    }
    ensure_prefill_scratch(n_tok, max_kv_len);

    Stream stream = stream_.get();
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);

    nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                              state_->prefill_scratch.capacity_bytes(), stream);
    auto tok_dev = c.alloc<int32_t>(1, n_tok);
    auto h = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto x_norm = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto post_norm_buf = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto prefill_taps = (record_taps && num_taps_ > 0) ? c.alloc<uint16_t>(n_tok, num_taps_ * hidden)
                                                       : nn::Tensor<uint16_t>{};

    if (weights_->embed_on_host) {
        const auto* base = static_cast<const std::byte*>(weights_->embed.data);
        const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        const std::size_t total_b = static_cast<std::size_t>(n_tok) * row_b;
        if (total_b > state_->prefill_embed_cap_bytes) {
            if (auto p = cuda::try_pin(total_b, cuda::k_default_pin_headroom_bytes)) {
                state_->prefill_embed_pinned = std::move(*p);
                state_->prefill_embed_cap_bytes = total_b;
            } else {
                perf::state().note("pageable_h2d",
                                   "qwen35: prefill host-embed staging fell back to pageable");
                state_->prefill_embed_pinned = cuda::PinnedHost::unpinned(total_b);
                state_->prefill_embed_cap_bytes = total_b;
            }
        }
        std::byte* stage = state_->prefill_embed_pinned.data();
        for (int i = 0; i < n_tok; ++i) {
            const int32_t tid = std::clamp(tokens[static_cast<std::size_t>(i)], 0,
                                           model_.vocab_size - 1);
            std::memcpy(stage + static_cast<std::size_t>(i) * row_b,
                        base + static_cast<std::size_t>(tid) * row_b, row_b);
        }
        CUDA_CHECK(cudaMemcpyAsync(h.data, stage, total_b, cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
    } else {
        const auto ring_idx = static_cast<std::size_t>(state_->prefill_tok_ring_slot & 1);
        int32_t* const host_toks = state_->host_prefill_tokens[ring_idx];
        if (host_toks != nullptr && n_tok <= state_->prefill_tok_cap) {
            state_->prefill_tok_ring_slot ^= 1;
            if (state_->prefill_tok_in_flight[ring_idx] && state_->ev_prefill_tok_done[ring_idx]) {
                cuda::sync_stage(state_->ev_prefill_tok_done[ring_idx]);
                state_->prefill_tok_in_flight[ring_idx] = false;
            }
            std::memcpy(host_toks, tokens.data(),
                        static_cast<std::size_t>(n_tok) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, host_toks,
                                       static_cast<std::size_t>(n_tok) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            if (state_->ev_prefill_tok_done[ring_idx]) {
                state_->ev_prefill_tok_done[ring_idx].record(stream);
                state_->prefill_tok_in_flight[ring_idx] = true;
            }
        } else {
            perf::state().note("pageable_h2d",
                               "qwen35::prefill: token upload fell back to pageable H2D");
            CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, tokens.data(),
                                       static_cast<std::size_t>(n_tok) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            cuda::sync_setup(stream);
        }
        const nn::Embedding emb{weights_->embed, nullptr, &cfg_.profile.precision.paths};
        emb.forward(c, tok_dev.data, n_tok, h);
    }

    if (vision_embeds_dev != nullptr && !vision_dst_rows.empty()) {
        const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        std::size_t i = 0;
        while (i < vision_dst_rows.size()) {
            const int32_t dst_start = vision_dst_rows[i];
            std::size_t run = 1;
            while (i + run < vision_dst_rows.size() &&
                   vision_dst_rows[i + run] == dst_start + static_cast<int32_t>(run)) {
                ++run;
            }
            CUDA_CHECK(cudaMemcpyAsync(
                h.data + static_cast<std::size_t>(dst_start) * hidden,
                vision_embeds_dev + i * static_cast<std::size_t>(hidden), run * row_b,
                cudaMemcpyDeviceToDevice, stream));
            i += run;
        }
    }

    hybrid_ops::grouped_rms_norm_bf16(h.data, weights_->layers[0].input_norm, x_norm.data, n_tok, 1,
                                      hidden, model_.rms_norm_eps, stream);

    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        bool post_q8_ready = false;
        if (lw.full_attn) {
            const int64_t p0 = slices.empty() ? 0 : slices[0].start_pos;
            const int32_t* bt = slices.empty() ? state_->dev_block_tables : slices[0].block_table;
            run_full_attn_layer(c, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                                p0, nullptr, max_kv_len, bt, nullptr, nullptr, mrope_thw_dev, false,
                                post_q8_ready, slices);
        } else {
            run_linear_layer(c, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                             nullptr, false, nullptr, false, post_q8_ready, slices);
        }
        const float* next_norm_w =
            (il + 1 < model_.num_layers)
                ? weights_->layers[static_cast<std::size_t>(il + 1)].input_norm
                : weights_->final_norm;
        const float* cvec_dir =
            (state_->has_cvec_steer && static_cast<std::size_t>(il) < state_->cvec_dirs.size())
                ? state_->cvec_dirs[static_cast<std::size_t>(il)]
                : nullptr;
        bool next_q8 = false;
        run_moe_block(c, lw.moe, post_norm_buf, h, next_norm_w, x_norm, true, nullptr, false,
                      next_q8, cvec_dir);
        if (prefill_taps.data != nullptr && tap_slot_[static_cast<std::size_t>(il)] >= 0) {
            const int slot = tap_slot_[static_cast<std::size_t>(il)];
            const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpy2DAsync(
                reinterpret_cast<std::byte*>(prefill_taps.data) +
                    static_cast<std::size_t>(slot) * row_b,
                static_cast<std::size_t>(num_taps_) * row_b, h.data, row_b, row_b,
                static_cast<std::size_t>(n_tok), cudaMemcpyDeviceToDevice, stream));
        }
    }

    if (wants_final_h_ && state_->dev_final_h != nullptr) {
        const int save_rows = std::min(n_tok, state_->batch_logits_rows);
        const int start_row = n_tok - save_rows;
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_final_h, h.data + static_cast<std::size_t>(start_row) * hidden,
            static_cast<std::size_t>(save_rows) * hidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
    }

    if (active_drafter != nullptr) {
        const uint16_t* const all_taps =
            (prefill_taps.data != nullptr)
                ? prefill_taps.data
                : ((record_taps && wants_final_h_) ? reinterpret_cast<const uint16_t*>(h.data)
                                                   : nullptr);
        const int row_elems = (record_taps && num_taps_ > 0) ? (num_taps_ * hidden) : hidden;
        if (slices.empty()) {
            active_drafter->note_prompt(tokens, all_taps, 0, stream);
        } else if (slices.size() == 1 && slices[0].slot_id == 0) {
            active_drafter->note_prompt(tokens, all_taps, slices[0].start_pos, stream);
        } else {
            for (const PrefillSlotSlice& sl : slices) {
                if (sl.tokens <= 0) continue;
                const uint16_t* sl_taps =
                    all_taps != nullptr
                        ? (all_taps + static_cast<std::size_t>(sl.offset) * row_elems)
                        : nullptr;
                active_drafter->observe_slot(
                    sl.slot_id, sl.start_pos,
                    tokens.subspan(static_cast<std::size_t>(sl.offset),
                                   static_cast<std::size_t>(sl.tokens)),
                    sl_taps, stream);
            }
        }
    }

    if (wants_logits) {
        const nn::LmHead head{weights_->lm_head, &cfg_.facts, &cfg_.profile.precision.paths};
        if (slices.size() <= 1) {
            auto last_x = c.alloc<__nv_bfloat16>(1, hidden);
            hybrid_ops::select_row_bf16(x_norm.data, n_tok - 1, hidden, last_x.data, stream);
            const int slot_id = slices.empty() ? 0 : slices[0].slot_id;
            float* dst = state_->dev_batch_logits +
                         static_cast<std::size_t>(slot_id) * model_.vocab_size;
            head.forward(c, last_x, nn::Tensor<float>{dst, 1, model_.vocab_size});
        } else {
            const int n_sl = static_cast<int>(slices.size());
            auto last_rows = c.alloc<__nv_bfloat16>(n_sl, hidden);
            auto tmp_logits = c.alloc<float>(n_sl, model_.vocab_size);
            for (int i = 0; i < n_sl; ++i) {
                const auto& sl = slices[static_cast<std::size_t>(i)];
                const int last_idx = sl.offset + std::max(0, sl.tokens - 1);
                hybrid_ops::select_row_bf16(x_norm.data, last_idx, hidden,
                                            last_rows.data + static_cast<std::size_t>(i) * hidden,
                                            stream);
            }
            head.forward(c, last_rows, tmp_logits);
            for (int i = 0; i < n_sl; ++i) {
                const int slot_id = slices[static_cast<std::size_t>(i)].slot_id;
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->dev_batch_logits +
                        static_cast<std::size_t>(slot_id) * model_.vocab_size,
                    tmp_logits.data + static_cast<std::size_t>(i) * model_.vocab_size,
                    static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
}

void Qwen35Runtime::ensure_decode_scratch() {
    std::size_t peak = 0;
    const int max_rows = std::max(k_max_decode_m, state_->batch_logits_rows);
    const auto probe = [&](int rows, StepHeadKind hk, StepKind mode) {
        if (rows <= 0 || rows > max_rows) return;
        nn::Ctx m = nn::Ctx::measure();
        const bool is_batch = (mode == StepKind::batch_verify);
        const StepGraphKey key{
            .bucket_rows = static_cast<uint8_t>(rows),
            .head_kind = hk,
            .mode = mode,
            .flags = current_step_flags(true),
            .bucket_slots = static_cast<uint8_t>(is_batch ? std::min(state_->max_slots, rows) : 1),
        };
        const BatchStepSlots dummy_bs{state_->dev_batch_slots, static_cast<int>(key.bucket_slots),
                                      nullptr, state_->dev_step_in->slot_rope_deltas};
        forward_step(m, key, is_batch ? &dummy_bs : nullptr);
        peak = std::max(peak, m.total_bytes());
    };
    const bool has_fast_head =
        state_->pruned_unembed.ready ||
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const auto probe_row = [&](int rows) {
        if (rows <= 0 || rows > max_rows) return;
        if (rows <= k_max_decode_m) {
            probe(rows, StepHeadKind::dense_logits, StepKind::linear_decode);
            probe(rows, StepHeadKind::prefill_last, StepKind::linear_decode);
            if (has_fast_head) {
                probe(rows, StepHeadKind::pruned_topk, StepKind::linear_decode);
                probe(rows, StepHeadKind::pruned_topk, StepKind::solo_drafter_mega);
            }
        }
        probe(rows, StepHeadKind::dense_logits, StepKind::batch_verify);
        probe(rows, StepHeadKind::dense_logits, StepKind::solo_verify_only);
        if (has_fast_head && rows <= kernels::head::pruned::k_max_batch_rows) {
            probe(rows, StepHeadKind::pruned_topk, StepKind::batch_verify);
            probe(rows, StepHeadKind::pruned_topk, StepKind::solo_verify_only);
        }
    };
    for (uint8_t b : k_step_row_buckets) probe_row(static_cast<int>(b));
    probe_row(k_max_decode_m);
    probe_row(max_rows);
    const std::size_t need = math::align_up(peak, model::k_align_bytes);
    if (state_->decode_scratch.capacity_bytes() < need) {
        state_->decode_scratch = cuda::Arena(need);
    }
}

void Qwen35Runtime::ensure_prefill_scratch(int chunk_tokens, int max_kv_len) {
    nn::Ctx m = nn::Ctx::measure();
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);
    (void)m.alloc<int32_t>(1, chunk_tokens);
    auto h = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    auto x_norm = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    auto post_norm_buf = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    if (num_taps_ > 0) (void)m.alloc<uint16_t>(chunk_tokens, num_taps_ * hidden);
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        bool q8 = false;
        if (lw.full_attn) {
            run_full_attn_layer(m, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                                0, nullptr, max_kv_len, nullptr, nullptr, nullptr, nullptr, false,
                                q8);
        } else {
            run_linear_layer(m, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                             nullptr, false, nullptr, false, q8);
        }
        run_moe_block(m, lw.moe, post_norm_buf, h, nullptr, x_norm, true, nullptr, false, q8);
    }
    const int max_sl = std::max(1, state_->max_slots);
    auto last_x = m.alloc<__nv_bfloat16>(max_sl, hidden);
    auto tmp_logits = m.alloc<float>(max_sl, model_.vocab_size);
    const nn::LmHead head{weights_->lm_head, &cfg_.facts, &cfg_.profile.precision.paths};
    head.forward(m, last_x, tmp_logits);

    const std::size_t need = math::align_up(m.total_bytes(), model::k_align_bytes);
    if (state_->prefill_scratch.capacity_bytes() < need) {
        state_->prefill_scratch = cuda::Arena(need);
        state_->prefill_scratch_cap_bytes = need;
    }
}

}  // namespace seppia::models::qwen35
