#include "models/nemochonk/internal.h"
#include "models/nemochonk/mtp.h"
#include "models/nemochonk/state.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/norm/norm.h"
#include "models/common/graph.h"
#include "models/nemochonk/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;

kernels::attn::GqaShape make_gqa_shape(const ModelConfig& m) noexcept {
    return kernels::attn::GqaShape{
        .q_heads = m.q_heads,
        .kv_heads = m.kv_heads,
        .head_dim = m.head_dim,
    };
}

kernels_nc::GdpShape make_gdp_shape(const ModelConfig& m, const ArchConfig& arch) noexcept {
    return kernels_nc::GdpShape{
        .heads = m.gdn_k_heads,
        .qk_dim = m.gdn_head_dim,
        .v_dim = arch.gdp_v_head_dim,
        .num_updates = arch.num_householder,
        .conv_k = m.gdn_conv_k,
        .rms_eps = m.rms_norm_eps,
        .decay_min = arch.gdp_decay_min,
    };
}

bool wants_sparse_dsa(int total_ctx_tokens, const ModelConfig& m) noexcept {
    return total_ctx_tokens > m.indexer_budget;
}

const int32_t* slot0_block_table_of(const State& st) noexcept {
    if (!st.batch_pool_initialized || st.dev_block_tables == nullptr ||
        st.max_pages_per_slot <= 0 || st.host_slot_pages.empty() ||
        st.host_slot_pages[0].empty()) {
        return nullptr;
    }
    return st.dev_block_tables;
}

bool can_use_cached_decode(const LatentMoeWeights& moe_w, int rows, int top_k) noexcept {
    if (!moe_w.cache.active()) return false;
    return rows <= k_max_decode_m &&
           rows * top_k <= moe_w.cache.live_slots + moe_w.cache.fetch_scratch_slots;
}

std::size_t dense_l2_warm_bytes(const weights::Dense& d) noexcept {
    if (d.data == nullptr || d.rows <= 0 || d.cols <= 0) return 0;
    if (d.format == weights::DenseFormat::bf16) {
        return static_cast<std::size_t>(d.rows) * static_cast<std::size_t>(d.cols) * 2u;
    }
    if (d.format == weights::DenseFormat::fp8 || d.format == weights::DenseFormat::mxfp8) {
        return static_cast<std::size_t>(d.rows) * static_cast<std::size_t>(d.cols);
    }
    return 0;
}

const StackedProjGroup& mixer_in_proj_of(const LayerWeights& lw) noexcept {
    return (lw.mixer == MixerKind::gdp) ? lw.gdp.in_proj : lw.dsa.in_proj;
}

void run_sqrelu_mlp(nn::Ctx& c, const weights::Dense& w1, const weights::Dense& w2, float act_clamp,
                    nn::Tensor<const __nv_bfloat16> x, const kernels::dense::Q8Scratch* x_q8,
                    nn::Tensor<__nv_bfloat16> out, const gpu::Facts& facts,
                    const gpu::Paths& paths) {
    const int rows = x.rows;
    const int hidden = w1.rows;
    if (x_q8 != nullptr && x_q8->qs != nullptr && x_q8->ds != nullptr &&
        rows <= k_max_decode_m && kernels::dense::can_prepare_q8_1(w1, rows)) {
        auto sc = c.scope();
        auto h = c.alloc<__nv_bfloat16>(rows, hidden);
        if (!c.is_measuring()) {
            kernels::dense::gemv_bf16_prepared(x.data, rows, x.cols, w1, h.data, *x_q8, facts,
                                               paths, c.stream);
        }
        if ((hidden & 31) == 0 && kernels::dense::can_prepare_q8_1(w2, rows)) {
            auto q8_ws = c.alloc_ws(kernels::dense::q8_1_scratch_bytes(rows, hidden));
            if (!c.is_measuring()) {
                const kernels::dense::Q8Scratch act_q8 =
                    kernels::dense::bind_q8_1_scratch(q8_ws.data, q8_ws.bytes, rows, hidden);
                const bool needs_sum = kernels::dense::q8_1_needs_sum(w2.format);
                kernels::norm::squared_relu_tanh_to_q8_1(h.data, rows, hidden, act_clamp,
                                                         act_q8.qs, act_q8.ds, needs_sum, c.stream);
                kernels::dense::gemv_bf16_prepared(h.data, rows, hidden, w2, out.data, act_q8,
                                                   facts, paths, c.stream);
            }
            return;
        }
        if (!c.is_measuring()) {
            kernels::norm::squared_relu_tanh(h.data, h.numel(), act_clamp, c.stream);
        }
        nn::Linear{w2, nullptr, &facts, &paths}.forward(c, h, out);
        return;
    }
    nn::Mlp mlp{
        .fc1 = nn::Linear{w1, nullptr, &facts, &paths},
        .up = {},
        .fc2 = nn::Linear{w2, nullptr, &facts, &paths},
        .act = nn::Activation::squared_relu_tanh,
        .chunk_rows = 4096,
        .act_clamp = act_clamp,
    };
    mlp.forward(c, x, out);
}

}  // namespace

void NemochonkRuntime::stage_step_in(Stream s) {
    CUDA_CHECK(cudaMemcpyAsync(state_->step_in_dev, state_->step_io.in_host(), sizeof(StepInDev),
                               cudaMemcpyHostToDevice, s));
}

void NemochonkRuntime::maybe_dump(int block_idx, std::string_view tag, const void* dev_ptr,
                                  std::size_t bytes, bool is_f32, Stream s) const {
    if (!layer_dump_cb_ || dev_ptr == nullptr || bytes == 0) return;
    cuda::sync_setup(s);
    layer_dump_cb_(block_idx, tag, dev_ptr, bytes, is_f32);
}

void NemochonkRuntime::embed_tokens_to_bf16(nn::Ctx& c, const int32_t* tok_dev,
                                            std::span<const int32_t> host_tokens, int rows,
                                            nn::Tensor<__nv_bfloat16> out) {
    nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
    if (weights_->embed_on_host) {
        if (!host_tokens.empty()) {
            emb.forward_host(c, host_tokens, out);
        } else if (!c.is_measuring()) {
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(model_.hidden) *
                sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(out.data, state_->dev_embed_stage, bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
        return;
    }
    emb.forward(c, tok_dev, rows, out);
}

void NemochonkRuntime::run_gdp_block(nn::Ctx& c, const LayerWeights& lw,
                                     nn::Tensor<const __nv_bfloat16> x,
                                     nn::Tensor<__nv_bfloat16> out, int rows, bool is_prefill,
                                     bool defer_gdp, const kernels::SlotInput* slots_dev,
                                     int bucket_slots, int slot_id,
                                     const kernels::dense::Q8Scratch* x_q8) {
    auto sc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const kernels_nc::GdpShape gshape = make_gdp_shape(model_, arch);
    const int ch = gshape.channels();
    const int out_dim = gshape.out_dim();
    const auto gi = static_cast<std::size_t>(lw.gdp_index);

    std::array<__nv_bfloat16*, 6> sl{};
    lw.gdp.in_proj.forward(c, x, facts(), paths(), sl, 3, x_q8);
    __nv_bfloat16* const qkv_raw = sl[0];
    const __nv_bfloat16* const z = sl[3];
    const __nv_bfloat16* const a = sl[4];
    const __nv_bfloat16* const b = sl[5];

    if (lw.gdp.v_needs_runtime_reorder) {
        const int v_all = gshape.v_all_dim();
        const int v_col_off = gshape.q_dim() + gshape.k_dim();
        auto v_tmp = c.alloc<__nv_bfloat16>(rows, v_all);
        auto v_ord = c.alloc<__nv_bfloat16>(rows, v_all);
        if (!c.is_measuring()) {
            kernels_nc::strided_slice_rows_bf16(qkv_raw, ch, v_tmp.data, v_col_off, v_all, rows,
                                                c.stream);
            kernels_nc::reorder_updates_rows_bf16(v_tmp.data, v_ord.data, rows, gshape.heads,
                                                  gshape.num_updates, gshape.v_dim, c.stream);
            const std::size_t v_row_bytes = static_cast<std::size_t>(v_all) * sizeof(uint16_t);
            const std::size_t qkv_pitch = static_cast<std::size_t>(ch) * sizeof(uint16_t);
            if (rows == 1) {
                CUDA_CHECK(cudaMemcpyAsync(qkv_raw + v_col_off, v_ord.data, v_row_bytes,
                                           cudaMemcpyDeviceToDevice, c.stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(qkv_raw + v_col_off, qkv_pitch, v_ord.data,
                                             v_row_bytes, v_row_bytes,
                                             static_cast<std::size_t>(rows),
                                             cudaMemcpyDeviceToDevice, c.stream));
            }
        }
    }

    const bool enable_pdl = !is_prefill && (paths().pdl == gpu::PdlMode::on);
    const bool use_fused_solo =
        !is_prefill && !defer_gdp && rows == 1 && (slots_dev == nullptr || bucket_slots == 1);
    const bool use_wo_q8 = !is_prefill && rows <= k_max_decode_m && (out_dim & 31) == 0 &&
                           kernels::dense::can_prepare_q8_1(lw.gdp.wo, rows);

    nn::Tensor<__nv_bfloat16> qkv_conv{};
    nn::Tensor<__nv_bfloat16> gdp_out{};
    if (!use_fused_solo) {
        qkv_conv = c.alloc<__nv_bfloat16>(rows, ch);
        gdp_out = c.alloc<__nv_bfloat16>(rows, out_dim);
    }
    auto gated = c.alloc<__nv_bfloat16>(rows, out_dim);
    const std::size_t wy_ws_bytes =
        is_prefill ? kernels_nc::gdp_prefill_wy_scratch_bytes(
                         std::min(rows, kernels_nc::k_wy_strip_tokens), gshape)
                   : 0u;
    auto wy_ws = wy_ws_bytes > 0 ? c.alloc_ws(wy_ws_bytes) : nn::Workspace{};
    auto wo_q8_ws =
        use_wo_q8 ? c.alloc_ws(kernels::dense::q8_1_scratch_bytes(rows, out_dim)) : nn::Workspace{};
    const kernels::dense::Q8Scratch wo_q8 =
        use_wo_q8 ? kernels::dense::bind_q8_1_scratch(wo_q8_ws.data, wo_q8_ws.bytes, rows, out_dim)
                  : kernels::dense::Q8Scratch{};
    const bool wo_needs_sum = use_wo_q8 && kernels::dense::q8_1_needs_sum(lw.gdp.wo.format);

    if (!c.is_measuring()) {
        const int64_t conv_off = static_cast<int64_t>(slot_id) * state_->gdp_conv_slot_stride;
        const int64_t rec_off = static_cast<int64_t>(slot_id) * state_->gdp_rec_slot_stride;

        if (is_prefill) {
            float* const cstate = state_->gdp_conv[gi] + conv_off;
            float* const rstate = state_->gdp_rec[gi] + rec_off;
            kernels::gdn::conv1d_silu(qkv_raw, lw.gdp.conv_w, cstate, cstate, qkv_conv.data, rows,
                                      ch, gshape.conv_k, c.stream);
            kernels_nc::gdp_prefill_wy(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                       rstate, gdp_out.data, rows, gshape, wy_ws.data, wy_ws.bytes,
                                       c.stream);
            kernels_nc::gdp_mamba2_norm_gate(gdp_out.data, z, lw.gdp.o_norm, gated.data, rows,
                                             gshape.heads, gshape.v_dim, gshape.rms_eps, c.stream);
        } else if (use_fused_solo) {
            float* const cstate =
                slots_dev != nullptr ? state_->gdp_conv[gi] : (state_->gdp_conv[gi] + conv_off);
            float* const rstate =
                slots_dev != nullptr ? state_->gdp_rec[gi] : (state_->gdp_rec[gi] + rec_off);
            const kernels_nc::GdpFusedDecodeArgs fused{
                .z_bf16 = z,
                .o_norm = lw.gdp.o_norm,
                .conv_w = lw.gdp.conv_w,
                .conv_state = cstate,
                .q8_qs = wo_q8.qs,
                .q8_ds = wo_q8.ds,
                .slots_dev = slots_dev,
                .rec_slot_stride_elems = state_->gdp_rec_slot_stride,
                .conv_slot_stride_elems = state_->gdp_conv_slot_stride,
                .q8_needs_sum = wo_needs_sum,
                .enable_pdl = enable_pdl,
            };
            kernels_nc::gdp_decode(qkv_raw, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias, rstate,
                                   gated.data, 1, gshape, true, nullptr, c.stream, &fused);
        } else if (slots_dev != nullptr) {
            if (defer_gdp) {
                __nv_bfloat16* const cin_st = state_->gdp_conv_in_stash[gi];
                kernels::gdn::conv1d_silu_deferred_slots(
                    qkv_raw, ch, lw.gdp.conv_w, state_->gdp_conv[gi], state_->gdp_conv_slot_stride,
                    qkv_conv.data, cin_st, slots_dev, bucket_slots, ch, gshape.conv_k, c.stream);
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->gdp_a_stash[gi], a,
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(gshape.heads) *
                        sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->gdp_b_stash[gi], b,
                    static_cast<std::size_t>(rows) *
                        static_cast<std::size_t>(gshape.num_updates * gshape.heads) *
                        sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, c.stream));
                kernels_nc::gdp_decode_slots(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                             state_->gdp_rec[gi], state_->gdp_rec_slot_stride,
                                             slots_dev, bucket_slots, gdp_out.data, gshape, false,
                                             c.stream, enable_pdl);
            } else {
                kernels::gdn::conv1d_silu_slots(qkv_raw, ch, lw.gdp.conv_w, state_->gdp_conv[gi],
                                                state_->gdp_conv_slot_stride, qkv_conv.data,
                                                slots_dev, bucket_slots, ch, gshape.conv_k,
                                                c.stream);
                kernels_nc::gdp_decode_slots(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                             state_->gdp_rec[gi], state_->gdp_rec_slot_stride,
                                             slots_dev, bucket_slots, gdp_out.data, gshape, true,
                                             c.stream, enable_pdl);
            }
            kernels_nc::gdp_mamba2_norm_gate(gdp_out.data, z, lw.gdp.o_norm, gated.data, rows,
                                             gshape.heads, gshape.v_dim, gshape.rms_eps, c.stream,
                                             wo_q8.qs, wo_q8.ds, wo_needs_sum, enable_pdl);
        } else {
            float* const cstate = state_->gdp_conv[gi] + conv_off;
            float* const rstate = state_->gdp_rec[gi] + rec_off;
            const kernels_nc::GdpFusedDecodeArgs pdl_only{.enable_pdl = enable_pdl};
            if (defer_gdp) {
                __nv_bfloat16* const cin_st = state_->gdp_conv_in_stash[gi];
                kernels::gdn::conv1d_silu_deferred(qkv_raw, ch, lw.gdp.conv_w, cstate,
                                                   qkv_conv.data, cin_st, rows, ch, gshape.conv_k,
                                                   nullptr, c.stream);
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->gdp_a_stash[gi], a,
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(gshape.heads) *
                        sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->gdp_b_stash[gi], b,
                    static_cast<std::size_t>(rows) *
                        static_cast<std::size_t>(gshape.num_updates * gshape.heads) *
                        sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, c.stream));
                kernels_nc::gdp_decode(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                       rstate, gdp_out.data, rows, gshape, false, nullptr,
                                       c.stream, &pdl_only);
            } else {
                kernels::gdn::conv1d_silu(qkv_raw, lw.gdp.conv_w, cstate, cstate, qkv_conv.data,
                                          rows, ch, gshape.conv_k, c.stream);
                kernels_nc::gdp_decode(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                       rstate, gdp_out.data, rows, gshape, true, nullptr, c.stream,
                                       &pdl_only);
            }
            kernels_nc::gdp_mamba2_norm_gate(gdp_out.data, z, lw.gdp.o_norm, gated.data, rows,
                                             gshape.heads, gshape.v_dim, gshape.rms_eps, c.stream,
                                             wo_q8.qs, wo_q8.ds, wo_needs_sum, enable_pdl);
        }
    }

    if (use_wo_q8) {
        if (!c.is_measuring()) {
            kernels::dense::gemv_bf16_prepared(gated.data, rows, out_dim, lw.gdp.wo, out.data,
                                               wo_q8, facts(), paths(), c.stream);
        }
        return;
    }
    nn::Linear wo{lw.gdp.wo, nullptr, &facts(), &paths()};
    wo.forward(c, gated, out);
}

void NemochonkRuntime::run_dsa_block(nn::Ctx& c, const LayerWeights& lw,
                                     nn::Tensor<const __nv_bfloat16> x,
                                     nn::Tensor<__nv_bfloat16> out, int rows, int pos0,
                                     const int64_t* pos_dev, bool is_prefill, bool sparse_dsa,
                                     const int32_t* block_table, int max_pages,
                                     const kernels::SlotInput* slots_dev, int bucket_slots,
                                     int slot_id, const kernels::dense::Q8Scratch* x_q8) {
    auto sc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const auto fi = static_cast<std::size_t>(lw.dsa_index);
    const kernels::attn::GqaShape gshape = make_gqa_shape(model_);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(model_.head_dim));
    const float idx_score_scale =
        1.0f / std::sqrt(static_cast<float>(model_.indexer_head_dim) *
                         static_cast<float>(model_.indexer_q_heads));

    std::array<__nv_bfloat16*, 5> sl{};
    lw.dsa.in_proj.forward(c, x, facts(), paths(), sl, 0, x_q8);
    const __nv_bfloat16* const q = sl[0];
    const __nv_bfloat16* const k = sl[1];
    const __nv_bfloat16* const v = sl[2];
    const __nv_bfloat16* const k_idx_raw = sl[3];
    const __nv_bfloat16* const q_weights = sl[4];

    void* const k_sink_slot =
        state_->kv_k_sink[fi] != nullptr
            ? static_cast<std::byte*>(state_->kv_k_sink[fi]) +
                  static_cast<int64_t>(slot_id) * state_->sink_slot_stride
            : nullptr;
    void* const v_sink_slot =
        state_->kv_v_sink[fi] != nullptr
            ? static_cast<std::byte*>(state_->kv_v_sink[fi]) +
                  static_cast<int64_t>(slot_id) * state_->sink_slot_stride
            : nullptr;
    void* const k_win_slot =
        state_->kv_k_win[fi] != nullptr
            ? static_cast<std::byte*>(state_->kv_k_win[fi]) +
                  static_cast<int64_t>(slot_id) * state_->win_slot_stride
            : nullptr;
    void* const v_win_slot =
        state_->kv_v_win[fi] != nullptr
            ? static_cast<std::byte*>(state_->kv_v_win[fi]) +
                  static_cast<int64_t>(slot_id) * state_->win_slot_stride
            : nullptr;

    if (!c.is_measuring()) {
        if (slots_dev != nullptr) {
            kernels::attn::GqaPackKvSlots pk{
                .format = state_->kv_fmt,
                .k = k,
                .v = v,
                .slots_dev = slots_dev,
                .bucket_slots = bucket_slots,
                .max_rows = rows,
                .block_tables = state_->dev_block_tables,
                .max_pages_per_slot = state_->max_pages_per_slot,
                .k_cache = state_->kv_k[fi],
                .v_cache = state_->kv_v[fi],
                .aux_cache = state_->kv_aux[fi],
                .k_page_stride_bytes = state_->kv_k_page_stride,
                .v_page_stride_bytes = state_->kv_v_page_stride,
                .aux_page_stride_bytes = state_->kv_aux_page_stride,
                .k_sink_base = state_->kv_k_sink[fi],
                .v_sink_base = state_->kv_v_sink[fi],
                .sink_slot_stride_bytes = state_->sink_slot_stride,
                .k_win_base = state_->kv_k_win[fi],
                .v_win_base = state_->kv_v_win[fi],
                .win_slot_stride_bytes = state_->win_slot_stride,
                .shape = gshape,
            };
            kernels::attn::gqa_pack_kv_slots(pk, c.stream);

            kernels::attn::QsaIndexAppendSlots ap{};
            ap.layers = 1;
            ap.k_raw[0] = k_idx_raw;
            ap.k_norm_weight[0] = lw.dsa.idx_k_norm_w;
            ap.k_norm_bias[0] = lw.dsa.idx_k_norm_b;
            ap.k_raw_tail_base[0] = nullptr;
            ap.k_pool_fp8[0] = state_->idx_k_pool[fi];
            ap.block_tables = state_->dev_block_tables;
            ap.max_pages_per_slot = state_->max_pages_per_slot;
            ap.slots_dev = slots_dev;
            ap.slot_accepted_dev = nullptr;
            ap.slot_commits_dev = nullptr;
            ap.bucket_slots = bucket_slots;
            ap.norm_eps = arch.indexer_norm_eps;
            ap.rotary_dim = 0;
            ap.rope_theta = model_.rope_theta;
            ap.head_dim = model_.indexer_head_dim;
            ap.compress_ratio = model_.indexer_compress_ratio;
            kernels::attn::qsa_index_append_slots(ap, c.stream);
        } else if (block_table != nullptr && is_prefill) {
            kernels::attn::GqaPackKvPaged pk{
                .format = state_->kv_fmt,
                .k = k,
                .v = v,
                .tokens = rows,
                .pos0 = pos0,
                .block_table = block_table,
                .max_pages = max_pages,
                .k_cache = state_->kv_k[fi],
                .v_cache = state_->kv_v[fi],
                .aux_cache = state_->kv_aux[fi],
                .k_page_stride_bytes = state_->kv_k_page_stride,
                .v_page_stride_bytes = state_->kv_v_page_stride,
                .aux_page_stride_bytes = state_->kv_aux_page_stride,
                .k_sink = k_sink_slot,
                .v_sink = v_sink_slot,
                .k_win = k_win_slot,
                .v_win = v_win_slot,
                .shape = gshape,
            };
            kernels::attn::gqa_pack_kv_paged(pk, c.stream);

            kernels::attn::QsaIndexAppendPaged ap{
                .k_raw = k_idx_raw,
                .k_norm_weight = lw.dsa.idx_k_norm_w,
                .norm_eps = arch.indexer_norm_eps,
                .rotary_dim = 0,
                .rope_theta = model_.rope_theta,
                .head_dim = model_.indexer_head_dim,
                .compress_ratio = model_.indexer_compress_ratio,
                .tokens = rows,
                .pos0 = pos0,
                .block_table = block_table,
                .max_pages = max_pages,
                .k_raw_tail = nullptr,
                .k_pool_fp8 = state_->idx_k_pool[fi],
                .save_tail = false,
                .k_norm_bias = lw.dsa.idx_k_norm_b,
            };
            kernels::attn::qsa_index_append_paged(ap, c.stream);
        } else {
            kernels::attn::GqaPackKv pk{
                .format = state_->kv_fmt,
                .k = k,
                .v = v,
                .tokens = rows,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .k_cache = state_->kv_k[fi],
                .v_cache = state_->kv_v[fi],
                .aux_cache = state_->kv_aux[fi],
                .k_sink = k_sink_slot,
                .v_sink = v_sink_slot,
                .k_win = k_win_slot,
                .v_win = v_win_slot,
                .block_table = block_table,
                .max_pages = max_pages,
                .shape = gshape,
            };
            kernels::attn::QsaIndexAppend ap{
                .k_raw = k_idx_raw,
                .k_norm_weight = lw.dsa.idx_k_norm_w,
                .norm_eps = arch.indexer_norm_eps,
                .rotary_dim = 0,
                .rope_theta = model_.rope_theta,
                .head_dim = model_.indexer_head_dim,
                .compress_ratio = model_.indexer_compress_ratio,
                .tokens = rows,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .k_raw_tail = nullptr,
                .k_pool_fp8 = state_->idx_k_pool[fi],
                .save_tail = false,
                .block_table = block_table,
                .max_pages = max_pages,
                .k_norm_bias = lw.dsa.idx_k_norm_b,
            };
            kernels::attn::gqa_pack_and_index_append(pk, ap, c.stream);
        }
    }

    int32_t* selected_blocks_ptr = nullptr;
    int top_blocks = 0;
    const int idx_budget = model_.indexer_budget;
    const int max_blocks = math::ceil_div(state_->max_ctx, model_.indexer_compress_ratio);
    if (sparse_dsa) {
        top_blocks = idx_budget;
        auto q_norm = c.alloc<__nv_bfloat16>(rows, model_.hidden);
        nn::LayerNorm<__nv_bfloat16, float>{lw.dsa.idx_q_norm_w, lw.dsa.idx_q_norm_b,
                                            arch.indexer_norm_eps}
            .forward(c, x, q_norm);
        auto q_idx =
            c.alloc<__nv_bfloat16>(rows, model_.indexer_q_heads * model_.indexer_head_dim);
        nn::Linear{lw.dsa.idx_wq_b, nullptr, &facts(), &paths()}.forward(c, q_norm, q_idx);

        auto sel_blocks = c.alloc<int32_t>(rows, top_blocks);
        auto sel_counts = c.alloc<int32_t>(rows, 1);
        selected_blocks_ptr = sel_blocks.data;

        if (slots_dev != nullptr) {
            const std::size_t sbytes =
                kernels::attn::qsa_index_select_slots_scratch_bytes(rows, max_blocks);
            auto sel_ws = c.alloc_ws(sbytes);
            if (!c.is_measuring()) {
                kernels::attn::QsaIndexSelectSlots sa{
                    .q_idx = q_idx.data,
                    .k_pool_fp8 = state_->idx_k_pool[fi],
                    .block_tables = state_->dev_block_tables,
                    .max_pages_per_slot = state_->max_pages_per_slot,
                    .slots_dev = slots_dev,
                    .bucket_slots = bucket_slots,
                    .max_rows = rows,
                    .q_heads = model_.indexer_q_heads,
                    .head_dim = model_.indexer_head_dim,
                    .compress_ratio = model_.indexer_compress_ratio,
                    .budget_tokens = idx_budget,
                    .max_blocks = max_blocks,
                    .read_only_verify = false,
                    .scratch = sel_ws.data,
                    .scratch_bytes = sel_ws.bytes,
                    .selected_blocks = sel_blocks.data,
                    .selected_counts = sel_counts.data,
                    .sort_output = false,
                    .q_weights_bf16 = reinterpret_cast<const uint16_t*>(q_weights),
                    .score_scale = idx_score_scale,
                };
                kernels::attn::qsa_index_select_slots(sa, c.stream);
            }
        } else if (is_prefill) {
            const int sub = std::min(rows, k_dsa_select_subchunk);
            const std::size_t sbytes =
                kernels::attn::qsa_index_select_scratch_bytes(sub, max_blocks);
            auto sel_ws = c.alloc_ws(sbytes);
            if (!c.is_measuring()) {
                const int q_idx_stride = model_.indexer_q_heads * model_.indexer_head_dim;
                for (int off = 0; off < rows; off += sub) {
                    const int cur = std::min(sub, rows - off);
                    kernels::attn::QsaIndexSelect sa{
                        .q_idx = q_idx.data + static_cast<std::size_t>(off) * q_idx_stride,
                        .k_pool_fp8 = state_->idx_k_pool[fi],
                        .m = cur,
                        .q_heads = model_.indexer_q_heads,
                        .head_dim = model_.indexer_head_dim,
                        .compress_ratio = model_.indexer_compress_ratio,
                        .budget_tokens = idx_budget,
                        .pos0 = static_cast<int64_t>(pos0 + off),
                        .pos_dev = nullptr,
                        .max_blocks = max_blocks,
                        .scratch = sel_ws.data,
                        .scratch_bytes = sel_ws.bytes,
                        .selected_blocks =
                            sel_blocks.data + static_cast<std::size_t>(off) * top_blocks,
                        .selected_counts = sel_counts.data + off,
                        .tree_mode = false,
                        .sort_output = false,
                        .block_table = block_table,
                        .max_pages = max_pages,
                        .q_weights_bf16 = reinterpret_cast<const uint16_t*>(
                            q_weights + static_cast<std::size_t>(off) * model_.indexer_q_heads),
                        .score_scale = idx_score_scale,
                    };
                    kernels::attn::qsa_index_select(sa, c.stream);
                }
            }
        } else {
            const std::size_t sbytes =
                kernels::attn::qsa_index_select_scratch_bytes(rows, max_blocks);
            auto sel_ws = c.alloc_ws(sbytes);
            if (!c.is_measuring()) {
                kernels::attn::QsaIndexSelect sa{
                    .q_idx = q_idx.data,
                    .k_pool_fp8 = state_->idx_k_pool[fi],
                    .m = rows,
                    .q_heads = model_.indexer_q_heads,
                    .head_dim = model_.indexer_head_dim,
                    .compress_ratio = model_.indexer_compress_ratio,
                    .budget_tokens = idx_budget,
                    .pos0 = pos0,
                    .pos_dev = pos_dev,
                    .max_blocks = max_blocks,
                    .scratch = sel_ws.data,
                    .scratch_bytes = sel_ws.bytes,
                    .selected_blocks = sel_blocks.data,
                    .selected_counts = sel_counts.data,
                    .tree_mode = false,
                    .sort_output = false,
                    .block_table = block_table,
                    .max_pages = max_pages,
                    .q_weights_bf16 = reinterpret_cast<const uint16_t*>(q_weights),
                    .score_scale = idx_score_scale,
                };
                kernels::attn::qsa_index_select(sa, c.stream);
            }
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(rows, model_.q_heads * model_.head_dim);
    if (is_prefill) {
        const int kv_len = pos0 + rows;
        const std::size_t ws_b =
            kernels::attn::gqa_prefill_scratch_bytes(state_->kv_fmt, kv_len, gshape);
        auto pf_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaPrefill pf{
                .q = q,
                .format = state_->kv_fmt,
                .k_cache = state_->kv_k[fi],
                .v_cache = state_->kv_v[fi],
                .aux_cache = state_->kv_aux[fi],
                .k_sink = k_sink_slot,
                .v_sink = v_sink_slot,
                .k_win = k_win_slot,
                .v_win = v_win_slot,
                .tokens = rows,
                .pos0 = pos0,
                .pos_dev = nullptr,
                .kv_len = kv_len,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = model_.indexer_compress_ratio,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .out = attn_out.data,
                .shape = gshape,
                .scratch = pf_ws.data,
                .scratch_bytes = pf_ws.bytes,
                .block_table = block_table,
                .max_pages = max_pages,
                .k_page_stride_bytes = state_->kv_k_page_stride,
                .v_page_stride_bytes = state_->kv_v_page_stride,
                .aux_page_stride_bytes = state_->kv_aux_page_stride,
            };
            kernels::attn::gqa_prefill(pf, c.stream);
        }
    } else if (slots_dev != nullptr) {
        const std::size_t ws_b = kernels::attn::gqa_decode_paged_scratch_bytes(rows, gshape);
        auto dec_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaDecodePaged dec{
                .q = q,
                .format = state_->kv_fmt,
                .k_cache = state_->kv_k[fi],
                .v_cache = state_->kv_v[fi],
                .aux_cache = state_->kv_aux[fi],
                .k_page_stride_bytes = state_->kv_k_page_stride,
                .v_page_stride_bytes = state_->kv_v_page_stride,
                .aux_page_stride_bytes = state_->kv_aux_page_stride,
                .k_sink_base = state_->kv_k_sink[fi],
                .v_sink_base = state_->kv_v_sink[fi],
                .sink_slot_stride_bytes = state_->sink_slot_stride,
                .k_win_base = state_->kv_k_win[fi],
                .v_win_base = state_->kv_v_win[fi],
                .win_slot_stride_bytes = state_->win_slot_stride,
                .block_tables = state_->dev_block_tables,
                .max_pages_per_slot = state_->max_pages_per_slot,
                .slots_dev = slots_dev,
                .bucket_slots = bucket_slots,
                .max_rows = rows,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = model_.indexer_compress_ratio,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .scratch = dec_ws.data,
                .scratch_bytes = dec_ws.bytes,
                .out = attn_out.data,
                .shape = gshape,
                .sms = facts().sms,
            };
            (void)kernels::attn::gqa_decode_paged(dec, c.stream);
        }
    } else {
        const std::size_t ws_b = kernels::attn::gqa_decode_scratch_bytes(rows, gshape);
        auto dec_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaDecode dec{
                .q = q,
                .m = rows,
                .format = state_->kv_fmt,
                .k_cache = state_->kv_k[fi],
                .v_cache = state_->kv_v[fi],
                .aux_cache = state_->kv_aux[fi],
                .k_sink = k_sink_slot,
                .v_sink = v_sink_slot,
                .k_win = k_win_slot,
                .v_win = v_win_slot,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .max_ctx_tokens = state_->max_ctx,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = model_.indexer_compress_ratio,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .scratch = dec_ws.data,
                .scratch_bytes = dec_ws.bytes,
                .out = attn_out.data,
                .block_table = block_table,
                .max_pages = max_pages,
                .shape = gshape,
                .sms = facts().sms,
            };
            (void)kernels::attn::gqa_decode(dec, c.stream);
        }
    }

    nn::Linear wo{lw.dsa.wo, nullptr, &facts(), &paths()};
    wo.forward(c, attn_out, out);
}

void NemochonkRuntime::run_latent_moe_exec(
    nn::Ctx& c, const LatentMoeWeights& moe_w, nn::Tensor<const __nv_bfloat16> x_shared,
    nn::Tensor<const __nv_bfloat16> x_routed, nn::Tensor<__nv_bfloat16> shared_out,
    nn::Tensor<__nv_bfloat16> routed_out, int rows, bool is_prefill,
    const int32_t* pre_idx_remapped, const float* pre_wts, PrefetchJoinGuard* prefetch_guard,
    const kernels::dense::Q8Scratch* x_shared_q8, const int32_t* pre_idx_raw,
    const __nv_bfloat16* pre_x_lat, const void* next_dense_weight, std::size_t next_dense_bytes) {
    auto sc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const bool enable_pdl = !is_prefill && (paths().pdl == gpu::PdlMode::on);
    const bool use_spill_moe = (weights_->spill_moe != nullptr && moe_w.spill_index >= 0);
    const bool spill_staged_prefill =
        use_spill_moe && state_->active_spill_prefill != nullptr &&
        state_->active_spill_prefill->is_staged();
    const bool spill_decode_path =
        use_spill_moe && !spill_staged_prefill && rows <= k_spill_max_decode_rows;

    nn::Tensor<const __nv_bfloat16> x_lat_view{};
    nn::Tensor<__nv_bfloat16> x_lat_buf{};
    auto ensure_x_lat = [&]() {
        if (x_lat_view.data != nullptr) return;
        if (pre_x_lat != nullptr) {
            x_lat_view = nn::Tensor<const __nv_bfloat16>{pre_x_lat, rows, arch.moe_latent_dim};
        } else {
            x_lat_buf = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
            nn::Linear{moe_w.latent_down, nullptr, &facts(), &paths()}.forward(c, x_routed,
                                                                               x_lat_buf);
            x_lat_view = x_lat_buf;
        }
    };

    nn::Tensor<int32_t> inline_spill_raw{};
    nn::Tensor<int32_t> inline_spill_remap{};
    nn::Tensor<float> inline_spill_wts{};
    const bool inline_spill_ring =
        spill_decode_path && (pre_idx_remapped == nullptr || pre_wts == nullptr ||
                              pre_idx_raw == nullptr || pre_x_lat == nullptr);
    if (inline_spill_ring) {
        ensure_x_lat();
        inline_spill_raw = c.alloc<int32_t>(rows, model_.top_k);
        inline_spill_remap = c.alloc<int32_t>(rows, model_.top_k);
        inline_spill_wts = c.alloc<float>(rows, model_.top_k);
        if (!c.is_measuring()) {
            const kernels::dense::Workspace rws{
                state_->router_scratch, state_->router_scratch_bytes,
                state_->router_counters, state_->router_counter_bytes};
            kernels::dense::Router rargs{
                .x_bf16 = x_routed.data,
                .m = rows,
                .w_bf16 = moe_w.router_w,
                .bias = moe_w.router_bias,
                .idx = inline_spill_raw.data,
                .wts = inline_spill_wts.data,
                .hidden = model_.hidden,
                .experts = model_.experts,
                .top_k = model_.top_k,
                .workspace = rws,
                .score = model_.router_score,
                .routed_scaling_factor = model_.routed_scaling_factor,
            };
            kernels::dense::router(rargs, facts(), paths(), c.stream);
            weights_->spill_moe->record_layer_ring(
                moe_w.spill_index, rows, inline_spill_raw.data, inline_spill_remap.data,
                reinterpret_cast<const uint16_t*>(x_lat_view.data), c.stream, enable_pdl);
        }
    }

    run_sqrelu_mlp(c, moe_w.shared_w1, moe_w.shared_w2, arch.act_clamp, x_shared, x_shared_q8,
                   shared_out, facts(), paths());

    ensure_x_lat();

    kernels::moe::Shape mshape{
        .hidden = arch.moe_latent_dim,
        .inter = arch.moe_inter_size,
        .experts = model_.experts,
        .top_k = model_.top_k,
        .softcap_act = false,
        .swiglu_limit = 0.0f,
        .act = kernels::moe::MoeAct::squared_relu_tanh,
        .act_clamp = arch.act_clamp,
    };

    const kernels::moe::Workspace mws{
        state_->moe_scratch, state_->moe_scratch_bytes,
        state_->moe_counters, state_->moe_counter_bytes};

    nn::MoE moe{
        .experts = moe_w.experts,
        .router_w = nullptr,
        .router_bias = moe_w.router_bias,
        .facts = &facts(),
        .paths = &paths(),
        .shape = mshape,
        .blas_workspace_bytes = kernels::blas::k_default_workspace_bytes,
        .lora = nullptr,
        .router_score = model_.router_score,
        .routed_scaling_factor = model_.routed_scaling_factor,
        .router_bias_alt = nullptr,
    };

    auto lat_norm = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
    const bool wide_resident_fmt =
        (moe_w.experts.w13_format == weights::ExpertFormat::mxfp4 &&
         moe_w.experts.w2_format == weights::ExpertFormat::mxfp4) ||
        moe_w.experts.w13_format == weights::ExpertFormat::exl3;
    const int max_resident_rows = wide_resident_fmt ? 16 : k_max_decode_m;
    const bool cached_dec =
        !is_prefill && !use_spill_moe && can_use_cached_decode(moe_w, rows, model_.top_k);
    const bool resident_dec =
        !is_prefill && !use_spill_moe && !moe_w.cache.active() && rows <= max_resident_rows;
    const bool use_decode_path =
        spill_decode_path || (pre_idx_remapped != nullptr && pre_wts != nullptr) ||
        resident_dec || cached_dec;

    if (use_decode_path) {
        auto lat_out_f32 = c.alloc<float>(rows, arch.moe_latent_dim);
        const int32_t* idx_for_decode = inline_spill_ring ? inline_spill_remap.data : pre_idx_remapped;
        const int32_t* raw_idx_for_merge = inline_spill_ring ? inline_spill_raw.data : pre_idx_raw;
        const float* wts_for_decode = inline_spill_ring ? inline_spill_wts.data : pre_wts;
        if (idx_for_decode == nullptr || wts_for_decode == nullptr) {
            auto idx = c.alloc<int32_t>(rows, model_.top_k);
            auto wts = c.alloc<float>(rows, model_.top_k);
            nn::Tensor<int32_t> idx_remap{};
            if (cached_dec) {
                idx_remap = c.alloc<int32_t>(rows, model_.top_k);
            }
            if (!c.is_measuring()) {
                const kernels::dense::Workspace rws{
                    state_->router_scratch, state_->router_scratch_bytes,
                    state_->router_counters, state_->router_counter_bytes};
                kernels::dense::Router rargs{
                    .x_bf16 = x_routed.data,
                    .m = rows,
                    .w_bf16 = moe_w.router_w,
                    .bias = moe_w.router_bias,
                    .idx = idx.data,
                    .wts = wts.data,
                    .hidden = model_.hidden,
                    .experts = model_.experts,
                    .top_k = model_.top_k,
                    .workspace = rws,
                    .score = model_.router_score,
                    .routed_scaling_factor = model_.routed_scaling_factor,
                };
                kernels::dense::router(rargs, facts(), paths(), c.stream);
                if (cached_dec) {
                    kernels::moe::cache::remap(moe_w.cache, idx.data, rows * model_.top_k,
                                               idx_remap.data, static_cast<cudaStream_t>(c.stream));
                    kernels::moe::cache::fill(moe_w.cache, facts().sms,
                                              static_cast<cudaStream_t>(c.stream), false);
                }
            }
            idx_for_decode = cached_dec ? idx_remap.data : idx.data;
            raw_idx_for_merge = idx.data;
            wts_for_decode = wts.data;
        }
        if (prefetch_guard != nullptr && !c.is_measuring()) {
            prefetch_guard->join();
        }
        const int max_mxfp4_chunk = std::min(
            kernels::moe::k_max_decode_m, kernels::moe::k_mxfp4_max_slots / std::max(1, mshape.top_k));
        if (use_spill_moe && rows > max_mxfp4_chunk) {
            for (int r0 = 0; r0 < rows; r0 += max_mxfp4_chunk) {
                auto csc = c.scope();
                const int chunk = std::min(max_mxfp4_chunk, rows - r0);
                const nn::Tensor<const __nv_bfloat16> x_slice{
                    x_lat_view.data +
                        static_cast<std::size_t>(r0) * static_cast<std::size_t>(arch.moe_latent_dim),
                    chunk, arch.moe_latent_dim};
                moe.decode(c, x_slice,
                           idx_for_decode + static_cast<std::size_t>(r0) *
                                                static_cast<std::size_t>(mshape.top_k),
                           wts_for_decode + static_cast<std::size_t>(r0) *
                                                static_cast<std::size_t>(mshape.top_k),
                           nullptr, nullptr,
                           lat_out_f32.data +
                               static_cast<std::size_t>(r0) *
                                   static_cast<std::size_t>(arch.moe_latent_dim),
                           nullptr, nullptr, mws);
            }
        } else {
            moe.decode(c, x_lat_view, idx_for_decode, wts_for_decode, nullptr, nullptr,
                       lat_out_f32.data, nullptr, nullptr, mws);
        }
        if (use_spill_moe && !c.is_measuring()) {
            weights_->spill_moe->record_layer_merge(
                moe_w.spill_index, rows, raw_idx_for_merge, wts_for_decode, lat_out_f32.data,
                false, next_dense_weight, next_dense_bytes, c.stream, enable_pdl);
        }
        if (!c.is_measuring()) {
            kernels::norm::rms_norm(lat_out_f32.data, moe_w.routed_norm, rows, arch.moe_latent_dim,
                                    model_.rms_norm_eps, lat_norm.data,
                                    static_cast<cudaStream_t>(c.stream));
        }
    } else {
        auto lat_out_bf16 = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
        auto router_logits = c.alloc<float>(rows, model_.experts);
        {
            auto bsc = c.scope();
            auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
            if (!c.is_measuring()) {
                kernels::blas::bf16_gemm(x_routed.data, model_.hidden, moe_w.router_w,
                                         model_.hidden, router_logits.data, model_.experts, true,
                                         rows, model_.experts, model_.hidden, blas_ws.data,
                                         blas_ws.bytes, c.stream, paths().prefill_gemm,
                                         facts().sms);
            }
        }
        const kernels::moe::cache::Table* cache_ptr =
            (!use_spill_moe && moe_w.cache.active()) ? &moe_w.cache : nullptr;
        nn::Tensor<int32_t> spill_top_idx{};
        kernels::PrefillMissStage spill_stage{};
        const kernels::PrefillMissStage* spill_stage_ptr = nullptr;
        if (use_spill_moe) {
            spill_top_idx = c.alloc<int32_t>(rows, mshape.top_k);
            if (!c.is_measuring() && state_->active_spill_prefill != nullptr) {
                spill_stage =
                    state_->active_spill_prefill->stage_layer(moe_w.spill_index, c.stream);
                spill_stage_ptr = &spill_stage;
            }
        }
        moe.prefill(c, x_lat_view, router_logits.data, lat_out_bf16, mws, cache_ptr,
                    model_.router_score, nullptr, spill_stage_ptr,
                    use_spill_moe ? spill_top_idx.data : nullptr);
        if (use_spill_moe && !c.is_measuring() && state_->active_spill_prefill != nullptr) {
            state_->active_spill_prefill->record_pe128(moe_w.spill_index, rows, spill_top_idx.data,
                                                       c.stream);
        }
        nn::RmsNorm<__nv_bfloat16, float>{moe_w.routed_norm, model_.rms_norm_eps}.forward(
            c, lat_out_bf16, lat_norm);
    }

    nn::Linear{moe_w.latent_up, nullptr, &facts(), &paths()}.forward(c, lat_norm, routed_out);
}

void NemochonkRuntime::emit_transformer_block(
    nn::Ctx& c, int block_idx, nn::Tensor<float> streams, nn::Tensor<__nv_bfloat16> x_mixer,
    nn::Tensor<__nv_bfloat16> mixer_out, nn::Tensor<__nv_bfloat16> x_ffn,
    nn::Tensor<__nv_bfloat16> x_moe_pre, nn::Tensor<__nv_bfloat16> ffn_out,
    nn::Tensor<__nv_bfloat16> moe_routed_out, int rows, int pos0, const int64_t* pos_dev,
    bool is_prefill, bool defer_gdp, bool sparse_dsa, const int32_t* block_table, int max_pages,
    const kernels::SlotInput* slots_dev, int bucket_slots, int slot_id, bool pre_loaded_x,
    const kernels::dense::Q8Scratch* x_q8_buf, const LayerWeights* next_lw,
    nn::Tensor<__nv_bfloat16> final_y_out) {
    auto bsc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const int dim = model_.hidden;
    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(block_idx)];
    const bool pre_moe_shortcut = (lw.ffn == FfnKind::moe && arch.shortcut_moe_pos1);
    const bool enable_pdl = !is_prefill && (paths().pdl == gpu::PdlMode::on);

    const StackedProjGroup& in_proj = mixer_in_proj_of(lw);
    const bool mixer_uses_q8 = (x_q8_buf != nullptr && x_q8_buf->qs != nullptr &&
                                !is_prefill && in_proj.any_run_uses_q8(rows));

    if (!pre_loaded_x && !c.is_measuring()) {
        kernels_nc::WideResOutSpec o0{
            .read_w3 = lw.hc_attn.read,
            .norm_w = lw.attn_norm,
            .out_bf16 = x_mixer.data,
            .q8_qs = mixer_uses_q8 ? x_q8_buf->qs : nullptr,
            .q8_ds = mixer_uses_q8 ? x_q8_buf->ds : nullptr,
            .q8_needs_sum = mixer_uses_q8 && in_proj.any_run_needs_sum(rows),
        };
        if (pre_moe_shortcut) {
            kernels_nc::WideResOutSpec o1{
                .read_w3 = lw.hc_moe_read,
                .norm_w = lw.ffn_pre_exp_norm,
                .out_bf16 = x_moe_pre.data,
            };
            kernels_nc::wide_res_read_norm_dual(streams.data, o0, o1, rows, dim,
                                                model_.rms_norm_eps, c.stream, enable_pdl);
        } else {
            kernels_nc::wide_res_read_norm(streams.data, o0.read_w3, o0.norm_w, o0.out_bf16, rows,
                                           dim, model_.rms_norm_eps, c.stream, o0.q8_qs, o0.q8_ds,
                                           o0.q8_needs_sum, enable_pdl);
        }
    }

    const bool use_spill_moe = (weights_->spill_moe != nullptr && lw.moe.spill_index >= 0);
    const bool overlap_spill =
        !is_prefill && pre_moe_shortcut && use_spill_moe && rows <= k_spill_max_decode_rows;
    const bool overlap_prefetch =
        !is_prefill && !overlap_spill && pre_moe_shortcut &&
        state_->prefetch_stream_.get() != nullptr &&
        can_use_cached_decode(lw.moe, rows, model_.top_k);
    nn::Tensor<int32_t> pre_idx_raw{};
    nn::Tensor<int32_t> pre_idx_remapped{};
    nn::Tensor<float> pre_wts{};
    nn::Tensor<__nv_bfloat16> pre_x_lat{};
    std::optional<PrefetchJoinGuard> prefetch_guard;
    if (overlap_spill) {
        pre_idx_raw = c.alloc<int32_t>(rows, model_.top_k);
        pre_idx_remapped = c.alloc<int32_t>(rows, model_.top_k);
        pre_wts = c.alloc<float>(rows, model_.top_k);
        pre_x_lat = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
        nn::Linear{lw.moe.latent_down, nullptr, &facts(), &paths()}.forward(c, x_moe_pre, pre_x_lat);
        if (!c.is_measuring()) {
            const kernels::dense::Workspace rws{
                state_->router_scratch, state_->router_scratch_bytes,
                state_->router_counters, state_->router_counter_bytes};
            kernels::dense::Router rargs{
                .x_bf16 = x_moe_pre.data,
                .m = rows,
                .w_bf16 = lw.moe.router_w,
                .bias = lw.moe.router_bias,
                .idx = pre_idx_raw.data,
                .wts = pre_wts.data,
                .hidden = dim,
                .experts = model_.experts,
                .top_k = model_.top_k,
                .workspace = rws,
                .score = model_.router_score,
                .routed_scaling_factor = model_.routed_scaling_factor,
            };
            kernels::dense::router(rargs, facts(), paths(), c.stream);
            weights_->spill_moe->record_layer_ring(
                lw.moe.spill_index, rows, pre_idx_raw.data, pre_idx_remapped.data,
                reinterpret_cast<const uint16_t*>(pre_x_lat.data), c.stream, enable_pdl);
        }
    } else if (overlap_prefetch) {
        pre_idx_raw = c.alloc<int32_t>(rows, model_.top_k);
        pre_idx_remapped = c.alloc<int32_t>(rows, model_.top_k);
        pre_wts = c.alloc<float>(rows, model_.top_k);
        if (!c.is_measuring()) {
            const kernels::dense::Workspace rws{
                state_->router_scratch, state_->router_scratch_bytes,
                state_->router_counters, state_->router_counter_bytes};
            kernels::dense::Router rargs{
                .x_bf16 = x_moe_pre.data,
                .m = rows,
                .w_bf16 = lw.moe.router_w,
                .bias = lw.moe.router_bias,
                .idx = pre_idx_raw.data,
                .wts = pre_wts.data,
                .hidden = dim,
                .experts = model_.experts,
                .top_k = model_.top_k,
                .workspace = rws,
                .score = model_.router_score,
                .routed_scaling_factor = model_.routed_scaling_factor,
            };
            kernels::dense::router(rargs, facts(), paths(), c.stream);
            kernels::moe::cache::remap(lw.moe.cache, pre_idx_raw.data, rows * model_.top_k,
                                       pre_idx_remapped.data, static_cast<cudaStream_t>(c.stream));
            CUDA_CHECK(
                cudaEventRecord(state_->ev_pre_moe_ready_.get(), static_cast<cudaStream_t>(c.stream)));
            CUDA_CHECK(cudaStreamWaitEvent(static_cast<cudaStream_t>(state_->prefetch_stream_.get()),
                                           state_->ev_pre_moe_ready_.get(), 0));
            kernels::moe::cache::fill(lw.moe.cache, facts().sms,
                                      static_cast<cudaStream_t>(state_->prefetch_stream_.get()),
                                      false);
            CUDA_CHECK(cudaEventRecord(state_->ev_prefetch_done_.get(),
                                       static_cast<cudaStream_t>(state_->prefetch_stream_.get())));
            prefetch_guard.emplace(c.stream, state_->ev_prefetch_done_.get());
        }
    }

    const kernels::dense::Q8Scratch* const mixer_q8 = mixer_uses_q8 ? x_q8_buf : nullptr;
    if (lw.mixer == MixerKind::gdp) {
        run_gdp_block(c, lw, x_mixer, mixer_out, rows, is_prefill, defer_gdp, slots_dev,
                      bucket_slots, slot_id, mixer_q8);
    } else {
        run_dsa_block(c, lw, x_mixer, mixer_out, rows, pos0, pos_dev, is_prefill, sparse_dsa,
                      block_table, max_pages, slots_dev, bucket_slots, slot_id, mixer_q8);
    }

    auto emit_post_block_write = [&](const void* upd, const void* extra_upd,
                                     const float* steer_f32) {
        if (next_lw != nullptr) {
            const StackedProjGroup& next_in = mixer_in_proj_of(*next_lw);
            const bool next_q8 = (x_q8_buf != nullptr && x_q8_buf->qs != nullptr &&
                                  !is_prefill && next_in.any_run_uses_q8(rows));
            const kernels_nc::WideResOutSpec o0{
                .read_w3 = next_lw->hc_attn.read,
                .norm_w = next_lw->attn_norm,
                .out_bf16 = x_mixer.data,
                .q8_qs = next_q8 ? x_q8_buf->qs : nullptr,
                .q8_ds = next_q8 ? x_q8_buf->ds : nullptr,
                .q8_needs_sum = next_q8 && next_in.any_run_needs_sum(rows),
            };
            const bool next_shortcut = (next_lw->ffn == FfnKind::moe && arch.shortcut_moe_pos1);
            kernels_nc::WideResOutSpec o1{
                .read_w3 = next_lw->hc_moe_read,
                .norm_w = next_lw->ffn_pre_exp_norm,
                .out_bf16 = x_moe_pre.data,
            };
            kernels_nc::wide_res_write_mix_read_norm(
                streams.data, (lw.ffn == FfnKind::none) ? lw.hc_attn.mix : lw.hc_ffn.mix,
                (lw.ffn == FfnKind::none) ? lw.hc_attn.write : lw.hc_ffn.write, upd, extra_upd,
                steer_f32, o0, next_shortcut ? &o1 : nullptr, rows, dim, model_.rms_norm_eps,
                c.stream, enable_pdl);
        } else if (final_y_out.data != nullptr) {
            const kernels_nc::WideResOutSpec o0{
                .read_w3 = weights_->hc_head_read,
                .norm_w = weights_->output_norm,
                .out_bf16 = final_y_out.data,
            };
            kernels_nc::wide_res_write_mix_read_norm(
                streams.data, (lw.ffn == FfnKind::none) ? lw.hc_attn.mix : lw.hc_ffn.mix,
                (lw.ffn == FfnKind::none) ? lw.hc_attn.write : lw.hc_ffn.write, upd, extra_upd,
                steer_f32, o0, nullptr, rows, dim, model_.rms_norm_eps, c.stream, enable_pdl);
        } else {
            kernels_nc::wide_res_write_mix(
                streams.data, (lw.ffn == FfnKind::none) ? lw.hc_attn.mix : lw.hc_ffn.mix,
                (lw.ffn == FfnKind::none) ? lw.hc_attn.write : lw.hc_ffn.write, upd, extra_upd,
                rows, dim, c.stream, steer_f32, enable_pdl);
        }
    };

    if (lw.ffn == FfnKind::none) {
        if (!c.is_measuring()) {
            maybe_dump(block_idx, "mixer_out", mixer_out.data, mixer_out.numel() * sizeof(uint16_t),
                       false, c.stream);
            emit_post_block_write(mixer_out.data, nullptr, nullptr);
            maybe_dump(block_idx, "streams", streams.data, streams.numel() * sizeof(float), true,
                       c.stream);
        }
        return;
    }

    const weights::Dense& ffn_w1 =
        (lw.ffn == FfnKind::dense) ? lw.dense_ffn.w1 : lw.moe.shared_w1;
    const bool ffn_uses_q8 = (x_q8_buf != nullptr && x_q8_buf->qs != nullptr && !is_prefill &&
                              rows <= k_max_decode_m &&
                              kernels::dense::can_prepare_q8_1(ffn_w1, rows));
    if (!c.is_measuring()) {
        maybe_dump(block_idx, "mixer_out", mixer_out.data, mixer_out.numel() * sizeof(uint16_t),
                   false, c.stream);
        const kernels_nc::WideResOutSpec ffn_o0{
            .read_w3 = lw.hc_ffn.read,
            .norm_w = lw.ffn_norm,
            .out_bf16 = x_ffn.data,
            .q8_qs = ffn_uses_q8 ? x_q8_buf->qs : nullptr,
            .q8_ds = ffn_uses_q8 ? x_q8_buf->ds : nullptr,
            .q8_needs_sum = ffn_uses_q8 && kernels::dense::q8_1_needs_sum(ffn_w1.format),
        };
        kernels_nc::wide_res_write_mix_read_norm(
            streams.data, lw.hc_attn.mix, lw.hc_attn.write, mixer_out.data, nullptr, nullptr,
            ffn_o0, nullptr, rows, dim, model_.rms_norm_eps, c.stream, enable_pdl);
    }

    const kernels::dense::Q8Scratch* const ffn_q8 = ffn_uses_q8 ? x_q8_buf : nullptr;
    if (lw.ffn == FfnKind::dense) {
        run_sqrelu_mlp(c, lw.dense_ffn.w1, lw.dense_ffn.w2, arch.act_clamp, x_ffn, ffn_q8, ffn_out,
                       facts(), paths());
        const edit::Visit mlp_edit = edit_plan_.mlp_at(block_idx);
        const float* steer_f32 = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        if (!c.is_measuring()) {
            maybe_dump(block_idx, "ffn_out", ffn_out.data, ffn_out.numel() * sizeof(uint16_t),
                       false, c.stream);
            emit_post_block_write(ffn_out.data, nullptr, steer_f32);
        }
    } else if (lw.ffn == FfnKind::moe) {
        nn::Tensor<const __nv_bfloat16> x_routed = pre_moe_shortcut ? x_moe_pre : x_ffn;
        const std::size_t l2_warm_b = dense_l2_warm_bytes(lw.moe.latent_up);
        const void* l2_warm_ptr = (l2_warm_b > 0) ? lw.moe.latent_up.data : nullptr;
        run_latent_moe_exec(
            c, lw.moe, x_ffn, x_routed, ffn_out, moe_routed_out, rows, is_prefill,
            (overlap_spill || overlap_prefetch) ? pre_idx_remapped.data : nullptr,
            (overlap_spill || overlap_prefetch) ? pre_wts.data : nullptr,
            prefetch_guard.has_value() ? &*prefetch_guard : nullptr, ffn_q8,
            overlap_spill ? pre_idx_raw.data : nullptr,
            overlap_spill ? pre_x_lat.data : nullptr, l2_warm_ptr, l2_warm_b);
        const edit::Visit mlp_edit = edit_plan_.mlp_at(block_idx);
        const float* steer_f32 = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        if (!c.is_measuring()) {
            maybe_dump(block_idx, "moe_shared_out", ffn_out.data,
                       ffn_out.numel() * sizeof(uint16_t), false, c.stream);
            maybe_dump(block_idx, "moe_routed_out", moe_routed_out.data,
                       moe_routed_out.numel() * sizeof(uint16_t), false, c.stream);
            emit_post_block_write(ffn_out.data, moe_routed_out.data, steer_f32);
        }
    }
    if (!c.is_measuring()) {
        maybe_dump(block_idx, "streams", streams.data, streams.numel() * sizeof(float), true,
                   c.stream);
    }
}

void NemochonkRuntime::emit_step_body(nn::Ctx& c, const StepGraphKey& key, int rows, int pos0,
                                      const int64_t* pos_dev, const int32_t* tok_dev,
                                      const __nv_bfloat16* embed_override,
                                      const kernels::SlotInput* slots_dev, int bucket_slots,
                                      bool is_prefill, bool defer_gdp, const int32_t* block_table,
                                      int max_pages, float* logits_out, __nv_bfloat16* y_final_out,
                                      int slot_id) {
    SEPPIA_CHECK(defer_gdp == ((key.flags & k_step_defer_gdp) != 0),
                 "nemochonk::emit_step_body: defer_gdp flag mismatch");
    auto sc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const int dim = model_.hidden;
    const bool sparse_dsa = (key.flags & k_step_sparse_dsa) != 0;

    auto emb = c.alloc<__nv_bfloat16>(rows, dim);
    if (embed_override != nullptr) {
        if (!c.is_measuring()) {
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(emb.data, embed_override, bytes, cudaMemcpyDeviceToDevice,
                                       c.stream));
        }
    } else {
        embed_tokens_to_bf16(c, tok_dev, {}, rows, emb);
    }
    if (!c.is_measuring()) {
        maybe_dump(-1, "embed", emb.data, emb.numel() * sizeof(uint16_t), false, c.stream);
    }

    auto streams = c.alloc<float>(rows * model_.hc_count, dim);
    if (!c.is_measuring()) {
        kernels_nc::wide_res_init(emb.data, streams.data, rows, dim, c.stream);
    }

    auto x_mixer = c.alloc<__nv_bfloat16>(rows, dim);
    auto mixer_out = c.alloc<__nv_bfloat16>(rows, dim);
    auto x_ffn = c.alloc<__nv_bfloat16>(rows, dim);
    auto x_moe_pre = c.alloc<__nv_bfloat16>(rows, dim);
    auto ffn_out = c.alloc<__nv_bfloat16>(rows, dim);
    auto moe_routed_out = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Tensor<__nv_bfloat16> y_final =
        y_final_out != nullptr ? nn::Tensor<__nv_bfloat16>{y_final_out, rows, dim}
                               : c.alloc<__nv_bfloat16>(rows, dim);

    const bool alloc_x_q8 = !is_prefill && rows <= k_max_decode_m && (dim & 31) == 0;
    auto x_q8_ws =
        alloc_x_q8 ? c.alloc_ws(kernels::dense::q8_1_scratch_bytes(rows, dim)) : nn::Workspace{};
    const kernels::dense::Q8Scratch x_q8_buf =
        alloc_x_q8 ? kernels::dense::bind_q8_1_scratch(x_q8_ws.data, x_q8_ws.bytes, rows, dim)
                   : kernels::dense::Q8Scratch{};

    const int n_blocks = static_cast<int>(weights_->layers.size());
    for (int b = 0; b < n_blocks; ++b) {
        const LayerWeights* next_lw =
            (b + 1 < n_blocks) ? &weights_->layers[static_cast<std::size_t>(b + 1)] : nullptr;
        const nn::Tensor<__nv_bfloat16> tail_y = (b + 1 == n_blocks) ? y_final : nn::Tensor<__nv_bfloat16>{};
        emit_transformer_block(c, b, streams, x_mixer, mixer_out, x_ffn, x_moe_pre, ffn_out,
                               moe_routed_out, rows, pos0, pos_dev, is_prefill, defer_gdp,
                               sparse_dsa, block_table, max_pages, slots_dev, bucket_slots, slot_id,
                               b > 0, alloc_x_q8 ? &x_q8_buf : nullptr, next_lw, tail_y);
    }

    if (!c.is_measuring() && kv::is_sealed(state_->kv_fmt) && !is_prefill && state_->num_dsa > 0) {
        if (slots_dev == nullptr) {
            kernels::attn::GqaSealStep st_seal{
                .format = state_->kv_fmt,
                .pos = pos_dev,
                .m = rows,
                .layers = state_->num_dsa,
                .block_table = block_table,
                .max_pages = max_pages,
                .shape = make_gqa_shape(model_),
            };
            std::copy_n(state_->kv_k, state_->num_dsa, st_seal.k_cache);
            std::copy_n(state_->kv_v, state_->num_dsa, st_seal.v_cache);
            std::copy_n(state_->kv_aux, state_->num_dsa, st_seal.aux_cache);
            std::copy_n(state_->kv_k_win, state_->num_dsa, st_seal.k_win);
            std::copy_n(state_->kv_v_win, state_->num_dsa, st_seal.v_win);
            kernels::attn::gqa_seal_step(st_seal, c.stream);
        }
    }

    if (!c.is_measuring()) {
        if (n_blocks == 0) {
            kernels_nc::wide_res_read_norm(streams.data, weights_->hc_head_read,
                                           weights_->output_norm, y_final.data, rows, dim,
                                           model_.rms_norm_eps, c.stream);
        }
        maybe_dump(n_blocks, "y_final", y_final.data, y_final.numel() * sizeof(uint16_t), false,
                   c.stream);
    }

    if (key.head_kind == StepHeadKind::none) return;

    const float softcap = arch.softmax_tanh_gating;
    if (key.head_kind == StepHeadKind::prefill_last) {
        nn::Tensor<const __nv_bfloat16> last_row{
            y_final.data + static_cast<std::size_t>(rows - 1) * static_cast<std::size_t>(dim), 1,
            dim};
        nn::Tensor<float> lout{logits_out, 1, model_.vocab_size};
        nn::LmHead{weights_->lm_head, &facts(), &paths()}.forward(c, last_row, lout);
        if (!c.is_measuring() && softcap > 0.0f) {
            kernels_nc::apply_logit_softcap_f32(lout.data, lout.numel(), softcap, c.stream);
        }
        return;
    }

    if (key.head_kind == StepHeadKind::pruned_argmax && state_->pruned_unembed.ready &&
        rows <= kernels::head::pruned::k_max_batch_rows) {
        if (!c.is_measuring()) {
            const auto h = state_->pruned_unembed.handle();
            kernels::head::pruned::argmax(y_final.data, rows, h.weights, h.index,
                                          state_->dev_argmax, h.ws, c.stream, nullptr, softcap);
        }
        return;
    }

    if (key.head_kind == StepHeadKind::pruned_topk && state_->pruned_unembed.ready &&
        rows <= kernels::head::pruned::k_max_batch_rows) {
        if (!c.is_measuring()) {
            const auto h = state_->pruned_unembed.handle();
            kernels::head::pruned::topk(y_final.data, rows, k_graph_top_k, h.weights, h.index,
                                        state_->dev_topk_ids, state_->dev_topk_vals, h.ws, c.stream,
                                        nullptr, true);
        }
        return;
    }

    nn::Tensor<float> lout{logits_out, rows, model_.vocab_size};
    nn::LmHead{weights_->lm_head, &facts(), &paths()}.forward(c, y_final, lout);
    if (!c.is_measuring() && softcap > 0.0f) {
        kernels_nc::apply_logit_softcap_f32(lout.data, lout.numel(), softcap, c.stream);
    }
}

void NemochonkRuntime::measure_and_alloc_decode_scratch() {
    std::size_t peak = 0;
    const int max_r = std::clamp(std::max({k_max_decode_m, state_->max_slots,
                                           state_->batch_logits_rows}),
                                 k_max_decode_m, k_max_step_rows);
    const std::array<int, 4> probe_rows{1, k_max_decode_m,
                                        std::min(k_spill_max_decode_rows, max_r), max_r};
    for (int r : probe_rows) {
        for (bool sp : {false, true}) {
            for (bool paged : {false, true}) {
                if (paged && state_->dev_batch_slots == nullptr) continue;
                StepGraphKey key{};
                key.bucket_rows = static_cast<uint8_t>(r);
                key.bucket_slots = static_cast<uint8_t>(std::min(r, state_->max_slots));
                key.head_kind = StepHeadKind::dense_logits;
                key.step_kind =
                    (paged || r > k_max_decode_m) ? StepKind::batch_decode : StepKind::linear_decode;
                key.flags = sp ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0};
                nn::Ctx m = nn::Ctx::measure();
                emit_step_body(m, key, r, 0, nullptr, nullptr, nullptr,
                               paged ? state_->dev_batch_slots : nullptr,
                               static_cast<int>(key.bucket_slots), false, false, nullptr, 0,
                               state_->dev_logits, state_->dev_y_final, 0);
                peak = std::max(peak, m.total_bytes());
            }
        }
    }
    if (mtp_drafter_ != nullptr) {
        for (int r : {1, k_max_decode_m}) {
            for (bool sp : {false, true}) {
                nn::Ctx m = nn::Ctx::measure();
                mtp_drafter_->emit_single_step(m, nullptr, nullptr, r, 0, nullptr, false, sp,
                                               nullptr, state_->dev_logits, state_->dev_argmax,
                                               false);
                peak = std::max(peak, m.total_bytes());
            }
        }
    }
    const std::size_t alloc_bytes = std::max<std::size_t>(peak, 4096);
    if (state_->decode_scratch.capacity_bytes() < alloc_bytes) {
        state_->decode_scratch = cuda::Arena{};
        state_->decode_scratch = cuda::Arena(alloc_bytes);
    }
}

void NemochonkRuntime::run_or_replay_step(const StepGraphKey& key,
                                          const std::function<void(nn::Ctx&)>& emit) {
    Stream s = stream_.get();
    const bool is_spec_metric =
        (key.step_kind == StepKind::wide_verify || key.step_kind == StepKind::mtp_propose);
    auto& metric = is_spec_metric ? perf::state().spec_graph : perf::state().decode_graph;
    const bool use_spill_step =
        (weights_->spill_moe != nullptr && key.step_kind != StepKind::mtp_propose);
    if (use_spill_step) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->begin_window(s);
    }
    auto finish_spill = [&]() {
        if (use_spill_step) {
            weights_->spill_moe->after_graph_launch(s);
            state_->pending_spill_settle_rows = std::max(1, static_cast<int>(key.bucket_rows));
        }
    };
    if (!graphs_enabled_ || layer_dump_cb_) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
        metric.record_off(layer_dump_cb_ ? "layer_dump" : "graphs_disabled", false);
        finish_spill();
        return;
    }
    const auto res = model::capture_or_replay(step_graphs_, key, s, [&] {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
    });
    if (res.status == model::GraphReplay::fallback) {
        metric.record_off(res.error ? res.error : "capture_fallback", true);
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
        finish_spill();
        return;
    }
    if (res.status == model::GraphReplay::captured) ++step_graph_captures_;
    model::record_graph_result(metric, res);
    finish_spill();
}

void NemochonkRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "nemochonk::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "nemochonk::set_inputs: position exceeds max_ctx");

    StepInDev& in = *state_->step_io.in_host();
    in = {};
    for (int i = 0; i < m; ++i) {
        const int32_t tok = tokens[static_cast<std::size_t>(i)];
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tok;
        in.tokens[i] = tok;
    }
    in.pos[0] = static_cast<int64_t>(position);
    in.pos[1] = static_cast<int64_t>(position);
    in.active_rows = m;
    in.active_slots = 1;
    state_->cur_pos = position;
}

const float* NemochonkRuntime::run_step(int m) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "nemochonk::run_step: invalid width");
    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    ensure_mapped_ctx(state_->cur_pos + m, s);

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
        emb.forward_host(
            c, std::span<const int32_t>(state_->last_set_tokens.data(), static_cast<std::size_t>(m)),
            nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, m, model_.hidden});
    }
    stage_step_in(s);

    const int32_t* const bt = slot0_block_table_of(*state_);
    const bool sparse = wants_sparse_dsa(state_->cur_pos + m, model_);
    StepGraphKey key{};
    key.bucket_rows = static_cast<uint8_t>(m);
    key.bucket_slots = 1;
    key.head_kind = StepHeadKind::dense_logits;
    key.step_kind = StepKind::linear_decode;
    key.flags = (bt != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
                (sparse ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0}) |
                (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0});

    run_or_replay_step(key, [&](nn::Ctx& c) {
        emit_step_body(c, key, m, state_->cur_pos, state_->step_in_dev->pos,
                       state_->step_in_dev->tokens,
                       weights_->embed_on_host ? state_->dev_embed_stage : nullptr, nullptr, 1,
                       false, false, bt, bt != nullptr ? state_->max_pages_per_slot : 0,
                       state_->dev_logits, state_->dev_y_final, 0);
    });
    return state_->dev_logits;
}

const float* NemochonkRuntime::run_step_eager(int m) {
    const bool prev = graphs_enabled_;
    graphs_enabled_ = false;
    struct Restore {
        bool& dst;
        bool val;
        ~Restore() noexcept { dst = val; }
    } guard{graphs_enabled_, prev};
    return run_step(m);
}

void NemochonkRuntime::run_greedy_step1() {
    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    ensure_mapped_ctx(state_->cur_pos + 1, s);

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
        emb.forward_host(
            c, std::span<const int32_t>(state_->last_set_tokens.data(), 1),
            nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, 1, model_.hidden});
    }
    stage_step_in(s);

    const int32_t* const bt = slot0_block_table_of(*state_);
    const bool sparse = wants_sparse_dsa(state_->cur_pos + 1, model_);
    const bool fast_greedy = state_->pruned_unembed.ready;
    StepGraphKey key{};
    key.bucket_rows = 1;
    key.bucket_slots = 1;
    key.head_kind = fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits;
    key.step_kind = StepKind::linear_decode;
    key.flags = (bt != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
                (sparse ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0}) |
                (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0});

    run_or_replay_step(key, [&](nn::Ctx& c) {
        emit_step_body(c, key, 1, state_->cur_pos, state_->step_in_dev->pos,
                       state_->step_in_dev->tokens,
                       weights_->embed_on_host ? state_->dev_embed_stage : nullptr, nullptr, 1,
                       false, false, bt, bt != nullptr ? state_->max_pages_per_slot : 0,
                       state_->dev_logits, state_->dev_y_final, 0);
    });
    if (!fast_greedy) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Sampler sampler{};
        const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                           state_->head_counters, state_->head_counter_bytes};
        sampler.argmax(c, {state_->dev_logits, 1, model_.vocab_size}, state_->dev_argmax,
                       model_.vocab_size, hws);
    }
}

const float* NemochonkRuntime::decode_logits(int32_t token, int position) {
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->cur_pos = position + 1;
    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = state_->cur_pos;
    return logits;
}

void NemochonkRuntime::copy_logits_to_host(const float* logits_dev,
                                           std::span<float> out_host) const {
    if (out_host.empty()) return;
    SEPPIA_CHECK(logits_dev != nullptr, "nemochonk::copy_logits_to_host: null logits_dev");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev, out_host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

}  // namespace seppia::models::nemochonk
