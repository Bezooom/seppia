#include "models/nemochonk/internal.h"

#include "core/bump.h"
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
#include "models/common/weight_helpers.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/state.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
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
                                     int bucket_slots, int slot_id) {
    auto sc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const kernels_nc::GdpShape gshape = make_gdp_shape(model_, arch);
    const int ch = gshape.channels();
    const int out_dim = gshape.out_dim();
    const auto gi = static_cast<std::size_t>(lw.gdp_index);

    std::array<__nv_bfloat16*, 6> sl{};
    lw.gdp.in_proj.forward(c, x, facts(), paths(), sl, 3);
    const __nv_bfloat16* const qkv_raw = sl[0];
    const __nv_bfloat16* const z = sl[3];
    const __nv_bfloat16* const a = sl[4];
    const __nv_bfloat16* const b = sl[5];

    auto qkv_conv = c.alloc<__nv_bfloat16>(rows, ch);
    auto gdp_out = c.alloc<__nv_bfloat16>(rows, out_dim);
    auto gated = c.alloc<__nv_bfloat16>(rows, out_dim);

    if (!c.is_measuring()) {
        const int bank = state_->pending_gdp.cur_bank & 1;
        const auto bi = static_cast<std::size_t>(bank);
        const int64_t conv_off = static_cast<int64_t>(slot_id) * state_->gdp_conv_slot_stride;
        const int64_t rec_off = static_cast<int64_t>(slot_id) * state_->gdp_rec_slot_stride;

        if (is_prefill) {
            float* const cstate = state_->gdp_conv[bi][gi] + conv_off;
            float* const rstate = state_->gdp_rec[gi] + rec_off;
            kernels::gdn::conv1d_silu(qkv_raw, lw.gdp.conv_w, cstate, cstate, qkv_conv.data, rows,
                                      ch, gshape.conv_k, c.stream);
            kernels_nc::gdp_prefill_wy(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                       rstate, gdp_out.data, rows, gshape, c.stream);
        } else if (slots_dev != nullptr) {
            if (defer_gdp) {
                __nv_bfloat16* const qkv_st = state_->gdp_qkv_stash[bi][gi];
                __nv_bfloat16* const cin_st = state_->gdp_conv_in_stash[bi][gi];
                kernels::gdn::conv1d_silu_deferred_slots(
                    qkv_raw, ch, lw.gdp.conv_w, state_->gdp_conv[bi][gi],
                    state_->gdp_conv_slot_stride, qkv_st, cin_st, slots_dev, bucket_slots, ch,
                    gshape.conv_k, c.stream);
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->gdp_a_stash[bi][gi], a,
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(gshape.heads) *
                        sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->gdp_b_stash[bi][gi], b,
                    static_cast<std::size_t>(rows) *
                        static_cast<std::size_t>(gshape.num_updates * gshape.heads) *
                        sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, c.stream));
                kernels_nc::gdp_decode_slots(qkv_st, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                             state_->gdp_rec[gi], state_->gdp_rec_slot_stride,
                                             slots_dev, bucket_slots, gdp_out.data, gshape, false,
                                             c.stream);
            } else {
                kernels::gdn::conv1d_silu_slots(qkv_raw, ch, lw.gdp.conv_w,
                                                state_->gdp_conv[bi][gi],
                                                state_->gdp_conv_slot_stride, qkv_conv.data,
                                                slots_dev, bucket_slots, ch, gshape.conv_k,
                                                c.stream);
                kernels_nc::gdp_decode_slots(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                             state_->gdp_rec[gi], state_->gdp_rec_slot_stride,
                                             slots_dev, bucket_slots, gdp_out.data, gshape, true,
                                             c.stream);
            }
        } else {
            float* const cstate = state_->gdp_conv[bi][gi] + conv_off;
            float* const rstate = state_->gdp_rec[gi] + rec_off;
            if (defer_gdp) {
                __nv_bfloat16* const qkv_st = state_->gdp_qkv_stash[bi][gi];
                __nv_bfloat16* const cin_st = state_->gdp_conv_in_stash[bi][gi];
                kernels::gdn::conv1d_silu_deferred(qkv_raw, ch, lw.gdp.conv_w, cstate, qkv_st,
                                                   cin_st, rows, ch, gshape.conv_k, nullptr,
                                                   c.stream);
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->gdp_a_stash[bi][gi], a,
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(gshape.heads) *
                        sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->gdp_b_stash[bi][gi], b,
                    static_cast<std::size_t>(rows) *
                        static_cast<std::size_t>(gshape.num_updates * gshape.heads) *
                        sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, c.stream));
                kernels_nc::gdp_decode(qkv_st, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias, rstate,
                                       gdp_out.data, rows, gshape, false, nullptr, c.stream);
            } else {
                kernels::gdn::conv1d_silu(qkv_raw, lw.gdp.conv_w, cstate, cstate, qkv_conv.data,
                                          rows, ch, gshape.conv_k, c.stream);
                kernels_nc::gdp_decode(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                       rstate, gdp_out.data, rows, gshape, true, nullptr, c.stream);
            }
        }

        kernels_nc::gdp_mamba2_norm_gate(gdp_out.data, z, lw.gdp.o_norm, gated.data, rows,
                                         gshape.heads, gshape.v_dim, gshape.rms_eps, c.stream);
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
                                     int slot_id) {
    auto sc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const auto fi = static_cast<std::size_t>(lw.dsa_index);
    const kernels::attn::GqaShape gshape = make_gqa_shape(model_);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(model_.head_dim));
    const float idx_score_scale =
        1.0f / std::sqrt(static_cast<float>(model_.indexer_head_dim) *
                         static_cast<float>(model_.indexer_q_heads));

    std::array<__nv_bfloat16*, 5> sl{};
    lw.dsa.in_proj.forward(c, x, facts(), paths(), sl, 0);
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

void NemochonkRuntime::run_latent_moe_block(nn::Ctx& c, const LayerWeights& lw,
                                            nn::Tensor<const __nv_bfloat16> x_shared,
                                            nn::Tensor<const __nv_bfloat16> x_routed,
                                            nn::Tensor<__nv_bfloat16> shared_out,
                                            nn::Tensor<__nv_bfloat16> routed_out, int rows,
                                            bool is_prefill) {
    auto sc = c.scope();
    const ArchConfig& arch = weights_->arch;

    nn::Mlp shared_mlp{
        .fc1 = nn::Linear{lw.moe.shared_w1, nullptr, &facts(), &paths()},
        .up = {},
        .fc2 = nn::Linear{lw.moe.shared_w2, nullptr, &facts(), &paths()},
        .act = nn::Activation::squared_relu_tanh,
        .chunk_rows = 4096,
        .act_clamp = arch.act_clamp,
    };
    shared_mlp.forward(c, x_shared, shared_out);

    auto x_lat = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
    nn::Linear{lw.moe.latent_down, nullptr, &facts(), &paths()}.forward(c, x_routed, x_lat);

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
        .experts = lw.moe.experts,
        .router_w = nullptr,
        .router_bias = lw.moe.router_bias,
        .facts = &facts(),
        .paths = &paths(),
        .shape = mshape,
        .blas_workspace_bytes = kernels::blas::k_default_workspace_bytes,
        .lora = nullptr,
        .router_score = model_.router_score,
        .routed_scaling_factor = model_.routed_scaling_factor,
        .router_bias_alt = nullptr,
    };

    auto lat_out_bf16 = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
    const bool use_decode_path = !is_prefill && rows <= k_max_decode_m && !lw.moe.cache.active();

    if (use_decode_path) {
        auto idx = c.alloc<int32_t>(rows, model_.top_k);
        auto wts = c.alloc<float>(rows, model_.top_k);
        auto lat_out_f32 = c.alloc<float>(rows, arch.moe_latent_dim);
        if (!c.is_measuring()) {
            const kernels::dense::Workspace rws{
                state_->router_scratch, state_->router_scratch_bytes,
                state_->router_counters, state_->router_counter_bytes};
            kernels::dense::Router rargs{
                .x_bf16 = x_routed.data,
                .m = rows,
                .w_bf16 = lw.moe.router_w,
                .bias = lw.moe.router_bias,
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
        }
        moe.decode(c, x_lat, idx.data, wts.data, nullptr, nullptr, lat_out_f32.data, nullptr,
                   nullptr, mws);
        if (!c.is_measuring()) {
            kernels::norm::f32_to_bf16(lat_out_f32.data, lat_out_bf16.data, lat_out_bf16.numel(),
                                       c.stream);
        }
    } else {
        auto router_logits = c.alloc<float>(rows, model_.experts);
        {
            auto bsc = c.scope();
            auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
            if (!c.is_measuring()) {
                kernels::blas::bf16_gemm(x_routed.data, model_.hidden, lw.moe.router_w,
                                         model_.hidden, router_logits.data, model_.experts, true,
                                         rows, model_.experts, model_.hidden, blas_ws.data,
                                         blas_ws.bytes, c.stream, paths().prefill_gemm,
                                         facts().sms);
            }
        }
        const kernels::moe::cache::Table* cache_ptr =
            lw.moe.cache.active() ? &lw.moe.cache : nullptr;
        moe.prefill(c, x_lat, router_logits.data, lat_out_bf16, mws, cache_ptr,
                    model_.router_score);
    }

    auto lat_norm = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
    nn::RmsNorm<__nv_bfloat16, float>{lw.moe.routed_norm, model_.rms_norm_eps}.forward(
        c, lat_out_bf16, lat_norm);
    nn::Linear{lw.moe.latent_up, nullptr, &facts(), &paths()}.forward(c, lat_norm, routed_out);
}

void NemochonkRuntime::emit_step_body(nn::Ctx& c, const StepGraphKey& key, int rows, int pos0,
                                      const int64_t* pos_dev, const int32_t* tok_dev,
                                      const __nv_bfloat16* embed_override,
                                      const kernels::SlotInput* slots_dev, int bucket_slots,
                                      bool is_prefill, bool defer_gdp, const int32_t* block_table,
                                      int max_pages, float* logits_out, __nv_bfloat16* y_final_out,
                                      int slot_id) {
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

    const int n_blocks = static_cast<int>(weights_->layers.size());
    for (int b = 0; b < n_blocks; ++b) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(b)];
        const bool pre_moe_shortcut = (lw.ffn == FfnKind::moe && arch.shortcut_moe_pos1);

        if (!c.is_measuring()) {
            kernels_nc::wide_res_read_norm(streams.data, lw.hc_attn.read, lw.attn_norm,
                                           x_mixer.data, rows, dim, model_.rms_norm_eps, c.stream);
            if (pre_moe_shortcut) {
                kernels_nc::wide_res_read_norm(streams.data, lw.hc_moe_read, lw.ffn_pre_exp_norm,
                                               x_moe_pre.data, rows, dim, model_.rms_norm_eps,
                                               c.stream);
            }
        }

        if (lw.mixer == MixerKind::gdp) {
            run_gdp_block(c, lw, x_mixer, mixer_out, rows, is_prefill, defer_gdp, slots_dev,
                          bucket_slots, slot_id);
        } else {
            run_dsa_block(c, lw, x_mixer, mixer_out, rows, pos0, pos_dev, is_prefill, sparse_dsa,
                          block_table, max_pages, slots_dev, bucket_slots, slot_id);
        }

        if (!c.is_measuring()) {
            maybe_dump(b, "mixer_out", mixer_out.data, mixer_out.numel() * sizeof(uint16_t), false,
                       c.stream);
            kernels_nc::wide_res_write_mix(streams.data, lw.hc_attn.mix, lw.hc_attn.write,
                                           mixer_out.data, nullptr, rows, dim, c.stream);
        }

        if (lw.ffn == FfnKind::dense) {
            if (!c.is_measuring()) {
                kernels_nc::wide_res_read_norm(streams.data, lw.hc_ffn.read, lw.ffn_norm,
                                               x_ffn.data, rows, dim, model_.rms_norm_eps,
                                               c.stream);
            }
            nn::Mlp dense_mlp{
                .fc1 = nn::Linear{lw.dense_ffn.w1, nullptr, &facts(), &paths()},
                .up = {},
                .fc2 = nn::Linear{lw.dense_ffn.w2, nullptr, &facts(), &paths()},
                .act = nn::Activation::squared_relu_tanh,
                .chunk_rows = 4096,
                .act_clamp = arch.act_clamp,
            };
            dense_mlp.forward(c, x_ffn, ffn_out);
            const edit::Visit mlp_edit = edit_plan_.mlp_at(b);
            const float* steer_f32 = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
            if (!c.is_measuring()) {
                maybe_dump(b, "ffn_out", ffn_out.data, ffn_out.numel() * sizeof(uint16_t), false,
                           c.stream);
                kernels_nc::wide_res_write_mix(streams.data, lw.hc_ffn.mix, lw.hc_ffn.write,
                                               ffn_out.data, nullptr, rows, dim, c.stream,
                                               steer_f32);
            }
        } else if (lw.ffn == FfnKind::moe) {
            if (!c.is_measuring()) {
                kernels_nc::wide_res_read_norm(streams.data, lw.hc_ffn.read, lw.ffn_norm,
                                               x_ffn.data, rows, dim, model_.rms_norm_eps,
                                               c.stream);
            }
            nn::Tensor<const __nv_bfloat16> x_routed = pre_moe_shortcut ? x_moe_pre : x_ffn;
            run_latent_moe_block(c, lw, x_ffn, x_routed, ffn_out, moe_routed_out, rows, is_prefill);
            const edit::Visit mlp_edit = edit_plan_.mlp_at(b);
            const float* steer_f32 = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
            if (!c.is_measuring()) {
                maybe_dump(b, "moe_shared_out", ffn_out.data, ffn_out.numel() * sizeof(uint16_t),
                           false, c.stream);
                maybe_dump(b, "moe_routed_out", moe_routed_out.data,
                           moe_routed_out.numel() * sizeof(uint16_t), false, c.stream);
                kernels_nc::wide_res_write_mix(streams.data, lw.hc_ffn.mix, lw.hc_ffn.write,
                                               ffn_out.data, moe_routed_out.data, rows, dim,
                                               c.stream, steer_f32);
            }
        }
        if (!c.is_measuring()) {
            maybe_dump(b, "streams", streams.data, streams.numel() * sizeof(float), true, c.stream);
        }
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

    nn::Tensor<__nv_bfloat16> y_final =
        y_final_out != nullptr ? nn::Tensor<__nv_bfloat16>{y_final_out, rows, dim}
                               : c.alloc<__nv_bfloat16>(rows, dim);
    if (!c.is_measuring()) {
        kernels_nc::wide_res_read_norm(streams.data, weights_->hc_head_read, weights_->output_norm,
                                       y_final.data, rows, dim, model_.rms_norm_eps, c.stream);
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
        rows <= kernels::head::pruned::k_max_batch_rows && softcap <= 0.0f) {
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
    const std::array<int, 3> probe_rows{1, k_max_decode_m,
                                        std::min(k_max_step_rows, std::max(k_max_decode_m, state_->max_slots))};
    for (int r : probe_rows) {
        for (bool sp : {false, true}) {
            StepGraphKey key{};
            key.bucket_rows = static_cast<uint8_t>(r);
            key.bucket_slots = static_cast<uint8_t>(std::min(r, state_->max_slots));
            key.head_kind = StepHeadKind::dense_logits;
            key.step_kind = r > k_max_decode_m ? StepKind::batch_decode : StepKind::linear_decode;
            key.flags = sp ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0};
            nn::Ctx m = nn::Ctx::measure();
            emit_step_body(m, key, r, 0, nullptr, nullptr, nullptr,
                           r > k_max_decode_m ? state_->dev_batch_slots : nullptr,
                           static_cast<int>(key.bucket_slots), false, false, nullptr, 0,
                           state_->dev_logits, state_->dev_y_final, 0);
            peak = std::max(peak, m.total_bytes());
        }
    }
    const std::size_t alloc_bytes = std::max<std::size_t>(peak, 4096);
    if (state_->decode_scratch.capacity_bytes() < alloc_bytes) {
        state_->decode_scratch = cuda::Arena(alloc_bytes);
    }
}

void NemochonkRuntime::ensure_prefill_scratch(int chunk_tokens) {
    if (chunk_tokens <= state_->prefill_chunk_cap && state_->prefill_scratch.data() != nullptr &&
        state_->prefill_io_arena.data() != nullptr) {
        return;
    }
    const int target = std::max(chunk_tokens, 64);
    StepGraphKey key{};
    key.bucket_rows = 0;
    key.head_kind = StepHeadKind::prefill_last;
    key.flags = k_step_sparse_dsa;
    nn::Ctx m = nn::Ctx::measure();
    emit_step_body(m, key, target, 0, nullptr, nullptr, nullptr, nullptr, 1, true, false, nullptr, 0,
                   state_->dev_logits, nullptr, 0);
    const std::size_t need = std::max<std::size_t>(m.total_bytes(), 4096);
    if (state_->prefill_scratch.capacity_bytes() < need) {
        state_->prefill_scratch = cuda::Arena(need);
    }
    const std::size_t row_bytes = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    Bump pb;
    const std::size_t tok_off =
        model::bump_offset(pb, static_cast<std::size_t>(target) * sizeof(int32_t));
    const std::size_t emb_off =
        model::bump_offset(pb, static_cast<std::size_t>(target) * row_bytes);
    const std::size_t y_off = model::bump_offset(pb, static_cast<std::size_t>(target) * row_bytes);
    const std::size_t brk_off = model::bump_offset(pb, row_bytes);
    const std::size_t end_off = model::bump_offset(pb, row_bytes);
    const std::size_t st_off = model::bump_offset(pb, 2u * sizeof(int32_t));
    if (state_->prefill_io_arena.capacity_bytes() < pb.offset) {
        state_->prefill_io_arena = cuda::Arena(pb.offset);
    }
    auto* base = static_cast<std::byte*>(state_->prefill_io_arena.data());
    state_->prefill_tok_dev = reinterpret_cast<int32_t*>(base + tok_off);
    state_->prefill_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + emb_off);
    state_->prefill_y_dev = reinterpret_cast<__nv_bfloat16*>(base + y_off);
    state_->vision_break_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + brk_off);
    state_->vision_end_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + end_off);
    state_->vision_special_tok_dev = reinterpret_cast<int32_t*>(base + st_off);
    state_->prefill_chunk_cap = target;
}

void NemochonkRuntime::run_or_replay_step(const StepGraphKey& key,
                                          const std::function<void(nn::Ctx&)>& emit) {
    Stream s = stream_.get();
    if (!graphs_enabled_ || layer_dump_cb_) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
        perf::state().decode_graph.record_off(
            layer_dump_cb_ ? "layer_dump" : "graphs_disabled", false);
        return;
    }
    const auto res = model::capture_or_replay(step_graphs_, key, s, [&] {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
    });
    if (res.status == model::GraphReplay::fallback) {
        perf::state().decode_graph.record_off(res.error ? res.error : "capture_fallback", true);
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
        return;
    }
    model::record_graph_result(perf::state().decode_graph, res);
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
    in.cur_gdp_bank = state_->pending_gdp.cur_bank;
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

PrefillResult NemochonkRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    PrefillResult out{};
    const int n_tok = static_cast<int>(req.tokens.size());
    if (n_tok <= 0) return out;

    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "nemochonk::prefill: invalid slot_id");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + n_tok <= state_->max_ctx,
                 "nemochonk::prefill: prompt exceeds max_ctx_tokens");

    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    ensure_mapped_ctx(req.start_pos + n_tok, s);

    if (!req.page_ids.empty()) {
        set_slot_pages(slot_id, req.page_ids);
    }
    const int32_t* const block_table =
        (state_->batch_pool_initialized && !state_->host_slot_pages[static_cast<std::size_t>(slot_id)].empty())
            ? (state_->dev_block_tables +
               static_cast<int64_t>(slot_id) * state_->max_pages_per_slot)
            : nullptr;
    const int max_pages = block_table != nullptr ? state_->max_pages_per_slot : 0;

    const int chunk_cap = std::max(64, cfg_.profile.prefill_chunk_tokens);
    ensure_prefill_scratch(std::min(n_tok, chunk_cap));

    std::vector<EncodedVisionImage> enc_imgs;
    if (!req.images.empty()) {
        SEPPIA_CHECK(vision_ != nullptr,
                     "nemochonk::prefill: image supplied but vision encoder is not loaded");
        enc_imgs.reserve(req.images.size());
        for (const PromptImage& img : req.images) {
            SEPPIA_CHECK(img.rgb != nullptr && !img.rgb->empty(),
                         "nemochonk::prefill: empty image payload");
            enc_imgs.push_back(vision_->encode(img.rgb->data(), img.height_px, img.width_px));
        }
        state_->host_special_ids_pinned[0] = weights_->arch.vision.image_break_id;
        state_->host_special_ids_pinned[1] = weights_->arch.vision.image_end_id;
        CUDA_CHECK(cudaMemcpyAsync(state_->vision_special_tok_dev, state_->host_special_ids_pinned,
                                   2u * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
        if (weights_->embed_on_host) {
            emb.forward_host(
                c, std::span<const int32_t>(state_->host_special_ids_pinned, 1),
                nn::Tensor<__nv_bfloat16>{state_->vision_break_emb_dev, 1, model_.hidden});
            emb.forward_host(
                c, std::span<const int32_t>(state_->host_special_ids_pinned + 1, 1),
                nn::Tensor<__nv_bfloat16>{state_->vision_end_emb_dev, 1, model_.hidden});
        } else {
            emb.forward(c, state_->vision_special_tok_dev, 1,
                        nn::Tensor<__nv_bfloat16>{state_->vision_break_emb_dev, 1, model_.hidden});
            emb.forward(c, state_->vision_special_tok_dev + 1, 1,
                        nn::Tensor<__nv_bfloat16>{state_->vision_end_emb_dev, 1, model_.hidden});
        }
    }

    const bool capture_mtp_h = (drafter != nullptr && drafter->has_taps()) || req.record_taps;
    int32_t* const chunk_tok_dev = state_->prefill_tok_dev;
    __nv_bfloat16* const chunk_emb_dev = state_->prefill_emb_dev;
    __nv_bfloat16* const chunk_y_dev = state_->prefill_y_dev;

    float* const slot_logits_dst =
        (slot_id > 0 && state_->dev_batch_logits != nullptr)
            ? (state_->dev_batch_logits +
               static_cast<int64_t>(slot_id) * static_cast<int64_t>(model_.vocab_size))
            : state_->dev_logits;

    int done = 0;
    while (done < n_tok) {
        if (req.cancel.is_requested()) {
            out.cancelled = true;
            out.processed_tokens = done;
            return out;
        }
        const int cur = std::min(chunk_cap, n_tok - done);
        const int pos0 = req.start_pos + done;
        const bool is_last = (done + cur == n_tok);

        const std::span<const int32_t> chunk_host =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(cur));
        const __nv_bfloat16* emb_override = nullptr;

        if (!req.images.empty() || weights_->embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(state_->prefill_scratch.data(),
                                       state_->prefill_scratch.capacity_bytes(), s);
            nn::Tensor<__nv_bfloat16> emb_t{chunk_emb_dev, cur, model_.hidden};
            if (weights_->embed_on_host) {
                embed_tokens_to_bf16(ec, nullptr, chunk_host, cur, emb_t);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(chunk_tok_dev, chunk_host.data(),
                                           static_cast<std::size_t>(cur) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
                embed_tokens_to_bf16(ec, chunk_tok_dev, {}, cur, emb_t);
            }
            for (std::size_t ii = 0; ii < req.images.size(); ++ii) {
                const PromptImage& pi = req.images[ii];
                const EncodedVisionImage& ev = enc_imgs[ii];
                const int img_begin = pi.token_pos;
                const int img_end = pi.token_pos + ev.total_tokens;
                const int ov_begin = std::max(pos0, img_begin);
                const int ov_end = std::min(pos0 + cur, img_end);
                if (ov_begin < ov_end) {
                    kernels_nc::pixtral_scatter_image_tokens(
                        emb_t.data, ev.patch_embeddings.data(), state_->vision_break_emb_dev,
                        state_->vision_end_emb_dev, ov_begin - pos0, ov_begin - img_begin,
                        ov_end - ov_begin, ev.merged_h, ev.merged_w, model_.hidden, s);
                }
            }
            emb_override = emb_t.data;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(chunk_tok_dev, chunk_host.data(),
                                       static_cast<std::size_t>(cur) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
        }

        StepGraphKey key{};
        key.head_kind = (is_last && req.wants_logits) ? StepHeadKind::prefill_last
                                                      : StepHeadKind::none;
        key.flags =
            (block_table != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
            (wants_sparse_dsa(pos0 + cur, model_) ? static_cast<uint16_t>(k_step_sparse_dsa)
                                                  : uint16_t{0}) |
            (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0});

        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                   state_->prefill_scratch.capacity_bytes(), s);
        emit_step_body(pc, key, cur, pos0, nullptr, chunk_tok_dev, emb_override, nullptr, 1, true,
                       false, block_table, max_pages,
                       (is_last && req.wants_logits) ? slot_logits_dst : nullptr,
                       capture_mtp_h ? chunk_y_dev : nullptr, slot_id);

        if (capture_mtp_h) {
            const auto* y_u16 = reinterpret_cast<const uint16_t*>(chunk_y_dev);
            if (drafter != nullptr) {
                if (slot_id == 0) {
                    drafter->note_prompt(chunk_host, y_u16, pos0, s);
                } else {
                    drafter->observe_slot(slot_id, pos0, chunk_host, y_u16, s);
                }
            }
            const std::size_t row_bytes =
                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
            const __nv_bfloat16* last_h =
                chunk_y_dev +
                static_cast<std::size_t>(cur - 1) * static_cast<std::size_t>(model_.hidden);
            CUDA_CHECK(cudaMemcpyAsync(
                state_->prev_chunk_last_h +
                    static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(model_.hidden),
                last_h, row_bytes, cudaMemcpyDeviceToDevice, s));
            state_->prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] = pos0 + cur - 1;
            if (is_last) {
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_y_final, last_h, row_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        } else if (drafter != nullptr) {
            if (slot_id == 0) {
                drafter->note_prompt(chunk_host, nullptr, pos0, s);
            } else {
                drafter->observe_slot(slot_id, pos0, chunk_host, nullptr, s);
            }
        }

        done += cur;
        state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + done;
        if (slot_id == 0) state_->cur_pos = req.start_pos + done;
    }

    out.processed_tokens = done;
    out.last_logits_dev = req.wants_logits ? slot_logits_dst : nullptr;
    return out;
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
