#include "nn/mla.h"

#include "core/check.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "nn/linear.h"
#include "nn/nn_internal.h"
#include "nn/norm.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {
namespace {

kernels::rope::Params to_rope_params(const kernels::attn::mla::RopeSpec& r, int head_dim) noexcept {
    return kernels::rope::Params{
        .theta = r.theta,
        .head_dim = head_dim,
        .rotary_dim = r.rotary_dim,
        .scale = r.scale,
        .yarn_attn_scale = r.yarn_attn_scale,
        .yarn_beta_fast = r.yarn_beta_fast,
        .yarn_beta_slow = r.yarn_beta_slow,
        .orig_max_pos = r.orig_max_pos,
    };
}

}  // namespace

void DualLatentAttention::forward(Ctx& c, Tensor<const __nv_bfloat16> x, int pos_base,
                                  const std::int32_t* pos_dev, DualLatentCacheView& cache,
                                  Tensor<__nv_bfloat16> out,
                                  const std::int32_t* external_selected_indices,
                                  std::int32_t* out_selected_indices, bool update_cache) const {
    if (x.rows <= 0) return;
    if (x.cols != hidden || out.rows != x.rows || out.cols != hidden) {
        throw std::invalid_argument("DualLatentAttention::forward: shape mismatch");
    }

    const int tokens = x.rows;
    auto tmp = c.scope();
    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);

    auto q_low = c.alloc<__nv_bfloat16>(tokens, q_lora_rank);
    auto q_buf = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    auto o_attn = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    auto o_grouped = c.alloc<__nv_bfloat16>(tokens, o_groups * o_lora_rank);

    Tensor<__nv_bfloat16> kv_lat{};
    Tensor<__nv_bfloat16> comp_lat{};
    Tensor<__nv_bfloat16> idx_k_unrot{};
    if (update_cache) {
        kv_lat = c.alloc<__nv_bfloat16>(tokens, head_dim);
        if (is_kv_source) {
            comp_lat = c.alloc<__nv_bfloat16>(tokens, head_dim);
            idx_k_unrot = c.alloc<__nv_bfloat16>(tokens, indexer_head_dim);
        }
    }

    const bool run_indexer =
        is_index_source && external_selected_indices == nullptr &&
        (c.is_measuring() ||
         (cache.indexer_k != nullptr &&
          (cache.compress_len > 0 || cache.compress_len_dev != nullptr)));
    Tensor<std::int32_t> local_sel{};
    std::int32_t* sel_dst = out_selected_indices;
    Tensor<__nv_bfloat16> iq_buf{};
    Tensor<float> iw_buf{};
    Tensor<float> score_scratch{};
    if (run_indexer) {
        if (sel_dst == nullptr) {
            local_sel = c.alloc<std::int32_t>(tokens, indexer_topk);
            sel_dst = local_sel.data;
        }
        iq_buf = c.alloc<__nv_bfloat16>(tokens, indexer_heads * indexer_head_dim);
        iw_buf = c.alloc<float>(tokens, indexer_heads);
        if (c.is_measuring() || cache.compress_len > indexer_topk ||
            cache.compress_len_dev != nullptr) {
            const int cap_len = std::max(cache.compress_len, indexer_topk);
            score_scratch = c.alloc<float>(tokens, cap_len);
        }
    }

    Linear lin_qa{.w = wq_a, .facts = &f, .paths = &p, .blas_workspace_bytes = blas_workspace_bytes};
    Linear lin_qb{.w = wq_b, .facts = &f, .paths = &p, .blas_workspace_bytes = blas_workspace_bytes};
    Linear lin_ob{.w = wo_b, .facts = &f, .paths = &p, .blas_workspace_bytes = blas_workspace_bytes};
    lin_qa.forward(c, x, q_low);
    if (!c.is_measuring() && q_norm_w != nullptr) {
        RmsNorm<__nv_bfloat16, float>{q_norm_w, rms_eps}.forward(c, q_low, q_low);
    }
    lin_qb.forward(c, q_low, q_buf);

    if (update_cache && wkv_a.data != nullptr) {
        Linear lin_kv{.w = wkv_a, .facts = &f, .paths = &p, .blas_workspace_bytes = blas_workspace_bytes};
        lin_kv.forward(c, x, kv_lat);
        if (!c.is_measuring() && kv_norm_w != nullptr) {
            RmsNorm<__nv_bfloat16, float>{kv_norm_w, rms_eps}.forward(c, kv_lat, kv_lat);
        }
    }

    if (update_cache && is_kv_source && kv_lat.data != nullptr &&
        (c.is_measuring() || cache.compressed_kv != nullptr)) {
        const int ratio = std::max(1, cache.compress_ratio);
        const int prev_comp = cache.compress_len;
        const int new_comp = (pos_base + tokens) / ratio - pos_base / ratio;
        if (!c.is_measuring()) {
            kernels::attn::mla::compress_pool(kv_lat.data, tokens, ratio, compress_gate_w,
                                              compress_norm_w, rms_eps, cache.compress_state,
                                              comp_lat.data, nullptr, c.stream);
            if (new_comp > 0) {
                if (indexer_wk.data != nullptr && cache.indexer_k != nullptr) {
                    Linear lin_ik{.w = indexer_wk,
                                  .facts = &f,
                                  .paths = &p,
                                  .blas_workspace_bytes = blas_workspace_bytes};
                    lin_ik.forward(c, comp_lat.slice(0, new_comp), idx_k_unrot.slice(0, new_comp));
                    if (indexer_k_norm_w != nullptr) {
                        kernels::norm::layer_norm(idx_k_unrot.data, indexer_k_norm_w,
                                                  indexer_k_norm_b, new_comp, indexer_head_dim,
                                                  rms_eps, idx_k_unrot.data, c.stream);
                    }
                    kernels::attn::sparse_indexer::PackKArgs pargs{};
                    pargs.k_unrot_bf16 = idx_k_unrot.data;
                    pargs.count = new_comp;
                    pargs.dst_offset = prev_comp;
                    pargs.compress_ratio = ratio;
                    pargs.cache_out = cache.indexer_k;
                    pargs.block_table = cache.block_table;
                    pargs.page_tokens = cache.page_tokens;
                    pargs.rope = rope;
                    pargs.kv_format = cache.kv_format;
                    kernels::attn::sparse_indexer::pack_k_mxfp4(pargs, c.stream);
                }

                kernels::rope::Args comp_r{};
                comp_r.q = comp_lat.data;
                comp_r.tokens = new_comp;
                comp_r.q_heads = 1;
                comp_r.q_row_stride = head_dim;
                comp_r.pos_offset = static_cast<std::int64_t>(prev_comp) * ratio;
                comp_r.pos_stride = ratio;
                comp_r.rope_offset = head_dim - rope_dim;
                comp_r.inverse = false;
                comp_r.params = to_rope_params(rope, head_dim);
                kernels::rope::apply_interleaved(comp_r, c.stream);

                if (cache.kv_format == kernels::attn::mla::LatentKvFormat::fp16) {
                    kernels::attn::mla::pack_compressed_fp16(
                        comp_lat.data, new_comp, prev_comp, cache.compressed_kv, cache.block_table,
                        cache.page_tokens, c.stream);
                } else {
                    kernels::attn::mla::pack_compressed_fp4(
                        comp_lat.data, new_comp, prev_comp, cache.compressed_kv, cache.block_table,
                        cache.page_tokens, c.stream);
                }
                cache.compress_len = prev_comp + new_comp;
            }
        } else if (indexer_wk.data != nullptr) {
            Linear lin_ik{.w = indexer_wk,
                          .facts = &f,
                          .paths = &p,
                          .blas_workspace_bytes = blas_workspace_bytes};
            lin_ik.forward(c, comp_lat, idx_k_unrot);
        }
    }

    if (run_indexer && indexer_wq.data != nullptr && indexer_w_proj.data != nullptr) {
        Linear lin_iq{.w = indexer_wq, .facts = &f, .paths = &p, .blas_workspace_bytes = blas_workspace_bytes};
        lin_iq.forward(c, q_low, iq_buf);
        auto iw_ws = c.alloc_ws(blas_workspace_bytes);
        if (!c.is_measuring()) {
            if (indexer_w_proj.format == weights::DenseFormat::bf16) {
                kernels::blas::bf16_gemm(x.data, hidden, indexer_w_proj.data, hidden, iw_buf.data,
                                         indexer_heads, true, tokens, indexer_heads, hidden,
                                         iw_ws.data, iw_ws.bytes, c.stream, p.prefill_gemm, f.sms);
            } else {
                kernels::dense::gemv(x.data, tokens, hidden, indexer_w_proj, iw_buf.data, f, p,
                                     c.stream);
            }
        }
    }

    if (!c.is_measuring()) {
        const kernels::rope::Params rp = to_rope_params(rope, head_dim);
        kernels::rope::Args rargs{};
        rargs.q = q_buf.data;
        rargs.k = (update_cache && kv_lat.data != nullptr) ? kv_lat.data : nullptr;
        rargs.tokens = tokens;
        rargs.q_heads = q_heads;
        rargs.kv_heads = (rargs.k != nullptr) ? 1 : 0;
        rargs.q_row_stride = q_heads * head_dim;
        rargs.k_row_stride = head_dim;
        rargs.pos_offset = pos_base;
        rargs.rope_offset = head_dim - rope_dim;
        rargs.inverse = false;
        rargs.params = rp;
        kernels::rope::apply_interleaved(rargs, c.stream);

        if (update_cache && kv_lat.data != nullptr && cache.window_ring != nullptr) {
            if (cache.kv_format == kernels::attn::mla::LatentKvFormat::fp16) {
                kernels::attn::mla::pack_window_fp16(kv_lat.data, tokens, pos_base,
                                                     cache.ring_slots, cache.window_ring, c.stream,
                                                     pos_dev);
            } else {
                kernels::attn::mla::pack_window_fp8(kv_lat.data, tokens, pos_base,
                                                    cache.ring_slots, cache.window_ring, c.stream,
                                                    pos_dev);
            }
        }

        const std::int32_t* active_sel = external_selected_indices;
        if (run_indexer) {
            kernels::rope::Args iargs{};
            iargs.q = iq_buf.data;
            iargs.tokens = tokens;
            iargs.q_heads = indexer_heads;
            iargs.q_row_stride = indexer_heads * indexer_head_dim;
            iargs.pos_offset = pos_base;
            iargs.rope_offset = indexer_head_dim - rope_dim;
            iargs.inverse = false;
            iargs.params = to_rope_params(rope, indexer_head_dim);
            kernels::rope::apply_interleaved(iargs, c.stream);

            kernels::attn::sparse_indexer::SelectArgs sargs{};
            sargs.iq_bf16 = iq_buf.data;
            sargs.iw_f32 = iw_buf.data;
            sargs.ik_cache = cache.indexer_k;
            sargs.block_table = cache.block_table;
            sargs.scratch_scores = score_scratch.data;
            sargs.out_indices = sel_dst;
            sargs.tokens = tokens;
            sargs.heads = indexer_heads;
            sargs.head_dim = indexer_head_dim;
            sargs.compress_len = cache.compress_len;
            sargs.compress_len_dev = (pos_dev != nullptr) ? cache.compress_len_dev : nullptr;
            sargs.pos_base = pos_base;
            sargs.pos_dev = pos_dev;
            sargs.compress_ratio = cache.compress_ratio;
            sargs.top_k = indexer_topk;
            sargs.page_tokens = cache.page_tokens;
            sargs.candidate_block_size = candidate_block_size;
            sargs.candidate_topk_blocks = candidate_topk_blocks;
            sargs.scratch_stride = score_scratch.cols;
            sargs.kv_format = cache.kv_format;
            sargs.mode = (cache.compress_len > 16384)
                             ? kernels::attn::sparse_indexer::IndexMode::level2
                             : ((cache.compress_len > indexer_topk)
                                    ? kernels::attn::sparse_indexer::IndexMode::level1
                                    : kernels::attn::sparse_indexer::IndexMode::full);
            kernels::attn::sparse_indexer::score_and_select(sargs, c.stream);
            active_sel = sel_dst;
        }

        kernels::attn::mla::DualBranchArgs dargs{};
        dargs.q_bf16 = q_buf.data;
        dargs.window_cache = cache.window_ring;
        dargs.compressed_cache = cache.compressed_kv;
        dargs.selected_indices = active_sel;
        dargs.block_table = cache.block_table;
        dargs.attn_sink = attn_sink;
        dargs.out_bf16 = o_attn.data;
        dargs.batch = tokens;
        dargs.q_heads = q_heads;
        dargs.head_dim = head_dim;
        dargs.rope_dim = rope_dim;
        dargs.window_size = window_size;
        dargs.ring_slots = cache.ring_slots;
        dargs.max_selected = indexer_topk;
        dargs.page_tokens = cache.page_tokens;
        dargs.compress_ratio = cache.compress_ratio;
        dargs.pos_base = pos_base;
        dargs.pos_dev = pos_dev;
        dargs.compress_len = cache.compress_len;
        dargs.compress_len_dev = (pos_dev != nullptr) ? cache.compress_len_dev : nullptr;
        dargs.is_bidirectional_block = is_bidirectional_block;
        dargs.apply_inverse_rope = true;
        dargs.rope = rope;
        dargs.kv_format = cache.kv_format;
        if (tokens == 1) {
            kernels::attn::mla::dual_branch_decode(dargs, c.stream);
        } else {
            kernels::attn::mla::dual_branch_prefill(dargs, c.stream);
        }

        kernels::dense::GroupedProjArgs gargs{};
        gargs.x_bf16 = o_attn.data;
        gargs.out_bf16 = o_grouped.data;
        gargs.weight = wo_a.data;
        gargs.scales = wo_a.scales;
        gargs.tokens = tokens;
        gargs.groups = o_groups;
        gargs.group_out = o_lora_rank;
        gargs.group_in = (q_heads * head_dim) / o_groups;
        gargs.format = wo_a.format;
        gargs.global_scale = wo_a.global_scale;
        kernels::dense::grouped_proj(gargs, c.stream);
    }

    lin_ob.forward(c, o_grouped, out);
}

}  // namespace seppia::nn
