#include "models/common/dflash2/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::dflash2 {
namespace {

struct DraftView {
    const Config* cfg = nullptr;
    int ring_slots = 0;
    int valid_vocab = 0;
    int global_valid_vocab = 0;
    const int32_t* row_map_dev = nullptr;
    const int32_t* strip_map_dev = nullptr;
    int map_strips = 0;
    int max_tokens = 0;
    float min_confidence = 0.0f;
    float step_cost_ratio = 0.0f;
    float c0_ratio = 0.0f;
    nn::Embedding embed{};
    nn::LmHead lm_head{};
    nn::RmsNorm<__nv_bfloat16> final_norm{};
    nn::Linear selector_proj{};
    weights::Dense pred_codebook{};
    weights::Dense succ_codebook{};
    std::span<const LayerWeights> layers;
    DeviceParams* params = nullptr;
    BatchDeviceParams* batch_params = nullptr;
    int batch_num_slots = 0;
    int batch_block_size = 0;
    const __nv_bfloat16* embed_stage_dev = nullptr;
    const void* compact_q4_dev = nullptr;
    int compact_q4_prefix_vocab = 0;
    bool tree_mode = false;
};

struct CommitView {
    const Config* cfg = nullptr;
    int ring_slots = 0;
    nn::Linear fc{};
    nn::RmsNorm<__nv_bfloat16> hidden_norm{};
    std::span<const LayerWeights> layers;
};

bool can_fp8_a16_forward(const nn::Linear& lin, int rows) noexcept {
    if (rows <= 0 || lin.has_bias() || lin.w.format != weights::DenseFormat::fp8) return false;
    const int slice = std::min(rows, seppia::kernels::dense::k_fp8_a16_max_m);
    return seppia::kernels::dense::supports_fp8_a16(lin.w, slice);
}

void fp8_a16_forward(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                     nn::Tensor<__nv_bfloat16> y) {
    SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                 "dflash2::fp8_a16_forward: missing gpu facts/paths");
    const int max_strip = seppia::kernels::dense::k_fp8_a16_max_m;
    const int strip_m = std::min(x.rows, max_strip);
    const std::size_t ws_bytes = seppia::kernels::dense::fp8_a16_scratch_bytes(
        lin.w.rows, lin.w.cols, strip_m, *lin.facts);
    auto ws_sc = c.scope();
    auto ws = ws_bytes > 0 ? c.alloc_ws(ws_bytes) : nn::Workspace{};
    const seppia::kernels::dense::Fp8A16Workspace fws{ws.data, ws.bytes};
    if (!c.is_measuring()) {
        for (int off = 0; off < x.rows; off += max_strip) {
            const int m = std::min(max_strip, x.rows - off);
            seppia::kernels::dense::fp8_a16_bf16(
                x.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(x.cols), m, lin.w,
                y.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(y.cols), y.cols,
                fws, *lin.facts, *lin.paths, c.stream);
        }
    }
}

bool can_linear_forward_bg(const nn::Linear& lin, int rows) noexcept {
    if (rows <= 0 || lin.has_bias() || lin.w.data == nullptr) return false;
    return kernels::supports_int4_gemv(lin.w, rows) || can_fp8_a16_forward(lin, rows);
}

void linear_forward(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                    nn::Tensor<__nv_bfloat16> y) {
    if (kernels::supports_int4_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            kernels::int4_gemv_bf16(x.data, x.rows, lin.w, y.data, false, c.stream);
        }
        return;
    }
    if (can_fp8_a16_forward(lin, x.rows)) {
        fp8_a16_forward(lin, c, x, y);
        return;
    }
    if (seppia::kernels::dense::supports_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                         "dflash2::linear_forward: missing gpu facts/paths");
            seppia::kernels::dense::gemv_bf16(x.data, x.rows, lin.in_features(), lin.w, y.data,
                                              *lin.facts, *lin.paths, c.stream);
        }
        return;
    }
    lin.forward(c, x, y);
}

void linear_forward_bg(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> y) {
    if (kernels::supports_int4_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            kernels::int4_gemv_bf16(x.data, x.rows, lin.w, y.data, false, c.stream);
        }
        return;
    }
    if (can_fp8_a16_forward(lin, x.rows)) {
        fp8_a16_forward(lin, c, x, y);
        return;
    }
    linear_forward(lin, c, x, y);
}

void linear_add_to(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                   nn::Tensor<__nv_bfloat16> h) {
    if (kernels::supports_int4_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            kernels::int4_gemv_bf16(x.data, x.rows, lin.w, h.data, true, c.stream);
        }
        return;
    }
    lin.add_to(c, x, h);
}

void mlp_run(const nn::Mlp& mlp, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
             nn::Tensor<__nv_bfloat16> out, bool add_to_out) {
    const int inter = mlp.hidden_features();
    if (!mlp.is_split_gate() && mlp.act == nn::Activation::swiglu && !mlp.fc1.has_bias() &&
        kernels::supports_int4_gemv_swiglu(mlp.fc1.w, x.rows)) {
        auto scope = c.scope();
        auto act_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
        if (!c.is_measuring()) {
            kernels::int4_gemv_swiglu_bf16(x.data, x.rows, mlp.fc1.w, act_buf.data, c.stream);
        }
        if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
        else linear_forward(mlp.fc2, c, act_buf, out);
        return;
    }
    if (!mlp.is_split_gate() && mlp.act == nn::Activation::swiglu && !mlp.fc1.has_bias() &&
        seppia::kernels::dense::is_native_format(mlp.fc1.w.format) &&
        mlp.fc1.w.rows == 2 * inter && x.rows >= 1 &&
        x.rows <= seppia::kernels::dense::k_max_batch_decode_m &&
        (mlp.fc1.w.cols & 255) == 0) {
        std::optional<weights::Dense> w_gate;
        std::optional<weights::Dense> w_up;
        const bool can_fused = [&]() {
            if (c.is_measuring()) {
                return x.rows <= 2 || x.rows > seppia::kernels::dense::k_max_decode_m ||
                       ((inter + 15) / 16) <= 512;
            }
            w_gate = weights::slice_rows(mlp.fc1.w, 0, inter);
            w_up = weights::slice_rows(mlp.fc1.w, inter, inter);
            return w_gate.has_value() && w_up.has_value() &&
                   seppia::kernels::dense::supports_gemv_swiglu(*w_gate, *w_up, x.rows);
        }();
        if (can_fused) {
            auto scope = c.scope();
            auto act_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
            if (!c.is_measuring()) {
                SEPPIA_CHECK(mlp.fc1.facts != nullptr && mlp.fc1.paths != nullptr,
                             "dflash2::mlp_run: missing gpu facts/paths");
                seppia::kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, x.rows, mlp.fc1.in_features(), *w_gate, *w_up, act_buf.data,
                    *mlp.fc1.facts, *mlp.fc1.paths, c.stream);
            }
            if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
            else linear_forward(mlp.fc2, c, act_buf, out);
            return;
        }
    }
    const bool fast_fc1 = !mlp.is_split_gate() && mlp.act == nn::Activation::swiglu &&
                          (kernels::supports_int4_gemv(mlp.fc1.w, x.rows) ||
                           seppia::kernels::dense::supports_gemv(mlp.fc1.w, x.rows));
    if (fast_fc1) {
        auto scope = c.scope();
        auto act_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
        {
            auto fc1_scope = c.scope();
            auto fc1_out = c.alloc<__nv_bfloat16>(x.rows, mlp.fc1.out_features());
            linear_forward(mlp.fc1, c, x, fc1_out);
            if (!c.is_measuring()) {
                seppia::kernels::norm::swiglu(fc1_out.data, act_buf.data, x.rows, inter, c.stream);
            }
        }
        if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
        else linear_forward(mlp.fc2, c, act_buf, out);
        return;
    }
    if (add_to_out) mlp.add_to(c, x, out);
    else mlp.forward(c, x, out);
}

void run_draft_graph(const DraftView& v, nn::Ctx& c) {
    const Config& cfg = *v.cfg;
    const bool batched = (v.batch_params != nullptr);
    const int num_slots = batched ? v.batch_num_slots : 1;
    const int blk = batched ? v.batch_block_size : cfg.block_size;
    const int total_rows = num_slots * blk;
    const int hidden = cfg.hidden_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int conv_taps = cfg.conv_kernel_size;
    const int conv_group = cfg.conv_group_size;
    const int conv_proj_out = cfg.conv_proj_out();
    const int conv_side_off = conv_taps * cfg.conv_num_groups();
    const int pred_per_slot =
        batched ? (blk - 1) : ((v.max_tokens > 0) ? v.max_tokens : cfg.num_draft_tokens());
    const int num_pred = num_slots * pred_per_slot;
    const int top_k = cfg.selector_top_k;
    const int rank = cfg.selector_rank;
    const int sliding = cfg.use_sliding_window ? cfg.sliding_window : 0;

    auto residual = c.alloc<__nv_bfloat16>(total_rows, hidden);
    auto h = c.alloc<__nv_bfloat16>(total_rows, hidden);

    if (v.embed_stage_dev != nullptr) {
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(
                residual.data, v.embed_stage_dev,
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, c.stream));
            if (v.embed.has_norm()) {
                seppia::kernels::norm::rms_norm(residual.data, v.embed.norm_w, total_rows, hidden,
                                                v.embed.norm_eps, residual.data, c.stream);
            }
        }
    } else {
        const int32_t* ids_dev =
            batched ? v.batch_params->in.block_ids : (v.params ? v.params->block_ids : nullptr);
        v.embed.forward(c, ids_dev, total_rows, residual);
    }
    v.layers[0].input_norm.forward(c, residual, h);

    for (int l = 0; l < cfg.num_layers; ++l) {
        const LayerWeights& ly = v.layers[static_cast<std::size_t>(l)];

        {
            auto attn_scope = c.scope();
            auto conv_coeffs = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_rows, conv_proj_out)
                                               : nn::Tensor<__nv_bfloat16>{};
            auto h_in = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_rows, hidden) : h;
            if (conv_taps > 0) {
                linear_forward(ly.attn_conv_proj, c, h, conv_coeffs);
                if (!c.is_measuring()) {
                    kernels::grouped_conv(h.data, conv_coeffs.data, ly.attn_conv_base, h_in.data,
                                          total_rows, hidden, blk, conv_taps, conv_group,
                                          conv_proj_out, 0, false, c.stream);
                }
            }

            auto attn_out = c.alloc<__nv_bfloat16>(total_rows, q_dim);
            {
                auto qkv_scope = c.scope();
                auto q = c.alloc<__nv_bfloat16>(total_rows, q_dim);
                auto k = c.alloc<__nv_bfloat16>(total_rows, kv_dim);
                auto v_blk = c.alloc<__nv_bfloat16>(total_rows, kv_dim);
                const std::size_t attn_ws_bytes = kernels::block_attention_scratch_bytes(
                    blk, cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim, num_slots);
                auto attn_ws = (attn_ws_bytes > 0) ? c.alloc_ws(attn_ws_bytes) : nn::Workspace{};
                {
                    auto proj_scope = c.scope();
                    auto qkv = c.alloc<__nv_bfloat16>(total_rows, q_dim + 2 * kv_dim);
                    linear_forward(ly.qkv_proj, c, h_in, qkv);
                    if (!c.is_measuring()) {
                        const int64_t* prefix_ptr =
                            batched ? v.batch_params->in.prefix_lens : &v.params->prefix_len;
                        const int64_t* rope_off_ptr =
                            batched ? nullptr : &v.params->rope_pos_offset;
                        kernels::fused_qkv_norm_rope(
                            qkv.data, ly.q_norm.weight, ly.k_norm.weight, q.data, k.data,
                            v_blk.data, blk, cfg.num_attention_heads, cfg.num_kv_heads,
                            cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, prefix_ptr, 0,
                            c.stream, num_slots, rope_off_ptr);
                    }
                }
                if (!c.is_measuring()) {
                    if (batched) {
                        kernels::block_attention(
                            q.data, k.data, v_blk.data, v.batch_params->in.k_rings[l],
                            v.batch_params->in.v_rings[l], attn_out.data, num_slots, blk,
                            cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                            v.batch_params->in.prefix_lens, v.ring_slots, sliding, cfg.is_causal,
                            c.stream, static_cast<float*>(attn_ws.data), attn_ws.bytes);
                    } else {
                        kernels::block_attention(
                            q.data, k.data, v_blk.data, ly.k_ring, ly.v_ring, attn_out.data, blk,
                            cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                            &v.params->prefix_len, 0, v.ring_slots, sliding, cfg.is_causal,
                            c.stream, static_cast<float*>(attn_ws.data), attn_ws.bytes);
                    }
                }
            }

            if (conv_taps > 0) {
                auto o_out = c.alloc<__nv_bfloat16>(total_rows, hidden);
                linear_forward(ly.o_proj, c, attn_out, o_out);
                if (!c.is_measuring()) {
                    kernels::grouped_conv_add_norm(
                        o_out.data, conv_coeffs.data,
                        ly.attn_conv_base + static_cast<std::size_t>(conv_taps) * hidden,
                        ly.post_attn_norm.weight, residual.data, h.data, total_rows, hidden, blk,
                        conv_taps, conv_group, conv_proj_out, conv_side_off, cfg.rms_norm_eps,
                        c.stream);
                }
            } else {
                linear_add_to(ly.o_proj, c, attn_out, residual);
                ly.post_attn_norm.forward(c, residual, h);
            }
        }

        const __nv_bfloat16* next_norm_w =
            (l + 1 < cfg.num_layers) ? v.layers[static_cast<std::size_t>(l + 1)].input_norm.weight
                                     : v.final_norm.weight;

        {
            auto mlp_scope = c.scope();
            auto conv_coeffs = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_rows, conv_proj_out)
                                               : nn::Tensor<__nv_bfloat16>{};
            auto h_in = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_rows, hidden) : h;
            if (conv_taps > 0) {
                linear_forward(ly.mlp_conv_proj, c, h, conv_coeffs);
                if (!c.is_measuring()) {
                    kernels::grouped_conv(h.data, conv_coeffs.data, ly.mlp_conv_base, h_in.data,
                                          total_rows, hidden, blk, conv_taps, conv_group,
                                          conv_proj_out, 0, false, c.stream);
                }
            }
            if (conv_taps > 0) {
                auto mlp_out = c.alloc<__nv_bfloat16>(total_rows, hidden);
                mlp_run(ly.mlp, c, h_in, mlp_out, false);
                if (!c.is_measuring()) {
                    kernels::grouped_conv_add_norm(
                        mlp_out.data, conv_coeffs.data,
                        ly.mlp_conv_base + static_cast<std::size_t>(conv_taps) * hidden,
                        next_norm_w, residual.data, h.data, total_rows, hidden, blk, conv_taps,
                        conv_group, conv_proj_out, conv_side_off, cfg.rms_norm_eps, c.stream);
                }
            } else {
                mlp_run(ly.mlp, c, h_in, residual, true);
                if (l + 1 < cfg.num_layers) {
                    v.layers[static_cast<std::size_t>(l + 1)].input_norm.forward(c, residual, h);
                } else {
                    v.final_norm.forward(c, residual, h);
                }
            }
        }
    }
    nn::Tensor<__nv_bfloat16> pred_hidden{};
    if (batched && num_slots > 1) {
        pred_hidden = c.alloc<__nv_bfloat16>(num_pred, hidden);
        if (!c.is_measuring()) {
            kernels::gather_pred_rows_bf16(h.data, pred_hidden.data, num_slots, blk, hidden,
                                           cfg.shift_label, c.stream);
        }
    } else {
        pred_hidden = cfg.shift_label ? h.slice(0, num_pred) : h.slice(1, num_pred);
    }

    auto cand_ids = c.alloc<int32_t>(num_pred, top_k);
    auto unary_logits = c.alloc<float>(num_pred, top_k);
    {
        auto head_scope = c.scope();
        weights::Dense hw = v.lm_head.w;
        if (v.row_map_dev != nullptr) hw.row_map = v.row_map_dev;
        const float pre_cap = (cfg.softcap_mode == SoftcapMode::before_correction)
                                  ? cfg.final_logit_softcapping
                                  : 0.0f;
        const int strip_max = std::min(num_pred, 8);
        if (hw.format == weights::DenseFormat::exl3) {
            SEPPIA_CHECK(v.row_map_dev == nullptr && hw.row_map == nullptr,
                         "dflash2: EXL3 lm_head does not support token row_map");
            if (v.strip_map_dev != nullptr) {
                hw.strip_map = v.strip_map_dev;
                hw.map_strips = v.map_strips;
            }
            const int gvalid = (v.global_valid_vocab > 0) ? v.global_valid_vocab : v.valid_vocab;
            const int mask_limit = (hw.strip_map != nullptr) ? gvalid : v.valid_vocab;
            const int sms = v.lm_head.facts ? v.lm_head.facts->sms : 0;
            if (seppia::kernels::dense::exl3_supports_gemv_topk(hw, strip_max, top_k)) {
                const int n_blocks = seppia::kernels::dense::exl3_gemv_topk_blocks(hw, mask_limit);
                auto stage_vals = c.alloc<float>(num_pred, n_blocks * top_k);
                auto stage_ids = c.alloc<int32_t>(num_pred, n_blocks * top_k);
                auto exl3_ws = c.alloc_ws(seppia::kernels::dense::exl3_gemv_scratch_bytes(
                    strip_max, hw, sms, mask_limit));
                if (!c.is_measuring()) {
                    for (int m_off = 0; m_off < num_pred; m_off += 8) {
                        const int chunk = std::min(8, num_pred - m_off);
                        seppia::kernels::dense::exl3_gemv_topk(
                            pred_hidden.data +
                                static_cast<std::size_t>(m_off) * static_cast<std::size_t>(hidden),
                            chunk, hw, mask_limit, top_k,
                            stage_vals.data +
                                static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blocks) *
                                    static_cast<std::size_t>(top_k),
                            stage_ids.data +
                                static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blocks) *
                                    static_cast<std::size_t>(top_k),
                            exl3_ws.data, exl3_ws.bytes, v.lm_head.facts->sms, c.stream);
                    }
                    kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                        cfg.output_multiplier, pre_cap, cand_ids.data,
                                        unary_logits.data, c.stream, nullptr);
                }
            } else {
                weights::Dense pruned_hw = hw;
                pruned_hw.strip_map = nullptr;
                pruned_hw.map_strips = 0;
                if ((pruned_hw.exl3_flags & weights::k_exl3_flag_strips) != 0u) {
                    const int aligned = ((v.valid_vocab + 127) / 128) * 128;
                    pruned_hw.rows = std::min(pruned_hw.rows, aligned);
                }
                const auto hidden_u = static_cast<std::size_t>(hidden);
                const auto top_k_u = static_cast<std::size_t>(top_k);
                auto logits = c.alloc<float>(strip_max, pruned_hw.rows);
                auto stage_vals = c.alloc<float>(strip_max, k_topk_chunks * top_k);
                auto stage_ids = c.alloc<int32_t>(strip_max, k_topk_chunks * top_k);
                if (seppia::kernels::dense::exl3_supports_gemv(pruned_hw, strip_max)) {
                    auto exl3_ws = c.alloc_ws(
                        seppia::kernels::dense::exl3_gemv_scratch_bytes(strip_max, pruned_hw, sms));
                    if (!c.is_measuring()) {
                        for (int m_off = 0; m_off < num_pred; m_off += strip_max) {
                            const int chunk = std::min(strip_max, num_pred - m_off);
                            seppia::kernels::dense::exl3_gemv(
                                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u,
                                chunk, pruned_hw, logits.data, nullptr, exl3_ws.data, exl3_ws.bytes,
                                v.lm_head.facts->sms, c.stream);
                            kernels::topk_candidates(
                                logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                                cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                                unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u,
                                c.stream, nullptr);
                        }
                    }
                } else {
                    SEPPIA_CHECK(
                        c.is_measuring(),
                        "dflash2: EXL3 lm_head unexpectedly entered BF16 dequant fallback branch");
                    constexpr std::size_t k_dq_tile_budget = std::size_t{16} << 20;
                    const std::size_t row_b =
                        static_cast<std::size_t>(std::max(1, pruned_hw.cols)) * sizeof(uint16_t);
                    const int tile_rows = std::min(
                        pruned_hw.rows,
                        std::max(128, static_cast<int>((k_dq_tile_budget / row_b) / 128u) * 128));
                    (void)c.alloc<__nv_bfloat16>(tile_rows, pruned_hw.cols);
                    (void)c.alloc_ws(k_blas_ws_bytes);
                }
            }
        } else if (v.compact_q4_dev != nullptr && v.compact_q4_prefix_vocab > 0 &&
                   kernels::supports_q4_lm_head_topk(hw, num_pred, top_k)) {
            const int n_q4_blocks = q4_topk_blocks(v.compact_q4_prefix_vocab);
            const int n_hot_blocks = q4_hot_tail_blocks(v.valid_vocab - v.compact_q4_prefix_vocab);
            const int n_blocks = n_q4_blocks + n_hot_blocks;
            const int n_q8_blocks = hidden >> 5;
            auto q8_qs = c.alloc<int32_t>(num_pred, n_q8_blocks * 8);
            auto q8_d = c.alloc<float>(num_pred, n_q8_blocks);
            auto stage_vals = c.alloc<float>(num_pred, n_blocks * top_k);
            auto stage_ids = c.alloc<int32_t>(num_pred, n_blocks * top_k);
            if (!c.is_measuring()) {
                kernels::q4_lm_head_topk(pred_hidden.data, num_pred, hidden, v.compact_q4_dev,
                                         v.compact_q4_prefix_vocab, hw, v.valid_vocab, top_k,
                                         q8_qs.data, q8_d.data, stage_vals.data, stage_ids.data,
                                         c.stream);
                kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                    cfg.output_multiplier, pre_cap, cand_ids.data,
                                    unary_logits.data, c.stream, hw.row_map);
            }
        } else if (seppia::kernels::dense::supports_gemv_topk(hw, std::min(num_pred, 32), top_k)) {
            constexpr int k_gemv_topk_chunk_rows = 32;
            const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(v.valid_vocab);
            auto stage_vals = c.alloc<float>(num_pred, n_blocks * top_k);
            auto stage_ids = c.alloc<int32_t>(num_pred, n_blocks * top_k);
            if (!c.is_measuring()) {
                for (int m_off = 0; m_off < num_pred; m_off += k_gemv_topk_chunk_rows) {
                    const int chunk = std::min(k_gemv_topk_chunk_rows, num_pred - m_off);
                    seppia::kernels::dense::gemv_topk(
                        pred_hidden.data +
                            static_cast<std::size_t>(m_off) * static_cast<std::size_t>(hidden),
                        chunk, hidden, hw, v.valid_vocab, top_k,
                        stage_vals.data +
                            static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blocks) *
                                static_cast<std::size_t>(top_k),
                        stage_ids.data +
                            static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blocks) *
                                static_cast<std::size_t>(top_k),
                        *v.lm_head.facts, *v.lm_head.paths, c.stream);
                }
                kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                    cfg.output_multiplier, pre_cap, cand_ids.data,
                                    unary_logits.data, c.stream, hw.row_map);
            }
        } else if (kernels::supports_q6k_lm_head_topk(hw, num_pred, top_k)) {
            const int n_blocks = q6k_topk_blocks(v.valid_vocab);
            const int n_q8_blocks = hidden >> 5;
            auto q8_qs = c.alloc<int32_t>(num_pred, n_q8_blocks * 8);
            auto q8_d = c.alloc<float>(num_pred, n_q8_blocks);
            auto stage_vals = c.alloc<float>(num_pred, n_blocks * top_k);
            auto stage_ids = c.alloc<int32_t>(num_pred, n_blocks * top_k);
            if (!c.is_measuring()) {
                kernels::q6k_lm_head_topk(pred_hidden.data, num_pred, hidden, hw, v.valid_vocab,
                                          top_k, q8_qs.data, q8_d.data, stage_vals.data,
                                          stage_ids.data, c.stream);
                kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                    cfg.output_multiplier, pre_cap, cand_ids.data,
                                    unary_logits.data, c.stream, hw.row_map);
            }
        } else {
            weights::Dense pruned_hw = hw;
            if (v.valid_vocab < pruned_hw.rows) {
                pruned_hw.rows = v.valid_vocab;
            }
            const int gemv_strip = std::min(num_pred, seppia::kernels::dense::k_max_decode_m);
            const auto hidden_u = static_cast<std::size_t>(hidden);
            const auto top_k_u = static_cast<std::size_t>(top_k);
            auto logits = c.alloc<float>(gemv_strip, pruned_hw.rows);
            auto stage_vals = c.alloc<float>(gemv_strip, k_topk_chunks * top_k);
            auto stage_ids = c.alloc<int32_t>(gemv_strip, k_topk_chunks * top_k);
            if (seppia::kernels::dense::supports_gemv(pruned_hw, gemv_strip)) {
                if (!c.is_measuring()) {
                    for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
                        const int chunk = std::min(gemv_strip, num_pred - m_off);
                        seppia::kernels::dense::gemv(
                            pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u, chunk,
                            hidden, pruned_hw, logits.data, *v.lm_head.facts, *v.lm_head.paths,
                            c.stream);
                        kernels::topk_candidates(
                            logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                            cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                            cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                            unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u, c.stream,
                            hw.row_map);
                    }
                }
            } else {
                const bool need_dequant =
                    pruned_hw.format != weights::DenseFormat::bf16 || pruned_hw.row_map != nullptr;
                constexpr std::size_t k_dequant_tile_budget_bytes = std::size_t{16} << 20;
                const std::size_t bf16_row_bytes =
                    static_cast<std::size_t>(std::max(1, pruned_hw.cols)) * sizeof(uint16_t);
                const int raw_dq_rows = static_cast<int>(
                    std::max<std::size_t>(128, k_dequant_tile_budget_bytes / bf16_row_bytes));
                const int dq_strip_rows =
                    std::min(pruned_hw.rows, std::max(128, (raw_dq_rows / 128) * 128));
                const bool can_strip_dequant =
                    need_dequant && pruned_hw.rows > dq_strip_rows &&
                    (pruned_hw.row_map != nullptr ||
                     weights::slice_rows(pruned_hw, 0, dq_strip_rows, true).has_value());
                const int alloc_dq_rows = can_strip_dequant ? dq_strip_rows : pruned_hw.rows;
                auto w_dq = need_dequant ? c.alloc<__nv_bfloat16>(alloc_dq_rows, pruned_hw.cols)
                                         : nn::Tensor<__nv_bfloat16>{};
                auto bws = c.alloc_ws(k_blas_ws_bytes);
                if (!c.is_measuring()) {
                    if (!need_dequant) {
                        for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
                            const int chunk = std::min(gemv_strip, num_pred - m_off);
                            seppia::kernels::blas::bf16_gemm(
                                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u,
                                hidden, pruned_hw.data, hidden, logits.data, pruned_hw.rows, true,
                                chunk, pruned_hw.rows, hidden, bws.data, bws.bytes, c.stream,
                                v.lm_head.paths->prefill_gemm, v.lm_head.facts->sms);
                            kernels::topk_candidates(
                                logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                                cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                                unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u,
                                c.stream, hw.row_map);
                        }
                    } else if (can_strip_dequant) {
                        for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
                            const int chunk = std::min(gemv_strip, num_pred - m_off);
                            const __nv_bfloat16* x_ptr =
                                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u;
                            for (int v_off = 0; v_off < pruned_hw.rows; v_off += dq_strip_rows) {
                                const int v_chunk = std::min(dq_strip_rows, pruned_hw.rows - v_off);
                                weights::Dense sub = pruned_hw;
                                if (pruned_hw.row_map != nullptr) {
                                    sub.rows = v_chunk;
                                    sub.row_map = pruned_hw.row_map + v_off;
                                } else {
                                    const auto sliced =
                                        weights::slice_rows(pruned_hw, v_off, v_chunk);
                                    SEPPIA_CHECK(
                                        sliced.has_value(),
                                        "dflash2: failed to slice lm_head rows for dequant");
                                    sub = *sliced;
                                }
                                seppia::kernels::dense::dequant_rows(sub, w_dq.data, c.stream);
                                seppia::kernels::blas::bf16_gemm(
                                    x_ptr, hidden, w_dq.data, hidden, logits.data + v_off,
                                    pruned_hw.rows, true, chunk, v_chunk, hidden, bws.data,
                                    bws.bytes, c.stream, v.lm_head.paths->prefill_gemm,
                                    v.lm_head.facts->sms);
                            }
                            kernels::topk_candidates(
                                logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                                cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                                unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u,
                                c.stream, hw.row_map);
                        }
                    } else {
                        seppia::kernels::dense::dequant_rows(pruned_hw, w_dq.data, c.stream);
                        for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
                            const int chunk = std::min(gemv_strip, num_pred - m_off);
                            seppia::kernels::blas::bf16_gemm(
                                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u,
                                hidden, w_dq.data, hidden, logits.data, pruned_hw.rows, true,
                                chunk, pruned_hw.rows, hidden, bws.data, bws.bytes, c.stream,
                                v.lm_head.paths->prefill_gemm, v.lm_head.facts->sms);
                            kernels::topk_candidates(
                                logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                                cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                                unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u,
                                c.stream, hw.row_map);
                        }
                    }
                }
            }
        }
    }

    auto h_sel = c.alloc<__nv_bfloat16>(num_pred, rank);
    linear_forward(v.selector_proj, c, pred_hidden, h_sel);
    if (!c.is_measuring()) {
        const float post_cap = (cfg.softcap_mode == SoftcapMode::after_correction)
                                   ? cfg.final_logit_softcapping
                                   : 0.0f;
        if (batched) {
            if (v.tree_mode) {
                kernels::selector_tree_slots(cand_ids.data, unary_logits.data, h_sel.data,
                                             v.pred_codebook, v.succ_codebook, v.batch_params,
                                             num_slots, pred_per_slot, top_k, rank, post_cap,
                                             c.stream);
            } else {
                kernels::selector_walk(cand_ids.data, unary_logits.data, h_sel.data,
                                       v.pred_codebook, v.succ_codebook, v.batch_params, num_slots,
                                       pred_per_slot, top_k, rank, post_cap, c.stream);
            }
        } else if (v.tree_mode) {
            kernels::selector_tree(cand_ids.data, unary_logits.data, h_sel.data, v.pred_codebook,
                                   v.succ_codebook, v.params, num_pred, top_k, rank, post_cap,
                                   c.stream);
        } else {
            kernels::selector_walk(cand_ids.data, unary_logits.data, h_sel.data, v.pred_codebook,
                                   v.succ_codebook, &v.params->block_ids[0], 0,
                                   &v.params->temperature, 0.0f, num_pred, top_k, rank, post_cap,
                                   v.params->draft_tokens, &v.params->draft_count,
                                   v.params->draft_confidences, v.min_confidence, c.stream,
                                   &v.params->top_k, &v.params->top_p, &v.params->seed,
                                   v.params->sparse_ids, v.params->sparse_probs, v.step_cost_ratio,
                                   v.c0_ratio);
        }
    }
}

template <class FillRingsFn>
void run_commit_graph(const CommitView& v, nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                      const int64_t* start_pos_dev, int64_t start_pos,
                      const BatchCommitSegment* segments, int segment_count,
                      FillRingsFn&& fill_rings) {
    if (rows <= 0) return;
    const Config& cfg = *v.cfg;
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;

    auto ctx_hidden = c.alloc<__nv_bfloat16>(rows, hidden);
    {
        auto fc_scope = c.scope();
        auto proj = c.alloc<__nv_bfloat16>(rows, hidden);
        nn::Tensor<const __nv_bfloat16> taps_t{taps_bf16_dev, rows, tap_cols};
        linear_forward(v.fc, c, taps_t, proj);
        v.hidden_norm.forward(c, proj, ctx_hidden);
    }

    for (int l = 0; l < cfg.num_layers; ++l) {
        auto layer_scope = c.scope();
        const LayerWeights& ly = v.layers[static_cast<std::size_t>(l)];
        auto kv = c.alloc<__nv_bfloat16>(rows, 2 * kv_dim);
        linear_forward(ly.kv_proj, c, ctx_hidden, kv);
        if (!c.is_measuring()) {
            if (segments != nullptr && segment_count > 0) {
                BatchCommitRings rings{};
                rings.segment_count = segment_count;
                for (int i = 0; i < segment_count; ++i) rings.segments[i] = segments[i];
                fill_rings(l, rings);
                kernels::fused_kv_norm_rope_store(kv.data, ly.k_norm.weight, rings, rows,
                                                  cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps,
                                                  cfg.rope_theta, v.ring_slots, c.stream);
            } else {
                kernels::fused_kv_norm_rope_store(kv.data, ly.k_norm.weight, ly.k_ring, ly.v_ring,
                                                  rows, cfg.num_kv_heads, cfg.head_dim,
                                                  cfg.rms_norm_eps, cfg.rope_theta, start_pos_dev,
                                                  start_pos, v.ring_slots, c.stream);
            }
        }
    }
}

}  // namespace

std::size_t measure_draft_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                        const weights::Dense& unembed, int valid_vocab,
                                        bool with_strip_map, int map_strips, int batch_num_slots,
                                        int batch_block_size, bool with_compact_q4) {
    cfg.validate();
    const int hidden = cfg.hidden_size;
    SEPPIA_CHECK(unembed.rows > 0 && unembed.cols == hidden, "dflash2: unembed shape mismatch");
    SEPPIA_CHECK(valid_vocab >= 0, "dflash2: negative valid_vocab");
    const int clamped_vocab =
        (valid_vocab > 0 && valid_vocab < unembed.rows) ? valid_vocab : unembed.rows;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int conv_proj = cfg.conv_proj_out();

    const bool use_int4_g32_heavy =
        weight_format != weights::DenseFormat::bf16 && (hidden % 128) == 0 && (q_dim % 128) == 0 &&
        (cfg.intermediate_size % 128) == 0;
    const weights::DenseFormat heavy_fmt =
        use_int4_g32_heavy ? weights::DenseFormat::int4 : weight_format;
    const int heavy_grp = use_int4_g32_heavy ? 32 : 128;

    std::vector<LayerWeights> layers(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = layers[static_cast<std::size_t>(l)];
        ly.input_norm = {nullptr, cfg.rms_norm_eps};
        ly.post_attn_norm = {nullptr, cfg.rms_norm_eps};
        ly.q_norm = {nullptr, cfg.rms_norm_eps};
        ly.k_norm = {nullptr, cfg.rms_norm_eps};
        ly.qkv_proj = make_linear_desc(q_dim + 2 * kv_dim, hidden, weight_format, nullptr, nullptr);
        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, weight_format, nullptr, nullptr);
        ly.o_proj = make_linear_desc(hidden, q_dim, heavy_fmt, nullptr, nullptr, heavy_grp);
        ly.mlp.fc1 = make_linear_desc(2 * cfg.intermediate_size, hidden, heavy_fmt, nullptr,
                                      nullptr, heavy_grp);
        ly.mlp.fc2 = make_linear_desc(hidden, cfg.intermediate_size, heavy_fmt, nullptr, nullptr,
                                      heavy_grp);
        ly.mlp.act = nn::Activation::swiglu;
        ly.mlp.chunk_rows = k_ctx_chunk_rows;
        if (cfg.conv_kernel_size > 0) {
            ly.attn_conv_proj = make_linear_desc(conv_proj, hidden, weight_format, nullptr, nullptr);
            ly.mlp_conv_proj = make_linear_desc(conv_proj, hidden, weight_format, nullptr, nullptr);
        }
    }

    static constexpr int32_t k_sentinel_strip = 0;
    static constexpr uint8_t k_sentinel_q4 = 0;
    static BatchDeviceParams k_sentinel_batch{};
    DraftView dv{};
    dv.cfg = &cfg;
    dv.ring_slots = cfg.effective_ring_slots(cfg.block_size);
    dv.global_valid_vocab = clamped_vocab;
    dv.valid_vocab = clamped_vocab;
    if (with_strip_map && map_strips > 0) {
        dv.strip_map_dev = &k_sentinel_strip;
        dv.map_strips = map_strips;
    }
    if (with_compact_q4 && kernels::supports_compact_q4_head(unembed)) {
        dv.compact_q4_dev = &k_sentinel_q4;
        dv.compact_q4_prefix_vocab =
            (clamped_vocab > k_shortlist_hot_slots) ? (clamped_vocab - k_shortlist_hot_slots)
                                                    : clamped_vocab;
    }
    if (batch_num_slots > 0 && batch_block_size >= 2) {
        dv.batch_params = &k_sentinel_batch;
        dv.batch_num_slots = batch_num_slots;
        dv.batch_block_size = batch_block_size;
    }
    dv.embed.table = weights::Dense{nullptr, nullptr, nullptr, nullptr, cfg.vocab_size, hidden, 0,
                                    weights::DenseFormat::bf16};
    dv.lm_head.w = unembed;
    dv.lm_head.blas_workspace_bytes = k_blas_ws_bytes;
    dv.final_norm = {nullptr, cfg.rms_norm_eps};
    dv.selector_proj = make_linear_desc(cfg.selector_rank, hidden, weight_format, nullptr, nullptr);
    dv.layers = layers;

    nn::Ctx c = nn::Ctx::measure();
    run_draft_graph(dv, c);
    return c.total_bytes();
}

std::size_t measure_commit_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                         int max_chunk_rows) {
    cfg.validate();
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();

    std::vector<LayerWeights> layers(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = layers[static_cast<std::size_t>(l)];
        ly.k_norm = {nullptr, cfg.rms_norm_eps};
        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, weight_format, nullptr, nullptr);
    }

    CommitView cv{};
    cv.cfg = &cfg;
    cv.ring_slots = cfg.effective_ring_slots(cfg.block_size);
    cv.fc = make_linear_desc(hidden, cfg.num_taps() * hidden, weight_format, nullptr, nullptr);
    cv.hidden_norm = {nullptr, cfg.rms_norm_eps};
    cv.layers = layers;

    nn::Ctx c = nn::Ctx::measure();
    run_commit_graph(cv, c, nullptr, max_chunk_rows, nullptr, 0, nullptr, 0,
                     [](int, BatchCommitRings&) {});
    return c.total_bytes();
}

int DFlash2::last_tap_layer() const noexcept {
    int max_layer = -1;
    for (int l : cfg_.target_layer_ids) {
        if (l > max_layer) max_layer = l;
    }
    return max_layer;
}

bool DFlash2::supports_bg_context_proj(int rows) const noexcept {
    if (ctx_kv_proj_dev_ == nullptr || rows <= 0 || rows > ctx_kv_proj_max_rows_ || layers_.empty()) {
        return false;
    }
    return can_linear_forward_bg(fc_, rows) && can_linear_forward_bg(layers_[0].kv_proj, rows);
}

void DFlash2::note_context_preprojected(const uint16_t* taps_dev, int rows,
                                        std::span<const int16_t> row_indices) noexcept {
    preprojected_taps_dev_ = taps_dev;
    preprojected_rows_ = (taps_dev != nullptr && rows > 0) ? rows : 0;
    preprojected_row_index_count_ = 0;
    if (preprojected_rows_ > 0 && !row_indices.empty() &&
        static_cast<int>(row_indices.size()) <= k_max_block_size) {
        const int n = static_cast<int>(row_indices.size());
        bool valid = true;
        for (int i = 0; i < n; ++i) {
            const int16_t r = row_indices[static_cast<std::size_t>(i)];
            if (r < 0 || r >= preprojected_rows_) {
                valid = false;
                break;
            }
            preprojected_row_indices_[static_cast<std::size_t>(i)] = r;
        }
        if (valid) preprojected_row_index_count_ = n;
    }
}

void DFlash2::run_commit_proj(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows) const {
    if (taps_bf16_dev == nullptr || rows <= 0 || ctx_kv_proj_dev_ == nullptr ||
        rows > ctx_kv_proj_max_rows_) {
        return;
    }
    const int hidden = cfg_.hidden_size;
    const int kv_dim = cfg_.kv_dim();
    const int tap_cols = cfg_.num_taps() * hidden;
    auto ctx_hidden = c.alloc<__nv_bfloat16>(rows, hidden);
    {
        auto fc_scope = c.scope();
        auto proj = c.alloc<__nv_bfloat16>(rows, hidden);
        nn::Tensor<const __nv_bfloat16> taps_t{taps_bf16_dev, rows, tap_cols};
        linear_forward_bg(fc_, c, taps_t, proj);
        hidden_norm_.forward(c, proj, ctx_hidden);
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto layer_scope = c.scope();
        const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
        __nv_bfloat16* dst =
            ctx_kv_proj_dev_ +
            static_cast<std::size_t>(l) * static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
        nn::Tensor<__nv_bfloat16> kv_t{dst, rows, 2 * kv_dim};
        linear_forward_bg(ly.kv_proj, c, ctx_hidden, kv_t);
    }
}

void DFlash2::emit_graph_context_proj(const uint16_t* taps_dev, int rows, Stream bg_stream) {
    if (!supports_bg_context_proj(rows) || taps_dev == nullptr) return;
    nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, bg_stream);
    run_commit_proj(c, reinterpret_cast<const __nv_bfloat16*>(taps_dev), rows);
}

bool DFlash2::emit_graph_draft_step(const draft::GraphStepIo& io, Stream stream) {
    last_stream_ = stream;
    if (io.active_slots <= 1) {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        if (io.taps_bf16_dev != nullptr && io.max_rows > 0 && io.max_rows <= ctx_kv_proj_max_rows_) {
            if (io.use_preprojected_ctx && ctx_kv_proj_dev_ != nullptr &&
                io.tree_commit_dev == nullptr) {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
                    const __nv_bfloat16* kv =
                        ctx_kv_proj_dev_ + static_cast<std::size_t>(l) *
                                               static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                    kernels::fused_kv_norm_rope_store(
                        kv, ly.k_norm.weight, ly.k_ring, ly.v_ring, io.max_rows, cfg_.num_kv_heads,
                        cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta, io.commit_start_pos_dev,
                        0, ring_slots_, stream);
                }
            } else {
                run_commit(c, reinterpret_cast<const __nv_bfloat16*>(io.taps_bf16_dev), io.max_rows,
                           io.commit_start_pos_dev, 0);
            }
        }
        if (io.skip_draft) return true;
        run_draft_pass(c, active_tier_, io.tree_mode && supports_tree_mode(), 0, 0);
        return true;
    }
    if (io.skip_draft) return true;
    if (cfg_.num_layers > k_max_batch_layers) return false;
    const int exec_slots = bucket_batch_slots(io.active_slots, slot_count_);
    if (exec_slots <= 0) return false;
    const int block_tokens = batch_block_size(exec_slots, io.max_rows, cfg_.block_size);
    nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
    run_draft_pass(c, active_tier_, false, exec_slots, block_tokens);
    return true;
}

void DFlash2::run_draft_pass(nn::Ctx& c, int tier_idx, bool tree_mode, int num_slots,
                             int block_size) const {
    const ShortlistTier& st = tiers_[static_cast<std::size_t>(tier_idx)];
    const bool batched = (num_slots > 0);
    DraftView dv{};
    dv.cfg = &cfg_;
    dv.ring_slots = ring_slots_;
    dv.valid_vocab = st.vocab;
    dv.global_valid_vocab = valid_vocab_;
    dv.row_map_dev = st.row_map_dev;
    dv.strip_map_dev = st.strip_map_dev;
    dv.map_strips = st.map_strips;
    dv.max_tokens = max_tokens_;
    dv.min_confidence = batched ? 0.0f : min_confidence_;
    dv.step_cost_ratio = batched ? 0.0f : step_cost_ratio_;
    dv.c0_ratio = batched ? 0.0f : c0_ratio_;
    dv.embed = {shared_.embed, shared_.embed_norm_dev, &paths_, cfg_.rms_norm_eps};
    dv.lm_head = {shared_.unembed, &facts_, &paths_, k_blas_ws_bytes};
    dv.final_norm = final_norm_;
    dv.selector_proj = selector_proj_;
    dv.pred_codebook = pred_codebook_;
    dv.succ_codebook = succ_codebook_;
    dv.layers = layers_;
    dv.embed_stage_dev = embed_stage_dev_;
    dv.tree_mode = tree_mode;
    if (batched) {
        dv.batch_params = batch_params_dev_;
        dv.batch_num_slots = num_slots;
        dv.batch_block_size = block_size;
    } else {
        dv.params = params_dev_;
    }
    if (compact_q4_buf_.data() != nullptr && st.hot_offset > 0 &&
        st.hot_offset <= compact_q4_vocab_ && st.row_map_dev != nullptr) {
        dv.compact_q4_dev = compact_q4_buf_.data();
        dv.compact_q4_prefix_vocab = st.hot_offset;
    }
    run_draft_graph(dv, c);
    if (!c.is_measuring()) {
        SEPPIA_CHECK(c.total_bytes() <= scratch_bytes_,
                     "dflash2: draft scratch peak exceeded measured scratch_bytes_");
    }
}

void DFlash2::run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                         const int64_t* start_pos_dev, int64_t start_pos) const {
    const CommitView cv{&cfg_, ring_slots_, fc_, hidden_norm_, layers_};
    run_commit_graph(cv, c, taps_bf16_dev, rows, start_pos_dev, start_pos, nullptr, 0,
                     [](int, BatchCommitRings&) {});
}

void DFlash2::run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int total_rows,
                         const BatchCommitSegment* segments, int segment_count) const {
    const CommitView cv{&cfg_, ring_slots_, fc_, hidden_norm_, layers_};
    run_commit_graph(cv, c, taps_bf16_dev, total_rows, nullptr, 0, segments, segment_count,
                     [this, segments, segment_count](int layer, BatchCommitRings& rings) {
                         for (int i = 0; i < segment_count; ++i) {
                             rings.k_rings[i] = slot_layer_k_ring(segments[i].slot_id, layer);
                             rings.v_rings[i] = slot_layer_v_ring(segments[i].slot_id, layer);
                         }
                     });
}


void DFlash2::ensure_graph(Stream stream) {
    if (graph_ready_) return;
    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    const std::size_t stage_bytes = static_cast<std::size_t>(stage_rows) *
                                    static_cast<std::size_t>(cfg_.num_taps()) *
                                    static_cast<std::size_t>(cfg_.hidden_size) *
                                    sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemsetAsync(commit_taps_stage_dev_, 0, stage_bytes, stream));
    kernels::set_advance_params(params_dev_, 0, nullptr, cfg_.mask_token_id, cfg_.block_size, 0, 0,
                                0.0f, stream);
    for (int r = 1; r <= cfg_.block_size; ++r) {
        nn::Ctx warm = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_commit(warm, commit_taps_stage_dev_, r, &params_dev_->commit_start_pos, 0);
    }
    for (int t = 0; t < num_tiers_; ++t) {
        nn::Ctx warm = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_draft_pass(warm, t);
    }
    cuda::sync_setup(stream);

    for (int r = 1; r <= cfg_.block_size; ++r) {
        commit_graphs_[static_cast<std::size_t>(r - 1)].capture(stream, [this, stream, r]() {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_commit(c, commit_taps_stage_dev_, r, &params_dev_->commit_start_pos, 0);
        });
        commit_graphs_[static_cast<std::size_t>(r - 1)].instantiate(stream);
    }
    for (int t = 0; t < num_tiers_; ++t) {
        draft_graphs_[static_cast<std::size_t>(t)].capture(stream, [this, stream, t]() {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_draft_pass(c, t, false);
        });
        draft_graphs_[static_cast<std::size_t>(t)].instantiate(stream);
    }
    if (supports_tree_mode()) ensure_tree_graph(stream);
    CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
    CUDA_CHECK(cudaMemsetAsync(params_dev_, 0, sizeof(DeviceParams), stream));
    CUDA_CHECK(cudaMemsetAsync(batch_params_dev_, 0, sizeof(BatchDeviceParams), stream));
    cuda::sync_setup(stream);
    graph_ready_ = true;
}

void DFlash2::ensure_tree_graph(Stream stream) {
    if (tree_graph_ready_ || !supports_tree_mode()) return;
    for (int t = 0; t < num_tiers_; ++t) {
        draft_tree_graphs_[static_cast<std::size_t>(t)].capture(stream, [this, stream, t]() {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_draft_pass(c, t, true);
        });
        draft_tree_graphs_[static_cast<std::size_t>(t)].instantiate(stream);
    }
    tree_graph_ready_ = true;
}


}  // namespace seppia::dflash2
