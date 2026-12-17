#include "models/common/dflash2.h"

#include "seppia/vram.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/uploader.h"
#include "core/check.h"
#include "core/convert.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/common/spec_helpers.h"
#include "models/common/suffix.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::dflash2 {
namespace {

constexpr std::size_t k_blas_ws_bytes = std::size_t{4} << 20;
constexpr float k_default_step_cost_ratio = 0.095f;
constexpr float k_default_c0_ratio = 0.80f;
constexpr int k_min_selector_top_k = 16;
constexpr int k_suffix_t1_min_len = 8;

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

nn::Linear make_linear_desc(int rows, int cols, weights::DenseFormat fmt, const gpu::Facts* facts,
                            const gpu::Paths* paths, int int4_group_elems = 128) noexcept {
    nn::Linear lin{};
    const int group_elems = (fmt == weights::DenseFormat::int4) ? int4_group_elems : 0;
    lin.w = weights::Dense{nullptr, nullptr, nullptr, nullptr, rows, cols, group_elems, fmt};
    lin.facts = facts;
    lin.paths = paths;
    lin.chunk_rows = k_ctx_chunk_rows;
    lin.blas_workspace_bytes = k_blas_ws_bytes;
    return lin;
}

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

weights::Dense slice_dense_rows(const weights::Dense& src, int row_begin, int row_count) {
    SEPPIA_CHECK(row_begin >= 0 && row_count > 0 && row_begin + row_count <= src.rows,
                 "dflash2: dense row slice out of range");
    weights::Dense out = src;
    out.rows = row_count;
    if (src.format == weights::DenseFormat::bf16) {
        if (src.data != nullptr) {
            const auto* base = static_cast<const std::byte*>(src.data);
            out.data = base + static_cast<std::size_t>(row_begin) *
                                  static_cast<std::size_t>(src.cols) * sizeof(uint16_t);
        }
        out.scales = nullptr;
    } else if (src.format == weights::DenseFormat::int8 ||
               src.format == weights::DenseFormat::fp8) {
        if (src.data != nullptr) {
            const auto* base = static_cast<const std::byte*>(src.data);
            out.data = base + static_cast<std::size_t>(row_begin) *
                                  static_cast<std::size_t>(src.cols);
        }
        if (src.scales != nullptr) {
            const auto* sc = static_cast<const float*>(src.scales);
            out.scales = sc + row_begin;
        }
    } else if (src.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK((src.group_elems == 128 || src.group_elems == 32) &&
                         (src.cols % 128) == 0 && src.zeros == nullptr,
                     "dflash2: int4 row slice requires symmetric group-32 or group-128 weights");
        if (src.data != nullptr) {
            const auto* base = static_cast<const std::byte*>(src.data);
            out.data = base + static_cast<std::size_t>(row_begin) *
                                  (static_cast<std::size_t>(src.cols) / 2u);
        }
        if (src.scales != nullptr) {
            const auto* sc = static_cast<const uint16_t*>(src.scales);
            out.scales = sc + static_cast<std::size_t>(row_begin) *
                                  (static_cast<std::size_t>(src.cols) /
                                   static_cast<std::size_t>(src.group_elems));
        }
        out.zeros = nullptr;
        out.group_elems = src.group_elems;
    } else {
        throw std::invalid_argument("dflash2: unsupported weight format for row slice");
    }
    return out;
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
        const bool can_fused = [&]() {
            if (c.is_measuring()) {
                return x.rows <= 2 || x.rows > seppia::kernels::dense::k_max_decode_m ||
                       ((inter + 15) / 16) <= 512;
            }
            const weights::Dense w_gate = slice_dense_rows(mlp.fc1.w, 0, inter);
            const weights::Dense w_up = slice_dense_rows(mlp.fc1.w, inter, inter);
            return seppia::kernels::dense::supports_gemv_swiglu(w_gate, w_up, x.rows);
        }();
        if (can_fused) {
            auto scope = c.scope();
            auto act_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
            if (!c.is_measuring()) {
                SEPPIA_CHECK(mlp.fc1.facts != nullptr && mlp.fc1.paths != nullptr,
                             "dflash2::mlp_run: missing gpu facts/paths");
                const weights::Dense w_gate = slice_dense_rows(mlp.fc1.w, 0, inter);
                const weights::Dense w_up = slice_dense_rows(mlp.fc1.w, inter, inter);
                seppia::kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, x.rows, mlp.fc1.in_features(), w_gate, w_up, act_buf.data,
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
                auto logits = c.alloc<float>(num_pred, pruned_hw.rows);
                auto stage_vals = c.alloc<float>(num_pred, k_topk_chunks * top_k);
                auto stage_ids = c.alloc<int32_t>(num_pred, k_topk_chunks * top_k);
                if (seppia::kernels::dense::exl3_supports_gemv(pruned_hw, strip_max)) {
                    auto exl3_ws = c.alloc_ws(
                        seppia::kernels::dense::exl3_gemv_scratch_bytes(strip_max, pruned_hw, sms));
                    if (!c.is_measuring()) {
                        for (int m_off = 0; m_off < num_pred; m_off += 8) {
                            const int chunk = std::min(8, num_pred - m_off);
                            seppia::kernels::dense::exl3_gemv(
                                pred_hidden.data +
                                    static_cast<std::size_t>(m_off) * static_cast<std::size_t>(hidden),
                                chunk, pruned_hw,
                                logits.data +
                                    static_cast<std::size_t>(m_off) *
                                        static_cast<std::size_t>(pruned_hw.rows),
                                nullptr, exl3_ws.data, exl3_ws.bytes, v.lm_head.facts->sms, c.stream);
                        }
                    }
                } else {
                    SEPPIA_CHECK(
                        c.is_measuring(),
                        "dflash2: EXL3 lm_head unexpectedly entered BF16 dequant fallback branch");
                    (void)c.alloc<__nv_bfloat16>(pruned_hw.rows, pruned_hw.cols);
                    (void)c.alloc_ws(k_blas_ws_bytes);
                }
                if (!c.is_measuring()) {
                    kernels::topk_candidates(logits.data, num_pred, v.valid_vocab, logits.cols,
                                             top_k, cfg.output_multiplier, pre_cap, stage_vals.data,
                                             stage_ids.data, cand_ids.data, unary_logits.data,
                                             c.stream, nullptr);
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
            auto logits = c.alloc<float>(num_pred, pruned_hw.rows);
            auto stage_vals = c.alloc<float>(num_pred, k_topk_chunks * top_k);
            auto stage_ids = c.alloc<int32_t>(num_pred, k_topk_chunks * top_k);
            if (seppia::kernels::dense::supports_gemv(pruned_hw, num_pred)) {
                if (!c.is_measuring()) {
                    seppia::kernels::dense::gemv(pred_hidden.data, num_pred, hidden, pruned_hw,
                                                 logits.data, *v.lm_head.facts, *v.lm_head.paths,
                                                 c.stream);
                }
            } else {
                const bool need_dequant =
                    pruned_hw.format != weights::DenseFormat::bf16 || pruned_hw.row_map != nullptr;
                auto w_dq = need_dequant ? c.alloc<__nv_bfloat16>(pruned_hw.rows, pruned_hw.cols)
                                         : nn::Tensor<__nv_bfloat16>{};
                auto bws = c.alloc_ws(k_blas_ws_bytes);
                if (!c.is_measuring()) {
                    const void* w_bf16 = pruned_hw.data;
                    if (need_dequant) {
                        seppia::kernels::dense::dequant_rows(pruned_hw, w_dq.data, c.stream);
                        w_bf16 = w_dq.data;
                    }
                    seppia::kernels::blas::bf16_gemm(
                        pred_hidden.data, hidden, w_bf16, hidden, logits.data, pruned_hw.rows, true,
                        num_pred, pruned_hw.rows, hidden, bws.data, bws.bytes, c.stream,
                        v.lm_head.paths->prefill_gemm, v.lm_head.facts->sms);
                }
            }
            if (!c.is_measuring()) {
                kernels::topk_candidates(logits.data, num_pred, v.valid_vocab, logits.cols, top_k,
                                         cfg.output_multiplier, pre_cap, stage_vals.data,
                                         stage_ids.data, cand_ids.data, unary_logits.data,
                                         c.stream, hw.row_map);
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

safetensors::Entry require_tensor(const safetensors::Bundle& bundle, std::string_view name) {
    if (auto e = bundle.find(name)) return e;
    const std::string prefixed = std::string("model.") + std::string(name);
    if (auto e = bundle.find(prefixed)) return e;
    if (name == "fc.weight") {
        if (auto e = bundle.find("encoder.fc.weight")) return e;
    } else if (name == "hidden_norm.weight") {
        if (auto e = bundle.find("encoder.output_norm_enc.weight")) return e;
    }
    throw std::runtime_error("dflash2: missing required tensor " + std::string(name));
}

void check_shape(const safetensors::TensorInfo& info, std::initializer_list<int64_t> want) {
    SEPPIA_CHECK(info.shape.size() == want.size(),
                 "dflash2: tensor rank mismatch for " + info.name);
    std::size_t idx = 0;
    for (int64_t d : want) {
        SEPPIA_CHECK(info.shape[idx] == d, "dflash2: tensor shape mismatch for " + info.name);
        ++idx;
    }
}

void upload_tensor_as_bf16(const safetensors::Entry& e, void* dst_dev, cuda::Uploader& uploader,
                           Stream stream) {
    const weights::Storage st = e->require_storage();
    if (st == weights::Storage::bf16) {
        const cuda::UploadSlice slice{
            e.file->mapped_file(),
            e->file_offset,
            e->bytes,
            dst_dev,
            nullptr,
        };
        uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
        return;
    }
    const std::vector<float> vals = e.file->read_f32(e->name);
    std::vector<uint16_t> bf16(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) bf16[i] = f32_to_bf16(vals[i]);
    const cuda::UploadSlice slice{
        nullptr,
        0,
        bf16.size() * sizeof(uint16_t),
        dst_dev,
        reinterpret_cast<const std::byte*>(bf16.data()),
    };
    uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
}

struct DenseSliceBytes {
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
};

DenseSliceBytes dense_slice_bytes(int rows, int cols, weights::DenseFormat fmt,
                                  int int4_group_elems = 128) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "dflash2: invalid dense matrix dimensions");
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t c = static_cast<std::size_t>(cols);
    if (fmt == weights::DenseFormat::bf16) {
        return {r * c * sizeof(uint16_t), 0};
    }
    if (fmt == weights::DenseFormat::int8 || fmt == weights::DenseFormat::fp8) {
        return {r * c, r * sizeof(float)};
    }
    if (fmt == weights::DenseFormat::int4) {
        SEPPIA_CHECK((cols % 128) == 0 && (int4_group_elems == 128 || int4_group_elems == 32),
                     "dflash2: int4 weights require cols % 128 == 0 and group 32 or 128");
        return {r * (c / 2u),
                r * (c / static_cast<std::size_t>(int4_group_elems)) * sizeof(uint16_t)};
    }
    throw std::invalid_argument("dflash2: only bf16, int8, and int4 weights supported");
}

void quantize_dense_bf16(const void* bf16_dev, int rows, int cols, weights::DenseFormat fmt,
                         int int4_group_elems, void* q_dst, void* s_dst, Stream stream) {
    if (fmt == weights::DenseFormat::int4) {
        const auto* src = static_cast<const __nv_bfloat16*>(bf16_dev);
        if (int4_group_elems == 32) {
            kernels::quantize_int4_g32(src, rows, cols, static_cast<uint32_t*>(q_dst),
                                       static_cast<uint16_t*>(s_dst), stream);
        } else {
            kernels::quantize_int4_g128(src, rows, cols, static_cast<uint32_t*>(q_dst),
                                        static_cast<uint16_t*>(s_dst), stream);
        }
        return;
    }
    if (fmt == weights::DenseFormat::fp8) {
        seppia::kernels::dense::quantize_fp8_rows(bf16_dev, rows, cols, q_dst,
                                                  static_cast<float*>(s_dst), stream);
        return;
    }
    SEPPIA_CHECK(fmt == weights::DenseFormat::int8,
                 "dflash2: only int8, fp8, and int4 quantization supported");
    seppia::kernels::dense::quantize_int8_rows(bf16_dev, rows, cols, static_cast<uint8_t*>(q_dst),
                                               static_cast<float*>(s_dst), stream);
}

void read_f32_as_bf16_into(const safetensors::Entry& e, uint16_t* dst, std::size_t expect_elems) {
    const std::vector<float> vals = e.file->read_f32(e->name);
    SEPPIA_CHECK(vals.size() == expect_elems, "dflash2: float element count mismatch");
    for (std::size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16(vals[i]);
}

weights::Dense load_stacked_dense(std::span<const safetensors::Entry> entries,
                                  std::span<const int> row_counts, int cols,
                                  weights::DenseFormat fmt, cuda::Heap& heap,
                                  cuda::DeviceBuffer& stage, cuda::Uploader& uploader,
                                  Stream stream, int int4_group_elems = 128) {
    int total_rows = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        check_shape(*entries[i].tensor, {row_counts[i], cols});
        total_rows += row_counts[i];
    }
    const DenseSliceBytes slice = dense_slice_bytes(total_rows, cols, fmt, int4_group_elems);
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    void* bf16_dst =
        (fmt == weights::DenseFormat::bf16) ? heap.alloc(slice.data_bytes, 256) : stage.data();
    SEPPIA_CHECK(fmt == weights::DenseFormat::bf16 || stage.bytes() >= bf16_bytes,
                 "dflash2: staging buffer too small for stacked matrix");

    std::size_t off_bytes = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::size_t part_bytes = static_cast<std::size_t>(row_counts[i]) *
                                       static_cast<std::size_t>(cols) * sizeof(uint16_t);
        upload_tensor_as_bf16(entries[i], static_cast<std::byte*>(bf16_dst) + off_bytes, uploader,
                              stream);
        off_bytes += part_bytes;
    }

    if (fmt == weights::DenseFormat::bf16) {
        return weights::Dense{bf16_dst, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt};
    }
    void* q_dst = heap.alloc(slice.data_bytes, 256);
    void* s_dst = heap.alloc(slice.scale_bytes, 256);
    quantize_dense_bf16(stage.data(), total_rows, cols, fmt, int4_group_elems, q_dst, s_dst,
                        stream);
    const int group_elems = (fmt == weights::DenseFormat::int4) ? int4_group_elems : 0;
    return weights::Dense{q_dst, s_dst, nullptr, nullptr, total_rows, cols, group_elems, fmt};
}

weights::Dense load_dense_matrix(const safetensors::Entry& e, int rows, int cols,
                                 weights::DenseFormat fmt, cuda::Heap& heap,
                                 cuda::DeviceBuffer& stage, cuda::Uploader& uploader,
                                 Stream stream, int int4_group_elems = 128) {
    const safetensors::Entry entries[1] = {e};
    const int row_counts[1] = {rows};
    return load_stacked_dense(entries, row_counts, cols, fmt, heap, stage, uploader, stream,
                              int4_group_elems);
}

std::size_t estimate_non_codebook_vram_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                             std::size_t kv_ring_bytes,
                                             std::size_t scratch_bytes) {
    auto mat_bytes = [](int rows, int cols, weights::DenseFormat fmt, int group_elems = 128) {
        const DenseSliceBytes s = dense_slice_bytes(rows, cols, fmt, group_elems);
        return math::align_up(s.data_bytes, 256) + math::align_up(s.scale_bytes, 256);
    };
    const int hidden = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;
    const bool use_int4_g32_heavy =
        weight_format != weights::DenseFormat::bf16 && (hidden % 128) == 0 && (q_dim % 128) == 0 &&
        (inter % 128) == 0;
    const weights::DenseFormat heavy_fmt =
        use_int4_g32_heavy ? weights::DenseFormat::int4 : weight_format;
    const int heavy_grp = use_int4_g32_heavy ? 32 : 128;

    std::size_t total = 2u * kv_ring_bytes + scratch_bytes;
    total += mat_bytes(hidden, tap_cols, weight_format);
    total += mat_bytes(cfg.selector_rank, hidden, weight_format);
    std::size_t per_layer = mat_bytes(q_dim + 2 * kv_dim, hidden, weight_format);
    per_layer += mat_bytes(hidden, q_dim, heavy_fmt, heavy_grp);
    per_layer += mat_bytes(2 * inter, hidden, heavy_fmt, heavy_grp);
    per_layer += mat_bytes(hidden, inter, heavy_fmt, heavy_grp);
    if (cfg.conv_kernel_size > 0) {
        per_layer += 2u * mat_bytes(cfg.conv_proj_out(), hidden, weight_format);
    }
    total += static_cast<std::size_t>(cfg.num_layers) * per_layer;
    return total;
}

std::size_t codebook_quant_stage_bytes(int rows, int cols, weights::DenseFormat fmt) {
    constexpr std::size_t k_align_bytes = 256;
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    const DenseSliceBytes s = dense_slice_bytes(rows, cols, fmt);
    return math::align_up(bf16_bytes, k_align_bytes) +
           math::align_up(s.data_bytes, k_align_bytes) +
           math::align_up(s.scale_bytes, k_align_bytes);
}

weights::Dense load_codebook_to_host(const safetensors::Entry& e, int rows, int cols,
                                     weights::DenseFormat fmt, std::byte* host_data_dst,
                                     std::byte* host_scale_dst, void* dev_data_dst,
                                     void* dev_scale_dst, cuda::DeviceBuffer& stage,
                                     cuda::Uploader& uploader, Stream stream) {
    check_shape(*e.tensor, {rows, cols});
    const weights::Storage st = e->require_storage();
    const bool is_bf16_storage = (st == weights::Storage::bf16);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t row_bf16_bytes = static_cast<std::size_t>(cols) * sizeof(uint16_t);
    const std::size_t total_bf16_bytes = static_cast<std::size_t>(rows) * row_bf16_bytes;
    if (is_bf16_storage) {
        SEPPIA_CHECK(e->bytes == total_bf16_bytes, "dflash2: codebook byte size mismatch");
    }

    if (fmt == weights::DenseFormat::bf16) {
        if (is_bf16_storage) {
            uploader.read_host(host_data_dst, e.file->mapped_file(), e->file_offset,
                               total_bf16_bytes);
        } else {
            read_f32_as_bf16_into(e, reinterpret_cast<uint16_t*>(host_data_dst), elems);
        }
        return weights::Dense{dev_data_dst, nullptr, nullptr, nullptr, rows, cols, 0, fmt};
    }

    constexpr std::size_t k_align_bytes = 256;
    constexpr int k_max_chunk_rows = 16384;
    const DenseSliceBytes row_slice = dense_slice_bytes(1, cols, fmt);
    const std::size_t per_row_bytes = row_bf16_bytes + row_slice.data_bytes + row_slice.scale_bytes;
    const std::size_t max_rows = static_cast<std::size_t>(std::min(rows, k_max_chunk_rows));
    std::size_t fit_rows = 0;
    if (codebook_quant_stage_bytes(static_cast<int>(max_rows), cols, fmt) <= stage.bytes()) {
        fit_rows = max_rows;
    } else {
        const std::size_t max_pad = 3u * (k_align_bytes - 1u);
        fit_rows = stage.bytes() > max_pad ? ((stage.bytes() - max_pad) / per_row_bytes) : 0;
        if (fit_rows == 0 && codebook_quant_stage_bytes(1, cols, fmt) <= stage.bytes()) {
            fit_rows = 1;
        }
    }
    const int chunk_rows = static_cast<int>(std::min(max_rows, fit_rows));
    SEPPIA_CHECK(chunk_rows > 0 &&
                     codebook_quant_stage_bytes(chunk_rows, cols, fmt) <= stage.bytes(),
                 "dflash2: staging buffer too small for host codebook chunk");

    std::vector<uint16_t> converted_bf16;
    if (!is_bf16_storage) {
        converted_bf16.resize(elems);
        read_f32_as_bf16_into(e, converted_bf16.data(), elems);
    }

    auto* stage_base = static_cast<std::byte*>(stage.data());
    for (int row_off = 0; row_off < rows; row_off += chunk_rows) {
        const int n = std::min(chunk_rows, rows - row_off);
        const std::size_t bf16_bytes = static_cast<std::size_t>(n) * row_bf16_bytes;
        const std::size_t q_bytes = static_cast<std::size_t>(n) * row_slice.data_bytes;
        const std::size_t s_bytes = static_cast<std::size_t>(n) * row_slice.scale_bytes;

        void* chunk_bf16 = stage_base;
        void* chunk_q = stage_base + math::align_up(bf16_bytes, k_align_bytes);
        void* chunk_s = static_cast<std::byte*>(chunk_q) + math::align_up(q_bytes, k_align_bytes);

        const cuda::UploadSlice slice =
            is_bf16_storage
                ? cuda::UploadSlice{e.file->mapped_file(),
                                    e->file_offset +
                                        static_cast<uint64_t>(row_off) * row_bf16_bytes,
                                    bf16_bytes, chunk_bf16, nullptr}
                : cuda::UploadSlice{nullptr, 0, bf16_bytes, chunk_bf16,
                                    reinterpret_cast<const std::byte*>(converted_bf16.data()) +
                                        static_cast<std::size_t>(row_off) * row_bf16_bytes};
        uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
        quantize_dense_bf16(chunk_bf16, n, cols, fmt, 128, chunk_q, chunk_s, stream);

        CUDA_CHECK(cudaMemcpyAsync(
            host_data_dst + static_cast<std::size_t>(row_off) * row_slice.data_bytes, chunk_q,
            q_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            host_scale_dst + static_cast<std::size_t>(row_off) * row_slice.scale_bytes, chunk_s,
            s_bytes, cudaMemcpyDeviceToHost, stream));
        cuda::sync_setup(stream);
    }

    const int group_elems = (fmt == weights::DenseFormat::int4) ? 128 : 0;
    return weights::Dense{dev_data_dst, dev_scale_dst, nullptr, nullptr, rows, cols, group_elems,
                          fmt};
}

const __nv_bfloat16* load_bf16_tensor(const safetensors::Entry& e,
                                      std::initializer_list<int64_t> want, cuda::Heap& heap,
                                      cuda::Uploader& uploader, Stream stream) {
    check_shape(*e.tensor, want);
    std::size_t elems = 1;
    for (int64_t d : want) elems *= static_cast<std::size_t>(d);
    void* dst = heap.alloc(elems * sizeof(uint16_t), 256);
    upload_tensor_as_bf16(e, dst, uploader, stream);
    return static_cast<const __nv_bfloat16*>(dst);
}

std::filesystem::path resolve_dflash2_path(const draft::Settings& settings,
                                           const std::filesystem::path& model_path) {
    if (settings.weights_path.has_value()) {
        if (auto dir = resolve_checkpoint_dir(*settings.weights_path)) return *dir;
        throw std::runtime_error("dflash2: invalid checkpoint path " +
                                 settings.weights_path->string());
    }
    if (auto discovered = discover_checkpoint(model_path)) return *discovered;
    if (is_dflash2_checkpoint(model_path)) {
        if (auto dir = resolve_checkpoint_dir(model_path)) return *dir;
    }
    throw std::runtime_error(
        "dflash2: no DFlash2 checkpoint found; pass --drafter-path <dflash2-dir>");
}

class HybridDFlash2 final : public models::SuffixHybridMixin<DFlash2> {
  public:
    HybridDFlash2(const draft::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                  const std::filesystem::path& model_path,
                  const draft::SharedWeights& shared_weights, int max_ctx_tokens, Stream stream)
        : SuffixHybridMixin("seppia.draft.hybrid_dflash2.v1", settings, max_ctx_tokens,
                            draft::k_suffix_placeholder_sentinel, settings, facts, use_cuda_graphs,
                            model_path, shared_weights, max_ctx_tokens, stream) {
        placeholder_id_ = inner_.config().mask_token_id;
    }

    std::string_view display_name() const noexcept override { return "DFlash2 + Suffix drafter"; }
    int last_tap_layer() const noexcept override { return inner_.last_tap_layer(); }
    bool supports_bg_context_proj(int rows) const noexcept override {
        return inner_.supports_bg_context_proj(rows);
    }
    void emit_graph_context_proj(const uint16_t* taps_dev, int rows, Stream bg_stream) override {
        inner_.emit_graph_context_proj(taps_dev, rows, bg_stream);
    }
    void note_context_preprojected(const uint16_t* taps_dev, int rows,
                                   std::span<const int16_t> row_indices = {}) noexcept override {
        inner_.note_context_preprojected(taps_dev, rows, row_indices);
    }
    bool emit_graph_draft_step(const draft::GraphStepIo& io, Stream stream) override {
        return inner_.emit_graph_draft_step(io, stream);
    }

    void set_tree_mode(bool enabled, float tree_temp, float depth_decay,
                       int max_width) noexcept override {
        tree_wide_win_ = 8;
        SuffixHybridMixin::set_tree_mode(enabled, tree_temp, depth_decay, max_width);
    }

    void set_sampling(int32_t top_k, float top_p) noexcept override {
        inner_.set_sampling(top_k, top_p);
    }

    std::optional<draft::SuffixMatch> lookup_override(float temperature) const noexcept {
        if (temperature <= 0.0f) return strong_suffix_match(0.0f);
        const draft::SuffixMatch m =
            solo_suffix().lookup(std::min(inner_.max_tokens(), draft::k_suffix_max_tokens));
        if (m.count >= 2 && m.match_len >= k_suffix_t1_min_len) return m;
        return std::nullopt;
    }

    int lookup_tree_wide(std::span<int32_t> out_tokens,
                         draft::SuffixWideMatch* out_match = nullptr) const noexcept {
        const int wide_cap = static_cast<int>(
            std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(wide_max_tokens_)));
        const int hint_cap = seppia::kernels::k_max_tree_nodes - 1;
        const int probe_cap =
            (wide_cap >= 15)
                ? std::min(wide_cap, draft::k_suffix_wide_max_tokens)
                : (out_match != nullptr
                       ? std::min(static_cast<int>(out_tokens.size()), hint_cap)
                       : 0);
        if (probe_cap <= 0) return 0;
        const draft::SuffixWideMatch m =
            solo_suffix().lookup_wide(out_tokens.first(static_cast<std::size_t>(probe_cap)));
        if (out_match != nullptr) *out_match = m;
        if (wide_cap < 15) return 0;
        const bool trigger =
            (m.count >= 8) &&
            (m.from_corpus ? (m.match_len >= 12)
                           : (m.match_len >= 12 || (tree_wide_win_ >= 16 && m.match_len >= 6)));
        if (!trigger) return 0;
        int eff_win = tree_wide_win_;
        if (!m.from_corpus && m.match_len >= 12 && m.count >= 16) {
            eff_win = std::max(eff_win, std::min(32, wide_cap + 1));
        }
        int k = 0;
        if (eff_win >= 128 && m.count >= 64 && wide_cap >= 127) k = 127;
        else if (eff_win >= 64 && m.count >= 32 && wide_cap >= 63) k = 63;
        else if (eff_win >= 32 && m.count >= 16 && wide_cap >= 31) k = 31;
        else if (eff_win >= 16 && m.count >= 8 && wide_cap >= 15) k = 15;
        else if (m.match_len >= 12 && m.count >= 8 && wide_cap >= 15) k = 15;
        else return 0;
        const int32_t pad_tok = out_tokens[static_cast<std::size_t>(m.count - 1)];
        for (int i = m.count; i < k; ++i) {
            out_tokens[static_cast<std::size_t>(i)] = pad_tok;
        }
        return k;
    }

    int wide_draft_tokens(std::span<int32_t> out_tokens,
                          float temperature) const noexcept override {
        if (tree_mode_enabled_ && inner_.supports_tree_mode()) {
            return lookup_tree_wide(out_tokens);
        }
        return SuffixHybridMixin::wide_draft_tokens(out_tokens, temperature);
    }

    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
        if (tree_mode_enabled_ && inner_.supports_tree_mode()) {
            const int t_round = proposed_tokens + 1;
            const int n_acc = accepted_tokens + 1;
            if (n_acc >= t_round) {
                tree_wide_win_ = std::min(draft::k_suffix_wide_max_tokens + 1,
                                          std::max(tree_wide_win_, t_round) * 2);
            } else if (n_acc * 2 < t_round) {
                tree_wide_win_ = std::max(8, std::min(tree_wide_win_, t_round) / 2);
            } else {
                tree_wide_win_ = std::max(tree_wide_win_, t_round);
            }
            return;
        }
        SuffixHybridMixin::on_wide_round(proposed_tokens, accepted_tokens);
    }

    void reset(Stream stream) override {
        tree_wide_win_ = 8;
        SuffixHybridMixin::reset(stream);
    }

    void reset_slot(int32_t slot_id, Stream stream) override {
        if (slot_id == 0) tree_wide_win_ = 8;
        SuffixHybridMixin::reset_slot(slot_id, stream);
    }

    void restore_checkpoint(Stream stream) override {
        tree_wide_win_ = 8;
        SuffixHybridMixin::restore_checkpoint(stream);
    }

    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override {
        const int32_t anchor_arr[1] = {draft::sanitize_token_id(anchor_token, placeholder_id_)};
        solo_suffix().append(token_pos, anchor_arr);
        if (tree_mode_enabled_ && inner_.supports_tree_mode()) {
            std::array<int32_t, draft::k_suffix_wide_max_tokens> wide_probe{};
            draft::SuffixWideMatch m{};
            const int wide_k = lookup_tree_wide(wide_probe, &m);
            if (wide_k >= 15) {
                return inner_.override_proposal(
                    std::span<const int32_t>(
                        wide_probe.data(),
                        static_cast<std::size_t>(std::min(wide_k, inner_.max_tokens()))),
                    stream);
            }
            tree_wide_win_ = 8;
            if (m.count > 0 && m.match_len >= 6) {
                inner_.set_suffix_hint(
                    m.match_len,
                    std::span<const int32_t>(wide_probe.data(), static_cast<std::size_t>(m.count)));
            } else {
                inner_.set_suffix_hint(0, {});
            }
            return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
        }
        std::array<int32_t, 16> wide_probe{};
        const int wide_k =
            draft::lookup_wide_suffix(solo_suffix(), aimd_, wide_max_tokens_, wide_probe, 0.0f);
        if (wide_k >= 15) {
            return inner_.override_proposal(
                std::span<const int32_t>(
                    wide_probe.data(),
                    static_cast<std::size_t>(std::min(wide_k, inner_.max_tokens()))),
                stream);
        }
        if (auto match = lookup_override(temperature)) {
            return inner_.override_proposal(
                std::span<const int32_t>(match->tokens, static_cast<std::size_t>(match->count)),
                stream);
        }
        return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override {
        SEPPIA_CHECK(!verified_tokens.empty(),
                     "draft::hybrid_dflash2::advance: verified_tokens is empty");
        solo_suffix().append(first_verified_pos, verified_tokens);
        if (tree_mode_enabled_ && inner_.supports_tree_mode()) {
            std::array<int32_t, draft::k_suffix_wide_max_tokens> wide_probe{};
            draft::SuffixWideMatch m{};
            const int wide_k = lookup_tree_wide(wide_probe, &m);
            if (wide_k >= 15) {
                const int commit_rows = static_cast<int>(verified_tokens.size());
                const int commit_start = first_verified_pos - 1;
                if (verified_taps_bf16_dev != nullptr) {
                    inner_.commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start,
                                            stream);
                }
                return inner_.override_proposal(
                    std::span<const int32_t>(
                        wide_probe.data(),
                        static_cast<std::size_t>(std::min(wide_k, inner_.max_tokens()))),
                    stream);
            }
            tree_wide_win_ = 8;
            if (m.count > 0 && m.match_len >= 6) {
                inner_.set_suffix_hint(
                    m.match_len,
                    std::span<const int32_t>(wide_probe.data(), static_cast<std::size_t>(m.count)));
            } else {
                inner_.set_suffix_hint(0, {});
            }
            return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                                  first_verified_pos, temperature, seed, stream);
        }
        std::array<int32_t, 16> wide_probe{};
        const int wide_k =
            draft::lookup_wide_suffix(solo_suffix(), aimd_, wide_max_tokens_, wide_probe, 0.0f);
        if (wide_k >= 15) {
            const int commit_rows = static_cast<int>(verified_tokens.size());
            const int commit_start = first_verified_pos - 1;
            if (verified_taps_bf16_dev != nullptr) {
                inner_.commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
            }
            return inner_.override_proposal(
                std::span<const int32_t>(
                    wide_probe.data(),
                    static_cast<std::size_t>(std::min(wide_k, inner_.max_tokens()))),
                stream);
        }
        if (auto match = lookup_override(temperature)) {
            const int commit_rows = static_cast<int>(verified_tokens.size());
            const int commit_start = first_verified_pos - 1;
            if (verified_taps_bf16_dev != nullptr) {
                inner_.commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
            }
            return inner_.override_proposal(
                std::span<const int32_t>(match->tokens, static_cast<std::size_t>(match->count)),
                stream);
        }
        return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                              first_verified_pos, temperature, seed, stream);
    }

  private:
    int tree_wide_win_ = 8;
};

}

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

DFlash2::DFlash2(const draft::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                 const std::filesystem::path& model_path,
                 const draft::SharedWeights& shared_weights, int max_ctx_tokens, Stream stream)
    : facts_(facts),
      use_cuda_graphs_(use_cuda_graphs),
      weight_format_(settings.weight_format == weights::DenseFormat::int4
                         ? weights::DenseFormat::int4
                         : (settings.weight_format == weights::DenseFormat::int8
                                ? weights::DenseFormat::int8
                                : weights::DenseFormat::bf16)),
      min_confidence_((settings.min_confidence_explicit ||
                       std::fabs(settings.min_confidence - 0.8f) > 1e-6f)
                          ? settings.min_confidence
                          : 0.0f),
      step_cost_ratio_((settings.min_confidence_explicit && settings.min_confidence <= 0.0f)
                           ? 0.0f
                           : k_default_step_cost_ratio),
      c0_ratio_(k_default_c0_ratio),
      last_stream_(stream),
      vram_reserve_bytes_(settings.vram_reserve_bytes) {
    const std::filesystem::path dir = resolve_dflash2_path(settings, model_path);
    cfg_ = load_config(dir);
    ring_slots_ = cfg_.effective_ring_slots(max_ctx_tokens);
    max_tokens_ = (settings.max_tokens_explicit || settings.max_tokens != 7)
                      ? std::clamp(settings.max_tokens, 1, cfg_.num_draft_tokens())
                      : cfg_.num_draft_tokens();

    SEPPIA_CHECK(shared_weights.embed.data != nullptr && shared_weights.unembed.data != nullptr,
                 "dflash2: missing shared target weights");
    SEPPIA_CHECK(shared_weights.embed.cols == cfg_.hidden_size &&
                     shared_weights.unembed.cols == cfg_.hidden_size,
                 "dflash2: shared target hidden_size mismatch");
    SEPPIA_CHECK(cfg_.mask_token_id < shared_weights.embed.rows,
                 "dflash2: mask_token_id exceeds target embedding rows");

    valid_vocab_ = shared_weights.unembed.rows;
    if (shared_weights.valid_vocab_size > 0) {
        valid_vocab_ = std::min(valid_vocab_, shared_weights.valid_vocab_size);
    }
    if (cfg_.valid_vocab_size > 0) {
        valid_vocab_ = std::min(valid_vocab_, cfg_.valid_vocab_size);
    }
    SEPPIA_CHECK(valid_vocab_ >= cfg_.selector_top_k,
                 "dflash2: valid_vocab_size smaller than selector_top_k");
    cfg_.selector_top_k =
        std::min(valid_vocab_, std::clamp(std::max(cfg_.selector_top_k, k_min_selector_top_k), 1,
                                          k_max_top_k));

    shared_ = shared_weights;


    const std::array<std::pair<int, int>, 5> k_measure_shapes = {{
        {0, 0},
        {1, std::min(cfg_.block_size, k_max_batch_draft_rows)},
        {4, std::min(cfg_.block_size, k_max_batch_draft_rows / 4)},
        {8, std::min(cfg_.block_size, k_max_batch_draft_rows / 8)},
        {16, std::min(cfg_.block_size, k_max_batch_draft_rows / 16)},
    }};
    auto measure_shapes = [&](bool with_strip_map, int map_strips, bool with_compact_q4 = false) {
        std::size_t peak = 0;
        for (const auto& [slot_count, block_tokens] : k_measure_shapes) {
            if (slot_count > 0 && block_tokens < 2) continue;
            peak = std::max(
                peak, measure_draft_scratch_bytes(cfg_, weight_format_, shared_weights.unembed,
                                                  valid_vocab_, with_strip_map, map_strips,
                                                  slot_count, block_tokens, with_compact_q4));
        }
        return peak;
    };
    std::size_t draft_ws = measure_shapes(false, 0, false);
    if (kernels::supports_compact_q4_head(shared_weights.unembed)) {
        draft_ws = std::max(draft_ws, measure_shapes(false, 0, true));
    }
    if (shared_weights.unembed.format != weights::DenseFormat::exl3) {
        const ShortlistTierPlan plan = plan_shortlist_tiers(valid_vocab_, cfg_.selector_top_k);
        if (plan.count > 1) {
            static constexpr int32_t k_sentinel_row = 0;
            weights::Dense mapped_unembed = shared_weights.unembed;
            mapped_unembed.row_map = &k_sentinel_row;
            for (int t = 0; t < plan.count - 1; ++t) {
                const int tv = plan.vocabs[static_cast<std::size_t>(t)];
                for (const auto& [slot_count, block_tokens] : k_measure_shapes) {
                    if (slot_count > 0 && block_tokens < 2) continue;
                    draft_ws = std::max(
                        draft_ws,
                        measure_draft_scratch_bytes(cfg_, weight_format_, mapped_unembed, tv, false,
                                                    0, slot_count, block_tokens, false));
                }
            }
        }
    }
    if (shared_weights.unembed.format == weights::DenseFormat::exl3) {
        for (int tier_strips : {k_exl3_shortlist_tier0_strips, k_exl3_shortlist_tier1_strips,
                                k_exl3_shortlist_tier2_strips}) {
            if ((shared_weights.unembed.rows / 128) >= tier_strips) {
                draft_ws = std::max(draft_ws, measure_shapes(true, tier_strips));
            }
        }
    }
    if (shared_weights.unembed.format == weights::DenseFormat::exl3 &&
        seppia::kernels::dense::exl3_supports_gemv(shared_weights.unembed, max_tokens_)) {
        SEPPIA_CHECK(draft_ws < (std::size_t{64} << 20),
                     "dflash2: unexpected EXL3 draft scratch inflation");
    }
    std::size_t commit_ws = 0;
    for (int cw : {1, 8, 9, 255, k_ctx_chunk_rows}) {
        if (cw <= k_ctx_chunk_rows) {
            commit_ws =
                std::max(commit_ws, measure_commit_scratch_bytes(cfg_, weight_format_, cw));
        }
    }
    scratch_bytes_ = std::max(draft_ws, commit_ws);

    const std::size_t layer_kv_bytes = static_cast<std::size_t>(ring_slots_) *
                                       static_cast<std::size_t>(cfg_.kv_dim()) * sizeof(uint16_t);
    kv_ring_bytes_ = static_cast<std::size_t>(cfg_.num_layers) * 2u * layer_kv_bytes;

    safetensors::Bundle bundle(dir);
    cuda::Uploader uploader;

    if (weight_format_ == weights::DenseFormat::int4 &&
        ((cfg_.hidden_size % 128) != 0 || (cfg_.q_dim() % 128) != 0 ||
         (cfg_.intermediate_size % 128) != 0)) {
        weight_format_ = weights::DenseFormat::int8;
    }
    const weights::DenseFormat codebook_fmt =
        (weight_format_ == weights::DenseFormat::int4 && (cfg_.selector_rank % 128) == 0)
            ? weights::DenseFormat::int4
            : (weight_format_ == weights::DenseFormat::bf16 ? weights::DenseFormat::bf16
                                                            : weights::DenseFormat::int8);

    const CodebookLayout cb_layout =
        plan_codebook_layout(cfg_.vocab_size, cfg_.selector_rank, codebook_fmt);
    codebook_bytes_ = cb_layout.total_bytes;

    const std::size_t avail_vram_bytes = vram::usable_bytes(-1, 0, 0);
    const std::size_t dflash_base_bytes =
        estimate_non_codebook_vram_bytes(cfg_, weight_format_, kv_ring_bytes_, scratch_bytes_);
    const bool want_host_codebooks = should_use_host_codebooks(
        settings.host_codebooks, avail_vram_bytes, settings.vram_reserve_bytes, dflash_base_bytes,
        cb_layout.total_bytes);
    const bool is_auto_host_fallback = !settings.host_codebooks.has_value() && want_host_codebooks;

    void* cb_dev_base = nullptr;
    if (want_host_codebooks) {
        std::string pin_err;
        auto pinned =
            cuda::try_pin(cb_layout.total_bytes, os::host_pin_headroom_bytes(), &pin_err, nullptr);
        if (pinned.has_value()) {
            cb_dev_base = pinned->device_ptr(&pin_err);
        }
        if (pinned.has_value() && cb_dev_base != nullptr) {
            codebooks_host_ = std::move(*pinned);
            codebooks_on_host_ = true;
            if (is_auto_host_fallback) {
                perf::state().note(
                    "dflash2_host_codebooks",
                    "tight VRAM headroom (<512 MiB); using pinned host UVA codebooks");
                log::info("dflash2: codebooks placed on pinned host UVA (tight VRAM headroom)");
            }
        } else {
            const std::string reason = pin_err.empty() ? "host pin unavailable" : pin_err;
            perf::state().note("dflash2_codebook_vram", reason.c_str());
            log::info("dflash2: codebooks falling back to VRAM (" + reason + ")");
        }
    }

    std::size_t max_stage_bytes = 0;
    if (weight_format_ != weights::DenseFormat::bf16) {
        const std::size_t cb_bytes = static_cast<std::size_t>(cfg_.vocab_size) *
                                     static_cast<std::size_t>(cfg_.selector_rank) * sizeof(uint16_t);
        const std::size_t gate_up_bytes = static_cast<std::size_t>(2 * cfg_.intermediate_size) *
                                          static_cast<std::size_t>(cfg_.hidden_size) *
                                          sizeof(uint16_t);
        const std::size_t fc_bytes = static_cast<std::size_t>(cfg_.hidden_size) *
                                     static_cast<std::size_t>(cfg_.num_taps() * cfg_.hidden_size) *
                                     sizeof(uint16_t);
        const std::size_t qkv_bytes =
            static_cast<std::size_t>(cfg_.q_dim() + 2 * cfg_.kv_dim()) *
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(uint16_t);
        const std::size_t cb_stage_bytes =
            codebooks_on_host_
                ? std::max(codebook_quant_stage_bytes(std::min(cfg_.vocab_size, 256),
                                                      cfg_.selector_rank, codebook_fmt),
                           std::min(cb_bytes, std::size_t{16} << 20))
                : cb_bytes;
        max_stage_bytes = std::max({cb_stage_bytes, gate_up_bytes, fc_bytes, qkv_bytes});
    }
    cuda::DeviceBuffer stage(max_stage_bytes);
    struct StreamDrainGuard {
        Stream s;
        bool armed = true;
        ~StreamDrainGuard() noexcept {
            if (armed) cuda::drain_teardown(s);
        }
    } drain_guard{stream};

    const int hidden = cfg_.hidden_size;
    const int inter = cfg_.intermediate_size;
    const int q_dim = cfg_.q_dim();
    const int kv_dim = cfg_.kv_dim();
    const int tap_cols = cfg_.num_taps() * hidden;
    const int conv_taps = cfg_.conv_kernel_size;
    const int conv_proj_out = cfg_.conv_proj_out();

    const weights::DenseFormat ctx_proj_fmt =
        (weight_format_ == weights::DenseFormat::int8 && facts_.has_fp8 && (tap_cols % 16) == 0 &&
         (hidden % 16) == 0 && (q_dim % 16) == 0 && (kv_dim % 16) == 0)
            ? weights::DenseFormat::fp8
            : weight_format_;
    fc_ = make_linear_desc(hidden, tap_cols, ctx_proj_fmt, &facts_, &paths_);
    fc_.w = load_dense_matrix(require_tensor(bundle, "fc.weight"), hidden, tap_cols, ctx_proj_fmt,
                              heap_, stage, uploader, stream);
    hidden_norm_ = {
        load_bf16_tensor(require_tensor(bundle, "hidden_norm.weight"), {hidden}, heap_, uploader,
                         stream),
        cfg_.rms_norm_eps};
    final_norm_ = {
        load_bf16_tensor(require_tensor(bundle, "norm.weight"), {hidden}, heap_, uploader, stream),
        cfg_.rms_norm_eps};

    selector_proj_ = make_linear_desc(cfg_.selector_rank, hidden, weight_format_, &facts_, &paths_);
    selector_proj_.w = load_dense_matrix(
        require_tensor(bundle, "candidate_selector.hidden_projection.weight"), cfg_.selector_rank,
        hidden, weight_format_, heap_, stage, uploader, stream);
    const safetensors::Entry pred_entry =
        require_tensor(bundle, "candidate_selector.predecessor_codebook");
    const safetensors::Entry succ_entry =
        require_tensor(bundle, "candidate_selector.successor_codebook");
    if (codebooks_on_host_) {
        std::byte* host_base = codebooks_host_.data();
        auto* dev_base = static_cast<std::byte*>(cb_dev_base);
        auto load_cb = [&](const safetensors::Entry& entry, std::size_t data_off,
                           std::size_t scale_off) {
            std::byte* s_host = cb_layout.scale_bytes > 0 ? (host_base + scale_off) : nullptr;
            void* s_dev = cb_layout.scale_bytes > 0 ? (dev_base + scale_off) : nullptr;
            return load_codebook_to_host(entry, cfg_.vocab_size, cfg_.selector_rank, codebook_fmt,
                                         host_base + data_off, s_host, dev_base + data_off, s_dev,
                                         stage, uploader, stream);
        };
        pred_codebook_ =
            load_cb(pred_entry, cb_layout.pred_data_off_bytes, cb_layout.pred_scale_off_bytes);
        succ_codebook_ =
            load_cb(succ_entry, cb_layout.succ_data_off_bytes, cb_layout.succ_scale_off_bytes);
    } else {
        pred_codebook_ = load_dense_matrix(pred_entry, cfg_.vocab_size, cfg_.selector_rank,
                                           codebook_fmt, heap_, stage, uploader, stream);
        succ_codebook_ = load_dense_matrix(succ_entry, cfg_.vocab_size, cfg_.selector_rank,
                                           codebook_fmt, heap_, stage, uploader, stream);
    }

    layers_.resize(static_cast<std::size_t>(cfg_.num_layers));
    kv_ring_base_ = static_cast<std::byte*>(heap_.alloc(kv_ring_bytes_, 256));
    checkpoint_buf_ = static_cast<std::byte*>(heap_.alloc(kv_ring_bytes_, 256));
    scratch_base_ = heap_.alloc(scratch_bytes_, 256);
    params_dev_ = static_cast<DeviceParams*>(heap_.alloc(sizeof(DeviceParams), 256));
    batch_params_dev_ =
        static_cast<BatchDeviceParams*>(heap_.alloc(sizeof(BatchDeviceParams), 256));
    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    commit_taps_stage_dev_ = static_cast<__nv_bfloat16*>(heap_.alloc(
        static_cast<std::size_t>(stage_rows) * static_cast<std::size_t>(tap_cols) *
            sizeof(__nv_bfloat16),
        256));
    ctx_kv_proj_max_rows_ = stage_rows;
    ctx_kv_proj_layer_stride_elems_ = stage_rows * (2 * kv_dim);
    ctx_kv_proj_dev_ = static_cast<__nv_bfloat16*>(heap_.alloc(
        static_cast<std::size_t>(cfg_.num_layers) *
            static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_) * sizeof(__nv_bfloat16),
        256));
    embed_on_host_ = shared_weights.embed_on_host;
    if (embed_on_host_) {
        SEPPIA_CHECK(shared_weights.embed.format == weights::DenseFormat::bf16,
                     "dflash2: host embedding requires bf16 format");
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        embed_stage_dev_ = static_cast<__nv_bfloat16*>(
            heap_.alloc(static_cast<std::size_t>(stage_rows) * row_bytes, 256));
        const auto* mask_row = static_cast<const std::byte*>(shared_weights.embed.data) +
                               static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        for (int row = 0; row < stage_rows; ++row) {
            CUDA_CHECK(cudaMemcpyAsync(
                embed_stage_dev_ +
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg_.hidden_size),
                mask_row, row_bytes, cudaMemcpyHostToDevice, stream));
        }
    }

    const bool use_int4_g32_heavy =
        weight_format_ != weights::DenseFormat::bf16 && (hidden % 128) == 0 && (q_dim % 128) == 0 &&
        (inter % 128) == 0;
    const weights::DenseFormat heavy_fmt =
        use_int4_g32_heavy ? weights::DenseFormat::int4 : weight_format_;
    const int heavy_grp = use_int4_g32_heavy ? 32 : 128;

    for (int l = 0; l < cfg_.num_layers; ++l) {
        LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
        const std::string pfx = "layers." + std::to_string(l) + ".";

        ly.input_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "input_layernorm.weight"), {hidden},
                             heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.post_attn_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "post_attention_layernorm.weight"),
                             {hidden}, heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.q_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "self_attn.q_norm.weight"),
                             {cfg_.head_dim}, heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.k_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "self_attn.k_norm.weight"),
                             {cfg_.head_dim}, heap_, uploader, stream),
            cfg_.rms_norm_eps};

        const std::array<safetensors::Entry, 3> qkv_entries = {
            require_tensor(bundle, pfx + "self_attn.q_proj.weight"),
            require_tensor(bundle, pfx + "self_attn.k_proj.weight"),
            require_tensor(bundle, pfx + "self_attn.v_proj.weight"),
        };
        const std::array<int, 3> qkv_rows = {q_dim, kv_dim, kv_dim};
        ly.qkv_proj =
            make_linear_desc(q_dim + 2 * kv_dim, hidden, ctx_proj_fmt, &facts_, &paths_);
        ly.qkv_proj.w = load_stacked_dense(qkv_entries, qkv_rows, hidden, ctx_proj_fmt, heap_,
                                           stage, uploader, stream);

        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, ctx_proj_fmt, &facts_, &paths_);
        ly.kv_proj.w = slice_dense_rows(ly.qkv_proj.w, q_dim, 2 * kv_dim);

        ly.o_proj = make_linear_desc(hidden, q_dim, heavy_fmt, &facts_, &paths_, heavy_grp);
        ly.o_proj.w = load_dense_matrix(require_tensor(bundle, pfx + "self_attn.o_proj.weight"),
                                        hidden, q_dim, heavy_fmt, heap_, stage, uploader, stream,
                                        heavy_grp);

        const std::array<safetensors::Entry, 2> gu_entries = {
            require_tensor(bundle, pfx + "mlp.gate_proj.weight"),
            require_tensor(bundle, pfx + "mlp.up_proj.weight"),
        };
        const std::array<int, 2> gu_rows = {inter, inter};
        ly.mlp.fc1 = make_linear_desc(2 * inter, hidden, heavy_fmt, &facts_, &paths_, heavy_grp);
        ly.mlp.fc1.w = load_stacked_dense(gu_entries, gu_rows, hidden, heavy_fmt, heap_, stage,
                                          uploader, stream, heavy_grp);
        ly.mlp.fc2 = make_linear_desc(hidden, inter, heavy_fmt, &facts_, &paths_, heavy_grp);
        ly.mlp.fc2.w = load_dense_matrix(require_tensor(bundle, pfx + "mlp.down_proj.weight"),
                                         hidden, inter, heavy_fmt, heap_, stage, uploader, stream,
                                         heavy_grp);
        ly.mlp.act = nn::Activation::swiglu;
        ly.mlp.chunk_rows = k_ctx_chunk_rows;

        if (conv_taps > 0) {
            ly.attn_conv_base = load_bf16_tensor(
                require_tensor(bundle, pfx + "attention_conv.base_kernel"), {2, conv_taps, hidden},
                heap_, uploader, stream);
            ly.attn_conv_proj =
                make_linear_desc(conv_proj_out, hidden, weight_format_, &facts_, &paths_);
            ly.attn_conv_proj.w = load_dense_matrix(
                require_tensor(bundle, pfx + "attention_conv.kernel_projection.weight"),
                conv_proj_out, hidden, weight_format_, heap_, stage, uploader, stream);

            ly.mlp_conv_base =
                load_bf16_tensor(require_tensor(bundle, pfx + "mlp_conv.base_kernel"),
                                 {2, conv_taps, hidden}, heap_, uploader, stream);
            ly.mlp_conv_proj =
                make_linear_desc(conv_proj_out, hidden, weight_format_, &facts_, &paths_);
            ly.mlp_conv_proj.w = load_dense_matrix(
                require_tensor(bundle, pfx + "mlp_conv.kernel_projection.weight"), conv_proj_out,
                hidden, weight_format_, heap_, stage, uploader, stream);
        }

        const std::size_t off = static_cast<std::size_t>(l) * 2u * layer_kv_bytes;
        ly.k_ring = reinterpret_cast<__nv_bfloat16*>(kv_ring_base_ + off);
        ly.v_ring = reinterpret_cast<__nv_bfloat16*>(kv_ring_base_ + off + layer_kv_bytes);
    }

    CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
    CUDA_CHECK(cudaMemsetAsync(params_dev_, 0, sizeof(DeviceParams), stream));
    CUDA_CHECK(cudaMemsetAsync(batch_params_dev_, 0, sizeof(BatchDeviceParams), stream));
    {
        constexpr std::size_t k_cascade_io_bytes = 256;
        auto pinned = cuda::try_pin(k_cascade_io_bytes);
        cascade_io_pinned_ =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_cascade_io_bytes);
    }
    init_shortlist(stream);
    cuda::sync_setup(stream);

    uint64_t fp = math::fnv1a64("seppia.draft.dflash2.v1");
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.num_layers));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.hidden_size));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.block_size));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.selector_rank));
    fp = math::hash_combine(fp, static_cast<uint64_t>(ring_slots_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(weight_format_));
    if (exl3_strip_mode_) {
        fp = math::hash_combine(fp, math::fnv1a64("exl3_strips.v2"));
        fp = math::hash_combine(fp, static_cast<uint64_t>(total_strips_));
        fp = math::hash_combine(fp, static_cast<uint64_t>(pinned_tail_count_));
        fp = math::hash_combine(fp, static_cast<uint64_t>(k_exl3_shortlist_hot_strips));
        fp = math::hash_combine(fp, static_cast<uint64_t>(num_tiers_));
    }
    fingerprint_hash_ = fp;

    if (use_cuda_graphs_) ensure_graph(stream);
    drain_guard.armed = false;

    std::string exl3_note;
    if (shared_.unembed.format == weights::DenseFormat::exl3) {
        if (exl3_strip_mode_) {
            exl3_note = ", exl3_strips=";
            for (int t = 0; t < num_tiers_; ++t) {
                if (t > 0) exl3_note.push_back('/');
                exl3_note += std::to_string(tiers_[static_cast<std::size_t>(t)].map_strips);
            }
            exl3_note += " (tail=" + std::to_string(pinned_tail_count_) +
                         ", hot=" + std::to_string(k_exl3_shortlist_hot_strips) + ")";
        } else {
            exl3_note = ", exl3_strips=off";
        }
    }
    char msg[384];
    std::snprintf(msg, sizeof(msg),
                  "dflash2: loaded %d layers, block=%d, ring=%d, format=%.*s, "
                  "codebooks=%s(%.1f MiB), "
                  "draft_ws=%.2f MiB, commit_ws=%.2f MiB, scratch=%.2f MiB, heap=%.1f MiB%s",
                  cfg_.num_layers, cfg_.block_size, ring_slots_,
                  static_cast<int>(weights::name_of(weight_format_).size()),
                  weights::name_of(weight_format_).data(),
                  codebooks_on_host_ ? "host" : "vram",
                  static_cast<double>(codebook_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(draft_ws) / (1024.0 * 1024.0),
                  static_cast<double>(commit_ws) / (1024.0 * 1024.0),
                  static_cast<double>(scratch_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(heap_.used_bytes()) / (1024.0 * 1024.0),
                  exl3_note.c_str());
    log::info(msg);
}

DFlash2::~DFlash2() noexcept {
    batch_draft_graphs_.clear(last_stream_);
    batch_commit_graphs_.clear(last_stream_);
    cuda::drain_teardown(last_stream_);
}

draft::Proposal DFlash2::make_proposal(bool stochastic) const noexcept {
    draft::Proposal p{};
    p.mode = draft::Mode::greedy_only;
    p.tokens_dev = params_dev_->draft_tokens;
    p.confidences_dev = (min_confidence_ > 0.0f) ? params_dev_->draft_confidences : nullptr;
    p.count_dev = &params_dev_->draft_count;
    p.max_tokens = max_tokens_;
    p.host_count = -1;
    if (tree_mode_ && supports_tree_mode() && params_dev_ != nullptr) {
        p.tree_spec_dev = &params_dev_->tree_spec;
        p.tree_spec_5_dev = &params_dev_->tree_spec_5;
        p.tree_meta_dev = &params_dev_->tree_meta;
        p.host_count = max_tokens_;
    } else if (stochastic && params_dev_ != nullptr) {
        p.sparse_ids_dev = params_dev_->sparse_ids;
        p.sparse_probs_dev = params_dev_->sparse_probs;
        p.sparse_stride_elems = k_max_top_k;
        p.sparse_k_elems = cfg_.selector_top_k;
    }
    return p;
}

draft::Proposal DFlash2::proposal_buffers() const noexcept { return make_proposal(false); }

void DFlash2::init_shortlist(Stream stream) {
    const int env_vocab = env::integer_or("SEPPIA_DFLASH2_VOCAB", 0);
    if (env_vocab > 0) {
        vocab_override_ = std::clamp(env_vocab, cfg_.selector_top_k, valid_vocab_);
    }

    num_tiers_ = 0;
    active_tier_ = 0;
    exl3_strip_mode_ = false;
    total_strips_ = 0;
    pinned_tail_begin_ = 0;
    pinned_tail_count_ = 0;
    shortlist_pin_phase_ = 0;

    if (shared_.unembed.format == weights::DenseFormat::exl3) {
        total_strips_ = std::min(shared_.unembed.rows / 128, (valid_vocab_ + 127) / 128);
        pinned_tail_count_ = std::min(k_exl3_shortlist_tail_strips, total_strips_);
        pinned_tail_begin_ = total_strips_ - pinned_tail_count_;
        const bool allow_exl3_pruned =
            (vocab_override_ == 0) && (shared_.unembed.row_map == nullptr) &&
            seppia::kernels::dense::exl3_supports_gemv_topk(shared_.unembed, max_tokens_,
                                                            cfg_.selector_top_k) &&
            (k_exl3_shortlist_tier0_strips < total_strips_ - 32) &&
            (k_exl3_shortlist_tier0_strips > pinned_tail_count_ + k_exl3_shortlist_hot_strips);
        if (!allow_exl3_pruned) {
            const int v = (vocab_override_ > 0) ? vocab_override_ : valid_vocab_;
            const int s = std::min(shared_.unembed.rows / 128, (v + 127) / 128);
            tiers_[0] = ShortlistTier{v, v, nullptr, 0, s, s, nullptr};
            num_tiers_ = 1;
            return;
        }

        constexpr std::array<int, 3> k_strip_candidates = {
            k_exl3_shortlist_tier0_strips, k_exl3_shortlist_tier1_strips,
            k_exl3_shortlist_tier2_strips};
        std::size_t map_elems = 0;
        for (int ts : k_strip_candidates) {
            const int prefix = ts - pinned_tail_count_ - k_exl3_shortlist_hot_strips;
            if (ts < total_strips_ - 32 && prefix > 0 &&
                prefix + k_exl3_shortlist_hot_strips <= pinned_tail_begin_ &&
                num_tiers_ < k_max_shortlist_tiers - 1) {
                const int hot_off = prefix + pinned_tail_count_;
                const int v_approx = std::min(valid_vocab_, ts * 128);
                tiers_[static_cast<std::size_t>(num_tiers_)] =
                    ShortlistTier{v_approx, hot_off, nullptr, 0, prefix, ts, nullptr};
                map_elems += static_cast<std::size_t>(ts);
                ++num_tiers_;
            }
        }
        if (num_tiers_ == 0) {
            tiers_[0] =
                ShortlistTier{valid_vocab_, valid_vocab_, nullptr, 0, total_strips_, total_strips_,
                              nullptr};
            num_tiers_ = 1;
            return;
        }
        tiers_[static_cast<std::size_t>(num_tiers_)] = ShortlistTier{
            valid_vocab_, total_strips_, nullptr, 0, total_strips_, total_strips_, nullptr};
        ++num_tiers_;
        exl3_strip_mode_ = true;

        const int pruned_tiers = num_tiers_ - 1;
        shortlist_map_dev_ =
            static_cast<int32_t*>(heap_.alloc(map_elems * sizeof(int32_t), 256));
        const std::size_t hot_pin_bytes =
            std::size_t{2} * static_cast<std::size_t>(pruned_tiers) *
            k_exl3_shortlist_hot_strips * sizeof(int32_t);
        auto pinned = cuda::try_pin(hot_pin_bytes);
        if (!pinned) {
            perf::state().note("unpinned_host", "dflash2: exl3 strip hot buffer fell back to pageable");
        }
        shortlist_hot_pinned_ =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hot_pin_bytes);
        hot_mask_.assign(static_cast<std::size_t>(total_strips_), 0u);

        std::vector<int32_t> host_init(map_elems);
        std::size_t off = 0;
        for (int t = 0; t < pruned_tiers; ++t) {
            ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            st.strip_map_dev = shortlist_map_dev_ + off;
            for (int i = 0; i < st.prefix_strips; ++i) {
                host_init[off + static_cast<std::size_t>(i)] = i;
            }
            for (int i = 0; i < pinned_tail_count_; ++i) {
                host_init[off + static_cast<std::size_t>(st.prefix_strips + i)] =
                    pinned_tail_begin_ + i;
            }
            const uint8_t bit = static_cast<uint8_t>(1u << t);
            for (int s = 0; s < k_exl3_shortlist_hot_strips; ++s) {
                const int32_t sid = st.prefix_strips + s;
                host_init[off + static_cast<std::size_t>(st.hot_offset + s)] = sid;
                hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = sid;
                hot_mask_[static_cast<std::size_t>(sid)] |= bit;
            }
            hot_cursor_[static_cast<std::size_t>(t)] = 0;
            hot_gen_[static_cast<std::size_t>(t)] = 0;
            off += static_cast<std::size_t>(st.map_strips);
        }
        CUDA_CHECK(cudaMemcpyAsync(shortlist_map_dev_, host_init.data(),
                                   map_elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
        return;
    }

    const ShortlistTierPlan plan =
        (vocab_override_ == 0 && shared_.unembed.row_map == nullptr)
            ? plan_shortlist_tiers(valid_vocab_, cfg_.selector_top_k)
            : ShortlistTierPlan{{{vocab_override_ > 0 ? vocab_override_ : valid_vocab_}}, 1};
    if (plan.count <= 1) {
        const int v = plan.vocabs[0];
        tiers_[0] = ShortlistTier{v, v, const_cast<int32_t*>(shared_.unembed.row_map), 0};
        num_tiers_ = 1;
        return;
    }

    const int pruned_tiers = plan.count - 1;
    std::size_t map_elems = 0;
    for (int t = 0; t < pruned_tiers; ++t) {
        const int tv = plan.vocabs[static_cast<std::size_t>(t)];
        tiers_[static_cast<std::size_t>(t)] =
            ShortlistTier{tv, tv - k_shortlist_hot_slots, nullptr, 0};
        map_elems += static_cast<std::size_t>(tv);
    }
    tiers_[static_cast<std::size_t>(pruned_tiers)] =
        ShortlistTier{valid_vocab_, valid_vocab_, nullptr, 0};
    num_tiers_ = plan.count;
    shortlist_map_dev_ =
        static_cast<int32_t*>(heap_.alloc(map_elems * sizeof(int32_t), 256));
    const std::size_t hot_pin_bytes =
        static_cast<std::size_t>(pruned_tiers) * k_shortlist_hot_slots * sizeof(int32_t);
    auto pinned = cuda::try_pin(hot_pin_bytes);
    if (!pinned) {
        perf::state().note("unpinned_host", "dflash2: shortlist hot buffer fell back to pageable");
    }
    shortlist_hot_pinned_ =
        pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hot_pin_bytes);
    hot_mask_.assign(static_cast<std::size_t>(valid_vocab_), 0u);

    std::vector<int32_t> host_init(map_elems);
    std::size_t off = 0;
    for (int t = 0; t < pruned_tiers; ++t) {
        ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
        st.row_map_dev = shortlist_map_dev_ + off;
        for (int i = 0; i < st.vocab; ++i) {
            host_init[off + static_cast<std::size_t>(i)] = i;
        }
        const uint8_t bit = static_cast<uint8_t>(1u << t);
        for (int s = 0; s < k_shortlist_hot_slots; ++s) {
            const int32_t tok = st.hot_offset + s;
            hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = tok;
            hot_mask_[static_cast<std::size_t>(tok)] |= bit;
        }
        hot_cursor_[static_cast<std::size_t>(t)] = 0;
        hot_gen_[static_cast<std::size_t>(t)] = 0;
        off += static_cast<std::size_t>(st.vocab);
    }
    CUDA_CHECK(cudaMemcpyAsync(shortlist_map_dev_, host_init.data(), map_elems * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    if (kernels::supports_compact_q4_head(shared_.unembed) && num_tiers_ > 1 && max_tokens_ >= 1 &&
        cfg_.selector_top_k <= k_q4_max_top_k) {
        const int pref_tier = std::min(1, num_tiers_ - 2);
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        int chosen_vocab = 0;
        std::size_t chosen_bytes = 0;
        for (int t = pref_tier; t >= 0; --t) {
            const int cand_vocab = tiers_[static_cast<std::size_t>(t)].hot_offset;
            const std::size_t cand_bytes = q4_lm_head_bytes(cand_vocab, shared_.unembed.cols);
            if (should_build_compact_q4(free_bytes, vram_reserve_bytes_, cand_bytes)) {
                chosen_vocab = cand_vocab;
                chosen_bytes = cand_bytes;
                break;
            }
        }
        if (chosen_vocab > 0) {
            compact_q4_buf_ = cuda::DeviceBuffer(chosen_bytes);
            kernels::repack_to_q4_tiles(shared_.unembed, chosen_vocab, compact_q4_buf_.data(),
                                        stream);
            compact_q4_vocab_ = chosen_vocab;
        } else {
            perf::state().note("dflash2_compact_q4_skipped_vram",
                               "tight VRAM headroom; skipping compact Q4 shortlist");
        }
    }
    cuda::sync_setup(stream);
}

void DFlash2::observe_tokens(std::span<const int32_t> tokens) noexcept {
    if (num_tiers_ <= 1 || vocab_override_ > 0) return;
    const int pruned_tiers = num_tiers_ - 1;
    const int key_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    const int special_cut = exl3_strip_mode_
                                ? pinned_tail_begin_
                                : ((valid_vocab_ > 512) ? (valid_vocab_ - 512) : valid_vocab_);
    const int ring_mask =
        (exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots) - 1;
    for (int32_t raw_id : tokens) {
        const int32_t id = draft::sanitize_token_id(raw_id, cfg_.mask_token_id);
        if (id < 0 || id >= valid_vocab_) continue;
        const int32_t key = exl3_strip_mode_ ? (id >> 7) : id;
        if (key < 0 || key >= key_limit) continue;
        const bool is_special = (key >= special_cut);
        const int slot_bit_pos = win_pos_;
        if (!is_special) {
            win_pos_ = (win_pos_ + 1) & 31;
            if (obs_count_ < 32) ++obs_count_;
        }
        for (int t = 0; t < pruned_tiers; ++t) {
            const ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            bool covered = exl3_strip_mode_
                               ? ((key < st.prefix_strips) || (key >= pinned_tail_begin_))
                               : (key < st.hot_offset);
            if (!covered) {
                const uint8_t bit = static_cast<uint8_t>(1u << t);
                covered = (hot_mask_[static_cast<std::size_t>(key)] & bit) != 0u;
                if (!covered) {
                    const int cur = hot_cursor_[static_cast<std::size_t>(t)];
                    const int32_t evicted =
                        hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(cur)];
                    if (evicted >= 0 && evicted < key_limit) {
                        hot_mask_[static_cast<std::size_t>(evicted)] &= static_cast<uint8_t>(~bit);
                    }
                    hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(cur)] = key;
                    hot_mask_[static_cast<std::size_t>(key)] |= bit;
                    hot_cursor_[static_cast<std::size_t>(t)] = (cur + 1) & ring_mask;
                    ++hot_gen_[static_cast<std::size_t>(t)];
                }
            }
            if (!is_special) {
                const uint32_t slot_bit = uint32_t{1} << slot_bit_pos;
                if (covered) miss_mask_[static_cast<std::size_t>(t)] &= ~slot_bit;
                else miss_mask_[static_cast<std::size_t>(t)] |= slot_bit;
            }
        }
    }

    int chosen = 0;
    if (obs_count_ >= 16) {
        for (int t = 0; t < pruned_tiers; ++t) {
            const int misses = std::popcount(miss_mask_[static_cast<std::size_t>(t)]);
            if (misses * 16 > obs_count_) chosen = t + 1;
            else break;
        }
    }
    active_tier_ = chosen;
}

void DFlash2::sync_active_shortlist(Stream stream) {
    if (num_tiers_ <= 1) return;
    const int t = active_tier_;
    if (t >= num_tiers_ - 1) return;
    ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
    if (st.synced_gen == hot_gen_[static_cast<std::size_t>(t)]) return;
    if (exl3_strip_mode_) {
        if (st.strip_map_dev == nullptr) return;
        const int pruned_tiers = num_tiers_ - 1;
        const std::size_t slot_idx =
            static_cast<std::size_t>(shortlist_pin_phase_ * pruned_tiers + t);
        shortlist_pin_phase_ ^= 1;
        auto* pin = reinterpret_cast<int32_t*>(shortlist_hot_pinned_.data()) +
                    slot_idx * k_exl3_shortlist_hot_strips;
        std::memcpy(pin, hot_ring_[static_cast<std::size_t>(t)].data(),
                    static_cast<std::size_t>(k_exl3_shortlist_hot_strips) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(
            st.strip_map_dev + st.hot_offset, pin,
            static_cast<std::size_t>(k_exl3_shortlist_hot_strips) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
        st.synced_gen = hot_gen_[static_cast<std::size_t>(t)];
        return;
    }
    if (st.row_map_dev == nullptr) return;
    auto* pin = reinterpret_cast<int32_t*>(shortlist_hot_pinned_.data()) +
                static_cast<std::size_t>(t) * k_shortlist_hot_slots;
    std::memcpy(pin, hot_ring_[static_cast<std::size_t>(t)].data(),
                static_cast<std::size_t>(k_shortlist_hot_slots) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(st.row_map_dev + st.hot_offset, pin,
                               static_cast<std::size_t>(k_shortlist_hot_slots) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    st.synced_gen = hot_gen_[static_cast<std::size_t>(t)];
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

void DFlash2::reset_staged_embed_anchors(Stream stream) {
    if (!embed_on_host_ || staged_embed_slot_count_ <= 0 || staged_embed_block_tokens_ <= 0) return;
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
    const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                           static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
    auto* dst_base = reinterpret_cast<std::byte*>(embed_stage_dev_);
    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    for (int prev_index = 1; prev_index < staged_embed_slot_count_; ++prev_index) {
        const int old_row = prev_index * staged_embed_block_tokens_;
        if (old_row < stage_rows) {
            CUDA_CHECK(cudaMemcpyAsync(dst_base + static_cast<std::size_t>(old_row) * row_bytes,
                                       mask_row, row_bytes, cudaMemcpyHostToDevice, stream));
        }
    }
    staged_embed_slot_count_ = 0;
    staged_embed_block_tokens_ = 0;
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

void DFlash2::commit_taps_only(const uint16_t* taps_bf16_dev, int rows, int start_pos,
                               Stream stream) {
    last_stream_ = stream;
    const bool use_preproj = (taps_bf16_dev != nullptr && preprojected_taps_dev_ == taps_bf16_dev &&
                              rows > 0 && rows <= preprojected_rows_ && rows <= ring_slots_ &&
                              ctx_kv_proj_dev_ != nullptr);
    const int preproj_idx_count = preprojected_row_index_count_;
    const auto preproj_indices = preprojected_row_indices_;
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    if (rows <= 0) return;
    SEPPIA_CHECK(taps_bf16_dev != nullptr, "dflash2::commit_taps: null taps");
    SEPPIA_CHECK(start_pos >= 0, "dflash2::commit_taps: negative start_pos");

    if (use_preproj) {
        if (preproj_idx_count == rows) {
            BatchCommitRings base_rings{};
            int max_row_end = 0;
            for (int i = 0; i < rows; ) {
                const int row_start = static_cast<int>(preproj_indices[static_cast<std::size_t>(i)]);
                int run_len = 1;
                while (i + run_len < rows &&
                       static_cast<int>(preproj_indices[static_cast<std::size_t>(i + run_len)]) ==
                           row_start + run_len) {
                    ++run_len;
                }
                base_rings.segments[base_rings.segment_count++] =
                    BatchCommitSegment{0, row_start, run_len, static_cast<int64_t>(start_pos + i)};
                max_row_end = std::max(max_row_end, row_start + run_len);
                i += run_len;
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
                BatchCommitRings rings = base_rings;
                for (int s = 0; s < rings.segment_count; ++s) {
                    rings.k_rings[s] = ly.k_ring;
                    rings.v_rings[s] = ly.v_ring;
                }
                const __nv_bfloat16* kv =
                    ctx_kv_proj_dev_ +
                    static_cast<std::size_t>(l) *
                        static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                kernels::fused_kv_norm_rope_store(kv, ly.k_norm.weight, rings, max_row_end,
                                                  cfg_.num_kv_heads, cfg_.head_dim,
                                                  cfg_.rms_norm_eps, cfg_.rope_theta, ring_slots_,
                                                  stream);
            }
        } else {
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
                const __nv_bfloat16* kv =
                    ctx_kv_proj_dev_ +
                    static_cast<std::size_t>(l) *
                        static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                kernels::fused_kv_norm_rope_store(
                    kv, ly.k_norm.weight, ly.k_ring, ly.v_ring, rows, cfg_.num_kv_heads,
                    cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta, nullptr,
                    static_cast<int64_t>(start_pos), ring_slots_, stream);
            }
        }
        length_ = start_pos + rows;
        return;
    }

    const std::size_t tap_stride =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
    if (use_cuda_graphs_ && graph_ready_ && rows <= cfg_.block_size && rows <= ring_slots_) {
        CUDA_CHECK(cudaMemcpyAsync(commit_taps_stage_dev_, taps_bf16_dev,
                                   static_cast<std::size_t>(rows) * tap_stride *
                                       sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
        kernels::set_commit_pos(params_dev_, static_cast<int64_t>(start_pos), stream);
        commit_graphs_[static_cast<std::size_t>(rows - 1)].launch(stream);
        length_ = start_pos + rows;
        return;
    }

    int skip = 0;
    if (rows > ring_slots_) skip = rows - ring_slots_;
    const auto* base = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);

    auto replay_small_graphed = [&](int off_start, int count) {
        for (int s = 0; s < count; s += cfg_.block_size) {
            const int n = std::min(cfg_.block_size, count - s);
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_,
                base + static_cast<std::size_t>(off_start + s) * tap_stride,
                static_cast<std::size_t>(n) * tap_stride * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
            kernels::set_commit_pos(params_dev_, static_cast<int64_t>(start_pos + off_start + s),
                                    stream);
            commit_graphs_[static_cast<std::size_t>(n - 1)].launch(stream);
        }
    };

    constexpr int k_small_graph_commit_max_rows = 64;
    for (int off = skip; off < rows; off += k_ctx_chunk_rows) {
        const int n = std::min(k_ctx_chunk_rows, rows - off);
        if (use_cuda_graphs_ && graph_ready_ && n <= k_small_graph_commit_max_rows) {
            replay_small_graphed(off, n);
            continue;
        }
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_commit(c, base + static_cast<std::size_t>(off) * tap_stride, n, nullptr,
                   static_cast<int64_t>(start_pos + off));
    }
    length_ = start_pos + rows;
}

void DFlash2::launch_draft(int32_t anchor_token, const int32_t* anchor_dev, int token_pos,
                           float temperature, uint64_t seed, Stream stream) {
    last_stream_ = stream;
    const float eff_temp = (temperature > 0.0f) ? (temperature * k_draft_temp_scale) : 0.0f;
    if (embed_on_host_) {
        SEPPIA_CHECK(anchor_dev == nullptr, "dflash2: host embedding requires host anchor token");
        reset_staged_embed_anchors(stream);
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                 static_cast<std::size_t>(anchor_token) * row_bytes;
        CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, anchor_row, row_bytes, cudaMemcpyHostToDevice,
                                   stream));
    }
    const bool use_tree = tree_mode_ && supports_tree_mode();
    sync_active_shortlist(stream);
    const SuffixHint hint = suffix_hint_;
    suffix_hint_ = {};
    kernels::set_params(params_dev_, anchor_token, anchor_dev, cfg_.mask_token_id, cfg_.block_size,
                        static_cast<int64_t>(token_pos), eff_temp, stream, sampling_top_k_,
                        sampling_top_p_, seed, use_tree ? tree_temp_ : 0.0f, tree_depth_decay_,
                        tree_max_width_, hint);
    if (use_tree) {
        if (use_cuda_graphs_ && graph_ready_) {
            ensure_tree_graph(stream);
            draft_tree_graphs_[static_cast<std::size_t>(active_tier_)].launch(stream);
        } else {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_draft_pass(c, active_tier_, true);
        }
    } else if (use_cuda_graphs_ && graph_ready_) {
        draft_graphs_[static_cast<std::size_t>(active_tier_)].launch(stream);
    } else {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_draft_pass(c, active_tier_, false);
    }
}

void DFlash2::rebuild_hot_mask() noexcept {
    if (num_tiers_ <= 1) return;
    const int pruned_tiers = num_tiers_ - 1;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    const int id_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    std::fill(hot_mask_.begin(), hot_mask_.end(), uint8_t{0});
    for (int t = 0; t < pruned_tiers; ++t) {
        const uint8_t bit = static_cast<uint8_t>(1u << t);
        const auto& ring = hot_ring_[static_cast<std::size_t>(t)];
        for (int s = 0; s < hot_slots; ++s) {
            const int32_t id = ring[static_cast<std::size_t>(s)];
            if (id >= 0 && id < id_limit) {
                hot_mask_[static_cast<std::size_t>(id)] |= bit;
            }
        }
        ++hot_gen_[static_cast<std::size_t>(t)];
    }
}

void DFlash2::reset(Stream stream) {
    last_stream_ = stream;
    length_ = 0;
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    has_checkpoint_ = false;
    obs_count_ = 0;
    win_pos_ = 0;
    miss_mask_.fill(0u);
    active_tier_ = 0;
    if (num_tiers_ > 1) {
        const int pruned_tiers = num_tiers_ - 1;
        const int hot_slots =
            exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
        for (int t = 0; t < pruned_tiers; ++t) {
            const ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            const int base = exl3_strip_mode_ ? st.prefix_strips : st.hot_offset;
            for (int s = 0; s < hot_slots; ++s) {
                hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = base + s;
            }
            hot_cursor_[static_cast<std::size_t>(t)] = 0;
        }
        rebuild_hot_mask();
    }
    CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
}

void DFlash2::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                          int start_token_pos, Stream stream) {
    last_stream_ = stream;
    if (tokens.empty()) return;
    observe_tokens(tokens);
    commit_taps_only(taps_bf16_dev, static_cast<int>(tokens.size()), start_token_pos, stream);
}

draft::Proposal DFlash2::propose(int32_t anchor_token, int token_pos, float temperature,
                                 uint64_t seed, Stream stream) {
    const int32_t safe_anchor = draft::sanitize_token_id(anchor_token, cfg_.mask_token_id);
    SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                 "dflash2::propose: anchor out of range");
    SEPPIA_CHECK(token_pos >= 0, "dflash2::propose: negative token_pos");
    const std::array<int32_t, 1> anchor_arr{safe_anchor};
    observe_tokens(anchor_arr);
    launch_draft(safe_anchor, nullptr, token_pos, temperature, seed, stream);
    return make_proposal(temperature > 0.0f);
}

draft::Proposal DFlash2::advance(std::span<const int32_t> verified_tokens,
                                 const int32_t* verified_tokens_dev,
                                 const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                 float temperature, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "dflash2::advance: verified_tokens is empty");
    SEPPIA_CHECK(first_verified_pos >= 1, "dflash2::advance: first_verified_pos must be >= 1");

    observe_tokens(verified_tokens);

    const int commit_rows = static_cast<int>(verified_tokens.size());
    const int commit_start = first_verified_pos - 1;
    const int next_pos = commit_start + commit_rows;
    last_stream_ = stream;

    if (verified_taps_bf16_dev == nullptr) {
        preprojected_taps_dev_ = nullptr;
        preprojected_rows_ = 0;
        preprojected_row_index_count_ = 0;
        length_ = next_pos;
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            launch_draft(0, verified_tokens_dev + (commit_rows - 1), next_pos, temperature, seed,
                         stream);
        } else {
            const int32_t safe_anchor =
                draft::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            launch_draft(safe_anchor, nullptr, next_pos, temperature, seed, stream);
        }
        return make_proposal(temperature > 0.0f);
    }

    const bool use_preproj = (preprojected_taps_dev_ == verified_taps_bf16_dev &&
                              commit_rows <= preprojected_rows_ && commit_rows <= ring_slots_ &&
                              ctx_kv_proj_dev_ != nullptr);
    if (use_preproj) {
        commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            launch_draft(0, verified_tokens_dev + (commit_rows - 1), next_pos, temperature, seed,
                         stream);
        } else {
            const int32_t safe_anchor =
                draft::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            launch_draft(safe_anchor, nullptr, next_pos, temperature, seed, stream);
        }
        return make_proposal(temperature > 0.0f);
    }
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;

    if (use_cuda_graphs_ && graph_ready_ && commit_rows <= cfg_.block_size &&
        commit_rows <= ring_slots_) {
        const bool use_tree = tree_mode_ && supports_tree_mode();
        const float eff_temp = (temperature > 0.0f) ? (temperature * k_draft_temp_scale) : 0.0f;
        const SuffixHint hint = suffix_hint_;
        suffix_hint_ = {};
        const std::size_t tap_stride =
            static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
        CUDA_CHECK(cudaMemcpyAsync(commit_taps_stage_dev_, verified_taps_bf16_dev,
                                   static_cast<std::size_t>(commit_rows) * tap_stride *
                                       sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            kernels::set_advance_params(params_dev_, 0, verified_tokens_dev + (commit_rows - 1),
                                        cfg_.mask_token_id, cfg_.block_size,
                                        static_cast<int64_t>(commit_start),
                                        static_cast<int64_t>(next_pos), eff_temp, stream,
                                        sampling_top_k_, sampling_top_p_, seed,
                                        use_tree ? tree_temp_ : 0.0f, tree_depth_decay_,
                                        tree_max_width_, hint);
        } else {
            const int32_t safe_anchor = draft::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            if (embed_on_host_) {
                reset_staged_embed_anchors(stream);
                const std::size_t row_bytes =
                    static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
                const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                         static_cast<std::size_t>(safe_anchor) * row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, anchor_row, row_bytes,
                                           cudaMemcpyHostToDevice, stream));
            }
            kernels::set_advance_params(params_dev_, safe_anchor, nullptr, cfg_.mask_token_id,
                                        cfg_.block_size, static_cast<int64_t>(commit_start),
                                        static_cast<int64_t>(next_pos), eff_temp, stream,
                                        sampling_top_k_, sampling_top_p_, seed,
                                        use_tree ? tree_temp_ : 0.0f, tree_depth_decay_,
                                        tree_max_width_, hint);
        }
        sync_active_shortlist(stream);
        commit_graphs_[static_cast<std::size_t>(commit_rows - 1)].launch(stream);
        if (use_tree) {
            ensure_tree_graph(stream);
            draft_tree_graphs_[static_cast<std::size_t>(active_tier_)].launch(stream);
        } else {
            draft_graphs_[static_cast<std::size_t>(active_tier_)].launch(stream);
        }
        length_ = next_pos;
        return make_proposal(eff_temp > 0.0f);
    }

    commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
    if (verified_tokens_dev != nullptr && !embed_on_host_) {
        launch_draft(0, verified_tokens_dev + (commit_rows - 1), next_pos, temperature, seed,
                     stream);
    } else {
        const int32_t safe_anchor = draft::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
        SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                     "dflash2::advance: anchor out of range");
        launch_draft(safe_anchor, nullptr, next_pos, temperature, seed, stream);
    }
    return make_proposal(temperature > 0.0f);
}

void DFlash2::finish_round(std::span<const int32_t> accepted_tokens,
                           const int32_t* accepted_tokens_dev,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream) {
    (void)accepted_tokens_dev;
    SEPPIA_CHECK(first_accepted_pos >= 1, "dflash2::finish_round: first_accepted_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr, "dflash2::finish_round: null verified taps");
    if (!accepted_tokens.empty()) observe_tokens(accepted_tokens);
    const int commit_rows = static_cast<int>(accepted_tokens.size()) + 1;
    const int commit_start = first_accepted_pos - 1;
    commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
}

draft::Proposal DFlash2::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    last_stream_ = stream;
    const int count = std::min(static_cast<int>(tokens.size()), max_tokens_);
    kernels::override_draft_tokens(params_dev_, tokens.data(), count, stream);
    draft::Proposal p = make_proposal(false);
    p.tree_spec_dev = nullptr;
    p.tree_spec_5_dev = nullptr;
    p.tree_meta_dev = nullptr;
    p.count_dev = nullptr;
    p.host_count = count;
    return p;
}

int DFlash2::cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset,
                                  float temperature, uint64_t seed, std::span<int32_t> out_tokens,
                                  std::span<float> out_confs, Stream stream) {
    if (params_dev_ == nullptr || cascade_io_pinned_.data() == nullptr || base_pos < 0 ||
        rope_offset <= 0 || out_tokens.empty() || out_confs.empty()) {
        return 0;
    }
    last_stream_ = stream;
    const int32_t safe_anchor = draft::sanitize_token_id(anchor_token, cfg_.mask_token_id);
    if (safe_anchor < 0 || safe_anchor >= cfg_.vocab_size) return 0;
    const float eff_temp = (temperature > 0.0f) ? (temperature * k_draft_temp_scale) : 0.0f;
    if (embed_on_host_) {
        reset_staged_embed_anchors(stream);
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                 static_cast<std::size_t>(safe_anchor) * row_bytes;
        CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, anchor_row, row_bytes, cudaMemcpyHostToDevice,
                                   stream));
    }
    sync_active_shortlist(stream);
    kernels::set_params(params_dev_, safe_anchor, nullptr, cfg_.mask_token_id, cfg_.block_size,
                        static_cast<int64_t>(base_pos), eff_temp, stream, sampling_top_k_,
                        sampling_top_p_, seed, 0.0f, tree_depth_decay_, tree_max_width_, {},
                        static_cast<int64_t>(rope_offset));
    if (use_cuda_graphs_ && graph_ready_) {
        draft_graphs_[static_cast<std::size_t>(active_tier_)].launch(stream);
    } else {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_draft_pass(c, active_tier_, false);
    }

    struct CascadeIoHost {
        int32_t count;
        int32_t tokens[k_max_block_size];
        float confs[k_max_block_size];
    };
    static_assert(sizeof(CascadeIoHost) <= 256);
    auto* host_io = reinterpret_cast<CascadeIoHost*>(cascade_io_pinned_.data());
    const int max_copy = std::min<int>({max_tokens_, k_max_block_size,
                                        static_cast<int>(out_tokens.size()),
                                        static_cast<int>(out_confs.size())});
    CUDA_CHECK(cudaMemcpyAsync(&host_io->count, &params_dev_->draft_count, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_io->tokens, params_dev_->draft_tokens,
                               static_cast<std::size_t>(max_copy) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_io->confs, params_dev_->draft_confidences,
                               static_cast<std::size_t>(max_copy) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);

    const int n = std::clamp(host_io->count, 0, max_copy);
    for (int i = 0; i < n; ++i) {
        out_tokens[static_cast<std::size_t>(i)] = host_io->tokens[i];
        out_confs[static_cast<std::size_t>(i)] = host_io->confs[i];
    }
    return n;
}

void DFlash2::set_sampling(int32_t top_k, float top_p) noexcept {
    sampling_top_k_ = top_k;
    sampling_top_p_ = top_p;
}

void DFlash2::set_tree_mode(bool enabled, float tree_temp, float depth_decay,
                            int max_width) noexcept {
    tree_mode_ = enabled && supports_tree_mode();
    tree_temp_ = tree_temp;
    tree_depth_decay_ = depth_decay;
    tree_max_width_ = max_width;
}

void DFlash2::set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept {
    suffix_hint_ = {};
    if (match_len <= 0 || tokens.empty()) return;
    const int n = std::min<int>(static_cast<int>(tokens.size()),
                                seppia::kernels::k_max_tree_nodes - 1);
    suffix_hint_.match_len = match_len;
    suffix_hint_.count = n;
    for (int i = 0; i < n; ++i) {
        suffix_hint_.tokens[i] = draft::sanitize_token_id(tokens[static_cast<std::size_t>(i)],
                                                          cfg_.mask_token_id);
    }
}

void DFlash2::save_checkpoint(Stream stream) {
    last_stream_ = stream;
    CUDA_CHECK(
        cudaMemcpyAsync(checkpoint_buf_, kv_ring_base_, kv_ring_bytes_, cudaMemcpyDeviceToDevice, stream));
    checkpoint_length_ = length_;
    ckpt_shortlist_ = {active_tier_, obs_count_, win_pos_, miss_mask_, hot_cursor_, hot_ring_};

    constexpr int32_t k_df2_meta_magic = 0x44463231;
    constexpr int32_t k_df2_meta_ver = 1;
    const int pruned_tiers = num_tiers_ > 1 ? (num_tiers_ - 1) : 0;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    ckpt_ctx_meta_.clear();
    ckpt_ctx_meta_.reserve(static_cast<std::size_t>(7 + pruned_tiers * (2 + hot_slots)));
    ckpt_ctx_meta_.push_back(k_df2_meta_magic);
    ckpt_ctx_meta_.push_back(k_df2_meta_ver);
    ckpt_ctx_meta_.push_back(checkpoint_length_);
    ckpt_ctx_meta_.push_back(pruned_tiers);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.active_tier);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.obs_count);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.win_pos);
    for (int t = 0; t < pruned_tiers; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        ckpt_ctx_meta_.push_back(static_cast<int32_t>(ckpt_shortlist_.miss_mask[tu]));
        ckpt_ctx_meta_.push_back(ckpt_shortlist_.hot_cursor[tu]);
        const auto& ring = ckpt_shortlist_.hot_ring[tu];
        ckpt_ctx_meta_.insert(ckpt_ctx_meta_.end(), ring.begin(), ring.begin() + hot_slots);
    }
    has_checkpoint_ = true;
}

void DFlash2::restore_checkpoint(Stream stream) {
    last_stream_ = stream;
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    SEPPIA_CHECK(has_checkpoint_, "dflash2::restore_checkpoint: no saved checkpoint");
    CUDA_CHECK(
        cudaMemcpyAsync(kv_ring_base_, checkpoint_buf_, kv_ring_bytes_, cudaMemcpyDeviceToDevice, stream));
    length_ = checkpoint_length_;
    active_tier_ = ckpt_shortlist_.active_tier;
    obs_count_ = ckpt_shortlist_.obs_count;
    win_pos_ = ckpt_shortlist_.win_pos;
    miss_mask_ = ckpt_shortlist_.miss_mask;
    hot_cursor_ = ckpt_shortlist_.hot_cursor;
    hot_ring_ = ckpt_shortlist_.hot_ring;
    rebuild_hot_mask();
}

std::vector<ConstDeviceSpan> DFlash2::checkpoint_read_spans() const {
    return {ConstDeviceSpan{checkpoint_buf_, kv_ring_bytes_, 0, 1}};
}

std::vector<DeviceSpan> DFlash2::checkpoint_write_spans() {
    return {DeviceSpan{checkpoint_buf_, kv_ring_bytes_, 0, 1}};
}

std::span<const int32_t> DFlash2::context_tokens() const noexcept { return ckpt_ctx_meta_; }

bool DFlash2::parse_checkpoint_meta(std::span<const int32_t> ctx_tokens, int& out_length,
                                    ShortlistState& out_state) const noexcept {
    constexpr int32_t k_df2_meta_magic = 0x44463231;
    constexpr int32_t k_df2_meta_ver = 1;
    const int expected_pruned = num_tiers_ > 1 ? (num_tiers_ - 1) : 0;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    const int id_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    const std::size_t expected_size =
        static_cast<std::size_t>(7 + expected_pruned * (2 + hot_slots));
    if (ctx_tokens.size() != expected_size) return false;
    if (ctx_tokens[0] != k_df2_meta_magic || ctx_tokens[1] != k_df2_meta_ver) return false;
    const int ckpt_len = ctx_tokens[2];
    const int pruned = ctx_tokens[3];
    const int tier = ctx_tokens[4];
    const int obs = ctx_tokens[5];
    const int win = ctx_tokens[6];
    if (ckpt_len < 0 || pruned != expected_pruned) return false;
    if (tier < 0 || tier >= std::max(1, num_tiers_)) return false;
    if (obs < 0 || obs > 32 || win < 0 || win >= 32) return false;

    ShortlistState parsed{};
    parsed.active_tier = tier;
    parsed.obs_count = obs;
    parsed.win_pos = win;
    std::size_t off = 7;
    for (int t = 0; t < pruned; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        parsed.miss_mask[tu] = static_cast<uint32_t>(ctx_tokens[off++]);
        const int cur = ctx_tokens[off++];
        if (cur < 0 || cur >= hot_slots) return false;
        parsed.hot_cursor[tu] = cur;
        for (int s = 0; s < hot_slots; ++s) {
            const int32_t id = ctx_tokens[off++];
            if (id < -1 || id >= id_limit) return false;
            parsed.hot_ring[tu][static_cast<std::size_t>(s)] = id;
        }
    }
    out_length = ckpt_len;
    out_state = parsed;
    return true;
}

bool DFlash2::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    int dummy_len = 0;
    ShortlistState dummy_state{};
    return parse_checkpoint_meta(ctx_tokens, dummy_len, dummy_state);
}

bool DFlash2::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    last_stream_ = stream;
    int parsed_len = 0;
    ShortlistState parsed_state{};
    if (!parse_checkpoint_meta(ctx_tokens, parsed_len, parsed_state)) return false;
    checkpoint_length_ = parsed_len;
    ckpt_shortlist_ = parsed_state;
    ckpt_ctx_meta_.assign(ctx_tokens.begin(), ctx_tokens.end());
    has_checkpoint_ = true;
    return true;
}

std::unique_ptr<draft::Drafter> make_dflash2(const draft::Settings& settings,
                                             const gpu::Facts& facts, bool use_cuda_graphs,
                                             const std::filesystem::path& model_path,
                                             const draft::SharedWeights& shared_weights,
                                             int max_ctx_tokens, Stream stream) {
    return std::make_unique<DFlash2>(settings, facts, use_cuda_graphs, model_path, shared_weights,
                                     max_ctx_tokens, stream);
}

std::unique_ptr<draft::Drafter> make_hybrid_dflash2(const draft::Settings& settings,
                                                    const gpu::Facts& facts, bool use_cuda_graphs,
                                                    const std::filesystem::path& model_path,
                                                    const draft::SharedWeights& shared_weights,
                                                    int max_ctx_tokens, Stream stream) {
    return std::make_unique<HybridDFlash2>(settings, facts, use_cuda_graphs, model_path,
                                           shared_weights, max_ctx_tokens, stream);
}

}
