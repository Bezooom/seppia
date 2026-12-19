#include "models/nemochonk/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/weight_helpers.h"
#include "models/nemochonk/kernels.h"
#include "seppia/vram.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

kv::Format resolve_mtp_kv_format(kv::Format trunk_fmt, bool has_fp8) noexcept {
    if (kv::is_sealed(trunk_fmt)) {
        return has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    }
    return trunk_fmt;
}

bool can_pack_draft_q4_0(const weights::Dense& src) noexcept {
    if (src.data == nullptr || src.rows <= 0 || src.cols <= 0 || (src.cols % 32) != 0) return false;
    if (src.layout != weights::DenseLayout::row_major || src.row_map != nullptr) return false;
    switch (src.format) {
        case weights::DenseFormat::bf16:
        case weights::DenseFormat::mxfp8:
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::q8_0:
            return true;
        default:
            return false;
    }
}

}  // namespace

MtpDrafter::MtpDrafter(NemochonkRuntime& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      weights_(load_mtp_weights(rt, settings, rt.stream())),
      kv_fmt_(resolve_mtp_kv_format(rt.kv_format(), rt.facts().has_fp8)) {
    const int req_depth =
        settings.max_tokens_explicit && settings.max_tokens > 0
            ? settings.max_tokens
            : (weights_->cfg.depth > 0 ? weights_->cfg.depth : k_mtp_default_depth);
    max_steps_ = std::clamp(req_depth, 1, k_max_decode_m - 1);
    active_steps_ = max_steps_;
    max_tokens_explicit_ = settings.max_tokens_explicit;
    min_confidence_ = settings.min_confidence;
    min_confidence_explicit_ = settings.min_confidence_explicit;
    uint64_t fp = math::hash_combine(weights_->hash, static_cast<uint64_t>(max_steps_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(kv_fmt_));
    fingerprint_hash_ = fp;
    alloc_kv_and_buffers(std::max(max_ctx_tokens, 64), rt.stream());
}

MtpDrafter::~MtpDrafter() noexcept = default;

void MtpDrafter::set_active_steps(int steps) noexcept {
    active_steps_ = std::clamp(steps, 0, max_steps_);
}

void MtpDrafter::sync_last_hidden(const uint16_t* h_dev, int token_pos, int32_t token_id,
                                  Stream stream) {
    if (token_pos >= 0) {
        if (static_cast<int>(ctx_tokens_.size()) <= token_pos) {
            ctx_tokens_.resize(static_cast<std::size_t>(token_pos + 1), 0);
        }
        ctx_tokens_[static_cast<std::size_t>(token_pos)] = token_id;
        kv_pos_ = token_pos;
    }
    if (h_dev == nullptr) {
        has_last_h_ = false;
        return;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_last_h_, h_dev, row_bytes, cudaMemcpyDeviceToDevice, stream));
    has_last_h_ = true;
}

void MtpDrafter::alloc_kv_and_buffers(int max_ctx_tokens, Stream stream) {
    max_ctx_ = max_ctx_tokens;
    const ModelConfig& m = rt_.config();
    const KvLayerBytes kb = single_layer_kv_bytes(kv_fmt_, max_ctx_, m);

    Bump b;
    const std::size_t k_off = model::bump_offset(b, kb.k);
    const std::size_t v_off = model::bump_offset(b, kb.v);
    const std::size_t aux_off = kb.aux > 0 ? model::bump_offset(b, kb.aux) : 0;
    const std::size_t pool_off = weights_->has_indexer ? model::bump_offset(b, kb.pool) : 0;

    kv_total_bytes_ = b.offset;
    kv_arena_ = cuda::Arena(kv_total_bytes_);
    CUDA_CHECK(cudaMemsetAsync(kv_arena_.data(), 0, kv_total_bytes_, stream));
    auto* base = static_cast<std::byte*>(kv_arena_.data());
    kv_k_ = base + k_off;
    kv_v_ = base + v_off;
    kv_aux_ = kb.aux > 0 ? (base + aux_off) : nullptr;
    idx_k_pool_ = weights_->has_indexer ? reinterpret_cast<uint8_t*>(base + pool_off) : nullptr;

    Bump ib;
    const std::size_t ptok_off = model::bump_offset(ib, k_max_decode_m * sizeof(int32_t));
    const std::size_t pcnt_off = model::bump_offset(ib, sizeof(int32_t));
    const std::size_t prob_off = model::bump_offset(ib, sizeof(float));
    const std::size_t lh_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t clh_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t sh0_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t sh1_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t stok_off = model::bump_offset(ib, k_max_decode_m * sizeof(int32_t));
    const std::size_t spos_off = model::bump_offset(ib, k_max_decode_m * 2u * sizeof(int64_t));
    const std::size_t slog_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.vocab_size) * sizeof(float));
    io_arena_ = cuda::Arena(ib.offset);
    CUDA_CHECK(cudaMemsetAsync(io_arena_.data(), 0, ib.offset, stream));
    auto* ibase = static_cast<std::byte*>(io_arena_.data());
    dev_prop_tokens_ = reinterpret_cast<int32_t*>(ibase + ptok_off);
    dev_prop_count_ = reinterpret_cast<int32_t*>(ibase + pcnt_off);
    dev_step_prob_ = reinterpret_cast<float*>(ibase + prob_off);
    dev_last_h_ = reinterpret_cast<__nv_bfloat16*>(ibase + lh_off);
    dev_ckpt_last_h_ = reinterpret_cast<__nv_bfloat16*>(ibase + clh_off);
    dev_step_h_[0] = reinterpret_cast<__nv_bfloat16*>(ibase + sh0_off);
    dev_step_h_[1] = reinterpret_cast<__nv_bfloat16*>(ibase + sh1_off);
    dev_step_tok_ = reinterpret_cast<int32_t*>(ibase + stok_off);
    dev_step_pos_ = reinterpret_cast<int64_t*>(ibase + spos_off);
    dev_logits_ = reinterpret_cast<float*>(ibase + slog_off);

    const std::size_t h_tok_b = math::align_up(sizeof(int32_t) * k_max_decode_m, k_align);
    const std::size_t h_cnt_b = math::align_up(sizeof(int32_t), k_align);
    const std::size_t h_pos_b = math::align_up(sizeof(int64_t) * k_max_decode_m * 2u, k_align);
    const std::size_t h_prob_b = math::align_up(sizeof(float), k_align);
    auto hpin = cuda::try_pin(h_tok_b + h_cnt_b + h_pos_b + h_prob_b);
    SEPPIA_CHECK(hpin.has_value(), "nemochonk::mtp: failed to pin host IO buffer");
    host_io_pinned_ = std::move(*hpin);
    auto* hp = static_cast<std::byte*>(host_io_pinned_.data());
    host_step_tok_ = reinterpret_cast<int32_t*>(hp);
    hp += h_tok_b;
    host_prop_count_ = reinterpret_cast<int32_t*>(hp);
    hp += h_cnt_b;
    host_step_pos_ = reinterpret_cast<int64_t*>(hp);
    hp += h_pos_b;
    host_step_prob_ = reinterpret_cast<float*>(hp);
    cuda::sync_setup(stream);
}

void MtpDrafter::ensure_prompt_tok_cap(int tokens) {
    if (tokens <= prompt_tok_cap_ && dev_prompt_toks_ != nullptr) return;
    const int cap = std::max(tokens, 64);
    prompt_tok_arena_ = cuda::Arena(static_cast<std::size_t>(cap) * sizeof(int32_t));
    dev_prompt_toks_ = static_cast<int32_t*>(prompt_tok_arena_.data());
    prompt_tok_cap_ = cap;
}

const weights::Dense& MtpDrafter::ensure_draft_lm_head(Stream stream) {
    if (draft_lm_head_.data != nullptr) return draft_lm_head_;
    if (draft_head_q4_attempted_) return rt_.weights().lm_head;
    draft_head_q4_attempted_ = true;

    const weights::Dense& src = rt_.weights().lm_head;
    if (!can_pack_draft_q4_0(src)) return src;

    const std::size_t n_blocks =
        static_cast<std::size_t>(src.rows) * static_cast<std::size_t>(src.cols / 32);
    const std::size_t need_bytes = n_blocks * 18u;
    const std::size_t usable = vram::usable_bytes_above_floor(
        -1, rt_.runtime_cfg().vram_floor_bytes + (std::size_t{256} << 20));
    if (usable < need_bytes) {
        perf::state().note("mtp_q4_head_oom", "nemochonk::mtp: Q4_0 draft head skipped (low VRAM)");
        return src;
    }

    draft_head_q4_arena_ = cuda::Arena(need_bytes);
    kernels::dense::pack_dense_to_q4_0(src, draft_head_q4_arena_.data(), stream);
    weights::Dense d{};
    d.data = draft_head_q4_arena_.data();
    d.rows = src.rows;
    d.cols = src.cols;
    d.format = weights::DenseFormat::q4_0;
    d.layout = weights::DenseLayout::row_major;
    draft_lm_head_ = d;
    draft_head_q4_bytes_ = need_bytes;
    return draft_lm_head_;
}

draft::Proposal MtpDrafter::proposal_buffers() const noexcept {
    draft::Proposal p{};
    p.tokens_dev = dev_prop_tokens_;
    p.count_dev = dev_prop_count_;
    p.max_tokens = active_steps_;
    p.host_count = active_steps_;
    return p;
}

void MtpDrafter::reset(Stream stream) {
    kv_pos_ = 0;
    ctx_tokens_.clear();
    has_last_h_ = false;
    if (kv_arena_.data() != nullptr && kv_total_bytes_ > 0) {
        CUDA_CHECK(cudaMemsetAsync(kv_arena_.data(), 0, kv_total_bytes_, stream));
    }
}

void MtpDrafter::reset_slot(int32_t slot_id, Stream stream) {
    if (slot_id == 0) reset(stream);
}

void MtpDrafter::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    if (slot_id != 0) return;
    if (prefix_tokens <= 0) {
        reset(stream);
        return;
    }
    if (static_cast<int>(ctx_tokens_.size()) > prefix_tokens) {
        ctx_tokens_.resize(static_cast<std::size_t>(prefix_tokens));
    }
    kv_pos_ = std::max(0, prefix_tokens - 1);
    const State& st = rt_.state();
    if (!st.prev_chunk_last_pos.empty() && st.prev_chunk_last_pos[0] == prefix_tokens - 1 &&
        st.prev_chunk_last_h != nullptr) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(dev_last_h_, st.prev_chunk_last_h, row_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        has_last_h_ = true;
    } else {
        has_last_h_ = false;
    }
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                              const uint16_t* taps_bf16_dev, Stream stream) {
    if (slot_id != 0) return;
    note_prompt(tokens, taps_bf16_dev, start_pos, stream);
}

void MtpDrafter::emit_single_step(nn::Ctx& c, const int32_t* tok_dev,
                                  const __nv_bfloat16* h_in_dev, int rows, int pos0,
                                  const int64_t* pos_dev, bool is_prefill, bool sparse_dsa,
                                  __nv_bfloat16* h_out_dev, float* logits_out, int32_t* argmax_out,
                                  bool use_pruned_argmax, const weights::Dense* lm_head_override,
                                  int dsa_horizon_blocks) {
    auto sc = c.scope();
    const ModelConfig& m = rt_.config();
    const ArchConfig& arch = rt_.arch();
    const int dim = m.hidden;

    const bool keys_only = (weights_->cfg.n_layers == 1 && h_out_dev == nullptr &&
                            logits_out == nullptr && argmax_out == nullptr);

    auto emb = c.alloc<__nv_bfloat16>(rows, dim);
    if (rt_.weights().embed_on_host) {
        if (!c.is_measuring()) {
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(emb.data, rt_.state().dev_embed_stage, bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    } else {
        nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward(
            c, tok_dev, rows, emb);
    }

    const __nv_bfloat16* e_cat = emb.data;
    nn::Tensor<__nv_bfloat16> e_norm{};
    if (weights_->cfg.norm_strategy == MtpNormStrategy::megatron && weights_->enorm != nullptr) {
        e_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->enorm, m.rms_norm_eps}.forward(c, emb, e_norm);
        e_cat = e_norm.data;
    }

    const __nv_bfloat16* h_cat = h_in_dev;
    nn::Tensor<__nv_bfloat16> h_norm{};
    if (weights_->cfg.norm_strategy == MtpNormStrategy::megatron && weights_->hnorm != nullptr) {
        h_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->hnorm, m.rms_norm_eps}.forward(
            c, nn::Tensor<const __nv_bfloat16>{h_in_dev, rows, dim}, h_norm);
        h_cat = h_norm.data;
    }

    auto eh_cat = c.alloc<__nv_bfloat16>(rows, 2 * dim);
    if (!c.is_measuring()) {
        kernels_nc::concat_bf16_rows(e_cat, h_cat, eh_cat.data, rows, dim, c.stream);
    }

    auto x = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Linear{weights_->eh_proj, nullptr, &rt_.facts(), &rt_.paths()}.forward(c, eh_cat, x);

    nn::Tensor<__nv_bfloat16> x_moe_pre{};
    const bool pre_moe_shortcut = !keys_only && weights_->cfg.is_moe && weights_->cfg.shortcut_moe &&
                                  weights_->ffn_pre_exp_norm != nullptr;
    if (pre_moe_shortcut) {
        x_moe_pre = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->ffn_pre_exp_norm, m.rms_norm_eps}.forward(
            c, x, x_moe_pre);
    }

    auto x_attn = c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->attn_norm, m.rms_norm_eps}.forward(c, x, x_attn);

    const std::size_t n_slices = weights_->dsa.in_proj.slices.size();
    std::vector<__nv_bfloat16*> sl(n_slices, nullptr);
    weights_->dsa.in_proj.forward(c, x_attn, rt_.facts(), rt_.paths(), sl, 0);
    const __nv_bfloat16* const q = sl[0];
    const __nv_bfloat16* const k = sl[1];
    const __nv_bfloat16* const v = sl[2];

    const kernels::attn::GqaShape gshape{m.q_heads, m.kv_heads, m.head_dim};
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));
    const int idx_h = weights_->cfg.dsa_heads > 0 ? weights_->cfg.dsa_heads : m.indexer_q_heads;
    const int idx_d = weights_->cfg.dsa_head_dim > 0 ? weights_->cfg.dsa_head_dim : m.indexer_head_dim;
    const int idx_budget = weights_->cfg.dsa_topk > 0 ? weights_->cfg.dsa_topk : m.indexer_budget;

    if (!c.is_measuring()) {
        kernels::attn::GqaPackKv pk{
            .format = kv_fmt_,
            .k = k,
            .v = v,
            .tokens = rows,
            .pos0 = pos0,
            .pos_dev = pos_dev,
            .k_cache = kv_k_,
            .v_cache = kv_v_,
            .aux_cache = kv_aux_,
            .shape = gshape,
        };
        if (weights_->has_indexer && n_slices >= 5) {
            kernels::attn::QsaIndexAppend ap{
                .k_raw = sl[3],
                .k_norm_weight = weights_->dsa.idx_k_norm_w,
                .norm_eps = weights_->cfg.dsa_norm_eps,
                .rotary_dim = 0,
                .rope_theta = m.rope_theta,
                .head_dim = idx_d,
                .compress_ratio = 1,
                .tokens = rows,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .k_raw_tail = nullptr,
                .k_pool_fp8 = idx_k_pool_,
                .save_tail = false,
                .k_norm_bias = weights_->dsa.idx_k_norm_b,
            };
            kernels::attn::gqa_pack_and_index_append(pk, ap, c.stream);
        } else {
            kernels::attn::gqa_pack_kv(pk, c.stream);
        }
    }

    if (keys_only) return;

    int32_t* selected_blocks_ptr = nullptr;
    int top_blocks = 0;
    if (weights_->has_indexer && sparse_dsa && n_slices >= 5) {
        top_blocks = idx_budget;
        const float idx_score_scale =
            1.0f / std::sqrt(static_cast<float>(idx_d) * static_cast<float>(idx_h));
        auto q_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::LayerNorm<__nv_bfloat16, float>{weights_->dsa.idx_q_norm_w, weights_->dsa.idx_q_norm_b,
                                            weights_->cfg.dsa_norm_eps}
            .forward(c, x_attn, q_norm);
        auto q_idx = c.alloc<__nv_bfloat16>(rows, idx_h * idx_d);
        nn::Linear{weights_->dsa.idx_wq_b, nullptr, &rt_.facts(), &rt_.paths()}.forward(
            c, q_norm, q_idx);
        auto sel_blocks = c.alloc<int32_t>(rows, top_blocks);
        auto sel_counts = c.alloc<int32_t>(rows, 1);
        selected_blocks_ptr = sel_blocks.data;

        const int eff_horizon =
            (dsa_horizon_blocks > 0 && !c.is_measuring())
                ? std::min(dsa_horizon_blocks, max_ctx_)
                : max_ctx_;
        if (is_prefill) {
            const int sub = std::min(rows, k_dsa_select_subchunk);
            const std::size_t sbytes = kernels::attn::qsa_index_select_scratch_bytes(sub, eff_horizon);
            auto sel_ws = c.alloc_ws(sbytes);
            if (!c.is_measuring()) {
                const int q_idx_stride = idx_h * idx_d;
                for (int off = 0; off < rows; off += sub) {
                    const int cur = std::min(sub, rows - off);
                    kernels::attn::QsaIndexSelect sa{
                        .q_idx = q_idx.data + static_cast<std::size_t>(off) * q_idx_stride,
                        .k_pool_fp8 = idx_k_pool_,
                        .m = cur,
                        .q_heads = idx_h,
                        .head_dim = idx_d,
                        .compress_ratio = 1,
                        .budget_tokens = idx_budget,
                        .pos0 = static_cast<int64_t>(pos0 + off),
                        .pos_dev = nullptr,
                        .max_blocks = eff_horizon,
                        .scratch = sel_ws.data,
                        .scratch_bytes = sel_ws.bytes,
                        .selected_blocks =
                            sel_blocks.data + static_cast<std::size_t>(off) * top_blocks,
                        .selected_counts = sel_counts.data + off,
                        .tree_mode = false,
                        .sort_output = false,
                        .q_weights_bf16 =
                            reinterpret_cast<const uint16_t*>(sl[4] + static_cast<std::size_t>(off) * idx_h),
                        .score_scale = idx_score_scale,
                    };
                    kernels::attn::qsa_index_select(sa, c.stream);
                }
            }
        } else {
            const std::size_t sbytes =
                kernels::attn::qsa_index_select_scratch_bytes(rows, eff_horizon);
            auto sel_ws = c.alloc_ws(sbytes);
            if (!c.is_measuring()) {
                kernels::attn::QsaIndexSelect sa{
                    .q_idx = q_idx.data,
                    .k_pool_fp8 = idx_k_pool_,
                    .m = rows,
                    .q_heads = idx_h,
                    .head_dim = idx_d,
                    .compress_ratio = 1,
                    .budget_tokens = idx_budget,
                    .pos0 = pos0,
                    .pos_dev = pos_dev,
                    .max_blocks = eff_horizon,
                    .scratch = sel_ws.data,
                    .scratch_bytes = sel_ws.bytes,
                    .selected_blocks = sel_blocks.data,
                    .selected_counts = sel_counts.data,
                    .tree_mode = false,
                    .sort_output = false,
                    .q_weights_bf16 = reinterpret_cast<const uint16_t*>(sl[4]),
                    .score_scale = idx_score_scale,
                };
                kernels::attn::qsa_index_select(sa, c.stream);
            }
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(rows, m.q_heads * m.head_dim);
    if (is_prefill) {
        const int kv_len = pos0 + rows;
        const std::size_t ws_b = kernels::attn::gqa_prefill_scratch_bytes(kv_fmt_, kv_len, gshape);
        auto pf_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaPrefill pf{
                .q = q,
                .format = kv_fmt_,
                .k_cache = kv_k_,
                .v_cache = kv_v_,
                .aux_cache = kv_aux_,
                .tokens = rows,
                .pos0 = pos0,
                .kv_len = kv_len,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = 1,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .out = attn_out.data,
                .shape = gshape,
                .scratch = pf_ws.data,
                .scratch_bytes = pf_ws.bytes,
            };
            kernels::attn::gqa_prefill(pf, c.stream);
        }
    } else {
        const std::size_t ws_b = kernels::attn::gqa_decode_scratch_bytes(rows, gshape);
        auto dec_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaDecode dec{
                .q = q,
                .m = rows,
                .format = kv_fmt_,
                .k_cache = kv_k_,
                .v_cache = kv_v_,
                .aux_cache = kv_aux_,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .max_ctx_tokens = max_ctx_,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = 1,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .scratch = dec_ws.data,
                .scratch_bytes = dec_ws.bytes,
                .out = attn_out.data,
                .shape = gshape,
                .sms = rt_.facts().sms,
            };
            (void)kernels::attn::gqa_decode(dec, c.stream);
        }
    }

    auto o_proj = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Linear{weights_->dsa.wo, nullptr, &rt_.facts(), &rt_.paths()}.forward(c, attn_out, o_proj);
    nn::add_inplace(c, x, o_proj);

    auto x_ffn = c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->ffn_norm, m.rms_norm_eps}.forward(c, x, x_ffn);

    if (weights_->cfg.is_moe) {
        auto shared_out = c.alloc<__nv_bfloat16>(rows, dim);
        auto routed_out = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Tensor<const __nv_bfloat16> x_routed = pre_moe_shortcut ? x_moe_pre : x_ffn;
        rt_.run_latent_moe_exec(c, weights_->moe, x_ffn, x_routed, shared_out, routed_out, rows,
                                is_prefill);
        nn::add_inplace(c, x, shared_out);
        nn::add_inplace(c, x, routed_out);
    } else {
        auto ffn_out = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Mlp dense_mlp{
            .fc1 = nn::Linear{weights_->dense_ffn.w1, nullptr, &rt_.facts(), &rt_.paths()},
            .up = {},
            .fc2 = nn::Linear{weights_->dense_ffn.w2, nullptr, &rt_.facts(), &rt_.paths()},
            .act = nn::Activation::squared_relu_tanh,
            .chunk_rows = 4096,
            .act_clamp = arch.act_clamp,
        };
        dense_mlp.forward(c, x_ffn, ffn_out);
        nn::add_inplace(c, x, ffn_out);
    }

    nn::Tensor<__nv_bfloat16> h_final =
        h_out_dev != nullptr ? nn::Tensor<__nv_bfloat16>{h_out_dev, rows, dim}
                             : c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->out_norm, m.rms_norm_eps}.forward(c, x, h_final);

    if (use_pruned_argmax && argmax_out != nullptr && rt_.state().pruned_unembed.ready &&
        lm_head_override == nullptr) {
        if (!c.is_measuring()) {
            const auto h = rt_.state().pruned_unembed.handle();
            kernels::head::pruned::argmax(h_final.data, rows, h.weights, h.index, argmax_out, h.ws,
                                          c.stream, nullptr, arch.softmax_tanh_gating);
        }
        return;
    }

    if (logits_out != nullptr) {
        const weights::Dense& head_w =
            lm_head_override != nullptr ? *lm_head_override : rt_.weights().lm_head;
        nn::Tensor<float> lout{logits_out, rows, m.vocab_size};
        nn::LmHead{head_w, &rt_.facts(), &rt_.paths()}.forward(c, h_final, lout);
        if (!c.is_measuring() && arch.softmax_tanh_gating > 0.0f) {
            kernels_nc::apply_logit_softcap_f32(lout.data, lout.numel(), arch.softmax_tanh_gating,
                                                c.stream);
        }
        if (argmax_out != nullptr && !c.is_measuring()) {
            const State& st = rt_.state();
            const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                               st.head_counters, st.head_counter_bytes};
            nn::Sampler{}.argmax(c, lout, argmax_out, m.vocab_size, hws);
        }
    }
}

void MtpDrafter::feed_pairs(const int32_t* tok_dev, const __nv_bfloat16* h_dev, int count,
                            int start_kv_pos, bool is_prefill, Stream stream) {
    if (count <= 0 || start_kv_pos + count > max_ctx_) return;
    State& st = rt_.state_mut();
    void* scratch = is_prefill && st.prefill_scratch.data() != nullptr ? st.prefill_scratch.data()
                                                                       : st.decode_scratch.data();
    const std::size_t cap = is_prefill && st.prefill_scratch.data() != nullptr
                                ? st.prefill_scratch.capacity_bytes()
                                : st.decode_scratch.capacity_bytes();
    nn::Ctx c = nn::Ctx::over(scratch, cap, stream);
    const bool sparse = weights_->has_indexer && (start_kv_pos + count > rt_.config().indexer_budget);
    emit_single_step(c, tok_dev, h_dev, count, start_kv_pos, nullptr, is_prefill, sparse, nullptr,
                     nullptr, nullptr, false);
    kv_pos_ = start_kv_pos + count;
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0) return;

    if (static_cast<int>(ctx_tokens_.size()) < start_token_pos + n) {
        ctx_tokens_.resize(static_cast<std::size_t>(start_token_pos + n), 0);
    }
    std::copy(tokens.begin(), tokens.end(),
              ctx_tokens_.begin() + static_cast<std::ptrdiff_t>(start_token_pos));

    if (taps_bf16_dev == nullptr) return;

    const ModelConfig& m = rt_.config();
    const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);

    if (start_token_pos > 0 && has_last_h_) {
        const int32_t t0 = tokens[0];
        *host_step_tok_ = t0;
        CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, std::span<const int32_t>(host_step_tok_, 1),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1, m.hidden});
        }
        feed_pairs(dev_step_tok_, dev_last_h_, 1, start_token_pos - 1, false, stream);
    }

    if (n > 1) {
        const int pairs = n - 1;
        ensure_prompt_tok_cap(pairs);
        CUDA_CHECK(cudaMemcpyAsync(dev_prompt_toks_, tokens.data() + 1,
                                   static_cast<std::size_t>(pairs) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (rt_.weights().embed_on_host) {
            const int chunk_cap = std::min(pairs, k_max_step_rows);
            for (int off = 0; off < pairs; off += chunk_cap) {
                const int cur = std::min(chunk_cap, pairs - off);
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(
                        ec,
                        tokens.subspan(static_cast<std::size_t>(1 + off),
                                       static_cast<std::size_t>(cur)),
                        nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, cur, m.hidden});
                feed_pairs(dev_prompt_toks_ + off,
                           h_ptr + static_cast<std::size_t>(off) * static_cast<std::size_t>(m.hidden),
                           cur, start_token_pos + off, cur > k_max_decode_m, stream);
            }
        } else {
            feed_pairs(dev_prompt_toks_, h_ptr, pairs, start_token_pos,
                       pairs > k_max_decode_m, stream);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(
        dev_last_h_,
        h_ptr + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(m.hidden), row_bytes,
        cudaMemcpyDeviceToDevice, stream));
    has_last_h_ = true;
}

void MtpDrafter::run_propose_chain(int32_t anchor_token, int base_kv_pos, int steps,
                                   float temperature, uint64_t seed, Stream stream) {
    if (steps <= 0 || !has_last_h_ || base_kv_pos + steps > max_ctx_) {
        *host_prop_count_ = 0;
        CUDA_CHECK(cudaMemcpyAsync(dev_prop_count_, host_prop_count_, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        return;
    }

    const ModelConfig& m = rt_.config();
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_step_h_[0], dev_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    *host_step_tok_ = anchor_token;
    CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    const bool sparse = weights_->has_indexer && (base_kv_pos + steps > m.indexer_budget);
    const uint8_t h_bucket = sparse ? pick_dsa_horizon_bucket(base_kv_pos + steps, max_ctx_) : 0;
    const int dsa_horizon = sparse ? dsa_horizon_from_bucket(h_bucket, max_ctx_) : 0;
    const bool early_stop = (min_confidence_explicit_ && min_confidence_ > 0.0f &&
                             temperature <= 0.0f);

    if (early_stop) {
        const weights::Dense& head_w = ensure_draft_lm_head(stream);
        const bool is_q4_head = (head_w.format == weights::DenseFormat::q4_0);
        int actual_steps = 0;
        float cum_p = 1.0f;
        int32_t cur_tok = anchor_token;
        for (int d = 0; d < steps; ++d) {
            if (rt_.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(ec, std::span<const int32_t>(&cur_tok, 1),
                                  nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1,
                                                            m.hidden});
            }
            *host_step_tok_ = cur_tok;
            CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            host_step_pos_[0] = static_cast<int64_t>(base_kv_pos + d);
            host_step_pos_[1] = static_cast<int64_t>(base_kv_pos + d);
            CUDA_CHECK(cudaMemcpyAsync(dev_step_pos_, host_step_pos_, 2u * sizeof(int64_t),
                                       cudaMemcpyHostToDevice, stream));

            const bool use_step_graph = rt_.graphs_enabled() && !rt_.weights().embed_on_host;
            if (use_step_graph) {
                StepGraphKey key{};
                key.bucket_rows = 1;
                key.bucket_slots = 1;
                key.head_kind = StepHeadKind::dense_logits;
                key.step_kind = StepKind::mtp_propose;
                key.flags = (sparse ? static_cast<uint16_t>(k_step_mtp_sparse) : uint16_t{0}) |
                            (is_q4_head ? static_cast<uint16_t>(k_step_mtp_q4_head) : uint16_t{0}) |
                            static_cast<uint16_t>(k_step_mtp_early_stop);
                key.mtp_steps = static_cast<uint8_t>(1 + (d & 1));
                key.dsa_horizon_bucket = h_bucket;
                rt_.run_or_replay_step(key, [&](nn::Ctx& c) {
                    emit_single_step(c, dev_step_tok_, dev_step_h_[d & 1], 1, base_kv_pos + d,
                                     dev_step_pos_, false, sparse, dev_step_h_[(d + 1) & 1],
                                     dev_logits_, nullptr, false, &head_w, dsa_horizon);
                });
            } else {
                nn::Ctx c = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                          rt_.state().decode_scratch.capacity_bytes(), stream);
                emit_single_step(c, dev_step_tok_, dev_step_h_[d & 1], 1, base_kv_pos + d,
                                 dev_step_pos_, false, sparse, dev_step_h_[(d + 1) & 1],
                                 dev_logits_, nullptr, false, &head_w, dsa_horizon);
            }
            kernels_nc::argmax_and_max_prob_f32(dev_logits_, m.vocab_size, dev_prop_tokens_ + d,
                                                dev_step_prob_, stream);
            CUDA_CHECK(cudaMemcpyAsync(rt_.state().host_out_token_pinned, dev_prop_tokens_ + d,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(host_step_prob_, dev_step_prob_, sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            cur_tok = *rt_.state().host_out_token_pinned;
            const float p_j = *host_step_prob_;
            cum_p *= p_j;
            ++actual_steps;
            if (p_j < min_confidence_ || cum_p < min_confidence_) break;
        }
        *host_prop_count_ = actual_steps;
        CUDA_CHECK(cudaMemcpyAsync(dev_prop_count_, host_prop_count_, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        return;
    }

    const bool use_graph = rt_.graphs_enabled() && !rt_.weights().embed_on_host &&
                           temperature <= 0.0f;
    if (use_graph) {
        for (int d = 0; d < steps; ++d) {
            host_step_pos_[2 * d] = static_cast<int64_t>(base_kv_pos + d);
            host_step_pos_[2 * d + 1] = static_cast<int64_t>(base_kv_pos + d);
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_step_pos_, host_step_pos_,
                                   static_cast<std::size_t>(steps) * 2u * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream));
        StepGraphKey key{};
        key.bucket_rows = 1;
        key.bucket_slots = 1;
        key.head_kind = rt_.state().pruned_unembed.ready ? StepHeadKind::pruned_argmax
                                                         : StepHeadKind::dense_logits;
        key.step_kind = StepKind::mtp_propose;
        key.flags = sparse ? static_cast<uint16_t>(k_step_mtp_sparse) : uint16_t{0};
        key.mtp_steps = static_cast<uint8_t>(steps);
        key.dsa_horizon_bucket = h_bucket;

        rt_.run_or_replay_step(key, [&](nn::Ctx& c) {
            for (int d = 0; d < steps; ++d) {
                const int32_t* tok_in = (d == 0) ? dev_step_tok_ : (dev_prop_tokens_ + d - 1);
                __nv_bfloat16* h_in = dev_step_h_[d & 1];
                __nv_bfloat16* h_out = dev_step_h_[(d + 1) & 1];
                emit_single_step(c, tok_in, h_in, 1, base_kv_pos + d, dev_step_pos_ + 2 * d, false,
                                 sparse, h_out,
                                 rt_.state().pruned_unembed.ready ? nullptr : dev_logits_,
                                 dev_prop_tokens_ + d, rt_.state().pruned_unembed.ready, nullptr,
                                 dsa_horizon);
            }
        });
    } else {
        const bool greedy = (temperature <= 0.0f);
        const weights::Dense* head_ov = greedy ? nullptr : &ensure_draft_lm_head(stream);
        int32_t cur_tok = anchor_token;
        kernels::head::SamplerRng rng{seed, static_cast<uint64_t>(base_kv_pos)};
        for (int d = 0; d < steps; ++d) {
            if (rt_.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(ec, std::span<const int32_t>(&cur_tok, 1),
                                  nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1,
                                                            m.hidden});
            }
            *host_step_tok_ = cur_tok;
            CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            nn::Ctx c = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                      rt_.state().decode_scratch.capacity_bytes(), stream);
            emit_single_step(c, dev_step_tok_, dev_step_h_[d & 1], 1, base_kv_pos + d, nullptr,
                             false, sparse, dev_step_h_[(d + 1) & 1],
                             (greedy && rt_.state().pruned_unembed.ready) ? nullptr : dev_logits_,
                             greedy ? (dev_prop_tokens_ + d) : nullptr,
                             greedy && rt_.state().pruned_unembed.ready, head_ov, dsa_horizon);
            if (!greedy) {
                const State& st = rt_.state();
                const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                                   st.head_counters, st.head_counter_bytes};
                nn::Sampler samp{kernels::head::SamplingParams{
                    .temperature = temperature,
                    .top_k = 0,
                    .top_p = 1.0f,
                    .softcap = 0.0f,
                    .min_p = 0.0f,
                }};
                samp.sample(c, {dev_logits_, 1, m.vocab_size}, rng, dev_prop_tokens_ + d,
                            m.vocab_size, hws);
            }
            if (d + 1 < steps) {
                CUDA_CHECK(cudaMemcpyAsync(rt_.state().host_out_token_pinned, dev_prop_tokens_ + d,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
                cur_tok = *rt_.state().host_out_token_pinned;
            }
        }
    }

    *host_prop_count_ = steps;
    CUDA_CHECK(cudaMemcpyAsync(dev_prop_count_, host_prop_count_, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
}

draft::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    const int steps = std::min(active_steps_, max_ctx_ - token_pos);
    run_propose_chain(anchor_token, token_pos - 1, std::max(0, steps), temperature, seed, stream);
    draft::Proposal p{};
    p.tokens_dev = dev_prop_tokens_;
    p.count_dev = dev_prop_count_;
    p.max_tokens = std::max(0, steps);
    p.host_count = (min_confidence_explicit_ && min_confidence_ > 0.0f && temperature <= 0.0f)
                       ? *host_prop_count_
                       : std::max(0, steps);
    return p;
}

draft::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens,
                                    const int32_t* verified_tokens_dev,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    const int n = static_cast<int>(verified_tokens.size());
    if (n <= 0) {
        draft::Proposal p{};
        p.tokens_dev = dev_prop_tokens_;
        p.count_dev = dev_prop_count_;
        p.max_tokens = 0;
        p.host_count = 0;
        return p;
    }

    finish_round(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev, first_verified_pos,
                 stream);
    const int32_t anchor = verified_tokens.back();
    const int next_pos = first_verified_pos + n;
    return propose(anchor, next_pos, temperature, seed, stream);
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens,
                              const int32_t* accepted_tokens_dev,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    const int n = static_cast<int>(accepted_tokens.size());
    if (n <= 0) return;

    if (static_cast<int>(ctx_tokens_.size()) < first_accepted_pos + n) {
        ctx_tokens_.resize(static_cast<std::size_t>(first_accepted_pos + n), 0);
    }
    std::copy(accepted_tokens.begin(), accepted_tokens.end(),
              ctx_tokens_.begin() + static_cast<std::ptrdiff_t>(first_accepted_pos));

    if (verified_taps_bf16_dev == nullptr) return;

    const ModelConfig& m = rt_.config();
    const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);

    if (first_accepted_pos > 0 && has_last_h_) {
        const int32_t t0 = accepted_tokens[0];
        *host_step_tok_ = t0;
        CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, std::span<const int32_t>(host_step_tok_, 1),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1, m.hidden});
        }
        feed_pairs(dev_step_tok_, dev_last_h_, 1, first_accepted_pos - 1, false, stream);
    }

    if (n > 1) {
        const int pairs = n - 1;
        const int32_t* tok_src =
            accepted_tokens_dev != nullptr ? (accepted_tokens_dev + 1) : nullptr;
        if (tok_src == nullptr) {
            std::copy_n(accepted_tokens.data() + 1, pairs, host_step_tok_);
            CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_,
                                       static_cast<std::size_t>(pairs) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            tok_src = dev_step_tok_;
        }
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, accepted_tokens.subspan(1, static_cast<std::size_t>(pairs)),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, pairs, m.hidden});
        }
        feed_pairs(tok_src, h_ptr, pairs, first_accepted_pos, false, stream);
    }

    CUDA_CHECK(cudaMemcpyAsync(
        dev_last_h_,
        h_ptr + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(m.hidden), row_bytes,
        cudaMemcpyDeviceToDevice, stream));
    has_last_h_ = true;
}

void MtpDrafter::save_checkpoint(Stream stream) {
    if (kv_total_bytes_ > 0) {
        if (ckpt_kv_arena_.capacity_bytes() < kv_total_bytes_) {
            ckpt_kv_arena_ = cuda::Arena(kv_total_bytes_);
        }
        CUDA_CHECK(cudaMemcpyAsync(ckpt_kv_arena_.data(), kv_arena_.data(), kv_total_bytes_,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_last_h_, dev_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    ckpt_kv_pos_ = kv_pos_;
    ckpt_tokens_ = ctx_tokens_;
    ckpt_has_last_h_ = has_last_h_;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    if (ckpt_kv_arena_.data() != nullptr && kv_total_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(kv_arena_.data(), ckpt_kv_arena_.data(), kv_total_bytes_,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_last_h_, dev_ckpt_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    kv_pos_ = ckpt_kv_pos_;
    ctx_tokens_ = ckpt_tokens_;
    has_last_h_ = ckpt_has_last_h_;
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    return {{kv_arena_.data(), kv_total_bytes_}, {dev_last_h_, row_bytes}};
}

std::vector<DeviceSpan> MtpDrafter::checkpoint_write_spans() {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    return {{kv_arena_.data(), kv_total_bytes_}, {dev_last_h_, row_bytes}};
}

bool MtpDrafter::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    return static_cast<int>(ctx_tokens.size()) <= max_ctx_;
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    if (!can_adopt_checkpoint(ctx_tokens)) return false;
    ctx_tokens_.assign(ctx_tokens.begin(), ctx_tokens.end());
    kv_pos_ = std::max(0, static_cast<int>(ctx_tokens.size()) - 1);
    has_last_h_ = !ctx_tokens.empty();
    save_checkpoint(stream);
    return true;
}

}  // namespace seppia::models::nemochonk
