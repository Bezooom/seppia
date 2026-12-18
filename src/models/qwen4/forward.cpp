#include "models/common/head_policy.h"
#include "models/qwen4/internal.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/log.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/small_gemm.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/nvfp4_decode.h"
#include "kernels/norm/norm.h"
#include "models/common/weight_helpers.h"
#include "nn/moe.h"
#include "kernels/rope/rope.h"
#include "models/common/suffix.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <initializer_list>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

bool prepare_shared_x(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                      std::initializer_list<const weights::Dense*> ws) {
    if (c.is_measuring() || x.rows <= 0 || x.rows > kernels::dense::k_max_batch_decode_m) {
        return false;
    }
    int n_dp4a = 0;
    bool needs_sum = false;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || !kernels::dense::can_prepare_q8_1(*w, x.rows)) continue;
        ++n_dp4a;
        needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
    }
    if (n_dp4a < 2) return false;
    kernels::dense::prepare_q8_1(x.data, x.rows, x.cols, needs_sum, c.stream);
    return true;
}

bool can_prefill_quant_dense(const weights::Dense& w, int m) noexcept {
    if (m < 64 || w.rows < 64 || w.cols < 256 || (w.cols % 16) != 0) {
        return false;
    }
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            return (w.cols % 32) == 0;
        case weights::DenseFormat::q2_k:
        case weights::DenseFormat::q3_k:
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            return (w.cols % 256) == 0;
        case weights::DenseFormat::exl3:
            return (w.rows % 128) == 0 && (w.cols % 128) == 0 &&
                   (w.exl3_bits == 4 || w.exl3_bits == 8) &&
                   w.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        default:
            return false;
    }
}

bool can_prefill_native_fp8(const weights::Dense& w, int m) noexcept {
    return w.format == weights::DenseFormat::fp8 &&
           w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
           w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0 &&
           m > kernels::dense::k_fp8_a16_max_m && w.rows >= 64 && w.cols >= 256 &&
           (w.cols % 16) == 0;
}

bool can_prefill_mxfp8_lt(const weights::Dense& w, int m, const gpu::Facts& facts) noexcept {
    return kernels::dense::supports_mxfp8_cublaslt_shape(w, m, facts) &&
           kernels::blas::supports_mxfp8_gemm();
}

kernels::dense::Fp8A16Workspace alloc_fp8_a16_ws(nn::Ctx& c, int rows, int cols, int m,
                                                 const gpu::Facts& facts,
                                                 bool pair_rows = false) {
    const std::size_t bytes =
        kernels::dense::fp8_a16_scratch_bytes(rows, cols, m, facts, pair_rows);
    if (bytes == 0) return {};
    auto ws = c.alloc_ws(bytes);
    return kernels::dense::Fp8A16Workspace{ws.data, ws.bytes};
}

kernels::dense::MxMmaWorkspace alloc_mx_mma_ws(nn::Ctx& c, int rows, int cols, int m,
                                               const gpu::Facts& facts, bool pair_rows = false) {
    const std::size_t bytes =
        kernels::dense::mx_mma_scratch_bytes(rows, cols, m, facts, pair_rows);
    if (bytes == 0) return {};
    auto ws = c.alloc_ws(bytes);
    return kernels::dense::MxMmaWorkspace{ws.data, ws.bytes};
}

bool hc_uses_norm_down_fp8(const HcWeights& hc, int tokens, int hidden, int hc_lowrank,
                           bool has_inject) noexcept {
    const weights::Dense& down_w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    const weights::Dense* sep_inj =
        (has_inject && !hc.has_merged_down_inject() && hc.inject.data != nullptr) ? &hc.inject
                                                                                  : nullptr;
    return kernels_q4::supports_hc_norm_down_fp8(tokens, hidden, hc_lowrank, down_w, sep_inj);
}

constexpr int k_hc_prefill_min_tokens = 64;

struct HcPrefillPlan {
    weights::Dense down_w{};
    weights::Dense inj_w{};
    kernels_q4::HcPrefillQuant quant_mode = kernels_q4::HcPrefillQuant::none;
    bool fuse_inject = false;
    bool sep_inject_linear = false;
    bool supported = false;
};

HcPrefillPlan plan_hc_prefill(const HcWeights& hc, bool need_inject, int tokens, int hidden,
                              int hc_count, int hc_lowrank, const gpu::Facts& facts) noexcept {
    HcPrefillPlan plan{};
    if (tokens < k_hc_prefill_min_tokens || hc.norm == nullptr ||
        !kernels_q4::supports_hc_read_prefill(hidden, hc_count) ||
        !kernels_q4::supports_hc_up_pre_mix_prefill(hc.up, hidden, hc_count, hc_lowrank, facts)) {
        return plan;
    }
    if (hc.has_merged_down_inject()) {
        const auto d_slice = slice_dense_rows(hc.down_inject, 0, hc_lowrank);
        const auto i_slice = slice_dense_rows(hc.down_inject, hc_lowrank, hc_count);
        if (need_inject && d_slice && i_slice &&
            kernels_q4::supports_hc_read_inject(*i_slice, hc_count, hidden)) {
            plan.down_w = *d_slice;
            plan.inj_w = *i_slice;
            plan.fuse_inject = true;
        } else {
            plan.down_w = (!need_inject && d_slice) ? *d_slice : hc.down_inject;
        }
    } else {
        plan.down_w = hc.down;
        if (need_inject && kernels_q4::supports_hc_read_inject(hc.inject, hc_count, hidden)) {
            plan.inj_w = hc.inject;
            plan.fuse_inject = true;
        } else if (need_inject && hc.inject.data != nullptr) {
            plan.sep_inject_linear = true;
        }
    }
    if (plan.down_w.data == nullptr) return plan;
    if (plan.sep_inject_linear) {
        plan.quant_mode = kernels_q4::HcPrefillQuant::none;
    } else if (can_prefill_native_fp8(plan.down_w, tokens) && facts.has_fp8) {
        plan.quant_mode = kernels_q4::HcPrefillQuant::fp8;
    } else if (plan.down_w.format == weights::DenseFormat::int8 &&
               plan.down_w.layout == weights::DenseLayout::row_major &&
               plan.down_w.row_map == nullptr && plan.down_w.scales != nullptr &&
               plan.down_w.zeros == nullptr && plan.down_w.group_elems == 0 &&
               facts.cc_major >= 8 && (plan.down_w.cols % 32) == 0 &&
               (reinterpret_cast<std::uintptr_t>(plan.down_w.data) & 15u) == 0u) {
        plan.quant_mode = kernels_q4::HcPrefillQuant::int8;
    }
    plan.supported = true;
    return plan;
}

bool uses_direct_dense_path(const weights::Dense& w, int tokens, const gpu::Facts& facts,
                            const gpu::Paths& paths) noexcept {
    return kernels::dense::supports_bf16_row1_dot(w) ||
           kernels::dense::supports_block_gemm_120a(w, tokens, facts, paths) ||
           kernels::dense::supports_mx_mma(w, tokens, facts, paths) ||
           kernels::dense::supports_fp8_a16(w, tokens) || kernels::dense::supports_gemv(w, tokens);
}
bool is_par_dense_fmt(weights::DenseFormat f) noexcept {
    return f == weights::DenseFormat::fp8 || f == weights::DenseFormat::mxfp8 ||
           f == weights::DenseFormat::int8 || f == weights::DenseFormat::bf16 ||
           f == weights::DenseFormat::q5_k || f == weights::DenseFormat::q6_k ||
           f == weights::DenseFormat::q4_k || f == weights::DenseFormat::q8_0;
}

bool dense_has_fast_decode(const weights::Dense& w, int tokens, const gpu::Facts& facts,
                           const gpu::Paths& paths) noexcept {
    return kernels::dense::supports_mx_mma(w, tokens, facts, paths) ||
           kernels::dense::supports_fp8_a16(w, tokens) ||
           kernels::dense::supports_gemv(w, tokens) || kernels::dense::can_prepare_q8_1(w, tokens);
}

bool dense_no_splitk_non_fp8(const weights::Dense& w, int tokens, int eff_sms) noexcept {
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        return (((w.rows + 15) / 16) * ((tokens + 7) / 8)) >=
               ((tokens <= 8) ? (3 * eff_sms) : eff_sms);
    }
    return tokens <= 1 || ((w.rows + 15) / 16) >= eff_sms;
}

bool supports_fp8_a16_pair(const weights::Dense& a, const weights::Dense& b, int tokens) noexcept {
    return kernels::dense::supports_fp8_a16(a, tokens) &&
           kernels::dense::supports_fp8_a16(b, tokens) && a.rows == b.rows && a.cols == b.cols &&
           a.row_map == nullptr && b.row_map == nullptr;
}

bool fp8_no_splitk(const weights::Dense& w, int tokens, const gpu::Facts& facts) noexcept {
    return (w.format != weights::DenseFormat::fp8) ||
           (kernels::dense::fp8_a16_scratch_bytes(w.rows, w.cols, tokens, facts) == 0);
}

bool mx_no_splitk(const weights::Dense& w, int tokens, const gpu::Facts& facts,
                  const gpu::Paths& paths) noexcept {
    return !kernels::dense::supports_mx_mma(w, tokens, facts, paths) ||
           (kernels::dense::mx_mma_scratch_bytes(w.rows, w.cols, tokens, facts) == 0);
}

kernels::dense::Q8Scratch q8_scratch_if(bool enabled, int slot = 0) {
    return enabled ? kernels::dense::q8_1_scratch(slot) : kernels::dense::Q8Scratch{};
}

template <typename T>
T* row_ptr(T* base, int row, int cols) noexcept {
    return base ? (base + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols)) : nullptr;
}

std::span<const int32_t> slot_ple_prev_span(const State& st, const Weights& w, int slot_id) noexcept {
    const int n_prev = ple_prev_count(w);
    if (n_prev <= 0 || slot_id < 0 ||
        static_cast<std::size_t>(slot_id) >= st.host_slot_ple_prev.size()) {
        return {};
    }
    return {st.host_slot_ple_prev[static_cast<std::size_t>(slot_id)].data(),
            static_cast<std::size_t>(n_prev)};
}

constexpr int k_ple_async_min_tokens = 256;

bool wants_ple_async(const State& st, const Weights& w, int tokens) noexcept {
    return st.has_ple && (w.ple_uva_dev_ptr == nullptr || tokens >= k_ple_async_min_tokens);
}

int advance_ple_prev(std::span<const int32_t> cur_prev, std::span<const int32_t> tokens, int n_prev,
                     int32_t* dst) noexcept {
    const int n = static_cast<int>(tokens.size());
    const int from_chunk = std::min(n_prev, n);
    const int cur_len = static_cast<int>(cur_prev.size());
    const int from_hist = std::min(n_prev - from_chunk, cur_len);
    int cnt = 0;
    for (int i = 0; i < from_hist; ++i) dst[cnt++] = cur_prev[static_cast<std::size_t>(cur_len - from_hist + i)];
    for (int i = 0; i < from_chunk; ++i) dst[cnt++] = tokens[static_cast<std::size_t>(n - from_chunk + i)];
    return cnt;
}

void* offset_bytes(void* p, int slot, int64_t stride) noexcept {
    if (p == nullptr || slot == 0 || stride == 0) return p;
    return static_cast<std::byte*>(p) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

struct QsaDims {
    int q_heads, kv_heads, head_dim, rotary_dim;
    int idx_q_heads, idx_kv_heads, idx_hd, idx_ratio, idx_budget, top_blocks;
};

QsaDims qsa_dims_of(const ModelConfig& m) noexcept {
    const int ratio = m.indexer_compress_ratio > 0 ? m.indexer_compress_ratio : k_idx_compress;
    const int budget = m.indexer_budget > 0 ? m.indexer_budget : k_idx_budget;
    return {m.q_heads,
            m.kv_heads,
            m.head_dim,
            m.effective_rotary_dim(),
            m.indexer_q_heads > 0 ? m.indexer_q_heads : k_idx_q_heads,
            m.indexer_kv_heads > 0 ? m.indexer_kv_heads : k_idx_kv_heads,
            m.indexer_head_dim > 0 ? m.indexer_head_dim : k_idx_head_dim,
            ratio,
            budget,
            budget / ratio};
}

kernels::attn::GqaShape gqa_shape_of(const ModelConfig& m) noexcept {
    return {m.q_heads, m.kv_heads, m.head_dim};
}

struct SlotKvViews {
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    float* qsa_tail = nullptr;
};

SlotKvViews slot_kv_views(const State& st, int full_idx, int slot_id) noexcept {
    return {offset_bytes(st.kv_k_sink[full_idx], slot_id, st.sink_slot_stride),
            offset_bytes(st.kv_v_sink[full_idx], slot_id, st.sink_slot_stride),
            offset_bytes(st.kv_k_win[full_idx], slot_id, st.win_slot_stride),
            offset_bytes(st.kv_v_win[full_idx], slot_id, st.win_slot_stride),
            st.qsa_k_tail[full_idx]
                ? (st.qsa_k_tail[full_idx] +
                   static_cast<std::size_t>(slot_id) *
                       static_cast<std::size_t>(st.qsa_tail_slot_stride))
                : nullptr};
}

float* gdn_conv_slot_ptr(const State& st, std::size_t gi, int slot_id) noexcept {
    if (gi >= st.gdn_conv[0].size()) return nullptr;
    return st.gdn_conv[0][gi] +
           static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(st.gdn_conv_slot_stride);
}

float* gdn_rec_slot_ptr(const State& st, std::size_t gi, int slot_id) noexcept {
    if (gi >= st.gdn_rec.size()) return nullptr;
    return st.gdn_rec[gi] +
           static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(st.gdn_rec_slot_stride);
}

constexpr int k_min_qsa_sel_slice = 16;

std::size_t qsa_select_ws_bytes(int tokens, int blocks, std::size_t l2_bytes = 0) noexcept {
    const std::size_t cap_bytes =
        l2_bytes > 0 ? std::clamp(l2_bytes, std::size_t{32} << 20, std::size_t{128} << 20)
                     : (std::size_t{64} << 20);
    const std::size_t full_b = kernels::attn::qsa_index_select_scratch_bytes(tokens, blocks);
    const std::size_t min_b =
        kernels::attn::qsa_index_select_scratch_bytes(std::min(tokens, k_min_qsa_sel_slice), blocks);
    return std::max(min_b, std::min(full_b, cap_bytes));
}

float* prefill_logit_dst(const State& st, int slot_id, int vocab) noexcept {
    if (st.dev_batch_logits != nullptr && slot_id < st.batch_logits_rows) {
        return st.dev_batch_logits +
               static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(vocab);
    }
    return st.dev_logits;
}

template <typename T>
void zero_pad_tail(T* ptr, int valid_rows, int pad_rows, int cols, cudaStream_t stream) {
    if (pad_rows <= valid_rows) return;
    CUDA_CHECK(cudaMemsetAsync(row_ptr(ptr, valid_rows, cols), 0,
                               static_cast<std::size_t>(pad_rows - valid_rows) *
                                   static_cast<std::size_t>(cols) * sizeof(T),
                               stream));
}

struct PlePrefetchGuard {
    State* st = nullptr;
    ~PlePrefetchGuard() noexcept {
        if (st != nullptr && st->has_ple) st->ple_prefetch.cancel_noexcept();
    }
};

struct PrefillEncodedImage {
    int begin = 0;
    int end = 0;
    cuda::DeviceBuffer emb;
};

struct QsaProjViews {
    const __nv_bfloat16* qg = nullptr;
    const __nv_bfloat16* k_src = nullptr;
    const __nv_bfloat16* v_src = nullptr;
    const __nv_bfloat16* idx_src = nullptr;
    int qg_row_stride = 0;
    int k_src_stride = 0;
    int v_src_stride = 0;
    int idx_src_stride = 0;
    bool need_split_qkv = false;
    bool copy_k_idx = false;
};

void qsa_prep_qkv(nn::Ctx& c, const LayerWeights& lw, const ModelConfig& model, const QsaDims& d,
                  const QsaProjViews& v, const __nv_bfloat16* qg_in, const __nv_bfloat16* k_in,
                  const __nv_bfloat16* v_in, __nv_bfloat16* q_dst, __nv_bfloat16* k_dst,
                  __nv_bfloat16* v_dst, int m_tok, int64_t rope_pos0, const int64_t* pos_dev,
                  const int32_t* mrope_in, const int8_t* tree_depth) {
    if (d.head_dim <= 256) {
        kernels_q4::qsa_qkv_prep_bf16(
            qg_in, v.qg_row_stride, k_in, v.k_src_stride, v_in, v.v_src_stride, lw.qsa.q_norm,
            lw.qsa.k_norm, q_dst, k_dst, v_dst, m_tok, d.q_heads, d.kv_heads, d.head_dim,
            d.rotary_dim, model.rms_norm_eps, model.rope_theta, pos_dev ? int64_t{0} : rope_pos0,
            pos_dev ? (pos_dev + 1) : nullptr, mrope_in == nullptr, c.stream, tree_depth);
        if (mrope_in != nullptr) {
            kernels_q4::apply_imrope_neox_bf16(q_dst, k_dst, mrope_in, m_tok, d.q_heads, d.kv_heads,
                                               d.head_dim, d.rotary_dim, model.rope_theta,
                                               c.stream);
        }
        return;
    }
    const int qg_dim = d.q_heads * d.head_dim * 2;
    const int kv_dim = d.kv_heads * d.head_dim;
    if (v.need_split_qkv) {
        auto split_sc = c.scope();
        auto qg_tmp = c.alloc<__nv_bfloat16>(m_tok, qg_dim);
        kernels_q4::split_qkv_bf16(qg_in, qg_tmp.data, k_dst, v_dst, m_tok, qg_dim, kv_dim, kv_dim,
                                   c.stream);
        kernels_q4::q_extract_rmsnorm(qg_tmp.data, lw.qsa.q_norm, q_dst, m_tok, d.q_heads,
                                      d.head_dim, model.rms_norm_eps, c.stream);
    } else {
        kernels_q4::q_extract_rmsnorm(qg_in, lw.qsa.q_norm, q_dst, m_tok, d.q_heads, d.head_dim,
                                      model.rms_norm_eps, c.stream);
    }
    kernels::norm::rms_norm(k_dst, lw.qsa.k_norm, m_tok * d.kv_heads, d.head_dim,
                            model.rms_norm_eps, k_dst, c.stream);
    if (mrope_in != nullptr) {
        kernels_q4::apply_imrope_neox_bf16(q_dst, k_dst, mrope_in, m_tok, d.q_heads, d.kv_heads,
                                           d.head_dim, d.rotary_dim, model.rope_theta, c.stream);
        return;
    }
    kernels::rope::apply_neox(
        {.q = q_dst, .k = k_dst, .tokens = m_tok, .q_heads = d.q_heads, .kv_heads = d.kv_heads,
         .pos_offset = pos_dev ? int64_t{0} : rope_pos0, .positions = pos_dev ? (pos_dev + 1) : nullptr,
         .params = {.theta = model.rope_theta, .head_dim = d.head_dim, .rotary_dim = d.rotary_dim}},
        c.stream);
}

void qsa_prep_idx(nn::Ctx& c, const LayerWeights& lw, const ModelConfig& model, const QsaDims& d,
                  const QsaProjViews& v, const __nv_bfloat16* idx_in, __nv_bfloat16* q_idx_dst,
                  __nv_bfloat16* k_idx_dst, int m_tok, int start_pos, const int64_t* pos_dev,
                  bool use_sparse_tok, const int8_t* tree_depth) {
    if (d.idx_hd <= 128) {
        if (use_sparse_tok || v.copy_k_idx) {
            kernels_q4::qsa_idx_prep_bf16(
                idx_in, v.idx_src_stride, lw.qsa.idx_q_norm, use_sparse_tok ? q_idx_dst : nullptr,
                v.copy_k_idx ? k_idx_dst : nullptr, m_tok, d.idx_q_heads, d.idx_kv_heads, d.idx_hd,
                d.rotary_dim, model.rms_norm_eps, model.rope_theta, pos_dev ? 0 : start_pos,
                pos_dev, use_sparse_tok, v.copy_k_idx, c.stream, tree_depth);
        }
        return;
    }
    const int idx_q_dim = d.idx_q_heads * d.idx_hd;
    const int idx_k_dim = d.idx_kv_heads * d.idx_hd;
    if (v.copy_k_idx) {
        auto split_sc = c.scope();
        __nv_bfloat16* const q_tmp =
            use_sparse_tok ? q_idx_dst : c.alloc<__nv_bfloat16>(m_tok, idx_q_dim).data;
        kernels_q4::split_cols_bf16(idx_in, q_tmp, k_idx_dst, m_tok, idx_q_dim, idx_k_dim,
                                    c.stream);
    }
    if (use_sparse_tok) {
        kernels::norm::rms_norm(q_idx_dst, lw.qsa.idx_q_norm, m_tok * d.idx_q_heads, d.idx_hd,
                                model.rms_norm_eps, q_idx_dst, c.stream);
        kernels::rope::apply_neox(
            {.q = q_idx_dst, .tokens = m_tok, .q_heads = d.idx_q_heads,
             .pos_offset = pos_dev ? 0 : start_pos, .positions = pos_dev,
             .params = {.theta = model.rope_theta, .head_dim = d.idx_hd,
                        .rotary_dim = d.rotary_dim}},
            c.stream);
    }
}

void qsa_pack_and_append(const State& st, const LayerWeights& lw, const ModelConfig& model,
                         const QsaDims& d, const kernels::attn::GqaShape& shape, int full_idx,
                         const SlotKvViews& kv, const __nv_bfloat16* k, const __nv_bfloat16* v,
                         const __nv_bfloat16* k_idx, int tokens, int pos0, const int64_t* pos_dev,
                         const int32_t* block_table, bool stash_k_idx, bool skip_append,
                         bool paged_prefill_api, Stream stream) {
    if (paged_prefill_api) {
        kernels::attn::gqa_pack_kv_paged(
            {.format = st.kv_fmt, .k = k, .v = v, .tokens = tokens, .pos0 = pos0,
             .block_table = block_table, .max_pages = st.max_pages_per_slot,
             .k_cache = st.kv_k[full_idx], .v_cache = st.kv_v[full_idx],
             .aux_cache = st.kv_aux[full_idx], .k_page_stride_bytes = st.kv_k_page_stride,
             .v_page_stride_bytes = st.kv_v_page_stride,
             .aux_page_stride_bytes = st.kv_aux_page_stride,
             .k_sink = kv.k_sink, .v_sink = kv.v_sink, .k_win = kv.k_win, .v_win = kv.v_win,
             .shape = shape},
            stream);
        kernels::attn::qsa_index_append_paged(
            {.k_raw = k_idx, .k_norm_weight = lw.qsa.idx_k_norm, .norm_eps = model.rms_norm_eps,
             .rotary_dim = d.rotary_dim, .rope_theta = model.rope_theta, .head_dim = d.idx_hd,
             .compress_ratio = d.idx_ratio, .tokens = tokens, .pos0 = pos0,
             .block_table = block_table, .max_pages = st.max_pages_per_slot,
             .k_raw_tail = kv.qsa_tail, .k_pool_fp8 = st.qsa_k_pool[full_idx],
             .save_tail = !stash_k_idx},
            stream);
        return;
    }

    const kernels::attn::GqaPackKv pk{
        .format = st.kv_fmt, .k = k, .v = v, .tokens = tokens,
        .pos0 = pos_dev ? 0 : pos0, .pos_dev = pos_dev,
        .k_cache = st.kv_k[full_idx], .v_cache = st.kv_v[full_idx],
        .aux_cache = st.kv_aux[full_idx], .k_sink = kv.k_sink, .v_sink = kv.v_sink,
        .k_win = kv.k_win, .v_win = kv.v_win,
        .block_table = block_table, .max_pages = st.max_pages_per_slot, .shape = shape};
    if (skip_append) {
        kernels::attn::gqa_pack_kv(pk, stream);
        return;
    }
    kernels::attn::gqa_pack_and_index_append(
        pk,
        {.k_raw = k_idx, .k_norm_weight = lw.qsa.idx_k_norm, .norm_eps = model.rms_norm_eps,
         .rotary_dim = d.rotary_dim, .rope_theta = model.rope_theta, .head_dim = d.idx_hd,
         .compress_ratio = d.idx_ratio, .tokens = tokens,
         .pos0 = pos_dev ? 0 : pos0, .pos_dev = pos_dev,
         .k_raw_tail = kv.qsa_tail, .k_pool_fp8 = st.qsa_k_pool[full_idx],
         .save_tail = !stash_k_idx, .block_table = block_table,
         .max_pages = st.max_pages_per_slot},
        stream);
}

void qsa_select_blocks(const State& st, const QsaDims& d, int full_idx, const __nv_bfloat16* q_idx,
                       int m, int pos0, const int64_t* pos_dev, int max_blocks,
                       const nn::Workspace& ws, int32_t* sel_blocks, int32_t* sel_counts,
                       bool tree_mode, bool sort_output, const int32_t* block_table,
                       Stream stream) {
    kernels::attn::qsa_index_select(
        {.q_idx = q_idx, .k_pool_fp8 = st.qsa_k_pool[full_idx], .m = m,
         .q_heads = d.idx_q_heads, .head_dim = d.idx_hd, .compress_ratio = d.idx_ratio,
         .budget_tokens = d.idx_budget, .pos0 = pos_dev ? 0 : pos0, .pos_dev = pos_dev,
         .max_blocks = max_blocks, .scratch = ws.data, .scratch_bytes = ws.bytes,
         .selected_blocks = sel_blocks, .selected_counts = sel_counts,
         .tree_mode = tree_mode, .sort_output = sort_output,
         .block_table = block_table, .max_pages = st.max_pages_per_slot},
        stream);
}

template <class AppendArgs>
void fill_qsa_append_layers(AppendArgs& dst, const State& st, const Weights& w,
                            const ModelConfig& model) noexcept {
    const int full_iv = eff_full_interval(model);
    for (int il = 0; il < model.num_layers; ++il) {
        const LayerWeights& lw = w.layers[static_cast<std::size_t>(il)];
        if (!lw.full_attn) continue;
        const int f = full_attn_index(il, full_iv);
        dst.k_raw[f] = st.qsa_k_idx_stash[static_cast<std::size_t>(f)];
        dst.k_norm_weight[f] = lw.qsa.idx_k_norm;
        dst.k_pool_fp8[f] = st.qsa_k_pool[f];
    }
}

void emit_solo_deferred_commit(const State& st, const Weights& w, const ModelConfig& model,
                               int num_taps, int keep_tokens, int round_pos,
                               const int64_t* pos_dev, const int32_t* tokens_dev,
                               const kernels::TreeCommit* tc_dev, bool compact_taps,
                               uint16_t* taps_ptr, bool compact_kv, const int32_t* block_table,
                               Stream stream) {
    if (compact_taps && taps_ptr != nullptr && tc_dev != nullptr) {
        kernels_q4::compact_rows_u16(taps_ptr, num_taps * model.hidden, tc_dev, stream);
    }
    if (st.has_ple && st.ple_conv_in_stash != nullptr) {
        kernels_q4::ple_dilated_conv1d_commit(st.ple_conv_in_stash, st.ple_conv,
                                              eff_hc_count(model) * model.hidden, tc_dev,
                                              tc_dev != nullptr ? 0 : keep_tokens, stream);
    }
    if (st.num_full <= 0) return;

    const int n_full = st.num_full;
    if (compact_kv && tc_dev != nullptr) {
        kernels::attn::GqaCompactKv ckv{
            .format = st.kv_fmt, .pos0 = round_pos, .pos_dev = pos_dev, .layers = n_full,
            .block_table = block_table, .max_pages = st.max_pages_per_slot,
            .shape = gqa_shape_of(model)};
        std::copy_n(st.kv_k, n_full, ckv.k_cache);
        std::copy_n(st.kv_v, n_full, ckv.v_cache);
        std::copy_n(st.kv_aux, n_full, ckv.aux_cache);
        std::copy_n(st.kv_k_sink, n_full, ckv.k_sink);
        std::copy_n(st.kv_v_sink, n_full, ckv.v_sink);
        std::copy_n(st.kv_k_win, n_full, ckv.k_win);
        std::copy_n(st.kv_v_win, n_full, ckv.v_win);
        kernels::attn::gqa_compact_kv(ckv, tc_dev, stream);
    }

    const QsaDims d = qsa_dims_of(model);
    if (compact_kv && tc_dev != nullptr && st.dev_qsa_k_idx_ptrs != nullptr) {
        kernels_q4::compact_batch_rows_u16(st.dev_qsa_k_idx_ptrs, n_full, d.idx_kv_heads * d.idx_hd,
                                           tc_dev, stream);
    }
    kernels::attn::QsaIndexAppendBatch batch{
        .layers = n_full, .norm_eps = model.rms_norm_eps, .rotary_dim = d.rotary_dim,
        .rope_theta = model.rope_theta, .head_dim = d.idx_hd, .compress_ratio = d.idx_ratio,
        .tokens = keep_tokens, .pos0 = round_pos, .pos_dev = pos_dev, .tokens_dev = tokens_dev,
        .block_table = block_table, .max_pages = st.max_pages_per_slot};
    fill_qsa_append_layers(batch, st, w, model);
    std::copy_n(st.qsa_k_tail, n_full, batch.k_raw_tail);
    kernels::attn::qsa_index_append_batch(batch, stream);
}

void emit_batch_deferred_commit(const State& st, const Weights& w, const ModelConfig& model,
                                const kernels::SlotInput* slots_dev, const int32_t* accepted_dev,
                                const kernels::SlotTreeCommit* slot_commits_dev, int capture_slots,
                                Stream stream) {
    if (st.has_ple && st.ple_conv_in_stash != nullptr) {
        kernels_q4::ple_dilated_conv1d_commit_slots(
            st.ple_conv_in_stash, st.ple_conv, st.ple_conv_slot_stride,
            eff_hc_count(model) * model.hidden, slots_dev, accepted_dev, capture_slots, stream,
            slot_commits_dev);
    }
    if (st.num_full <= 0) return;

    const int n_full = st.num_full;
    const QsaDims d = qsa_dims_of(model);
    const kernels::attn::GqaShape shape = gqa_shape_of(model);
    kernels::attn::QsaIndexAppendSlots append_args{
        .layers = n_full, .tail_slot_stride_elems = st.qsa_tail_slot_stride,
        .block_tables = st.dev_block_tables, .max_pages_per_slot = st.max_pages_per_slot,
        .slots_dev = slots_dev, .slot_accepted_dev = accepted_dev,
        .slot_commits_dev = slot_commits_dev, .bucket_slots = capture_slots,
        .norm_eps = model.rms_norm_eps, .rotary_dim = d.rotary_dim, .rope_theta = model.rope_theta,
        .head_dim = d.idx_hd, .compress_ratio = d.idx_ratio};
    fill_qsa_append_layers(append_args, st, w, model);
    std::copy_n(st.qsa_k_tail, n_full, append_args.k_raw_tail_base);
    kernels::attn::qsa_index_append_slots(append_args, stream);

    if (!kv::is_sealed(st.kv_fmt)) {
        if (slot_commits_dev != nullptr) {
            kernels::attn::GqaCompactKvSlots compact_args{
                .format = st.kv_fmt, .layers = n_full, .slots_dev = slots_dev,
                .slot_commits_dev = slot_commits_dev, .bucket_slots = capture_slots,
                .block_tables = st.dev_block_tables, .max_pages_per_slot = st.max_pages_per_slot,
                .k_page_stride_bytes = st.kv_k_page_stride,
                .v_page_stride_bytes = st.kv_v_page_stride,
                .aux_page_stride_bytes = st.kv_aux_page_stride, .shape = shape};
            std::copy_n(st.kv_k, n_full, compact_args.k_cache);
            std::copy_n(st.kv_v, n_full, compact_args.v_cache);
            std::copy_n(st.kv_aux, n_full, compact_args.aux_cache);
            kernels::attn::gqa_compact_kv_slots(compact_args, stream);
        }
        return;
    }

    kernels::attn::GqaSealCommitSlots seal_commit{
        .layers = n_full, .slots_dev = slots_dev, .slot_accepted_dev = accepted_dev,
        .slot_commits_dev = slot_commits_dev, .bucket_slots = capture_slots,
        .sink_slot_stride_bytes = st.sink_slot_stride, .win_slot_stride_bytes = st.win_slot_stride,
        .shape = shape};
    std::copy_n(st.seal_kv_stash.data(), n_full, seal_commit.seal_kv_stash);
    std::copy_n(st.kv_k_sink, n_full, seal_commit.k_sink_base);
    std::copy_n(st.kv_v_sink, n_full, seal_commit.v_sink_base);
    std::copy_n(st.kv_k_win, n_full, seal_commit.k_win_base);
    std::copy_n(st.kv_v_win, n_full, seal_commit.v_win_base);
    kernels::attn::gqa_seal_commit_slots(seal_commit, stream);

    kernels::attn::GqaSealStepSlots seal_step{
        .format = st.kv_fmt, .layers = n_full, .slots_dev = slots_dev,
        .slot_accepted_dev = accepted_dev, .bucket_slots = capture_slots,
        .block_tables = st.dev_block_tables, .max_pages_per_slot = st.max_pages_per_slot,
        .k_page_stride_bytes = st.kv_k_page_stride, .v_page_stride_bytes = st.kv_v_page_stride,
        .aux_page_stride_bytes = st.kv_aux_page_stride,
        .win_slot_stride_bytes = st.win_slot_stride, .shape = shape};
    std::copy_n(st.kv_k, n_full, seal_step.k_cache);
    std::copy_n(st.kv_v, n_full, seal_step.v_cache);
    std::copy_n(st.kv_aux, n_full, seal_step.aux_cache);
    std::copy_n(st.kv_k_win, n_full, seal_step.k_win_base);
    std::copy_n(st.kv_v_win, n_full, seal_step.v_win_base);
    kernels::attn::gqa_seal_step_slots(seal_step, stream);
}

kernels::gdn::DeferredBanks make_gdn_deferred_banks(const State& st, int gdn_idx,
                                                    const kernels::gdn::Shape& shape,
                                                    bool is_batch) noexcept {
    kernels::gdn::DeferredBanks banks{};
    const auto gi = static_cast<std::size_t>(gdn_idx);
    banks.qkv_stride = shape.qkv_dim();
    banks.ba_stride = shape.v_heads;
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        if (gi < st.gdn_conv[bu].size()) banks.conv_state[bank] = st.gdn_conv[bu][gi];
        if (gi < st.gdn_qkv_stash[bu].size()) {
            banks.qkv_conv[bank] = st.gdn_qkv_stash[bu][gi];
            banks.conv_in[bank] = st.gdn_conv_in_stash[bu][gi];
            banks.a[bank] = st.gdn_a_stash[bu][gi];
            banks.b[bank] = st.gdn_b_stash[bu][gi];
        }
    }
    if (st.step_in_dev != nullptr) {
        banks.cur_bank_dev = &st.step_in_dev->cur_gdn_bank;
        if (is_batch) {
            banks.prev_slot_offsets = st.step_in_dev->prev_slot_offsets;
            banks.prev_slot_accepted = st.step_in_dev->prev_slot_accepted;
            banks.prev_slot_commits = st.step_in_dev->prev_slot_commits;
        } else {
            banks.prev_tree_commit = &st.step_in_dev->prev_tree_commit;
        }
    }
    return banks;
}

void upload_slot_ple_prev(State& st, const Weights& w, int slot_id, Stream stream) {
    const auto src = slot_ple_prev_span(st, w, slot_id);
    if (src.empty() || st.step_in_dev == nullptr) return;
    const int ring = st.ple_prev_ring_slot;
    st.ple_prev_ring_slot = (ring + 1) & 63;
    int32_t* host_prev = row_ptr(st.host_ple_prev_ring, ring, k_max_ple_ngram);
    std::copy_n(src.data(), src.size(), host_prev);
    CUDA_CHECK(cudaMemcpyAsync(st.step_in_dev->ple_prev, host_prev, src.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
}

void reset_slot_prefill_state(State& st, int slot_id, int start_pos) noexcept {
    if (start_pos != 0) return;
    if (static_cast<std::size_t>(slot_id) < st.host_slot_ple_prev.size()) {
        st.host_slot_ple_prev[static_cast<std::size_t>(slot_id)].fill(-1);
    }
    if (slot_id == 0) st.rope_pos_delta = 0;
}

const int32_t* slot_block_table_ptr(const State& st, int slot_id, bool paged) noexcept {
    if (!paged || st.dev_block_tables == nullptr || st.max_pages_per_slot <= 0) return nullptr;
    return row_ptr(st.dev_block_tables, slot_id, st.max_pages_per_slot);
}

bool qsa_run_batch_decode(nn::Ctx& c, const State& st, const LayerWeights& lw,
                          const ModelConfig& model, const QsaDims& d,
                          const kernels::attn::GqaShape& shape, int full_idx,
                          const QsaProjViews& proj, const BatchStepSlots& bs, int tokens,
                          bool any_sparse, bool fork_idx, cudaStream_t main_stream, int sms,
                          __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                          __nv_bfloat16* q_idx, __nv_bfloat16* k_idx, __nv_bfloat16* attn_out,
                          int32_t* q8_qs, float* q8_ds) {
    const bool use_sparse = any_sparse && d.top_blocks > 0;
    auto sel_blocks = use_sparse ? c.alloc<int32_t>(tokens, d.top_blocks) : nn::Tensor<int32_t>{};
    auto sel_ws = use_sparse ? c.alloc_ws(kernels::attn::qsa_index_select_slots_scratch_bytes(
                                   tokens, st.max_qsa_blocks))
                             : nn::Workspace{};
    auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_paged_scratch_bytes(tokens, shape));
    if (c.is_measuring()) return false;

    const __nv_bfloat16* const gate_ptr = proj.qg ? (proj.qg + d.head_dim) : nullptr;
    const int gate_hs = 2 * d.head_dim;
    const int gate_rs = proj.qg_row_stride;
    const bool direct_kv = !kv::is_sealed(st.kv_fmt) && d.head_dim <= 256;
    const kernels_q4::QsaDirectKvStore kv_store{
        .k_cache = st.kv_k[full_idx], .v_cache = st.kv_v[full_idx],
        .aux_cache = st.kv_aux[full_idx], .kv_fmt = st.kv_fmt,
        .block_tables = st.dev_block_tables, .max_pages_per_slot = st.max_pages_per_slot,
        .k_page_stride_bytes = st.kv_k_page_stride, .v_page_stride_bytes = st.kv_v_page_stride,
        .aux_page_stride_bytes = st.kv_aux_page_stride};
    kernels_q4::qsa_qkv_prep_slots_bf16(
        proj.qg, proj.qg_row_stride, proj.k_src, proj.k_src_stride, proj.v_src, proj.v_src_stride,
        lw.qsa.q_norm, lw.qsa.k_norm, q, k, v, bs.slots_dev, bs.bucket_slots, tokens, d.q_heads,
        d.kv_heads, d.head_dim, d.rotary_dim, model.rms_norm_eps, model.rope_theta, true, c.stream,
        direct_kv ? &kv_store : nullptr, bs.slot_trees_dev);
    if (fork_idx) st.join_event.wait(main_stream);
    if (any_sparse || proj.copy_k_idx) {
        kernels_q4::qsa_idx_prep_slots_bf16(
            proj.idx_src, proj.idx_src_stride, lw.qsa.idx_q_norm, any_sparse ? q_idx : nullptr,
            proj.copy_k_idx ? k_idx : nullptr, bs.slots_dev, bs.bucket_slots, tokens, d.idx_q_heads,
            d.idx_kv_heads, d.idx_hd, d.rotary_dim, model.rms_norm_eps, model.rope_theta,
            any_sparse, proj.copy_k_idx, c.stream, bs.slot_trees_dev);
    }
    void* const seal_stash =
        kv::is_sealed(st.kv_fmt) ? st.seal_kv_stash[static_cast<std::size_t>(full_idx)] : nullptr;
    if (!direct_kv) {
        kernels::attn::gqa_pack_kv_slots(
            {.format = st.kv_fmt, .k = k, .v = v, .slots_dev = bs.slots_dev,
             .bucket_slots = bs.bucket_slots, .max_rows = tokens,
             .block_tables = st.dev_block_tables, .max_pages_per_slot = st.max_pages_per_slot,
             .k_cache = st.kv_k[full_idx], .v_cache = st.kv_v[full_idx],
             .aux_cache = st.kv_aux[full_idx], .k_page_stride_bytes = st.kv_k_page_stride,
             .v_page_stride_bytes = st.kv_v_page_stride,
             .aux_page_stride_bytes = st.kv_aux_page_stride,
             .k_sink_base = st.kv_k_sink[full_idx], .v_sink_base = st.kv_v_sink[full_idx],
             .sink_slot_stride_bytes = st.sink_slot_stride, .k_win_base = st.kv_k_win[full_idx],
             .v_win_base = st.kv_v_win[full_idx], .win_slot_stride_bytes = st.win_slot_stride,
             .seal_kv_stash = seal_stash, .shape = shape},
            c.stream);
    }
    if (use_sparse) {
        kernels::attn::qsa_index_select_slots(
            {.q_idx = q_idx, .k_pool_fp8 = st.qsa_k_pool[full_idx],
             .block_tables = st.dev_block_tables, .max_pages_per_slot = st.max_pages_per_slot,
             .slots_dev = bs.slots_dev, .bucket_slots = bs.bucket_slots, .max_rows = tokens,
             .q_heads = d.idx_q_heads, .head_dim = d.idx_hd, .compress_ratio = d.idx_ratio,
             .budget_tokens = d.idx_budget, .max_blocks = st.max_qsa_blocks,
             .read_only_verify = true, .scratch = sel_ws.data, .scratch_bytes = sel_ws.bytes,
             .selected_blocks = sel_blocks.data, .selected_counts = nullptr, .sort_output = false},
            c.stream);
    }
    return kernels::attn::gqa_decode_paged(
        {.q = q, .gate = gate_ptr, .gate_head_stride = gate_hs, .gate_row_stride = gate_rs,
         .format = st.kv_fmt, .k_cache = st.kv_k[full_idx], .v_cache = st.kv_v[full_idx],
         .aux_cache = st.kv_aux[full_idx], .k_page_stride_bytes = st.kv_k_page_stride,
         .v_page_stride_bytes = st.kv_v_page_stride, .aux_page_stride_bytes = st.kv_aux_page_stride,
         .k_sink_base = st.kv_k_sink[full_idx], .v_sink_base = st.kv_v_sink[full_idx],
         .sink_slot_stride_bytes = st.sink_slot_stride, .k_win_base = st.kv_k_win[full_idx],
         .v_win_base = st.kv_v_win[full_idx], .win_slot_stride_bytes = st.win_slot_stride,
         .seal_kv_stash = seal_stash, .block_tables = st.dev_block_tables,
         .max_pages_per_slot = st.max_pages_per_slot, .slots_dev = bs.slots_dev,
         .slot_trees = bs.slot_trees_dev, .bucket_slots = bs.bucket_slots, .max_rows = tokens,
         .selected_blocks = use_sparse ? sel_blocks.data : nullptr,
         .top_blocks = use_sparse ? d.top_blocks : 0, .compress_ratio = d.idx_ratio,
         .budget_tokens = d.idx_budget, .read_only_verify = true, .scratch = dec_ws.data,
         .scratch_bytes = dec_ws.bytes, .out = attn_out, .q8_qs = q8_qs, .q8_ds = q8_ds,
         .shape = shape, .sms = sms},
        c.stream);
}

void qsa_run_prefill_slices(nn::Ctx& c, const State& st, const LayerWeights& lw,
                            const ModelConfig& model, const QsaDims& d,
                            const kernels::attn::GqaShape& shape, int full_idx,
                            const QsaProjViews& proj, std::span<const PrefillSlotSlice> slices,
                            bool is_packed, int tokens, const int64_t* pos_dev,
                            const int32_t* mrope_thw, bool any_sparse, bool sparse_qsa,
                            bool has_deferred, bool stash_k_idx, const int8_t* tree_depth,
                            std::size_t l2_bytes, __nv_bfloat16* q, __nv_bfloat16* k,
                            __nv_bfloat16* v, __nv_bfloat16* q_idx, __nv_bfloat16* k_idx,
                            __nv_bfloat16* attn_out) {
    auto sel_blocks = ((any_sparse || c.is_measuring()) && d.top_blocks > 0)
                          ? c.alloc<int32_t>(tokens, d.top_blocks)
                          : nn::Tensor<int32_t>{};
    if (c.is_measuring()) {
        if (d.top_blocks > 0) {
            auto sel_sc = c.scope();
            (void)c.alloc_ws(qsa_select_ws_bytes(tokens, st.max_qsa_blocks, l2_bytes));
        }
        return;
    }
    const int q_dim = d.q_heads * d.head_dim;
    const int kv_dim = d.kv_heads * d.head_dim;
    const int idx_q_dim = d.idx_q_heads * d.idx_hd;
    const int idx_k_dim = d.idx_kv_heads * d.idx_hd;
    const __nv_bfloat16* const gate_ptr = proj.qg ? (proj.qg + d.head_dim) : nullptr;
    const int gate_hs = 2 * d.head_dim;
    const int gate_rs = proj.qg_row_stride;

    for (const PrefillSlotSlice& sl : slices) {
        const SlotKvViews kv = slot_kv_views(st, full_idx, sl.slot_id);
        const bool use_sparse_s =
            d.top_blocks > 0 &&
            (pos_dev ? sparse_qsa : (((sl.start_pos + sl.tokens) / d.idx_ratio) > d.top_blocks));
        const int64_t rope_pos0 =
            static_cast<int64_t>(sl.start_pos) + (is_packed ? 0 : st.rope_pos_delta);
        __nv_bfloat16* const q_s = row_ptr(q, sl.offset, q_dim);
        __nv_bfloat16* const k_s = row_ptr(k, sl.offset, kv_dim);
        __nv_bfloat16* const v_s = row_ptr(v, sl.offset, kv_dim);
        __nv_bfloat16* const q_idx_s = row_ptr(q_idx, sl.offset, idx_q_dim);
        __nv_bfloat16* const k_idx_s = row_ptr(k_idx, sl.offset, idx_k_dim);

        qsa_prep_qkv(c, lw, model, d, proj, row_ptr(proj.qg, sl.offset, proj.qg_row_stride),
                     row_ptr(proj.k_src, sl.offset, proj.k_src_stride),
                     row_ptr(proj.v_src, sl.offset, proj.v_src_stride), q_s, k_s, v_s, sl.tokens,
                     rope_pos0, pos_dev, is_packed ? nullptr : mrope_thw, tree_depth);
        qsa_prep_idx(c, lw, model, d, proj, row_ptr(proj.idx_src, sl.offset, proj.idx_src_stride),
                     q_idx_s, k_idx_s, sl.tokens, sl.start_pos, pos_dev, use_sparse_s, tree_depth);
        qsa_pack_and_append(st, lw, model, d, shape, full_idx, kv, k_s, v_s, k_idx_s, sl.tokens,
                            sl.start_pos, pos_dev, sl.block_table, stash_k_idx,
                            stash_k_idx && !use_sparse_s,
                            sl.block_table != nullptr && pos_dev == nullptr, c.stream);

        if (use_sparse_s) {
            auto sel_sc = c.scope();
            const int blocks_for_alloc =
                pos_dev ? st.max_qsa_blocks
                        : std::min(st.max_qsa_blocks, (sl.start_pos + sl.tokens) / d.idx_ratio);
            if (blocks_for_alloc > 0) {
                auto sel_ws = c.alloc_ws(qsa_select_ws_bytes(sl.tokens, blocks_for_alloc, l2_bytes));
                const std::size_t score_row_bytes =
                    static_cast<std::size_t>(blocks_for_alloc) * sizeof(float);
                int sel_slice = sl.tokens;
                if (pos_dev == nullptr && score_row_bytes > 0) {
                    const int score_fit =
                        std::clamp(static_cast<int>(sel_ws.bytes / score_row_bytes), 1, sl.tokens);
                    if (score_fit > k_min_qsa_sel_slice) {
                        sel_slice = score_fit;
                    } else {
                        const std::size_t bytes_per_tok =
                            kernels::attn::qsa_index_select_scratch_bytes(1, blocks_for_alloc);
                        sel_slice = bytes_per_tok > 0
                                        ? std::clamp(static_cast<int>(sel_ws.bytes / bytes_per_tok),
                                                     1, sl.tokens)
                                        : sl.tokens;
                    }
                    if (sel_slice >= k_min_qsa_sel_slice && sel_slice < sl.tokens) {
                        sel_slice &= ~(k_min_qsa_sel_slice - 1);
                    }
                }
                for (int sub = 0; sub < sl.tokens; sub += sel_slice) {
                    qsa_select_blocks(st, d, full_idx, row_ptr(q_idx_s, sub, idx_q_dim),
                                      std::min(sel_slice, sl.tokens - sub), sl.start_pos + sub,
                                      pos_dev, blocks_for_alloc, sel_ws,
                                      row_ptr(sel_blocks.data, sub, d.top_blocks), nullptr, false,
                                      true, sl.block_table, c.stream);
                }
            }
        }

        const bool direct_bf16 =
            (!has_deferred && pos_dev == nullptr && sl.start_pos == 0 && kv::is_sealed(st.kv_fmt));
        const bool use_paged = !direct_bf16 && sl.block_table != nullptr;
        kernels::attn::gqa_prefill(
            {.q = q_s, .gate = row_ptr(gate_ptr, sl.offset, gate_rs), .gate_head_stride = gate_hs,
             .gate_row_stride = gate_rs, .format = direct_bf16 ? kv::Format::bf16 : st.kv_fmt,
             .k_cache = direct_bf16 ? static_cast<const void*>(k_s) : st.kv_k[full_idx],
             .v_cache = direct_bf16 ? static_cast<const void*>(v_s) : st.kv_v[full_idx],
             .aux_cache = direct_bf16 ? nullptr : st.kv_aux[full_idx],
             .k_sink = direct_bf16 ? nullptr : kv.k_sink,
             .v_sink = direct_bf16 ? nullptr : kv.v_sink,
             .k_win = direct_bf16 ? nullptr : kv.k_win, .v_win = direct_bf16 ? nullptr : kv.v_win,
             .tokens = sl.tokens, .pos0 = pos_dev ? 0 : sl.start_pos, .pos_dev = pos_dev,
             .kv_len = pos_dev ? 0 : (sl.start_pos + sl.tokens),
             .selected_blocks = use_sparse_s ? sel_blocks.data : nullptr,
             .top_blocks = use_sparse_s ? d.top_blocks : 0, .compress_ratio = d.idx_ratio,
             .budget_tokens = d.idx_budget, .out = row_ptr(attn_out, sl.offset, q_dim),
             .shape = shape, .block_table = use_paged ? sl.block_table : nullptr,
             .max_pages = use_paged ? st.max_pages_per_slot : 0,
             .k_page_stride_bytes = use_paged ? st.kv_k_page_stride : 0,
             .v_page_stride_bytes = use_paged ? st.kv_v_page_stride : 0,
             .aux_page_stride_bytes = use_paged ? st.kv_aux_page_stride : 0},
            c.stream);
    }
}

}  // namespace

nn::Linear Qwen4Runtime::make_linear(const weights::Dense& w) const noexcept {
    return {.w = w, .facts = &cfg_.facts, .paths = &cfg_.profile.precision.paths};
}

nn::LmHead Qwen4Runtime::make_lm_head() const noexcept {
    return {.w = weights_->lm_head, .facts = &cfg_.facts, .paths = &cfg_.profile.precision.paths};
}

int Qwen4Runtime::prefill_chunk_cap() const noexcept {
    if (state_ != nullptr && state_->prefill_chunk_cap > 0) {
        return state_->prefill_chunk_cap;
    }
    int cap = std::max(1, cfg_.profile.prefill_chunk_tokens);
    if (state_ != nullptr && state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    return cap;
}

Qwen4Runtime::QuantAct Qwen4Runtime::prepare_prefill_act(
    nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
    std::initializer_list<const weights::Dense*> ws) const {
    if (x.rows <= kernels::dense::k_max_decode_m || x.cols < 256 || (x.cols % 16) != 0) return {};
    int mx_n = 0, fp8_n = 0, i8_n = 0, small_n = 0;
    bool small_sum = false;
    const bool allow_small = cfg_.facts.cc_major >= 8 &&
                             x.rows <= kernels::dense::k_small_gemm_max_m && (x.cols & 255) == 0;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || w->data == nullptr) continue;
        if (can_prefill_mxfp8_lt(*w, x.rows, cfg_.facts)) {
            ++mx_n;
        } else if (cfg_.facts.has_fp8 &&
                   !kernels::dense::supports_block_gemm_120a(*w, x.rows, cfg_.facts,
                                                             cfg_.profile.precision.paths) &&
                   (can_prefill_quant_dense(*w, x.rows) || can_prefill_native_fp8(*w, x.rows))) {
            ++fp8_n;
        } else if (cfg_.facts.cc_major >= 8 && x.rows >= 128 && (x.cols % 32) == 0 &&
                   use_prefill_w8a8(*w, x.rows, cfg_.facts)) {
            ++i8_n;
        } else if (allow_small && kernels::dense::supports_small_gemm_q8(*w, x.rows)) {
            ++small_n;
            small_sum = small_sum || kernels::dense::q8_1_needs_sum(w->format);
        }
    }
    if (mx_n >= 2) {
        const int m_pad = math::align_up(x.rows, 16);
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_sc_ws = c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, x.cols));
        if (!c.is_measuring()) {
            kernels::dense::quantize_mxfp8_rows(x.data, x.rows, m_pad, x.cols, x_fp8.data, nullptr,
                                                static_cast<uint8_t*>(x_sc_ws.data), c.stream);
        }
        return {x_fp8.data,
                nullptr,
                static_cast<const uint8_t*>(x_sc_ws.data),
                0,
                x.rows,
                m_pad,
                x.cols,
                false,
                true,
                false,
                false,
                true};
    }
    const bool do_i8 = i8_n >= 2 && i8_n >= fp8_n;
    if (!do_i8 && fp8_n >= 2) {
        const int m_pad = math::align_up(x.rows, 16);
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_scales = c.alloc<float>(m_pad, 1);
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, x.cols, x_fp8.data, x_scales.data,
                                             c.stream);
            zero_pad_tail(x_fp8.data, x.rows, m_pad, x.cols, c.stream);
        }
        return {x_fp8.data, x_scales.data, nullptr, 0, x.rows, m_pad, x.cols, true, false, false,
                false, true};
    }
    if (do_i8) {
        auto x_i8 = c.alloc<int8_t>(x.rows, x.cols);
        auto x_scales = c.alloc<float>(x.rows, 1);
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, x.cols, x_i8.data,
                                              x_scales.data, c.stream);
        }
        return {x_i8.data, x_scales.data, nullptr, 0, x.rows, x.rows, x.cols, false, false, false,
                false, true};
    }
    if (allow_small && small_n >= 2) {
        auto qws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(x.rows, x.cols));
        if (!c.is_measuring()) {
            kernels::dense::prepare_small_gemm_q8(x.data, x.rows, x.cols, small_sum, qws.data,
                                                  qws.bytes, c.stream);
        }
        return {qws.data, nullptr, nullptr, qws.bytes, x.rows, 0, x.cols, false, false, true,
                small_sum, true};
    }
    return {};
}

void Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                   nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> out,
                                   const QuantAct* prefill_act) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16: shape mismatch");
    if (kernels::dense::supports_bf16_row1_dot(w) &&
        (c.is_measuring() || (reinterpret_cast<std::uintptr_t>(x.data) & 15u) == 0u)) {
        if (!c.is_measuring()) kernels::dense::bf16_row1_dot(x.data, x.rows, w, out.data, c.stream);
        return;
    }
    if (kernels::dense::supports_block_gemm_120a(w, x.rows, cfg_.facts,
                                                 cfg_.profile.precision.paths) ||
        kernels::dense::supports_mx_mma(w, x.rows, cfg_.facts, cfg_.profile.precision.paths) ||
        kernels::dense::supports_fp8_a16(w, x.rows)) {
        make_linear(w).forward(c, x, out);
        return;
    }
    if (kernels::dense::supports_gemv(w, x.rows)) {
        if (w.format == weights::DenseFormat::exl3) {
            auto sc = c.scope();
            auto ws = c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(x.rows, w, cfg_.facts.sms));
            if (!c.is_measuring()) {
                kernels::dense::exl3_gemv(x.data, x.rows, w, nullptr, out.data, ws.data, ws.bytes,
                                          cfg_.facts.sms, c.stream);
            }
            return;
        }
        if (!c.is_measuring()) {
            kernels::dense::gemv_bf16(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                      cfg_.profile.precision.paths, c.stream);
        }
        return;
    }
    if (can_prefill_mxfp8_lt(w, x.rows, cfg_.facts)) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_mxfp8 && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols;
        auto x_fp8_local = reuse_x ? nn::Tensor<uint8_t>{} : c.alloc<uint8_t>(m_pad, w.cols);
        auto x_sc_local = reuse_x
                              ? nn::Workspace{}
                              : c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, w.cols));
        const bool need_y_pad = (m_pad != x.rows);
        auto y_pad =
            (need_y_pad || c.is_measuring()) ? c.alloc<__nv_bfloat16>(m_pad, w.rows) : out;
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) return;
        const void* x_q_ptr = reuse_x ? prefill_act->data : x_fp8_local.data;
        const void* x_s_ptr = reuse_x ? static_cast<const void*>(prefill_act->swizzled_scales)
                                      : x_sc_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_mxfp8_rows(x.data, x.rows, m_pad, w.cols, x_fp8_local.data,
                                                nullptr, static_cast<uint8_t*>(x_sc_local.data),
                                                c.stream);
        }
        if (kernels::blas::mxfp8_gemm(x_q_ptr, x_s_ptr, w.cols, w.data, w.swizzled_scales, w.cols,
                                      y_pad.data, w.rows, m_pad, w.rows, w.cols, blas_ws.data,
                                      blas_ws.bytes, c.stream)) {
            if (need_y_pad) {
                CUDA_CHECK(cudaMemcpyAsync(
                    out.data, y_pad.data,
                    static_cast<std::size_t>(x.rows) * w.rows * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            }
            return;
        }
        SEPPIA_CHECK(!(reuse_x && x.data == nullptr) &&
                         (prefill_act == nullptr || prefill_act->source_valid),
                     "qwen4::run_linear_bf16: mxfp8_gemm fallback requires valid bf16 input");
        perf::state().note("mxfp8_gemm_fallback", "mxfp8_gemm unsupported; using bf16 linear");
    }
    const bool is_native_fp8 = can_prefill_native_fp8(w, x.rows);
    if ((is_native_fp8 || can_prefill_quant_dense(w, x.rows)) && cfg_.facts.has_fp8) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        const int n_pad = math::align_up(w.rows, 16);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_fp8 && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols;
        const bool zero_copy_w = is_native_fp8 && (n_pad == w.rows);
        auto w_fp8 = zero_copy_w ? nn::Tensor<uint8_t>{} : c.alloc<uint8_t>(n_pad, w.cols);
        auto w_scales = is_native_fp8 ? nn::Tensor<float>{} : c.alloc<float>(n_pad, 1);
        auto x_fp8_local = reuse_x ? nn::Tensor<uint8_t>{} : c.alloc<uint8_t>(m_pad, w.cols);
        auto x_scales_local = reuse_x ? nn::Tensor<float>{} : c.alloc<float>(m_pad, 1);
        const bool need_y_pad = (m_pad != x.rows) || (n_pad != w.rows);
        if (w.format == weights::DenseFormat::exl3) {
            auto dq_sc = c.scope();
            auto stage = c.alloc_ws(kernels::dense::exl3_dequant_fp8_stage_bytes(w));
            if (!c.is_measuring()) {
                kernels::dense::exl3_dequant_fp8_rows(w, w_fp8.data, w_scales.data, stage.data,
                                                      stage.bytes, c.stream);
            }
        }
        auto y_pad = (need_y_pad || c.is_measuring()) ? c.alloc<__nv_bfloat16>(m_pad, n_pad) : out;
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) return;
        const void* x_q_ptr = reuse_x ? prefill_act->data : x_fp8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, w.cols, x_fp8_local.data,
                                             x_scales_local.data, c.stream);
            zero_pad_tail(x_fp8_local.data, x.rows, m_pad, w.cols, c.stream);
        }
        const void* w_q_ptr = zero_copy_w ? w.data : w_fp8.data;
        const float* w_s_ptr =
            is_native_fp8 ? static_cast<const float*>(w.scales) : w_scales.data;
        if (!zero_copy_w) {
            if (is_native_fp8) {
                CUDA_CHECK(cudaMemcpyAsync(w_fp8.data, w.data,
                                           static_cast<std::size_t>(w.rows) * w.cols,
                                           cudaMemcpyDeviceToDevice, c.stream));
            } else if (w.format != weights::DenseFormat::exl3) {
                kernels::dense::dequant_fp8_rows(w, w_fp8.data, w_scales.data, c.stream);
            }
            zero_pad_tail(w_fp8.data, w.rows, n_pad, w.cols, c.stream);
            if (!is_native_fp8) zero_pad_tail(w_scales.data, w.rows, n_pad, 1, c.stream);
        }
        if (kernels::blas::fp8_gemm(x_q_ptr, w.cols, w_q_ptr, w.cols, y_pad.data, n_pad, false,
                                    m_pad, n_pad, w.cols, false, blas_ws.data, blas_ws.bytes,
                                    c.stream, cfg_.profile.precision.paths.prefill_gemm,
                                    cfg_.facts.sms)) {
            if (!need_y_pad && (w.rows % 8) == 0) {
                kernels::dense::scale_bf16_rows_cols(out.data, w.rows, x_s_ptr, w_s_ptr, x.rows,
                                                     w.rows, c.stream);
            } else {
                kernels_q4::scale_bf16_unpad(y_pad.data, n_pad, out.data, w.rows, x_s_ptr, w_s_ptr,
                                             x.rows, w.rows, c.stream);
            }
            return;
        }
        SEPPIA_CHECK(!(reuse_x && x.data == nullptr) &&
                         (prefill_act == nullptr || prefill_act->source_valid),
                     "qwen4::run_linear_bf16: fp8_gemm fallback requires valid bf16 input");
        perf::state().note("fp8_gemm_fallback", "fp8_gemm unsupported; using bf16 linear");
    } else if (use_prefill_w8a8(w, x.rows, cfg_.facts)) {
        auto sc = c.scope();
        const bool unpack_native_i8 = x.rows >= 1024;
        const bool zero_copy_w = !unpack_native_i8;
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             !prefill_act->is_fp8 && !prefill_act->is_mxfp8 &&
                             !prefill_act->is_q8_small &&
                             prefill_act->rows == x.rows && prefill_act->cols == w.cols;
        auto w_i8 = zero_copy_w ? nn::Tensor<int8_t>{} : c.alloc<int8_t>(w.rows, w.cols);
        auto x_i8_local = reuse_x ? nn::Tensor<int8_t>{} : c.alloc<int8_t>(x.rows, w.cols);
        auto x_scales_local = reuse_x ? nn::Tensor<float>{} : c.alloc<float>(x.rows, 1);
        if (unpack_native_i8 && !c.is_measuring()) {
            kernels::dense::unpack_int8_rows(w, w_i8.data, w.rows, c.stream);
        }
        if (c.is_measuring()) return;
        const auto* x_q_ptr =
            reuse_x ? static_cast<const int8_t*>(prefill_act->data) : x_i8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, w.cols, x_i8_local.data,
                                              x_scales_local.data, c.stream);
        }
        kernels::dense::w8a8_gemm(
            {.x_i8 = x_q_ptr, .ldx = w.cols, .w_i8 = zero_copy_w ? w.data : w_i8.data,
             .ldw = w.cols, .x_scales = x_s_ptr, .w_scales = static_cast<const float*>(w.scales),
             .y_bf16 = out.data, .ldy = w.rows, .m = x.rows, .n = w.rows, .k = w.cols,
             .w_sign_mag = zero_copy_w},
            cfg_.facts, c.stream);
        return;
    } else if (cfg_.facts.cc_major >= 8 && kernels::dense::supports_small_gemm_q8(w, x.rows)) {
        const bool needs_sum = kernels::dense::q8_1_needs_sum(w.format);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_q8_small && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols && (!needs_sum || prefill_act->has_sum);
        auto sc = c.scope();
        auto qws = reuse_x ? nn::Workspace{}
                           : c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(x.rows, w.cols));
        if (!c.is_measuring()) {
            kernels::dense::small_gemm_bf16(
                x.data, x.rows, w.cols, w, out.data, reuse_x ? prefill_act->data : qws.data,
                reuse_x ? prefill_act->ws_bytes : qws.bytes, reuse_x, cfg_.facts,
                cfg_.profile.precision.paths, c.stream);
        }
        return;
    }
    make_linear(w).forward(c, x, out);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                                        nn::Tensor<const __nv_bfloat16> x,
                                                        const QuantAct* prefill_act) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16(c, w, x, out, prefill_act);
    return out;
}

void Qwen4Runtime::run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                            nn::Tensor<const __nv_bfloat16> x,
                                            nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                            const QuantAct* prefill_act, int q8_slot) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16_prepared: shape mismatch");
    if (q8_ready && kernels::dense::can_prepare_q8_1(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16_prepared(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream, q8_slot);
        return;
    }
    run_linear_bf16(c, w, x, out, prefill_act);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16_prepared(
    nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
    const QuantAct* prefill_act, int q8_slot) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16_prepared(c, w, x, out, q8_ready, prefill_act, q8_slot);
    return out;
}

const float* Qwen4Runtime::next_layer_norm_w(int layer_idx, int end_layer, bool fuse_head_norm,
                                             int tokens) const noexcept {
    const int next = layer_idx + 1;
    const bool is_layer = next < end_layer;
    const HcWeights* hc = nullptr;
    if (is_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        if (!nlw.has_ple) hc = &nlw.hc_attn;
    } else if (next == model_.num_layers && fuse_head_norm) {
        hc = &weights_->hc_head;
    }
    if (hc == nullptr) return nullptr;
    if (tokens > 0 &&
        hc_uses_norm_down_fp8(*hc, tokens, model_.hidden, eff_hc_lowrank(model_), is_layer)) {
        return nullptr;
    }
    return hc->norm;
}

bool Qwen4Runtime::next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                          int tokens) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return !nlw.has_ple && hc_down_is_dp4a(nlw.hc_attn, tokens);
    }
    return next == model_.num_layers && fuse_head_norm && hc_down_is_dp4a(weights_->hc_head, tokens);
}

void Qwen4Runtime::stage_ple_from_slot(int slot, int slot_id, std::span<const int32_t> tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    SEPPIA_CHECK(slot == 0 || slot == 1, "qwen4: invalid PLE staging slot");
    state_->ple_prefetch.wait_slot(slot);
    const PleParams& pp = weights_->ple_table.params();
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    const auto idx = static_cast<std::size_t>(slot);
    if (state_->ple_host_in_flight[idx]) {
        cuda::sync_stage(state_->ple_host_done[idx]);
        state_->ple_host_in_flight[idx] = false;
    }
    const auto prev_tokens = slot_ple_prev_span(*state_, *weights_, slot_id);
    std::byte* const host_dst = state_->ple_host_ring[idx].data();
    constexpr std::size_t k_stack_rows =
        static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(k_max_ple_heads);
    std::array<int32_t, k_stack_rows> stack_ids{};
    std::vector<int32_t> heap_ids;
    if (n_rows > k_stack_rows) heap_ids.resize(n_rows);
    const std::span<int32_t> ids =
        (n_rows <= k_stack_rows) ? std::span<int32_t>(stack_ids.data(), n_rows) : std::span<int32_t>(heap_ids);
    hash_tokens(pp, tokens, prev_tokens, ids);
    weights_->ple_table.gather_rows_raw(ids, host_dst);
    if (state_->ple_dev_in_use[idx]) {
        state_->ple_consumed_event[idx].wait(state_->ple_copy_stream.get());
        state_->ple_dev_in_use[idx] = false;
    }
    state_->ple_dev_raw[idx].copy_from_host_async(host_dst, n_rows * state_->ple_row_bytes,
                                                  state_->ple_copy_stream.get());
    state_->ple_ready_event[idx].record(state_->ple_copy_stream.get());
    state_->ple_host_done[idx].record(state_->ple_copy_stream.get());
    state_->ple_host_in_flight[idx] = true;
    state_->ple_active_slot = slot;
}

void Qwen4Runtime::submit_ple_prefetch_rows(int slot, std::vector<int32_t> row_ids) {
    if (!state_->has_ple || row_ids.empty()) return;
    SEPPIA_CHECK(slot == 0 || slot == 1, "qwen4: invalid PLE prefetch slot");
    const auto idx = static_cast<std::size_t>(slot);
    const std::size_t copy_bytes = row_ids.size() * state_->ple_row_bytes;
    std::byte* const host_dst = state_->ple_host_ring[idx].data();
    const Stream copy_stream = state_->ple_copy_stream.get();
    cuda::Event* const host_done = &state_->ple_host_done[idx];
    cuda::Event* const consumed_ev = &state_->ple_consumed_event[idx];
    cuda::Event* const ready_ev = &state_->ple_ready_event[idx];
    cuda::DeviceBuffer* const dev_dst = &state_->ple_dev_raw[idx];
    const int dev_id = state_->ple_device_id;
    const bool wait_host = state_->ple_host_in_flight[idx];
    const bool wait_dev = state_->ple_dev_in_use[idx];

    state_->ple_prefetch.submit(PlePrefetchJob{
        .slot = slot,
        .table = &weights_->ple_table,
        .row_ids = std::move(row_ids),
        .host_dst = host_dst,
        .before_gather =
            [dev_id, wait_host, host_done] {
                CUDA_CHECK(cudaSetDevice(dev_id));
                if (wait_host) cuda::sync_stage(*host_done);
            },
        .after_gather =
            [wait_dev, consumed_ev, dev_dst, host_dst, copy_bytes, copy_stream, ready_ev,
             host_done] {
                if (wait_dev) consumed_ev->wait(copy_stream);
                dev_dst->copy_from_host_async(host_dst, copy_bytes, copy_stream);
                ready_ev->record(copy_stream);
                host_done->record(copy_stream);
            },
    });
    state_->ple_host_in_flight[idx] = true;
}

void Qwen4Runtime::submit_ple_prefetch(int slot, std::span<const int32_t> tokens,
                                       std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    const PleParams& pp = weights_->ple_table.params();
    SEPPIA_CHECK(static_cast<int>(tokens.size()) <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    std::vector<int32_t> row_ids(tokens.size() * pp.n_heads);
    hash_tokens(pp, tokens, prev_tokens, row_ids);
    submit_ple_prefetch_rows(slot, std::move(row_ids));
}

void Qwen4Runtime::upload_prefill_tokens_ring(std::span<const PrefillSlice> slices,
                                              bool use_safe_tokens, int32_t* dev_tokens_dst,
                                              bool upload_ple_prev, cudaStream_t stream) {
    auto tok_of = [&](const PrefillSlice& s) noexcept {
        return use_safe_tokens ? s.safe_tokens : s.raw_tokens;
    };
    int total_tokens = 0;
    for (const PrefillSlice& s : slices) total_tokens += static_cast<int>(tok_of(s).size());
    if ((dev_tokens_dst == nullptr || total_tokens <= 0) && !upload_ple_prev) return;

    const int ring_slot = state_->prefill_tok_ring_slot;
    const auto idx = static_cast<std::size_t>(ring_slot);
    int32_t* const host_toks = state_->host_prefill_tokens_pinned[idx];
    if (!upload_ple_prev && slices.size() == 1 &&
        (host_toks == nullptr || total_tokens > state_->prefill_tok_ring_cap)) {
        perf::state().note("pageable_h2d",
                           "qwen4::prefill: token upload fell back to pageable H2D");
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_dst, tok_of(slices[0]).data(),
                                   static_cast<std::size_t>(total_tokens) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        return;
    }

    state_->prefill_tok_ring_slot ^= 1;
    if (state_->prefill_tok_in_flight[idx]) {
        cuda::sync_stage(state_->prefill_tok_done[idx]);
        state_->prefill_tok_in_flight[idx] = false;
    }
    if (dev_tokens_dst != nullptr && total_tokens > 0) {
        SEPPIA_CHECK(host_toks != nullptr && total_tokens <= state_->prefill_tok_ring_cap,
                     "qwen4::upload_prefill_tokens: pinned token ring unavailable or exceeded");
        int off = 0;
        for (const PrefillSlice& s : slices) {
            const auto sp = tok_of(s);
            if (sp.empty()) continue;
            std::memcpy(host_toks + off, sp.data(), sp.size() * sizeof(int32_t));
            off += static_cast<int>(sp.size());
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_dst, host_toks,
                                   static_cast<std::size_t>(total_tokens) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    if (upload_ple_prev) {
        int32_t* const host_prev = state_->host_prefill_ple_prev_pinned[idx];
        SEPPIA_CHECK(host_prev != nullptr && state_->dev_slot_ple_prev != nullptr,
                     "qwen4::upload_prefill_tokens: pinned PLE prev ring not initialized");
        const int n_prev = ple_prev_count(*weights_);
        const int slots = std::max(1, state_->max_slots);
        std::fill_n(host_prev, static_cast<std::size_t>(slots) * k_max_ple_ngram, int32_t{-1});
        if (n_prev > 0) {
            for (const PrefillSlice& s : slices) {
                const auto sid = static_cast<std::size_t>(s.kv.slot_id);
                std::copy_n(state_->host_slot_ple_prev[sid].data(), n_prev,
                            host_prev + sid * k_max_ple_ngram);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_slot_ple_prev, host_prev,
            static_cast<std::size_t>(slots) * k_max_ple_ngram * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
    }
    state_->prefill_tok_done[idx].record(stream);
    state_->prefill_tok_in_flight[idx] = true;
}

void Qwen4Runtime::emit_attn_out(nn::Ctx& c, const weights::Dense& w,
                                 nn::Tensor<const __nv_bfloat16> in,
                                 nn::Tensor<__nv_bfloat16> out, bool in_q8_ready,
                                 const kernels_q4::HcWriteSpec* hc_write,
                                 const QuantAct* prefill_act) const {
    if (hc_write != nullptr) {
        auto ws_sc = c.scope();
        const kernels::dense::Fp8A16Workspace fws =
            alloc_fp8_a16_ws(c, w.rows, w.cols, in.rows, cfg_.facts);
        if (!c.is_measuring()) {
            kernels_q4::hc_write_fp8(in.data, in.rows, w, *hc_write, fws, cfg_.facts,
                                     cfg_.profile.precision.paths, c.stream);
        }
        return;
    }
    run_linear_bf16_prepared(c, w, in, out, in_q8_ready, prefill_act);
}

void Qwen4Runtime::stage_embed_if_host(std::span<const int32_t> tokens) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= k_max_step_rows, "qwen4: host embed stage exceeds k_max_step_rows");
    const std::size_t rb = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(id >= 0 && id < model_.vocab_size, "qwen4: token id out of range");
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_embed_stage + static_cast<std::size_t>(i) * model_.hidden,
            base + static_cast<std::size_t>(id) * rb, rb, cudaMemcpyHostToDevice, stream_.get()));
    }
}

void Qwen4Runtime::wait_step_in_consumed() noexcept {
    if (!state_ || !state_->step_in_in_flight) return;
    if (state_->ev_in_consumed) {
        cuda::sync_stage(state_->ev_in_consumed);
    }
    state_->step_in_in_flight = false;
}

const HcWeights* Qwen4Runtime::next_layer_hc(int layer_idx, int end_layer) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        if (!nlw.has_ple) return &nlw.hc_attn;
    }
    return nullptr;
}

HcPrefillCache Qwen4Runtime::init_hc_prefill_cache(nn::Ctx& c, int tokens) const {
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_lowrank = eff_hc_lowrank(model_);
    if (tokens < k_hc_prefill_min_tokens || !kernels_q4::supports_hc_read_prefill(hidden, hc_count)) {
        return {};
    }
    bool needs_xq = false;
    bool needs_xn_bf16 = false;
    auto check_hc = [&](const HcWeights& hc, bool need_inject) noexcept {
        const HcPrefillPlan p =
            plan_hc_prefill(hc, need_inject, tokens, hidden, hc_count, hc_lowrank, cfg_.facts);
        if (!p.supported) return false;
        if (p.quant_mode == kernels_q4::HcPrefillQuant::none) {
            needs_xn_bf16 = true;
        } else {
            needs_xq = true;
        }
        return true;
    };
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        if (!check_hc(lw.hc_attn, true) || !check_hc(lw.hc_mlp, true)) return {};
    }
    if (num_taps_ > 0 && !check_hc(weights_->hc_head, false)) return {};

    const int hc_dim = hc_count * hidden;
    HcPrefillCache cache{};
    cache.enabled = true;
    cache.rs = c.alloc<float>(tokens, hc_count).data;
    cache.inj[0] = c.alloc<float>(tokens, hc_count).data;
    cache.inj[1] = c.alloc<float>(tokens, hc_count).data;
    cache.m_pad = math::align_up(tokens, 16);
    if (needs_xq) {
        cache.xq = c.alloc<uint8_t>(cache.m_pad, hc_dim).data;
        cache.xs = c.alloc<float>(cache.m_pad, 1).data;
    }
    if (needs_xn_bf16) {
        cache.xn_bf16 = c.alloc<__nv_bfloat16>(tokens, hc_dim).data;
    }
    return cache;
}

void Qwen4Runtime::emit_hc_read_prefill(nn::Ctx& c, kernels_q4::HcReadPrefillArgs ra,
                                        HcPrefillCache& hc_cache, const HcWeights* next_hc,
                                        bool need_next_inject, bool flip_inj_slot,
                                        float* explicit_inj_out) const {
    const int tokens = ra.tokens;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_dim = hc_count * hidden;
    ra.hidden = hidden;
    ra.hc_count = hc_count;
    ra.eps = model_.rms_norm_eps;
    const HcPrefillPlan next_plan =
        (next_hc != nullptr)
            ? plan_hc_prefill(*next_hc, need_next_inject, tokens, hidden, hc_count,
                              eff_hc_lowrank(model_), cfg_.facts)
            : HcPrefillPlan{};
    const bool do_read = (next_hc != nullptr && next_plan.supported);
    const int next_slot = flip_inj_slot ? (hc_cache.inj_slot ^ 1) : hc_cache.inj_slot;
    float* const next_inj_dst =
        explicit_inj_out != nullptr ? explicit_inj_out : hc_cache.inj[next_slot];
    if (!c.is_measuring()) {
        if (do_read) {
            ra.next_norm_w = next_hc->norm;
            ra.next_inject = next_plan.fuse_inject ? next_plan.inj_w : weights::Dense{};
            ra.rs_out = hc_cache.rs;
            ra.xn_bf16_out = (next_plan.quant_mode == kernels_q4::HcPrefillQuant::none)
                                 ? hc_cache.xn_bf16
                                 : nullptr;
            ra.xq_out = hc_cache.xq;
            ra.xs_out = hc_cache.xs;
            ra.next_inject_out = next_plan.fuse_inject ? next_inj_dst : nullptr;
            ra.quant_mode = next_plan.quant_mode;
        }
        kernels_q4::hc_read_prefill(ra, c.stream);
        if (do_read && next_plan.quant_mode == kernels_q4::HcPrefillQuant::fp8 &&
            hc_cache.m_pad > tokens) {
            zero_pad_tail(static_cast<uint8_t*>(hc_cache.xq), tokens, hc_cache.m_pad, hc_dim,
                          c.stream);
            zero_pad_tail(hc_cache.xs, tokens, hc_cache.m_pad, 1, c.stream);
        }
    }
    hc_cache.inj_slot = next_slot;
    hc_cache.valid = do_read;
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                                   nn::Tensor<const __nv_bfloat16> hc_state,
                                                   nn::Tensor<const __nv_bfloat16> pre_normed,
                                                   float* inject_out, bool xn_q8_ready,
                                                   bool emit_x_q8, uint16_t* taps, int num_taps,
                                                   int tap_slot, bool& x_q8_ready,
                                                   HcPrefillCache* hc_cache) const {
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_lowrank = eff_hc_lowrank(model_);
    const int hc_dim = hc_count * hidden;
    const bool want_tap = (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps);
    uint16_t* const tap_ptr = want_tap ? taps : nullptr;
    const std::size_t tap_row_elems = want_tap ? static_cast<std::size_t>(num_taps) * hidden : 0u;
    const std::size_t tap_col_off = want_tap ? static_cast<std::size_t>(tap_slot) * hidden : 0u;
    x_q8_ready = false;

    auto mixed = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    if (hc_cache != nullptr) {
        const bool need_inject = (inject_out != nullptr);
        const HcPrefillPlan plan =
            plan_hc_prefill(hc, need_inject, tokens, hidden, hc_count, hc_lowrank, cfg_.facts);
        if (plan.supported) {
            if (!hc_cache->valid) {
                kernels_q4::HcReadPrefillArgs ra{};
                ra.hc_state_ro = hc_state.data;
                ra.tokens = tokens;
                emit_hc_read_prefill(c, ra, *hc_cache, &hc, need_inject, false, inject_out);
            }

            auto raw_lo = c.alloc<__nv_bfloat16>(tokens, plan.down_w.rows);
            if (plan.quant_mode == kernels_q4::HcPrefillQuant::fp8) {
                const QuantAct qa{.data = hc_cache->xq,
                                  .scales = hc_cache->xs,
                                  .rows = tokens,
                                  .m_pad = hc_cache->m_pad,
                                  .cols = hc_dim,
                                  .is_fp8 = true,
                                  .active = true};
                run_linear_bf16(c, plan.down_w, {nullptr, tokens, hc_dim}, raw_lo, &qa);
            } else if (plan.quant_mode == kernels_q4::HcPrefillQuant::int8) {
                auto sc = c.scope();
                const bool unpack_w = tokens >= 1024;
                auto w_i8 = unpack_w ? c.alloc<int8_t>(plan.down_w.rows, hc_dim)
                                     : nn::Tensor<int8_t>{};
                if (!c.is_measuring()) {
                    if (unpack_w) {
                        kernels::dense::unpack_int8_rows(plan.down_w, w_i8.data, plan.down_w.rows,
                                                         c.stream);
                    }
                    kernels::dense::w8a8_gemm(
                        {.x_i8 = hc_cache->xq, .ldx = hc_dim,
                         .w_i8 = unpack_w ? w_i8.data : plan.down_w.data, .ldw = hc_dim,
                         .x_scales = hc_cache->xs,
                         .w_scales = static_cast<const float*>(plan.down_w.scales),
                         .y_bf16 = raw_lo.data, .ldy = plan.down_w.rows, .m = tokens,
                         .n = plan.down_w.rows, .k = hc_dim, .w_sign_mag = !unpack_w},
                        cfg_.facts, c.stream);
                }
            } else {
                const nn::Tensor<const __nv_bfloat16> xn_view{hc_cache->xn_bf16, tokens, hc_dim};
                run_linear_bf16(c, plan.down_w, xn_view, raw_lo);
            }

            const bool merged_tail =
                need_inject && !plan.fuse_inject && plan.down_w.rows == hc_lowrank + hc_count;
            nn::Tensor<__nv_bfloat16> raw_inj{};
            if (plan.sep_inject_linear) {
                const nn::Tensor<const __nv_bfloat16> xn_view{hc_cache->xn_bf16, tokens, hc_dim};
                raw_inj = run_linear_bf16(c, hc.inject, xn_view);
            }
            if (hc.up.format == weights::DenseFormat::fp8 ||
                hc.up.format == weights::DenseFormat::int8) {
                const bool up_is_fp8 = (hc.up.format == weights::DenseFormat::fp8);
                auto lq = c.alloc<uint8_t>(tokens, hc_lowrank);
                auto ls = c.alloc<float>(tokens, 1);
                auto lo_tmp = plan.sep_inject_linear ? c.alloc<__nv_bfloat16>(tokens, hc_lowrank)
                                                     : nn::Tensor<__nv_bfloat16>{};
                if (!c.is_measuring()) {
                    if (plan.sep_inject_linear) {
                        kernels_q4::hc_silu_div_and_inject(raw_lo.data, raw_inj.data, lo_tmp.data,
                                                           inject_out, tokens, hc_lowrank, hc_count,
                                                           false, c.stream);
                        kernels_q4::hc_silu_div_quant(raw_lo.data, plan.down_w.rows, lq.data,
                                                      ls.data, nullptr, tokens, hc_lowrank,
                                                      hc_count, false, up_is_fp8, c.stream);
                    } else {
                        kernels_q4::hc_silu_div_quant(
                            raw_lo.data, plan.down_w.rows, lq.data, ls.data,
                            merged_tail ? inject_out : nullptr, tokens, hc_lowrank, hc_count,
                            merged_tail, up_is_fp8, c.stream);
                    }
                    kernels_q4::hc_up_pre_mix_prefill(
                        lq.data, ls.data, hc.up, hc_state.data, hc_cache->rs, hc.norm, mixed.data,
                        tokens, hidden, hc_count, hc_lowrank, c.stream, taps, num_taps, tap_slot);
                }
            } else {
                auto lo_bf = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
                if (!c.is_measuring()) {
                    kernels_q4::hc_silu_div_and_inject(
                        raw_lo.data, raw_inj.data, lo_bf.data,
                        (need_inject && !plan.fuse_inject) ? inject_out : nullptr, tokens,
                        hc_lowrank, hc_count, merged_tail, c.stream);
                    kernels_q4::hc_up_pre_mix_prefill(
                        lo_bf.data, nullptr, hc.up, hc_state.data, hc_cache->rs, hc.norm,
                        mixed.data, tokens, hidden, hc_count, hc_lowrank, c.stream, taps, num_taps,
                        tap_slot);
                }
            }
            return mixed;
        }
    }
    const bool merged_down = hc.has_merged_down_inject();
    const bool merged_or_no_inj = (inject_out == nullptr || merged_down);
    const weights::Dense& down_w = merged_down ? hc.down_inject : hc.down;
    const weights::Dense* const sep_inj =
        (inject_out != nullptr && !merged_down && hc.inject.data != nullptr) ? &hc.inject : nullptr;
    const int tail_rows = (inject_out != nullptr && merged_down) ? hc_count : 0;
    const bool can_fused_up =
        (!emit_x_q8 || !kernels::dense::is_native_format(hc.up.format)) &&
        kernels::dense::can_gemv_gated_mix(hc.up, tokens, hc_count, hidden);

    nn::Tensor<const __nv_bfloat16> xn = pre_normed;
    bool q8_xn = (pre_normed.rows > 0) && xn_q8_ready;
    bool lo_q8 = false;
    int lo_q8_slot = can_fused_up ? 1 : 0;
    nn::Tensor<__nv_bfloat16> lo{nullptr, tokens, hc_lowrank};

    if (pre_normed.rows == 0 &&
        hc_uses_norm_down_fp8(hc, tokens, hidden, hc_lowrank, inject_out != nullptr)) {
        auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
        lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
        auto ws_sc = c.scope();
        const auto fws = alloc_fp8_a16_ws(c, down_w.rows, down_w.cols, tokens, cfg_.facts);
        if (!c.is_measuring()) {
            kernels_q4::hc_norm_down_fp8(hc_state.data, tokens, hidden, hc_lowrank, hc.norm, down_w,
                                         sep_inj, model_.rms_norm_eps, xn_buf.data, lo.data,
                                         inject_out, fws, cfg_.facts, cfg_.profile.precision.paths,
                                         c.stream);
        }
        xn = xn_buf;
    } else {
        if (pre_normed.rows == 0) {
            auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
            if (!c.is_measuring()) {
                const auto q8_xn_buf = q8_scratch_if(hc_down_is_dp4a(hc, tokens));
                q8_xn = kernels_q4::grouped_rms_norm_bf16(
                    hc_state.data, hc.norm, xn_buf.data, tokens, hc_count, hidden,
                    model_.rms_norm_eps, c.stream, q8_xn_buf.qs, q8_xn_buf.ds);
            }
            xn = xn_buf;
        }
        if (cfg_.facts.cc_major >= 8 && merged_or_no_inj &&
            (!emit_x_q8 || tokens <= kernels::dense::k_max_batch_decode_m) &&
            kernels::dense::supports_small_gemm_hc_mix(down_w, hc.up, tokens, hc_lowrank, tail_rows,
                                                       hc_count, hidden)) {
            auto hws = c.alloc_ws(kernels::dense::small_gemm_hc_mix_scratch_bytes(
                tokens, hc_dim, down_w.rows, hc_lowrank));
            if (!c.is_measuring()) {
                kernels::dense::small_gemm_hc_mix(
                    xn.data, tokens, hc_dim, down_w, hc.up, hc_lowrank, tail_rows, hc_count, hidden,
                    1.0f / static_cast<float>(hc_count), 2.0f, tail_rows > 0 ? inject_out : nullptr,
                    mixed.data, tap_ptr, tap_row_elems, tap_col_off, hws.data, hws.bytes,
                    cfg_.facts, cfg_.profile.precision.paths, c.stream, emit_x_q8 ? 0 : -1);
                x_q8_ready = emit_x_q8;
            }
            return mixed;
        }

        const bool want_lo_q8 = kernels::dense::can_prepare_q8_1(hc.up, tokens);
        const bool use_fp8_silu_down = merged_or_no_inj &&
                                       (hc_lowrank + tail_rows) == down_w.rows &&
                                       kernels::dense::supports_fp8_a16(down_w, tokens);
        const bool use_fused_down =
            !use_fp8_silu_down && merged_or_no_inj &&
            (want_lo_q8 || kernels::dense::is_native_format(down_w.format)) &&
            kernels::dense::can_gemv_silu_q8(down_w, tokens, hc_lowrank, tail_rows);
        lo_q8_slot = (use_fused_down || can_fused_up) ? 1 : 0;

        if (use_fp8_silu_down || use_fused_down) {
            const kernels::dense::SiluQ8Spec spec{
                .silu_rows = hc_lowrank, .tail_rows = tail_rows,
                .pre_scale = 1.0f / static_cast<float>(hc_count), .tail_scale = 2.0f,
                .q8_in_slot = 0, .q8_out_slot = lo_q8_slot};
            float* const tail_dst = tail_rows > 0 ? inject_out : nullptr;
            if (use_fp8_silu_down) {
                lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
                auto ws_sc = c.scope();
                const auto fws = alloc_fp8_a16_ws(c, down_w.rows, down_w.cols, tokens, cfg_.facts);
                if (!c.is_measuring()) {
                    kernels::dense::fp8_a16_silu_tail(xn.data, tokens, down_w, spec, lo.data,
                                                      tail_dst, fws, cfg_.facts,
                                                      cfg_.profile.precision.paths, c.stream);
                }
            } else {
                const bool emit_lo_q8 =
                    want_lo_q8 && !kernels::dense::is_native_format(down_w.format) &&
                    down_w.format != weights::DenseFormat::fp8;
                lo_q8 = emit_lo_q8;
                if (!emit_lo_q8) lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
                if (!c.is_measuring()) {
                    kernels::dense::gemv_silu_q8(xn.data, tokens, hc_dim, down_w, spec, q8_xn,
                                                 emit_lo_q8 ? nullptr : lo.data, tail_dst,
                                                 cfg_.facts, cfg_.profile.precision.paths,
                                                 c.stream);
                }
            }
        } else {
            lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
            const auto q8_lo = q8_scratch_if(!c.is_measuring() && want_lo_q8, lo_q8_slot);
            const bool has_sep = (sep_inj != nullptr);
            if (!merged_down && !q8_xn && has_sep) {
                q8_xn = prepare_shared_x(c, xn, {&hc.down, &hc.inject});
            }
            const QuantAct qx_hc =
                (!merged_down && has_sep) ? prepare_prefill_act(c, xn, {&hc.down, &hc.inject})
                                          : QuantAct{};
            auto raw_lo = run_linear_bf16_prepared(c, down_w, xn, q8_xn, &qx_hc);
            nn::Tensor<__nv_bfloat16> raw_inj =
                has_sep ? run_linear_bf16_prepared(c, hc.inject, xn, q8_xn, &qx_hc)
                        : nn::Tensor<__nv_bfloat16>{};
            if (!c.is_measuring()) {
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw_lo.data, raw_inj.data, lo.data, inject_out, tokens, hc_lowrank, hc_count,
                    merged_down, c.stream, q8_lo.qs, q8_lo.ds);
            }
        }
    }

    const bool use_hc_mix_fp8 = (hc_count == k_hc_count) && (hc.up.rows == hc_dim) &&
                                (hc.up.row_map == nullptr) &&
                                kernels::dense::supports_fp8_a16(hc.up, tokens);
    if (use_hc_mix_fp8) {
        auto ws_sc = c.scope();
        const auto fws = alloc_fp8_a16_ws(c, hc.up.rows, hc.up.cols, tokens, cfg_.facts);
        if (!c.is_measuring()) {
            kernels_q4::hc_mix_fp8(lo.data, xn.data, tokens, hc.up, mixed.data, fws, cfg_.facts,
                                   cfg_.profile.precision.paths, c.stream, taps, num_taps,
                                   tap_slot);
        }
    } else if (can_fused_up) {
        if (!c.is_measuring()) {
            kernels::dense::gemv_gated_mix(
                lo.data, xn.data, tokens, hc_lowrank, hc.up,
                {.groups = hc_count, .group_dim = hidden, .q8_in_slot = lo_q8_slot,
                 .q8_out_slot = 0, .emit_q8 = emit_x_q8, .tap_out = tap_ptr,
                 .tap_row_elems = tap_row_elems, .tap_col_offset = tap_col_off},
                lo_q8, mixed.data, cfg_.facts, cfg_.profile.precision.paths, c.stream);
        }
        x_q8_ready = emit_x_q8;
    } else {
        auto gate = run_linear_bf16_prepared(c, hc.up, lo, lo_q8, nullptr, lo_q8_slot);
        if (!c.is_measuring()) {
            const auto q8_x = q8_scratch_if(emit_x_q8, 0);
            x_q8_ready = kernels_q4::hc_pre_mix(xn.data, gate.data, mixed.data, tokens, hidden,
                                                hc_count, c.stream, taps, num_taps, tap_slot,
                                                q8_x.qs, q8_x.ds);
        }
    }
    return mixed;
}

void Qwen4Runtime::run_ple_layer(nn::Ctx& c, const LayerWeights& lw,
                                 nn::Tensor<__nv_bfloat16> hc_state, int tokens,
                                 const DeferredStash* deferred, const int32_t* ple_tokens_dev,
                                 int slot_id, std::span<const PrefillSlotSlice> prefill_slices,
                                 const BatchStepSlots* batch_slots) const {
    if (!state_->has_ple || !lw.ple.valid() || tokens <= 0) return;

    const PleParams& pp = weights_->ple_table.params();
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_dim = hc_count * hidden;
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, 0, nullptr};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);

    auto tmp = c.scope();
    auto ple_emb = c.alloc<__nv_bfloat16>(tokens, pp.embed_dim);
    if (!c.is_measuring()) {
        if (weights_->ple_uva_dev_ptr != nullptr && ple_tokens_dev != nullptr) {
            if (batch_slots != nullptr) {
                kernels_q4::ple_uva_gather_dequant_slots(
                    weights_->ple_table.storage(), weights_->ple_uva_dev_ptr,
                    weights_->ple_dev_params, ple_tokens_dev, state_->dev_slot_ple_prev,
                    k_max_ple_ngram, batch_slots->slots_dev, batch_slots->bucket_slots, tokens,
                    ple_emb.data, c.stream, batch_slots->slot_trees_dev);
            } else if (!prefill_slices.empty()) {
                for (const PrefillSlotSlice& sl : prefill_slices) {
                    kernels_q4::ple_uva_gather_dequant(
                        weights_->ple_table.storage(), weights_->ple_uva_dev_ptr,
                        weights_->ple_dev_params, ple_tokens_dev + sl.offset,
                        row_ptr(state_->dev_slot_ple_prev, sl.slot_id, k_max_ple_ngram), nullptr,
                        sl.tokens, row_ptr(ple_emb.data, sl.offset, pp.embed_dim), c.stream);
                }
            } else {
                const int8_t* tree_parent =
                    (deferred && deferred->tree_spec) ? deferred->tree_spec->parent : nullptr;
                kernels_q4::ple_uva_gather_dequant(
                    weights_->ple_table.storage(), weights_->ple_uva_dev_ptr,
                    weights_->ple_dev_params, ple_tokens_dev,
                    state_->step_in_dev ? state_->step_in_dev->ple_prev : nullptr, tree_parent,
                    tokens, ple_emb.data, c.stream);
            }
        } else {
            const weights::Storage st = weights_->ple_table.storage();
            void* const raw_dev =
                state_->ple_dev_raw[static_cast<std::size_t>(state_->ple_active_slot)].data();
            if (const auto dfmt = model::storage_to_dense(st); dfmt.has_value()) {
                weights::Dense raw_d{raw_dev, nullptr, nullptr, nullptr,
                                     tokens * pp.n_heads, pp.head_dim, 0, *dfmt};
                kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
            } else {
                kernels_q4::dequant_ple_scalar(raw_dev, st, weights_->ple_table.fp8_scale(),
                                               tokens * pp.embed_dim, ple_emb.data, c.stream);
            }
        }
    }

    const bool q8_ple = prepare_shared_x(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    const QuantAct qx_ple = prepare_prefill_act(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    auto key = run_linear_bf16_prepared(c, lw.ple.key, ple_emb, q8_ple, &qx_ple);
    auto val = run_linear_bf16_prepared(c, lw.ple.value, ple_emb, q8_ple, &qx_ple);
    auto query = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    if (c.is_measuring()) return;

    kernels_q4::grouped_rms_norm_bf16(key.data, lw.ple.norm_key, key.data, tokens, hc_count, hidden,
                                      model_.rms_norm_eps, c.stream);
    kernels_q4::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, query.data, tokens,
                                      hc_count, hidden, model_.rms_norm_eps, c.stream);
    kernels_q4::ple_gate_value(key.data, query.data, val.data, gated.data, tokens, hc_count, hidden,
                               c.stream);
    kernels_q4::grouped_rms_norm_bf16(gated.data, lw.ple.norm_conv, gated_norm.data, tokens,
                                      hc_count, hidden, model_.rms_norm_eps, c.stream);
    if (batch_slots != nullptr) {
        kernels_q4::ple_dilated_conv1d_deferred_slots(
            gated_norm.data, gated.data, lw.ple.conv_w, state_->ple_conv,
            state_->ple_conv_slot_stride, hc_state.data, state_->ple_conv_in_stash,
            batch_slots->slots_dev, batch_slots->bucket_slots, hc_dim, pp.conv_k, pp.ngram_size,
            c.stream, batch_slots->slot_trees_dev);
    } else if (deferred != nullptr && deferred->ple_conv_in != nullptr) {
        float* const ple_conv_s =
            row_ptr(state_->ple_conv, slot_id, static_cast<int>(state_->ple_conv_slot_stride));
        kernels_q4::ple_dilated_conv1d_silu_add_deferred(
            gated_norm.data, gated.data, lw.ple.conv_w, ple_conv_s, hc_state.data,
            deferred->ple_conv_in, tokens, hc_dim, pp.conv_k, pp.ngram_size, deferred->tree_spec,
            c.stream);
    } else {
        for (const PrefillSlotSlice& sl : slices) {
            float* const ple_conv_s = row_ptr(state_->ple_conv, sl.slot_id,
                                              static_cast<int>(state_->ple_conv_slot_stride));
            kernels_q4::ple_dilated_conv1d_silu_add(
                row_ptr(gated_norm.data, sl.offset, hc_dim), row_ptr(gated.data, sl.offset, hc_dim),
                lw.ple.conv_w, ple_conv_s, ple_conv_s, row_ptr(hc_state.data, sl.offset, hc_dim),
                sl.tokens, hc_dim, pp.conv_k, pp.ngram_size, c.stream, nullptr, -1, 0);
        }
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_gdn_layer(
    nn::Ctx& c, const LayerWeights& lw, int gdn_idx, nn::Tensor<const __nv_bfloat16> x,
    bool x_q8_ready, bool is_prefill, const DeferredStash* deferred, int slot_id,
    std::span<const PrefillSlotSlice> prefill_slices, const BatchStepSlots* batch_slots,
    const kernels_q4::HcWriteSpec* hc_write) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, 0, nullptr};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);
    const bool l2_persist_on =
        cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
    const int eff_slots = batch_slots != nullptr ? std::max(1, batch_slots->bucket_slots) : 1;
    const kernels::gdn::Shape shape =
        make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, lw.gdn.head_map,
                       eff_slots, l2_persist_on);
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();

    auto out = hc_write == nullptr ? c.alloc<__nv_bfloat16>(tokens, hidden)
                                   : nn::Tensor<__nv_bfloat16>{};
    auto tmp = c.scope();

    const bool use_deferred = (deferred != nullptr && deferred->use_banks);
    const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
    const bool merged_qkvz_ba = merged_qkvz && lw.gdn.qkv_z_has_ba;
    const bool merged_ba = (lw.gdn.ba.data != nullptr);
    const auto gdn_ws = {merged_qkvz ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                         merged_qkvz ? nullptr : &lw.gdn.z,
                         merged_qkvz_ba ? nullptr : (merged_ba ? &lw.gdn.ba : &lw.gdn.b),
                         (merged_qkvz_ba || merged_ba) ? nullptr : &lw.gdn.a};
    const bool q8_x = x_q8_ready || prepare_shared_x(c, x, gdn_ws);
    const QuantAct qx_gdn = (is_prefill || tokens > kernels::dense::k_max_decode_m)
                                ? prepare_prefill_act(c, x, gdn_ws)
                                : QuantAct{};

    const bool qkvz_is_fp8_a16 = kernels::dense::supports_fp8_a16(lw.gdn.qkv_z, tokens);
    const bool ba_is_fp8_a16 = kernels::dense::supports_fp8_a16(lw.gdn.ba, tokens);
    const bool qkvz_is_mx = kernels::dense::supports_mx_mma(lw.gdn.qkv_z, tokens, cfg_.facts,
                                                            cfg_.profile.precision.paths);
    const bool ba_is_mx = kernels::dense::supports_mx_mma(lw.gdn.ba, tokens, cfg_.facts,
                                                          cfg_.profile.precision.paths);
    const bool can_par_ba =
        !is_prefill && state_->aux_stream && merged_qkvz && merged_ba && !merged_qkvz_ba &&
        (kernels::dense::is_native_format(lw.gdn.qkv_z.format) || q8_x) &&
        (kernels::dense::is_native_format(lw.gdn.ba.format) || q8_x) &&
        is_par_dense_fmt(lw.gdn.qkv_z.format) && is_par_dense_fmt(lw.gdn.ba.format) &&
        dense_has_fast_decode(lw.gdn.qkv_z, tokens, cfg_.facts, cfg_.profile.precision.paths) &&
        dense_has_fast_decode(lw.gdn.ba, tokens, cfg_.facts, cfg_.profile.precision.paths) &&
        (qkvz_is_fp8_a16 || qkvz_is_mx ||
         dense_no_splitk_non_fp8(lw.gdn.qkv_z, tokens,
                                 cfg_.facts.sms > 0 ? cfg_.facts.sms : 128));
    constexpr std::size_t k_early_fork_min_l2_bytes = std::size_t{32} << 20;
    const bool early_aux_fork = cfg_.facts.l2_bytes >= k_early_fork_min_l2_bytes;
    const bool par_ba = can_par_ba && !c.is_measuring();
    const cudaStream_t gdn_main_stream = c.stream;
    const __nv_bfloat16* qkv_in = nullptr;
    const __nv_bfloat16* z_in = nullptr;
    int qkv_stride = qkv_dim;
    int z_stride = val_dim;
    int ba_stride = merged_ba ? (2 * shape.v_heads) : shape.v_heads;
    nn::Tensor<__nv_bfloat16> ba{}, b{}, a{};
    kernels::dense::Fp8A16Workspace par_fws_qkvz{}, par_fws_ba{};
    kernels::dense::MxMmaWorkspace par_mws_qkvz{}, par_mws_ba{};
    nn::Tensor<__nv_bfloat16> qkvz{};
    auto emit_ba_on_aux = [&]() {
        state_->fork_event.wait(state_->aux_stream.get());
        c.stream = state_->aux_stream.get();
        if (ba_is_mx) {
            kernels::dense::mx_mma_bf16(x.data, tokens, lw.gdn.ba, ba.data, cfg_.facts,
                                        cfg_.profile.precision.paths, c.stream, par_mws_ba);
        } else if (ba_is_fp8_a16) {
            kernels::dense::fp8_a16_bf16(x.data, tokens, lw.gdn.ba, ba.data, lw.gdn.ba.rows,
                                         par_fws_ba, cfg_.facts, cfg_.profile.precision.paths,
                                         c.stream);
        } else {
            run_linear_bf16_prepared(c, lw.gdn.ba, x, ba, q8_x, &qx_gdn);
        }
        state_->join_event.record(state_->aux_stream.get());
        c.stream = gdn_main_stream;
    };
    if (can_par_ba) {
        if (qkvz_is_mx) {
            par_mws_qkvz =
                alloc_mx_mma_ws(c, lw.gdn.qkv_z.rows, lw.gdn.qkv_z.cols, tokens, cfg_.facts);
        } else if (qkvz_is_fp8_a16) {
            par_fws_qkvz =
                alloc_fp8_a16_ws(c, lw.gdn.qkv_z.rows, lw.gdn.qkv_z.cols, tokens, cfg_.facts);
        }
        if (ba_is_mx) {
            par_mws_ba = alloc_mx_mma_ws(c, lw.gdn.ba.rows, lw.gdn.ba.cols, tokens, cfg_.facts);
        } else if (ba_is_fp8_a16) {
            par_fws_ba = alloc_fp8_a16_ws(c, lw.gdn.ba.rows, lw.gdn.ba.cols, tokens, cfg_.facts);
        }
        ba = c.alloc<__nv_bfloat16>(tokens, 2 * shape.v_heads);
        qkvz = c.alloc<__nv_bfloat16>(tokens, lw.gdn.qkv_z.rows);
        if (par_ba) {
            state_->fork_event.record(gdn_main_stream);
            if (early_aux_fork) emit_ba_on_aux();
        }
    }
    if (merged_qkvz) {
        if (can_par_ba) {
            if (qkvz_is_mx) {
                if (!c.is_measuring()) {
                    kernels::dense::mx_mma_bf16(x.data, tokens, lw.gdn.qkv_z, qkvz.data,
                                                cfg_.facts, cfg_.profile.precision.paths, c.stream,
                                                par_mws_qkvz);
                }
            } else if (qkvz_is_fp8_a16) {
                if (!c.is_measuring()) {
                    kernels::dense::fp8_a16_bf16(x.data, tokens, lw.gdn.qkv_z, qkvz.data,
                                                 lw.gdn.qkv_z.rows, par_fws_qkvz, cfg_.facts,
                                                 cfg_.profile.precision.paths, c.stream);
                }
            } else {
                run_linear_bf16_prepared(c, lw.gdn.qkv_z, x, qkvz, q8_x, &qx_gdn);
            }
        } else {
            qkvz = run_linear_bf16_prepared(c, lw.gdn.qkv_z, x, q8_x, &qx_gdn);
        }
        const int row_stride = qkv_dim + val_dim + (merged_qkvz_ba ? (2 * shape.v_heads) : 0);
        qkv_in = qkvz.data;
        z_in = qkvz.data ? (qkvz.data + qkv_dim) : nullptr;
        qkv_stride = z_stride = row_stride;
        if (merged_qkvz_ba) {
            ba = {qkvz.data ? (qkvz.data + qkv_dim + val_dim) : nullptr, tokens, 2 * shape.v_heads};
            ba_stride = row_stride;
        }
    } else {
        qkv_in = run_linear_bf16_prepared(c, lw.gdn.qkv, x, q8_x, &qx_gdn).data;
        z_in = run_linear_bf16_prepared(c, lw.gdn.z, x, q8_x, &qx_gdn).data;
    }
    if (par_ba && !early_aux_fork) {
        emit_ba_on_aux();
    } else if (!can_par_ba && !merged_qkvz_ba) {
        if (merged_ba) {
            ba = run_linear_bf16_prepared(c, lw.gdn.ba, x, q8_x, &qx_gdn);
        } else {
            b = run_linear_bf16_prepared(c, lw.gdn.b, x, q8_x, &qx_gdn);
            a = run_linear_bf16_prepared(c, lw.gdn.a, x, q8_x, &qx_gdn);
        }
    }
    const bool has_merged_ba = merged_ba || merged_qkvz_ba;
    if (has_merged_ba && tokens == 1) {
        b = {ba.data, 1, shape.v_heads};
        a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
    }

    auto core_out = c.alloc<__nv_bfloat16>(tokens, val_dim);
    const auto gi = static_cast<std::size_t>(gdn_idx);
    float* const conv_s = gdn_conv_slot_ptr(*state_, gi, slot_id);
    float* const rec_s = gdn_rec_slot_ptr(*state_, gi, slot_id);
    const __nv_bfloat16* const a_ptr =
        has_merged_ba ? (ba.data ? ba.data + shape.v_heads : nullptr) : a.data;
    const __nv_bfloat16* const b_ptr = has_merged_ba ? ba.data : b.data;

    if (!is_prefill && use_deferred) {
        bool out_q8 = false;
        if (!c.is_measuring()) {
            if (par_ba) state_->join_event.wait(gdn_main_stream);
            const auto q8 = q8_scratch_if(kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens));
            const auto banks =
                make_gdn_deferred_banks(*state_, gdn_idx, shape, batch_slots != nullptr);
            out_q8 =
                batch_slots != nullptr
                    ? kernels::gdn::conv1d_recurrent_deferred_norm_gated_slots(
                          shape, qkv_in, qkv_stride, lw.gdn.conv_w, state_->gdn_conv_slot_stride,
                          a_ptr, b_ptr, lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp,
                          state_->gdn_rec[gi], state_->gdn_rec_slot_stride, z_in, z_stride,
                          lw.gdn.norm_w, core_out.data, q8.qs, q8.ds, nullptr,
                          batch_slots->slots_dev, batch_slots->bucket_slots, tokens, banks,
                          c.stream, ba_stride, batch_slots->slot_trees_dev)
                    : kernels::gdn::conv1d_recurrent_deferred_norm_gated_q8(
                          shape, qkv_in, qkv_stride, lw.gdn.conv_w, a_ptr, b_ptr, lw.gdn.a_log,
                          lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, z_in, z_stride, lw.gdn.norm_w,
                          core_out.data, q8.qs, q8.ds, state_->gdn_norm_counters, tokens,
                          deferred->tree_spec, banks, c.stream, ba_stride);
        }
        emit_attn_out(c, lw.gdn.out, core_out, out, out_q8, hc_write);
        return out;
    }

    bool out_q8 = false, norm_done = false, fused_conv_done = false, waited_ba = false;
    const bool can_fused_prefill =
        is_prefill && shape.head_dim == 128 && shape.conv_k == 4 && lw.gdn.conv_w != nullptr;
    if (can_fused_prefill) {
        auto wy_scope = c.scope();
        int max_slice_tokens = 0;
        for (const PrefillSlotSlice& sl : slices) {
            max_slice_tokens = std::max(max_slice_tokens, sl.tokens);
        }
        const std::size_t wy_bytes =
            kernels::gdn::prefill_conv_workspace_bytes(shape, max_slice_tokens);
        auto wy_buf = c.alloc_ws(wy_bytes);
        if (!c.is_measuring()) {
            for (const PrefillSlotSlice& sl : slices) {
                float* const conv_slot = gdn_conv_slot_ptr(*state_, gi, sl.slot_id);
                float* const rec_slot = gdn_rec_slot_ptr(*state_, gi, sl.slot_id);
                kernels::gdn::prefill_conv(
                    shape,
                    {.qkv = row_ptr(qkv_in, sl.offset, qkv_stride),
                     .qkv_stride = qkv_stride,
                     .conv_w = lw.gdn.conv_w,
                     .conv_state_in = conv_slot,
                     .conv_state_out = conv_slot,
                     .a = row_ptr(a_ptr, sl.offset, ba_stride),
                     .b = row_ptr(b_ptr, sl.offset, ba_stride),
                     .ba_stride = ba_stride,
                     .a_log = lw.gdn.a_log,
                     .dt_bias = lw.gdn.dt_bias,
                     .a_is_neg_exp = lw.gdn.a_is_neg_exp,
                     .state_in = rec_slot,
                     .state_out = rec_slot,
                     .out = row_ptr(core_out.data, sl.offset, val_dim),
                     .tokens = sl.tokens,
                     .sms = cfg_.facts.sms,
                     .workspace = wy_buf.data,
                     .workspace_bytes = wy_bytes},
                    c.stream);
            }
        }
    } else {
        auto qkv_conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
        if (!is_prefill && !c.is_measuring() && tokens == 1 && shape.head_dim == 128 &&
            shape.conv_k == 4 && state_->gdn_norm_counters != nullptr &&
            kernels::dense::can_prepare_q8_1(lw.gdn.out, 1)) {
            if (par_ba) {
                state_->join_event.wait(gdn_main_stream);
                waited_ba = true;
            }
            const auto q8 = kernels::dense::q8_1_scratch();
            if (kernels::gdn::recurrent_step_conv_norm_gated_q8(
                    shape, qkv_in, lw.gdn.conv_w, conv_s, a_ptr, b_ptr, lw.gdn.a_log,
                    lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in, lw.gdn.norm_w,
                    core_out.data, q8.qs, q8.ds, state_->gdn_norm_counters, c.stream)) {
                out_q8 = norm_done = fused_conv_done = true;
            }
        }

        if (!c.is_measuring() && !fused_conv_done) {
            for (const PrefillSlotSlice& sl : slices) {
                float* const conv_slot = gdn_conv_slot_ptr(*state_, gi, sl.slot_id);
                kernels::gdn::conv1d_silu_strided(
                    row_ptr(qkv_in, sl.offset, qkv_stride), qkv_stride, lw.gdn.conv_w, conv_slot,
                    conv_slot, row_ptr(qkv_conv.data, sl.offset, qkv_dim), sl.tokens, qkv_dim,
                    shape.conv_k, c.stream, nullptr, -1, 0);
            }
            if (par_ba && !waited_ba) state_->join_event.wait(gdn_main_stream);
        }

        const __nv_bfloat16* const q_ptr = qkv_conv.data;
        const __nv_bfloat16* const k_ptr = qkv_conv.data ? (qkv_conv.data + key_dim) : nullptr;
        const __nv_bfloat16* const v_ptr = qkv_conv.data ? (qkv_conv.data + 2 * key_dim) : nullptr;

        if (!is_prefill) {
            if (!c.is_measuring() && !fused_conv_done) {
                if (kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens) &&
                    state_->gdn_norm_counters != nullptr) {
                    const auto q8 = kernels::dense::q8_1_scratch();
                    out_q8 = kernels::gdn::recurrent_step_fused_norm_gated_q8(
                        shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                        lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in,
                        z_stride, lw.gdn.norm_w, core_out.data, q8.qs, q8.ds,
                        state_->gdn_norm_counters, tokens, c.stream, nullptr, -1, 0, ba_stride);
                    norm_done = true;
                } else {
                    kernels::gdn::recurrent_step_fused_snap16(
                        shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                        lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s,
                        core_out.data, tokens, c.stream, nullptr, -1, 0, ba_stride);
                }
            }
        } else {
            auto g_buf = c.alloc<float>(tokens, shape.v_heads);
            auto beta_buf = c.alloc<float>(tokens, shape.v_heads);
            const std::size_t wy_bytes = kernels::gdn::prefill_workspace_bytes(shape, tokens);
            auto wy_buf = wy_bytes > 0 ? c.alloc_ws(wy_bytes) : nn::Workspace{};
            if (!c.is_measuring()) {
                if (has_merged_ba && tokens > 1) {
                    kernels_q4::gdn_compute_gates_strided(ba.data, ba_stride, lw.gdn.a_log,
                                                          lw.gdn.dt_bias, tokens, shape.v_heads,
                                                          g_buf.data, beta_buf.data, c.stream,
                                                          lw.gdn.a_is_neg_exp);
                } else {
                    kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias,
                                                tokens, shape.v_heads, g_buf.data, beta_buf.data,
                                                c.stream, lw.gdn.a_is_neg_exp);
                }
                for (const PrefillSlotSlice& sl : slices) {
                    float* const rec_slot = gdn_rec_slot_ptr(*state_, gi, sl.slot_id);
                    kernels::gdn::prefill(
                        shape, row_ptr(q_ptr, sl.offset, qkv_dim),
                        row_ptr(k_ptr, sl.offset, qkv_dim), row_ptr(v_ptr, sl.offset, qkv_dim),
                        qkv_dim, qkv_dim, qkv_dim, row_ptr(g_buf.data, sl.offset, shape.v_heads),
                        row_ptr(beta_buf.data, sl.offset, shape.v_heads), rec_slot, rec_slot,
                        row_ptr(core_out.data, sl.offset, val_dim), sl.tokens, c.stream,
                        wy_buf.data, wy_bytes);
                }
            }
        }
    }

    QuantAct qx_out{};
    const bool use_strided_z = merged_qkvz && tokens > 1;
    const bool can_fused_out_quant =
        is_prefill && hc_write == nullptr && !norm_done && shape.head_dim == 128 &&
        (shape.v_heads == 8 || shape.v_heads == 16 || shape.v_heads == 32 || shape.v_heads == 64) &&
        tokens > kernels::dense::k_max_decode_m &&
        !uses_direct_dense_path(lw.gdn.out, tokens, cfg_.facts, cfg_.profile.precision.paths);
    const bool want_fp8_out =
        can_fused_out_quant && cfg_.facts.has_fp8 &&
        (can_prefill_native_fp8(lw.gdn.out, tokens) || can_prefill_quant_dense(lw.gdn.out, tokens));
    const bool want_i8_out =
        can_fused_out_quant && !want_fp8_out && use_prefill_w8a8(lw.gdn.out, tokens, cfg_.facts);
    if (want_fp8_out) {
        const int m_pad = math::align_up(tokens, 16);
        auto out_fp8 = c.alloc<uint8_t>(m_pad, val_dim);
        auto out_sc = c.alloc<float>(m_pad, 1);
        if (!c.is_measuring()) {
            kernels::gdn::rms_norm_gated_sigmoid_quant_fp8(
                core_out.data, z_in, use_strided_z ? z_stride : val_dim, lw.gdn.norm_w, tokens,
                m_pad, shape.v_heads, shape.head_dim, shape.rms_eps, out_fp8.data, out_sc.data,
                c.stream);
        }
        qx_out = {.data = out_fp8.data,
                  .scales = out_sc.data,
                  .rows = tokens,
                  .m_pad = m_pad,
                  .cols = val_dim,
                  .is_fp8 = true,
                  .active = true,
                  .source_valid = false};
        norm_done = true;
    } else if (want_i8_out) {
        auto out_i8 = c.alloc<int8_t>(tokens, val_dim);
        auto out_sc = c.alloc<float>(tokens, 1);
        if (!c.is_measuring()) {
            kernels::gdn::rms_norm_gated_sigmoid_quant_int8(
                core_out.data, z_in, use_strided_z ? z_stride : val_dim, lw.gdn.norm_w, tokens,
                shape.v_heads, shape.head_dim, shape.rms_eps, out_i8.data, out_sc.data, c.stream);
        }
        qx_out = {.data = out_i8.data,
                  .scales = out_sc.data,
                  .rows = tokens,
                  .m_pad = tokens,
                  .cols = val_dim,
                  .active = true,
                  .source_valid = false};
        norm_done = true;
    }

    if (!c.is_measuring() && !norm_done) {
        if (!is_prefill && kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens)) {
            const auto q8 = kernels::dense::q8_1_scratch();
            out_q8 = use_strided_z
                         ? kernels::gdn::rms_norm_gated_sigmoid_strided_q8(
                               core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds, c.stream)
                         : kernels::gdn::rms_norm_gated_sigmoid_q8(
                               core_out.data, z_in, lw.gdn.norm_w, tokens * shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds,
                               c.stream);
        } else if (use_strided_z) {
            kernels::gdn::rms_norm_gated_sigmoid_strided(
                core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads, shape.head_dim,
                shape.rms_eps, core_out.data, c.stream);
        } else {
            kernels::gdn::rms_norm_gated_sigmoid(core_out.data, z_in, lw.gdn.norm_w,
                                                 tokens * shape.v_heads, shape.head_dim,
                                                 shape.rms_eps, core_out.data, c.stream);
        }
    }
    emit_attn_out(c, lw.gdn.out, core_out, out, out_q8, hc_write, qx_out.valid() ? &qx_out : nullptr);
    return out;
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_qsa_layer(
    nn::Ctx& c, const LayerWeights& lw, int full_idx, nn::Tensor<const __nv_bfloat16> x,
    bool x_q8_ready, int pos0, const int64_t* pos_dev, const int32_t* mrope_thw, bool is_prefill,
    bool sparse_qsa, const DeferredStash* deferred, int slot_id, const int32_t* block_table,
    std::span<const PrefillSlotSlice> prefill_slices, const BatchStepSlots* batch_slots,
    const kernels_q4::HcWriteSpec* hc_write) const {
    const int tokens = x.rows;
    const QsaDims d = qsa_dims_of(model_);
    const kernels::attn::GqaShape shape = gqa_shape_of(model_);
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, pos0, block_table};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);
    const bool is_packed = !prefill_slices.empty();

    auto out = hc_write == nullptr ? c.alloc<__nv_bfloat16>(tokens, model_.hidden)
                                   : nn::Tensor<__nv_bfloat16>{};
    auto tmp = c.scope();

    const bool any_sparse =
        d.top_blocks > 0 &&
        ((is_prefill && pos_dev == nullptr)
             ? std::any_of(slices.begin(), slices.end(),
                           [&](const PrefillSlotSlice& sl) noexcept {
                               return ((sl.start_pos + sl.tokens) / d.idx_ratio) > d.top_blocks;
                           })
             : sparse_qsa);
    const bool need_idx_q = any_sparse || c.is_measuring();
    const int idx_q_dim = d.idx_q_heads * d.idx_hd;
    const int idx_k_dim = d.idx_kv_heads * d.idx_hd;
    const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
    const auto idx_k_slice = (merged_idx_qk && !need_idx_q)
                                 ? slice_dense_rows(lw.qsa.idx_qk, idx_q_dim, idx_k_dim)
                                 : std::nullopt;
    const bool run_merged_idx_qk = merged_idx_qk && !idx_k_slice.has_value();
    const weights::Dense& idx_k_w = idx_k_slice.has_value() ? *idx_k_slice : lw.qsa.idx_k;
    const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
    const auto qsa_ws = {merged_qkv ? &lw.qsa.qkv : &lw.qsa.q,
                         merged_qkv ? nullptr : &lw.qsa.k,
                         merged_qkv ? nullptr : &lw.qsa.v,
                         run_merged_idx_qk ? &lw.qsa.idx_qk : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                         run_merged_idx_qk ? nullptr : &idx_k_w};
    const bool q8_x = x_q8_ready || prepare_shared_x(c, x, qsa_ws);
    const QuantAct qx_qsa =
        (is_prefill || tokens > kernels::dense::k_max_decode_m)
            ? prepare_prefill_act(c, x, qsa_ws)
            : QuantAct{};

    const int qg_dim = d.q_heads * d.head_dim * 2;
    const int kv_dim = d.kv_heads * d.head_dim;
    const bool stash_k_idx = (deferred != nullptr && deferred->qsa_k_idx != nullptr);
    const auto is_par_idx_w = [&](const weights::Dense& w) noexcept {
        return is_par_dense_fmt(w.format) && (kernels::dense::is_native_format(w.format) || q8_x) &&
               fp8_no_splitk(w, tokens, cfg_.facts) &&
               mx_no_splitk(w, tokens, cfg_.facts, cfg_.profile.precision.paths) &&
               dense_has_fast_decode(w, tokens, cfg_.facts, cfg_.profile.precision.paths);
    };
    const bool qkv_no_splitk =
        (lw.qsa.qkv.format == weights::DenseFormat::fp8)
            ? fp8_no_splitk(lw.qsa.qkv, tokens, cfg_.facts)
            : (kernels::dense::supports_mx_mma(lw.qsa.qkv, tokens, cfg_.facts,
                                               cfg_.profile.precision.paths)
                   ? mx_no_splitk(lw.qsa.qkv, tokens, cfg_.facts, cfg_.profile.precision.paths)
                   : dense_no_splitk_non_fp8(lw.qsa.qkv, tokens,
                                             cfg_.facts.sms > 0 ? cfg_.facts.sms : 128));
    const bool fork_idx =
        !is_prefill && (batch_slots != nullptr || tokens <= kernels::attn::k_gqa_max_m) &&
        !c.is_measuring() && state_->aux_stream && merged_qkv && qkv_no_splitk &&
        (kernels::dense::is_native_format(lw.qsa.qkv.format) || q8_x) &&
        dense_has_fast_decode(lw.qsa.qkv, tokens, cfg_.facts, cfg_.profile.precision.paths) &&
        lw.qsa.qkv.format != weights::DenseFormat::exl3 && lw.qsa.qkv.rows > 2048 &&
        (run_merged_idx_qk ? is_par_idx_w(lw.qsa.idx_qk)
                           : ((!need_idx_q || is_par_idx_w(lw.qsa.idx_q)) &&
                              is_par_idx_w(idx_k_w)));
    constexpr std::size_t k_early_fork_min_l2_bytes = std::size_t{32} << 20;
    const bool early_aux_fork = cfg_.facts.l2_bytes >= k_early_fork_min_l2_bytes;
    const cudaStream_t main_stream = c.stream;
    QsaProjViews proj{.qg_row_stride = qg_dim, .k_src_stride = kv_dim, .v_src_stride = kv_dim,
                      .idx_src_stride = idx_q_dim, .need_split_qkv = merged_qkv && tokens > 1};
    nn::Tensor<__nv_bfloat16> q_idx{}, k_idx{};
    auto emit_idx_proj = [&]() {
        if (run_merged_idx_qk) {
            auto qk_idx = run_linear_bf16_prepared(c, lw.qsa.idx_qk, x, q8_x, &qx_qsa);
            proj.idx_src = qk_idx.data;
            proj.idx_src_stride = idx_q_dim + idx_k_dim;
            if (!stash_k_idx && tokens == 1 && (idx_q_dim & 7) == 0) {
                if (need_idx_q) q_idx = {qk_idx.data, 1, idx_q_dim};
                k_idx = {qk_idx.data ? qk_idx.data + idx_q_dim : nullptr, 1, idx_k_dim};
            } else {
                if (need_idx_q) q_idx = c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
                k_idx =
                    stash_k_idx
                        ? nn::Tensor<__nv_bfloat16>{deferred->qsa_k_idx[full_idx], tokens, idx_k_dim}
                        : c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
            }
        } else {
            if (need_idx_q) {
                q_idx = run_linear_bf16_prepared(c, lw.qsa.idx_q, x, q8_x, &qx_qsa);
                proj.idx_src = q_idx.data;
            }
            k_idx = stash_k_idx
                        ? nn::Tensor<__nv_bfloat16>{deferred->qsa_k_idx[full_idx], tokens, idx_k_dim}
                        : c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
            run_linear_bf16_prepared(c, idx_k_w, x, k_idx, q8_x, &qx_qsa);
        }
    };
    if (fork_idx) {
        state_->fork_event.record(main_stream);
        if (early_aux_fork) {
            state_->fork_event.wait(state_->aux_stream.get());
            c.stream = state_->aux_stream.get();
            emit_idx_proj();
            state_->join_event.record(state_->aux_stream.get());
            c.stream = main_stream;
        }
    }

    nn::Tensor<__nv_bfloat16> k{}, v{};
    if (merged_qkv) {
        auto qkv = run_linear_bf16_prepared(c, lw.qsa.qkv, x, q8_x, &qx_qsa);
        const int qkv_stride = qg_dim + 2 * kv_dim;
        proj.qg = qkv.data;
        proj.k_src = qkv.data ? (qkv.data + qg_dim) : nullptr;
        proj.v_src = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        proj.qg_row_stride = (tokens == 1) ? qg_dim : qkv_stride;
        proj.k_src_stride = proj.v_src_stride = qkv_stride;
        if (tokens == 1 && (qg_dim & 7) == 0 && (kv_dim & 7) == 0) {
            k = {qkv.data ? qkv.data + qg_dim : nullptr, 1, kv_dim};
            v = {qkv.data ? qkv.data + qg_dim + kv_dim : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        }
    } else {
        proj.qg = run_linear_bf16_prepared(c, lw.qsa.q, x, q8_x, &qx_qsa).data;
        k = run_linear_bf16_prepared(c, lw.qsa.k, x, q8_x, &qx_qsa);
        v = run_linear_bf16_prepared(c, lw.qsa.v, x, q8_x, &qx_qsa);
        proj.k_src = k.data;
        proj.v_src = v.data;
    }

    if (!fork_idx) {
        emit_idx_proj();
    } else if (!early_aux_fork) {
        state_->fork_event.wait(state_->aux_stream.get());
        c.stream = state_->aux_stream.get();
        emit_idx_proj();
        state_->join_event.record(state_->aux_stream.get());
        c.stream = main_stream;
    }

    const int q_dim = d.q_heads * d.head_dim;
    auto q = c.alloc<__nv_bfloat16>(tokens, q_dim);
    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_dim);
    const __nv_bfloat16* const gate_ptr = proj.qg ? (proj.qg + d.head_dim) : nullptr;
    const int gate_hs = 2 * d.head_dim;
    const int gate_rs = proj.qg_row_stride;
    proj.copy_k_idx = run_merged_idx_qk && (k_idx.data != proj.idx_src + idx_q_dim);
    const bool is_tree = (deferred != nullptr && deferred->tree_spec != nullptr);
    const int8_t* const tree_depth = is_tree ? deferred->tree_spec->depth : nullptr;

    bool attn_q8_ready = false;
    const bool want_o_q8 =
        !is_prefill && hc_write == nullptr && kernels::dense::can_prepare_q8_1(lw.qsa.o, tokens);
    if (!is_prefill && batch_slots != nullptr) {
        const auto q8 = q8_scratch_if(want_o_q8 && !c.is_measuring());
        attn_q8_ready = qsa_run_batch_decode(
            c, *state_, lw, model_, d, shape, full_idx, proj, *batch_slots, tokens, any_sparse,
            fork_idx, main_stream, cfg_.facts.sms, q.data, k.data, v.data, q_idx.data, k_idx.data,
            attn_out.data, q8.qs, q8.ds);
    } else if (!is_prefill && tokens <= kernels::attn::k_gqa_max_m) {
        const SlotKvViews kv = slot_kv_views(*state_, full_idx, slot_id);
        if (!c.is_measuring()) {
            const int64_t rope_pos0 = static_cast<int64_t>(pos0) + state_->rope_pos_delta;
            const bool direct_kv =
                !kv::is_sealed(state_->kv_fmt) && d.head_dim <= 256 && mrope_thw == nullptr;
            const bool skip_append = stash_k_idx && (is_tree || !any_sparse);
            if (direct_kv) {
                const kernels_q4::QsaDirectKvStore kv_store{
                    .k_cache = state_->kv_k[full_idx], .v_cache = state_->kv_v[full_idx],
                    .aux_cache = state_->kv_aux[full_idx], .kv_fmt = state_->kv_fmt,
                    .kv_pos0 = pos_dev ? int64_t{0} : pos0, .kv_pos_dev = pos_dev,
                    .block_tables = block_table, .max_pages_per_slot = state_->max_pages_per_slot};
                kernels_q4::qsa_qkv_prep_bf16(
                    proj.qg, proj.qg_row_stride, proj.k_src, proj.k_src_stride, proj.v_src,
                    proj.v_src_stride, lw.qsa.q_norm, lw.qsa.k_norm, q.data, k.data, v.data,
                    tokens, d.q_heads, d.kv_heads, d.head_dim, d.rotary_dim, model_.rms_norm_eps,
                    model_.rope_theta, pos_dev ? int64_t{0} : rope_pos0,
                    pos_dev ? (pos_dev + 1) : nullptr, true, c.stream, tree_depth, &kv_store);
            } else {
                qsa_prep_qkv(c, lw, model_, d, proj, proj.qg, proj.k_src, proj.v_src, q.data,
                             k.data, v.data, tokens, rope_pos0, pos_dev, mrope_thw, tree_depth);
            }
            if (fork_idx) state_->join_event.wait(main_stream);
            qsa_prep_idx(c, lw, model_, d, proj, proj.idx_src, q_idx.data, k_idx.data, tokens, pos0,
                         pos_dev, any_sparse, tree_depth);
            if (direct_kv) {
                if (!skip_append) {
                    kernels::attn::qsa_index_append(
                        {.k_raw = k_idx.data, .k_norm_weight = lw.qsa.idx_k_norm,
                         .norm_eps = model_.rms_norm_eps, .rotary_dim = d.rotary_dim,
                         .rope_theta = model_.rope_theta, .head_dim = d.idx_hd,
                         .compress_ratio = d.idx_ratio, .tokens = tokens,
                         .pos0 = pos_dev ? 0 : pos0, .pos_dev = pos_dev, .k_raw_tail = kv.qsa_tail,
                         .k_pool_fp8 = state_->qsa_k_pool[full_idx], .save_tail = !stash_k_idx,
                         .block_table = block_table, .max_pages = state_->max_pages_per_slot},
                        c.stream);
                }
            } else {
                qsa_pack_and_append(*state_, lw, model_, d, shape, full_idx, kv, k.data, v.data,
                                    k_idx.data, tokens, pos0, pos_dev, block_table, stash_k_idx,
                                    skip_append, false, c.stream);
            }
        }
        const bool alloc_sel = any_sparse || c.is_measuring();
        auto sel_blocks = alloc_sel ? c.alloc<int32_t>(tokens, d.top_blocks) : nn::Tensor<int32_t>{};
        auto sel_counts = alloc_sel ? c.alloc<int32_t>(tokens, 1) : nn::Tensor<int32_t>{};
        auto sel_ws =
            alloc_sel ? c.alloc_ws(kernels::attn::qsa_index_select_scratch_bytes(
                            tokens, state_->max_qsa_blocks))
                      : nn::Workspace{};
        auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_scratch_bytes(tokens, shape));
        if (!c.is_measuring()) {
            if (any_sparse) {
                qsa_select_blocks(*state_, d, full_idx, q_idx.data, tokens, pos0, pos_dev,
                                  state_->max_qsa_blocks, sel_ws, sel_blocks.data, sel_counts.data,
                                  is_tree, false, block_table, c.stream);
            }
            const auto q8 = q8_scratch_if(want_o_q8);
            const int decode_max_ctx =
                (!any_sparse && d.top_blocks > 0 && state_->max_qsa_blocks > d.top_blocks)
                    ? std::min(state_->max_ctx, d.idx_budget)
                    : state_->max_ctx;
            attn_q8_ready = kernels::attn::gqa_decode(
                {.q = q.data, .gate = gate_ptr, .gate_head_stride = gate_hs,
                 .gate_row_stride = gate_rs, .m = tokens, .format = state_->kv_fmt,
                 .k_cache = state_->kv_k[full_idx], .v_cache = state_->kv_v[full_idx],
                 .aux_cache = state_->kv_aux[full_idx], .k_sink = kv.k_sink, .v_sink = kv.v_sink,
                 .k_win = kv.k_win, .v_win = kv.v_win, .pos0 = pos_dev ? 0 : pos0,
                 .pos_dev = pos_dev, .max_ctx_tokens = decode_max_ctx,
                 .selected_blocks = any_sparse ? sel_blocks.data : nullptr,
                 .top_blocks = any_sparse ? d.top_blocks : 0, .compress_ratio = d.idx_ratio,
                 .budget_tokens = d.idx_budget, .scratch = dec_ws.data,
                 .scratch_bytes = dec_ws.bytes, .out = attn_out.data, .q8_qs = q8.qs,
                 .q8_ds = q8.ds,
                 .tree_attn_mask = is_tree ? deferred->tree_spec->attn_mask : nullptr,
                 .block_table = block_table, .max_pages = state_->max_pages_per_slot,
                 .shape = shape, .sms = cfg_.facts.sms},
                c.stream);
        }
    } else {
        qsa_run_prefill_slices(c, *state_, lw, model_, d, shape, full_idx, proj, slices, is_packed,
                               tokens, pos_dev, mrope_thw, any_sparse, sparse_qsa,
                               deferred != nullptr, stash_k_idx, tree_depth, cfg_.facts.l2_bytes,
                               q.data, k.data, v.data, q_idx.data, k_idx.data, attn_out.data);
    }

    emit_attn_out(c, lw.qsa.o, attn_out, out, attn_q8_ready, hc_write);
    return out;
}

void Qwen4Runtime::run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw,
                                       nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                       nn::Tensor<__nv_bfloat16> hc_state, const float* inject_w,
                                       const float* next_norm_w,
                                       nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                                       bool& next_hc_q8_ready, bool is_prefill,
                                       const float* cvec_dir, bool mask_inactive_rows,
                                       HcPrefillCache* hc_cache,
                                       const HcWeights* next_hc) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const kernels::moe::Shape shape = nn::moe_shape(model_);
    next_hc_q8_ready = false;

    auto tmp = c.scope();

    const kernels::moe::cache::Table& cache = lw.moe.cache;
    const bool can_s8tc =
        !is_prefill && tokens <= kernels::moe::k_s8tc_max_decode_m &&
        kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, tokens, shape);
    const bool can_nvfp4 =
        !is_prefill && tokens <= kernels::moe::k_nvfp4_max_decode_m &&
        kernels::moe::supports_nvfp4_bf16tc_decode(lw.moe.experts, tokens, shape);
    const bool use_prefill_moe =
        should_use_prefill_moe(is_prefill, tokens, can_s8tc, can_nvfp4, cache.active(),
                               cache.live_slots, cache.fetch_scratch_slots, shape.experts,
                               shape.top_k);
    const bool piggyback_gate =
        !use_prefill_moe && lw.moe.shared_gate_inp.format == weights::DenseFormat::bf16 &&
        lw.moe.shared_gate_inp.rows == 1 && lw.moe.shared_gate_inp.cols == shape.hidden &&
        shape.experts == 256 && shape.top_k == 8 && shape.hidden == 2048;

    auto shared_out = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_down.rows);
    auto shared_gate = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate_inp.rows);
    const bool fused_s8tc = !use_prefill_moe && can_s8tc;
    const bool fused_nvfp4 = !use_prefill_moe && !fused_s8tc && can_nvfp4;
    const bool fused_nvfp4_combine = fused_nvfp4 && tokens <= kernels::dense::k_max_decode_m;
    const bool shared_pair_mx = kernels::dense::supports_mx_mma_pair(
        lw.moe.shared_gate, lw.moe.shared_up, tokens, cfg_.facts, cfg_.profile.precision.paths);
    const bool shared_pair_fp8 =
        !shared_pair_mx && supports_fp8_a16_pair(lw.moe.shared_gate, lw.moe.shared_up, tokens);

    nn::Tensor<int32_t> top_idx{}, slot_idx{};
    nn::Tensor<float> top_wts{}, moe_acc{};
    nn::Tensor<__nv_bfloat16> up_act{};
    if (!use_prefill_moe) {
        top_idx = c.alloc<int32_t>(tokens, shape.top_k);
        slot_idx = cache.is_backed() ? c.alloc<int32_t>(tokens, shape.top_k) : top_idx;
        top_wts = c.alloc<float>(tokens, shape.top_k);
        if (!fused_s8tc && (!fused_nvfp4 || fused_nvfp4_combine)) {
            up_act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
            moe_acc = c.alloc<float>(tokens, hidden);
        }
    }
    const bool shared_swiglu_q8 =
        kernels::dense::can_gemv_swiglu_q8(lw.moe.shared_gate, lw.moe.shared_up, tokens);
    const bool shared_down_q8 = kernels::dense::can_prepare_q8_1(lw.moe.shared_down, tokens);
    const bool q8_x_shared =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {&lw.moe.shared_gate, &lw.moe.shared_up,
                          piggyback_gate ? nullptr : &lw.moe.shared_gate_inp});
    auto run_shared = [&]() {
        const bool q8_x = q8_x_shared;
        if (!piggyback_gate) {
            run_linear_bf16_prepared(c, lw.moe.shared_gate_inp, x, shared_gate, q8_x);
        }
        bool gate_q8_ready = false;
        const int gate_q8_slot = 1;
        nn::Tensor<__nv_bfloat16> gate_buf{nullptr, tokens, lw.moe.shared_gate.rows};
        if (shared_pair_mx) {
            gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            auto mws_sc = c.scope();
            const auto mws = alloc_mx_mma_ws(c, lw.moe.shared_gate.rows, lw.moe.shared_gate.cols,
                                             tokens, cfg_.facts, true);
            if (!c.is_measuring()) {
                kernels::dense::mx_mma_gate_up_bf16(x.data, tokens, lw.moe.shared_gate,
                                                    lw.moe.shared_up, gate_buf.data, cfg_.facts,
                                                    cfg_.profile.precision.paths, c.stream, mws);
            }
        } else if (shared_pair_fp8) {
            gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            auto fws_sc = c.scope();
            const auto fws = alloc_fp8_a16_ws(c, lw.moe.shared_gate.rows, lw.moe.shared_gate.cols,
                                              tokens, cfg_.facts, true);
            if (!c.is_measuring()) {
                kernels::dense::fp8_a16_swiglu_bf16(
                    x.data, tokens, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                    lw.moe.shared_gate.rows, fws, cfg_.facts, cfg_.profile.precision.paths,
                    c.stream);
            }
        } else if ((q8_x || kernels::dense::is_native_format(lw.moe.shared_gate.format)) &&
                   kernels::dense::supports_gemv_swiglu(lw.moe.shared_gate, lw.moe.shared_up,
                                                        tokens)) {
            gate_q8_ready = shared_down_q8 && shared_swiglu_q8;
            if (!gate_q8_ready) gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            if (!c.is_measuring()) {
                (void)kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, tokens, x.cols, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                    cfg_.facts, cfg_.profile.precision.paths, c.stream, 0,
                    gate_q8_ready ? gate_q8_slot : -1);
            }
        } else {
            const QuantAct qx_sh =
                (tokens > kernels::dense::k_max_decode_m)
                    ? prepare_prefill_act(c, x, {&lw.moe.shared_gate, &lw.moe.shared_up})
                    : QuantAct{};
            gate_buf = run_linear_bf16_prepared(c, lw.moe.shared_gate, x, q8_x, &qx_sh);
            auto up_sc = c.scope();
            auto up_buf = run_linear_bf16_prepared(c, lw.moe.shared_up, x, q8_x, &qx_sh);
            if (!c.is_measuring()) {
                kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                            gate_buf.numel(), c.stream);
            }
        }
        const QuantAct qx_down =
            (!gate_q8_ready && tokens > kernels::dense::k_max_decode_m)
                ? prepare_prefill_act(c, gate_buf, {&lw.moe.shared_down})
                : QuantAct{};
        run_linear_bf16_prepared(c, lw.moe.shared_down, gate_buf, shared_out, gate_q8_ready,
                                 &qx_down, gate_q8_slot);
    };

    if (!use_prefill_moe) {
        const cudaStream_t main_stream = c.stream;
        const bool is_exl3_moe = lw.moe.experts.w13_format == weights::ExpertFormat::exl3 ||
                                 lw.moe.experts.w2_format == weights::ExpertFormat::exl3;
        const bool use_exl3_v2 =
            !cache.active() && kernels::moe::exl3_supports_v2(lw.moe.experts, tokens, shape);
        SEPPIA_CHECK(!is_exl3_moe || use_exl3_v2,
                     "qwen4: EXL3 MoE decode requires V2-compatible 4-bit stripped experts");
        auto exl3_ws = use_exl3_v2
                           ? c.alloc_ws(kernels::moe::exl3_v2_scratch_bytes(tokens, shape))
                           : nn::Workspace{};
        if (c.is_measuring()) {
            run_shared();
            if (cache.is_backed() && weights_->moe_cache_floor_slots < shape.experts &&
                !moe_cache_fits_decode(true, weights_->moe_cache_floor_slots,
                                       cache.fetch_scratch_slots, shape.experts, tokens,
                                       shape.top_k)) {
                auto prefill_sc = c.scope();
                auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
                const nn::MoE moe{lw.moe.experts, lw.moe.router_w, nullptr, &cfg_.facts,
                                  &cfg_.profile.precision.paths, shape};
                moe.prefill(c, x, nullptr, moe_bf16, {}, &cache, RouterScore::softmax);
            }
            return;
        }
        constexpr std::size_t k_early_fork_min_l2_bytes = std::size_t{32} << 20;
        const bool early_aux_fork = cfg_.facts.l2_bytes >= k_early_fork_min_l2_bytes;
        const bool fork_shared = static_cast<bool>(state_->aux_stream);
        if (fork_shared) {
            state_->fork_event.record(main_stream);
            if (early_aux_fork) {
                state_->fork_event.wait(state_->aux_stream.get());
                c.stream = state_->aux_stream.get();
                run_shared();
                state_->join_event.record(state_->aux_stream.get());
                c.stream = main_stream;
            }
        }
        kernels::dense::router(
            {.x_bf16 = x.data, .m = tokens, .w_bf16 = lw.moe.router_w, .idx = top_idx.data,
             .wts = top_wts.data, .hidden = shape.hidden, .experts = shape.experts,
             .top_k = shape.top_k,
             .workspace = {state_->router_scratch, state_->router_scratch_bytes,
                           state_->router_counters, state_->router_counter_bytes},
             .score = RouterScore::softmax,
             .extra_row_w_bf16 = piggyback_gate ? lw.moe.shared_gate_inp.data : nullptr,
             .extra_row_out_bf16 = piggyback_gate ? shared_gate.data : nullptr},
            cfg_.facts, cfg_.profile.precision.paths, c.stream);
        if (mask_inactive_rows && tokens > 1 && !cache.active() &&
            state_->step_in_dev != nullptr) {
            kernels_q4::mask_inactive_router_rows(top_idx.data, top_wts.data, tokens, shape.top_k,
                                                  &state_->step_in_dev->active_rows, c.stream);
        }
        if (cache.active()) {
            const bool use_pdl = cfg_.profile.precision.paths.pdl == gpu::PdlMode::on;
            kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k, slot_idx.data,
                                       c.stream, use_pdl);
            kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream, use_pdl);
        }

        const int32_t* const exec_idx = cache.active() ? slot_idx.data : top_idx.data;
        const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
        const float* moe_slots_f32 = nullptr;
        const auto mpol = nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths);
        const kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                          state_->moe_counters, state_->moe_counter_bytes};
        const bool fused_nvfp4_hc_write =
            fused_nvfp4_combine && next_norm_w == nullptr && cvec_dir == nullptr &&
            hc_count == k_hc_count && shared_out.cols == hidden && shared_gate.cols == 1;
        if (use_exl3_v2) {
            moe_slots_f32 = kernels::moe::exl3_up_down_slots(
                x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, exl3_ws.data, exl3_ws.bytes,
                mpol, c.stream, shape);
        } else if (fused_s8tc) {
            const bool shared_gate_emits_slot1 =
                !shared_pair_mx && !shared_pair_fp8 && shared_swiglu_q8 &&
                (x_q8_ready || kernels::dense::is_native_format(lw.moe.shared_gate.format));
            const bool aux_writes_q8_slot0 =
                fork_shared &&
                ((!x_q8_ready && (kernels::dense::can_prepare_q8_1(lw.moe.shared_gate, tokens) ||
                                  kernels::dense::can_prepare_q8_1(lw.moe.shared_up, tokens))) ||
                 (shared_down_q8 && !shared_gate_emits_slot1));
            const auto q8_in = q8_scratch_if(x_q8_ready && !aux_writes_q8_slot0, 0);
            moe_slots_f32 = kernels::moe::up_down_s8tc_slots(
                x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, mws, mpol, c.stream, shape,
                nullptr, q8_in.qs, q8_in.ds);
        } else if (fused_nvfp4_combine) {
            auto* act_u16 = reinterpret_cast<uint16_t*>(up_act.data);
            kernels::moe::up_nvfp4_bf16tc(x_u16, tokens, exec_idx, lw.moe.experts, act_u16, &mws,
                                          mpol, c.stream, shape);
            if (!fused_nvfp4_hc_write) {
                kernels::moe::down_nvfp4_bf16tc(act_u16, tokens, exec_idx, top_wts.data,
                                                lw.moe.experts, nullptr, nullptr, moe_acc.data,
                                                nullptr, nullptr, mws, mpol, c.stream, shape);
            }
        } else if (fused_nvfp4) {
            moe_slots_f32 = kernels::moe::up_down_nvfp4_slots(
                x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, mws, mpol, c.stream, shape,
                nullptr);
        } else {
            auto* act_u16 = reinterpret_cast<uint16_t*>(up_act.data);
            kernels::moe::up(x_u16, tokens, exec_idx, lw.moe.experts, act_u16, mpol, c.stream,
                             shape, nullptr, &mws);
            kernels::moe::down(act_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, nullptr,
                               nullptr, moe_acc.data, nullptr, mws, mpol, c.stream, shape);
        }
        if (fork_shared) {
            if (!early_aux_fork) {
                state_->fork_event.wait(state_->aux_stream.get());
                c.stream = state_->aux_stream.get();
                run_shared();
                state_->join_event.record(state_->aux_stream.get());
                c.stream = main_stream;
            }
            state_->join_event.wait(main_stream);
        } else {
            run_shared();
        }
        if (fused_nvfp4_hc_write) {
            kernels::moe::down_nvfp4_bf16tc_hc_write(
                reinterpret_cast<const uint16_t*>(up_act.data), tokens, exec_idx, top_wts.data,
                lw.moe.experts,
                {.hc_state = hc_state.data, .hc_inject = inject_w, .y_shared = shared_out.data,
                 .shared_gate = shared_gate.data, .hc_count = hc_count},
                mws, mpol, c.stream, shape);
            return;
        }
        const auto q8 = q8_scratch_if(want_next_hc_q8 && next_norm_w != nullptr &&
                                      hc_norm_out.data != nullptr);
        next_hc_q8_ready =
            moe_slots_f32 != nullptr
                ? kernels_q4::hc_post_combine_moe_slots(
                      hc_state.data, moe_slots_f32, exec_idx, shape.top_k, shape.experts,
                      shared_out.data, shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                      tokens, hidden, hc_count, model_.rms_norm_eps, c.stream, q8.qs, q8.ds,
                      cvec_dir)
                : kernels_q4::hc_post_combine(
                      hc_state.data, moe_acc.data, nullptr, shared_out.data, shared_gate.data,
                      inject_w, next_norm_w, hc_norm_out.data, tokens, hidden, hc_count,
                      model_.rms_norm_eps, c.stream, q8.qs, q8.ds, cvec_dir);
        return;
    }

    run_shared();

    const nn::MoE moe{lw.moe.experts, lw.moe.router_w, nullptr, &cfg_.facts,
                      &cfg_.profile.precision.paths, shape};
    const kernels::moe::cache::Table* const cache_ptr = cache.is_backed() ? &cache : nullptr;
    if (hc_cache != nullptr && moe.can_prefill_routed(tokens, cache_ptr)) {
        auto wts = c.alloc<float>(tokens, shape.top_k);
        auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, hidden);
        moe.prefill_routed(c, x, nullptr, down_buf, wts, {}, cache_ptr, RouterScore::softmax);
        kernels_q4::HcReadPrefillArgs ra{};
        ra.hc_state = hc_state.data;
        ra.tokens = tokens;
        ra.moe_down_bf16 = down_buf.data;
        ra.moe_wts = wts.data;
        ra.moe_top_k = shape.top_k;
        ra.shared_out = shared_out.data;
        ra.shared_gate_logit = shared_gate.data;
        ra.inject_in = inject_w;
        ra.cvec_dir = cvec_dir;
        emit_hc_read_prefill(c, ra, *hc_cache, next_hc, true, true);
        return;
    }

    auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
    moe.prefill(c, x, nullptr, moe_bf16, {}, cache_ptr, RouterScore::softmax);

    if (!c.is_measuring()) {
        kernels_q4::hc_post_combine(hc_state.data, nullptr, moe_bf16.data, shared_out.data,
                                    shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                                    nullptr, nullptr, cvec_dir);
    }
    if (hc_cache != nullptr) hc_cache->valid = false;
}

void Qwen4Runtime::run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                             nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid,
                             bool& hc_q8_valid, const float* next_norm_w, bool want_next_hc_q8,
                             int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
                             bool is_prefill, bool sparse_qsa, const DeferredStash* deferred,
                             uint16_t* taps_out, const int32_t* ple_tokens_dev, int slot_id,
                             const int32_t* block_table,
                             std::span<const PrefillSlotSlice> prefill_slices,
                             const BatchStepSlots* batch_slots, HcPrefillCache* hc_cache,
                             const HcWeights* next_hc) const {
    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(layer_idx)];
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int full_iv = eff_full_interval(model_);

    if (lw.has_ple) {
        run_ple_layer(c, lw, hc_state, tokens, deferred, ple_tokens_dev, slot_id, prefill_slices,
                      batch_slots);
        hc_norm_valid = false;
        hc_q8_valid = false;
        if (hc_cache != nullptr) hc_cache->valid = false;
    }

    const int prev_slot =
        (layer_idx > 0) ? tap_slot_[static_cast<std::size_t>(layer_idx - 1)] : -1;
    uint16_t* const attn_taps = (prev_slot >= 0) ? taps_out : nullptr;

    {
        auto sc = c.scope();
        auto inj_local = (hc_cache != nullptr) ? nn::Tensor<float>{}
                                               : c.alloc<float>(tokens, hc_count);
        float* const inj_ptr =
            (hc_cache != nullptr) ? hc_cache->inj[hc_cache->inj_slot] : inj_local.data;
        const bool want_attn_q8 =
            !is_prefill &&
            (lw.full_attn
                 ? any_dp4a_weight(tokens,
                                   {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                    lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : &lw.qsa.idx_k})
                 : any_dp4a_weight(tokens,
                                   {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                    lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                    lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b}));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj_ptr, hc_q8_valid, want_attn_q8, attn_taps, num_taps_, prev_slot,
                            x_q8_ready, hc_cache);
        const weights::Dense& attn_out_w = lw.full_attn ? lw.qsa.o : lw.gdn.out;
        const bool use_hc_write =
            !is_prefill && hc_count == k_hc_count &&
            kernels::dense::supports_fp8_a16(attn_out_w, tokens) &&
            hc_uses_norm_down_fp8(lw.hc_mlp, tokens, hidden, eff_hc_lowrank(model_), true);
        const kernels_q4::HcWriteSpec hc_write_spec{hc_state.data, inj_ptr};
        const kernels_q4::HcWriteSpec* const hc_write_ptr = use_hc_write ? &hc_write_spec : nullptr;
        auto attn_out =
            lw.full_attn
                ? run_qsa_layer(c, lw, full_attn_index(layer_idx, full_iv), x, x_q8_ready, pos0,
                                pos_dev, mrope_thw, is_prefill, sparse_qsa, deferred, slot_id,
                                block_table, prefill_slices, batch_slots, hc_write_ptr)
                : run_gdn_layer(c, lw, gdn_index(layer_idx, full_iv), x, x_q8_ready, is_prefill,
                                deferred, slot_id, prefill_slices, batch_slots, hc_write_ptr);
        hc_q8_valid = false;
        if (hc_cache != nullptr) {
            kernels_q4::HcReadPrefillArgs ra{};
            ra.hc_state = hc_state.data;
            ra.tokens = tokens;
            ra.block_bf16 = attn_out.data;
            ra.inject_in = inj_ptr;
            emit_hc_read_prefill(c, ra, *hc_cache, &lw.hc_mlp, true, true);
            hc_norm_valid = false;
        } else if (use_hc_write) {
            hc_norm_valid = false;
        } else {
            if (!c.is_measuring()) {
                const auto q8 = q8_scratch_if(!is_prefill && hc_down_is_dp4a(lw.hc_mlp, tokens));
                hc_q8_valid = kernels_q4::hc_post_combine(
                    hc_state.data, nullptr, attn_out.data, nullptr, nullptr, inj_ptr,
                    lw.hc_mlp.norm, hc_norm.data, tokens, hidden, hc_count, model_.rms_norm_eps,
                    c.stream, q8.qs, q8.ds);
            }
            hc_norm_valid = true;
        }
    }

    {
        auto sc = c.scope();
        auto inj_local = (hc_cache != nullptr) ? nn::Tensor<float>{}
                                               : c.alloc<float>(tokens, hc_count);
        float* const inj_ptr =
            (hc_cache != nullptr) ? hc_cache->inj[hc_cache->inj_slot] : inj_local.data;
        const bool want_mlp_q8 =
            !is_prefill &&
            (any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up}) ||
             kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, tokens,
                                                      nn::moe_shape(model_)));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_mlp, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj_ptr, hc_q8_valid, want_mlp_q8, nullptr, 0, -1, x_q8_ready,
                            hc_cache);
        bool next_q8 = false;
        const edit::Visit mlp_edit = edit_plan_.mlp_at(layer_idx);
        const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        run_moe_and_combine(c, lw, x, x_q8_ready, hc_state, inj_ptr, next_norm_w,
                            next_norm_w ? hc_norm : nn::Tensor<__nv_bfloat16>{}, want_next_hc_q8,
                            next_q8, is_prefill, cvec_dir, batch_slots != nullptr, hc_cache,
                            next_hc);
        hc_norm_valid = (hc_cache == nullptr) && (next_norm_w != nullptr);
        hc_q8_valid = hc_norm_valid && next_q8;
    }
}

const int32_t* Qwen4Runtime::slot0_block_table() const noexcept {
    if (!state_ || !state_->batch_pool_initialized || state_->dev_block_tables == nullptr ||
        state_->max_pages_per_slot <= 0 || state_->host_slot_pages.empty() ||
        state_->host_slot_pages[0].empty()) {
        return nullptr;
    }
    return state_->dev_block_tables;
}

void Qwen4Runtime::seal_step_all_layers(int m, const int32_t* block_table,
                                        cudaStream_t stream) const {
    if (!kv::is_sealed(state_->kv_fmt) || state_->num_full <= 0) return;
    const int n_full = state_->num_full;
    kernels::attn::GqaSealStep st{
        .format = state_->kv_fmt, .pos = state_->step_in_dev ? state_->step_in_dev->pos : nullptr,
        .m = m, .layers = n_full, .block_table = block_table,
        .max_pages = state_->max_pages_per_slot, .shape = gqa_shape_of(model_)};
    std::copy_n(state_->kv_k, n_full, st.k_cache);
    std::copy_n(state_->kv_v, n_full, st.v_cache);
    std::copy_n(state_->kv_aux, n_full, st.aux_cache);
    std::copy_n(state_->kv_k_win, n_full, st.k_win);
    std::copy_n(state_->kv_v_win, n_full, st.v_win);
    kernels::attn::gqa_seal_step(st, stream);
}

bool Qwen4Runtime::wants_sparse_qsa(int max_kv_tokens) const noexcept {
    const QsaDims d = qsa_dims_of(model_);
    return d.top_blocks > 0 && state_->max_qsa_blocks > d.top_blocks &&
           max_kv_tokens > d.idx_budget;
}

bool Qwen4Runtime::can_overlap_draft_ctx_proj(int rows) const noexcept {
    if (drafter_ == nullptr || num_taps_ <= 0 || !state_ || !state_->draft_bg_stream) return false;
    const int last_tap = drafter_->last_tap_layer();
    return last_tap >= 0 && last_tap + 1 < model_.num_layers &&
           drafter_->supports_bg_context_proj(rows);
}

uint8_t Qwen4Runtime::current_step_flags(bool paged, bool sparse_qsa,
                                         bool draft_ctx_proj) const noexcept {
    uint8_t flags = paged ? k_step_flag_paged : 0u;
    if (edit_plan_.kind != edit::Kind::none) flags |= k_step_flag_cvec_steer;
    if (sparse_qsa) flags |= k_step_flag_sparse_qsa;
    if (draft_ctx_proj) flags |= k_step_flag_draft_ctx_proj;
    return flags;
}

void Qwen4Runtime::set_l2_window_suspended(bool suspend) noexcept {
    if (!state_ || state_->l2_persist_window_bytes == 0 ||
        state_->l2_window_suspended == suspend) {
        return;
    }
    if (suspend) {
        cuda::clear_l2_access_window(stream_.get());
        if (state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
    } else {
        (void)cuda::apply_l2_access_window(stream_.get(), state_->l2_persist_spec);
        if (state_->aux_stream) {
            (void)cuda::apply_l2_access_window(state_->aux_stream.get(), state_->l2_persist_spec);
        }
    }
    state_->l2_window_suspended = suspend;
}

void Qwen4Runtime::forward_step(nn::Ctx& c, const StepGraphKey& key,
                                const BatchRequest* batch_req) const {
    const int rows = static_cast<int>(key.bucket_rows);
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_dim = hc_count * hidden;
    const bool is_batch = (key.mode == StepKind::batch_verify);
    const bool is_solo_mega = (key.mode == StepKind::solo_drafter_mega);
    const bool is_deferred = (key.mode != StepKind::linear_decode);
    const bool use_tree_spec = (!is_batch && is_deferred && rows <= kernels::k_max_tree_nodes);
    const int capture_slots =
        is_batch ? std::min<int>({state_->max_slots, rows,
                                  std::max<int>(1, static_cast<int>(key.bucket_slots))})
                 : 1;
    const kernels::SlotInput* const slots_dev =
        is_batch ? state_->batch_sampler.slot_inputs_dev() : nullptr;
    const kernels::TreeSpec* const batch_slot_trees_dev =
        (is_batch && key.batch_tree()) ? state_->dev_batch_slot_trees : nullptr;
    const BatchStepSlots batch_slots_val{slots_dev, capture_slots, batch_slot_trees_dev};
    const BatchStepSlots* const batch_slots_ptr = is_batch ? &batch_slots_val : nullptr;

    if (!c.is_measuring()) {
        if (state_->step_io.is_mapped && state_->step_in_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state_->step_in_dev, state_->step_io.in_mapped_dev(),
                                       sizeof(StepInDev), cudaMemcpyDefault, c.stream));
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(c.stream, &cap_status));
            if (cap_status == cudaStreamCaptureStatusActive) {
                CUDA_CHECK(cudaEventRecordWithFlags(state_->ev_in_consumed.get(), c.stream,
                                                    cudaEventRecordExternal));
            } else {
                state_->ev_in_consumed.record(c.stream);
            }
        }
        if (is_batch && state_->dev_block_tables != nullptr && state_->max_pages_per_slot > 0) {
            kernels::attn::patch_block_tables(state_->dev_block_tables, state_->max_pages_per_slot,
                                              slots_dev, capture_slots, c.stream);
        }
        if (is_batch && state_->step_in_dev != nullptr && state_->dev_batch_tokens != nullptr) {
            if (key.batch_tree() && state_->dev_batch_slot_trees != nullptr) {
                kernels_q4::patch_batch_tree_specs(
                    state_->dev_batch_tokens, state_->dev_batch_slot_trees, slots_dev,
                    capture_slots, &state_->step_in_dev->dev_draft_slot_trees,
                    state_->step_in_dev->draft_src_idx, rows, c.stream);
            } else {
                kernels_q4::patch_batch_draft_tokens(
                    state_->dev_batch_tokens, state_->batch_sampler.draft_token_ids_dev_mut(),
                    slots_dev, capture_slots, &state_->step_in_dev->dev_draft_tokens,
                    &state_->step_in_dev->dev_draft_stride, state_->step_in_dev->draft_src_idx,
                    rows, c.stream);
            }
        }
    }

    const DeferredStash def{
        .use_banks = true,
        .ple_conv_in = state_->ple_conv_in_stash,
        .qsa_k_idx = state_->qsa_k_idx_stash.data(),
        .tree_spec = use_tree_spec ? state_->dev_tree_spec : nullptr,
    };
    const DeferredStash* const def_ptr = is_deferred ? &def : nullptr;

    const int32_t* const tok_dev =
        is_batch ? state_->dev_batch_tokens
                 : (use_tree_spec ? (state_->dev_tree_spec ? state_->dev_tree_spec->tokens : nullptr)
                                  : (state_->step_in_dev ? state_->step_in_dev->tokens : nullptr));
    const int64_t* const pos_dev =
        is_batch ? nullptr : (state_->step_in_dev ? state_->step_in_dev->pos : nullptr);

    nn::Tensor<__nv_bfloat16> hc_state =
        is_batch ? c.alloc<__nv_bfloat16>(rows, hc_dim)
                 : nn::Tensor<__nv_bfloat16>{state_->dev_hc_mid, rows, hc_dim};
    {
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{
                is_batch ? state_->dev_batch_embed_stage : state_->dev_embed_stage, rows, hidden};
        } else {
            nn::Embedding emb{.table = weights_->embed, .paths = &cfg_.profile.precision.paths};
            emb_out = emb(c, tok_dev, rows);
        }
        if (!c.is_measuring()) {
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, rows, hidden, hc_count,
                                          c.stream);
        }
    }

    auto hc_norm = c.alloc<__nv_bfloat16>(rows, hc_dim);
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;

    const QsaDims d = qsa_dims_of(model_);
    const bool sparse_qsa =
        key.sparse_qsa() && d.top_blocks > 0 && state_->max_qsa_blocks > d.top_blocks;
    const int32_t* const bt0 =
        (!is_batch && key.paged() && state_->dev_block_tables != nullptr &&
         state_->max_pages_per_slot > 0)
            ? state_->dev_block_tables
            : nullptr;
    uint16_t* const taps_out =
        (num_taps_ > 0) ? (is_batch ? state_->dev_batch_taps : state_->dev_taps) : nullptr;
    const int bg_proj_after_layer =
        (!c.is_measuring() && key.draft_ctx_proj() && taps_out != nullptr &&
         can_overlap_draft_ctx_proj(rows))
            ? (drafter_->last_tap_layer() + 1)
            : -1;
    bool bg_proj_launched = false;

    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, true, rows),
                  next_layer_wants_hc_q8(il, model_.num_layers, true, rows), 0, pos_dev, nullptr,
                  false, sparse_qsa, def_ptr, taps_out, tok_dev, 0, bt0, {}, batch_slots_ptr);
        if (il == bg_proj_after_layer) {
            state_->draft_fork_event.record(c.stream);
            state_->draft_fork_event.wait(state_->draft_bg_stream.get());
            drafter_->emit_graph_context_proj(taps_out, rows, state_->draft_bg_stream.get());
            state_->draft_join_event.record(state_->draft_bg_stream.get());
            bg_proj_launched = true;
        }
    }

    if (!is_batch && !c.is_measuring()) seal_step_all_layers(rows, bt0, c.stream);

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (last_slot >= 0) ? taps_out : nullptr;
    bool dummy_q8 = false;
    auto final_h = run_hc_mix(c, weights_->hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, hc_q8_valid, false, head_taps, num_taps_, last_slot,
                              dummy_q8);

    const auto use_s8tc_head = [&](int top_k) noexcept -> bool {
        return models::select_head_path(
                   {.m = rows, .top_k = top_k,
                    .pruned_max_m = kernels::head::pruned::k_max_batch_rows,
                    .pruned_max_k = k_graph_top_k,
                    .has_pruned =
                        c.is_measuring() ? can_use_pruned_unembed() : state_->pruned_unembed.ready,
                    .has_s8tc_q6k =
                        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, rows, top_k)}) ==
               models::HeadPath::s8tc_q6k_topk;
    };

    const auto emit_pruned_or_s8tc = [&](int top_k, int32_t* ids_dst, float* vals_dst) {
        auto sc = c.scope();
        if (use_s8tc_head(top_k)) {
            auto ws = c.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
                rows, weights_->lm_head.cols, model_.vocab_size, top_k));
            if (!c.is_measuring()) {
                kernels::dense::s8tc_q6k_topk(final_h.data, rows, weights_->lm_head,
                                              model_.vocab_size, top_k, ids_dst,
                                              top_k == 1 ? nullptr : vals_dst, ws.data, ws.bytes,
                                              cfg_.facts, cfg_.profile.precision.paths, c.stream);
            }
            return;
        }
        constexpr int k_strip_rows = kernels::head::pruned::k_max_batch_rows;
        const int max_chunk = std::min(k_strip_rows, rows);
        const bool need_wide_ws = max_chunk > kernels::head::pruned::k_max_rows;
        auto wide_ws_buf = need_wide_ws
                               ? c.alloc_ws(kernels::head::pruned::workspace_bytes(
                                     max_chunk, model_.vocab_size))
                               : nn::Workspace{};
        if (c.is_measuring()) return;
        const kernels::head::pruned::Workspace pws =
            need_wide_ws ? kernels::head::pruned::Workspace{wide_ws_buf.data, wide_ws_buf.bytes}
                         : state_->pruned_unembed.ws;
        for (int off = 0; off < rows; off += k_strip_rows) {
            const int slice_m = std::min(k_strip_rows, rows - off);
            const __nv_bfloat16* const h_ptr = row_ptr(final_h.data, off, hidden);
            if (top_k == 1) {
                kernels::head::pruned::argmax(h_ptr, slice_m, state_->pruned_unembed.weights,
                                              state_->pruned_unembed.index, ids_dst + off, pws,
                                              c.stream, nullptr, 0.0f);
            } else {
                kernels::head::pruned::topk(h_ptr, slice_m, top_k, state_->pruned_unembed.weights,
                                            state_->pruned_unembed.index,
                                            row_ptr(ids_dst, off, top_k),
                                            row_ptr(vals_dst, off, top_k), pws, c.stream, nullptr,
                                            false);
            }
        }
    };

    if (is_batch) {
        BatchRequest eff_req = batch_req != nullptr ? *batch_req : BatchRequest{};
        eff_req.bucket_slots = capture_slots;
        eff_req.verify_bucket_rows = rows;
        if (eff_req.active_slots <= 0) eff_req.active_slots = capture_slots;
        if (eff_req.total_rows <= 0) eff_req.total_rows = rows;

        if (key.head_kind == StepHeadKind::prefill_last) {
            auto sc = c.scope();
            auto last_h = c.alloc<__nv_bfloat16>(1, hidden);
            if (!c.is_measuring()) {
                kernels_q4::select_last_row_bf16(
                    final_h.data,
                    state_->step_in_dev != nullptr ? &state_->step_in_dev->active_rows : nullptr,
                    rows, hidden, last_h.data, c.stream);
            }
            make_lm_head().forward(c, last_h, {state_->dev_batch_logits, 1, model_.vocab_size});
        } else if (key.head_kind == StepHeadKind::pruned_argmax ||
                   key.head_kind == StepHeadKind::pruned_topk) {
            const int top_k = (key.head_kind == StepHeadKind::pruned_argmax) ? 1 : k_graph_top_k;
            auto sc = c.scope();
            auto ids = c.alloc<int32_t>(rows, top_k);
            auto vals = (top_k > 1) ? c.alloc<float>(rows, top_k) : nn::Tensor<float>{};
            if (!c.is_measuring() && rows > 1 && !use_s8tc_head(top_k)) {
                kernels_q4::zero_inactive_rows_bf16(final_h.data, slots_dev, capture_slots, rows,
                                                    hidden, c.stream);
            }
            emit_pruned_or_s8tc(top_k, ids.data, vals.data);
            if (!c.is_measuring()) {
                if (top_k == 1) {
                    state_->batch_sampler.emit_sample_argmax(ids.data, eff_req, c.stream,
                                                             batch_slot_trees_dev);
                } else {
                    state_->batch_sampler.emit_sample_topk(ids.data, vals.data, top_k, eff_req,
                                                           c.stream, batch_slot_trees_dev);
                }
            }
        } else {
            make_lm_head().forward(c, final_h, {state_->dev_batch_logits, rows, model_.vocab_size});
            if (!c.is_measuring()) {
                static const uint32_t k_bitmask_sentinel = 0u;
                eff_req.bitmasks_host =
                    key.has_bitmask()
                        ? (eff_req.bitmasks_host ? eff_req.bitmasks_host : &k_bitmask_sentinel)
                        : nullptr;
                eff_req.bitmask_stride_words =
                    key.has_bitmask()
                        ? (eff_req.bitmask_stride_words > 0
                               ? eff_req.bitmask_stride_words
                               : state_->batch_sampler.bitmask_stride_words())
                        : 0;
                state_->batch_sampler.emit_apply_and_sample(state_->dev_batch_logits,
                                                            model_.vocab_size, eff_req, c.stream,
                                                            key.has_modifiers(),
                                                            batch_slot_trees_dev);
            }
        }
        if (!c.is_measuring()) {
            const kernels::SlotTreeCommit* const commits_dev =
                batch_slot_trees_dev != nullptr ? state_->batch_sampler.slot_tree_commits_dev()
                                                : nullptr;
            emit_batch_deferred_commit(*state_, *weights_, model_, slots_dev,
                                       state_->batch_sampler.slot_accepted_tokens_dev(),
                                       commits_dev, capture_slots, c.stream);
        }
    } else {
        if (key.head_kind == StepHeadKind::pruned_argmax) {
            emit_pruned_or_s8tc(1,
                                state_->step_out_dev ? state_->step_out_dev->argmax_tokens
                                                     : state_->dev_argmax,
                                nullptr);
        } else if (key.head_kind == StepHeadKind::pruned_topk) {
            emit_pruned_or_s8tc(k_graph_top_k, state_->dev_topk_ids, state_->dev_topk_vals);
        } else {
            make_lm_head().forward(c, final_h, {state_->dev_logits, rows, model_.vocab_size});
        }

        if (is_solo_mega && !c.is_measuring()) {
            const auto* tspec = state_->dev_tree_spec;
            auto* out_dev = state_->step_out_dev;
            if (key.head_kind == StepHeadKind::pruned_argmax) {
                kernels::head::verify_accept_tree_greedy(
                    out_dev->argmax_tokens, tspec, &out_dev->solo_out.accept, &out_dev->tree_commit,
                    out_dev->solo_out.emitted, c.stream);
            } else {
                kernels_q4::verify_accept_tree_topk_dev(
                    state_->dev_topk_ids, state_->dev_topk_vals, k_graph_top_k, tspec,
                    &state_->step_in_dev->solo_args, &out_dev->solo_out.accept,
                    &out_dev->tree_commit, out_dev->solo_out.emitted, c.stream);
            }
            emit_solo_deferred_commit(
                *state_, *weights_, model_, num_taps_, rows, 0,
                &state_->step_in_dev->solo_args.commit_pos0, &out_dev->tree_commit.count,
                &out_dev->tree_commit, taps_out != nullptr, taps_out, true, bt0, c.stream);
        }
    }

    if (bg_proj_launched) {
        state_->draft_join_event.wait(c.stream);
    }

    if (!c.is_measuring() && state_->step_io.is_mapped && state_->step_out_dev != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->step_io.out_mapped_dev(), state_->step_out_dev,
                                   sizeof(StepOutDev), cudaMemcpyDefault, c.stream));
    }
}

model::GraphCaptureResult Qwen4Runtime::run_step_graph(const StepGraphKey& key, bool allow_graph,
                                                       const BatchRequest* batch_req) {
    Stream s = stream_.get();
    if (!state_->step_io.is_mapped && state_->step_in_dev != nullptr &&
        state_->step_io.in_host() != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->step_in_dev, state_->step_io.in_host(),
                                   sizeof(StepInDev), cudaMemcpyHostToDevice, s));
        state_->ev_in_consumed.record(s);
    }

    auto emit_body = [&]() {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        forward_step(c, key, batch_req);
    };

    const bool is_spec_metric =
        (key.mode == StepKind::solo_verify_only || key.mode == StepKind::solo_drafter_mega ||
         (key.mode == StepKind::batch_verify && batch_req != nullptr &&
          batch_req->is_spec_verify()));
    auto& metric = is_spec_metric ? perf::state().spec_graph : perf::state().decode_graph;

    model::GraphCaptureResult replay{};
    if (allow_graph && graphs_enabled_) {
        replay = model::capture_or_replay(step_graphs_, key, s, emit_body);
        if (replay.status == model::GraphReplay::fallback) emit_body();
        model::record_graph_result(metric, replay);
        const bool fb = (replay.status == model::GraphReplay::fallback);
        const char* const fb_reason = replay.error ? replay.error : "capture_fallback";
        if (key.mode == StepKind::solo_drafter_mega) {
            perf::state().record_mega_graph(!fb, fb ? fb_reason : nullptr, fb);
        }
        if (key.mode == StepKind::batch_verify && key.batch_tree()) {
            perf::state().record_batch_tree(!fb, fb ? fb_reason : nullptr, fb);
        }
    } else {
        if (!graphs_enabled_) metric.hit(false, "disabled by config", false);
        const char* const off_reason = graphs_enabled_ ? "eager" : "disabled by config";
        if (key.mode == StepKind::solo_drafter_mega) {
            perf::state().record_mega_graph(false, off_reason, false);
        }
        if (key.mode == StepKind::batch_verify && key.batch_tree()) {
            perf::state().record_batch_tree(false, off_reason, false);
        }
        emit_body();
    }

    if (!state_->step_io.is_mapped && state_->step_out_dev != nullptr &&
        state_->step_io.out_host() != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->step_io.out_host(), state_->step_out_dev,
                                   sizeof(StepOutDev), cudaMemcpyDeviceToHost, s));
    }
    state_->step_in_in_flight = true;
    return replay;
}

void Qwen4Runtime::shift_slot_ple_prev(int slot_id, std::span<const int32_t> tokens) noexcept {
    const int n_prev = ple_prev_count(*weights_);
    if (!state_->has_ple || tokens.empty() || n_prev <= 0 || slot_id < 0 ||
        static_cast<std::size_t>(slot_id) >= state_->host_slot_ple_prev.size()) {
        return;
    }
    auto& prev = state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)];
    auto next = prev;
    next.fill(-1);
    advance_ple_prev({prev.data(), static_cast<std::size_t>(n_prev)}, tokens, n_prev, next.data());
    prev = next;
}

void Qwen4Runtime::commit_solo_non_gdn_deferred(int keep_tokens, int round_pos, bool compact_tree,
                                                bool need_dflash_taps, Stream s) {
    if (keep_tokens <= 0) return;
    const kernels::TreeCommit* const tc_dev =
        compact_tree ? state_->dev_flush_tree_commit : nullptr;
    emit_solo_deferred_commit(*state_, *weights_, model_, num_taps_, keep_tokens, round_pos,
                              nullptr, nullptr, tc_dev,
                              compact_tree && need_dflash_taps && keep_tokens > 1, state_->dev_taps,
                              compact_tree && keep_tokens > 1, slot0_block_table(),
                              s ? s : stream_.get());
}

void Qwen4Runtime::sync_pending_draft_prompt() noexcept {
    if (!state_ || !state_->prefill_draft_pending) return;
    state_->prefill_draft_event.wait(stream_.get());
    state_->prefill_draft_pending = false;
}

void Qwen4Runtime::emit_prefill_logits(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> hc_state,
                                       nn::Tensor<const __nv_bfloat16> final_h_all,
                                       std::span<PrefillSlice> slices) const {
    const int hidden = model_.hidden;
    const int hc_dim = eff_hc_count(model_) * hidden;
    const int vocab = model_.vocab_size;

    std::vector<std::size_t> logit_indices;
    logit_indices.reserve(slices.size());
    for (std::size_t b = 0; b < slices.size(); ++b) {
        if (slices[b].wants_logits) logit_indices.push_back(b);
    }
    if (logit_indices.empty()) return;

    const std::size_t vocab_bytes = static_cast<std::size_t>(vocab) * sizeof(float);
    for (std::size_t base = 0; base < logit_indices.size(); base += k_lm_head_strip_rows) {
        const int strip = static_cast<int>(
            std::min(static_cast<std::size_t>(k_lm_head_strip_rows), logit_indices.size() - base));
        auto sc = c.scope();
        auto gather_last = [&](const __nv_bfloat16* src, int cols) {
            auto dst = c.alloc<__nv_bfloat16>(strip, cols);
            for (int j = 0; j < strip; ++j) {
                const PrefillSlotSlice& sl =
                    slices[logit_indices[base + static_cast<std::size_t>(j)]].kv;
                kernels_q4::select_row_bf16(src, sl.offset + sl.tokens - 1, cols,
                                            row_ptr(dst.data, j, cols), c.stream);
            }
            return dst;
        };
        nn::Tensor<__nv_bfloat16> final_h{};
        if (final_h_all.data != nullptr) {
            final_h = gather_last(final_h_all.data, hidden);
        } else {
            auto last_hc = gather_last(hc_state.data, hc_dim);
            bool dummy_q8 = false;
            final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr, false, false, nullptr,
                                 0, -1, dummy_q8);
        }

        if (strip == 1) {
            const std::size_t b = logit_indices[base];
            float* const dst = prefill_logit_dst(*state_, slices[b].kv.slot_id, vocab);
            make_lm_head().forward(c, final_h, {dst, 1, vocab});
            slices[b].logits_out = dst;
        } else {
            auto logits_tmp = c.alloc<float>(strip, vocab);
            make_lm_head().forward(c, final_h, logits_tmp);
            for (int j = 0; j < strip; ++j) {
                const std::size_t b = logit_indices[base + static_cast<std::size_t>(j)];
                float* const dst = prefill_logit_dst(*state_, slices[b].kv.slot_id, vocab);
                CUDA_CHECK(cudaMemcpyAsync(dst, row_ptr(logits_tmp.data, j, vocab), vocab_bytes,
                                           cudaMemcpyDeviceToDevice, c.stream));
                slices[b].logits_out = dst;
            }
        }
    }
}

void Qwen4Runtime::run_prefill_chunk(std::span<PrefillSlice> slices, bool packed_slices,
                                     int total_tokens, bool use_ple_async, bool ple_uva,
                                     int chunk_ple_slot,
                                     const std::function<void()>& on_ple_consumed,
                                     const int32_t* mrope_host,
                                     std::span<const PrefillImageSpan> image_spans,
                                     bool reuse_tap_final_h, draft::Drafter* active_drafter,
                                     bool async_solo_draft, bool paged_solo) {
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;
    const bool record_taps =
        active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0 &&
        std::any_of(slices.begin(), slices.end(),
                    [](const PrefillSlice& s) noexcept { return s.record_taps; });

    nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                              state_->prefill_scratch.capacity_bytes(), stream_.get());
    auto hc_state = c.alloc<__nv_bfloat16>(total_tokens, hc_dim);
    HcPrefillCache hc_cache = init_hc_prefill_cache(c, total_tokens);
    HcPrefillCache* const hc_cache_ptr = hc_cache.enabled ? &hc_cache : nullptr;
    auto hc_norm = hc_cache.enabled ? nn::Tensor<__nv_bfloat16>{}
                                    : c.alloc<__nv_bfloat16>(total_tokens, hc_dim);
    auto taps =
        record_taps ? c.alloc<uint16_t>(total_tokens, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
    auto mrope_dev =
        (mrope_host != nullptr) ? c.alloc<int32_t>(total_tokens, 3) : nn::Tensor<int32_t>{};
    if (mrope_host != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(mrope_dev.data, mrope_host,
                                   static_cast<std::size_t>(total_tokens) * 3 * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, c.stream));
    }
    auto ple_tok_dev = ple_uva ? c.alloc<int32_t>(total_tokens, 1) : nn::Tensor<int32_t>{};
    if (ple_uva) {
        if (!packed_slices) upload_slot_ple_prev(*state_, *weights_, slices[0].kv.slot_id, c.stream);
        upload_prefill_tokens_ring(slices, false, ple_tok_dev.data, packed_slices, c.stream);
    }

    {
        auto sc = c.scope();
        nn::Embedding emb{.table = weights_->embed, .paths = &cfg_.profile.precision.paths};
        nn::Tensor<__nv_bfloat16> emb_out{};
        const bool reuse_ple_tok =
            ple_uva && (slices[0].raw_tokens.data() == slices[0].safe_tokens.data());
        if (weights_->embed_on_host) {
            emb_out = c.alloc<__nv_bfloat16>(total_tokens, hidden);
            for (const PrefillSlice& s : slices) {
                emb.forward_host(c, s.safe_tokens,
                                 {row_ptr(emb_out.data, s.kv.offset, hidden), s.kv.tokens, hidden});
            }
        } else if (reuse_ple_tok) {
            emb_out = emb(c, ple_tok_dev.data, total_tokens);
        } else {
            auto tok_dev = c.alloc<int32_t>(total_tokens, 1);
            upload_prefill_tokens_ring(slices, true, tok_dev.data, false, c.stream);
            emb_out = emb(c, tok_dev.data, total_tokens);
        }
        if (!image_spans.empty()) {
            const int pos0 = slices[0].kv.start_pos;
            const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
            for (const PrefillImageSpan& ei : image_spans) {
                const int ov_lo = std::max(pos0, ei.begin);
                const int ov_hi = std::min(pos0 + total_tokens, ei.end);
                if (ov_lo < ov_hi) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        reinterpret_cast<std::byte*>(emb_out.data) +
                            static_cast<std::size_t>(ov_lo - pos0) * row_bytes,
                        static_cast<const std::byte*>(ei.emb_dev) +
                            static_cast<std::size_t>(ov_lo - ei.begin) * row_bytes,
                        static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                        cudaMemcpyDeviceToDevice, c.stream));
                }
            }
        }
        kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, total_tokens, hidden, hc_count,
                                      c.stream);
    }

    std::vector<PrefillSlotSlice> kv_slices;
    if (packed_slices) {
        kv_slices.reserve(slices.size());
        for (const PrefillSlice& s : slices) kv_slices.push_back(s.kv);
    }
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        if (il == ple_layer && use_ple_async) {
            const auto slot_idx = static_cast<std::size_t>(chunk_ple_slot);
            state_->ple_prefetch.wait_slot(chunk_ple_slot);
            state_->ple_ready_event[slot_idx].wait(stream_.get());
            state_->ple_active_slot = chunk_ple_slot;
        }
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, false), false,
                  packed_slices ? 0 : slices[0].kv.start_pos, nullptr,
                  mrope_host != nullptr ? mrope_dev.data : nullptr, true, false, nullptr,
                  record_taps ? taps.data : nullptr, ple_uva ? ple_tok_dev.data : nullptr,
                  packed_slices ? 0 : slices[0].kv.slot_id,
                  packed_slices ? nullptr : slices[0].kv.block_table, kv_slices, nullptr,
                  hc_cache_ptr, next_layer_hc(il, model_.num_layers));
        if (il == ple_layer && use_ple_async) {
            const auto slot_idx = static_cast<std::size_t>(chunk_ple_slot);
            state_->ple_consumed_event[slot_idx].record(stream_.get());
            state_->ple_dev_in_use[slot_idx] = true;
            if (on_ple_consumed) on_ple_consumed();
        }
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    nn::Tensor<__nv_bfloat16> final_h_all{};
    if (record_taps && last_slot >= 0) {
        bool dummy_q8 = false;
        final_h_all = run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false,
                                 taps.data, num_taps_, last_slot, dummy_q8, hc_cache_ptr);
    }

    emit_prefill_logits(c, hc_state,
                        reuse_tap_final_h ? nn::Tensor<const __nv_bfloat16>(final_h_all)
                                          : nn::Tensor<const __nv_bfloat16>{},
                        slices);

    if (active_drafter != nullptr) {
        auto tap_for = [&](const PrefillSlice& s) noexcept -> const uint16_t* {
            if (packed_slices && !s.record_taps) return nullptr;
            if (record_taps) return row_ptr(taps.data, s.kv.offset, num_taps_ * hidden);
            return wants_raw_hc_
                       ? reinterpret_cast<const uint16_t*>(row_ptr(hc_state.data, s.kv.offset, hc_dim))
                       : nullptr;
        };
        if (!packed_slices && async_solo_draft) {
            const PrefillSlice& s = slices[0];
            state_->fork_event.record(c.stream);
            state_->fork_event.wait(state_->aux_stream.get());
            if (paged_solo) {
                active_drafter->observe_slot(0, s.kv.start_pos, s.safe_tokens, tap_for(s),
                                             state_->aux_stream.get());
            } else {
                active_drafter->note_prompt(s.safe_tokens, tap_for(s), s.kv.start_pos,
                                            state_->aux_stream.get());
            }
            state_->prefill_draft_event.record(state_->aux_stream.get());
            state_->prefill_draft_pending = true;
        } else {
            for (const PrefillSlice& s : slices) {
                if (packed_slices || paged_solo || s.kv.slot_id > 0) {
                    active_drafter->observe_slot(s.kv.slot_id, s.kv.start_pos, s.safe_tokens,
                                                 tap_for(s), c.stream);
                } else {
                    active_drafter->note_prompt(s.safe_tokens, tap_for(s), s.kv.start_pos,
                                                c.stream);
                }
            }
        }
    }

    for (const PrefillSlice& s : slices) {
        if (s.kv.slot_id == 0) state_->cur_pos = s.kv.start_pos + s.kv.tokens;
        shift_slot_ple_prev(s.kv.slot_id, s.raw_tokens);
        if (static_cast<std::size_t>(s.kv.slot_id) < state_->host_slot_pos.size()) {
            state_->host_slot_pos[static_cast<std::size_t>(s.kv.slot_id)] =
                s.kv.start_pos + s.kv.tokens;
        }
    }
}

PrefillResult Qwen4Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    Qwen4L2SuspendGuard l2_suspend(stream_.get(),
                                   state_->aux_stream ? state_->aux_stream.get() : nullptr, nullptr);
    const int total = static_cast<int>(req.tokens.size());
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(total > 0, "qwen4::prefill: empty prompt");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen4::prefill: slot_id out of range");
    const bool paged = !req.page_ids.empty();
    if (!paged) {
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                     "qwen4::prefill: prompt exceeds max_ctx_tokens");
        if (slot_id == 0 && !state_->host_slot_pages.empty()) state_->host_slot_pages[0].clear();
    } else {
        SEPPIA_CHECK(req.start_pos >= 0 &&
                         req.start_pos + total <= static_cast<int>(req.page_ids.size()) *
                                                      kernels::attn::k_kv_page_tokens,
                     "qwen4::prefill: prompt exceeds provided page table");
        set_slot_pages(slot_id, req.page_ids);
    }
    const int32_t* const block_table = slot_block_table_ptr(*state_, slot_id, paged);

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    const int chunk_cap = prefill_chunk_cap();
    reset_slot_prefill_state(*state_, slot_id, req.start_pos);

    const bool has_images = !req.images.empty();
    const bool use_uva_ple = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    const int short_bucket_rows =
        static_cast<int>(pick_step_row_bucket(total, cfg_.facts.vram_bytes));
    if (!has_images && paged && req.start_pos > 0 && total <= 16 && !req.cancel.is_requested() &&
        state_->batch_pool_initialized && (!state_->has_ple || use_uva_ple) &&
        short_bucket_rows <= state_->batch_logits_rows && state_->dev_batch_tokens != nullptr &&
        state_->host_batch_tokens_pinned != nullptr) {
        Stream stream = stream_.get();
        const int next_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
        wait_step_in_consumed();
        StepInDev& in = *state_->step_io.in_host();
        in = {};
        in.cur_gdn_bank = next_gdn_bank;
        in.active_rows = total;
        in.active_slots = 1;
        for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;

        state_->batch_sampler.stage_prefill_slot(slot_id, req.start_pos, total, stream);
        std::memset(state_->host_batch_tokens_pinned, 0,
                    static_cast<std::size_t>(short_bucket_rows) * sizeof(int32_t));
        std::memcpy(state_->host_batch_tokens_pinned, req.tokens.data(),
                    static_cast<std::size_t>(total) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                                   static_cast<std::size_t>(short_bucket_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));

        if (weights_->embed_on_host && state_->dev_batch_embed_stage != nullptr) {
            const std::size_t embed_row_bytes =
                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
            const auto* embed_base = static_cast<const std::byte*>(weights_->embed.data);
            if (state_->host_batch_embed_stage_pinned != nullptr) {
                auto* stage_dst =
                    reinterpret_cast<std::byte*>(state_->host_batch_embed_stage_pinned);
                for (int r = 0; r < short_bucket_rows; ++r) {
                    const int32_t tid = std::clamp(state_->host_batch_tokens_pinned[r], 0,
                                                   model_.vocab_size - 1);
                    std::memcpy(stage_dst + static_cast<std::size_t>(r) * embed_row_bytes,
                                embed_base + static_cast<std::size_t>(tid) * embed_row_bytes,
                                embed_row_bytes);
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->dev_batch_embed_stage, state_->host_batch_embed_stage_pinned,
                    static_cast<std::size_t>(short_bucket_rows) * embed_row_bytes,
                    cudaMemcpyHostToDevice, stream));
            } else {
                for (int r = 0; r < short_bucket_rows; ++r) {
                    const int32_t tid = std::clamp(state_->host_batch_tokens_pinned[r], 0,
                                                   model_.vocab_size - 1);
                    CUDA_CHECK(cudaMemcpyAsync(
                        state_->dev_batch_embed_stage + static_cast<std::size_t>(r) * model_.hidden,
                        embed_base + static_cast<std::size_t>(tid) * embed_row_bytes,
                        embed_row_bytes, cudaMemcpyHostToDevice, stream));
                }
            }
        }

        if (use_uva_ple) {
            const int prev_cnt = ple_prev_count(*weights_);
            int32_t* dst = state_->host_slot_ple_prev_pinned +
                           static_cast<std::size_t>(slot_id) * k_max_ple_ngram;
            const auto& src = state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)];
            for (int i = 0; i < prev_cnt; ++i) dst[i] = src[static_cast<std::size_t>(i)];
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_slot_ple_prev, state_->host_slot_ple_prev_pinned,
                static_cast<std::size_t>(state_->max_slots) * k_max_ple_ngram * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream));
        }

        const bool sparse_qsa = wants_sparse_qsa(req.start_pos + total);
        const bool overlap_ctx_proj =
            req.record_taps && active_drafter != nullptr && active_drafter->has_taps() &&
            can_overlap_draft_ctx_proj(short_bucket_rows);
        const StepGraphKey key{static_cast<uint8_t>(short_bucket_rows), StepHeadKind::prefill_last,
                               StepKind::batch_verify,
                               current_step_flags(true, sparse_qsa, overlap_ctx_proj), 1};
        (void)run_step_graph(key, graphs_enabled_, nullptr);

        if (state_->num_gdn > 0) {
            PendingGdnState next_pending{};
            next_pending.batch_active = true;
            next_pending.cur_bank = next_gdn_bank;
            next_pending.batch_bucket_slots = 1;
            next_pending.batch_active_count = 1;
            next_pending.head_map = first_gdn_head_map(*weights_);
            next_pending.batch_slots[0] = SlotInput{
                .slot_id = slot_id,
                .token_id = req.tokens[0],
                .seq_tokens = req.start_pos,
                .new_page_id = -1,
                .new_logical_page = -1,
                .draft_tokens = total - 1,
                .offset_rows = 0,
            };
            next_pending.batch_accepted[0] = total;
            state_->pending_gdn = next_pending;
            flush_pending_gdn_if_needed(stream);
        }

        float* logits_dst = nullptr;
        if (req.wants_logits) {
            logits_dst = prefill_logit_dst(*state_, slot_id, model_.vocab_size);
            if (logits_dst != state_->dev_batch_logits) {
                CUDA_CHECK(cudaMemcpyAsync(logits_dst, state_->dev_batch_logits,
                                           static_cast<std::size_t>(model_.vocab_size) *
                                               sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
        }

        if (active_drafter != nullptr) {
            if (overlap_ctx_proj && state_->dev_batch_taps != nullptr) {
                active_drafter->note_context_preprojected(state_->dev_batch_taps,
                                                          short_bucket_rows);
            }
            const bool rec_taps =
                req.record_taps && active_drafter->has_taps() && num_taps_ > 0 &&
                state_->dev_batch_taps != nullptr;
            active_drafter->observe_slot(slot_id, req.start_pos, req.tokens,
                                         rec_taps ? state_->dev_batch_taps : nullptr, stream);
        }

        if (slot_id == 0) state_->cur_pos = req.start_pos + total;
        shift_slot_ple_prev(slot_id, req.tokens);
        if (static_cast<std::size_t>(slot_id) < state_->host_slot_pos.size()) {
            state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + total;
        }
        return PrefillResult{logits_dst, total, false};
    }
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;
    std::vector<int32_t> mrope_thw;
    std::vector<PrefillEncodedImage> encoded_imgs;
    std::vector<PrefillImageSpan> img_spans;
    if (has_images) {
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3);
        int p = 0;
        std::size_t img_idx = 0;
        for (int c_pos = 0; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, qwen_vk::k_tile_px);
                const int nx = math::ceil_div(im.width_px, qwen_vk::k_tile_px);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    SEPPIA_CHECK(vision_ != nullptr,
                                 "qwen4::prefill: prompt contains images but vision is disabled");
                    encoded_imgs.push_back(
                        {c_pos, c_pos + n_im,
                         vision_->encode(im.rgb->data(), im.height_px, im.width_px)});
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3;
                mrope_thw[off + 0] = mrope_thw[off + 1] = mrope_thw[off + 2] = p++;
                ++c_pos;
            }
        }
        state_->rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
        img_spans.reserve(encoded_imgs.size());
        for (const PrefillEncodedImage& ei : encoded_imgs) {
            img_spans.push_back({ei.begin, ei.end, ei.emb.data()});
        }
    } else if (req.start_pos == 0) {
        state_->rope_pos_delta = 0;
    }

    std::vector<int32_t> all_sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, all_sanitized, img_pad_id);
    }

    PlePrefetchGuard ple_guard{state_.get()};
    int prefetched_slot = -1;
    int prefetched_done = -1;
    int done = 0;
    float* last_logits_ptr = nullptr;
    log::progress("prefill", "done=0 total=" + std::to_string(total));
    while (done < total) {
        if (req.cancel.is_requested()) {
            if (prefetched_slot >= 0) state_->ple_prefetch.cancel_pending();
            return PrefillResult{nullptr, done, true};
        }
        const int n = std::min(chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        if (!paged) ensure_kv_capacity(pos0 + n);
        const std::span<const int32_t> chunk_toks =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n));
        const std::span<const int32_t> safe_toks =
            all_sanitized.empty()
                ? chunk_toks
                : std::span<const int32_t>(all_sanitized.data() + done, static_cast<std::size_t>(n));

        const bool use_ple_async = wants_ple_async(*state_, *weights_, n);
        const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr && !use_ple_async;
        int chunk_ple_slot = 0;
        if (use_ple_async) {
            if (prefetched_slot >= 0 && prefetched_done == done) {
                chunk_ple_slot = prefetched_slot;
                prefetched_slot = prefetched_done = -1;
            } else {
                chunk_ple_slot = state_->ple_ring_slot;
                state_->ple_ring_slot ^= 1;
                submit_ple_prefetch(chunk_ple_slot, chunk_toks,
                                    slot_ple_prev_span(*state_, *weights_, slot_id));
            }
        }

        const auto prefetch_next_ple = [&]() {
            if (done + n >= total) return;
            const int next_done = done + n;
            const int next_n = std::min(chunk_cap, total - next_done);
            if (!wants_ple_async(*state_, *weights_, next_n)) return;
            const int next_slot = state_->ple_ring_slot;
            state_->ple_ring_slot ^= 1;
            std::array<int32_t, k_max_ple_ngram> next_prev{};
            const int cnt = advance_ple_prev(slot_ple_prev_span(*state_, *weights_, slot_id),
                                             chunk_toks, ple_prev_count(*weights_), next_prev.data());
            submit_ple_prefetch(next_slot,
                                req.tokens.subspan(static_cast<std::size_t>(next_done),
                                                   static_cast<std::size_t>(next_n)),
                                {next_prev.data(), static_cast<std::size_t>(cnt)});
            prefetched_slot = next_slot;
            prefetched_done = next_done;
        };

        PrefillSlice slice{
            .kv = {slot_id, 0, n, pos0, block_table},
            .raw_tokens = chunk_toks,
            .safe_tokens = safe_toks,
            .record_taps = req.record_taps,
            .wants_logits = (done + n == total && req.wants_logits),
            .logits_out = last_logits_ptr,
        };
        run_prefill_chunk(std::span<PrefillSlice>(&slice, 1), false, n, use_ple_async, ple_uva,
                          chunk_ple_slot, prefetch_next_ple,
                          has_images ? (mrope_thw.data() + static_cast<std::size_t>(pos0) * 3)
                                     : nullptr,
                          img_spans, false, active_drafter,
                          slot_id == 0 && done + n == total && state_->aux_stream && !has_images,
                          paged);
        last_logits_ptr = slice.logits_out;
        done += n;
        log::progress("prefill",
                      "done=" + std::to_string(done) + " total=" + std::to_string(total));
    }

    if (has_images) {
        cuda::sync_setup(stream_.get());
        encoded_imgs.clear();
    }
    return PrefillResult{req.wants_logits ? last_logits_ptr : nullptr, done, false};
}

std::vector<PrefillResult> Qwen4Runtime::prefill_batch(std::span<const PrefillRequest> reqs,
                                                       draft::Drafter* drafter) {
    if (reqs.empty()) return {};
    if (reqs.size() == 1) return {prefill(reqs[0], drafter)};

    const bool use_uva_ple = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    bool all_small_graphed =
        graphs_enabled_ && state_->batch_pool_initialized && (!state_->has_ple || use_uva_ple) &&
        state_->dev_batch_tokens != nullptr && state_->host_batch_tokens_pinned != nullptr;
    for (const PrefillRequest& req : reqs) {
        if (!all_small_graphed) break;
        const int n = static_cast<int>(req.tokens.size());
        const int b_rows = static_cast<int>(pick_step_row_bucket(n, cfg_.facts.vram_bytes));
        if (!req.images.empty() || req.page_ids.empty() || req.start_pos <= 0 || n <= 0 ||
            n > 16 || req.cancel.is_requested() || b_rows > state_->batch_logits_rows ||
            (req.slot_id != 0 && req.slot_id >= state_->batch_logits_rows)) {
            all_small_graphed = false;
        }
    }
    if (all_small_graphed) {
        std::vector<PrefillResult> results(reqs.size());
        std::size_t slot0_idx = reqs.size();
        for (std::size_t b = 0; b < reqs.size(); ++b) {
            if (reqs[b].slot_id == 0) {
                slot0_idx = b;
                continue;
            }
            results[b] = prefill(reqs[b], drafter);
        }
        if (slot0_idx < reqs.size()) {
            results[slot0_idx] = prefill(reqs[slot0_idx], drafter);
        }
        return results;
    }

    const int effective_cap = std::min(prefill_chunk_cap(), state_->prefill_tok_ring_cap);
    const char* fallback_reason =
        batch_spec().supports_packed_prefill() ? nullptr : "packed prefill pool not ready";
    int total_tokens = 0;
    for (const PrefillRequest& req : reqs) {
        if (fallback_reason != nullptr) break;
        if (!req.images.empty()) {
            fallback_reason = "multimodal request in batch";
        } else if (req.page_ids.empty()) {
            fallback_reason = "unpaged request in batch";
        } else if ((total_tokens += static_cast<int>(req.tokens.size())) > effective_cap) {
            fallback_reason = "packed token count exceeds chunk cap";
        }
    }
    if (fallback_reason != nullptr) {
        perf::state().note("packed_prefill_fallback", fallback_reason);
        return ModelRuntime::prefill_batch(reqs, drafter);
    }

    SEPPIA_CHECK(state_->dev_block_tables != nullptr && state_->max_pages_per_slot > 0 &&
                     state_->dev_batch_logits != nullptr,
                 "qwen4::prefill_batch: batch pool buffers not initialized");
    SEPPIA_CHECK(total_tokens > 0 && total_tokens <= effective_cap,
                 "qwen4::prefill_batch: total tokens out of range");

    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    Qwen4L2SuspendGuard l2_suspend(stream_.get(),
                                   state_->aux_stream ? state_->aux_stream.get() : nullptr, nullptr);

    std::array<bool, k_max_active_slots> seen_slots{};
    std::vector<PrefillSlice> slices;
    slices.reserve(reqs.size());
    std::vector<PrefillResult> results(reqs.size());
    int offset = 0;
    for (std::size_t b = 0; b < reqs.size(); ++b) {
        const PrefillRequest& req = reqs[b];
        const int n = static_cast<int>(req.tokens.size());
        SEPPIA_CHECK(n > 0 && req.start_pos >= 0 && req.start_pos + n <= state_->max_ctx &&
                         req.start_pos + n <= static_cast<int>(req.page_ids.size()) *
                                                  kernels::attn::k_kv_page_tokens,
                     "qwen4::prefill_batch: invalid prompt bounds");
        SEPPIA_CHECK(req.slot_id >= 0 && req.slot_id < state_->max_slots &&
                         req.slot_id < state_->batch_logits_rows &&
                         !seen_slots[static_cast<std::size_t>(req.slot_id)],
                     "qwen4::prefill_batch: invalid or duplicate slot_id");
        seen_slots[static_cast<std::size_t>(req.slot_id)] = true;
        set_slot_pages(req.slot_id, req.page_ids);
        reset_slot_prefill_state(*state_, req.slot_id, req.start_pos);
        const int32_t* const bt = slot_block_table_ptr(*state_, req.slot_id, true);
        slices.push_back(PrefillSlice{
            .kv = {req.slot_id, offset, n, req.start_pos, bt},
            .raw_tokens = req.tokens,
            .safe_tokens = req.tokens,
            .record_taps = req.record_taps,
            .wants_logits = req.wants_logits,
        });
        results[b] = PrefillResult{nullptr, n, false};
        offset += n;
    }

    PlePrefetchGuard ple_guard{state_.get()};
    const bool use_ple_async = wants_ple_async(*state_, *weights_, total_tokens);
    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr && !use_ple_async;

    int chunk_ple_slot = 0;
    if (use_ple_async) {
        chunk_ple_slot = state_->ple_ring_slot;
        state_->ple_ring_slot ^= 1;
        const PleParams& pp = weights_->ple_table.params();
        std::vector<int32_t> row_ids(static_cast<std::size_t>(total_tokens) * pp.n_heads);
        for (const PrefillSlice& s : slices) {
            hash_tokens(pp, s.raw_tokens, slot_ple_prev_span(*state_, *weights_, s.kv.slot_id),
                        {row_ptr(row_ids.data(), s.kv.offset, pp.n_heads),
                         static_cast<std::size_t>(s.kv.tokens) * pp.n_heads});
        }
        submit_ple_prefetch_rows(chunk_ple_slot, std::move(row_ids));
    }

    run_prefill_chunk(slices, true, total_tokens, use_ple_async, ple_uva, chunk_ple_slot, {},
                      nullptr, {}, true, drafter != nullptr ? drafter : drafter_, false, false);

    for (std::size_t b = 0; b < reqs.size(); ++b) results[b].last_logits_dev = slices[b].logits_out;
    return results;
}

}  // namespace seppia::models::qwen4
