#include "models/qwen35/mtp.h"
#include "models/qwen35/prompt.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/dflash2.h"
#include "models/common/hybrid_ops.h"
#include "models/common/weight_helpers.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr int k_mtp_max_neural_slots = 32;
constexpr int k_mtp_extra_slot_ctx = 4096;
constexpr int k_mtp_suffix_t1_min_len = 8;

bool is_strong_suffix(const draft::SuffixMatch& m, bool stochastic) noexcept {
    return stochastic ? (m.count >= 2 && m.match_len >= k_mtp_suffix_t1_min_len) : m.is_strong();
}

int resolve_mtp_steps(const draft::Settings& settings) noexcept {
    const int base = (settings.max_tokens_explicit || settings.max_tokens > 0)
                         ? settings.max_tokens
                         : k_default_mtp_steps;
    return std::clamp(base, 1, k_max_mtp_steps);
}

draft::Proposal make_greedy_proposal(const int32_t* tokens_dev, int count) noexcept {
    draft::Proposal p{};
    p.mode = draft::Mode::greedy_only;
    p.tokens_dev = tokens_dev;
    p.max_tokens = count;
    p.host_count = count;
    return p;
}

template <class Cache, class Key, class Fn>
void replay_or_emit(Cache& cache, const Key& key, cudaStream_t s, Fn&& emit_body) {
    const auto replay = model::capture_or_replay(cache, key, s, emit_body);
    if (replay.status == model::GraphReplay::fallback) {
        perf::state().note("mtp_graph_fallback",
                           replay.error ? replay.error : "qwen35::mtp: graph capture failed");
        emit_body();
    }
    model::record_graph_result(perf::state().spec_graph, replay,
                               "qwen35::mtp: graph capture failed");
}

}  // namespace

MtpDrafter::MtpDrafter(Qwen35Runtime& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      kv_fmt_(rt.runtime_config().facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16),
      max_steps_(resolve_mtp_steps(settings)),
      graphs_enabled_(rt.runtime_config().use_cuda_graphs) {
    weights_ = load_mtp_weights(rt_.runtime_config(), rt_.config(), rt_.stream());
    uint64_t fp = math::fnv1a64("seppia.qwen35.mtp.v1");
    fp = math::hash_combine(fp, weights_->hash);
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_steps_));
    fingerprint_hash_ = fp;

    tok_stage_done_ = cuda::Event::create();
    allocate_fixed_buffers();
    if (max_ctx_tokens >= 16) ensure_allocated(max_ctx_tokens);
}

MtpDrafter::~MtpDrafter() noexcept {
    if (tok_stage_in_flight_) {
        cuda::drain_teardown(tok_stage_done_);
        tok_stage_in_flight_ = false;
    }
    draft_graphs_.clear();
}

int32_t MtpDrafter::image_token_id() const noexcept {
    return rt_.config().ple_image_token_id > 0 ? rt_.config().ple_image_token_id
                                               : k_image_placeholder_token_id;
}

void MtpDrafter::allocate_fixed_buffers() {
    const int hidden = rt_.config().hidden;
    Bump b = Bump::measure();
    const std::size_t o_h_cur =
        model::bump_offset(b, static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    const std::size_t o_pending =
        model::bump_offset(b, static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    const std::size_t o_ckpt =
        model::bump_offset(b, static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    const std::size_t o_emb =
        model::bump_offset(b, static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    const std::size_t o_tok =
        model::bump_offset(b, static_cast<std::size_t>(k_mtp_kv_chunk) * sizeof(int32_t));
    const std::size_t o_draft_tok =
        model::bump_offset(b, static_cast<std::size_t>(k_max_mtp_steps) * sizeof(int32_t));
    const std::size_t o_override_tok =
        model::bump_offset(b, static_cast<std::size_t>(draft::k_suffix_max_tokens) * sizeof(int32_t));
    const std::size_t sparse_elems =
        static_cast<std::size_t>(k_max_mtp_steps) * static_cast<std::size_t>(k_mtp_sparse_k);
    const std::size_t o_sparse_ids = model::bump_offset(b, sparse_elems * sizeof(int32_t));
    const std::size_t o_sparse_probs = model::bump_offset(b, sparse_elems * sizeof(float));
    const std::size_t o_stage = model::bump_offset(b, sizeof(MtpStepStage));

    fixed_arena_.resize(b.used_bytes(k_align_bytes));
    dev_h_cur_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_h_cur));
    dev_pending_h_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_pending));
    dev_ckpt_h_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_ckpt));
    dev_embed_stage_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_emb));
    dev_tok_in_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_tok));
    dev_draft_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_draft_tok));
    dev_override_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_override_tok));
    dev_sparse_ids_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_sparse_ids));
    dev_sparse_probs_ = reinterpret_cast<float*>(fixed_arena_.at(o_sparse_probs));
    dev_step_stage_ = reinterpret_cast<MtpStepStage*>(fixed_arena_.at(o_stage));

    constexpr std::size_t k_io_bytes = 2560;
    auto pinned = cuda::try_pin(k_io_bytes);
    if (!pinned) {
        perf::state().note("unpinned_host", "qwen35::mtp: IO staging buffer fell back to pageable");
    }
    io_pinned_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_io_bytes);
    std::byte* p = io_pinned_.data();
    host_tok_stage_ = reinterpret_cast<int32_t*>(p);
    host_step_stage_ = reinterpret_cast<MtpStepStage*>(p + 1024);
    host_override_stage_ = reinterpret_cast<int32_t*>(p + 1536);
    host_step_tok_ = reinterpret_cast<int32_t*>(p + 1792);
}

void MtpDrafter::allocate_scratch() {
    const int hidden = rt_.config().hidden;
    const int vocab = rt_.config().vocab_size;

    nn::Ctx m_greedy = nn::Ctx::measure();
    emit_chain(m_greedy, 1, {nullptr, 1, hidden}, vocab, false);

    nn::Ctx m_stoch = nn::Ctx::measure();
    emit_chain(m_stoch, 1, {nullptr, 1, hidden}, vocab, true);

    std::size_t bytes =
        std::max({m_greedy.total_bytes(), m_stoch.total_bytes(), std::size_t{4096}});
    for (int kv_m : mtp_kv_scratch_probe_tokens(k_mtp_kv_chunk)) {
        nn::Ctx m_kv = nn::Ctx::measure();
        emit_kv_only(m_kv, kv_m, nullptr, {}, {nullptr, kv_m, hidden}, 0, 0, nullptr);
        bytes = std::max(bytes, m_kv.total_bytes());
    }
    scratch_arena_.resize(bytes);
}

void MtpDrafter::ensure_allocated(int ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen35::MtpDrafter: ctx_tokens must be >= 16");
    const int capped_ctx = std::min(ctx_tokens, k_mtp_max_ctx_tokens);
    if (max_ctx_tokens_ == capped_ctx && kv_k_ != nullptr && kv_v_ != nullptr &&
        (kv_aux_bytes_ == 0 || kv_aux_ != nullptr)) {
        return;
    }

    draft_graphs_.clear(rt_.stream());
    max_ctx_tokens_ = capped_ctx;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    kv_k_bytes_ = kernels::attn::gqa_k_bytes(kv_fmt_, max_ctx_tokens_, kv_heads, head_dim);
    kv_v_bytes_ = kernels::attn::gqa_v_bytes(kv_fmt_, max_ctx_tokens_, kv_heads, head_dim);
    kv_aux_bytes_ = kernels::attn::gqa_aux_bytes(kv_fmt_, max_ctx_tokens_, kv_heads, head_dim);

    Bump b = Bump::measure();
    const std::size_t o_k = model::bump_offset(b, kv_k_bytes_);
    const std::size_t o_v = model::bump_offset(b, kv_v_bytes_);
    const std::size_t o_aux = kv_aux_bytes_ > 0 ? model::bump_offset(b, kv_aux_bytes_) : 0;
    kv_arena_.resize(b.used_bytes(k_align_bytes));
    kv_k_ = kv_arena_.at(o_k);
    kv_v_ = kv_arena_.at(o_v);
    kv_aux_ = kv_aux_bytes_ > 0 ? kv_arena_.at(o_aux) : nullptr;

    allocate_scratch();
    window_.max_ctx = max_ctx_tokens_;
    window_.reset();
    pending_h_pos_ = -1;
    ckpt_h_pos_ = -1;
    ckpt_pos_base_ = 0;
    has_checkpoint_ = false;
    ckpt_ctx_meta_.clear();
}

draft::Proposal MtpDrafter::make_proposal(int produced, bool stochastic,
                                          int draft_vocab) const noexcept {
    draft::Proposal p = make_greedy_proposal(dev_draft_tokens_, produced);
    if (stochastic && produced > 0 && dev_sparse_ids_ != nullptr && dev_sparse_probs_ != nullptr) {
        p.sparse_ids_dev = dev_sparse_ids_;
        p.sparse_probs_dev = dev_sparse_probs_;
        p.sparse_stride_elems = k_mtp_sparse_k;
        p.sparse_k_elems = std::min(k_mtp_sparse_k, draft_vocab);
    }
    return p;
}

draft::Proposal MtpDrafter::proposal_buffers() const noexcept {
    return make_greedy_proposal(dev_draft_tokens_, max_steps_);
}

void MtpDrafter::reset(Stream) {
    window_.reset();
    pending_h_pos_ = -1;
    obs_total_ = 0;
    obs_gt_t0_ = 0;
    obs_gt_t1_ = 0;
    obs_gt_t2_ = 0;
}

void MtpDrafter::observe_tokens(std::span<const int32_t> tokens) noexcept {
    const int vocab = rt_.config().vocab_size;
    if (vocab_override_ > 0 || vocab <= k_default_mtp_vocab) return;
    const int special_cut = vocab > 512 ? (vocab - 512) : vocab;
    for (int32_t id : tokens) {
        if (id < 0 || id >= special_cut) continue;
        ++obs_total_;
        if (id >= k_default_mtp_vocab) ++obs_gt_t0_;
        if (id >= k_mtp_vocab_tier1) ++obs_gt_t1_;
        if (id >= k_mtp_vocab_tier2) ++obs_gt_t2_;
    }
}

int MtpDrafter::active_draft_vocab() const noexcept {
    const int vocab = rt_.config().vocab_size;
    if (vocab_override_ > 0) return std::min(vocab_override_, vocab);
    if (vocab <= k_default_mtp_vocab) return vocab;
    if (obs_total_ >= 16) {
        if (obs_gt_t2_ * 8 > obs_total_) return vocab;
        if (obs_gt_t1_ * 8 > obs_total_) return std::min(k_mtp_vocab_tier2, vocab);
        if (obs_gt_t0_ * 8 > obs_total_) return std::min(k_mtp_vocab_tier1, vocab);
    }
    return std::min(k_default_mtp_vocab, vocab);
}

void MtpDrafter::stage_single_host_embed(int32_t token, Stream stream) {
    const int32_t safe = draft::sanitize_token_id(token, image_token_id());
    SEPPIA_CHECK(safe >= 0 && safe < rt_.config().vocab_size,
                 "qwen35::mtp: token id out of range");
    const std::size_t rb = static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(rt_.weights().embed.data);
    CUDA_CHECK(cudaMemcpyAsync(dev_embed_stage_, base + static_cast<std::size_t>(safe) * rb, rb,
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::stage_step_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens,
                                   int kv_pos0, int chain_pos0, int steps, float temperature,
                                   uint64_t seed, Stream stream) {
    const int n_kv = static_cast<int>(kv_tokens.size());
    SEPPIA_CHECK(n_kv >= 0 && n_kv <= k_max_decode_m,
                 "qwen35::mtp: kv_tokens exceeds staging cap");
    SEPPIA_CHECK(steps >= 0 && steps <= k_max_mtp_steps,
                 "qwen35::mtp: steps exceeds staging cap");

    const int64_t rope_delta =
        (active_slot_ >= 0 && active_slot_ < k_max_total_slots)
            ? rt_.runtime_state().rope_pos_delta[static_cast<std::size_t>(active_slot_)]
            : 0;
    for (int i = 0; i < n_kv; ++i) {
        host_step_stage_->kv_toks[i] =
            draft::sanitize_token_id(kv_tokens[static_cast<std::size_t>(i)], image_token_id());
    }
    host_step_stage_->anchor_tok = draft::sanitize_token_id(anchor_token, image_token_id());
    host_step_stage_->top_k = sampling_top_k_;
    host_step_stage_->temperature = temperature;
    host_step_stage_->top_p = sampling_top_p_;
    host_step_stage_->seed = seed;
    host_step_stage_->kv_pos[0] = static_cast<int64_t>(window_.cell_of(kv_pos0));
    host_step_stage_->kv_pos[1] = static_cast<int64_t>(kv_pos0) + rope_delta;
    for (int j = 0; j < steps; ++j) {
        host_step_stage_->step_pos[j * 2] = static_cast<int64_t>(window_.cell_of(chain_pos0 + j));
        host_step_stage_->step_pos[j * 2 + 1] = static_cast<int64_t>(chain_pos0 + j) + rope_delta;
    }

    CUDA_CHECK(cudaMemcpyAsync(dev_step_stage_, host_step_stage_, sizeof(MtpStepStage),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                                 std::span<const int32_t> host_tokens,
                                 const __nv_bfloat16* host_emb_dev,
                                 nn::Tensor<const __nv_bfloat16> h_in,
                                 nn::Tensor<__nv_bfloat16> h_out) const {
    const int hidden = rt_.config().hidden;
    auto sc = c.scope();

    nn::Tensor<__nv_bfloat16> emb_out{};
    if (host_emb_dev != nullptr) {
        emb_out = {const_cast<__nv_bfloat16*>(host_emb_dev), tokens, hidden};
    } else if (rt_.weights().embed_on_host) {
        nn::Embedding emb{};
        emb.table = rt_.weights().embed;
        emb.paths = &rt_.paths();
        emb_out = emb.forward_host(c, host_tokens);
    } else {
        nn::Embedding emb{};
        emb.table = rt_.weights().embed;
        emb.paths = &rt_.paths();
        emb_out = emb(c, tok_dev, tokens);
    }

    auto e_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto h_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto concat = c.alloc<__nv_bfloat16>(tokens, 2 * hidden);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(emb_out.data, weights_->enorm, tokens, hidden,
                                rt_.config().rms_norm_eps, e_norm.data, c.stream);
        kernels::norm::rms_norm(h_in.data, weights_->hnorm, tokens, hidden,
                                rt_.config().rms_norm_eps, h_norm.data, c.stream);
        hybrid_ops::mtp_concat_eh_bf16(e_norm.data, h_norm.data, concat.data, tokens, hidden, 1,
                                       c.stream);
    }
    rt_.run_dense_proj(c, concat, weights_->eh_proj, h_out, false);
}

void MtpDrafter::emit_kv_only(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                              std::span<const int32_t> host_tokens,
                              nn::Tensor<const __nv_bfloat16> h_in, int pos0, int rope_pos0,
                              const int64_t* pos_dev) const {
    const int hidden = rt_.config().hidden;
    const int q_heads = rt_.config().q_heads;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const int rotary_dim = rt_.config().effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;
    const FullAttnWeights& aw = lw.attn;

    auto sc = c.scope();
    auto h = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto x = c.alloc<__nv_bfloat16>(tokens, hidden);
    emit_input_proj(c, tokens, tok_dev, host_tokens, nullptr, h_in, h);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h.data, lw.input_norm, tokens, hidden, rt_.config().rms_norm_eps,
                                x.data, c.stream);
    }

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice =
        aw.has_fused_qkv() ? slice_dense_rows(aw.qkv, qg_dim, 2 * kv_dim) : std::nullopt;

    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (kv_slice.has_value()) {
        auto kv = c.alloc<__nv_bfloat16>(tokens, 2 * kv_dim);
        rt_.run_dense_proj(c, x, *kv_slice, kv, false);
        if (tokens == 1) {
            k = {kv.data, 1, kv_dim};
            v = {kv.data ? (kv.data + kv_dim) : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            if (!c.is_measuring()) {
                hybrid_ops::split_cols_bf16(kv.data, k.data, v.data, tokens, kv_dim, kv_dim,
                                            c.stream);
            }
        }
    } else if (aw.has_fused_qkv()) {
        auto qkv = c.alloc<__nv_bfloat16>(tokens, qg_dim + 2 * kv_dim);
        rt_.run_dense_proj(c, x, aw.qkv, qkv, false);
        auto qg_unused = c.alloc<__nv_bfloat16>(tokens, qg_dim);
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        if (!c.is_measuring()) {
            hybrid_ops::split_qkv_bf16(qkv.data, qg_unused.data, k.data, v.data, tokens, qg_dim,
                                       kv_dim, kv_dim, c.stream);
        }
    } else {
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        rt_.run_dense_proj(c, x, aw.k, k, false);
        rt_.run_dense_proj(c, x, aw.v, v, false);
    }

    if (!c.is_measuring()) {
        kernels::norm::rms_norm(k.data, aw.k_norm, tokens * kv_heads, head_dim,
                                rt_.config().rms_norm_eps, k.data, c.stream);

        kernels::rope::Args ra{};
        ra.q = k.data;
        ra.k = nullptr;
        ra.tokens = tokens;
        ra.q_heads = kv_heads;
        ra.kv_heads = 0;
        ra.pos_offset = pos_dev != nullptr ? 0 : rope_pos0;
        ra.positions = pos_dev != nullptr ? (pos_dev + 1) : nullptr;
        ra.pos_stride = 0;
        ra.params.theta = rt_.config().rope_theta;
        ra.params.head_dim = head_dim;
        ra.params.rotary_dim = rotary_dim;
        kernels::rope::apply_neox(ra, c.stream);

        kernels::attn::GqaPackKv pk{};
        pk.format = kv_fmt_;
        pk.k = k.data;
        pk.v = v.data;
        pk.tokens = tokens;
        pk.pos0 = pos_dev != nullptr ? 0 : pos0;
        pk.pos_dev = pos_dev;
        pk.k_cache = kv_k_;
        pk.v_cache = kv_v_;
        pk.aux_cache = kv_aux_;
        pk.shape = kernels::attn::GqaShape{q_heads, kv_heads, head_dim};
        kernels::attn::gqa_pack_kv(pk, c.stream);
    }
}

void MtpDrafter::emit_layer(nn::Ctx& c, nn::Tensor<__nv_bfloat16> h, int pos0, int rope_pos0,
                            const int64_t* pos_dev) const {
    const int hidden = rt_.config().hidden;
    const int q_heads = rt_.config().q_heads;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const int rotary_dim = rt_.config().effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;
    const FullAttnWeights& aw = lw.attn;
    const kernels::attn::GqaShape shape{q_heads, kv_heads, head_dim};

    auto sc = c.scope();
    auto x = c.alloc<__nv_bfloat16>(1, hidden);
    auto post_x = c.alloc<__nv_bfloat16>(1, hidden);

    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h.data, lw.input_norm, 1, hidden, rt_.config().rms_norm_eps,
                                x.data, c.stream);
    }

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    nn::Tensor<__nv_bfloat16> qg{};
    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (aw.has_fused_qkv()) {
        auto qkv = c.alloc<__nv_bfloat16>(1, qg_dim + 2 * kv_dim);
        rt_.run_dense_proj(c, x, aw.qkv, qkv, false);
        qg = {qkv.data, 1, qg_dim};
        k = {qkv.data ? (qkv.data + qg_dim) : nullptr, 1, kv_dim};
        v = {qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr, 1, kv_dim};
    } else {
        qg = c.alloc<__nv_bfloat16>(1, qg_dim);
        k = c.alloc<__nv_bfloat16>(1, kv_dim);
        v = c.alloc<__nv_bfloat16>(1, kv_dim);
        rt_.run_dense_proj(c, x, aw.q, qg, false);
        rt_.run_dense_proj(c, x, aw.k, k, false);
        rt_.run_dense_proj(c, x, aw.v, v, false);
    }

    auto q = c.alloc<__nv_bfloat16>(1, q_heads * head_dim);
    auto attn_out = c.alloc<__nv_bfloat16>(1, q_heads * head_dim);
    auto o_out = c.alloc<__nv_bfloat16>(1, hidden);
    auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_scratch_bytes(1, shape));

    if (!c.is_measuring()) {
        hybrid_ops::q_extract_rmsnorm(qg.data, aw.q_norm, q.data, 1, q_heads, head_dim,
                                      rt_.config().rms_norm_eps, c.stream);
        kernels::norm::rms_norm(k.data, aw.k_norm, kv_heads, head_dim, rt_.config().rms_norm_eps,
                                k.data, c.stream);

        kernels::rope::Args ra{};
        ra.q = q.data;
        ra.k = k.data;
        ra.tokens = 1;
        ra.q_heads = q_heads;
        ra.kv_heads = kv_heads;
        ra.pos_offset = pos_dev != nullptr ? 0 : rope_pos0;
        ra.positions = pos_dev != nullptr ? (pos_dev + 1) : nullptr;
        ra.pos_stride = 0;
        ra.params.theta = rt_.config().rope_theta;
        ra.params.head_dim = head_dim;
        ra.params.rotary_dim = rotary_dim;
        kernels::rope::apply_neox(ra, c.stream);

        kernels::attn::GqaPackKv pk{};
        pk.format = kv_fmt_;
        pk.k = k.data;
        pk.v = v.data;
        pk.tokens = 1;
        pk.pos0 = pos_dev != nullptr ? 0 : pos0;
        pk.pos_dev = pos_dev;
        pk.k_cache = kv_k_;
        pk.v_cache = kv_v_;
        pk.aux_cache = kv_aux_;
        pk.shape = shape;
        kernels::attn::gqa_pack_kv(pk, c.stream);

        kernels::attn::GqaDecode dec{};
        dec.q = q.data;
        dec.gate = qg.data + head_dim;
        dec.gate_head_stride = 2 * head_dim;
        dec.gate_row_stride = qg_dim;
        dec.m = 1;
        dec.format = kv_fmt_;
        dec.k_cache = kv_k_;
        dec.v_cache = kv_v_;
        dec.aux_cache = kv_aux_;
        dec.pos0 = pos_dev != nullptr ? 0 : pos0;
        dec.pos_dev = pos_dev;
        dec.max_ctx_tokens = max_ctx_tokens_;
        dec.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        dec.scratch = dec_ws.data;
        dec.scratch_bytes = dec_ws.bytes;
        dec.out = attn_out.data;
        dec.shape = shape;
        dec.sms = rt_.facts().sms;
        kernels::attn::gqa_decode(dec, c.stream);
    }

    rt_.run_dense_proj(c, attn_out, aw.o, o_out, false);
    if (!c.is_measuring()) {
        hybrid_ops::hc_post_combine(h.data, nullptr, o_out.data, nullptr, nullptr, nullptr,
                                    lw.post_norm, post_x.data, 1, hidden, 1,
                                    rt_.config().rms_norm_eps, c.stream);
    }

    bool next_q8 = false;
    rt_.run_moe_block(c, lw.moe, post_x, h, nullptr, {}, false, nullptr, false, next_q8, nullptr);
}

void MtpDrafter::emit_head(nn::Ctx& c, int step_idx, nn::Tensor<const __nv_bfloat16> final_h,
                           int draft_vocab, bool stochastic) const {
    const int hidden = rt_.config().hidden;
    const int vocab = rt_.config().vocab_size;
    const int valid_v = std::clamp(draft_vocab, 1, vocab);
    const weights::Dense& hw = rt_.weights().lm_head;
    int32_t* const out_tok = dev_draft_tokens_ + step_idx;
    const int top_k = stochastic ? std::min(k_mtp_sparse_k, valid_v) : 1;

    auto hsc = c.scope();
    auto stoch_ids = stochastic ? c.alloc<int32_t>(1, top_k) : nn::Tensor<int32_t>{};
    auto stoch_vals = stochastic ? c.alloc<float>(1, top_k) : nn::Tensor<float>{};
    int32_t* const cand_ids = stochastic ? stoch_ids.data : out_tok;
    float* const cand_vals = stochastic ? stoch_vals.data : nullptr;

    auto emit_commit = [&] {
        if (c.is_measuring() || !stochastic) return;
        const std::size_t off =
            static_cast<std::size_t>(step_idx) * static_cast<std::size_t>(k_mtp_sparse_k);
        kernels::head::sample_sparse_topk(
            cand_ids, cand_vals, top_k, &dev_step_stage_->temperature, &dev_step_stage_->top_k,
            &dev_step_stage_->top_p, &dev_step_stage_->seed, step_idx, out_tok,
            dev_sparse_ids_ + off, dev_sparse_probs_ + off, c.stream, nullptr);
    };

    const auto& pu = rt_.runtime_state().pruned_unembed;
    if (pu.ready && hw.row_map == nullptr && (!stochastic || top_k <= k_graph_top_k)) {
        if (!c.is_measuring()) {
            if (!stochastic) {
                kernels::head::pruned::argmax(final_h.data, 1, pu.weights, pu.index, cand_ids,
                                              pu.ws, c.stream, nullptr, 0.0f);
            } else {
                kernels::head::pruned::topk(final_h.data, 1, top_k, pu.weights, pu.index, cand_ids,
                                            cand_vals, pu.ws, c.stream, nullptr, false);
                emit_commit();
            }
        }
        return;
    }

    if (kernels::dense::supports_gemv_topk(hw, 1, top_k)) {
        const int n_blocks = kernels::dense::gemv_topk_blocks(valid_v);
        auto stage_vals = c.alloc<float>(1, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(1, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(1, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::dense::gemv_topk(final_h.data, 1, hidden, hw, valid_v, top_k, stage_vals.data,
                                      stage_ids.data, rt_.facts(), rt_.paths(), c.stream);
            dflash2::kernels::topk_merge(stage_vals.data, stage_ids.data, 1, n_blocks, top_k, 1.0f,
                                         0.0f, cand_ids, cand_vals ? cand_vals : out_val.data,
                                         c.stream, hw.row_map);
            emit_commit();
        }
        return;
    }
    if (dflash2::kernels::supports_q6k_lm_head_topk(hw, 1, top_k)) {
        const int n_blocks = dflash2::q6k_topk_blocks(valid_v);
        const int n_q8_blocks = hidden >> 5;
        auto q8_qs = c.alloc<int32_t>(1, n_q8_blocks * 8);
        auto q8_d = c.alloc<float>(1, n_q8_blocks);
        auto stage_vals = c.alloc<float>(1, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(1, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(1, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            dflash2::kernels::q6k_lm_head_topk(final_h.data, 1, hidden, hw, valid_v, top_k,
                                               q8_qs.data, q8_d.data, stage_vals.data,
                                               stage_ids.data, c.stream);
            dflash2::kernels::topk_merge(stage_vals.data, stage_ids.data, 1, n_blocks, top_k, 1.0f,
                                         0.0f, cand_ids, cand_vals ? cand_vals : out_val.data,
                                         c.stream, hw.row_map);
            emit_commit();
        }
        return;
    }

    weights::Dense pruned_w = hw;
    if (pruned_w.row_map == nullptr) pruned_w.rows = valid_v;
    const int stride = static_cast<int>(math::align_up(static_cast<std::size_t>(pruned_w.rows), 4u));
    auto step_logits = c.alloc<float>(1, stride);
    nn::LmHead head{pruned_w, &rt_.facts(), &rt_.paths()};
    head.forward(c, final_h, {step_logits.data, 1, pruned_w.rows});
    auto stage_vals = c.alloc<float>(1, dflash2::k_topk_chunks * top_k);
    auto stage_ids = c.alloc<int32_t>(1, dflash2::k_topk_chunks * top_k);
    auto out_val = (cand_vals == nullptr) ? c.alloc<float>(1, 1) : nn::Tensor<float>{};
    if (!c.is_measuring()) {
        dflash2::kernels::topk_candidates(step_logits.data, 1, pruned_w.rows, stride, top_k, 1.0f,
                                          0.0f, stage_vals.data, stage_ids.data, cand_ids,
                                          cand_vals ? cand_vals : out_val.data, c.stream,
                                          pruned_w.row_map);
        emit_commit();
    }
}

void MtpDrafter::emit_chain(nn::Ctx& c, int steps, nn::Tensor<const __nv_bfloat16> first_h_in,
                            int draft_vocab, bool stochastic) const {
    const int hidden = rt_.config().hidden;
    for (int j = 0; j < steps; ++j) {
        auto step_sc = c.scope();
        const int32_t* tok_ptr =
            (j == 0) ? &dev_step_stage_->anchor_tok : (dev_draft_tokens_ + (j - 1));
        const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
        const nn::Tensor<const __nv_bfloat16> h_in =
            (j == 0) ? first_h_in : nn::Tensor<const __nv_bfloat16>{dev_h_cur_, 1, hidden};
        nn::Tensor<__nv_bfloat16> h_cur{dev_h_cur_, 1, hidden};
        emit_input_proj(c, 1, tok_ptr, {}, nullptr, h_in, h_cur);
        emit_layer(c, h_cur, 0, 0, pos_ptr);
        auto final_h = c.alloc<__nv_bfloat16>(1, hidden);
        if (!c.is_measuring()) {
            kernels::norm::rms_norm(h_cur.data, weights_->head_norm, 1, hidden,
                                    rt_.config().rms_norm_eps, final_h.data, c.stream);
        }
        emit_head(c, j, final_h, draft_vocab, stochastic);
    }
}

void MtpDrafter::run_kv_pairs(std::span<const int32_t> tokens, const __nv_bfloat16* h_rows_dev,
                              int abs_pos0, Stream stream) {
    const int total = static_cast<int>(tokens.size());
    if (total <= 0) return;
    const int cell0 = window_.cell_of(abs_pos0);
    SEPPIA_CHECK(cell0 >= 0 && cell0 + total <= max_ctx_tokens_,
                 "qwen35::mtp: KV pairs exceed max_ctx");
    const int hidden = rt_.config().hidden;
    const int rope_delta =
        (active_slot_ >= 0 && active_slot_ < k_max_total_slots)
            ? static_cast<int>(
                  rt_.runtime_state().rope_pos_delta[static_cast<std::size_t>(active_slot_)])
            : 0;
    auto s = static_cast<cudaStream_t>(stream);

    int done = 0;
    while (done < total) {
        const int n = std::min(k_mtp_kv_chunk, total - done);
        if (tok_stage_in_flight_) {
            cuda::sync_stage(tok_stage_done_);
            tok_stage_in_flight_ = false;
        }
        for (int i = 0; i < n; ++i) {
            host_tok_stage_[i] =
                draft::sanitize_token_id(tokens[static_cast<std::size_t>(done + i)],
                                         image_token_id());
        }
        const int32_t* tok_dev = nullptr;
        if (!rt_.weights().embed_on_host) {
            CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                       static_cast<std::size_t>(n) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            tok_stage_done_.record(s);
            tok_stage_in_flight_ = true;
            tok_dev = dev_tok_in_;
        }
        const std::span<const int32_t> stage_span(host_tok_stage_, static_cast<std::size_t>(n));
        const __nv_bfloat16* h_chunk =
            h_rows_dev + static_cast<std::size_t>(done) * static_cast<std::size_t>(hidden);
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_kv_only(c, n, tok_dev, stage_span, {h_chunk, n, hidden}, cell0 + done,
                     abs_pos0 + done + rope_delta, nullptr);
        done += n;
    }
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || taps_bf16_dev == nullptr) return;
    ensure_allocated(std::max({max_ctx_tokens_, rt_.max_ctx_tokens(), 16}));
    observe_tokens(tokens);

    const int skip = window_.reanchor_for_prompt(start_token_pos, n);
    const int hidden = rt_.config().hidden;
    const auto* h_rows = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    auto s = static_cast<cudaStream_t>(stream);

    if (skip == 0 && start_token_pos > 0 && pending_h_pos_ == start_token_pos - 1 &&
        window_.contains(start_token_pos - 1)) {
        const std::array<int32_t, 1> first_tok{tokens[0]};
        run_kv_pairs(first_tok, dev_pending_h_, start_token_pos - 1, stream);
    }

    const int pair_start = skip;
    const int pair_count = n - 1 - pair_start;
    if (pair_count > 0) {
        const int abs_pos0 = start_token_pos + pair_start;
        const int take = std::min(pair_count, window_.remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs(tokens.subspan(static_cast<std::size_t>(pair_start + 1),
                                        static_cast<std::size_t>(take)),
                         h_rows + static_cast<std::size_t>(pair_start) *
                                      static_cast<std::size_t>(hidden),
                         abs_pos0, stream);
        }
    }

    const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        dev_pending_h_,
        h_rows + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(hidden), row_bytes,
        cudaMemcpyDeviceToDevice, s));
    pending_h_pos_ = start_token_pos + n - 1;
}

draft::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{anchor_token};
    observe_tokens(anchor_arr);
    const int abs_pos0 = token_pos - 1;
    if (abs_pos0 < 0 || pending_h_pos_ != abs_pos0) {
        return make_greedy_proposal(dev_draft_tokens_, 0);
    }
    if (!window_.contains(abs_pos0)) window_.reanchor_at(abs_pos0);

    const int steps = std::min(max_steps_, window_.remaining_from(abs_pos0));
    if (steps <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);

    const int hidden = rt_.config().hidden;
    const int draft_vocab = active_draft_vocab();
    const bool stochastic = temperature > 0.0f;
    const nn::Tensor<const __nv_bfloat16> pending_h{dev_pending_h_, 1, hidden};
    auto s = static_cast<cudaStream_t>(stream);

    stage_step_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream);
    if (!rt_.weights().embed_on_host && graphs_enabled_) {
        const MtpGraphKey key{MtpGraphMode::propose_full, 0, steps, draft_vocab, nullptr,
                              stochastic};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_chain(c, steps, pending_h, draft_vocab, stochastic);
        });
        return make_proposal(steps, stochastic, draft_vocab);
    }

    if (!rt_.weights().embed_on_host) {
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_chain(c, steps, pending_h, draft_vocab, stochastic);
        return make_proposal(steps, stochastic, draft_vocab);
    }

    int32_t cur_tok = draft::sanitize_token_id(anchor_token, image_token_id());
    for (int j = 0; j < steps; ++j) {
        stage_single_host_embed(cur_tok, stream);
        const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
        const nn::Tensor<const __nv_bfloat16> h_in =
            (j == 0) ? pending_h : nn::Tensor<const __nv_bfloat16>{dev_h_cur_, 1, hidden};
        nn::Tensor<__nv_bfloat16> h_cur{dev_h_cur_, 1, hidden};
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_input_proj(c, 1, nullptr, {}, dev_embed_stage_, h_in, h_cur);
        emit_layer(c, h_cur, 0, 0, pos_ptr);
        auto final_h = c.alloc<__nv_bfloat16>(1, hidden);
        kernels::norm::rms_norm(h_cur.data, weights_->head_norm, 1, hidden,
                                rt_.config().rms_norm_eps, final_h.data, s);
        emit_head(c, j, final_h, draft_vocab, stochastic);
        if (j + 1 < steps) {
            CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_ + j, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            cur_tok = *host_step_tok_;
        }
    }
    return make_proposal(steps, stochastic, draft_vocab);
}

draft::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens, const int32_t*,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "qwen35::mtp::advance: missing verified tokens or taps");
    observe_tokens(verified_tokens);
    const int accepted = static_cast<int>(verified_tokens.size()) - 1;
    const int abs_pos0 = first_verified_pos - 1;
    const int chain_pos0 = abs_pos0 + accepted;
    int commit_acc = accepted;
    if (chain_pos0 >= 0 && !window_.contains(chain_pos0)) {
        window_.reanchor_at(chain_pos0);
        commit_acc = 0;
    } else if (commit_acc > 0 && !window_.contains(abs_pos0)) {
        commit_acc = 0;
    }
    const int hidden = rt_.config().hidden;
    const auto* h_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const nn::Tensor<const __nv_bfloat16> anchor_h{
        h_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(hidden), 1, hidden};
    const bool stochastic = temperature > 0.0f;
    const int steps = std::min(max_steps_, window_.remaining_from(chain_pos0));
    if (steps <= 0) {
        if (commit_acc > 0) {
            commit_verified_kv(verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                               verified_taps_bf16_dev, abs_pos0, stream);
        }
        return make_greedy_proposal(dev_draft_tokens_, 0);
    }

    const int draft_vocab = active_draft_vocab();
    auto s = static_cast<cudaStream_t>(stream);
    if (!rt_.weights().embed_on_host && graphs_enabled_ && commit_acc <= k_max_decode_m &&
        h_rows == rt_.final_hidden_dev()) {
        stage_step_inputs(verified_tokens[static_cast<std::size_t>(accepted)],
                          verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                          commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, temperature,
                          seed, stream);
        const MtpGraphKey key{MtpGraphMode::advance_full, commit_acc, steps, draft_vocab, h_rows,
                              stochastic};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            if (commit_acc > 0) {
                emit_kv_only(c, commit_acc, dev_step_stage_->kv_toks, {},
                             {h_rows, commit_acc, hidden}, 0, 0, dev_step_stage_->kv_pos);
            }
            emit_chain(c, steps, anchor_h, draft_vocab, stochastic);
        });
        return make_proposal(steps, stochastic, draft_vocab);
    }

    if (commit_acc > 0) {
        const int take = std::min(commit_acc, window_.remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs(verified_tokens.subspan(0, static_cast<std::size_t>(take)), h_rows,
                         abs_pos0, stream);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_pending_h_, anchor_h.data,
                               static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, s));
    pending_h_pos_ = chain_pos0;
    return propose(verified_tokens[static_cast<std::size_t>(accepted)], chain_pos0 + 1, temperature,
                   seed, stream);
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    if (verified_taps_bf16_dev == nullptr) return;
    const int keep_acc = static_cast<int>(accepted_tokens.size());
    const int cell0 = first_accepted_pos - 1;
    const int hidden = rt_.config().hidden;
    const auto* h_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    if (keep_acc > 0) {
        commit_verified_kv(accepted_tokens, verified_taps_bf16_dev, cell0, stream);
    }
    CUDA_CHECK(cudaMemcpyAsync(
        dev_pending_h_,
        h_rows + static_cast<std::size_t>(keep_acc) * static_cast<std::size_t>(hidden),
        static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
        static_cast<cudaStream_t>(stream)));
    pending_h_pos_ = cell0 + keep_acc;
}

void MtpDrafter::commit_pending_kv(int32_t token, int abs_pos, Stream stream) {
    if (abs_pos < 0 || pending_h_pos_ != abs_pos || !window_.contains(abs_pos)) return;
    const std::array<int32_t, 1> arr{token};
    commit_verified_kv(arr, reinterpret_cast<const uint16_t*>(dev_pending_h_), abs_pos, stream);
}

void MtpDrafter::commit_verified_kv(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                                    int abs_pos0, Stream stream) {
    if (tokens.empty() || taps_bf16_dev == nullptr) return;
    observe_tokens(tokens);
    const int rem = window_.remaining_from(abs_pos0);
    if (rem <= 0) return;
    const int n = std::min(static_cast<int>(tokens.size()), rem);
    if (n <= 0) return;
    const std::span<const int32_t> clipped = tokens.subspan(0, static_cast<std::size_t>(n));
    const auto* h_rows = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    if (!rt_.weights().embed_on_host && graphs_enabled_ && n <= k_max_decode_m &&
        (h_rows == rt_.final_hidden_dev() || h_rows == dev_pending_h_)) {
        auto s = static_cast<cudaStream_t>(stream);
        stage_step_inputs(0, clipped, abs_pos0, abs_pos0, 0, 0.0f, 0ULL, stream);
        const MtpGraphKey key{MtpGraphMode::commit_kv, n, 0, 0, h_rows, false};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_kv_only(c, n, dev_step_stage_->kv_toks, {},
                         {h_rows, n, rt_.config().hidden}, 0, 0, dev_step_stage_->kv_pos);
        });
        return;
    }
    run_kv_pairs(clipped, h_rows, abs_pos0, stream);
}

draft::Proposal MtpDrafter::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    const int n = std::min(static_cast<int>(tokens.size()), draft::k_suffix_max_tokens);
    if (n > 0) {
        std::memcpy(host_override_stage_, tokens.data(),
                    static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(dev_override_tokens_, host_override_stage_,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    }
    return make_greedy_proposal(dev_override_tokens_, n);
}

void MtpDrafter::set_sampling(int32_t top_k, float top_p) noexcept {
    sampling_top_k_ = top_k;
    sampling_top_p_ = top_p;
}

void MtpDrafter::save_checkpoint(Stream stream) {
    const std::size_t row_bytes = static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_h_, dev_pending_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    ckpt_h_pos_ = pending_h_pos_;
    ckpt_pos_base_ = window_.pos_base;
    const auto encoded = window_.encode_meta(ckpt_h_pos_);
    ckpt_ctx_meta_.assign(encoded.begin(), encoded.end());
    has_checkpoint_ = true;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    SEPPIA_CHECK(has_checkpoint_, "qwen35::mtp::restore_checkpoint: no saved checkpoint");
    const std::size_t row_bytes = static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_pending_h_, dev_ckpt_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    pending_h_pos_ = ckpt_h_pos_;
    window_.pos_base = ckpt_pos_base_;
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    const std::size_t row_bytes = static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);
    std::vector<ConstDeviceSpan> spans;
    spans.push_back(ConstDeviceSpan{dev_ckpt_h_, row_bytes, 0, 1});
    if (kv_k_ != nullptr && kv_k_bytes_ > 0) spans.push_back({kv_k_, kv_k_bytes_, 0, 1});
    if (kv_v_ != nullptr && kv_v_bytes_ > 0) spans.push_back({kv_v_, kv_v_bytes_, 0, 1});
    if (kv_aux_ != nullptr && kv_aux_bytes_ > 0) spans.push_back({kv_aux_, kv_aux_bytes_, 0, 1});
    return spans;
}

std::vector<DeviceSpan> MtpDrafter::checkpoint_write_spans() {
    const auto rd = checkpoint_read_spans();
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& sp : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(sp.ptr), sp.row_bytes, sp.stride_bytes, sp.rows});
    }
    return out;
}

std::span<const int32_t> MtpDrafter::context_tokens() const noexcept { return ckpt_ctx_meta_; }

bool MtpDrafter::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    return window_.can_adopt_meta(ctx_tokens);
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream) {
    int pos = -1;
    int base = 0;
    if (!window_.decode_meta(ctx_tokens, pos, base)) return false;
    ckpt_h_pos_ = pos;
    ckpt_pos_base_ = base;
    ckpt_ctx_meta_ = {ckpt_h_pos_, ckpt_pos_base_};
    has_checkpoint_ = true;
    return true;
}

draft::SlotCaps MtpDrafter::slot_caps() const noexcept {
    draft::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_mtp_max_neural_slots;
    caps.max_suffix_slots = 0;
    const int eff_ctx = std::min(std::max(1, max_ctx_tokens_), k_mtp_extra_slot_ctx);
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const std::size_t per_k = kernels::attn::gqa_k_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t per_v = kernels::attn::gqa_v_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t per_aux = kernels::attn::gqa_aux_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t h_bytes = static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);
    caps.neural_slot_bytes = math::align_up(per_k, k_align_bytes) +
                             math::align_up(per_v, k_align_bytes) +
                             (per_aux > 0 ? math::align_up(per_aux, k_align_bytes) : 0u) +
                             math::align_up(h_bytes, k_align_bytes);
    return caps;
}

void MtpDrafter::bind_slot_bank(int32_t slot_id) noexcept {
    if (slot_id == active_slot_ || slot_id < 0 || slot_id >= slot_count_ || slot_states_.empty()) {
        return;
    }
    if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slot_states_.size())) {
        auto& prev = slot_states_[static_cast<std::size_t>(active_slot_)];
        prev.window = window_;
        prev.pending_h_pos = pending_h_pos_;
    }
    const auto& next = slot_states_[static_cast<std::size_t>(slot_id)];
    kv_k_ = next.kv_k;
    kv_v_ = next.kv_v;
    kv_aux_ = next.kv_aux;
    dev_pending_h_ = next.pending_h;
    window_ = next.window;
    pending_h_pos_ = next.pending_h_pos;
    active_slot_ = slot_id;
}

void MtpDrafter::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    bind_slot_bank(0);
    extra_slots_arena_ = cuda::Arena{};
    slot_states_.clear();
    slot_count_ = std::clamp(neural_slots, 1, k_mtp_max_neural_slots);
    slots_initialized_ = true;

    slot_states_.resize(static_cast<std::size_t>(slot_count_));
    slot_states_[0] = SlotState{
        .kv_k = kv_k_,
        .kv_v = kv_v_,
        .kv_aux = kv_aux_,
        .pending_h = dev_pending_h_,
        .window = window_,
        .pending_h_pos = pending_h_pos_,
    };
    active_slot_ = 0;
    if (slot_count_ <= 1) return;

    slot_max_ctx_ = std::min(std::max(1, max_ctx_tokens_), k_mtp_extra_slot_ctx);
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const std::size_t per_k = kernels::attn::gqa_k_bytes(kv_fmt_, slot_max_ctx_, kv_heads, head_dim);
    const std::size_t per_v = kernels::attn::gqa_v_bytes(kv_fmt_, slot_max_ctx_, kv_heads, head_dim);
    const std::size_t per_aux =
        kernels::attn::gqa_aux_bytes(kv_fmt_, slot_max_ctx_, kv_heads, head_dim);
    const std::size_t h_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);

    Bump b = Bump::measure();
    std::vector<std::array<std::size_t, 4>> offs(static_cast<std::size_t>(slot_count_ - 1));
    for (int s = 1; s < slot_count_; ++s) {
        offs[static_cast<std::size_t>(s - 1)] = {
            model::bump_offset(b, per_k, k_align_bytes),
            model::bump_offset(b, per_v, k_align_bytes),
            per_aux > 0 ? model::bump_offset(b, per_aux, k_align_bytes) : 0u,
            model::bump_offset(b, h_bytes, k_align_bytes),
        };
    }
    extra_slots_arena_.resize(b.used_bytes(k_align_bytes));
    for (int s = 1; s < slot_count_; ++s) {
        auto& st = slot_states_[static_cast<std::size_t>(s)];
        const auto& o = offs[static_cast<std::size_t>(s - 1)];
        st.kv_k = extra_slots_arena_.at(o[0]);
        st.kv_v = extra_slots_arena_.at(o[1]);
        st.kv_aux = per_aux > 0 ? extra_slots_arena_.at(o[2]) : nullptr;
        st.pending_h = reinterpret_cast<__nv_bfloat16*>(extra_slots_arena_.at(o[3]));
        st.window.max_ctx = slot_max_ctx_;
        st.window.reset();
        st.pending_h_pos = -1;
    }
    CUDA_CHECK(cudaMemsetAsync(extra_slots_arena_.data(), 0, extra_slots_arena_.capacity_bytes(),
                               stream));
}

void MtpDrafter::reset_slot(int32_t slot_id, Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (slot_id == 0) {
        bind_slot_bank(0);
        reset(stream);
        if (!slot_states_.empty()) {
            slot_states_[0].window = window_;
            slot_states_[0].pending_h_pos = pending_h_pos_;
        }
        return;
    }
    auto& st = slot_states_[static_cast<std::size_t>(slot_id)];
    st.window.reset();
    st.pending_h_pos = -1;
    if (active_slot_ == slot_id) {
        window_.reset();
        pending_h_pos_ = -1;
    }
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_token_pos,
                              std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                              Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty() || taps_bf16_dev == nullptr) {
        return;
    }
    const bool prev_graphs = graphs_enabled_;
    bind_slot_bank(slot_id);
    if (slot_id > 0) {
        if (prev_graphs) {
            perf::state().note("mtp_slot_eager",
                               "qwen35::mtp: non-slot-0 observe_slot runs eager outside CUDA graph");
        }
        graphs_enabled_ = false;
    }
    note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    graphs_enabled_ = prev_graphs;
    bind_slot_bank(0);
}

void MtpDrafter::observe_slots(std::span<const draft::ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
    for (const auto& s : slots) {
        if (s.slot_id < 0 || s.slot_id >= slot_count_ || s.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(s.offset_rows);
        const auto accepted_count = static_cast<std::size_t>(s.accepted_tokens);
        if (off + accepted_count > accepted_token_ids.size()) continue;
        const uint16_t* taps_ptr =
            (taps_bf16_dev != nullptr && tap_row_stride_elems > 0)
                ? (taps_bf16_dev + static_cast<int64_t>(s.offset_rows) * tap_row_stride_elems)
                : nullptr;
        const bool prev_graphs = graphs_enabled_;
        bind_slot_bank(s.slot_id);
        if (s.slot_id > 0) {
            if (prev_graphs) {
                perf::state().note(
                    "mtp_slot_eager",
                    "qwen35::mtp: non-slot-0 observe_slots runs eager outside CUDA graph");
            }
            graphs_enabled_ = false;
        }
        finish_round(accepted_token_ids.subspan(off, accepted_count - 1), nullptr, taps_ptr,
                     s.start_pos, stream);
        graphs_enabled_ = prev_graphs;
        bind_slot_bank(0);
    }
}

void MtpDrafter::propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                               std::span<int32_t> out_tokens, std::span<float> out_confs,
                               std::span<int32_t> out_counts, int slot_stride_tokens,
                               Stream stream) {
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (source != draft::Source::neural || slots.empty() || slot_stride_tokens <= 0) return;

    const bool prev_graphs = graphs_enabled_;
    const int32_t prev_top_k = sampling_top_k_;
    const float prev_top_p = sampling_top_p_;
    std::vector<int32_t> tmp_toks(static_cast<std::size_t>(max_steps_), 0);

    for (std::size_t bi = 0; bi < slots.size() && bi < out_counts.size(); ++bi) {
        const auto& req = slots[bi];
        if (req.slot_id < 0 || req.slot_id >= slot_count_ || req.max_draft_tokens <= 0) continue;
        bind_slot_bank(req.slot_id);
        if (pending_h_pos_ != req.token_pos - 1) continue;
        if (req.slot_id > 0 && prev_graphs) {
            perf::state().note("mtp_slot_eager",
                               "qwen35::mtp: non-slot-0 propose_slots runs eager outside CUDA graph");
        }
        graphs_enabled_ = (req.slot_id == 0) ? prev_graphs : false;
        set_sampling(req.top_k, req.top_p);
        const uint64_t seed = req.rng_seed + req.rng_counter;
        const draft::Proposal prop =
            propose(req.anchor_token_id, req.token_pos, req.temperature, seed, stream);

        const int count = prop.host_count >= 0 ? prop.host_count : max_steps_;
        const int take =
            std::clamp(count, 0, std::min({req.max_draft_tokens, max_steps_, slot_stride_tokens}));
        if (take > 0 && prop.tokens_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(tmp_toks.data(), prop.tokens_dev,
                                       static_cast<std::size_t>(take) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            const std::size_t dst_off = bi * static_cast<std::size_t>(slot_stride_tokens);
            for (int j = 0; j < take; ++j) {
                if (dst_off + static_cast<std::size_t>(j) < out_tokens.size()) {
                    out_tokens[dst_off + static_cast<std::size_t>(j)] =
                        tmp_toks[static_cast<std::size_t>(j)];
                }
                if (dst_off + static_cast<std::size_t>(j) < out_confs.size()) {
                    out_confs[dst_off + static_cast<std::size_t>(j)] = 0.75f;
                }
            }
            out_counts[bi] = take;
        }
    }

    set_sampling(prev_top_k, prev_top_p);
    graphs_enabled_ = prev_graphs;
    bind_slot_bank(0);
}

HybridMtpDrafter::HybridMtpDrafter(Qwen35Runtime& rt, const draft::Settings& settings,
                                   int max_ctx_tokens, draft::Kind kind)
    : SuffixHybridMixin("seppia.qwen35.hybrid_mtp.v1", settings, max_ctx_tokens,
                        rt.config().ple_image_token_id > 0 ? rt.config().ple_image_token_id
                                                           : k_image_placeholder_token_id,
                        rt, settings, max_ctx_tokens),
      kind_(kind),
      suffix_max_tokens_(settings.max_tokens_explicit
                             ? std::min(inner_.max_tokens(), draft::k_suffix_max_tokens)
                             : draft::k_suffix_max_tokens) {}

draft::Proposal HybridMtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                          uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{
        draft::sanitize_token_id(anchor_token, placeholder_id_)};
    solo_suffix().append(token_pos, anchor_arr);
    const bool stochastic = temperature > 0.0f;
    const draft::SuffixMatch m = solo_suffix().lookup(suffix_max_tokens_);
    if (is_strong_suffix(m, stochastic)) {
        inner_.commit_pending_kv(anchor_token, token_pos - 1, stream);
        return inner_.override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
    }
    return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
}

draft::Proposal HybridMtpDrafter::advance(std::span<const int32_t> verified_tokens,
                                          const int32_t* verified_tokens_dev,
                                          const uint16_t* verified_taps_bf16_dev,
                                          int first_verified_pos, float temperature, uint64_t seed,
                                          Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(),
                 "qwen35::hybrid_mtp::advance: verified_tokens is empty");
    solo_suffix().append(first_verified_pos, verified_tokens);
    const bool stochastic = temperature > 0.0f;
    const draft::SuffixMatch m = solo_suffix().lookup(suffix_max_tokens_);
    if (is_strong_suffix(m, stochastic)) {
        inner_.commit_verified_kv(verified_tokens, verified_taps_bf16_dev, first_verified_pos - 1,
                                  stream);
        return inner_.override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
    }
    return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                          first_verified_pos, temperature, seed, stream);
}

std::unique_ptr<draft::Drafter> make_mtp_drafter(Qwen35Runtime& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens) {
    if (kind == draft::Kind::hybrid) {
        return std::make_unique<HybridMtpDrafter>(rt, settings, max_ctx_tokens, kind);
    }
    return std::make_unique<MtpDrafter>(rt, settings, max_ctx_tokens);
}

}  // namespace seppia::models::qwen35
