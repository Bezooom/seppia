#include "models/qwen4/mtp.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/bump.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/weight_helpers.h"
#include "core/os.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/dflash2.h"
#include "models/qwen4/kernels.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr int k_conf_top_k = 8;
constexpr int k_adaptive_mtp_steps = 6;
constexpr float k_default_mtp_tau = 0.65f;
constexpr int k_mtp_suffix_t1_min_len = 8;
constexpr float k_mtp_d1_t1_min_conf = 0.45f;
constexpr std::size_t k_stage_conf_off = math::align_up(sizeof(MtpStepStage), std::size_t{64});
constexpr std::size_t k_host_conf_off = 2048;

bool is_strong_suffix(const draft::SuffixMatch& m, bool stochastic) noexcept {
    return stochastic ? (m.count >= 2 && m.match_len >= k_mtp_suffix_t1_min_len) : m.is_strong();
}

int32_t* conf_ids_dev(MtpStepStage* stage) noexcept {
    return reinterpret_cast<int32_t*>(reinterpret_cast<std::byte*>(stage) + k_stage_conf_off);
}

float* conf_vals_dev(MtpStepStage* stage) noexcept {
    return reinterpret_cast<float*>(reinterpret_cast<std::byte*>(stage) + k_stage_conf_off + 64);
}

float* conf_vals_host(int32_t* host_tok_stage) noexcept {
    return reinterpret_cast<float*>(reinterpret_cast<std::byte*>(host_tok_stage) + k_host_conf_off);
}

float resolve_mtp_tau(const draft::Settings& settings) {
    const bool use_setting =
        settings.min_confidence_explicit || std::fabs(settings.min_confidence - 0.8f) > 1e-6f;
    const float tau =
        use_setting ? settings.min_confidence : env::floating_or("SEPPIA_MTP_TAU", k_default_mtp_tau);
    return std::clamp(tau, 0.0f, 1.0f);
}

float topk_peak_prob(const float* vals, int k) noexcept {
    const float z0 = vals[0];
    float sum = 1.0f;
    for (int i = 1; i < k; ++i) {
        if (vals[i] > -1e30f) sum += std::exp(vals[i] - z0);
    }
    return 1.0f / sum;
}

int resolve_mtp_steps(const draft::Settings& settings, float tau) {
    const int def = (tau > 0.0f) ? k_adaptive_mtp_steps : k_default_mtp_steps;
    const bool use_setting =
        settings.max_tokens_explicit || (settings.max_tokens > 0 && settings.max_tokens < k_max_mtp_steps);
    const int base = use_setting ? settings.max_tokens : def;
    const int steps = settings.max_tokens_explicit ? base : env::integer_or("SEPPIA_MTP_STEPS", base);
    return std::clamp(steps, 1, k_max_mtp_steps);
}

int resolve_mtp_vocab_override(int vocab) {
    const int env_vocab = env::integer_or("SEPPIA_MTP_VOCAB", 0);
    if (env_vocab <= 0) return 0;
    const int lo = std::min(k_mtp_vocab_min, vocab);
    return std::clamp(env_vocab, lo, vocab);
}

std::optional<weights::Dense> try_slice_dense_rows(const weights::Dense& w, int row_off,
                                                   int rows) noexcept {
    if (w.data == nullptr || w.row_map != nullptr || row_off < 0 || rows <= 0 ||
        row_off + rows > w.rows) {
        return std::nullopt;
    }
    std::size_t row_bytes = 0;
    std::size_t scale_row_bytes = 0;
    switch (w.format) {
        case weights::DenseFormat::bf16:
            if (w.scales != nullptr) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols) * sizeof(uint16_t);
            break;
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::int8:
            if (w.scales == nullptr) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols);
            scale_row_bytes = sizeof(float);
            break;
        case weights::DenseFormat::mxfp8:
            if (w.scales == nullptr || (w.cols % 32) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols);
            scale_row_bytes = static_cast<std::size_t>(w.cols / 32);
            break;
        case weights::DenseFormat::q2_k:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 84u;
            break;
        case weights::DenseFormat::q3_k:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 110u;
            break;
        case weights::DenseFormat::q4_k:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 144u;
            break;
        case weights::DenseFormat::q5_k:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 176u;
            break;
        case weights::DenseFormat::q6_k:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 210u;
            break;
        case weights::DenseFormat::iq4_xs:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 136u;
            break;
        case weights::DenseFormat::q8_0:
            if (w.scales != nullptr || (w.cols % 32) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 32) * 34u;
            break;
        default:
            return std::nullopt;
    }
    const auto* base = static_cast<const std::byte*>(w.data);
    const std::size_t byte_off = static_cast<std::size_t>(row_off) * row_bytes;
    if ((reinterpret_cast<std::uintptr_t>(base + byte_off) & 3u) != 0u) return std::nullopt;
    weights::Dense out = w;
    out.data = base + byte_off;
    out.rows = rows;
    out.swizzled_scales = nullptr;
    if (scale_row_bytes > 0) {
        out.scales = static_cast<const std::byte*>(w.scales) +
                     static_cast<std::size_t>(row_off) * scale_row_bytes;
    }
    return out;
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
    if (replay.status == model::GraphReplay::fallback) emit_body();
}

}  // namespace

MtpDrafter::MtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      kv_fmt_(rt.cfg_.facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16),
      tau_(resolve_mtp_tau(settings)),
      max_steps_(resolve_mtp_steps(settings, tau_)),
      vocab_override_(resolve_mtp_vocab_override(rt.model_.vocab_size)),
      graphs_enabled_(rt.graphs_enabled_) {
    slot_states_.resize(1);
    weights_ = load_mtp_weights(rt_.cfg_, rt_.model_, rt_.stream_.get());
    uint64_t fp = math::fnv1a64("seppia.qwen4.mtp.v1");
    fp = math::hash_combine(fp, weights_->hash);
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_steps_));
    fingerprint_hash_ = fp;

    tok_stage_done_ = cuda::Event::create();
    batch_h2d_done_ = cuda::Event::create();
    batch_draft_done_ = cuda::Event::create();
    allocate_fixed_buffers();
    if (max_ctx_tokens >= 16 && rt_.state_->max_ctx > 0) {
        allocate_kv_pool(max_ctx_tokens, 1, rt_.stream());
    }
}

MtpDrafter::~MtpDrafter() noexcept {
    drain_batch_in_flight(true);
    if (tok_stage_in_flight_) {
        cuda::drain_teardown(tok_stage_done_);
        tok_stage_in_flight_ = false;
    }
    draft_graphs_.clear();
}

void MtpDrafter::drain_batch_in_flight(bool teardown) noexcept {
    if (batch_h2d_in_flight_) {
        if (batch_h2d_done_) {
            if (teardown) {
                cuda::drain_teardown(batch_h2d_done_);
            } else {
                cuda::sync_stage(batch_h2d_done_);
            }
        }
        batch_h2d_in_flight_ = false;
    }
    if (batch_draft_in_flight_) {
        if (batch_draft_done_) {
            if (teardown) {
                cuda::drain_teardown(batch_draft_done_);
            } else {
                cuda::sync_stage(batch_draft_done_);
            }
        }
        batch_draft_in_flight_ = false;
    }
    batch_pending_slots_ = 0;
}

int MtpDrafter::slot_base_page(int32_t slot_id) const noexcept {
    return (slot_id <= 0) ? 0 : (slot0_pages_ + (slot_id - 1) * extra_slot_pages_);
}

void* MtpDrafter::slot_kv_k(int32_t slot_id) const noexcept {
    if (kv_k_ == nullptr) return nullptr;
    return static_cast<std::byte*>(kv_k_) +
           static_cast<std::size_t>(slot_base_page(slot_id)) *
               static_cast<std::size_t>(kv_k_page_stride_);
}

void* MtpDrafter::slot_kv_v(int32_t slot_id) const noexcept {
    if (kv_v_ == nullptr) return nullptr;
    return static_cast<std::byte*>(kv_v_) +
           static_cast<std::size_t>(slot_base_page(slot_id)) *
               static_cast<std::size_t>(kv_v_page_stride_);
}

void* MtpDrafter::slot_kv_aux(int32_t slot_id) const noexcept {
    if (kv_aux_ == nullptr) return nullptr;
    return static_cast<std::byte*>(kv_aux_) +
           static_cast<std::size_t>(slot_base_page(slot_id)) *
               static_cast<std::size_t>(kv_aux_page_stride_);
}

__nv_bfloat16* MtpDrafter::slot_pending_hc(int32_t slot_id) const noexcept {
    if (dev_slot_pending_hc_ == nullptr) return nullptr;
    return dev_slot_pending_hc_ +
           static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(hc_dim());
}

int MtpDrafter::hc_dim() const noexcept {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    return hc_count * rt_.model_.hidden;
}

int32_t MtpDrafter::image_token_id() const noexcept {
    return rt_.model_.ple_image_token_id > 0 ? rt_.model_.ple_image_token_id : 248056;
}

void MtpDrafter::allocate_fixed_buffers() {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    Bump b = Bump::measure();
    const std::size_t o_hc_cur = model::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hc_dim) *
               sizeof(__nv_bfloat16));
    const std::size_t o_ckpt = model::bump_offset(b, static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16));
    const std::size_t o_emb = model::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hidden) *
               sizeof(__nv_bfloat16));
    const std::size_t o_tok = model::bump_offset(b, static_cast<std::size_t>(k_mtp_kv_chunk) * sizeof(int32_t));
    const std::size_t o_draft_tok =
        model::bump_offset(b, static_cast<std::size_t>(k_max_mtp_steps) * sizeof(int32_t));
    const std::size_t o_override_tok =
        model::bump_offset(b, static_cast<std::size_t>(draft::k_suffix_max_tokens) * sizeof(int32_t));
    const std::size_t sparse_elems =
        static_cast<std::size_t>(k_max_mtp_steps) * static_cast<std::size_t>(k_mtp_sparse_k);
    const std::size_t o_sparse_ids = model::bump_offset(b, sparse_elems * sizeof(int32_t));
    const std::size_t o_sparse_probs = model::bump_offset(b, sparse_elems * sizeof(float));
    const std::size_t o_stage = model::bump_offset(b, k_stage_conf_off + 128);
    const std::size_t o_batch_params = model::bump_offset(b, sizeof(MtpBatchParams));
    const std::size_t o_batch_step_toks =
        model::bump_offset(b, static_cast<std::size_t>(k_mtp_max_batch_slots) * sizeof(int32_t));

    fixed_arena_.resize(b.used_bytes(k_align_bytes));
    dev_hc_cur_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_hc_cur));
    dev_ckpt_hc_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_ckpt));
    dev_embed_stage_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_emb));
    dev_tok_in_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_tok));
    dev_draft_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_draft_tok));
    dev_override_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_override_tok));
    dev_sparse_ids_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_sparse_ids));
    dev_sparse_probs_ = reinterpret_cast<float*>(fixed_arena_.at(o_sparse_probs));
    dev_step_stage_ = reinterpret_cast<MtpStepStage*>(fixed_arena_.at(o_stage));
    batch_params_dev_ = reinterpret_cast<MtpBatchParams*>(fixed_arena_.at(o_batch_params));
    dev_batch_step_toks_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_batch_step_toks));

    constexpr std::size_t k_io_bytes = 5120;
    constexpr std::size_t k_sparse_ids_off = 2560;
    constexpr std::size_t k_sparse_probs_off = 3584;
    static_assert(k_sparse_ids_off + static_cast<std::size_t>(k_max_mtp_steps) * k_mtp_sparse_k *
                                         sizeof(int32_t) <=
                  k_sparse_probs_off);
    static_assert(k_sparse_probs_off + static_cast<std::size_t>(k_max_mtp_steps) * k_mtp_sparse_k *
                                           sizeof(float) <=
                  k_io_bytes);
    auto pinned = cuda::try_pin(k_io_bytes);
    if (!pinned) {
        perf::state().note("unpinned_host", "qwen4::mtp: IO staging buffer fell back to pageable");
    }
    io_pinned_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_io_bytes);
    std::byte* p = io_pinned_.data();
    host_tok_stage_ = reinterpret_cast<int32_t*>(p);
    host_step_stage_ = reinterpret_cast<MtpStepStage*>(p + 1024);
    host_override_stage_ = reinterpret_cast<int32_t*>(p + 1536);
    host_step_tok_ = reinterpret_cast<int32_t*>(p + 1792);
    host_sparse_ids_stage_ = reinterpret_cast<int32_t*>(p + k_sparse_ids_off);
    host_sparse_probs_stage_ = reinterpret_cast<float*>(p + k_sparse_probs_off);

    auto bpinned = cuda::try_pin(sizeof(MtpBatchParams));
    if (!bpinned) {
        perf::state().note("unpinned_host",
                           "qwen4::mtp: batch params buffer fell back to pageable");
    }
    batch_params_pinned_ =
        bpinned ? std::move(*bpinned) : cuda::PinnedHost::unpinned(sizeof(MtpBatchParams));
}

void MtpDrafter::allocate_scratch() {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const int vocab = rt_.model_.vocab_size;

    nn::Ctx m_greedy = nn::Ctx::measure();
    emit_step(m_greedy, 1, 0, nullptr, nullptr, {nullptr, 1, hc_dim}, nullptr, nullptr, nullptr,
              vocab, false);

    nn::Ctx m_stoch = nn::Ctx::measure();
    emit_step(m_stoch, 1, 0, nullptr, nullptr, {nullptr, 1, hc_dim}, nullptr, nullptr, nullptr,
              vocab, true);

    std::size_t bytes =
        std::max({m_greedy.total_bytes(), m_stoch.total_bytes(), std::size_t{4096}});
    const int max_exec = bucket_mtp_batch_slots(std::min(slot_count_, k_mtp_max_batch_slots));
    for (int exec_m : {1, 2, 4, 8, 12, 16}) {
        if (exec_m > max_exec) continue;
        for (bool stoch : {false, true}) {
            nn::Ctx m_b = nn::Ctx::measure();
            emit_batch_propose(m_b, exec_m, 1, vocab, stoch);
            bytes = std::max(bytes, m_b.total_bytes());
        }
    }
    if (slot_count_ > 1) {
        const int obs_slots = std::min(slot_count_, k_mtp_max_batch_slots);
        for (int obs_m : {8, 9, 16, 17, 32, 48, 49, 64}) {
            nn::Ctx m_obs = nn::Ctx::measure();
            auto sc = m_obs.scope();
            auto hc_in = m_obs.alloc<__nv_bfloat16>(obs_m, hc_dim);
            emit_kv_only_slots(m_obs, obs_m, obs_slots, nullptr, hc_in, nullptr, nullptr);
            bytes = std::max(bytes, m_obs.total_bytes());
        }
    }
    for (int kv_m : mtp_kv_scratch_probe_tokens(k_mtp_kv_chunk)) {
        nn::Ctx m_kv = nn::Ctx::measure();
        emit_kv_only_slot(m_kv, 0, kv_m, nullptr, {}, {nullptr, kv_m, hc_dim}, 0, 0, nullptr);
        bytes = std::max(bytes, m_kv.total_bytes());
    }
    scratch_arena_.resize(bytes);
}

void MtpDrafter::allocate_kv_pool(int slot0_ctx, int slot_count, Stream stream) {
    SEPPIA_CHECK(slot0_ctx >= 16, "qwen4::MtpDrafter: ctx_tokens must be >= 16");
    constexpr int k_mtp_extra_slot_ctx = 4096;
    const int capped_ctx =
        math::align_up(std::min(slot0_ctx, k_mtp_max_ctx_tokens), kernels::attn::k_kv_page_tokens);
    const int clamped_slots = std::clamp(slot_count, 1, k_mtp_max_neural_slots);
    const int extra_ctx = math::align_up(std::min(capped_ctx, k_mtp_extra_slot_ctx),
                                         kernels::attn::k_kv_page_tokens);
    if (max_ctx_tokens_ == capped_ctx && slot_count_ == clamped_slots &&
        slot_max_ctx_ == extra_ctx && kv_k_ != nullptr && kv_v_ != nullptr &&
        dev_slot_pending_hc_ != nullptr && dev_slot_block_tables_ != nullptr &&
        (kv_aux_bytes_ == 0 || kv_aux_ != nullptr)) {
        return;
    }

    drain_batch_in_flight(false);
    draft_graphs_.clear(stream);

    max_ctx_tokens_ = capped_ctx;
    slot_count_ = clamped_slots;
    slot_max_ctx_ = extra_ctx;

    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int page_toks = kernels::attn::k_kv_page_tokens;
    slot0_pages_ = max_ctx_tokens_ / page_toks;
    extra_slot_pages_ = slot_max_ctx_ / page_toks;
    max_pages_per_slot_ = std::max(slot0_pages_, extra_slot_pages_);
    const int total_pages = slot0_pages_ + (slot_count_ - 1) * extra_slot_pages_;

    kv_k_page_stride_ = static_cast<int64_t>(
        kernels::attn::gqa_k_bytes(kv_fmt_, page_toks, kv_heads, head_dim));
    kv_v_page_stride_ = static_cast<int64_t>(
        kernels::attn::gqa_v_bytes(kv_fmt_, page_toks, kv_heads, head_dim));
    kv_aux_page_stride_ = static_cast<int64_t>(
        kernels::attn::gqa_aux_bytes(kv_fmt_, page_toks, kv_heads, head_dim));

    kv_k_bytes_ = static_cast<std::size_t>(slot0_pages_) * static_cast<std::size_t>(kv_k_page_stride_);
    kv_v_bytes_ = static_cast<std::size_t>(slot0_pages_) * static_cast<std::size_t>(kv_v_page_stride_);
    kv_aux_bytes_ =
        static_cast<std::size_t>(slot0_pages_) * static_cast<std::size_t>(kv_aux_page_stride_);

    const std::size_t total_k_bytes =
        static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(kv_k_page_stride_);
    const std::size_t total_v_bytes =
        static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(kv_v_page_stride_);
    const std::size_t total_aux_bytes =
        static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(kv_aux_page_stride_);
    const std::size_t pending_bytes = static_cast<std::size_t>(slot_count_) *
                                      static_cast<std::size_t>(hc_dim()) * sizeof(__nv_bfloat16);
    const std::size_t bt_elems =
        static_cast<std::size_t>(slot_count_) * static_cast<std::size_t>(max_pages_per_slot_);
    const std::size_t bt_bytes = bt_elems * sizeof(int32_t);

    Bump b = Bump::measure();
    const std::size_t o_k = model::bump_offset(b, total_k_bytes);
    const std::size_t o_v = model::bump_offset(b, total_v_bytes);
    const std::size_t o_aux = total_aux_bytes > 0 ? model::bump_offset(b, total_aux_bytes) : 0;
    const std::size_t o_pending = model::bump_offset(b, pending_bytes);
    const std::size_t o_bt = model::bump_offset(b, bt_bytes);

    kv_arena_.resize(b.used_bytes(k_align_bytes));
    kv_k_ = kv_arena_.at(o_k);
    kv_v_ = kv_arena_.at(o_v);
    kv_aux_ = total_aux_bytes > 0 ? kv_arena_.at(o_aux) : nullptr;
    dev_slot_pending_hc_ = reinterpret_cast<__nv_bfloat16*>(kv_arena_.at(o_pending));
    dev_pending_hc_ = dev_slot_pending_hc_;
    dev_slot_block_tables_ = reinterpret_cast<int32_t*>(kv_arena_.at(o_bt));

    CUDA_CHECK(cudaMemsetAsync(kv_arena_.data(), 0, kv_arena_.capacity_bytes(),
                               static_cast<cudaStream_t>(stream)));
    std::vector<int32_t> host_bt(bt_elems, -1);
    for (int s = 0; s < slot_count_; ++s) {
        const int base = slot_base_page(s);
        const int pages = (s == 0) ? slot0_pages_ : extra_slot_pages_;
        for (int p = 0; p < pages; ++p) {
            host_bt[static_cast<std::size_t>(s) * static_cast<std::size_t>(max_pages_per_slot_) +
                    static_cast<std::size_t>(p)] = base + p;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_block_tables_, host_bt.data(), bt_bytes,
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    cuda::sync_setup(stream);

    slot_states_.assign(static_cast<std::size_t>(slot_count_), SlotState{});
    slot_states_[0].window.max_ctx = max_ctx_tokens_;
    slot_states_[0].window.reset();
    slot_states_[0].pending_hc_pos = -1;
    for (int s = 1; s < slot_count_; ++s) {
        slot_states_[static_cast<std::size_t>(s)].window.max_ctx = slot_max_ctx_;
        slot_states_[static_cast<std::size_t>(s)].window.reset();
        slot_states_[static_cast<std::size_t>(s)].pending_hc_pos = -1;
    }

    allocate_scratch();
    ckpt_hc_pos_ = -1;
    ckpt_pos_base_ = 0;
    has_checkpoint_ = false;
    ckpt_ctx_meta_.clear();
}

void MtpDrafter::resize_ctx(int fitted_ctx_tokens) {
    allocate_kv_pool(fitted_ctx_tokens, slot_count_, rt_.stream());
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
    slot0_window().reset();
    slot0_pending_hc_pos() = -1;
    obs_total_ = 0;
    obs_gt_t0_ = 0;
    obs_gt_t1_ = 0;
    obs_gt_t2_ = 0;
}

void MtpDrafter::observe_tokens(std::span<const int32_t> tokens) noexcept {
    const int vocab = rt_.model_.vocab_size;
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
    const int vocab = rt_.model_.vocab_size;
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
    SEPPIA_CHECK(safe >= 0 && safe < rt_.model_.vocab_size, "qwen4::mtp: token id out of range");
    const std::size_t rb = static_cast<std::size_t>(rt_.model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(rt_.weights_->embed.data);
    CUDA_CHECK(cudaMemcpyAsync(dev_embed_stage_, base + static_cast<std::size_t>(safe) * rb, rb,
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::stage_step_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens,
                                   int kv_pos0, int chain_pos0, int steps, float temperature,
                                   uint64_t seed, Stream stream) {
    const int n_kv = static_cast<int>(kv_tokens.size());
    SEPPIA_CHECK(n_kv >= 0 && n_kv <= k_max_decode_m, "qwen4::mtp: kv_tokens exceeds staging cap");
    SEPPIA_CHECK(steps >= 0 && steps <= k_max_mtp_steps, "qwen4::mtp: steps exceeds staging cap");

    const int64_t rope_delta = rt_.state_->rope_pos_delta;
    for (int i = 0; i < n_kv; ++i) {
        host_step_stage_->kv_toks[i] = draft::sanitize_token_id(kv_tokens[static_cast<std::size_t>(i)], image_token_id());
    }
    host_step_stage_->anchor_tok = draft::sanitize_token_id(anchor_token, image_token_id());
    host_step_stage_->top_k = sampling_top_k_;
    host_step_stage_->temperature = temperature;
    host_step_stage_->top_p = sampling_top_p_;
    host_step_stage_->seed = seed;
    host_step_stage_->kv_pos[0] = static_cast<int64_t>(slot0_window().cell_of(kv_pos0));
    host_step_stage_->kv_pos[1] = static_cast<int64_t>(kv_pos0) + rope_delta;
    for (int j = 0; j < steps; ++j) {
        host_step_stage_->step_pos[j * 2] = static_cast<int64_t>(slot0_window().cell_of(chain_pos0 + j));
        host_step_stage_->step_pos[j * 2 + 1] = static_cast<int64_t>(chain_pos0 + j) + rope_delta;
    }

    CUDA_CHECK(cudaMemcpyAsync(dev_step_stage_, host_step_stage_, sizeof(MtpStepStage),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                                 std::span<const int32_t> host_tokens,
                                 const __nv_bfloat16* host_emb_dev,
                                 nn::Tensor<const __nv_bfloat16> hc_in,
                                 nn::Tensor<__nv_bfloat16> hc_out) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    auto sc = c.scope();
    nn::Tensor<__nv_bfloat16> emb_out{};
    if (host_emb_dev != nullptr) {
        emb_out = {const_cast<__nv_bfloat16*>(host_emb_dev), tokens, hidden};
    } else if (rt_.weights_->embed_on_host) {
        if (c.is_measuring() && host_tokens.empty()) {
            emb_out = c.alloc<__nv_bfloat16>(tokens, hidden);
        } else {
            nn::Embedding emb{};
            emb.table = rt_.weights_->embed;
            emb.paths = &rt_.cfg_.profile.precision.paths;
            emb_out = emb.forward_host(c, host_tokens);
        }
    } else {
        nn::Embedding emb{};
        emb.table = rt_.weights_->embed;
        emb.paths = &rt_.cfg_.profile.precision.paths;
        emb_out = emb(c, tok_dev, tokens);
    }

    auto e_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto h_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(emb_out.data, weights_->enorm, tokens, hidden,
                                rt_.model_.rms_norm_eps, e_norm.data, c.stream);
        kernels_q4::grouped_rms_norm_bf16(hc_in.data, weights_->hnorm, h_norm.data, tokens,
                                          hc_count, hidden, rt_.model_.rms_norm_eps, c.stream);
    }

    if (weights_->has_fused_eh()) {
        auto concat = c.alloc<__nv_bfloat16>(tokens * hc_count, 2 * hidden);
        if (!c.is_measuring()) {
            kernels_q4::mtp_concat_eh_bf16(e_norm.data, h_norm.data, concat.data, tokens, hidden,
                                           hc_count, c.stream);
        }
        rt_.make_linear(weights_->eh_proj)
            .forward(c, concat, {hc_out.data, tokens * hc_count, hidden});
    } else {
        auto e_proj = rt_.make_linear(weights_->fc_embedding)(c, e_norm);
        auto h_proj =
            rt_.make_linear(weights_->fc_hidden)(c, {h_norm.data, tokens * hc_count, hidden});
        if (!c.is_measuring()) {
            kernels_q4::mtp_add_broadcast_bf16(h_proj.data, e_proj.data, hc_out.data, tokens,
                                               hidden, hc_count, c.stream);
        }
    }
}

void MtpDrafter::emit_kv_only_slot(nn::Ctx& c, int32_t slot_id, int tokens, const int32_t* tok_dev,
                                   std::span<const int32_t> host_tokens,
                                   nn::Tensor<const __nv_bfloat16> hc_in, int pos0, int rope_pos0,
                                   const int64_t* pos_dev) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;

    auto sc = c.scope();
    auto hc_state = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    emit_input_proj(c, tokens, tok_dev, host_tokens, nullptr, hc_in, hc_state);

    const int qg_dim = rt_.model_.q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice = (lw.qsa.qkv.data != nullptr)
                              ? try_slice_dense_rows(lw.qsa.qkv, qg_dim, 2 * kv_dim)
                              : std::nullopt;
    const bool want_kv_q8 =
        kv_slice.has_value()
            ? kernels::dense::can_prepare_q8_1(*kv_slice, tokens)
            : (lw.qsa.qkv.data != nullptr
                   ? kernels::dense::can_prepare_q8_1(lw.qsa.qkv, tokens)
                   : (kernels::dense::can_prepare_q8_1(lw.qsa.k, tokens) ||
                      kernels::dense::can_prepare_q8_1(lw.qsa.v, tokens)));

    bool x_q8 = false;
    auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, nullptr, false, want_kv_q8, nullptr, 0,
                            -1, x_q8);

    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (kv_slice.has_value()) {
        auto kv = rt_.run_linear_bf16_prepared(c, *kv_slice, x, x_q8);
        if (tokens == 1) {
            k = {kv.data, 1, kv_dim};
            v = {kv.data ? (kv.data + kv_dim) : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            if (!c.is_measuring()) {
                kernels_q4::split_cols_bf16(kv.data, k.data, v.data, tokens, kv_dim, kv_dim,
                                            c.stream);
            }
        }
    } else if (lw.qsa.qkv.data != nullptr) {
        auto qkv = rt_.run_linear_bf16_prepared(c, lw.qsa.qkv, x, x_q8);
        auto qg_unused = c.alloc<__nv_bfloat16>(tokens, qg_dim);
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        if (!c.is_measuring()) {
            kernels_q4::split_qkv_bf16(qkv.data, qg_unused.data, k.data, v.data, tokens, qg_dim,
                                       kv_dim, kv_dim, c.stream);
        }
    } else {
        k = rt_.run_linear_bf16_prepared(c, lw.qsa.k, x, x_q8);
        v = rt_.run_linear_bf16_prepared(c, lw.qsa.v, x, x_q8);
    }

    if (!c.is_measuring()) {
        kernels::norm::rms_norm(k.data, lw.qsa.k_norm, tokens * kv_heads, head_dim,
                                rt_.model_.rms_norm_eps, k.data, c.stream);

        kernels::rope::Args ra{};
        ra.q = k.data;
        ra.k = nullptr;
        ra.tokens = tokens;
        ra.q_heads = kv_heads;
        ra.kv_heads = 0;
        ra.pos_offset = pos_dev != nullptr ? 0 : rope_pos0;
        ra.positions = pos_dev != nullptr ? (pos_dev + 1) : nullptr;
        ra.pos_stride = 0;
        ra.params.theta = rt_.model_.rope_theta;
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
        pk.k_cache = slot_kv_k(slot_id);
        pk.v_cache = slot_kv_v(slot_id);
        pk.aux_cache = slot_kv_aux(slot_id);
        pk.shape = kernels::attn::GqaShape{
            .q_heads = rt_.model_.q_heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
        };
        kernels::attn::gqa_pack_kv(pk, c.stream);
    }
}

void MtpDrafter::emit_kv_only_slots(nn::Ctx& c, int total_rows, int bucket_slots,
                                    const int32_t* tok_dev, nn::Tensor<const __nv_bfloat16> hc_in,
                                    const kernels::SlotInput* slots_dev,
                                    const int64_t* rope_off_dev) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;

    auto sc = c.scope();
    auto hc_state = c.alloc<__nv_bfloat16>(total_rows, hc_dim);
    emit_input_proj(c, total_rows, tok_dev, {}, nullptr, hc_in, hc_state);

    const int qg_dim = rt_.model_.q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice = (lw.qsa.qkv.data != nullptr)
                              ? try_slice_dense_rows(lw.qsa.qkv, qg_dim, 2 * kv_dim)
                              : std::nullopt;
    const bool want_kv_q8 =
        kv_slice.has_value()
            ? kernels::dense::can_prepare_q8_1(*kv_slice, total_rows)
            : (lw.qsa.qkv.data != nullptr
                   ? kernels::dense::can_prepare_q8_1(lw.qsa.qkv, total_rows)
                   : (kernels::dense::can_prepare_q8_1(lw.qsa.k, total_rows) ||
                      kernels::dense::can_prepare_q8_1(lw.qsa.v, total_rows)));

    bool x_q8 = false;
    auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, nullptr, false, want_kv_q8, nullptr, 0,
                            -1, x_q8);

    const __nv_bfloat16* k_src = nullptr;
    const __nv_bfloat16* v_src = nullptr;
    int k_stride = kv_dim;
    int v_stride = kv_dim;
    if (kv_slice.has_value()) {
        auto kv = rt_.run_linear_bf16_prepared(c, *kv_slice, x, x_q8);
        k_src = kv.data;
        v_src = kv.data ? (kv.data + kv_dim) : nullptr;
        k_stride = v_stride = 2 * kv_dim;
    } else if (lw.qsa.qkv.data != nullptr) {
        auto qkv = rt_.run_linear_bf16_prepared(c, lw.qsa.qkv, x, x_q8);
        k_src = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        k_stride = v_stride = qg_dim + 2 * kv_dim;
    } else {
        auto k = rt_.run_linear_bf16_prepared(c, lw.qsa.k, x, x_q8);
        auto v = rt_.run_linear_bf16_prepared(c, lw.qsa.v, x, x_q8);
        k_src = k.data;
        v_src = v.data;
    }

    if (!c.is_measuring()) {
        const kernels_q4::QsaDirectKvStore kv_store{
            .k_cache = kv_k_,
            .v_cache = kv_v_,
            .aux_cache = kv_aux_,
            .kv_fmt = kv_fmt_,
            .block_tables = dev_slot_block_tables_,
            .max_pages_per_slot = max_pages_per_slot_,
            .k_page_stride_bytes = kv_k_page_stride_,
            .v_page_stride_bytes = kv_v_page_stride_,
            .aux_page_stride_bytes = kv_aux_page_stride_,
        };
        kernels_q4::qsa_qkv_prep_slots_bf16(
            nullptr, 0, k_src, k_stride, v_src, v_stride, nullptr, lw.qsa.k_norm, nullptr, nullptr,
            nullptr, slots_dev, bucket_slots, total_rows, 0, kv_heads, head_dim, rotary_dim,
            rt_.model_.rms_norm_eps, rt_.model_.rope_theta, true, c.stream, &kv_store, nullptr,
            rope_off_dev);
    }
}

void MtpDrafter::emit_head(nn::Ctx& c, int rows, int step_idx,
                           nn::Tensor<const __nv_bfloat16> final_h, int draft_vocab,
                           bool stochastic, bool batched) const {
    const int hidden = rt_.model_.hidden;
    const int vocab = rt_.model_.vocab_size;
    const int valid_v = std::clamp(draft_vocab, 1, vocab);
    const weights::Dense& hw = rt_.weights_->lm_head;
    const int top_k =
        stochastic ? std::min(k_mtp_sparse_k, valid_v)
                   : ((!batched && tau_ > 0.0f && max_steps_ > 1) ? std::min(k_conf_top_k, valid_v)
                                                                  : 1);

    auto hsc = c.scope();
    auto batch_ids = batched ? c.alloc<int32_t>(rows, top_k) : nn::Tensor<int32_t>{};
    auto batch_vals =
        (batched && stochastic) ? c.alloc<float>(rows, top_k) : nn::Tensor<float>{};
    auto stoch_ids = (!batched && stochastic) ? c.alloc<int32_t>(1, top_k) : nn::Tensor<int32_t>{};
    auto stoch_vals = (!batched && stochastic) ? c.alloc<float>(1, top_k) : nn::Tensor<float>{};

    int32_t* const solo_out_tok = dev_draft_tokens_ + step_idx;
    int32_t* const cand_ids =
        batched ? batch_ids.data
                : (stochastic ? stoch_ids.data
                              : ((top_k > 1) ? conf_ids_dev(dev_step_stage_) : solo_out_tok));
    float* const cand_vals =
        batched ? batch_vals.data
                : (stochastic ? stoch_vals.data
                              : ((top_k > 1) ? conf_vals_dev(dev_step_stage_) : nullptr));

    auto emit_commit = [&] {
        if (c.is_measuring()) return;
        if (batched) {
            if (stochastic) {
                kernels_q4::mtp_sample_batch_step_tokens(
                    cand_ids, cand_vals, rows, top_k, batch_params_dev_->in.temperature,
                    batch_params_dev_->in.top_k, batch_params_dev_->in.top_p,
                    batch_params_dev_->in.seed, step_idx, k_max_mtp_steps,
                    batch_params_dev_->out.draft_tokens, c.stream);
            } else {
                kernels_q4::mtp_scatter_draft_step_tokens(cand_ids, rows, k_max_mtp_steps, step_idx,
                                                          batch_params_dev_->out.draft_tokens,
                                                          c.stream);
            }
            return;
        }
        if (stochastic) {
            const std::size_t off =
                static_cast<std::size_t>(step_idx) * static_cast<std::size_t>(k_mtp_sparse_k);
            kernels::head::sample_sparse_topk(
                cand_ids, cand_vals, top_k, &dev_step_stage_->temperature, &dev_step_stage_->top_k,
                &dev_step_stage_->top_p, &dev_step_stage_->seed, step_idx, solo_out_tok,
                dev_sparse_ids_ + off, dev_sparse_probs_ + off, c.stream,
                conf_vals_dev(dev_step_stage_));
        } else if (top_k > 1) {
            CUDA_CHECK(cudaMemcpyAsync(solo_out_tok, cand_ids, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    };

    if (kernels::dense::supports_gemv_topk(hw, rows, top_k)) {
        const int n_blocks = kernels::dense::gemv_topk_blocks(valid_v);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::dense::gemv_topk(final_h.data, rows, hidden, hw, valid_v, top_k,
                                      stage_vals.data, stage_ids.data, rt_.cfg_.facts,
                                      rt_.cfg_.profile.precision.paths, c.stream);
            dflash2::kernels::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k,
                                         1.0f, 0.0f, cand_ids,
                                         cand_vals ? cand_vals : out_val.data, c.stream,
                                         hw.row_map);
            emit_commit();
        }
        return;
    }
    if (dflash2::kernels::supports_q6k_lm_head_topk(hw, rows, top_k)) {
        const int n_blocks = dflash2::q6k_topk_blocks(valid_v);
        const int n_q8_blocks = hidden >> 5;
        auto q8_qs = c.alloc<int32_t>(rows, n_q8_blocks * 8);
        auto q8_d = c.alloc<float>(rows, n_q8_blocks);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            dflash2::kernels::q6k_lm_head_topk(final_h.data, rows, hidden, hw, valid_v, top_k,
                                               q8_qs.data, q8_d.data, stage_vals.data,
                                               stage_ids.data, c.stream);
            dflash2::kernels::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k,
                                         1.0f, 0.0f, cand_ids,
                                         cand_vals ? cand_vals : out_val.data, c.stream,
                                         hw.row_map);
            emit_commit();
        }
        return;
    }

    weights::Dense pruned_w = hw;
    if (pruned_w.row_map == nullptr) pruned_w.rows = valid_v;
    const int stride = static_cast<int>(math::align_up(static_cast<std::size_t>(pruned_w.rows), 4u));
    auto step_logits = c.alloc<float>(rows, stride);
    nn::LmHead head{};
    head.w = pruned_w;
    head.facts = &rt_.cfg_.facts;
    head.paths = &rt_.cfg_.profile.precision.paths;
    head.forward(c, final_h, {step_logits.data, rows, pruned_w.rows});
    if (stochastic || top_k > 1) {
        auto stage_vals = c.alloc<float>(rows, dflash2::k_topk_chunks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, dflash2::k_topk_chunks * top_k);
        if (!c.is_measuring()) {
            dflash2::kernels::topk_candidates(step_logits.data, rows, pruned_w.rows, stride, top_k,
                                              1.0f, 0.0f, stage_vals.data, stage_ids.data, cand_ids,
                                              cand_vals, c.stream, pruned_w.row_map);
            emit_commit();
        }
        return;
    }
    if (!c.is_measuring()) {
        const kernels::head::Workspace hws{rt_.state_->head_scratch,
                                           rt_.state_->head_scratch_bytes,
                                           rt_.state_->head_counters,
                                           rt_.state_->head_counter_bytes};
        nn::Sampler sampler{};
        sampler.argmax(c, {step_logits.data, rows, pruned_w.rows}, cand_ids, stride, hws);
        if (batched) emit_commit();
    }
}

void MtpDrafter::emit_step(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                           const __nv_bfloat16* host_emb_dev, nn::Tensor<const __nv_bfloat16> hc_in,
                           const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                           const int64_t* batch_rope_off_dev, int draft_vocab,
                           bool stochastic) const {
    const bool batched = (batch_slots_dev != nullptr);
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int q_heads = rt_.model_.q_heads;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;

    const kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto sc = c.scope();
    nn::Tensor<__nv_bfloat16> hc_state{dev_hc_cur_, rows, hc_dim};
    emit_input_proj(c, rows, tok_dev, {}, host_emb_dev, hc_in, hc_state);

    auto hc_norm = c.alloc<__nv_bfloat16>(rows, hc_dim);
    bool hc_mlp_q8 = false;
    {
        auto asc = c.scope();
        auto inj_attn = c.alloc<float>(rows, hc_count);
        const bool want_qkv_q8 =
            lw.qsa.qkv.data != nullptr
                ? kernels::dense::can_prepare_q8_1(lw.qsa.qkv, rows)
                : (kernels::dense::can_prepare_q8_1(lw.qsa.q, rows) ||
                   kernels::dense::can_prepare_q8_1(lw.qsa.k, rows) ||
                   kernels::dense::can_prepare_q8_1(lw.qsa.v, rows));
        bool x_q8 = false;
        auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, inj_attn.data, false, want_qkv_q8,
                                nullptr, 0, -1, x_q8);

        const int qg_dim = q_heads * head_dim * 2;
        const int kv_dim = kv_heads * head_dim;
        const __nv_bfloat16* qg_ptr = nullptr;
        const __nv_bfloat16* k_src = nullptr;
        const __nv_bfloat16* v_src = nullptr;
        int qg_stride = qg_dim;
        int k_stride = kv_dim;
        int v_stride = kv_dim;
        nn::Tensor<__nv_bfloat16> k_solo{};
        nn::Tensor<__nv_bfloat16> v_solo{};
        if (lw.qsa.qkv.data != nullptr) {
            auto qkv = rt_.run_linear_bf16_prepared(c, lw.qsa.qkv, x, x_q8);
            qg_ptr = qkv.data;
            k_src = qkv.data ? (qkv.data + qg_dim) : nullptr;
            v_src = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
            qg_stride = (rows == 1) ? qg_dim : (qg_dim + 2 * kv_dim);
            k_stride = v_stride = (rows == 1) ? kv_dim : (qg_dim + 2 * kv_dim);
            if (!batched) {
                k_solo = {const_cast<__nv_bfloat16*>(k_src), 1, kv_dim};
                v_solo = {const_cast<__nv_bfloat16*>(v_src), 1, kv_dim};
            }
        } else {
            const auto qg = rt_.run_linear_bf16_prepared(c, lw.qsa.q, x, x_q8);
            k_solo = rt_.run_linear_bf16_prepared(c, lw.qsa.k, x, x_q8);
            v_solo = rt_.run_linear_bf16_prepared(c, lw.qsa.v, x, x_q8);
            qg_ptr = qg.data;
            k_src = k_solo.data;
            v_src = v_solo.data;
        }

        auto q = c.alloc<__nv_bfloat16>(rows, q_heads * head_dim);
        auto attn_out = c.alloc<__nv_bfloat16>(rows, q_heads * head_dim);
        auto dec_ws = c.alloc_ws(batched
                                     ? kernels::attn::gqa_decode_paged_scratch_bytes(rows, shape)
                                     : kernels::attn::gqa_decode_scratch_bytes(1, shape));

        if (!c.is_measuring()) {
            const __nv_bfloat16* const gate_ptr = qg_ptr + head_dim;
            const int gate_hs = 2 * head_dim;
            const int gate_rs = qg_stride;
            if (!batched) {
                kernels_q4::q_extract_rmsnorm(qg_ptr, lw.qsa.q_norm, q.data, 1, q_heads, head_dim,
                                              rt_.model_.rms_norm_eps, c.stream);
                kernels::norm::rms_norm(k_solo.data, lw.qsa.k_norm, kv_heads, head_dim,
                                        rt_.model_.rms_norm_eps, k_solo.data, c.stream);

                kernels::rope::Args ra{};
                ra.q = q.data;
                ra.k = k_solo.data;
                ra.tokens = 1;
                ra.q_heads = q_heads;
                ra.kv_heads = kv_heads;
                ra.pos_offset = 0;
                ra.positions = solo_pos_dev + 1;
                ra.pos_stride = 0;
                ra.params.theta = rt_.model_.rope_theta;
                ra.params.head_dim = head_dim;
                ra.params.rotary_dim = rotary_dim;
                kernels::rope::apply_neox(ra, c.stream);

                kernels::attn::GqaPackKv pk{};
                pk.format = kv_fmt_;
                pk.k = k_solo.data;
                pk.v = v_solo.data;
                pk.tokens = 1;
                pk.pos0 = 0;
                pk.pos_dev = solo_pos_dev;
                pk.k_cache = kv_k_;
                pk.v_cache = kv_v_;
                pk.aux_cache = kv_aux_;
                pk.shape = shape;
                kernels::attn::gqa_pack_kv(pk, c.stream);

                kernels::attn::GqaDecode dec{};
                dec.q = q.data;
                dec.gate = gate_ptr;
                dec.gate_head_stride = gate_hs;
                dec.gate_row_stride = gate_rs;
                dec.m = 1;
                dec.format = kv_fmt_;
                dec.k_cache = kv_k_;
                dec.v_cache = kv_v_;
                dec.aux_cache = kv_aux_;
                dec.pos0 = 0;
                dec.pos_dev = solo_pos_dev;
                dec.max_ctx_tokens = max_ctx_tokens_;
                dec.selected_blocks = nullptr;
                dec.top_blocks = 0;
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                dec.out = attn_out.data;
                dec.shape = shape;
                kernels::attn::gqa_decode(dec, c.stream);
            } else {
                const kernels_q4::QsaDirectKvStore kv_store{
                    .k_cache = kv_k_,
                    .v_cache = kv_v_,
                    .aux_cache = kv_aux_,
                    .kv_fmt = kv_fmt_,
                    .block_tables = dev_slot_block_tables_,
                    .max_pages_per_slot = max_pages_per_slot_,
                    .k_page_stride_bytes = kv_k_page_stride_,
                    .v_page_stride_bytes = kv_v_page_stride_,
                    .aux_page_stride_bytes = kv_aux_page_stride_,
                };
                kernels_q4::qsa_qkv_prep_slots_bf16(
                    qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, lw.qsa.q_norm,
                    lw.qsa.k_norm, q.data, nullptr, nullptr, batch_slots_dev, rows, rows, q_heads,
                    kv_heads, head_dim, rotary_dim, rt_.model_.rms_norm_eps, rt_.model_.rope_theta,
                    true, c.stream, &kv_store, nullptr, batch_rope_off_dev);

                kernels::attn::GqaDecodePaged dec{};
                dec.q = q.data;
                dec.gate = gate_ptr;
                dec.gate_head_stride = gate_hs;
                dec.gate_row_stride = gate_rs;
                dec.format = kv_fmt_;
                dec.k_cache = kv_k_;
                dec.v_cache = kv_v_;
                dec.aux_cache = kv_aux_;
                dec.k_page_stride_bytes = kv_k_page_stride_;
                dec.v_page_stride_bytes = kv_v_page_stride_;
                dec.aux_page_stride_bytes = kv_aux_page_stride_;
                dec.block_tables = dev_slot_block_tables_;
                dec.max_pages_per_slot = max_pages_per_slot_;
                dec.slots_dev = batch_slots_dev;
                dec.bucket_slots = rows;
                dec.max_rows = rows;
                dec.read_only_verify = false;
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                dec.out = attn_out.data;
                dec.shape = shape;
                dec.sms = rt_.cfg_.facts.sms;
                kernels::attn::gqa_decode_paged(dec, c.stream);
            }
        }

        auto o_out = rt_.make_linear(lw.qsa.o)(c, attn_out);
        const weights::Dense& mlp_down =
            lw.hc_mlp.has_merged_down_inject() ? lw.hc_mlp.down_inject : lw.hc_mlp.down;
        const bool want_mlp_hc_q8 =
            !c.is_measuring() && kernels::dense::can_prepare_q8_1(mlp_down, rows);
        if (!c.is_measuring()) {
            const kernels::dense::Q8Scratch q8 =
                want_mlp_hc_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            hc_mlp_q8 = kernels_q4::hc_post_combine(
                hc_state.data, nullptr, o_out.data, nullptr, nullptr, inj_attn.data, lw.hc_mlp.norm,
                hc_norm.data, rows, hidden, hc_count, rt_.model_.rms_norm_eps, c.stream,
                want_mlp_hc_q8 ? q8.qs : nullptr, want_mlp_hc_q8 ? q8.ds : nullptr);
        }
    }

    bool next_hc_q8 = false;
    {
        auto msc = c.scope();
        auto inj_mlp = c.alloc<float>(rows, hc_count);
        const bool want_mlp_q8 =
            kernels::dense::can_prepare_q8_1(lw.moe.shared_gate, rows) ||
            kernels::dense::can_prepare_q8_1(lw.moe.shared_up, rows) ||
            kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, rows,
                                                     nn::moe_shape(rt_.model_));
        bool x_mlp_q8 = false;
        auto x_mlp = rt_.run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj_mlp.data, hc_mlp_q8,
                                    want_mlp_q8, nullptr, 0, -1, x_mlp_q8);
        const weights::Dense& head_down = weights_->hc_head.has_merged_down_inject()
                                              ? weights_->hc_head.down_inject
                                              : weights_->hc_head.down;
        const bool want_head_hc_q8 = kernels::dense::can_prepare_q8_1(head_down, rows);
        rt_.run_moe_and_combine(c, lw, x_mlp, x_mlp_q8, hc_state, inj_mlp.data,
                                weights_->hc_head.norm, hc_norm, want_head_hc_q8, next_hc_q8,
                                false);
    }

    bool final_q8 = false;
    auto final_h = rt_.run_hc_mix(c, weights_->hc_head, hc_state, hc_norm, nullptr, next_hc_q8,
                                  false, nullptr, 0, -1, final_q8);

    emit_head(c, rows, step_idx, final_h, draft_vocab, stochastic, batched);
}

void MtpDrafter::emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, int draft_vocab,
                                    bool stochastic) const {
    const int hd = hc_dim();
    auto sc = c.scope();
    auto first_hc = c.alloc<__nv_bfloat16>(exec_slots, hd);
    if (!c.is_measuring()) {
        kernels_q4::mtp_gather_slot_hc(dev_slot_pending_hc_, batch_params_dev_->in.pending_hc_slots,
                                       exec_slots, hd, first_hc.data, c.stream);
    }
    for (int j = 0; j < steps; ++j) {
        const int32_t* tok_ptr = nullptr;
        if (j == 0) {
            tok_ptr = batch_params_dev_->in.anchor_tokens;
        } else {
            if (!c.is_measuring()) {
                kernels_q4::mtp_gather_step_tokens(batch_params_dev_->out.draft_tokens, exec_slots,
                                                   k_max_mtp_steps, j - 1, dev_batch_step_toks_,
                                                   c.stream);
            }
            tok_ptr = dev_batch_step_toks_;
        }
        const nn::Tensor<const __nv_bfloat16> hc_in =
            (j == 0) ? nn::Tensor<const __nv_bfloat16>(first_hc)
                     : nn::Tensor<const __nv_bfloat16>{dev_hc_cur_, exec_slots, hd};
        emit_step(c, exec_slots, j, tok_ptr, nullptr, hc_in, nullptr,
                  batch_params_dev_->in.step_slots[j], batch_params_dev_->in.slot_rope_pos_offset,
                  draft_vocab, stochastic);
    }
}

void MtpDrafter::emit_chain(nn::Ctx& c, int start_step, int end_step,
                            nn::Tensor<const __nv_bfloat16> first_hc_in, int draft_vocab,
                            bool stochastic) const {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    for (int j = start_step; j < end_step; ++j) {
        const int32_t* tok_ptr =
            (j == 0) ? &dev_step_stage_->anchor_tok : (dev_draft_tokens_ + (j - 1));
        const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
        const nn::Tensor<const __nv_bfloat16> hc_in =
            (j == start_step) ? first_hc_in
                              : nn::Tensor<const __nv_bfloat16>{dev_hc_cur_, 1, hc_dim};
        emit_step(c, 1, j, tok_ptr, nullptr, hc_in, pos_ptr, nullptr, nullptr, draft_vocab,
                  stochastic);
    }
}

void MtpDrafter::run_kv_pairs_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                   const __nv_bfloat16* hc_rows_dev, int abs_pos0, Stream stream) {
    const int total = static_cast<int>(tokens.size());
    if (total <= 0) return;
    const auto& st = slot_states_[static_cast<std::size_t>(slot_id)];
    const int cell0 = st.window.cell_of(abs_pos0);
    SEPPIA_CHECK(cell0 >= 0 && cell0 + total <= st.window.max_ctx,
                 "qwen4::mtp: KV pairs exceed max_ctx");
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const int rope_delta = (slot_id == 0) ? static_cast<int>(rt_.state_->rope_pos_delta) : 0;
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
                draft::sanitize_token_id(tokens[static_cast<std::size_t>(done + i)], image_token_id());
        }
        const int32_t* tok_dev = nullptr;
        if (!rt_.weights_->embed_on_host) {
            CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                       static_cast<std::size_t>(n) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            tok_stage_done_.record(s);
            tok_stage_in_flight_ = true;
            tok_dev = dev_tok_in_;
        }
        const std::span<const int32_t> stage_span(host_tok_stage_, static_cast<std::size_t>(n));
        const __nv_bfloat16* hc_chunk =
            hc_rows_dev + static_cast<std::size_t>(done) * static_cast<std::size_t>(hc_dim);
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_kv_only_slot(c, slot_id, n, tok_dev, stage_span, {hc_chunk, n, hc_dim}, cell0 + done,
                          abs_pos0 + done + rope_delta, nullptr);
        done += n;
    }
}

void MtpDrafter::note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                  const uint16_t* taps_bf16_dev, int start_token_pos,
                                  Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || taps_bf16_dev == nullptr || slot_id < 0 || slot_id >= slot_count_) return;
    if (kv_k_ == nullptr) {
        allocate_kv_pool(std::max(max_ctx_tokens_, rt_.state_->max_ctx), slot_count_, stream);
    }
    observe_tokens(tokens);

    auto& st = slot_states_[static_cast<std::size_t>(slot_id)];
    const int skip = st.window.reanchor_for_prompt(start_token_pos, n);
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    auto s = static_cast<cudaStream_t>(stream);

    if (skip == 0 && start_token_pos > 0 && st.pending_hc_pos == start_token_pos - 1 &&
        st.window.contains(start_token_pos - 1)) {
        const std::array<int32_t, 1> first_tok{tokens[0]};
        run_kv_pairs_slot(slot_id, first_tok, slot_pending_hc(slot_id), start_token_pos - 1,
                          stream);
    }

    const int pair_start = skip;
    const int pair_count = n - 1 - pair_start;
    if (pair_count > 0) {
        const int abs_pos0 = start_token_pos + pair_start;
        const int take = std::min(pair_count, st.window.remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs_slot(
                slot_id,
                tokens.subspan(static_cast<std::size_t>(pair_start + 1),
                               static_cast<std::size_t>(take)),
                hc_rows + static_cast<std::size_t>(pair_start) * static_cast<std::size_t>(hc_dim),
                abs_pos0, stream);
        }
    }

    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        slot_pending_hc(slot_id),
        hc_rows + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(hc_dim), row_bytes,
        cudaMemcpyDeviceToDevice, s));
    st.pending_hc_pos = start_token_pos + n - 1;
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    note_prompt_slot(0, tokens, taps_bf16_dev, start_token_pos, stream);
}

draft::Proposal MtpDrafter::run_chain(int32_t anchor_token, int abs_pos0,
                                      nn::Tensor<const __nv_bfloat16> first_hc_in,
                                      float temperature, uint64_t seed, Stream stream) {
    const int rem = slot0_window().remaining_from(abs_pos0);
    if (rem <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);
    const int steps = std::min(max_steps_, rem);
    if (steps <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);

    auto s = static_cast<cudaStream_t>(stream);
    const bool stochastic = temperature > 0.0f;
    const int draft_vocab = active_draft_vocab();
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;

    stage_step_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream);

    const float tau = (max_steps_ > 1) ? tau_ : 0.0f;
    float* const h_conf = conf_vals_host(host_tok_stage_);
    const float* const d_conf = conf_vals_dev(dev_step_stage_);
    int produced = 0;
    float cum_prob = 1.0f;

    if (!rt_.weights_->embed_on_host) {
        for (int j = 0; j < steps; ++j) {
            const int32_t* tok_ptr =
                (j == 0) ? &dev_step_stage_->anchor_tok : (dev_draft_tokens_ + (j - 1));
            const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
            const nn::Tensor<const __nv_bfloat16> hc_in =
                (j == 0) ? first_hc_in : nn::Tensor<const __nv_bfloat16>{dev_hc_cur_, 1, hc_dim};
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_step(c, 1, j, tok_ptr, nullptr, hc_in, pos_ptr, nullptr, nullptr, draft_vocab,
                      stochastic);
            ++produced;
            if (tau > 0.0f && j + 1 < steps) {
                CUDA_CHECK(cudaMemcpyAsync(h_conf, d_conf,
                                           static_cast<std::size_t>(k_conf_top_k) * sizeof(float),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                cum_prob *= stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k);
                if (cum_prob < tau) break;
            }
        }
    } else {
        int32_t cur_tok = draft::sanitize_token_id(anchor_token, image_token_id());
        for (int j = 0; j < steps; ++j) {
            stage_single_host_embed(cur_tok, stream);
            const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
            const nn::Tensor<const __nv_bfloat16> hc_in =
                (j == 0) ? first_hc_in : nn::Tensor<const __nv_bfloat16>{dev_hc_cur_, 1, hc_dim};
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_step(c, 1, j, nullptr, dev_embed_stage_, hc_in, pos_ptr, nullptr, nullptr,
                      draft_vocab, stochastic);
            ++produced;
            if (j + 1 < steps) {
                CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_ + j, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                if (tau > 0.0f) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        h_conf, d_conf, static_cast<std::size_t>(k_conf_top_k) * sizeof(float),
                        cudaMemcpyDeviceToHost, s));
                }
                cuda::sync_download(s);
                if (tau > 0.0f) {
                    cum_prob *= stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k);
                    if (cum_prob < tau) break;
                }
                cur_tok = *host_step_tok_;
            }
        }
    }

    return make_proposal(produced, stochastic, draft_vocab);
}

draft::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{anchor_token};
    observe_tokens(anchor_arr);
    const int abs_pos0 = token_pos - 1;
    if (abs_pos0 < 0 || slot0_pending_hc_pos() != abs_pos0) {
        return make_greedy_proposal(dev_draft_tokens_, 0);
    }
    if (!slot0_window().contains(abs_pos0)) {
        slot0_window().reanchor_at(abs_pos0);
    }

    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const nn::Tensor<const __nv_bfloat16> pending_hc{dev_pending_hc_, 1, hc_dim};
    const bool stochastic = temperature > 0.0f;

    if (!rt_.weights_->embed_on_host && graphs_enabled_) {
        const int steps = std::min(max_steps_, slot0_window().remaining_from(abs_pos0));
        if (steps <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);
        const int draft_vocab = active_draft_vocab();
        auto s = static_cast<cudaStream_t>(stream);
        stage_step_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream);
        const bool adaptive = (steps > 1 && tau_ > 0.0f);
        const int init_steps = adaptive ? 1 : steps;
        const MtpGraphKey key{
            adaptive ? MtpGraphMode::propose_d1 : MtpGraphMode::propose_full, 0, init_steps,
            draft_vocab, nullptr, 1, stochastic};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_chain(c, 0, init_steps, pending_hc, draft_vocab, stochastic);
        });
        const int produced =
            adaptive ? run_adaptive_tail(steps, draft_vocab, stochastic, 1.0f, false, stream)
                     : steps;
        return make_proposal(produced, stochastic, draft_vocab);
    }

    return run_chain(anchor_token, abs_pos0, pending_hc, temperature, seed, stream);
}

draft::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens, const int32_t*,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "qwen4::mtp::advance: missing verified tokens or taps");
    observe_tokens(verified_tokens);
    const int accepted = static_cast<int>(verified_tokens.size()) - 1;
    const int abs_pos0 = first_verified_pos - 1;
    const int chain_pos0 = abs_pos0 + accepted;
    int commit_acc = accepted;
    if (chain_pos0 >= 0 && !slot0_window().contains(chain_pos0)) {
        slot0_window().reanchor_at(chain_pos0);
        commit_acc = 0;
    } else if (commit_acc > 0 && !slot0_window().contains(abs_pos0)) {
        commit_acc = 0;
    }
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const nn::Tensor<const __nv_bfloat16> anchor_hc{
        hc_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(hc_dim), 1, hc_dim};
    const bool stochastic = temperature > 0.0f;

    if (!rt_.weights_->embed_on_host && graphs_enabled_ && commit_acc <= k_max_decode_m &&
        hc_rows == rt_.state_->dev_hc_mid) {
        const int steps = std::min(max_steps_, slot0_window().remaining_from(chain_pos0));
        if (steps <= 0) {
            if (commit_acc > 0) {
                commit_verified_kv(verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                                   verified_taps_bf16_dev, abs_pos0, stream);
            }
            return make_greedy_proposal(dev_draft_tokens_, 0);
        }
        const int draft_vocab = active_draft_vocab();
        auto s = static_cast<cudaStream_t>(stream);
        stage_step_inputs(verified_tokens[static_cast<std::size_t>(accepted)],
                          verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                          commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, temperature,
                          seed, stream);
        const bool adaptive = (steps > 1 && tau_ > 0.0f);
        const int init_steps = adaptive ? 1 : steps;
        const MtpGraphKey key{
            adaptive ? MtpGraphMode::advance_d1 : MtpGraphMode::advance_full, commit_acc,
            init_steps, draft_vocab, hc_rows, 1, stochastic};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            if (commit_acc > 0) {
                emit_kv_only_slot(c, 0, commit_acc, dev_step_stage_->kv_toks, {},
                                  {hc_rows, commit_acc, hc_dim}, 0, 0, dev_step_stage_->kv_pos);
            }
            emit_chain(c, 0, init_steps, anchor_hc, draft_vocab, stochastic);
        });
        const int produced =
            adaptive ? run_adaptive_tail(steps, draft_vocab, stochastic, 1.0f, false, stream)
                     : steps;
        return make_proposal(produced, stochastic, draft_vocab);
    }

    if (commit_acc > 0) {
        const int take = std::min(commit_acc, slot0_window().remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)),
                              hc_rows, abs_pos0, stream);
        }
    }
    return run_chain(verified_tokens[static_cast<std::size_t>(accepted)], chain_pos0, anchor_hc,
                     temperature, seed, stream);
}

int MtpDrafter::run_adaptive_tail(int steps, int draft_vocab, bool stochastic, float initial_conf,
                                  bool have_initial_conf, Stream stream) {
    auto s = static_cast<cudaStream_t>(stream);
    float* const h_conf = conf_vals_host(host_tok_stage_);
    const float* const d_conf = conf_vals_dev(dev_step_stage_);
    const nn::Tensor<const __nv_bfloat16> cur_hc{dev_hc_cur_, 1, hc_dim()};
    const std::size_t conf_bytes =
        stochastic ? sizeof(float) : (static_cast<std::size_t>(k_conf_top_k) * sizeof(float));
    int produced = 1;
    float cum_prob = 1.0f;
    for (int j = 1; j < steps; ++j) {
        if (j == 1 && have_initial_conf) {
            cum_prob *= initial_conf;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_conf, d_conf, conf_bytes, cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            cum_prob *= stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k);
        }
        if (cum_prob < tau_) break;
        const MtpGraphKey kj{MtpGraphMode::tail_after_d1, j, 1, draft_vocab, nullptr, 1,
                             stochastic};
        replay_or_emit(draft_graphs_, kj, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_chain(c, j, j + 1, cur_hc, draft_vocab, stochastic);
        });
        ++produced;
    }
    return produced;
}

int32_t MtpDrafter::run_d1_step(int32_t anchor_token, std::span<const int32_t> kv_tokens,
                                int kv_pos0, int chain_pos0, int steps,
                                nn::Tensor<const __nv_bfloat16> first_hc_in,
                                const __nv_bfloat16* kv_hc_rows, MtpGraphMode mode,
                                const void* taps_key, float temperature, uint64_t seed,
                                float* out_conf, Stream stream) {
    const int accepted = static_cast<int>(kv_tokens.size());
    const int draft_vocab = active_draft_vocab();
    const int hd = hc_dim();
    const bool stochastic = temperature > 0.0f;
    auto s = static_cast<cudaStream_t>(stream);

    const bool split_kv = accepted > k_max_decode_m || rt_.weights_->embed_on_host;
    if (split_kv && accepted > 0) {
        run_kv_pairs_slot(0, kv_tokens, kv_hc_rows, kv_pos0, stream);
    }
    const std::span<const int32_t> staged_kv = split_kv ? std::span<const int32_t>{} : kv_tokens;
    const int staged_acc = static_cast<int>(staged_kv.size());
    stage_step_inputs(anchor_token, staged_kv, staged_acc > 0 ? kv_pos0 : chain_pos0, chain_pos0,
                      steps, temperature, seed, stream);
    auto emit_body = [&] {
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        if (staged_acc > 0) {
            emit_kv_only_slot(c, 0, staged_acc, dev_step_stage_->kv_toks, {},
                              {kv_hc_rows, staged_acc, hd}, 0, 0, dev_step_stage_->kv_pos);
        }
        emit_chain(c, 0, 1, first_hc_in, draft_vocab, stochastic);
    };
    const bool stable_taps = (taps_key == nullptr || taps_key == rt_.state_->dev_hc_mid);
    if (!rt_.weights_->embed_on_host && graphs_enabled_ && !split_kv && stable_taps) {
        const MtpGraphKey key{mode, staged_acc, 1, draft_vocab, taps_key, 1, stochastic};
        replay_or_emit(draft_graphs_, key, s, emit_body);
    } else if (!rt_.weights_->embed_on_host) {
        emit_body();
    } else {
        stage_single_host_embed(anchor_token, stream);
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_step(c, 1, 0, nullptr, dev_embed_stage_, first_hc_in, dev_step_stage_->step_pos,
                  nullptr, nullptr, draft_vocab, stochastic);
    }

    CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s));
    float* const h_conf = conf_vals_host(host_tok_stage_);
    const bool want_conf = (out_conf != nullptr) && (stochastic || (tau_ > 0.0f && max_steps_ > 1));
    if (want_conf) {
        const std::size_t conf_bytes =
            stochastic ? sizeof(float) : (static_cast<std::size_t>(k_conf_top_k) * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(h_conf, conf_vals_dev(dev_step_stage_), conf_bytes,
                                   cudaMemcpyDeviceToHost, s));
    }
    cuda::sync_download(s);
    if (out_conf != nullptr) {
        *out_conf = want_conf ? (stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k))
                              : 1.0f;
    }
    last_d1_tok_ = *host_step_tok_;
    return last_d1_tok_;
}

int32_t MtpDrafter::propose_d1(int32_t anchor_token, int token_pos, float temperature,
                               uint64_t seed, float* out_conf, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{anchor_token};
    observe_tokens(anchor_arr);
    const int abs_pos0 = token_pos - 1;
    SEPPIA_CHECK(abs_pos0 >= 0 && slot0_pending_hc_pos() == abs_pos0 &&
                     slot0_window().contains(abs_pos0),
                 "qwen4::mtp::propose_d1: invalid pending state");
    const int steps = std::min(max_steps_, slot0_window().remaining_from(abs_pos0));
    return run_d1_step(anchor_token, {}, abs_pos0, abs_pos0, steps, {dev_pending_hc_, 1, hc_dim()},
                       nullptr, MtpGraphMode::propose_d1, nullptr, temperature, seed, out_conf,
                       stream);
}

int32_t MtpDrafter::advance_d1(std::span<const int32_t> verified_tokens,
                               const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                               float temperature, uint64_t seed, float* out_conf, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "qwen4::mtp::advance_d1: missing verified tokens or taps");
    observe_tokens(verified_tokens);
    const int accepted = static_cast<int>(verified_tokens.size()) - 1;
    const int abs_pos0 = first_verified_pos - 1;
    const int chain_pos0 = abs_pos0 + accepted;
    SEPPIA_CHECK(slot0_window().contains(chain_pos0),
                 "qwen4::mtp::advance_d1: anchor cell out of range");

    const int commit_acc = slot0_window().contains(abs_pos0) ? accepted : 0;
    const int steps = std::min(max_steps_, slot0_window().remaining_from(chain_pos0));
    const int hd = hc_dim();
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const nn::Tensor<const __nv_bfloat16> anchor_hc{
        hc_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(hd), 1, hd};
    return run_d1_step(verified_tokens[static_cast<std::size_t>(accepted)],
                       verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                       commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, anchor_hc,
                       hc_rows, MtpGraphMode::advance_d1, hc_rows, temperature, seed, out_conf,
                       stream);
}

draft::Proposal MtpDrafter::continue_after_d1(int abs_pos0, bool stochastic, float initial_conf,
                                              Stream stream) {
    const int rem = slot0_window().remaining_from(abs_pos0);
    if (rem <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);
    const int steps = std::min(max_steps_, rem);
    if (steps <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);

    const int draft_vocab = active_draft_vocab();
    int produced = 1;
    if (steps > 1) {
        const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * rt_.model_.hidden;
        const nn::Tensor<const __nv_bfloat16> cur_hc{dev_hc_cur_, 1, hc_dim};
        auto s = static_cast<cudaStream_t>(stream);
        if (!rt_.weights_->embed_on_host && graphs_enabled_) {
            if (tau_ > 0.0f) {
                produced = run_adaptive_tail(steps, draft_vocab, stochastic, initial_conf, true,
                                             stream);
            } else {
                const MtpGraphKey key{MtpGraphMode::tail_after_d1, 0, steps, draft_vocab, nullptr,
                                      1, stochastic};
                replay_or_emit(draft_graphs_, key, s, [&] {
                    nn::Ctx c =
                        nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
                    emit_chain(c, 1, steps, cur_hc, draft_vocab, stochastic);
                });
                produced = steps;
            }
        } else if (!rt_.weights_->embed_on_host) {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_chain(c, 1, steps, cur_hc, draft_vocab, stochastic);
            produced = steps;
        } else {
            int32_t cur_tok = last_d1_tok_;
            float cum_prob = initial_conf;
            float* const h_conf = conf_vals_host(host_tok_stage_);
            const float* const d_conf = conf_vals_dev(dev_step_stage_);
            const std::size_t conf_bytes =
                stochastic ? sizeof(float)
                           : (static_cast<std::size_t>(k_conf_top_k) * sizeof(float));
            for (int j = 1; j < steps; ++j) {
                if (tau_ > 0.0f && cum_prob < tau_) break;
                stage_single_host_embed(cur_tok, stream);
                const int64_t* pos_ptr =
                    dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
                nn::Ctx c =
                    nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
                emit_step(c, 1, j, nullptr, dev_embed_stage_, cur_hc, pos_ptr, nullptr, nullptr,
                          draft_vocab, stochastic);
                ++produced;
                if (j + 1 < steps) {
                    CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_ + j,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                    if (tau_ > 0.0f) {
                        CUDA_CHECK(
                            cudaMemcpyAsync(h_conf, d_conf, conf_bytes, cudaMemcpyDeviceToHost, s));
                    }
                    cuda::sync_download(s);
                    if (tau_ > 0.0f) {
                        cum_prob *= stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k);
                    }
                    cur_tok = *host_step_tok_;
                }
            }
        }
    }

    return make_proposal(produced, stochastic, draft_vocab);
}

void MtpDrafter::finish_round_slot(int32_t slot_id, std::span<const int32_t> accepted_tokens,
                                   const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                   Stream stream) {
    if (verified_taps_bf16_dev == nullptr || slot_id < 0 || slot_id >= slot_count_) return;
    const int keep_acc = static_cast<int>(accepted_tokens.size());
    const int cell0 = first_accepted_pos - 1;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);

    if (keep_acc > 0) {
        commit_verified_kv_slot(slot_id, accepted_tokens, verified_taps_bf16_dev, cell0, stream);
    }

    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        slot_pending_hc(slot_id),
        hc_rows + static_cast<std::size_t>(keep_acc) * static_cast<std::size_t>(hc_dim), row_bytes,
        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    slot_states_[static_cast<std::size_t>(slot_id)].pending_hc_pos = cell0 + keep_acc;
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    finish_round_slot(0, accepted_tokens, verified_taps_bf16_dev, first_accepted_pos, stream);
}

void MtpDrafter::commit_pending_kv(int32_t token, int abs_pos, Stream stream) {
    if (abs_pos < 0 || slot0_pending_hc_pos() != abs_pos || !slot0_window().contains(abs_pos)) {
        return;
    }
    const std::array<int32_t, 1> arr{token};
    commit_verified_kv_slot(0, arr, reinterpret_cast<const uint16_t*>(dev_pending_hc_), abs_pos,
                            stream);
}

void MtpDrafter::commit_verified_kv_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                         const uint16_t* taps_bf16_dev, int abs_pos0,
                                         Stream stream) {
    if (tokens.empty() || taps_bf16_dev == nullptr || slot_id < 0 || slot_id >= slot_count_) return;
    observe_tokens(tokens);
    const auto& st = slot_states_[static_cast<std::size_t>(slot_id)];
    const int rem = st.window.remaining_from(abs_pos0);
    if (rem <= 0) return;
    const int n = std::min(static_cast<int>(tokens.size()), rem);
    if (n <= 0) return;
    const std::span<const int32_t> clipped = tokens.subspan(0, static_cast<std::size_t>(n));
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    if (slot_id == 0 && !rt_.weights_->embed_on_host && graphs_enabled_ && n <= k_max_decode_m &&
        (hc_rows == rt_.state_->dev_hc_mid || hc_rows == dev_pending_hc_)) {
        const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * rt_.model_.hidden;
        auto s = static_cast<cudaStream_t>(stream);
        stage_step_inputs(0, clipped, abs_pos0, abs_pos0, 0, 0.0f, 0ULL, stream);
        const MtpGraphKey key{MtpGraphMode::commit_kv, n, 0, 0, hc_rows, 1, false};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_kv_only_slot(c, 0, n, dev_step_stage_->kv_toks, {}, {hc_rows, n, hc_dim}, 0, 0,
                              dev_step_stage_->kv_pos);
        });
        return;
    }
    run_kv_pairs_slot(slot_id, clipped, hc_rows, abs_pos0, stream);
}

void MtpDrafter::commit_verified_kv(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                                    int abs_pos0, Stream stream) {
    commit_verified_kv_slot(0, tokens, taps_bf16_dev, abs_pos0, stream);
}

draft::Proposal MtpDrafter::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    const int n = std::min(static_cast<int>(tokens.size()), draft::k_suffix_max_tokens);
    if (n > 0) {
        std::memcpy(host_override_stage_, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(dev_override_tokens_, host_override_stage_,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    }
    return make_greedy_proposal(dev_override_tokens_, n);
}

draft::Proposal MtpDrafter::append_suffix_slots(int existing_count,
                                                std::span<const int32_t> suffix_tokens,
                                                bool stochastic, Stream stream) {
    const int start = std::clamp(existing_count, 0, k_max_mtp_steps);
    const int add = std::min(static_cast<int>(suffix_tokens.size()), k_max_mtp_steps - start);
    if (add <= 0) return make_proposal(start, stochastic, active_draft_vocab());

    auto s = static_cast<cudaStream_t>(stream);
    std::memcpy(host_override_stage_, suffix_tokens.data(),
                static_cast<std::size_t>(add) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(dev_draft_tokens_ + start, host_override_stage_,
                               static_cast<std::size_t>(add) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    if (stochastic) {
        const std::size_t elems = static_cast<std::size_t>(add) * k_mtp_sparse_k;
        for (int i = 0; i < add; ++i) {
            const std::size_t row = static_cast<std::size_t>(i) * k_mtp_sparse_k;
            host_sparse_ids_stage_[row] = suffix_tokens[static_cast<std::size_t>(i)];
            host_sparse_probs_stage_[row] = 1.0f;
            for (int k = 1; k < k_mtp_sparse_k; ++k) {
                host_sparse_ids_stage_[row + static_cast<std::size_t>(k)] = -1;
                host_sparse_probs_stage_[row + static_cast<std::size_t>(k)] = 0.0f;
            }
        }
        const std::size_t off = static_cast<std::size_t>(start) * k_mtp_sparse_k;
        CUDA_CHECK(cudaMemcpyAsync(dev_sparse_ids_ + off, host_sparse_ids_stage_,
                                   elems * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(dev_sparse_probs_ + off, host_sparse_probs_stage_,
                                   elems * sizeof(float), cudaMemcpyHostToDevice, s));
    }
    return make_proposal(start + add, stochastic, active_draft_vocab());
}

void MtpDrafter::set_sampling(int32_t top_k, float top_p) noexcept {
    sampling_top_k_ = top_k;
    sampling_top_p_ = top_p;
}

void MtpDrafter::save_checkpoint(Stream stream) {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_hc_, dev_pending_hc_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    ckpt_hc_pos_ = slot0_pending_hc_pos();
    ckpt_pos_base_ = slot0_window().pos_base;
    const auto encoded = slot0_window().encode_meta(ckpt_hc_pos_);
    ckpt_ctx_meta_.assign(encoded.begin(), encoded.end());
    has_checkpoint_ = true;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    SEPPIA_CHECK(has_checkpoint_, "qwen4::mtp::restore_checkpoint: no saved checkpoint");
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_pending_hc_, dev_ckpt_hc_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    slot0_pending_hc_pos() = ckpt_hc_pos_;
    slot0_window().pos_base = ckpt_pos_base_;
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const std::size_t row_bytes =
        static_cast<std::size_t>(hc_count * rt_.model_.hidden) * sizeof(__nv_bfloat16);
    std::vector<ConstDeviceSpan> spans;
    spans.push_back(ConstDeviceSpan{dev_ckpt_hc_, row_bytes, 0, 1});
    if (kv_k_ != nullptr && kv_k_bytes_ > 0) {
        spans.push_back(ConstDeviceSpan{kv_k_, kv_k_bytes_, 0, 1});
    }
    if (kv_v_ != nullptr && kv_v_bytes_ > 0) {
        spans.push_back(ConstDeviceSpan{kv_v_, kv_v_bytes_, 0, 1});
    }
    if (kv_aux_ != nullptr && kv_aux_bytes_ > 0) {
        spans.push_back(ConstDeviceSpan{kv_aux_, kv_aux_bytes_, 0, 1});
    }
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
    return slot0_window().can_adopt_meta(ctx_tokens);
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream) {
    int pos = -1;
    int base = 0;
    if (!slot0_window().decode_meta(ctx_tokens, pos, base)) return false;
    ckpt_hc_pos_ = pos;
    ckpt_pos_base_ = base;
    ckpt_ctx_meta_ = {ckpt_hc_pos_, ckpt_pos_base_};
    has_checkpoint_ = true;
    return true;
}

HybridMtpDrafter::HybridMtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings,
                                   int max_ctx_tokens, draft::Kind kind)
    : SuffixHybridMixin("seppia.qwen4.hybrid_mtp.v1", settings, max_ctx_tokens,
                        rt.config().ple_image_token_id > 0 ? rt.config().ple_image_token_id : 248056,
                        rt, settings, max_ctx_tokens),
      kind_(kind),
      suffix_max_tokens_(settings.max_tokens_explicit
                             ? std::min(inner_.max_tokens(), draft::k_suffix_max_tokens)
                             : draft::k_suffix_max_tokens),
      stop_d1_enabled_(env::integer_or("SEPPIA_HYBRID_STOP_D1", 1) != 0) {}

draft::Proposal HybridMtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                          uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{draft::sanitize_token_id(anchor_token, placeholder_id_)};
    solo_suffix().append(token_pos, anchor_arr);
    const bool stochastic = temperature > 0.0f;
    const draft::SuffixMatch m = solo_suffix().lookup(suffix_max_tokens_);
    if (is_strong_suffix(m, stochastic)) {
        inner_.commit_pending_kv(anchor_token, token_pos - 1, stream);
        return inner_.override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
    }
    const int abs_pos0 = token_pos - 1;
    if (stop_d1_enabled_ && m.is_d1_candidate(2) && inner_.has_pending_hc(abs_pos0) &&
        inner_.in_window(abs_pos0)) {
        float conf0 = 1.0f;
        const int32_t d1 =
            inner_.propose_d1(anchor_token, token_pos, temperature, seed, &conf0, stream);
        if (d1 == m.tokens[0] && (!stochastic || conf0 >= k_mtp_d1_t1_min_conf)) {
            if (!stochastic) {
                return inner_.override_proposal(
                    std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
            }
            return inner_.append_suffix_slots(
                1, std::span<const int32_t>(m.tokens + 1, static_cast<std::size_t>(m.count - 1)),
                true, stream);
        }
        return inner_.continue_after_d1(abs_pos0, stochastic, conf0, stream);
    }
    return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
}

draft::Proposal HybridMtpDrafter::advance(std::span<const int32_t> verified_tokens,
                                          const int32_t* verified_tokens_dev,
                                          const uint16_t* verified_taps_bf16_dev,
                                          int first_verified_pos, float temperature, uint64_t seed,
                                          Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "qwen4::hybrid_mtp::advance: verified_tokens is empty");
    solo_suffix().append(first_verified_pos, verified_tokens);
    const bool stochastic = temperature > 0.0f;
    const draft::SuffixMatch m = solo_suffix().lookup(suffix_max_tokens_);
    if (is_strong_suffix(m, stochastic)) {
        inner_.commit_verified_kv(verified_tokens, verified_taps_bf16_dev, first_verified_pos - 1,
                                  stream);
        return inner_.override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
    }
    if (stop_d1_enabled_ && m.is_d1_candidate(2)) {
        const int accepted = static_cast<int>(verified_tokens.size()) - 1;
        const int pos_anchor = first_verified_pos - 1 + accepted;
        if (inner_.in_window(pos_anchor)) {
            float conf0 = 1.0f;
            const int32_t d1 = inner_.advance_d1(verified_tokens, verified_taps_bf16_dev,
                                                 first_verified_pos, temperature, seed, &conf0,
                                                 stream);
            if (d1 == m.tokens[0] && (!stochastic || conf0 >= k_mtp_d1_t1_min_conf)) {
                if (!stochastic) {
                    return inner_.override_proposal(
                        std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)),
                        stream);
                }
                return inner_.append_suffix_slots(
                    1,
                    std::span<const int32_t>(m.tokens + 1, static_cast<std::size_t>(m.count - 1)),
                    true, stream);
            }
            return inner_.continue_after_d1(pos_anchor, stochastic, conf0, stream);
        }
    }
    return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                          first_verified_pos, temperature, seed, stream);
}

std::unique_ptr<draft::Drafter> make_mtp_drafter(Qwen4Runtime& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens) {
    if (kind == draft::Kind::hybrid ||
        (kind == draft::Kind::mtp && env::integer_or("SEPPIA_MTP_SUFFIX", 1) != 0)) {
        return std::make_unique<HybridMtpDrafter>(rt, settings, max_ctx_tokens, kind);
    }
    return std::make_unique<MtpDrafter>(rt, settings, max_ctx_tokens);
}

void resize_mtp_drafter_ctx(draft::Drafter* drafter, int fitted_ctx_tokens) {
    if (drafter == nullptr) return;
    if (auto* mtp = dynamic_cast<MtpDrafter*>(drafter)) {
        mtp->resize_ctx(fitted_ctx_tokens);
    } else if (auto* hyb = dynamic_cast<HybridMtpDrafter*>(drafter)) {
        hyb->resize_ctx(fitted_ctx_tokens);
    }
}

}  // namespace seppia::models::qwen4
