#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "models/common/weight_helpers.h"

#include <algorithm>
#include <cstring>

namespace seppia::models::qwen4 {
namespace {

constexpr int k_mtp_max_neural_slots = 32;
constexpr int k_mtp_extra_slot_ctx = 4096;

}  // namespace

draft::SlotCaps MtpDrafter::slot_caps() const noexcept {
    draft::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_mtp_max_neural_slots;
    caps.max_suffix_slots = 0;
    const int eff_ctx = std::min(std::max(1, max_ctx_tokens_), k_mtp_extra_slot_ctx);
    const std::size_t kv_elem = (kv_fmt_ == kv::Format::fp8) ? sizeof(uint8_t) : sizeof(uint16_t);
    const std::size_t per_kv =
        static_cast<std::size_t>(eff_ctx) * static_cast<std::size_t>(rt_.model_.kv_heads) *
        static_cast<std::size_t>(rt_.model_.head_dim) * kv_elem;
    const std::size_t hc_bytes = static_cast<std::size_t>(hc_dim()) * sizeof(__nv_bfloat16);
    caps.neural_slot_bytes = math::align_up(per_kv, model::k_align_bytes) * 2u +
                             math::align_up(hc_bytes, model::k_align_bytes);
    return caps;
}

void MtpDrafter::bind_slot_bank(int32_t slot_id) noexcept {
    if (slot_id == active_slot_ || slot_id < 0 || slot_id >= slot_count_ || slot_states_.empty()) {
        return;
    }
    if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slot_states_.size())) {
        auto& prev = slot_states_[static_cast<std::size_t>(active_slot_)];
        prev.window = window_;
        prev.pending_hc_pos = pending_hc_pos_;
    }
    const auto& next = slot_states_[static_cast<std::size_t>(slot_id)];
    kv_k_ = next.kv_k;
    kv_v_ = next.kv_v;
    dev_pending_hc_ = next.pending_hc;
    window_ = next.window;
    pending_hc_pos_ = next.pending_hc_pos;
    active_slot_ = slot_id;
}

void MtpDrafter::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    bind_slot_bank(0);
    extra_slots_arena_ = cuda::Arena{};
    slot_states_.clear();
    const int target = std::clamp(neural_slots, 1, k_mtp_max_neural_slots);
    slot_count_ = target;
    slots_initialized_ = true;

    slot_states_.resize(static_cast<std::size_t>(slot_count_));
    slot_states_[0] = SlotState{
        .kv_k = kv_k_,
        .kv_v = kv_v_,
        .pending_hc = dev_pending_hc_,
        .window = window_,
        .pending_hc_pos = pending_hc_pos_,
    };
    active_slot_ = 0;
    if (slot_count_ <= 1) return;

    slot_max_ctx_ = std::min(std::max(1, max_ctx_tokens_), k_mtp_extra_slot_ctx);
    const std::size_t kv_elem = (kv_fmt_ == kv::Format::fp8) ? sizeof(uint8_t) : sizeof(uint16_t);
    const std::size_t per_kv =
        static_cast<std::size_t>(slot_max_ctx_) * static_cast<std::size_t>(rt_.model_.kv_heads) *
        static_cast<std::size_t>(rt_.model_.head_dim) * kv_elem;
    const std::size_t hc_bytes = static_cast<std::size_t>(hc_dim()) * sizeof(__nv_bfloat16);

    Bump b = Bump::measure();
    std::vector<std::array<std::size_t, 3>> offs(static_cast<std::size_t>(slot_count_ - 1));
    for (int s = 1; s < slot_count_; ++s) {
        offs[static_cast<std::size_t>(s - 1)] = {
            model::bump_offset(b, per_kv, model::k_align_bytes),
            model::bump_offset(b, per_kv, model::k_align_bytes),
            model::bump_offset(b, hc_bytes, model::k_align_bytes),
        };
    }
    extra_slots_arena_.resize(b.used_bytes(model::k_align_bytes));
    for (int s = 1; s < slot_count_; ++s) {
        auto& st = slot_states_[static_cast<std::size_t>(s)];
        const auto& o = offs[static_cast<std::size_t>(s - 1)];
        st.kv_k = extra_slots_arena_.at(o[0]);
        st.kv_v = extra_slots_arena_.at(o[1]);
        st.pending_hc = reinterpret_cast<__nv_bfloat16*>(extra_slots_arena_.at(o[2]));
        st.window.max_ctx = slot_max_ctx_;
        st.window.reset();
        st.pending_hc_pos = -1;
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
            slot_states_[0].pending_hc_pos = pending_hc_pos_;
        }
        return;
    }
    auto& st = slot_states_[static_cast<std::size_t>(slot_id)];
    st.window.reset();
    st.pending_hc_pos = -1;
    if (active_slot_ == slot_id) {
        window_.reset();
        pending_hc_pos_ = -1;
    }
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                              const uint16_t* taps_bf16_dev, Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty()) return;
    if (has_taps() && taps_bf16_dev == nullptr) return;
    const bool prev_graphs = graphs_enabled_;
    bind_slot_bank(slot_id);
    if (slot_id > 0) graphs_enabled_ = false;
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
        const auto cnt = static_cast<std::size_t>(s.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        const uint16_t* taps_ptr =
            (taps_bf16_dev != nullptr && tap_row_stride_elems > 0)
                ? (taps_bf16_dev + static_cast<int64_t>(s.offset_rows) * tap_row_stride_elems)
                : nullptr;
        const bool prev_graphs = graphs_enabled_;
        bind_slot_bank(s.slot_id);
        if (s.slot_id > 0) graphs_enabled_ = false;
        finish_round(accepted_token_ids.subspan(off, cnt), nullptr, taps_ptr, s.start_pos, stream);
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
        if (pending_hc_pos_ != req.token_pos - 1) continue;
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

}  // namespace seppia::models::qwen4
