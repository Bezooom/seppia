#include "models/common/dflash2.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <algorithm>
#include <cstring>

namespace seppia::dflash2 {

namespace {

constexpr int k_dflash2_max_neural_slots = 8;

}  // namespace

draft::SlotCaps DFlash2::slot_caps() const noexcept {
    draft::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_dflash2_max_neural_slots;
    caps.max_suffix_slots = 0;
    caps.neural_slot_bytes = kv_ring_bytes_;
    return caps;
}

void DFlash2::bind_slot_bank(int32_t slot_id) noexcept {
    if (slot_id == active_slot_ || slot_id < 0 || slot_id >= slot_count_) return;
    if (active_slot_ >= 0 && active_slot_ < static_cast<int>(slot_lengths_.size())) {
        slot_lengths_[static_cast<std::size_t>(active_slot_)] = length_;
    }
    std::byte* base =
        (slot_id == 0)
            ? kv_ring_base_
            : static_cast<std::byte*>(extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].data());
    const std::size_t layer_kv_bytes =
        kv_ring_bytes_ / (2u * static_cast<std::size_t>(std::max(1, cfg_.num_layers)));
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::size_t off = static_cast<std::size_t>(l) * 2u * layer_kv_bytes;
        layers_[static_cast<std::size_t>(l)].k_ring = reinterpret_cast<__nv_bfloat16*>(base + off);
        layers_[static_cast<std::size_t>(l)].v_ring =
            reinterpret_cast<__nv_bfloat16*>(base + off + layer_kv_bytes);
    }
    length_ = (slot_id < static_cast<int>(slot_lengths_.size()))
                  ? slot_lengths_[static_cast<std::size_t>(slot_id)]
                  : 0;
    active_slot_ = slot_id;
}

void DFlash2::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    last_stream_ = stream;
    bind_slot_bank(0);
    extra_kv_rings_.clear();
    const int target = std::clamp(neural_slots, 1, k_dflash2_max_neural_slots);
    slot_count_ = target;
    slots_initialized_ = true;
    slot_lengths_.assign(static_cast<std::size_t>(slot_count_), 0);
    if (slot_count_ <= 1) return;

    extra_kv_rings_.reserve(static_cast<std::size_t>(slot_count_ - 1));
    for (int s = 1; s < slot_count_; ++s) {
        cuda::DeviceBuffer buf(kv_ring_bytes_);
        buf.zero_async(stream);
        extra_kv_rings_.push_back(std::move(buf));
    }
    const std::size_t slot_stage_b =
        static_cast<std::size_t>(max_tokens_) * (sizeof(int32_t) + sizeof(float)) + sizeof(int32_t);
    batch_prop_stage_ =
        cuda::DeviceBuffer(static_cast<std::size_t>(slot_count_) * slot_stage_b);
}

void DFlash2::reset_slot(int32_t slot_id, Stream stream) {
    last_stream_ = stream;
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (slot_id == 0) {
        bind_slot_bank(0);
        reset(stream);
        if (!slot_lengths_.empty()) slot_lengths_[0] = 0;
        return;
    }
    extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].zero_async(stream);
    if (slot_id < static_cast<int>(slot_lengths_.size())) {
        slot_lengths_[static_cast<std::size_t>(slot_id)] = 0;
    }
    if (active_slot_ == slot_id) length_ = 0;
}

void DFlash2::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                           const uint16_t* taps_bf16_dev, Stream stream) {
    last_stream_ = stream;
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty() || taps_bf16_dev == nullptr) return;
    const bool prev_graphs = use_cuda_graphs_;
    bind_slot_bank(slot_id);
    if (slot_id > 0) use_cuda_graphs_ = false;
    note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    if (slot_id < static_cast<int>(slot_lengths_.size())) {
        slot_lengths_[static_cast<std::size_t>(slot_id)] = length_;
    }
    use_cuda_graphs_ = prev_graphs;
    bind_slot_bank(0);
}

void DFlash2::observe_slots(std::span<const draft::ObserveSlot> slots,
                            std::span<const int32_t> accepted_token_ids,
                            const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                            Stream stream) {
    last_stream_ = stream;
    for (const auto& s : slots) {
        if (s.slot_id < 0 || s.slot_id >= slot_count_ || s.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(s.offset_rows);
        const auto cnt = static_cast<std::size_t>(s.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        const uint16_t* taps_ptr =
            (taps_bf16_dev != nullptr && tap_row_stride_elems > 0)
                ? (taps_bf16_dev + static_cast<int64_t>(s.offset_rows) * tap_row_stride_elems)
                : nullptr;
        observe_slot(s.slot_id, std::max(0, s.start_pos - 1),
                     accepted_token_ids.subspan(off, cnt), taps_ptr, stream);
    }
}

void DFlash2::propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                            std::span<int32_t> out_tokens, std::span<float> out_confs,
                            std::span<int32_t> out_counts, int slot_stride_tokens,
                            Stream stream) {
    last_stream_ = stream;
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (source != draft::Source::neural || slots.empty() || slot_stride_tokens <= 0) return;

    const bool prev_graphs = use_cuda_graphs_;
    const int32_t prev_top_k = sampling_top_k_;
    const float prev_top_p = sampling_top_p_;
    const std::size_t n_slots = std::min(slots.size(), out_counts.size());
    const std::size_t tok_bytes = static_cast<std::size_t>(max_tokens_) * sizeof(int32_t);
    const std::size_t conf_bytes = static_cast<std::size_t>(max_tokens_) * sizeof(float);
    const std::size_t slot_stage_bytes = tok_bytes + conf_bytes + sizeof(int32_t);
    const std::size_t total_stage_bytes = n_slots * slot_stage_bytes;
    const bool can_batch_stage =
        batch_prop_stage_.data() != nullptr && batch_prop_stage_.bytes() >= total_stage_bytes;

    struct SlotMeta {
        bool valid = false;
        int32_t host_count = 0;
        int max_take = 0;
        bool has_tokens = false;
        bool has_confs = false;
    };
    std::vector<SlotMeta> metas(n_slots);
    bool any_device_copy = false;
    auto* stage_dev = static_cast<std::byte*>(batch_prop_stage_.data());

    for (std::size_t bi = 0; bi < n_slots; ++bi) {
        const auto& req = slots[bi];
        if (req.slot_id < 0 || req.slot_id >= slot_count_ || req.max_draft_tokens <= 0) continue;
        bind_slot_bank(req.slot_id);
        use_cuda_graphs_ = (req.slot_id == 0) ? prev_graphs : false;
        set_sampling(req.top_k, req.top_p);
        const uint64_t seed = req.rng_seed + req.rng_counter;
        const float draft_temp = req.has_gumbel_coupling ? 0.0f : req.temperature;
        const draft::Proposal prop =
            propose(req.anchor_token_id, req.token_pos, draft_temp, seed, stream);

        SlotMeta m{};
        m.valid = true;
        m.host_count = prop.host_count;
        m.max_take = std::min({req.max_draft_tokens, max_tokens_, slot_stride_tokens});
        m.has_tokens = (prop.tokens_dev != nullptr);
        m.has_confs = (prop.confidences_dev != nullptr);
        metas[bi] = m;

        if (can_batch_stage) {
            std::byte* dst = stage_dev + bi * slot_stage_bytes;
            if (m.has_tokens && m.max_take > 0) {
                CUDA_CHECK(cudaMemcpyAsync(dst, prop.tokens_dev,
                                           static_cast<std::size_t>(m.max_take) * sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice, stream));
                any_device_copy = true;
            }
            if (m.has_confs && m.max_take > 0) {
                CUDA_CHECK(cudaMemcpyAsync(dst + tok_bytes, prop.confidences_dev,
                                           static_cast<std::size_t>(m.max_take) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                any_device_copy = true;
            }
            if (m.host_count < 0 && prop.count_dev != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(dst + tok_bytes + conf_bytes, prop.count_dev,
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                any_device_copy = true;
            }
        } else {
            int32_t count = m.host_count;
            if (count < 0 && prop.count_dev != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(&count, prop.count_dev, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
            }
            const int take = std::clamp(count, 0, m.max_take);
            if (take > 0 && m.has_tokens) {
                std::vector<int32_t> tmp_toks(static_cast<std::size_t>(take), 0);
                std::vector<float> tmp_confs(static_cast<std::size_t>(take), 0.8f);
                CUDA_CHECK(cudaMemcpyAsync(tmp_toks.data(), prop.tokens_dev,
                                           static_cast<std::size_t>(take) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                if (m.has_confs) {
                    CUDA_CHECK(cudaMemcpyAsync(tmp_confs.data(), prop.confidences_dev,
                                               static_cast<std::size_t>(take) * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream));
                }
                cuda::sync_download(stream);
                const std::size_t dst_off = bi * static_cast<std::size_t>(slot_stride_tokens);
                for (int j = 0; j < take; ++j) {
                    if (dst_off + static_cast<std::size_t>(j) < out_tokens.size()) {
                        out_tokens[dst_off + static_cast<std::size_t>(j)] =
                            tmp_toks[static_cast<std::size_t>(j)];
                    }
                    if (dst_off + static_cast<std::size_t>(j) < out_confs.size()) {
                        out_confs[dst_off + static_cast<std::size_t>(j)] =
                            tmp_confs[static_cast<std::size_t>(j)];
                    }
                }
                out_counts[bi] = take;
            }
        }
    }

    if (can_batch_stage && any_device_copy) {
        std::vector<std::byte> host_stage(total_stage_bytes);
        CUDA_CHECK(cudaMemcpyAsync(host_stage.data(), stage_dev, total_stage_bytes,
                                   cudaMemcpyDeviceToHost, stream));
        cuda::sync_download(stream);
        for (std::size_t bi = 0; bi < n_slots; ++bi) {
            const SlotMeta& m = metas[bi];
            if (!m.valid || !m.has_tokens || m.max_take <= 0) continue;
            const std::byte* src = host_stage.data() + bi * slot_stage_bytes;
            int32_t count = m.host_count;
            if (count < 0) std::memcpy(&count, src + tok_bytes + conf_bytes, sizeof(int32_t));
            const int take = std::clamp(count, 0, m.max_take);
            if (take <= 0) continue;
            const auto* toks = reinterpret_cast<const int32_t*>(src);
            const auto* confs = reinterpret_cast<const float*>(src + tok_bytes);
            const std::size_t dst_off = bi * static_cast<std::size_t>(slot_stride_tokens);
            for (int j = 0; j < take; ++j) {
                if (dst_off + static_cast<std::size_t>(j) < out_tokens.size()) {
                    out_tokens[dst_off + static_cast<std::size_t>(j)] = toks[j];
                }
                if (dst_off + static_cast<std::size_t>(j) < out_confs.size()) {
                    out_confs[dst_off + static_cast<std::size_t>(j)] = m.has_confs ? confs[j] : 0.8f;
                }
            }
            out_counts[bi] = take;
        }
    }

    set_sampling(prev_top_k, prev_top_p);
    use_cuda_graphs_ = prev_graphs;
    bind_slot_bank(0);
}

}  // namespace seppia::dflash2
