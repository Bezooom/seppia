#include "models/qwen4/mtp.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/weight_helpers.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr int k_mtp_extra_slot_ctx = 4096;
constexpr int k_mtp_max_batch_observe_rows = 64;

}  // namespace

draft::SlotCaps MtpDrafter::slot_caps() const noexcept {
    draft::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_mtp_max_neural_slots;
    caps.max_suffix_slots = 0;
    const int eff_ctx = math::align_up(
        std::min(std::max(16, max_ctx_tokens_), k_mtp_extra_slot_ctx),
        kernels::attn::k_kv_page_tokens);
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const std::size_t per_k = kernels::attn::gqa_k_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t per_v = kernels::attn::gqa_v_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t per_aux = kernels::attn::gqa_aux_bytes(kv_fmt_, eff_ctx, kv_heads, head_dim);
    const std::size_t hc_bytes = static_cast<std::size_t>(hc_dim()) * sizeof(__nv_bfloat16);
    caps.neural_slot_bytes = mtp_slot_caps_bytes(per_k, per_v, per_aux, hc_bytes,
                                                 model::k_align_bytes);
    return caps;
}

void MtpDrafter::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    const int target = std::clamp(neural_slots, 1, k_mtp_max_neural_slots);
    slots_initialized_ = true;
    const int base_ctx = std::max({16, max_ctx_tokens_, rt_.state_->max_ctx});
    allocate_kv_pool(base_ctx, target, stream);
}

void MtpDrafter::warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                            std::size_t vram_floor_bytes) {
    (void)verify_row_cap;
    if (!graphs_enabled_ || rt_.weights_->embed_on_host || slot_counts.empty()) return;
    if (kv_k_ == nullptr || dev_slot_pending_hc_ == nullptr || dev_slot_block_tables_ == nullptr) {
        init_slots(slot_count_, 0, stream);
    }

    constexpr std::size_t k_graph_warm_min_free_bytes = std::size_t{256} << 20;
    const std::size_t stop_floor_bytes = std::max(vram_floor_bytes, k_graph_warm_min_free_bytes);
    auto has_warm_headroom = [&]() -> bool {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (free_bytes < stop_floor_bytes) {
            perf::state().note("graph_warm_clamped",
                               "qwen4::mtp: stopped boot slot graph pre-warm at VRAM floor");
            return false;
        }
        return true;
    };

    std::array<int, 8> bucket_list{};
    int bucket_count = 0;
    auto push_bucket = [&](int raw_slots) {
        const int b = bucket_mtp_batch_slots(std::min(raw_slots, k_mtp_max_batch_slots));
        if (b <= 1 || b > slot_count_) return;
        for (int i = 0; i < bucket_count; ++i) {
            if (bucket_list[static_cast<std::size_t>(i)] == b) return;
        }
        if (bucket_count < static_cast<int>(bucket_list.size())) {
            bucket_list[static_cast<std::size_t>(bucket_count++)] = b;
        }
    };
    for (int base_b : {2, 4, 8}) {
        if (base_b <= slot_count_) push_bucket(base_b);
    }
    for (int s : slot_counts) {
        if (s > 1 && s <= slot_count_) push_bucket(s);
    }
    if (bucket_count == 0) return;

    const int steps = std::clamp(max_steps_, 1, k_max_mtp_steps);
    const int draft_vocab = active_draft_vocab();
    auto* host_params = reinterpret_cast<MtpBatchParams*>(batch_params_pinned_.data());
    auto s = static_cast<cudaStream_t>(stream);
    bool warmed_any = false;

    for (int bi = 0; bi < bucket_count; ++bi) {
        const int exec_slots = bucket_list[static_cast<std::size_t>(bi)];
        const MtpGraphKey key{MtpGraphMode::batch_propose, 0, steps, draft_vocab, nullptr,
                              exec_slots, false};
        if (draft_graphs_.contains(key)) continue;
        if (!has_warm_headroom()) break;

        drain_batch_in_flight(false);
        MtpBatchDeviceInputs& hin = host_params->in;
        hin = {};
        hin.active_slots = exec_slots;
        hin.exec_slots = exec_slots;
        hin.steps = steps;
        for (int b = 0; b < exec_slots; ++b) {
            hin.anchor_tokens[b] = 0;
            hin.pending_hc_slots[b] = b;
            hin.slot_rope_pos_offset[b] = 0;
            hin.top_k[b] = 0;
            hin.temperature[b] = 0.0f;
            hin.top_p[b] = 1.0f;
            hin.seed[b] = 0;
            for (int j = 0; j < steps; ++j) {
                hin.step_slots[j][b] = kernels::SlotInput{
                    .slot_id = b, .seq_tokens = j, .draft_tokens = 0, .offset_rows = b};
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_params->in,
                                   sizeof(MtpBatchDeviceInputs), cudaMemcpyHostToDevice, s));
        auto run_pass = [&]() {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_batch_propose(c, exec_slots, steps, draft_vocab, false);
        };
        run_pass();
        cuda::sync_setup(stream);
        const auto replay = model::capture_only(draft_graphs_, key, s, run_pass);
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("mtp_batch_graph_fallback",
                               replay.error ? replay.error : "warm_capture_fallback");
        }
        warmed_any = true;
    }

    if (warmed_any) {
        CUDA_CHECK(cudaMemsetAsync(batch_params_dev_, 0, sizeof(MtpBatchParams), s));
        cuda::sync_setup(stream);
    }
}

void MtpDrafter::reset_slot(int32_t slot_id, Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_) return;
    drain_batch_in_flight(false);
    if (slot_id == 0) {
        reset(stream);
        return;
    }
    auto& st = slot_states_[static_cast<std::size_t>(slot_id)];
    st.window.reset();
    st.pending_hc_pos = -1;
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                              const uint16_t* taps_bf16_dev, Stream stream) {
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty()) return;
    if (has_taps() && taps_bf16_dev == nullptr) return;
    note_prompt_slot(slot_id, tokens, taps_bf16_dev, start_token_pos, stream);
}

void MtpDrafter::observe_slots(std::span<const draft::ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
    if (slots.empty() || taps_bf16_dev == nullptr) return;
    const int hd = hc_dim();

    int valid_slots = 0;
    int total_rows = 0;
    bool can_batch = !rt_.weights_->embed_on_host && (tap_row_stride_elems == hd) &&
                     (kv_k_ != nullptr) && (dev_slot_block_tables_ != nullptr);
    for (const auto& sl : slots) {
        if (sl.slot_id < 0 || sl.slot_id >= slot_count_ || sl.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(sl.offset_rows);
        const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        ++valid_slots;
        const int keep_acc = sl.accepted_tokens - 1;
        total_rows += keep_acc;
        const auto& st = slot_states_[static_cast<std::size_t>(sl.slot_id)];
        const int cell0 = sl.start_pos - 1;
        if (cell0 < 0 || (keep_acc > 0 && st.window.remaining_from(cell0) < keep_acc)) {
            can_batch = false;
        }
    }
    if (valid_slots == 0) return;

    if (valid_slots >= 2 && can_batch && total_rows <= k_mtp_max_batch_observe_rows &&
        valid_slots <= k_mtp_max_batch_slots) {
        drain_batch_in_flight(false);
        auto s = static_cast<cudaStream_t>(stream);
        const auto* taps_bf = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
        const std::size_t row_bytes = static_cast<std::size_t>(hd) * sizeof(__nv_bfloat16);

        if (total_rows == 0) {
            for (const auto& sl : slots) {
                if (sl.slot_id < 0 || sl.slot_id >= slot_count_ || sl.accepted_tokens <= 0) continue;
                const auto off = static_cast<std::size_t>(sl.offset_rows);
                const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
                if (off + cnt > accepted_token_ids.size()) continue;
                observe_tokens(accepted_token_ids.subspan(off, cnt));
                CUDA_CHECK(cudaMemcpyAsync(
                    slot_pending_hc(sl.slot_id),
                    taps_bf + static_cast<std::size_t>(sl.offset_rows) *
                                  static_cast<std::size_t>(hd),
                    row_bytes, cudaMemcpyDeviceToDevice, s));
                slot_states_[static_cast<std::size_t>(sl.slot_id)].pending_hc_pos =
                    sl.start_pos - 1;
            }
            return;
        }

        if (tok_stage_in_flight_) {
            cuda::sync_stage(tok_stage_done_);
            tok_stage_in_flight_ = false;
        }
        auto* host_params = reinterpret_cast<MtpBatchParams*>(batch_params_pinned_.data());
        MtpBatchDeviceInputs& hin = host_params->in;
        std::fill_n(hin.slot_rope_pos_offset, k_mtp_max_neural_slots, int64_t{0});
        std::array<int32_t, k_mtp_max_batch_observe_rows> host_toks{};
        int row_cursor = 0;
        int bi = 0;

        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        auto sc = c.scope();
        auto hc_in = c.alloc<__nv_bfloat16>(total_rows, hd);

        for (const auto& sl : slots) {
            if (sl.slot_id < 0 || sl.slot_id >= slot_count_ || sl.accepted_tokens <= 0) continue;
            const auto off = static_cast<std::size_t>(sl.offset_rows);
            const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
            if (off + cnt > accepted_token_ids.size()) continue;
            observe_tokens(accepted_token_ids.subspan(off, cnt));
            const int keep_acc = sl.accepted_tokens - 1;
            const auto& st = slot_states_[static_cast<std::size_t>(sl.slot_id)];
            const int cell0 = sl.start_pos - 1;
            if (keep_acc > 0) {
                const int64_t rope_off =
                    static_cast<int64_t>(st.window.pos_base) +
                    (sl.slot_id == 0 ? rt_.state_->rope_pos_delta : int64_t{0});
                hin.step_slots[0][bi] = kernels::SlotInput{
                    .slot_id = sl.slot_id,
                    .seq_tokens = st.window.cell_of(cell0),
                    .draft_tokens = keep_acc - 1,
                    .offset_rows = row_cursor,
                };
                hin.slot_rope_pos_offset[sl.slot_id] = rope_off;
                for (int j = 0; j < keep_acc; ++j) {
                    host_toks[static_cast<std::size_t>(row_cursor + j)] = draft::sanitize_token_id(
                        accepted_token_ids[off + static_cast<std::size_t>(j)], image_token_id());
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    hc_in.data + static_cast<std::size_t>(row_cursor) * static_cast<std::size_t>(hd),
                    taps_bf + static_cast<std::size_t>(sl.offset_rows) * static_cast<std::size_t>(hd),
                    static_cast<std::size_t>(keep_acc) * row_bytes, cudaMemcpyDeviceToDevice, s));
                row_cursor += keep_acc;
                ++bi;
            }
            CUDA_CHECK(cudaMemcpyAsync(
                slot_pending_hc(sl.slot_id),
                taps_bf + static_cast<std::size_t>(sl.offset_rows + keep_acc) *
                              static_cast<std::size_t>(hd),
                row_bytes, cudaMemcpyDeviceToDevice, s));
            slot_states_[static_cast<std::size_t>(sl.slot_id)].pending_hc_pos = cell0 + keep_acc;
        }
        std::memcpy(host_tok_stage_, host_toks.data(),
                    static_cast<std::size_t>(total_rows) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                   static_cast<std::size_t>(total_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        tok_stage_done_.record(s);
        tok_stage_in_flight_ = true;

        CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_params->in,
                                   sizeof(MtpBatchDeviceInputs), cudaMemcpyHostToDevice, s));
        batch_h2d_done_.record(s);
        batch_h2d_in_flight_ = true;

        emit_kv_only_slots(c, total_rows, bi, dev_tok_in_, hc_in, batch_params_dev_->in.step_slots[0],
                           batch_params_dev_->in.slot_rope_pos_offset);
        return;
    }

    if (valid_slots >= 2) {
        perf::state().note("mtp_batch_observe_fallback",
                           "qwen4::mtp: observe_slots fell back to per-slot KV commit");
    }
    for (const auto& sl : slots) {
        if (sl.slot_id < 0 || sl.slot_id >= slot_count_ || sl.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(sl.offset_rows);
        const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        const int keep_acc = sl.accepted_tokens - 1;
        const uint16_t* taps_ptr =
            (tap_row_stride_elems > 0)
                ? (taps_bf16_dev + static_cast<int64_t>(sl.offset_rows) * tap_row_stride_elems)
                : nullptr;
        finish_round_slot(sl.slot_id,
                          accepted_token_ids.subspan(off, static_cast<std::size_t>(keep_acc)),
                          taps_ptr, sl.start_pos, stream);
    }
}

draft::BatchProposeHandle MtpDrafter::propose_slots_begin(draft::Source source,
                                                          std::span<const draft::ProposeSlot> slots,
                                                          int verify_row_cap, Stream stream) {
    (void)verify_row_cap;
    drain_batch_in_flight(false);
    if (source != draft::Source::neural || slots.empty() || kv_k_ == nullptr ||
        dev_slot_pending_hc_ == nullptr || dev_slot_block_tables_ == nullptr) {
        return {};
    }

    if (slots.size() > k_mtp_max_batch_slots) {
        perf::state().note("mtp_batch_slot_chunk_fallback",
                           "qwen4::mtp: propose_slots_begin received > 16 slots; truncating");
    }

    std::array<int, k_mtp_max_batch_slots> valid_indices{};
    std::array<int, k_mtp_max_batch_slots> eff_steps{};
    int active_count = 0;
    int max_eff_steps = 0;
    bool any_stochastic = false;

    const std::size_t scan_n = std::min<std::size_t>(slots.size(), k_mtp_max_batch_slots);
    for (std::size_t i = 0; i < scan_n; ++i) {
        const draft::ProposeSlot& req = slots[i];
        if (req.slot_id < 0 || req.slot_id >= slot_count_ || req.max_draft_tokens <= 0) continue;
        const int abs_pos0 = req.token_pos - 1;
        auto& st = slot_states_[static_cast<std::size_t>(req.slot_id)];
        if (abs_pos0 < 0 || st.pending_hc_pos != abs_pos0) continue;
        const int rem = st.window.remaining_from(abs_pos0);
        if (rem <= 0) continue;
        const int steps_i = std::min({req.max_draft_tokens, max_steps_, rem});
        if (steps_i <= 0) continue;
        valid_indices[static_cast<std::size_t>(active_count)] = static_cast<int>(i);
        eff_steps[static_cast<std::size_t>(active_count)] = steps_i;
        max_eff_steps = std::max(max_eff_steps, steps_i);
        any_stochastic = any_stochastic || (req.temperature > 0.0f);
        ++active_count;
    }
    if (active_count == 0 || max_eff_steps <= 0) return {};

    const int exec_slots = bucket_mtp_batch_slots(active_count);
    auto* host_params = reinterpret_cast<MtpBatchParams*>(batch_params_pinned_.data());
    auto s = static_cast<cudaStream_t>(stream);

    MtpBatchDeviceInputs& hin = host_params->in;
    hin = {};
    hin.active_slots = active_count;
    hin.exec_slots = exec_slots;
    hin.steps = max_eff_steps;

    for (int bi = 0; bi < active_count; ++bi) {
        const int req_idx = valid_indices[static_cast<std::size_t>(bi)];
        const draft::ProposeSlot& req = slots[static_cast<std::size_t>(req_idx)];
        const std::array<int32_t, 1> anchor_arr{req.anchor_token_id};
        observe_tokens(anchor_arr);
        const int abs_pos0 = req.token_pos - 1;
        const auto& st = slot_states_[static_cast<std::size_t>(req.slot_id)];
        const int steps_i = eff_steps[static_cast<std::size_t>(bi)];

        hin.anchor_tokens[bi] = draft::sanitize_token_id(req.anchor_token_id, image_token_id());
        hin.pending_hc_slots[bi] = req.slot_id;
        hin.slot_rope_pos_offset[req.slot_id] =
            static_cast<int64_t>(st.window.pos_base) +
            (req.slot_id == 0 ? rt_.state_->rope_pos_delta : int64_t{0});
        hin.top_k[bi] = req.top_k;
        hin.temperature[bi] = req.temperature;
        hin.top_p[bi] = req.top_p;
        hin.seed[bi] = req.rng_seed + req.rng_counter;
        for (int j = 0; j < max_eff_steps; ++j) {
            if (j < steps_i) {
                hin.step_slots[j][bi] = kernels::SlotInput{
                    .slot_id = req.slot_id,
                    .seq_tokens = st.window.cell_of(abs_pos0 + j),
                    .draft_tokens = 0,
                    .offset_rows = bi};
            } else {
                hin.step_slots[j][bi] = kernels::SlotInput{
                    .slot_id = -1, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = -1};
            }
        }
        host_params->out.draft_counts[bi] = steps_i;
        batch_request_indices_[static_cast<std::size_t>(bi)] = req_idx;
        batch_max_draft_tokens_[static_cast<std::size_t>(bi)] = steps_i;
    }
    for (int bi = active_count; bi < exec_slots; ++bi) {
        hin.anchor_tokens[bi] = 0;
        hin.pending_hc_slots[bi] = -1;
        hin.top_k[bi] = 0;
        hin.temperature[bi] = 0.0f;
        hin.top_p[bi] = 1.0f;
        hin.seed[bi] = 0;
        for (int j = 0; j < max_eff_steps; ++j) {
            hin.step_slots[j][bi] = kernels::SlotInput{
                .slot_id = -1, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = -1};
        }
        host_params->out.draft_counts[bi] = 0;
    }

    CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_params->in,
                               sizeof(MtpBatchDeviceInputs), cudaMemcpyHostToDevice, s));
    batch_h2d_done_.record(s);
    batch_h2d_in_flight_ = true;

    const int draft_vocab = active_draft_vocab();
    if (rt_.weights_->embed_on_host) {
        perf::state().note("mtp_batch_embed_host",
                           "qwen4::mtp: embed_on_host using batched host-staged embeddings");
        const int hd = hc_dim();
        const int hidden = rt_.model_.hidden;
        const std::size_t rb = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
        const auto* const emb_base = static_cast<const std::byte*>(rt_.weights_->embed.data);
        const int vocab = rt_.weights_->embed.rows;
        std::array<int32_t, k_mtp_max_batch_slots> step_toks{};
        for (int bi = 0; bi < exec_slots; ++bi) step_toks[static_cast<std::size_t>(bi)] = hin.anchor_tokens[bi];

        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        auto sc = c.scope();
        auto first_hc = c.alloc<__nv_bfloat16>(exec_slots, hd);
        kernels_q4::mtp_gather_slot_hc(dev_slot_pending_hc_, batch_params_dev_->in.pending_hc_slots,
                                       exec_slots, hd, first_hc.data, s);
        for (int j = 0; j < max_eff_steps; ++j) {
            for (int bi = 0; bi < exec_slots; ++bi) {
                const int32_t tok = step_toks[static_cast<std::size_t>(bi)];
                const int32_t safe = (tok >= 0 && tok < vocab) ? tok : 0;
                CUDA_CHECK(cudaMemcpyAsync(
                    dev_embed_stage_ + static_cast<std::size_t>(bi) * static_cast<std::size_t>(hidden),
                    emb_base + static_cast<std::size_t>(safe) * rb, rb, cudaMemcpyHostToDevice, s));
            }
            const nn::Tensor<const __nv_bfloat16> hc_in =
                (j == 0) ? nn::Tensor<const __nv_bfloat16>(first_hc)
                         : nn::Tensor<const __nv_bfloat16>{dev_hc_cur_, exec_slots, hd};
            emit_step(c, exec_slots, j, nullptr, dev_embed_stage_, hc_in, nullptr,
                      batch_params_dev_->in.step_slots[j],
                      batch_params_dev_->in.slot_rope_pos_offset, draft_vocab, any_stochastic);
            if (j + 1 < max_eff_steps) {
                kernels_q4::mtp_gather_step_tokens(batch_params_dev_->out.draft_tokens, exec_slots,
                                                   k_max_mtp_steps, j, dev_batch_step_toks_, s);
                CUDA_CHECK(cudaMemcpyAsync(host_tok_stage_, dev_batch_step_toks_,
                                           static_cast<std::size_t>(exec_slots) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                for (int bi = 0; bi < exec_slots; ++bi) {
                    step_toks[static_cast<std::size_t>(bi)] =
                        draft::sanitize_token_id(host_tok_stage_[bi], image_token_id());
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(host_params->out.draft_tokens, batch_params_dev_->out.draft_tokens,
                                   sizeof(host_params->out.draft_tokens), cudaMemcpyDeviceToHost, s));
        batch_draft_done_.record(s);
        batch_draft_in_flight_ = true;
        batch_pending_slots_ = active_count;

        draft::BatchProposeHandle handle{};
        handle.slot_count = active_count;
        handle.max_draft_tokens = max_eff_steps;
        handle.pending = true;
        handle.draft_tokens_dev = batch_params_dev_->out.draft_tokens;
        handle.draft_stride_tokens = k_max_mtp_steps;
        handle.request_to_batch_idx.fill(-1);
        for (int bi = 0; bi < active_count; ++bi) {
            const int req_idx = batch_request_indices_[static_cast<std::size_t>(bi)];
            if (req_idx >= 0 && req_idx < draft::k_max_handle_slots) {
                handle.request_to_batch_idx[static_cast<std::size_t>(req_idx)] =
                    static_cast<int8_t>(bi);
            }
        }
        return handle;
    }

    auto run_pass = [&]() {
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_batch_propose(c, exec_slots, max_eff_steps, draft_vocab, any_stochastic);
    };
    if (graphs_enabled_) {
        const MtpGraphKey key{MtpGraphMode::batch_propose, 0, max_eff_steps, draft_vocab, nullptr,
                              exec_slots, any_stochastic};
        const auto replay = model::capture_or_replay(draft_graphs_, key, s, run_pass);
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("mtp_batch_graph_fallback",
                               replay.error ? replay.error : "capture_fallback");
            run_pass();
        }
    } else {
        run_pass();
    }

    CUDA_CHECK(cudaMemcpyAsync(host_params->out.draft_tokens, batch_params_dev_->out.draft_tokens,
                               sizeof(host_params->out.draft_tokens), cudaMemcpyDeviceToHost, s));
    batch_draft_done_.record(s);
    batch_draft_in_flight_ = true;
    batch_pending_slots_ = active_count;

    draft::BatchProposeHandle handle{};
    handle.slot_count = active_count;
    handle.max_draft_tokens = max_eff_steps;
    handle.pending = true;
    handle.draft_tokens_dev = batch_params_dev_->out.draft_tokens;
    handle.draft_stride_tokens = k_max_mtp_steps;
    handle.request_to_batch_idx.fill(-1);
    for (int bi = 0; bi < active_count; ++bi) {
        const int req_idx = batch_request_indices_[static_cast<std::size_t>(bi)];
        if (req_idx >= 0 && req_idx < draft::k_max_handle_slots) {
            handle.request_to_batch_idx[static_cast<std::size_t>(req_idx)] =
                static_cast<int8_t>(bi);
        }
    }
    return handle;
}

void MtpDrafter::consume_pending_device_draft(const draft::BatchProposeHandle& handle,
                                              Stream stream) {
    (void)stream;
    if (!handle.pending) return;
    batch_pending_slots_ = 0;
}

void MtpDrafter::propose_slots_end(const draft::BatchProposeHandle& handle,
                                   std::span<int32_t> out_tokens, std::span<float> out_confs,
                                   std::span<int32_t> out_counts, int slot_stride_tokens,
                                   Stream stream) {
    (void)stream;
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (!handle.pending || batch_pending_slots_ <= 0 || slot_stride_tokens <= 0) return;

    if (batch_draft_in_flight_) {
        cuda::sync_download(batch_draft_done_);
        batch_draft_in_flight_ = false;
    }
    const MtpBatchDeviceOutputs& host_out =
        reinterpret_cast<const MtpBatchParams*>(batch_params_pinned_.data())->out;
    for (int bi = 0; bi < batch_pending_slots_; ++bi) {
        const auto req_idx =
            static_cast<std::size_t>(batch_request_indices_[static_cast<std::size_t>(bi)]);
        if (req_idx >= out_counts.size()) continue;
        const int take = std::clamp(host_out.draft_counts[bi], 0,
                                    std::min(batch_max_draft_tokens_[static_cast<std::size_t>(bi)],
                                             slot_stride_tokens));
        if (take <= 0) continue;
        const std::size_t dst_off = req_idx * static_cast<std::size_t>(slot_stride_tokens);
        const int32_t* src_toks = host_out.draft_tokens + bi * k_max_mtp_steps;
        for (int j = 0; j < take; ++j) {
            const std::size_t dst_idx = dst_off + static_cast<std::size_t>(j);
            if (dst_idx < out_tokens.size()) out_tokens[dst_idx] = src_toks[j];
            if (dst_idx < out_confs.size()) out_confs[dst_idx] = 0.75f;
        }
        out_counts[req_idx] = take;
    }
    batch_pending_slots_ = 0;
}

void MtpDrafter::propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                               std::span<int32_t> out_tokens, std::span<float> out_confs,
                               std::span<int32_t> out_counts, int slot_stride_tokens,
                               Stream stream) {
    if (slots.size() <= k_mtp_max_batch_slots) {
        draft::Drafter::propose_slots(source, slots, out_tokens, out_confs, out_counts,
                                      slot_stride_tokens, stream);
        return;
    }
    perf::state().note("mtp_batch_slot_chunk_fallback",
                       "qwen4::mtp: batch slots exceeded 16; chunking");
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (source != draft::Source::neural || slot_stride_tokens <= 0) return;
    for (std::size_t off = 0; off < slots.size(); off += k_mtp_max_batch_slots) {
        const std::size_t n = std::min<std::size_t>(k_mtp_max_batch_slots, slots.size() - off);
        const auto h = propose_slots_begin(source, slots.subspan(off, n), 0, stream);
        if (!h.pending) continue;
        const std::size_t tok_off = off * static_cast<std::size_t>(slot_stride_tokens);
        const std::size_t tok_n = n * static_cast<std::size_t>(slot_stride_tokens);
        propose_slots_end(
            h,
            tok_off < out_tokens.size()
                ? out_tokens.subspan(tok_off, std::min(tok_n, out_tokens.size() - tok_off))
                : std::span<int32_t>{},
            tok_off < out_confs.size()
                ? out_confs.subspan(tok_off, std::min(tok_n, out_confs.size() - tok_off))
                : std::span<float>{},
            off < out_counts.size()
                ? out_counts.subspan(off, std::min(n, out_counts.size() - off))
                : std::span<int32_t>{},
            slot_stride_tokens, stream);
    }
}

}  // namespace seppia::models::qwen4
