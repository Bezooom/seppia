#pragma once

#ifdef SEPPIA_HAS_CUDA
#include "core/cuda_check.h"
#include "models/common/sampler.h"
#include <cuda_runtime.h>
#endif

#include "core/check.h"
#include "core/math.h"
#include "kernels/head/head.h"
#include "models/common/model.h"
#include "models/common/suffix.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

inline bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

inline void validate_sampled_token(int32_t token_id, int vocab_size) {
    if (token_id < 0 || token_id >= vocab_size) {
        throw std::runtime_error("invalid_logits");
    }
}

inline void validate_sampled_tokens(std::span<const int32_t> tokens, int vocab_size) {
    for (int32_t token_id : tokens) validate_sampled_token(token_id, vocab_size);
}

inline kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    p.min_p = s.min_p;
    return p;
}

inline int clip_constrained_draft(TokenConstraint* constraint,
                                  std::span<const int32_t> draft_tokens) {
    if (constraint == nullptr || draft_tokens.empty()) return static_cast<int>(draft_tokens.size());
    struct RollbackGuard {
        TokenConstraint* target;
        int mark;
        ~RollbackGuard() noexcept {
            try {
                target->rollback_to(mark);
            } catch (...) {
            }
        }
    };
    const int mark = constraint->checkpoint();
    const RollbackGuard rollback_guard{constraint, mark};
    const bool was_active = constraint->is_active();
    int valid_tokens = 0;
    for (int32_t token_id : draft_tokens) {
        if (!constraint->try_accept(token_id)) break;
        if (!was_active && constraint->is_active()) break;
        ++valid_tokens;
    }
    return valid_tokens;
}

struct WideVerifyPolicy {
    int max_decode_m = 8;
    int min_wide_draft_tokens = 15;
    int max_wide_draft_tokens = draft::k_suffix_wide_max_tokens;
    bool allow_sampled = true;

    constexpr int bucket_draft_tokens(int draft_tokens) const noexcept {
        if (draft_tokens < min_wide_draft_tokens) return 0;
        const int clamped = std::min(draft_tokens, max_wide_draft_tokens);
        if (clamped >= 127) return 127;
        if (clamped >= 63) return 63;
        if (clamped >= 31) return 31;
        return 15;
    }

    int plan(const draft::Drafter& drafter, std::span<int32_t> draft_out,
             int wide_chunk_cap_tokens, int rem_ctx_tokens, int rem_gen_tokens,
             float temperature, TokenConstraint* constraint,
             int* out_raw_tokens = nullptr) const {
        if (out_raw_tokens != nullptr) *out_raw_tokens = 0;
        if (!allow_sampled && temperature > 0.0f) return 0;
        const int cap = std::min({max_wide_draft_tokens, static_cast<int>(draft_out.size()),
                                  wide_chunk_cap_tokens - 1, rem_ctx_tokens - 1,
                                  rem_gen_tokens - 1});
        const int min_cap = out_raw_tokens != nullptr ? max_decode_m : min_wide_draft_tokens;
        if (cap < min_cap) return 0;
        int raw = drafter.wide_draft_tokens(draft_out.first(static_cast<std::size_t>(cap)),
                                            allow_sampled ? 0.0f : temperature);
        if (constraint != nullptr && raw > 0) {
            raw = clip_constrained_draft(
                constraint,
                std::span<const int32_t>(draft_out.data(), static_cast<std::size_t>(raw)));
        }
        if (out_raw_tokens != nullptr) *out_raw_tokens = raw;
        return bucket_draft_tokens(raw);
    }
};

static_assert(std::is_trivially_copyable_v<WideVerifyPolicy>);
static_assert(!std::is_polymorphic_v<WideVerifyPolicy>);

struct SoloConstraintGate {
    bool constrain_round = false;
    bool may_activate_wide = false;
    bool may_activate_cascade = false;
    bool may_activate_mega = false;
    bool allow_wide = false;
    bool allow_cascade = false;
    bool allow_mega = false;
    int rem_force = -1;
    int rem_spec = 0;
};

static_assert(std::is_trivially_copyable_v<SoloConstraintGate>);
static_assert(!std::is_polymorphic_v<SoloConstraintGate>);

inline SoloConstraintGate eval_solo_constraint_gate(const TokenConstraint* constraint, int rem_gen,
                                                    int tree_m, int min_wide_draft_tokens,
                                                    int cascade_bucket_rows) noexcept {
    SoloConstraintGate g{};
    g.rem_force = constraint != nullptr ? constraint->remaining_before_forced_close() : -1;
    g.rem_spec = (g.rem_force >= 0) ? std::min(rem_gen, g.rem_force) : rem_gen;
    g.constrain_round = (constraint != nullptr && constraint->is_active());
    if (g.constrain_round) return g;
    g.may_activate_wide =
        constraint != nullptr && constraint->may_activate_within(min_wide_draft_tokens);
    g.may_activate_cascade =
        constraint != nullptr &&
        constraint->may_activate_within(std::max(1, cascade_bucket_rows - 1));
    g.may_activate_mega =
        constraint != nullptr && constraint->may_activate_within(std::max(1, tree_m - 1));
    g.allow_wide = !g.may_activate_wide && g.rem_spec > min_wide_draft_tokens;
    g.allow_cascade = !g.may_activate_cascade && g.rem_spec >= cascade_bucket_rows;
    g.allow_mega = !g.may_activate_mega && g.rem_spec >= tree_m;
    return g;
}

struct SpecRoundCommit {
    int emit_tokens = 0;
    int round_tokens = 0;
    bool hit_stop = false;
    bool constraint_truncated = false;
};

static_assert(std::is_trivially_copyable_v<SpecRoundCommit>);
static_assert(!std::is_polymorphic_v<SpecRoundCommit>);

inline SpecRoundCommit commit_spec_round_tokens(std::span<const int32_t> committed,
                                                int remaining_gen_tokens,
                                                std::span<const int32_t> stop_ids,
                                                TokenConstraint* constraint,
                                                bool all_rows_masked) {
    const int raw_acc = static_cast<int>(committed.size());
    const bool was_active = (constraint != nullptr && constraint->is_active());
    SpecRoundCommit out{};
    out.round_tokens = raw_acc;
    for (int i = 0; i < raw_acc; ++i) {
        if (out.emit_tokens >= remaining_gen_tokens) break;
        const int32_t tok = committed[static_cast<std::size_t>(i)];
        if (constraint != nullptr) {
            if (i == 0 || all_rows_masked) {
                constraint->accept(tok);
                constraint->commit();
            } else {
                const int mark = constraint->checkpoint();
                if (constraint->try_accept(tok)) {
                    constraint->commit();
                } else {
                    constraint->rollback_to(mark);
                    out.round_tokens = out.emit_tokens;
                    out.constraint_truncated = true;
                    break;
                }
            }
        }
        ++out.emit_tokens;
        if (is_stop_token(tok, stop_ids)) {
            out.hit_stop = true;
            break;
        }
        if (!all_rows_masked && !was_active && constraint != nullptr && constraint->is_active() &&
            i + 1 < raw_acc) {
            out.round_tokens = out.emit_tokens;
            out.constraint_truncated = true;
            break;
        }
    }
    return out;
}

inline bool match_wide_slice(std::span<const int32_t> target_tokens,
                             std::span<const int32_t> batch_tokens, int off, int& acc_out,
                             int32_t& next_tok_out) noexcept {
    const int k_draft = static_cast<int>(batch_tokens.size()) - 1;
    const int slice_m = static_cast<int>(target_tokens.size());
    for (int j = 0; j < slice_m; ++j) {
        const int r = off + j;
        const int32_t tok = target_tokens[static_cast<std::size_t>(j)];
        if (r < k_draft) {
            if (tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
                acc_out = r + 1;
            } else {
                next_tok_out = tok;
                return true;
            }
        } else {
            next_tok_out = tok;
        }
    }
    return false;
}

struct TreeModeGuard {
    draft::Drafter& drafter;
    ~TreeModeGuard() noexcept { drafter.set_tree_mode(false, 0.0f, 0.95f, 4); }
};

#ifdef SEPPIA_HAS_CUDA
inline int download_draft_tokens(const draft::Proposal& prop, int max_tokens,
                                 int32_t* host_count_pinned, int32_t* host_tokens_pinned,
                                 Stream stream) {
    if (max_tokens <= 0 || prop.tokens_dev == nullptr) return 0;
    if (prop.host_count >= 0) {
        const int k = std::min(prop.host_count, max_tokens);
        if (k > 0) {
            CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                                       static_cast<std::size_t>(k) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
        }
        return k;
    }
    if (prop.count_dev != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(host_count_pinned, prop.count_dev, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                               static_cast<std::size_t>(max_tokens) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    const int dev_k = prop.count_dev != nullptr ? *host_count_pinned : max_tokens;
    return std::clamp(dev_k, 0, max_tokens);
}
#endif

template <class Inner, class Base = draft::Drafter>
class SuffixHybridMixin : public Base {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    bool has_taps() const noexcept override { return inner_.has_taps(); }
    std::span<const int> requested_tap_layers() const noexcept override {
        return inner_.requested_tap_layers();
    }
    int max_tokens() const noexcept override { return inner_.max_tokens(); }
    std::size_t workspace_bytes() const noexcept override { return inner_.workspace_bytes(); }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override { return inner_.proposal_buffers(); }

    bool supports_tree_mode() const noexcept override { return inner_.supports_tree_mode(); }

    void set_tree_mode(bool enabled, float tree_temp, float depth_decay,
                       int max_width) noexcept override {
        tree_mode_enabled_ = enabled;
        inner_.set_tree_mode(enabled, tree_temp, depth_decay, max_width);
    }

    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override {
        inner_.set_suffix_hint(match_len, tokens);
    }

    int wide_draft_tokens(std::span<int32_t> out_tokens,
                          float temperature) const noexcept override {
        return draft::lookup_wide_suffix(solo_suffix(), aimd_, wide_max_tokens_, out_tokens,
                                         temperature);
    }

    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
        aimd_.on_round(proposed_tokens, accepted_tokens);
    }

    int cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset, float temperature,
                             uint64_t seed, std::span<int32_t> out_tokens,
                             std::span<float> out_confs, Stream stream) override {
        return inner_.cascade_draft_tokens(anchor_token, base_pos, rope_offset, temperature, seed,
                                           out_tokens, out_confs, stream);
    }

    void reset(Stream stream) override {
        inner_.reset(stream);
        suffix_pool_.reset_all();
        aimd_.reset();
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        if (!tokens.empty()) solo_suffix().append(start_token_pos, tokens);
        inner_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override {
        if (!accepted_tokens.empty()) solo_suffix().append(first_accepted_pos, accepted_tokens);
        inner_.finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                            first_accepted_pos, stream);
    }

    void save_checkpoint(Stream stream) override {
        inner_.save_checkpoint(stream);
        solo_suffix().save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        inner_.restore_checkpoint(stream);
        solo_suffix().restore_checkpoint();
        aimd_.reset();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return inner_.checkpoint_read_spans();
    }

    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return inner_.checkpoint_write_spans();
    }

    std::span<const int32_t> context_tokens() const noexcept override {
        return inner_.context_tokens();
    }

    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override {
        return inner_.can_adopt_checkpoint(ctx_tokens);
    }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        if (!inner_.adopt_checkpoint(ctx_tokens, stream)) return false;
        solo_suffix().reset();
        solo_suffix().save_checkpoint();
        aimd_.reset();
        return true;
    }

    draft::SlotCaps slot_caps() const noexcept override {
        draft::SlotCaps caps = inner_.slot_caps();
        caps.max_suffix_slots =
            suffix_pool_.multi_slot_initialized() ? suffix_pool_.slot_count()
                                                  : kernels::k_max_active_slots;
        return caps;
    }

    void init_slots(int neural_slots, int suffix_slots, Stream stream) override {
        inner_.init_slots(neural_slots, 0, stream);
        (void)suffix_pool_.init(suffix_slots);
    }

    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override {
        inner_.warm_slots(slot_counts, verify_row_cap, stream, vram_floor_bytes);
    }

    void reset_slot(int32_t slot_id, Stream stream) override {
        inner_.reset_slot(slot_id, stream);
        if (slot_id == 0) aimd_.reset();
        suffix_pool_.reset_slot(slot_id);
    }

    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override {
        inner_.retain_slot_prefix(slot_id, prefix_tokens, stream);
    }

    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override {
        if (!tokens.empty()) suffix_pool_.observe_slot(slot_id, start_token_pos, tokens);
        inner_.observe_slot(slot_id, start_token_pos, tokens, taps_bf16_dev, stream);
    }

    void observe_slots(std::span<const draft::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override {
        for (const auto& s : slots) {
            if (s.slot_id < 0 || s.accepted_tokens <= 0) continue;
            const auto off = static_cast<std::size_t>(s.offset_rows);
            const auto cnt = static_cast<std::size_t>(s.accepted_tokens);
            if (off + cnt > accepted_token_ids.size()) continue;
            suffix_pool_.observe_slot(s.slot_id, s.start_pos, accepted_token_ids.subspan(off, cnt));
        }
        inner_.observe_slots(slots, accepted_token_ids, taps_bf16_dev, tap_row_stride_elems,
                             stream);
    }

    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override {
        if (source == draft::Source::neural) {
            return inner_.propose_slots_begin(source, slots, verify_row_cap, stream);
        }
        return {};
    }

    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override {
        inner_.propose_slots_end(handle, out_tokens, out_confs, out_counts, slot_stride_tokens,
                                 stream);
    }

    void consume_pending_device_draft(const draft::BatchProposeHandle& handle,
                                      Stream stream) override {
        inner_.consume_pending_device_draft(handle, stream);
    }

    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream stream) override {
        if (source == draft::Source::suffix) {
            suffix_pool_.propose_slots(slots, out_tokens, out_confs, out_counts,
                                       slot_stride_tokens);
            return;
        }
        if (source == draft::Source::neural) {
            inner_.propose_slots(source, slots, out_tokens, out_confs, out_counts,
                                 slot_stride_tokens, stream);
            return;
        }
        std::fill(out_counts.begin(), out_counts.end(), 0);
    }

  protected:
    template <class... Args>
    SuffixHybridMixin(std::string_view fp_tag, const draft::Settings& settings, int max_ctx_tokens,
                      int32_t placeholder_id, Args&&... inner_args)
        : inner_(std::forward<Args>(inner_args)...),
          suffix_pool_(placeholder_id, std::max(max_ctx_tokens, draft::k_suffix_hist_cap)),
          placeholder_id_(placeholder_id),
          wide_max_tokens_(draft::wide_max_tokens(settings.max_tokens_explicit,
                                                  settings.max_tokens)) {
        if (settings.suffix_corpus_path.has_value()) {
            solo_suffix().load_corpus(*settings.suffix_corpus_path);
        }
        uint64_t fp = math::fnv1a64(fp_tag);
        fp = math::hash_combine(fp, inner_.fingerprint_hash());
        fp = math::hash_combine(fp, solo_suffix().corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    draft::SuffixIndex& solo_suffix() noexcept { return suffix_pool_.slot(0); }
    const draft::SuffixIndex& solo_suffix() const noexcept { return suffix_pool_.slot(0); }

    std::optional<draft::SuffixMatch> strong_suffix_match(float temperature) const noexcept {
        if (temperature > 0.0f) return std::nullopt;
        const draft::SuffixMatch m =
            solo_suffix().lookup(std::min(inner_.max_tokens(), draft::k_suffix_max_tokens));
        if (m.is_strong()) return m;
        return std::nullopt;
    }

    Inner inner_;
    draft::SuffixSlotPool suffix_pool_;
    draft::SuffixAimd aimd_{};
    int32_t placeholder_id_ = 0;
    int wide_max_tokens_ = draft::k_suffix_wide_max_tokens;
    uint64_t fingerprint_hash_ = 0;
    bool tree_mode_enabled_ = false;
};

}
