#include "engine/session.h"

#include "core/check.h"
#include "core/perf.h"
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace seppia {

Session::Session(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
                 int min_park_tokens) noexcept
    : runtime_(runtime),
      drafter_(drafter),
      store_(store),
      min_park_tokens_(std::max(0, min_park_tokens)) {}

bool Session::park_checkpoint(bool warmed_prefix, uint64_t protected_id) {
    if (store_ == nullptr || !has_checkpoint_) return false;
    if (checkpoint_parked_ && !warmed_prefix) return true;
    const int n = static_cast<int>(checkpoint_ids_.size());
    if (n < min_park_tokens_) return false;

    runtime_.sync_draft_checkpoint();
    tier::Entry entry;
    entry.tokens = checkpoint_ids_;
    entry.warmed_prefix = warmed_prefix;
    entry.tenant_ns = checkpoint_tenant_ns_;
    entry.runtime_metadata = runtime_.checkpoint_metadata();
    if (drafter_ != nullptr) {
        const std::span<const int32_t> ctx = drafter_->context_tokens();
        entry.drafter_context.assign(ctx.begin(), ctx.end());
    }

    std::vector<ConstDeviceSpan> src = runtime_.park_read_spans(n);
    if (drafter_ != nullptr) {
        const std::vector<ConstDeviceSpan> draft_spans = drafter_->checkpoint_read_spans();
        src.insert(src.end(), draft_spans.begin(), draft_spans.end());
    }
    const bool ok =
        store_->park(std::move(entry), src, runtime_.stream(), protected_id).has_value();
    if (ok) checkpoint_parked_ = true;
    return ok;
}

void Session::reset_all() {
    runtime_.reset_state();
    if (drafter_ != nullptr) drafter_->reset(runtime_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    active_tenant_ns_ = 0;
    checkpoint_tenant_ns_ = 0;
    has_checkpoint_ = false;
    checkpoint_parked_ = false;
    drafter_in_step_ = true;
}

Session::PrefillOutcome Session::prepare_and_prefill(const Prompt& prompt, CancelToken cancel) {
    const std::span<const int32_t> ids = prompt.ids;
    SEPPIA_CHECK(!ids.empty(), "Session::prepare_and_prefill: prompt is empty");
    const std::size_t n = ids.size();
    const uint64_t tenant_ns = prompt.tenant_ns;

    const bool can_extend =
        !tokens_in_state_.empty() && active_tenant_ns_ == tenant_ns &&
        (drafter_ == nullptr || drafter_in_step_) && tokens_in_state_.size() < n &&
        std::equal(tokens_in_state_.begin(), tokens_in_state_.end(), ids.begin());

    const bool can_checkpoint =
        !can_extend && has_checkpoint_ && checkpoint_tenant_ns_ == tenant_ns &&
        !checkpoint_ids_.empty() && checkpoint_ids_.size() <= n &&
        std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), ids.begin());

    const std::size_t live_matched =
        can_extend ? tokens_in_state_.size() : (can_checkpoint ? checkpoint_ids_.size() : 0);

    std::optional<tier::PrefixMatch> parked_match;
    if (store_ != nullptr) {
        const int min_tokens = std::max(min_park_tokens_, static_cast<int>(live_matched) + 1);
        parked_match = store_->find_prefix(ids, min_tokens, tenant_ns);
    }

    int start = 0;
    ReuseMode reuse = ReuseMode::none;
    const float* last_logits_dev = nullptr;

    std::shared_ptr<const tier::Meta> parked_meta;
    if (parked_match.has_value()) {
        const std::shared_ptr<const tier::Meta> meta = store_->meta(parked_match->id);
        const bool len_ok = meta != nullptr && meta->entry.tenant_ns == tenant_ns &&
                            !meta->entry.tokens.empty() && meta->entry.tokens.size() <= n &&
                            meta->entry.tokens.size() <=
                                static_cast<std::size_t>(runtime_.max_ctx_tokens());
        if (len_ok &&
            std::equal(meta->entry.tokens.begin(), meta->entry.tokens.end(), ids.begin())) {
            const int matched = static_cast<int>(meta->entry.tokens.size());
            std::size_t expected_bytes = 0;
            for (const ConstDeviceSpan& sp : runtime_.park_read_spans(matched)) {
                expected_bytes += sp.packed_bytes();
            }
            if (drafter_ != nullptr) {
                for (const ConstDeviceSpan& sp : drafter_->checkpoint_read_spans()) {
                    expected_bytes += sp.packed_bytes();
                }
            }
            const bool meta_ok =
                expected_bytes == meta->payload_bytes &&
                runtime_.can_adopt_device_checkpoint(meta->entry.runtime_metadata,
                                                     meta->entry.tokens) &&
                (drafter_ == nullptr ||
                 drafter_->can_adopt_checkpoint(meta->entry.drafter_context));
            if (meta_ok) {
                parked_meta = meta;
            }
        }
        if (parked_meta == nullptr) {
            perf::state().note("tier_restore_meta_reject",
                               "parked prefix rejected due to metadata/drafter incompatibility");
            parked_match.reset();
        }
    }

    if (parked_match.has_value()) {
        const uint64_t restore_id = parked_match->id;
        const int matched = static_cast<int>(parked_meta->entry.tokens.size());
        park_checkpoint(false, restore_id);

        std::vector<DeviceSpan> parked_dst = runtime_.park_write_spans(matched);
        if (drafter_ != nullptr) {
            const std::vector<DeviceSpan> draft_spans = drafter_->checkpoint_write_spans();
            parked_dst.insert(parked_dst.end(), draft_spans.begin(), draft_spans.end());
        }
        std::size_t dst_bytes = 0;
        for (const DeviceSpan& sp : parked_dst) dst_bytes += sp.packed_bytes();

        bool restored = dst_bytes == parked_meta->payload_bytes &&
                        store_->restore(restore_id, parked_dst, runtime_.stream());
        if (restored) {
            const bool rt_ok = runtime_.adopt_device_checkpoint(parked_meta->entry.runtime_metadata,
                                                                parked_meta->entry.tokens);
            const bool dr_ok =
                (drafter_ == nullptr) ||
                drafter_->adopt_checkpoint(parked_meta->entry.drafter_context, runtime_.stream());
            if (rt_ok && dr_ok) {
                runtime_.restore_device_checkpoint();
                if (drafter_ != nullptr) drafter_->restore_checkpoint(runtime_.stream());
                checkpoint_ids_ = parked_meta->entry.tokens;
                checkpoint_tenant_ns_ = tenant_ns;
                tokens_in_state_ = checkpoint_ids_;
                active_tenant_ns_ = tenant_ns;
                has_checkpoint_ = true;
                checkpoint_parked_ = true;
                drafter_in_step_ = true;
                start = matched;
                last_logits_dev = runtime_.checkpoint_logits_dev();
                reuse = ReuseMode::parked;
            } else {
                restored = false;
            }
        }
        if (!restored) {
            perf::state().note("tier_restore_evicted",
                               "parked entry evicted or incompatible; falling back to reset + prefill");
            reset_all();
            start = 0;
            reuse = ReuseMode::none;
        }
    } else if (can_extend) {
        start = static_cast<int>(tokens_in_state_.size());
        reuse = ReuseMode::extend;
    } else if (can_checkpoint) {
        runtime_.restore_device_checkpoint();
        if (drafter_ != nullptr) drafter_->restore_checkpoint(runtime_.stream());
        tokens_in_state_ = checkpoint_ids_;
        active_tenant_ns_ = tenant_ns;
        drafter_in_step_ = true;
        start = static_cast<int>(checkpoint_ids_.size());
        last_logits_dev = runtime_.checkpoint_logits_dev();
        reuse = ReuseMode::checkpoint;
    } else {
        park_checkpoint();
        reset_all();
        start = 0;
        reuse = ReuseMode::none;
    }

    const int reused_tokens = start;
    int highest_saved_split = 0;
    if (static_cast<std::size_t>(start) < n) {
        const int min_split = std::max(min_park_tokens_, kv::k_seal_sink_tokens);
        std::array<int, 4> valid_splits{};
        int valid_count = 0;
        const int raw_count = std::clamp(prompt.checkpoint_split_count, 0, 4);
        int prev_s = 0;
        for (int i = 0; i < raw_count; ++i) {
            const int s = prompt.checkpoint_splits[static_cast<std::size_t>(i)];
            if (s <= prev_s || static_cast<std::size_t>(s) > n || s < min_split) continue;
            bool image_blocks = false;
            if (static_cast<std::size_t>(s) < n) {
                for (const PromptImage& img : prompt.images) {
                    if (img.token_pos >= s) {
                        image_blocks = true;
                        break;
                    }
                }
            }
            if (!image_blocks) {
                valid_splits[static_cast<std::size_t>(valid_count++)] = s;
                prev_s = s;
            }
        }

        auto save_checkpoint_at = [&](std::size_t ckpt_len) {
            runtime_.save_device_checkpoint();
            if (drafter_ != nullptr) runtime_.save_drafter_checkpoint(*drafter_);
            checkpoint_ids_.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(ckpt_len));
            checkpoint_tenant_ns_ = tenant_ns;
            has_checkpoint_ = true;
            checkpoint_parked_ = false;
        };

        const bool record_taps = drafter_ != nullptr && drafter_->has_taps();
        bool images_consumed = false;
        int last_intermediate_split = 0;
        for (int i = 0; i < valid_count; ++i) {
            const int split = valid_splits[static_cast<std::size_t>(i)];
            if (static_cast<std::size_t>(split) >= n) {
                highest_saved_split = std::max(highest_saved_split, split);
                continue;
            }
            if (start < split) {
                if (has_checkpoint_ && !checkpoint_parked_ &&
                    (split - static_cast<int>(checkpoint_ids_.size())) >= min_park_tokens_) {
                    park_checkpoint();
                }
                const models::PrefillRequest head_req{
                    .tokens = ids.subspan(static_cast<std::size_t>(start),
                                          static_cast<std::size_t>(split - start)),
                    .images = images_consumed ? std::span<const PromptImage>{} : prompt.images,
                    .start_pos = start,
                    .record_taps = record_taps,
                    .cancel = cancel,
                };
                const models::PrefillResult head_pre = runtime_.prefill(head_req, drafter_);
                if (head_pre.cancelled) {
                    return PrefillOutcome{nullptr, reused_tokens, 0, reuse, true};
                }
                images_consumed = true;
                save_checkpoint_at(static_cast<std::size_t>(split));
                highest_saved_split = std::max(highest_saved_split, split);
                last_intermediate_split = split;
                start = split;
            }
        }

        const models::PrefillRequest req{
            .tokens = ids.subspan(static_cast<std::size_t>(start)),
            .images = images_consumed ? std::span<const PromptImage>{} : prompt.images,
            .start_pos = start,
            .record_taps = record_taps,
            .cancel = cancel,
        };
        const models::PrefillResult pre = runtime_.prefill(req, drafter_);
        if (pre.cancelled) {
            return PrefillOutcome{nullptr, reused_tokens, 0, reuse, true};
        }
        last_logits_dev = pre.last_logits_dev;
        tokens_in_state_.assign(ids.begin(), ids.end());
        active_tenant_ns_ = tenant_ns;
        drafter_in_step_ = true;

        if (last_intermediate_split == 0 || !has_checkpoint_ ||
            static_cast<std::size_t>(highest_saved_split) == n) {
            save_checkpoint_at(n);
        }
    }

    const int cache_created =
        highest_saved_split > reused_tokens ? (highest_saved_split - reused_tokens) : 0;
    return PrefillOutcome{last_logits_dev, reused_tokens, cache_created, reuse, false};
}

void Session::note_decoded(std::span<const int32_t> materialized_tokens, bool drafter_synced) {
    if (!materialized_tokens.empty()) {
        tokens_in_state_.insert(tokens_in_state_.end(), materialized_tokens.begin(),
                                materialized_tokens.end());
    }
    if (!drafter_synced) drafter_in_step_ = false;
}

void Session::forget_state() noexcept {
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    active_tenant_ns_ = 0;
    checkpoint_tenant_ns_ = 0;
    has_checkpoint_ = false;
    checkpoint_parked_ = false;
    drafter_in_step_ = true;
    try {
        runtime_.reset_state();
        if (drafter_ != nullptr) drafter_->reset(runtime_.stream());
    } catch (...) {
    }
}

void Session::clear_caches(tier::TierMask mask) noexcept {
    if (tier::has_tier(mask, tier::TierMask::l1_vram)) forget_state();
    if (store_ != nullptr && (tier::has_tier(mask, tier::TierMask::l2_ram) ||
                              tier::has_tier(mask, tier::TierMask::l3_disk))) {
        try {
            store_->clear(mask);
        } catch (...) {
        }
    }
}

}  // namespace seppia
