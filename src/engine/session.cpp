#include "engine/session.h"

#include "models/inkling2/inkling2.h"
#include "models/qwen4/qwen4.h"

#include <mutex>

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/perf.h"
#include "seppia/kv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia {

void register_builtin_models() {
    static std::once_flag once;
    std::call_once(once, [] {
        models::inkling2::register_family();
        models::qwen4::register_family();
    });
}

models::RuntimeConfig make_runtime_config(const ResolvedOptions& resolved, const gpu::Facts& facts,
                                         bool allow_pruned_unembed, bool enable_spec) {
    models::RuntimeConfig cfg{};
    cfg.model_path = resolved.options.model_path;
    cfg.vision_path = resolved.options.vision_path;
    cfg.ple_path = resolved.options.ple_path;
    cfg.loras = resolved.options.loras;
    cfg.vision_disabled = resolved.options.overrides.has_vision.has_value() &&
                          !*resolved.options.overrides.has_vision;
    cfg.model = ModelConfig{};
    cfg.facts = facts;
    cfg.profile = resolved.profile;
    cfg.policy = resolved.weight_policy;
    cfg.max_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.cap_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.use_cuda_graphs = resolved.options.use_cuda_graphs;
    cfg.use_pruned_unembed = allow_pruned_unembed;
    cfg.kv_grow = resolved.options.kv_grow;
    cfg.enable_spec = enable_spec;
    cfg.vram_budget_bytes = resolved.vram_budget_bytes;
    cfg.moe_host_bytes = resolved.options.moe_host_bytes;
    return cfg;
}

std::size_t free_vram_bytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

int fit_ctx_or_throw(const ResolvedOptions& resolved, std::size_t margin_bytes, const char* caller,
                     const ModelConfig& model, std::optional<kv::Format> kv_override) {
    const gpu::Profile& profile = resolved.profile;
    if (profile.ctx.mode != gpu::CtxMode::auto_fit) return profile.ctx.tokens;
    std::size_t free_bytes = free_vram_bytes();
    if (resolved.options.vram_budget_bytes > 0 && resolved.free_vram_bytes >= free_bytes) {
        const std::size_t used = resolved.free_vram_bytes - free_bytes;
        const std::size_t left = resolved.vram_budget_bytes > used ? resolved.vram_budget_bytes - used : 0;
        free_bytes = std::min(free_bytes, left + margin_bytes);
    }
    const kv::Format kv_fmt = kv_override.value_or(profile.precision.kv);
    const int fitted = gpu::fit_ctx(free_bytes, margin_bytes, kv_fmt, profile.ctx.tokens, model);
    if (fitted < 16) {
        throw std::runtime_error(std::string(caller) +
                                 ": insufficient free VRAM to fit minimum context");
    }
    return fitted;
}

Session::Session(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
                 int min_park_tokens) noexcept
    : runtime_(runtime),
      drafter_(drafter),
      store_(store),
      min_park_tokens_(std::max(0, min_park_tokens)) {}

Session::~Session() noexcept {
    if (park_pending_) {
        cuda::drain_teardown(park_done_event_);
        park_pending_ = false;
    }
}

void Session::wait_pending_park() {
    if (!park_pending_) return;
    park_done_event_.wait(runtime_.stream());
    park_pending_ = false;
}

bool Session::park_checkpoint(bool warmed_prefix, uint64_t protected_id) {
    if (store_ == nullptr || !has_checkpoint_) return false;
    if (checkpoint_parked_ && !warmed_prefix) {
        wait_pending_park();
        return true;
    }
    wait_pending_park();
    const int n = static_cast<int>(checkpoint_ids_.size());
    if (n < min_park_tokens_) return false;

    runtime_.sync_draft_checkpoint();
    tier::Entry entry;
    entry.tokens = checkpoint_ids_;
    entry.warmed_prefix = warmed_prefix;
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

void Session::park_checkpoint_async() {
    if (store_ == nullptr || !has_checkpoint_ || checkpoint_parked_ ||
        !runtime_.supports_async_park()) {
        return;
    }
    const int n = static_cast<int>(checkpoint_ids_.size());
    if (n < min_park_tokens_) return;

    if (!park_stream_) {
        park_stream_ = cuda::OwnedStream::create();
        park_ready_event_ = cuda::Event::create();
        park_draft_ready_event_ = cuda::Event::create();
        park_done_event_ = cuda::Event::create();
    }
    wait_pending_park();

    const Stream main_s = runtime_.stream();
    const Stream draft_s = runtime_.draft_stream();
    park_ready_event_.record(main_s);
    park_ready_event_.wait(park_stream_.get());
    if (draft_s != main_s) {
        park_draft_ready_event_.record(draft_s);
        park_draft_ready_event_.wait(park_stream_.get());
    }

    tier::Entry entry;
    entry.tokens = checkpoint_ids_;
    entry.warmed_prefix = false;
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
    if (store_->park(std::move(entry), src, park_stream_.get()).has_value()) {
        park_done_event_.record(park_stream_.get());
        park_pending_ = true;
        checkpoint_parked_ = true;
    }
}

void Session::reset_all() {
    wait_pending_park();
    runtime_.reset_state();
    if (drafter_ != nullptr) drafter_->reset(runtime_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    has_checkpoint_ = false;
    checkpoint_parked_ = false;
    drafter_in_step_ = true;
}

Session::PrefillOutcome Session::prepare_and_prefill(const Prompt& prompt, CancelToken cancel) {
    const std::span<const int32_t> ids = prompt.ids;
    SEPPIA_CHECK(!ids.empty(), "Session::prepare_and_prefill: prompt is empty");
    const std::size_t n = ids.size();

    const bool can_extend =
        !tokens_in_state_.empty() && (drafter_ == nullptr || drafter_in_step_) &&
        tokens_in_state_.size() < n &&
        std::equal(tokens_in_state_.begin(), tokens_in_state_.end(), ids.begin());

    const bool can_checkpoint =
        !can_extend && has_checkpoint_ && !checkpoint_ids_.empty() &&
        checkpoint_ids_.size() <= n &&
        std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), ids.begin());

    const std::size_t live_matched =
        can_extend ? tokens_in_state_.size() : (can_checkpoint ? checkpoint_ids_.size() : 0);

    std::optional<tier::PrefixMatch> parked_match;
    if (store_ != nullptr) {
        const int min_tokens = std::max(min_park_tokens_, static_cast<int>(live_matched) + 1);
        parked_match = store_->find_prefix(ids, min_tokens);
    }

    int start = 0;
    ReuseMode reuse = ReuseMode::none;
    const float* last_logits_dev = nullptr;

    std::shared_ptr<const tier::Meta> parked_meta;
    if (parked_match.has_value()) {
        const std::shared_ptr<const tier::Meta> meta = store_->meta(parked_match->id);
        const bool len_ok = meta != nullptr && !meta->entry.tokens.empty() &&
                            meta->entry.tokens.size() <= n &&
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
        wait_pending_park();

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
                tokens_in_state_ = checkpoint_ids_;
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
    if (static_cast<std::size_t>(start) < n) {
        const int min_split = std::max(min_park_tokens_, kv::k_seal_sink_tokens);
        const int split = prompt.checkpoint_split;
        bool use_split = split > 0 && static_cast<std::size_t>(split) < n && split >= min_split;
        if (use_split) {
            for (const PromptImage& img : prompt.images) {
                if (img.token_pos >= split) {
                    use_split = false;
                    break;
                }
            }
        }

        auto save_checkpoint_at = [&](std::size_t ckpt_len) {
            wait_pending_park();
            runtime_.save_device_checkpoint();
            if (drafter_ != nullptr) runtime_.save_drafter_checkpoint(*drafter_);
            checkpoint_ids_.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(ckpt_len));
            has_checkpoint_ = true;
            checkpoint_parked_ = false;
        };

        const bool record_taps = drafter_ != nullptr && drafter_->has_taps();
        if (use_split && start < split) {
            if (reuse == ReuseMode::checkpoint && has_checkpoint_ && !checkpoint_parked_) {
                park_checkpoint();
            }
            const models::PrefillRequest head_req{
                .tokens = ids.subspan(static_cast<std::size_t>(start),
                                      static_cast<std::size_t>(split - start)),
                .images = prompt.images,
                .start_pos = start,
                .record_taps = record_taps,
                .cancel = cancel,
            };
            const models::PrefillResult head_pre = runtime_.prefill(head_req, drafter_);
            if (head_pre.cancelled) {
                return PrefillOutcome{nullptr, reused_tokens, reuse, true};
            }
            save_checkpoint_at(static_cast<std::size_t>(split));
            start = split;
        }

        const models::PrefillRequest req{
            .tokens = ids.subspan(static_cast<std::size_t>(start)),
            .images = use_split ? std::span<const PromptImage>{} : prompt.images,
            .start_pos = start,
            .record_taps = record_taps,
            .cancel = cancel,
        };
        const models::PrefillResult pre = runtime_.prefill(req, drafter_);
        if (pre.cancelled) {
            return PrefillOutcome{nullptr, reused_tokens, reuse, true};
        }
        last_logits_dev = pre.last_logits_dev;
        tokens_in_state_.assign(ids.begin(), ids.end());
        drafter_in_step_ = true;

        if (!use_split || !has_checkpoint_ || start > split) {
            save_checkpoint_at(n);
        }
    }

    return PrefillOutcome{last_logits_dev, reused_tokens, reuse, false};
}

void Session::note_decoded(std::span<const int32_t> materialized_tokens, bool drafter_synced) {
    if (!materialized_tokens.empty()) {
        tokens_in_state_.insert(tokens_in_state_.end(), materialized_tokens.begin(),
                                materialized_tokens.end());
    }
    if (!drafter_synced) drafter_in_step_ = false;
}

void Session::forget_state() noexcept {
    if (park_pending_) {
        cuda::drain_teardown(park_done_event_);
        park_pending_ = false;
    }
    cuda::drain_teardown(runtime_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    has_checkpoint_ = false;
    checkpoint_parked_ = false;
    drafter_in_step_ = true;
    try {
        runtime_.reset_state();
        if (drafter_ != nullptr) drafter_->reset(runtime_.stream());
    } catch (...) {
    }
}

}  // namespace seppia
