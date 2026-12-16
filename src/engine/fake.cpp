#include "engine/fake.h"

#include "image/image.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace seppia {
namespace {

constexpr auto k_cancel_poll_slice = std::chrono::milliseconds(5);

LiveStats populate_default_stats(const FakeConfig& cfg) {
    LiveStats st = cfg.initial_stats;
    if (st.model_id.empty()) st.model_id = cfg.model_id;
    if (st.gpu_name.empty()) st.gpu_name = "CPU FakeEngine";
    if (st.gpu_cc == 0) st.gpu_cc = 89;
    if (st.gpu_sms == 0) st.gpu_sms = 128;
    if (st.vram_total_bytes == 0) st.vram_total_bytes = std::size_t{24} << 30;
    if (st.vram_used_bytes == 0) st.vram_used_bytes = std::size_t{12} << 30;
    if (st.ready_s <= 0.0) st.ready_s = 0.05;
    if (st.precision_name.empty()) st.precision_name = "int8+nvfp4+k8v4";
    if (st.dense_summary.empty()) st.dense_summary = "int8";
    if (st.kv_bytes == 0) st.kv_bytes = kv::total_bytes(st.kv_format, cfg.max_ctx_tokens);
    st.max_ctx_tokens = cfg.max_ctx_tokens;
    if (st.prefill_chunk_tokens == 0) st.prefill_chunk_tokens = 2048;
    st.has_vision = cfg.has_vision;
    st.batch_size_max = std::max(1, cfg.max_batch);
    if (!st.parking.host.has_value()) {
        st.parking.host = tier::Usage{0, 0, std::size_t{16} << 30};
    }
    return st;
}

}  // namespace

FakeEngine::FakeEngine(FakeConfig config)
    : config_(std::move(config)),
      stats_(populate_default_stats(config_)),
      max_batch_limit_(std::max(1, config_.max_batch)) {
    device_index_ = config_.device_index;
    if (config_.chunk_tokens <= 0) config_.chunk_tokens = 1;
}

std::size_t FakeEngine::resident_vram_bytes() const noexcept {
    std::lock_guard lock(mu_);
    if (parked_) return 0;
    return config_.resident_vram_bytes > 0 ? config_.resident_vram_bytes : stats_.vram_used_bytes;
}

bool FakeEngine::sleep_to_ram(std::size_t /*ram_floor_bytes*/) {
    std::lock_guard lock(mu_);
    if (!config_.supports_ram_park) return false;
    if (!parked_) {
        parked_ = true;
        ++sleep_count_;
    }
    return true;
}

bool FakeEngine::wake_from_ram() {
    std::lock_guard lock(mu_);
    if (!parked_) return true;
    parked_ = false;
    ++wake_count_;
    return true;
}

bool FakeEngine::is_parked() const noexcept {
    std::lock_guard lock(mu_);
    return parked_;
}

void FakeEngine::clear_caches(tier::TierMask mask) {
    std::lock_guard lock(mu_);
    if (tier::has_tier(mask, tier::TierMask::l1_vram)) {
        last_seq_.clear();
        last_tenant_ns_ = 0;
        last_ckpt_seq_.clear();
        last_ckpt_tenant_ns_ = 0;
        stats_.used_ctx_tokens = 0;
    }
    if (tier::has_tier(mask, tier::TierMask::l2_ram) && stats_.parking.host.has_value()) {
        stats_.parking.host->slots_used = 0;
        stats_.parking.host->used_bytes = 0;
    }
    if (tier::has_tier(mask, tier::TierMask::l3_disk) && stats_.parking.disk.has_value()) {
        stats_.parking.disk->slots_used = 0;
        stats_.parking.disk->used_bytes = 0;
    }
    last_clear_mask_ = mask;
    ++clear_cache_count_;
}

int FakeEngine::max_batch() const noexcept {
    std::lock_guard lock(mu_);
    return std::max(1, config_.max_batch);
}

bool FakeEngine::set_max_batch_limit(int max_batch) noexcept {
    std::lock_guard lock(mu_);
    const int cap = std::max(1, config_.max_batch);
    if (max_batch < 1 || max_batch > cap) return false;
    max_batch_limit_ = max_batch;
    stats_.batch_size_max = max_batch;
    return true;
}

tier::TierMask FakeEngine::last_clear_mask() const noexcept {
    std::lock_guard lock(mu_);
    return last_clear_mask_;
}

LiveStats FakeEngine::live_stats() const {
    std::lock_guard lock(mu_);
    return stats_;
}

std::vector<FakeEngine::Call> FakeEngine::calls() const {
    std::lock_guard lock(mu_);
    return calls_;
}

int FakeEngine::sleep_count() const noexcept {
    std::lock_guard lock(mu_);
    return sleep_count_;
}

int FakeEngine::wake_count() const noexcept {
    std::lock_guard lock(mu_);
    return wake_count_;
}

int FakeEngine::clear_cache_count() const noexcept {
    std::lock_guard lock(mu_);
    return clear_cache_count_;
}

bool FakeEngine::sleep_cancellable(double delay_s, CancelToken cancel) {
    if (delay_s <= 0.0) return !cancel.is_requested();
    const auto delay = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(delay_s));
    const auto deadline = std::chrono::steady_clock::now() + delay;
    while (std::chrono::steady_clock::now() < deadline) {
        if (cancel.is_requested()) return false;
        const auto remaining = deadline - std::chrono::steady_clock::now();
        const auto step = std::min<std::chrono::steady_clock::duration>(remaining, k_cancel_poll_slice);
        if (step > std::chrono::steady_clock::duration::zero()) {
            std::this_thread::sleep_for(step);
        }
    }
    return !cancel.is_requested();
}

int FakeEngine::image_tile_tokens(const PromptImage& img) const noexcept {
    return image::tokens(img.height_px, img.width_px, config_.vision_grid);
}

GenerateStats FakeEngine::generate(
    const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens,
    CancelToken cancel,
    const std::function<void(int reused_tokens, int cache_created_tokens)>& on_prefill,
    const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs,
    const std::function<void(int done, int total)>& on_prefill_progress) {
    if (!config_.has_vision && !prompt.images.empty()) {
        throw std::invalid_argument("vision is disabled on this engine");
    }
    const int prompt_tokens = static_cast<int>(prompt.ids.size());
    if (prompt_tokens >= config_.max_ctx_tokens) {
        throw std::invalid_argument("prompt exceeds max_ctx_tokens");
    }

    int image_tokens = 0;
    for (const PromptImage& img : prompt.images) image_tokens += image_tile_tokens(img);

    const auto t0 = std::chrono::steady_clock::now();
    std::size_t call_idx = 0;
    int reused = 0;
    ReuseMode reuse = ReuseMode::none;
    {
        std::lock_guard lock(mu_);
        call_idx = calls_.size();
        calls_.push_back(Call{
            std::vector<int32_t>(prompt.ids.begin(), prompt.ids.end()),
            max_new_tokens,
            sampling,
            static_cast<int>(prompt.images.size()),
            image_tokens,
            prompt.checkpoint_splits,
            prompt.checkpoint_split_count,
            prompt.tenant_ns,
        });
        if (!last_seq_.empty() && last_tenant_ns_ == prompt.tenant_ns &&
            last_seq_.size() < prompt.ids.size() &&
            std::equal(last_seq_.begin(), last_seq_.end(), prompt.ids.begin())) {
            reused = static_cast<int>(last_seq_.size());
            reuse = ReuseMode::extend;
        } else if (!last_ckpt_seq_.empty() && last_ckpt_tenant_ns_ == prompt.tenant_ns &&
                   last_ckpt_seq_.size() < prompt.ids.size() &&
                   std::equal(last_ckpt_seq_.begin(), last_ckpt_seq_.end(), prompt.ids.begin())) {
            reused = static_cast<int>(last_ckpt_seq_.size());
            reuse = ReuseMode::checkpoint;
        }
    }

    if (config_.on_prefill_start) config_.on_prefill_start();
    const int to_prefill = std::max(0, prompt_tokens - reused);
    if (on_prefill_progress) on_prefill_progress(0, to_prefill);
    const bool prefill_ok = sleep_cancellable(config_.prefill_delay_s, cancel);
    if (prefill_ok && on_prefill_progress) on_prefill_progress(to_prefill, to_prefill);

    int highest_split = 0;
    const int split_count = std::clamp(prompt.checkpoint_split_count, 0, 4);
    for (int s = 0; s < split_count; ++s) {
        const int sp = prompt.checkpoint_splits[static_cast<std::size_t>(s)];
        if (sp > highest_split && sp <= prompt_tokens) highest_split = sp;
    }
    const int cache_created =
        (prefill_ok && highest_split > reused) ? (highest_split - reused) : 0;

    if (prefill_ok && on_prefill) on_prefill(reused, cache_created);
    if (prefill_ok && config_.on_start) config_.on_start();

    std::vector<int32_t> output;
    if (!prefill_ok) {
        output.clear();
    } else if (!sampling.forced.empty()) {
        output.assign(sampling.forced.begin(), sampling.forced.end());
    } else if (config_.responder) {
        output = config_.responder(prompt);
    } else {
        output = config_.default_tokens;
    }

    const int room = std::max(0, config_.max_ctx_tokens - prompt_tokens);
    const int requested = std::max(0, max_new_tokens);
    const int cap = std::min({static_cast<int>(output.size()), requested, room});
    const std::unordered_set<int32_t> stops(stop_ids.begin(), stop_ids.end());

    const auto t_prefill_end = std::chrono::steady_clock::now();
    double ttft_s = 0.0;
    int yielded = 0;
    FinishReason finish = FinishReason::stop;
    bool cancelled = !prefill_ok;
    std::vector<int32_t> emitted;
    emitted.reserve(static_cast<std::size_t>(cap));

    if (cancelled || cancel.is_requested()) {
        finish = FinishReason::cancelled;
        cancelled = true;
    } else {
        int i = 0;
        while (i < cap) {
            if (!sleep_cancellable(config_.token_delay_s, cancel)) {
                finish = FinishReason::cancelled;
                cancelled = true;
                break;
            }
            const int end = std::min(cap, i + config_.chunk_tokens);
            int emit_end = end;
            bool hit_stop = false;
            for (int k = i; k < end; ++k) {
                if (stops.contains(output[static_cast<std::size_t>(k)])) {
                    emit_end = k + 1;
                    hit_stop = true;
                    break;
                }
            }
            const int count = emit_end - i;
            if (yielded == 0) {
                ttft_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            yielded += count;
            emitted.insert(emitted.end(), output.begin() + i, output.begin() + emit_end);
            {
                std::lock_guard lock(mu_);
                calls_[call_idx].yielded_tokens = yielded;
            }
            if (on_token_logprobs && sampling.logprobs) {
                std::vector<TokenLogprob> rows;
                rows.reserve(static_cast<std::size_t>(count));
                for (int t = 0; t < count; ++t) {
                    const int32_t tok = output[static_cast<std::size_t>(i + t)];
                    if (stops.contains(tok)) continue;
                    if (config_.logprob_fn) {
                        rows.push_back(config_.logprob_fn(tok, sampling.logprobs_top_k));
                        continue;
                    }
                    TokenLogprob row;
                    row.token_id = tok;
                    row.logprob = -0.25f;
                    const int alt_count = std::min(2, std::max(0, sampling.logprobs_top_k));
                    for (int a = 0; a < alt_count; ++a) {
                        row.top.push_back(TokenLogprob::Alt{(tok + a) % 1000, -0.25f - 1.25f * a});
                    }
                    rows.push_back(std::move(row));
                }
                if (!rows.empty()) on_token_logprobs(std::span<const TokenLogprob>(rows));
            }
            const bool more = on_tokens
                                  ? on_tokens(std::span<const int32_t>(output.data() + i,
                                                                       static_cast<std::size_t>(count)))
                                  : true;
            i = emit_end;
            if (hit_stop) {
                finish = FinishReason::stop;
                break;
            }
            if (!more) {
                if (yielded >= requested) {
                    finish = FinishReason::length;
                } else if (cancel.is_stop_sequence()) {
                    finish = FinishReason::stop;
                } else {
                    finish = FinishReason::cancelled;
                    cancelled = true;
                }
                break;
            }
            if (cancel.is_requested()) {
                if (cancel.is_stop_sequence()) {
                    finish = FinishReason::stop;
                } else {
                    finish = FinishReason::cancelled;
                    cancelled = true;
                }
                break;
            }
        }
        if (!cancelled && finish == FinishReason::stop && i >= cap) {
            if (cap == room && room < requested && room < static_cast<int>(output.size())) {
                finish = FinishReason::ctx_limit;
            } else if (cap == requested && requested < static_cast<int>(output.size())) {
                finish = FinishReason::length;
            }
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    GenerateStats st;
    st.prompt_tokens = prompt_tokens;
    st.reused_tokens = reused;
    st.cache_created_tokens = cache_created;
    st.generated_tokens = yielded;
    st.prefill_s = std::chrono::duration<double>(t_prefill_end - t0).count();
    st.decode_s = std::chrono::duration<double>(t_end - t_prefill_end).count();
    st.ttft_s = ttft_s > 0.0 ? ttft_s : st.prefill_s;
    st.reuse = reuse;
    st.finish = finish;

    {
        std::lock_guard lock(mu_);
        calls_[call_idx].finish = finish;
        calls_[call_idx].cancelled = cancelled;
        calls_[call_idx].done = true;

        if (!cancelled) {
            last_seq_.assign(prompt.ids.begin(), prompt.ids.end());
            last_seq_.insert(last_seq_.end(), emitted.begin(), emitted.end());
            last_tenant_ns_ = prompt.tenant_ns;
            if (highest_split > 0 && highest_split < prompt_tokens) {
                last_ckpt_seq_.assign(prompt.ids.begin(),
                                      prompt.ids.begin() + static_cast<std::ptrdiff_t>(highest_split));
                last_ckpt_tenant_ns_ = prompt.tenant_ns;
            }
        }

        stats_.used_ctx_tokens = static_cast<int>(last_seq_.size());
        stats_.last_request = st;
    }
    return st;
}

}  // namespace seppia
