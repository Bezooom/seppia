#include "engine/plan.h"

#include "core/math.h"
#include "models/common/model.h"
#include "models/common/spec/policy.h"
#include "models/common/spec/suffix.h"
#include "seppia/vram.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace seppia::plan {
namespace {

constexpr int k_min_itl_chunk_tokens = 512;
constexpr int k_itl_chunk_align_tokens = 256;
constexpr std::size_t k_suffix_slot_est_bytes =
    static_cast<std::size_t>(draft::k_slot_suffix_hist_tokens) * (2 * sizeof(int32_t)) +
    static_cast<std::size_t>(draft::k_suffix_buckets) * (sizeof(int32_t) + sizeof(uint32_t));

}  // namespace

PoolPlanResult pool(const PoolPlanInput& in) noexcept {
    PoolPlanResult out{};
    const models::BatchSpec& sp = in.spec;
    const int page_tokens = sp.page_tokens > 0 ? sp.page_tokens : 16;
    const int hw_max_slots = std::clamp(sp.max_slots, 1, models::k_max_active_slots);
    const int req_slots = in.requested_max_batch_slots == 0
                              ? std::clamp(sp.recommended_max_slots, 1, hw_max_slots)
                              : std::clamp(in.requested_max_batch_slots, 1, hw_max_slots);

    const std::size_t avail_vram =
        in.free_vram_bytes > in.vram_reserve_bytes ? (in.free_vram_bytes - in.vram_reserve_bytes) : 0;

    const int target_pages =
        std::max(1, math::ceil_div(std::max(page_tokens, in.target_ctx_tokens), page_tokens));
    int reserved_pages = target_pages;
    if (sp.max_kv_pages > 0) reserved_pages = std::min(reserved_pages, sp.max_kv_pages);

    constexpr int k_default_kv_floor_tokens = 2048;
    const bool has_ckpt_caps = sp.checkpoint_slots > 0 && sp.checkpoint_bytes > 0;
    const int want_base_ckpts =
        has_ckpt_caps
            ? std::min(sp.checkpoint_slots, std::max(1, in.requested_checkpoint_slots))
            : 0;
    const int kv_check_slots = in.requested_max_batch_slots > 0 ? req_slots : 1;
    const std::size_t min_non_kv_reserve = vram::sat_add(
        kv_check_slots > 1 ? static_cast<std::size_t>(kv_check_slots - 1) * sp.slot_state_bytes
                           : std::size_t{0},
        static_cast<std::size_t>(want_base_ckpts) * sp.checkpoint_bytes);
    const std::size_t target_kv_bytes =
        sp.kv_page_bytes > 0
            ? vram::mul_div_floor(static_cast<std::size_t>(reserved_pages), sp.kv_page_bytes, 1)
            : 0;
    int initial_pages = reserved_pages;
    std::size_t kv_budget = 0;
    if (!in.kv_grow) {
        kv_budget = std::min(avail_vram, target_kv_bytes);
        if (sp.kv_page_bytes > 0) {
            const int fit_pages = static_cast<int>(kv_budget / sp.kv_page_bytes);
            reserved_pages = std::min(reserved_pages, std::max(1, fit_pages));
            initial_pages = reserved_pages;
        }
    } else {
        int floor_pages = reserved_pages;
        if (in.kv_initial_mapped_pages > 0) {
            floor_pages = std::min(reserved_pages, std::max(1, in.kv_initial_mapped_pages));
        } else if (vram::sat_add(target_kv_bytes, min_non_kv_reserve) > avail_vram) {
            const int floor_tok = std::min(std::max(page_tokens, in.target_ctx_tokens),
                                           k_default_kv_floor_tokens);
            floor_pages = std::min(reserved_pages,
                                   std::max(1, math::ceil_div(floor_tok, page_tokens)));
        }
        const std::size_t floor_kv_bytes =
            sp.kv_page_bytes > 0
                ? vram::mul_div_floor(static_cast<std::size_t>(floor_pages), sp.kv_page_bytes, 1)
                : 0;
        kv_budget = std::min(avail_vram, floor_kv_bytes);
        if (sp.kv_page_bytes > 0) {
            const int fit_pages = static_cast<int>(kv_budget / sp.kv_page_bytes);
            initial_pages =
                std::min(reserved_pages, std::max(1, std::min(floor_pages, fit_pages)));
        } else {
            initial_pages = floor_pages;
        }
    }
    std::size_t rem_vram = avail_vram - kv_budget;

    const auto floor_verify_bucket = [](int rows) noexcept -> int {
        int best = 0;
        for (int b : models::k_verify_bucket_rows) {
            if (b <= rows) best = b;
        }
        return best;
    };

    const bool has_spec_caps =
        in.use_multi_slot_spec && sp.supports_spec_verify() &&
        (std::min(sp.max_neural_spec_slots, in.draft_caps.max_neural_slots) > 0 ||
         std::min(sp.max_suffix_spec_slots, in.draft_caps.max_suffix_slots) > 0);
    int base_ckpt_slots = 0;
    if (want_base_ckpts > 0 && rem_vram >= sp.checkpoint_bytes) {
        base_ckpt_slots =
            std::min(want_base_ckpts, static_cast<int>(rem_vram / sp.checkpoint_bytes));
        rem_vram -= static_cast<std::size_t>(base_ckpt_slots) * sp.checkpoint_bytes;
    }

    const auto target_verify_rows = [&](int s) noexcept -> int {
        return floor_verify_bucket(std::min(
            sp.max_spec_verify_rows,
            std::max({s * 2, draft::k_batch_max_verify_rows, std::min(128, s + 32)})));
    };
    const auto fit_verify_rows = [&](int s) noexcept -> int {
        return floor_verify_bucket(std::min(
            sp.max_spec_verify_rows,
            std::max(s * 2, std::min(32, draft::k_batch_max_verify_rows))));
    };

    enum class VerifyBudgetTier : uint8_t {
        target = 0,
        fit = 1,
        minimal = 2,
    };

    const auto fit_slots_for = [&](bool reserve_spec, VerifyBudgetTier tier) noexcept -> int {
        if (req_slots <= 1) return 1;
        int best = 1;
        for (int s = 2; s <= req_slots; ++s) {
            std::size_t need = static_cast<std::size_t>(s - 1) * sp.slot_state_bytes;
            if (reserve_spec) {
                const int min_v =
                    tier == VerifyBudgetTier::target
                        ? target_verify_rows(s)
                        : (tier == VerifyBudgetTier::fit
                               ? fit_verify_rows(s)
                               : floor_verify_bucket(
                                     std::min(sp.max_spec_verify_rows, std::max(2, s * 2))));
                need = vram::sat_add(
                    need, static_cast<std::size_t>(min_v) * sp.spec_verify_row_bytes);
                const int n_s =
                    std::min({s, sp.max_neural_spec_slots, in.draft_caps.max_neural_slots});
                if (n_s > 1 && in.draft_caps.neural_slot_bytes > 0) {
                    const std::size_t n_need =
                        static_cast<std::size_t>(n_s - 1) * in.draft_caps.neural_slot_bytes;
                    need = vram::sat_add(need, std::min(n_need, rem_vram / 2));
                }
            } else if (sp.spec_verify_row_bytes > 0) {
                need = vram::sat_add(need, static_cast<std::size_t>(s - 1) * sp.spec_verify_row_bytes);
            }
            if (need <= rem_vram) {
                best = s;
            } else {
                break;
            }
        }
        return best;
    };

    constexpr int k_min_slots_for_target_verify = 8;
    const int target_slot_floor = std::min(req_slots, k_min_slots_for_target_verify);
    const auto pick_spec_slots = [&]() noexcept -> int {
        const int target_slots = fit_slots_for(true, VerifyBudgetTier::target);
        if (target_slots >= target_slot_floor) return target_slots;
        const int fit_slots = fit_slots_for(true, VerifyBudgetTier::fit);
        if (fit_slots > target_slots) return fit_slots;
        if (target_slots > 1) return target_slots;
        return fit_slots_for(true, VerifyBudgetTier::minimal);
    };

    int fitted_slots = 1;
    if (req_slots > 1) {
        const int min_wanted_slots = in.requested_max_batch_slots > 0 ? req_slots : 2;
        if (has_spec_caps) {
            fitted_slots = pick_spec_slots();
            if (fitted_slots < min_wanted_slots) {
                fitted_slots =
                    std::max(fitted_slots, fit_slots_for(true, VerifyBudgetTier::minimal));
            }
        }
        if (fitted_slots < min_wanted_slots) {
            fitted_slots = std::max(fitted_slots, fit_slots_for(false, VerifyBudgetTier::minimal));
        }
        if (fitted_slots < min_wanted_slots && sp.slot_state_bytes > 0 &&
            rem_vram >= sp.slot_state_bytes) {
            const std::size_t max_by_slot = 1 + (rem_vram / sp.slot_state_bytes);
            fitted_slots =
                std::max(fitted_slots, std::min(req_slots, static_cast<int>(max_by_slot)));
        }
    }

    const std::size_t extra_slot_bytes =
        fitted_slots > 1 ? static_cast<std::size_t>(fitted_slots - 1) * sp.slot_state_bytes : 0;
    rem_vram = rem_vram > extra_slot_bytes ? (rem_vram - extra_slot_bytes) : 0;

    int fitted_verify_rows = 0;
    int fitted_neural_slots = 0;
    int fitted_suffix_slots = 0;
    if (fitted_slots > 1 && has_spec_caps) {
        const int cap_neural =
            std::min({fitted_slots, sp.max_neural_spec_slots, in.draft_caps.max_neural_slots});
        const int cap_suffix =
            std::min({fitted_slots, sp.max_suffix_spec_slots, in.draft_caps.max_suffix_slots});
        const int want_verify_rows = target_verify_rows(fitted_slots);
        const std::size_t spec_avail = rem_vram;
        const std::size_t neural_hint =
            (cap_neural > 1 && in.draft_caps.neural_slot_bytes > 0)
                ? std::min(static_cast<std::size_t>(cap_neural - 1) * in.draft_caps.neural_slot_bytes,
                           spec_avail / 2)
                : 0;
        const std::size_t verify_vram =
            spec_avail > neural_hint ? (spec_avail - neural_hint) : spec_avail;

        fitted_verify_rows = want_verify_rows;
        if (sp.spec_verify_row_bytes > 0) {
            const int max_rows_by_vram = static_cast<int>(verify_vram / sp.spec_verify_row_bytes);
            if (max_rows_by_vram < fitted_verify_rows) {
                fitted_verify_rows = max_rows_by_vram;
            }
        }
        fitted_verify_rows = floor_verify_bucket(fitted_verify_rows);
        if (fitted_verify_rows < fit_verify_rows(fitted_slots)) {
            out.spec_verify_vram_clamped = true;
        }
        std::size_t used_verify = 0;
        if (fitted_verify_rows < 2) {
            if (want_verify_rows >= 2) out.spec_verify_vram_clamped = true;
            fitted_verify_rows = 0;
        } else {
            used_verify = static_cast<std::size_t>(fitted_verify_rows) * sp.spec_verify_row_bytes;
            rem_vram = rem_vram > used_verify ? (rem_vram - used_verify) : 0;
        }

        if (fitted_verify_rows > 0 && cap_neural > 0) {
            fitted_neural_slots = cap_neural;
            if (in.draft_caps.neural_slot_bytes > 0 && fitted_neural_slots > 1) {
                const int max_neural_by_vram =
                    1 + static_cast<int>(rem_vram / in.draft_caps.neural_slot_bytes);
                if (max_neural_by_vram < fitted_neural_slots) {
                    fitted_neural_slots = std::max(1, max_neural_by_vram);
                    out.spec_verify_vram_clamped = true;
                }
            }
            if (fitted_neural_slots > 1 && in.draft_caps.neural_slot_bytes > 0) {
                const std::size_t used_neural =
                    static_cast<std::size_t>(fitted_neural_slots - 1) * in.draft_caps.neural_slot_bytes;
                rem_vram = rem_vram > used_neural ? (rem_vram - used_neural) : 0;
            }
        }

        if (fitted_verify_rows > 0 && cap_suffix > 0) {
            fitted_suffix_slots = cap_suffix;
            const std::size_t ram_usable =
                in.host_ram_available_bytes > in.host_ram_headroom_bytes
                    ? (in.host_ram_available_bytes - in.host_ram_headroom_bytes)
                    : 0;
            if (in.host_ram_available_bytes > 0) {
                const int max_suffix_by_ram =
                    static_cast<int>(ram_usable / std::max<std::size_t>(k_suffix_slot_est_bytes, 1));
                if (max_suffix_by_ram < fitted_suffix_slots) {
                    fitted_suffix_slots = std::max(0, max_suffix_by_ram);
                    out.suffix_slots_ram_clamped = true;
                }
            }
        }
        if (fitted_neural_slots == 0 && fitted_suffix_slots == 0) {
            fitted_verify_rows = 0;
            rem_vram = vram::sat_add(rem_vram, used_verify);
        }
    }

    int ckpt_slots = base_ckpt_slots;
    if (fitted_slots > 1 && has_ckpt_caps && ckpt_slots < sp.checkpoint_slots &&
        rem_vram >= sp.checkpoint_bytes) {
        const int extra_cap = sp.checkpoint_slots - ckpt_slots;
        const std::size_t extra_budget = std::max(sp.checkpoint_bytes, rem_vram / 2);
        const int extra_ckpts =
            std::min(extra_cap, static_cast<int>(extra_budget / sp.checkpoint_bytes));
        ckpt_slots += extra_ckpts;
        rem_vram -= static_cast<std::size_t>(extra_ckpts) * sp.checkpoint_bytes;
    }

    out.pool.max_slots = fitted_slots;
    out.pool.reserved_kv_pages = std::max(1, reserved_pages);
    out.pool.initial_kv_pages = std::clamp(initial_pages, 1, out.pool.reserved_kv_pages);
    out.pool.checkpoint_slots = ckpt_slots;
    out.pool.max_spec_verify_rows = fitted_verify_rows;
    out.fitted_neural_slots = fitted_neural_slots;
    out.fitted_suffix_slots = fitted_suffix_slots;
    return out;
}

PoolPlanResult init_runtime_pool(models::ModelRuntime& runtime, draft::Drafter* drafter,
                                 const RuntimePoolOptions& opts) {
    PoolPlanInput plan_in{};
    plan_in.spec = runtime.batch_spec();
    if (const char* const spec_err = models::validate_batch_spec(plan_in.spec);
        spec_err != nullptr) {
        throw std::invalid_argument(std::string("plan::init_runtime_pool: invalid BatchSpec: ") +
                                    spec_err);
    }
    if (opts.plan_recommended_max_slots > 0) {
        plan_in.spec.recommended_max_slots =
            std::min(plan_in.spec.recommended_max_slots, opts.plan_recommended_max_slots);
    }
    plan_in.draft_caps = drafter ? drafter->slot_caps() : draft::SlotCaps{};
    plan_in.requested_max_batch_slots = opts.requested_max_batch_slots;
    plan_in.target_ctx_tokens = opts.target_ctx_tokens;
    plan_in.free_vram_bytes = opts.free_vram_bytes;
    plan_in.vram_reserve_bytes =
        vram::sat_add(opts.vram_floor_bytes, runtime.finalize_reserve_bytes());
    plan_in.host_ram_available_bytes = opts.host_ram_available_bytes;
    plan_in.kv_grow = opts.kv_grow;
    plan_in.use_multi_slot_spec = opts.use_multi_slot_spec;
    plan_in.kv_initial_mapped_pages = opts.kv_initial_mapped_pages;

    const PoolPlanResult res = pool(plan_in);
    runtime.init_batch_pool(res.pool);
    if (drafter != nullptr) {
        drafter->init_slots(res.fitted_neural_slots, res.fitted_suffix_slots, runtime.stream());
    }
    return res;
}

void validate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
              int max_ctx_tokens, int prefill_chunk_tokens, bool has_vision,
              const image::GridSpec& vision_grid, bool supports_logprobs,
              bool allow_sliced_vision) {
    if (prompt.ids.empty()) {
        throw std::invalid_argument("plan::validate: prompt is empty");
    }
    if (max_new_tokens < 0) {
        throw std::invalid_argument("plan::validate: max_new_tokens must be non-negative");
    }
    const int prompt_tokens = static_cast<int>(prompt.ids.size());
    if (prompt_tokens >= max_ctx_tokens) {
        throw std::invalid_argument("plan::validate: prompt of " + std::to_string(prompt_tokens) +
                                    " tokens does not fit max_ctx " +
                                    std::to_string(max_ctx_tokens));
    }
    if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.0f) {
        throw std::invalid_argument("plan::validate: temperature must be finite and >= 0");
    }
    if (!std::isfinite(sampling.top_p) || sampling.top_p <= 0.0f || sampling.top_p > 1.0f) {
        throw std::invalid_argument("plan::validate: top_p must be in (0, 1]");
    }
    if (!std::isfinite(sampling.min_p) || sampling.min_p < 0.0f || sampling.min_p > 1.0f) {
        throw std::invalid_argument("plan::validate: min_p must be in [0, 1]");
    }
    if (sampling.logprobs && !supports_logprobs) {
        throw std::invalid_argument("plan::validate: logprobs is not supported by this model");
    }

    if (!prompt.images.empty() && !has_vision) {
        throw std::invalid_argument("plan::validate: prompt has images but vision is disabled");
    }
    int64_t prev_end = 0;
    int64_t total_img_tokens = 0;
    for (const PromptImage& img : prompt.images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 ||
            img.rgb->size() != static_cast<std::size_t>(img.height_px) *
                                   static_cast<std::size_t>(img.width_px) * 3) {
            throw std::invalid_argument("plan::validate: invalid prompt image dimensions");
        }
        const int img_toks = vision_grid.tokens(img.height_px, img.width_px);
        if (img_toks <= 0) {
            throw std::invalid_argument("plan::validate: invalid prompt image token count");
        }
        if (!allow_sliced_vision && prefill_chunk_tokens > 0 && img_toks > prefill_chunk_tokens) {
            throw std::invalid_argument(
                "plan::validate: single prompt image exceeds prefill_chunk_tokens");
        }
        if (img.token_pos < prev_end || static_cast<int64_t>(img.token_pos) + img_toks > prompt_tokens) {
            throw std::invalid_argument("plan::validate: prompt images overlap or out of bounds");
        }
        prev_end = static_cast<int64_t>(img.token_pos) + img_toks;
        total_img_tokens += img_toks;
    }

    int64_t negative_count = 0;
    for (int32_t id : prompt.ids) {
        if (id < 0) ++negative_count;
    }
    bool covered = (negative_count == total_img_tokens);
    for (const PromptImage& img : prompt.images) {
        const int img_toks = vision_grid.tokens(img.height_px, img.width_px);
        for (int k = 0; covered && k < img_toks; ++k) {
            covered = prompt.ids[static_cast<std::size_t>(img.token_pos + k)] < 0;
        }
    }
    if (!covered) {
        throw std::invalid_argument(
            "plan::validate: negative token ids do not match prompt image spans");
    }
}

bool can_admit(const KvPoolStats& stats, int page_tokens, int unmatched_tokens, int headroom_tokens,
               double max_active_kv_ratio) noexcept {
    if (stats.active_slots >= stats.max_slots || page_tokens <= 0) return false;
    const int need_tokens = std::max(0, unmatched_tokens) + std::max(0, headroom_tokens);
    const int need_pages = math::ceil_div(need_tokens, page_tokens);
    const int avail_pages = stats.free_pages + stats.cached_unpinned_pages;
    if (avail_pages < need_pages) return false;
    if (stats.active_slots > 0 && stats.mapped_pages > 0) {
        const double ratio =
            static_cast<double>(stats.active_pages) / static_cast<double>(stats.mapped_pages);
        if (ratio >= max_active_kv_ratio) return false;
    }
    return true;
}

int32_t slot(int max_slots, std::span<const bool> slot_occupied) noexcept {
    const int n = std::min(max_slots, static_cast<int>(slot_occupied.size()));
    for (int i = 0; i < n; ++i) {
        if (!slot_occupied[static_cast<std::size_t>(i)]) return i;
    }
    return -1;
}

int chunk_tokens(const ChunkInput& in) noexcept {
    const int rem = in.prompt_tokens - in.start_pos;
    if (rem <= 0) return 0;
    const int base_cap = std::max(1, in.prefill_chunk_tokens);
    int cap = base_cap;
    if (in.active_decode_slots >= 1) {
        if (in.itl_target_ms > 0 && std::isfinite(in.measured_prefill_tok_s) &&
            in.measured_prefill_tok_s > 0.0) {
            const int raw = static_cast<int>(
                (static_cast<double>(in.itl_target_ms) * in.measured_prefill_tok_s) / 1000.0);
            const int aligned = (raw / k_itl_chunk_align_tokens) * k_itl_chunk_align_tokens;
            cap = std::clamp(aligned, std::min(k_min_itl_chunk_tokens, base_cap), base_cap);
        } else if (in.active_decode_slots >= 4) {
            cap = std::min(base_cap, 1024);
        }
    }

    int end = std::min(in.prompt_tokens, in.start_pos + cap);
    for (const PromptImage& img : in.images) {
        const int img_toks = in.vision_grid.tokens(img.height_px, img.width_px);
        if (img_toks <= 0) continue;
        const int img_start = img.token_pos;
        const int img_end = img.token_pos + img_toks;
        if (img_start < end && end < img_end) {
            if (in.allow_sliced_vision) {
                if (img_toks <= cap) {
                    if (img_start > in.start_pos) {
                        end = img_start;
                    } else {
                        end = std::min(in.prompt_tokens, img_end);
                    }
                }
            } else if (img_start > in.start_pos) {
                end = img_start;
            } else {
                end = std::min(in.prompt_tokens, img_end);
            }
            break;
        }
    }
    return std::max(1, end - in.start_pos);
}

bool should_yield(int active_remaining_tokens, int waiting_min_tokens, int yields_so_far,
                  int max_yields) noexcept {
    if (yields_so_far >= max_yields) return false;
    if (active_remaining_tokens <= 0 || waiting_min_tokens <= 0) return false;
    return waiting_min_tokens * 2 < active_remaining_tokens;
}

int32_t victim(std::span<const KvSlotSnapshot> active_slots) noexcept {
    if (active_slots.size() <= 1) return -1;
    int32_t newest_slot = -1;
    uint64_t newest_order = 0;
    for (const KvSlotSnapshot& s : active_slots) {
        if (newest_slot < 0 || s.admit_order > newest_order) {
            newest_slot = s.slot_id;
            newest_order = s.admit_order;
        }
    }
    return newest_slot;
}

std::vector<int32_t> resume_penalties(std::span<const int32_t> prompt_ids,
                                      std::span<const int32_t> committed_gen,
                                      int repeat_last_n) {
    std::vector<int32_t> out;
    if (repeat_last_n == -1) {
        out.reserve(prompt_ids.size() + committed_gen.size());
        out.insert(out.end(), prompt_ids.begin(), prompt_ids.end());
        out.insert(out.end(), committed_gen.begin(), committed_gen.end());
    } else if (repeat_last_n == 0) {
        out.assign(committed_gen.begin(), committed_gen.end());
    } else if (repeat_last_n > 0) {
        const std::size_t keep =
            std::min(committed_gen.size(), static_cast<std::size_t>(repeat_last_n));
        out.assign(committed_gen.end() - static_cast<std::ptrdiff_t>(keep), committed_gen.end());
    }
    return out;
}

}  // namespace seppia::plan
