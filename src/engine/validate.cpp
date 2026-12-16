#include "engine/validate.h"

#include "core/cuda_check.h"
#include "core/stream.h"
#include "engine/live.h"
#include "engine/options.h"
#include "models/common/model.h"
#include "models/common/registry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::validate {
namespace {

constexpr int k_validate_batch_slots = 4;
constexpr int k_validate_batch_verify_rows = 20;

}  // namespace

LogitsSession::LogitsSession(const Options& options, bool enable_multi_shape) {
    CUDA_CHECK(cudaSetDevice(options.device_index));

    ResolvedOptions resolved{};
    gpu::Facts facts{};
    models::DetectedModel detected{};
    Options plan_opts = options;
    if (enable_multi_shape && plan_opts.max_batch_slots < k_validate_batch_slots) {
        plan_opts.max_batch_slots = k_validate_batch_slots;
    }
    gpu::MemoryPlan plan = plan_engine_memory(plan_opts, false, &resolved, &facts, &detected);
    if (!plan.is_feasible && enable_multi_shape &&
        plan_opts.max_batch_slots != options.max_batch_slots) {
        plan = plan_engine_memory(options, false, &resolved, &facts, &detected);
    }
    if (!plan.is_feasible) {
        throw std::runtime_error("validate::LogitsSession: " + plan.reject_reason);
    }

#ifdef NDEBUG
    (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

    models::RuntimeConfig cfg =
        make_runtime_config(resolved, facts, plan, false, enable_multi_shape);
    cfg.model = detected.config;
    edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr, cfg.model);
    runtime_ = models::open_model(cfg, std::move(edit_plan));

    const models::BatchSpec spec = runtime_->batch_spec();
    const int pt = spec.page_tokens > 0 ? spec.page_tokens : 16;
    const int pages = std::max(16, (plan.fitted_ctx_tokens + pt - 1) / pt);
    if (enable_multi_shape && spec.max_slots >= k_validate_batch_slots &&
        spec.max_spec_verify_rows >= k_validate_batch_verify_rows) {
        models::PoolConfig pool_cfg{};
        pool_cfg.max_slots = k_validate_batch_slots;
        pool_cfg.reserved_kv_pages = pages;
        pool_cfg.initial_kv_pages = pages;
        pool_cfg.checkpoint_slots = 0;
        pool_cfg.max_spec_verify_rows = k_validate_batch_verify_rows;
        runtime_->init_batch_pool(pool_cfg);
        batch_verify_enabled_ = true;
        batch_max_slots_ = pool_cfg.max_slots;
        batch_max_verify_rows_ = pool_cfg.max_spec_verify_rows;
        page_tokens_ = pt;
        reserved_kv_pages_ = pages;
    } else {
        runtime_->finalize_ctx_and_graphs(plan.fitted_ctx_tokens);
        page_tokens_ = pt;
        reserved_kv_pages_ = pages;
    }
}

LogitsSession::~LogitsSession() noexcept {
    if (runtime_) cuda::drain_teardown(runtime_->stream());
}

int LogitsSession::max_ctx_tokens() const noexcept { return runtime_->max_ctx_tokens(); }
int LogitsSession::vocab_size() const noexcept { return runtime_->vocab_size(); }

bool LogitsSession::supports_verify_width(int width) const noexcept {
    return runtime_ && runtime_->has_width(width);
}

bool LogitsSession::supports_batch_verify(int min_slots, int min_verify_rows) const noexcept {
    return runtime_ && batch_verify_enabled_ && batch_max_slots_ >= min_slots &&
           batch_max_verify_rows_ >= min_verify_rows;
}

std::vector<float> LogitsSession::prefill_logits(std::span<const int32_t> ids) {
    if (ids.empty()) {
        throw std::invalid_argument("validate::LogitsSession::prefill_logits: empty prompt");
    }
    if (static_cast<int>(ids.size()) > runtime_->max_ctx_tokens()) {
        throw std::invalid_argument(
            "validate::LogitsSession::prefill_logits: prompt exceeds max_ctx_tokens");
    }
    runtime_->reset_state();
    const models::PrefillRequest req{
        .tokens = ids,
        .images = {},
        .start_pos = 0,
        .record_taps = false,
        .cancel = {},
    };
    const models::PrefillResult res = runtime_->prefill(req, nullptr);
    std::vector<float> out(static_cast<std::size_t>(runtime_->vocab_size()));
    runtime_->copy_logits_to_host(res.last_logits_dev, out);
    return out;
}

std::vector<float> LogitsSession::decode_logits(int32_t token, int pos) {
    if (pos < 0 || pos >= runtime_->max_ctx_tokens()) {
        throw std::invalid_argument("validate::LogitsSession::decode_logits: pos out of range");
    }
    const float* logits_dev = runtime_->decode_logits(token, pos);
    std::vector<float> out(static_cast<std::size_t>(runtime_->vocab_size()));
    runtime_->copy_logits_to_host(logits_dev, out);
    return out;
}

std::vector<std::vector<float>> LogitsSession::verify_width_logits(
    std::span<const int32_t> prompt, std::span<const int32_t> decode_tokens, int width) {
    if (prompt.empty() || decode_tokens.empty() || width <= 0) {
        throw std::invalid_argument("validate::LogitsSession::verify_width_logits: invalid input");
    }
    if (!supports_verify_width(width)) {
        throw std::runtime_error("validate::LogitsSession::verify_width_logits: unsupported width");
    }
    if (static_cast<int>(prompt.size()) + width > runtime_->max_ctx_tokens()) {
        throw std::invalid_argument(
            "validate::LogitsSession::verify_width_logits: sequence exceeds max_ctx_tokens");
    }
    runtime_->reset_state();
    const models::PrefillRequest pre_req{
        .tokens = prompt,
        .images = {},
        .start_pos = 0,
        .record_taps = false,
        .cancel = {},
        .slot_id = 0,
        .page_ids = {},
        .total_seq_tokens = static_cast<int>(prompt.size()),
        .wants_logits = false,
    };
    (void)runtime_->prefill(pre_req, nullptr);

    std::vector<int32_t> step_tokens(static_cast<std::size_t>(width));
    for (int i = 0; i < width; ++i) {
        const std::size_t src_idx =
            std::min(static_cast<std::size_t>(i), decode_tokens.size() - 1u);
        step_tokens[static_cast<std::size_t>(i)] = decode_tokens[src_idx];
    }
    runtime_->set_inputs(step_tokens, static_cast<int>(prompt.size()));
    const float* const logits_dev = runtime_->run_step(width);
    if (logits_dev == nullptr) {
        throw std::runtime_error("validate::LogitsSession::verify_width_logits: null logits");
    }

    const int n_compare = std::min(width, static_cast<int>(decode_tokens.size()));
    const int stride = runtime_->logits_row_stride();
    const std::size_t vocab = static_cast<std::size_t>(runtime_->vocab_size());
    std::vector<std::vector<float>> rows;
    rows.reserve(static_cast<std::size_t>(n_compare));
    for (int r = 0; r < n_compare; ++r) {
        std::vector<float> host_row(vocab);
        runtime_->copy_logits_to_host(
            logits_dev + static_cast<std::size_t>(r) * static_cast<std::size_t>(stride), host_row);
        rows.push_back(std::move(host_row));
    }
    return rows;
}

std::vector<BatchVerifyRow> LogitsSession::verify_batch_rounds_logits(
    std::span<const int32_t> prompt, std::span<const int32_t> decode_tokens, int slots,
    int rows_per_slot, int rounds) {
    if (prompt.empty() || decode_tokens.empty() || slots <= 0 || rows_per_slot < 2 || rounds <= 0) {
        throw std::invalid_argument(
            "validate::LogitsSession::verify_batch_rounds_logits: invalid input");
    }
    const int total_rows = slots * rows_per_slot;
    if (!supports_batch_verify(slots, total_rows)) {
        throw std::runtime_error(
            "validate::LogitsSession::verify_batch_rounds_logits: batch verify pool unavailable");
    }
    const int prompt_len = static_cast<int>(prompt.size());
    const int decode_len = static_cast<int>(decode_tokens.size());
    const int max_seq = prompt_len + rounds * rows_per_slot;
    const int pages_per_slot = (max_seq + page_tokens_ - 1) / page_tokens_ + 1;
    const int total_pages = slots * pages_per_slot;
    if (total_pages > reserved_kv_pages_) {
        throw std::runtime_error(
            "validate::LogitsSession::verify_batch_rounds_logits: insufficient KV pages for batch");
    }
    (void)runtime_->grow_kv_pages(total_pages);

    std::vector<std::vector<int32_t>> slot_pages(static_cast<std::size_t>(slots));
    for (int b = 0; b < slots; ++b) {
        auto& pages = slot_pages[static_cast<std::size_t>(b)];
        pages.resize(static_cast<std::size_t>(pages_per_slot));
        for (int p = 0; p < pages_per_slot; ++p) {
            pages[static_cast<std::size_t>(p)] = b * pages_per_slot + p;
        }
        runtime_->reset_slot(b);
        runtime_->set_slot_pages(b, pages);
        const models::PrefillRequest pre_req{
            .tokens = prompt,
            .images = {},
            .start_pos = 0,
            .record_taps = false,
            .cancel = {},
            .slot_id = b,
            .page_ids = pages,
            .total_seq_tokens = prompt_len,
            .wants_logits = false,
        };
        (void)runtime_->prefill(pre_req, nullptr);
    }

    const int drafts_per_slot = rows_per_slot - 1;
    const std::size_t vocab = static_cast<std::size_t>(runtime_->vocab_size());
    std::vector<int> slot_step(static_cast<std::size_t>(slots), 0);
    std::vector<models::SlotInput> slots_in(static_cast<std::size_t>(slots));
    std::vector<models::SlotSampling> sampling_in(static_cast<std::size_t>(slots));
    std::vector<int32_t> draft_ids(static_cast<std::size_t>(slots * drafts_per_slot), 0);
    std::vector<BatchVerifyRow> out;
    out.reserve(static_cast<std::size_t>(slots * decode_len));

    for (int round = 0; round < rounds; ++round) {
        for (int b = 0; b < slots; ++b) {
            const int cur = slot_step[static_cast<std::size_t>(b)];
            const int anchor_idx = std::min(cur, decode_len - 1);
            models::SlotInput si{};
            si.slot_id = b;
            si.seq_tokens = prompt_len + cur;
            si.token_id = decode_tokens[static_cast<std::size_t>(anchor_idx)];
            si.offset_rows = b * rows_per_slot;
            si.draft_tokens = drafts_per_slot;
            si.new_page_id = -1;
            si.new_logical_page = -1;
            slots_in[static_cast<std::size_t>(b)] = si;

            models::SlotSampling ss{};
            ss.params.temperature = 0.0f;
            ss.logprobs_top_k = 1;
            sampling_in[static_cast<std::size_t>(b)] = ss;

            const int draft_base = b * drafts_per_slot;
            for (int j = 0; j < drafts_per_slot; ++j) {
                const int tok_idx = std::min(cur + 1 + j, decode_len - 1);
                int32_t tok = decode_tokens[static_cast<std::size_t>(tok_idx)];
                if (round == 0 && rounds > 1 && decode_len >= 2 && decode_len <= rows_per_slot &&
                    j == decode_len - 2) {
                    tok = static_cast<int32_t>((static_cast<int64_t>(tok) + 1) %
                                               static_cast<int64_t>(vocab));
                }
                draft_ids[static_cast<std::size_t>(draft_base + j)] = tok;
            }
        }

        models::BatchRequest req{};
        req.bucket_slots = slots;
        req.verify_bucket_rows = total_rows;
        req.active_slots = slots;
        req.total_rows = total_rows;
        req.slots = slots_in;
        req.sampling = sampling_in;
        req.draft_token_ids = draft_ids;
        req.allow_graph = true;

        const models::BatchResult res = runtime_->step_batch(req);
        if (res.logits_dev == nullptr || res.logits_row_stride_elems < static_cast<int64_t>(vocab)) {
            throw std::runtime_error(
                "validate::LogitsSession::verify_batch_rounds_logits: missing batch logits");
        }

        for (int b = 0; b < slots; ++b) {
            if (static_cast<std::size_t>(b) < res.slot_errors.size() &&
                res.slot_errors[static_cast<std::size_t>(b)] != models::SlotError::none) {
                throw std::runtime_error(
                    "validate::LogitsSession::verify_batch_rounds_logits: slot error during batch verify");
            }
            const int cur = slot_step[static_cast<std::size_t>(b)];
            const int max_valid_row =
                (round == 0 && rounds > 1 && decode_len >= 2 && decode_len <= rows_per_slot)
                    ? (decode_len - 1)
                    : rows_per_slot;
            for (int r = 0; r < max_valid_row; ++r) {
                const int step_idx = cur + r;
                if (step_idx >= decode_len) break;
                std::vector<float> host_row(vocab);
                const std::size_t row_off = static_cast<std::size_t>(b * rows_per_slot + r) *
                                            static_cast<std::size_t>(res.logits_row_stride_elems);
                runtime_->copy_logits_to_host(res.logits_dev + row_off, host_row);
                out.push_back(BatchVerifyRow{b, round, step_idx, std::move(host_row)});
            }
            const int accepted =
                (static_cast<std::size_t>(b) < res.slot_accepted_tokens.size() &&
                 res.slot_accepted_tokens[static_cast<std::size_t>(b)] > 0)
                    ? res.slot_accepted_tokens[static_cast<std::size_t>(b)]
                    : 1;
            slot_step[static_cast<std::size_t>(b)] += accepted;
        }
    }

    return out;
}

}  // namespace seppia::validate
