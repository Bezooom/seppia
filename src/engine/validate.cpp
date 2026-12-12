#include "engine/validate.h"

#include "core/cuda_check.h"
#include "core/stream.h"
#include "engine/session.h"
#include "engine/options.h"
#include "models/common/model.h"
#include "models/common/registry.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace seppia::validate {
namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{512} << 20;

}  // namespace

LogitsSession::LogitsSession(const Options& options) {
    CUDA_CHECK(cudaSetDevice(options.device_index));

    const gpu::Facts facts = gpu::read(options.device_index);
    const ResolvedOptions resolved = resolve_options(options, facts, free_vram_bytes());

#ifdef NDEBUG
    (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

    register_builtin_models();
    models::RuntimeConfig cfg = make_runtime_config(resolved, facts, false, false);
    cfg.model = models::detect_model(cfg.model_path).config;
    edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr, cfg.model);
    runtime_ = models::open_model(cfg, std::move(edit_plan));
    runtime_->finalize_ctx_and_graphs(fit_ctx_or_throw(
        resolved, k_auto_fit_margin_bytes, "validate::LogitsSession", runtime_->config(),
        runtime_->kv_format()));
}

LogitsSession::~LogitsSession() noexcept {
    if (runtime_) cuda::drain_teardown(runtime_->stream());
}

int LogitsSession::max_ctx_tokens() const noexcept { return runtime_->max_ctx_tokens(); }
int LogitsSession::vocab_size() const noexcept { return runtime_->vocab_size(); }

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

}  // namespace seppia::validate
