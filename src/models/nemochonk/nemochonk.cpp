#include "models/nemochonk/nemochonk.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "models/common/registry.h"
#include "models/nemochonk/internal.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/mtp.h"
#include "models/nemochonk/state.h"
#include "models/nemochonk/vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <utility>

namespace seppia::models::nemochonk {
namespace {

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<NemochonkRuntime>(cfg, std::move(edit_plan));
}

void report_moe_cache_stats(const Weights& w, Stream stream) noexcept {
    if (stream == nullptr) return;
    kernels::moe::cache::Stats sum{};
    int layers = 0;
    for (const LayerWeights& lw : w.layers) {
        if (!lw.moe.cache.is_backed()) continue;
        kernels::moe::cache::Stats st{};
        if (cudaMemcpyAsync(&st, lw.moe.cache.stats, sizeof(st), cudaMemcpyDeviceToHost, stream) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        cuda::drain_teardown(stream);
        sum.hits += st.hits;
        sum.misses += st.misses;
        ++layers;
    }
    const unsigned long long loads = sum.hits + sum.misses;
    if (layers == 0 || loads == 0) return;
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "nemochonk: moe-cache hit rate %.1f%% (%llu hits, %llu misses, %d layers)",
                  100.0 * static_cast<double>(sum.hits) / static_cast<double>(loads), sum.hits,
                  sum.misses, layers);
    try {
        log::info(msg);
    } catch (...) {
    }
}

}  // namespace

void register_family() { models::register_factory(ArchFamily::nemochonk, &make_runtime); }

NemochonkRuntime::NemochonkRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : default_nano_model_config()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    (void)require_kv_format(cfg_.profile.precision.kv);

    if (edit_plan_.is_active()) {
        if (edit_plan_.kind != edit::Kind::steer) {
            throw std::invalid_argument(
                "nemochonk: --ablate is not supported on NemoChonk models");
        }
        for (const edit::Visit& v : edit_plan_.attn) {
            if (v.is_active()) {
                throw std::invalid_argument(
                    "nemochonk: attention-branch steering is not supported on NemoChonk models");
            }
        }
        for (const edit::Visit& v : edit_plan_.mlp) {
            if (v.has_ablation()) {
                throw std::invalid_argument(
                    "nemochonk: --ablate is not supported on NemoChonk models");
            }
            if (v.has_steer() && v.steer_alpha != 1.0f) {
                throw std::invalid_argument(
                    "nemochonk: only pre-scaled GGUF control vectors are supported");
            }
        }
    }

    weights_ = load_weights(cfg_, model_, stream_.get());
    model_ = weights_->arch.base;

    if (edit_plan_.is_active()) {
        const int n_blocks = static_cast<int>(weights_->layers.size());
        for (int b = 0; b < n_blocks; ++b) {
            if (weights_->layers[static_cast<std::size_t>(b)].ffn == FfnKind::none &&
                edit_plan_.mlp_at(b).is_active()) {
                throw std::invalid_argument(
                    "nemochonk: control vector targets FFN-less GDP block " + std::to_string(b));
            }
        }
    }

    if (weights_->arch.has_vision && cfg_.vision_mode != gpu::VisionMode::off) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = find_vision_weights(cfg_.model_path);
        if (vpath.has_value() && has_vision_weights(*vpath)) {
            const bool allow_res = (cfg_.vision_mode == gpu::VisionMode::resident);
            vision_ = std::make_unique<VisionEncoder>(*vpath, weights_->arch.vision, model_.hidden,
                                                      cfg_.facts, cfg_.profile.precision.paths,
                                                      stream_.get(), allow_res);
        }
    }

    const int pt = kernels::attn::k_kv_page_tokens;
    const int max_ctx = std::max(cfg_.max_ctx_tokens, pt);
    const int res_pages = math::ceil_div(max_ctx, pt);
    const int init_tokens =
        (cfg_.kv_grow && cuda::vmm_supported()) ? std::min(max_ctx, k_kv_grow_init_tokens) : max_ctx;
    const int init_pages = std::clamp(math::ceil_div(init_tokens, pt), 1, res_pages);
    allocate_state_core(max_ctx, 1, res_pages, init_pages, 0);
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&state_->kv_reservoir);
    }
}

NemochonkRuntime::~NemochonkRuntime() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        weights_->spill_moe->abort();
    }
    if (state_ != nullptr) {
        if (state_->prefetch_stream_.get() != nullptr) {
            cuda::drain_teardown(state_->prefetch_stream_.get());
        }
        if (stream_.get() != nullptr) {
            cuda::clear_l2_access_window(stream_.get());
        }
        state_->l2_persist.reset();
    }
    if (stream_.get() != nullptr) {
        step_graphs_.clear(stream_.get());
        if (weights_ != nullptr) {
            report_moe_cache_stats(*weights_, stream_.get());
        }
        cuda::drain_teardown(stream_.get());
    }
}

draft::Kind NemochonkRuntime::drafter_kind_for_path(const std::filesystem::path& path) const {
    return is_nemochonk_mtp_checkpoint(path) ? draft::Kind::mtp : draft::Kind::none;
}

std::size_t NemochonkRuntime::kv_bytes_for(int ctx_tokens) const noexcept {
    const ArchConfig& arch = weights_->arch;
    const KvLayerBytes lb = single_layer_kv_bytes(state_->kv_fmt, ctx_tokens, model_);
    std::size_t total = static_cast<std::size_t>(arch.schedule.num_dsa) * lb.sum();
    if (kv::is_sealed(state_->kv_fmt)) {
        total += static_cast<std::size_t>(arch.schedule.num_dsa) *
                 (2u * kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim) +
                  2u * kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim));
    }
    total += slot_gdp_bytes(arch);
    return total;
}

draft::SharedWeights NemochonkRuntime::shared_drafter_weights() const noexcept {
    return draft::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = model_.vocab_size,
        .image_placeholder_token_id = weights_->arch.vision.image_token_id,
        .embed_on_host = weights_->embed_on_host,
    };
}

std::size_t NemochonkRuntime::finalize_reserve_bytes() const noexcept {
    std::size_t total = 0;
    if (cfg_.use_pruned_unembed) {
        total += state_->pruned_unembed.reserve_bytes(weights_->lm_head, model_.vocab_size);
    }
    try {
        const int chunk = std::clamp(cfg_.profile.prefill_chunk_tokens, 64, 512);
        const std::size_t need = measure_prefill_scratch_bytes(chunk);
        const std::size_t have = state_->prefill_scratch.capacity_bytes();
        if (need > have) total += (need - have);
    } catch (...) {
    }
    return total;
}

SpillStats NemochonkRuntime::spill_stats() const noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        return weights_->spill_moe->stats(false);
    }
    return {};
}

}  // namespace seppia::models::nemochonk
