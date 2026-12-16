#include "seppia/engine.h"

#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/stream.h"
#include "engine/options.h"
#include "engine/session.h"
#include "image/image.h"
#include "kernels/blas/blas.h"
#include "models/common/dflash2.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/inkling2/inkling2.h"
#include "models/qwen4/qwen4.h"
#include "seppia/memory_plan.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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
                                          const gpu::MemoryPlan& memory_plan,
                                          bool allow_pruned_unembed, bool enable_spec) {
    models::RuntimeConfig cfg{};
    cfg.model_path = resolved.options.model_path;
    cfg.vision_path = resolved.options.vision_path;
    cfg.ple_path = resolved.options.ple_path;
    cfg.ple_io = resolved.options.ple_io;
    cfg.ple_cache_bytes = resolved.options.ple_cache_bytes;
    cfg.loras.reserve(resolved.options.loras.size());
    for (const LoraAdapterSpec& lora : resolved.options.loras) {
        cfg.loras.emplace_back(lora.path, lora.strength);
    }
    cfg.vision_mode = memory_plan.vision_mode;
    cfg.model = ModelConfig{};
    cfg.facts = facts;
    cfg.profile = resolved.profile;
    cfg.profile.precision.kv = memory_plan.resolved_kv_format;
    cfg.profile.is_embed_host = memory_plan.is_embed_host;
    cfg.profile.vision_mode = memory_plan.vision_mode;
    cfg.policy = resolved.weight_policy;
    cfg.memory_plan = memory_plan;
    const int ctx_tokens =
        memory_plan.fitted_ctx_tokens > 0 ? memory_plan.fitted_ctx_tokens : resolved.profile.ctx.tokens;
    cfg.max_ctx_tokens = ctx_tokens;
    cfg.cap_ctx_tokens = ctx_tokens;
    cfg.use_cuda_graphs = resolved.options.use_cuda_graphs;
    cfg.use_pruned_unembed = allow_pruned_unembed;
    cfg.kv_grow = resolved.options.kv_grow;
    if (cfg.kv_grow && !cuda::vmm_supported()) {
        cfg.kv_grow = false;
        static std::once_flag vmm_warn_once;
        std::call_once(vmm_warn_once, [] {
            log::info("cuda: VMM unavailable on device (e.g. Windows TCC); disabling --kv-grow "
                      "and using contiguous cudaMalloc fallback");
        });
        perf::state().note("vmm_fallback",
                           "cuda: VMM unavailable on device; disabled --kv-grow");
    }
    cfg.enable_spec = enable_spec;
    cfg.extra_weights = resolved.options.extra_weights;
    cfg.verify_pack = resolved.options.verify_pack;
    return cfg;
}

gpu::MemoryPlan plan_engine_memory(const Options& options, bool enable_spec,
                                   ResolvedOptions* resolved_out, gpu::Facts* facts_out,
                                   models::DetectedModel* detected_out) {
    validate_options(options);
    kernels::blas::prewarm(options.device_index);

    std::vector<gpu::DeviceSnapshot> devices;
    devices.reserve(1 + options.peer_gpu_ids.size());
    devices.push_back(gpu::snapshot_device(options.device_index, options.device_index, true));
    for (int pid : options.peer_gpu_ids) {
        devices.push_back(gpu::snapshot_device(pid, options.device_index, false));
    }
    const gpu::HostSnapshot host{
        .mem = os::host_mem_info(),
        .pinned_bytes = cuda::PinnedHost::total_pinned_bytes(),
        .pin_limit_bytes = os::host_pin_limit_bytes(),
        .pin_headroom_bytes = os::host_pin_headroom_bytes(),
        .page_bytes = os::page_size_bytes(),
        .has_pin_limit_override = os::has_host_pin_limit_override(),
        .is_windows = os::k_is_windows,
    };

    ResolvedOptions resolved = resolve_options(options, devices[0].facts);
    register_builtin_models();
    const models::DetectedModel detected = models::detect_model(options.model_path);
    const bool wants_drafter = enable_spec && resolved.profile.drafter != draft::Kind::none;

    std::vector<std::pair<std::filesystem::path, float>> probe_loras;
    probe_loras.reserve(options.loras.size());
    for (const LoraAdapterSpec& lora : options.loras) {
        probe_loras.emplace_back(lora.path, lora.strength);
    }
    const models::FootprintProbeInput probe_in{
        .model_path = options.model_path,
        .vision_path = options.vision_path,
        .ple_path = options.ple_path,
        .loras = std::move(probe_loras),
        .config = detected.config,
        .profile = resolved.profile,
        .has_drafter = wants_drafter,
    };
    const gpu::ModelFootprint footprint = models::probe_footprint(detected, probe_in);
    gpu::PlanRequest req = build_plan_request(resolved, wants_drafter);
    if (req.kv_grow && !cuda::vmm_supported(options.device_index)) req.kv_grow = false;

    const gpu::MemoryPlan plan = gpu::plan_memory(devices, host, footprint, req);
    resolved.profile.is_embed_host = plan.is_embed_host;
    resolved.profile.vision_mode = plan.vision_mode;
    resolved.profile.precision.kv = plan.resolved_kv_format;
    resolved.weight_policy =
        weights::resolve(resolved.profile.precision.dense, plan.is_embed_host, options.weight_overrides);

    if (resolved_out != nullptr) *resolved_out = std::move(resolved);
    if (facts_out != nullptr) *facts_out = devices[0].facts;
    if (detected_out != nullptr) *detected_out = detected;
    return plan;
}

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}



void validate_prompt_images(const Prompt& prompt, bool has_vision, int tile_px) {
    if (!prompt.images.empty() && !has_vision) {
        throw std::invalid_argument("LiveEngine::generate: prompt has images but vision is disabled");
    }
    const int64_t n = static_cast<int64_t>(prompt.ids.size());
    int64_t end = 0;
    int64_t total_img_tokens = 0;
    for (const PromptImage& img : prompt.images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 ||
            img.rgb->size() != static_cast<std::size_t>(img.height_px) *
                                   static_cast<std::size_t>(img.width_px) * 3) {
            throw std::invalid_argument("LiveEngine::generate: invalid prompt image dimensions");
        }
        const int tokens = image::tokens(img.height_px, img.width_px, tile_px);
        if (img.token_pos < end || static_cast<int64_t>(img.token_pos) + tokens > n) {
            throw std::invalid_argument("LiveEngine::generate: prompt images overlap or out of bounds");
        }
        end = static_cast<int64_t>(img.token_pos) + tokens;
        total_img_tokens += tokens;
    }

    int64_t negative_count = 0;
    for (int32_t id : prompt.ids) {
        if (id < 0) ++negative_count;
    }
    bool covered = negative_count == total_img_tokens;
    for (const PromptImage& img : prompt.images) {
        const int tokens = image::tokens(img.height_px, img.width_px, tile_px);
        for (int k = 0; covered && k < tokens; ++k) {
            covered = prompt.ids[static_cast<std::size_t>(img.token_pos + k)] < 0;
        }
    }
    if (!covered) {
        throw std::invalid_argument(
            "LiveEngine::generate: negative token ids do not match prompt image spans");
    }
}

std::string derive_model_id(std::string_view family, edit::Kind edit_kind) {
    const std::string base = (family == "qwen4") ? "qwen4-35b-a3b" : "inkling-2-mini";
    if (edit_kind == edit::Kind::ablation || edit_kind == edit::Kind::combined) {
        return base + "-abliterated";
    }
    return base;
}

class LiveEngine final : public Engine {
  public:
    explicit LiveEngine(const Options& options) {
        Engine::device_index_ = options.device_index;
        const auto t_start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaSetDevice(device_index_));

        ResolvedOptions resolved{};
        gpu::Facts facts{};
        models::DetectedModel detected{};
        const gpu::MemoryPlan plan =
            plan_engine_memory(options, true, &resolved, &facts, &detected);
        if (!plan.is_feasible) {
            throw std::runtime_error("open_engine: " + plan.reject_reason);
        }
        if (plan.is_embed_host && !options.overrides.is_embed_host.has_value()) {
            perf::state().note_engine("auto_embed_host",
                                      "embeddings placed on pinned host RAM by memory planner");
        }

#ifdef NDEBUG
        (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

        models::RuntimeConfig cfg = make_runtime_config(
            resolved, facts, plan, resolved.options.use_pruned_unembed,
            resolved.profile.drafter != draft::Kind::none);
        cfg.model = detected.config;
        edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr, cfg.model);
        runtime_ = models::open_model(cfg, std::move(edit_plan));

        const draft::SharedWeights shared_weights = runtime_->shared_drafter_weights();
        draft::Settings draft_settings = resolved.options.drafter;
        const std::optional<draft::Kind> requested = resolved.options.overrides.drafter;
        const bool wants_dflash2 =
            !requested || *requested == draft::Kind::dflash2 || *requested == draft::Kind::hybrid;
        if (!draft_settings.weights_path.has_value() && wants_dflash2) {
            draft_settings.weights_path = find_dflash2(resolved.options.model_path);
        }
        const bool has_dflash2_path = draft_settings.weights_path.has_value() &&
                                      dflash2::is_dflash2_checkpoint(*draft_settings.weights_path);
        const bool has_native_mtp = runtime_->has_native_mtp();
        draft::Kind drafter_kind = resolved.profile.drafter;
        if (!requested && has_dflash2_path && drafter_kind != draft::Kind::none) {
            drafter_kind =
                draft_settings.has_dflash2_suffix ? draft::Kind::hybrid : draft::Kind::dflash2;
        }
        if (runtime_->family_name() != "inkling2" && !requested) {
            if (has_dflash2_path) {
                drafter_kind =
                    draft_settings.has_dflash2_suffix ? draft::Kind::hybrid : draft::Kind::dflash2;
            } else if (has_native_mtp) {
                drafter_kind = draft::Kind::mtp;
            } else if (drafter_kind == draft::Kind::dspark ||
                       drafter_kind == draft::Kind::hybrid ||
                       drafter_kind == draft::Kind::mtp) {
                drafter_kind = draft::Kind::none;
            }
        }
        if (draft_settings.suffix_corpus_path.has_value() &&
            (drafter_kind == draft::Kind::dflash2 || drafter_kind == draft::Kind::dspark ||
             drafter_kind == draft::Kind::mtp)) {
            drafter_kind = draft::Kind::hybrid;
        }
        if (shared_weights.embed.data == nullptr &&
            (drafter_kind == draft::Kind::dspark || drafter_kind == draft::Kind::dflash2 ||
             drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::hybrid)) {
            drafter_kind = draft::Kind::none;
        }
        if (resolved.options.overrides.draft.has_value()) {
            draft_settings.weight_format = *resolved.options.overrides.draft;
        } else if (drafter_kind == draft::Kind::dflash2 ||
                   (drafter_kind == draft::Kind::hybrid && has_dflash2_path)) {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::bf16)
                    ? weights::DenseFormat::bf16
                    : weights::DenseFormat::int8;
        } else {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::int8)
                    ? weights::DenseFormat::int8
                    : weights::DenseFormat::bf16;
        }
        const bool use_native_mtp =
            has_native_mtp &&
            (drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::dspark ||
             (drafter_kind == draft::Kind::hybrid && !has_dflash2_path));
        const int draft_ctx = plan.fitted_ctx_tokens;
        std::size_t draft_reserve_bytes = runtime_->finalize_reserve_bytes();
        if (!plan.cards.empty()) {
            draft_reserve_bytes += plan.cards[0].vram_floor_bytes;
        }
        if (!resolved.options.kv_grow) {
            draft_reserve_bytes +=
                kv::total_bytes(runtime_->kv_format(), draft_ctx, runtime_->config());
        }
        draft_settings.vram_reserve_bytes = draft_reserve_bytes;
        if (drafter_kind != draft::Kind::none) {
            log::progress("load", "done=0 total=0 label=" +
                                      std::string(draft::name_of(drafter_kind)) + " drafter");
        }
        if (use_native_mtp) {
            drafter_ = runtime_->make_native_drafter(drafter_kind, draft_settings, draft_ctx);
        } else {
            drafter_ = draft::make(drafter_kind, draft_settings, facts,
                                   resolved.options.use_cuda_graphs, resolved.options.model_path,
                                   &shared_weights, draft_ctx, runtime_->stream());
        }
        runtime_->bind_drafter(drafter_.get());

        log::progress("load", "done=0 total=0 label=warmup");
        runtime_->finalize_ctx_and_graphs(plan.fitted_ctx_tokens);

        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        gpu::Precision precision = resolved.profile.precision;
        if (!resolved_policy.w13_expert.empty()) precision.w13_expert = resolved_policy.w13_expert[0];
        if (!resolved_policy.w2_expert.empty()) precision.w2_expert = resolved_policy.w2_expert[0];
        if (!resolved_policy.wproj.empty()) precision.dense = resolved_policy.wproj[0];
        precision.kv = runtime_->kv_format();
        kv_format_ = precision.kv;

        tier::Fingerprint fp{};
        fp.model_hash = runtime_->model_hash();
        fp.policy_hash = weights::hash(resolved_policy);
        fp.edit_hash = runtime_->edit_plan().hash;
        fp.drafter_hash = drafter_ ? drafter_->fingerprint_hash() : 0;
        fp.kv_format = kv_format_;
        fingerprint_ = fp;

        std::size_t drafter_ckpt_bytes = 0;
        if (drafter_) {
            for (const ConstDeviceSpan& sp : drafter_->checkpoint_read_spans()) {
                drafter_ckpt_bytes += sp.packed_bytes();
            }
        }
        const std::size_t full_snapshot_bytes =
            runtime_->checkpoint_bytes() + runtime_->full_rows_bytes(runtime_->max_ctx_tokens()) +
            drafter_ckpt_bytes;
        tier::Settings tier_settings = resolved.options.tier;
        if (tier_settings.host_mode == tier::HostMode::auto_size) {
            tier_settings.planned_host_budget_bytes = plan.host_kv_budget_bytes;
        }
        store_ = tier::make(tier_settings, fp, full_snapshot_bytes);
        session_ = std::make_unique<Session>(*runtime_, drafter_.get(), store_.get(),
                                             resolved.options.tier.min_park_tokens);

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        model_id_ = derive_model_id(runtime_->family_name(), runtime_->edit_plan().kind);

        LiveStats st{};
        st.model_id = model_id_;
        st.gpu_name = std::string(facts.name.data());
        st.gpu_cc = facts.cc();
        st.gpu_sms = facts.sms;
        st.vram_used_bytes = total_bytes - free_bytes;
        st.vram_total_bytes = total_bytes;
        st.ready_s = seconds_since(t_start);
        st.precision_name = gpu::describe(precision);
        if (resolved_policy.head == weights::DenseFormat::exl3) {
            st.precision_name.append(" head=exl3");
        }
        st.dense_summary = weights::summarize(resolved_policy);
        st.kv_format = kv_format_;
        st.kv_bytes = kv::total_bytes(kv_format_, runtime_->max_ctx_tokens(), runtime_->config());
        st.max_ctx_tokens = runtime_->max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        st.drafter = drafter_ ? drafter_->kind() : draft::Kind::none;
        if (drafter_) {
            st.drafter_label = std::string(drafter_->display_name());
            st.drafter_workspace_bytes = drafter_->workspace_bytes();
        }
        st.drafter_min_confidence = resolved.options.drafter.min_confidence;
        const models::KvMemoryStats kv_mem = runtime_->kv_memory_stats();
        st.kv_vmm_committed_bytes = kv_mem.committed_bytes;
        st.kv_vmm_reserved_bytes = kv_mem.reserved_bytes;
        st.edit_kind = runtime_->edit_plan().kind;
        st.has_vision = runtime_->has_vision();
        st.batch_size_max = 1;
        st.active_loras.reserve(resolved.options.loras.size());
        for (const LoraAdapterSpec& lora : resolved.options.loras) {
            st.active_loras.push_back(LoraAdapterInfo{
                .id = lora.id.empty() ? os::path_utf8(lora.path.stem()) : lora.id,
                .path_utf8 = os::path_utf8(lora.path),
                .strength = lora.strength,
                .mode = lora.mode,
            });
        }
        st.parking = store_ ? store_->stats() : tier::Stats{};

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
    }

    ~LiveEngine() noexcept override {
        (void)cudaSetDevice(device_index_);
        if (runtime_) cuda::drain_teardown(runtime_->stream());
    }

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return runtime_->max_ctx_tokens(); }
    bool has_vision() const noexcept override { return runtime_->has_vision(); }
    bool supports_logprobs() const noexcept override { return runtime_->supports_logprobs(); }
    int vision_tile_px() const noexcept override { return runtime_->vision_tile_px(); }

    std::size_t resident_vram_bytes() const noexcept override {
        std::lock_guard lock(stats_mu_);
        return parked_ ? 0 : cached_stats_.vram_used_bytes;
    }

    bool is_parked() const noexcept override {
        std::lock_guard lock(stats_mu_);
        return parked_;
    }

    bool sleep_to_ram(std::size_t ram_floor_bytes) override {
        {
            std::lock_guard lock(stats_mu_);
            if (parked_) return true;
        }
        CUDA_CHECK(cudaSetDevice(device_index_));
        if (runtime_) cuda::drain_teardown(runtime_->stream());
        if (session_) session_->forget_state();
        if (!runtime_ || !runtime_->sleep_to_ram(ram_floor_bytes)) {
            perf::state().note("ram_park_unsupported",
                               "model runtime does not support VMM RAM parking");
            return false;
        }
        if (drafter_ && !drafter_->sleep_to_ram(ram_floor_bytes)) {
            (void)runtime_->wake_from_ram();
            perf::state().note("ram_park_unsupported",
                               "drafter does not support VMM RAM parking");
            return false;
        }
        {
            std::lock_guard lock(stats_mu_);
            parked_ = true;
        }
        refresh_vram_cache();
        return true;
    }

    bool wake_from_ram() override {
        {
            std::lock_guard lock(stats_mu_);
            if (!parked_) return true;
        }
        CUDA_CHECK(cudaSetDevice(device_index_));
        if (!runtime_ || !runtime_->wake_from_ram()) return false;
        if (drafter_ && !drafter_->wake_from_ram()) {
            (void)runtime_->sleep_to_ram(0);
            return false;
        }
        {
            std::lock_guard lock(stats_mu_);
            parked_ = false;
        }
        refresh_vram_cache();
        return true;
    }

    void clear_caches(tier::TierMask mask = tier::TierMask::all) override {
        CUDA_CHECK(cudaSetDevice(device_index_));
        if (runtime_) cuda::drain_teardown(runtime_->stream());
        if (tier::has_tier(mask, tier::TierMask::l1_vram)) {
            if (session_) session_->forget_state();
            if (runtime_) runtime_->clear_caches();
            if (drafter_) drafter_->clear_caches();
        }
        if (store_ && (tier::has_tier(mask, tier::TierMask::l2_ram) ||
                       tier::has_tier(mask, tier::TierMask::l3_disk))) {
            store_->clear(mask);
        }
        refresh_vram_cache();
    }

    LiveStats live_stats() const override {
        LiveStats out;
        {
            std::lock_guard lock(stats_mu_);
            out = cached_stats_;
        }
        if (store_) out.parking = store_->stats();
        out.perf_gates = snapshot_perf_gates();
        return out;
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel,
                           const std::function<void(int reused_tokens, int cache_created_tokens)>&
                               on_prefill,
                           const std::function<void(std::span<const TokenLogprob>)>&
                               on_token_logprobs,
                           const std::function<void(int done, int total)>&
                               on_prefill_progress) override {
        if (prompt.ids.empty()) {
            throw std::invalid_argument("LiveEngine::generate: prompt is empty");
        }
        if (max_new_tokens < 0) {
            throw std::invalid_argument("LiveEngine::generate: max_new_tokens must be non-negative");
        }
        validate_prompt_images(prompt, runtime_->has_vision(), runtime_->vision_tile_px());
        CUDA_CHECK(cudaSetDevice(device_index_));
        perf::RequestScope perf_scope(&engine_perf_);

        const int prompt_tokens = static_cast<int>(prompt.ids.size());
        const int max_ctx = runtime_->max_ctx_tokens();
        if (prompt_tokens >= max_ctx) {
            throw std::invalid_argument("LiveEngine::generate: prompt of " +
                                        std::to_string(prompt_tokens) +
                                        " tokens does not fit max_ctx " + std::to_string(max_ctx));
        }

        int budget = max_new_tokens;
        if (!sampling.forced.empty()) {
            budget = std::min(budget, static_cast<int>(sampling.forced.size()));
        }

        int verify_reserve = 0;
        if (drafter_ != nullptr && !runtime_->verify_widths().empty()) {
            verify_reserve = *std::max_element(runtime_->verify_widths().begin(),
                                               runtime_->verify_widths().end());
        }
        bool use_spec = drafter_ != nullptr && (prompt_tokens + verify_reserve < max_ctx);
        if (sampling.logprobs) {
            if (!runtime_->supports_logprobs()) {
                throw std::invalid_argument("logprobs is not supported by this model");
            }
            if (use_spec) {
                use_spec = false;
                perf::state().note("logprobs_no_spec",
                                   "logprobs requires dense logits; bypassing speculative decode");
            }
        }
        const int ctx_budget = max_ctx - prompt_tokens - (use_spec ? verify_reserve : 0);
        const bool hit_ctx_cap = budget > ctx_budget;
        if (hit_ctx_cap) budget = std::max(0, ctx_budget);

        GenerateStats stats{};
        stats.prompt_tokens = prompt_tokens;
        const auto t_req = std::chrono::steady_clock::now();

        try {
            const Session::PrefillOutcome pre = session_->prepare_and_prefill(prompt, cancel);
            if (on_prefill_progress && !pre.cancelled) {
                const int prefilled = std::max(0, prompt_tokens - pre.reused_tokens);
                on_prefill_progress(prefilled, prefilled);
            }
            stats.reuse = pre.reuse;
            stats.reused_tokens = pre.reused_tokens;
            stats.cache_created_tokens = pre.cache_created_tokens;
            if (on_prefill && !pre.cancelled) {
                on_prefill(pre.reused_tokens, pre.cache_created_tokens);
            }

            if (pre.cancelled) {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = FinishReason::cancelled;
                cuda::drain_teardown(runtime_->stream());
                session_->forget_state();
                finalize_request_metrics(perf_scope, stats);
                return stats;
            }

            if (budget == 0) {
                cuda::sync_download(runtime_->stream());
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
                finalize_request_metrics(perf_scope, stats);
                return stats;
            }

            bool saw_first = false;
            auto decode_t0 = t_req;
            std::vector<int32_t> generated;
            generated.reserve(static_cast<std::size_t>(budget));
            auto emit_cb = [&](std::span<const int32_t> chunk) -> bool {
                const bool is_first = !saw_first && !chunk.empty();
                if (is_first) {
                    const auto t_first = std::chrono::steady_clock::now();
                    stats.ttft_s = std::chrono::duration<double>(t_first - t_req).count();
                    stats.prefill_s = stats.ttft_s;
                    decode_t0 = t_first;
                    saw_first = true;
                }
                generated.insert(generated.end(), chunk.begin(), chunk.end());
                return on_tokens ? on_tokens(chunk) : true;
            };

            const models::SpecStats dec =
                use_spec
                    ? runtime_->run_spec_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                stop_ids, *drafter_, emit_cb, cancel, prompt.ids)
                    : runtime_->run_plain_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                 stop_ids, emit_cb, cancel, prompt.ids,
                                                 on_token_logprobs);
            cuda::sync_download(runtime_->stream());

            if (saw_first) {
                stats.decode_s = dec.generated_tokens > 1 ? seconds_since(decode_t0) : 0.0;
            } else {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.decode_s = 0.0;
            }
            stats.generated_tokens = dec.generated_tokens;
            stats.spec_rounds = dec.rounds;
            stats.spec_accepted_tokens = dec.accepted_tokens;
            FinishReason fin = dec.finish;
            if (fin == FinishReason::cancelled && cancel.is_stop_sequence()) {
                fin = FinishReason::stop;
            } else if (hit_ctx_cap && fin == FinishReason::length) {
                fin = FinishReason::ctx_limit;
            }
            stats.finish = fin;

            const std::size_t materialized = generated.empty() ? 0 : generated.size() - 1;
            const bool drafter_synced =
                drafter_ == nullptr || (use_spec && dec.drafter_synced) || materialized == 0;
            session_->note_decoded(std::span<const int32_t>(generated.data(), materialized),
                                   drafter_synced);
            finalize_request_metrics(perf_scope, stats);
            return stats;
        } catch (...) {
            cuda::drain_teardown(runtime_->stream());
            session_->forget_state();
            refresh_vram_cache();
            throw;
        }
    }

    WarmStats warm_prefix(std::span<const int32_t> prefix) override {
        if (prefix.empty()) throw std::invalid_argument("LiveEngine::warm_prefix: prefix is empty");
        if (static_cast<int>(prefix.size()) >= runtime_->max_ctx_tokens()) {
            throw std::invalid_argument("LiveEngine::warm_prefix: prefix of " + std::to_string(prefix.size()) +
                                        " tokens does not fit max_ctx " +
                                        std::to_string(runtime_->max_ctx_tokens()));
        }
        if (store_ == nullptr) {
            throw std::runtime_error("LiveEngine::warm_prefix: KV parking is disabled (pass --kv-disk)");
        }
        CUDA_CHECK(cudaSetDevice(device_index_));
        const auto t0 = std::chrono::steady_clock::now();
        try {
            const Session::PrefillOutcome pre = session_->prepare_and_prefill(Prompt{prefix, {}}, {});
            cuda::sync_download(runtime_->stream());
            WarmStats out;
            out.prefix_tokens = static_cast<int>(prefix.size());
            out.reused_tokens = pre.reused_tokens;
            out.reuse = pre.reuse;
            out.prefill_s = seconds_since(t0);
            out.parked = session_->park_checkpoint(true);
            out.fingerprint = fingerprint_;
            out.parking = store_->stats();
            refresh_vram_cache();
            return out;
        } catch (...) {
            cuda::drain_teardown(runtime_->stream());
            session_->forget_state();
            refresh_vram_cache();
            throw;
        }
    }

  private:
    PerfGates snapshot_perf_gates() const {
        PerfGates g{};
        g.decode_graph = engine_perf_.decode_graph.format();
        g.spec_graph = engine_perf_.spec_graph.format();
        g.l2_hints = engine_perf_.l2_hints.format();
        g.prefill_gemm_pin = engine_perf_.prefill_gemm_pin.format();
        g.sliding_l2_split = engine_perf_.sliding_l2_split.format();
        g.moe_mma = engine_perf_.moe_mma.format();
        g.fallback_notes = engine_perf_.snapshot_fallbacks();
        return g;
    }

    void refresh_vram_cache() noexcept {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        const models::KvMemoryStats kv_mem =
            runtime_ ? runtime_->kv_memory_stats() : models::KvMemoryStats{};
        const std::size_t draft_ws = drafter_ ? drafter_->workspace_bytes() : 0;
        std::lock_guard lock(stats_mu_);
        cached_stats_.vram_used_bytes = total_bytes - free_bytes;
        cached_stats_.vram_total_bytes = total_bytes;
        cached_stats_.kv_vmm_committed_bytes = kv_mem.committed_bytes;
        cached_stats_.kv_vmm_reserved_bytes = kv_mem.reserved_bytes;
        cached_stats_.drafter_workspace_bytes = draft_ws;
        if (session_) cached_stats_.used_ctx_tokens = session_->used_ctx_tokens();
        if (store_) cached_stats_.parking = store_->stats();
    }

    void finalize_request_metrics(const perf::RequestScope& perf_scope, const GenerateStats& stats) {
        refresh_vram_cache();
        std::size_t vram_used_bytes = 0;
        std::size_t vram_total_bytes = 0;
        {
            std::lock_guard lock(stats_mu_);
            cached_stats_.last_request = stats;
            vram_used_bytes = cached_stats_.vram_used_bytes;
            vram_total_bytes = cached_stats_.vram_total_bytes;
        }
        perf::emit(perf_scope, perf::Summary{
            .kv_format = kv::name_of(kv_format_),
            .reuse_mode = name_of(stats.reuse),
            .prompt_tokens = stats.prompt_tokens,
            .reused_tokens = stats.reused_tokens,
            .generated_tokens = stats.generated_tokens,
            .spec_rounds = stats.spec_rounds,
            .spec_accepted_tokens = stats.spec_accepted_tokens,
            .prefill_s = stats.prefill_s,
            .decode_s = stats.decode_s,
            .ttft_s = stats.ttft_s,
            .vram_used_bytes = vram_used_bytes,
            .vram_total_bytes = vram_total_bytes,
        });
    }

    std::string model_id_;
    kv::Format kv_format_ = kv::Format::int8;
    tier::Fingerprint fingerprint_{};
    perf::EnginePerf engine_perf_{};
    std::unique_ptr<models::ModelRuntime> runtime_;
    std::unique_ptr<draft::Drafter> drafter_;
    std::unique_ptr<tier::Store> store_;
    std::unique_ptr<Session> session_;

    mutable std::mutex stats_mu_;
    LiveStats cached_stats_{};
    bool parked_ = false;
};

}  // namespace

std::optional<std::filesystem::path> find_dflash2(const std::filesystem::path& model_path) {
    return dflash2::discover_checkpoint(model_path);
}

std::unique_ptr<Engine> open_engine(const Options& options) {
    return std::make_unique<LiveEngine>(options);
}

}  // namespace seppia
