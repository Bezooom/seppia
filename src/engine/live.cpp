#include "engine/live.h"

#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/stream.h"
#include "engine/loop.h"
#include "engine/options.h"
#include "engine/plan.h"
#include "models/common/dflash2.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/inkling2/inkling2.h"
#include "models/qwen4/qwen4.h"
#include "seppia/engine.h"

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
                                          bool allow_pruned_unembed, bool enable_spec) {
    models::RuntimeConfig cfg{};
    cfg.model_path = resolved.options.model_path;
    cfg.vision_path = resolved.options.vision_path;
    cfg.ple_path = resolved.options.ple_path;
    cfg.ple_io = resolved.options.ple_io;
    cfg.ple_cache_bytes = resolved.options.ple_cache_bytes;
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

namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{320} << 20;

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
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
        perf::RequestScope init_scope(&engine_perf_);
        Engine::device_index_ = options.device_index;
        const auto t_start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaSetDevice(device_index_));

        const gpu::Facts facts = gpu::read(device_index_);
        const ResolvedOptions resolved = resolve_options(options, facts, free_vram_bytes());

#ifdef NDEBUG
        (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

        register_builtin_models();
        models::RuntimeConfig cfg = make_runtime_config(
            resolved, facts, resolved.options.use_pruned_unembed,
            resolved.profile.drafter != draft::Kind::none);
        cfg.model = models::detect_model(cfg.model_path).config;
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
        const std::size_t fit_margin_bytes =
            k_auto_fit_margin_bytes + runtime_->finalize_reserve_bytes();
        const int draft_ctx =
            fit_ctx_or_throw(resolved, fit_margin_bytes, "open_engine", runtime_->config(),
                             runtime_->kv_format());
        std::size_t draft_reserve_bytes = runtime_->finalize_reserve_bytes();
        if (resolved.profile.ctx.mode == gpu::CtxMode::fixed) {
            draft_reserve_bytes +=
                kv::total_bytes(runtime_->kv_format(), draft_ctx, runtime_->config());
        }
        if (resolved.options.vram_budget_bytes > 0) {
            const std::size_t free_now = free_vram_bytes();
            if (resolved.free_vram_bytes >= free_now) {
                const std::size_t used = resolved.free_vram_bytes - free_now;
                const std::size_t left =
                    resolved.vram_budget_bytes > used ? resolved.vram_budget_bytes - used : 0;
                if (free_now > left) draft_reserve_bytes += (free_now - left);
            }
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
        const int fitted_ctx =
            drafter_ ? std::min(draft_ctx,
                                fit_ctx_or_throw(resolved, fit_margin_bytes, "open_engine",
                                                 runtime_->config(), runtime_->kv_format()))
                     : draft_ctx;

        plan::PoolPlanInput plan_in{};
        plan_in.spec = runtime_->batch_spec();
        plan_in.draft_caps = drafter_ ? drafter_->slot_caps() : draft::SlotCaps{};
        plan_in.requested_max_batch_slots = resolved.options.max_batch_slots;
        plan_in.target_ctx_tokens = fitted_ctx;
        plan_in.free_vram_bytes = free_vram_bytes();
        plan_in.vram_reserve_bytes = fit_margin_bytes;
        plan_in.host_ram_available_bytes = os::ram_available_bytes();
        plan_in.kv_grow = cfg.kv_grow;
        plan_in.use_multi_slot_spec = resolved.options.use_multi_slot_spec;

        const plan::PoolPlanResult plan_res = plan::pool(plan_in);
        if (plan_res.spec_verify_vram_clamped) {
            perf::state().note_engine("spec_verify_clamped",
                                      "spec verify rows clamped to fit VRAM budget");
        }
        if (plan_res.suffix_slots_ram_clamped) {
            perf::state().note_engine("suffix_slots_clamped",
                                      "suffix slots clamped to fit host RAM budget");
        }
        runtime_->init_batch_pool(plan_res.pool);
        if (drafter_) {
            drafter_->init_slots(plan_res.fitted_neural_slots, plan_res.fitted_suffix_slots,
                                 runtime_->stream());
        }

        const models::BatchSpec bspec = runtime_->batch_spec();
        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        gpu::Precision precision = resolved.profile.precision;
        if (!resolved_policy.w13_expert.empty()) precision.w13_expert = resolved_policy.w13_expert[0];
        if (!resolved_policy.w2_expert.empty()) precision.w2_expert = resolved_policy.w2_expert[0];
        if (!resolved_policy.wproj.empty()) precision.dense = resolved_policy.wproj[0];
        precision.kv = runtime_->kv_format();
        if (resolved.options.overrides.kv == kv::Format::k8v4 &&
            precision.kv == kv::Format::fp8) {
            perf::state().note("kv_k8v4_to_fp8", "kv=k8v4 unsupported by model; using fp8");
        }
        kv_format_ = precision.kv;

        tier::Fingerprint fp{};
        fp.model_hash = runtime_->model_hash();
        fp.policy_hash = weights::hash(resolved_policy);
        fp.edit_hash = runtime_->edit_plan().hash;
        fp.drafter_hash = drafter_ ? drafter_->fingerprint_hash() : 0;
        fp.kv_format = kv_format_;
        fingerprint_ = fp;

        const std::size_t full_snapshot_bytes =
            static_cast<std::size_t>(std::max(1, bspec.max_kv_pages)) * bspec.kv_page_bytes +
            bspec.checkpoint_bytes;
        store_ = tier::make(resolved.options.tier, fp, full_snapshot_bytes);

        engine::LoopConfig loop_cfg{};
        loop_cfg.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        loop_cfg.min_park_tokens = resolved.options.tier.min_park_tokens;
        loop_cfg.itl_target_ms = resolved.options.itl_target_ms;
        loop_cfg.use_multi_slot_spec = resolved.options.use_multi_slot_spec;
        loop_cfg.cache_isolation = resolved.options.cache_isolation;

        engine::LoopHostOps host_ops{};
        host_ops.on_worker_start = [this, dev = device_index_] {
            CUDA_CHECK(cudaSetDevice(dev));
            worker_perf_scope_ = std::make_unique<perf::RequestScope>(&engine_perf_);
        };
        host_ops.on_worker_stop = [this] { worker_perf_scope_.reset(); };
        host_ops.drain_stream = [this] {
            if (runtime_) cuda::drain_teardown(runtime_->stream());
        };
        host_ops.query_vram_bytes = []() -> std::pair<std::size_t, std::size_t> {
            std::size_t f = 0;
            std::size_t t = 0;
            if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
                (void)cudaGetLastError();
                return {0, 0};
            }
            return {f, t};
        };
        host_ops.park_pages = [this](const tier::Entry& entry, std::span<const int32_t> page_ids,
                                     std::optional<models::SlotRef> state_slot,
                                     uint64_t protected_id, uint64_t& out_store_id) -> bool {
            if (!store_ || !runtime_) return false;
            const std::size_t need = runtime_->pack_pages(page_ids, state_slot, nullptr, 0);
            if (need == 0) return false;
            if (park_bounce_.bytes() < need) {
                park_bounce_ = cuda::DeviceBuffer(need);
            }
            (void)runtime_->pack_pages(page_ids, state_slot, park_bounce_.data(),
                                       park_bounce_.bytes());
            const ConstDeviceSpan span{park_bounce_.data(), need, 0, 1};
            const auto id = store_->park(entry, std::span<const ConstDeviceSpan>(&span, 1),
                                         runtime_->stream(), protected_id);
            if (!id.has_value()) return false;
            out_store_id = *id;
            return true;
        };
        host_ops.restore_pages = [this](uint64_t store_id, std::span<const int32_t> page_ids,
                                        std::optional<models::SlotRef> state_slot) -> bool {
            if (!store_ || !runtime_) return false;
            const std::size_t need = runtime_->pack_pages(page_ids, state_slot, nullptr, 0);
            if (need == 0) return false;
            if (park_bounce_.bytes() < need) {
                park_bounce_ = cuda::DeviceBuffer(need);
            }
            const DeviceSpan span{park_bounce_.data(), need, 0, 1};
            if (!store_->restore(store_id, std::span<const DeviceSpan>(&span, 1),
                                 runtime_->stream())) {
                return false;
            }
            runtime_->unpack_pages(page_ids, state_slot, park_bounce_.data(), need);
            return true;
        };

        loop_ = std::make_unique<engine::Loop>(*runtime_, drafter_.get(), store_.get(), loop_cfg,
                                               std::move(host_ops));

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
        st.kv_bytes = static_cast<std::size_t>(std::max(0, bspec.mapped_kv_pages)) *
                      bspec.kv_page_bytes;
        st.max_ctx_tokens = runtime_->max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        st.active_slots = 0;
        st.max_slots = bspec.max_slots;
        st.preemptions = 0;
        st.drafter = drafter_ ? drafter_->kind() : draft::Kind::none;
        if (drafter_) st.drafter_label = std::string(drafter_->display_name());
        st.drafter_min_confidence = resolved.options.drafter.min_confidence;
        st.edit_kind = runtime_->edit_plan().kind;
        st.has_vision = runtime_->has_vision();
        st.parking = store_ ? store_->stats() : tier::Stats{};

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
    }

    ~LiveEngine() noexcept override {
        if (loop_) {
            loop_->stop();
            loop_.reset();
        }
        (void)cudaSetDevice(device_index_);
        if (runtime_) cuda::drain_teardown(runtime_->stream());
    }

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return runtime_->max_ctx_tokens(); }
    bool has_vision() const noexcept override { return runtime_->has_vision(); }
    bool supports_logprobs() const noexcept override { return runtime_->supports_logprobs(); }
    int max_batch_slots() const noexcept override {
        return runtime_ ? runtime_->batch_spec().max_slots : 1;
    }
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
        if (loop_) loop_->clear_caches();
        if (runtime_) cuda::drain_teardown(runtime_->stream());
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

    void clear_caches() override {
        CUDA_CHECK(cudaSetDevice(device_index_));
        if (loop_) loop_->clear_caches();
        if (runtime_) cuda::drain_teardown(runtime_->stream());
        if (runtime_) runtime_->clear_caches();
        if (drafter_) drafter_->clear_caches();
        refresh_vram_cache();
    }

    LiveStats live_stats() const override {
        LiveStats out;
        {
            std::lock_guard lock(stats_mu_);
            out = cached_stats_;
        }
        if (loop_) {
            const engine::LoopStats ls = loop_->stats();
            out.active_slots = ls.active_slots;
            out.max_slots = ls.max_slots;
            out.used_ctx_tokens = ls.used_ctx_tokens;
            out.preemptions = ls.preemptions;
        }
        if (runtime_) {
            const models::BatchSpec bs = runtime_->batch_spec();
            out.kv_bytes = static_cast<std::size_t>(std::max(0, bs.mapped_kv_pages)) *
                           bs.kv_page_bytes;
        }
        if (store_) out.parking = store_->stats();
        return out;
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel,
                           const std::function<void(int reused_tokens, int cache_created_tokens)>&
                               on_prefill,
                           const std::function<void(std::span<const TokenLogprob>)>&
                               on_token_logprobs) override {
        perf::RequestScope perf_scope(&engine_perf_);
        GenerateStats stats =
            loop_->generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel,
                            on_prefill, on_token_logprobs);
        finalize_request_metrics(perf_scope, stats);
        return stats;
    }

    WarmStats warm_prefix(std::span<const int32_t> prefix) override {
        WarmStats out = loop_->warm_prefix(prefix, 0);
        out.fingerprint = fingerprint_;
        if (store_) out.parking = store_->stats();
        refresh_vram_cache();
        return out;
    }

  private:
    void refresh_vram_cache() noexcept {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        std::lock_guard lock(stats_mu_);
        cached_stats_.vram_used_bytes = total_bytes - free_bytes;
        cached_stats_.vram_total_bytes = total_bytes;
        if (loop_) {
            const engine::LoopStats ls = loop_->stats();
            cached_stats_.used_ctx_tokens = ls.used_ctx_tokens;
            cached_stats_.active_slots = ls.active_slots;
            cached_stats_.max_slots = ls.max_slots;
            cached_stats_.preemptions = ls.preemptions;
        }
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
    std::unique_ptr<perf::RequestScope> worker_perf_scope_;
    std::unique_ptr<models::ModelRuntime> runtime_;
    std::unique_ptr<draft::Drafter> drafter_;
    std::unique_ptr<tier::Store> store_;
    cuda::DeviceBuffer park_bounce_;

    mutable std::mutex stats_mu_;
    LiveStats cached_stats_{};
    bool parked_ = false;

    std::unique_ptr<engine::Loop> loop_;
};

}  // namespace

std::optional<std::filesystem::path> find_dflash2(const std::filesystem::path& model_path) {
    return dflash2::discover_checkpoint(model_path);
}

std::unique_ptr<Engine> open_engine(const Options& options) {
    return std::make_unique<LiveEngine>(options);
}

}  // namespace seppia
