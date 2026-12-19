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
#include "image/image.h"
#include "kernels/blas/blas.h"
#include "models/common/dflash2.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/common/spec/policy.h"
#include "models/deepseek/deepseek.h"
#include "models/inkling2/inkling2.h"
#include "models/nemochonk/nemochonk.h"
#include "models/qwen35/qwen35.h"
#include "models/qwen4/qwen4.h"
#include "seppia/engine.h"
#include "seppia/memory_plan.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
        models::qwen35::register_family();
        models::qwen4::register_family();
        models::deepseek::register_family();
        models::nemochonk::register_family();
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
    cfg.allow_prompt_skip = resolved.options.allow_prompt_skip;
    cfg.model = ModelConfig{};
    cfg.facts = facts;
    cfg.profile = resolved.profile;
    cfg.profile.precision.kv = memory_plan.resolved_kv_format;
    cfg.profile.is_embed_host = memory_plan.is_embed_host;
    cfg.profile.vision_mode = memory_plan.vision_mode;
    cfg.policy = resolved.weight_policy;
    cfg.memory_plan = memory_plan;
    cfg.vram_floor_bytes =
        !memory_plan.cards.empty() ? memory_plan.cards[0].vram_floor_bytes : std::size_t{0};
    const int ctx_tokens =
        memory_plan.fitted_ctx_tokens > 0 ? memory_plan.fitted_ctx_tokens : resolved.profile.ctx.tokens;
    cfg.max_ctx_tokens = ctx_tokens;
    cfg.cap_ctx_tokens = ctx_tokens;
    cfg.use_cuda_graphs = resolved.options.use_cuda_graphs;
    perf::set_strict_fastpath(resolved.options.strict_fastpath);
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
    const os::CpuFeatures cpu_feat = os::probe_cpu_features();
    const os::CpuTopology cpu_topo = os::probe_cpu_topology();
    const gpu::HostSnapshot host{
        .mem = os::host_mem_info(),
        .pinned_bytes = cuda::PinnedHost::total_pinned_bytes(),
        .pin_limit_bytes = os::host_pin_limit_bytes(),
        .pin_headroom_bytes = os::host_pin_headroom_bytes(),
        .page_bytes = os::page_size_bytes(),
        .has_pin_limit_override = os::has_host_pin_limit_override(),
        .is_windows = os::k_is_windows,
        .supports_avx2 = cpu_feat.has_avx2 && cpu_feat.has_fma && cpu_feat.has_f16c,
        .usable_physical_cores = cpu_topo.usable_physical_cores,
    };

    register_builtin_models();
    const models::DetectedModel detected = models::detect_model(options.model_path);
    ResolvedOptions resolved = resolve_options(options, devices[0].facts, detected.config);
    const bool wants_drafter = enable_spec && resolved.profile.drafter != draft::Kind::none;
    models::FootprintProbeInput probe_in =
        build_footprint_probe_input(resolved, detected, wants_drafter);
    probe_in.facts = devices[0].facts;
    const gpu::ModelFootprint footprint = models::probe_footprint(detected, probe_in);
    gpu::PlanRequest req = build_plan_request(resolved, wants_drafter);
    if (req.kv_grow && !cuda::vmm_supported(options.device_index)) req.kv_grow = false;

    const gpu::MemoryPlan plan = gpu::plan_memory(devices, host, footprint, req);
    resolved.profile.is_embed_host = plan.is_embed_host;
    resolved.profile.vision_mode = plan.vision_mode;
    resolved.profile.precision.kv = plan.resolved_kv_format;
    resolved.weight_policy =
        weights::resolve(resolved.profile.precision.dense, plan.is_embed_host, options.weight_overrides);
    resolved.weight_policy.dense_fp8_repack = plan.dense_fp8_repack;

    if (resolved_out != nullptr) *resolved_out = std::move(resolved);
    if (facts_out != nullptr) *facts_out = devices[0].facts;
    if (detected_out != nullptr) *detected_out = detected;
    return plan;
}

namespace {

constexpr std::size_t k_max_park_bounce_bytes = std::size_t{16} << 20;

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string derive_model_id(std::string_view base_id, edit::Kind edit_kind) {
    std::string base(base_id);
    if (edit_kind == edit::Kind::ablation || edit_kind == edit::Kind::combined) {
        return base + "-abliterated";
    }
    return base;
}

draft::Kind resolve_drafter_kind(const ResolvedOptions& resolved, const models::ModelRuntime& runtime,
                                 const draft::SharedWeights& shared_weights,
                                 const draft::Settings& draft_settings, bool has_dflash2_path) {
    const std::optional<draft::Kind> requested = resolved.options.overrides.drafter;
    draft::Kind kind = requested.value_or(resolved.profile.drafter);
    if (!requested.has_value() && kind != draft::Kind::none) {
        if (has_dflash2_path) {
            kind = draft_settings.has_dflash2_suffix ? draft::Kind::hybrid : draft::Kind::dflash2;
        } else {
            const draft::Kind path_kind =
                (draft_settings.weights_path.has_value() && !draft_settings.weights_path->empty())
                    ? runtime.drafter_kind_for_path(*draft_settings.weights_path)
                    : draft::Kind::none;
            const draft::Kind family_default =
                path_kind != draft::Kind::none ? path_kind : runtime.default_drafter_kind();
            if (family_default != draft::Kind::none) {
                kind = family_default;
            } else if (kind == draft::Kind::dspark || kind == draft::Kind::hybrid ||
                       kind == draft::Kind::mtp) {
                kind = draft::Kind::none;
            }
        }
    }
    if (draft_settings.suffix_corpus_path.has_value() &&
        (kind == draft::Kind::dflash2 || kind == draft::Kind::dspark || kind == draft::Kind::mtp)) {
        kind = draft::Kind::hybrid;
    }
    if (shared_weights.embed.data == nullptr &&
        (kind == draft::Kind::dspark || kind == draft::Kind::dflash2 ||
         kind == draft::Kind::mtp || kind == draft::Kind::hybrid)) {
        kind = draft::Kind::none;
    }
    return kind;
}

class LiveEngine final : public Engine {
  public:
    explicit LiveEngine(const Options& options) {
        perf::RequestScope init_scope(&engine_perf_);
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
        if (!plan.spill_mode_fallback_reason.empty()) {
            perf::state().note_engine("spill_mode_gpu_fallback",
                                      plan.spill_mode_fallback_reason.c_str());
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
        const draft::Kind drafter_kind =
            resolve_drafter_kind(resolved, *runtime_, shared_weights, draft_settings, has_dflash2_path);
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
        const int draft_ctx = plan.fitted_ctx_tokens;
        std::size_t draft_reserve_bytes = runtime_->finalize_reserve_bytes();
        if (!plan.cards.empty()) {
            draft_reserve_bytes += plan.cards[0].vram_floor_bytes;
        }
        if (!resolved.options.kv_grow) {
            draft_reserve_bytes += runtime_->kv_bytes_for(draft_ctx);
        }
        draft_settings.vram_reserve_bytes = draft_reserve_bytes;
        if (drafter_kind != draft::Kind::none) {
            log::progress("load", "done=0 total=0 label=" +
                                      std::string(draft::name_of(drafter_kind)) + " drafter");
        }
        const bool try_native =
            drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::dspark ||
            (drafter_kind == draft::Kind::hybrid && !has_dflash2_path);
        if (try_native) {
            drafter_ = runtime_->make_native_drafter(drafter_kind, draft_settings, draft_ctx);
        }
        if (!drafter_ && drafter_kind != draft::Kind::none) {
            drafter_ = draft::make(drafter_kind, draft_settings, facts,
                                   resolved.options.use_cuda_graphs, resolved.options.model_path,
                                   &shared_weights, draft_ctx, runtime_->stream());
        }
        runtime_->bind_drafter(drafter_.get());

        log::progress("load", "done=0 total=0 label=warmup");

        std::size_t free_before_pool = 0;
        std::size_t total_before_pool = 0;
        if (cudaMemGetInfo(&free_before_pool, &total_before_pool) != cudaSuccess) {
            (void)cudaGetLastError();
            free_before_pool = 0;
        }
        const std::size_t vram_floor =
            !plan.cards.empty() ? plan.cards[0].vram_floor_bytes : std::size_t{0};

        const plan::RuntimePoolOptions pool_opts{
            .requested_max_batch_slots = resolved.options.max_batch_slots,
            .plan_recommended_max_slots = plan.recommended_max_slots,
            .target_ctx_tokens = plan.fitted_ctx_tokens,
            .free_vram_bytes = free_before_pool,
            .vram_floor_bytes = vram_floor,
            .host_ram_available_bytes = os::ram_available_bytes(),
            .kv_grow = cfg.kv_grow,
            .use_multi_slot_spec = resolved.options.use_multi_slot_spec,
            .kv_initial_mapped_pages = plan.kv_initial_mapped_pages,
        };
        const std::size_t finalize_reserve = runtime_->finalize_reserve_bytes();
        const plan::PoolPlanResult plan_res =
            plan::init_runtime_pool(*runtime_, drafter_.get(), pool_opts);
        {
            char msg[224];
            constexpr double k_mib = 1048576.0;
            std::snprintf(
                msg, sizeof(msg),
                "engine: batch pool slots=%d ckpt=%d verify_rows=%d neural=%d suffix=%d "
                "kv_pages=%d/%d (free=%.0f MiB floor=%.0f MiB reserve=%.0f MiB)",
                plan_res.pool.max_slots, plan_res.pool.checkpoint_slots,
                plan_res.pool.max_spec_verify_rows, plan_res.fitted_neural_slots,
                plan_res.fitted_suffix_slots, plan_res.pool.initial_kv_pages,
                plan_res.pool.reserved_kv_pages, static_cast<double>(free_before_pool) / k_mib,
                static_cast<double>(vram_floor) / k_mib,
                static_cast<double>(finalize_reserve) / k_mib);
            log::info(msg);
        }
        if (plan_res.spec_verify_vram_clamped) {
            perf::state().note_engine("spec_verify_clamped",
                                      "spec verify rows clamped to fit VRAM budget");
        }
        if (plan_res.suffix_slots_ram_clamped) {
            perf::state().note_engine("suffix_slots_clamped",
                                      "suffix slots clamped to fit host RAM budget");
        }

        const models::BatchSpec bspec = runtime_->batch_spec();
        if (cfg.use_cuda_graphs) {
            const int max_verify_rows =
                models::floor_verify_bucket_rows(plan_res.pool.max_spec_verify_rows);
            if (drafter_ != nullptr && plan_res.fitted_neural_slots > 0 && max_verify_rows > 1) {
                for (int count : {4, 3, 2, 1, 8}) {
                    if (count > plan_res.fitted_neural_slots) continue;
                    const int eff_cap = draft::effective_verify_row_cap(
                        count, max_verify_rows, bspec.has_offloaded_experts);
                    const int neural_cap = (count >= 5) ? std::min(eff_cap, 32) : eff_cap;
                    if (neural_cap <= count) continue;
                    const std::array<int, 1> one_slot{count};
                    drafter_->warm_slots(one_slot, neural_cap, runtime_->stream(), vram_floor);
                }
            }
            std::vector<int> warm_slot_buckets;
            for (int bucket : {4, 2, 1, 8}) {
                if (bucket <= plan_res.pool.max_slots) warm_slot_buckets.push_back(bucket);
            }
            const int warm_verify_cap = draft::effective_verify_row_cap(
                std::min(4, std::max(1, plan_res.pool.max_slots)), max_verify_rows,
                bspec.has_offloaded_experts);
            std::vector<int> warm_verify_buckets;
            for (int rows : {20, 32, 24, 16, 12, 8, 6, 4, 2, 48, 64}) {
                if (rows <= warm_verify_cap) warm_verify_buckets.push_back(rows);
            }
            if (!warm_slot_buckets.empty()) {
                runtime_->warm_batch_graphs(warm_slot_buckets, warm_verify_buckets, vram_floor);
            }
        }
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

        const std::size_t full_snapshot_bytes =
            static_cast<std::size_t>(std::max(1, bspec.max_kv_pages)) * bspec.kv_page_bytes +
            bspec.checkpoint_bytes;
        tier::Settings tier_settings = resolved.options.tier;
        if (tier_settings.host_mode == tier::HostMode::auto_size) {
            tier_settings.planned_host_budget_bytes = plan.host_kv_budget_bytes;
        }
        if (resolved.options.cache_isolation != tier::CacheIsolation::off) {
            store_ = tier::make(tier_settings, fp, full_snapshot_bytes);
        }

        engine::LoopConfig loop_cfg{};
        loop_cfg.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        loop_cfg.min_park_tokens = resolved.options.tier.min_park_tokens;
        loop_cfg.itl_target_ms = resolved.options.itl_target_ms;
        loop_cfg.use_multi_slot_spec = resolved.options.use_multi_slot_spec;
        loop_cfg.cache_isolation = resolved.options.cache_isolation;

        engine::LoopHostOps host_ops{};
        host_ops.on_worker_start = [this, dev = device_index_] {
            CUDA_CHECK(cudaSetDevice(dev));
            worker_perf_scope_ = std::make_unique<perf::RequestScope>(&engine_perf_, true);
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
        aux_park_stream_ = cuda::OwnedStream::create(true);
        park_handoff_ev_ = cuda::Event::create(cudaEventDisableTiming);

        auto ensure_park_bounce = [this](std::size_t need_bytes) -> std::size_t {
            const std::size_t cap_bytes = std::min(need_bytes, k_max_park_bounce_bytes);
            if (cap_bytes > 0 && park_bounce_.bytes() < cap_bytes) {
                park_bounce_ = cuda::DeviceBuffer(cap_bytes);
            }
            return std::min(park_bounce_.bytes(), need_bytes);
        };

        auto ensure_park_pinned_stage = [this](std::size_t need_bytes) -> std::byte* {
            const std::size_t want_bytes = std::min(need_bytes, k_max_park_bounce_bytes);
            if (want_bytes == 0) return nullptr;
            if (park_pinned_stage_.bytes() < want_bytes && !park_pinned_stage_failed_) {
                if (auto pinned = cuda::try_pin(want_bytes)) {
                    park_pinned_stage_ = std::move(*pinned);
                } else {
                    park_pinned_stage_failed_ = true;
                    perf::state().note("kv_park_pageable_stage",
                                       "KV park chunk staging fell back to pageable host RAM");
                }
            }
            return park_pinned_stage_.bytes() >= want_bytes ? park_pinned_stage_.data() : nullptr;
        };

        auto transfer_pages_d2h = [this, ensure_park_bounce, ensure_park_pinned_stage](
                                      std::span<const int32_t> page_ids,
                                      std::optional<models::SlotRef> state_slot,
                                      std::size_t offset_bytes, std::size_t total_bytes,
                                      std::byte* host_dst, bool host_is_pinned,
                                      Stream stream) -> bool {
            const std::size_t chunk_cap_bytes = ensure_park_bounce(total_bytes);
            if (chunk_cap_bytes == 0) return false;
            std::byte* const stage_ptr =
                host_is_pinned ? nullptr : ensure_park_pinned_stage(chunk_cap_bytes);
            park_handoff_ev_.record(runtime_->stream());
            park_handoff_ev_.wait(stream);
            for (std::size_t copied = 0; copied < total_bytes;) {
                const std::size_t take_bytes = std::min(chunk_cap_bytes, total_bytes - copied);
                const std::size_t wrote_bytes = runtime_->pack_pages(
                    page_ids, state_slot, park_bounce_.data(), take_bytes, offset_bytes + copied,
                    stream);
                if (wrote_bytes == 0) return false;
                if (host_is_pinned) {
                    CUDA_CHECK(cudaMemcpyAsync(host_dst + copied, park_bounce_.data(), wrote_bytes,
                                               cudaMemcpyDeviceToHost, stream));
                } else if (stage_ptr != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(stage_ptr, park_bounce_.data(), wrote_bytes,
                                               cudaMemcpyDeviceToHost, stream));
                    cuda::sync_download(stream);
                    std::memcpy(host_dst + copied, stage_ptr, wrote_bytes);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(host_dst + copied, park_bounce_.data(), wrote_bytes,
                                               cudaMemcpyDeviceToHost, stream));
                    cuda::sync_download(stream);
                }
                copied += wrote_bytes;
            }
            return true;
        };

        host_ops.snapshot_pages_to_bytes =
            [this, transfer_pages_d2h](std::span<const int32_t> page_ids,
                                       std::optional<models::SlotRef> state_slot,
                                       std::vector<std::byte>& out_blob) -> bool {
            if (!runtime_) return false;
            const std::size_t need_bytes = runtime_->pack_pages(page_ids, state_slot, nullptr, 0);
            if (need_bytes == 0) return false;
            out_blob.resize(need_bytes);
            return transfer_pages_d2h(page_ids, state_slot, 0, need_bytes, out_blob.data(), false,
                                      aux_park_stream_.get());
        };
        host_ops.park_pages = [this, transfer_pages_d2h](
                                  const tier::Entry& entry, std::span<const int32_t> page_ids,
                                  std::optional<models::SlotRef> state_slot, uint64_t protected_id,
                                  uint64_t& out_store_id) -> bool {
            if (!store_ || !runtime_) return false;
            const std::size_t need_bytes = runtime_->pack_pages(page_ids, state_slot, nullptr, 0);
            if (need_bytes == 0) return false;
            const auto id = store_->park_chunked(
                entry, need_bytes,
                [&](std::size_t offset_bytes, std::size_t chunk_bytes, std::byte* host_dst,
                    bool host_is_pinned, Stream stream) {
                    return transfer_pages_d2h(page_ids, state_slot, offset_bytes, chunk_bytes,
                                              host_dst, host_is_pinned, stream);
                },
                aux_park_stream_.get(), protected_id);
            if (!id.has_value()) return false;
            park_handoff_ev_.record(aux_park_stream_.get());
            park_handoff_ev_.wait(runtime_->stream());
            out_store_id = *id;
            return true;
        };
        host_ops.restore_pages = [this, ensure_park_bounce, ensure_park_pinned_stage](
                                     uint64_t store_id, std::span<const int32_t> page_ids,
                                     std::optional<models::SlotRef> state_slot) -> bool {
            if (!store_ || !runtime_) return false;
            const std::size_t need_bytes = runtime_->pack_pages(page_ids, state_slot, nullptr, 0);
            if (need_bytes == 0) return false;
            const bool restored = store_->restore_chunked(
                store_id, need_bytes,
                [&](std::size_t offset_bytes, std::size_t chunk_bytes, const std::byte* host_src,
                    bool host_is_pinned, Stream stream) {
                    const std::size_t chunk_cap_bytes = ensure_park_bounce(chunk_bytes);
                    if (chunk_cap_bytes == 0) return false;
                    std::byte* const stage_ptr =
                        host_is_pinned ? nullptr : ensure_park_pinned_stage(chunk_cap_bytes);
                    for (std::size_t copied = 0; copied < chunk_bytes;) {
                        const std::size_t take_bytes =
                            std::min(chunk_cap_bytes, chunk_bytes - copied);
                        if (host_is_pinned) {
                            CUDA_CHECK(cudaMemcpyAsync(park_bounce_.data(), host_src + copied,
                                                       take_bytes, cudaMemcpyHostToDevice, stream));
                        } else if (stage_ptr != nullptr) {
                            std::memcpy(stage_ptr, host_src + copied, take_bytes);
                            CUDA_CHECK(cudaMemcpyAsync(park_bounce_.data(), stage_ptr, take_bytes,
                                                       cudaMemcpyHostToDevice, stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(park_bounce_.data(), host_src + copied,
                                                       take_bytes, cudaMemcpyHostToDevice, stream));
                        }
                        runtime_->unpack_pages(page_ids, state_slot, park_bounce_.data(),
                                               take_bytes, offset_bytes + copied, stream);
                        if (!host_is_pinned) cuda::sync_setup(stream);
                        copied += take_bytes;
                    }
                    return true;
                },
                aux_park_stream_.get());
            if (!restored) return false;
            park_handoff_ev_.record(aux_park_stream_.get());
            park_handoff_ev_.wait(runtime_->stream());
            return true;
        };

        loop_ = std::make_unique<engine::Loop>(*runtime_, drafter_.get(), store_.get(), loop_cfg,
                                               std::move(host_ops));

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        model_id_ = derive_model_id(runtime_->default_model_id(), runtime_->edit_plan().kind);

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
        st.kv_bytes = bspec.kv_page_bytes > 0
                          ? static_cast<std::size_t>(std::max(0, bspec.mapped_kv_pages)) *
                                bspec.kv_page_bytes
                          : runtime_->kv_bytes_for(runtime_->max_ctx_tokens());
        st.max_ctx_tokens = runtime_->max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        st.active_slots = 0;
        st.max_slots = bspec.max_slots;
        st.preemptions = 0;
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
        st.batch_size_max = std::max(1, bspec.max_slots);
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
        st.spill = runtime_->spill_stats();

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
    }

    ~LiveEngine() noexcept override {
        if (loop_) {
            loop_->stop();
            loop_.reset();
        }
        (void)cudaSetDevice(device_index_);
        if (aux_park_stream_.get() != nullptr) cuda::drain_teardown(aux_park_stream_.get());
        if (runtime_) {
            cuda::drain_teardown(runtime_->stream());
            try {
                runtime_->bind_drafter(nullptr);
            } catch (...) {
            }
        }
        drafter_.reset();
    }

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return runtime_->max_ctx_tokens(); }
    bool has_vision() const noexcept override { return runtime_->has_vision(); }
    bool supports_logprobs() const noexcept override { return runtime_->supports_logprobs(); }
    int max_batch_slots() const noexcept override {
        return runtime_ ? runtime_->batch_spec().max_slots : 1;
    }
    int max_batch() const noexcept override { return max_batch_slots(); }
    image::GridSpec vision_grid() const noexcept override { return runtime_->vision_grid(); }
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

    void clear_caches(tier::TierMask mask = tier::TierMask::all) override {
        CUDA_CHECK(cudaSetDevice(device_index_));
        if (loop_) {
            loop_->clear_caches(mask);
        } else {
            if (runtime_) cuda::drain_teardown(runtime_->stream());
            if (tier::has_tier(mask, tier::TierMask::l1_vram)) {
                if (runtime_) runtime_->clear_caches();
                if (drafter_) drafter_->clear_caches();
            }
            if (store_ && (tier::has_tier(mask, tier::TierMask::l2_ram) ||
                           tier::has_tier(mask, tier::TierMask::l3_disk))) {
                store_->clear(mask);
            }
        }
        refresh_vram_cache();
    }

    std::size_t flush_kv_to_disk() override {
        CUDA_CHECK(cudaSetDevice(device_index_));
        const std::size_t parked = loop_ ? loop_->force_park_to_disk()
                                         : (store_ ? store_->flush_to_disk() : std::size_t{0});
        refresh_vram_cache();
        return parked;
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
            out.batch_size_current = ls.active_slots;
            out.batch_size_max = std::max(1, ls.max_slots);
            out.used_ctx_tokens = ls.used_ctx_tokens;
            out.preemptions = ls.preemptions;
        }
        if (runtime_) {
            const models::BatchSpec bs = runtime_->batch_spec();
            out.kv_bytes = static_cast<std::size_t>(std::max(0, bs.mapped_kv_pages)) *
                           bs.kv_page_bytes;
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
        perf::RequestScope perf_scope(&engine_perf_);
        const int dec_replays_before =
            engine_perf_.decode_graph.replays.load(std::memory_order_relaxed);
        const int spec_replays_before =
            engine_perf_.spec_graph.replays.load(std::memory_order_relaxed);
        const int mega_replays_before =
            engine_perf_.mega_graph.replays.load(std::memory_order_relaxed);
        const int wide_replays_before =
            engine_perf_.wide_suffix.replays.load(std::memory_order_relaxed);
        const int batch_tree_replays_before =
            engine_perf_.batch_tree.replays.load(std::memory_order_relaxed);
        GenerateStats stats =
            loop_->generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel,
                            on_prefill, on_token_logprobs, on_prefill_progress);
        if (!perf_scope.decode_seen &&
            engine_perf_.decode_graph.seen.load(std::memory_order_acquire)) {
            const int dec_replays_after =
                engine_perf_.decode_graph.replays.load(std::memory_order_relaxed);
            perf_scope.decode_seen = true;
            perf_scope.decode_replays = std::max(0, dec_replays_after - dec_replays_before);
            perf_scope.decode_off = engine_perf_.decode_graph.off.load(std::memory_order_acquire);
            perf_scope.decode_warn_off =
                engine_perf_.decode_graph.warn_off.load(std::memory_order_acquire);
            if (perf_scope.decode_off) {
                perf_scope.decode_off_reason = engine_perf_.decode_graph.reason_str();
            }
        }
        if (!perf_scope.spec_seen &&
            engine_perf_.spec_graph.seen.load(std::memory_order_acquire)) {
            const int spec_replays_after =
                engine_perf_.spec_graph.replays.load(std::memory_order_relaxed);
            perf_scope.spec_seen = true;
            perf_scope.spec_replays = std::max(0, spec_replays_after - spec_replays_before);
            perf_scope.spec_off = engine_perf_.spec_graph.off.load(std::memory_order_acquire);
            perf_scope.spec_warn_off =
                engine_perf_.spec_graph.warn_off.load(std::memory_order_acquire);
            if (perf_scope.spec_off) {
                perf_scope.spec_off_reason = engine_perf_.spec_graph.reason_str();
            }
        }
        auto sync_scoped = [](perf::ScopedGraph& dst, const perf::GraphStats& src,
                              int replays_before) {
            if (dst.seen || !src.seen.load(std::memory_order_acquire)) return;
            const int replays_after = src.replays.load(std::memory_order_relaxed);
            const int delta = std::max(0, replays_after - replays_before);
            const bool is_off = src.off.load(std::memory_order_acquire);
            if (delta == 0 && !is_off) return;
            dst.seen = true;
            dst.replays = delta;
            dst.off = is_off;
            dst.warn_off = src.warn_off.load(std::memory_order_acquire);
            if (dst.off) dst.off_reason = src.reason_str();
        };
        sync_scoped(perf_scope.mega_graph, engine_perf_.mega_graph, mega_replays_before);
        sync_scoped(perf_scope.wide_suffix, engine_perf_.wide_suffix, wide_replays_before);
        sync_scoped(perf_scope.batch_tree, engine_perf_.batch_tree, batch_tree_replays_before);
        engine_perf_.drain_worker_notes(perf_scope);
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
    PerfGates snapshot_perf_gates() const {
        PerfGates g{};
        g.decode_graph = engine_perf_.decode_graph.format();
        g.spec_graph = engine_perf_.spec_graph.format();
        g.mega_graph = engine_perf_.mega_graph.format();
        g.wide_suffix = engine_perf_.wide_suffix.format();
        g.batch_tree = engine_perf_.batch_tree.format();
        g.l2_hints = engine_perf_.l2_hints.format();
        g.l2_persist = engine_perf_.l2_persist.format();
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
        if (loop_) {
            const engine::LoopStats ls = loop_->stats();
            cached_stats_.used_ctx_tokens = ls.used_ctx_tokens;
            cached_stats_.active_slots = ls.active_slots;
            cached_stats_.max_slots = ls.max_slots;
            cached_stats_.batch_size_current = ls.active_slots;
            cached_stats_.batch_size_max = std::max(1, ls.max_slots);
            cached_stats_.preemptions = ls.preemptions;
        }
        if (store_) cached_stats_.parking = store_->stats();
        if (runtime_) cached_stats_.spill = runtime_->spill_stats();
    }

    void finalize_request_metrics(const perf::RequestScope& perf_scope, const GenerateStats& stats) {
        refresh_vram_cache();
        std::size_t vram_used_bytes = 0;
        std::size_t vram_total_bytes = 0;
        SpillStats spill{};
        {
            std::lock_guard lock(stats_mu_);
            cached_stats_.last_request = stats;
            vram_used_bytes = cached_stats_.vram_used_bytes;
            vram_total_bytes = cached_stats_.vram_total_bytes;
            spill = cached_stats_.spill;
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
            .has_spill = spill.is_active,
            .spill_mode = name_of(spill.mode),
            .spill_hit_pct = spill.hit_pct,
            .spill_cpu_misses = spill.cpu_misses,
            .spill_promotions = spill.promotions,
            .spill_crossover_tokens = spill.crossover_tokens,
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
    cuda::OwnedStream aux_park_stream_;
    cuda::Event park_handoff_ev_;
    cuda::DeviceBuffer park_bounce_;
    cuda::PinnedHost park_pinned_stage_;
    bool park_pinned_stage_failed_ = false;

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
