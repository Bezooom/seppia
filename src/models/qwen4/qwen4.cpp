#include "models/qwen4/qwen4.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/moe/nvfp4_decode.h"
#include "models/common/registry.h"
#include "models/common/spec/policy.h"
#include "models/common/weight_layout.h"
#include "models/qwen4/kernels.h"
#include "nn/moe.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr std::size_t k_max_ple_ring_bytes = std::size_t{32} << 20;
constexpr std::size_t k_kv_grow_headroom_bytes = std::size_t{256} << 20;
constexpr std::size_t k_prefill_vram_headroom_bytes = std::size_t{512} << 20;
constexpr int k_min_vram_clamped_chunk = 2048;
constexpr double k_mib_bytes = 1048576.0;

std::size_t heap_grow_delta(const cuda::Heap& heap, std::size_t target_bytes) noexcept {
    if (target_bytes == 0) return 0;
    const std::size_t gran = heap.granularity_bytes();
    const std::size_t aligned = gran > 0 ? math::align_up(target_bytes, gran) : target_bytes;
    return aligned > heap.mapped_bytes() ? aligned - heap.mapped_bytes() : 0;
}

void grow_and_zero(cuda::Heap& heap, void* base, std::size_t target_bytes, std::size_t chunk_bytes,
                   Stream stream, cuda::VmmReservoir* reservoir = nullptr) {
    const std::size_t prev = heap.mapped_bytes();
    cuda::vmm_grow_elastic(heap, target_bytes, reservoir, chunk_bytes);
    if (heap.mapped_bytes() > prev) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(base) + prev, 0,
                                   heap.mapped_bytes() - prev, stream));
    }
}

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen4Runtime>(cfg, std::move(edit_plan));
}

void report_cache(const Weights& w, Stream stream) noexcept {
    if (stream == nullptr) return;
    kernels::moe::cache::Stats sum{};
    int layers = 0;
    for (const LayerWeights& lw : w.layers) {
        if (!lw.moe.cache.is_backed()) continue;
        kernels::moe::cache::Stats s{};
        if (cudaMemcpyAsync(&s, lw.moe.cache.stats, sizeof(s), cudaMemcpyDeviceToHost, stream) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        cuda::drain_teardown(stream);
        sum.hits += s.hits;
        sum.misses += s.misses;
        ++layers;
    }
    const unsigned long long loads = sum.hits + sum.misses;
    if (layers == 0 || loads == 0) return;
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: moe-cache hit rate %.1f%% (%llu hits, %llu misses, %d layers)",
                  100.0 * static_cast<double>(sum.hits) / static_cast<double>(loads), sum.hits,
                  sum.misses, layers);
    try {
        log::info(msg);
    } catch (...) {
    }
}

}  // namespace

bool Weights::set_moe_cache_slots(int target_slots, Stream stream,
                                  cuda::VmmReservoir* reservoir) {
    if (moe_cache_planes.empty() || moe_cache_max_slots <= 0) return false;
    target_slots = std::clamp(target_slots, moe_cache_floor_slots, moe_cache_max_slots);
    if (target_slots == moe_cache_live_slots) return false;

    auto any_active = [&]() noexcept {
        for (const LayerWeights& lw : layers) {
            if (lw.moe.cache.active()) return true;
        }
        return false;
    };
    const bool was_active = any_active();

    if (target_slots < moe_cache_live_slots) {
        for (LayerWeights& lw : layers) {
            if (lw.moe.cache.is_backed()) {
                kernels::moe::cache::resize(lw.moe.cache, target_slots, stream);
            }
        }
        cuda::sync_setup(stream);
        for (MoeCachePlane& mp : moe_cache_planes) {
            const std::size_t keep_slots =
                static_cast<std::size_t>(mp.fetch_scratch_slots + target_slots);
            (void)cuda::vmm_shrink_elastic(mp.heap, keep_slots * mp.stride_bytes, nullptr,
                                           reservoir);
        }
        moe_cache_live_slots = target_slots;
    } else {
        std::size_t grown = 0;
        try {
            for (; grown < moe_cache_planes.size(); ++grown) {
                MoeCachePlane& mp = moe_cache_planes[grown];
                const std::size_t total_slots =
                    static_cast<std::size_t>(mp.fetch_scratch_slots + target_slots);
                cuda::vmm_grow_elastic(mp.heap, total_slots * mp.stride_bytes, reservoir,
                                       mp.chunk_bytes);
            }
        } catch (...) {
            for (std::size_t i = 0; i < grown; ++i) {
                MoeCachePlane& mp = moe_cache_planes[i];
                const std::size_t prev_slots =
                    static_cast<std::size_t>(mp.fetch_scratch_slots + moe_cache_live_slots);
                mp.heap.shrink(prev_slots * mp.stride_bytes);
            }
            return false;
        }
        for (LayerWeights& lw : layers) {
            if (lw.moe.cache.is_backed()) {
                kernels::moe::cache::resize(lw.moe.cache, target_slots, stream);
            }
        }
        moe_cache_live_slots = target_slots;
    }
    return was_active != any_active();
}

void register_family() { register_factory(ArchFamily::qwen4, &make_runtime); }

Qwen4Runtime::Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen4_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    if (edit_plan_.is_active()) {
        if (edit_plan_.kind != edit::Kind::steer) {
            throw std::invalid_argument("qwen4: --ablate is not supported on Qwen4 models");
        }
        for (const edit::Visit& v : edit_plan_.attn) {
            if (v.is_active()) {
                throw std::invalid_argument(
                    "qwen4: attention-branch steering is not supported on Qwen4 models");
            }
        }
        for (const edit::Visit& v : edit_plan_.mlp) {
            if (v.has_ablation()) {
                throw std::invalid_argument("qwen4: --ablate is not supported on Qwen4 models");
            }
            if (v.has_steer() && v.steer_alpha != 1.0f) {
                throw std::invalid_argument(
                    "qwen4: only pre-scaled GGUF control vectors are supported "
                    "(use --control-vector or --steer <file.gguf>)");
            }
        }
    }
    if (cfg_.policy.quant_override_dir.has_value() && !cfg_.policy.quant_override_dir->empty()) {
        throw std::invalid_argument("qwen4: --quant-override-dir is not supported on Qwen4 models");
    }
    if (cfg_.policy.embed != weights::DenseFormat::bf16) {
        throw std::invalid_argument(
            "qwen4: --layer-policy embed override is not supported on Qwen4 models");
    }
    const auto has_layer_override = [&](const std::vector<weights::DenseFormat>& fmts) {
        return std::any_of(fmts.begin(), fmts.end(), [&](weights::DenseFormat f) {
            return f != cfg_.profile.precision.dense;
        });
    };
    if (has_layer_override(cfg_.policy.wproj) || has_layer_override(cfg_.policy.wo)) {
        throw std::invalid_argument(
            "qwen4: per-layer --layer-policy overrides are not supported on Qwen4 models "
            "(only head:<fmt> is supported)");
    }

    state_->kv_fmt = require_kv_format(cfg_.profile.precision.kv);
    state_->aux_stream = cuda::OwnedStream::create(false);
    state_->fork_event = cuda::Event::create();
    state_->join_event = cuda::Event::create();
    state_->draft_bg_stream = cuda::OwnedStream::create(false);
    state_->draft_fork_event = cuda::Event::create();
    state_->draft_join_event = cuda::Event::create();
    state_->ev_in_consumed = cuda::Event::create();
    state_->ev_flush_gdn_h2d_done = cuda::Event::create();
    state_->prefill_draft_event = cuda::Event::create();
    state_->prefill_tok_done[0] = cuda::Event::create();
    state_->prefill_tok_done[1] = cuda::Event::create();
    state_->num_full = num_full_layers(model_);
    state_->num_gdn = num_gdn_layers(model_);
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(std::max(16, cfg_.max_ctx_tokens), idx_ratio);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&state_->kv_reservoir);
    }
    state_->has_ple = weights_->has_ple_table && model_.ple_layer_idx >= 0 &&
                      model_.ple_layer_idx < model_.num_layers &&
                      weights_->layers[static_cast<std::size_t>(model_.ple_layer_idx)].ple.valid();

    if (cfg_.vision_mode != gpu::VisionMode::off) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = vision::find_vision_weights(cfg_.model_path);
        if (vpath.has_value()) {
            vision_ = std::make_unique<vision::VitMergerEncoder>(
                *vpath, cfg_.facts, cfg_.profile.precision.paths, cfg_.profile.precision.vision,
                stream_.get());
        }
    }

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(graphs_enabled_, "disabled by config", false);
    const bool l2_on = paths.l2_hints == gpu::L2HintMode::evict_first;
    ps.l2_hints.hit(l2_on, l2_on ? std::string{} : gpu::l2_hints_off_reason(cfg_.facts), false);
    if (paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo) {
        ps.prefill_gemm_pin.hit(true);
    } else if (cfg_.facts.cc() == 89) {
        ps.prefill_gemm_pin.hit(false, "heuristic cuBLASLt", false);
    }
    const bool has_s8tc_moe = std::any_of(
        weights_->layers.begin(), weights_->layers.end(), [](const LayerWeights& lw) noexcept {
            return lw.moe.experts.w13_layout == weights::ExpertLayout::s8tc_16x256 ||
                   lw.moe.experts.w2_layout == weights::ExpertLayout::s8tc_16x256;
        });
    ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a || has_s8tc_moe,
                   "bf16 dequant MMA", false);
    if (weights_->exl3_lru_disabled) {
        ps.note("exl3_no_lru", "EXL3 experts bypass GPU LRU cache and run resident/mapped");
    }
    if (weights_->exl3_mtp_disabled) {
        ps.note("exl3_no_mtp", "EXL3 MTP .trellis weights are not loaded; MTP drafter inactive");
    }
}

Qwen4Runtime::~Qwen4Runtime() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) weights_->spill_moe->abort();
    if (state_) state_->ple_prefetch.shutdown();
    clear_all_graphs();
    vision_.reset();
    cuda::clear_l2_access_window(stream_.get());
    if (state_ && state_->aux_stream) {
        cuda::clear_l2_access_window(state_->aux_stream.get());
    }
    if (state_) state_->l2_persist_partition.reset();
    if (state_) {
        if (state_->step_in_in_flight && state_->ev_in_consumed) {
            cuda::drain_teardown(state_->ev_in_consumed);
            state_->step_in_in_flight = false;
        }
        if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
            cuda::drain_teardown(state_->ev_flush_gdn_h2d_done);
            state_->flush_gdn_h2d_in_flight = false;
        }
        for (std::size_t i = 0; i < state_->prefill_tok_done.size(); ++i) {
            if (state_->prefill_tok_in_flight[i]) {
                cuda::drain_teardown(state_->prefill_tok_done[i]);
                state_->prefill_tok_in_flight[i] = false;
            }
        }
    }
    if (state_ && state_->ple_copy_stream) {
        cuda::drain_teardown(state_->ple_copy_stream.get());
    }
    if (state_ && state_->draft_bg_stream) {
        cuda::drain_teardown(state_->draft_bg_stream.get());
    }
    if (state_ && state_->aux_stream) {
        cuda::drain_teardown(state_->aux_stream.get());
    }
    cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_, stream_.get());
}

draft::SharedWeights Qwen4Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->embed;
        sw.embed_norm_dev = nullptr;
        sw.unembed = weights_->lm_head;
        sw.valid_vocab_size = model_.vocab_size;
        sw.image_placeholder_token_id = model_.ple_image_token_id;
        sw.embed_on_host = weights_->embed_on_host;
    }
    return sw;
}

bool Qwen4Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

SpillStats Qwen4Runtime::spill_stats() const noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        return weights_->spill_moe->stats();
    }
    return {};
}

std::unique_ptr<draft::Drafter> Qwen4Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen4Runtime::bind_drafter(draft::Drafter* drafter) {
    flush_pending_gdn_if_needed(stream_.get());
    drafter_ = drafter;
    clear_all_graphs();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_raw_hc_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_raw_hc_ = true;
            return;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen4::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen4::bind_drafter: duplicate target tap layer");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
    }
}

void Qwen4Runtime::allocate_state(int ctx_tokens, int initial_ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    state_->max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);

    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const KvLayerBytes max_b = single_layer_kv_bytes(fmt, ctx_tokens, model_);
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;

    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->kv_k_heaps[fi].release();
        state_->kv_v_heaps[fi].release();
        state_->kv_aux_heaps[fi].release();
        state_->qsa_pool_heaps[fi].release();

        state_->kv_k_heaps[fi].reserve(max_b.k);
        state_->kv_k[f] = state_->kv_k_heaps[fi].base();
        state_->kv_v_heaps[fi].reserve(max_b.v);
        state_->kv_v[f] = state_->kv_v_heaps[fi].base();
        if (max_b.aux > 0) {
            state_->kv_aux_heaps[fi].reserve(max_b.aux);
            state_->kv_aux[f] = state_->kv_aux_heaps[fi].base();
        } else {
            state_->kv_aux[f] = nullptr;
        }
        state_->qsa_pool_heaps[fi].reserve(max_b.pool);
        state_->qsa_k_pool[f] = reinterpret_cast<uint8_t*>(state_->qsa_pool_heaps[fi].base());
    }

    const int slots = std::max(1, state_->max_slots + state_->checkpoint_slots);
    const KvLayerBytes page_b =
        single_layer_kv_bytes(fmt, kernels::attn::k_kv_page_tokens, model_);
    state_->kv_k_page_stride = static_cast<int64_t>(page_b.k);
    state_->kv_v_page_stride = static_cast<int64_t>(page_b.v);
    state_->kv_aux_page_stride = static_cast<int64_t>(page_b.aux);
    state_->sink_slot_stride = static_cast<int64_t>(math::align_up(sb, k_align_bytes));
    state_->win_slot_stride = static_cast<int64_t>(math::align_up(wb, k_align_bytes));
    state_->qsa_tail_slot_stride = static_cast<int64_t>(
        math::align_up(static_cast<std::size_t>(ratio) * idx_hd, std::size_t{64}));
    state_->gdn_conv_slot_stride =
        static_cast<int64_t>(math::align_up(gdn_conv_layer_elems(model_), std::size_t{64}));
    state_->gdn_rec_layer_stride =
        static_cast<int64_t>(math::align_up(gdn_rec_layer_elems(model_), std::size_t{64}));
    state_->gdn_rec_slot_stride =
        static_cast<int64_t>(state_->num_gdn) * state_->gdn_rec_layer_stride;
    state_->ple_conv_slot_stride =
        state_->has_ple
            ? static_cast<int64_t>(
                  math::align_up(ple_conv_state_bytes(model_) / sizeof(float), std::size_t{64}))
            : 0;

    if (sealed) {
        const std::size_t sink_layer_b =
            static_cast<std::size_t>(slots) * static_cast<std::size_t>(state_->sink_slot_stride);
        const std::size_t win_layer_b =
            static_cast<std::size_t>(slots) * static_cast<std::size_t>(state_->win_slot_stride);
        Bump b = Bump::measure();
        std::vector<std::size_t> ks_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vs_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> kw_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vw_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            ks_off[fi] = model::bump_offset(b, sink_layer_b, k_align_bytes);
            vs_off[fi] = model::bump_offset(b, sink_layer_b, k_align_bytes);
            kw_off[fi] = model::bump_offset(b, win_layer_b, k_align_bytes);
            vw_off[fi] = model::bump_offset(b, win_layer_b, k_align_bytes);
        }
        state_->kv_fixed_arena.resize(b.used_bytes(k_align_bytes));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->kv_k_sink[f] = state_->kv_fixed_arena.at(ks_off[fi]);
            state_->kv_v_sink[f] = state_->kv_fixed_arena.at(vs_off[fi]);
            state_->kv_k_win[f] = state_->kv_fixed_arena.at(kw_off[fi]);
            state_->kv_v_win[f] = state_->kv_fixed_arena.at(vw_off[fi]);
        }
    } else {
        for (int f = 0; f < state_->num_full; ++f) {
            state_->kv_k_sink[f] = nullptr;
            state_->kv_v_sink[f] = nullptr;
            state_->kv_k_win[f] = nullptr;
            state_->kv_v_win[f] = nullptr;
        }
    }

    {
        const std::size_t tail_layer_b = static_cast<std::size_t>(slots) *
                                         static_cast<std::size_t>(state_->qsa_tail_slot_stride) *
                                         sizeof(float);
        Bump b = Bump::measure();
        std::vector<std::size_t> t_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            t_off[static_cast<std::size_t>(f)] = model::bump_offset(b, tail_layer_b, k_align_bytes);
        }
        state_->qsa_tail_arena.resize(b.used_bytes(k_align_bytes));
        for (int f = 0; f < state_->num_full; ++f) {
            state_->qsa_k_tail[f] = reinterpret_cast<float*>(
                state_->qsa_tail_arena.at(t_off[static_cast<std::size_t>(f)]));
        }
    }

    const bool has_vmm = cuda::vmm_supported();
    if (cfg_.kv_grow && !has_vmm) {
        perf::state().note("vmm_fallback", "qwen4: VMM unavailable; disabled --kv-grow");
    }
    const int want_init = initial_ctx_tokens > 0 ? std::clamp(initial_ctx_tokens, 16, ctx_tokens)
                                                 : k_kv_grow_init_tokens;
    state_->kv_grow_active = cfg_.kv_grow && has_vmm && ctx_tokens > want_init;
    state_->init_mapped_ctx = state_->kv_grow_active ? want_init : ctx_tokens;
    state_->mapped_ctx = 0;
    set_kv_mapped_tokens(state_->init_mapped_ctx);

    {
        const std::size_t conv_b = static_cast<std::size_t>(slots) *
                                   static_cast<std::size_t>(state_->gdn_conv_slot_stride) *
                                   sizeof(float);
        const std::size_t rec_total_b = static_cast<std::size_t>(slots) *
                                        static_cast<std::size_t>(state_->gdn_rec_slot_stride) *
                                        sizeof(float);
        Bump b = Bump::measure();
        std::array<std::vector<std::size_t>, 2> c_off{};
        for (int bank = 0; bank < 2; ++bank) {
            c_off[static_cast<std::size_t>(bank)].resize(static_cast<std::size_t>(state_->num_gdn));
            for (int g = 0; g < state_->num_gdn; ++g) {
                c_off[static_cast<std::size_t>(bank)][static_cast<std::size_t>(g)] =
                    model::bump_offset(b, conv_b, k_align_bytes);
            }
        }
        const std::size_t rec_base_off =
            rec_total_b > 0 ? model::bump_offset(b, rec_total_b, k_align_bytes) : 0;
        state_->gdn_arena.resize(b.used_bytes(k_align_bytes));
        for (int bank = 0; bank < 2; ++bank) {
            state_->gdn_conv[static_cast<std::size_t>(bank)].resize(
                static_cast<std::size_t>(state_->num_gdn));
        }
        state_->gdn_rec.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_rec_base =
            rec_total_b > 0 ? reinterpret_cast<float*>(state_->gdn_arena.at(rec_base_off))
                            : nullptr;
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            state_->gdn_conv[0][gi] = reinterpret_cast<float*>(state_->gdn_arena.at(c_off[0][gi]));
            state_->gdn_conv[1][gi] = reinterpret_cast<float*>(state_->gdn_arena.at(c_off[1][gi]));
            state_->gdn_rec[gi] = state_->gdn_rec_base +
                                  gi * static_cast<std::size_t>(state_->gdn_rec_layer_stride);
        }

        cuda::clear_l2_access_window(stream_.get());
        if (state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
        state_->l2_persist_partition.reset();
        state_->l2_persist_spec = {};
        state_->l2_persist_window_bytes = 0;
        state_->l2_window_suspended = false;
        const std::size_t per_slot_rec_bytes =
            static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float);
        const std::size_t per_slot_gdn_bytes =
            per_slot_rec_bytes + static_cast<std::size_t>(state_->num_gdn) *
                                     static_cast<std::size_t>(state_->gdn_conv_slot_stride) *
                                     sizeof(float);
        if (cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state &&
            state_->gdn_rec_base != nullptr && per_slot_rec_bytes > 0 &&
            cfg_.facts.persisting_l2_max_bytes > 0 &&
            per_slot_gdn_bytes * 10u <= cfg_.facts.l2_bytes * 9u) {
            const std::size_t max_win = cfg_.facts.access_policy_max_window_bytes > 0
                                            ? cfg_.facts.access_policy_max_window_bytes
                                            : per_slot_rec_bytes;
            const std::size_t win_bytes = std::min(per_slot_rec_bytes, max_win);
            const std::size_t part_bytes = std::min(win_bytes, cfg_.facts.persisting_l2_max_bytes);
            if (part_bytes > 0 && win_bytes > 0) {
                state_->l2_persist_partition = cuda::L2PersistPartition(part_bytes);
                const float hit_ratio =
                    std::min(1.0f, static_cast<float>(part_bytes) / static_cast<float>(win_bytes));
                const cuda::L2WindowSpec spec{
                    .base_ptr = state_->gdn_rec_base,
                    .num_bytes = win_bytes,
                    .hit_ratio = hit_ratio,
                    .hit_prop = cudaAccessPropertyPersisting,
                    .miss_prop = cudaAccessPropertyStreaming,
                };
                if (cuda::apply_l2_access_window(stream_.get(), spec)) {
                    if (state_->aux_stream) {
                        (void)cuda::apply_l2_access_window(state_->aux_stream.get(), spec);
                    }
                    state_->l2_persist_spec = spec;
                    state_->l2_persist_window_bytes = win_bytes;
                    state_->l2_window_suspended = false;
                    perf::state().l2_persist.hit(true);
                } else {
                    state_->l2_persist_partition.reset();
                    perf::state().l2_persist.hit(false, "apply_failed", true);
                }
            }
        } else if (cfg_.profile.precision.paths.l2_persist != gpu::L2PersistMode::active_state) {
            perf::state().l2_persist.hit(false, "disabled by profile", false);
        } else if (per_slot_gdn_bytes * 10u > cfg_.facts.l2_bytes * 9u) {
            perf::state().l2_persist.hit(false, "state exceeds L2", false);
        } else {
            perf::state().l2_persist.hit(false, "unavailable", false);
        }
    }

    if (state_->has_ple) {
        const std::size_t ple_b = static_cast<std::size_t>(slots) *
                                  static_cast<std::size_t>(state_->ple_conv_slot_stride) *
                                  sizeof(float);
        state_->ple_state_arena.resize(math::align_up(ple_b, k_align_bytes));
        state_->ple_conv = reinterpret_cast<float*>(state_->ple_state_arena.data());
    }

    const int max_bucket_rows =
        static_cast<int>(pick_step_row_bucket(k_max_step_rows, cfg_.facts.vram_bytes));
    const int stash_rows =
        std::max({max_bucket_rows, state_->max_slots, state_->fitted_spec_verify_rows});
    allocate_gdn_stash(stash_rows);

    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const kernels::head::WorkspaceBytes hwb = kernels::head::workspace_bytes(k_max_step_rows);
        const kernels::moe::Shape mshape = nn::moe_shape(model_);
        kernels::moe::WorkspaceBytes mwb = kernels::moe::workspace_bytes(
            nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths),
            std::max(k_max_step_rows, kernels::moe::k_s8tc_max_decode_m), 0, mshape);
        mwb.scratch_bytes = std::max(
            mwb.scratch_bytes,
            kernels::moe::nvfp4_bf16tc_scratch_bytes(kernels::moe::k_nvfp4_max_decode_m, mshape));
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, kernels::dense::k_max_batch_decode_m,
            mshape.experts);

        Bump b = Bump::measure();
        const std::size_t o_step_in = model::bump_offset(b, sizeof(StepInDev), k_align_bytes);
        const std::size_t o_step_out = model::bump_offset(b, sizeof(StepOutDev), k_align_bytes);
        const std::size_t o_tree_spec =
            model::bump_offset(b, sizeof(kernels::TreeSpec), k_align_bytes);
        const std::size_t o_emb = model::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * model_.hidden * 2, k_align_bytes);
        const std::size_t o_hc = model::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * hc_dim * 2, k_align_bytes);
        const std::size_t o_log = model::bump_offset(
            b, static_cast<std::size_t>(k_max_decode_m) * model_.vocab_size * 4, k_align_bytes);
        const std::size_t o_arg =
            model::bump_offset(b, static_cast<std::size_t>(k_max_step_rows) * sizeof(int32_t),
                               k_align_bytes);
        const std::size_t o_tk_ids = model::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * k_graph_top_k * sizeof(int32_t),
            k_align_bytes);
        const std::size_t o_tk_vals = model::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * k_graph_top_k * sizeof(float),
            k_align_bytes);
        const std::size_t o_acc =
            model::bump_offset(b, sizeof(kernels::head::AcceptResult), k_align_bytes);
        const std::size_t o_hws = model::bump_offset(b, hwb.scratch_bytes, k_align_bytes);
        const std::size_t o_hct = model::bump_offset(b, hwb.counter_bytes, k_align_bytes);
        const bool spec_enabled = (drafter_ != nullptr);
        const std::size_t o_vp =
            spec_enabled
                ? model::bump_offset(
                      b, kernels::head::verify_probs_bytes(k_max_decode_m, model_.vocab_size),
                      k_align_bytes)
                : 0;
        const std::size_t o_vr =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_resid_bytes(model_.vocab_size),
                                     k_align_bytes)
                : 0;
        const std::size_t o_ptok =
            model::bump_offset(b, k_max_step_rows * sizeof(int32_t), k_align_bytes);
        const int bm_words = kernels::head::bitmask_words(model_.vocab_size);
        const int bm_stride = kernels::head::bitmask_stride_words(model_.vocab_size);
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);
        const std::size_t o_bm = model::bump_offset(b, bm_bytes, k_align_bytes);
        const std::size_t o_pen =
            model::bump_offset(b, penalty_dev_bytes(model_.vocab_size), k_align_bytes);
        const std::size_t taps_b =
            num_taps_ > 0 ? static_cast<std::size_t>(k_max_step_rows) *
                                static_cast<std::size_t>(num_taps_) *
                                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                          : 0;
        const std::size_t o_taps = taps_b > 0 ? model::bump_offset(b, taps_b, k_align_bytes) : 0;
        const std::size_t o_mws =
            mwb.scratch_bytes > 0 ? model::bump_offset(b, mwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_mct =
            mwb.counter_bytes > 0 ? model::bump_offset(b, mwb.counter_bytes, k_align_bytes) : 0;
        const std::size_t o_rws =
            rwb.scratch_bytes > 0 ? model::bump_offset(b, rwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_rct =
            rwb.counter_bytes > 0 ? model::bump_offset(b, rwb.counter_bytes, k_align_bytes) : 0;
        const int gdn_vh = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const std::size_t gdn_ct_bytes =
            state_->num_gdn > 0 ? static_cast<std::size_t>(slots) *
                                      static_cast<std::size_t>(gdn_vh) * sizeof(int32_t)
                                : 0;
        const std::size_t o_gct =
            gdn_ct_bytes > 0 ? model::bump_offset(b, gdn_ct_bytes, k_align_bytes) : 0;

        state_->fixed_io_arena.resize(b.used_bytes(k_align_bytes));
        state_->step_in_dev = reinterpret_cast<StepInDev*>(state_->fixed_io_arena.at(o_step_in));
        state_->step_out_dev = reinterpret_cast<StepOutDev*>(state_->fixed_io_arena.at(o_step_out));
        state_->dev_tree_spec =
            reinterpret_cast<kernels::TreeSpec*>(state_->fixed_io_arena.at(o_tree_spec));
        state_->dev_embed_stage =
            reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_emb));
        state_->dev_hc_mid = reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_hc));
        state_->dev_logits = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_log));
        state_->dev_argmax = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_arg));
        state_->dev_topk_ids = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tk_ids));
        state_->dev_topk_vals = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_tk_vals));
        state_->dev_accept =
            reinterpret_cast<kernels::head::AcceptResult*>(state_->fixed_io_arena.at(o_acc));
        state_->head_scratch = state_->fixed_io_arena.at(o_hws);
        state_->head_scratch_bytes = hwb.scratch_bytes;
        state_->head_counters = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_hct));
        state_->head_counter_bytes = hwb.counter_bytes;
        state_->verify_probs =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vp)) : nullptr;
        state_->verify_resid =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vr)) : nullptr;
        state_->dev_prop_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_ptok));
        state_->dev_bitmask = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_bm));
        state_->bitmask_words = bm_words;
        state_->bitmask_stride_words = bm_stride;
        bind_penalty_dev(state_->fixed_io_arena.at(o_pen), model_.vocab_size, state_->penalty_buf);
        state_->dev_taps =
            taps_b > 0 ? reinterpret_cast<uint16_t*>(state_->fixed_io_arena.at(o_taps)) : nullptr;
        state_->moe_scratch = mwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_mws) : nullptr;
        state_->moe_scratch_bytes = mwb.scratch_bytes;
        state_->moe_counters =
            mwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_mct))
                                  : nullptr;
        state_->moe_counter_bytes = mwb.counter_bytes;
        state_->router_scratch = rwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_rws) : nullptr;
        state_->router_scratch_bytes = rwb.scratch_bytes;
        state_->router_counters =
            rwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_rct))
                                  : nullptr;
        state_->router_counter_bytes = rwb.counter_bytes;
        state_->gdn_norm_counters =
            gdn_ct_bytes > 0 ? reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_gct))
                             : nullptr;
        state_->gdn_norm_counter_bytes = gdn_ct_bytes;

        CUDA_CHECK(cudaMemsetAsync(state_->step_in_dev, 0, sizeof(StepInDev), stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(state_->step_out_dev, 0, sizeof(StepOutDev), stream_.get()));
        if (state_->head_counters && state_->head_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes,
                                       stream_.get()));
        }
        if (state_->moe_counters && state_->moe_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->moe_counters, 0, state_->moe_counter_bytes,
                                       stream_.get()));
        }
        if (state_->router_counters && state_->router_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->router_counters, 0, state_->router_counter_bytes,
                                       stream_.get()));
        }
        if (state_->gdn_norm_counters && state_->gdn_norm_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->gdn_norm_counters, 0,
                                       state_->gdn_norm_counter_bytes, stream_.get()));
        }
        state_->step_io.allocate(false);
        state_->step_in_in_flight = false;
    }

    {
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(state_->bitmask_stride_words) *
                                     sizeof(uint32_t);
        const std::size_t pen_host_off = math::align_up(4096 + bm_bytes, k_align_bytes);
        const std::size_t io_bytes = pen_host_off + penalty_host_bytes();
        auto pinned = cuda::try_pin(io_bytes);
        if (!pinned) {
            perf::state().note("unpinned_host", "qwen4: decode IO buffer fell back to pageable");
        }
        state_->io_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(io_bytes);
        std::byte* p = state_->io_pinned.data();
        static_assert(sizeof(draft::TreeDraftMeta) <= 128);
        state_->host_tree_meta_pinned = reinterpret_cast<draft::TreeDraftMeta*>(p);
        state_->host_out_token_pinned = reinterpret_cast<int32_t*>(p + 128);
        state_->host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(p + 192);
        state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + 256);
        state_->host_draft_tokens_pinned = reinterpret_cast<int32_t*>(p + 320);
        state_->host_ple_prev_ring = reinterpret_cast<int32_t*>(p + 2048);
        state_->ple_prev_ring_slot = 0;
        state_->host_bitmask_pinned = reinterpret_cast<uint32_t*>(p + 4096);
        bind_penalty_host(p + pen_host_off, state_->penalty_buf);
    }

    if (state_->has_ple) {
        state_->ple_prefetch.drain();
        if (state_->ple_copy_stream) cuda::sync_setup(state_->ple_copy_stream.get());
        CUDA_CHECK(cudaGetDevice(&state_->ple_device_id));
        state_->ple_copy_stream = cuda::OwnedStream::create(false);
        for (int s = 0; s < 2; ++s) {
            const auto idx = static_cast<std::size_t>(s);
            state_->ple_ready_event[idx] = cuda::Event::create();
            state_->ple_consumed_event[idx] = cuda::Event::create();
            state_->ple_host_done[idx] = cuda::Event::create();
        }
        state_->ple_host_in_flight = {false, false};
        state_->ple_dev_in_use = {false, false};
        state_->ple_ring_slot = 0;
        state_->ple_active_slot = 0;
        state_->ple_row_bytes = weights_->ple_table.row_bytes();
        const int n_heads = weights_->ple_table.params().n_heads;
        const int chunk_cap = std::max(k_max_step_rows, cfg_.profile.prefill_chunk_tokens);
        const std::size_t per_tok_bytes = static_cast<std::size_t>(n_heads) * state_->ple_row_bytes;
        std::size_t max_ring_bytes = k_max_ple_ring_bytes;
        if (!os::has_ram_headroom(max_ring_bytes * 2u, os::host_pin_headroom_bytes())) {
            max_ring_bytes = std::min(max_ring_bytes, std::size_t{8} << 20);
        }
        const std::size_t want_bytes =
            std::min(max_ring_bytes, static_cast<std::size_t>(chunk_cap) * per_tok_bytes);
        const std::size_t stage_bytes = math::align_up(
            std::max(want_bytes, static_cast<std::size_t>(k_max_step_rows) * per_tok_bytes),
            k_align_bytes);
        state_->ple_max_stage_tokens = static_cast<int>(stage_bytes / per_tok_bytes);
        for (int s = 0; s < 2; ++s) {
            const auto idx = static_cast<std::size_t>(s);
            auto pinned = cuda::try_pin(stage_bytes);
            if (!pinned) {
                perf::state().note("unpinned_host", "qwen4: PLE staging ring fell back to pageable");
            }
            state_->ple_host_ring[idx] =
                pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(stage_bytes);
            state_->ple_dev_raw[idx] = cuda::DeviceBuffer(stage_bytes);
        }
    }
}

std::size_t Qwen4Runtime::measure_decode_scratch_bytes(int max_batch_rows) const {
    std::size_t decode_bytes = 4096;
    const int cap_rows = std::clamp(
        std::max(max_batch_rows,
                 static_cast<int>(pick_step_row_bucket(k_max_step_rows, cfg_.facts.vram_bytes))),
        1, k_max_step_rows);
    const uint8_t base_probe_flags =
        static_cast<uint8_t>((edit_plan_.is_active() ? k_step_flag_cvec_steer : uint8_t{0}) |
                             k_step_flag_sparse_qsa);

    auto probe = [&](const StepGraphKey& key) {
        nn::Ctx m = nn::Ctx::measure();
        forward_step(m, key, nullptr);
        decode_bytes = std::max(decode_bytes, m.total_bytes());
    };

    for (int m = 1; m <= std::min(cap_rows, k_max_decode_m); ++m) {
        const auto br = static_cast<uint8_t>(m);
        for (StepHeadKind hk :
             {StepHeadKind::dense_logits, StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                probe(StepGraphKey{br, hk, StepKind::linear_decode, flags});
                probe(StepGraphKey{br, hk, StepKind::solo_verify_only, flags});
            }
        }
    }

    if (k_evict_tree_m <= cap_rows) {
        for (StepHeadKind hk : {StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                probe(StepGraphKey{static_cast<uint8_t>(k_evict_tree_m), hk,
                                   StepKind::solo_drafter_mega, flags});
            }
        }
    }

    for (uint8_t br : k_step_row_buckets_48g) {
        if (static_cast<int>(br) > cap_rows) continue;
        const uint8_t probe_slots = static_cast<uint8_t>(
            std::min<int>(std::max(1, state_->max_slots), static_cast<int>(br)));
        for (StepHeadKind hk :
             {StepHeadKind::dense_logits, StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                if (static_cast<int>(br) > k_max_decode_m && hk != StepHeadKind::dense_logits) {
                    probe(StepGraphKey{br, hk, StepKind::solo_verify_only, flags});
                }
                if (br == k_max_decode_m && hk != StepHeadKind::dense_logits) {
                    probe(StepGraphKey{br, hk, StepKind::solo_drafter_mega, flags});
                }
                if (paged_bit != 0u && static_cast<int>(br) <= std::max(1, max_batch_rows)) {
                    probe(StepGraphKey{br, hk, StepKind::batch_verify, flags, probe_slots});
                    if (hk == StepHeadKind::dense_logits) {
                        const uint8_t mod_bm_flags = static_cast<uint8_t>(
                            flags | k_step_flag_has_modifiers | k_step_flag_has_bitmask);
                        probe(StepGraphKey{br, hk, StepKind::batch_verify, mod_bm_flags,
                                           probe_slots});
                        if (static_cast<int>(br) <= 16) {
                            probe(StepGraphKey{br, StepHeadKind::prefill_last,
                                               StepKind::batch_verify, flags, 1});
                        }
                    }
                }
            }
        }
    }
    return decode_bytes;
}

std::size_t Qwen4Runtime::measure_prefill_scratch_bytes(int m_chunk) const {
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;
    nn::Ctx mp = nn::Ctx::measure();
    auto hc_state = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
    HcPrefillCache hc_cache = init_hc_prefill_cache(mp, m_chunk);
    HcPrefillCache* const hc_cache_ptr = hc_cache.enabled ? &hc_cache : nullptr;
    auto hc_norm = hc_cache.enabled ? nn::Tensor<__nv_bfloat16>{}
                                    : mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
    if (num_taps_ > 0) (void)mp.alloc<uint16_t>(m_chunk, num_taps_ * model_.hidden);
    (void)mp.alloc<int32_t>(m_chunk, 3);
    if (state_->has_ple && weights_->ple_uva_dev_ptr != nullptr) {
        (void)mp.alloc<int32_t>(m_chunk, 1);
    }
    {
        auto sc = mp.scope();
        if (!weights_->embed_on_host) (void)mp.alloc<int32_t>(m_chunk, 1);
        (void)mp.alloc<__nv_bfloat16>(m_chunk, model_.hidden);
    }
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(mp, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr, true,
                  false, nullptr, nullptr, nullptr, 0, nullptr, {}, nullptr, hc_cache_ptr,
                  next_layer_hc(il, model_.num_layers));
    }
    {
        bool dummy_q8 = false;
        (void)run_hc_mix(mp, weights_->hc_head, hc_state, {}, nullptr, false, false, nullptr, 0, -1,
                         dummy_q8, hc_cache_ptr);
    }
    const int head_rows = std::min(std::max(1, state_->max_slots), k_lm_head_strip_rows);
    for (int rows : {1, head_rows}) {
        auto head_sc = mp.scope();
        auto last_hc = mp.alloc<__nv_bfloat16>(rows, hc_dim);
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(mp, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                  nullptr, 0, -1, dummy_q8);
        if (rows > 1) (void)mp.alloc<float>(rows, model_.vocab_size);
        make_lm_head().forward(mp, final_h, {nullptr, rows, model_.vocab_size});
    }
    return mp.total_bytes();
}

void Qwen4Runtime::allocate_scratch() {
    const int raw_batch_rows = std::max({1, state_->max_slots, state_->fitted_spec_verify_rows});
    const int max_batch_rows = std::max(
        raw_batch_rows,
        static_cast<int>(pick_step_row_bucket(raw_batch_rows, cfg_.facts.vram_bytes)));
    state_->decode_scratch.resize(measure_decode_scratch_bytes(max_batch_rows));

    int cap = std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
    if (state_->max_ctx > 0) cap = std::min(cap, state_->max_ctx);
    if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    std::size_t peak_prefill = measure_prefill_scratch_bytes(cap);
    if (cap > k_min_vram_clamped_chunk) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t avail_bytes = free_bytes + state_->prefill_scratch.capacity_bytes();
        const std::size_t reserve_bytes =
            pruned_unembed_reserve_bytes() +
            std::max(k_prefill_vram_headroom_bytes, cfg_.vram_floor_bytes);
        const std::size_t budget_bytes =
            avail_bytes > reserve_bytes ? (avail_bytes - reserve_bytes) : 0;
        const int req_cap = cap;
        while (cap > k_min_vram_clamped_chunk && peak_prefill > budget_bytes) {
            cap = std::max(k_min_vram_clamped_chunk, cap / 2);
            peak_prefill = measure_prefill_scratch_bytes(cap);
        }
        if (cap < req_cap) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "qwen4: clamped prefill_chunk %d -> %d to fit VRAM (scratch %.0f MiB)",
                          req_cap, cap, static_cast<double>(peak_prefill) / k_mib_bytes);
            log::info(msg);
        }
    }
    state_->prefill_chunk_cap = cap;
    for (int tail_m : {255, 128, 127, 63, 49, 48, 17, 16}) {
        if (tail_m > 0 && tail_m < cap) {
            peak_prefill = std::max(peak_prefill, measure_prefill_scratch_bytes(tail_m));
        }
    }
    state_->prefill_scratch.resize(std::max(peak_prefill, std::size_t{4096}));
}

void Qwen4Runtime::ensure_kv_capacity(int needed_tokens) {
    if (needed_tokens <= state_->mapped_ctx) return;
    const int target =
        std::min(state_->max_ctx, math::align_up(needed_tokens, k_kv_grow_step_tokens));
    set_kv_mapped_tokens(target);
}

void Qwen4Runtime::set_kv_mapped_tokens(int target_tokens) {
    if (state_->num_full <= 0) {
        state_->mapped_ctx = std::clamp(target_tokens, 0, state_->max_ctx);
        return;
    }
    const int clamped = std::clamp(target_tokens, state_->init_mapped_ctx, state_->max_ctx);
    if (clamped == state_->mapped_ctx) return;
    clear_all_graphs();
    if (clamped > state_->mapped_ctx) {
        grow_kv_mapped(clamped);
    } else {
        shrink_kv_mapped(clamped);
    }
}

void Qwen4Runtime::grow_kv_mapped(int target_tokens) {
    const KvLayerBytes b = single_layer_kv_bytes(state_->kv_fmt, target_tokens, model_);
    const bool is_initial = state_->mapped_ctx == 0;
    const int prev_ctx = state_->mapped_ctx;
    const int prev_slots = weights_->moe_cache_live_slots;
    std::size_t need_bytes = 0;
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        need_bytes += heap_grow_delta(state_->kv_k_heaps[fi], b.k) +
                      heap_grow_delta(state_->kv_v_heaps[fi], b.v) +
                      heap_grow_delta(state_->qsa_pool_heaps[fi], b.pool);
        if (b.aux > 0) need_bytes += heap_grow_delta(state_->kv_aux_heaps[fi], b.aux);
    }
    if (!is_initial && need_bytes > 0 && weights_->spill_moe != nullptr) {
        const std::size_t usable_vram = vram::usable_bytes_above_floor(-1, cfg_.vram_floor_bytes);
        if (usable_vram < need_bytes + k_kv_grow_headroom_bytes) {
            const std::size_t deficit = (need_bytes + k_kv_grow_headroom_bytes) - usable_vram;
            (void)weights_->spill_moe->set_kv_lend_bytes(
                weights_->spill_moe->lent_bytes() + deficit, stream_.get());
        }
    }
    if (!is_initial && need_bytes > 0 && weights_->moe_cache_slot_bytes > 0 &&
        weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
        std::size_t usable_vram = vram::usable_bytes_above_floor(-1, cfg_.vram_floor_bytes);
        while (usable_vram < need_bytes + k_kv_grow_headroom_bytes &&
               weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
            const std::size_t deficit = (need_bytes + k_kv_grow_headroom_bytes) - usable_vram;
            const int drop = std::max(
                1, static_cast<int>(math::ceil_div(deficit, weights_->moe_cache_slot_bytes)));
            const int next_slots = std::max(weights_->moe_cache_floor_slots,
                                            weights_->moe_cache_live_slots - drop);
            if (weights_->set_moe_cache_slots(next_slots, stream_.get(), &state_->kv_reservoir)) {
                clear_all_graphs();
            }
            usable_vram = vram::usable_bytes_above_floor(-1, cfg_.vram_floor_bytes) +
                          state_->kv_reservoir.cached_bytes();
        }
    }
    const KvLayerBytes step =
        is_initial ? KvLayerBytes{}
                   : single_layer_kv_bytes(state_->kv_fmt, k_kv_grow_step_tokens, model_);
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        grow_and_zero(state_->kv_k_heaps[fi], state_->kv_k[f], b.k, step.k, stream_.get(),
                      &state_->kv_reservoir);
        grow_and_zero(state_->kv_v_heaps[fi], state_->kv_v[f], b.v, step.v, stream_.get(),
                      &state_->kv_reservoir);
        if (b.aux > 0) {
            grow_and_zero(state_->kv_aux_heaps[fi], state_->kv_aux[f], b.aux, step.aux,
                          stream_.get(), &state_->kv_reservoir);
        }
        grow_and_zero(state_->qsa_pool_heaps[fi], state_->qsa_k_pool[f], b.pool, step.pool,
                      stream_.get(), &state_->kv_reservoir);
    }
    state_->kv_reservoir.clear();
    state_->mapped_ctx = target_tokens;
    if (!is_initial && weights_->moe_cache_live_slots != prev_slots) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: kv-grow %d -> %d tokens, moe-cache %d -> %d/%d slots",
                      prev_ctx, state_->mapped_ctx, prev_slots, weights_->moe_cache_live_slots,
                      model_.experts);
        log::info(msg);
    }
}

void Qwen4Runtime::shrink_kv_mapped(int target_tokens) {
    const KvLayerBytes b = single_layer_kv_bytes(state_->kv_fmt, target_tokens, model_);
    const int prev_ctx = state_->mapped_ctx;
    cuda::sync_setup(stream_.get());
    clear_all_graphs();
    const bool keep_for_moe =
        (weights_->moe_cache_slot_bytes > 0 &&
         weights_->moe_cache_live_slots < weights_->moe_cache_max_slots) ||
        (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0);
    cuda::VmmReservoir* res = keep_for_moe ? &state_->kv_reservoir : nullptr;
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        (void)cuda::vmm_shrink_elastic(state_->kv_k_heaps[fi], b.k, nullptr, res);
        (void)cuda::vmm_shrink_elastic(state_->kv_v_heaps[fi], b.v, nullptr, res);
        if (b.aux > 0) (void)cuda::vmm_shrink_elastic(state_->kv_aux_heaps[fi], b.aux, nullptr, res);
        (void)cuda::vmm_shrink_elastic(state_->qsa_pool_heaps[fi], b.pool, nullptr, res);
    }
    state_->mapped_ctx = target_tokens;

    if (!keep_for_moe) {
        state_->kv_reservoir.clear();
        return;
    }
    if (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0) {
        (void)weights_->spill_moe->set_kv_lend_bytes(0, stream_.get());
        state_->kv_reservoir.clear();
        return;
    }
    const std::size_t usable_vram =
        vram::usable_bytes_above_floor(-1, cfg_.vram_floor_bytes) +
        state_->kv_reservoir.cached_bytes();
    const std::size_t avail =
        usable_vram > k_kv_grow_headroom_bytes ? usable_vram - k_kv_grow_headroom_bytes : 0;
    int next_slots = weights_->moe_cache_max_slots;
    while (next_slots > weights_->moe_cache_live_slots) {
        std::size_t regrow_bytes = 0;
        for (const MoeCachePlane& mp : weights_->moe_cache_planes) {
            const std::size_t target_slots =
                static_cast<std::size_t>(mp.fetch_scratch_slots + next_slots);
            regrow_bytes += heap_grow_delta(mp.heap, target_slots * mp.stride_bytes);
        }
        if (regrow_bytes <= avail) break;
        --next_slots;
    }
    if (next_slots > weights_->moe_cache_live_slots) {
        const int prev_slots = weights_->moe_cache_live_slots;
        if (weights_->set_moe_cache_slots(next_slots, stream_.get(), &state_->kv_reservoir)) {
            clear_all_graphs();
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: kv-shrink %d -> %d tokens, moe-cache %d -> %d/%d slots",
                      prev_ctx, state_->mapped_ctx, prev_slots, weights_->moe_cache_live_slots,
                      model_.experts);
        log::info(msg);
    }
    state_->kv_reservoir.clear();
}

bool Qwen4Runtime::can_use_pruned_unembed() const noexcept {
    return cfg_.use_pruned_unembed && weights_ != nullptr &&
           model::PrunedHead::supports(weights_->lm_head);
}

std::size_t Qwen4Runtime::pruned_unembed_reserve_bytes() const noexcept {
    if (!can_use_pruned_unembed()) return 0;
    return state_->pruned_unembed.reserve_bytes(weights_->lm_head, model_.vocab_size);
}

std::size_t Qwen4Runtime::finalize_reserve_bytes() const noexcept {
    std::size_t total = pruned_unembed_reserve_bytes();
    if (!state_->batch_pool_initialized) {
        total += measure_slot_state_bytes();
        const int eff_ctx = std::max(state_->max_ctx, cfg_.max_ctx_tokens);
        int target_chunk =
            std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
        if (eff_ctx > 0) target_chunk = std::min(target_chunk, eff_ctx);
        if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
            target_chunk = std::min(target_chunk, state_->ple_max_stage_tokens);
        }
        const std::size_t est_free =
            !cfg_.memory_plan.cards.empty()
                ? cfg_.memory_plan.cards[0].estimated_free_vram_bytes
                : (cfg_.facts.vram_bytes / 4u);
        const std::size_t plan_scratch =
            !cfg_.memory_plan.cards.empty()
                ? cfg_.memory_plan.cards[0].scratch_and_graph_bytes
                : std::size_t{0};
        const std::size_t pre_pool_avail =
            (est_free + plan_scratch) > cfg_.vram_floor_bytes
                ? ((est_free + plan_scratch) - cfg_.vram_floor_bytes)
                : std::size_t{0};
        const bool tight_vram =
            cfg_.memory_plan.has_spilled_experts || pre_pool_avail < (std::size_t{2} << 30);
        if (tight_vram) {
            target_chunk = std::min(target_chunk, 2048);
        }
        const int planned_slots = std::max(1, cfg_.memory_plan.recommended_max_slots);
        const int solo_rows = cfg_.enable_spec ? k_max_decode_m : 1;
        const int max_verify_cap =
            std::min(k_max_spec_verify_rows, draft::k_batch_max_verify_rows);
        int reserve_decode_rows =
            tight_vram ? solo_rows : std::max(solo_rows, planned_slots);
        if (weights_ != nullptr && weights_->spill_moe != nullptr) {
            reserve_decode_rows = std::min(reserve_decode_rows, k_spill_max_decode_rows);
        }
        reserve_decode_rows = std::min(reserve_decode_rows, max_verify_cap);
        const int base_stash_rows = std::max(
            solo_rows,
            static_cast<int>(pick_step_row_bucket(solo_rows, cfg_.facts.vram_bytes)));
        total += static_cast<std::size_t>(base_stash_rows) * measure_spec_verify_row_bytes();
        try {
            total += measure_decode_scratch_bytes(reserve_decode_rows);
            total += measure_prefill_scratch_bytes(target_chunk);
        } catch (...) {
            const std::size_t hidden = static_cast<std::size_t>(std::max(1, model_.hidden));
            total += std::max<std::size_t>(std::size_t{128} << 20, hidden * 32768u);
            total += std::max<std::size_t>(std::size_t{256} << 20,
                                           static_cast<std::size_t>(target_chunk) * hidden * 64u);
        }
        if (kv::is_sealed(state_->kv_fmt) && eff_ctx >= 65536) {
            const std::size_t want_seal =
                eff_ctx >= 262144 ? (std::size_t{512} << 20) : (std::size_t{256} << 20);
            const std::size_t seal_cap =
                est_free > cfg_.vram_floor_bytes
                    ? std::min(want_seal, (est_free - cfg_.vram_floor_bytes) / 3u)
                    : std::size_t{0};
            total += seal_cap;
        }
        const std::size_t ple_dev_est = state_->has_ple ? (k_max_ple_ring_bytes * 2u) : 0;
        const std::size_t heaps_per_full =
            single_layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_).aux > 0
                ? 4u
                : 3u;
        const std::size_t vmm_round_est = static_cast<std::size_t>(std::max(0, state_->num_full)) *
                                          heaps_per_full * (std::size_t{2} << 20);
        const std::size_t fixed_misc = std::size_t{64} << 20;
        total += ple_dev_est + vmm_round_est + fixed_misc;
    }
    return total;
}

void Qwen4Runtime::init_pruned_unembed() {
    if (!can_use_pruned_unembed()) return;
    constexpr std::size_t k_pruned_headroom_bytes = std::size_t{256} << 20;
    state_->pruned_unembed.init(weights_->lm_head, model_.vocab_size, cfg_.facts, stream_.get(),
                                k_pruned_headroom_bytes,
                                "qwen4: insufficient free VRAM for pruned unembed index",
                                cfg_.vram_floor_bytes);
}

void Qwen4Runtime::reset_state() {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->recover(stream_.get());
    }
    if (state_->has_ple) state_->ple_prefetch.drain();
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_arena.data(), 0, state_->gdn_arena.capacity_bytes(),
                                   stream_.get()));
    }
    if (state_->ple_state_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->ple_state_arena.data(), 0,
                                   state_->ple_state_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->qsa_tail_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->qsa_tail_arena.data(), 0,
                                   state_->qsa_tail_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->step_in_dev != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(&state_->step_in_dev->prev_tree_commit.count, 0, sizeof(int32_t),
                                   stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(state_->step_in_dev->prev_slot_accepted, 0,
                                   sizeof(state_->step_in_dev->prev_slot_accepted), stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(&state_->step_in_dev->cur_gdn_bank, 0, sizeof(int32_t),
                                   stream_.get()));
    }
    if (state_->kv_grow_active && state_->mapped_ctx > state_->init_mapped_ctx) {
        const bool need_moe_reclaim =
            (weights_->moe_cache_slot_bytes > 0 &&
             weights_->moe_cache_live_slots < weights_->moe_cache_max_slots) ||
            (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0);
        bool low_free_vram = false;
        if (!need_moe_reclaim) {
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            low_free_vram = free_bytes < (k_kv_grow_headroom_bytes * 2);
        }
        if (need_moe_reclaim || low_free_vram) {
            set_kv_mapped_tokens(state_->init_mapped_ctx);
        }
    }
    for (int f = 0; f < state_->num_full; ++f) {
        const std::size_t mapped_b =
            state_->qsa_pool_heaps[static_cast<std::size_t>(f)].mapped_bytes();
        if (mapped_b > 0 && state_->qsa_k_pool[f] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->qsa_k_pool[f], 0, mapped_b, stream_.get()));
        }
    }
    if (state_->head_counters && state_->head_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes, stream_.get()));
    }
    if (state_->moe_counters && state_->moe_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->moe_counters, 0, state_->moe_counter_bytes, stream_.get()));
    }
    if (state_->router_counters && state_->router_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->router_counters, 0, state_->router_counter_bytes,
                                   stream_.get()));
    }
    if (state_->gdn_norm_counters && state_->gdn_norm_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_norm_counters, 0, state_->gdn_norm_counter_bytes,
                                   stream_.get()));
    }
    if (state_->host_slot_ple_prev.empty()) state_->host_slot_ple_prev.resize(1);
    state_->host_slot_ple_prev[0].fill(-1);
    if (!state_->host_slot_pages.empty()) state_->host_slot_pages[0].clear();
    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = 0;
    state_->cur_pos = 0;
    state_->rope_pos_delta = 0;
}

void Qwen4Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen4::copy_logits_to_host: invalid buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

}  // namespace seppia::models::qwen4
