#include "models/qwen4/qwen4.h"
#include "models/qwen4/mtp.h"
#include "models/qwen4/internal.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/log.h"
#include "core/bump.h"
#include "core/math.h"
#include "models/common/weight_helpers.h"
#include "core/perf.h"
#include "models/common/registry.h"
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
constexpr int k_max_prefill_chunk_tokens = 16384;
constexpr double k_mib_bytes = 1048576.0;

struct KvLayoutBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    std::size_t pool = 0;
};

KvLayoutBytes kv_layout_bytes(kv::Format fmt, int tokens, const ModelConfig& model) noexcept {
    const int ratio =
        model.indexer_compress_ratio > 0 ? model.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    return {kv::k_bytes(fmt, tokens, model), kv::v_bytes(fmt, tokens, model),
            kv::aux_bytes(fmt, tokens, model),
            static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                static_cast<std::size_t>(idx_hd)};
}

std::size_t heap_grow_delta(const cuda::Heap& heap, std::size_t target_bytes) noexcept {
    if (target_bytes == 0) return 0;
    const std::size_t gran = heap.granularity_bytes();
    const std::size_t aligned = gran > 0 ? math::align_up(target_bytes, gran) : target_bytes;
    return aligned > heap.mapped_bytes() ? aligned - heap.mapped_bytes() : 0;
}

void grow_and_zero(cuda::Heap& heap, void* base, std::size_t target_bytes, std::size_t chunk_bytes,
                   Stream stream) {
    const std::size_t prev = heap.mapped_bytes();
    heap.grow(target_bytes, chunk_bytes);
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

std::vector<kernels::gdn::CommitLayerDesc> build_gdn_commit_descs(
    const ModelConfig& model, const Weights& weights, const State& state,
    std::span<__nv_bfloat16* const> qkv_stash, std::span<__nv_bfloat16* const> conv_in_stash,
    std::span<__nv_bfloat16* const> ba_stash, int ba_split_stride) {
    const int k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int head_dim = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int full_iv = model.full_attn_interval > 0 ? model.full_attn_interval : k_full_interval;
    std::vector<kernels::gdn::CommitLayerDesc> descs;
    descs.reserve(static_cast<std::size_t>(state.num_gdn));
    for (int il = 0; il < model.num_layers; ++il) {
        const LayerWeights& lw = weights.layers[static_cast<std::size_t>(il)];
        if (lw.full_attn) continue;
        const auto gi = static_cast<std::size_t>(gdn_index(il, full_iv));
        const bool merged_ba = (lw.gdn.ba.data != nullptr);
        kernels::gdn::CommitLayerDesc d{};
        d.qkv_conv = qkv_stash[gi];
        d.conv_in = conv_in_stash[gi];
        d.b = ba_stash[gi];
        d.a = merged_ba
                  ? (ba_stash[gi] + v_heads)
                  : (ba_stash[gi] + static_cast<std::size_t>(ba_split_stride) * v_heads);
        d.a_log = lw.gdn.a_log;
        d.dt_bias = lw.gdn.dt_bias;
        d.conv_state = state.gdn_conv[gi];
        d.rec_state = state.gdn_rec[gi];
        d.qkv_stride = qkv_dim;
        d.ba_stride = merged_ba ? (2 * v_heads) : v_heads;
        d.a_is_neg_exp = lw.gdn.a_is_neg_exp;
        descs.push_back(d);
    }
    return descs;
}

}  // namespace

bool Weights::set_moe_cache_slots(int target_slots, Stream stream) {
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
            mp.heap.shrink(keep_slots * mp.stride_bytes);
        }
        moe_cache_live_slots = target_slots;
    } else {
        std::size_t grown = 0;
        try {
            for (; grown < moe_cache_planes.size(); ++grown) {
                MoeCachePlane& mp = moe_cache_planes[grown];
                const std::size_t total_slots =
                    static_cast<std::size_t>(mp.fetch_scratch_slots + target_slots);
                mp.heap.grow(total_slots * mp.stride_bytes, mp.chunk_bytes);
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

    state_->kv_fmt = resolve_kv_format(cfg_.profile.precision.kv);
    state_->aux_stream = cuda::OwnedStream::create(false);
    state_->fork_event = cuda::Event::create();
    state_->join_event = cuda::Event::create();
    state_->prefill_draft_event = cuda::Event::create();
    state_->num_full = num_full_layers(model_);
    state_->num_gdn = num_gdn_layers(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    state_->has_ple = weights_->has_ple_table && model_.ple_layer_idx >= 0 &&
                      model_.ple_layer_idx < model_.num_layers &&
                      weights_->layers[static_cast<std::size_t>(model_.ple_layer_idx)].ple.valid();

    if (cfg_.vision_mode != gpu::VisionMode::off) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = find_vision_weights(cfg_.model_path);
        if (vpath.has_value()) {
            vision_ = std::make_unique<VisionEncoder>(*vpath, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision, stream_.get());
        }
    }

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(graphs_enabled_, "disabled by config", false);
    const bool l2_on = paths.l2_hints == gpu::L2HintMode::evict_first;
    ps.l2_hints.hit(l2_on, l2_on ? std::string{} : gpu::l2_hints_off_reason(cfg_.facts), false);
    if (cfg_.facts.cc() < 120) {
        ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo,
                                "heuristic cuBLASLt", false);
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
    if (state_) state_->ple_prefetch.shutdown();
    clear_all_graphs();
    vision_.reset();
    if (state_ && state_->ple_copy_stream) {
        cuda::drain_teardown(state_->ple_copy_stream.get());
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
        sw.embed_on_host = weights_->embed_on_host;
    }
    return sw;
}

bool Qwen4Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

std::unique_ptr<draft::Drafter> Qwen4Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen4Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    bound_tree_spec_dev_ = nullptr;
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

void Qwen4Runtime::allocate_state(int ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    state_->max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);

    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const KvLayoutBytes max_b = kv_layout_bytes(fmt, ctx_tokens, model_);
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);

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

    if (sealed) {
        Bump b = Bump::measure();
        std::vector<std::size_t> ks_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vs_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> kw_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vw_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            ks_off[fi] = model::bump_offset(b, sb, k_align_bytes);
            vs_off[fi] = model::bump_offset(b, sb, k_align_bytes);
            kw_off[fi] = model::bump_offset(b, wb, k_align_bytes);
            vw_off[fi] = model::bump_offset(b, wb, k_align_bytes);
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
        Bump b = Bump::measure();
        std::vector<std::size_t> t_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            t_off[static_cast<std::size_t>(f)] = model::bump_offset(b, tail_b, k_align_bytes);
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
    state_->kv_grow_active = cfg_.kv_grow && has_vmm && ctx_tokens > k_kv_grow_init_tokens;
    state_->init_mapped_ctx = state_->kv_grow_active ? k_kv_grow_init_tokens : ctx_tokens;
    state_->mapped_ctx = 0;
    set_kv_mapped_tokens(state_->init_mapped_ctx);
    if (state_->kv_grow_active) {
        std::size_t mapped_bytes = 0;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            mapped_bytes += state_->kv_k_heaps[fi].mapped_bytes() +
                            state_->kv_v_heaps[fi].mapped_bytes() +
                            state_->kv_aux_heaps[fi].mapped_bytes() +
                            state_->qsa_pool_heaps[fi].mapped_bytes();
        }
        const std::size_t full_bytes =
            static_cast<std::size_t>(state_->num_full) * (max_b.k + max_b.v + max_b.aux + max_b.pool);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "qwen4: kv-grow VMM %d/%d tokens mapped (%.0f/%.0f MiB)",
                      state_->mapped_ctx, state_->max_ctx,
                      static_cast<double>(mapped_bytes) / k_mib_bytes,
                      static_cast<double>(full_bytes) / k_mib_bytes);
        log::info(msg);
    }

    {
        const std::size_t conv_b = gdn_conv_layer_elems(model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_layer_elems(model_) * sizeof(float);
        Bump b = Bump::measure();
        std::vector<std::size_t> c_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> r_off(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            c_off[static_cast<std::size_t>(g)] = model::bump_offset(b, conv_b, k_align_bytes);
            r_off[static_cast<std::size_t>(g)] = model::bump_offset(b, rec_b, k_align_bytes);
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->gdn_arena.resize(pl);
        state_->gdn_conv.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_rec.resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            state_->gdn_conv[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->gdn_arena.at(c_off[static_cast<std::size_t>(g)]));
            state_->gdn_rec[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->gdn_arena.at(r_off[static_cast<std::size_t>(g)]));
        }
    }

    if (state_->has_ple) {
        const std::size_t ple_b = ple_conv_state_bytes(model_);
        state_->ple_state_arena.resize(math::align_up(ple_b, k_align_bytes));
        state_->ple_conv = reinterpret_cast<float*>(state_->ple_state_arena.data());
    }

    const bool spec_enabled = (drafter_ != nullptr);
    state_->spec_deferred_ready = false;
    if (spec_enabled) {
        const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
        const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
        const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;

        const std::size_t qkv_b =
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(qkv_dim) *
            sizeof(__nv_bfloat16);
        const std::size_t ba_b =
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(2 * v_heads) *
            sizeof(__nv_bfloat16);
        const std::size_t ple_b =
            state_->has_ple ? (static_cast<std::size_t>(k_max_decode_m) *
                               static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16))
                            : 0;
        const std::size_t desc_b =
            static_cast<std::size_t>(state_->num_gdn) * sizeof(kernels::gdn::CommitLayerDesc);
        const std::size_t wide_descs_b = k_wide_buckets.size() * desc_b;
        const int idx_kv_heads =
            model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
        const std::size_t qsa_kidx_b =
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(idx_kv_heads) *
            static_cast<std::size_t>(idx_hd) * sizeof(__nv_bfloat16);
        const std::size_t qsa_ptrs_b =
            static_cast<std::size_t>(state_->num_full) * sizeof(uint16_t*);

        Bump b = Bump::measure();
        std::vector<std::size_t> qkv_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> cin_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> ba_off(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            qkv_off[gi] = model::bump_offset(b, qkv_b, k_align_bytes);
            cin_off[gi] = model::bump_offset(b, qkv_b, k_align_bytes);
            ba_off[gi] = model::bump_offset(b, ba_b, k_align_bytes);
        }
        std::array<std::size_t, kv::k_max_full_visits> qsa_kidx_off{};
        for (int f = 0; f < state_->num_full; ++f) {
            qsa_kidx_off[static_cast<std::size_t>(f)] =
                model::bump_offset(b, qsa_kidx_b, k_align_bytes);
        }
        const std::size_t qsa_ptrs_off =
            qsa_ptrs_b > 0 ? model::bump_offset(b, qsa_ptrs_b, k_align_bytes) : 0;
        const std::size_t emitted_off =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * sizeof(int32_t),
                               k_align_bytes);
        const std::size_t ple_off =
            ple_b > 0 ? model::bump_offset(b, ple_b, k_align_bytes) : 0;
        const std::size_t dec_desc_off =
            desc_b > 0 ? model::bump_offset(b, desc_b, k_align_bytes) : 0;
        const std::size_t wide_desc_off =
            wide_descs_b > 0 ? model::bump_offset(b, wide_descs_b, k_align_bytes) : 0;
        const std::size_t wide_args_off =
            model::bump_offset(b, sizeof(WideCommitArgs), k_align_bytes);
        const std::size_t ts_off =
            model::bump_offset(b, sizeof(kernels::TreeSpec), k_align_bytes);
        const std::size_t tc_off =
            model::bump_offset(b, sizeof(kernels::TreeCommit), k_align_bytes);

        state_->spec_stash_arena.resize(b.used_bytes(k_align_bytes));
        state_->gdn_qkv_stash.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_conv_in_stash.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_ba_stash.resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            state_->gdn_qkv_stash[gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(qkv_off[gi]));
            state_->gdn_conv_in_stash[gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(cin_off[gi]));
            state_->gdn_ba_stash[gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(ba_off[gi]));
        }
        std::array<uint16_t*, kv::k_max_full_visits> host_qsa_ptrs{};
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->qsa_k_idx_stash[fi] =
                reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(qsa_kidx_off[fi]));
            host_qsa_ptrs[fi] = reinterpret_cast<uint16_t*>(state_->qsa_k_idx_stash[fi]);
        }
        state_->dev_qsa_k_idx_ptrs =
            qsa_ptrs_b > 0
                ? reinterpret_cast<uint16_t**>(state_->spec_stash_arena.at(qsa_ptrs_off))
                : nullptr;
        state_->dev_emitted =
            reinterpret_cast<int32_t*>(state_->spec_stash_arena.at(emitted_off));
        state_->ple_conv_in_stash =
            ple_b > 0 ? reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(ple_off))
                      : nullptr;
        state_->dev_gdn_commit_descs =
            desc_b > 0 ? reinterpret_cast<kernels::gdn::CommitLayerDesc*>(
                             state_->spec_stash_arena.at(dec_desc_off))
                       : nullptr;
        for (std::size_t bi = 0; bi < k_wide_buckets.size(); ++bi) {
            state_->dev_wide_commit_descs[bi] =
                desc_b > 0 ? reinterpret_cast<kernels::gdn::CommitLayerDesc*>(
                                 state_->spec_stash_arena.at(wide_desc_off + bi * desc_b))
                           : nullptr;
        }
        state_->dev_wide_commit_args =
            reinterpret_cast<WideCommitArgs*>(state_->spec_stash_arena.at(wide_args_off));
        state_->dev_tree_spec =
            reinterpret_cast<kernels::TreeSpec*>(state_->spec_stash_arena.at(ts_off));
        state_->dev_tree_commit =
            reinterpret_cast<kernels::TreeCommit*>(state_->spec_stash_arena.at(tc_off));

        bool need_setup_sync = false;
        if (state_->num_full > 0 && state_->dev_qsa_k_idx_ptrs != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_qsa_k_idx_ptrs, host_qsa_ptrs.data(),
                static_cast<std::size_t>(state_->num_full) * sizeof(uint16_t*),
                cudaMemcpyHostToDevice, stream_.get()));
            need_setup_sync = true;
        }

        const auto descs = build_gdn_commit_descs(
            model_, *weights_, *state_, state_->gdn_qkv_stash, state_->gdn_conv_in_stash,
            state_->gdn_ba_stash, k_max_decode_m);
        if (!descs.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_gdn_commit_descs, descs.data(),
                descs.size() * sizeof(kernels::gdn::CommitLayerDesc), cudaMemcpyHostToDevice,
                stream_.get()));
            need_setup_sync = true;
        }
        if (need_setup_sync) cuda::sync_setup(stream_.get());
        state_->spec_deferred_ready = true;
    }

    {
        const std::size_t qsa_tail_total = static_cast<std::size_t>(state_->num_full) *
                                           static_cast<std::size_t>(ratio) *
                                           static_cast<std::size_t>(idx_hd) * sizeof(float);
        const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
        Bump b = Bump::measure();
        const std::size_t o_gdn = model::bump_offset(b, state_->gdn_arena.capacity_bytes(), k_align_bytes);
        const std::size_t o_ple =
            state_->has_ple ? model::bump_offset(b, state_->ple_state_arena.capacity_bytes(), k_align_bytes)
                            : 0;
        const std::size_t o_qsa = model::bump_offset(b, qsa_tail_total, k_align_bytes);
        const std::size_t o_log = model::bump_offset(b, logits_b, k_align_bytes);
        const std::size_t ckpt_wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;
        std::vector<std::size_t> o_kw(static_cast<std::size_t>(state_->num_full), 0);
        std::vector<std::size_t> o_vw(static_cast<std::size_t>(state_->num_full), 0);
        if (ckpt_wb > 0) {
            for (int f = 0; f < state_->num_full; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                o_kw[fi] = model::bump_offset(b, ckpt_wb, k_align_bytes);
                o_vw[fi] = model::bump_offset(b, ckpt_wb, k_align_bytes);
            }
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->checkpoint_arena.resize(pl);
        state_->ckpt_gdn = state_->checkpoint_arena.at(o_gdn);
        state_->ckpt_ple = state_->has_ple ? state_->checkpoint_arena.at(o_ple) : nullptr;
        state_->ckpt_qsa_tail = state_->checkpoint_arena.at(o_qsa);
        state_->ckpt_logits = reinterpret_cast<float*>(state_->checkpoint_arena.at(o_log));
        state_->ckpt_kv_win_bytes = ckpt_wb;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->ckpt_kv_k_win[f] = ckpt_wb > 0 ? state_->checkpoint_arena.at(o_kw[fi]) : nullptr;
            state_->ckpt_kv_v_win[f] = ckpt_wb > 0 ? state_->checkpoint_arena.at(o_vw[fi]) : nullptr;
        }
        state_->ckpt_bytes = pl;
        SEPPIA_CHECK(o_log + logits_b <= state_->ckpt_bytes,
                     "qwen4::allocate_state: ckpt_bytes does not cover ckpt_logits");
        if (ckpt_wb > 0 && state_->num_full > 0) {
            const auto last = static_cast<std::size_t>(state_->num_full - 1);
            SEPPIA_CHECK(o_vw[last] + ckpt_wb <= state_->ckpt_bytes,
                         "qwen4::allocate_state: ckpt_bytes does not cover ckpt_kv_win");
        }
    }

    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const kernels::head::WorkspaceBytes hwb = kernels::head::workspace_bytes(k_max_decode_m);
        const kernels::moe::Shape mshape = nn::moe_shape(model_);
        const kernels::moe::WorkspaceBytes mwb = kernels::moe::workspace_bytes(
            nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths), k_max_decode_m, 0, mshape);
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, mshape.experts);

        Bump b = Bump::measure();
        const std::size_t o_tok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const std::size_t o_pos = model::bump_offset(b, 2 * sizeof(int64_t), k_align_bytes);
        const std::size_t o_ple_prev =
            model::bump_offset(b, k_max_ple_ngram * sizeof(int32_t), k_align_bytes);
        const std::size_t o_emb =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * model_.hidden * 2, k_align_bytes);
        const std::size_t o_hc =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * hc_dim * 2, k_align_bytes);
        const std::size_t o_log =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * model_.vocab_size * 4,
                  k_align_bytes);
        const std::size_t o_arg = model::bump_offset(
            b, static_cast<std::size_t>(draft::k_suffix_wide_max_tokens + 1) * sizeof(int32_t),
            k_align_bytes);
        const std::size_t o_tk_ids = model::bump_offset(
            b, static_cast<std::size_t>(k_max_decode_m) * kernels::head::pruned::k_max_top_k *
                   sizeof(int32_t),
            k_align_bytes);
        const std::size_t o_tk_vals = model::bump_offset(
            b, static_cast<std::size_t>(k_max_decode_m) * kernels::head::pruned::k_max_top_k *
                   sizeof(float),
            k_align_bytes);
        const std::size_t o_acc = model::bump_offset(b, sizeof(kernels::head::AcceptResult), k_align_bytes);
        const std::size_t o_hws = model::bump_offset(b, hwb.scratch_bytes, k_align_bytes);
        const std::size_t o_hct = model::bump_offset(b, hwb.counter_bytes, k_align_bytes);
        const std::size_t o_vp =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_probs_bytes(k_max_decode_m, model_.vocab_size),
                        k_align_bytes)
                : 0;
        const std::size_t o_vr =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_resid_bytes(model_.vocab_size), k_align_bytes)
                : 0;
        const std::size_t o_ptok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const int bm_words = kernels::head::bitmask_words(model_.vocab_size);
        const int bm_stride = kernels::head::bitmask_stride_words(model_.vocab_size);
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);
        const std::size_t o_bm = model::bump_offset(b, bm_bytes, k_align_bytes);
        const std::size_t o_pen =
            model::bump_offset(b, penalty_dev_bytes(model_.vocab_size), k_align_bytes);
        const std::size_t taps_b =
            num_taps_ > 0
                ? static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(num_taps_) *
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
            state_->num_gdn > 0 ? static_cast<std::size_t>(gdn_vh) * sizeof(int32_t) : 0;
        const std::size_t o_gct =
            gdn_ct_bytes > 0 ? model::bump_offset(b, gdn_ct_bytes, k_align_bytes) : 0;

        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->fixed_io_arena.resize(pl);
        state_->dev_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tok));
        state_->dev_pos = reinterpret_cast<int64_t*>(state_->fixed_io_arena.at(o_pos));
        state_->dev_ple_prev = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_ple_prev));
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
        state_->host_tokens_pinned = reinterpret_cast<int32_t*>(p);
        state_->host_pos_pinned = reinterpret_cast<int64_t*>(p + 64);
        state_->host_out_token_pinned = reinterpret_cast<int32_t*>(p + 128);
        state_->host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(p + 192);
        state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + 256);
        constexpr std::size_t k_wide_slot_bytes =
            static_cast<std::size_t>(draft::k_suffix_wide_max_tokens + 1) * sizeof(int32_t);
        constexpr std::size_t k_wide_args_off = 1536;
        constexpr std::size_t k_ple_prev_ring_off = 2048;
        constexpr std::size_t k_ple_prev_ring_bytes =
            64u * static_cast<std::size_t>(k_max_ple_ngram) * sizeof(int32_t);
        static_assert(512 + 2 * k_wide_slot_bytes <= k_wide_args_off);
        static_assert(k_wide_args_off + sizeof(WideCommitArgs) <= k_ple_prev_ring_off);
        static_assert(k_ple_prev_ring_off + k_ple_prev_ring_bytes <= 4096);
        state_->host_draft_tokens_pinned = reinterpret_cast<int32_t*>(p + 320);
        state_->host_emitted_pinned = reinterpret_cast<int32_t*>(p + 384);
        state_->host_commit_count_pinned = reinterpret_cast<int32_t*>(p + 448);
        state_->host_wide_tokens_pinned[0] = reinterpret_cast<int32_t*>(p + 512);
        state_->host_wide_tokens_pinned[1] = reinterpret_cast<int32_t*>(p + 512 + k_wide_slot_bytes);
        state_->host_wide_commit_args_pinned = reinterpret_cast<WideCommitArgs*>(p + k_wide_args_off);
        state_->host_ple_prev_ring = reinterpret_cast<int32_t*>(p + k_ple_prev_ring_off);
        state_->ple_prev_ring_slot = 0;
        state_->host_bitmask_pinned = reinterpret_cast<uint32_t*>(p + 4096);
        bind_penalty_host(p + pen_host_off, state_->penalty_buf);
    }

    if (state_->has_ple) {
        state_->ple_prefetch.drain();
        if (state_->ple_copy_stream) {
            cuda::sync_setup(state_->ple_copy_stream.get());
        }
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
        const int chunk_cap = std::max(k_max_decode_m, cfg_.profile.prefill_chunk_tokens);
        const std::size_t per_tok_bytes = static_cast<std::size_t>(n_heads) * state_->ple_row_bytes;
        std::size_t max_ring_bytes = k_max_ple_ring_bytes;
        if (!os::has_ram_headroom(max_ring_bytes * 2u, os::host_pin_headroom_bytes())) {
            max_ring_bytes = std::min(max_ring_bytes, std::size_t{8} << 20);
        }
        const std::size_t want_bytes =
            std::min(max_ring_bytes, static_cast<std::size_t>(chunk_cap) * per_tok_bytes);
        const std::size_t stage_bytes =
            math::align_up(std::max(want_bytes, static_cast<std::size_t>(k_max_decode_m) * per_tok_bytes),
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

void Qwen4Runtime::allocate_scratch() {
    std::size_t decode_bytes = 4096;
    for (int m_probe : {1, 3, 7, k_max_decode_m}) {
        if (m_probe > k_max_decode_m) continue;
        nn::Ctx m0 = nn::Ctx::measure();
        emit_decode_full(m0, m_probe, false);
        decode_bytes = std::max(decode_bytes, m0.total_bytes());
        if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m_probe, 1)) {
            nn::Ctx ma = nn::Ctx::measure();
            emit_decode_full(ma, m_probe, false, true, HeadMode::pruned_argmax, 0);
            decode_bytes = std::max(decode_bytes, ma.total_bytes());
        }
        if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m_probe,
                                                   kernels::head::pruned::k_max_top_k)) {
            nn::Ctx m1 = nn::Ctx::measure();
            emit_decode_full(m1, m_probe, false, true, HeadMode::pruned_topk,
                             kernels::head::pruned::k_max_top_k);
            decode_bytes = std::max(decode_bytes, m1.total_bytes());
        }
    }
    if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head,
                                               draft::k_suffix_wide_max_tokens + 1, 32)) {
        const int max_wm = draft::k_suffix_wide_max_tokens + 1;
        const std::size_t wide_topk_b =
            kernels::dense::s8tc_q6k_topk_scratch_bytes(max_wm, weights_->lm_head.cols,
                                                        model_.vocab_size, 32) +
            static_cast<std::size_t>(max_wm) * 32u * 16u + 4096u;
        decode_bytes = std::max(decode_bytes, wide_topk_b);
    }
    state_->decode_scratch.resize(decode_bytes);

    int cap = std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
    if (state_->max_ctx > 0) cap = std::min(cap, state_->max_ctx);
    if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    const auto measure_prefill = [&](int m_chunk) -> std::size_t {
        nn::Ctx mp = nn::Ctx::measure();
        auto hc_state = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
        auto hc_norm = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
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
                      next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr,
                      true, false, nullptr, nullptr);
        }
        {
            bool dummy_q8 = false;
            (void)run_hc_mix(mp, weights_->hc_head, hc_state, {}, nullptr, false, false, nullptr, 0,
                             -1, dummy_q8);
        }
        {
            auto last_hc = mp.alloc<__nv_bfloat16>(1, hc_dim);
            bool dummy_q8 = false;
            auto final_h = run_hc_mix(mp, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                      nullptr, 0, -1, dummy_q8);
            make_lm_head().forward(mp, final_h, {nullptr, 1, model_.vocab_size});
        }
        return mp.total_bytes();
    };
    const auto measure_wide = [&](int m_wide) -> std::size_t {
        if (!state_->spec_deferred_ready) return 0;
        nn::Ctx mw = nn::Ctx::measure();
        WideDeferredStash ws = layout_wide_stash(mw, m_wide);
        auto hc_state = mw.alloc<__nv_bfloat16>(m_wide, hc_dim);
        auto hc_norm = mw.alloc<__nv_bfloat16>(m_wide, hc_dim);
        if (num_taps_ > 0) (void)mw.alloc<uint16_t>(m_wide, num_taps_ * model_.hidden);
        if (weights_->embed_on_host) (void)mw.alloc<__nv_bfloat16>(m_wide, model_.hidden);
        const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
        if (ple_uva || !weights_->embed_on_host) (void)mw.alloc<int32_t>(m_wide, 1);
        DeferredStash def{};
        def.gdn_qkv = ws.gdn_qkv.data();
        def.gdn_conv_in = ws.gdn_conv_in.data();
        def.gdn_ba = ws.gdn_ba.data();
        def.gdn_ba_split_stride = m_wide;
        def.ple_conv_in = ws.ple_conv_in;
        def.qsa_k_idx = ws.qsa_k_idx.data();
        if (!weights_->embed_on_host) {
            auto sc = mw.scope();
            (void)mw.alloc<__nv_bfloat16>(m_wide, model_.hidden);
        }
        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            run_layer(mw, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr,
                      true, false, &def, nullptr);
        }
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(mw, weights_->hc_head, hc_state, {}, nullptr, false, false,
                                  nullptr, 0, -1, dummy_q8);
        emit_wide_greedy_head(mw, final_h);
        return mw.total_bytes();
    };
    std::size_t peak_prefill = measure_prefill(cap);
    if (cap > k_min_vram_clamped_chunk) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t avail_bytes = free_bytes + state_->prefill_scratch.capacity_bytes();
        const std::size_t reserve_bytes = finalize_reserve_bytes() + k_prefill_vram_headroom_bytes;
        const std::size_t budget_bytes =
            avail_bytes > reserve_bytes ? (avail_bytes - reserve_bytes) : 0;
        const int req_cap = cap;
        while (cap > k_min_vram_clamped_chunk && peak_prefill > budget_bytes) {
            cap = std::max(k_min_vram_clamped_chunk, cap / 2);
            peak_prefill = measure_prefill(cap);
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
    const int chunk_cap = cap;
    for (int tail_m : {255, 128, 127, 63, 17, 16}) {
        if (tail_m > 0 && tail_m < chunk_cap) {
            peak_prefill = std::max(peak_prefill, measure_prefill(tail_m));
        }
    }
    const int wide_max = std::min(draft::k_suffix_wide_max_tokens + 1, chunk_cap);
    for (int wn : k_wide_buckets) {
        if (wn <= wide_max) {
            peak_prefill = std::max(peak_prefill, measure_wide(wn));
        }
    }
    state_->prefill_scratch.resize(std::max(peak_prefill, std::size_t{4096}));
    populate_wide_commit_descs();
}

void Qwen4Runtime::populate_wide_commit_descs() {
    if (!state_->spec_deferred_ready || state_->num_gdn <= 0 || !state_->prefill_scratch) return;
    std::vector<kernels::gdn::CommitLayerDesc> all_descs;
    all_descs.reserve(k_wide_buckets.size() * static_cast<std::size_t>(state_->num_gdn));
    const int wide_max = std::min(draft::k_suffix_wide_max_tokens + 1, state_->prefill_chunk_cap);
    std::size_t count_buckets = 0;
    for (std::size_t bi = 0; bi < k_wide_buckets.size(); ++bi) {
        const int n = k_wide_buckets[bi];
        if (n > wide_max || state_->dev_wide_commit_descs[bi] == nullptr) break;
        nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                                  state_->prefill_scratch.capacity_bytes(), stream_.get());
        WideDeferredStash ws = layout_wide_stash(c, n);
        const auto descs = build_gdn_commit_descs(
            model_, *weights_, *state_, ws.gdn_qkv, ws.gdn_conv_in, ws.gdn_ba, n);
        all_descs.insert(all_descs.end(), descs.begin(), descs.end());
        ++count_buckets;
    }
    if (count_buckets > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_wide_commit_descs[0], all_descs.data(),
            all_descs.size() * sizeof(kernels::gdn::CommitLayerDesc), cudaMemcpyHostToDevice,
            stream_.get()));
        cuda::sync_setup(stream_.get());
    }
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
    if (clamped > state_->mapped_ctx) {
        grow_kv_mapped(clamped);
    } else {
        shrink_kv_mapped(clamped);
    }
}

void Qwen4Runtime::grow_kv_mapped(int target_tokens) {
    const KvLayoutBytes b = kv_layout_bytes(state_->kv_fmt, target_tokens, model_);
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
    if (!is_initial && need_bytes > 0 && weights_->moe_cache_slot_bytes > 0 &&
        weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
        std::size_t usable_vram = vram::usable_bytes(-1, 0, 0);
        while (usable_vram < need_bytes + k_kv_grow_headroom_bytes &&
               weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
            const std::size_t deficit = (need_bytes + k_kv_grow_headroom_bytes) - usable_vram;
            const int drop = std::max(
                1, static_cast<int>(math::ceil_div(deficit, weights_->moe_cache_slot_bytes)));
            const int next_slots = std::max(weights_->moe_cache_floor_slots,
                                            weights_->moe_cache_live_slots - drop);
            if (weights_->set_moe_cache_slots(next_slots, stream_.get())) {
                clear_all_graphs();
            }
            usable_vram = vram::usable_bytes(-1, 0, 0);
        }
    }
    const KvLayoutBytes step =
        is_initial ? KvLayoutBytes{} : kv_layout_bytes(state_->kv_fmt, k_kv_grow_step_tokens, model_);
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        grow_and_zero(state_->kv_k_heaps[fi], state_->kv_k[f], b.k, step.k, stream_.get());
        grow_and_zero(state_->kv_v_heaps[fi], state_->kv_v[f], b.v, step.v, stream_.get());
        if (b.aux > 0) {
            grow_and_zero(state_->kv_aux_heaps[fi], state_->kv_aux[f], b.aux, step.aux,
                          stream_.get());
        }
        grow_and_zero(state_->qsa_pool_heaps[fi], state_->qsa_k_pool[f], b.pool, step.pool,
                      stream_.get());
    }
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
    const KvLayoutBytes b = kv_layout_bytes(state_->kv_fmt, target_tokens, model_);
    const int prev_ctx = state_->mapped_ctx;
    cuda::sync_setup(stream_.get());
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->kv_k_heaps[fi].shrink(b.k);
        state_->kv_v_heaps[fi].shrink(b.v);
        if (b.aux > 0) state_->kv_aux_heaps[fi].shrink(b.aux);
        state_->qsa_pool_heaps[fi].shrink(b.pool);
    }
    state_->mapped_ctx = target_tokens;

    if (weights_->moe_cache_slot_bytes == 0 ||
        weights_->moe_cache_live_slots >= weights_->moe_cache_max_slots) {
        return;
    }
    const std::size_t usable_vram = vram::usable_bytes(-1, 0, 0);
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
        if (weights_->set_moe_cache_slots(next_slots, stream_.get())) clear_all_graphs();
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: kv-shrink %d -> %d tokens, moe-cache %d -> %d/%d slots",
                      prev_ctx, state_->mapped_ctx, prev_slots, weights_->moe_cache_live_slots,
                      model_.experts);
        log::info(msg);
    }
}

bool Qwen4Runtime::can_use_pruned_unembed() const noexcept {
    return cfg_.use_pruned_unembed && weights_ != nullptr &&
           model::PrunedHead::supports(weights_->lm_head);
}

std::size_t Qwen4Runtime::finalize_reserve_bytes() const noexcept {
    if (!can_use_pruned_unembed()) return 0;
    return state_->pruned_unembed.reserve_bytes(weights_->lm_head, model_.vocab_size);
}

void Qwen4Runtime::init_pruned_unembed() {
    if (!can_use_pruned_unembed()) return;
    constexpr std::size_t k_pruned_headroom_bytes = std::size_t{256} << 20;
    state_->pruned_unembed.init(weights_->lm_head, model_.vocab_size, cfg_.facts, stream_.get(),
                                k_pruned_headroom_bytes,
                                "qwen4: insufficient free VRAM for pruned unembed index");
}

void Qwen4Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    clear_all_graphs();
    state_->pruned_unembed.reset();
    allocate_state(fitted_ctx_tokens);
    allocate_scratch();
    init_pruned_unembed();
    resize_mtp_drafter_ctx(drafter_, fitted_ctx_tokens);
    kernels::dense::q8_1_prewarm_scratch(stream_.get());
    cuda::sync_setup(stream_.get());
    reset_state();
    perf::state().decode_graph.hit(graphs_enabled_, "disabled by config", false);
    if (drafter_ != nullptr || cfg_.enable_spec) {
        perf::state().spec_graph.hit(graphs_enabled_, "disabled by config", false);
    }
}

void Qwen4Runtime::reset_state() {
    sync_pending_draft_prompt();
    if (state_->has_ple) {
        state_->ple_prefetch.drain();
    }
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_arena.data(), 0,
                                   state_->gdn_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->ple_state_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->ple_state_arena.data(), 0,
                                   state_->ple_state_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->qsa_tail_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->qsa_tail_arena.data(), 0,
                                   state_->qsa_tail_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->kv_grow_active && state_->mapped_ctx > state_->init_mapped_ctx) {
        const bool need_moe_reclaim =
            weights_->moe_cache_slot_bytes > 0 &&
            weights_->moe_cache_live_slots < weights_->moe_cache_max_slots;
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
        const std::size_t mapped_b = state_->qsa_pool_heaps[static_cast<std::size_t>(f)].mapped_bytes();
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
    state_->token_history.clear();
    state_->cur_pos = 0;
    state_->rope_pos_delta = 0;
}

std::size_t Qwen4Runtime::full_rows_bytes(int tokens) const noexcept {
    if (tokens <= 0) return 0;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t qsa_pool = static_cast<std::size_t>(state_->num_full) *
                                 static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                                 static_cast<std::size_t>(idx_hd);
    return kv_cache_bytes(state_->kv_fmt, tokens, model_) + qsa_pool;
}

void Qwen4Runtime::save_device_checkpoint() {
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_gdn, state_->gdn_arena.data(),
                                   state_->gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->has_ple && state_->ple_state_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_ple, state_->ple_state_arena.data(),
                                   state_->ple_state_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    for (int f = 0; f < state_->num_full; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->ckpt_qsa_tail) +
                                       static_cast<std::size_t>(f) * tail_b,
                                   state_->qsa_k_tail[f], tail_b, cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->ckpt_kv_win_bytes > 0) {
        for (int f = 0; f < state_->num_full; ++f) {
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_kv_k_win[f], state_->kv_k_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_kv_v_win[f], state_->kv_v_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_logits, state_->dev_logits,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    state_->ckpt_token_history = state_->token_history;
    state_->ckpt_pos = state_->cur_pos;
    state_->ckpt_rope_pos_delta = state_->rope_pos_delta;
}

void Qwen4Runtime::save_drafter_checkpoint(draft::Drafter& drafter) {
    if (state_->prefill_draft_pending && state_->aux_stream) {
        drafter.save_checkpoint(state_->aux_stream.get());
        state_->prefill_draft_event.record(state_->aux_stream.get());
    } else {
        drafter.save_checkpoint(stream_.get());
    }
}

void Qwen4Runtime::restore_device_checkpoint() {
    sync_pending_draft_prompt();
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->gdn_arena.data(), state_->ckpt_gdn,
                                   state_->gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->has_ple && state_->ple_state_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ple_state_arena.data(), state_->ckpt_ple,
                                   state_->ple_state_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    for (int f = 0; f < state_->num_full; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(state_->qsa_k_tail[f],
                                   static_cast<const std::byte*>(state_->ckpt_qsa_tail) +
                                       static_cast<std::size_t>(f) * tail_b,
                                   tail_b, cudaMemcpyDeviceToDevice, stream_.get()));
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->ckpt_kv_win_bytes > 0) {
        for (int f = 0; f < state_->num_full; ++f) {
            CUDA_CHECK(cudaMemcpyAsync(state_->kv_k_win[f], state_->ckpt_kv_k_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->kv_v_win[f], state_->ckpt_kv_v_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
        }
    }
    state_->token_history = state_->ckpt_token_history;
    state_->cur_pos = state_->ckpt_pos;
    state_->rope_pos_delta = state_->ckpt_rope_pos_delta;
}

std::vector<int32_t> Qwen4Runtime::checkpoint_metadata() const {
    constexpr int32_t k_q4_ckpt_magic = 0x5134434B;
    constexpr int32_t k_q4_ckpt_ver = 2;
    const int hist_len = static_cast<int>(state_->ckpt_token_history.size());
    const int tail_n = std::min(hist_len, 64);
    const uint64_t rope_u = static_cast<uint64_t>(state_->ckpt_rope_pos_delta);
    std::vector<int32_t> meta;
    meta.reserve(static_cast<std::size_t>(7 + tail_n));
    meta.push_back(k_q4_ckpt_magic);
    meta.push_back(k_q4_ckpt_ver);
    meta.push_back(state_->ckpt_pos);
    meta.push_back(static_cast<int32_t>(rope_u & 0xFFFFFFFFull));
    meta.push_back(static_cast<int32_t>((rope_u >> 32) & 0xFFFFFFFFull));
    meta.push_back(hist_len);
    meta.push_back(tail_n);
    for (int i = hist_len - tail_n; i < hist_len; ++i) {
        meta.push_back(state_->ckpt_token_history[static_cast<std::size_t>(i)]);
    }
    return meta;
}

bool Qwen4Runtime::can_adopt_device_checkpoint(std::span<const int32_t> metadata,
                                               std::span<const int32_t> tokens) const {
    constexpr int32_t k_q4_ckpt_magic = 0x5134434B;
    constexpr int32_t k_q4_ckpt_ver = 2;
    if (metadata.size() < 7 || tokens.empty()) return false;
    if (metadata[0] != k_q4_ckpt_magic || metadata[1] != k_q4_ckpt_ver) return false;
    const int pos = metadata[2];
    const int hist_len = metadata[5];
    const int tail_n = metadata[6];
    if (pos <= 0 || pos > state_->max_ctx) return false;
    if (static_cast<std::size_t>(pos) != tokens.size()) return false;
    if (hist_len != pos || tail_n < 0 || tail_n > hist_len) return false;
    if (metadata.size() != static_cast<std::size_t>(7 + tail_n)) return false;
    if (state_->ckpt_logits == nullptr ||
        state_->ckpt_bytes < static_cast<std::size_t>(model_.vocab_size) * sizeof(float)) {
        return false;
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->num_full > 0 &&
        (state_->ckpt_kv_win_bytes != kv::seal_win_visit_bytes(model_) ||
         state_->ckpt_kv_k_win[0] == nullptr || state_->ckpt_kv_v_win[0] == nullptr)) {
        return false;
    }
    const std::size_t tail_off = static_cast<std::size_t>(hist_len - tail_n);
    for (int i = 0; i < tail_n; ++i) {
        if (tokens[tail_off + static_cast<std::size_t>(i)] !=
            metadata[static_cast<std::size_t>(7 + i)]) {
            return false;
        }
    }
    return true;
}

bool Qwen4Runtime::adopt_device_checkpoint(std::span<const int32_t> metadata,
                                           std::span<const int32_t> tokens) {
    if (!can_adopt_device_checkpoint(metadata, tokens)) return false;
    const uint64_t rope_lo = static_cast<uint32_t>(metadata[3]);
    const uint64_t rope_hi = static_cast<uint32_t>(metadata[4]);
    state_->ckpt_token_history.assign(tokens.begin(), tokens.end());
    state_->ckpt_pos = metadata[2];
    state_->ckpt_rope_pos_delta = static_cast<int64_t>((rope_hi << 32) | rope_lo);
    return true;
}

std::vector<ConstDeviceSpan> Qwen4Runtime::park_read_spans(int tokens) const {
    std::vector<ConstDeviceSpan> out;
    if (state_->checkpoint_arena) {
        out.push_back(ConstDeviceSpan{state_->checkpoint_arena.data(), state_->ckpt_bytes, 0, 1});
    }
    const kv::Format fmt = state_->kv_fmt;
    const KvLayoutBytes b = kv_layout_bytes(fmt, tokens, model_);

    for (int f = 0; f < state_->num_full; ++f) {
        out.push_back(ConstDeviceSpan{state_->kv_k[f], b.k, 0, 1});
        out.push_back(ConstDeviceSpan{state_->kv_v[f], b.v, 0, 1});
        if (b.aux > 0 && state_->kv_aux[f]) {
            out.push_back(ConstDeviceSpan{state_->kv_aux[f], b.aux, 0, 1});
        }
        if (kv::is_sealed(fmt)) {
            const std::size_t sb = kv::seal_sink_visit_bytes(model_);
            out.push_back(ConstDeviceSpan{state_->kv_k_sink[f], sb, 0, 1});
            out.push_back(ConstDeviceSpan{state_->kv_v_sink[f], sb, 0, 1});
        }
        out.push_back(ConstDeviceSpan{state_->qsa_k_pool[f], b.pool, 0, 1});
    }
    return out;
}

std::vector<DeviceSpan> Qwen4Runtime::park_write_spans(int tokens) {
    ensure_kv_capacity(tokens);
    const auto rd = park_read_spans(tokens);
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& s : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(s.ptr), s.row_bytes, s.stride_bytes, s.rows});
    }
    return out;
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
