#include "models/qwen35/qwen35.h"
#include "models/qwen35/internal.h"
#include "models/qwen35/mtp.h"
#include "models/qwen35/prompt.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/common/weight_helpers.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen35Runtime>(cfg, std::move(edit_plan));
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
                  "qwen35: moe-cache hit rate %.1f%% (%llu hits, %llu misses, %d layers)",
                  100.0 * static_cast<double>(sum.hits) / static_cast<double>(loads), sum.hits,
                  sum.misses, layers);
    try {
        log::info(msg);
    } catch (...) {
    }
}

struct EncodedImage {
    int begin = 0;
    int end = 0;
    cuda::DeviceBuffer emb;
};

}  // namespace

bool Weights::set_moe_cache_slots(int target_slots, Stream stream, cuda::VmmReservoir* reservoir) {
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

void register_family() { register_factory(ArchFamily::qwen35, &make_runtime); }

Qwen35Runtime::Qwen35Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen35_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    if (edit_plan_.is_active()) {
        if (edit_plan_.kind != edit::Kind::steer) {
            throw std::invalid_argument("qwen35: --ablate is not supported on Qwen3.5 models");
        }
        for (const edit::Visit& v : edit_plan_.attn) {
            if (v.is_active()) {
                throw std::invalid_argument(
                    "qwen35: attention-branch steering is not supported on Qwen3.5 models");
            }
        }
        for (const edit::Visit& v : edit_plan_.mlp) {
            if (v.has_ablation()) {
                throw std::invalid_argument("qwen35: --ablate is not supported on Qwen3.5 models");
            }
            if (v.has_steer() && v.steer_alpha != 1.0f) {
                throw std::invalid_argument(
                    "qwen35: only pre-scaled GGUF control vectors are supported");
            }
        }
    }
    if (cfg_.policy.quant_override_dir.has_value() && !cfg_.policy.quant_override_dir->empty()) {
        throw std::invalid_argument(
            "qwen35: --quant-override-dir is not supported on Qwen3.5 models");
    }
    if (cfg_.policy.embed != weights::DenseFormat::bf16) {
        throw std::invalid_argument(
            "qwen35: --layer-policy embed override is not supported on Qwen3.5 models");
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
    state_->ev_prefill_tok_done[0] = cuda::Event::create();
    state_->ev_prefill_tok_done[1] = cuda::Event::create();
    state_->num_full = full_layer_count(model_);
    state_->num_gdn = gdn_layer_count(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&state_->vmm_reservoir);
    }

    if (cfg_.vision_mode != gpu::VisionMode::off) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = qwen_vision::find_vision_weights(cfg_.model_path);
        if (vpath.has_value()) {
            const bool allow_resident = (cfg_.vision_mode == gpu::VisionMode::resident);
            vision_ = std::make_unique<qwen_vision::VisionEncoder>(
                *vpath, cfg_.facts, cfg_.profile.precision.paths, cfg_.profile.precision.vision,
                stream_.get(), allow_resident);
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
}

Qwen35Runtime::~Qwen35Runtime() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) weights_->spill_moe->abort();
    clear_all_graphs();
    vision_.reset();
    cuda::clear_l2_access_window(stream_.get());
    if (state_ && state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
    if (state_) state_->l2_persist_partition.reset();
    if (state_ && state_->step_in_in_flight && state_->ev_in_consumed) {
        cuda::drain_teardown(state_->ev_in_consumed);
        state_->step_in_in_flight = false;
    }
    if (state_ && state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
        cuda::drain_teardown(state_->ev_flush_gdn_h2d_done);
        state_->flush_gdn_h2d_in_flight = false;
    }
    if (state_) {
        for (std::size_t i = 0; i < state_->ev_prefill_tok_done.size(); ++i) {
            if (state_->prefill_tok_in_flight[i] && state_->ev_prefill_tok_done[i]) {
                cuda::drain_teardown(state_->ev_prefill_tok_done[i]);
                state_->prefill_tok_in_flight[i] = false;
            }
        }
    }
    if (state_ && state_->draft_bg_stream) cuda::drain_teardown(state_->draft_bg_stream.get());
    if (state_ && state_->aux_stream) cuda::drain_teardown(state_->aux_stream.get());
    cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_, stream_.get());
}

bool Qwen35Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

SpillStats Qwen35Runtime::spill_stats() const noexcept {
    if (weights_ == nullptr) return {};
    if (weights_->spill_moe != nullptr) return weights_->spill_moe->stats(false);
    if (!weights_->moe_cache_planes.empty()) {
        SpillStats s{};
        s.is_active = true;
        s.mode = SpillMode::gpu;
        return s;
    }
    return {};
}

draft::SharedWeights Qwen35Runtime::shared_drafter_weights() const noexcept {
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

std::unique_ptr<draft::Drafter> Qwen35Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen35Runtime::bind_drafter(draft::Drafter* drafter) {
    flush_pending_gdn_if_needed(stream_.get());
    drafter_ = drafter;
    clear_all_graphs();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_final_h_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_final_h_ = true;
            return;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen35::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen35::bind_drafter: duplicate target tap layer");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
        ensure_taps_capacity(std::max(k_max_step_rows, state_->batch_logits_rows), num_taps_);
    }
}

int Qwen35Runtime::prefill_chunk_cap() const noexcept {
    const int base = std::clamp(cfg_.profile.prefill_chunk_tokens, 64, k_max_prefill_chunk_tokens);
    return state_->max_ctx > 0 ? std::min(base, state_->max_ctx) : base;
}

bool Qwen35Runtime::can_overlap_draft_ctx_proj(int rows) const noexcept {
    if (drafter_ == nullptr || num_taps_ <= 0 || !state_ || !state_->draft_bg_stream) return false;
    const int last_tap = drafter_->last_tap_layer();
    return last_tap >= 0 && last_tap + 1 < model_.num_layers &&
           drafter_->supports_bg_context_proj(rows);
}

uint8_t Qwen35Runtime::current_step_flags(bool paged, bool has_mods, bool has_mask,
                                          bool draft_ctx_proj) const noexcept {
    uint8_t f = 0;
    if (paged) f |= k_step_flag_paged;
    if (state_->has_cvec_steer) f |= k_step_flag_cvec_steer;
    if (has_mods) f |= k_step_flag_has_modifiers;
    if (has_mask) f |= k_step_flag_has_bitmask;
    if (draft_ctx_proj) f |= k_step_flag_draft_ctx_proj;
    return f;
}

void Qwen35Runtime::clear_all_graphs() noexcept { step_graphs_.clear(stream_.get()); }

void Qwen35Runtime::set_l2_window_suspended(bool suspend) noexcept {
    if (!state_ || state_->l2_persist_window_bytes == 0 ||
        state_->l2_window_suspended == suspend) {
        return;
    }
    if (suspend) {
        cuda::clear_l2_access_window(stream_.get());
        if (state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
    } else {
        (void)cuda::apply_l2_access_window(stream_.get(), state_->l2_persist_spec);
        if (state_->aux_stream) {
            (void)cuda::apply_l2_access_window(state_->aux_stream.get(), state_->l2_persist_spec);
        }
    }
    state_->l2_window_suspended = suspend;
}

void Qwen35Runtime::ensure_pool_initialized() {
    if (state_->batch_pool_initialized) return;
    finalize_ctx_and_graphs(std::max(16, cfg_.max_ctx_tokens));
}

void Qwen35Runtime::ensure_taps_capacity(int rows, int slots) {
    if (rows <= 0 || slots <= 0) return;
    if (rows <= state_->taps_capacity_rows && slots <= state_->taps_capacity_slots &&
        state_->dev_taps != nullptr) {
        return;
    }
    const int new_rows = std::max(rows, state_->taps_capacity_rows);
    const int new_slots = std::max(slots, state_->taps_capacity_slots);
    const std::size_t bytes =
        static_cast<std::size_t>(new_rows) * static_cast<std::size_t>(new_slots) *
        static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    clear_all_graphs();
    state_->taps_arena = cuda::Arena(math::align_up(bytes, model::k_align_bytes));
    state_->dev_taps = reinterpret_cast<uint16_t*>(state_->taps_arena.data());
    state_->taps_capacity_rows = new_rows;
    state_->taps_capacity_slots = new_slots;
}

void Qwen35Runtime::ensure_cvec_uploaded() {
    state_->cvec_dirs.assign(static_cast<std::size_t>(model_.num_layers), nullptr);
    state_->has_cvec_steer = false;
    if (!edit_plan_.is_active()) return;

    const std::size_t vec_bytes = static_cast<std::size_t>(model_.hidden) * sizeof(float);
    int active_layers = 0;
    for (int il = 0; il < model_.num_layers && il < static_cast<int>(edit_plan_.mlp.size()); ++il) {
        if (edit_plan_.mlp[static_cast<std::size_t>(il)].has_steer()) ++active_layers;
    }
    if (active_layers == 0) return;

    const std::size_t stride = math::align_up(vec_bytes, model::k_align_bytes);
    state_->cvec_arena = cuda::Arena(static_cast<std::size_t>(active_layers) * stride);
    auto* base = static_cast<std::byte*>(state_->cvec_arena.data());
    int cursor = 0;
    for (int il = 0; il < model_.num_layers && il < static_cast<int>(edit_plan_.mlp.size()); ++il) {
        const edit::Visit& v = edit_plan_.mlp[static_cast<std::size_t>(il)];
        if (!v.has_steer()) continue;
        float* dst = reinterpret_cast<float*>(base + static_cast<std::size_t>(cursor++) * stride);
        CUDA_CHECK(cudaMemcpyAsync(dst, v.steer_vec, vec_bytes, cudaMemcpyHostToDevice,
                                   stream_.get()));
        state_->cvec_dirs[static_cast<std::size_t>(il)] = dst;
    }
    state_->has_cvec_steer = true;
}

void Qwen35Runtime::wait_step_in_consumed() {
    if (!state_->step_in_in_flight) return;
    cuda::sync_stage(state_->ev_in_consumed);
    state_->step_in_in_flight = false;
}

void Qwen35Runtime::stage_step_in(const StepInDev& in, Stream stream) {
    *state_->step_io.in_host() = in;
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_step_in, state_->step_io.in_host(), sizeof(StepInDev),
                               cudaMemcpyHostToDevice, stream));
    state_->ev_in_consumed.record(stream);
    state_->step_in_in_flight = true;
}

void Qwen35Runtime::stage_embed_if_host(std::span<const int32_t> tokens, Stream stream) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const std::size_t row_b = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const int32_t tid = std::clamp(tokens[i], 0, model_.vocab_size - 1);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_embed_stage + i * static_cast<std::size_t>(model_.hidden),
            base + static_cast<std::size_t>(tid) * row_b, row_b, cudaMemcpyHostToDevice, stream));
    }
}

model::GraphCaptureResult Qwen35Runtime::run_step_graph(const StepGraphKey& key, bool allow_graph,
                                                        const BatchStepSlots* bs,
                                                        const BatchRequest* sample_req) {
    if (state_->l2_persist_window_bytes > 0) {
        const int active_slots = (bs != nullptr && bs->bucket_slots > 1) ? bs->bucket_slots : 1;
        const std::size_t per_slot_gdn_bytes =
            (static_cast<std::size_t>(state_->gdn_rec_slot_stride_elems) +
             static_cast<std::size_t>(state_->num_gdn) *
                 static_cast<std::size_t>(state_->gdn_conv_slot_stride_elems)) *
            sizeof(float);
        const bool suspend_l2 = active_slots > 1 &&
                                static_cast<std::size_t>(active_slots) * per_slot_gdn_bytes * 10u >
                                    cfg_.facts.l2_bytes * 9u;
        set_l2_window_suspended(suspend_l2);
    }
    Stream stream = stream_.get();
    if (weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->begin_window(stream);
    }
    auto emit = [&] {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream);
        forward_step(c, key, bs);
    };

    const bool is_spec_metric =
        (key.mode == StepKind::solo_verify_only || key.mode == StepKind::solo_drafter_mega ||
         (key.mode == StepKind::batch_verify && sample_req != nullptr &&
          sample_req->is_spec_verify()));
    auto& metric = is_spec_metric ? perf::state().spec_graph : perf::state().decode_graph;

    const bool use_graph = graphs_enabled_ && allow_graph;
    if (!use_graph) {
        if (!graphs_enabled_) metric.hit(false, "disabled by config", false);
        const char* const off_reason = graphs_enabled_ ? "eager" : "disabled by config";
        if (key.mode == StepKind::solo_drafter_mega) {
            perf::state().record_mega_graph(false, off_reason, false);
        }
        if (key.mode == StepKind::batch_verify && key.batch_tree()) {
            perf::state().record_batch_tree(false, off_reason, false);
        }
        emit();
        if (weights_->spill_moe != nullptr) {
            weights_->spill_moe->after_graph_launch(stream);
            state_->pending_spill_settle_rows = static_cast<int>(key.bucket_rows);
        }
        return model::GraphCaptureResult{model::GraphReplay::fallback, nullptr};
    }
    const model::GraphCaptureResult res = model::capture_or_replay(step_graphs_, key, stream, emit);
    if (res.status == model::GraphReplay::fallback) {
        perf::state().note("decode_graph_fallback",
                           res.error ? res.error : "qwen35: step graph capture failed");
        emit();
    }
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->after_graph_launch(stream);
        state_->pending_spill_settle_rows = static_cast<int>(key.bucket_rows);
    }
    model::record_graph_result(metric, res);
    const bool fb = (res.status == model::GraphReplay::fallback);
    const char* const fb_reason = res.error ? res.error : "capture_fallback";
    if (key.mode == StepKind::solo_drafter_mega) {
        perf::state().record_mega_graph(!fb, fb ? fb_reason : nullptr, fb);
    }
    if (key.mode == StepKind::batch_verify && key.batch_tree()) {
        perf::state().record_batch_tree(!fb, fb ? fb_reason : nullptr, fb);
    }
    return res;
}

void Qwen35Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    ensure_pool_initialized();
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen35::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen35::set_inputs: position exceeds max_ctx_tokens");
    last_input_pos_ = position;
    for (int i = 0; i < m; ++i) last_input_tokens_[static_cast<std::size_t>(i)] = tokens[i];
}

const float* Qwen35Runtime::run_step(int m) {
    ensure_pool_initialized();
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen35::run_step: invalid width");
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);
    wait_step_in_consumed();

    StepInDev in{};
    for (int i = 0; i < m; ++i) in.tokens[i] = last_input_tokens_[static_cast<std::size_t>(i)];
    in.pos[0] = static_cast<int64_t>(last_input_pos_);
    in.pos[1] = static_cast<int64_t>(last_input_pos_) + state_->rope_pos_delta[0];
    in.cur_gdn_bank = state_->pending_gdn.cur_bank & 1;
    in.active_rows = m;
    in.active_slots = 1;
    for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
    stage_step_in(in, stream);
    stage_embed_if_host(
        std::span<const int32_t>(last_input_tokens_.data(), static_cast<std::size_t>(m)), stream);

    const StepGraphKey key{static_cast<uint8_t>(m), StepHeadKind::dense_logits,
                           StepKind::linear_decode, current_step_flags(true), 1};
    (void)run_step_graph(key, true, nullptr, nullptr);
    return state_->dev_batch_logits;
}

const float* Qwen35Runtime::run_step_eager(int m) {
    const bool prev = graphs_enabled_;
    graphs_enabled_ = false;
    struct Restore {
        bool& dst;
        bool val;
        ~Restore() noexcept { dst = val; }
    } restore{graphs_enabled_, prev};
    return run_step(m);
}

void Qwen35Runtime::run_greedy_step1() {
    ensure_pool_initialized();
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);
    wait_step_in_consumed();

    StepInDev in{};
    in.tokens[0] = last_input_tokens_[0];
    in.pos[0] = static_cast<int64_t>(last_input_pos_);
    in.pos[1] = static_cast<int64_t>(last_input_pos_) + state_->rope_pos_delta[0];
    in.cur_gdn_bank = state_->pending_gdn.cur_bank & 1;
    in.active_rows = 1;
    in.active_slots = 1;
    for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
    stage_step_in(in, stream);
    stage_embed_if_host(std::span<const int32_t>(last_input_tokens_.data(), 1), stream);

    const bool fast_greedy =
        state_->pruned_unembed.ready ||
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const StepGraphKey key{
        1, fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits,
        StepKind::linear_decode, current_step_flags(true), 1};
    (void)run_step_graph(key, true, nullptr, nullptr);
}

const float* Qwen35Runtime::decode_logits(int32_t token, int position) {
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    return run_step(1);
}

PrefillResult Qwen35Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    ensure_pool_initialized();
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);

    const int total = static_cast<int>(req.tokens.size());
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(total > 0, "qwen35::prefill: empty prompt");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen35::prefill: slot_id out of range");

    const bool paged = !req.page_ids.empty();
    if (paged) {
        SEPPIA_CHECK(req.start_pos >= 0 &&
                         req.start_pos + total <= static_cast<int>(req.page_ids.size()) *
                                                      kernels::attn::k_kv_page_tokens,
                     "qwen35::prefill: prompt exceeds provided page table");
        set_slot_pages(slot_id, req.page_ids);
    } else {
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                     "qwen35::prefill: prompt exceeds max_ctx_tokens");
    }
    if (req.start_pos == 0) reset_slot(slot_id);

    const int32_t* bt = state_->dev_block_tables +
                        static_cast<std::size_t>(slot_id) * state_->max_pages_per_slot;
    const bool has_images = !req.images.empty();
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id
                                                             : k_image_placeholder_token_id;

    std::vector<int32_t> mrope_thw;
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3u);
        int p = 0;
        std::size_t img_idx = 0;
        for (int c_pos = 0; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, qwen_vk::k_tile_px);
                const int nx = math::ceil_div(im.width_px, qwen_vk::k_tile_px);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3u;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    SEPPIA_CHECK(vision_ != nullptr,
                                 "qwen35::prefill: prompt contains images but vision is disabled");
                    encoded_imgs.push_back(EncodedImage{
                        .begin = c_pos,
                        .end = c_pos + n_im,
                        .emb = vision_->encode(im.rgb->data(), im.height_px, im.width_px),
                    });
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3u;
                mrope_thw[off + 0] = mrope_thw[off + 1] = mrope_thw[off + 2] = p++;
                ++c_pos;
            }
        }
        state_->rope_pos_delta[static_cast<std::size_t>(slot_id)] =
            static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        state_->rope_pos_delta[static_cast<std::size_t>(slot_id)] = 0;
    }

    std::vector<int32_t> sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, sanitized, img_pad_id);
    }

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    const int chunk_cap = prefill_chunk_cap();
    SpillMoe::PrefillGuard spill_guard;
    struct SpillPrefillBind {
        State* st = nullptr;
        ~SpillPrefillBind() noexcept {
            if (st != nullptr) st->active_spill_prefill = nullptr;
        }
    } spill_bind{};
    int eff_chunk_cap = chunk_cap;
    if (weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        spill_guard = weights_->spill_moe->begin_prefill(total, 0, stream);
        if (spill_guard.is_staged()) {
            state_->active_spill_prefill = &spill_guard;
            spill_bind.st = state_.get();
        } else {
            eff_chunk_cap = std::min(
                chunk_cap, std::min(k_spill_tile_nt, 128 / std::max(1, model_.top_k)));
        }
    }
    int done = 0;
    log::progress("prefill", "done=0 total=" + std::to_string(total));

    while (done < total) {
        if (req.cancel.is_requested()) return PrefillResult{nullptr, done, true};
        const int n = std::min(eff_chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        const std::span<const int32_t> chunk_toks =
            sanitized.empty()
                ? req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n))
                : std::span<const int32_t>(sanitized.data() + done, static_cast<std::size_t>(n));

        const int32_t* mrope_dev = nullptr;
        if (has_images) {
            const std::size_t mb = static_cast<std::size_t>(n) * 3u * sizeof(int32_t);
            if (state_->mrope_arena.capacity_bytes() < mb) {
                state_->mrope_arena = cuda::Arena(math::align_up(mb, model::k_align_bytes));
            }
            CUDA_CHECK(cudaMemcpyAsync(state_->mrope_arena.data(),
                                       mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u, mb,
                                       cudaMemcpyHostToDevice, stream));
            mrope_dev = reinterpret_cast<const int32_t*>(state_->mrope_arena.data());
        }

        const uint16_t* vis_emb_dev = nullptr;
        std::vector<int32_t> vis_rows;
        cuda::Arena vis_stage;
        if (!encoded_imgs.empty()) {
            const int hidden = model_.hidden;
            const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
            for (const EncodedImage& ei : encoded_imgs) {
                const int lo = std::max(pos0, ei.begin);
                const int hi = std::min(pos0 + n, ei.end);
                for (int t = lo; t < hi; ++t) vis_rows.push_back(t - pos0);
            }
            if (!vis_rows.empty()) {
                vis_stage =
                    cuda::Arena(math::align_up(vis_rows.size() * row_b, model::k_align_bytes));
                auto* dst = reinterpret_cast<uint16_t*>(vis_stage.data());
                std::size_t out_idx = 0;
                for (const EncodedImage& ei : encoded_imgs) {
                    const int lo = std::max(pos0, ei.begin);
                    const int hi = std::min(pos0 + n, ei.end);
                    if (lo >= hi) continue;
                    const std::size_t copy_rows = static_cast<std::size_t>(hi - lo);
                    const auto* src = reinterpret_cast<const uint16_t*>(ei.emb.data()) +
                                      static_cast<std::size_t>(lo - ei.begin) * hidden;
                    CUDA_CHECK(cudaMemcpyAsync(dst + out_idx * hidden, src, copy_rows * row_b,
                                               cudaMemcpyDeviceToDevice, stream));
                    out_idx += copy_rows;
                }
                vis_emb_dev = dst;
            }
        }

        const PrefillSlotSlice slice{
            .slot_id = slot_id,
            .offset = 0,
            .tokens = n,
            .start_pos = pos0,
            .block_table = bt,
        };
        const bool is_last = (done + n == total);
        const bool spill_decode_chunk =
            weights_->spill_moe != nullptr && !spill_guard.is_staged();
        if (spill_decode_chunk) weights_->spill_moe->begin_window(stream);
        run_prefill_chunk(chunk_toks, std::span<const PrefillSlotSlice>(&slice, 1), vis_emb_dev,
                          vis_rows, mrope_dev, is_last && req.wants_logits, req.record_taps,
                          active_drafter);
        if (spill_decode_chunk) {
            weights_->spill_moe->after_graph_launch(stream);
            weights_->spill_moe->settle_accepted(n);
        }
        if (vis_emb_dev != nullptr) cuda::sync_setup(stream);
        done += n;
        log::progress("prefill",
                      "done=" + std::to_string(done) + " total=" + std::to_string(total));
    }

    if (has_images) {
        cuda::sync_setup(stream);
        encoded_imgs.clear();
    }
    const float* last_logits =
        req.wants_logits ? (state_->dev_batch_logits +
                            static_cast<std::size_t>(slot_id) * model_.vocab_size)
                         : nullptr;
    return PrefillResult{last_logits, done, false};
}

void Qwen35Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen35::copy_logits_to_host: invalid buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

void Qwen35Runtime::clear_caches() {
    clear_all_graphs();
    state_->prefill_scratch = cuda::Arena{};
    state_->prefill_scratch_cap_bytes = 0;
    state_->mrope_arena = cuda::Arena{};
}

}  // namespace seppia::models::qwen35
