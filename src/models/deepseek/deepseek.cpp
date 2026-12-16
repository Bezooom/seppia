#include "models/deepseek/deepseek.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/head/head.h"
#include "models/common/registry.h"
#include "models/deepseek/forward.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

namespace seppia::models::deepseek {
namespace {

constexpr int k_prefill_chunk_tokens = 256;

bool is_stop_token(int32_t tok, std::span<const int32_t> stops) noexcept {
    for (int32_t s : stops) {
        if (tok == s) return true;
    }
    return false;
}

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<DeepSeekRuntime>(cfg, std::move(edit_plan));
}

}  // namespace

DeepSeekRuntime::DeepSeekRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      edit_plan_(std::move(edit_plan)),
      kv_format_(cfg.profile.precision.kv == kv::Format::bf16 ? kv::Format::bf16 : kv::Format::fp8),
      max_ctx_(cfg.max_ctx_tokens > 0 ? cfg.max_ctx_tokens : k_max_context_tokens) {
    stream_ = cuda::OwnedStream::create();
    if (cfg_.model.num_layers <= 0) cfg_.model = default_config();
    schedule_ = Schedule::from_model_path(cfg_.model_path, cfg_.model);

    weights_ = load_weights(cfg_, schedule_, cfg_.facts, stream_.get());
    if (!cfg_.vision_disabled && cfg_.vision_mode != gpu::VisionMode::off &&
        cfg_.model.has_vision) {
        const auto vpath = cfg_.vision_path.value_or(cfg_.model_path);
        vision_ = std::make_unique<VisionEncoder>(
            vpath, schedule_.vision, weights_->cfg.hidden, cfg_.facts,
            cfg_.profile.precision.paths, stream_.get(),
            cfg_.vision_mode == gpu::VisionMode::resident);
    }

    const std::size_t scratch_bytes =
        measure_scratch_bytes(*weights_, cfg_.facts, cfg_.profile.precision.paths,
                              k_prefill_chunk_tokens, max_ctx_);
    state_ = std::make_unique<RuntimeState>(weights_->cfg, schedule_, kv_format_, max_ctx_, 8,
                                            scratch_bytes, stream_.get());

    ckpt_logits_dev_ =
        cuda::DeviceBuffer(static_cast<std::size_t>(weights_->cfg.vocab_size) * sizeof(float));
    sample_out_dev_ = cuda::DeviceBuffer(sizeof(int32_t) * 8u);
    const auto swb = kernels::head::workspace_bytes(8);
    sampler_ws_dev_ = cuda::DeviceBuffer(std::max<std::size_t>(swb.scratch_bytes, 4096u));
    sampler_cnt_dev_ = cuda::DeviceBuffer(std::max<std::size_t>(swb.counter_bytes, 256u));
    CUDA_CHECK(cudaMemsetAsync(sampler_cnt_dev_.data(), 0, sampler_cnt_dev_.bytes(), stream_.get()));

    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(weights_->cfg.num_layers));
    mix(static_cast<uint64_t>(weights_->cfg.hidden));
    mix(static_cast<uint64_t>(weights_->cfg.vocab_size));
    mix(weights_->active_lora_hash);
    model_hash_ = h;
}

DeepSeekRuntime::~DeepSeekRuntime() noexcept {
    if (state_) state_->clear_graphs();
    if (stream_.get() != nullptr) cuda::drain_teardown(stream_.get());
}

std::size_t DeepSeekRuntime::kv_bytes_for(int ctx_tokens) const noexcept {
    if (ctx_tokens <= 0) return 0;
    return static_cast<std::size_t>(ctx_tokens) *
           static_cast<std::size_t>(schedule_.kv_bytes_per_token(kv_format_ == kv::Format::bf16));
}

int DeepSeekRuntime::fit_ctx_tokens(std::size_t free_vram_bytes, std::size_t margin_bytes,
                                    int cap_tokens) const noexcept {
    if (free_vram_bytes <= margin_bytes) return 0;
    const std::size_t avail = free_vram_bytes - margin_bytes;
    const std::size_t ring_fixed =
        static_cast<std::size_t>(weights_->cfg.num_layers) * k_window_ring_slots *
        (kv_format_ == kv::Format::bf16 ? 1024u : 528u);
    if (avail <= ring_fixed) return 0;
    const std::size_t bpt =
        static_cast<std::size_t>(schedule_.kv_bytes_per_token(kv_format_ == kv::Format::bf16));
    const std::size_t fitted = (avail - ring_fixed) / std::max<std::size_t>(bpt, 1u);
    const int cap = cap_tokens > 0 ? cap_tokens : k_max_context_tokens;
    return static_cast<int>(std::min<std::size_t>(fitted, static_cast<std::size_t>(cap)));
}

bool DeepSeekRuntime::has_width(int m) const noexcept {
    return std::find(verify_widths_.begin(), verify_widths_.end(), m) != verify_widths_.end();
}

draft::SharedWeights DeepSeekRuntime::shared_drafter_weights() const noexcept {
    return draft::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = weights_->cfg.vocab_size,
        .image_placeholder_token_id = k_image_token_id,
        .embed_on_host = false,
    };
}

std::unique_ptr<draft::Drafter> DeepSeekRuntime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int /*max_ctx_tokens*/) {
    if (kind != draft::Kind::dspark) return nullptr;
    const auto path = settings.weights_path.value_or(cfg_.model_path);
    auto dw = load_dspark_weights(path, weights_->cfg, settings, cfg_.facts, stream_.get());
    return std::make_unique<DeepSeekDSpark>(std::move(dw), shared_drafter_weights(), settings,
                                            cfg_.facts, cfg_.profile.precision.paths, cfg_.use_cuda_graphs,
                                            stream_.get());
}

void DeepSeekRuntime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    if (fitted_ctx_tokens > 0 && fitted_ctx_tokens != max_ctx_) {
        max_ctx_ = fitted_ctx_tokens;
        const std::size_t scratch_bytes =
            measure_scratch_bytes(*weights_, cfg_.facts, cfg_.profile.precision.paths,
                                  k_prefill_chunk_tokens, max_ctx_);
        state_ = std::make_unique<RuntimeState>(weights_->cfg, schedule_, kv_format_, max_ctx_, 8,
                                                scratch_bytes, stream_.get());
    }
    state_->clear_graphs();
}

void DeepSeekRuntime::reset_state() {
    if (state_) state_->reset(stream_.get());
    pending_tokens_.clear();
    pending_pos_ = 0;
}

void DeepSeekRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    pending_tokens_.assign(tokens.begin(), tokens.end());
    pending_pos_ = position;
    if (!tokens.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(state_->tok_dev.data(), pending_tokens_.data(),
                                   pending_tokens_.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream_.get()));
        std::vector<uint8_t> mask(tokens.size(), 0u);
        std::vector<int32_t> positions(tokens.size(), 0);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || tokens[i] == k_image_token_id) mask[i] = 1u;
            positions[i] = position + static_cast<int32_t>(i);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->image_mask_dev.data(), mask.data(), mask.size(),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_dev.data(), positions.data(),
                                   positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream_.get()));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_dev.data(), &position, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
    for (auto& src : state_->kv_sources) {
        CUDA_CHECK(cudaMemcpyAsync(src.compress_len_dev.data(), &src.compress_len, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
}

GraphKey DeepSeekRuntime::make_graph_key(int m, bool record_taps) const noexcept {
    int max_comp = 0;
    for (const auto& kv : state_->kv_sources) max_comp = std::max(max_comp, kv.compress_len);
    const int idx_topk = weights_->cfg.indexer_budget > 0 ? weights_->cfg.indexer_budget
                                                          : k_indexer_topk;
    const int l2_thresh =
        (weights_->cfg.candidate_topk_blocks > 0 ? weights_->cfg.candidate_topk_blocks
                                                 : k_candidate_topk_blocks) *
        (weights_->cfg.candidate_block_size > 0 ? weights_->cfg.candidate_block_size
                                                : k_candidate_block_size) *
        32;
    return GraphKey{
        .width = m,
        .pos_mode = 0,
        .kv_format = static_cast<int>(state_->kv_fmt),
        .head_mode = 0,
        .pruned_top_k = 0,
        .sparse_indexer_active = max_comp > idx_topk,
        .level2_active = max_comp > l2_thresh,
        .record_taps = record_taps,
        .spec_mode = m > 1 ? 1 : 0,
        .active_lora_hash = weights_->active_lora_hash,
        .edit_plan_hash = static_cast<uint64_t>(edit_plan_.attn.size() * 131u + edit_plan_.mlp.size()),
        .max_active_experts = 0,
        .has_images = false,
        .device_index = 0,
    };
}

const float* DeepSeekRuntime::run_step_impl(int m, bool allow_graph) {
    SEPPIA_CHECK(m > 0 && m <= 8, "deepseek::DeepSeekRuntime::run_step: m out of range");
    const bool record_taps = bound_drafter_ != nullptr && bound_drafter_->has_taps();
    const bool has_engram_host = !schedule_.engram_layer_ids.empty();
    const bool can_graph = allow_graph && cfg_.use_cuda_graphs && !has_engram_host;

    if (can_graph) {
        const GraphKey key = make_graph_key(m, record_taps);
        const uint64_t gkey = key.hash();
        auto launch = [&]() {
            nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
            ForwardArgs fargs{};
            fargs.tokens = m;
            fargs.pos_base = pending_pos_;
            fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
            fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
            fargs.image_mask_dev = static_cast<const uint8_t*>(state_->image_mask_dev.data());
            fargs.record_taps = record_taps;
            fargs.compute_logits = true;
            fargs.allow_prompt_skip = false;
            fargs.update_cache = true;
            fargs.taps_out_dev = static_cast<__nv_bfloat16*>(state_->taps_dev.data());
            fargs.logits_out_dev = static_cast<float*>(state_->logits_dev.data());
            run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths, fargs);
        };
        if (state_->graphs.replay_or_capture(gkey, stream_.get(), launch)) {
            perf::state().decode_graph.hit(true);
            state_->pos = pending_pos_ + m;
            return static_cast<const float*>(state_->logits_dev.data());
        }
    }

    nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
    ForwardArgs fargs{};
    fargs.tokens = m;
    fargs.pos_base = pending_pos_;
    fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
    fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
    fargs.image_mask_dev = static_cast<const uint8_t*>(state_->image_mask_dev.data());
    fargs.host_tokens = pending_tokens_;
    fargs.prev_tokens = state_->recent_tokens;
    fargs.record_taps = record_taps;
    fargs.compute_logits = true;
    fargs.allow_prompt_skip = false;
    fargs.update_cache = true;
    fargs.taps_out_dev = static_cast<__nv_bfloat16*>(state_->taps_dev.data());
    fargs.logits_out_dev = static_cast<float*>(state_->logits_dev.data());
    run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths, fargs);

    state_->pos = pending_pos_ + m;
    for (int32_t tok : pending_tokens_) {
        state_->recent_tokens.push_back(tok);
        if (state_->recent_tokens.size() > 8u) state_->recent_tokens.erase(state_->recent_tokens.begin());
    }
    return static_cast<const float*>(state_->logits_dev.data());
}

const float* DeepSeekRuntime::run_step(int m) { return run_step_impl(m, true); }

const float* DeepSeekRuntime::run_step_eager(int m) { return run_step_impl(m, false); }

void DeepSeekRuntime::run_greedy_step1() {
    const float* logits = run_step(1);
    nn::Sampler sampler{};
    nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
    kernels::head::Workspace hws{sampler_ws_dev_.data(), sampler_ws_dev_.bytes(),
                                 static_cast<uint32_t*>(sampler_cnt_dev_.data()),
                                 sampler_cnt_dev_.bytes()};
    sampler.argmax(c, nn::Tensor<const float>{logits, 1, weights_->cfg.vocab_size},
                   static_cast<int32_t*>(state_->argmax_dev.data()), weights_->cfg.vocab_size, hws);
}

const float* DeepSeekRuntime::decode_logits(int32_t token, int position) {
    set_inputs(std::span<const int32_t>(&token, 1), position);
    return run_step(1);
}

PrefillResult DeepSeekRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    PrefillResult res{};
    const int total = static_cast<int>(req.tokens.size());
    if (total == 0) return res;
    if (req.start_pos == 0) state_->reset(stream_.get());

    const int hidden = weights_->cfg.hidden;
    std::vector<cuda::DeviceBuffer> img_embs;
    if (!req.images.empty() && vision_ != nullptr && vision_->loaded()) {
        img_embs.reserve(req.images.size());
        for (const auto& img : req.images) {
            img_embs.push_back(vision_->encode(img.rgb->data(), img.height_px, img.width_px));
        }
    }

    std::size_t img_cursor = 0;
    int img_row_cursor = 0;
    const int tail_start = std::max(0, total - k_prompt_skip_tail_tokens);
    cuda::DeviceBuffer chunk_toks(static_cast<std::size_t>(k_prefill_chunk_tokens) *
                                  sizeof(int32_t));
    cuda::DeviceBuffer chunk_mask(static_cast<std::size_t>(k_prefill_chunk_tokens));
    cuda::DeviceBuffer chunk_emb(static_cast<std::size_t>(k_prefill_chunk_tokens) * hidden *
                                 sizeof(__nv_bfloat16));
    cuda::DeviceBuffer chunk_taps(static_cast<std::size_t>(k_prefill_chunk_tokens) * 3u * hidden *
                                  sizeof(__nv_bfloat16));

    for (int off = 0; off < total; off += k_prefill_chunk_tokens) {
        if (req.cancel.is_requested()) {
            res.cancelled = true;
            return res;
        }
        const int n = std::min(k_prefill_chunk_tokens, total - off);
        const bool is_last_chunk = (off + n == total);
        const bool skip_chunk =
            cfg_.allow_prompt_skip && !req.record_taps && (off + n <= tail_start);

        std::span<const int32_t> tok_span = req.tokens.subspan(static_cast<std::size_t>(off),
                                                               static_cast<std::size_t>(n));
        std::vector<uint8_t> mask(static_cast<std::size_t>(n), 0u);
        std::vector<int32_t> safe_toks(static_cast<std::size_t>(n), 0);
        bool has_img_in_chunk = false;
        for (int i = 0; i < n; ++i) {
            const int32_t t = tok_span[static_cast<std::size_t>(i)];
            if (t < 0 || t == k_image_token_id) {
                mask[static_cast<std::size_t>(i)] = 1u;
                safe_toks[static_cast<std::size_t>(i)] = k_pad_token_id;
                has_img_in_chunk = true;
            } else {
                safe_toks[static_cast<std::size_t>(i)] = t;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk_toks.data(), safe_toks.data(),
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(chunk_mask.data(), mask.data(), static_cast<std::size_t>(n),
                                   cudaMemcpyHostToDevice, stream_.get()));

        const __nv_bfloat16* emb_override = nullptr;
        if (has_img_in_chunk && !img_embs.empty()) {
            nn::Ctx c_emb = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
            nn::Embedding emb_op{.table = weights_->embed};
            emb_op.forward(c_emb, static_cast<const int32_t*>(chunk_toks.data()), n,
                           nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(chunk_emb.data()),
                                                     n, hidden});
            for (int i = 0; i < n; ++i) {
                if (mask[static_cast<std::size_t>(i)] != 0u && img_cursor < img_embs.size()) {
                    const int img_rows = static_cast<int>(
                        img_embs[img_cursor].bytes() / (static_cast<std::size_t>(hidden) * 2u));
                    if (img_row_cursor < img_rows) {
                        const auto* src =
                            static_cast<const __nv_bfloat16*>(img_embs[img_cursor].data()) +
                            static_cast<std::size_t>(img_row_cursor) * hidden;
                        auto* dst = static_cast<__nv_bfloat16*>(chunk_emb.data()) +
                                    static_cast<std::size_t>(i) * hidden;
                        CUDA_CHECK(cudaMemcpyAsync(dst, src,
                                                   static_cast<std::size_t>(hidden) * 2u,
                                                   cudaMemcpyDeviceToDevice, stream_.get()));
                        ++img_row_cursor;
                        if (img_row_cursor >= img_rows) {
                            ++img_cursor;
                            img_row_cursor = 0;
                        }
                    }
                }
            }
            emb_override = static_cast<const __nv_bfloat16*>(chunk_emb.data());
        }

        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
        ForwardArgs fargs{};
        fargs.tokens = n;
        fargs.pos_base = req.start_pos + off;
        fargs.tok_dev = static_cast<const int32_t*>(chunk_toks.data());
        fargs.embed_override_dev = emb_override;
        fargs.image_mask_dev = static_cast<const uint8_t*>(chunk_mask.data());
        fargs.host_tokens = tok_span;
        fargs.prev_tokens = state_->recent_tokens;
        fargs.record_taps = req.record_taps && drafter != nullptr;
        fargs.compute_logits = is_last_chunk;
        fargs.allow_prompt_skip = skip_chunk;
        fargs.update_cache = true;
        fargs.taps_out_dev = static_cast<__nv_bfloat16*>(chunk_taps.data());
        fargs.logits_out_dev = is_last_chunk ? static_cast<float*>(state_->logits_dev.data())
                                             : nullptr;

        cuda::DeviceBuffer chunk_logits;
        if (is_last_chunk && n > 8) {
            chunk_logits = cuda::DeviceBuffer(static_cast<std::size_t>(n) *
                                              weights_->cfg.vocab_size * sizeof(float));
            fargs.logits_out_dev = static_cast<float*>(chunk_logits.data());
        }

        run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths, fargs);
        for (auto& src : state_->kv_sources) {
            CUDA_CHECK(cudaMemcpyAsync(src.compress_len_dev.data(), &src.compress_len,
                                       sizeof(int32_t), cudaMemcpyHostToDevice, stream_.get()));
        }

        if (is_last_chunk && n > 1) {
            const float* last_row = fargs.logits_out_dev +
                                    static_cast<std::size_t>(n - 1) * weights_->cfg.vocab_size;
            CUDA_CHECK(cudaMemcpyAsync(
                state_->logits_dev.data(), last_row,
                static_cast<std::size_t>(weights_->cfg.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_.get()));
        }

        if (drafter != nullptr && req.record_taps) {
            drafter->note_prompt(tok_span, reinterpret_cast<const uint16_t*>(chunk_taps.data()),
                                 req.start_pos + off, stream_.get());
        }

        for (int32_t t : tok_span) {
            state_->recent_tokens.push_back(t);
            if (state_->recent_tokens.size() > 8u) {
                state_->recent_tokens.erase(state_->recent_tokens.begin());
            }
        }
        state_->pos = req.start_pos + off + n;
        res.processed_tokens = off + n;
    }

    res.last_logits_dev = static_cast<const float*>(state_->logits_dev.data());
    return res;
}

SpecStats DeepSeekRuntime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> /*prompt_ids*/,
    const std::function<void(std::span<const TokenLogprob>)>& /*on_token_logprobs*/) {
    SpecStats stats{};
    stats.finish = FinishReason::length;
    if (max_new_tokens <= 0 || first_logits_dev == nullptr) return stats;

    nn::Sampler sampler{};
    sampler.params.temperature = sampling.temperature;
    sampler.params.top_k = sampling.top_k.value_or(0);
    sampler.params.top_p = sampling.top_p;
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    kernels::head::Workspace hws{sampler_ws_dev_.data(), sampler_ws_dev_.bytes(),
                                 static_cast<uint32_t*>(sampler_cnt_dev_.data()),
                                 sampler_cnt_dev_.bytes()};

    const float* cur_logits = first_logits_dev;
    int pos = start_pos;
    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }
        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
        nn::Tensor<const float> lt{cur_logits, 1, weights_->cfg.vocab_size};
        if (sampling.temperature <= 0.0f) {
            sampler.argmax(c, lt, static_cast<int32_t*>(sample_out_dev_.data()),
                           weights_->cfg.vocab_size, hws);
        } else {
            sampler.sample(c, lt, rng, static_cast<int32_t*>(sample_out_dev_.data()),
                           weights_->cfg.vocab_size, hws);
        }
        int32_t tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&tok, sample_out_dev_.data(), sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());

        ++stats.generated_tokens;
        ++stats.rounds;
        if (is_stop_token(tok, stop_ids)) {
            stats.finish = FinishReason::stop;
            return stats;
        }
        if (on_tokens && !on_tokens(std::span<const int32_t>(&tok, 1))) {
            stats.finish = FinishReason::stop;
            return stats;
        }
        if (step + 1 < max_new_tokens) {
            cur_logits = decode_logits(tok, pos++);
        }
    }
    return stats;
}

SpecStats DeepSeekRuntime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    SpecStats stats{};
    stats.finish = FinishReason::length;
    if (max_new_tokens <= 0 || first_logits_dev == nullptr) return stats;

    nn::Sampler sampler{};
    sampler.params.temperature = sampling.temperature;
    sampler.params.top_k = sampling.top_k.value_or(0);
    sampler.params.top_p = sampling.top_p;
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    kernels::head::Workspace hws{sampler_ws_dev_.data(), sampler_ws_dev_.bytes(),
                                 static_cast<uint32_t*>(sampler_cnt_dev_.data()),
                                 sampler_cnt_dev_.bytes()};

    {
        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
        nn::Tensor<const float> lt{first_logits_dev, 1, weights_->cfg.vocab_size};
        if (sampling.temperature <= 0.0f) {
            sampler.argmax(c, lt, static_cast<int32_t*>(sample_out_dev_.data()),
                           weights_->cfg.vocab_size, hws);
        } else {
            sampler.sample(c, lt, rng, static_cast<int32_t*>(sample_out_dev_.data()),
                           weights_->cfg.vocab_size, hws);
        }
    }
    int32_t anchor = 0;
    CUDA_CHECK(cudaMemcpyAsync(&anchor, sample_out_dev_.data(), sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());

    ++stats.generated_tokens;
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (on_tokens && !on_tokens(std::span<const int32_t>(&anchor, 1))) {
        stats.finish = FinishReason::stop;
        return stats;
    }

    int pos = start_pos;
    std::vector<int32_t> draft_host;
    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }
        const draft::Proposal prop =
            drafter.propose(anchor, pos, sampling.temperature, rng.seed + stats.rounds, stream_.get());
        const int n_draft = std::min(prop.max_tokens, max_new_tokens - stats.generated_tokens);
        if (n_draft <= 0) {
            const float* nxt = decode_logits(anchor, pos++);
            return run_plain_decode(nxt, pos, max_new_tokens - stats.generated_tokens, sampling,
                                    stop_ids, on_tokens, cancel, prompt_ids);
        }

        draft_host.resize(static_cast<std::size_t>(n_draft));
        CUDA_CHECK(cudaMemcpyAsync(draft_host.data(), prop.tokens_dev,
                                   static_cast<std::size_t>(n_draft) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());

        std::vector<int32_t> verify_toks;
        verify_toks.reserve(static_cast<std::size_t>(n_draft + 1));
        verify_toks.push_back(anchor);
        verify_toks.insert(verify_toks.end(), draft_host.begin(), draft_host.end());

        set_inputs(verify_toks, pos);
        const float* ver_logits = run_step(static_cast<int>(verify_toks.size()));

        std::vector<int32_t> accepted;
        int32_t next_anchor = anchor;
        for (int i = 0; i <= n_draft; ++i) {
            nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
            nn::Tensor<const float> lt{
                ver_logits + static_cast<std::size_t>(i) * weights_->cfg.vocab_size, 1,
                weights_->cfg.vocab_size};
            if (sampling.temperature <= 0.0f) {
                sampler.argmax(c, lt, static_cast<int32_t*>(sample_out_dev_.data()),
                               weights_->cfg.vocab_size, hws);
            } else {
                sampler.sample(c, lt, rng, static_cast<int32_t*>(sample_out_dev_.data()),
                               weights_->cfg.vocab_size, hws);
            }
            int32_t target_tok = 0;
            CUDA_CHECK(cudaMemcpyAsync(&target_tok, sample_out_dev_.data(), sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            cuda::sync_download(stream_.get());

            accepted.push_back(target_tok);
            next_anchor = target_tok;
            if (i < n_draft && target_tok == draft_host[static_cast<std::size_t>(i)]) {
                ++stats.accepted_tokens;
                continue;
            }
            break;
        }

        ++stats.rounds;
        drafter.finish_round(accepted, nullptr,
                             reinterpret_cast<const uint16_t*>(state_->taps_dev.data()), pos,
                             stream_.get());
        pos += static_cast<int>(accepted.size());
        anchor = next_anchor;

        for (int32_t t : accepted) {
            ++stats.generated_tokens;
            if (is_stop_token(t, stop_ids)) {
                stats.finish = FinishReason::stop;
                return stats;
            }
            if (on_tokens && !on_tokens(std::span<const int32_t>(&t, 1))) {
                stats.finish = FinishReason::stop;
                return stats;
            }
            if (stats.generated_tokens >= max_new_tokens) return stats;
        }
    }
    return stats;
}

std::size_t DeepSeekRuntime::checkpoint_bytes() const noexcept {
    std::size_t total = ckpt_logits_dev_.bytes();
    for (const auto& r : state_->window_rings) total += r.bytes();
    for (const auto& s : state_->kv_sources) {
        total += s.compressed_kv.bytes() + s.indexer_k.bytes() + s.state_kv.bytes() +
                 s.state_score.bytes() + s.state_valid.bytes();
    }
    return total;
}

std::size_t DeepSeekRuntime::full_rows_bytes(int tokens) const noexcept {
    return kv_bytes_for(tokens);
}

void DeepSeekRuntime::save_device_checkpoint() {
    device_ckpt_ = state_->park(stream_.get());
    CUDA_CHECK(cudaMemcpyAsync(ckpt_logits_dev_.data(), state_->logits_dev.data(),
                               ckpt_logits_dev_.bytes(), cudaMemcpyDeviceToDevice, stream_.get()));
}

void DeepSeekRuntime::restore_device_checkpoint() {
    state_->restore(device_ckpt_, stream_.get());
    CUDA_CHECK(cudaMemcpyAsync(state_->logits_dev.data(), ckpt_logits_dev_.data(),
                               ckpt_logits_dev_.bytes(), cudaMemcpyDeviceToDevice, stream_.get()));
}

std::vector<ConstDeviceSpan> DeepSeekRuntime::park_read_spans(int /*tokens*/) const {
    std::vector<ConstDeviceSpan> spans;
    for (const auto& r : state_->window_rings) spans.push_back({r.data(), r.bytes()});
    for (const auto& s : state_->kv_sources) {
        spans.push_back({s.compressed_kv.data(), s.compressed_kv.bytes()});
        spans.push_back({s.indexer_k.data(), s.indexer_k.bytes()});
    }
    return spans;
}

std::vector<DeviceSpan> DeepSeekRuntime::park_write_spans(int /*tokens*/) {
    std::vector<DeviceSpan> spans;
    for (auto& r : state_->window_rings) spans.push_back({r.data(), r.bytes()});
    for (auto& s : state_->kv_sources) {
        spans.push_back({s.compressed_kv.data(), s.compressed_kv.bytes()});
        spans.push_back({s.indexer_k.data(), s.indexer_k.bytes()});
    }
    return spans;
}

const float* DeepSeekRuntime::checkpoint_logits_dev() const noexcept {
    return static_cast<const float*>(ckpt_logits_dev_.data());
}

void DeepSeekRuntime::copy_logits_to_host(const float* logits_dev,
                                          std::span<float> out_host) const {
    if (out_host.empty()) return;
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev, out_host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

bool DeepSeekRuntime::sleep_to_ram(std::size_t /*ram_floor_bytes*/) {
    if (state_) state_->clear_graphs();
    weights_->sleep_to_ram(stream_.get());
    return true;
}

bool DeepSeekRuntime::wake_from_ram() {
    weights_->wake_from_ram(stream_.get());
    if (state_) state_->clear_graphs();
    return true;
}

void DeepSeekRuntime::clear_caches() {
    if (state_) {
        state_->clear_graphs();
        state_->reset(stream_.get());
    }
}

void register_family() {
    register_factory(ArchFamily::deepseek, &make_runtime);
}

}  // namespace seppia::models::deepseek
