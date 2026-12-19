#include "models/nemochonk/internal.h"
#include "models/nemochonk/mtp.h"
#include "models/nemochonk/state.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/l2_window.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "models/common/weight_helpers.h"
#include "models/nemochonk/kernels.h"
#include "seppia/vram.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr int k_max_pass_chunks = 4;

bool wants_sparse_dsa(int total_ctx_tokens, const ModelConfig& m) noexcept {
    return total_ctx_tokens > m.indexer_budget;
}

}  // namespace

std::size_t NemochonkRuntime::measure_prefill_scratch_bytes(int target) const {
    const int t = std::max(target, 64);
    StepGraphKey key{};
    key.bucket_rows = 0;
    key.head_kind = StepHeadKind::prefill_last;
    key.flags = k_step_sparse_dsa;

    std::size_t need = 4096;
    const std::array<int, 6> probe_lens{t,
                                        std::min(t, 127),
                                        std::min(t, 64),
                                        std::min(t, 63),
                                        std::min(t, kernels::dense::k_small_gemm_max_m),
                                        std::min(t, k_spill_max_decode_rows)};
    for (int p : probe_lens) {
        const int probe_pos0 =
            kv::is_sealed(state_->kv_fmt)
                ? std::max(0, std::min(state_->max_ctx, 16384) - p)
                : 0;
        for (bool sp : {false, true}) {
            key.flags = sp ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0};
            nn::Ctx m = nn::Ctx::measure();
            const_cast<NemochonkRuntime*>(this)->emit_step_body(
                m, key, p, probe_pos0, nullptr, nullptr, nullptr, nullptr, 1, true, false, nullptr,
                0, state_->dev_logits, nullptr, 0);
            need = std::max(need, m.total_bytes());
        }
        if (mtp_drafter_ != nullptr) {
            nn::Ctx mm = nn::Ctx::measure();
            mtp_drafter_->emit_single_step(mm, nullptr, nullptr, p, 0, nullptr, true, true, nullptr,
                                           nullptr, nullptr, false);
            need = std::max(need, mm.total_bytes());
        }
    }
    return need;
}

void NemochonkRuntime::ensure_prefill_scratch(int chunk_tokens) {
    if (chunk_tokens <= state_->prefill_chunk_cap && state_->prefill_scratch.data() != nullptr &&
        state_->prefill_io_arena.data() != nullptr) {
        return;
    }
    const int target = std::max(chunk_tokens, 64);
    const std::size_t need = measure_prefill_scratch_bytes(target);
    if (state_->prefill_scratch.capacity_bytes() < need) {
        state_->prefill_scratch = cuda::Arena{};
        state_->prefill_scratch = cuda::Arena(need);
    }
    const std::size_t row_bytes = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    Bump pb;
    const std::size_t tok_off =
        model::bump_offset(pb, static_cast<std::size_t>(target) * sizeof(int32_t));
    const std::size_t emb_off =
        model::bump_offset(pb, static_cast<std::size_t>(target) * row_bytes);
    const std::size_t y_off = model::bump_offset(pb, static_cast<std::size_t>(target) * row_bytes);
    const std::size_t brk_off = model::bump_offset(pb, row_bytes);
    const std::size_t end_off = model::bump_offset(pb, row_bytes);
    const std::size_t st_off = model::bump_offset(pb, 2u * sizeof(int32_t));
    if (state_->prefill_io_arena.capacity_bytes() < pb.offset) {
        state_->prefill_io_arena = cuda::Arena{};
        state_->prefill_io_arena = cuda::Arena(pb.offset);
    }
    auto* base = static_cast<std::byte*>(state_->prefill_io_arena.data());
    state_->prefill_tok_dev = reinterpret_cast<int32_t*>(base + tok_off);
    state_->prefill_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + emb_off);
    state_->prefill_y_dev = reinterpret_cast<__nv_bfloat16*>(base + y_off);
    state_->vision_break_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + brk_off);
    state_->vision_end_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + end_off);
    state_->vision_special_tok_dev = reinterpret_cast<int32_t*>(base + st_off);
    state_->prefill_chunk_cap = target;
}

PrefillResult NemochonkRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    PrefillResult out{};
    const int n_tok = static_cast<int>(req.tokens.size());
    if (n_tok <= 0) return out;

    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "nemochonk::prefill: invalid slot_id");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + n_tok <= state_->max_ctx,
                 "nemochonk::prefill: prompt exceeds max_ctx_tokens");

    Stream s = stream_.get();
    cuda::L2PersistSuspendGuard l2_suspend(s);
    flush_pending_gdp_if_needed(s);
    ensure_mapped_ctx(req.start_pos + n_tok, s);

    SpillMoe::PrefillGuard spill_guard;
    struct ClearSpillPrefill {
        State* st = nullptr;
        ~ClearSpillPrefill() noexcept {
            if (st != nullptr) st->active_spill_prefill = nullptr;
        }
    } clear_spill_prefill{state_.get()};
    if (weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        const int est_chunk = std::min(n_tok, std::max(64, cfg_.profile.prefill_chunk_tokens));
        const std::size_t est_scratch = measure_prefill_scratch_bytes(est_chunk);
        const std::size_t cur_scratch = state_->prefill_scratch.capacity_bytes();
        const std::size_t need_extra = est_scratch > cur_scratch ? (est_scratch - cur_scratch) : 0u;
        spill_guard = weights_->spill_moe->begin_prefill(n_tok, need_extra, s);
        state_->active_spill_prefill = &spill_guard;
    }

    if (!req.page_ids.empty()) {
        set_slot_pages(slot_id, req.page_ids);
    }
    const int32_t* const block_table =
        (state_->batch_pool_initialized &&
         !state_->host_slot_pages[static_cast<std::size_t>(slot_id)].empty())
            ? (state_->dev_block_tables +
               static_cast<int64_t>(slot_id) * state_->max_pages_per_slot)
            : nullptr;
    const int max_pages = block_table != nullptr ? state_->max_pages_per_slot : 0;

    int chunk_cap = std::max(64, cfg_.profile.prefill_chunk_tokens);
    if (weights_->spill_moe != nullptr && !spill_guard.is_staged()) {
        chunk_cap = std::min(chunk_cap, k_spill_max_decode_rows);
    }
    {
        std::size_t free_now = 0;
        std::size_t total_now = 0;
        if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess) {
            const std::size_t avail = free_now + state_->prefill_scratch.capacity_bytes();
            constexpr std::size_t k_headroom = std::size_t{64} << 20;
            const std::size_t budget = avail > k_headroom ? (avail - k_headroom) : 0;
            while (chunk_cap > 128 &&
                   measure_prefill_scratch_bytes(std::min(n_tok, chunk_cap)) > budget) {
                chunk_cap = std::max(128, chunk_cap / 2);
            }
        }
    }
    ensure_prefill_scratch(std::min(n_tok, chunk_cap));

    std::vector<EncodedVisionImage> enc_imgs;
    if (!req.images.empty()) {
        SEPPIA_CHECK(vision_ != nullptr,
                     "nemochonk::prefill: image supplied but vision encoder is not loaded");
        enc_imgs.reserve(req.images.size());
        for (const PromptImage& img : req.images) {
            SEPPIA_CHECK(img.rgb != nullptr && !img.rgb->empty(),
                         "nemochonk::prefill: empty image payload");
            enc_imgs.push_back(vision_->encode(img.rgb->data(), img.height_px, img.width_px));
        }
        state_->host_special_ids_pinned[0] = weights_->arch.vision.image_break_id;
        state_->host_special_ids_pinned[1] = weights_->arch.vision.image_end_id;
        CUDA_CHECK(cudaMemcpyAsync(state_->vision_special_tok_dev, state_->host_special_ids_pinned,
                                   2u * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
        if (weights_->embed_on_host) {
            emb.forward_host(
                c, std::span<const int32_t>(state_->host_special_ids_pinned, 1),
                nn::Tensor<__nv_bfloat16>{state_->vision_break_emb_dev, 1, model_.hidden});
            emb.forward_host(
                c, std::span<const int32_t>(state_->host_special_ids_pinned + 1, 1),
                nn::Tensor<__nv_bfloat16>{state_->vision_end_emb_dev, 1, model_.hidden});
        } else {
            emb.forward(c, state_->vision_special_tok_dev, 1,
                        nn::Tensor<__nv_bfloat16>{state_->vision_break_emb_dev, 1, model_.hidden});
            emb.forward(c, state_->vision_special_tok_dev + 1, 1,
                        nn::Tensor<__nv_bfloat16>{state_->vision_end_emb_dev, 1, model_.hidden});
        }
    }

    const bool capture_mtp_h = (drafter != nullptr && drafter->has_taps()) || req.record_taps;
    int32_t* const chunk_tok_dev = state_->prefill_tok_dev;
    __nv_bfloat16* const chunk_emb_dev = state_->prefill_emb_dev;
    __nv_bfloat16* const chunk_y_dev = state_->prefill_y_dev;

    float* const slot_logits_dst =
        (slot_id > 0 && state_->dev_batch_logits != nullptr)
            ? (state_->dev_batch_logits +
               static_cast<int64_t>(slot_id) * static_cast<int64_t>(model_.vocab_size))
            : state_->dev_logits;

    auto embed_chunk = [&](std::span<const int32_t> chunk_host, int pos0,
                           nn::Tensor<__nv_bfloat16> dst_emb) {
        const int cur = static_cast<int>(chunk_host.size());
        nn::Ctx ec = nn::Ctx::over(state_->prefill_scratch.data(),
                                   state_->prefill_scratch.capacity_bytes(), s);
        if (weights_->embed_on_host) {
            embed_tokens_to_bf16(ec, nullptr, chunk_host, cur, dst_emb);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(chunk_tok_dev, chunk_host.data(),
                                       static_cast<std::size_t>(cur) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            embed_tokens_to_bf16(ec, chunk_tok_dev, {}, cur, dst_emb);
        }
        for (std::size_t ii = 0; ii < req.images.size(); ++ii) {
            const PromptImage& pi = req.images[ii];
            const EncodedVisionImage& ev = enc_imgs[ii];
            const int img_begin = pi.token_pos;
            const int img_end = pi.token_pos + ev.total_tokens;
            const int ov_begin = std::max(pos0, img_begin);
            const int ov_end = std::min(pos0 + cur, img_end);
            if (ov_begin < ov_end) {
                kernels_nc::pixtral_scatter_image_tokens(
                    dst_emb.data, ev.patch_embeddings.data(), state_->vision_break_emb_dev,
                    state_->vision_end_emb_dev, ov_begin - pos0, ov_begin - img_begin,
                    ov_end - ov_begin, ev.merged_h, ev.merged_w, model_.hidden, s);
            }
        }
    };

    auto finish_chunk_taps = [&](std::span<const int32_t> chunk_host, int pos0, bool is_last,
                                 const __nv_bfloat16* y_dev) {
        const int cur = static_cast<int>(chunk_host.size());
        if (capture_mtp_h) {
            const auto* y_u16 = reinterpret_cast<const uint16_t*>(y_dev);
            if (drafter != nullptr) {
                if (slot_id == 0) {
                    drafter->note_prompt(chunk_host, y_u16, pos0, s);
                } else {
                    drafter->observe_slot(slot_id, pos0, chunk_host, y_u16, s);
                }
            }
            const std::size_t row_bytes =
                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
            const __nv_bfloat16* last_h =
                y_dev + static_cast<std::size_t>(cur - 1) * static_cast<std::size_t>(model_.hidden);
            CUDA_CHECK(cudaMemcpyAsync(
                state_->prev_chunk_last_h +
                    static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(model_.hidden),
                last_h, row_bytes, cudaMemcpyDeviceToDevice, s));
            state_->prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] = pos0 + cur - 1;
            if (is_last) {
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_y_final, last_h, row_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        } else if (drafter != nullptr) {
            if (slot_id == 0) {
                drafter->note_prompt(chunk_host, nullptr, pos0, s);
            } else {
                drafter->observe_slot(slot_id, pos0, chunk_host, nullptr, s);
            }
        }
    };

    const bool can_multi_chunk_spilled =
        weights_->moe_host_layers > 0 && n_tok > chunk_cap && !layer_dump_cb_ &&
        (weights_->spill_moe == nullptr || spill_guard.is_staged());
    if (can_multi_chunk_spilled) {
        const int dim = model_.hidden;
        const std::size_t stream_bytes_per_tok =
            static_cast<std::size_t>(model_.hc_count) * static_cast<std::size_t>(dim) *
            sizeof(float);
        const std::size_t aux_bytes_per_tok =
            static_cast<std::size_t>(4) * static_cast<std::size_t>(dim) * sizeof(uint16_t);
        const std::size_t usable_vram =
            vram::usable_bytes_above_floor(-1, cfg_.vram_floor_bytes + (std::size_t{512} << 20));
        int max_pass = 1;
        for (int cand = k_max_pass_chunks; cand >= 2; --cand) {
            const std::size_t pass_toks =
                static_cast<std::size_t>(std::min(n_tok, cand * chunk_cap));
            const std::size_t est_arena = pass_toks * (stream_bytes_per_tok + aux_bytes_per_tok);
            if (est_arena <= usable_vram / 2u) {
                max_pass = cand;
                break;
            }
        }

        if (max_pass >= 2) {
            const int max_pass_toks = std::min(n_tok, max_pass * chunk_cap);
            ensure_prefill_scratch(max_pass_toks);

            Bump mb;
            const std::size_t st_off =
                model::bump_offset(mb, static_cast<std::size_t>(max_pass_toks) *
                                           stream_bytes_per_tok);
            const std::size_t xf_off =
                model::bump_offset(mb, static_cast<std::size_t>(max_pass_toks) *
                                           static_cast<std::size_t>(dim) * sizeof(uint16_t));
            const std::size_t xp_off =
                model::bump_offset(mb, static_cast<std::size_t>(max_pass_toks) *
                                           static_cast<std::size_t>(dim) * sizeof(uint16_t));
            const std::size_t fo_off =
                model::bump_offset(mb, static_cast<std::size_t>(max_pass_toks) *
                                           static_cast<std::size_t>(dim) * sizeof(uint16_t));
            const std::size_t ro_off =
                model::bump_offset(mb, static_cast<std::size_t>(max_pass_toks) *
                                           static_cast<std::size_t>(dim) * sizeof(uint16_t));
            if (state_->prefill_pass_arena.capacity_bytes() < mb.offset) {
                state_->prefill_pass_arena = cuda::Arena{};
                state_->prefill_pass_arena = cuda::Arena(mb.offset);
            }
            auto* pbase = static_cast<std::byte*>(state_->prefill_pass_arena.data());
            auto* pass_streams = reinterpret_cast<float*>(pbase + st_off);
            auto* pass_x_ffn = reinterpret_cast<__nv_bfloat16*>(pbase + xf_off);
            auto* pass_x_moe_pre = reinterpret_cast<__nv_bfloat16*>(pbase + xp_off);
            auto* pass_ffn_out = reinterpret_cast<__nv_bfloat16*>(pbase + fo_off);
            auto* pass_routed_out = reinterpret_cast<__nv_bfloat16*>(pbase + ro_off);

            const int n_blocks = static_cast<int>(weights_->layers.size());
            const ArchConfig& arch = weights_->arch;
            int done = 0;
            while (done < n_tok) {
                if (req.cancel.is_requested()) {
                    out.cancelled = true;
                    out.processed_tokens = done;
                    return out;
                }
                const int pass_toks = std::min(n_tok - done, max_pass * chunk_cap);
                const int num_chunks = math::ceil_div(pass_toks, chunk_cap);

                for (int ci = 0; ci < num_chunks; ++ci) {
                    const int c_off = ci * chunk_cap;
                    const int cur = std::min(chunk_cap, pass_toks - c_off);
                    const int pos0 = req.start_pos + done + c_off;
                    const auto chunk_host = req.tokens.subspan(
                        static_cast<std::size_t>(done + c_off), static_cast<std::size_t>(cur));
                    nn::Tensor<__nv_bfloat16> emb_t{chunk_emb_dev, cur, dim};
                    embed_chunk(chunk_host, pos0, emb_t);
                    float* st_ptr = pass_streams + static_cast<std::size_t>(c_off) *
                                                       static_cast<std::size_t>(model_.hc_count) *
                                                       static_cast<std::size_t>(dim);
                    kernels_nc::wide_res_init(emb_t.data, st_ptr, cur, dim, s);
                }

                for (int b = 0; b < n_blocks; ++b) {
                    if (req.cancel.is_requested()) {
                        out.cancelled = true;
                        out.processed_tokens = done;
                        return out;
                    }
                    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(b)];
                    const bool pre_moe_shortcut =
                        (lw.ffn == FfnKind::moe && arch.shortcut_moe_pos1);

                    for (int ci = 0; ci < num_chunks; ++ci) {
                        const int c_off = ci * chunk_cap;
                        const int cur = std::min(chunk_cap, pass_toks - c_off);
                        const int pos0 = req.start_pos + done + c_off;
                        const bool sparse = wants_sparse_dsa(pos0 + cur, model_);
                        float* st_ptr =
                            pass_streams + static_cast<std::size_t>(c_off) *
                                               static_cast<std::size_t>(model_.hc_count) *
                                               static_cast<std::size_t>(dim);
                        __nv_bfloat16* x_pre_ptr =
                            pass_x_moe_pre +
                            static_cast<std::size_t>(c_off) * static_cast<std::size_t>(dim);

                        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                                   state_->prefill_scratch.capacity_bytes(), s);
                        auto x_mixer = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto mixer_out = pc.alloc<__nv_bfloat16>(cur, dim);
                        kernels_nc::wide_res_read_norm(st_ptr, lw.hc_attn.read, lw.attn_norm,
                                                       x_mixer.data, cur, dim, model_.rms_norm_eps,
                                                       s);
                        if (pre_moe_shortcut) {
                            kernels_nc::wide_res_read_norm(st_ptr, lw.hc_moe_read,
                                                           lw.ffn_pre_exp_norm, x_pre_ptr, cur, dim,
                                                           model_.rms_norm_eps, s);
                        }
                        if (lw.mixer == MixerKind::gdp) {
                            run_gdp_block(pc, lw, x_mixer, mixer_out, cur, true, false, nullptr, 1,
                                          slot_id);
                        } else {
                            run_dsa_block(pc, lw, x_mixer, mixer_out, cur, pos0, nullptr, true,
                                          sparse, block_table, max_pages, nullptr, 1, slot_id);
                        }
                        kernels_nc::wide_res_write_mix(st_ptr, lw.hc_attn.mix, lw.hc_attn.write,
                                                       mixer_out.data, nullptr, cur, dim, s);
                    }

                    if (lw.ffn == FfnKind::dense) {
                        for (int ci = 0; ci < num_chunks; ++ci) {
                            const int c_off = ci * chunk_cap;
                            const int cur = std::min(chunk_cap, pass_toks - c_off);
                            float* st_ptr =
                                pass_streams + static_cast<std::size_t>(c_off) *
                                                   static_cast<std::size_t>(model_.hc_count) *
                                                   static_cast<std::size_t>(dim);
                            __nv_bfloat16* xf =
                                pass_x_ffn +
                                static_cast<std::size_t>(c_off) * static_cast<std::size_t>(dim);
                            __nv_bfloat16* fo =
                                pass_ffn_out +
                                static_cast<std::size_t>(c_off) * static_cast<std::size_t>(dim);
                            kernels_nc::wide_res_read_norm(st_ptr, lw.hc_ffn.read, lw.ffn_norm, xf,
                                                           cur, dim, model_.rms_norm_eps, s);
                            nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                                       state_->prefill_scratch.capacity_bytes(), s);
                            nn::Mlp dense_mlp{
                                .fc1 = nn::Linear{lw.dense_ffn.w1, nullptr, &facts(), &paths()},
                                .up = {},
                                .fc2 = nn::Linear{lw.dense_ffn.w2, nullptr, &facts(), &paths()},
                                .act = nn::Activation::squared_relu_tanh,
                                .chunk_rows = 4096,
                                .act_clamp = arch.act_clamp,
                            };
                            dense_mlp.forward(pc, {xf, cur, dim}, {fo, cur, dim});
                            const edit::Visit mlp_edit = edit_plan_.mlp_at(b);
                            const float* steer_f32 =
                                mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
                            kernels_nc::wide_res_write_mix(st_ptr, lw.hc_ffn.mix, lw.hc_ffn.write,
                                                           fo, nullptr, cur, dim, s, steer_f32);
                        }
                    } else if (lw.ffn == FfnKind::moe) {
                        kernels_nc::wide_res_read_norm(pass_streams, lw.hc_ffn.read, lw.ffn_norm,
                                                       pass_x_ffn, pass_toks, dim,
                                                       model_.rms_norm_eps, s);
                        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                                   state_->prefill_scratch.capacity_bytes(), s);
                        nn::Tensor<const __nv_bfloat16> x_shared{pass_x_ffn, pass_toks, dim};
                        nn::Tensor<const __nv_bfloat16> x_routed{
                            pre_moe_shortcut ? pass_x_moe_pre : pass_x_ffn, pass_toks, dim};
                        run_latent_moe_exec(pc, lw.moe, x_shared, x_routed,
                                            {pass_ffn_out, pass_toks, dim},
                                            {pass_routed_out, pass_toks, dim}, pass_toks, true);
                        const edit::Visit mlp_edit = edit_plan_.mlp_at(b);
                        const float* steer_f32 =
                            mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
                        kernels_nc::wide_res_write_mix(pass_streams, lw.hc_ffn.mix, lw.hc_ffn.write,
                                                       pass_ffn_out, pass_routed_out, pass_toks,
                                                       dim, s, steer_f32);
                    }
                }

                for (int ci = 0; ci < num_chunks; ++ci) {
                    const int c_off = ci * chunk_cap;
                    const int cur = std::min(chunk_cap, pass_toks - c_off);
                    const int pos0 = req.start_pos + done + c_off;
                    const bool is_last = (done + c_off + cur == n_tok);
                    float* st_ptr =
                        pass_streams + static_cast<std::size_t>(c_off) *
                                           static_cast<std::size_t>(model_.hc_count) *
                                           static_cast<std::size_t>(dim);
                    kernels_nc::wide_res_read_norm(st_ptr, weights_->hc_head_read,
                                                   weights_->output_norm, chunk_y_dev, cur, dim,
                                                   model_.rms_norm_eps, s);
                    if (is_last && req.wants_logits) {
                        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                                   state_->prefill_scratch.capacity_bytes(), s);
                        nn::Tensor<const __nv_bfloat16> last_row{
                            chunk_y_dev +
                                static_cast<std::size_t>(cur - 1) * static_cast<std::size_t>(dim),
                            1, dim};
                        nn::Tensor<float> lout{slot_logits_dst, 1, model_.vocab_size};
                        nn::LmHead{weights_->lm_head, &facts(), &paths()}.forward(pc, last_row,
                                                                                  lout);
                        if (arch.softmax_tanh_gating > 0.0f) {
                            kernels_nc::apply_logit_softcap_f32(
                                lout.data, lout.numel(), arch.softmax_tanh_gating, s);
                        }
                    }
                    const auto chunk_host = req.tokens.subspan(
                        static_cast<std::size_t>(done + c_off), static_cast<std::size_t>(cur));
                    finish_chunk_taps(chunk_host, pos0, is_last, chunk_y_dev);
                }

                done += pass_toks;
                state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + done;
                if (slot_id == 0) state_->cur_pos = req.start_pos + done;
            }

            out.processed_tokens = done;
            out.last_logits_dev = req.wants_logits ? slot_logits_dst : nullptr;
            return out;
        }
    }

    int done = 0;
    while (done < n_tok) {
        if (req.cancel.is_requested()) {
            out.cancelled = true;
            out.processed_tokens = done;
            return out;
        }
        const int cur = std::min(chunk_cap, n_tok - done);
        const int pos0 = req.start_pos + done;
        const bool is_last = (done + cur == n_tok);

        const std::span<const int32_t> chunk_host =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(cur));
        const __nv_bfloat16* emb_override = nullptr;

        if (!req.images.empty() || weights_->embed_on_host) {
            nn::Tensor<__nv_bfloat16> emb_t{chunk_emb_dev, cur, model_.hidden};
            embed_chunk(chunk_host, pos0, emb_t);
            emb_override = emb_t.data;
        } else {
            const int32_t* src_toks = chunk_host.data();
            if (cur <= k_max_step_rows && state_->host_batch_tokens_pinned != nullptr) {
                std::copy_n(chunk_host.data(), cur, state_->host_batch_tokens_pinned);
                src_toks = state_->host_batch_tokens_pinned;
            }
            CUDA_CHECK(cudaMemcpyAsync(chunk_tok_dev, src_toks,
                                       static_cast<std::size_t>(cur) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
        }

        StepGraphKey key{};
        key.head_kind = (is_last && req.wants_logits) ? StepHeadKind::prefill_last
                                                      : StepHeadKind::none;
        key.flags =
            (block_table != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
            (wants_sparse_dsa(pos0 + cur, model_) ? static_cast<uint16_t>(k_step_sparse_dsa)
                                                  : uint16_t{0}) |
            (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0});

        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                   state_->prefill_scratch.capacity_bytes(), s);
        const bool spill_decode_chunk =
            weights_->spill_moe != nullptr && !spill_guard.is_staged();
        if (spill_decode_chunk) weights_->spill_moe->begin_window(s);
        emit_step_body(pc, key, cur, pos0, nullptr, chunk_tok_dev, emb_override, nullptr, 1, true,
                       false, block_table, max_pages,
                       (is_last && req.wants_logits) ? slot_logits_dst : nullptr,
                       capture_mtp_h ? chunk_y_dev : nullptr, slot_id);
        if (spill_decode_chunk) {
            weights_->spill_moe->after_graph_launch(s);
            weights_->spill_moe->settle_accepted(cur);
        }

        finish_chunk_taps(chunk_host, pos0, is_last, chunk_y_dev);

        done += cur;
        state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + done;
        if (slot_id == 0) state_->cur_pos = req.start_pos + done;
    }

    out.processed_tokens = done;
    out.last_logits_dev = req.wants_logits ? slot_logits_dst : nullptr;
    return out;
}

}  // namespace seppia::models::nemochonk
