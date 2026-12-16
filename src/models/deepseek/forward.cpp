#include "models/deepseek/forward.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/attn/mla.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"
#include "models/deepseek/engram.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mla.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace seppia::models::deepseek {
namespace {

int count_kv_sources(const Schedule& sched, int num_layers) noexcept {
    int count = 0;
    for (int l = 0; l < num_layers; ++l) {
        if (sched.is_kv_source(l)) ++count;
    }
    return count;
}

int find_engram_stage_index(const Schedule& sched, int layer_id) noexcept {
    for (std::size_t i = 0; i < sched.engram_layer_ids.size(); ++i) {
        if (sched.engram_layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
}

bool edit_active_after_layer(const edit::Plan& plan, int after_layer) noexcept {
    const std::size_t start = static_cast<std::size_t>(std::max(0, after_layer + 1));
    for (std::size_t i = start; i < plan.attn.size(); ++i) {
        if (plan.attn[i].has_steer()) return true;
    }
    for (std::size_t i = start; i < plan.mlp.size(); ++i) {
        if (plan.mlp[i].has_steer()) return true;
    }
    return false;
}

kernels::attn::mla::RopeSpec layer_rope_spec(const ModelConfig& cfg, int layer_id) noexcept {
    kernels::attn::mla::RopeSpec r{};
    r.rotary_dim = cfg.rotary_dim > 0 ? cfg.rotary_dim : k_rope_dim;
    if (layer_id < 2) {
        r.theta = cfg.rope_theta > 0.0f ? cfg.rope_theta : k_rope_theta_local;
        r.scale = 1.0f;
        r.yarn_attn_scale = 1.0f;
        r.yarn_beta_fast = cfg.yarn_beta_fast;
        r.yarn_beta_slow = cfg.yarn_beta_slow;
        r.orig_max_pos = 0;
    } else {
        r.theta = cfg.yarn_rope_theta > 0.0f ? cfg.yarn_rope_theta : k_rope_theta_yarn;
        r.scale = cfg.yarn_factor > 0.0f ? cfg.yarn_factor : k_yarn_factor;
        r.yarn_attn_scale = cfg.yarn_mscale > 0.0f ? cfg.yarn_mscale : k_yarn_mscale;
        r.yarn_beta_fast = cfg.yarn_beta_fast > 0.0f ? cfg.yarn_beta_fast : k_yarn_beta_fast;
        r.yarn_beta_slow = cfg.yarn_beta_slow > 0.0f ? cfg.yarn_beta_slow : k_yarn_beta_slow;
        r.orig_max_pos = cfg.orig_max_pos > 0 ? cfg.orig_max_pos : k_orig_max_pos;
    }
    return r;
}

void launch_side_mhc(nn::Ctx& c, RuntimeState* state, const void* x_bf16, int tokens,
                     const weights::Dense& hc_fn, const float* hc_scale, const float* hc_bias,
                     float* pre_out, float* post_out, float* comb_out,
                     const kernels::norm::mhc::Params& params) {
    if (c.is_measuring()) return;
    if (state != nullptr && state->side_stream.get() != nullptr && state->fork_ev.get() != nullptr &&
        state->join_ev.get() != nullptr) {
        state->fork_ev.record(c.stream);
        CUDA_CHECK(cudaStreamWaitEvent(state->side_stream.get(), state->fork_ev.get(), 0));
        kernels::norm::mhc::compute_mixes(x_bf16, tokens, hc_fn.data, hc_scale, hc_bias, pre_out,
                                          post_out, comb_out, params, state->side_stream.get());
        state->join_ev.record(state->side_stream.get());
    } else {
        kernels::norm::mhc::compute_mixes(x_bf16, tokens, hc_fn.data, hc_scale, hc_bias, pre_out,
                                          post_out, comb_out, params, c.stream);
    }
}

void join_side_mhc(nn::Ctx& c, RuntimeState* state) {
    if (c.is_measuring()) return;
    if (state != nullptr && state->side_stream.get() != nullptr && state->join_ev.get() != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(c.stream, state->join_ev.get(), 0));
    }
}

void accumulate_expert_freq(std::vector<int64_t>* freq_out, const int32_t* host_idx, int tokens,
                            int top_k, int experts, int chunk_offset, int total_prompt) {
    if (freq_out == nullptr) return;
    if (static_cast<int>(freq_out->size()) < experts) {
        freq_out->assign(static_cast<std::size_t>(experts), 0);
    }
    const int recency_cut = std::max(0, total_prompt - 32);
    const int64_t boost = static_cast<int64_t>(std::max(1, total_prompt)) * 6;
    for (int t = 0; t < tokens; ++t) {
        const int64_t w = (total_prompt > 0 && (chunk_offset + t) >= recency_cut) ? (1 + boost) : 1;
        for (int k = 0; k < top_k; ++k) {
            const int32_t eid = host_idx[static_cast<std::size_t>(t) * top_k + k];
            if (eid >= 0 && eid < experts) (*freq_out)[static_cast<std::size_t>(eid)] += w;
        }
    }
}

bool run_layer_moe(nn::Ctx& c, const LoadedWeights& weights, RuntimeState* state,
                   const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                   const uint8_t* image_mask_dev, nn::Tensor<__nv_bfloat16> out,
                   const gpu::Facts& facts, const gpu::Paths& paths,
                   std::vector<int64_t>* expert_freq_out, int chunk_prompt_offset,
                   int total_prompt_tokens) {
    const ModelConfig& cfg = weights.cfg;
    const int tokens = x.rows;
    const int hidden = cfg.hidden;
    auto tmp = c.scope();

    const bool has_shared = lw.shared_gate.data != nullptr && lw.shared_up.data != nullptr &&
                            lw.shared_down.data != nullptr;
    nn::Mlp shared_mlp{};
    if (has_shared) {
        shared_mlp.fc1 = nn::Linear{.w = lw.shared_gate, .facts = &facts, .paths = &paths};
        shared_mlp.up = nn::Linear{.w = lw.shared_up, .facts = &facts, .paths = &paths};
        shared_mlp.fc2 = nn::Linear{.w = lw.shared_down, .facts = &facts, .paths = &paths};
        shared_mlp.act = nn::Activation::swiglu;
    }

    const bool overlap_shared = has_shared && state != nullptr &&
                                state->side_stream.get() != nullptr &&
                                state->shared_fork_ev.get() != nullptr &&
                                state->join_ev.get() != nullptr;

    nn::Tensor<__nv_bfloat16> shared_out{};
    nn::Workspace side_ws{};
    if (has_shared && (overlap_shared || c.is_measuring())) {
        shared_out = c.alloc<__nv_bfloat16>(tokens, hidden);
        nn::Ctx side_m = nn::Ctx::measure();
        shared_mlp.forward(side_m, x, shared_out);
        side_ws = c.alloc_ws(side_m.total_bytes());
        if (overlap_shared && !c.is_measuring()) {
            state->shared_fork_ev.record(c.stream);
            CUDA_CHECK(
                cudaStreamWaitEvent(state->side_stream.get(), state->shared_fork_ev.get(), 0));
            nn::Ctx side_c = nn::Ctx::over(side_ws.data, side_ws.bytes, state->side_stream.get());
            shared_mlp.forward(side_c, x, shared_out);
            state->join_ev.record(state->side_stream.get());
        }
    }

    nn::MoE moe_layer{};
    moe_layer.experts = lw.experts;
    moe_layer.router_w = static_cast<const __nv_bfloat16*>(lw.router_w);
    moe_layer.router_bias = lw.router_bias;
    moe_layer.router_bias_alt = lw.router_bias_vl;
    moe_layer.facts = &facts;
    moe_layer.paths = &paths;
    moe_layer.shape = nn::moe_shape(cfg, false);
    moe_layer.lora = lw.expert_lora.empty() ? nullptr : &lw.expert_lora;
    moe_layer.router_score = cfg.router_score;
    moe_layer.routed_scaling_factor = cfg.routed_scaling_factor;

    const bool enable_pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl;
    const bool use_nvme_tier =
        lw.experts_offloaded && !lw.experts_in_graph_cache && weights.expert_tier != nullptr &&
        lw.expert_tier_index >= 0;

    if (tokens <= kernels::dense::k_max_decode_m && lw.experts.w13 != nullptr) {
        auto logits = c.alloc<float>(tokens, cfg.experts);
        auto idx = c.alloc<int32_t>(tokens, cfg.top_k);
        auto slot_idx = c.alloc<int32_t>(tokens, cfg.top_k);
        auto wts = c.alloc<float>(tokens, cfg.top_k);
        auto out_f32 = c.alloc<float>(tokens, hidden);
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        const int32_t* active_idx = idx.data;
        if (!c.is_measuring()) {
            kernels::blas::bf16_gemm(x.data, hidden, lw.router_w, hidden, logits.data, cfg.experts,
                                     true, tokens, cfg.experts, hidden, blas_ws.data, blas_ws.bytes,
                                     c.stream, paths.prefill_gemm, facts.sms);
            kernels::moe::topk(logits.data, lw.router_bias, tokens, idx.data, wts.data, nullptr,
                               c.stream, moe_layer.shape, cfg.router_score,
                               cfg.routed_scaling_factor, lw.router_bias_vl, image_mask_dev);
            if (lw.experts_in_graph_cache && lw.moe_cache.active()) {
                kernels::moe::cache::remap(lw.moe_cache, idx.data, tokens * cfg.top_k,
                                           slot_idx.data, c.stream, enable_pdl);
                kernels::moe::cache::fill(lw.moe_cache, facts.sms, c.stream, enable_pdl);
                active_idx = slot_idx.data;
            } else if (use_nvme_tier && state != nullptr) {
                const std::size_t n_sel = static_cast<std::size_t>(tokens) * cfg.top_k;
                int32_t* h_idx = state->host_top_idx_buf(n_sel);
                int32_t* h_slot = state->host_slot_idx_buf(n_sel);
                CUDA_CHECK(cudaMemcpyAsync(h_idx, idx.data, n_sel * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, c.stream));
                cuda::sync_download(c.stream);
                accumulate_expert_freq(expert_freq_out, h_idx, tokens, cfg.top_k, cfg.experts,
                                       chunk_prompt_offset, total_prompt_tokens);
                weights.expert_tier->resolve_and_fetch_nvme(
                    static_cast<std::size_t>(lw.expert_tier_index),
                    std::span<const int32_t>(h_idx, n_sel), std::span<int32_t>(h_slot, n_sel),
                    c.stream);
                CUDA_CHECK(cudaMemcpyAsync(slot_idx.data, h_slot, n_sel * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, c.stream));
                active_idx = slot_idx.data;
            }
        }
        moe_layer.decode(c, x, active_idx, wts.data, nullptr, nullptr, out_f32.data);
        if (!c.is_measuring()) {
            kernels::norm::f32_to_bf16(out_f32.data, out.data,
                                       static_cast<std::size_t>(tokens) * hidden, c.stream);
        }
    } else if (lw.experts.w13 != nullptr && use_nvme_tier && (state != nullptr || c.is_measuring())) {
        auto logits = c.alloc<float>(tokens, cfg.experts);
        auto idx = c.alloc<int32_t>(tokens, cfg.top_k);
        auto wts = c.alloc<float>(tokens, cfg.top_k);
        auto act = c.alloc<__nv_bfloat16>(tokens * cfg.top_k, cfg.inter_size);
        auto down_buf = c.alloc<__nv_bfloat16>(tokens * cfg.top_k, hidden);
        auto route_ws_raw = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, moe_layer.shape));
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (!c.is_measuring()) {
            kernels::blas::bf16_gemm(x.data, hidden, lw.router_w, hidden, logits.data, cfg.experts,
                                     true, tokens, cfg.experts, hidden, blas_ws.data, blas_ws.bytes,
                                     c.stream, paths.prefill_gemm, facts.sms);
            kernels::moe::topk(logits.data, lw.router_bias, tokens, idx.data, wts.data, nullptr,
                               c.stream, moe_layer.shape, cfg.router_score,
                               cfg.routed_scaling_factor, lw.router_bias_vl, image_mask_dev);
            const std::size_t n_sel = static_cast<std::size_t>(tokens) * cfg.top_k;
            int32_t* h_idx = state->host_top_idx_buf(n_sel);
            CUDA_CHECK(cudaMemcpyAsync(h_idx, idx.data, n_sel * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, c.stream));
            cuda::sync_download(c.stream);
            accumulate_expert_freq(expert_freq_out, h_idx, tokens, cfg.top_k, cfg.experts,
                                   chunk_prompt_offset, total_prompt_tokens);

            std::vector<int> exp_counts(static_cast<std::size_t>(cfg.experts), 0);
            for (std::size_t i = 0; i < n_sel; ++i) {
                const int32_t e = h_idx[i];
                if (e >= 0 && e < cfg.experts) ++exp_counts[static_cast<std::size_t>(e)];
            }
            std::vector<int> exp_offs(static_cast<std::size_t>(cfg.experts), 0);
            std::vector<int32_t> active_experts;
            active_experts.reserve(static_cast<std::size_t>(cfg.experts));
            int cursor = 0;
            for (int e = 0; e < cfg.experts; ++e) {
                exp_offs[static_cast<std::size_t>(e)] = cursor;
                const int cnt = exp_counts[static_cast<std::size_t>(e)];
                if (cnt > 0) {
                    active_experts.push_back(e);
                    cursor += cnt;
                }
            }
            std::vector<int> exp_write = exp_offs;
            std::vector<int32_t> h_pair_tok(n_sel, 0);
            std::vector<int32_t> h_pair_dst(n_sel, 0);
            for (int t = 0; t < tokens; ++t) {
                for (int k = 0; k < cfg.top_k; ++k) {
                    const std::size_t p = static_cast<std::size_t>(t) * cfg.top_k + k;
                    const int32_t e = h_idx[p];
                    if (e < 0 || e >= cfg.experts) continue;
                    const int pos = exp_write[static_cast<std::size_t>(e)]++;
                    h_pair_tok[static_cast<std::size_t>(pos)] = t;
                    h_pair_dst[static_cast<std::size_t>(pos)] = static_cast<int32_t>(p);
                }
            }

            kernels::moe::Workspace rws{route_ws_raw.data, route_ws_raw.bytes, nullptr, 0};
            kernels::moe::RouteWork work = kernels::moe::bind_route_work(rws, tokens, moe_layer.shape);
            CUDA_CHECK(cudaMemcpyAsync(work.pair_token, h_pair_tok.data(),
                                       n_sel * sizeof(int32_t), cudaMemcpyHostToDevice, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(work.pair_dst, h_pair_dst.data(),
                                       n_sel * sizeof(int32_t), cudaMemcpyHostToDevice, c.stream));

            const std::size_t tier_idx = static_cast<std::size_t>(lw.expert_tier_index);
            const int avail_slots = std::max(
                1, weights.expert_tier->live_slots(tier_idx) +
                       weights.expert_tier->fetch_scratch_slots(tier_idx));
            const int tr = work.tile_rows > 0 ? work.tile_rows : kernels::moe::tile_rows(tokens);
            const kernels::moe::LaunchPolicy pol = nn::moe_policy(facts, paths);
            const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
            auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
            auto* down_u16 = reinterpret_cast<std::uint16_t*>(down_buf.data);

            std::vector<int32_t> wave_slots(static_cast<std::size_t>(avail_slots), 0);
            std::vector<kernels::moe::TileDesc> wave_tiles;
            for (std::size_t w0 = 0; w0 < active_experts.size();
                 w0 += static_cast<std::size_t>(avail_slots)) {
                const std::size_t wn =
                    std::min(static_cast<std::size_t>(avail_slots), active_experts.size() - w0);
                weights.expert_tier->resolve_and_fetch_nvme(
                    tier_idx, std::span<const int32_t>(active_experts.data() + w0, wn),
                    std::span<int32_t>(wave_slots.data(), wn), c.stream);
                wave_tiles.clear();
                for (std::size_t j = 0; j < wn; ++j) {
                    const int32_t e = active_experts[w0 + j];
                    const int32_t slot = wave_slots[j];
                    const int cnt = exp_counts[static_cast<std::size_t>(e)];
                    const int off0 = exp_offs[static_cast<std::size_t>(e)];
                    for (int o = 0; o < cnt; o += tr) {
                        wave_tiles.push_back(kernels::moe::TileDesc{
                            slot, off0 + o, std::min(tr, cnt - o), 0});
                    }
                }
                if (wave_tiles.empty()) continue;
                const int32_t n_tiles = static_cast<int32_t>(wave_tiles.size());
                SEPPIA_CHECK(n_tiles <= work.max_tiles,
                             "deepseek::run_layer_moe: wave tiles exceed RouteWork capacity");
                CUDA_CHECK(cudaMemcpyAsync(work.tiles, wave_tiles.data(),
                                           wave_tiles.size() * sizeof(kernels::moe::TileDesc),
                                           cudaMemcpyHostToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(work.tiles_n, &n_tiles, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, c.stream));
                kernels::moe::wgemm_gate_up(lw.experts, x_u16, tokens, work, act_u16, pol,
                                            c.stream);
                kernels::moe::wgemm_down(lw.experts, act_u16, tokens, work, down_u16, pol,
                                         c.stream);
            }
            kernels::moe::combine(down_u16, wts.data, tokens,
                                  reinterpret_cast<std::uint16_t*>(out.data), c.stream,
                                  moe_layer.shape);
        }
    } else if (lw.experts.w13 != nullptr) {
        const kernels::moe::cache::Table* cache_ptr =
            (lw.experts_in_graph_cache && lw.moe_cache.is_backed()) ? &lw.moe_cache : nullptr;
        moe_layer.prefill(c, x, nullptr, out, {}, cache_ptr, cfg.router_score, image_mask_dev);
    } else if (!c.is_measuring()) {
        CUDA_CHECK(cudaMemsetAsync(out.data, 0,
                                   static_cast<std::size_t>(tokens) * hidden * sizeof(__nv_bfloat16),
                                   c.stream));
    }

    if (has_shared) {
        if (overlap_shared) {
            if (!c.is_measuring()) {
                CUDA_CHECK(cudaStreamWaitEvent(c.stream, state->join_ev.get(), 0));
                kernels::norm::add_inplace(out.data, shared_out.data,
                                           static_cast<std::size_t>(tokens) * hidden, c.stream);
            }
            return true;
        }
        shared_mlp.add_to(c, x, out);
    }
    return false;
}

void emit_forward(nn::Ctx& c, const LoadedWeights& weights, RuntimeState* state,
                  const edit::Plan& edit_plan, const gpu::Facts& facts, const gpu::Paths& paths,
                  const ForwardArgs& args) {
    const ModelConfig& cfg = weights.cfg;
    const Schedule& sched = weights.schedule;
    const int tokens = args.tokens;
    if (tokens <= 0) return;

    const int hidden = cfg.hidden;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    const int num_layers = cfg.num_layers;
    const int start_layer = std::max(0, args.start_layer);
    const int end_layer = (args.end_layer >= 0) ? std::min(num_layers, args.end_layer) : num_layers;
    const int idx_topk = cfg.indexer_budget > 0 ? cfg.indexer_budget : k_indexer_topk;
    const int last_kv_src =
        sched.kv_source_layer_ids.empty() ? -1 : sched.kv_source_layer_ids.back();

    auto frame = c.scope();

    auto embed_buf = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto x_a = c.alloc<__nv_bfloat16>(tokens * hc_count, hidden);
    auto x_b = c.alloc<__nv_bfloat16>(tokens * hc_count, hidden);
    auto pre_a = c.alloc<float>(tokens, hc_count);
    auto pre_b = c.alloc<float>(tokens, hc_count);
    auto post_mix = c.alloc<float>(tokens, hc_count);
    auto comb_mix = c.alloc<float>(tokens, hc_count * hc_count);
    auto sub_in = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto norm_in = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto sub_out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tap_tmp = c.alloc<__nv_bfloat16>(tokens, hidden);

    const int n_kv_src = count_kv_sources(sched, num_layers);
    std::vector<nn::Tensor<int32_t>> shared_sel(static_cast<std::size_t>(n_kv_src));
    for (int si = 0; si < n_kv_src; ++si) {
        shared_sel[static_cast<std::size_t>(si)] = c.alloc<int32_t>(tokens, idx_topk);
    }

    const std::size_t x_bytes =
        static_cast<std::size_t>(tokens) * hc_count * hidden * sizeof(__nv_bfloat16);
    const std::size_t pre_bytes =
        static_cast<std::size_t>(tokens) * hc_count * sizeof(float);

    if (args.do_embed) {
        if (!c.is_measuring()) {
            if (args.embed_override_dev != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(
                    embed_buf.data, args.embed_override_dev,
                    static_cast<std::size_t>(tokens) * hidden * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            } else {
                nn::Embedding emb{.table = weights.embed};
                emb.forward(c, args.tok_dev, tokens, embed_buf);
            }
            ek::repeat_streams_bf16(embed_buf.data, x_a.data, tokens, hidden, hc_count, c.stream);
            ek::init_pre_mix_f32(pre_a.data, tokens, hc_count, c.stream);
        } else {
            nn::Embedding emb{.table = weights.embed};
            emb.forward(c, nullptr, tokens, embed_buf);
        }
    } else if (!c.is_measuring()) {
        SEPPIA_CHECK(args.carry_x_dev != nullptr && args.carry_pre_dev != nullptr,
                     "deepseek::emit_forward: carry_x_dev and carry_pre_dev required when !do_embed");
        CUDA_CHECK(cudaMemcpyAsync(x_a.data, args.carry_x_dev, x_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
        CUDA_CHECK(cudaMemcpyAsync(pre_a.data, args.carry_pre_dev, pre_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
    }

    const kernels::norm::mhc::Params mhc_params{
        .hidden = hidden,
        .hc_count = hc_count,
        .sinkhorn_iters =
            cfg.hc_sinkhorn_iters > 0 ? cfg.hc_sinkhorn_iters : k_hc_sinkhorn_iters,
        .rms_eps = k_mhc_rms_eps,
        .sinkhorn_eps = cfg.hc_eps > 0.0f ? cfg.hc_eps : k_hc_eps,
    };

    const bool can_skip =
        args.allow_prompt_skip && !args.record_taps && !args.compute_logits &&
        !edit_active_after_layer(edit_plan, k_prompt_skip_layer) &&
        num_layers > k_prompt_skip_layer;

    nn::Tensor<__nv_bfloat16> x_cur = x_a;
    nn::Tensor<__nv_bfloat16> x_nxt = x_b;
    nn::Tensor<float> cur_pre = pre_a;
    nn::Tensor<float> nxt_pre = pre_b;

    const int tap_first_layer = std::max(0, num_layers - 3);
    const int num_taps = num_layers - tap_first_layer;

    for (int l = start_layer; l < end_layer; ++l) {
        const LayerWeights& lw = weights.layers[static_cast<std::size_t>(l)];

        if (lw.has_engram) {
            auto eng_scope = c.scope();
            const int eng_dim = lw.engram_gpu.embed_dim;
            auto eng_emb = c.alloc<__nv_bfloat16>(tokens, eng_dim);
            auto eng_kv = c.alloc<__nv_bfloat16>(tokens, (hc_count + 1) * hidden);
            auto eng_blas = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
            if (!c.is_measuring() && state != nullptr && lw.engram_host.loaded()) {
                const int st_idx = find_engram_stage_index(sched, l);
                if (st_idx >= 0 &&
                    static_cast<std::size_t>(st_idx) < state->engram_stages.size()) {
                    if (args.use_preuploaded_engram) {
                        execute_engram_layer_preuploaded_bf16(
                            lw.engram_host, lw.engram_gpu,
                            state->engram_stages[static_cast<std::size_t>(st_idx)].device_data(),
                            tokens, args.image_mask_dev, x_cur.data, eng_emb.data, eng_kv.data,
                            eng_blas.data, eng_blas.bytes, facts, paths, c.stream);
                    } else if (!args.host_tokens.empty()) {
                        execute_engram_layer_bf16(
                            lw.engram_host, lw.engram_gpu,
                            state->engram_stages[static_cast<std::size_t>(st_idx)], args.host_tokens,
                            args.prev_tokens, args.image_mask_dev, x_cur.data, eng_emb.data,
                            eng_kv.data, eng_blas.data, eng_blas.bytes, facts, paths, c.stream);
                    }
                }
            }
        }

        if (args.record_taps && args.taps_out_dev != nullptr && l >= tap_first_layer &&
            !c.is_measuring()) {
            kernels::norm::mhc::mean_streams(x_cur.data, tokens, hidden, hc_count, tap_tmp.data,
                                             c.stream);
            ek::write_tap_slice_bf16(tap_tmp.data, args.taps_out_dev, tokens, hidden,
                                     l - tap_first_layer, num_taps, c.stream);
        }

        launch_side_mhc(c, state, x_cur.data, tokens, lw.hc_attn_fn, lw.hc_attn_scale,
                        lw.hc_attn_bias, nxt_pre.data, post_mix.data, comb_mix.data, mhc_params);

        if (!c.is_measuring()) {
            kernels::norm::mhc::pre_collapse(x_cur.data, cur_pre.data, tokens, hidden, hc_count,
                                             sub_in.data, c.stream);
            kernels::norm::rms_norm(sub_in.data, lw.input_norm, tokens, hidden, cfg.rms_norm_eps,
                                    norm_in.data, c.stream);
        }

        const int kv_src_layer = sched.kv_source_of(l);
        const int kv_src_idx = kv_src_layer >= 0 ? sched.kv_source_slot(kv_src_layer) : -1;
        const bool is_kv_src = sched.is_kv_source(l);
        const int idx_src_layer = sched.index_source_of(l);
        const bool is_idx_src = (idx_src_layer == l);

        nn::DualLatentAttention attn{};
        attn.wq_a = lw.wq_a;
        attn.wq_b = lw.wq_b;
        attn.wkv_a = lw.wkv_a;
        attn.wo_a = lw.wo_a;
        attn.wo_b = lw.wo_b;
        attn.compress_kv_w = lw.compress_kv;
        attn.compress_gate_w_mat = lw.compress_gate_mat;
        attn.q_norm_w = lw.q_norm;
        attn.kv_norm_w = lw.kv_norm;
        attn.compress_gate_w = lw.compress_gate;
        attn.compress_norm_w = lw.compress_norm;
        attn.attn_sink = lw.attn_sink;
        attn.indexer_wq = lw.indexer_wq;
        attn.indexer_wk = lw.indexer_wk;
        attn.indexer_w_proj = lw.indexer_w_proj;
        attn.indexer_k_norm_w = lw.indexer_k_norm_w;
        attn.indexer_k_norm_b = lw.indexer_k_norm_b;
        attn.facts = &facts;
        attn.paths = &paths;
        attn.rope = layer_rope_spec(cfg, l);
        attn.hidden = hidden;
        attn.q_heads = cfg.q_heads;
        attn.head_dim = cfg.head_dim;
        attn.rope_dim = cfg.rotary_dim > 0 ? cfg.rotary_dim : k_rope_dim;
        attn.q_lora_rank = cfg.q_lora_rank > 0 ? cfg.q_lora_rank : k_q_lora_rank;
        attn.o_lora_rank = cfg.o_lora_rank > 0 ? cfg.o_lora_rank : k_o_lora_rank;
        attn.o_groups = cfg.o_groups > 0 ? cfg.o_groups : k_o_groups;
        attn.window_size = cfg.sliding_window > 0 ? cfg.sliding_window : k_window_tokens;
        attn.indexer_heads =
            cfg.indexer_q_heads > 0 ? cfg.indexer_q_heads : k_indexer_heads;
        attn.indexer_head_dim =
            cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_indexer_head_dim;
        attn.indexer_topk = idx_topk;
        attn.candidate_block_size =
            cfg.candidate_block_size > 0 ? cfg.candidate_block_size : k_candidate_block_size;
        attn.candidate_topk_blocks =
            cfg.candidate_topk_blocks > 0 ? cfg.candidate_topk_blocks : k_candidate_topk_blocks;
        attn.rms_eps = cfg.rms_norm_eps;
        attn.is_kv_source = is_kv_src;
        attn.is_index_source = is_idx_src;

        nn::DualLatentCacheView cache_view{};
        cache_view.window_ring = (c.is_measuring() || state == nullptr)
                                     ? nullptr
                                     : state->window_rings[static_cast<std::size_t>(l)].data();
        cache_view.ring_slots = state != nullptr ? state->ring_slots : k_window_ring_slots;
        cache_view.kv_format =
            state != nullptr ? state->kv_fmt : kernels::attn::mla::LatentKvFormat::fp8_fp4;

        const int32_t* ext_sel = nullptr;
        int32_t* out_sel = nullptr;
        const uint8_t* cand_mask_in = nullptr;
        uint8_t* cand_mask_out = nullptr;
        int cand_mask_stride = 0;

        if (kv_src_idx >= 0) {
            if (!c.is_measuring() && state != nullptr) {
                KvSourceCache& kv_src = state->kv_sources[static_cast<std::size_t>(kv_src_idx)];
                cache_view.compressed_kv = kv_src.compressed_kv.data();
                cache_view.indexer_k = kv_src.indexer_k.data();
                cache_view.compress_state =
                    kv_src.compress_state(cfg.head_dim, args.record_verify_history);
                cache_view.compress_len = kv_src.compress_len;
                cache_view.compress_len_dev =
                    static_cast<const int32_t*>(kv_src.compress_len_dev.data());
                cache_view.post_compress_len_dev =
                    static_cast<const int32_t*>(kv_src.post_compress_len_dev.data());
                cache_view.comp_pos_i64_dev =
                    static_cast<const int64_t*>(kv_src.comp_pos_i64_dev.data());
                cache_view.compress_ratio = kv_src.ratio;
                uint8_t* mask_ptr = args.ext_l20_block_mask_dev != nullptr
                                        ? args.ext_l20_block_mask_dev
                                        : static_cast<uint8_t*>(state->l20_block_mask_dev.data());
                const int mask_stride = args.ext_l20_block_mask_dev != nullptr
                                            ? args.ext_l20_block_mask_stride
                                            : state->l20_block_mask_stride;
                if (mask_ptr != nullptr && mask_stride > 0) {
                    if (is_idx_src && l == last_kv_src) {
                        cand_mask_out = mask_ptr;
                        cand_mask_stride = mask_stride;
                    } else if (is_idx_src && !is_kv_src && last_kv_src >= 0 && l > last_kv_src) {
                        cand_mask_in = mask_ptr;
                        cand_mask_stride = mask_stride;
                    }
                }
            } else {
                cache_view.compress_ratio =
                    (static_cast<std::size_t>(l) < sched.compress_ratios.size())
                        ? sched.compress_ratios[static_cast<std::size_t>(l)]
                        : 2;
                if (args.max_ctx_tokens > 0 && cache_view.compress_ratio > 0) {
                    cache_view.compress_len =
                        (args.max_ctx_tokens + cache_view.compress_ratio - 1) /
                        cache_view.compress_ratio;
                }
            }
            int32_t* sel_slot = args.ext_shared_sel_dev != nullptr
                                    ? args.ext_shared_sel_dev
                                    : shared_sel[static_cast<std::size_t>(kv_src_idx)].data;
            if (is_idx_src) {
                out_sel = sel_slot;
            } else if (idx_src_layer >= 0) {
                ext_sel = sel_slot;
            }
        }

        attn.forward(c, norm_in, args.pos_base, args.pos_dev, cache_view, sub_out, ext_sel, out_sel,
                     args.update_cache, cand_mask_in, cand_mask_out, cand_mask_stride,
                     args.pos_i64_dev);

        if (!c.is_measuring() && state != nullptr && is_kv_src && kv_src_idx >= 0 &&
            args.update_cache) {
            state->kv_sources[static_cast<std::size_t>(kv_src_idx)].compress_len =
                cache_view.compress_len;
        }

        if (!c.is_measuring()) {
            const edit::Visit attn_edit = edit_plan.attn_at(l);
            if (attn_edit.has_steer()) {
                ek::add_steer_bf16(sub_out.data, attn_edit.steer_vec, tokens, hidden, c.stream);
            }
        }

        join_side_mhc(c, state);

        if (can_skip && l == k_prompt_skip_layer) {
            return;
        }

        if (!c.is_measuring()) {
            kernels::norm::mhc::post_expand(sub_out.data, x_cur.data, post_mix.data, comb_mix.data,
                                            tokens, hidden, hc_count, x_nxt.data, c.stream);
        }

        if (args.skip_ffn) {
            std::swap(x_cur, x_nxt);
            std::swap(cur_pre, nxt_pre);
            continue;
        }

        launch_side_mhc(c, state, x_nxt.data, tokens, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_bias,
                        cur_pre.data, post_mix.data, comb_mix.data, mhc_params);

        if (!c.is_measuring()) {
            kernels::norm::mhc::pre_collapse(x_nxt.data, nxt_pre.data, tokens, hidden, hc_count,
                                             sub_in.data, c.stream);
            kernels::norm::rms_norm(sub_in.data, lw.post_attn_norm, tokens, hidden,
                                    cfg.rms_norm_eps, norm_in.data, c.stream);
        }

        const bool joined_side = run_layer_moe(
            c, weights, state, lw, norm_in, args.image_mask_dev, sub_out, facts, paths,
            args.expert_freq_out, args.chunk_prompt_offset, args.total_prompt_tokens);

        if (!c.is_measuring()) {
            const edit::Visit mlp_edit = edit_plan.mlp_at(l);
            if (mlp_edit.has_steer()) {
                ek::add_steer_bf16(sub_out.data, mlp_edit.steer_vec, tokens, hidden, c.stream);
            }
        }

        if (!joined_side) join_side_mhc(c, state);

        if (!c.is_measuring()) {
            kernels::norm::mhc::post_expand(sub_out.data, x_nxt.data, post_mix.data, comb_mix.data,
                                            tokens, hidden, hc_count, x_cur.data, c.stream);
        }
    }

    if (!c.is_measuring() && args.carry_x_dev != nullptr && args.carry_pre_dev != nullptr &&
        !args.do_head) {
        CUDA_CHECK(cudaMemcpyAsync(args.carry_x_dev, x_cur.data, x_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
        CUDA_CHECK(cudaMemcpyAsync(args.carry_pre_dev, cur_pre.data, pre_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
    }

    if (args.do_head) {
        if (!c.is_measuring()) {
            kernels::norm::mhc::pre_collapse(x_cur.data, cur_pre.data, tokens, hidden, hc_count,
                                             sub_in.data, c.stream);
            kernels::norm::rms_norm(sub_in.data, weights.final_norm, tokens, hidden,
                                    cfg.rms_norm_eps, norm_in.data, c.stream);
        }

        if (args.compute_logits && (args.logits_out_dev != nullptr || c.is_measuring())) {
            nn::LmHead head{.w = weights.lm_head, .facts = &facts, .paths = &paths};
            nn::Tensor<float> logits_t{args.logits_out_dev, tokens, cfg.vocab_size};
            head.forward(c, norm_in, logits_t);
        }
    }
}

}  // namespace

void run_layer_kv_warm(nn::Ctx& c, const LoadedWeights& weights, RuntimeState& state, int layer,
                       int tokens, int pos_base, const __nv_bfloat16* carry_x_dev,
                       const float* carry_pre_dev, const gpu::Facts& facts,
                       const gpu::Paths& paths) {
    if (tokens <= 0) return;
    const ModelConfig& cfg = weights.cfg;
    const LayerWeights& lw = weights.layers[static_cast<std::size_t>(layer)];
    const int hidden = cfg.hidden;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    auto scope = c.scope();

    auto sub_in = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto norm_in = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto kv_raw = c.alloc<__nv_bfloat16>(tokens, cfg.head_dim);
    auto kv_normed = c.alloc<__nv_bfloat16>(tokens, cfg.head_dim);

    if (!c.is_measuring()) {
        kernels::norm::mhc::pre_collapse(carry_x_dev, carry_pre_dev, tokens, hidden, hc_count,
                                         sub_in.data, c.stream);
        kernels::norm::rms_norm(sub_in.data, lw.input_norm, tokens, hidden, cfg.rms_norm_eps,
                                norm_in.data, c.stream);
    }
    nn::Linear wkv_op{.w = lw.wkv_a, .facts = &facts, .paths = &paths};
    wkv_op.forward(c, norm_in, kv_raw);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(kv_raw.data, lw.kv_norm, tokens, cfg.head_dim, cfg.rms_norm_eps,
                                kv_normed.data, c.stream);
        void* ring = state.window_rings[static_cast<std::size_t>(layer)].data();
        if (state.kv_fmt == kernels::attn::mla::LatentKvFormat::fp16) {
            kernels::attn::mla::pack_window_fp16(kv_normed.data, tokens, pos_base, state.ring_slots,
                                                 ring, c.stream, nullptr);
        } else {
            kernels::attn::mla::pack_window_fp8(kv_normed.data, tokens, pos_base, state.ring_slots,
                                                ring, c.stream, nullptr);
        }
    }
}

std::size_t measure_scratch_bytes(const LoadedWeights& weights, const gpu::Facts& facts,
                                  const gpu::Paths& paths, int max_chunk_tokens,
                                  int max_ctx_tokens) {
    SEPPIA_CHECK(max_chunk_tokens > 0, "deepseek::measure_scratch_bytes: max_chunk_tokens <= 0");
    edit::Plan empty_edit{};
    auto probe = [&](int t) -> std::size_t {
        nn::Ctx c = nn::Ctx::measure();
        ForwardArgs args{};
        args.tokens = t;
        args.max_ctx_tokens = max_ctx_tokens;
        args.compute_logits = true;
        args.record_taps = true;
        emit_forward(c, weights, nullptr, empty_edit, facts, paths, args);
        return c.total_bytes();
    };
    const std::size_t chunk_peak = probe(max_chunk_tokens);
    const std::size_t dec_max = probe(kernels::dense::k_max_decode_m);
    const std::size_t dec_one = probe(1);
    return std::max({chunk_peak, dec_max, dec_one});
}

void run_forward(nn::Ctx& c, const LoadedWeights& weights, RuntimeState& state,
                 const edit::Plan& edit_plan, const gpu::Facts& facts, const gpu::Paths& paths,
                 const ForwardArgs& args) {
    emit_forward(c, weights, &state, edit_plan, facts, paths, args);
}

}  // namespace seppia::models::deepseek
