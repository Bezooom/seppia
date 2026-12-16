#include "models/inkling2/runtime_internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace attn = kernels::attn;
namespace ctrl = kernels::control;
namespace dense = kernels::dense;
namespace head = kernels::head;

constexpr float k_logit_softcap = 30.0f;
constexpr std::size_t k_wide_align_bytes = 256;
constexpr std::size_t k_wide_headroom_bytes = std::size_t{64} << 20;

int pick_host_width(int draft_count, int rem_ctx, std::span<const int> verify_widths) noexcept {
    if (draft_count <= 0 || rem_ctx < 2 || verify_widths.empty()) return 1;
    const int want = std::min(draft_count + 1, rem_ctx);
    int chosen = 1;
    for (int w : verify_widths) {
        if (w > rem_ctx) break;
        chosen = w;
        if (w >= want) return w;
    }
    return chosen;
}

ctrl::VerifyRecord unpack_verify_record(const MappedControlBlock* host_blk,
                                        std::span<int32_t> round_tokens) noexcept {
    ctrl::VerifyRecord rec{};
    std::memcpy(&rec, &host_blk->verify_record, sizeof(rec));
    for (int i = 0; i < rec.accepted; ++i) {
        round_tokens[static_cast<std::size_t>(i)] = rec.drafts[i];
    }
    round_tokens[static_cast<std::size_t>(rec.accepted)] = rec.next;
    return rec;
}

int32_t read_chain_token(const MappedControlBlock* host_blk, cuda::Event& done, Stream s) {
    done.record(s);
    cuda::sync_download(done);
    return static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
}

const int32_t* stage_verified_tokens(MappedControlBlock* host_blk, MappedControlBlock* dev_blk,
                                     bool is_wide, std::span<const int32_t> tokens,
                                     int count) noexcept {
    if (is_wide || count <= 0 || count > 8) return nullptr;
    for (int i = 0; i < count; ++i) {
        host_blk->verified_tokens[i] = tokens[static_cast<std::size_t>(i)];
    }
    return dev_blk->verified_tokens;
}

void layout_dflash_tree(Bump& b, DFlashTreeRuntime& dt) {
    constexpr auto k_nodes = static_cast<std::size_t>(kernels::k_max_tree_nodes);
    dt.argmax_dev = b.alloc<int32_t>(k_nodes);
    dt.topk_ids_dev = b.alloc<int32_t>(k_nodes * head::pruned::k_max_top_k);
    dt.topk_vals_dev = b.alloc<float>(k_nodes * head::pruned::k_max_top_k);
    dt.out_dev = b.alloc<DFlashTreeOut>(1);
}

void layout_wide_buffers(Bump& b, int max_t, std::size_t scratch_bytes, bool is_sealed,
                         WideVerifyRuntime& w) {
    const auto mt = static_cast<std::size_t>(max_t);
    w.hist_k_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_visits) * mt * k_kv_dim);
    w.hist_v_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_visits) * mt * k_kv_dim);
    w.hist_attn_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_visits) * mt * k_hidden);
    w.hist_mlp_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_visits) * mt * k_hidden);
    w.ring_k_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_sliding_visits) * mt * k_kv_dim);
    w.ring_v_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_sliding_visits) * mt * k_kv_dim);
    if (is_sealed) {
        w.full_k_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_full_visits) * mt * k_kv_dim);
        w.full_v_base = b.alloc<uint16_t>(static_cast<std::size_t>(k_full_visits) * mt * k_kv_dim);
        const std::size_t win_elems =
            static_cast<std::size_t>(k_full_visits) * k_kv_heads * kv::k_seal_ring_tokens *
            k_head_dim;
        w.seal_win_k_base = b.alloc<uint16_t>(win_elems);
        w.seal_win_v_base = b.alloc<uint16_t>(win_elems);
    } else {
        w.full_k_base = nullptr;
        w.full_v_base = nullptr;
        w.seal_win_k_base = nullptr;
        w.seal_win_v_base = nullptr;
    }
    w.xf_dev = b.alloc<uint16_t>(mt * k_hidden);
    w.taps_dev = b.alloc<uint16_t>(mt * k_num_taps * k_hidden);
    w.argmax_dev = b.alloc<int32_t>(mt);
    w.topk_ids_dev = b.alloc<int32_t>(static_cast<std::size_t>(8) * head::pruned::k_max_top_k);
    w.topk_vals_dev = b.alloc<float>(static_cast<std::size_t>(8) * head::pruned::k_max_top_k);
    w.block_ptr_pool_dev = b.alloc<const float*>(count_block_ptrs_per_set());
    w.scratch_base = b.alloc<std::byte>(scratch_bytes);
    w.scratch_bytes = scratch_bytes;
}

void compact_tree_taps(uint16_t* taps_dev, std::span<const uint8_t> path, int path_len, Stream s) {
    if (taps_dev == nullptr || path_len <= 1) return;
    const std::size_t row_elems = static_cast<std::size_t>(k_num_taps) * k_hidden;
    const std::size_t row_bytes = row_elems * sizeof(uint16_t);
    for (int k = 1; k < path_len; ++k) {
        const int src = static_cast<int>(path[static_cast<std::size_t>(k)]);
        if (src != k) {
            CUDA_CHECK(cudaMemcpyAsync(taps_dev + static_cast<std::size_t>(k) * row_elems,
                                       taps_dev + static_cast<std::size_t>(src) * row_elems,
                                       row_bytes, cudaMemcpyDeviceToDevice, s));
        }
    }
}

}  // namespace

void Inkling2Runtime::emit_greedy_verify_branch(Stream cs, int m,
                                                const draft::Proposal& branch_prop,
                                                int32_t* argmax_dst, bool is_forced,
                                                MappedControlBlock* dev_blk) {
    const DecodeOut& out = scratch_->out(m);
    if (pruned_unembed_.ready && !is_forced) {
        head::pruned::argmax(out.xf, m, pruned_unembed_.weights, pruned_unembed_.index,
                             argmax_dst, pruned_unembed_.ws, cs);
        head::verify_accept_greedy(argmax_dst, m, branch_prop, scratch_->accept_result_dev, cs);
    } else {
        if (!is_forced) {
            dense::head(out.xf, m, weights_->unembed, out.logits, cfg_.facts,
                        cfg_.profile.precision.paths, cs);
        }
        const head::SamplingParams greedy_sp{0.0f, 0, 1.0f, 0.0f};
        head::SamplerRng dummy_rng{};
        verify_logits(out.logits, m, branch_prop, greedy_sp, dummy_rng,
                      is_forced ? dev_blk->forced_window : nullptr, scratch_->accept_result_dev,
                      cs);
    }
    const float* hist[4]{};
    hist_ptrs_for(out, hist);
    ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, scratch_->pos_dev, 0,
                          &scratch_->accept_result_dev->accepted, 0, m, cs);
}

void Inkling2Runtime::prepare_spec_graphs(bool use_greedy_switch, bool use_tree_spec,
                                          bool use_device_overlap, bool forced,
                                          const ctrl::Widths& widths,
                                          const draft::Proposal& fixed_prop,
                                          draft::Drafter& drafter, MappedControlBlock* dev_blk,
                                          Stream s) {
#if CUDART_VERSION >= 12080
    if (use_greedy_switch &&
        (!scratch_->has_greedy_accept_graph || scratch_->greedy_accept_forced != forced)) {
        scratch_->greedy_accept_graph.reset();
        scratch_->greedy_accept_graph = cuda::Graph::capture_switch(
            capture_stream_.get(), s, widths.n,
            [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                ctrl::width_select(&dev_blk->selected_width, widths,
                                   static_cast<ctrl::ConditionalHandle>(h), cs);
            },
            [&](Stream cs, int branch_idx) {
                const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                emit_greedy_verify_branch(cs, m, fixed_prop, scratch_->sampled_dev, forced,
                                          dev_blk);
                ctrl::verify_publish(&dev_blk->selected_width,
                                     &scratch_->accept_result_dev->accepted,
                                     &scratch_->accept_result_dev->next, scratch_->token_dev,
                                     &dev_blk->verify_record, cs);
            });
        scratch_->greedy_accept_forced = forced;
        scratch_->has_greedy_accept_graph = true;
    }

    if (use_tree_spec && !tree_spec_.accept_ready) {
        const auto* tprop =
            static_cast<const kernels::draft::TreeProposal*>(drafter.native_tree_proposal_dev());
        tree_spec_.accept_graph = cuda::Graph::capture_switch(
            capture_stream_.get(), s, 5,
            [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                kernels::draft::tree_branch_select(tree_spec_.branch_dev(),
                                                   static_cast<uint64_t>(h), cs);
            },
            [&](Stream cs, int br) {
                const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                const DecodeOut& out = scratch_->out(bm);
                if (br < 3) {
                    draft::Proposal tree_lin_prop = fixed_prop;
                    tree_lin_prop.tokens_dev = tprop->tokens + 1;
                    emit_greedy_verify_branch(cs, bm, tree_lin_prop, tree_spec_.argmax_dev(), false,
                                              dev_blk);
                    kernels::draft::tree_publish_linear(
                        &dev_blk->selected_width, &scratch_->accept_result_dev->accepted,
                        &scratch_->accept_result_dev->next, scratch_->token_dev,
                        static_cast<kernels::draft::TreeAcceptRecord*>(tree_spec_.record_dev_ptr()),
                        cs);
                } else {
                    if (pruned_unembed_.ready) {
                        head::pruned::argmax(out.xf, bm, pruned_unembed_.weights,
                                             pruned_unembed_.index, tree_spec_.argmax_dev(),
                                             pruned_unembed_.ws, cs);
                    } else {
                        dense::head(out.xf, bm, weights_->unembed, out.logits, cfg_.facts,
                                    cfg_.profile.precision.paths, cs);
                        argmax_logits(out.logits, bm, tree_spec_.argmax_dev(), cs);
                    }
                    kernels::draft::tree_greedy_accept(
                        tprop, bm, tree_spec_.argmax_dev(), drafter.has_taps() ? out.taps : nullptr,
                        &scratch_->accept_result_dev->accepted, &scratch_->accept_result_dev->next,
                        static_cast<kernels::draft::TreeAcceptRecord*>(tree_spec_.record_dev_ptr()),
                        cs);
                }
            });
        tree_spec_.accept_ready = true;
    }
#else
    (void)use_greedy_switch;
    (void)use_tree_spec;
    (void)forced;
    (void)fixed_prop;
    (void)s;
#endif

    if (use_device_overlap) {
        draft::RoundBinding rb{};
        rb.num_widths = widths.n;
        for (int i = 0; i < widths.n; ++i) {
            rb.widths[i] = widths.w[i];
            rb.taps_bf16[i] = scratch_->out(widths.w[i]).taps;
        }
        rb.width_dev = &dev_blk->selected_width;
        rb.accepted_dev = &scratch_->accept_result_dev->accepted;
        rb.next_greedy_dev = &scratch_->accept_result_dev->next;
        rb.next_sampled_dev = &scratch_->accept_result_dev->next;
        if (!drafter.has_round_binding(rb)) {
            drafter.bind_round(rb, capture_stream_.get());
        }
    }
}

void Inkling2Runtime::ensure_dflash_tree(Stream s) {
    if (dflash_tree_.ready) return;
    Bump b = Bump::measure();
    DFlashTreeRuntime probe{};
    layout_dflash_tree(b, probe);
    const std::size_t dev_bytes = b.used_bytes(k_wide_align_bytes);
    dflash_tree_.dev_buf = cuda::DeviceBuffer(dev_bytes);
    CUDA_CHECK(cudaMemsetAsync(dflash_tree_.dev_buf.data(), 0, dev_bytes, s));

    Bump bd = Bump::over(dflash_tree_.dev_buf.data(), dev_bytes);
    layout_dflash_tree(bd, dflash_tree_);

    const std::size_t host_bytes = math::align_up(sizeof(DFlashTreeOut), k_wide_align_bytes);
    auto pin = cuda::try_pin(host_bytes);
    if (!pin) {
        perf::state().note("unpinned_host", "inkling2: dflash2 tree host staging fell back to pageable");
    }
    dflash_tree_.host_pinned = static_cast<bool>(pin);
    dflash_tree_.host_buf = pin ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bytes);
    std::memset(dflash_tree_.host_buf.data(), 0, host_bytes);
    dflash_tree_.out_host = reinterpret_cast<DFlashTreeOut*>(dflash_tree_.host_buf.data());
    dflash_tree_.fork_event = cuda::Event::create(cudaEventDisableTiming);
    dflash_tree_.join_event = cuda::Event::create(cudaEventDisableTiming);
    dflash_tree_.ready = true;
}

void Inkling2Runtime::verify_dflash_tree_round(const kernels::TreeSpec* tree_spec_dev,
                                               bool is_greedy, bool record_taps,
                                               const head::SamplingParams& sp,
                                               head::SamplerRng& rng, Stream s, int& acc_out,
                                               std::span<int32_t> round_tokens,
                                               std::array<uint8_t, 8>& round_path) {
    ensure_dflash_tree(s);
    constexpr int k_m = kernels::k_max_tree_nodes;
    const DecodeOut& out8 = scratch_->out(k_m);
    const bool use_pruned = pruned_unembed_.ready;
    const bool copy_in_graph = is_greedy && dflash_tree_.host_pinned;

    auto emit = [&] {
        dense::widen_ids(tree_spec_dev->tokens, k_m, scratch_->token_dev,
                         k_image_placeholder_token_id, s);
        ctrl::verify_save(state_->control_ptrs(), scratch_->backup, scratch_->pos_dev, 0, k_m, s);
        run_decode(k_m, scratch_->pos_dev, true, record_taps, s, tree_spec_dev->attn_mask,
                   tree_spec_dev->depth, !use_pruned);
        if (is_greedy) {
            if (use_pruned) {
                head::pruned::argmax(out8.xf, k_m, pruned_unembed_.weights,
                                     pruned_unembed_.index, dflash_tree_.argmax_dev,
                                     pruned_unembed_.ws, s);
            } else {
                argmax_logits(out8.logits, k_m, dflash_tree_.argmax_dev, s);
            }
            head::verify_accept_tree_greedy(dflash_tree_.argmax_dev, tree_spec_dev,
                                            &dflash_tree_.out_dev->accept,
                                            &dflash_tree_.out_dev->commit,
                                            dflash_tree_.out_dev->emitted, s);
            if (copy_in_graph) {
                CUDA_CHECK(cudaMemcpyAsync(dflash_tree_.out_host, dflash_tree_.out_dev,
                                           sizeof(DFlashTreeOut), cudaMemcpyDeviceToHost, s));
            }
        } else {
            head::pruned::topk(out8.xf, k_m, sp.top_k, pruned_unembed_.weights,
                               pruned_unembed_.index, dflash_tree_.topk_ids_dev,
                               dflash_tree_.topk_vals_dev, pruned_unembed_.ws, s, nullptr, true);
        }
    };

    const bool warmed_ok = dflash_tree_.warmed && (dflash_tree_.warmed_kv == state_->kv_format);
    if (cfg_.use_cuda_graphs && warmed_ok) {
        const DFlashTreeGraphKey key{
            .tree_spec_dev = tree_spec_dev,
            .pruned_ws = use_pruned ? pruned_unembed_.ws.scratch : nullptr,
            .top_k = is_greedy ? 0 : sp.top_k,
            .max_ctx_tokens = state_->max_ctx_tokens,
            .kv_format = state_->kv_format,
            .is_greedy = is_greedy,
            .record_taps = record_taps,
        };
        const model::GraphCaptureResult res =
            model::capture_or_replay(dflash_tree_.graphs, key, s, emit);
        model::record_graph_result(perf::state().spec_graph, res,
                                   "dflash2 tree graph capture failed");
        if (res.status == model::GraphReplay::fallback) {
            perf::state().note("dflash_tree_graph_fallback",
                               res.error ? res.error : "dflash2 tree graph capture failed");
            emit();
        }
    } else {
        emit();
        dflash_tree_.warmed = true;
        dflash_tree_.warmed_kv = state_->kv_format;
    }

    if (!is_greedy) {
        head::SamplingParams sp_topk = sp;
        sp_topk.softcap = k_logit_softcap;
        head::verify_accept_tree_topk(dflash_tree_.topk_ids_dev, dflash_tree_.topk_vals_dev,
                                      sp.top_k, tree_spec_dev, sp_topk, rng.seed, rng.counter,
                                      &dflash_tree_.out_dev->accept, &dflash_tree_.out_dev->commit,
                                      dflash_tree_.out_dev->emitted, s);
    }

    if (!copy_in_graph) {
        CUDA_CHECK(cudaMemcpyAsync(dflash_tree_.out_host, dflash_tree_.out_dev,
                                   sizeof(DFlashTreeOut), cudaMemcpyDeviceToHost, s));
    }
    cuda::sync_download(s);

    acc_out = std::clamp(dflash_tree_.out_host->accept.accepted, 0, k_m - 1);
    if (!is_greedy) rng.counter += static_cast<uint64_t>(acc_out + 1);
    const int path_len = std::clamp(dflash_tree_.out_host->commit.count, 1, k_m);
    for (int k = 0; k < path_len; ++k) {
        round_path[static_cast<std::size_t>(k)] =
            static_cast<uint8_t>(dflash_tree_.out_host->commit.path[k]);
    }
    for (int k = 0; k <= acc_out; ++k) {
        round_tokens[static_cast<std::size_t>(k)] = dflash_tree_.out_host->emitted[k];
    }
}

std::size_t Inkling2Runtime::measure_wide_scratch(int max_t) {
    nn::Ctx m = nn::Ctx::measure();
    const std::vector<ChunkImageSpan> empty_imgs;
    uint16_t* taps_ptr = nullptr;
    uint16_t* xf_ptr = nullptr;
    run_chunk_pass(m, max_t, max_t, 1, cfg_.enable_spec, empty_imgs, {}, nullptr, &wide_, taps_ptr,
                   xf_ptr);
    return math::align_up(m.total_bytes(), k_wide_align_bytes);
}

bool Inkling2Runtime::ensure_wide_verify(Stream s) {
    if (wide_.initialized) return wide_.max_tokens > 0;
    wide_.initialized = true;
    wide_.is_sealed = kv::is_sealed(state_->kv_format);

    const int chunk_cap =
        std::min(draft::k_suffix_wide_max_tokens + 1, scratch_->max_prefill_chunk);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    int chosen_t = 0;
    std::size_t chosen_scratch = 0;
    std::size_t chosen_total = 0;
    for (int cand : {128, 64, 32, 16}) {
        if (cand > chunk_cap) continue;
        const std::size_t sc_bytes = measure_wide_scratch(cand);
        Bump b = Bump::measure();
        WideVerifyRuntime probe{};
        layout_wide_buffers(b, cand, sc_bytes, wide_.is_sealed, probe);
        const std::size_t need = b.used_bytes(k_wide_align_bytes);
        if (free_bytes >= need + k_wide_headroom_bytes) {
            chosen_t = cand;
            chosen_scratch = sc_bytes;
            chosen_total = need;
            break;
        }
    }

    if (chosen_t == 0) {
        perf::state().note("wide_verify_oom",
                           "inkling2: insufficient free VRAM for wide suffix verify buffers");
        wide_.max_tokens = 0;
        return false;
    }

    wide_.max_tokens = chosen_t;
    wide_.dev_buf = cuda::DeviceBuffer(chosen_total);
    CUDA_CHECK(cudaMemsetAsync(wide_.dev_buf.data(), 0, chosen_total, s));

    Bump bd = Bump::over(wide_.dev_buf.data(), chosen_total);
    layout_wide_buffers(bd, chosen_t, chosen_scratch, wide_.is_sealed, wide_);
    SEPPIA_CHECK(
        static_cast<std::size_t>(reinterpret_cast<const std::byte*>(wide_.ring_k_base) -
                                 static_cast<const std::byte*>(wide_.dev_buf.data())) >=
            static_cast<std::size_t>(k_window) * k_kv_dim * sizeof(uint16_t),
        "inkling2::ensure_wide_verify: ring_k prefix too small for ring_update");

    const std::size_t max_ptrs = count_block_ptrs_per_set();
    std::vector<const float*> host_ptrs;
    host_ptrs.reserve(max_ptrs);
    {
        nn::Ctx c = nn::Ctx::over(wide_.scratch_base, wide_.scratch_bytes, nullptr);
        const ResidualBlocks rb = alloc_residual_blocks(c, chosen_t);
        fill_block_tables(host_ptrs, wide_.block_ptr_pool_dev, rb, wide_.tables);
    }
    SEPPIA_CHECK(host_ptrs.size() <= max_ptrs,
                 "inkling2::ensure_wide_verify: block pointer pool overflow");
    CUDA_CHECK(cudaMemcpyAsync(wide_.block_ptr_pool_dev, host_ptrs.data(),
                               host_ptrs.size() * sizeof(const float*), cudaMemcpyHostToDevice, s));
    cuda::sync_setup(s);

    const std::size_t host_bytes =
        math::align_up(static_cast<std::size_t>(chosen_t) * sizeof(int32_t), k_wide_align_bytes);
    auto pin = cuda::try_pin(host_bytes);
    if (!pin) {
        perf::state().note("unpinned_host", "inkling2: wide verify host results fell back to pageable");
    }
    wide_.host_buf = pin ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bytes);
    wide_.results_host = reinterpret_cast<int32_t*>(wide_.host_buf.data());
    return true;
}

void Inkling2Runtime::verify_wide_round(std::span<const int32_t> batch_tokens, int pos0,
                                        bool record_taps, bool is_greedy, bool use_pruned_topk,
                                        const head::SamplingParams& sp, head::SamplerRng& rng,
                                        const LogitModifier& modifier, TokenConstraint* constraint,
                                        draft::Drafter& drafter, Stream s, int& acc_out,
                                        int32_t& next_tok_out) {
    const int m = static_cast<int>(batch_tokens.size());
    const int k_draft = m - 1;
    SEPPIA_CHECK(m >= 16 && m <= wide_.max_tokens, "inkling2::verify_wide_round: invalid batch size");

    nn::Ctx c = nn::Ctx::over(wide_.scratch_base, wide_.scratch_bytes, s);
    const std::vector<ChunkImageSpan> empty_imgs;
    uint16_t* taps_ptr = wide_.taps_dev;
    uint16_t* xf_ptr = wide_.xf_dev;
    run_chunk_pass(c, wide_.max_tokens, m, pos0, record_taps, empty_imgs, batch_tokens,
                   &wide_.tables, &wide_, taps_ptr, xf_ptr);

    const bool constrain_active = (constraint != nullptr && constraint->is_active());
    const bool fast_greedy =
        is_greedy && !modifier.is_active() && !constrain_active && pruned_unembed_.ready;
    const bool fast_topk =
        !is_greedy && !modifier.is_active() && !constrain_active && use_pruned_topk;
    const uint64_t rng_start = rng.counter;
    const int c_mark = constrain_active ? constraint->checkpoint() : 0;

    acc_out = 0;
    next_tok_out = 0;

    if (fast_greedy || fast_topk) {
        head::SamplingParams sp_topk = sp;
        sp_topk.softcap = k_logit_softcap;
        for (int off = 0; off < m; off += 8) {
            const int slice_m = std::min(8, m - off);
            const uint16_t* const xf_slice = wide_.xf_dev + static_cast<std::size_t>(off) * k_hidden;
            if (fast_greedy) {
                head::pruned::argmax(xf_slice, slice_m, pruned_unembed_.weights,
                                     pruned_unembed_.index, wide_.argmax_dev + off,
                                     pruned_unembed_.ws, s);
            } else {
                head::pruned::topk(xf_slice, slice_m, sp.top_k, pruned_unembed_.weights,
                                   pruned_unembed_.index, wide_.topk_ids_dev, wide_.topk_vals_dev,
                                   pruned_unembed_.ws, s, nullptr, true);
                head::SamplerRng slice_rng{rng.seed, rng_start + static_cast<uint64_t>(off)};
                head::sample_topk(wide_.topk_ids_dev, wide_.topk_vals_dev, slice_m, sp.top_k,
                                  sp_topk, slice_rng, wide_.argmax_dev + off, s);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(wide_.results_host, wide_.argmax_dev,
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        (void)match_wide_slice(
            std::span<const int32_t>(wide_.results_host, static_cast<std::size_t>(m)), batch_tokens,
            0, acc_out, next_tok_out);
    } else {
        const DecodeOut& out8 = scratch_->out(8);
        const BitmaskBuf bm{scratch_->bitmask_rows_host, scratch_->bitmask_dev,
                            scratch_->bitmask_words, scratch_->bitmask_stride_words};
        head::Workspace hws{};
        hws.counters = scratch_->head_counters;
        hws.counter_bytes = scratch_->head_counter_bytes;
        nn::Sampler sampler{sp};
        bool mismatch = false;
        for (int off = 0; off < m && !mismatch; off += 8) {
            const int slice_m = std::min(8, m - off);
            const uint16_t* const xf_slice = wide_.xf_dev + static_cast<std::size_t>(off) * k_hidden;
            dense::head(xf_slice, slice_m, weights_->unembed, out8.logits, cfg_.facts,
                        cfg_.profile.precision.paths, s);
            const float* slice_logits =
                modifier.apply(out8.logits, out8.logits, nullptr, slice_m, k_logits_stride, s);
            if (constrain_active) {
                const std::span<const int32_t> slice_draft =
                    slice_m > 1 ? batch_tokens.subspan(static_cast<std::size_t>(off + 1),
                                                       static_cast<std::size_t>(slice_m - 1))
                                : std::span<const int32_t>{};
                apply_batch_bitmask(bm, out8.logits, k_vocab_unpadded, k_logits_stride, slice_draft,
                                    constraint, s);
                slice_logits = out8.logits;
            }
            if (is_greedy) {
                argmax_logits(slice_logits, slice_m, wide_.argmax_dev, s);
            } else {
                nn::Ctx hc = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
                head::SamplerRng slice_rng{rng.seed, rng_start + static_cast<uint64_t>(off)};
                for (int j = 0; j < slice_m; ++j) {
                    sampler.sample(
                        hc,
                        {slice_logits + static_cast<std::size_t>(j) * k_logits_stride, 1,
                         k_vocab_unpadded},
                        slice_rng, wide_.argmax_dev + j, k_logits_stride, hws);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(wide_.results_host, wide_.argmax_dev,
                                       static_cast<std::size_t>(slice_m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);

            mismatch = match_wide_slice(
                std::span<const int32_t>(wide_.results_host, static_cast<std::size_t>(slice_m)),
                batch_tokens, off, acc_out, next_tok_out);
            if (!mismatch && constrain_active && off + slice_m < m) {
                for (int j = 0; j < slice_m; ++j) {
                    constraint->accept(batch_tokens[static_cast<std::size_t>(off + j + 1)]);
                }
            }
        }
    }

    if (!is_greedy) rng.counter = rng_start + static_cast<uint64_t>(acc_out + 1);
    if (constrain_active) constraint->rollback_to(c_mark);
    drafter.on_wide_round(k_draft, acc_out);
}

void Inkling2Runtime::commit_wide_state(int pos0, int t_len, int commit_len, Stream s) {
    SEPPIA_CHECK(commit_len >= 1 && commit_len <= t_len,
                 "inkling2::commit_wide_state: commit_len out of range");
    for (int v = 0; v < k_visits; ++v) {
        dense::conv_state_update(state_->conv_k_at(v), wide_.hist_k(v), k_kv_dim, commit_len,
                                 k_kv_dim, s);
        dense::conv_state_update(state_->conv_v_at(v), wide_.hist_v(v), k_kv_dim, commit_len,
                                 k_kv_dim, s);
        dense::conv_state_update(state_->conv_attn_at(v), wide_.hist_attn(v), k_hidden, commit_len,
                                 k_hidden, s);
        dense::conv_state_update(state_->conv_mlp_at(v), wide_.hist_mlp(v), k_hidden, commit_len,
                                 k_hidden, s);
    }

    const std::size_t ring_bias = static_cast<std::size_t>(k_window) * k_kv_dim;
    for (int ri = 0; ri < k_sliding_visits; ++ri) {
        attn::ring_update(wide_.ring_k(ri) - ring_bias, wide_.ring_v(ri) - ring_bias, pos0,
                          commit_len, state_->k_ring_at(ri), state_->v_ring_at(ri),
                          state_->ring_pos_at(ri), s);
    }

    if (wide_.is_sealed && commit_len < t_len) {
        const std::size_t win_bytes =
            static_cast<std::size_t>(k_full_visits) * kv::seal_win_visit_bytes();
        CUDA_CHECK(cudaMemcpyAsync(state_->k_win_full, wide_.seal_win_k_base, win_bytes,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->v_win_full, wide_.seal_win_v_base, win_bytes,
                                   cudaMemcpyDeviceToDevice, s));
        const kv::CacheView kv_view = state_->kv_cache_view();
        for (int fi = 0; fi < k_full_visits; ++fi) {
            attn::pack_kv(kv_view, fi, wide_.full_k(fi), wide_.full_v(fi), commit_len, pos0, s);
        }
    }
}

int Inkling2Runtime::finish_linear_verify(int m, MappedControlBlock* host_blk,
                                          MappedControlBlock* dev_blk,
                                          std::span<int32_t> round_tokens, Stream s) {
    const float* hist[4]{};
    hist_ptrs_for(scratch_->out(m), hist);
    ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, scratch_->pos_dev, 0,
                          &scratch_->accept_result_dev->accepted, 0, m, s);
    ctrl::verify_publish(&dev_blk->selected_width, &scratch_->accept_result_dev->accepted,
                         &scratch_->accept_result_dev->next, scratch_->token_dev,
                         &dev_blk->verify_record, s);
    chain_done_[0].record(s);
    cuda::sync_download(chain_done_[0]);
    return unpack_verify_record(host_blk, round_tokens).accepted;
}

void Inkling2Runtime::verify_constrained_round(
    int32_t anchor, int pos, int rem_ctx, const draft::Proposal& prop,
    const head::SamplingParams& sp, head::SamplerRng& rng, const LogitModifier& modifier,
    TokenConstraint* constraint, MappedControlBlock* host_blk, MappedControlBlock* dev_blk,
    Stream s, int& m_out, int& acc_out, std::span<int32_t> round_tokens) {
    const int max_d =
        std::min({prop.max_tokens, ctrl::k_max_draft_tokens, std::max(0, rem_ctx - 1)});
    const int k_draft =
        download_draft_tokens(prop, max_d, scratch_->bitmask_draft_count_host,
                              scratch_->bitmask_draft_tokens_host, s);

    int k_valid = clip_constrained_draft(
        constraint, std::span<const int32_t>(scratch_->bitmask_draft_tokens_host,
                                             static_cast<std::size_t>(k_draft)));
    const int m = k_valid > 0 ? pick_host_width(k_valid, rem_ctx, verify_widths_) : 1;
    k_valid = std::min(k_valid, m - 1);
    m_out = m;

    std::array<int32_t, ctrl::k_max_draft_tokens + 1> batch_tokens{};
    batch_tokens[0] = anchor;
    for (int i = 0; i < k_valid; ++i) {
        batch_tokens[static_cast<std::size_t>(i + 1)] = scratch_->bitmask_draft_tokens_host[i];
    }
    ctrl::set_step_inputs(batch_tokens.data(), m, pos, scratch_->token_dev, scratch_->pos_dev, s);
    host_blk->selected_width = m;
    if (m > 1) {
        ctrl::verify_save(state_->control_ptrs(), scratch_->backup, scratch_->pos_dev, 0, m, s);
    }
    (void)run_step(m);

    const DecodeOut& out_m = scratch_->out(m);
    (void)modifier.apply(out_m.logits, out_m.logits, m > 1 ? prop.tokens_dev : nullptr, m,
                         k_logits_stride, s);
    const BitmaskBuf bm{scratch_->bitmask_rows_host, scratch_->bitmask_dev, scratch_->bitmask_words,
                        scratch_->bitmask_stride_words};
    apply_batch_bitmask(bm, out_m.logits, k_vocab_unpadded, k_logits_stride,
                        std::span<const int32_t>(scratch_->bitmask_draft_tokens_host,
                                                 static_cast<std::size_t>(k_valid)),
                        constraint, s);

    if (m == 1) {
        round_tokens[0] =
            sample_host_token(out_m.logits, sp, rng, host_blk, dev_blk, chain_done_[0], s);
        acc_out = 0;
        return;
    }

    draft::Proposal clipped = prop;
    clipped.max_tokens = k_valid;
    clipped.host_count = k_valid;
    clipped.count_dev = nullptr;
    verify_logits(out_m.logits, m, clipped, sp, rng, nullptr, scratch_->accept_result_dev, s);
    acc_out = std::clamp(finish_linear_verify(m, host_blk, dev_blk, round_tokens, s), 0, k_valid);
}

void Inkling2Runtime::verify_linear_round(
    int rem_ctx, bool can_switch, bool greedy, bool forced, bool has_modifiers,
    bool use_pruned_topk, int generated_tokens, const Sampling& sampling,
    const ctrl::Widths& widths, const draft::Proposal& prop, const head::SamplingParams& sp,
    const head::SamplingParams& sp_topk, head::SamplerRng& rng, const LogitModifier& modifier,
    MappedControlBlock* host_blk, MappedControlBlock* dev_blk, Stream s, int& m_out, int& acc_out,
    std::span<int32_t> round_tokens) {
    int m = 1;
    bool used_pruned = false;
    bool used_pruned_topk = false;
    int32_t* topk_ids_dev = nullptr;
    float* topk_vals_dev = nullptr;

    auto run_pruned_topk_head = [&](int width) {
        nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
        auto ids = c.alloc<int32_t>(width, sp.top_k);
        auto vals = c.alloc<float>(width, sp.top_k);
        topk_ids_dev = ids.data;
        topk_vals_dev = vals.data;
        head::pruned::topk(scratch_->out(width).xf, width, sp.top_k,
                           pruned_unembed_.weights, pruned_unembed_.index, topk_ids_dev,
                           topk_vals_dev, pruned_unembed_.ws, s, nullptr, true);
        used_pruned_topk = true;
    };

    if (can_switch) {
        verify_switch_graph_.launch(s);
        perf::state().spec_graph.record_replay();
        chain_done_[0].record(s);
        cuda::sync_download(chain_done_[0]);
        m = static_cast<const volatile int32_t&>(host_blk->selected_width);
        if (use_pruned_topk) {
            run_pruned_topk_head(m);
        } else {
            const DecodeOut& out_m = scratch_->out(m);
            dense::head(out_m.xf, m, weights_->unembed, out_m.logits, cfg_.facts,
                        cfg_.profile.precision.paths, s);
        }
    } else {
        if (prop.host_count >= 0) {
            m = pick_host_width(prop.host_count, rem_ctx, verify_widths_);
            if (m > 1 && prop.tokens_dev != nullptr) {
                const int n_d = std::min(m - 1, prop.max_tokens);
                ctrl::verify_select(nullptr, prop.tokens_dev, prop.count_dev, n_d,
                                    k_default_spec_threshold, widths, scratch_->token_dev,
                                    scratch_->verify_width_dev, 0, s);
            }
        } else if (rem_ctx >= 2 && prop.tokens_dev != nullptr && prop.max_tokens >= 1) {
            const int max_d = std::min(prop.max_tokens, ctrl::k_max_draft_tokens);
            ctrl::verify_select(prop.confidences_dev, prop.tokens_dev, prop.count_dev, max_d,
                                k_default_spec_threshold, widths, scratch_->token_dev,
                                &dev_blk->selected_width, 0, s);
            chain_done_[0].record(s);
            cuda::sync_download(chain_done_[0]);
            m = static_cast<const volatile int32_t&>(host_blk->selected_width);
            while (m > rem_ctx) {
                int smaller = 1;
                for (int w : verify_widths_) {
                    if (w < m && w <= rem_ctx) smaller = w;
                }
                m = smaller;
            }
        }

        host_blk->selected_width = m;
        if (m > 1) {
            ctrl::verify_save(state_->control_ptrs(), scratch_->backup, scratch_->pos_dev, 0, m, s);
        }

        const bool want_pruned_greedy =
            greedy && !forced && !has_modifiers && pruned_unembed_.ready;
        const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
        auto run_eager_no_head = [&](int width) {
            const int slot = width_slot(width);
            run_decode(width, scratch_->pos_dev, step_has_history_[static_cast<std::size_t>(slot)],
                       record_taps, s, nullptr, nullptr, false);
        };

        if (want_pruned_greedy && !cfg_.use_cuda_graphs) {
            run_eager_no_head(m);
            head::pruned::argmax(scratch_->out(m).xf, m, pruned_unembed_.weights,
                                 pruned_unembed_.index, scratch_->sampled_dev, pruned_unembed_.ws,
                                 s);
            used_pruned = true;
        } else if (want_pruned_greedy && m == 1) {
            run_greedy_step1();
            used_pruned = true;
        } else if (use_pruned_topk && m == 1) {
            run_topk_step1(sp.top_k, true, sp, rng);
            used_pruned = true;
        } else if (use_pruned_topk && !cfg_.use_cuda_graphs) {
            run_eager_no_head(m);
            run_pruned_topk_head(m);
        } else {
            (void)run_step(m);
        }
    }

    m_out = m;
    const DecodeOut& out_m = scratch_->out(m);
    if (!used_pruned && !used_pruned_topk) {
        (void)modifier.apply(out_m.logits, out_m.logits, m > 1 ? prop.tokens_dev : nullptr, m,
                             k_logits_stride, s);
    }

    if (m == 1) {
        if (forced && static_cast<std::size_t>(generated_tokens) < sampling.forced.size()) {
            round_tokens[0] = sampling.forced[static_cast<std::size_t>(generated_tokens)];
        } else if (used_pruned) {
            CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev,
                                       sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
            round_tokens[0] = read_chain_token(host_blk, chain_done_[0], s);
        } else if (used_pruned_topk) {
            head::sample_topk(topk_ids_dev, topk_vals_dev, 1, sp.top_k, sp_topk, rng,
                              &dev_blk->chain_tokens[0], s);
            round_tokens[0] = read_chain_token(host_blk, chain_done_[0], s);
        } else {
            round_tokens[0] =
                sample_host_token(out_m.logits, sp, rng, host_blk, dev_blk, chain_done_[0], s);
        }
        acc_out = 0;
        return;
    }

    if (used_pruned) {
        head::verify_accept_greedy(scratch_->sampled_dev, m, prop, scratch_->accept_result_dev, s);
    } else if (used_pruned_topk) {
        head::verify_accept_topk(topk_ids_dev, topk_vals_dev, m, sp.top_k, prop, sp_topk, rng,
                                 scratch_->accept_result_dev, s);
    } else {
        verify_logits(out_m.logits, m, prop, sp, rng, forced ? dev_blk->forced_window : nullptr,
                      scratch_->accept_result_dev, s);
    }
    acc_out = finish_linear_verify(m, host_blk, dev_blk, round_tokens, s);
}

void Inkling2Runtime::commit_round_state(int pos, int m, int acc, int commit_len, bool is_wide,
                                         bool round_is_tree, bool round_is_dflash_tree,
                                         bool allow_async_tree, uint16_t* taps_m,
                                         const std::array<uint8_t, 8>& round_path,
                                         bool& tree_commit_pending, Stream s) {
    if (is_wide) {
        commit_wide_state(pos, m, commit_len, s);
        return;
    }
    if (round_is_tree) {
        const float* hist[4]{};
        hist_ptrs_for(scratch_->out(m), hist);
        if (round_is_dflash_tree) {
            compact_tree_taps(taps_m, round_path, commit_len, s);
        }
        if (allow_async_tree && round_is_dflash_tree && capture_stream_.get() != nullptr) {
            dflash_tree_.fork_event.record(s);
            dflash_tree_.fork_event.wait(capture_stream_.get());
            state_->compact_tree(pos, m, round_path.data(), commit_len, scratch_->backup, hist,
                                 capture_stream_.get());
            dflash_tree_.join_event.record(capture_stream_.get());
            tree_commit_pending = true;
            return;
        }
        state_->compact_tree(pos, m, round_path.data(), commit_len, scratch_->backup, hist, s);
        return;
    }
    if (m > 1 && commit_len - 1 < acc) {
        const float* hist[4]{};
        hist_ptrs_for(scratch_->out(m), hist);
        ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, nullptr, pos, nullptr,
                              commit_len, m, s);
    }
}

SpecStats Inkling2Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    SEPPIA_CHECK(first_logits_dev != nullptr, "inkling2::run_spec_decode: null logits");
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    SEPPIA_CHECK(cfg_.enable_spec && !verify_widths_.empty(),
                 "inkling2::run_spec_decode: speculation not enabled");

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }

    const Stream s = stream_.get();
    auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
    auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
    const head::SamplingParams sp = to_sampling_params(sampling);
    head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    LogitModifier modifier;
    modifier.begin(scratch_->penalty_buf, sampling, prompt_ids, s);
    const bool has_modifiers = modifier.is_active();
    auto next_draft_seed = [&]() noexcept {
        return math::splitmix64(rng.seed ^ math::splitmix64(rng.counter++));
    };

    const bool forced = !sampling.forced.empty();
    const bool greedy = (sp.temperature <= 0.0f) || forced;
    const ctrl::Widths widths = pack_verify_widths(verify_widths_);
    const int max_verify_w = verify_widths_.back();
    const int pruned_topk_limit =
        (weights_->unembed.format == weights::DenseFormat::bf16) ? head::pruned::k_max_top_k : 8;
    const bool supports_pruned_topk = !greedy && !forced && !has_modifiers &&
                                      pruned_unembed_.ready && sp.top_k >= 1 &&
                                      sp.top_k <= pruned_topk_limit;
    head::SamplingParams sp_topk = sp;
    sp_topk.softcap = k_logit_softcap;

    TokenConstraint* constraint = sampling.constraint.get();
    int32_t anchor = 0;
    if (forced) {
        chain_done_[0].record(s);
        cuda::sync_download(chain_done_[0]);
        anchor = sampling.forced[0];
    } else {
        const float* modified_first = modifier.apply(first_logits_dev, scratch_->out(1).logits,
                                                     nullptr, 1, k_logits_stride, s);
        const BitmaskBuf bm{scratch_->bitmask_rows_host, scratch_->bitmask_dev,
                            scratch_->bitmask_words, scratch_->bitmask_stride_words};
        const float* masked_first = apply_single_bitmask(bm, modified_first,
                                                         scratch_->out(1).logits, k_vocab_unpadded,
                                                         k_logits_stride, constraint, s);
        anchor = sample_host_token(masked_first, sp, rng, host_blk, dev_blk, chain_done_[0], s);
        if (constraint != nullptr) constraint->accept(anchor);
    }
    modifier.commit(std::span<const int32_t>(&anchor, 1), s);

    ++stats.generated_tokens;
    const bool go_initial = !on_tokens || on_tokens(std::span<const int32_t>(&anchor, 1));
    if (!go_initial || cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (start_pos >= cfg_.max_ctx_tokens) {
        stats.finish = FinishReason::ctx_limit;
        return stats;
    }

    const draft::Proposal fixed_prop = drafter.proposal_buffers();
    const bool use_greedy_switch = has_verify_switch_ && greedy && !has_modifiers &&
                                   (drafter_ == &drafter) && (fixed_prop.tokens_dev != nullptr);
    const bool use_device_overlap =
        use_greedy_switch && !forced && drafter.supports_device_overlap();
    const bool use_tree_spec = use_device_overlap && tree_spec_.verify_ready &&
                               (tree_spec_.bound_prop != nullptr) &&
                               (tree_spec_.bound_prop == drafter.native_tree_proposal_dev()) &&
                               (tree_spec_.record_host.data() != nullptr);

    const bool can_wide_verify = !forced && !modifier.has_penalties() && has_width(8) &&
                                 (scratch_->max_prefill_chunk >= 16);
    const WideVerifyPolicy wide_policy{8, 15, draft::k_suffix_wide_max_tokens, true};

    const bool supports_dflash_tree =
        drafter.supports_tree_mode() && has_width(kernels::k_max_tree_nodes) && !forced &&
        !has_modifiers && (greedy || supports_pruned_topk);
    const float tree_temp = greedy ? 1.25f : 1.60f;
    const TreeModeGuard tree_guard{drafter};
    bool dflash_tree_enabled = false;
    auto sync_tree_mode = [&](int cur_pos, int cur_gen) noexcept {
        const bool constrain_now = (constraint != nullptr && constraint->is_active());
        const int rem_ctx_now = cfg_.max_ctx_tokens - cur_pos;
        const int rem_gen_now = max_new_tokens - cur_gen;
        const bool hybrid_wide_ok =
            (drafter.kind() != draft::Kind::hybrid) ||
            (can_wide_verify && (!wide_.initialized || wide_.max_tokens >= 16) &&
             rem_ctx_now >= 16 && rem_gen_now >= 16);
        const bool want = supports_dflash_tree && !constrain_now &&
                          (rem_ctx_now >= kernels::k_max_tree_nodes) && hybrid_wide_ok;
        if (want == dflash_tree_enabled) return;
        drafter.set_tree_mode(want, want ? tree_temp : 0.0f, 0.95f, 4);
        dflash_tree_enabled = want;
    };

    prepare_spec_graphs(use_greedy_switch, use_tree_spec, use_device_overlap, forced, widths,
                        fixed_prop, drafter, dev_blk, s);

    int pos = start_pos;
    sync_tree_mode(pos, stats.generated_tokens);
    drafter.set_sampling(sp.top_k, sp.top_p);
    draft::Proposal prop = drafter.propose(anchor, pos, sp.temperature, next_draft_seed(), s);
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> wide_batch{};
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> round_tokens{};
    bool tree_commit_pending = false;
    struct PendingTreeCommitGuard {
        DFlashTreeRuntime* rt;
        Stream main_s;
        bool* pending;
        ~PendingTreeCommitGuard() noexcept {
            if (*pending && rt->join_event) {
                const cudaError_t err = cudaStreamWaitEvent(main_s, rt->join_event.get(), 0);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                    char msg[192];
                    std::snprintf(msg, sizeof(msg),
                                  "inkling2: PendingTreeCommitGuard cudaStreamWaitEvent failed: %s",
                                  cudaGetErrorString(err));
                    try {
                        log::warn(msg);
                    } catch (...) {
                    }
                }
            }
            *pending = false;
        }
    } pending_commit_guard{&dflash_tree_, s, &tree_commit_pending};

    for (;;) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int rem_ctx = cfg_.max_ctx_tokens - pos;
        if (rem_ctx <= 0) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        if (hook != nullptr && hook->before_round &&
            !hook->before_round(pos, draft::k_suffix_wide_max_tokens + 1)) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        if (tree_commit_pending) {
            dflash_tree_.join_event.wait(s);
            tree_commit_pending = false;
        }

        const bool constrain_round = (constraint != nullptr && constraint->is_active());

        int wide_k = 0;
        if (can_wide_verify) {
            const int cap_t =
                wide_.initialized
                    ? std::min(wide_.max_tokens, scratch_->max_prefill_chunk)
                    : std::min(draft::k_suffix_wide_max_tokens + 1, scratch_->max_prefill_chunk);
            if (cap_t >= 16) {
                wide_k = wide_policy.plan(
                    drafter,
                    std::span<int32_t>(wide_batch.data() + 1,
                                       static_cast<std::size_t>(draft::k_suffix_wide_max_tokens)),
                    cap_t, rem_ctx, rem_gen, sp.temperature, constrain_round ? constraint : nullptr);
                if (wide_k > 0) {
                    if (ensure_wide_verify(s)) {
                        const int max_d =
                            std::min(wide_.max_tokens, scratch_->max_prefill_chunk) - 1;
                        wide_k = wide_policy.bucket_draft_tokens(std::min(wide_k, max_d));
                    } else {
                        wide_k = 0;
                    }
                }
            }
        }

        const bool is_wide = wide_k > 0;
        const bool is_dflash_tree = !is_wide && !constrain_round && supports_dflash_tree &&
                                    (prop.tree_spec_dev != nullptr) &&
                                    (rem_ctx >= kernels::k_max_tree_nodes);

        int m = 1;
        int acc = 0;
        bool round_is_tree = false;
        bool round_is_dflash_tree = false;
        bool overlap = false;
        std::array<uint8_t, 8> round_path{};

        if (is_wide) {
            m = wide_k + 1;
            wide_batch[0] = anchor;
            int32_t next_tok = 0;
            verify_wide_round(
                std::span<const int32_t>(wide_batch.data(), static_cast<std::size_t>(m)), pos,
                drafter.has_taps(), greedy, supports_pruned_topk, sp, rng, modifier,
                constrain_round ? constraint : nullptr, drafter, s, acc, next_tok);
            for (int i = 0; i < acc; ++i) {
                round_tokens[static_cast<std::size_t>(i)] =
                    wide_batch[static_cast<std::size_t>(i + 1)];
            }
            round_tokens[static_cast<std::size_t>(acc)] = next_tok;
        } else if (is_dflash_tree) {
            const int32_t anchor_in[1] = {anchor};
            ctrl::set_step_inputs(anchor_in, 1, pos, scratch_->token_dev, scratch_->pos_dev, s);
            m = kernels::k_max_tree_nodes;
            verify_dflash_tree_round(static_cast<const kernels::TreeSpec*>(prop.tree_spec_dev),
                                     greedy, drafter.has_taps(), sp, rng, s, acc, round_tokens,
                                     round_path);
            round_is_tree = true;
            round_is_dflash_tree = true;
        } else {
            const int32_t anchor_in[1] = {anchor};
            ctrl::set_step_inputs(anchor_in, 1, pos, scratch_->token_dev, scratch_->pos_dev, s);

            if (forced) {
                for (int i = 0; i < 8; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(stats.generated_tokens + i);
                    host_blk->forced_window[i] =
                        idx < sampling.forced.size() ? sampling.forced[idx] : 0;
                }
            }

            const bool can_switch = !constrain_round && has_verify_switch_ &&
                                    (drafter_ == &drafter) && (rem_ctx >= max_verify_w) &&
                                    (prop.host_count < 0);
            const bool crossing_tree_edge =
                use_device_overlap && !drafter.native_tree_enabled_at(pos) &&
                drafter.native_tree_enabled_at(pos + max_verify_w + draft::Dspark::k_block);
            overlap = (constraint == nullptr) && can_switch && use_greedy_switch &&
                      use_device_overlap && !crossing_tree_edge &&
                      (rem_ctx >= max_verify_w + draft::Dspark::k_block);
            const bool round_tree_active = !constrain_round && use_tree_spec &&
                                           tree_spec_.accept_ready &&
                                           drafter.native_tree_enabled_at(pos);
            const bool use_linear_pruned_topk =
                supports_pruned_topk &&
                (prop.mode != draft::Mode::distribution || prop.sparse_ids_dev != nullptr);

            if (constrain_round) {
                verify_constrained_round(anchor, pos, rem_ctx, prop, sp, rng, modifier, constraint,
                                         host_blk, dev_blk, s, m, acc, round_tokens);
            } else if (can_switch && round_tree_active) {
                tree_spec_.verify_graph.launch(s);
                tree_spec_.accept_graph.launch(s);
                perf::state().spec_graph.record_replay();
                chain_done_[0].record(s);
                if (overlap) prop = drafter.advance_device(pos, s);
                cuda::sync_download(chain_done_[0]);

                kernels::draft::TreeAcceptRecord trec{};
                std::memcpy(&trec, tree_spec_.record_host_ptr(), sizeof(trec));
                m = trec.m;
                acc = trec.accepted;
                round_is_tree = (trec.is_tree != 0);
                for (int k = 0; k < trec.path_len; ++k) {
                    round_path[static_cast<std::size_t>(k)] = trec.path[k];
                }
                for (int k = 0; k <= acc; ++k) {
                    round_tokens[static_cast<std::size_t>(k)] = trec.tokens[k];
                }
            } else if (can_switch && use_greedy_switch) {
                verify_switch_graph_.launch(s);
                scratch_->greedy_accept_graph.launch(s);
                perf::state().spec_graph.record_replay();
                chain_done_[0].record(s);
                if (overlap) prop = drafter.advance_device(pos, s);
                cuda::sync_download(chain_done_[0]);

                const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
                m = rec.m;
                acc = rec.accepted;
            } else {
                verify_linear_round(rem_ctx, can_switch, greedy, forced, has_modifiers,
                                    use_linear_pruned_topk, stats.generated_tokens, sampling,
                                    widths, prop, sp, sp_topk, rng, modifier, host_blk, dev_blk, s,
                                    m, acc, round_tokens);
            }
        }

        const int raw_round_len = acc + 1;
        int round_len = raw_round_len;
        if (constraint != nullptr && !constrain_round) {
            for (int i = 0; i < raw_round_len; ++i) {
                constraint->accept(round_tokens[static_cast<std::size_t>(i)]);
                if (constraint->is_active() && i + 1 < raw_round_len) {
                    round_len = i + 1;
                    break;
                }
            }
        }
        if (round_len < raw_round_len && !greedy && (is_wide || round_is_dflash_tree)) {
            rng.counter -= static_cast<uint64_t>(raw_round_len - round_len);
        }

        const int keep_round_acc = round_len - 1;
        ++stats.rounds;
        stats.accepted_tokens += keep_round_acc;

        int emit_n = 0;
        bool hit_stop = false;
        bool hit_len = false;
        while (emit_n < round_len) {
            const int32_t tok = round_tokens[static_cast<std::size_t>(emit_n)];
            ++emit_n;
            ++stats.generated_tokens;
            if (is_stop_token(tok, stop_ids)) {
                hit_stop = true;
                break;
            }
            if (stats.generated_tokens >= max_new_tokens) {
                hit_len = true;
                break;
            }
        }

        const std::span<const int32_t> emit_span(round_tokens.data(),
                                                 static_cast<std::size_t>(emit_n));
        const bool pre_cancel = cancel.is_requested();
        const bool hit_ctx = (pos + emit_n >= cfg_.max_ctx_tokens);
        const bool pre_terminal = hit_stop || hit_len || pre_cancel || hit_ctx;

        uint16_t* taps_m = drafter.has_taps()
                               ? (is_wide ? wide_.taps_dev : scratch_->out(m).taps)
                               : nullptr;

        if (pre_terminal) {
            const int keep_acc = emit_n - 1;
            commit_round_state(pos, m, acc, keep_acc + 1, is_wide, round_is_tree,
                               round_is_dflash_tree, false, taps_m, round_path, tree_commit_pending,
                               s);
            if (overlap && keep_acc == acc) {
                drafter.finish_overlapped(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(keep_acc)),
                    keep_acc + 1, s);
            } else {
                const int32_t* dev_acc =
                    stage_verified_tokens(host_blk, dev_blk, is_wide, round_tokens, keep_acc);
                drafter.finish_round(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(keep_acc)),
                    dev_acc, taps_m, pos + 1, s);
            }
            state_->length = pos + keep_acc + 1;
            bool hit_cancel = pre_cancel;
            if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
                hit_cancel = true;
            }
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
            break;
        }

        if (constraint != nullptr && constrain_round) {
            for (int i = 0; i < round_len; ++i) {
                constraint->accept(round_tokens[static_cast<std::size_t>(i)]);
            }
        }
        modifier.commit(
            std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)), s);
        commit_round_state(pos, m, acc, round_len, is_wide, round_is_tree, round_is_dflash_tree,
                           !overlap, taps_m, round_path, tree_commit_pending, s);

        const int next_pos = pos + round_len;
        sync_tree_mode(next_pos, stats.generated_tokens);

        if (overlap) {
            drafter.finish_overlapped(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                round_len, s);
        } else {
            const int32_t* dev_ver =
                stage_verified_tokens(host_blk, dev_blk, is_wide, round_tokens, round_len);
            prop = drafter.advance(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                dev_ver, taps_m, pos + 1, sp.temperature, next_draft_seed(), s);
        }

        pos = next_pos;
        state_->length = pos;
        anchor = round_tokens[static_cast<std::size_t>(round_len - 1)];

        if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }

    if (tree_commit_pending && dflash_tree_.join_event) {
        dflash_tree_.join_event.wait(s);
        tree_commit_pending = false;
    }

    return stats;
}

}  // namespace seppia::models::inkling2
