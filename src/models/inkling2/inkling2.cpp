#include "models/inkling2/inkling2.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/check.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/inkling2/runtime_internal.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace ctrl = kernels::control;
namespace head = kernels::head;

void append_proj_layout(std::vector<int>& out, bool full, bool single_input) {
    for (int s = 0; s < num_segs(full); ++s) {
        out.push_back(k_seg_begin[static_cast<std::size_t>(s)]);
        out.push_back(k_seg_begin[static_cast<std::size_t>(s + 1)]);
        out.push_back(single_input ? 0 : k_seg_input[static_cast<std::size_t>(s)]);
    }
}

}  // namespace

Inkling2Runtime::Inkling2Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg), edit_(std::move(edit_plan)) {
    if (cfg_.cap_ctx_tokens < 16) {
        throw std::invalid_argument("Inkling2Runtime: cap_ctx_tokens must be at least 16");
    }
    if (cfg_.max_ctx_tokens < 16 || cfg_.max_ctx_tokens > cfg_.cap_ctx_tokens) {
        throw std::invalid_argument("Inkling2Runtime: max_ctx_tokens out of range");
    }
    if (cfg_.model.hidden == 0) cfg_.model = ModelConfig::inkling2_mini();

    stream_ = cuda::OwnedStream::create();
    capture_stream_ = cuda::OwnedStream::create();

    weights_ = load_weights(cfg_.model_path, cfg_.policy, stream_.get(), cfg_.loras);
    resolved_policy_ = weights_->resolved_policy;
    model_hash_ = weights_->model_hash;

    if (!cfg_.vision_disabled && (cfg_.profile.has_vision || cfg_.vision_path.has_value())) {
        if (cfg_.vision_path.has_value()) {
            vision_ = std::make_unique<VisionEncoder>(*cfg_.vision_path, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision,
                                                      stream_.get());
        } else if (has_vision_weights(cfg_.model_path)) {
            vision_ = std::make_unique<VisionEncoder>(cfg_.model_path, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision,
                                                      stream_.get());
        }
    }

    state_ = State::create(cfg_.cap_ctx_tokens, cfg_.profile.precision.kv, stream_.get());

    init_segments();
    const int max_chunk = std::max(1, cfg_.profile.prefill_chunk_tokens);
    const int max_m = cfg_.enable_spec ? 8 : 1;
    const std::size_t prefill_scratch_bytes = measure_prefill_scratch(max_chunk);
    const std::size_t decode_scratch_bytes = measure_decode_scratch(max_m);

    scratch_ = ScratchArena::create(cfg_.facts, cfg_.profile, *state_, cfg_.enable_spec,
                                    prefill_scratch_bytes, decode_scratch_bytes, stream_.get());

    auto mapped = cuda::try_map(sizeof(MappedControlBlock));
    if (!mapped) throw std::runtime_error("Inkling2Runtime: failed to map control block");
    chain_host_ = std::move(*mapped);
    std::memset(chain_host_.data(), 0, sizeof(MappedControlBlock));

    chain_done_[0] = cuda::Event::create();
    chain_done_[1] = cuda::Event::create();

    width_enabled_ = {true, cfg_.enable_spec, cfg_.enable_spec, cfg_.enable_spec, cfg_.enable_spec};
    step_has_history_ = {false, true, true, true, true};
    if (cfg_.enable_spec) {
        verify_widths_.assign(k_verify_widths.begin(), k_verify_widths.end());
    }

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(cfg_.use_cuda_graphs, "disabled by config", false);
    const bool l2_on = paths.l2_hints == gpu::L2HintMode::evict_first;
    ps.l2_hints.hit(l2_on, l2_on ? std::string{} : gpu::l2_hints_off_reason(cfg_.facts), false);
    ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo,
                            "heuristic cuBLASLt", false);
    ps.sliding_l2_split.hit(false, "whole chunk", false);
    ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a, "bf16 dequant MMA", false);

    cuda::sync_setup(stream_.get());
}

Inkling2Runtime::~Inkling2Runtime() {
    cuda::drain_teardown(stream_.get());
    cuda::drain_teardown(capture_stream_.get());
    verify_switch_graph_.reset();
    greedy_step1_graph_.reset();
    topk_step1_graphs_.clear();
    dflash_tree_.graphs.clear();
    for (cuda::Graph& g : step_graphs_) g.reset();
    tree_spec_.reset_graphs();
    if (scratch_ != nullptr) scratch_->greedy_accept_graph.reset();
    pruned_unembed_.reset();
    scratch_.reset();
    state_.reset();
    vision_.reset();
    weights_.reset();
}

bool Inkling2Runtime::has_width(int m) const noexcept {
    const int slot = width_slot(m);
    return slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)];
}

draft::SharedWeights Inkling2Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->embed;
        sw.embed_norm_dev = weights_->embed_norm;
        sw.unembed = weights_->unembed;
        sw.valid_vocab_size = k_vocab_unpadded;
    }
    return sw;
}

kernels::head::pruned::Handle Inkling2Runtime::pruned_unembed() const noexcept {
    return kernels::head::pruned::Handle{
        pruned_unembed_.index,
        pruned_unembed_.ws,
        pruned_unembed_.unpadded_weights,
        pruned_unembed_.ready,
    };
}

void Inkling2Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    if (state_ != nullptr && state_->max_ctx_tokens > 0) {
        finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    }
}

bool Inkling2Runtime::can_use_pruned_unembed() const noexcept {
    return cfg_.use_pruned_unembed && weights_ != nullptr && weights_->unembed.data != nullptr &&
           weights_->unembed.row_map == nullptr &&
           weights_->unembed.cols == head::pruned::k_hidden &&
           (weights_->unembed.format == weights::DenseFormat::int8 ||
            weights_->unembed.format == weights::DenseFormat::fp8 ||
            weights_->unembed.format == weights::DenseFormat::bf16);
}

std::size_t Inkling2Runtime::finalize_reserve_bytes() const noexcept {
    if (!can_use_pruned_unembed() || pruned_unembed_.ready) return 0;
    return head::pruned::reserve_bytes(std::min(weights_->unembed.rows, k_vocab_unpadded), k_hidden);
}

void Inkling2Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    SEPPIA_CHECK(fitted_ctx_tokens >= 16 && fitted_ctx_tokens <= cfg_.cap_ctx_tokens,
                 "Inkling2Runtime::finalize_ctx_and_graphs: fitted_ctx_tokens out of range");
    cfg_.max_ctx_tokens = fitted_ctx_tokens;
    if (pruned_unembed_.ready && fitted_ctx_tokens > state_->max_ctx_tokens) {
        pruned_unembed_.reset();
    }
    state_->map_ctx(fitted_ctx_tokens, stream_.get());
    scratch_->reset_counters(stream_.get());
    state_->reset(stream_.get());

    if (can_use_pruned_unembed() && !pruned_unembed_.ready) {
        const int rows = std::min(weights_->unembed.rows, k_vocab_unpadded);
        const std::size_t idx_bytes = head::pruned::index_bytes(rows, k_hidden).total_bytes;
        const std::size_t ws_bytes = head::pruned::workspace_bytes(head::pruned::k_max_rows, rows);
        constexpr std::size_t k_pruned_headroom_bytes = std::size_t{128} << 20;
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (idx_bytes > 0 && ws_bytes > 0 &&
            free_bytes >= idx_bytes + ws_bytes + k_pruned_headroom_bytes) {
            pruned_unembed_.index_buf = cuda::DeviceBuffer(idx_bytes);
            pruned_unembed_.ws_buf = cuda::DeviceBuffer(ws_bytes);
            pruned_unembed_.index = head::pruned::bind_index(
                pruned_unembed_.index_buf.data(), idx_bytes, rows, k_hidden, cfg_.facts.sms,
                head::pruned::default_mma_mode(cfg_.facts.cc_major));
            pruned_unembed_.ws = head::pruned::Workspace{pruned_unembed_.ws_buf.data(), ws_bytes};
            pruned_unembed_.unpadded_weights = weights_->unembed;
            pruned_unembed_.unpadded_weights.rows = rows;
            head::pruned::build(pruned_unembed_.unpadded_weights, pruned_unembed_.index,
                                stream_.get());
            pruned_unembed_.ready = true;
        } else {
            perf::state().note("pruned_unembed_oom",
                               "inkling2: insufficient free VRAM for pruned unembed index");
        }
    }

    verify_switch_graph_.reset();
    has_verify_switch_ = false;
    greedy_step1_graph_.reset();
    topk_step1_graphs_.clear();
    dflash_tree_.graphs.clear();
    dflash_tree_.warmed = false;
    scratch_->greedy_accept_graph.reset();
    scratch_->has_greedy_accept_graph = false;
    tree_spec_.reset_graphs();
    for (cuda::Graph& g : step_graphs_) g.reset();

    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());

    if (!cfg_.use_cuda_graphs) {
        perf::state().decode_graph.hit(false, "disabled by config", false);
        if (cfg_.enable_spec) perf::state().spec_graph.hit(false, "disabled by config", false);
        cuda::sync_setup(stream_.get());
        return;
    }

    const std::array<int32_t, 8> zero_toks{};
    for (int slot = 0; slot < static_cast<int>(k_decode_widths.size()); ++slot) {
        const auto su = static_cast<std::size_t>(slot);
        if (!width_enabled_[su]) continue;
        const int m = k_decode_widths[su];
        const bool hist = step_has_history_[su];
        const DecodeOut& out = scratch_->out(m);

        ctrl::set_step_inputs(zero_toks.data(), m, 0, scratch_->token_dev, scratch_->pos_dev,
                              stream_.get());
        for (int warm = 0; warm < 2; ++warm) {
            run_decode(m, scratch_->pos_dev, hist, record_taps, stream_.get());
        }
        if (pruned_unembed_.ready) {
            head::pruned::argmax(out.xf, m, pruned_unembed_.unpadded_weights, pruned_unembed_.index,
                                 scratch_->sampled_dev, pruned_unembed_.ws, stream_.get());
        }
        if (slot == 0 && (pruned_unembed_.ready ||
                          (weights_->unembed.format == weights::DenseFormat::bf16 &&
                           kernels::dense::supports_gemv_topk(weights_->unembed, 1, 1)))) {
            nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, stream_.get());
            int32_t* dummy_ids = nullptr;
            float* dummy_vals = nullptr;
            emit_topk_head1(c, 1, pruned_unembed_.ready, dummy_ids, dummy_vals);
        }
        cuda::sync_setup(stream_.get());

        step_graphs_[su].capture(stream_.get(), [&] {
            run_decode(m, scratch_->pos_dev, hist, record_taps, stream_.get());
        });
        step_graphs_[su].instantiate(stream_.get());

        if (slot == 0 && pruned_unembed_.ready) {
            greedy_step1_graph_.capture(stream_.get(), [&] {
                run_decode(1, scratch_->pos_dev, hist, record_taps, stream_.get(), nullptr, nullptr,
                           false);
                head::pruned::argmax(out.xf, 1, pruned_unembed_.unpadded_weights,
                                     pruned_unembed_.index, scratch_->sampled_dev,
                                     pruned_unembed_.ws, stream_.get());
            });
            greedy_step1_graph_.instantiate(stream_.get());
        }

        state_->reset(stream_.get());
        scratch_->reset_counters(stream_.get());
        cuda::sync_setup(stream_.get());
    }
    perf::state().decode_graph.hit(true);

    if (cfg_.enable_spec) {
#if CUDART_VERSION >= 12080
        const bool coop_blocks =
            (cfg_.profile.precision.paths.gates_router == gpu::GatesRouterPath::coop_grid);
        const bool has_cond = cfg_.facts.has_graph_conditionals;
        const bool has_draft = (drafter_ != nullptr);
        if (has_cond && !coop_blocks && has_draft) {
            const draft::Proposal fixed_prop = drafter_->proposal_buffers();
            if (fixed_prop.tokens_dev != nullptr && fixed_prop.max_tokens >= 1) {
                SEPPIA_CHECK(!verify_widths_.empty(), "inkling2: empty verify_widths");
                const ctrl::Widths widths = pack_verify_widths(verify_widths_);
                const int max_d = std::min(fixed_prop.max_tokens, ctrl::k_max_draft_tokens);
                auto* mapped_dev = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
                verify_switch_graph_ = cuda::Graph::capture_switch(
                    capture_stream_.get(), stream_.get(), widths.n,
                    [&](Stream s, cuda::Graph::ConditionalHandle h) {
                        ctrl::verify_select(fixed_prop.confidences_dev, fixed_prop.tokens_dev,
                                            fixed_prop.count_dev, max_d, k_default_spec_threshold,
                                            widths, scratch_->token_dev,
                                            &mapped_dev->selected_width,
                                            static_cast<ctrl::ConditionalHandle>(h), s);
                    },
                    [&](Stream s, int branch_idx) {
                        const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                        ctrl::verify_save(state_->control_ptrs(), scratch_->backup,
                                          scratch_->pos_dev, 0, m, s);
                        run_decode(m, scratch_->pos_dev, true, record_taps, s, nullptr, nullptr,
                                   false);
                    });
                has_verify_switch_ = true;
                perf::state().spec_graph.hit(true);

                if (drafter_->supports_device_overlap() && has_width(2) && has_width(4) &&
                    has_width(8) && tree_spec_.record_host.data() != nullptr) {
                    const auto* tprop = static_cast<const kernels::draft::TreeProposal*>(
                        drafter_->native_tree_proposal_dev());
                    if (tprop != nullptr) {
                        for (int wm : {4, 8}) {
                            ctrl::set_step_inputs(zero_toks.data(), wm, 0, scratch_->token_dev,
                                                  scratch_->pos_dev, stream_.get());
                            run_decode(wm, scratch_->pos_dev, true, record_taps, stream_.get(),
                                       tprop->mask, tprop->pos_delta);
                        }
                        state_->reset(stream_.get());
                        scratch_->reset_counters(stream_.get());
                        cuda::sync_setup(stream_.get());

                        tree_spec_.verify_graph = cuda::Graph::capture_switch(
                            capture_stream_.get(), stream_.get(), 5,
                            [&](Stream s, cuda::Graph::ConditionalHandle h) {
                                kernels::draft::tree_verify_select(
                                    tprop, scratch_->token_dev, &mapped_dev->selected_width,
                                    tree_spec_.branch_dev(), static_cast<uint64_t>(h), s);
                            },
                            [&](Stream s, int br) {
                                const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                                const bool tree = (br >= 3);
                                ctrl::verify_save(state_->control_ptrs(), scratch_->backup,
                                                  scratch_->pos_dev, 0, bm, s);
                                run_decode(bm, scratch_->pos_dev, true, record_taps, s,
                                           tree ? tprop->mask : nullptr,
                                           tree ? tprop->pos_delta : nullptr, false);
                            });
                        tree_spec_.verify_ready = true;
                        tree_spec_.bound_prop = tprop;
                    }
                }
            } else {
                perf::state().spec_graph.hit(false, "drafter has no fixed proposal buffer", false);
            }
        } else {
            const char* reason = !has_cond    ? "requires CUDA 12.8 graph conditionals"
                                 : coop_blocks ? "coop_grid incompatible with SWITCH"
                                               : "drafter not bound";
            perf::state().spec_graph.hit(false, reason, false);
        }
#else
        perf::state().spec_graph.hit(false, "built without CUDA 12.8 headers", false);
#endif
    }

    state_->reset(stream_.get());
    scratch_->reset_counters(stream_.get());
    cuda::sync_setup(stream_.get());
}

void Inkling2Runtime::reset_state() {
    state_->reset(stream_.get());
    scratch_->reset_counters(stream_.get());
}

void Inkling2Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(has_width(m), "Inkling2Runtime::set_inputs: width not enabled");
    ctrl::set_step_inputs(tokens.data(), m, position, scratch_->token_dev, scratch_->pos_dev,
                          stream_.get());
}

std::size_t Inkling2Runtime::checkpoint_bytes() const noexcept {
    if (state_ == nullptr) return 0;
    return state_->checkpoint_bytes() + static_cast<std::size_t>(k_logits_stride) * sizeof(float);
}

std::size_t Inkling2Runtime::full_rows_bytes(int tokens) const noexcept {
    if (state_ == nullptr || tokens < 0 || tokens > state_->max_ctx_tokens) return 0;
    return kv::total_bytes(state_->kv_format, tokens);
}

void Inkling2Runtime::save_device_checkpoint() {
    state_->save_checkpoint(scratch_->checkpoint_ptr, stream_.get());
}

void Inkling2Runtime::restore_device_checkpoint() {
    state_->restore_checkpoint(scratch_->checkpoint_ptr, stream_.get());
}

std::vector<ConstDeviceSpan> Inkling2Runtime::park_read_spans(int tokens) const {
    SEPPIA_CHECK(scratch_->checkpoint_logits_dev != nullptr,
                 "Inkling2Runtime::park_read_spans: null checkpoint_logits_dev");
    std::vector<ConstDeviceSpan> spans = state_->park_read_spans(scratch_->checkpoint_ptr, tokens);
    spans.emplace_back(scratch_->checkpoint_logits_dev,
                       static_cast<std::size_t>(k_logits_stride) * sizeof(float), 0, 1);
    return spans;
}

std::vector<DeviceSpan> Inkling2Runtime::park_write_spans(int tokens) {
    SEPPIA_CHECK(scratch_->checkpoint_logits_dev != nullptr,
                 "Inkling2Runtime::park_write_spans: null checkpoint_logits_dev");
    std::vector<DeviceSpan> spans = state_->park_write_spans(scratch_->checkpoint_ptr, tokens);
    spans.emplace_back(scratch_->checkpoint_logits_dev,
                       static_cast<std::size_t>(k_logits_stride) * sizeof(float), 0, 1);
    return spans;
}

const float* Inkling2Runtime::checkpoint_logits_dev() const noexcept {
    return scratch_ != nullptr ? scratch_->checkpoint_logits_dev : nullptr;
}

void Inkling2Runtime::copy_logits_to_host(const float* logits_dev,
                                          std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr, "inkling2::copy_logits_to_host: null logits_dev");
    SEPPIA_CHECK(out_host.size() >= static_cast<std::size_t>(k_vocab_unpadded),
                 "inkling2::copy_logits_to_host: output buffer too small");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(k_vocab_unpadded) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

void Inkling2Runtime::init_segments() {
    std::vector<int> segs;
    const std::size_t off0 = segs.size();
    append_proj_layout(segs, false, true);
    const std::size_t off1 = segs.size();
    append_proj_layout(segs, false, false);
    const std::size_t off2 = segs.size();
    append_proj_layout(segs, true, false);

    segments_buf_ = cuda::DeviceBuffer(segs.size() * sizeof(int));
    segments_buf_.copy_from_host_async(segs.data(), segs.size() * sizeof(int), stream_.get());
    cuda::sync_setup(stream_.get());

    const auto* base = static_cast<const int*>(segments_buf_.data());
    seg_sliding_single_ = base + off0;
    seg_sliding_multi_ = base + off1;
    seg_full_ = base + off2;

    tree_spec_.dev_buf = cuda::DeviceBuffer(64);
    if (auto mapped = cuda::try_map(sizeof(kernels::draft::TreeAcceptRecord))) {
        tree_spec_.record_host = std::move(*mapped);
        std::memset(tree_spec_.record_host.data(), 0, sizeof(kernels::draft::TreeAcceptRecord));
    }
}

void Inkling2Runtime::sample_one_row(const float* logits_dev, const head::SamplingParams& params,
                                     head::SamplerRng& rng, int32_t* out_dev, Stream s) {
    nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
    nn::Sampler sampler{params};
    head::Workspace hws{};
    hws.counters = scratch_->head_counters;
    hws.counter_bytes = scratch_->head_counter_bytes;
    if (params.temperature <= 0.0f) {
        sampler.argmax(c, {logits_dev, 1, k_vocab_unpadded}, out_dev, k_logits_stride, hws);
    } else {
        sampler.sample(c, {logits_dev, 1, k_vocab_unpadded}, rng, out_dev, k_logits_stride, hws);
    }
}

void Inkling2Runtime::argmax_logits(const float* logits_dev, int rows, int32_t* out_dev, Stream s) {
    nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
    nn::Sampler sampler{};
    head::Workspace hws{};
    hws.counters = scratch_->head_counters;
    hws.counter_bytes = scratch_->head_counter_bytes;
    sampler.argmax(c, {logits_dev, rows, k_vocab_unpadded}, out_dev, k_logits_stride, hws);
}

int32_t Inkling2Runtime::sample_host_token(const float* logits_dev, const head::SamplingParams& sp,
                                           head::SamplerRng& rng, MappedControlBlock* host_blk,
                                           MappedControlBlock* dev_blk, cuda::Event& done,
                                           Stream s) {
    sample_one_row(logits_dev, sp, rng, &dev_blk->chain_tokens[0], s);
    done.record(s);
    cuda::sync_download(done);
    return static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
}

void Inkling2Runtime::verify_logits(const float* logits_dev, int m, const draft::Proposal& prop,
                                    const head::SamplingParams& sp, head::SamplerRng& rng,
                                    const int32_t* forced_target_dev,
                                    head::AcceptResult* out_dev, Stream s) {
    nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
    nn::Sampler sampler{sp};
    head::Workspace hws{};
    hws.counters = scratch_->head_counters;
    hws.counter_bytes = scratch_->head_counter_bytes;
    head::VerifyScratch vsc{};
    vsc.forced_target_dev = forced_target_dev;
    sampler.verify(c, {logits_dev, m, k_vocab_unpadded}, prop, rng, out_dev, k_logits_stride, vsc,
                   hws);
}

std::unique_ptr<ModelRuntime> open(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Inkling2Runtime>(cfg, std::move(edit_plan));
}

void register_family() { register_factory(ArchFamily::inkling2, &open); }

}  // namespace seppia::models::inkling2
