#include "models/common/sampler.h"

#include "core/perf.h"
#include "models/common/logprob_math.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace seppia::models {
namespace {

constexpr std::size_t k_align = 256;

struct BumpCalc {
    std::size_t bytes = 0;

    std::size_t add(std::size_t n, std::size_t align = k_align) noexcept {
        bytes = math::align_up(bytes, align);
        const std::size_t off = bytes;
        bytes += n;
        return off;
    }
};

}  // namespace

void LogitModifier::begin(const PenaltyBuf& buf, const Sampling& sampling,
                          std::span<const int32_t> prompt_ids, Stream stream) {
    buf_ = buf;
    params_ = kernels::head::PenaltyParams{sampling.presence_penalty, sampling.frequency_penalty,
                                           sampling.repeat_penalty};
    has_penalties_ = sampling.has_penalties();
    repeat_last_n_ = sampling.repeat_last_n;
    ring_.clear();
    ring_head_ = 0;
    tokens_host_pos_ = 0;
    num_biases_ = 0;

    if (!sampling.logit_bias.empty()) {
        SEPPIA_CHECK(buf_.bias_ids_host != nullptr && buf_.bias_ids_dev != nullptr &&
                         buf_.bias_vals_host != nullptr && buf_.bias_vals_dev != nullptr,
                     "LogitModifier::begin: penalty bias buffers not bound");
        for (const auto& [id, bias] : sampling.logit_bias) {
            if (num_biases_ >= k_max_logit_bias) break;
            if (id < 0 || id >= buf_.vocab || bias == 0.0f || !std::isfinite(bias)) continue;
            buf_.bias_ids_host[num_biases_] = id;
            buf_.bias_vals_host[num_biases_] = bias;
            ++num_biases_;
        }
        if (num_biases_ > 0) {
            CUDA_CHECK(cudaMemcpyAsync(buf_.bias_ids_dev, buf_.bias_ids_host,
                                       static_cast<std::size_t>(num_biases_) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(buf_.bias_vals_dev, buf_.bias_vals_host,
                                       static_cast<std::size_t>(num_biases_) * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
    }

    if (!has_penalties_) return;
    SEPPIA_CHECK(buf_.counts_dev != nullptr && buf_.tokens_dev != nullptr &&
                     buf_.tokens_host != nullptr && buf_.vocab > 0,
                 "LogitModifier::begin: penalty count buffers not bound");
    CUDA_CHECK(cudaMemsetAsync(
        buf_.counts_dev, 0, static_cast<std::size_t>(buf_.vocab) * sizeof(uint32_t), stream));
    if (repeat_last_n_ > 0) {
        ring_.reserve(static_cast<std::size_t>(repeat_last_n_));
    }
    if (repeat_last_n_ == -1 && !prompt_ids.empty()) {
        std::size_t off = 0;
        while (off < prompt_ids.size()) {
            const std::size_t chunk = std::min<std::size_t>(
                prompt_ids.size() - off, static_cast<std::size_t>(k_penalty_chunk_tokens));
            std::memcpy(buf_.tokens_host, prompt_ids.data() + off, chunk * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(buf_.tokens_dev, buf_.tokens_host, chunk * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev,
                                               static_cast<int>(chunk), 1, buf_.vocab, stream);
            off += chunk;
            cuda::sync_download(stream);
        }
    }
}

const float* LogitModifier::apply(const float* logits_dev, float* dst_logits_dev,
                                  const int32_t* draft_tokens_dev, int rows,
                                  int64_t logits_stride_elems, Stream stream) const {
    if (!is_active() || rows <= 0) return logits_dev;
    if (logits_dev != dst_logits_dev) {
        const std::size_t copy_elems =
            rows == 1 ? static_cast<std::size_t>(buf_.vocab)
                      : static_cast<std::size_t>(rows - 1) *
                                static_cast<std::size_t>(logits_stride_elems) +
                            static_cast<std::size_t>(buf_.vocab);
        CUDA_CHECK(cudaMemcpyAsync(dst_logits_dev, logits_dev, copy_elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    if (has_penalties_) {
        kernels::head::apply_penalties(dst_logits_dev, buf_.counts_dev, draft_tokens_dev, rows,
                                       buf_.vocab, logits_stride_elems, params_, stream);
    }
    if (num_biases_ > 0) {
        kernels::head::apply_logit_bias(dst_logits_dev, buf_.bias_ids_dev, buf_.bias_vals_dev,
                                        num_biases_, rows, buf_.vocab, logits_stride_elems, stream);
    }
    return dst_logits_dev;
}

void LogitModifier::commit(std::span<const int32_t> tokens, Stream stream) {
    if (!has_penalties_ || tokens.empty()) return;
    const int n = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n * 2 <= k_penalty_chunk_tokens, "LogitModifier::commit: batch too large");
    if (tokens_host_pos_ + n * 2 > k_penalty_chunk_tokens) {
        cuda::sync_download(stream);
        tokens_host_pos_ = 0;
    }
    int32_t* dst = buf_.tokens_host + tokens_host_pos_;
    std::memcpy(dst, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
    int evicted = 0;
    if (repeat_last_n_ > 0) {
        const auto cap = static_cast<std::size_t>(repeat_last_n_);
        for (const int32_t tok : tokens) {
            if (ring_.size() < cap) {
                ring_.push_back(tok);
            } else {
                dst[n + evicted] = ring_[ring_head_];
                ++evicted;
                ring_[ring_head_] = tok;
                ring_head_ = (ring_head_ + 1) % cap;
            }
        }
    }
    const int total = n + evicted;
    tokens_host_pos_ += total;
    CUDA_CHECK(cudaMemcpyAsync(buf_.tokens_dev, dst,
                               static_cast<std::size_t>(total) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev, n, 1, buf_.vocab, stream);
    if (evicted > 0) {
        kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev + n, evicted, -1,
                                           buf_.vocab, stream);
    }
}

bool fill_constrained_bitmasks(TokenConstraint* constraint, std::span<const int32_t> draft_tokens,
                               uint32_t* host_dst, int words, int stride_words) {
    if (constraint == nullptr) return false;
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    SEPPIA_CHECK(rows <= 32, "fill_constrained_bitmasks: rows exceed 32");
    struct RollbackGuard {
        TokenConstraint* target;
        int mark;
        ~RollbackGuard() noexcept {
            try {
                target->rollback_to(mark);
            } catch (...) {
            }
        }
    };
    const int mark = constraint->checkpoint();
    const RollbackGuard rollback_guard{constraint, mark};
    bool any_masked = false;
    uint32_t unmasked_bits = 0u;
    for (int r = 0; r < rows; ++r) {
        uint32_t* row_dst = host_dst + static_cast<std::size_t>(r) * stride_words;
        if (constraint->is_active() && constraint->fill_bitmask(row_dst, words)) {
            any_masked = true;
        } else {
            unmasked_bits |= (uint32_t{1} << r);
        }
        if (r < static_cast<int>(draft_tokens.size())) {
            constraint->accept(draft_tokens[static_cast<std::size_t>(r)]);
        }
    }
    if (!any_masked) return false;
    for (int r = 0; r < rows; ++r) {
        if ((unmasked_bits & (uint32_t{1} << r)) != 0u) {
            std::memset(host_dst + static_cast<std::size_t>(r) * stride_words, 0xFF,
                        static_cast<std::size_t>(words) * sizeof(uint32_t));
        }
    }
    return true;
}

const float* apply_single_bitmask(const BitmaskBuf& bm, const float* logits_dev,
                                  float* dst_logits_dev, int vocab, int64_t logits_stride_elems,
                                  TokenConstraint* constraint, Stream stream) {
    if (constraint == nullptr || !constraint->is_active()) return logits_dev;
    if (!constraint->fill_bitmask(bm.host_words, bm.words)) return logits_dev;
    if (logits_dev != dst_logits_dev) {
        CUDA_CHECK(cudaMemcpyAsync(dst_logits_dev, logits_dev,
                                   static_cast<std::size_t>(vocab) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words,
                               static_cast<std::size_t>(bm.words) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(dst_logits_dev, bm.dev_words, 1, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
    return dst_logits_dev;
}

void apply_batch_bitmask(const BitmaskBuf& bm, float* logits_dev, int vocab,
                         int64_t logits_stride_elems, std::span<const int32_t> draft_tokens,
                         TokenConstraint* constraint, Stream stream) {
    if (!fill_constrained_bitmasks(constraint, draft_tokens, bm.host_words, bm.words,
                                   bm.stride_words)) {
        return;
    }
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    const std::size_t bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(bm.stride_words) * sizeof(uint32_t);
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words, bytes, cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(logits_dev, bm.dev_words, rows, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
}

std::size_t Sampler::per_slot_state_bytes(int vocab_size) noexcept {
    if (vocab_size <= 0) return 0;
    const std::size_t counts = math::align_up(static_cast<std::size_t>(vocab_size) * sizeof(uint32_t),
                                              k_align);
    const std::size_t bias = math::align_up(
        static_cast<std::size_t>(k_max_logit_bias) * (sizeof(int32_t) + sizeof(float)), k_align);
    const int bm_words = (vocab_size + 31) / 32;
    const int bm_stride = math::align_up(bm_words, 64);
    const std::size_t bm = math::align_up(static_cast<std::size_t>(bm_stride) * sizeof(uint32_t),
                                          k_align);
    return counts + bias + bm;
}

std::size_t Sampler::per_verify_row_bytes(int vocab_size) noexcept {
    if (vocab_size <= 0) return 0;
    const auto wb = kernels::head::workspace_bytes(1);
    return math::align_up(wb.scratch_bytes + sizeof(int32_t) * 2, k_align);
}

void Sampler::init(int vocab_size, int max_slots, int max_rows, float default_softcap,
                   int pruned_max_m, int pruned_max_k) {
    SEPPIA_CHECK(vocab_size > 0 && max_slots >= 1 && max_slots <= k_max_active_slots &&
                     max_rows >= max_slots && max_rows <= k_max_spec_verify_rows,
                 "models::Sampler::init: invalid dimensions");
    vocab_size_ = vocab_size;
    max_slots_ = max_slots;
    max_rows_ = max_rows;
    default_softcap_ = default_softcap;
    pruned_max_m_ = pruned_max_m;
    pruned_max_k_ = pruned_max_k;
    bitmask_words_ = (vocab_size_ + 31) / 32;
    bitmask_stride_words_ = math::align_up(bitmask_words_, 64);

    const auto head_wb = kernels::head::workspace_bytes(max_rows_);
    BumpCalc dev{};
    const std::size_t off_in = dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotInput));
    const std::size_t off_samp =
        dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotSampling));
    const std::size_t off_mods =
        dev.add(static_cast<std::size_t>(k_max_active_slots) *
                sizeof(kernels::head::SlotModifierDesc));
    const std::size_t off_draft =
        dev.add(static_cast<std::size_t>(k_max_spec_verify_rows) * sizeof(int32_t));
    const std::size_t off_out =
        dev.add(static_cast<std::size_t>(k_max_spec_verify_rows) * sizeof(int32_t));
    const std::size_t off_acc =
        dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t));
    const std::size_t off_err =
        dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotError));
    const std::size_t off_tree_commits =
        dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotTreeCommit));
    const std::size_t off_bm = dev.add(static_cast<std::size_t>(max_slots_) *
                                       static_cast<std::size_t>(bitmask_stride_words_) *
                                       sizeof(uint32_t));
    const std::size_t off_counts =
        dev.add(static_cast<std::size_t>(max_slots_) * static_cast<std::size_t>(vocab_size_) *
                sizeof(uint32_t));
    const std::size_t off_ptok =
        dev.add(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t));
    const std::size_t off_bids =
        dev.add(static_cast<std::size_t>(max_slots_) * k_max_logit_bias * sizeof(int32_t));
    const std::size_t off_bvals =
        dev.add(static_cast<std::size_t>(max_slots_) * k_max_logit_bias * sizeof(float));
    const std::size_t off_single = dev.add(static_cast<std::size_t>(vocab_size_) * sizeof(float));
    const std::size_t off_hws = dev.add(head_wb.scratch_bytes);
    const std::size_t off_hzero = dev.add(head_wb.counter_bytes);

    dev_arena_ = cuda::Arena(dev.bytes);
    auto* dbase = static_cast<std::byte*>(dev_arena_.data());
    dev_slot_inputs_ = reinterpret_cast<SlotInput*>(dbase + off_in);
    dev_slot_sampling_ = reinterpret_cast<SlotSampling*>(dbase + off_samp);
    dev_slot_modifiers_ = reinterpret_cast<kernels::head::SlotModifierDesc*>(dbase + off_mods);
    dev_draft_token_ids_ = reinterpret_cast<int32_t*>(dbase + off_draft);
    dev_sampled_tokens_ = reinterpret_cast<int32_t*>(dbase + off_out);
    dev_slot_accepted_tokens_ = reinterpret_cast<int32_t*>(dbase + off_acc);
    dev_slot_errors_ = reinterpret_cast<SlotError*>(dbase + off_err);
    dev_slot_tree_commits_ =
        reinterpret_cast<kernels::SlotTreeCommit*>(dbase + off_tree_commits);
    dev_bitmasks_ = reinterpret_cast<uint32_t*>(dbase + off_bm);
    dev_penalty_counts_ = reinterpret_cast<uint32_t*>(dbase + off_counts);
    dev_penalty_tokens_ = reinterpret_cast<int32_t*>(dbase + off_ptok);
    dev_bias_ids_ = reinterpret_cast<int32_t*>(dbase + off_bids);
    dev_bias_vals_ = reinterpret_cast<float*>(dbase + off_bvals);
    dev_single_logits_scratch_ = reinterpret_cast<float*>(dbase + off_single);
    head_ws_.scratch = dbase + off_hws;
    head_ws_.scratch_bytes = head_wb.scratch_bytes;
    head_ws_.counters = reinterpret_cast<uint32_t*>(dbase + off_hzero);
    head_ws_.counter_bytes = head_wb.counter_bytes;
    if (head_wb.counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(head_ws_.counters, 0, head_wb.counter_bytes, nullptr));
    }

    BumpCalc host{};
    const std::size_t hoff_in =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotInput));
    const std::size_t hoff_samp =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotSampling));
    const std::size_t hoff_mods =
        host.add(static_cast<std::size_t>(k_max_active_slots) *
                 sizeof(kernels::head::SlotModifierDesc));
    const std::size_t hoff_draft =
        host.add(static_cast<std::size_t>(k_max_spec_verify_rows) * sizeof(int32_t));
    const std::size_t hoff_out =
        host.add(static_cast<std::size_t>(k_max_spec_verify_rows) * sizeof(int32_t));
    const std::size_t hoff_acc =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t));
    const std::size_t hoff_err =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotError));
    const std::size_t hoff_tree_commits =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotTreeCommit));
    const std::size_t hoff_bm = host.add(static_cast<std::size_t>(max_slots_) *
                                         static_cast<std::size_t>(bitmask_stride_words_) *
                                         sizeof(uint32_t));
    const std::size_t hoff_ptok =
        host.add(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t));
    const std::size_t hoff_bids =
        host.add(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t));
    const std::size_t hoff_bvals =
        host.add(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float));

    host_pinned_ = cuda::PinnedHost{};
    host_pageable_.clear();
    auto pinned = cuda::try_pin(host.bytes, cuda::k_default_pin_headroom_bytes, nullptr,
                                "slot_meta_pageable");
    if (pinned.has_value()) {
        host_pinned_ = std::move(*pinned);
        host_base_ = static_cast<std::byte*>(host_pinned_.data());
    } else {
        perf::state().note_engine("slot_meta_pageable",
                                  "pinned staging budget exhausted; using pageable host buffer");
        host_pageable_.resize(host.bytes);
        host_base_ = host_pageable_.data();
    }

    host_slot_inputs_ = reinterpret_cast<SlotInput*>(host_base_ + hoff_in);
    host_slot_sampling_ = reinterpret_cast<SlotSampling*>(host_base_ + hoff_samp);
    host_slot_modifiers_ =
        reinterpret_cast<kernels::head::SlotModifierDesc*>(host_base_ + hoff_mods);
    host_draft_token_ids_ = reinterpret_cast<int32_t*>(host_base_ + hoff_draft);
    host_sampled_tokens_ = reinterpret_cast<int32_t*>(host_base_ + hoff_out);
    host_slot_accepted_tokens_ = reinterpret_cast<int32_t*>(host_base_ + hoff_acc);
    host_slot_errors_ = reinterpret_cast<SlotError*>(host_base_ + hoff_err);
    host_slot_tree_commits_ =
        reinterpret_cast<kernels::SlotTreeCommit*>(host_base_ + hoff_tree_commits);
    host_bitmasks_ = reinterpret_cast<uint32_t*>(host_base_ + hoff_bm);
    host_penalty_tokens_ = reinterpret_cast<int32_t*>(host_base_ + hoff_ptok);
    host_bias_ids_ = reinterpret_cast<int32_t*>(host_base_ + hoff_bids);
    host_bias_vals_ = reinterpret_cast<float*>(host_base_ + hoff_bvals);

    slot_penalties_.assign(static_cast<std::size_t>(max_slots_), SlotPenalty{});
    host_logprobs_.clear();
}

void Sampler::reset_slot(int slot_id, Stream stream) {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    auto& sp = slot_penalties_[static_cast<std::size_t>(slot_id)];
    const bool had_penalties = sp.has_penalties;
    sp = SlotPenalty{};
    if (had_penalties && dev_penalty_counts_ != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(slot_counts_dev(slot_id), 0,
                                   static_cast<std::size_t>(vocab_size_) * sizeof(uint32_t),
                                   stream));
    }
}

void Sampler::copy_slot(int dst_slot, int src_slot, Stream stream) {
    if (dst_slot < 0 || dst_slot >= max_slots_ || src_slot < 0 || src_slot >= max_slots_ ||
        dst_slot == src_slot) {
        return;
    }
    slot_penalties_[static_cast<std::size_t>(dst_slot)] =
        slot_penalties_[static_cast<std::size_t>(src_slot)];
    const auto& dst = slot_penalties_[static_cast<std::size_t>(dst_slot)];
    if (dst.has_penalties) {
        CUDA_CHECK(cudaMemcpyAsync(slot_counts_dev(dst_slot), slot_counts_dev(src_slot),
                                   static_cast<std::size_t>(vocab_size_) * sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    if (dst.num_biases > 0) {
        const std::size_t off_d = static_cast<std::size_t>(dst_slot) * k_max_logit_bias;
        const std::size_t off_s = static_cast<std::size_t>(src_slot) * k_max_logit_bias;
        CUDA_CHECK(cudaMemcpyAsync(dev_bias_ids_ + off_d, dev_bias_ids_ + off_s,
                                   static_cast<std::size_t>(dst.num_biases) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev_bias_vals_ + off_d, dev_bias_vals_ + off_s,
                                   static_cast<std::size_t>(dst.num_biases) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

void Sampler::set_slot_modifiers(int slot_id, const Sampling& sampling,
                                 std::span<const int32_t> history_ids, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_,
                 "models::Sampler::set_slot_modifiers: slot_id out of range");
    auto& sp = slot_penalties_[static_cast<std::size_t>(slot_id)];
    sp = SlotPenalty{};
    sp.params = kernels::head::PenaltyParams{sampling.presence_penalty, sampling.frequency_penalty,
                                             sampling.repeat_penalty};
    sp.has_penalties = sampling.has_penalties();
    sp.repeat_last_n = sampling.repeat_last_n;

    if (!sampling.logit_bias.empty()) {
        for (const auto& [id, bias] : sampling.logit_bias) {
            if (sp.num_biases >= k_max_logit_bias) break;
            if (id < 0 || id >= vocab_size_ || bias == 0.0f || !std::isfinite(bias)) continue;
            host_bias_ids_[sp.num_biases] = id;
            host_bias_vals_[sp.num_biases] = bias;
            ++sp.num_biases;
        }
        if (sp.num_biases > 0) {
            const std::size_t off = static_cast<std::size_t>(slot_id) * k_max_logit_bias;
            CUDA_CHECK(cudaMemcpyAsync(dev_bias_ids_ + off, host_bias_ids_,
                                       static_cast<std::size_t>(sp.num_biases) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dev_bias_vals_ + off, host_bias_vals_,
                                       static_cast<std::size_t>(sp.num_biases) * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
    }

    sp.active = sp.has_penalties || sp.num_biases > 0;
    if (!sp.has_penalties) return;

    CUDA_CHECK(cudaMemsetAsync(slot_counts_dev(slot_id), 0,
                               static_cast<std::size_t>(vocab_size_) * sizeof(uint32_t), stream));
    if (sp.repeat_last_n > 0) {
        sp.ring.reserve(static_cast<std::size_t>(sp.repeat_last_n));
    }
    if (!history_ids.empty()) {
        std::span<const int32_t> seed_span = history_ids;
        if (sp.repeat_last_n > 0 && static_cast<int>(seed_span.size()) > sp.repeat_last_n) {
            seed_span = seed_span.subspan(seed_span.size() - static_cast<std::size_t>(sp.repeat_last_n));
        }
        if (sp.repeat_last_n > 0) {
            sp.ring.assign(seed_span.begin(), seed_span.end());
            sp.ring_head = 0;
        }
        std::size_t off = 0;
        while (off < seed_span.size()) {
            const std::size_t chunk = std::min<std::size_t>(
                seed_span.size() - off, static_cast<std::size_t>(k_penalty_chunk_tokens));
            std::memcpy(host_penalty_tokens_, seed_span.data() + off, chunk * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(dev_penalty_tokens_, host_penalty_tokens_,
                                       chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            kernels::head::update_token_counts(slot_counts_dev(slot_id), dev_penalty_tokens_,
                                               static_cast<int>(chunk), 1, vocab_size_, stream);
            off += chunk;
            cuda::sync_download(stream);
        }
    }
}

bool Sampler::slot_has_modifiers(int slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    return slot_penalties_[static_cast<std::size_t>(slot_id)].active;
}

SamplerGraphKey Sampler::select_graph_key(const BatchRequest& req, bool has_pruned,
                                          bool has_s8tc_q6k) const noexcept {
    SamplerGraphKey key{};
    bool can_fast_head = (req.active_slots > 0);
    int max_top_k = 0;
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotSampling& sampling = req.sampling[static_cast<std::size_t>(slot_idx)];
        const int slot_id = req.slots[static_cast<std::size_t>(slot_idx)].slot_id;
        const bool has_slot_modifiers = sampling.has_modifiers || slot_has_modifiers(slot_id);
        const bool slot_wants_lp = sampling.want_logprobs || (sampling.logprobs_top_k > 0);
        key.has_bitmask = key.has_bitmask || sampling.has_bitmask;
        key.has_modifiers = key.has_modifiers || has_slot_modifiers;
        key.has_logprobs = key.has_logprobs || slot_wants_lp;
        key.has_gumbel =
            key.has_gumbel || sampling.has_gumbel_coupling || (sampling.params.temperature > 0.0f);
        if (sampling.has_bitmask || has_slot_modifiers || slot_wants_lp) {
            can_fast_head = false;
            continue;
        }
        const bool is_greedy = (sampling.params.temperature <= 0.0f || sampling.params.top_k == 1);
        const int requested_top_k = is_greedy ? 1 : sampling.params.top_k;
        if (requested_top_k <= 0 || requested_top_k > pruned_max_k_) {
            can_fast_head = false;
        } else if (requested_top_k > max_top_k) {
            max_top_k = requested_top_k;
        }
    }

    if (can_fast_head && max_top_k > 0 && !key.has_bitmask && !key.has_modifiers &&
        !key.has_logprobs) {
        const int total_rows =
            req.verify_bucket_rows > 0 ? req.verify_bucket_rows : req.bucket_slots;
        HeadQuery query{};
        query.m = total_rows;
        query.top_k = max_top_k;
        query.pruned_max_m = pruned_max_m_;
        query.pruned_max_k = pruned_max_k_;
        query.has_pruned = has_pruned;
        query.has_s8tc_q6k = has_s8tc_q6k;
        key.head_path = select_head_path(query);
        key.pruned_top_k = static_cast<uint16_t>(
            key.head_path == HeadPath::dense_logits ? 0 : max_top_k);
    } else {
        key.head_path = HeadPath::dense_logits;
        key.pruned_top_k = 0;
    }
    return key;
}

void Sampler::stage_request(const BatchRequest& req, Stream stream) {
    SEPPIA_CHECK(req.bucket_slots >= 1 && req.bucket_slots <= k_max_active_slots &&
                     req.active_slots >= 0 && req.active_slots <= req.bucket_slots,
                 "models::Sampler::stage_request: invalid slot counts");
    const int bucket_slots = req.bucket_slots;
    bool any_modifiers = false;
    for (int slot_idx = 0; slot_idx < bucket_slots; ++slot_idx) {
        host_slot_modifiers_[slot_idx] = kernels::head::SlotModifierDesc{};
        if (slot_idx < req.active_slots) {
            host_slot_inputs_[slot_idx] = req.slots[static_cast<std::size_t>(slot_idx)];
            host_slot_sampling_[slot_idx] = req.sampling[static_cast<std::size_t>(slot_idx)];
            if (host_slot_sampling_[slot_idx].params.softcap <= 0.0f && default_softcap_ > 0.0f) {
                host_slot_sampling_[slot_idx].params.softcap = default_softcap_;
            }
            const int slot_id = host_slot_inputs_[slot_idx].slot_id;
            if (slot_id >= 0 && slot_id < max_slots_) {
                const auto& penalty = slot_penalties_[static_cast<std::size_t>(slot_id)];
                if (penalty.active) {
                    any_modifiers = true;
                    auto& mod_desc = host_slot_modifiers_[slot_idx];
                    mod_desc.has_penalties = penalty.has_penalties;
                    mod_desc.penalties = penalty.params;
                    mod_desc.counts_dev = penalty.has_penalties ? slot_counts_dev(slot_id) : nullptr;
                    mod_desc.num_biases = penalty.num_biases;
                    if (penalty.num_biases > 0) {
                        const std::size_t bias_offset =
                            static_cast<std::size_t>(slot_id) * k_max_logit_bias;
                        mod_desc.bias_ids_dev = dev_bias_ids_ + bias_offset;
                        mod_desc.bias_vals_dev = dev_bias_vals_ + bias_offset;
                    }
                }
            }
        } else {
            host_slot_inputs_[slot_idx] = SlotInput{};
            host_slot_sampling_[slot_idx] = SlotSampling{};
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_inputs_, host_slot_inputs_,
                               static_cast<std::size_t>(bucket_slots) * sizeof(SlotInput),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_sampling_, host_slot_sampling_,
                               static_cast<std::size_t>(bucket_slots) * sizeof(SlotSampling),
                               cudaMemcpyHostToDevice, stream));
    if (any_modifiers) {
        CUDA_CHECK(cudaMemcpyAsync(
            dev_slot_modifiers_, host_slot_modifiers_,
            static_cast<std::size_t>(bucket_slots) * sizeof(kernels::head::SlotModifierDesc),
            cudaMemcpyHostToDevice, stream));
    }

    if (!req.draft_token_ids.empty()) {
        const std::size_t draft_count = std::min<std::size_t>(
            req.draft_token_ids.size(), static_cast<std::size_t>(k_max_spec_verify_rows));
        std::memcpy(host_draft_token_ids_, req.draft_token_ids.data(),
                    draft_count * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(dev_draft_token_ids_, host_draft_token_ids_,
                                   draft_count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    if (req.bitmasks_host != nullptr && req.bitmask_stride_words > 0 && req.active_slots > 0) {
        const int copy_words = std::min(req.bitmask_stride_words, bitmask_stride_words_);
        for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
            const uint32_t* src =
                req.bitmasks_host + static_cast<std::size_t>(slot_idx) * req.bitmask_stride_words;
            uint32_t* dst =
                host_bitmasks_ + static_cast<std::size_t>(slot_idx) * bitmask_stride_words_;
            std::memcpy(dst, src, static_cast<std::size_t>(copy_words) * sizeof(uint32_t));
        }
        const std::size_t copy_bytes = static_cast<std::size_t>(req.active_slots) *
                                       static_cast<std::size_t>(bitmask_stride_words_) *
                                       sizeof(uint32_t);
        CUDA_CHECK(cudaMemcpyAsync(dev_bitmasks_, host_bitmasks_, copy_bytes,
                                   cudaMemcpyHostToDevice, stream));
    }
}

void Sampler::stage_prefill_slot(int32_t slot_id, int start_pos, int token_count, Stream stream) {
    SEPPIA_CHECK(is_initialized(), "models::Sampler::stage_prefill_slot: not initialized");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_ && token_count >= 1 &&
                     token_count <= max_rows_,
                 "models::Sampler::stage_prefill_slot: invalid slot or token_count");
    host_slot_inputs_[0] = SlotInput{
        .slot_id = slot_id,
        .token_id = 0,
        .seq_tokens = start_pos,
        .new_page_id = -1,
        .new_logical_page = -1,
        .draft_tokens = token_count - 1,
        .offset_rows = 0,
    };
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_inputs_, host_slot_inputs_, sizeof(SlotInput),
                               cudaMemcpyHostToDevice, stream));
    host_slot_accepted_tokens_[0] = token_count;
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_accepted_tokens_, host_slot_accepted_tokens_,
                               sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

void Sampler::emit_apply_and_sample(float* logits_dev, int64_t logits_stride_elems,
                                    const BatchRequest& req, Stream stream, bool has_modifiers,
                                    const kernels::TreeSpec* slot_trees_dev) {
    if (has_modifiers) {
        kernels::head::apply_slot_modifiers_slots(logits_dev, req.bucket_slots, vocab_size_,
                                                  logits_stride_elems, dev_slot_inputs_,
                                                  dev_slot_modifiers_, dev_draft_token_ids_,
                                                  stream);
    }
    const uint32_t* bitmasks_dev =
        (req.bitmasks_host != nullptr && req.bitmask_stride_words > 0) ? dev_bitmasks_ : nullptr;
    if (req.is_spec_verify()) {
        kernels::head::verify_coupled(logits_dev, req.bucket_slots, req.verify_bucket_rows,
                                      vocab_size_, logits_stride_elems, dev_slot_inputs_,
                                      dev_slot_sampling_, dev_draft_token_ids_, bitmasks_dev,
                                      bitmask_stride_words_, dev_sampled_tokens_,
                                      dev_slot_accepted_tokens_, dev_slot_errors_, head_ws_, stream,
                                      slot_trees_dev,
                                      slot_trees_dev != nullptr ? dev_slot_tree_commits_ : nullptr);
    } else {
        kernels::head::sample_slots(logits_dev, req.bucket_slots, vocab_size_, logits_stride_elems,
                                    dev_slot_inputs_, dev_slot_sampling_, bitmasks_dev,
                                    bitmask_stride_words_, dev_sampled_tokens_,
                                    dev_slot_accepted_tokens_, dev_slot_errors_, head_ws_, stream);
    }
}

void Sampler::emit_sample_argmax(const int32_t* argmax_dev, const BatchRequest& req, Stream stream,
                                 const kernels::TreeSpec* slot_trees_dev) {
    kernels::head::verify_coupled_argmax_slots(
        argmax_dev, req.bucket_slots, vocab_size_, dev_slot_inputs_, dev_slot_sampling_,
        dev_draft_token_ids_, dev_sampled_tokens_, dev_slot_accepted_tokens_, dev_slot_errors_,
        stream, slot_trees_dev, slot_trees_dev != nullptr ? dev_slot_tree_commits_ : nullptr);
}

void Sampler::emit_sample_topk(const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                               const BatchRequest& req, Stream stream,
                               const kernels::TreeSpec* slot_trees_dev) {
    kernels::head::verify_coupled_topk_slots(
        topk_ids_dev, topk_vals_dev, top_k, req.bucket_slots, vocab_size_, dev_slot_inputs_,
        dev_slot_sampling_, dev_draft_token_ids_, dev_sampled_tokens_, dev_slot_accepted_tokens_,
        dev_slot_errors_, stream, slot_trees_dev,
        slot_trees_dev != nullptr ? dev_slot_tree_commits_ : nullptr);
}

void Sampler::commit_slot_tokens(int slot_id, std::span<const int32_t> tokens, Stream stream) {
    if (slot_id < 0 || slot_id >= max_slots_ || tokens.empty()) return;
    auto& sp = slot_penalties_[static_cast<std::size_t>(slot_id)];
    if (!sp.has_penalties) return;
    const int n = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n * 2 <= k_penalty_chunk_tokens, "models::Sampler::commit_slot_tokens: too large");
    std::memcpy(host_penalty_tokens_, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
    int evicted = 0;
    if (sp.repeat_last_n > 0) {
        const auto cap = static_cast<std::size_t>(sp.repeat_last_n);
        for (int32_t tok : tokens) {
            if (sp.ring.size() < cap) {
                sp.ring.push_back(tok);
            } else {
                host_penalty_tokens_[n + evicted] = sp.ring[sp.ring_head];
                ++evicted;
                sp.ring[sp.ring_head] = tok;
                sp.ring_head = (sp.ring_head + 1) % cap;
            }
        }
    }
    const int total = n + evicted;
    CUDA_CHECK(cudaMemcpyAsync(dev_penalty_tokens_, host_penalty_tokens_,
                               static_cast<std::size_t>(total) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    kernels::head::update_token_counts(slot_counts_dev(slot_id), dev_penalty_tokens_, n, 1,
                                       vocab_size_, stream);
    if (evicted > 0) {
        kernels::head::update_token_counts(slot_counts_dev(slot_id), dev_penalty_tokens_ + n,
                                           evicted, -1, vocab_size_, stream);
    }
    cuda::sync_download(stream);
}

BatchResult Sampler::download_and_commit(const BatchRequest& req, Stream stream,
                                         const float* logits_dev, int64_t logits_stride_elems) {
    const int out_rows = std::max(req.total_rows, req.active_slots);
    if (out_rows > 0) {
        CUDA_CHECK(cudaMemcpyAsync(host_sampled_tokens_, dev_sampled_tokens_,
                                   static_cast<std::size_t>(out_rows) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (req.active_slots > 0) {
        CUDA_CHECK(cudaMemcpyAsync(host_slot_accepted_tokens_, dev_slot_accepted_tokens_,
                                   static_cast<std::size_t>(req.active_slots) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host_slot_errors_, dev_slot_errors_,
                                   static_cast<std::size_t>(req.active_slots) * sizeof(SlotError),
                                   cudaMemcpyDeviceToHost, stream));
        if (req.has_batch_trees()) {
            CUDA_CHECK(cudaMemcpyAsync(
                host_slot_tree_commits_, dev_slot_tree_commits_,
                static_cast<std::size_t>(req.active_slots) * sizeof(kernels::SlotTreeCommit),
                cudaMemcpyDeviceToHost, stream));
        }
    }
    cuda::sync_download(stream);

    bool any_logprobs = false;
    for (int b = 0; b < req.active_slots; ++b) {
        const auto& s = req.sampling[static_cast<std::size_t>(b)];
        if (s.want_logprobs || s.logprobs_top_k > 0) {
            any_logprobs = true;
            break;
        }
    }
    host_logprobs_.clear();
    if (any_logprobs && logits_dev != nullptr && logits_stride_elems >= vocab_size_) {
        host_logprobs_.resize(static_cast<std::size_t>(req.active_slots));
        host_logprob_row_.resize(static_cast<std::size_t>(vocab_size_));
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& s = req.sampling[static_cast<std::size_t>(b)];
            const bool wants_lp = s.want_logprobs || s.logprobs_top_k > 0;
            const int top_k = std::max(0, s.logprobs_top_k);
            const auto& slot = req.slots[static_cast<std::size_t>(b)];
            if (!wants_lp || slot.slot_id < 0 || host_slot_errors_[b] != SlotError::none ||
                host_slot_accepted_tokens_[b] <= 0) {
                continue;
            }
            const int32_t tok = host_sampled_tokens_[slot.offset_rows];
            const float* row_dev =
                logits_dev + static_cast<int64_t>(slot.offset_rows) * logits_stride_elems;
            CUDA_CHECK(cudaMemcpyAsync(host_logprob_row_.data(), row_dev,
                                       static_cast<std::size_t>(vocab_size_) * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            host_logprobs_[static_cast<std::size_t>(b)] = compute_token_logprob(
                host_logprob_row_.data(), vocab_size_, std::span<const int32_t>(&tok, 1), top_k);
        }
    }

    for (int b = 0; b < req.active_slots; ++b) {
        const auto& slot = req.slots[static_cast<std::size_t>(b)];
        if (slot.slot_id < 0 || host_slot_errors_[b] != SlotError::none) continue;
        const int acc = host_slot_accepted_tokens_[b];
        if (acc <= 0) continue;
        commit_slot_tokens(
            slot.slot_id,
            std::span<const int32_t>(host_sampled_tokens_ + slot.offset_rows,
                                     static_cast<std::size_t>(acc)),
            stream);
    }

    BatchResult res{};
    res.sampled_tokens =
        std::span<const int32_t>(host_sampled_tokens_, static_cast<std::size_t>(out_rows));
    res.slot_accepted_tokens = std::span<const int32_t>(
        host_slot_accepted_tokens_, static_cast<std::size_t>(req.active_slots));
    res.slot_errors = std::span<const SlotError>(
        host_slot_errors_, static_cast<std::size_t>(req.active_slots));
    if (req.has_batch_trees() && req.active_slots > 0) {
        res.slot_tree_commits = std::span<const kernels::SlotTreeCommit>(
            host_slot_tree_commits_, static_cast<std::size_t>(req.active_slots));
    }
    if (!host_logprobs_.empty()) {
        res.logprobs = std::span<const TokenLogprob>(host_logprobs_);
    }
    res.logits_dev = logits_dev;
    res.logits_row_stride_elems = logits_stride_elems;
    return res;
}

SlotSampleResult Sampler::sample_single_logits(int slot_id, const float* logits_dev,
                                               int64_t logits_stride_elems,
                                               const SlotSampling& sampling,
                                               const uint32_t* bitmask_host,
                                               int bitmask_stride_words, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_ && logits_dev != nullptr,
                 "models::Sampler::sample_single_logits: invalid arguments");
    (void)logits_stride_elems;
    CUDA_CHECK(cudaMemcpyAsync(dev_single_logits_scratch_, logits_dev,
                               static_cast<std::size_t>(vocab_size_) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    SlotInput si{};
    si.slot_id = slot_id;
    si.offset_rows = 0;
    SlotSampling ss = sampling;
    if (ss.params.softcap <= 0.0f && default_softcap_ > 0.0f) {
        ss.params.softcap = default_softcap_;
    }

    BatchRequest req{};
    req.bucket_slots = 1;
    req.active_slots = 1;
    req.total_rows = 1;
    req.slots = std::span<const SlotInput>(&si, 1);
    req.sampling = std::span<const SlotSampling>(&ss, 1);
    req.bitmasks_host = bitmask_host;
    req.bitmask_stride_words = bitmask_stride_words;
    stage_request(req, stream);
    emit_apply_and_sample(dev_single_logits_scratch_, vocab_size_, req, stream,
                          slot_has_modifiers(slot_id));
    const BatchResult br =
        download_and_commit(req, stream, dev_single_logits_scratch_, vocab_size_);

    SlotSampleResult out{};
    out.error = br.slot_errors.empty() ? SlotError::none : br.slot_errors[0];
    out.token_id =
        (out.error == SlotError::none && !br.sampled_tokens.empty()) ? br.sampled_tokens[0] : -1;
    if (out.error == SlotError::none && (sampling.want_logprobs || sampling.logprobs_top_k > 0) &&
        !br.logprobs.empty()) {
        out.logprob = br.logprobs[0];
    }
    return out;
}

}  // namespace seppia::models
