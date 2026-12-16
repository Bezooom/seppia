#pragma once

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/head/head.h"
#include "models/common/model.h"
#include "models/common/suffix.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

inline bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

inline kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    p.min_p = s.min_p;
    return p;
}

inline constexpr int k_penalty_chunk_tokens = 1024;
inline constexpr std::size_t k_penalty_align_bytes = 256;

struct PenaltyBuf {
    uint32_t* counts_dev = nullptr;
    int32_t* tokens_dev = nullptr;
    int32_t* bias_ids_dev = nullptr;
    float* bias_vals_dev = nullptr;
    int32_t* tokens_host = nullptr;
    int32_t* bias_ids_host = nullptr;
    float* bias_vals_host = nullptr;
    int vocab = 0;
};

constexpr std::size_t penalty_dev_bytes(int vocab) noexcept {
    if (vocab <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(vocab) * sizeof(uint32_t), k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float),
                          k_penalty_align_bytes);
}

constexpr std::size_t penalty_host_bytes() noexcept {
    return math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float),
                          k_penalty_align_bytes);
}

inline void bind_penalty_dev(void* base, int vocab, PenaltyBuf& out) noexcept {
    auto* p = static_cast<std::byte*>(base);
    out.vocab = vocab;
    out.counts_dev = reinterpret_cast<uint32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(vocab) * sizeof(uint32_t), k_penalty_align_bytes);
    out.tokens_dev = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_ids_dev = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_vals_dev = reinterpret_cast<float*>(p);
}

inline void bind_penalty_host(void* base, PenaltyBuf& out) noexcept {
    auto* p = static_cast<std::byte*>(base);
    out.tokens_host = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_ids_host = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_vals_host = reinterpret_cast<float*>(p);
}

class LogitModifier {
  public:
    void begin(const PenaltyBuf& buf, const Sampling& sampling,
               std::span<const int32_t> prompt_ids, Stream stream) {
        buf_ = buf;
        params_ = kernels::head::PenaltyParams{sampling.presence_penalty,
                                               sampling.frequency_penalty,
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
        CUDA_CHECK(cudaMemsetAsync(buf_.counts_dev, 0,
                                   static_cast<std::size_t>(buf_.vocab) * sizeof(uint32_t),
                                   stream));
        if (repeat_last_n_ > 0) {
            ring_.reserve(static_cast<std::size_t>(repeat_last_n_));
        }
        if (repeat_last_n_ == -1 && !prompt_ids.empty()) {
            std::size_t off = 0;
            while (off < prompt_ids.size()) {
                const std::size_t chunk =
                    std::min<std::size_t>(prompt_ids.size() - off,
                                          static_cast<std::size_t>(k_penalty_chunk_tokens));
                std::memcpy(buf_.tokens_host, prompt_ids.data() + off, chunk * sizeof(int32_t));
                CUDA_CHECK(cudaMemcpyAsync(buf_.tokens_dev, buf_.tokens_host,
                                           chunk * sizeof(int32_t), cudaMemcpyHostToDevice,
                                           stream));
                kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev,
                                                   static_cast<int>(chunk), 1, buf_.vocab, stream);
                off += chunk;
                cuda::sync_download(stream);
            }
        }
    }

    bool is_active() const noexcept { return has_penalties_ || num_biases_ > 0; }
    bool has_penalties() const noexcept { return has_penalties_; }

    const float* apply(const float* logits_dev, float* dst_logits_dev,
                       const int32_t* draft_tokens_dev, int rows, int64_t logits_stride_elems,
                       Stream stream) const {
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
                                            num_biases_, rows, buf_.vocab, logits_stride_elems,
                                            stream);
        }
        return dst_logits_dev;
    }

    void commit(std::span<const int32_t> tokens, Stream stream) {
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
        kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev, n, 1, buf_.vocab,
                                           stream);
        if (evicted > 0) {
            kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev + n, evicted, -1,
                                               buf_.vocab, stream);
        }
    }

  private:
    PenaltyBuf buf_{};
    kernels::head::PenaltyParams params_{};
    bool has_penalties_ = false;
    int repeat_last_n_ = 0;
    int tokens_host_pos_ = 0;
    int num_biases_ = 0;
    std::vector<int32_t> ring_;
    std::size_t ring_head_ = 0;
};

inline int clip_constrained_draft(TokenConstraint* constraint,
                                  std::span<const int32_t> draft_tokens) {
    if (constraint == nullptr || draft_tokens.empty()) return static_cast<int>(draft_tokens.size());
    const int mark = constraint->checkpoint();
    int valid = 0;
    for (int32_t tok : draft_tokens) {
        if (!constraint->try_accept(tok)) break;
        ++valid;
    }
    constraint->rollback_to(mark);
    return valid;
}

struct WideVerifyPolicy {
    int max_decode_m = 8;
    int min_wide_draft_tokens = 15;
    int max_wide_draft_tokens = draft::k_suffix_wide_max_tokens;
    bool allow_sampled = true;

    constexpr int bucket_draft_tokens(int draft_tokens) const noexcept {
        if (draft_tokens < min_wide_draft_tokens) return 0;
        const int clamped = std::min(draft_tokens, max_wide_draft_tokens);
        if (clamped >= 127) return 127;
        if (clamped >= 63) return 63;
        if (clamped >= 31) return 31;
        return 15;
    }

    int plan(const draft::Drafter& drafter, std::span<int32_t> draft_out,
             int wide_chunk_cap_tokens, int rem_ctx_tokens, int rem_gen_tokens,
             float temperature, TokenConstraint* constraint,
             int* out_raw_tokens = nullptr) const {
        if (out_raw_tokens != nullptr) *out_raw_tokens = 0;
        if (!allow_sampled && temperature > 0.0f) return 0;
        const int cap = std::min({max_wide_draft_tokens, static_cast<int>(draft_out.size()),
                                  wide_chunk_cap_tokens - 1, rem_ctx_tokens - 1,
                                  rem_gen_tokens - 1});
        const int min_cap = out_raw_tokens != nullptr ? max_decode_m : min_wide_draft_tokens;
        if (cap < min_cap) return 0;
        int raw = drafter.wide_draft_tokens(draft_out.first(static_cast<std::size_t>(cap)),
                                            allow_sampled ? 0.0f : temperature);
        if (constraint != nullptr && constraint->is_active() && raw > 0) {
            raw = clip_constrained_draft(
                constraint,
                std::span<const int32_t>(draft_out.data(), static_cast<std::size_t>(raw)));
        }
        if (out_raw_tokens != nullptr) *out_raw_tokens = raw;
        return bucket_draft_tokens(raw);
    }
};

static_assert(std::is_trivially_copyable_v<WideVerifyPolicy>);
static_assert(!std::is_polymorphic_v<WideVerifyPolicy>);

inline bool match_wide_slice(std::span<const int32_t> target_tokens,
                             std::span<const int32_t> batch_tokens, int off, int& acc_out,
                             int32_t& next_tok_out) noexcept {
    const int k_draft = static_cast<int>(batch_tokens.size()) - 1;
    const int slice_m = static_cast<int>(target_tokens.size());
    for (int j = 0; j < slice_m; ++j) {
        const int r = off + j;
        const int32_t tok = target_tokens[static_cast<std::size_t>(j)];
        if (r < k_draft) {
            if (tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
                acc_out = r + 1;
            } else {
                next_tok_out = tok;
                return true;
            }
        } else {
            next_tok_out = tok;
        }
    }
    return false;
}

struct TreeModeGuard {
    draft::Drafter& drafter;
    ~TreeModeGuard() noexcept { drafter.set_tree_mode(false, 0.0f, 0.95f, 4); }
};

struct BitmaskBuf {
    uint32_t* host_words = nullptr;
    uint32_t* dev_words = nullptr;
    int words = 0;
    int stride_words = 0;
};

inline bool fill_constrained_bitmasks(TokenConstraint* constraint,
                                      std::span<const int32_t> draft_tokens, uint32_t* host_dst,
                                      int words, int stride_words) {
    if (constraint == nullptr) return false;
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    SEPPIA_CHECK(rows <= 32, "fill_constrained_bitmasks: rows exceed 32");
    const int mark = constraint->checkpoint();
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
    constraint->rollback_to(mark);
    if (!any_masked) return false;
    for (int r = 0; r < rows; ++r) {
        if ((unmasked_bits & (uint32_t{1} << r)) != 0u) {
            std::memset(host_dst + static_cast<std::size_t>(r) * stride_words, 0xFF,
                        static_cast<std::size_t>(words) * sizeof(uint32_t));
        }
    }
    return true;
}

inline const float* apply_single_bitmask(const BitmaskBuf& bm, const float* logits_dev,
                                         float* dst_logits_dev, int vocab,
                                         int64_t logits_stride_elems,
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

inline void apply_batch_bitmask(const BitmaskBuf& bm, float* logits_dev, int vocab,
                                int64_t logits_stride_elems,
                                std::span<const int32_t> draft_tokens,
                                TokenConstraint* constraint, Stream stream) {
    if (!fill_constrained_bitmasks(constraint, draft_tokens, bm.host_words, bm.words,
                                   bm.stride_words)) {
        return;
    }
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    const std::size_t bytes = static_cast<std::size_t>(rows) *
                              static_cast<std::size_t>(bm.stride_words) * sizeof(uint32_t);
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words, bytes, cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(logits_dev, bm.dev_words, rows, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
}

inline int download_draft_tokens(const draft::Proposal& prop, int max_tokens,
                                 int32_t* host_count_pinned, int32_t* host_tokens_pinned,
                                 Stream stream) {
    if (max_tokens <= 0 || prop.tokens_dev == nullptr) return 0;
    if (prop.host_count >= 0) {
        const int k = std::min(prop.host_count, max_tokens);
        if (k > 0) {
            CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                                       static_cast<std::size_t>(k) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
        }
        return k;
    }
    if (prop.count_dev != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(host_count_pinned, prop.count_dev, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                               static_cast<std::size_t>(max_tokens) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    const int dev_k = prop.count_dev != nullptr ? *host_count_pinned : max_tokens;
    return std::clamp(dev_k, 0, max_tokens);
}

template <class Inner, class Base = draft::Drafter>
class SuffixHybridMixin : public Base {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    bool has_taps() const noexcept override { return inner_.has_taps(); }
    std::span<const int> requested_tap_layers() const noexcept override {
        return inner_.requested_tap_layers();
    }
    int max_tokens() const noexcept override { return inner_.max_tokens(); }
    std::size_t workspace_bytes() const noexcept override { return inner_.workspace_bytes(); }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override { return inner_.proposal_buffers(); }

    bool supports_tree_mode() const noexcept override { return inner_.supports_tree_mode(); }

    void set_tree_mode(bool enabled, float tree_temp, float depth_decay,
                       int max_width) noexcept override {
        tree_mode_enabled_ = enabled;
        inner_.set_tree_mode(enabled, tree_temp, depth_decay, max_width);
    }

    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override {
        inner_.set_suffix_hint(match_len, tokens);
    }

    int wide_draft_tokens(std::span<int32_t> out_tokens,
                          float temperature) const noexcept override {
        return draft::lookup_wide_suffix(suffix_, aimd_, wide_max_tokens_, out_tokens, temperature);
    }

    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
        aimd_.on_round(proposed_tokens, accepted_tokens);
    }

    void reset(Stream stream) override {
        inner_.reset(stream);
        suffix_.reset();
        aimd_.reset();
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        if (!tokens.empty()) suffix_.append(start_token_pos, tokens);
        inner_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override {
        if (!accepted_tokens.empty()) suffix_.append(first_accepted_pos, accepted_tokens);
        inner_.finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                            first_accepted_pos, stream);
    }

    void save_checkpoint(Stream stream) override {
        inner_.save_checkpoint(stream);
        suffix_.save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        inner_.restore_checkpoint(stream);
        suffix_.restore_checkpoint();
        aimd_.reset();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return inner_.checkpoint_read_spans();
    }

    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return inner_.checkpoint_write_spans();
    }

    std::span<const int32_t> context_tokens() const noexcept override {
        return inner_.context_tokens();
    }

    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override {
        return inner_.can_adopt_checkpoint(ctx_tokens);
    }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        if (!inner_.adopt_checkpoint(ctx_tokens, stream)) return false;
        suffix_.reset();
        suffix_.save_checkpoint();
        aimd_.reset();
        return true;
    }

  protected:
    template <class... Args>
    SuffixHybridMixin(std::string_view fp_tag, const draft::Settings& settings, int max_ctx_tokens,
                      int32_t placeholder_id, Args&&... inner_args)
        : inner_(std::forward<Args>(inner_args)...),
          suffix_(std::max(max_ctx_tokens, draft::k_suffix_hist_cap), placeholder_id),
          placeholder_id_(placeholder_id),
          wide_max_tokens_(draft::wide_max_tokens(settings.max_tokens_explicit,
                                                  settings.max_tokens)) {
        if (settings.suffix_corpus_path.has_value()) {
            suffix_.load_corpus(*settings.suffix_corpus_path);
        }
        uint64_t fp = math::fnv1a64(fp_tag);
        fp = math::hash_combine(fp, inner_.fingerprint_hash());
        fp = math::hash_combine(fp, suffix_.corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    std::optional<draft::SuffixMatch> strong_suffix_match(float temperature) const noexcept {
        if (temperature > 0.0f) return std::nullopt;
        const draft::SuffixMatch m = suffix_.lookup(std::min(inner_.max_tokens(),
                                                             draft::k_suffix_max_tokens));
        if (m.is_strong()) return m;
        return std::nullopt;
    }

    Inner inner_;
    draft::SuffixIndex suffix_;
    draft::SuffixAimd aimd_{};
    int32_t placeholder_id_ = 0;
    int wide_max_tokens_ = draft::k_suffix_wide_max_tokens;
    uint64_t fingerprint_hash_ = 0;
    bool tree_mode_enabled_ = false;
};

}
