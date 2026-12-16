#include "seppia/draft.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/perf.h"
#include "core/stream.h"
#include "models/common/dflash2.h"
#include "models/common/suffix.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace seppia::draft {
namespace {

constexpr int k_suffix_max_tokens = 7;

class SuffixDrafter final : public Drafter {
  public:
    SuffixDrafter(const Settings& settings, int max_ctx_tokens, int32_t placeholder_id,
                  Stream stream)
        : max_tokens_(std::clamp(settings.max_tokens, 1, k_suffix_max_tokens)),
          wide_max_tokens_(wide_max_tokens(settings.max_tokens_explicit, settings.max_tokens)),
          placeholder_id_(placeholder_id),
          suffix_(std::max(max_ctx_tokens, k_suffix_hist_cap), placeholder_id),
          buf_dev_(static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t)),
          upload_done_(cuda::Event::create(cudaEventDisableTiming)),
          last_stream_(stream) {
        if (settings.suffix_corpus_path.has_value()) {
            suffix_.load_corpus(*settings.suffix_corpus_path);
        }
        const std::size_t stage_bytes =
            static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t);
        stage_pinned_ = cuda::try_pin(stage_bytes);
        if (!stage_pinned_.has_value()) {
            stage_fallback_.resize(static_cast<std::size_t>(max_tokens_ + 1), 0);
            perf::state().note("suffix_pageable_stage",
                               "host RAM tight; suffix staging fell back to pageable RAM");
        }
        buf_dev_.zero_async(stream);

        uint64_t fp = math::fnv1a64("seppia.draft.suffix.v1");
        fp = math::hash_combine(fp, static_cast<uint64_t>(Kind::suffix));
        fp = math::hash_combine(fp, static_cast<uint64_t>(max_tokens_));
        fp = math::hash_combine(fp, suffix_.corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    ~SuffixDrafter() noexcept override {
        if (upload_inflight_) cuda::drain_teardown(upload_done_);
        cuda::drain_teardown(last_stream_);
    }

    Kind kind() const noexcept override { return Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    Proposal proposal_buffers() const noexcept override { return make_proposal(-1); }

    int wide_draft_tokens(std::span<int32_t> out_tokens,
                          float temperature) const noexcept override {
        return lookup_wide_suffix(suffix_, aimd_, wide_max_tokens_, out_tokens, temperature);
    }

    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
        aimd_.on_round(proposed_tokens, accepted_tokens);
    }

    void reset(Stream stream) override {
        last_stream_ = stream;
        suffix_.reset();
        aimd_.reset();
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        (void)taps_bf16_dev;
        last_stream_ = stream;
        suffix_.append(start_token_pos, tokens);
    }

    Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                     Stream stream) override {
        (void)temperature;
        (void)seed;
        last_stream_ = stream;
        const int32_t safe = sanitize_token_id(anchor_token, placeholder_id_);
        suffix_.append(token_pos, std::span<const int32_t>(&safe, 1));
        return match_and_upload(stream);
    }

    Proposal advance(std::span<const int32_t> verified_tokens, const int32_t* verified_tokens_dev,
                     const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                     float temperature, uint64_t seed, Stream stream) override {
        (void)verified_tokens_dev;
        (void)verified_taps_bf16_dev;
        (void)temperature;
        (void)seed;
        last_stream_ = stream;
        SEPPIA_CHECK(!verified_tokens.empty(), "draft::suffix::advance: verified_tokens is empty");
        suffix_.append(first_verified_pos, verified_tokens);
        return match_and_upload(stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        (void)accepted_tokens_dev;
        (void)verified_taps_bf16_dev;
        last_stream_ = stream;
        if (!accepted_tokens.empty()) suffix_.append(first_accepted_pos, accepted_tokens);
    }

    void save_checkpoint(Stream stream) override {
        last_stream_ = stream;
        suffix_.save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        last_stream_ = stream;
        suffix_.restore_checkpoint();
        aimd_.reset();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        (void)ctx_tokens;
        last_stream_ = stream;
        suffix_.reset();
        suffix_.save_checkpoint();
        aimd_.reset();
        return true;
    }

  private:
    Proposal make_proposal(int host_count) const noexcept {
        const auto* base = static_cast<const int32_t*>(buf_dev_.data());
        return Proposal{
            .mode = Mode::greedy_only,
            .tokens_dev = base,
            .logits_dev = nullptr,
            .confidences_dev = nullptr,
            .count_dev = base + max_tokens_,
            .logits_stride_elems = 0,
            .max_tokens = max_tokens_,
            .host_count = host_count,
        };
    }

    int32_t* stage_ptr() {
        if (upload_inflight_) {
            cuda::sync_stage(upload_done_);
            upload_inflight_ = false;
        }
        return stage_pinned_.has_value() ? reinterpret_cast<int32_t*>(stage_pinned_->data())
                                         : stage_fallback_.data();
    }

    Proposal match_and_upload(Stream stream) {
        const SuffixMatch m = suffix_.lookup(max_tokens_);
        const int min_ml = m.from_corpus ? 5 : 3;
        if (m.count <= 0 || m.match_len < min_ml) return make_proposal(0);

        const int w8_ml = m.from_corpus ? 7 : 5;
        const int width_cap = m.match_len >= w8_ml ? max_tokens_ : std::min(max_tokens_, 3);
        const int n = std::min(m.count, width_cap);
        int32_t* stage = stage_ptr();
        for (int i = 0; i < max_tokens_; ++i) {
            stage[i] = i < n ? m.tokens[i] : 0;
        }
        stage[max_tokens_] = n;
        CUDA_CHECK(cudaMemcpyAsync(buf_dev_.data(), stage,
                                   static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        upload_done_.record(stream);
        upload_inflight_ = true;
        return make_proposal(-1);
    }

    int max_tokens_ = k_suffix_max_tokens;
    int wide_max_tokens_ = k_suffix_wide_max_tokens;
    int32_t placeholder_id_ = 0;
    uint64_t fingerprint_hash_ = 0;
    SuffixIndex suffix_;
    SuffixAimd aimd_{};
    cuda::DeviceBuffer buf_dev_;
    std::optional<cuda::PinnedHost> stage_pinned_;
    std::vector<int32_t> stage_fallback_;
    cuda::Event upload_done_;
    bool upload_inflight_ = false;
    Stream last_stream_ = nullptr;
};

}  // namespace

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings, const gpu::Facts& facts,
                              bool use_cuda_graphs, const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights, int max_ctx_tokens,
                              Stream stream) {
    switch (kind) {
        case Kind::none:
            return nullptr;
        case Kind::dspark:
            throw std::invalid_argument(
                "draft::make: family-native drafter must be created via ModelRuntime::make_native_drafter");
        case Kind::dflash2:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: DFlash2 requires shared target weights");
            if (dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return dflash2::make_hybrid_dflash2(settings, facts, use_cuda_graphs, model_path,
                                                    *shared_weights, max_ctx_tokens, stream);
            }
            return dflash2::make_dflash2(settings, facts, use_cuda_graphs, model_path,
                                         *shared_weights, max_ctx_tokens, stream);
        case Kind::mtp:
            throw std::invalid_argument("draft::make: mtp requires a model with native MTP weights");
        case Kind::suffix: {
            const int32_t placeholder =
                shared_weights != nullptr ? shared_weights->image_placeholder_token_id : 0;
            return std::make_unique<SuffixDrafter>(settings, max_ctx_tokens, placeholder, stream);
        }
        case Kind::hybrid:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: hybrid requires shared target weights");
            if (dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return dflash2::make_hybrid_dflash2(settings, facts, use_cuda_graphs, model_path,
                                                    *shared_weights, max_ctx_tokens, stream);
            }
            throw std::invalid_argument(
                "draft::make: non-DFlash2 hybrid requires ModelRuntime::make_native_drafter");
    }
    throw std::invalid_argument("draft::make: unknown drafter kind");
}

}  // namespace seppia::draft
