#pragma once

#include "core/stream.h"
#include "models/common/model.h"
#include "models/common/sampler.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/dspark.h"
#include "models/deepseek/load.h"
#include "models/deepseek/probe.h"
#include "models/deepseek/state.h"
#include "models/deepseek/vision.h"
#include "seppia/edit.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::deepseek {

class DeepSeekRuntime final : public ModelRuntime {
  public:
    DeepSeekRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~DeepSeekRuntime() noexcept override;

    DeepSeekRuntime(const DeepSeekRuntime&) = delete;
    DeepSeekRuntime& operator=(const DeepSeekRuntime&) = delete;

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override { return cfg_.policy; }
    uint64_t model_hash() const noexcept override { return model_hash_; }
    std::string_view family_name() const noexcept override { return "deepseek"; }
    std::string_view default_model_id() const noexcept override { return k_default_model_id; }
    draft::Kind default_drafter_kind() const noexcept override {
        return has_native_mtp() ? draft::Kind::dspark : draft::Kind::none;
    }
    int vocab_size() const noexcept override { return cfg_.model.vocab_size; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    kv::Format kv_format() const noexcept override { return kv_format_; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override;
    bool has_vision() const noexcept override { return vision_ != nullptr && vision_->loaded(); }
    image::GridSpec vision_grid() const noexcept override { return k_vision_grid; }
    bool has_drafter() const noexcept override { return bound_drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override { return cfg_.model.has_mtp; }
    bool has_width(int m) const noexcept override;
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(draft::Kind kind,
                                                        const draft::Settings& settings,
                                                        int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override { bound_drafter_ = drafter; }
    BatchSpec batch_spec() const noexcept override;
    void init_batch_pool(const PoolConfig& cfg) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    void copy_slot(SlotRef dst, SlotRef src) override;
    SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    BatchResult step_batch(const BatchRequest& req) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;

    SpecStats run_spec_decode(
        const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids, draft::Drafter& drafter,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
        std::span<const int32_t> prompt_ids = {}, const SpecRoundHook* hook = nullptr) override;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;

    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;
    void clear_caches() override;
    KvMemoryStats kv_memory_stats() const noexcept override;

  private:
    const float* run_step_impl(int m, bool allow_graph, bool record_verify_history = false);
    PrefillResult prefill_layer_major(const PrefillRequest& req,
                                      const std::vector<cuda::DeviceBuffer>& img_embs);
    GraphKey make_graph_key(int m, bool record_taps, int island = -1) const noexcept;
    void reserve_state_engram_stages();

    RuntimeConfig cfg_{};
    edit::Plan edit_plan_{};
    Schedule schedule_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<LoadedWeights> weights_;
    std::unique_ptr<RuntimeState> state_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* bound_drafter_ = nullptr;
    kv::Format kv_format_ = kv::Format::fp8;
    int max_ctx_ = 0;
    uint64_t model_hash_ = 0;
    std::vector<int> verify_widths_{1, 2, 3, 4, 5};
    std::vector<int32_t> pending_tokens_;
    int pending_pos_ = 0;
    ParkedState device_ckpt_{};
    cuda::DeviceBuffer ckpt_logits_dev_;
    cuda::DeviceBuffer sample_out_dev_;
    cuda::DeviceBuffer sampler_ws_dev_;
    cuda::DeviceBuffer sampler_cnt_dev_;
    models::Sampler batch_sampler_;
    int mapped_kv_pages_ = 0;
    int checkpoint_slots_ = 0;
};

void register_family();

}  // namespace seppia::models::deepseek
