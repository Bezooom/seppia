#pragma once

#include "core/memory.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/engram_host.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace seppia::models::deepseek {

struct EngramGpuWeights {
    weights::Dense wkv{};
    const float* wg_f32 = nullptr;
    int hidden = k_hidden_dim;
    int hc_count = k_hc_count;
    int embed_dim = k_engram_embed_dim;
    float rms_eps = k_rms_norm_eps;
};

namespace ek {

void dequant_rows(const void* raw_dev, int tokens, int total_heads, int head_dim,
                  weights::Storage storage, void* out_bf16, Stream stream);

void fuse_gate(float* x_f32, const void* kv_proj_bf16, const float* wg_f32,
               const uint8_t* image_mask, int tokens, int hc_count, int hidden, float rms_eps,
               Stream stream);

void fuse_gate_bf16(void* x_bf16, const void* kv_proj_bf16, const float* wg_f32,
                    const uint8_t* image_mask, int tokens, int hc_count, int hidden, float rms_eps,
                    Stream stream);

void repeat_streams_bf16(const void* embed_bf16, void* streams_bf16, int tokens, int hidden,
                         int hc_count, Stream stream);

void init_pre_mix_f32(float* pre_mix_f32, int tokens, int hc_count, Stream stream);

void add_steer_bf16(void* x_bf16, const float* steer_f32, int tokens, int hidden, Stream stream);

void write_tap_slice_bf16(const void* src_bf16, void* dst_taps_bf16, int tokens, int hidden,
                          int tap_idx, int num_taps, Stream stream);

}  // namespace ek

class EngramStageBuffer {
  public:
    EngramStageBuffer() noexcept = default;
    ~EngramStageBuffer() noexcept = default;
    EngramStageBuffer(const EngramStageBuffer&) = delete;
    EngramStageBuffer& operator=(const EngramStageBuffer&) = delete;
    EngramStageBuffer(EngramStageBuffer&&) noexcept = default;
    EngramStageBuffer& operator=(EngramStageBuffer&&) noexcept = default;

    void reserve(std::size_t bytes);
    std::byte* host_data() noexcept;
    const std::byte* host_data() const noexcept;
    void* device_data() noexcept { return dev_.data(); }
    std::size_t capacity_bytes() const noexcept { return cap_bytes_; }
    bool is_pinned() const noexcept { return static_cast<bool>(pinned_); }

    void upload_async(std::size_t bytes, Stream stream);

  private:
    cuda::PinnedHost pinned_;
    std::vector<std::byte> pageable_;
    cuda::DeviceBuffer dev_;
    std::size_t cap_bytes_ = 0;
    bool noted_unpinned_ = false;
};

void execute_engram_layer(const EngramHostTable& host_table, const EngramGpuWeights& weights,
                          EngramStageBuffer& stage, std::span<const int32_t> tokens,
                          std::span<const int32_t> prev_tokens, const uint8_t* image_mask_dev,
                          float* x_f32, void* embed_bf16_ws, void* kv_proj_bf16_ws,
                          void* blas_ws, std::size_t blas_ws_bytes, const gpu::Facts& facts,
                          const gpu::Paths& paths, Stream stream);

void execute_engram_layer_bf16(const EngramHostTable& host_table, const EngramGpuWeights& weights,
                               EngramStageBuffer& stage, std::span<const int32_t> tokens,
                               std::span<const int32_t> prev_tokens, const uint8_t* image_mask_dev,
                               void* x_bf16, void* embed_bf16_ws, void* kv_proj_bf16_ws,
                               void* blas_ws, std::size_t blas_ws_bytes, const gpu::Facts& facts,
                               const gpu::Paths& paths, Stream stream);

void execute_engram_layer_preuploaded_bf16(const EngramHostTable& host_table,
                                           const EngramGpuWeights& weights, const void* raw_dev,
                                           int n_tok, const uint8_t* image_mask_dev, void* x_bf16,
                                           void* embed_bf16_ws, void* kv_proj_bf16_ws,
                                           void* blas_ws, std::size_t blas_ws_bytes,
                                           const gpu::Facts& facts, const gpu::Paths& paths,
                                           Stream stream);

}  // namespace seppia::models::deepseek
