#pragma once

#include "core/memory.h"
#include "models/common/vision.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/probe.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace seppia::models::deepseek {

namespace vk {

void patchify_rgb_gray_pad(const uint8_t* rgb_dev, int src_h, int src_w, int patch_size,
                           int grid_h, int grid_w, void* patches_bf16, int32_t* hpos_out,
                           int32_t* wpos_out, Stream stream);

void vit_attention_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16, int tokens,
                        int heads, int head_dim, void* out_bf16, Stream stream);

void vit_swiglu_bf16(const void* gate_up_bf16, int tokens, int inter, void* out_bf16,
                     Stream stream);

void vit_spatial_merge_3x3(const void* in_bf16, int grid_h, int grid_w, int hidden,
                           void* out_bf16, Stream stream);

void vit_gelu_bf16(const void* in_bf16, int count, void* out_bf16, Stream stream);

void vit_pack_image_tokens(const void* merged_bf16, int llm_h, int llm_w, int llm_hidden,
                           const void* img_start_bf16, const void* img_newline_bf16,
                           const void* img_end_bf16, void* out_bf16, Stream stream);

}  // namespace vk

struct VisionLayerLayout {
    std::size_t ln1_w = 0;
    std::size_t ln2_w = 0;
    std::size_t wqkv = 0;
    std::size_t wo = 0;
    std::size_t w_gate_up = 0;
    std::size_t w_down = 0;
};

struct VisionEpilogueLayout {
    std::size_t post_ln_w = 0;
    std::size_t aligner_fc1 = 0;
    std::size_t aligner_fc2 = 0;
    std::size_t img_start = 0;
    std::size_t img_newline = 0;
    std::size_t img_end = 0;
};

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg, int llm_hidden,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                  bool allow_resident = false);
    ~VisionEncoder() noexcept = default;
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px);

    bool loaded() const noexcept { return has_weights_; }
    bool is_resident() const noexcept { return storage_.is_resident(); }
    const VisionConfig& config() const noexcept { return cfg_; }
    std::size_t host_bytes() const noexcept { return is_resident() ? 0 : total_bytes_; }

  private:
    VisionConfig cfg_{};
    int llm_hidden_ = k_hidden_dim;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    Stream stream_ = nullptr;
    vision_host::WeightStorage storage_;
    vision_host::LayerStreamer streamer_;
    std::size_t prologue_off_ = 0;
    std::size_t prologue_bytes_ = 0;
    std::size_t layers_off_ = 0;
    std::size_t layer_stride_bytes_ = 0;
    std::size_t epilogue_off_ = 0;
    std::size_t epilogue_bytes_ = 0;
    std::size_t total_bytes_ = 0;
    VisionLayerLayout layer_off_{};
    VisionEpilogueLayout epi_off_{};
    bool has_weights_ = false;
};

}  // namespace seppia::models::deepseek
