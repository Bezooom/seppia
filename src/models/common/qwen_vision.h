#pragma once

#include "core/memory.h"
#include "models/common/qwen_vision_kernels.h"
#include "models/common/vision.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <type_traits>

namespace seppia::models::qwen_vision {

struct QwenVisionConfig {
    int layers = qwen_vk::k_layers;
    int hidden = qwen_vk::k_hidden;
    int heads = qwen_vk::k_heads;
    int head_dim = qwen_vk::k_head_dim;
    int patch_px = qwen_vk::k_patch_px;
    int merge_size = qwen_vk::k_tile_px / qwen_vk::k_patch_px;
    int mlp_dim = qwen_vk::k_mlp_dim;
    int llm_hidden = qwen_vk::k_llm_hidden;
    int pos_grid = qwen_vk::k_pos_grid;
    float rope_theta = qwen_vk::k_rope_theta;

    static constexpr QwenVisionConfig standard_27l() noexcept { return {}; }
    constexpr bool operator==(const QwenVisionConfig&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<QwenVisionConfig>);
static_assert(!std::is_polymorphic_v<QwenVisionConfig>);

struct VisionPrologueOffsets {
    std::size_t patch_w = 0;
    std::size_t patch_b = 0;
    std::size_t pos = 0;
    std::size_t inv_freq = 0;
};

struct VisionLayerOffsets {
    std::size_t ln1_w = 0;
    std::size_t ln1_b = 0;
    std::size_t ln2_w = 0;
    std::size_t ln2_b = 0;
    std::size_t bqkv = 0;
    std::size_t bo = 0;
    std::size_t bfc = 0;
    std::size_t bproj = 0;
    std::size_t wqkv = 0;
    std::size_t wqkv_scale = 0;
    std::size_t wqkv_row_scale = 0;
    std::size_t wqkv_inv_row_scale = 0;
    std::size_t wo = 0;
    std::size_t wo_scale = 0;
    std::size_t wo_row_scale = 0;
    std::size_t wo_inv_row_scale = 0;
    std::size_t fc = 0;
    std::size_t fc_scale = 0;
    std::size_t fc_row_scale = 0;
    std::size_t fc_inv_row_scale = 0;
    std::size_t proj = 0;
    std::size_t proj_scale = 0;
    std::size_t proj_row_scale = 0;
    std::size_t proj_inv_row_scale = 0;
};

struct VisionEpilogueOffsets {
    std::size_t post_ln_w = 0;
    std::size_t post_ln_b = 0;
    std::size_t proj_in = 0;
    std::size_t proj_in_scale = 0;
    std::size_t proj_in_row_scale = 0;
    std::size_t proj_in_inv_row_scale = 0;
    std::size_t proj_in_bias = 0;
    std::size_t proj_out = 0;
    std::size_t proj_out_scale = 0;
    std::size_t proj_out_row_scale = 0;
    std::size_t proj_out_inv_row_scale = 0;
    std::size_t proj_out_bias = 0;
};

struct VisionWeights {
    gpu::VisionFormat format = gpu::VisionFormat::int8;
    QwenVisionConfig config{};
    vision_host::WeightStorage storage;
    std::array<float, qwen_vk::k_rope_freqs> inv_freq{};
    VisionPrologueOffsets prologue{};
    VisionLayerOffsets layer{};
    VisionEpilogueOffsets epilogue{};
    std::size_t prologue_off = 0;
    std::size_t prologue_bytes = 0;
    std::size_t layers_off = 0;
    std::size_t layer_stride_bytes = 0;
    std::size_t epilogue_off = 0;
    std::size_t epilogue_bytes = 0;
    std::size_t total_bytes = 0;

    bool is_resident() const noexcept { return storage.is_resident(); }
};

bool has_vision_weights(const std::filesystem::path& path);

std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path);

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                  const gpu::Paths& paths, gpu::VisionFormat fmt, Stream stream,
                  bool allow_resident = false,
                  QwenVisionConfig cfg = QwenVisionConfig::standard_27l());

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px);

    gpu::VisionFormat format() const noexcept { return weights_.format; }
    const QwenVisionConfig& config() const noexcept { return weights_.config; }
    bool is_resident() const noexcept { return weights_.is_resident(); }
    std::size_t host_bytes() const noexcept {
        return weights_.is_resident() ? 0 : weights_.total_bytes;
    }
    double last_encode_ms() const noexcept { return last_encode_ms_; }

    static constexpr int padded_tokens(int tokens) noexcept {
        return (tokens + 15) / 16 * 16;
    }

  private:
    Stream stream_ = nullptr;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    VisionWeights weights_;
    vision_host::LayerStreamer streamer_;
    cuda::DeviceBuffer work_;
    cuda::PinnedHost rgb_stage_;
    double last_encode_ms_ = 0.0;
};

}  // namespace seppia::models::qwen_vision
