#pragma once

#include "core/memory.h"
#include "models/common/vision.h"
#include "models/nemochonk/arch.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace seppia::models::nemochonk {

struct VisionLayerOffsets {
    std::size_t ln1_w = 0;
    std::size_t ln2_w = 0;
    std::size_t wq = 0;
    std::size_t wk = 0;
    std::size_t wv = 0;
    std::size_t wo = 0;
    std::size_t w_gate = 0;
    std::size_t w_up = 0;
    std::size_t w_down = 0;
};

struct VisionEpilogueOffsets {
    std::size_t pre_mm_norm_w = 0;
    std::size_t patch_merge_w = 0;
    std::size_t adapter_in_w = 0;
    std::size_t adapter_out_w = 0;
};

struct EncodedVisionImage {
    cuda::DeviceBuffer patch_embeddings;
    int merged_h = 0;
    int merged_w = 0;
    int total_tokens = 0;
};

bool has_vision_weights(const std::filesystem::path& path);

std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path);

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg, int llm_hidden,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                  bool allow_resident = false);

    EncodedVisionImage encode(const uint8_t* rgb, int height_px, int width_px);

    bool is_resident() const noexcept { return storage_.is_resident(); }
    const VisionConfig& config() const noexcept { return cfg_; }
    std::size_t host_bytes() const noexcept { return storage_.is_resident() ? 0 : total_bytes_; }

  private:
    VisionConfig cfg_{};
    int llm_hidden_ = k_hidden;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    Stream stream_ = nullptr;
    vision_host::WeightStorage storage_;
    vision_host::LayerStreamer streamer_;
    std::size_t prologue_off_ = 0;
    std::size_t prologue_bytes_ = 0;
    std::size_t ln_pre_off_ = 0;
    std::size_t layers_off_ = 0;
    std::size_t layer_stride_bytes_ = 0;
    std::size_t epilogue_off_ = 0;
    std::size_t epilogue_bytes_ = 0;
    std::size_t total_bytes_ = 0;
    VisionLayerOffsets layer_off_{};
    VisionEpilogueOffsets epi_off_{};
};

}  // namespace seppia::models::nemochonk
