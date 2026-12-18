#pragma once

#include "core/memory.h"
#include "core/stream.h"
#include "core/bump.h"
#include "core/checkpoint.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string_view>
#include <vector>

namespace seppia::models::vision_host {

inline constexpr std::size_t k_align_bytes = 256;
inline constexpr std::size_t k_blas_ws_bytes = std::size_t{8} << 20;
inline constexpr std::size_t k_resident_headroom_bytes = std::size_t{1536} << 20;
inline constexpr std::size_t k_weight_group_8bit = 128;
inline constexpr std::size_t k_weight_group_mxfp8 = 32;
inline constexpr std::size_t k_weight_group_int4 = 32;
inline constexpr std::size_t k_weight_group_nvfp4 = 16;

struct WeightStorage {
    cuda::PinnedHost host_pinned;
    std::vector<std::byte> host_fallback;
    cuda::DeviceBuffer device_resident;
    std::size_t total_bytes = 0;

    std::byte* alloc_host(std::size_t bytes, const char* note_reason, bool zero_init = false);
    bool try_promote_resident(Stream stream, std::size_t headroom_bytes = k_resident_headroom_bytes);

    const std::byte* host_base() const noexcept {
        return host_pinned ? static_cast<const std::byte*>(host_pinned.data())
                           : host_fallback.data();
    }
    const std::byte* resident_base() const noexcept {
        return device_resident ? static_cast<const std::byte*>(device_resident.data()) : nullptr;
    }
    bool is_resident() const noexcept { return static_cast<bool>(device_resident); }
};

class LayerStreamer {
  public:
    LayerStreamer();

    void begin_prologue_and_layer0(const WeightStorage& st, std::byte* slot_pro,
                                   std::byte* slot_l0, std::size_t pro_off, std::size_t pro_bytes,
                                   std::size_t layers_off, std::size_t layer_stride_bytes,
                                   Stream compute_stream);
    void finish_prologue(const WeightStorage& st, Stream compute_stream);
    const std::byte* acquire_layer(const WeightStorage& st, int i, int num_layers,
                                   std::byte* slots[2], std::size_t layers_off,
                                   std::size_t layer_stride_bytes, Stream compute_stream);
    void release_layer(const WeightStorage& st, int i, Stream compute_stream);
    const std::byte* acquire_epilogue(const WeightStorage& st, int num_layers,
                                      std::byte* stage_base, std::size_t ep_off,
                                      std::size_t ep_bytes, Stream compute_stream);
    void finish_epilogue(const WeightStorage& st, Stream compute_stream);

  private:
    cuda::OwnedStream copy_stream_;
    std::array<cuda::Event, 2> h2d_done_;
    std::array<cuda::Event, 2> compute_done_;
    cuda::Event epilogue_done_;
    bool epilogue_recorded_ = false;
};

std::size_t matrix_bytes(std::size_t rows, std::size_t cols, gpu::VisionFormat fmt) noexcept;
std::size_t alloc_off(Bump& b, std::size_t bytes) noexcept;

const checkpoint::TensorInfo* find_first(const checkpoint::Bundle& b,
                                         std::initializer_list<std::string_view> names) noexcept;
const checkpoint::TensorInfo& require_first(const checkpoint::Bundle& b,
                                            std::initializer_list<std::string_view> names,
                                            const char* prefix);
std::vector<float> read_f32(const checkpoint::Bundle& b,
                            std::initializer_list<std::string_view> names,
                            std::size_t expected_numel, const char* prefix);
void copy_f32_padded(std::byte* base, std::size_t off, const std::vector<float>& vals,
                     std::size_t padded_count) noexcept;

void quantize_row_8bit(const float* src, std::size_t cols, gpu::VisionFormat fmt, uint8_t* dst,
                       float* out_scales) noexcept;
void quantize_row_fp8_per_row(const float* src, std::size_t cols, uint8_t* dst,
                              float& out_row_scale) noexcept;
void quantize_row_mxfp8(const float* src, std::size_t cols, uint8_t* dst, uint8_t* out_ue8m0,
                        float& out_row_scale, float& out_inv_row_scale) noexcept;
void quantize_row_nvfp4(const float* src, std::size_t cols, uint8_t* dst, uint8_t* out_e4m3_scales,
                        float& out_row_scale, float& out_inv_row_scale) noexcept;
void quantize_row_int4(const float* src, std::size_t cols, uint8_t* dst, float* out_group_scales,
                       float& out_row_scale, float& out_inv_row_scale) noexcept;

void pack_matrix(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                 std::size_t src_rows, std::size_t src_cols, std::size_t dst_rows,
                 std::size_t dst_cols, gpu::VisionFormat fmt, std::byte* dst_w, float* dst_scale,
                 float* dst_row_scale, float* dst_inv_row_scale, const char* prefix);

void run_parallel_load(int num_layers, const std::function<void(int)>& load_layer,
                       const std::function<void()>& load_epilogue);

}
