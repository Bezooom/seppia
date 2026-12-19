#pragma once

#include "core/os.h"
#include "models/nemochonk/arch.h"
#include "seppia/memory_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace seppia::models::nemochonk {

inline constexpr std::array<float, 28> k_moe_miss_weights = {
    1.412f, 1.412f, 1.412f, 1.353f, 1.324f, 1.265f, 1.059f, 1.059f, 1.059f, 1.059f,
    1.059f, 1.059f, 0.941f, 0.941f, 0.941f, 0.941f, 0.941f, 0.941f, 0.941f, 0.941f,
    0.824f, 0.824f, 0.824f, 0.824f, 0.735f, 0.735f, 0.735f, 0.735f,
};

struct MoeSpillSlotPlan {
    bool is_spilled = false;
    int floor_slots = 0;
    std::vector<int> layer_vram_slots;
    std::vector<int> layer_fetch_scratch_slots;
};

struct alignas(4096) RepackedMxfp4Header {
    char magic[8]{'S', 'P', 'M', 'X', 'F', 'P', '4', '\0'};
    uint32_t version = 1;
    uint32_t num_layers = 0;
    uint32_t experts = 0;
    uint32_t reserved = 0;
    uint64_t fingerprint = 0;
    uint64_t blocks_hash = 0;
    uint64_t w1_stride_bytes = 0;
    uint64_t w2_stride_bytes = 0;
    uint64_t w2_plane_offset_bytes = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t total_file_bytes = 0;
    uint8_t pad[4096 - 80]{};
};
static_assert(sizeof(RepackedMxfp4Header) == 4096);

std::string repacked_mxfp4_cache_filename(uint64_t fingerprint);

bool validate_repacked_mxfp4_header(const os::MappedFile& mf,
                                    const RepackedMxfp4Header& want) noexcept;

std::vector<std::filesystem::path> repacked_mxfp4_cache_dirs(
    const std::filesystem::path& model_path, const std::filesystem::path& qcache_dir);

std::optional<os::MappedFile> find_repacked_mxfp4_cache(
    const std::filesystem::path& model_path, const std::filesystem::path& qcache_dir,
    const RepackedMxfp4Header& want) noexcept;

std::filesystem::path choose_repack_cache_dir(const std::filesystem::path& model_path,
                                              const std::filesystem::path& qcache_dir,
                                              std::size_t total_file_bytes);

MoeSpillSlotPlan resolve_moe_spill_slots(const gpu::MemoryPlan& plan, const Schedule& schedule,
                                         int num_experts, int top_k);

void reorder_updates_bf16(const uint16_t* src, uint16_t* dst, int n_heads, int num_updates,
                          int head_dim, int cols);

void reorder_updates_f32(const float* src, float* dst, int n_heads, int num_updates, int head_dim,
                         int cols);

void concat_gdp_conv1d_f32(const float* q_conv, const float* k_conv, const float* v_conv,
                           float* dst, int n_heads, int qk_dim, int v_dim, int num_updates,
                           int conv_k);

void wide_read_from_logit(const float* logits, float* out, int n);

void wide_write_from_logit(const float* logits, float* out, int n);

void wide_mix_from_retention_logit(const float* logits, float* out, int n, float max_forget);

void wide_mix_from_gguf_matrix(const float* mat3x3, float* out_diag3);

void gdp_neg_exp_a_log(const float* a_log, float* out, int n);

void repack_mxfp4_even_odd_to_split_half(const uint8_t* w_u8, const uint8_t* scale_e8m0,
                                         void* dst_blocks, int rows, int cols);

void quantize_bf16_mxfp8(const uint16_t* w_bf16, const float* qscale_f32_or_null, uint8_t* dst_fp8,
                         uint8_t* dst_e8m0, int rows, int cols);

void pack_bf16_to_q8_0_host(const uint16_t* w_bf16, int8_t* dst_qs, uint16_t* dst_ds, int rows,
                            int cols);

void pack_f32_to_q6_k_host(const float* src, void* dst_blocks, int rows, int cols);

void pack_bf16_to_q6_k_host(const uint16_t* w_bf16, void* dst_blocks, int rows, int cols);

void pack_q8_0_to_q6_k_host(const void* src_q8_0, void* dst_blocks, int rows, int cols);

void dequant_f8_e4m3_to_bf16(const uint8_t* w_fp8, const float* qscale_f32, uint16_t* dst_bf16,
                             int rows, int cols);

void swizzle_mxfp8_scales_host(const uint8_t* linear_e8m0, uint8_t* swizzled_e8m0, int rows,
                               int cols);

}  // namespace seppia::models::nemochonk
