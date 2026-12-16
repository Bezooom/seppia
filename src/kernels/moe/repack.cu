#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * sizeof(BlockIQ4_XS));
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * sizeof(BlockQ4_K));
static_assert(sizeof(MoeS8tcTileQ2_K) == 16u * sizeof(BlockQ2_K));
static_assert(sizeof(MoeS8tcTileQ3_K) == 16u * sizeof(BlockQ3_K));

template <ExpertFormat k_fmt>
__global__ void __launch_bounds__(128, 2)
repack_s8tc_inplace_kernel(uint8_t* data, int n_sb) {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k ||
                  k_fmt == ExpertFormat::q2_k || k_fmt == ExpertFormat::q3_k);
    using TileT = MoeS8tcTile<k_fmt>;
    constexpr std::size_t k_blk_bytes = moe_s8tc_block_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t smem[];

    const std::size_t row_bytes = static_cast<std::size_t>(n_sb) * k_blk_bytes;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(k_moe_s8tc_tile_rows) * row_bytes;
    const std::size_t strip_idx =
        static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(gridDim.x) +
        static_cast<std::size_t>(blockIdx.x);
    uint8_t* strip_ptr = data + strip_idx * strip_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t n_u4 = strip_bytes >> 4;
    const auto* src_u4 = reinterpret_cast<const uint4*>(strip_ptr);
    auto* smem_u4 = reinterpret_cast<uint4*>(smem);
    for (std::size_t i = static_cast<std::size_t>(tid); i < n_u4; i += 128u) {
        smem_u4[i] = src_u4[i];
    }
    // Fence SMEM staging before overwriting global memory in place.
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_tiles = reinterpret_cast<TileT*>(strip_ptr);

    for (int sb = warp; sb < n_sb; sb += 4) {
        const std::size_t sb_off = static_cast<std::size_t>(sb) * k_blk_bytes;
        s8tc_repack_lane<k_fmt>(smem, row_bytes, sb_off, lane, dst_tiles + sb);
    }
}

}  // namespace

void repack_s8tc_inplace(void* data, int experts, int rows, int cols, ExpertFormat format,
                         cudaStream_t stream) {
    SEPPIA_CHECK(data != nullptr, "moe::repack_s8tc_inplace: null data");
    SEPPIA_CHECK(experts > 0, "moe::repack_s8tc_inplace: experts must be > 0");
    SEPPIA_CHECK(supports_moe_s8tc(format, rows, cols),
                 "moe::repack_s8tc_inplace: unsupported format or shape");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(data) & 15u) == 0u,
                 "moe::repack_s8tc_inplace: data must be 16-byte aligned");

    const int n_strips = rows / k_moe_s8tc_tile_rows;
    const int n_sb = cols / k_moe_s8tc_tile_cols;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(k_moe_s8tc_tile_rows) * static_cast<std::size_t>(n_sb) *
        moe_s8tc_block_bytes(format);
    const dim3 grid(static_cast<unsigned>(n_strips), static_cast<unsigned>(experts));
    auto* ptr = static_cast<uint8_t*>(data);

    dispatch_moe_s8tc_fmt(format, [&](auto fmt_tag) {
        repack_s8tc_inplace_kernel<std::decay_t<decltype(fmt_tag)>::value>
            <<<grid, 128, strip_bytes, stream>>>(ptr, n_sb);
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
