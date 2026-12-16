#pragma once

#include "kernels/common/iq_grids.h"
#include "seppia/weights.h"

#include <cstdint>

#ifdef __CUDACC__

namespace seppia::kernels::iq_dev {

[[maybe_unused]] static __device__ const uint8_t k_kmask_iq2xs[8] = {SEPPIA_IQ_KMASK_IQ2XS_INIT};
[[maybe_unused]] static __device__ const uint8_t k_ksigns_iq2xs[128] = {
    SEPPIA_IQ_KSIGNS_IQ2XS_INIT};
[[maybe_unused]] static __device__ const uint64_t k_iq2xxs_grid[256] = {
    SEPPIA_IQ_IQ2XXS_GRID_INIT};
[[maybe_unused]] static __device__ const uint64_t k_iq2xs_grid[512] = {SEPPIA_IQ_IQ2XS_GRID_INIT};
[[maybe_unused]] static __device__ const uint64_t k_iq2s_grid[1024] = {SEPPIA_IQ_IQ2S_GRID_INIT};
[[maybe_unused]] static __device__ const uint32_t k_iq3xxs_grid[256] = {
    SEPPIA_IQ_IQ3XXS_GRID_INIT};
[[maybe_unused]] static __device__ const uint32_t k_iq3s_grid[512] = {SEPPIA_IQ_IQ3S_GRID_INIT};
[[maybe_unused]] static __device__ const uint32_t k_iq1s_grid[2048] = {SEPPIA_IQ_IQ1S_GRID_INIT};

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void stage_iq_grid_smem(uint32_t* smem, int tid, int nthreads) {
    if constexpr (Fmt == weights::DenseFormat::iq3_xxs) {
        for (int i = tid; i < 256; i += nthreads) smem[i] = __ldg(k_iq3xxs_grid + i);
    } else if constexpr (Fmt == weights::DenseFormat::iq3_s) {
        for (int i = tid; i < 512; i += nthreads) smem[i] = __ldg(k_iq3s_grid + i);
    }
}

}  // namespace seppia::kernels::iq_dev

#endif
