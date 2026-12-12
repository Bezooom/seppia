#include "core/cuda_check.h"
#include "kernels/attn/seal_codec.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::test {
namespace {

template <int SmemRows>
__global__ void seal_viterbi_b2_test_kernel(const float* __restrict__ z_in,
                                            uint32_t* __restrict__ out_words,
                                            int num_vecs) {
    const int vec = static_cast<int>(blockIdx.x);
    if (vec >= num_vecs) return;
    const int lane = static_cast<int>(threadIdx.x);
    __shared__ __align__(16) char smem[kernels::attn::detail::seal_viterbi_b2_smem_bytes<SmemRows>()];
    float z_lane[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        z_lane[e] =
            z_in[static_cast<std::size_t>(vec) * 128u + static_cast<std::size_t>(4 * lane + e)];
    }
    float cb_f[32];
    kernels::attn::detail::seal_precompute_cb_f32_b2(cb_f, lane);
    kernels::attn::detail::seal_viterbi_warp_b2<SmemRows>(
        z_lane, cb_f, out_words + static_cast<std::size_t>(vec) * 8u, smem, lane);
}

__global__ void seal_lut_test_kernel(uint16_t* __restrict__ out_f16) {
    __shared__ uint16_t s_lut[kernels::attn::detail::k_seal_lut_entries];
    const int tid = static_cast<int>(threadIdx.x);
    kernels::attn::detail::fill_seal_lut(s_lut, tid, 32);
    __syncthreads();
    for (int base = 0; base < 1024; base += 32) {
        const uint32_t w = static_cast<uint32_t>(base + tid);
        out_f16[w] = kernels::attn::detail::read_seal_lut(s_lut, w);
    }
}

}  // namespace

void launch_seal_lut_table(uint16_t* out_dev, cudaStream_t stream) {
    seal_lut_test_kernel<<<1, 32, 0, stream>>>(out_dev);
    CUDA_CHECK(cudaGetLastError());
}

void launch_seal_viterbi_b2_80(const float* z_dev, uint32_t* out_dev, int num_vecs,
                               cudaStream_t stream) {
    if (num_vecs <= 0) return;
    seal_viterbi_b2_test_kernel<80><<<static_cast<unsigned int>(num_vecs), 32, 0, stream>>>(
        z_dev, out_dev, num_vecs);
    CUDA_CHECK(cudaGetLastError());
}

void launch_seal_viterbi_b2_128(const float* z_dev, uint32_t* out_dev, int num_vecs,
                                cudaStream_t stream) {
    if (num_vecs <= 0) return;
    seal_viterbi_b2_test_kernel<128><<<static_cast<unsigned int>(num_vecs), 32, 0, stream>>>(
        z_dev, out_dev, num_vecs);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::test
