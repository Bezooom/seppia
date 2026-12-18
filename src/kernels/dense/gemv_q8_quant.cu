#include "core/memory.h"
#include "kernels/dense/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <bool NeedsSum>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_flat_kernel(const __nv_bfloat16* __restrict__ x, int m_rows, int cols, int nblocks,
                            int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m_rows * nblocks;
    if (idx >= total) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

}  // namespace

namespace detail {

Q8ScratchDev q8_scratch_for_current_device(cudaStream_t init_stream) {
    constexpr std::size_t k_qs_bytes = static_cast<std::size_t>(k_q8_max_inputs) * k_q8_max_m *
                                       k_q8_max_blocks * 8 * sizeof(int32_t);
    constexpr std::size_t k_ds_bytes =
        static_cast<std::size_t>(k_q8_max_inputs) * k_q8_max_m * k_q8_max_blocks * sizeof(float2);
    constexpr std::size_t k_base_partial_bytes =
        static_cast<std::size_t>(k_q8_splitk_max_tiles) * k_q8_splitk * 16 * k_max_decode_m *
        sizeof(float);
    constexpr std::size_t k_silu_partial_bytes =
        static_cast<std::size_t>(k_q8_splitk_max_tiles) * k_silu_splitk_max * 32 *
        k_max_decode_m * sizeof(float);
    constexpr std::size_t k_partial_bytes = k_q8_partial_floats * sizeof(float);
    static_assert(k_base_partial_bytes <= k_partial_bytes);
    static_assert(k_silu_partial_bytes <= k_partial_bytes);
    constexpr std::size_t k_done_bytes =
        static_cast<std::size_t>(k_q8_done_max_tiles) * sizeof(uint32_t);
    static std::mutex mu;
    static std::array<cuda::DeviceBuffer, 16> bufs;
    static std::array<std::atomic<std::byte*>, 16> ptrs{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    SEPPIA_CHECK(dev >= 0 && dev < static_cast<int>(bufs.size()), "dense: invalid CUDA device");
    const auto d = static_cast<std::size_t>(dev);
    std::byte* base = ptrs[d].load(std::memory_order_acquire);
    if (base == nullptr) {
        std::lock_guard<std::mutex> lock(mu);
        base = ptrs[d].load(std::memory_order_relaxed);
        if (base == nullptr) {
            cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
            struct RestoreCaptureMode {
                cudaStreamCaptureMode mode;
                bool active;
                ~RestoreCaptureMode() noexcept {
                    if (active) (void)cudaThreadExchangeStreamCaptureMode(&mode);
                }
            } restore{prev_mode, swapped};
            bufs[d] = cuda::DeviceBuffer(k_qs_bytes + k_ds_bytes + k_partial_bytes + k_done_bytes);
            base = static_cast<std::byte*>(bufs[d].data());
            cudaStream_t zstream = init_stream;
            if (zstream != nullptr) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(zstream, &cap_st) == cudaSuccess &&
                    cap_st != cudaStreamCaptureStatusNone) {
                    zstream = nullptr;
                }
            }
            if (zstream != nullptr) {
                CUDA_CHECK(cudaMemsetAsync(base + k_qs_bytes + k_ds_bytes + k_partial_bytes, 0,
                                           k_done_bytes, zstream));
            } else {
                CUDA_CHECK(cudaMemsetAsync(base + k_qs_bytes + k_ds_bytes + k_partial_bytes, 0,
                                           k_done_bytes, nullptr));
                cuda::sync_setup(nullptr);
            }
            ptrs[d].store(base, std::memory_order_release);
        }
    }
    return Q8ScratchDev{
        reinterpret_cast<int32_t*>(base),
        reinterpret_cast<float2*>(base + k_qs_bytes),
        reinterpret_cast<float*>(base + k_qs_bytes + k_ds_bytes),
        reinterpret_cast<uint32_t*>(base + k_qs_bytes + k_ds_bytes + k_partial_bytes)};
}

}  // namespace detail

Q8Scratch q8_1_scratch(int slot) {
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), slot);
    return Q8Scratch{q8.qs, reinterpret_cast<float*>(q8.ds)};
}

void q8_1_prewarm_scratch(Stream stream) {
    (void)q8_scratch_for_current_device(stream);
}

bool can_prepare_q8_1(const weights::Dense& w, int m) noexcept {
    if (!dp4a_eligible(w) && !q8_smallk_eligible(w)) return false;
    const int max_m = (w.layout == weights::DenseLayout::s8tc_16x32 && s8tc_supports_format(w.format))
                          ? k_q8_max_m
                          : k_max_decode_m;
    return m >= 1 && m <= max_m;
}

void prepare_q8_1(const void* x_bf16, int m, int cols, bool needs_sum, Stream stream, int slot) {
    SEPPIA_CHECK(x_bf16 != nullptr, "dense::prepare_q8_1: null input");
    SEPPIA_CHECK(m >= 1 && m <= k_q8_max_m, "dense::prepare_q8_1: m must be in 1..32");
    SEPPIA_CHECK(cols > 0 && (cols & 31) == 0 && (cols >> 5) <= k_q8_max_blocks,
                 "dense::prepare_q8_1: invalid cols");
    const int nblocks = cols >> 5;
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), slot);
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (needs_sum) {
        quantize_x_q8_1_flat_kernel<true>
            <<<qgrid, 128, 0, stream>>>(xp, m, cols, nblocks, q8.qs, q8.ds);
    } else {
        quantize_x_q8_1_flat_kernel<false>
            <<<qgrid, 128, 0, stream>>>(xp, m, cols, nblocks, q8.qs, q8.ds);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
