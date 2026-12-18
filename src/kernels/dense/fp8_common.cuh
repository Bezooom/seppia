#pragma once

#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"

#include <cstdint>

namespace seppia::kernels::dense::fp8_detail {

inline bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

template <class T>
__device__ __forceinline__ T* pdl_coherent(T* ptr) {
    // Empty asm strips kernel-parameter provenance so ptxas emits coherent loads ordered after pdl_wait.
    asm("" : "+l"(ptr));
    return ptr;
}

__device__ __forceinline__ int shared_col_swizzle_64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

__device__ __forceinline__ void cp_async_ca16_zfill(void* smem_dst, const void* gmem_src,
                                                    int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
#else
    auto* d = static_cast<uint8_t*>(smem_dst);
    const auto* s = static_cast<const uint8_t*>(gmem_src);
    for (int i = 0; i < 16; ++i) d[i] = (i < src_bytes) ? s[i] : 0u;
#endif
}

template <int Values>
struct alignas(Values) CodePack {
    static_assert(Values == 8 || Values == 16);
    uint32_t words[Values / 4];
};

template <l2::Evict Evict, int Values>
__device__ __forceinline__ CodePack<Values> load_code_pack(const uint8_t* ptr, uint64_t wpol) {
    CodePack<Values> out{};
    if constexpr (Values == 8) {
        const uint2 v = l2::ld_stream_u2_256b<Evict>(ptr, wpol);
        out.words[0] = v.x;
        out.words[1] = v.y;
    } else {
        const uint4 v = l2::ld_stream_256b<Evict>(ptr, wpol);
        out.words[0] = v.x;
        out.words[1] = v.y;
        out.words[2] = v.z;
        out.words[3] = v.w;
    }
    return out;
}

}  // namespace seppia::kernels::dense::fp8_detail
