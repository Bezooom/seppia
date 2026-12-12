#pragma once

#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/common/attr_cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace seppia::kernels {
namespace detail {

static_assert(k_carveout_default == static_cast<int>(cudaSharedmemCarveoutDefault));

inline void apply_cuda_kernel_attr(int, const void* kernel, KernelAttrKind kind, int value) {
    cudaFuncAttribute attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
    switch (kind) {
        case KernelAttrKind::max_dynamic_smem:
            attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
            break;
        case KernelAttrKind::preferred_carveout:
            attr = cudaFuncAttributePreferredSharedMemoryCarveout;
            break;
        case KernelAttrKind::non_portable_cluster:
            attr = cudaFuncAttributeNonPortableClusterSizeAllowed;
            break;
    }
    CUDA_CHECK(cudaFuncSetAttribute(kernel, attr, value));
}

inline void configure_kernel_attrs(const void* kernel, int smem_bytes, int carveout,
                                   bool non_portable_cluster = false) {
    if (kernel == nullptr) return;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    static KernelAttrCache<> cache;
    cache.configure(dev, kernel, smem_bytes, carveout, non_portable_cluster,
                    apply_cuda_kernel_attr);
}

template <int k_cur, int k_max, class Fn>
inline void dispatch_m_step(int m, const char* msg, Fn&& fn) {
    if (m == k_cur) {
        fn(std::integral_constant<int, k_cur>{});
    } else if constexpr (k_cur < k_max) {
        dispatch_m_step<k_cur + 1, k_max>(m, msg, std::forward<Fn>(fn));
    } else {
        SEPPIA_CHECK(false, msg);
    }
}

}  // namespace detail

template <class Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
    if (flag) fn(std::true_type{});
    else fn(std::false_type{});
}

template <int k_min = 1, int k_max = 8, class Fn>
inline void dispatch_m(int m, const char* msg, Fn&& fn) {
    detail::dispatch_m_step<k_min, k_max>(m, msg, std::forward<Fn>(fn));
}

constexpr int pick_persistent_grid(int total_tasks, int tasks_per_cta, int sms,
                                   int max_ctas_per_sm) noexcept {
    const int max_ctas = (total_tasks + tasks_per_cta - 1) / tasks_per_cta;
    if (sms <= 0 || max_ctas <= sms) return max_ctas;
    if ((max_ctas % sms) == 0) {
        const int waves = max_ctas / sms;
        for (int c = (waves < max_ctas_per_sm ? waves : max_ctas_per_sm); c >= 1; --c) {
            if ((waves % c) == 0) return sms * c;
        }
    }
    int c = max_ctas / sms;
    if (c > max_ctas_per_sm) c = max_ctas_per_sm;
    if (c < 1) c = 1;
    return sms * c;
}

constexpr bool has_high_tail(int total, int rows_per_cta, int sms) noexcept {
    if (sms <= 0 || total <= 0 || rows_per_cta <= 0) return false;
    const int blocks = (total + rows_per_cta - 1) / rows_per_cta;
    return ((blocks + sms - 1) / sms) * sms * rows_per_cta > (total * 5) / 4;
}

static_assert(pick_persistent_grid(9216, 8, 82, 4) == 328);
static_assert(pick_persistent_grid(9216, 8, 128, 4) == 384);
static_assert(pick_persistent_grid(9216, 8, 170, 4) == 680);
static_assert(pick_persistent_grid(9216, 8, 188, 4) == 752);
static_assert(pick_persistent_grid(2304, 4, 82, 6) == 492);
static_assert(pick_persistent_grid(2304, 4, 128, 6) == 512);
static_assert(pick_persistent_grid(2304, 4, 170, 6) == 510);
static_assert(pick_persistent_grid(2304, 4, 188, 6) == 564);

inline void set_dynamic_smem_once(const void* kernel, std::size_t smem_bytes,
                                  bool max_carveout = false) {
    SEPPIA_CHECK(smem_bytes <= static_cast<std::size_t>((std::numeric_limits<int>::max)()),
                 "set_dynamic_smem_once: smem_bytes exceeds int range");
    detail::configure_kernel_attrs(
        kernel, static_cast<int>(smem_bytes),
        max_carveout ? static_cast<int>(cudaSharedmemCarveoutMaxShared) : detail::k_carveout_unset);
}

template <class Kernel>
inline void set_dynamic_smem_once(Kernel* kernel, std::size_t smem_bytes,
                                  bool max_carveout = false) {
    set_dynamic_smem_once(reinterpret_cast<const void*>(kernel), smem_bytes, max_carveout);
}

inline void set_smem_carveout_once(const void* kernel,
                                   int carveout = cudaSharedmemCarveoutMaxShared) {
    detail::configure_kernel_attrs(kernel, -1, carveout);
}

template <class Kernel>
inline void set_smem_carveout_once(Kernel* kernel, int carveout = cudaSharedmemCarveoutMaxShared) {
    set_smem_carveout_once(reinterpret_cast<const void*>(kernel), carveout);
}

inline void set_non_portable_cluster_once(const void* kernel) {
    detail::configure_kernel_attrs(kernel, -1, detail::k_carveout_unset, true);
}

template <class Kernel>
inline void set_non_portable_cluster_once(Kernel* kernel) {
    set_non_portable_cluster_once(reinterpret_cast<const void*>(kernel));
}

}  // namespace seppia::kernels
