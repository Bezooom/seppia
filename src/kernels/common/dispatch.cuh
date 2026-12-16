#pragma once

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/attr_cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

namespace seppia::kernels {
namespace detail {

static_assert(k_carveout_default == static_cast<int>(cudaSharedmemCarveoutDefault));

struct StreamCaptureModeGuard {
    cudaStreamCaptureMode prev = cudaStreamCaptureModeGlobal;
    bool active = false;

    explicit StreamCaptureModeGuard(cudaStreamCaptureMode mode) noexcept {
        prev = mode;
        active = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
    }

    ~StreamCaptureModeGuard() noexcept {
        if (active) {
            cudaStreamCaptureMode cur = prev;
            (void)cudaThreadExchangeStreamCaptureMode(&cur);
        }
    }

    StreamCaptureModeGuard(const StreamCaptureModeGuard&) = delete;
    StreamCaptureModeGuard& operator=(const StreamCaptureModeGuard&) = delete;
};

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
    StreamCaptureModeGuard guard(cudaStreamCaptureModeRelaxed);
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

template <class Fn, class... Cs>
inline void bool_pack_step(Fn&& fn, std::tuple<Cs...>) {
    fn(Cs{}...);
}

template <class Fn, class... Cs, class... Rest>
inline void bool_pack_step(Fn&& fn, std::tuple<Cs...>, bool b, Rest... rest) {
    if (b) bool_pack_step(fn, std::tuple<Cs..., std::true_type>{}, rest...);
    else bool_pack_step(fn, std::tuple<Cs..., std::false_type>{}, rest...);
}

}  // namespace detail

inline unsigned blocks_for(std::size_t items, int per_block) {
    const std::size_t n = math::ceil_div(items, static_cast<std::size_t>(per_block));
    SEPPIA_CHECK(n <= std::numeric_limits<unsigned>::max(), "kernels: grid size exceeds UINT_MAX");
    return static_cast<unsigned>(n);
}

template <class Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
    if (flag) fn(std::true_type{});
    else fn(std::false_type{});
}

template <class Fn, class... Bools>
inline void for_bools(Fn&& fn, Bools... bs) {
    detail::bool_pack_step(std::forward<Fn>(fn), std::tuple<>{}, static_cast<bool>(bs)...);
}

template <int k_min = 1, int k_max = 8, class Fn>
inline void dispatch_m(int m, const char* msg, Fn&& fn) {
    detail::dispatch_m_step<k_min, k_max>(m, msg, std::forward<Fn>(fn));
}

constexpr int pick_persistent_grid(int total_tasks, int tasks_per_cta, int sms,
                                   int max_ctas_per_sm) noexcept {
    const int max_ctas = (total_tasks + tasks_per_cta - 1) / tasks_per_cta;
    const int cap = sms * max_ctas_per_sm;
    if (sms <= 0 || max_ctas <= cap) return max_ctas;
    for (int c = max_ctas_per_sm; c >= 1; --c) {
        if ((max_ctas % (sms * c)) == 0) return sms * c;
    }
    if (max_ctas < 2 * cap) return max_ctas;
    return cap;
}

constexpr bool has_high_tail(int total, int rows_per_cta, int sms) noexcept {
    if (sms <= 0 || total <= 0 || rows_per_cta <= 0) return false;
    const int blocks = (total + rows_per_cta - 1) / rows_per_cta;
    return ((blocks + sms - 1) / sms) * sms * rows_per_cta > (total * 5) / 4;
}

static_assert(pick_persistent_grid(9216, 8, 82, 4) == 328);
static_assert(pick_persistent_grid(9216, 8, 128, 4) == 384);
static_assert(pick_persistent_grid(9216, 8, 170, 4) == 1152);
static_assert(pick_persistent_grid(9216, 8, 188, 4) == 1152);
static_assert(pick_persistent_grid(4096, 8, 82, 3) == 246);
static_assert(pick_persistent_grid(4096, 8, 128, 3) == 256);
static_assert(pick_persistent_grid(4096, 8, 188, 3) == 512);
static_assert(pick_persistent_grid(4608, 8, 188, 8) == 576);
static_assert(pick_persistent_grid(6912, 8, 188, 8) == 864);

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
