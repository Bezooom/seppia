#pragma once

#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

namespace detail {
[[noreturn]] void throw_oob(const char* op, std::int64_t r0, std::int64_t n, int rows);
[[noreturn]] void throw_bad_view(std::size_t got_bytes, std::size_t want_bytes);
}

template <class T>
struct Tensor {
    T* data = nullptr;
    int rows = 0;
    int cols = 0;

    constexpr bool empty() const noexcept { return rows <= 0 || cols <= 0; }
    constexpr bool has_data() const noexcept { return data != nullptr; }
    constexpr std::size_t numel() const noexcept { return std::size_t(rows) * std::size_t(cols); }
    constexpr std::size_t bytes() const noexcept { return numel() * sizeof(T); }
    constexpr T* row(int r) const noexcept { return data + std::size_t(r) * std::size_t(cols); }

    Tensor<T> slice(int r0, int n) const {
        if (r0 < 0 || n < 0 || r0 > rows || n > rows - r0) [[unlikely]] {
            detail::throw_oob("Tensor::slice", r0, n, rows);
        }
        return {(data == nullptr || n == 0) ? nullptr : row(r0), n, cols};
    }

    template <class U>
    Tensor<U> view_as(int r, int c) const {
        if (r < 0 || c < 0 || rows < 0 || cols < 0) [[unlikely]] detail::throw_bad_view(0, 0);
        const std::size_t want = std::size_t(r) * std::size_t(c) * sizeof(U);
        if (want != bytes()) [[unlikely]] detail::throw_bad_view(bytes(), want);
        return {reinterpret_cast<U*>(data), r, c};
    }

    template <class U = T, std::enable_if_t<!std::is_const_v<U>, int> = 0>
    constexpr operator Tensor<const U>() const noexcept {
        return {data, rows, cols};
    }
};

static_assert(std::is_trivially_copyable_v<Tensor<__nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<Tensor<__nv_bfloat16>>);

struct CodedTensor {
    const void* codes = nullptr;
    const void* scales = nullptr;
    const void* zeros = nullptr;
    const std::int32_t* row_map = nullptr;
    int rows = 0;
    int cols = 0;
    int group_elems = 0;
    weights::DenseFormat format = weights::DenseFormat::bf16;
    uint8_t exl3_bits = 0;
    uint8_t exl3_codebook = 0;
    uint8_t exl3_flags = 0;
    weights::DenseLayout layout = weights::DenseLayout::row_major;
    const std::int32_t* strip_map = nullptr;
    int map_strips = 0;
    float global_scale = 1.0f;

    constexpr bool empty() const noexcept { return rows <= 0 || cols <= 0; }
    constexpr bool has_data() const noexcept { return codes != nullptr; }
    constexpr weights::Dense view() const noexcept {
        return {codes, scales, zeros, row_map, rows, cols, group_elems, format,
                exl3_bits, exl3_codebook, exl3_flags, layout, strip_map, map_strips, global_scale};
    }
    static constexpr CodedTensor from(const weights::Dense& dense) noexcept {
        return {dense.data, dense.scales, dense.zeros, dense.row_map, dense.rows, dense.cols,
                dense.group_elems, dense.format, dense.exl3_bits, dense.exl3_codebook,
                dense.exl3_flags, dense.layout, dense.strip_map, dense.map_strips,
                dense.global_scale};
    }
};

static_assert(std::is_trivially_copyable_v<CodedTensor>);
static_assert(!std::is_polymorphic_v<CodedTensor>);
static_assert(sizeof(CodedTensor) == sizeof(weights::Dense));

}
