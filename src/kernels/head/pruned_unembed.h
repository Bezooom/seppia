#pragma once

#include "core/math.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head::pruned {

inline constexpr int k_hidden = 2304;
inline constexpr int k_max_hidden = 2304;
inline constexpr int k_max_rows = 8;
inline constexpr int k_max_top_k = 64;
inline constexpr int k_words_per_plane = k_hidden / 32;
inline constexpr int k_k_tiles = k_hidden / 256;
inline constexpr int k_max_k_tiles = k_max_hidden / 256;
inline constexpr int k_max_ctas = 512;
inline constexpr std::size_t k_align_bytes = 256;

enum class MmaMode : uint8_t {
    auto_select = 0,
    b1_xor = 1,
    s8 = 2,
};

constexpr int default_pass1_ctas(int sms, MmaMode mma_mode = MmaMode::auto_select) noexcept {
    if (sms <= 0) return 164;
    const int n =
        (mma_mode == MmaMode::b1_xor && sms * 2 > 164) ? sms : (sms * 2);
    return n < k_max_ctas ? n : k_max_ctas;
}

constexpr MmaMode default_mma_mode(int cc_major) noexcept {
    return cc_major >= 10 ? MmaMode::s8 : MmaMode::b1_xor;
}

static_assert(k_hidden == 2304 && (k_hidden % 256) == 0);
static_assert(k_words_per_plane == 72 && k_k_tiles == 9);

constexpr bool is_supported_cols(int cols) noexcept { return cols == 2048 || cols == 2304; }

constexpr bool supports_format(
    weights::DenseFormat fmt,
    weights::DenseLayout layout = weights::DenseLayout::row_major) noexcept {
    using F = weights::DenseFormat;
    if (layout == weights::DenseLayout::s8tc_16x32) {
        switch (fmt) {
            case F::q4_0:
            case F::q5_0:
            case F::q8_0:
            case F::q3_k:
            case F::q4_k:
            case F::q5_k:
            case F::q6_k:
            case F::iq4_nl:
            case F::iq4_xs:
                return true;
            case F::bf16:
            case F::fp8:
            case F::int8:
            case F::int4:
            case F::q2_k:
            case F::mxfp4:
            case F::exl3:
            case F::mxfp8:
            case F::mxfp8_block32:
            case F::nvfp4:
            case F::fp8_block:
            case F::q4_1:
            case F::q5_1:
            case F::q2_0:
            case F::iq1_s:
            case F::iq1_m:
            case F::iq2_xxs:
            case F::iq2_xs:
            case F::iq2_s:
            case F::iq3_xxs:
            case F::iq3_s:
                return false;
        }
        return false;
    }
    if (layout != weights::DenseLayout::row_major) return false;
    switch (fmt) {
        case F::bf16:
        case F::fp8:
        case F::int8:
        case F::int4:
        case F::q4_0:
        case F::q5_0:
        case F::q8_0:
        case F::q2_k:
        case F::q3_k:
        case F::q4_k:
        case F::q5_k:
        case F::q6_k:
        case F::iq4_nl:
        case F::iq4_xs:
        case F::mxfp4:
            return true;
        case F::exl3:
        case F::mxfp8:
        case F::mxfp8_block32:
        case F::nvfp4:
        case F::fp8_block:
        case F::q4_1:
        case F::q5_1:
        case F::q2_0:
        case F::iq1_s:
        case F::iq1_m:
        case F::iq2_xxs:
        case F::iq2_xs:
        case F::iq2_s:
        case F::iq3_xxs:
        case F::iq3_s:
            return false;
    }
    return false;
}

constexpr bool supports_weights(const weights::Dense& w) noexcept {
    if (w.data == nullptr || w.rows <= 0 || !is_supported_cols(w.cols) ||
        w.row_map != nullptr || !supports_format(w.format, w.layout)) {
        return false;
    }
    const weights::FormatSpec spec = weights::dense_spec(w.format);
    if (w.format != weights::DenseFormat::nvfp4 && w.global_scale != 1.0f) return false;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        return w.scales == nullptr;
    }
    if (w.format == weights::DenseFormat::int4) {
        return w.scales != nullptr && w.group_elems == 128;
    }
    if (w.format == weights::DenseFormat::q8_0) {
        return true;
    }
    return spec.needs_scales ? (w.scales != nullptr) : (w.scales == nullptr);
}

struct IndexBytes {
    std::size_t plane01_bytes = 0;
    std::size_t plane2_bytes = 0;
    std::size_t plane3_bytes = 0;
    std::size_t meta01_bytes = 0;
    std::size_t meta2_bytes = 0;
    std::size_t meta3_bytes = 0;
    std::size_t mu_bytes = 0;
    std::size_t total_bytes = 0;
};

struct Index {
    uint32_t* plane01 = nullptr;
    uint32_t* plane2 = nullptr;
    uint32_t* plane3 = nullptr;
    float* meta01 = nullptr;
    float* meta2 = nullptr;
    uint32_t* r2_w = nullptr;
    uint32_t* r3_w = nullptr;
    float* meta3 = nullptr;
    float* mu = nullptr;
    double* mu_acc = nullptr;
    int rows = 0;
    int cols = 0;
    int pass1_ctas = 0;
    MmaMode mma_mode = MmaMode::auto_select;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
};

struct Handle {
    Index index{};
    Workspace ws{};
    weights::Dense weights{};
    bool ready = false;
};

struct Stats {
    uint32_t surv2_rows = 0;
    uint32_t surv3_rows = 0;
    uint32_t surv4_rows = 0;
    uint32_t total_rows = 0;
};

static_assert(std::is_trivially_copyable_v<IndexBytes>);
static_assert(std::is_trivially_copyable_v<Index>);
static_assert(std::is_trivially_copyable_v<Workspace>);
static_assert(std::is_trivially_copyable_v<Handle>);
static_assert(std::is_trivially_copyable_v<Stats>);

constexpr IndexBytes index_bytes(int rows, int cols = k_hidden) noexcept {
    if (rows <= 0 || !is_supported_cols(cols)) return IndexBytes{};
    const std::size_t v = static_cast<std::size_t>(rows);
    const std::size_t v16 = math::align_up(v, static_cast<std::size_t>(16));
    const std::size_t words_per_plane = static_cast<std::size_t>(cols / 32);
    const std::size_t p01 =
        math::align_up(v16 * 2 * words_per_plane * sizeof(uint32_t), k_align_bytes);
    const std::size_t p1 = math::align_up(v * words_per_plane * sizeof(uint32_t), k_align_bytes);
    const std::size_t m4 = math::align_up(v * 4 * sizeof(float), k_align_bytes);
    const std::size_t m2 = math::align_up(v * 2 * sizeof(float), k_align_bytes);
    const std::size_t m1 = math::align_up(v * sizeof(float), k_align_bytes);
    const std::size_t rw = math::align_up(v * sizeof(uint32_t), k_align_bytes);
    const std::size_t mu_b =
        math::align_up(static_cast<std::size_t>(cols) * sizeof(float), k_align_bytes);
    const std::size_t acc_b =
        math::align_up(static_cast<std::size_t>(cols) * sizeof(double), k_align_bytes);
    return IndexBytes{p01, p1, p1, m2, m1, m4, mu_b,
                      p01 + 2 * p1 + m4 + m2 + m1 + 2 * rw + mu_b + acc_b};
}

inline constexpr std::size_t k_bplanes_bytes =
    static_cast<std::size_t>(k_max_rows) * 2 * k_max_k_tiles * 32 * 2 * sizeof(uint32_t);

inline constexpr std::size_t k_header_bytes = math::align_up(
    k_bplanes_bytes +
        sizeof(float) * (6 * k_max_rows + k_max_rows * k_max_ctas + k_max_rows * k_max_top_k) +
        sizeof(uint64_t) * k_max_rows +
        sizeof(int32_t) * (k_max_rows + k_max_rows * k_max_ctas + k_max_rows * k_max_top_k) +
        sizeof(uint32_t) * 16,
    k_align_bytes);

constexpr std::size_t workspace_bytes(int max_m, int rows) noexcept {
    if (max_m <= 0 || max_m > k_max_rows || rows <= 0) return 0;
    const std::size_t v = static_cast<std::size_t>(rows);
    const std::size_t est =
        math::align_up(static_cast<std::size_t>(max_m) * v * sizeof(float), k_align_bytes);
    const std::size_t surv_rows = math::align_up(3 * v * sizeof(int32_t), k_align_bytes);
    const std::size_t surv_masks = math::align_up(3 * v * sizeof(uint8_t), k_align_bytes);
    const std::size_t topk_elems = static_cast<std::size_t>(max_m) * k_max_ctas * k_max_top_k;
    const std::size_t topk_vals = math::align_up(topk_elems * sizeof(float), k_align_bytes);
    const std::size_t topk_ids = math::align_up(topk_elems * sizeof(int32_t), k_align_bytes);
    return k_header_bytes + est + surv_rows + surv_masks + topk_vals + topk_ids;
}

constexpr std::size_t reserve_bytes(int rows, int cols = k_hidden) noexcept {
    return index_bytes(rows, cols).total_bytes + workspace_bytes(k_max_rows, rows);
}

inline Index bind_index(void* base, std::size_t bytes, int rows, int cols = k_hidden, int sms = 0,
                        MmaMode mma_mode = MmaMode::auto_select) noexcept {
    const IndexBytes b = index_bytes(rows, cols);
    if (!base || b.total_bytes == 0 || bytes < b.total_bytes) return Index{};
    auto* p = static_cast<uint8_t*>(base);
    const std::size_t rw = math::align_up(static_cast<std::size_t>(rows) * sizeof(uint32_t),
                                          k_align_bytes);
    Index idx{};
    idx.plane01 = reinterpret_cast<uint32_t*>(p);
    p += b.plane01_bytes;
    idx.plane2 = reinterpret_cast<uint32_t*>(p);
    p += b.plane2_bytes;
    idx.plane3 = reinterpret_cast<uint32_t*>(p);
    p += b.plane3_bytes;
    idx.meta01 = reinterpret_cast<float*>(p);
    p += b.meta01_bytes;
    idx.meta2 = reinterpret_cast<float*>(p);
    p += b.meta2_bytes;
    idx.r2_w = reinterpret_cast<uint32_t*>(p);
    p += rw;
    idx.r3_w = reinterpret_cast<uint32_t*>(p);
    p += rw;
    idx.meta3 = reinterpret_cast<float*>(p);
    p += b.meta3_bytes;
    idx.mu = reinterpret_cast<float*>(p);
    p += b.mu_bytes;
    idx.mu_acc = reinterpret_cast<double*>(p);
    idx.rows = rows;
    idx.cols = cols;
    idx.pass1_ctas = (sms > 0 && mma_mode != MmaMode::auto_select)
                         ? default_pass1_ctas(sms, mma_mode)
                         : 0;
    idx.mma_mode = mma_mode;
    return idx;
}

void build(const weights::Dense& w, const Index& idx, Stream stream);

void argmax(const void* x_bf16, int m, const weights::Dense& w, const Index& idx, int32_t* out,
            const Workspace& ws, Stream stream, Stats* stats_dev = nullptr, float softcap = 30.0f);

void topk(const void* x_bf16, int m, int top_k, const weights::Dense& w, const Index& idx,
          int32_t* ids_out, float* vals_out, const Workspace& ws, Stream stream,
          Stats* stats_dev = nullptr, bool round_bf16_out = true);

}  // namespace seppia::kernels::head::pruned
