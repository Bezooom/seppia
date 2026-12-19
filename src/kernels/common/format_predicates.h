#pragma once

#include "kernels/common/expert_types.h"
#include "kernels/common/s8tc_moe_layout.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels {

inline constexpr int k_wgemm_q8_tn = 128;

constexpr int wgemm_q8_k_align(ExpertFormat fmt) noexcept {
    switch (fmt) {
        case ExpertFormat::q8_0:
        case ExpertFormat::iq4_nl:
        case ExpertFormat::mxfp4:
            return 128;
        case ExpertFormat::iq4_xs:
        case ExpertFormat::q4_k:
        case ExpertFormat::q5_k:
        case ExpertFormat::q6_k:
        case ExpertFormat::q3_k:
            return 256;
        default:
            return 0;
    }
}

constexpr bool wgemm_q8_supported_shape(ExpertFormat fmt, GateUpLayout layout, bool is_up, int m,
                                        int n, int k, bool is_swiglu = true) noexcept {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    if (is_up) {
        if (layout == GateUpLayout::nongated) {
            if (fmt != ExpertFormat::mxfp4 || is_swiglu) return false;
        } else if (!is_swiglu) {
            return false;
        }
    }
    const int k_align = wgemm_q8_k_align(fmt);
    if (k_align == 0) return false;
    return (k % k_align) == 0 && (n % k_wgemm_q8_tn) == 0;
}

constexpr bool supports_s8tc_decode_shape(ExpertFormat w13_fmt, ExpertFormat w2_fmt,
                                          GateUpLayout gate_up, int m, int hidden, int inter,
                                          int experts, int top_k, bool is_swiglu = true) noexcept {
    if (m <= 1 || m > 64) return false;
    if (gate_up == GateUpLayout::nongated || !is_swiglu) return false;
    if (hidden <= 0 || inter <= 0 || experts <= 0 || top_k <= 0) return false;
    if (m * top_k > 512 || (inter % 32) != 0) return false;
    return supports_moe_s8tc_gate_up(w13_fmt, gate_up, inter, hidden) &&
           supports_moe_s8tc(w2_fmt, hidden, inter);
}

inline bool is_split_q8_0_weight(const weights::Dense& w) noexcept {
    return w.format == weights::DenseFormat::q8_0 && w.layout == weights::DenseLayout::row_major &&
           w.scales != nullptr && w.row_map == nullptr && w.data != nullptr &&
           (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u;
}

inline bool supports_q8_tc_gemm_shape(const weights::Dense& w, const gpu::Facts& facts) noexcept {
    if (facts.cc_major < 8) return false;
    if (w.format != weights::DenseFormat::q8_0 || w.layout != weights::DenseLayout::row_major) {
        return false;
    }
    if (w.row_map != nullptr || w.zeros != nullptr || w.group_elems != 0 || w.data == nullptr) {
        return false;
    }
    if (w.rows < 64 || w.cols < 256 || (w.cols % 64) != 0) return false;
    if (w.scales != nullptr) {
        if ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u ||
            (reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) {
            return false;
        }
    } else if ((reinterpret_cast<std::uintptr_t>(w.data) & 3u) != 0u) {
        return false;
    }
    return true;
}

}  // namespace seppia::kernels
