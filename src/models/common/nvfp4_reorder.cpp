#include "models/common/nvfp4_reorder.h"

#include "core/convert.h"
#include "kernels/common/quant_blocks.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace seppia::model {
namespace {

void require_divisible(int cols, int qk, const char* what) {
    if (cols <= 0 || (cols % qk) != 0) {
        throw std::invalid_argument(std::string(what) + ": cols=" + std::to_string(cols) +
                                    " must be a positive multiple of " + std::to_string(qk));
    }
}

template <class BlockT>
void dequant_blocks_32(const uint8_t* src, int cols, float* out, const char* what) {
    require_divisible(cols, 32, what);
    const int nb = cols / 32;
    for (int i = 0; i < nb; ++i) {
        const BlockT blk = kernels::load_block_unaligned<BlockT>(src, static_cast<std::size_t>(i));
        kernels::dequant_block(blk, out + std::size_t(i) * 32);
    }
}

template <class BlockT>
void dequant_blocks_256(const uint8_t* src, int cols, float* out, const char* what) {
    require_divisible(cols, 256, what);
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const BlockT blk = kernels::load_block_unaligned<BlockT>(src, static_cast<std::size_t>(i));
        kernels::dequant_block(blk, out + std::size_t(i) * 256);
    }
}

void dequant_q4_1(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 32, "dequant_q4_1");
    const int nb = cols / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 20;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const float m = f16_to_f32(kernels::load_u16_unaligned(blk + 2));
        const uint8_t* qs = blk + 4;
        float* y = out + std::size_t(i) * 32;
        for (int j = 0; j < 16; ++j) {
            y[j] = static_cast<float>(qs[j] & 0x0Fu) * d + m;
            y[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
        }
    }
}

void dequant_q4_k(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_q4_k");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 144;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const float dmin = f16_to_f32(kernels::load_u16_unaligned(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        float* y = out + std::size_t(i) * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0;
            uint8_t m = 0;
            kernels::decode_k4_scale_min(is + 0, scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            kernels::decode_k4_scale_min(is + 1, scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) {
                y[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
            }
            q += 32;
            is += 2;
        }
    }
}

void dequant_q5_k(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_q5_k");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 176;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const float dmin = f16_to_f32(kernels::load_u16_unaligned(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        float* y = out + std::size_t(i) * 256;
        int is = 0;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0;
            uint8_t m = 0;
            kernels::decode_k4_scale_min(is + 0, scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            kernels::decode_k4_scale_min(is + 1, scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) {
                const int hi = (qh[l] & u1) ? 16 : 0;
                y[j + l] = d1 * static_cast<float>((ql[l] & 0x0Fu) + hi) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                const int hi = (qh[l] & u2) ? 16 : 0;
                y[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4) + hi) - m2;
            }
            ql += 32;
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
}

void dequant_q6_k(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_q6_k");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const uint8_t* sc = blk + 192;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk + 208));
        float* y = out + std::size_t(i) * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[n + l + 0] = d * static_cast<float>(static_cast<int8_t>(sc[is + 0])) * static_cast<float>(q1);
                y[n + l + 32] = d * static_cast<float>(static_cast<int8_t>(sc[is + 2])) * static_cast<float>(q2);
                y[n + l + 64] = d * static_cast<float>(static_cast<int8_t>(sc[is + 4])) * static_cast<float>(q3);
                y[n + l + 96] = d * static_cast<float>(static_cast<int8_t>(sc[is + 6])) * static_cast<float>(q4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequant_iq4_xs(const uint8_t* src, int cols, float* out) {
    require_divisible(cols, 256, "dequant_iq4_xs");
    const int nb = cols / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * 136;
        const float d = f16_to_f32(kernels::load_u16_unaligned(blk));
        const uint16_t scales_h = kernels::load_u16_unaligned(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        float* y = out + std::size_t(i) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                                            (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = qs + std::size_t(ib) * 16;
            float* yb = y + std::size_t(ib) * 32;
            for (int j = 0; j < 16; ++j) {
                yb[j] = dl * static_cast<float>(k_iq4nl_values[q[j] & 0x0Fu]);
                yb[j + 16] = dl * static_cast<float>(k_iq4nl_values[q[j] >> 4]);
            }
        }
    }
}

void dequant_nvfp4_ggml(const uint8_t* src, int cols, float* out, float global_scale) {
    require_divisible(cols, k_nvfp4_ggml_block_elems, "dequant_nvfp4_ggml");
    const int nb = cols / k_nvfp4_ggml_block_elems;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + std::size_t(i) * sizeof(BlockNvfp4Ggml);
        const uint8_t* d = blk;
        const uint8_t* qs = blk + 4;
        float* y = out + std::size_t(i) * k_nvfp4_ggml_block_elems;
        for (int sb = 0; sb < 4; ++sb) {
            const float scale = ue4m3_to_f32(d[sb]);
            const uint8_t* q = qs + std::size_t(sb) * 8;
            float* ys = y + std::size_t(sb) * k_nvfp4_subblock_elems;
            for (int j = 0; j < 8; ++j) {
                ys[j] = (k_e2m1_values[q[j] & 0x0Fu] * scale) * global_scale;
                ys[j + 8] = (k_e2m1_values[q[j] >> 4] * scale) * global_scale;
            }
        }
    }
}

template <class Fn>
void parallel_experts(int experts, Fn&& fn) {
    if (experts < 16) {
        fn(0, experts);
        return;
    }
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int threads = std::clamp(hw > 0 ? hw : 4, 1, std::min(experts, 8));
    if (threads <= 1) {
        fn(0, experts);
        return;
    }
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(threads - 1));
    try {
        for (int t = 1; t < threads; ++t) {
            const int begin = (experts * t) / threads;
            const int end = (experts * (t + 1)) / threads;
            pool.emplace_back([&, t, begin, end] {
                try {
                    fn(begin, end);
                } catch (...) {
                    errors[static_cast<std::size_t>(t)] = std::current_exception();
                }
            });
        }
        try {
            fn(0, experts / threads);
        } catch (...) {
            errors[0] = std::current_exception();
        }
    } catch (...) {
        for (std::thread& th : pool) {
            if (th.joinable()) th.join();
        }
        throw;
    }
    for (std::thread& th : pool) th.join();
    for (const std::exception_ptr& ep : errors) {
        if (ep) std::rethrow_exception(ep);
    }
}

}  // namespace

float ue4m3_to_f32(uint8_t bits) noexcept {
    const uint8_t mag = bits & 0x7Fu;
    return mag == 0x7Fu ? 0.0f : seppia::fp8_e4m3_to_f32(mag);
}

float e8m0_to_f32_half(uint8_t bits) noexcept { return kernels::quant_e8m0_to_f32_half(bits); }

void reorder_nvfp4_row(const void* ggml_blocks, int cols, uint8_t* out_codes, uint8_t* out_scales) {
    if (!ggml_blocks || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_row: null pointer");
    }
    require_divisible(cols, k_nvfp4_ggml_block_elems, "reorder_nvfp4_row");
    const auto* src = static_cast<const uint8_t*>(ggml_blocks);
    const int nb = cols / k_nvfp4_ggml_block_elems;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + std::size_t(b) * sizeof(BlockNvfp4Ggml);
        const uint8_t* d = blk;
        const uint8_t* qs = blk + 4;
        uint8_t* dst_codes = out_codes + std::size_t(b) * 32;
        uint8_t* dst_scales = out_scales + std::size_t(b) * 4;
        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t mag = d[sb] & 0x7Fu;
            dst_scales[sb] = (mag == 0x7Fu) ? uint8_t{0} : mag;
            const uint8_t* q = qs + std::size_t(sb) * 8;
            uint8_t* c = dst_codes + std::size_t(sb) * 8;
            for (int i = 0; i < 4; ++i) {
                c[i] = static_cast<uint8_t>((q[2 * i] & 0x0Fu) | ((q[2 * i + 1] & 0x0Fu) << 4));
                c[4 + i] = static_cast<uint8_t>((q[2 * i] >> 4) | (q[2 * i + 1] & 0xF0u));
            }
        }
    }
}

void reorder_nvfp4_matrix(const void* ggml_data, int rows, int cols, uint8_t* out_codes, uint8_t* out_scales) {
    if (!ggml_data || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_matrix: null pointer");
    }
    if (rows <= 0) throw std::invalid_argument("reorder_nvfp4_matrix: rows must be positive");
    require_divisible(cols, k_nvfp4_ggml_block_elems, "reorder_nvfp4_matrix");

    const auto* src = static_cast<const uint8_t*>(ggml_data);
    const std::size_t src_row_bytes =
        static_cast<std::size_t>(cols / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t code_row_bytes = static_cast<std::size_t>(cols / 2);
    const std::size_t scale_row_bytes = static_cast<std::size_t>(cols / k_nvfp4_subblock_elems);
    for (int r = 0; r < rows; ++r) {
        reorder_nvfp4_row(src + std::size_t(r) * src_row_bytes, cols,
                          out_codes + std::size_t(r) * code_row_bytes,
                          out_scales + std::size_t(r) * scale_row_bytes);
    }
}

void reorder_nvfp4_gate_up_experts(const void* ggml_data, int experts, int inter, int hidden,
                                   uint8_t* out_codes, uint8_t* out_scales) {
    if (!ggml_data || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_gate_up_experts: null pointer");
    }
    if (experts <= 0 || inter <= 0) {
        throw std::invalid_argument("reorder_nvfp4_gate_up_experts: experts and inter must be positive");
    }
    require_divisible(hidden, k_nvfp4_ggml_block_elems, "reorder_nvfp4_gate_up_experts");

    const auto* src = static_cast<const uint8_t*>(ggml_data);
    const std::size_t src_row_bytes =
        static_cast<std::size_t>(hidden / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t code_row_bytes = static_cast<std::size_t>(hidden / 2);
    const std::size_t scale_row_bytes = static_cast<std::size_t>(hidden / k_nvfp4_subblock_elems);
    const std::size_t rows_per_expert = static_cast<std::size_t>(2) * static_cast<std::size_t>(inter);

    parallel_experts(experts, [&](int e_begin, int e_end) {
        for (int e = e_begin; e < e_end; ++e) {
            const std::size_t expert_row_base = static_cast<std::size_t>(e) * rows_per_expert;
            for (int r = 0; r < inter; ++r) {
                const std::size_t src_gate_row = expert_row_base + static_cast<std::size_t>(r);
                const std::size_t src_up_row = expert_row_base + static_cast<std::size_t>(inter + r);
                const std::size_t dst_gate_row = expert_row_base + static_cast<std::size_t>(2 * r);
                const std::size_t dst_up_row = dst_gate_row + 1;

                reorder_nvfp4_row(src + src_gate_row * src_row_bytes, hidden,
                                  out_codes + dst_gate_row * code_row_bytes,
                                  out_scales + dst_gate_row * scale_row_bytes);
                reorder_nvfp4_row(src + src_up_row * src_row_bytes, hidden,
                                  out_codes + dst_up_row * code_row_bytes,
                                  out_scales + dst_up_row * scale_row_bytes);
            }
        }
    });
}

void reorder_nvfp4_down_experts(const void* ggml_data, int experts, int hidden, int inter,
                                uint8_t* out_codes, uint8_t* out_scales) {
    if (!ggml_data || !out_codes || !out_scales) {
        throw std::invalid_argument("reorder_nvfp4_down_experts: null pointer");
    }
    if (experts <= 0 || hidden <= 0) {
        throw std::invalid_argument("reorder_nvfp4_down_experts: experts and hidden must be positive");
    }
    require_divisible(inter, k_nvfp4_ggml_block_elems, "reorder_nvfp4_down_experts");

    const auto* src = static_cast<const uint8_t*>(ggml_data);
    const std::size_t src_exp_bytes =
        static_cast<std::size_t>(hidden) *
        static_cast<std::size_t>(inter / k_nvfp4_ggml_block_elems) * sizeof(BlockNvfp4Ggml);
    const std::size_t code_exp_bytes = static_cast<std::size_t>(hidden) * (inter / 2);
    const std::size_t scale_exp_bytes =
        static_cast<std::size_t>(hidden) * (inter / k_nvfp4_subblock_elems);

    parallel_experts(experts, [&](int e_begin, int e_end) {
        for (int e = e_begin; e < e_end; ++e) {
            reorder_nvfp4_matrix(src + static_cast<std::size_t>(e) * src_exp_bytes, hidden, inter,
                                 out_codes + static_cast<std::size_t>(e) * code_exp_bytes,
                                 out_scales + static_cast<std::size_t>(e) * scale_exp_bytes);
        }
    });
}

bool has_modelopt_nvfp4_experts(const checkpoint::Bundle& bundle, std::string_view experts_prefix) {
    const std::string p(experts_prefix);
    const checkpoint::TensorInfo* gw = bundle.find(p + "0.gate_proj.weight");
    const checkpoint::TensorInfo* gs = bundle.find(p + "0.gate_proj.weight_scale");
    const checkpoint::TensorInfo* gs2 = bundle.find(p + "0.gate_proj.weight_scale_2");
    return gw != nullptr && gs != nullptr && gs2 != nullptr &&
           gw->storage == weights::Storage::u8 &&
           gs->storage == weights::Storage::fp8_e4m3 &&
           weights::is_float_storage(gs2->storage);
}

float pack_modelopt_nvfp4_gate_up_expert(const uint8_t* gate_codes, const uint8_t* gate_scales,
                                         float gate_scale_2, const uint8_t* up_codes,
                                         const uint8_t* up_scales, float up_scale_2, int inter,
                                         int hidden, uint8_t* out_codes, uint8_t* out_scales) {
    if (!gate_codes || !gate_scales || !up_codes || !up_scales || !out_codes || !out_scales) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_expert: null pointer");
    }
    if (inter <= 0) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_expert: inter must be positive");
    }
    require_divisible(hidden, k_nvfp4_subblock_elems, "pack_modelopt_nvfp4_gate_up_expert");
    if (!std::isfinite(gate_scale_2) || gate_scale_2 < 0.0f || !std::isfinite(up_scale_2) ||
        up_scale_2 < 0.0f) {
        throw std::invalid_argument(
            "pack_modelopt_nvfp4_gate_up_expert: weight_scale_2 must be finite and non-negative");
    }

    const float merged_scale_2 = std::max(gate_scale_2, up_scale_2);
    const bool rescale_gate = merged_scale_2 > 0.0f && gate_scale_2 != merged_scale_2;
    const bool rescale_up = merged_scale_2 > 0.0f && up_scale_2 != merged_scale_2;
    const float gate_ratio = rescale_gate ? (gate_scale_2 / merged_scale_2) : 1.0f;
    const float up_ratio = rescale_up ? (up_scale_2 / merged_scale_2) : 1.0f;

    const std::size_t code_row_bytes = static_cast<std::size_t>(hidden / 2);
    const std::size_t scale_row_bytes =
        static_cast<std::size_t>(hidden / k_nvfp4_subblock_elems);

    auto write_scales = [scale_row_bytes](const uint8_t* src, uint8_t* dst, bool rescale,
                                          float ratio) {
        if (!rescale) {
            std::memcpy(dst, src, scale_row_bytes);
            return;
        }
        if (ratio == 0.0f) {
            std::memset(dst, 0, scale_row_bytes);
            return;
        }
        for (std::size_t j = 0; j < scale_row_bytes; ++j) {
            dst[j] = seppia::f32_to_fp8_e4m3(seppia::fp8_e4m3_to_f32(src[j]) * ratio);
        }
    };

    for (int r = 0; r < inter; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const std::size_t dst_gate = 2u * ru;
        const std::size_t dst_up = dst_gate + 1u;

        std::memcpy(out_codes + dst_gate * code_row_bytes, gate_codes + ru * code_row_bytes,
                    code_row_bytes);
        std::memcpy(out_codes + dst_up * code_row_bytes, up_codes + ru * code_row_bytes,
                    code_row_bytes);
        write_scales(gate_scales + ru * scale_row_bytes, out_scales + dst_gate * scale_row_bytes,
                     rescale_gate, gate_ratio);
        write_scales(up_scales + ru * scale_row_bytes, out_scales + dst_up * scale_row_bytes,
                     rescale_up, up_ratio);
    }
    return merged_scale_2;
}

void pack_modelopt_nvfp4_gate_up_batch(const uint8_t* gate_codes, const uint8_t* gate_scales,
                                       std::span<const float> gate_scale_2,
                                       const uint8_t* up_codes, const uint8_t* up_scales,
                                       std::span<const float> up_scale_2, int count, int inter,
                                       int hidden, uint8_t* out_codes, uint8_t* out_scales,
                                       std::span<float> out_factors) {
    if (count <= 0) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_batch: count must be positive");
    }
    const auto n = static_cast<std::size_t>(count);
    if (gate_scale_2.size() != n || up_scale_2.size() != n || out_factors.size() != n) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_batch: scale span size mismatch");
    }
    if (!gate_codes || !gate_scales || !up_codes || !up_scales || !out_codes || !out_scales) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_batch: null pointer");
    }
    if (inter <= 0) {
        throw std::invalid_argument("pack_modelopt_nvfp4_gate_up_batch: inter must be positive");
    }
    require_divisible(hidden, k_nvfp4_subblock_elems, "pack_modelopt_nvfp4_gate_up_batch");

    const std::size_t exp_code_bytes = static_cast<std::size_t>(inter) * (hidden / 2);
    const std::size_t exp_scale_bytes =
        static_cast<std::size_t>(inter) * (hidden / k_nvfp4_subblock_elems);

    parallel_experts(count, [&](int e_begin, int e_end) {
        for (int e = e_begin; e < e_end; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            out_factors[eu] = pack_modelopt_nvfp4_gate_up_expert(
                gate_codes + eu * exp_code_bytes, gate_scales + eu * exp_scale_bytes,
                gate_scale_2[eu], up_codes + eu * exp_code_bytes, up_scales + eu * exp_scale_bytes,
                up_scale_2[eu], inter, hidden, out_codes + eu * 2u * exp_code_bytes,
                out_scales + eu * 2u * exp_scale_bytes);
        }
    });
}

void resolve_nvfp4_factors(std::span<const float> gguf_scale, int experts, std::span<float> out_factors) {
    if (experts <= 0 || out_factors.size() != static_cast<std::size_t>(experts)) {
        throw std::invalid_argument("resolve_nvfp4_factors: out_factors size must equal experts");
    }
    if (gguf_scale.empty()) {
        std::fill(out_factors.begin(), out_factors.end(), 1.0f);
    } else if (gguf_scale.size() == 1) {
        std::fill(out_factors.begin(), out_factors.end(), gguf_scale[0]);
    } else if (gguf_scale.size() == static_cast<std::size_t>(experts)) {
        std::copy(gguf_scale.begin(), gguf_scale.end(), out_factors.begin());
    } else {
        throw std::invalid_argument("resolve_nvfp4_factors: unexpected GGUF scale length");
    }
}

void dequant_row_f32(weights::Storage type, const void* src, int cols, float* out, float global_scale) {
    if (!src || !out) {
        throw std::invalid_argument("dequant_row_f32: null pointer");
    }
    const auto* bytes = static_cast<const uint8_t*>(src);
    switch (type) {
        case weights::Storage::q4_0:
            dequant_blocks_32<kernels::BlockQ4_0>(bytes, cols, out, "dequant_q4_0");
            return;
        case weights::Storage::q4_1:
            dequant_q4_1(bytes, cols, out);
            return;
        case weights::Storage::q5_0:
            dequant_blocks_32<kernels::BlockQ5_0>(bytes, cols, out, "dequant_q5_0");
            return;
        case weights::Storage::q8_0:
            dequant_blocks_32<kernels::BlockQ8_0>(bytes, cols, out, "dequant_q8_0");
            return;
        case weights::Storage::q2_k:
            dequant_blocks_256<kernels::BlockQ2_K>(bytes, cols, out, "dequant_q2_k");
            return;
        case weights::Storage::q3_k:
            dequant_blocks_256<kernels::BlockQ3_K>(bytes, cols, out, "dequant_q3_k");
            return;
        case weights::Storage::q4_k:
            dequant_q4_k(bytes, cols, out);
            return;
        case weights::Storage::q5_k:
            dequant_q5_k(bytes, cols, out);
            return;
        case weights::Storage::q6_k:
            dequant_q6_k(bytes, cols, out);
            return;
        case weights::Storage::iq4_nl:
            dequant_blocks_32<kernels::BlockIQ4_NL>(bytes, cols, out, "dequant_iq4_nl");
            return;
        case weights::Storage::iq4_xs:
            dequant_iq4_xs(bytes, cols, out);
            return;
        case weights::Storage::mxfp4:
            dequant_blocks_32<kernels::BlockMXFP4>(bytes, cols, out, "dequant_mxfp4");
            return;
        case weights::Storage::nvfp4_ggml:
            dequant_nvfp4_ggml(bytes, cols, out, global_scale);
            return;
        default:
            throw std::invalid_argument("dequant_row_f32: unsupported quantized storage type");
    }
}

void dequant_nvfp4_native_row_f32(const uint8_t* codes, const uint8_t* scales, int cols, float* out,
                                  float global_scale) {
    if (!codes || !scales || !out) {
        throw std::invalid_argument("dequant_nvfp4_native_row_f32: null pointer");
    }
    require_divisible(cols, k_nvfp4_subblock_elems, "dequant_nvfp4_native_row_f32");
    const int blocks = cols / k_nvfp4_subblock_elems;
    for (int b = 0; b < blocks; ++b) {
        const float scale = seppia::fp8_e4m3_to_f32(scales[b]);
        const uint8_t* c = codes + std::size_t(b) * 8;
        float* y = out + std::size_t(b) * k_nvfp4_subblock_elems;
        for (int i = 0; i < 8; ++i) {
            y[2 * i] = (k_e2m1_values[c[i] & 0x0Fu] * scale) * global_scale;
            y[2 * i + 1] = (k_e2m1_values[c[i] >> 4] * scale) * global_scale;
        }
    }
}

}  // namespace seppia::model
