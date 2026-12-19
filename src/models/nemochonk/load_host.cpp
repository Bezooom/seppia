#include "models/nemochonk/load_host.h"

#include "core/convert.h"
#include "models/nemochonk/arch.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace seppia::models::nemochonk {
namespace {

template <class T>
void reorder_updates_impl(const T* src, T* dst, int n_heads, int num_updates, int head_dim,
                          int cols) {
    if (n_heads <= 0 || num_updates <= 0 || head_dim <= 0 || cols <= 0 || src == nullptr ||
        dst == nullptr) {
        throw std::invalid_argument("nemochonk: invalid reorder_updates dimensions");
    }
    const std::size_t row_elems = checked_mul_bytes(static_cast<std::size_t>(head_dim),
                                                    static_cast<std::size_t>(cols),
                                                    "reorder_updates row");
    for (int h = 0; h < n_heads; ++h) {
        for (int u = 0; u < num_updates; ++u) {
            const std::size_t src_off =
                (static_cast<std::size_t>(h) * static_cast<std::size_t>(num_updates) +
                 static_cast<std::size_t>(u)) *
                row_elems;
            const std::size_t dst_off =
                (static_cast<std::size_t>(u) * static_cast<std::size_t>(n_heads) +
                 static_cast<std::size_t>(h)) *
                row_elems;
            std::memcpy(dst + dst_off, src + src_off, row_elems * sizeof(T));
        }
    }
}

uint8_t validate_qat_scale_e8m0(float s) {
    const uint32_t bits = std::bit_cast<uint32_t>(s);
    const uint32_t exp = bits >> 23;
    if ((bits & 0x807FFFFFu) != 0u || exp < 1u || exp > 254u) {
        throw std::invalid_argument(
            "nemochonk: QAT qscale_weight must be a positive normal power of two");
    }
    return static_cast<uint8_t>(exp);
}

constexpr int k_q6_k_block_elems = 256;
constexpr std::size_t k_q6_k_block_bytes = 210;
constexpr int k_q8_0_blocks_per_q6_k = 8;
constexpr std::size_t k_q8_0_block_bytes = 34;
constexpr float k_f16_max = 65504.0f;

void quantize_q6_k_block(const float x[k_q6_k_block_elems], uint8_t* dst) {
    float sub_scales[16];
    float max_abs_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        const float* const sub = x + ib * 16;
        float max_val = 0.0f;
        float max_abs = 0.0f;
        for (int k = 0; k < 16; ++k) {
            const float v = sub[k];
            if (!std::isfinite(v)) {
                throw std::invalid_argument("nemochonk: non-finite weight in Q6_K quantization");
            }
            const float a = std::fabs(v);
            if (a > max_abs) {
                max_abs = a;
                max_val = v;
            }
        }
        if (max_abs < 1e-30f) {
            sub_scales[ib] = 0.0f;
            continue;
        }
        float s = -max_val / 32.0f;
        const float inv_s = 1.0f / s;
        float sum_lx = 0.0f;
        float sum_l2 = 0.0f;
        for (int k = 0; k < 16; ++k) {
            const int l = std::clamp(static_cast<int>(std::lrint(sub[k] * inv_s)), -32, 31);
            sum_lx += sub[k] * static_cast<float>(l);
            sum_l2 += static_cast<float>(l * l);
        }
        if (sum_l2 > 0.0f) s = sum_lx / sum_l2;
        sub_scales[ib] = s;
        max_abs_scale = std::max(max_abs_scale, std::fabs(s));
    }

    if (max_abs_scale < 1e-30f) {
        std::memset(dst, 0, k_q6_k_block_bytes);
        return;
    }

    const uint16_t d_f16 = seppia::f32_to_f16(std::min(max_abs_scale / 127.0f, k_f16_max));
    const float d = seppia::f16_to_f32(d_f16);
    if (!std::isfinite(d) || d == 0.0f) {
        std::memset(dst, 0, k_q6_k_block_bytes);
        return;
    }

    std::memcpy(dst + 208, &d_f16, sizeof(uint16_t));
    auto* const sc = reinterpret_cast<int8_t*>(dst + 192);
    uint8_t quants[k_q6_k_block_elems];
    const float inv_d = 1.0f / d;
    for (int ib = 0; ib < 16; ++ib) {
        const int ls = std::clamp(static_cast<int>(std::lrint(sub_scales[ib] * inv_d)), -127, 127);
        sc[ib] = static_cast<int8_t>(ls);
        const float dl = d * static_cast<float>(ls);
        const float inv_dl = (dl != 0.0f) ? (1.0f / dl) : 0.0f;
        const float* const sub = x + ib * 16;
        for (int k = 0; k < 16; ++k) {
            const int q =
                (inv_dl != 0.0f)
                    ? std::clamp(static_cast<int>(std::lrint(sub[k] * inv_dl)) + 32, 0, 63)
                    : 32;
            quants[ib * 16 + k] = static_cast<uint8_t>(q);
        }
    }

    for (int half = 0; half < 2; ++half) {
        const uint8_t* const lh = quants + half * 128;
        uint8_t* const ql = dst + half * 64;
        uint8_t* const qh = dst + 128 + half * 32;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = lh[l + 0];
            const uint8_t q2 = lh[l + 32];
            const uint8_t q3 = lh[l + 64];
            const uint8_t q4 = lh[l + 96];
            ql[l + 0] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
            ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
            qh[l] = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                         (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
        }
    }
}

bool has_disk_space_bytes(const std::filesystem::path& dir, std::size_t need_bytes) noexcept {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;
    const auto sp = std::filesystem::space(dir, ec);
    return !ec && sp.available >= need_bytes;
}

}  // namespace

std::string repacked_mxfp4_cache_filename(uint64_t fingerprint) {
    return "moe_mxfp4_" + os::hex_u64(fingerprint) + ".bin";
}

bool validate_repacked_mxfp4_header(const os::MappedFile& mf,
                                    const RepackedMxfp4Header& want) noexcept {
    if (mf.size() != want.total_file_bytes || mf.data() == nullptr || mf.size() < sizeof(want)) {
        return false;
    }
    RepackedMxfp4Header got{};
    std::memcpy(&got, mf.data(), sizeof(got));
    return std::memcmp(got.magic, want.magic, sizeof(want.magic)) == 0 &&
           got.version == want.version && got.num_layers == want.num_layers &&
           got.experts == want.experts && got.fingerprint == want.fingerprint &&
           got.blocks_hash == want.blocks_hash && got.w1_stride_bytes == want.w1_stride_bytes &&
           got.w2_stride_bytes == want.w2_stride_bytes &&
           got.w2_plane_offset_bytes == want.w2_plane_offset_bytes &&
           got.layer_stride_bytes == want.layer_stride_bytes &&
           got.total_file_bytes == want.total_file_bytes;
}

std::vector<std::filesystem::path> repacked_mxfp4_cache_dirs(
    const std::filesystem::path& model_path, const std::filesystem::path& qcache_dir) {
    std::vector<std::filesystem::path> dirs;
    if (!qcache_dir.empty()) dirs.push_back(qcache_dir);
    if (!model_path.empty()) {
        std::error_code ec;
        std::filesystem::path model_dir =
            std::filesystem::is_directory(model_path, ec) ? model_path : model_path.parent_path();
        if (model_dir.empty()) model_dir = std::filesystem::path(".");
        if (model_dir != qcache_dir) {
            dirs.push_back(std::move(model_dir));
        }
    }
    return dirs;
}

std::optional<os::MappedFile> find_repacked_mxfp4_cache(
    const std::filesystem::path& model_path, const std::filesystem::path& qcache_dir,
    const RepackedMxfp4Header& want) noexcept {
    try {
        const std::string filename = repacked_mxfp4_cache_filename(want.fingerprint);
        for (const std::filesystem::path& dir : repacked_mxfp4_cache_dirs(model_path, qcache_dir)) {
            const std::filesystem::path candidate = dir / filename;
            std::error_code ec;
            if (!std::filesystem::is_regular_file(candidate, ec) || ec) continue;
            try {
                os::MappedFile existing(candidate);
                if (validate_repacked_mxfp4_header(existing, want)) {
                    return existing;
                }
            } catch (const std::exception&) {
            }
        }
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

std::filesystem::path choose_repack_cache_dir(const std::filesystem::path& model_path,
                                              const std::filesystem::path& qcache_dir,
                                              std::size_t total_file_bytes) {
    constexpr std::size_t k_disk_headroom_bytes = std::size_t{2} << 30;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    const std::size_t need_bytes =
        total_file_bytes <= k_max - k_disk_headroom_bytes ? total_file_bytes + k_disk_headroom_bytes
                                                          : k_max;
    for (const std::filesystem::path& dir : repacked_mxfp4_cache_dirs(model_path, qcache_dir)) {
        if (has_disk_space_bytes(dir, need_bytes)) return dir;
    }
    const std::size_t need_gib =
        (need_bytes >> 30) + ((need_bytes & ((std::size_t{1} << 30) - 1u)) != 0u ? 1u : 0u);
    throw std::runtime_error("nemochonk::load: insufficient disk space for repacked MXFP4 mmap "
                             "cache (need " +
                             std::to_string(need_gib) +
                             " GiB free; set --qcache-dir to a drive with more space)");
}

void reorder_updates_bf16(const uint16_t* src, uint16_t* dst, int n_heads, int num_updates,
                          int head_dim, int cols) {
    reorder_updates_impl(src, dst, n_heads, num_updates, head_dim, cols);
}

void reorder_updates_f32(const float* src, float* dst, int n_heads, int num_updates, int head_dim,
                         int cols) {
    reorder_updates_impl(src, dst, n_heads, num_updates, head_dim, cols);
}

void concat_gdp_conv1d_f32(const float* q_conv, const float* k_conv, const float* v_conv,
                           float* dst, int n_heads, int qk_dim, int v_dim, int num_updates,
                           int conv_k) {
    if (q_conv == nullptr || k_conv == nullptr || v_conv == nullptr || dst == nullptr ||
        n_heads <= 0 || qk_dim <= 0 || v_dim <= 0 || num_updates <= 0 || conv_k <= 0) {
        throw std::invalid_argument("nemochonk: invalid concat_gdp_conv1d_f32 arguments");
    }
    const std::size_t q_elems =
        checked_mul_bytes(static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(qk_dim),
                          static_cast<std::size_t>(conv_k), "conv1d q");
    const std::size_t k_elems = checked_mul_bytes(
        static_cast<std::size_t>(num_updates) * static_cast<std::size_t>(n_heads) *
            static_cast<std::size_t>(qk_dim),
        static_cast<std::size_t>(conv_k), "conv1d k");
    std::memcpy(dst, q_conv, q_elems * sizeof(float));
    reorder_updates_f32(k_conv, dst + q_elems, n_heads, num_updates, qk_dim, conv_k);
    reorder_updates_f32(v_conv, dst + q_elems + k_elems, n_heads, num_updates, v_dim, conv_k);
}

void wide_read_from_logit(const float* logits, float* out, int n) {
    if (logits == nullptr || out == nullptr || n <= 0) {
        throw std::invalid_argument("nemochonk: invalid wide_read_from_logit arguments");
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("nemochonk: non-finite wide residual read_logit");
        }
        out[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    }
}

void wide_write_from_logit(const float* logits, float* out, int n) {
    if (logits == nullptr || out == nullptr || n <= 0) {
        throw std::invalid_argument("nemochonk: invalid wide_write_from_logit arguments");
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("nemochonk: non-finite wide residual write_logit");
        }
        out[i] = 2.0f / (1.0f + std::exp(-logits[i]));
    }
}

void wide_mix_from_retention_logit(const float* logits, float* out, int n, float max_forget) {
    if (logits == nullptr || out == nullptr || n <= 0 || !std::isfinite(max_forget) ||
        max_forget < 0.0f || max_forget > 1.0f) {
        throw std::invalid_argument("nemochonk: invalid wide_mix_from_retention_logit arguments");
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("nemochonk: non-finite wide residual retention_logit");
        }
        const float sig_neg = 1.0f / (1.0f + std::exp(logits[i]));
        out[i] = 1.0f - max_forget * sig_neg;
    }
}

void wide_mix_from_gguf_matrix(const float* mat3x3, float* out_diag3) {
    if (mat3x3 == nullptr || out_diag3 == nullptr) {
        throw std::invalid_argument("nemochonk: null wide_mix_from_gguf_matrix pointer");
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float v = mat3x3[i * 3 + j];
            if (!std::isfinite(v)) {
                throw std::runtime_error("nemochonk: non-finite entry in GGUF hc_*_mix matrix");
            }
            if (i != j && std::fabs(v) > 1e-7f) {
                throw std::runtime_error(
                    "nemochonk: non-diagonal GGUF hc_*_mix matrix is unsupported");
            }
        }
    }
    out_diag3[0] = mat3x3[0];
    out_diag3[1] = mat3x3[4];
    out_diag3[2] = mat3x3[8];
}

void gdp_neg_exp_a_log(const float* a_log, float* out, int n) {
    if (a_log == nullptr || out == nullptr || n <= 0) {
        throw std::invalid_argument("nemochonk: invalid gdp_neg_exp_a_log arguments");
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(a_log[i])) {
            throw std::runtime_error("nemochonk: non-finite GDP A_log weight");
        }
        const float val = -std::exp(a_log[i]);
        if (!std::isfinite(val)) {
            throw std::runtime_error("nemochonk: overflow in GDP -exp(A_log)");
        }
        out[i] = val;
    }
}

void repack_mxfp4_even_odd_to_split_half(const uint8_t* w_u8, const uint8_t* scale_e8m0,
                                         void* dst_blocks, int rows, int cols) {
    if (w_u8 == nullptr || scale_e8m0 == nullptr || dst_blocks == nullptr || rows <= 0 ||
        cols <= 0 || (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid MXFP4 repack arguments");
    }
    const std::size_t n_blocks_row = static_cast<std::size_t>(cols / 32);
    const std::size_t total_blocks =
        checked_mul_bytes(static_cast<std::size_t>(rows), n_blocks_row, "mxfp4 blocks");
    (void)checked_mul_bytes(total_blocks, std::size_t{17}, "mxfp4 output bytes");

    auto* out = static_cast<uint8_t*>(dst_blocks);
    for (std::size_t blk = 0; blk < total_blocks; ++blk) {
        const uint8_t* const in = w_u8 + blk * 16u;
        uint8_t* const dst = out + blk * 17u;
        dst[0] = scale_e8m0[blk];
        uint8_t* const qs = dst + 1;
        for (int m = 0; m < 8; ++m) {
            const uint8_t lo_pair = in[m];
            const uint8_t hi_pair = in[8 + m];
            qs[2 * m] = static_cast<uint8_t>((lo_pair & 0x0Fu) | ((hi_pair & 0x0Fu) << 4));
            qs[2 * m + 1] = static_cast<uint8_t>((lo_pair >> 4) | (hi_pair & 0xF0u));
        }
    }
}

void quantize_bf16_mxfp8(const uint16_t* w_bf16, const float* qscale_f32_or_null, uint8_t* dst_fp8,
                         uint8_t* dst_e8m0, int rows, int cols) {
    if (w_bf16 == nullptr || dst_fp8 == nullptr || dst_e8m0 == nullptr || rows <= 0 || cols <= 0 ||
        (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid MXFP8 quantization arguments");
    }
    const std::size_t n_groups = static_cast<std::size_t>(cols / 32);
    const std::size_t total_groups =
        checked_mul_bytes(static_cast<std::size_t>(rows), n_groups, "mxfp8 groups");
    (void)checked_mul_bytes(total_groups, std::size_t{32}, "mxfp8 elements");

    for (std::size_t g = 0; g < total_groups; ++g) {
        const uint16_t* const src = w_bf16 + g * 32u;
        uint8_t* const dst = dst_fp8 + g * 32u;
        float vals[32];
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) {
            const float w = seppia::bf16_to_f32(src[k]);
            if (!std::isfinite(w)) {
                throw std::invalid_argument("nemochonk: non-finite weight in MXFP8 quantization");
            }
            vals[k] = w;
            amax = std::max(amax, std::fabs(w));
        }

        float inv_s = 0.0f;
        if (qscale_f32_or_null != nullptr) {
            const float s = qscale_f32_or_null[g];
            dst_e8m0[g] = validate_qat_scale_e8m0(s);
            inv_s = 1.0f / s;
        } else if (amax < 1e-30f) {
            dst_e8m0[g] = 0x7Fu;
            std::memset(dst, 0, 32u);
            continue;
        } else {
            int exp = 0;
            const float mant = std::frexp(amax / 448.0f, &exp);
            int e = (mant > 0.5f) ? exp : (exp - 1);
            e = std::clamp(e, -126, 126);
            dst_e8m0[g] = static_cast<uint8_t>(e + 127);
            inv_s = std::ldexp(1.0f, -e);
        }

        for (int k = 0; k < 32; ++k) {
            const float clamped = std::clamp(vals[k] * inv_s, -448.0f, 448.0f);
            dst[k] = seppia::f32_to_fp8_e4m3(clamped);
        }
    }
}

void pack_bf16_to_q8_0_host(const uint16_t* w_bf16, int8_t* dst_qs, uint16_t* dst_ds, int rows,
                            int cols) {
    if (w_bf16 == nullptr || dst_qs == nullptr || dst_ds == nullptr || rows <= 0 || cols <= 0 ||
        (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid Q8_0 host pack arguments");
    }
    const std::size_t n_groups = static_cast<std::size_t>(cols / 32);
    const std::size_t total_groups =
        checked_mul_bytes(static_cast<std::size_t>(rows), n_groups, "q8_0 groups");
    for (std::size_t g = 0; g < total_groups; ++g) {
        const uint16_t* const src = w_bf16 + g * 32u;
        int8_t* const dst = dst_qs + g * 32u;
        float vals[32];
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) {
            const float w = seppia::bf16_to_f32(src[k]);
            if (!std::isfinite(w)) {
                throw std::invalid_argument("nemochonk: non-finite weight in Q8_0 pack");
            }
            vals[k] = w;
            amax = std::max(amax, std::fabs(w));
        }
        const float d = (amax >= 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_ds[g] = seppia::f32_to_f16(d);
        for (int k = 0; k < 32; ++k) {
            const int q = std::clamp(static_cast<int>(std::lrint(vals[k] * inv_d)), -127, 127);
            dst[k] = static_cast<int8_t>(q);
        }
    }
}

void pack_f32_to_q6_k_host(const float* src, void* dst_blocks, int rows, int cols) {
    if (src == nullptr || dst_blocks == nullptr || rows <= 0 || cols <= 0 ||
        (cols % k_q6_k_block_elems) != 0) {
        throw std::invalid_argument("nemochonk: invalid Q6_K host pack arguments");
    }
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_q6_k_block_elems);
    const std::size_t total_blocks =
        checked_mul_bytes(static_cast<std::size_t>(rows), blocks_per_row, "q6_k blocks");
    (void)checked_mul_bytes(total_blocks, k_q6_k_block_bytes, "q6_k output bytes");
    auto* const out = static_cast<uint8_t*>(dst_blocks);
    for (std::size_t b = 0; b < total_blocks; ++b) {
        quantize_q6_k_block(src + b * static_cast<std::size_t>(k_q6_k_block_elems),
                            out + b * k_q6_k_block_bytes);
    }
}

void pack_bf16_to_q6_k_host(const uint16_t* w_bf16, void* dst_blocks, int rows, int cols) {
    if (w_bf16 == nullptr || dst_blocks == nullptr || rows <= 0 || cols <= 0 ||
        (cols % k_q6_k_block_elems) != 0) {
        throw std::invalid_argument("nemochonk: invalid BF16->Q6_K host pack arguments");
    }
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_q6_k_block_elems);
    const std::size_t total_blocks =
        checked_mul_bytes(static_cast<std::size_t>(rows), blocks_per_row, "q6_k blocks");
    (void)checked_mul_bytes(total_blocks, k_q6_k_block_bytes, "q6_k output bytes");
    auto* const out = static_cast<uint8_t*>(dst_blocks);
    float vals[k_q6_k_block_elems];
    for (std::size_t b = 0; b < total_blocks; ++b) {
        const uint16_t* const in = w_bf16 + b * static_cast<std::size_t>(k_q6_k_block_elems);
        for (int k = 0; k < k_q6_k_block_elems; ++k) vals[k] = seppia::bf16_to_f32(in[k]);
        quantize_q6_k_block(vals, out + b * k_q6_k_block_bytes);
    }
}

void pack_q8_0_to_q6_k_host(const void* src_q8_0, void* dst_blocks, int rows, int cols) {
    if (src_q8_0 == nullptr || dst_blocks == nullptr || rows <= 0 || cols <= 0 ||
        (cols % k_q6_k_block_elems) != 0) {
        throw std::invalid_argument("nemochonk: invalid Q8_0->Q6_K host pack arguments");
    }
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_q6_k_block_elems);
    const std::size_t total_blocks =
        checked_mul_bytes(static_cast<std::size_t>(rows), blocks_per_row, "q6_k blocks");
    constexpr std::size_t k_q8_0_per_q6_k_bytes =
        static_cast<std::size_t>(k_q8_0_blocks_per_q6_k) * k_q8_0_block_bytes;
    (void)checked_mul_bytes(total_blocks, k_q8_0_per_q6_k_bytes, "q8_0 input bytes");
    (void)checked_mul_bytes(total_blocks, k_q6_k_block_bytes, "q6_k output bytes");
    const auto* const in = static_cast<const uint8_t*>(src_q8_0);
    auto* const out = static_cast<uint8_t*>(dst_blocks);
    float vals[k_q6_k_block_elems];
    for (std::size_t b = 0; b < total_blocks; ++b) {
        const uint8_t* const blk8 = in + b * k_q8_0_per_q6_k_bytes;
        for (int sub = 0; sub < k_q8_0_blocks_per_q6_k; ++sub) {
            const uint8_t* const q8 = blk8 + static_cast<std::size_t>(sub) * k_q8_0_block_bytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, q8, sizeof(uint16_t));
            const float d = seppia::f16_to_f32(d_bits);
            const auto* const qs = reinterpret_cast<const int8_t*>(q8 + 2);
            for (int k = 0; k < 32; ++k) {
                vals[sub * 32 + k] = d * static_cast<float>(qs[k]);
            }
        }
        quantize_q6_k_block(vals, out + b * k_q6_k_block_bytes);
    }
}

void dequant_f8_e4m3_to_bf16(const uint8_t* w_fp8, const float* qscale_f32, uint16_t* dst_bf16,
                             int rows, int cols) {
    if (w_fp8 == nullptr || qscale_f32 == nullptr || dst_bf16 == nullptr || rows <= 0 ||
        cols <= 0 || (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid F8_E4M3 dequantization arguments");
    }
    const std::size_t n_groups = static_cast<std::size_t>(cols / 32);
    const std::size_t total_groups =
        checked_mul_bytes(static_cast<std::size_t>(rows), n_groups, "f8_e4m3 groups");
    (void)checked_mul_bytes(total_groups, std::size_t{32}, "f8_e4m3 elements");

    for (std::size_t g = 0; g < total_groups; ++g) {
        const float s = qscale_f32[g];
        if (!std::isfinite(s)) {
            throw std::invalid_argument("nemochonk: non-finite F8_E4M3 scale");
        }
        const uint8_t* const src = w_fp8 + g * 32u;
        uint16_t* const dst = dst_bf16 + g * 32u;
        for (int k = 0; k < 32; ++k) {
            dst[k] = seppia::f32_to_bf16(seppia::fp8_e4m3_to_f32(src[k]) * s);
        }
    }
}

void swizzle_mxfp8_scales_host(const uint8_t* linear_e8m0, uint8_t* swizzled_e8m0, int rows,
                               int cols) {
    if (linear_e8m0 == nullptr || swizzled_e8m0 == nullptr || rows <= 0 || cols <= 0 ||
        (cols % 32) != 0) {
        throw std::invalid_argument("nemochonk: invalid swizzle_mxfp8_scales_host arguments");
    }
    const int n_blks = cols >> 5;
    const int k_sf_tiles = (n_blks + 3) >> 2;
    const int rows_pad = (rows + 127) & ~127;
    const int n_blks_pad = k_sf_tiles << 2;
    const std::size_t out_bytes = static_cast<std::size_t>(rows_pad) *
                                  static_cast<std::size_t>(n_blks_pad);
    std::memset(swizzled_e8m0, 0x7F, out_bytes);
    for (int r = 0; r < rows; ++r) {
        const int r_tile = r >> 7;
        const int r_in = r & 127;
        const int sub_r = r_in & 31;
        const int grp4 = r_in >> 5;
        const uint8_t* const src_row = linear_e8m0 + static_cast<std::size_t>(r) * n_blks;
        for (int kb = 0; kb < n_blks; ++kb) {
            const int k_tile = kb >> 2;
            const int k_in = kb & 3;
            const std::size_t dst_idx =
                (static_cast<std::size_t>(r_tile) * static_cast<std::size_t>(k_sf_tiles) +
                 static_cast<std::size_t>(k_tile)) *
                    512u +
                static_cast<std::size_t>(sub_r * 16 + grp4 * 4 + k_in);
            swizzled_e8m0[dst_idx] = src_row[kb];
        }
    }
}

MoeSpillSlotPlan resolve_moe_spill_slots(const gpu::MemoryPlan& plan, const Schedule& schedule,
                                         int num_experts, int top_k) {
    MoeSpillSlotPlan out{};
    const int num_moe = schedule.num_moe;
    out.layer_vram_slots.assign(static_cast<std::size_t>(std::max(0, num_moe)), num_experts);
    out.layer_fetch_scratch_slots.assign(static_cast<std::size_t>(std::max(0, num_moe)), 0);
    if (num_moe <= 0 || num_experts <= 1 || plan.expert_layers.empty()) return out;

    std::vector<int> moe_block_idx;
    moe_block_idx.reserve(static_cast<std::size_t>(num_moe));
    for (int b = 0; b < schedule.num_blocks(); ++b) {
        if (schedule.blocks[static_cast<std::size_t>(b)].ffn == FfnKind::moe) {
            moe_block_idx.push_back(b);
        }
    }
    if (static_cast<int>(moe_block_idx.size()) != num_moe) return out;

    std::vector<bool> layer_spilled(static_cast<std::size_t>(num_moe), false);
    std::size_t total_planned_lru = 0;
    int spilled_count = 0;
    bool any_fetch_scratch = false;

    for (int mi = 0; mi < num_moe; ++mi) {
        const int block_id = moe_block_idx[static_cast<std::size_t>(mi)];
        const gpu::LayerExpertPlan* matched = nullptr;
        for (const gpu::LayerExpertPlan& lep : plan.expert_layers) {
            if (lep.layer == block_id) {
                matched = &lep;
                break;
            }
        }
        if (matched == nullptr) continue;
        if (matched->peer_vram_slots > 0 || matched->primary_vram_slots >= num_experts) continue;

        const int fs = std::clamp(matched->fetch_scratch_slots, 0, num_experts - 1);
        const int max_lru = std::max(0, num_experts - 1 - fs);
        const int lru = std::clamp(matched->primary_vram_slots, 0, max_lru);
        if (lru == 0 && fs == 0) continue;

        layer_spilled[static_cast<std::size_t>(mi)] = true;
        out.layer_fetch_scratch_slots[static_cast<std::size_t>(mi)] = fs;
        out.layer_vram_slots[static_cast<std::size_t>(mi)] = lru;
        total_planned_lru += static_cast<std::size_t>(lru);
        if (fs > 0) any_fetch_scratch = true;
        ++spilled_count;
    }

    if (spilled_count == 0) return out;
    out.is_spilled = true;

    if (num_moe == static_cast<int>(k_moe_miss_weights.size()) && spilled_count == num_moe) {
        double wsum = 0.0;
        for (float wt : k_moe_miss_weights) wsum += wt;
        const int desired_floor = std::max(0, top_k * 2);
        const bool can_keep_floor =
            desired_floor > 0 &&
            total_planned_lru >=
                static_cast<std::size_t>(num_moe) * static_cast<std::size_t>(desired_floor);
        std::size_t assigned = 0;
        for (int mi = 0; mi < num_moe; ++mi) {
            const int max_lru = std::max(
                0, num_experts - 1 - out.layer_fetch_scratch_slots[static_cast<std::size_t>(mi)]);
            const int min_lru = can_keep_floor ? std::min(max_lru, desired_floor) : 0;
            const double raw = static_cast<double>(total_planned_lru) *
                               k_moe_miss_weights[static_cast<std::size_t>(mi)] / wsum;
            const int s = std::clamp(static_cast<int>(std::floor(raw)), min_lru, max_lru);
            out.layer_vram_slots[static_cast<std::size_t>(mi)] = s;
            assigned += static_cast<std::size_t>(s);
        }
        for (int mi = num_moe - 1; mi >= 0 && assigned > total_planned_lru; --mi) {
            int& s = out.layer_vram_slots[static_cast<std::size_t>(mi)];
            const int excess = static_cast<int>(std::min<std::size_t>(
                assigned - total_planned_lru, static_cast<std::size_t>(s)));
            s -= excess;
            assigned -= static_cast<std::size_t>(excess);
        }
        bool progressed = true;
        while (assigned < total_planned_lru && progressed) {
            progressed = false;
            for (int mi = 0; mi < num_moe && assigned < total_planned_lru; ++mi) {
                const int max_lru = std::max(
                    0,
                    num_experts - 1 - out.layer_fetch_scratch_slots[static_cast<std::size_t>(mi)]);
                int& s = out.layer_vram_slots[static_cast<std::size_t>(mi)];
                if (s < max_lru) {
                    ++s;
                    ++assigned;
                    progressed = true;
                }
            }
        }
    }

    int final_min_lru = num_experts;
    for (int mi = 0; mi < num_moe; ++mi) {
        if (layer_spilled[static_cast<std::size_t>(mi)]) {
            final_min_lru =
                std::min(final_min_lru, out.layer_vram_slots[static_cast<std::size_t>(mi)]);
        }
    }
    if (plan.resolved_spill_mode == SpillMode::hybrid) {
        out.floor_slots = std::min(final_min_lru, std::max(1, top_k));
    } else {
        out.floor_slots = any_fetch_scratch ? 0 : std::min(final_min_lru, 1);
    }
    return out;
}

}  // namespace seppia::models::nemochonk
