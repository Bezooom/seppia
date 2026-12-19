#include "models/common/dflash2/internal.h"

#include "core/check.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "core/uploader.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "seppia/vram.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::dflash2 {
namespace {

safetensors::Entry require_tensor(const safetensors::Bundle& bundle, std::string_view name) {
    if (auto e = bundle.find(name)) return e;
    const std::string prefixed = std::string("model.") + std::string(name);
    if (auto e = bundle.find(prefixed)) return e;
    if (name == "fc.weight") {
        if (auto e = bundle.find("encoder.fc.weight")) return e;
    } else if (name == "hidden_norm.weight") {
        if (auto e = bundle.find("encoder.output_norm_enc.weight")) return e;
    }
    throw std::runtime_error("dflash2: missing required tensor " + std::string(name));
}

void check_shape(const safetensors::TensorInfo& info, std::initializer_list<int64_t> want) {
    SEPPIA_CHECK(info.shape.size() == want.size(),
                 "dflash2: tensor rank mismatch for " + info.name);
    std::size_t idx = 0;
    for (int64_t d : want) {
        SEPPIA_CHECK(info.shape[idx] == d, "dflash2: tensor shape mismatch for " + info.name);
        ++idx;
    }
}

void upload_tensor_as_bf16(const safetensors::Entry& e, void* dst_dev, cuda::Uploader& uploader,
                           Stream stream) {
    const weights::Storage st = e->require_storage();
    if (st == weights::Storage::bf16) {
        const cuda::UploadSlice slice{
            e.file->mapped_file(),
            e->file_offset,
            e->bytes,
            dst_dev,
            nullptr,
        };
        uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
        return;
    }
    const std::vector<float> vals = e.file->read_f32(e->name);
    std::vector<uint16_t> bf16(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) bf16[i] = f32_to_bf16(vals[i]);
    const cuda::UploadSlice slice{
        nullptr,
        0,
        bf16.size() * sizeof(uint16_t),
        dst_dev,
        reinterpret_cast<const std::byte*>(bf16.data()),
    };
    uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
}

struct DenseSliceBytes {
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
};

DenseSliceBytes dense_slice_bytes(int rows, int cols, weights::DenseFormat fmt,
                                  int int4_group_elems = 128) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "dflash2: invalid dense matrix dimensions");
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t c = static_cast<std::size_t>(cols);
    if (fmt == weights::DenseFormat::bf16) {
        return {r * c * sizeof(uint16_t), 0};
    }
    if (fmt == weights::DenseFormat::int8 || fmt == weights::DenseFormat::fp8) {
        return {r * c, r * sizeof(float)};
    }
    if (fmt == weights::DenseFormat::int4) {
        SEPPIA_CHECK((cols % 128) == 0 && (int4_group_elems == 128 || int4_group_elems == 32),
                     "dflash2: int4 weights require cols % 128 == 0 and group 32 or 128");
        return {r * (c / 2u),
                r * (c / static_cast<std::size_t>(int4_group_elems)) * sizeof(uint16_t)};
    }
    throw std::invalid_argument("dflash2: only bf16, int8, and int4 weights supported");
}

void quantize_dense_bf16(const void* bf16_dev, int rows, int cols, weights::DenseFormat fmt,
                         int int4_group_elems, void* q_dst, void* s_dst, Stream stream) {
    if (fmt == weights::DenseFormat::int4) {
        const auto* src = static_cast<const __nv_bfloat16*>(bf16_dev);
        if (int4_group_elems == 32) {
            kernels::quantize_int4_g32(src, rows, cols, static_cast<uint32_t*>(q_dst),
                                       static_cast<uint16_t*>(s_dst), stream);
        } else {
            kernels::quantize_int4_g128(src, rows, cols, static_cast<uint32_t*>(q_dst),
                                        static_cast<uint16_t*>(s_dst), stream);
        }
        return;
    }
    if (fmt == weights::DenseFormat::fp8) {
        seppia::kernels::dense::quantize_fp8_rows(bf16_dev, rows, cols, q_dst,
                                                  static_cast<float*>(s_dst), stream);
        return;
    }
    SEPPIA_CHECK(fmt == weights::DenseFormat::int8,
                 "dflash2: only int8, fp8, and int4 quantization supported");
    seppia::kernels::dense::quantize_int8_rows(bf16_dev, rows, cols, static_cast<uint8_t*>(q_dst),
                                               static_cast<float*>(s_dst), stream);
}

void read_f32_as_bf16_into(const safetensors::Entry& e, uint16_t* dst, std::size_t expect_elems) {
    const std::vector<float> vals = e.file->read_f32(e->name);
    SEPPIA_CHECK(vals.size() == expect_elems, "dflash2: float element count mismatch");
    for (std::size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16(vals[i]);
}

weights::Dense load_stacked_dense(std::span<const safetensors::Entry> entries,
                                  std::span<const int> row_counts, int cols,
                                  weights::DenseFormat fmt, cuda::Heap& heap,
                                  cuda::DeviceBuffer& stage, cuda::Uploader& uploader,
                                  Stream stream, int int4_group_elems = 128) {
    int total_rows = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        check_shape(*entries[i].tensor, {row_counts[i], cols});
        total_rows += row_counts[i];
    }
    const DenseSliceBytes slice = dense_slice_bytes(total_rows, cols, fmt, int4_group_elems);
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    void* bf16_dst =
        (fmt == weights::DenseFormat::bf16) ? heap.alloc(slice.data_bytes, 256) : stage.data();
    SEPPIA_CHECK(fmt == weights::DenseFormat::bf16 || stage.bytes() >= bf16_bytes,
                 "dflash2: staging buffer too small for stacked matrix");

    std::size_t off_bytes = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::size_t part_bytes = static_cast<std::size_t>(row_counts[i]) *
                                       static_cast<std::size_t>(cols) * sizeof(uint16_t);
        upload_tensor_as_bf16(entries[i], static_cast<std::byte*>(bf16_dst) + off_bytes, uploader,
                              stream);
        off_bytes += part_bytes;
    }

    if (fmt == weights::DenseFormat::bf16) {
        return weights::Dense{bf16_dst, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt};
    }
    void* q_dst = heap.alloc(slice.data_bytes, 256);
    void* s_dst = heap.alloc(slice.scale_bytes, 256);
    quantize_dense_bf16(stage.data(), total_rows, cols, fmt, int4_group_elems, q_dst, s_dst,
                        stream);
    const int group_elems = (fmt == weights::DenseFormat::int4) ? int4_group_elems : 0;
    return weights::Dense{q_dst, s_dst, nullptr, nullptr, total_rows, cols, group_elems, fmt};
}

weights::Dense load_dense_matrix(const safetensors::Entry& e, int rows, int cols,
                                 weights::DenseFormat fmt, cuda::Heap& heap,
                                 cuda::DeviceBuffer& stage, cuda::Uploader& uploader,
                                 Stream stream, int int4_group_elems = 128) {
    const safetensors::Entry entries[1] = {e};
    const int row_counts[1] = {rows};
    return load_stacked_dense(entries, row_counts, cols, fmt, heap, stage, uploader, stream,
                              int4_group_elems);
}

std::size_t estimate_non_codebook_vram_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                             std::size_t kv_ring_bytes,
                                             std::size_t scratch_bytes) {
    auto mat_bytes = [](int rows, int cols, weights::DenseFormat fmt, int group_elems = 128) {
        const DenseSliceBytes s = dense_slice_bytes(rows, cols, fmt, group_elems);
        return math::align_up(s.data_bytes, 256) + math::align_up(s.scale_bytes, 256);
    };
    const int hidden = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;
    const bool use_int4_g32_heavy =
        weight_format != weights::DenseFormat::bf16 && (hidden % 128) == 0 && (q_dim % 128) == 0 &&
        (inter % 128) == 0;
    const weights::DenseFormat heavy_fmt =
        use_int4_g32_heavy ? weights::DenseFormat::int4 : weight_format;
    const int heavy_grp = use_int4_g32_heavy ? 32 : 128;

    std::size_t total = 2u * kv_ring_bytes + scratch_bytes;
    total += mat_bytes(hidden, tap_cols, weight_format);
    total += mat_bytes(cfg.selector_rank, hidden, weight_format);
    std::size_t per_layer = mat_bytes(q_dim + 2 * kv_dim, hidden, weight_format);
    per_layer += mat_bytes(hidden, q_dim, heavy_fmt, heavy_grp);
    per_layer += mat_bytes(2 * inter, hidden, heavy_fmt, heavy_grp);
    per_layer += mat_bytes(hidden, inter, heavy_fmt, heavy_grp);
    if (cfg.conv_kernel_size > 0) {
        per_layer += 2u * mat_bytes(cfg.conv_proj_out(), hidden, weight_format);
    }
    total += static_cast<std::size_t>(cfg.num_layers) * per_layer;
    return total;
}

std::size_t codebook_quant_stage_bytes(int rows, int cols, weights::DenseFormat fmt) {
    constexpr std::size_t k_align_bytes = 256;
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    const DenseSliceBytes s = dense_slice_bytes(rows, cols, fmt);
    return math::align_up(bf16_bytes, k_align_bytes) +
           math::align_up(s.data_bytes, k_align_bytes) +
           math::align_up(s.scale_bytes, k_align_bytes);
}

weights::Dense load_codebook_to_host(const safetensors::Entry& e, int rows, int cols,
                                     weights::DenseFormat fmt, std::byte* host_data_dst,
                                     std::byte* host_scale_dst, void* dev_data_dst,
                                     void* dev_scale_dst, cuda::DeviceBuffer& stage,
                                     cuda::Uploader& uploader, Stream stream) {
    check_shape(*e.tensor, {rows, cols});
    const weights::Storage st = e->require_storage();
    const bool is_bf16_storage = (st == weights::Storage::bf16);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t row_bf16_bytes = static_cast<std::size_t>(cols) * sizeof(uint16_t);
    const std::size_t total_bf16_bytes = static_cast<std::size_t>(rows) * row_bf16_bytes;
    if (is_bf16_storage) {
        SEPPIA_CHECK(e->bytes == total_bf16_bytes, "dflash2: codebook byte size mismatch");
    }

    if (fmt == weights::DenseFormat::bf16) {
        if (is_bf16_storage) {
            uploader.read_host(host_data_dst, e.file->mapped_file(), e->file_offset,
                               total_bf16_bytes);
        } else {
            read_f32_as_bf16_into(e, reinterpret_cast<uint16_t*>(host_data_dst), elems);
        }
        return weights::Dense{dev_data_dst, nullptr, nullptr, nullptr, rows, cols, 0, fmt};
    }

    constexpr std::size_t k_align_bytes = 256;
    constexpr int k_max_chunk_rows = 16384;
    const DenseSliceBytes row_slice = dense_slice_bytes(1, cols, fmt);
    const std::size_t per_row_bytes = row_bf16_bytes + row_slice.data_bytes + row_slice.scale_bytes;
    const std::size_t max_rows = static_cast<std::size_t>(std::min(rows, k_max_chunk_rows));
    std::size_t fit_rows = 0;
    if (codebook_quant_stage_bytes(static_cast<int>(max_rows), cols, fmt) <= stage.bytes()) {
        fit_rows = max_rows;
    } else {
        const std::size_t max_pad = 3u * (k_align_bytes - 1u);
        fit_rows = stage.bytes() > max_pad ? ((stage.bytes() - max_pad) / per_row_bytes) : 0;
        if (fit_rows == 0 && codebook_quant_stage_bytes(1, cols, fmt) <= stage.bytes()) {
            fit_rows = 1;
        }
    }
    const int chunk_rows = static_cast<int>(std::min(max_rows, fit_rows));
    SEPPIA_CHECK(chunk_rows > 0 &&
                     codebook_quant_stage_bytes(chunk_rows, cols, fmt) <= stage.bytes(),
                 "dflash2: staging buffer too small for host codebook chunk");

    std::vector<uint16_t> converted_bf16;
    if (!is_bf16_storage) {
        converted_bf16.resize(elems);
        read_f32_as_bf16_into(e, converted_bf16.data(), elems);
    }

    auto* stage_base = static_cast<std::byte*>(stage.data());
    for (int row_off = 0; row_off < rows; row_off += chunk_rows) {
        const int n = std::min(chunk_rows, rows - row_off);
        const std::size_t bf16_bytes = static_cast<std::size_t>(n) * row_bf16_bytes;
        const std::size_t q_bytes = static_cast<std::size_t>(n) * row_slice.data_bytes;
        const std::size_t s_bytes = static_cast<std::size_t>(n) * row_slice.scale_bytes;

        void* chunk_bf16 = stage_base;
        void* chunk_q = stage_base + math::align_up(bf16_bytes, k_align_bytes);
        void* chunk_s = static_cast<std::byte*>(chunk_q) + math::align_up(q_bytes, k_align_bytes);

        const cuda::UploadSlice slice =
            is_bf16_storage
                ? cuda::UploadSlice{e.file->mapped_file(),
                                    e->file_offset +
                                        static_cast<uint64_t>(row_off) * row_bf16_bytes,
                                    bf16_bytes, chunk_bf16, nullptr}
                : cuda::UploadSlice{nullptr, 0, bf16_bytes, chunk_bf16,
                                    reinterpret_cast<const std::byte*>(converted_bf16.data()) +
                                        static_cast<std::size_t>(row_off) * row_bf16_bytes};
        uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
        quantize_dense_bf16(chunk_bf16, n, cols, fmt, 128, chunk_q, chunk_s, stream);

        CUDA_CHECK(cudaMemcpyAsync(
            host_data_dst + static_cast<std::size_t>(row_off) * row_slice.data_bytes, chunk_q,
            q_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            host_scale_dst + static_cast<std::size_t>(row_off) * row_slice.scale_bytes, chunk_s,
            s_bytes, cudaMemcpyDeviceToHost, stream));
        cuda::sync_setup(stream);
    }

    const int group_elems = (fmt == weights::DenseFormat::int4) ? 128 : 0;
    return weights::Dense{dev_data_dst, dev_scale_dst, nullptr, nullptr, rows, cols, group_elems,
                          fmt};
}

const __nv_bfloat16* load_bf16_tensor(const safetensors::Entry& e,
                                      std::initializer_list<int64_t> want, cuda::Heap& heap,
                                      cuda::Uploader& uploader, Stream stream) {
    check_shape(*e.tensor, want);
    std::size_t elems = 1;
    for (int64_t d : want) elems *= static_cast<std::size_t>(d);
    void* dst = heap.alloc(elems * sizeof(uint16_t), 256);
    upload_tensor_as_bf16(e, dst, uploader, stream);
    return static_cast<const __nv_bfloat16*>(dst);
}

std::filesystem::path resolve_dflash2_path(const draft::Settings& settings,
                                           const std::filesystem::path& model_path) {
    if (settings.weights_path.has_value()) {
        if (auto dir = resolve_checkpoint_dir(*settings.weights_path)) return *dir;
        throw std::runtime_error("dflash2: invalid checkpoint path " +
                                 settings.weights_path->string());
    }
    if (auto discovered = discover_checkpoint(model_path)) return *discovered;
    if (is_dflash2_checkpoint(model_path)) {
        if (auto dir = resolve_checkpoint_dir(model_path)) return *dir;
    }
    throw std::runtime_error(
        "dflash2: no DFlash2 checkpoint found; pass --drafter-path <dflash2-dir>");
}

}  // namespace

DFlash2::DFlash2(const draft::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                 const std::filesystem::path& model_path,
                 const draft::SharedWeights& shared_weights, int max_ctx_tokens, Stream stream)
    : facts_(facts),
      use_cuda_graphs_(use_cuda_graphs),
      weight_format_(settings.weight_format == weights::DenseFormat::int4
                         ? weights::DenseFormat::int4
                         : (settings.weight_format == weights::DenseFormat::int8
                                ? weights::DenseFormat::int8
                                : weights::DenseFormat::bf16)),
      min_confidence_((settings.min_confidence_explicit ||
                       std::fabs(settings.min_confidence - 0.8f) > 1e-6f)
                          ? settings.min_confidence
                          : 0.0f),
      step_cost_ratio_((settings.min_confidence_explicit && settings.min_confidence <= 0.0f)
                           ? 0.0f
                           : k_default_step_cost_ratio),
      c0_ratio_(k_default_c0_ratio),
      last_stream_(stream),
      vram_reserve_bytes_(settings.vram_reserve_bytes) {
    const std::filesystem::path dir = resolve_dflash2_path(settings, model_path);
    cfg_ = load_config(dir);
    ring_slots_ = cfg_.effective_ring_slots(max_ctx_tokens);
    max_tokens_ = (settings.max_tokens_explicit || settings.max_tokens != 7)
                      ? std::clamp(settings.max_tokens, 1, cfg_.num_draft_tokens())
                      : cfg_.num_draft_tokens();

    validate_shared_weights(cfg_, shared_weights);

    valid_vocab_ = shared_weights.unembed.rows;
    if (shared_weights.valid_vocab_size > 0) {
        valid_vocab_ = std::min(valid_vocab_, shared_weights.valid_vocab_size);
    }
    if (cfg_.valid_vocab_size > 0) {
        valid_vocab_ = std::min(valid_vocab_, cfg_.valid_vocab_size);
    }
    SEPPIA_CHECK(valid_vocab_ >= cfg_.selector_top_k,
                 "dflash2: valid_vocab_size smaller than selector_top_k");
    cfg_.selector_top_k =
        std::min(valid_vocab_, std::clamp(std::max(cfg_.selector_top_k, k_min_selector_top_k), 1,
                                          k_max_top_k));

    shared_ = shared_weights;


    const std::array<std::pair<int, int>, 5> k_measure_shapes = {{
        {0, 0},
        {1, std::min(cfg_.block_size, k_max_batch_draft_rows)},
        {4, std::min(cfg_.block_size, k_max_batch_draft_rows / 4)},
        {8, std::min(cfg_.block_size, k_max_batch_draft_rows / 8)},
        {16, std::min(cfg_.block_size, k_max_batch_draft_rows / 16)},
    }};
    auto measure_shapes = [&](bool with_strip_map, int map_strips, bool with_compact_q4 = false) {
        std::size_t peak = 0;
        for (const auto& [slot_count, block_tokens] : k_measure_shapes) {
            if (slot_count > 0 && block_tokens < 2) continue;
            peak = std::max(
                peak, measure_draft_scratch_bytes(cfg_, weight_format_, shared_weights.unembed,
                                                  valid_vocab_, with_strip_map, map_strips,
                                                  slot_count, block_tokens, with_compact_q4));
        }
        return peak;
    };
    std::size_t draft_ws = measure_shapes(false, 0, false);
    if (kernels::supports_compact_q4_head(shared_weights.unembed)) {
        draft_ws = std::max(draft_ws, measure_shapes(false, 0, true));
    }
    if (shared_weights.unembed.format != weights::DenseFormat::exl3) {
        const ShortlistTierPlan plan = plan_shortlist_tiers(valid_vocab_, cfg_.selector_top_k);
        if (plan.count > 1) {
            static constexpr int32_t k_sentinel_row = 0;
            weights::Dense mapped_unembed = shared_weights.unembed;
            mapped_unembed.row_map = &k_sentinel_row;
            for (int t = 0; t < plan.count - 1; ++t) {
                const int tv = plan.vocabs[static_cast<std::size_t>(t)];
                for (const auto& [slot_count, block_tokens] : k_measure_shapes) {
                    if (slot_count > 0 && block_tokens < 2) continue;
                    draft_ws = std::max(
                        draft_ws,
                        measure_draft_scratch_bytes(cfg_, weight_format_, mapped_unembed, tv, false,
                                                    0, slot_count, block_tokens, false));
                }
            }
        }
    }
    if (shared_weights.unembed.format == weights::DenseFormat::exl3) {
        for (int tier_strips : {k_exl3_shortlist_tier0_strips, k_exl3_shortlist_tier1_strips,
                                k_exl3_shortlist_tier2_strips}) {
            if ((shared_weights.unembed.rows / 128) >= tier_strips) {
                draft_ws = std::max(draft_ws, measure_shapes(true, tier_strips));
            }
        }
    }
    constexpr std::size_t k_max_draft_ws_bytes = std::size_t{64} << 20;
    SEPPIA_CHECK(draft_ws < k_max_draft_ws_bytes,
                 "dflash2: unexpected draft scratch inflation (" +
                     std::to_string(draft_ws >> 20) + " MiB >= 64 MiB)");
    std::size_t commit_ws = 0;
    for (int cw : {1, 8, 9, 255, k_ctx_chunk_rows}) {
        if (cw <= k_ctx_chunk_rows) {
            commit_ws =
                std::max(commit_ws, measure_commit_scratch_bytes(cfg_, weight_format_, cw));
        }
    }
    scratch_bytes_ = std::max(draft_ws, commit_ws);

    const std::size_t layer_kv_bytes = static_cast<std::size_t>(ring_slots_) *
                                       static_cast<std::size_t>(cfg_.kv_dim()) * sizeof(uint16_t);
    kv_ring_bytes_ = static_cast<std::size_t>(cfg_.num_layers) * 2u * layer_kv_bytes;

    safetensors::Bundle bundle(dir);
    cuda::Uploader uploader;

    if (weight_format_ == weights::DenseFormat::int4 &&
        ((cfg_.hidden_size % 128) != 0 || (cfg_.q_dim() % 128) != 0 ||
         (cfg_.intermediate_size % 128) != 0)) {
        weight_format_ = weights::DenseFormat::int8;
        perf::state().note("dflash2_int4_align_fallback",
                           "unaligned drafter dims; fell back from int4 to int8");
        log::info("dflash2: unaligned dims for int4; falling back to int8");
    }
    const weights::DenseFormat codebook_fmt =
        (weight_format_ == weights::DenseFormat::int4 && (cfg_.selector_rank % 128) == 0)
            ? weights::DenseFormat::int4
            : (weight_format_ == weights::DenseFormat::bf16 ? weights::DenseFormat::bf16
                                                            : weights::DenseFormat::int8);

    const CodebookLayout cb_layout =
        plan_codebook_layout(cfg_.vocab_size, cfg_.selector_rank, codebook_fmt);
    codebook_bytes_ = cb_layout.total_bytes;

    const std::size_t avail_vram_bytes = vram::usable_bytes(-1, 0, 0);
    const std::size_t dflash_base_bytes =
        estimate_non_codebook_vram_bytes(cfg_, weight_format_, kv_ring_bytes_, scratch_bytes_);
    const bool want_host_codebooks = should_use_host_codebooks(
        settings.host_codebooks, avail_vram_bytes, settings.vram_reserve_bytes, dflash_base_bytes,
        cb_layout.total_bytes);
    const bool is_auto_host_fallback = !settings.host_codebooks.has_value() && want_host_codebooks;

    void* cb_dev_base = nullptr;
    if (want_host_codebooks) {
        std::string pin_err;
        auto pinned =
            cuda::try_pin(cb_layout.total_bytes, os::host_pin_headroom_bytes(), &pin_err, nullptr);
        if (pinned.has_value()) {
            cb_dev_base = pinned->device_ptr(&pin_err);
        }
        if (pinned.has_value() && cb_dev_base != nullptr) {
            codebooks_host_ = std::move(*pinned);
            codebooks_on_host_ = true;
            if (is_auto_host_fallback) {
                perf::state().note(
                    "dflash2_host_codebooks",
                    "tight VRAM headroom (<512 MiB); using pinned host UVA codebooks");
                log::info("dflash2: codebooks placed on pinned host UVA (tight VRAM headroom)");
            }
        } else {
            const std::string reason = pin_err.empty() ? "host pin unavailable" : pin_err;
            perf::state().note("dflash2_codebook_vram", reason.c_str());
            log::info("dflash2: codebooks falling back to VRAM (" + reason + ")");
        }
    }

    std::size_t max_stage_bytes = 0;
    if (weight_format_ != weights::DenseFormat::bf16) {
        const std::size_t cb_bytes = static_cast<std::size_t>(cfg_.vocab_size) *
                                     static_cast<std::size_t>(cfg_.selector_rank) * sizeof(uint16_t);
        const std::size_t gate_up_bytes = static_cast<std::size_t>(2 * cfg_.intermediate_size) *
                                          static_cast<std::size_t>(cfg_.hidden_size) *
                                          sizeof(uint16_t);
        const std::size_t fc_bytes = static_cast<std::size_t>(cfg_.hidden_size) *
                                     static_cast<std::size_t>(cfg_.num_taps() * cfg_.hidden_size) *
                                     sizeof(uint16_t);
        const std::size_t qkv_bytes =
            static_cast<std::size_t>(cfg_.q_dim() + 2 * cfg_.kv_dim()) *
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(uint16_t);
        const std::size_t cb_stage_bytes =
            codebooks_on_host_
                ? std::max(codebook_quant_stage_bytes(std::min(cfg_.vocab_size, 256),
                                                      cfg_.selector_rank, codebook_fmt),
                           std::min(cb_bytes, std::size_t{16} << 20))
                : cb_bytes;
        max_stage_bytes = std::max({cb_stage_bytes, gate_up_bytes, fc_bytes, qkv_bytes});
    }
    cuda::DeviceBuffer stage(max_stage_bytes);
    struct StreamDrainGuard {
        Stream s;
        bool armed = true;
        ~StreamDrainGuard() noexcept {
            if (armed) cuda::drain_teardown(s);
        }
    } drain_guard{stream};

    const int hidden = cfg_.hidden_size;
    const int inter = cfg_.intermediate_size;
    const int q_dim = cfg_.q_dim();
    const int kv_dim = cfg_.kv_dim();
    const int tap_cols = cfg_.num_taps() * hidden;
    const int conv_taps = cfg_.conv_kernel_size;
    const int conv_proj_out = cfg_.conv_proj_out();

    const weights::DenseFormat ctx_proj_fmt =
        (weight_format_ == weights::DenseFormat::int8 && facts_.has_fp8 && (tap_cols % 16) == 0 &&
         (hidden % 16) == 0 && (q_dim % 16) == 0 && (kv_dim % 16) == 0)
            ? weights::DenseFormat::fp8
            : weight_format_;
    fc_ = make_linear_desc(hidden, tap_cols, ctx_proj_fmt, &facts_, &paths_);
    fc_.w = load_dense_matrix(require_tensor(bundle, "fc.weight"), hidden, tap_cols, ctx_proj_fmt,
                              heap_, stage, uploader, stream);
    hidden_norm_ = {
        load_bf16_tensor(require_tensor(bundle, "hidden_norm.weight"), {hidden}, heap_, uploader,
                         stream),
        cfg_.rms_norm_eps};
    final_norm_ = {
        load_bf16_tensor(require_tensor(bundle, "norm.weight"), {hidden}, heap_, uploader, stream),
        cfg_.rms_norm_eps};

    selector_proj_ = make_linear_desc(cfg_.selector_rank, hidden, weight_format_, &facts_, &paths_);
    selector_proj_.w = load_dense_matrix(
        require_tensor(bundle, "candidate_selector.hidden_projection.weight"), cfg_.selector_rank,
        hidden, weight_format_, heap_, stage, uploader, stream);
    const safetensors::Entry pred_entry =
        require_tensor(bundle, "candidate_selector.predecessor_codebook");
    const safetensors::Entry succ_entry =
        require_tensor(bundle, "candidate_selector.successor_codebook");
    if (codebooks_on_host_) {
        std::byte* host_base = codebooks_host_.data();
        auto* dev_base = static_cast<std::byte*>(cb_dev_base);
        auto load_cb = [&](const safetensors::Entry& entry, std::size_t data_off,
                           std::size_t scale_off) {
            std::byte* s_host = cb_layout.scale_bytes > 0 ? (host_base + scale_off) : nullptr;
            void* s_dev = cb_layout.scale_bytes > 0 ? (dev_base + scale_off) : nullptr;
            return load_codebook_to_host(entry, cfg_.vocab_size, cfg_.selector_rank, codebook_fmt,
                                         host_base + data_off, s_host, dev_base + data_off, s_dev,
                                         stage, uploader, stream);
        };
        pred_codebook_ =
            load_cb(pred_entry, cb_layout.pred_data_off_bytes, cb_layout.pred_scale_off_bytes);
        succ_codebook_ =
            load_cb(succ_entry, cb_layout.succ_data_off_bytes, cb_layout.succ_scale_off_bytes);
    } else {
        pred_codebook_ = load_dense_matrix(pred_entry, cfg_.vocab_size, cfg_.selector_rank,
                                           codebook_fmt, heap_, stage, uploader, stream);
        succ_codebook_ = load_dense_matrix(succ_entry, cfg_.vocab_size, cfg_.selector_rank,
                                           codebook_fmt, heap_, stage, uploader, stream);
    }

    layers_.resize(static_cast<std::size_t>(cfg_.num_layers));
    kv_ring_base_ = static_cast<std::byte*>(heap_.alloc(kv_ring_bytes_, 256));
    checkpoint_buf_ = static_cast<std::byte*>(heap_.alloc(kv_ring_bytes_, 256));
    scratch_base_ = heap_.alloc(scratch_bytes_, 256);
    params_dev_ = static_cast<DeviceParams*>(heap_.alloc(sizeof(DeviceParams), 256));
    batch_params_dev_ =
        static_cast<BatchDeviceParams*>(heap_.alloc(sizeof(BatchDeviceParams), 256));
    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    commit_taps_stage_dev_ = static_cast<__nv_bfloat16*>(heap_.alloc(
        static_cast<std::size_t>(stage_rows) * static_cast<std::size_t>(tap_cols) *
            sizeof(__nv_bfloat16),
        256));
    ctx_kv_proj_max_rows_ = stage_rows;
    ctx_kv_proj_layer_stride_elems_ = stage_rows * (2 * kv_dim);
    ctx_kv_proj_dev_ = static_cast<__nv_bfloat16*>(heap_.alloc(
        static_cast<std::size_t>(cfg_.num_layers) *
            static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_) * sizeof(__nv_bfloat16),
        256));
    embed_on_host_ = shared_weights.embed_on_host;
    if (embed_on_host_) {
        SEPPIA_CHECK(shared_weights.embed.format == weights::DenseFormat::bf16,
                     "dflash2: host embedding requires bf16 format");
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        embed_stage_dev_ = static_cast<__nv_bfloat16*>(
            heap_.alloc(static_cast<std::size_t>(stage_rows) * row_bytes, 256));
        const auto* mask_row = static_cast<const std::byte*>(shared_weights.embed.data) +
                               static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        for (int row = 0; row < stage_rows; ++row) {
            CUDA_CHECK(cudaMemcpyAsync(
                embed_stage_dev_ +
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg_.hidden_size),
                mask_row, row_bytes, cudaMemcpyHostToDevice, stream));
        }
    }

    const bool use_int4_g32_heavy =
        weight_format_ != weights::DenseFormat::bf16 && (hidden % 128) == 0 && (q_dim % 128) == 0 &&
        (inter % 128) == 0;
    const weights::DenseFormat heavy_fmt =
        use_int4_g32_heavy ? weights::DenseFormat::int4 : weight_format_;
    const int heavy_grp = use_int4_g32_heavy ? 32 : 128;

    for (int l = 0; l < cfg_.num_layers; ++l) {
        LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
        const std::string pfx = "layers." + std::to_string(l) + ".";

        ly.input_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "input_layernorm.weight"), {hidden},
                             heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.post_attn_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "post_attention_layernorm.weight"),
                             {hidden}, heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.q_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "self_attn.q_norm.weight"),
                             {cfg_.head_dim}, heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.k_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "self_attn.k_norm.weight"),
                             {cfg_.head_dim}, heap_, uploader, stream),
            cfg_.rms_norm_eps};

        const std::array<safetensors::Entry, 3> qkv_entries = {
            require_tensor(bundle, pfx + "self_attn.q_proj.weight"),
            require_tensor(bundle, pfx + "self_attn.k_proj.weight"),
            require_tensor(bundle, pfx + "self_attn.v_proj.weight"),
        };
        const std::array<int, 3> qkv_rows = {q_dim, kv_dim, kv_dim};
        ly.qkv_proj =
            make_linear_desc(q_dim + 2 * kv_dim, hidden, ctx_proj_fmt, &facts_, &paths_);
        ly.qkv_proj.w = load_stacked_dense(qkv_entries, qkv_rows, hidden, ctx_proj_fmt, heap_,
                                           stage, uploader, stream);

        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, ctx_proj_fmt, &facts_, &paths_);
        const auto kv_slice = weights::slice_rows(ly.qkv_proj.w, q_dim, 2 * kv_dim);
        SEPPIA_CHECK(kv_slice.has_value(), "dflash2: failed to slice kv_proj from qkv_proj");
        ly.kv_proj.w = *kv_slice;

        ly.o_proj = make_linear_desc(hidden, q_dim, heavy_fmt, &facts_, &paths_, heavy_grp);
        ly.o_proj.w = load_dense_matrix(require_tensor(bundle, pfx + "self_attn.o_proj.weight"),
                                        hidden, q_dim, heavy_fmt, heap_, stage, uploader, stream,
                                        heavy_grp);

        const std::array<safetensors::Entry, 2> gu_entries = {
            require_tensor(bundle, pfx + "mlp.gate_proj.weight"),
            require_tensor(bundle, pfx + "mlp.up_proj.weight"),
        };
        const std::array<int, 2> gu_rows = {inter, inter};
        ly.mlp.fc1 = make_linear_desc(2 * inter, hidden, heavy_fmt, &facts_, &paths_, heavy_grp);
        ly.mlp.fc1.w = load_stacked_dense(gu_entries, gu_rows, hidden, heavy_fmt, heap_, stage,
                                          uploader, stream, heavy_grp);
        ly.mlp.fc2 = make_linear_desc(hidden, inter, heavy_fmt, &facts_, &paths_, heavy_grp);
        ly.mlp.fc2.w = load_dense_matrix(require_tensor(bundle, pfx + "mlp.down_proj.weight"),
                                         hidden, inter, heavy_fmt, heap_, stage, uploader, stream,
                                         heavy_grp);
        ly.mlp.act = nn::Activation::swiglu;
        ly.mlp.chunk_rows = k_ctx_chunk_rows;

        if (conv_taps > 0) {
            ly.attn_conv_base = load_bf16_tensor(
                require_tensor(bundle, pfx + "attention_conv.base_kernel"), {2, conv_taps, hidden},
                heap_, uploader, stream);
            ly.attn_conv_proj =
                make_linear_desc(conv_proj_out, hidden, weight_format_, &facts_, &paths_);
            ly.attn_conv_proj.w = load_dense_matrix(
                require_tensor(bundle, pfx + "attention_conv.kernel_projection.weight"),
                conv_proj_out, hidden, weight_format_, heap_, stage, uploader, stream);

            ly.mlp_conv_base =
                load_bf16_tensor(require_tensor(bundle, pfx + "mlp_conv.base_kernel"),
                                 {2, conv_taps, hidden}, heap_, uploader, stream);
            ly.mlp_conv_proj =
                make_linear_desc(conv_proj_out, hidden, weight_format_, &facts_, &paths_);
            ly.mlp_conv_proj.w = load_dense_matrix(
                require_tensor(bundle, pfx + "mlp_conv.kernel_projection.weight"), conv_proj_out,
                hidden, weight_format_, heap_, stage, uploader, stream);
        }

        const std::size_t off = static_cast<std::size_t>(l) * 2u * layer_kv_bytes;
        ly.k_ring = reinterpret_cast<__nv_bfloat16*>(kv_ring_base_ + off);
        ly.v_ring = reinterpret_cast<__nv_bfloat16*>(kv_ring_base_ + off + layer_kv_bytes);
    }

    CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
    CUDA_CHECK(cudaMemsetAsync(params_dev_, 0, sizeof(DeviceParams), stream));
    CUDA_CHECK(cudaMemsetAsync(batch_params_dev_, 0, sizeof(BatchDeviceParams), stream));
    {
        constexpr std::size_t k_cascade_io_bytes = 256;
        auto pinned = cuda::try_pin(k_cascade_io_bytes);
        cascade_io_pinned_ =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_cascade_io_bytes);
    }
    init_shortlist(stream);
    cuda::sync_setup(stream);

    uint64_t fp = math::fnv1a64("seppia.draft.dflash2.v1");
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.num_layers));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.hidden_size));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.block_size));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.selector_rank));
    fp = math::hash_combine(fp, static_cast<uint64_t>(ring_slots_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(weight_format_));
    if (exl3_strip_mode_) {
        fp = math::hash_combine(fp, math::fnv1a64("exl3_strips.v2"));
        fp = math::hash_combine(fp, static_cast<uint64_t>(total_strips_));
        fp = math::hash_combine(fp, static_cast<uint64_t>(pinned_tail_count_));
        fp = math::hash_combine(fp, static_cast<uint64_t>(k_exl3_shortlist_hot_strips));
        fp = math::hash_combine(fp, static_cast<uint64_t>(num_tiers_));
    }
    fingerprint_hash_ = fp;

    if (use_cuda_graphs_) ensure_graph(stream);
    drain_guard.armed = false;

    std::string exl3_note;
    if (shared_.unembed.format == weights::DenseFormat::exl3) {
        if (exl3_strip_mode_) {
            exl3_note = ", exl3_strips=";
            for (int t = 0; t < num_tiers_; ++t) {
                if (t > 0) exl3_note.push_back('/');
                exl3_note += std::to_string(tiers_[static_cast<std::size_t>(t)].map_strips);
            }
            exl3_note += " (tail=" + std::to_string(pinned_tail_count_) +
                         ", hot=" + std::to_string(k_exl3_shortlist_hot_strips) + ")";
        } else {
            exl3_note = ", exl3_strips=off";
        }
    }
    char msg[512];
    const std::string_view wf_name = weights::name_of(weight_format_);
    const std::string_view hf_name = weights::name_of(heavy_fmt);
    const std::string_view cf_name = weights::name_of(ctx_proj_fmt);
    std::snprintf(msg, sizeof(msg),
                  "dflash2: loaded %d layers, block=%d, ring=%d, format=%.*s "
                  "(proj=%.*s, ctx=%.*s), codebooks=%s(%.1f MiB), "
                  "draft_ws=%.2f MiB, commit_ws=%.2f MiB, scratch=%.2f MiB, heap=%.1f MiB%s",
                  cfg_.num_layers, cfg_.block_size, ring_slots_,
                  static_cast<int>(wf_name.size()), wf_name.data(),
                  static_cast<int>(hf_name.size()), hf_name.data(),
                  static_cast<int>(cf_name.size()), cf_name.data(),
                  codebooks_on_host_ ? "host" : "vram",
                  static_cast<double>(codebook_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(draft_ws) / (1024.0 * 1024.0),
                  static_cast<double>(commit_ws) / (1024.0 * 1024.0),
                  static_cast<double>(scratch_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(heap_.used_bytes()) / (1024.0 * 1024.0),
                  exl3_note.c_str());
    log::info(msg);
}

DFlash2::~DFlash2() noexcept {
    batch_draft_graphs_.clear(last_stream_);
    batch_commit_graphs_.clear(last_stream_);
    cuda::drain_teardown(last_stream_);
}

void DFlash2::init_shortlist(Stream stream) {
    const int env_vocab = env::integer_or("SEPPIA_DFLASH2_VOCAB", 0);
    if (env_vocab > 0) {
        vocab_override_ = std::clamp(env_vocab, cfg_.selector_top_k, valid_vocab_);
    }

    num_tiers_ = 0;
    active_tier_ = 0;
    exl3_strip_mode_ = false;
    total_strips_ = 0;
    pinned_tail_begin_ = 0;
    pinned_tail_count_ = 0;
    shortlist_pin_phase_ = 0;

    if (shared_.unembed.format == weights::DenseFormat::exl3) {
        total_strips_ = std::min(shared_.unembed.rows / 128, (valid_vocab_ + 127) / 128);
        pinned_tail_count_ = std::min(k_exl3_shortlist_tail_strips, total_strips_);
        pinned_tail_begin_ = total_strips_ - pinned_tail_count_;
        const bool allow_exl3_pruned =
            (vocab_override_ == 0) && (shared_.unembed.row_map == nullptr) &&
            seppia::kernels::dense::exl3_supports_gemv_topk(shared_.unembed, max_tokens_,
                                                            cfg_.selector_top_k) &&
            (k_exl3_shortlist_tier0_strips < total_strips_ - 32) &&
            (k_exl3_shortlist_tier0_strips > pinned_tail_count_ + k_exl3_shortlist_hot_strips);
        if (!allow_exl3_pruned) {
            const int v = (vocab_override_ > 0) ? vocab_override_ : valid_vocab_;
            const int s = std::min(shared_.unembed.rows / 128, (v + 127) / 128);
            tiers_[0] = ShortlistTier{v, v, nullptr, 0, s, s, nullptr};
            num_tiers_ = 1;
            return;
        }

        constexpr std::array<int, 3> k_strip_candidates = {
            k_exl3_shortlist_tier0_strips, k_exl3_shortlist_tier1_strips,
            k_exl3_shortlist_tier2_strips};
        std::size_t map_elems = 0;
        for (int ts : k_strip_candidates) {
            const int prefix = ts - pinned_tail_count_ - k_exl3_shortlist_hot_strips;
            if (ts < total_strips_ - 32 && prefix > 0 &&
                prefix + k_exl3_shortlist_hot_strips <= pinned_tail_begin_ &&
                num_tiers_ < k_max_shortlist_tiers - 1) {
                const int hot_off = prefix + pinned_tail_count_;
                const int v_approx = std::min(valid_vocab_, ts * 128);
                tiers_[static_cast<std::size_t>(num_tiers_)] =
                    ShortlistTier{v_approx, hot_off, nullptr, 0, prefix, ts, nullptr};
                map_elems += static_cast<std::size_t>(ts);
                ++num_tiers_;
            }
        }
        if (num_tiers_ == 0) {
            tiers_[0] =
                ShortlistTier{valid_vocab_, valid_vocab_, nullptr, 0, total_strips_, total_strips_,
                              nullptr};
            num_tiers_ = 1;
            return;
        }
        tiers_[static_cast<std::size_t>(num_tiers_)] = ShortlistTier{
            valid_vocab_, total_strips_, nullptr, 0, total_strips_, total_strips_, nullptr};
        ++num_tiers_;
        exl3_strip_mode_ = true;

        const int pruned_tiers = num_tiers_ - 1;
        shortlist_map_dev_ =
            static_cast<int32_t*>(heap_.alloc(map_elems * sizeof(int32_t), 256));
        const std::size_t hot_pin_bytes =
            std::size_t{2} * static_cast<std::size_t>(pruned_tiers) *
            k_exl3_shortlist_hot_strips * sizeof(int32_t);
        auto pinned = cuda::try_pin(hot_pin_bytes);
        if (!pinned) {
            perf::state().note("unpinned_host", "dflash2: exl3 strip hot buffer fell back to pageable");
        }
        shortlist_hot_pinned_ =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hot_pin_bytes);
        hot_mask_.assign(static_cast<std::size_t>(total_strips_), 0u);

        std::vector<int32_t> host_init(map_elems);
        std::size_t off = 0;
        for (int t = 0; t < pruned_tiers; ++t) {
            ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            st.strip_map_dev = shortlist_map_dev_ + off;
            for (int i = 0; i < st.prefix_strips; ++i) {
                host_init[off + static_cast<std::size_t>(i)] = i;
            }
            for (int i = 0; i < pinned_tail_count_; ++i) {
                host_init[off + static_cast<std::size_t>(st.prefix_strips + i)] =
                    pinned_tail_begin_ + i;
            }
            const uint8_t bit = static_cast<uint8_t>(1u << t);
            for (int s = 0; s < k_exl3_shortlist_hot_strips; ++s) {
                const int32_t sid = st.prefix_strips + s;
                host_init[off + static_cast<std::size_t>(st.hot_offset + s)] = sid;
                hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = sid;
                hot_mask_[static_cast<std::size_t>(sid)] |= bit;
            }
            hot_cursor_[static_cast<std::size_t>(t)] = 0;
            hot_gen_[static_cast<std::size_t>(t)] = 0;
            off += static_cast<std::size_t>(st.map_strips);
        }
        CUDA_CHECK(cudaMemcpyAsync(shortlist_map_dev_, host_init.data(),
                                   map_elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
        return;
    }

    const ShortlistTierPlan plan =
        (vocab_override_ == 0 && shared_.unembed.row_map == nullptr)
            ? plan_shortlist_tiers(valid_vocab_, cfg_.selector_top_k)
            : ShortlistTierPlan{{{vocab_override_ > 0 ? vocab_override_ : valid_vocab_}}, 1};
    if (plan.count <= 1) {
        const int v = plan.vocabs[0];
        tiers_[0] = ShortlistTier{v, v, const_cast<int32_t*>(shared_.unembed.row_map), 0};
        num_tiers_ = 1;
        return;
    }

    const int pruned_tiers = plan.count - 1;
    std::size_t map_elems = 0;
    for (int t = 0; t < pruned_tiers; ++t) {
        const int tv = plan.vocabs[static_cast<std::size_t>(t)];
        tiers_[static_cast<std::size_t>(t)] =
            ShortlistTier{tv, tv - k_shortlist_hot_slots, nullptr, 0};
        map_elems += static_cast<std::size_t>(tv);
    }
    tiers_[static_cast<std::size_t>(pruned_tiers)] =
        ShortlistTier{valid_vocab_, valid_vocab_, nullptr, 0};
    num_tiers_ = plan.count;
    shortlist_map_dev_ =
        static_cast<int32_t*>(heap_.alloc(map_elems * sizeof(int32_t), 256));
    const std::size_t hot_pin_bytes =
        static_cast<std::size_t>(pruned_tiers) * k_shortlist_hot_slots * sizeof(int32_t);
    auto pinned = cuda::try_pin(hot_pin_bytes);
    if (!pinned) {
        perf::state().note("unpinned_host", "dflash2: shortlist hot buffer fell back to pageable");
    }
    shortlist_hot_pinned_ =
        pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hot_pin_bytes);
    hot_mask_.assign(static_cast<std::size_t>(valid_vocab_), 0u);

    std::vector<int32_t> host_init(map_elems);
    std::size_t off = 0;
    for (int t = 0; t < pruned_tiers; ++t) {
        ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
        st.row_map_dev = shortlist_map_dev_ + off;
        for (int i = 0; i < st.vocab; ++i) {
            host_init[off + static_cast<std::size_t>(i)] = i;
        }
        const uint8_t bit = static_cast<uint8_t>(1u << t);
        for (int s = 0; s < k_shortlist_hot_slots; ++s) {
            const int32_t tok = st.hot_offset + s;
            hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = tok;
            hot_mask_[static_cast<std::size_t>(tok)] |= bit;
        }
        hot_cursor_[static_cast<std::size_t>(t)] = 0;
        hot_gen_[static_cast<std::size_t>(t)] = 0;
        off += static_cast<std::size_t>(st.vocab);
    }
    CUDA_CHECK(cudaMemcpyAsync(shortlist_map_dev_, host_init.data(), map_elems * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    if (kernels::supports_compact_q4_head(shared_.unembed) && num_tiers_ > 1 && max_tokens_ >= 1 &&
        cfg_.selector_top_k <= k_q4_max_top_k) {
        const int pref_tier = std::min(1, num_tiers_ - 2);
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        int chosen_vocab = 0;
        std::size_t chosen_bytes = 0;
        for (int t = pref_tier; t >= 0; --t) {
            const int cand_vocab = tiers_[static_cast<std::size_t>(t)].hot_offset;
            const std::size_t cand_bytes = q4_lm_head_bytes(cand_vocab, shared_.unembed.cols);
            if (should_build_compact_q4(free_bytes, vram_reserve_bytes_, cand_bytes)) {
                chosen_vocab = cand_vocab;
                chosen_bytes = cand_bytes;
                break;
            }
        }
        if (chosen_vocab > 0) {
            compact_q4_buf_ = cuda::DeviceBuffer(chosen_bytes);
            kernels::repack_to_q4_tiles(shared_.unembed, chosen_vocab, compact_q4_buf_.data(),
                                        stream);
            compact_q4_vocab_ = chosen_vocab;
        } else {
            perf::state().note("dflash2_compact_q4_skipped_vram",
                               "tight VRAM headroom; skipping compact Q4 shortlist");
        }
    }
    cuda::sync_setup(stream);
}


}  // namespace seppia::dflash2
