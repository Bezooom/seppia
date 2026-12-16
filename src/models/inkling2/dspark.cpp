#include "models/common/spec_helpers.h"
#include "models/inkling2/dspark.h"

#include "core/cuda_check.h"
#include "core/uploader.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/common/dflash2.h"
#include "models/common/suffix.h"
#include "kernels/dense/dense.h"
#include "models/inkling2/kernels/draft/shortlist.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::draft {
namespace {

namespace kd = kernels::draft;
namespace kdense = kernels::dense;

constexpr int k_hidden = kd::k_hidden;
constexpr int k_local_slots = kd::k_window + kd::k_block_tokens;
constexpr int k_commit_piece = 512;
constexpr int k_note_stage_tokens = 1024;
constexpr bool k_global_fp8 = true;
constexpr std::size_t k_global_slot_bytes = std::size_t(kd::k_kv_dim) * (k_global_fp8 ? 1 : 2);
constexpr std::size_t k_local_ring_bytes = std::size_t(kd::k_window) * kd::k_kv_dim * 2;
constexpr std::size_t k_checkpoint_head_bytes =
    4 * k_local_ring_bytes + 2 * std::size_t(kd::k_window) * sizeof(int32_t) +
    std::size_t(k_hidden) * sizeof(uint16_t);
constexpr std::size_t k_blas_ws_bytes = std::size_t{2} << 20;
constexpr std::size_t k_heap_va_reserve_bytes = std::size_t{2} << 30;
constexpr int k_special_token_begin = 199990;
constexpr float k_default_min_confidence = 0.8f;

constexpr std::size_t k_note_ids_off = 0;
constexpr std::size_t k_note_ids_bytes = std::size_t(k_note_stage_tokens) * sizeof(int32_t);
constexpr std::size_t k_note_seg_off = math::align_up(k_note_ids_off + k_note_ids_bytes, 256);
constexpr std::size_t k_note_seg_bytes = 256;
constexpr std::size_t k_note_w1_off = math::align_up(k_note_seg_off + k_note_seg_bytes, 256);
constexpr std::size_t k_note_w1_bytes =
    std::size_t(k_note_stage_tokens) * kd::k_rank * sizeof(uint16_t);
constexpr std::size_t k_note_stage_bytes = math::align_up(k_note_w1_off + k_note_w1_bytes, 256);

constexpr bool is_local_layer(int layer) noexcept { return layer != 1; }

std::filesystem::path find_dspark_in_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    const fs::path mtp = dir / "mtp.safetensors";
    if (fs::is_regular_file(mtp)) return mtp;

    std::vector<fs::path> ggufs;
    std::error_code ec;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string lower = parse::ascii_lower(os::path_utf8(entry.path().filename()));
        if (lower.starts_with("dspark-") && lower.ends_with(".gguf")) {
            ggufs.push_back(entry.path());
        }
    }
    if (!ggufs.empty()) {
        std::sort(ggufs.begin(), ggufs.end());
        return ggufs.front();
    }
    return {};
}

std::filesystem::path resolve_weights_file(const Settings& settings,
                                           const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    if (settings.weights_path.has_value()) {
        const fs::path& explicit_path = *settings.weights_path;
        if (fs::is_directory(explicit_path)) {
            if (fs::path found = find_dspark_in_dir(explicit_path); !found.empty()) return found;
            throw std::runtime_error("draft::dspark: no mtp.safetensors or dspark-*.gguf in " +
                                     os::path_utf8(explicit_path));
        }
        if (!fs::is_regular_file(explicit_path)) {
            throw std::runtime_error("draft::dspark: weights file not found: " +
                                     os::path_utf8(explicit_path));
        }
        return explicit_path;
    }

    const fs::path search_dir =
        fs::is_directory(model_path) ? model_path : model_path.parent_path();
    if (!search_dir.empty()) {
        if (fs::path found = find_dspark_in_dir(search_dir); !found.empty()) return found;
        const fs::path parent_dir = search_dir.parent_path();
        if (!parent_dir.empty() && parent_dir != search_dir) {
            if (fs::path found = find_dspark_in_dir(parent_dir); !found.empty()) return found;
        }
    }
    throw std::runtime_error(
        "draft::dspark: unable to locate mtp.safetensors or dspark-*.gguf near " +
        os::path_utf8(model_path));
}

bool shape_matches(const checkpoint::Bundle&, const checkpoint::TensorInfo& info,
                   const std::vector<int64_t>& expected_row_major) {
    if (info.shape.size() != expected_row_major.size()) return false;
    if (info.source_container == weights::Container::gguf && info.shape.size() == 2) {
        return info.shape[0] == expected_row_major[1] && info.shape[1] == expected_row_major[0];
    }
    return info.shape == expected_row_major;
}

int64_t tensor_rows(const checkpoint::Bundle&, const checkpoint::TensorInfo& info) {
    SEPPIA_CHECK(info.shape.size() == 2, "draft::dspark: expected 2D tensor");
    return info.source_container == weights::Container::gguf ? info.shape[1] : info.shape[0];
}

int64_t tensor_cols(const checkpoint::Bundle&, const checkpoint::TensorInfo& info) {
    SEPPIA_CHECK(info.shape.size() == 2, "draft::dspark: expected 2D tensor");
    return info.source_container == weights::Container::gguf ? info.shape[0] : info.shape[1];
}

void stage_bf16_upload(const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& info,
                       void* dst_dev, std::vector<cuda::UploadSlice>& slices,
                       std::vector<std::vector<uint16_t>>& converted_host) {
    if (info.storage == weights::Storage::bf16) {
        slices.push_back(cuda::UploadSlice{
            info.mapped,
            info.file_offset,
            info.bytes,
            dst_dev,
            info.mapped ? nullptr : info.data,
        });
        return;
    }
    const std::vector<float> values = bundle.read_f32(info.name);
    std::vector<uint16_t> bf16(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bf16[i] = f32_to_bf16(values[i]);
    converted_host.push_back(std::move(bf16));
    const std::vector<uint16_t>& owned = converted_host.back();
    slices.push_back(cuda::UploadSlice{
        nullptr,
        0,
        owned.size() * sizeof(uint16_t),
        dst_dev,
        reinterpret_cast<const std::byte*>(owned.data()),
    });
}

void copy_small_host_pinned(void* dst_dev, const void* src_host, std::size_t bytes, Stream stream) {
    if (bytes == 0) return;
    std::optional<cuda::PinnedHost> stage = cuda::try_pin(bytes);
    if (stage) std::memcpy(stage->data(), src_host, bytes);
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, stage ? stage->data() : src_host, bytes,
                               cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);
}

}  // namespace

Dspark::Dspark(const Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
               const std::filesystem::path& model_path, const SharedWeights& shared_weights,
               int max_ctx_tokens, Stream stream, bool emit_linear_tree)
    : facts_(facts),
      use_cuda_graphs_(use_cuda_graphs),
      emit_linear_tree_(emit_linear_tree),
      ctx_(std::min(max_ctx_tokens, k_draft_ctx)),
      max_tokens_(std::clamp(settings.max_tokens, 1, k_gamma)),
      shared_(shared_weights),
      last_stream_(stream) {
    SEPPIA_CHECK(max_ctx_tokens >= 2 * k_block, "draft::dspark: max_ctx_tokens must be >= 16");
    SEPPIA_CHECK(shared_.embed.data != nullptr && shared_.embed_norm_dev != nullptr &&
                     shared_.unembed.data != nullptr,
                 "draft::dspark: missing shared target weights");
    SEPPIA_CHECK(shared_.embed.format == weights::DenseFormat::bf16 &&
                     shared_.embed.cols == k_hidden,
                 "draft::dspark: shared embed must be BF16 [vocab, 2304]");
    SEPPIA_CHECK(shared_.unembed.cols == k_hidden &&
                     shared_.unembed.rows >= kd::k_candidates &&
                     shared_.unembed.rows <= k_logits_stride_elems,
                 "draft::dspark: shared unembed has invalid dimensions");

    vocab_ = (shared_.valid_vocab_size > 0) ? shared_.valid_vocab_size : shared_.unembed.rows;
    SEPPIA_CHECK(vocab_ >= kd::k_candidates && vocab_ <= shared_.unembed.rows &&
                     vocab_ <= k_logits_stride_elems,
                 "draft::dspark: invalid valid_vocab_size");
    compact_vram_ = shared_.unembed.format != weights::DenseFormat::bf16 &&
                    shared_.unembed.format != weights::DenseFormat::fp8;
    markov_grid_ctas_ = facts_.sms >= 128 ? 128 : (facts_.sms >= 64 ? 64 : 32);
    paths_.l2_hints =
        facts_.has_l2_evict_first ? gpu::L2HintMode::evict_first : gpu::L2HintMode::off;
    paths_.pdl = facts_.has_pdl ? gpu::PdlMode::on : gpu::PdlMode::off;
    enable_pdl_ = paths_.pdl == gpu::PdlMode::on;
    min_confidence_ = settings.min_confidence;
    min_confidence_explicit_ = settings.min_confidence_explicit;
    tree_opt_in_ = env::flag("SEPPIA_TREE_SPEC").value_or(false);

    if (cuda::vmm_supported()) heap_.reserve(k_heap_va_reserve_bytes);
    const std::filesystem::path weights_file = resolve_weights_file(settings, model_path);
    load_weights(weights_file, stream);
    init_scratch_and_shortlist(settings.shortlist_path, stream);
    if (use_cuda_graphs_) {
        capture_graphs(stream);
    } else {
        reset(stream);
        cuda::sync_setup(stream);
    }
}

Dspark::~Dspark() noexcept {
    if (note_inflight_) cuda::drain_teardown(note_done_);
    cuda::drain_teardown(last_stream_);
}

void Dspark::load_weights(const std::filesystem::path& weights_file, Stream stream) {
    const checkpoint::Bundle bundle(weights_file);
    cuda::Uploader uploader(std::size_t{16} << 20, 4);

    uint64_t fp = math::fnv1a64("seppia.draft.dspark.v2");
    fp = math::hash_combine(fp, static_cast<uint64_t>(Kind::dspark));
    fp = math::hash_combine(fp, math::fnv1a64(os::path_utf8(weights_file.filename())));
    std::error_code fs_ec;
    fp = math::hash_combine(fp, static_cast<uint64_t>(std::filesystem::file_size(weights_file, fs_ec)));
    fp = math::hash_combine(fp, static_cast<uint64_t>(bundle.size()));
    for (std::string_view name : bundle.names()) {
        const checkpoint::TensorInfo& t = bundle.require(name);
        fp = math::hash_combine(fp, math::fnv1a64(name));
        fp = math::hash_combine(fp, static_cast<uint64_t>(t.bytes));
        fp = math::hash_combine(fp, static_cast<uint64_t>(t.storage));
    }

    const checkpoint::TensorInfo& gate0 = bundle.require("layers.0.mlp.gate_proj.weight");
    inter_ = static_cast<int>(tensor_rows(bundle, gate0));
    SEPPIA_CHECK(inter_ > 0 && tensor_cols(bundle, gate0) == k_hidden,
                 "draft::dspark: invalid layers.0.mlp.gate_proj.weight shape");
    use_int4_ = (inter_ == 9216);

    const auto require_checked = [&](const std::string& name,
                                     const std::vector<int64_t>& shape) -> const checkpoint::TensorInfo& {
        const checkpoint::TensorInfo& t = bundle.require(name);
        SEPPIA_CHECK(shape_matches(bundle, t, shape), "draft::dspark: shape mismatch for " + name);
        return t;
    };

    auto shape_elems = [](const std::vector<int64_t>& shape) noexcept {
        std::size_t n = 1;
        for (int64_t d : shape) n *= static_cast<std::size_t>(d);
        return n;
    };

    const auto persist_bf16 =
        [&](std::initializer_list<std::pair<std::string, std::vector<int64_t>>> parts) {
            std::size_t total_elems = 0;
            for (const auto& [name, shape] : parts) {
                (void)require_checked(name, shape);
                total_elems += shape_elems(shape);
            }
            auto* dst = static_cast<uint16_t*>(heap_.alloc(total_elems * sizeof(uint16_t)));
            std::vector<cuda::UploadSlice> slices;
            std::vector<std::vector<uint16_t>> converted;
            std::size_t elem_off = 0;
            for (const auto& [name, shape] : parts) {
                stage_bf16_upload(bundle, bundle.require(name), dst + elem_off, slices, converted);
                elem_off += shape_elems(shape);
            }
            uploader.upload(slices, stream);
            return dst;
        };

    {
        (void)require_checked("fuse_weight", {4, 4});
        const std::vector<float> fw = bundle.read_f32("fuse_weight");
        std::array<uint16_t, 16> alpha_host{};
        for (int r = 0; r < 4; ++r) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < 4; ++c) mx = std::max(mx, fw[std::size_t(r) * 4 + c]);
            float ex[4]{};
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                ex[c] = std::exp(fw[std::size_t(r) * 4 + c] - mx);
                sum += ex[c];
            }
            for (int c = 0; c < 4; ++c) {
                alpha_host[std::size_t(r) * 4 + c] = f32_to_bf16(ex[c] / sum);
            }
        }
        auto* d_alpha = static_cast<uint16_t*>(heap_.alloc(sizeof(alpha_host)));
        copy_small_host_pinned(d_alpha, alpha_host.data(), sizeof(alpha_host), stream);
        alpha_ = d_alpha;
    }

    const std::size_t cat_rows_bytes = std::size_t(2) * inter_ * k_hidden * sizeof(uint16_t);
    const std::size_t qkv_stage_bytes =
        std::size_t(3) * 2 * kd::k_kv_dim * k_hidden * sizeof(uint16_t);
    cuda::DeviceBuffer cat(std::max(cat_rows_bytes, qkv_stage_bytes));

    const auto upload_cat =
        [&](std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t cols) {
            int64_t rows = 0;
            std::vector<cuda::UploadSlice> slices;
            std::vector<std::vector<uint16_t>> converted;
            auto* base = static_cast<uint16_t*>(cat.data());
            for (const auto& [name, r] : parts) {
                const checkpoint::TensorInfo& t = require_checked(name, {r, cols});
                stage_bf16_upload(bundle, t, base + std::size_t(rows) * static_cast<std::size_t>(cols),
                                  slices, converted);
                rows += r;
            }
            uploader.upload(slices, stream);
            return rows;
        };

    const auto quantize_fp8_cat =
        [&](std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t cols = k_hidden) {
            const int64_t rows = upload_cat(parts, cols);
            auto* base = static_cast<uint16_t*>(cat.data());
            void* q = heap_.alloc(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
            auto* scales = static_cast<float*>(heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float)));
            kdense::quantize_fp8_rows(base, static_cast<int>(rows), static_cast<int>(cols), q, scales,
                                      stream);
            return weights::Dense{
                q, scales, nullptr, nullptr, static_cast<int>(rows), static_cast<int>(cols), 0,
                weights::DenseFormat::fp8,
            };
        };

    const auto quantize_i4_cat =
        [&](std::initializer_list<std::pair<std::string, int64_t>> parts, int64_t cols = k_hidden) {
            const int64_t rows = upload_cat(parts, cols);
            auto* base = static_cast<uint16_t*>(cat.data());
            const std::size_t nib_bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);
            const std::size_t scale_bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / kd::k_int4_group) *
                sizeof(uint16_t);
            void* nib = heap_.alloc(nib_bytes);
            auto* scales = static_cast<uint16_t*>(heap_.alloc(scale_bytes));
            kd::quantize_int4_g64(base, static_cast<int>(rows), static_cast<int>(cols), nib, scales,
                                  stream);
            return kd::Int4Matrix{nib, scales, static_cast<int>(rows), static_cast<int>(cols)};
        };

    {
        auto kv_name = [](int l, const char* x) {
            return "layers." + std::to_string(l) + ".self_attn." + x + "_proj_ctx.weight";
        };
        const std::vector<int64_t> kv_shape{kd::k_kv_dim, k_hidden};
        if (!compact_vram_ && !use_int4_) {
            const uint16_t* all = persist_bf16({
                {kv_name(0, "k"), kv_shape},
                {kv_name(0, "v"), kv_shape},
                {kv_name(1, "k"), kv_shape},
                {kv_name(1, "v"), kv_shape},
                {kv_name(2, "k"), kv_shape},
                {kv_name(2, "v"), kv_shape},
            });
            for (int l = 0; l < kd::k_layers; ++l) {
                layers_[static_cast<std::size_t>(l)].wkv_ctx =
                    all + std::size_t(l) * 2 * kd::k_kv_dim * k_hidden;
            }
        }
        const std::initializer_list<std::pair<std::string, int64_t>> kv_parts = {
            {kv_name(0, "k"), kd::k_kv_dim},
            {kv_name(0, "v"), kd::k_kv_dim},
            {kv_name(1, "k"), kd::k_kv_dim},
            {kv_name(1, "v"), kd::k_kv_dim},
            {kv_name(2, "k"), kd::k_kv_dim},
            {kv_name(2, "v"), kd::k_kv_dim},
        };
        if (use_int4_) {
            wkv_all_i4_ = quantize_i4_cat(kv_parts);
        } else {
            wkv_all_ = quantize_fp8_cat(kv_parts);
        }
    }

    for (int l = 0; l < kd::k_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const std::string a = p + "self_attn.";
        Layer& L = layers_[static_cast<std::size_t>(l)];
        L.in_norm = persist_bf16({{p + "input_layernorm.weight", {k_hidden}}});
        L.post_norm = persist_bf16({{p + "post_attention_layernorm.weight", {k_hidden}}});
        L.ctx_norm = persist_bf16({{p + "dflare_norm.weight", {k_hidden}}});
        L.q_norm = persist_bf16({{a + "q_norm.weight", {kd::k_head_dim}}});
        L.k_norm = persist_bf16({{a + "k_norm.weight", {kd::k_head_dim}}});
        L.k_norm_ctx = persist_bf16({{a + "k_norm_ctx.weight", {kd::k_head_dim}}});
        const std::initializer_list<std::pair<std::string, int64_t>> qkv_parts = {
            {a + "q_proj.weight", kd::k_q_dim},
            {a + "k_proj.weight", kd::k_kv_dim},
            {a + "v_proj.weight", kd::k_kv_dim},
        };
        const std::initializer_list<std::pair<std::string, int64_t>> gu_parts = {
            {p + "mlp.gate_proj.weight", inter_},
            {p + "mlp.up_proj.weight", inter_},
        };
        if (use_int4_) {
            L.qkv_i4 = quantize_i4_cat(qkv_parts);
            L.gate_up_i4 = quantize_i4_cat(gu_parts);
            L.wo_i4 = quantize_i4_cat({{a + "o_proj.weight", k_hidden}}, kd::k_q_dim);
            L.w_down_i4 = quantize_i4_cat({{p + "mlp.down_proj.weight", k_hidden}}, inter_);
        } else {
            L.qkv = quantize_fp8_cat(qkv_parts);
            L.gate_up = quantize_fp8_cat(gu_parts);
            L.wo = quantize_fp8_cat({{a + "o_proj.weight", k_hidden}}, kd::k_q_dim);
            L.w_down = quantize_fp8_cat({{p + "mlp.down_proj.weight", k_hidden}}, inter_);
        }
    }

    final_norm_ = persist_bf16({{"norm.weight", {k_hidden}}});
    mask_embed_ = persist_bf16({{"mask_embed", {k_hidden}}});

    const std::string mh = "markov_head.";
    {
        const checkpoint::TensorInfo& w1 = bundle.require(mh + "markov_w1.weight");
        SEPPIA_CHECK(w1.shape.size() == 2 && tensor_cols(bundle, w1) == kd::k_rank &&
                         tensor_rows(bundle, w1) >= vocab_,
                     "draft::dspark: invalid markov_w1.weight shape");
        const std::size_t w1_bytes = std::size_t(vocab_) * kd::k_rank * sizeof(uint16_t);
        std::optional<cuda::MappedHost> mapped = cuda::try_map(w1_bytes);
        if (!mapped.has_value()) {
            throw std::runtime_error("draft::dspark: unable to map markov_w1 within host RAM budget");
        }
        w1_host_ = std::move(*mapped);
        if (w1.storage == weights::Storage::bf16) {
            if (w1.data != nullptr) {
                std::memcpy(w1_host_.data(), w1.data, w1_bytes);
            } else {
                bundle.read_bytes(w1.name, w1_host_.data(), w1_bytes);
            }
        } else {
            const std::vector<float> vals = bundle.read_f32(w1.name);
            auto* dst = static_cast<uint16_t*>(w1_host_.data());
            const std::size_t n_elems = std::size_t(vocab_) * kd::k_rank;
            for (std::size_t i = 0; i < n_elems; ++i) dst[i] = f32_to_bf16(vals[i]);
        }
    }

    rnn_w_ = persist_bf16({{mh + "rnn_proj.weight", {kd::k_rnn_out, kd::k_rnn_in}}});
    rnn_b_ = persist_bf16({{mh + "rnn_proj.bias", {kd::k_rnn_out}}});
    f_norm_ = persist_bf16({{mh + "dflare_norm.weight", {k_hidden}}});
    hw_ = persist_bf16({{mh + "hidden_out.weight", {k_hidden, kd::k_rank}}});
    hb_ = persist_bf16({{mh + "hidden_out.bias", {k_hidden}}});

    cuda::sync_setup(stream);

    fp = math::hash_combine(fp, static_cast<uint64_t>(ctx_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(inter_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(vocab_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_tokens_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(k_global_fp8 ? 1 : 0));
    fp = math::hash_combine(fp, static_cast<uint64_t>(use_int4_ ? 1 : 0));
    fp = math::hash_combine(fp, static_cast<uint64_t>(checkpoint_total_bytes()));
    fingerprint_hash_ = fp;
}

void Dspark::init_scratch_and_shortlist(const std::optional<std::filesystem::path>& shortlist_path,
                                        Stream stream) {
    auto alloc_bf16 = [&](std::size_t n) {
        return static_cast<uint16_t*>(heap_.alloc(n * sizeof(uint16_t)));
    };
    auto alloc_f32 = [&](std::size_t n) {
        return static_cast<float*>(heap_.alloc(n * sizeof(float)));
    };
    auto alloc_i32 = [&](std::size_t n) {
        return static_cast<int32_t*>(heap_.alloc(n * sizeof(int32_t)));
    };
    auto alloc_zero = [&](std::size_t bytes) {
        void* ptr = heap_.alloc(bytes);
        CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, stream));
        return ptr;
    };

    note_done_ = cuda::Event::create(cudaEventDisableTiming);
    note_stage_pinned_ = cuda::try_pin(k_note_stage_bytes);
    if (!note_stage_pinned_.has_value()) {
        note_stage_fallback_.resize(k_note_stage_bytes);
        perf::state().note("dspark_pageable_stage",
                           "host RAM tight; DSpark note_prompt staging fell back to pageable RAM");
    }
    add_scratch_.reserve(static_cast<std::size_t>(k_context_rows));
    short_extra_.reserve(static_cast<std::size_t>(k_context_rows));
    checkpoint_extra_.reserve(static_cast<std::size_t>(k_context_rows));

    params_ = static_cast<kd::Params*>(alloc_zero(sizeof(kd::Params)));

    res_ = alloc_bf16(std::size_t(k_block) * k_hidden);
    xn_ = alloc_bf16(std::size_t(k_block) * k_hidden);
    q_ = alloc_bf16(std::size_t(k_block) * kd::k_q_dim);
    attn_o_ = alloc_bf16(std::size_t(k_block) * kd::k_q_dim);
    delta_ = alloc_f32(std::size_t(k_block) * k_hidden);
    act_ = alloc_bf16(std::size_t(k_block) * inter_);
    f_rnn_ = alloc_bf16(k_hidden);
    state_ = alloc_bf16(std::size_t(k_gamma + 1) * kd::k_rank);
    latent_ = alloc_bf16(kd::k_rank);
    qkv_out_ = alloc_f32(std::size_t(k_block) * kd::k_qkv_rows);
    if (!use_int4_) gu_out_ = alloc_f32(std::size_t(k_block) * 2 * inter_);

    topk_ws_ = alloc_zero(kd::topk_workspace_bytes(k_gamma));

    markov_bar_ = static_cast<uint32_t*>(alloc_zero(kd::k_markov_barrier_u32s * sizeof(uint32_t)));
    tree_prop_ = static_cast<kd::TreeProposal*>(heap_.alloc(sizeof(kd::TreeProposal)));
    tree_ws_ = heap_.alloc(kd::k_tree_ws_bytes);
    kd::TreeProposal init_tp{};
    for (int i = 0; i < k_block; ++i) {
        init_tp.mask[i] = static_cast<uint8_t>((1u << (i + 1)) - 1u);
        init_tp.pos_delta[i] = static_cast<int8_t>(i);
        init_tp.parent[i] = static_cast<int8_t>(i - 1);
    }
    init_tp.reach_prob[0] = 1.0f;
    init_tp.selected_m = 2;
    init_tp.is_tree = 0;
    copy_small_host_pinned(tree_prop_, &init_tp, sizeof(init_tp), stream);
    CUDA_CHECK(cudaMemsetAsync(tree_ws_, 0, kd::k_tree_ws_bytes, stream));

    cand_val_ = alloc_f32(std::size_t(k_gamma) * kd::k_candidates);
    cand_logits_ = alloc_f32(std::size_t(k_gamma) * kd::k_candidates);
    part_ = alloc_f32(std::size_t(k_gamma) * kd::k_rnn_out);
    cand_idx_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    cand_row_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    prev_cand_ = alloc_i32(std::size_t(k_gamma) * kd::k_candidates);
    picks_ = static_cast<uint64_t*>(heap_.alloc(std::size_t(k_gamma) * sizeof(uint64_t)));

    draft_logits_ = alloc_f32(std::size_t(k_gamma) * k_logits_stride_elems);
    conf_ = alloc_f32(k_gamma);
    qstats_ = alloc_f32(2 * k_gamma);
    tokens_ = alloc_i32(k_gamma);

    warm_taps_ = alloc_bf16(std::size_t(k_block) * 4 * k_hidden);
    commit_xin_ = alloc_bf16(std::size_t(kd::k_layers) * k_block * k_hidden);
    commit_kv_ = alloc_f32(std::size_t(k_block) * kd::k_layers * 2 * kd::k_kv_dim);

    const std::size_t attn_ws_bytes =
        std::max(kd::attention_workspace_bytes(k_local_slots), kd::attention_workspace_bytes(ctx_));
    const std::size_t ctx_c_bytes =
        math::align_up(std::size_t(k_commit_piece) * k_hidden * sizeof(uint16_t), 256);
    const std::size_t ctx_kv_bytes =
        math::align_up(std::size_t(k_commit_piece) * 2 * kd::k_kv_dim * sizeof(uint16_t), 256);
    const std::size_t blas_bytes = math::align_up(k_blas_ws_bytes, 256);
    const bool need_wkv_tmp = compact_vram_ || use_int4_;
    const std::size_t wkv_tmp_bytes =
        need_wkv_tmp ? math::align_up(std::size_t(2) * kd::k_kv_dim * k_hidden * sizeof(uint16_t), 256)
                     : 0;
    const std::size_t commit_union_bytes = ctx_c_bytes + ctx_kv_bytes + blas_bytes + wkv_tmp_bytes;
    auto* shared_scratch =
        static_cast<std::byte*>(heap_.alloc(std::max(attn_ws_bytes, commit_union_bytes)));
    attn_ws_ = reinterpret_cast<float*>(shared_scratch);
    ctx_c_ = reinterpret_cast<uint16_t*>(shared_scratch);
    ctx_kv_ = reinterpret_cast<uint16_t*>(shared_scratch + ctx_c_bytes);
    blas_ws_ = shared_scratch + ctx_c_bytes + ctx_kv_bytes;
    if (need_wkv_tmp) {
        wkv_tmp_ = reinterpret_cast<uint16_t*>(shared_scratch + ctx_c_bytes + ctx_kv_bytes + blas_bytes);
    }

    CUDA_CHECK(cudaMemsetAsync(warm_taps_, 0, std::size_t(k_block) * 4 * k_hidden * sizeof(uint16_t), stream));
    CUDA_CHECK(cudaMemsetAsync(state_, 0, std::size_t(k_gamma + 1) * kd::k_rank * sizeof(uint16_t), stream));
    CUDA_CHECK(cudaMemsetAsync(prev_cand_, 0, std::size_t(k_gamma) * kd::k_candidates * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(f_rnn_, 0, std::size_t(k_hidden) * sizeof(uint16_t), stream));
    kd::fill_f32(draft_logits_, std::size_t(k_gamma) * k_logits_stride_elems,
                 -std::numeric_limits<float>::infinity(), stream);

    const auto make_segments = [&](std::initializer_list<int> rows_list) {
        std::vector<int> host;
        int begin = 0;
        int input = 0;
        for (int r : rows_list) {
            host.push_back(begin);
            host.push_back(begin + r);
            host.push_back(input++);
            begin += r;
        }
        int* d = alloc_i32(host.size());
        copy_small_host_pinned(d, host.data(), host.size() * sizeof(int), stream);
        return d;
    };

    if (!use_int4_) {
        seg_qkv_ = make_segments({kd::k_qkv_rows});
        seg_gate_up_ = make_segments({2 * inter_});
        seg_kv_ = make_segments({2 * kd::k_kv_dim, 2 * kd::k_kv_dim, 2 * kd::k_kv_dim});
    }

    short_in_.assign(static_cast<std::size_t>(vocab_), 0);
    int taken = 0;
    const int target_shortlist = std::min(k_shortlist_rows, vocab_);
    std::vector<uint32_t> custom_ranks;
    std::span<const uint32_t> ranks = kd::shortlist_ranks();
    if (shortlist_path.has_value()) {
        const std::vector<std::byte> raw = os::read_file(*shortlist_path);
        if (raw.empty() || (raw.size() % sizeof(uint32_t)) != 0) {
            throw std::runtime_error(shortlist_path->string() +
                                     ": draft shortlist must be a non-empty uint32 binary");
        }
        custom_ranks.resize(raw.size() / sizeof(uint32_t));
        std::memcpy(custom_ranks.data(), raw.data(), raw.size());
        ranks = custom_ranks;
    }
    for (uint32_t tok : ranks) {
        if (taken >= target_shortlist) break;
        if (tok < static_cast<uint32_t>(vocab_) && !short_in_[tok]) {
            short_in_[tok] = 1;
            ++taken;
        }
    }
    if (shortlist_path.has_value() && taken == 0) {
        throw std::runtime_error(shortlist_path->string() +
                                 ": draft shortlist contained no valid token IDs");
    }
    for (int tok = 0; tok < vocab_ && taken < target_shortlist; ++tok) {
        if (!short_in_[static_cast<std::size_t>(tok)]) {
            short_in_[static_cast<std::size_t>(tok)] = 1;
            ++taken;
        }
    }
    for (int tok = k_special_token_begin; tok < vocab_; ++tok) {
        short_in_[static_cast<std::size_t>(tok)] = 1;
    }

    std::vector<int32_t> initial_ids;
    initial_ids.reserve(static_cast<std::size_t>(target_shortlist + 1024));
    for (int tok = 0; tok < vocab_; ++tok) {
        if (short_in_[static_cast<std::size_t>(tok)]) initial_ids.push_back(tok);
    }
    short_k_ = static_cast<int>(initial_ids.size());
    const int short_rows = static_cast<int>(math::align_up(static_cast<std::size_t>(short_k_ + k_context_rows), 16));
    fingerprint_hash_ = math::hash_combine(fingerprint_hash_, static_cast<uint64_t>(short_k_));
    fingerprint_hash_ = math::hash_combine(
        fingerprint_hash_,
        math::fnv1a64(initial_ids.data(), initial_ids.size() * sizeof(int32_t)));

    base_ = alloc_f32(std::size_t(k_gamma) * short_rows);
    short_map_ = alloc_i32(static_cast<std::size_t>(short_rows));
    tok_to_row_ = alloc_i32(static_cast<std::size_t>(vocab_));
    w1_rows_ = alloc_bf16(std::size_t(short_rows) * kd::k_rank);
    fold_b_ = alloc_bf16(static_cast<std::size_t>(short_rows));
    const bool fold_bf16 = shared_.unembed.format == weights::DenseFormat::bf16 ||
                           shared_.unembed.format == weights::DenseFormat::fp8;
    if (fold_bf16) {
        fold_w_ = heap_.alloc(std::size_t(short_rows) * kd::k_rank * sizeof(uint16_t));
    } else {
        fold_w_ = heap_.alloc(std::size_t(short_rows) * kd::k_rank);
        fold_s_ = alloc_f32(static_cast<std::size_t>(short_rows));
    }

    if (use_int4_) {
        const std::size_t nib_bytes = std::size_t(short_rows) * (k_hidden / 2);
        const std::size_t sc_bytes =
            std::size_t(short_rows) * (k_hidden / kd::k_int4_group) * sizeof(uint16_t);
        short_i4_.nibbles = heap_.alloc(nib_bytes);
        short_i4_.scales_f16 = static_cast<uint16_t*>(heap_.alloc(sc_bytes));
        short_i4_.rows = short_rows;
        short_i4_.cols = k_hidden;
        CUDA_CHECK(cudaMemsetAsync(short_i4_.nibbles, 0, nib_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(short_i4_.scales_f16, 0, sc_bytes, stream));
    }
    CUDA_CHECK(cudaMemsetAsync(short_map_, 0, std::size_t(short_rows) * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(tok_to_row_, 0xff, std::size_t(vocab_) * sizeof(int32_t), stream));
    seg_short_ = make_segments({short_k_});
    upload_w1_and_map(initial_ids, 0, short_k_, stream);

    short_head_ = shared_.unembed;
    short_head_.rows = short_rows;
    short_head_.row_map = short_map_;
    kd::fill_f32(base_, std::size_t(k_gamma) * short_rows, -std::numeric_limits<float>::infinity(),
                 stream);

    for (int l = 0; l < kd::k_layers; ++l) {
        Layer& L = layers_[static_cast<std::size_t>(l)];
        const bool local = is_local_layer(l);
        const std::size_t kv_bytes =
            local ? std::size_t(k_local_slots) * kd::k_kv_dim * sizeof(uint16_t)
                  : std::size_t(ctx_) * k_global_slot_bytes;
        L.k_ctx = heap_.alloc(kv_bytes);
        L.v_ctx = heap_.alloc(kv_bytes);
        CUDA_CHECK(cudaMemsetAsync(L.k_ctx, 0, kv_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(L.v_ctx, 0, kv_bytes, stream));
        L.ctx_pos = local ? alloc_i32(kd::k_window) : nullptr;
        ctx_layers_.ctx_norm_bf16[l] = L.ctx_norm;
        ctx_layers_.k_norm_ctx_bf16[l] = L.k_norm_ctx;
        ctx_layers_.k_cache[l] = L.k_ctx;
        ctx_layers_.v_cache[l] = L.v_ctx;
        ctx_layers_.is_fp8[l] = !local && k_global_fp8;
        ctx_layers_.ctx_pos[l] = L.ctx_pos;
        ctx_layers_.ring_slots[l] = local ? kd::k_window : ctx_;
    }

    const std::size_t ckpt_bytes = checkpoint_total_bytes();
    checkpoint_host_ = cuda::try_map(ckpt_bytes);
    if (checkpoint_host_.has_value()) {
        std::memset(checkpoint_host_->data(), 0, ckpt_bytes);
        checkpoint_buf_ = static_cast<std::byte*>(checkpoint_host_->device_ptr());
    } else {
        perf::state().note("dspark_vram_checkpoint",
                           "host RAM tight; DSpark checkpoint buffer placed in VRAM");
        checkpoint_buf_ = static_cast<std::byte*>(heap_.alloc(ckpt_bytes));
        CUDA_CHECK(cudaMemsetAsync(checkpoint_buf_, 0, ckpt_bytes, stream));
    }
}

void Dspark::capture_graphs(Stream stream) {
    std::vector<int> buckets;
    for (int b = 256; b < ctx_; b *= 2) buckets.push_back(b);
    buckets.push_back(ctx_);

    kd::set_inputs(params_, 0, 0, 0.0f, stream);
    kd::set_commit(params_, warm_taps_, k_block, 0, stream);
    for (int b : buckets) {
        run_draft(b, false, stream);
        run_draft(b, true, stream);
    }
    run_small_commit(stream);
    cuda::sync_setup(stream);

    bucket_graphs_.clear();
    bucket_graphs_.reserve(buckets.size());
    for (int b : buckets) {
        BucketGraphs bg{};
        bg.bucket = b;
        bg.draft.capture(stream, [&] { run_draft(b, false, stream); });
        bg.draft.instantiate(stream);
        bg.draft_tree.capture(stream, [&] { run_draft(b, true, stream); });
        bg.draft_tree.instantiate(stream);
        bucket_graphs_.push_back(std::move(bg));
    }
    commit_graph_.capture(stream, [&] { run_small_commit(stream); });
    commit_graph_.instantiate(stream);

    reset(stream);
    cuda::sync_setup(stream);
}

Proposal Dspark::proposal_buffers() const noexcept { return make_proposal(); }

Proposal Dspark::make_proposal() const noexcept {
    return Proposal{
        .mode = Mode::distribution,
        .tokens_dev = tokens_,
        .logits_dev = draft_logits_,
        .confidences_dev = conf_,
        .count_dev = nullptr,
        .logits_stride_elems = k_logits_stride_elems,
        .max_tokens = max_tokens_,
        .host_count = -1,
    };
}

void Dspark::reset(Stream stream) {
    last_stream_ = stream;
    for (const Layer& L : layers_) {
        if (L.ctx_pos != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(L.ctx_pos, 0xff,
                                       std::size_t(kd::k_window) * sizeof(int32_t), stream));
        }
    }
    length_ = 0;
    has_seed_ = false;
    set_context_rows(0, stream);
}

void Dspark::ensure_seed(uint64_t seed, Stream stream) {
    if (!has_seed_ || active_seed_ != seed) {
        kd::set_seed(params_, seed, stream);
        active_seed_ = seed;
        has_seed_ = true;
    }
}

void Dspark::fold_shortlist_rows(int dst_row, int count, Stream stream) {
    for (int r = 0; r < count; r += k_commit_piece) {
        const int n = std::min(k_commit_piece, count - r);
        weights::Dense slice = shared_.unembed;
        slice.rows = n;
        slice.row_map = short_map_ + dst_row + r;
        kdense::dequant_rows(slice, ctx_c_, stream);
        if (use_int4_ && short_i4_.nibbles != nullptr) {
            kd::quantize_int4_g64_at(ctx_c_, dst_row + r, n, k_hidden, short_i4_, stream);
        }
        if (fold_s_ != nullptr) {
            kd::fold_head(ctx_c_, nullptr, n, hw_, hb_, ctx_kv_, fold_b_ + dst_row + r, stream);
            kdense::quantize_int8_rows(
                ctx_kv_, n, kd::k_rank,
                static_cast<uint8_t*>(fold_w_) + std::size_t(dst_row + r) * kd::k_rank,
                fold_s_ + dst_row + r, stream);
        } else {
            kd::fold_head(ctx_c_, nullptr, n, hw_, hb_,
                          static_cast<uint16_t*>(fold_w_) + std::size_t(dst_row + r) * kd::k_rank,
                          fold_b_ + dst_row + r, stream);
        }
    }
}

std::byte* Dspark::acquire_note_stage() {
    if (note_inflight_) {
        cuda::sync_stage(note_done_);
        note_inflight_ = false;
    }
    return note_stage_pinned_.has_value() ? note_stage_pinned_->data() : note_stage_fallback_.data();
}

void Dspark::upload_w1_and_map(std::span<const int32_t> ids, int row, int new_total_rows,
                               Stream stream) {
    if (ids.empty()) return;
    const auto* w1_all = static_cast<const uint16_t*>(w1_host_.data());

    std::size_t off = 0;
    while (off < ids.size()) {
        std::byte* stage_base = acquire_note_stage();
        auto* stage_ids = reinterpret_cast<int32_t*>(stage_base + k_note_ids_off);
        auto* stage_seg = reinterpret_cast<int32_t*>(stage_base + k_note_seg_off);
        auto* stage_w1 = reinterpret_cast<uint16_t*>(stage_base + k_note_w1_off);
        const std::size_t take = std::min<std::size_t>(k_note_stage_tokens, ids.size() - off);
        for (std::size_t i = 0; i < take; ++i) {
            const int32_t tok = ids[off + i];
            stage_ids[i] = tok;
            std::memcpy(stage_w1 + i * kd::k_rank, w1_all + std::size_t(tok) * kd::k_rank,
                        kd::k_rank * sizeof(uint16_t));
        }
        const std::size_t dst_row = std::size_t(row) + off;
        CUDA_CHECK(cudaMemcpyAsync(short_map_ + dst_row, stage_ids, take * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(w1_rows_ + dst_row * kd::k_rank, stage_w1,
                                   take * kd::k_rank * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                   stream));
        if (off + take == ids.size()) {
            stage_seg[0] = 0;
            stage_seg[1] = new_total_rows;
            stage_seg[2] = 0;
            CUDA_CHECK(cudaMemcpyAsync(seg_short_, stage_seg, 3 * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        note_done_.record(stream);
        note_inflight_ = true;
        kd::scatter_tok_rows(short_map_ + dst_row, static_cast<int>(dst_row),
                             static_cast<int>(take), tok_to_row_, stream);
        fold_shortlist_rows(static_cast<int>(dst_row), static_cast<int>(take), stream);
        off += take;
    }
}

void Dspark::set_context_rows(int rows, Stream stream) {
    if (rows >= short_extra_count_) return;
    const int prev = short_extra_count_;
    kd::clear_tok_rows(short_map_ + short_k_ + rows, prev - rows, tok_to_row_, stream);
    for (std::size_t i = static_cast<std::size_t>(rows); i < short_extra_.size(); ++i) {
        short_in_[static_cast<std::size_t>(short_extra_[i])] = 0;
    }
    short_extra_.resize(static_cast<std::size_t>(rows));
    short_extra_count_ = rows;

    auto* stage_seg = reinterpret_cast<int32_t*>(acquire_note_stage() + k_note_seg_off);
    stage_seg[0] = 0;
    stage_seg[1] = short_k_ + rows;
    stage_seg[2] = 0;
    CUDA_CHECK(cudaMemcpyAsync(seg_short_, stage_seg, 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                               stream));
    note_done_.record(stream);
    note_inflight_ = true;

    for (int i = 0; i < k_gamma; ++i) {
        kd::fill_f32(base_ + std::size_t(i) * short_head_.rows + short_k_ + rows,
                     static_cast<std::size_t>(k_context_rows - rows),
                     -std::numeric_limits<float>::infinity(), stream);
    }
}

void Dspark::note_tokens(std::span<const int32_t> tokens, Stream stream) {
    add_scratch_.clear();
    for (int32_t raw : tokens) {
        const int32_t tok = sanitize_token_id(raw, models::inkling2::k_image_placeholder_token_id);
        if (tok >= 0 && tok < vocab_ && !short_in_[static_cast<std::size_t>(tok)] &&
            short_extra_count_ + static_cast<int>(add_scratch_.size()) < k_context_rows) {
            short_in_[static_cast<std::size_t>(tok)] = 1;
            add_scratch_.push_back(tok);
        }
    }
    if (add_scratch_.empty()) return;
    const int row = short_k_ + short_extra_count_;
    short_extra_.insert(short_extra_.end(), add_scratch_.begin(), add_scratch_.end());
    short_extra_count_ += static_cast<int>(add_scratch_.size());
    upload_w1_and_map(add_scratch_, row, short_k_ + short_extra_count_, stream);
}

void Dspark::mark_global_written(int begin_pos, int end_pos) noexcept {
    if (!has_checkpoint_ || checkpoint_clobbered_ || end_pos <= begin_pos) return;
    const int live = std::min(checkpoint_length_, ctx_);
    checkpoint_clobbered_ = end_pos - begin_pos >= ctx_ || (begin_pos % ctx_) < live ||
                            (begin_pos / ctx_) != ((end_pos - 1) / ctx_);
}

int Dspark::bucket_index_for(int pos) const noexcept {
    for (std::size_t i = 0; i < bucket_graphs_.size(); ++i) {
        if (bucket_graphs_[i].bucket >= pos + k_block) return static_cast<int>(i);
    }
    return -1;
}

std::size_t Dspark::checkpoint_total_bytes() const noexcept {
    return k_checkpoint_head_bytes + 2 * std::size_t(ctx_) * k_global_slot_bytes;
}

void Dspark::project_wkv_all(Stream stream) {
    if (use_int4_) {
        kd::gemv_int4_g64(commit_xin_, wkv_all_i4_, commit_kv_, 3, stream, enable_pdl_);
    } else {
        kdense::proj(commit_xin_, k_block, wkv_all_, seg_kv_, 3, commit_kv_, facts_, paths_, stream);
    }
}

void Dspark::run_small_commit(Stream stream) {
    kd::commit_mix(params_, alpha_, ctx_layers_, f_norm_, commit_xin_, f_rnn_, stream, enable_pdl_);
    project_wkv_all(stream);
    kd::commit_store(commit_kv_, params_, ctx_layers_, stream, enable_pdl_);
}

void Dspark::commit_taps(const uint16_t* taps_bf16_dev, int rows, int start_pos, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(taps_bf16_dev != nullptr && start_pos >= 0,
                 "draft::dspark: invalid taps pointer or start_pos");
    if (rows <= k_block) {
        kd::set_commit(params_, taps_bf16_dev, rows, start_pos, stream);
        if (commit_graph_.is_ready()) {
            commit_graph_.launch(stream);
        } else {
            run_small_commit(stream);
        }
    } else {
        kd::set_commit_start(params_, start_pos, stream);
        for (int l = 0; l < kd::k_layers; ++l) {
            const Layer& L = layers_[static_cast<std::size_t>(l)];
            const uint16_t* wkv = L.wkv_ctx;
            if (wkv == nullptr) {
                const int w0 = l * 2 * kd::k_kv_dim;
                if (use_int4_) {
                    kd::dequant_int4_g64_rows(wkv_all_i4_, w0, 2 * kd::k_kv_dim, wkv_tmp_, stream);
                } else {
                    weights::Dense slice = wkv_all_;
                    slice.data =
                        static_cast<const uint8_t*>(wkv_all_.data) + std::size_t(w0) * k_hidden;
                    slice.scales = static_cast<const float*>(wkv_all_.scales) + w0;
                    slice.rows = 2 * kd::k_kv_dim;
                    kdense::dequant_rows(slice, wkv_tmp_, stream);
                }
                wkv = wkv_tmp_;
            }
            const int ring_slots = is_local_layer(l) ? kd::k_window : ctx_;
            const int first_keep = is_local_layer(l) ? std::max(0, rows - ring_slots) : 0;
            for (int r0 = first_keep; r0 < rows; r0 += k_commit_piece) {
                const int take = std::min(k_commit_piece, rows - r0);
                kd::mix_rmsnorm(taps_bf16_dev + std::size_t(r0) * 4 * k_hidden, take,
                                alpha_ + 4 * l, L.ctx_norm, ctx_c_, stream, enable_pdl_);
                kd::bf16_gemm(ctx_c_, take, wkv, 2 * kd::k_kv_dim, k_hidden, ctx_kv_, blas_ws_,
                              k_blas_ws_bytes, stream);
                kd::ctx_kv_store(ctx_kv_, take, params_, r0, take - std::min(take, ring_slots),
                                 L.k_norm_ctx, L.k_ctx, L.v_ctx,
                                 !is_local_layer(l) && k_global_fp8, ring_slots, L.ctx_pos, stream,
                                 enable_pdl_);
            }
        }
        kd::mix_rmsnorm(taps_bf16_dev + std::size_t(rows - 1) * 4 * k_hidden, 1, alpha_ + 12,
                        f_norm_, f_rnn_, stream, enable_pdl_);
    }
    mark_global_written(start_pos, start_pos + rows);
    length_ = start_pos + rows;
}

void Dspark::run_draft(int bucket, bool tree_mode, Stream stream) {
    kd::embed_block(static_cast<const uint16_t*>(shared_.embed.data), shared_.embed_norm_dev,
                    mask_embed_, layers_[0].in_norm, params_, res_, xn_, picks_, stream,
                    enable_pdl_);
    run_layers(bucket, tree_mode, stream);
}

void Dspark::launch_draft(int pos, float temperature, Stream stream) {
    mark_global_written(pos, pos + k_block);
    const bool tree_mode = (temperature <= 0.0f) && native_tree_enabled_at(pos);
    const int idx = bucket_index_for(pos);
    if (idx >= 0) {
        const auto& bg = bucket_graphs_[static_cast<std::size_t>(idx)];
        (tree_mode ? bg.draft_tree : bg.draft).launch(stream);
    } else {
        run_draft(ctx_, tree_mode, stream);
    }
}

void Dspark::run_advance(int bucket, Stream stream) {
    kd::round_begin(params_, round_, alpha_, ctx_layers_, f_norm_,
                    static_cast<const uint16_t*>(shared_.embed.data), shared_.embed_norm_dev,
                    mask_embed_, layers_[0].in_norm, commit_xin_, f_rnn_, res_, xn_, picks_, stream,
                    enable_pdl_);
    project_wkv_all(stream);
    kd::commit_store(commit_kv_, params_, ctx_layers_, stream, enable_pdl_);
    run_layers(bucket, tree_opt_in_ || bucket > k_tree_min_pos, stream);
}

bool Dspark::has_round_binding(const RoundBinding& in) const noexcept {
    if (!round_bound_ || round_.num_widths != in.num_widths || round_.width_dev != in.width_dev ||
        round_.accepted_dev != in.accepted_dev || round_.next_greedy_dev != in.next_greedy_dev ||
        round_.next_sampled_dev != in.next_sampled_dev) {
        return false;
    }
    for (int i = 0; i < in.num_widths; ++i) {
        if (round_.widths[i] != in.widths[i] || round_.taps_bf16[i] != in.taps_bf16[i]) {
            return false;
        }
    }
    return true;
}

void Dspark::bind_round(const RoundBinding& in, Stream stream) {
    static_assert(k_max_round_widths == kd::k_max_round_widths);
    SEPPIA_CHECK(in.num_widths >= 1 && in.num_widths <= kd::k_max_round_widths,
                 "draft::dspark::bind_round: invalid width count");
    for (auto& bg : bucket_graphs_) bg.advance.reset();
    round_ = kd::RoundInputs{};
    round_.num_widths = in.num_widths;
    for (int i = 0; i < in.num_widths; ++i) {
        round_.widths[i] = in.widths[i];
        round_.taps_bf16[i] = in.taps_bf16[i];
    }
    round_.width_dev = in.width_dev;
    round_.accepted_dev = in.accepted_dev;
    round_.next_greedy_dev = in.next_greedy_dev;
    round_.next_sampled_dev = in.next_sampled_dev;
    round_bound_ = true;
    if (!use_cuda_graphs_) return;
    for (auto& bg : bucket_graphs_) {
        const int b = bg.bucket;
        bg.advance.capture(stream, [&] { run_advance(b, stream); });
        bg.advance.instantiate(stream);
    }
    cuda::sync_setup(stream);
}

Proposal Dspark::advance_device(int round_start_pos, Stream stream) {
    last_stream_ = stream;
    SEPPIA_CHECK(round_bound_, "draft::dspark::advance_device: round not bound");
    mark_global_written(round_start_pos, round_start_pos + 2 * k_block);
    const int idx = bucket_index_for(round_start_pos + k_block);
    if (idx >= 0 && bucket_graphs_[static_cast<std::size_t>(idx)].advance.is_ready()) {
        bucket_graphs_[static_cast<std::size_t>(idx)].advance.launch(stream);
    } else {
        const int bucket = (idx >= 0) ? bucket_graphs_[static_cast<std::size_t>(idx)].bucket : ctx_;
        run_advance(bucket, stream);
    }
    return make_proposal();
}

void Dspark::finish_overlapped(std::span<const int32_t> tokens, int committed_rows, Stream stream) {
    last_stream_ = stream;
    length_ += committed_rows;
    if (!tokens.empty()) note_tokens(tokens, stream);
}

void Dspark::run_layers(int bucket, bool tree_mode, Stream stream) {
    for (int l = 0; l < kd::k_layers; ++l) {
        const Layer& L = layers_[static_cast<std::size_t>(l)];
        const bool local = is_local_layer(l);
        if (use_int4_) {
            kd::gemv_int4_g64(xn_, L.qkv_i4, qkv_out_, 1, stream, enable_pdl_);
        } else {
            kdense::proj(xn_, k_block, L.qkv, seg_qkv_, 1, qkv_out_, facts_, paths_, stream);
        }
        kd::qkv_rope(qkv_out_, L.q_norm, L.k_norm, params_, q_, L.k_ctx, L.v_ctx,
                     !local && k_global_fp8, local, ctx_, stream, enable_pdl_);
        kd::block_attention(q_, L.k_ctx, L.v_ctx, local ? k_local_slots : bucket, L.ctx_pos,
                            !local && k_global_fp8, params_, attn_ws_, attn_o_, stream,
                            enable_pdl_);
        if (use_int4_) {
            kd::gemv_int4_g64(attn_o_, L.wo_i4, delta_, 1, stream, enable_pdl_);
        } else {
            kdense::gemv(attn_o_, k_block, kd::k_q_dim, L.wo, delta_, facts_, paths_, stream);
        }
        kd::add_rmsnorm(res_, delta_, L.post_norm, xn_, k_block, stream, enable_pdl_);
        if (use_int4_) {
            kd::gemv_int4_g64_silu(xn_, L.gate_up_i4, act_, stream, enable_pdl_);
            kd::gemv_int4_g64(act_, L.w_down_i4, delta_, 1, stream, enable_pdl_);
        } else {
            kdense::proj(xn_, k_block, L.gate_up, seg_gate_up_, 1, gu_out_, facts_, paths_, stream);
            kd::silu_mul(gu_out_, k_block, inter_, act_, stream, enable_pdl_);
            kdense::gemv(act_, k_block, inter_, L.w_down, delta_, facts_, paths_, stream);
        }
        kd::add_rmsnorm(res_, delta_, l < 2 ? layers_[static_cast<std::size_t>(l + 1)].in_norm : final_norm_,
                        xn_, k_block, stream, enable_pdl_);
    }
    const uint16_t* h = xn_ + k_hidden;
    if (use_int4_ && short_i4_.nibbles != nullptr) {
        kd::gemv_int4_g64_m7(h, short_i4_, seg_short_ + 1, short_head_.rows, base_, stream,
                             enable_pdl_);
    } else {
        kdense::proj(h, k_gamma, short_head_, seg_short_, 1, base_, facts_, paths_, stream);
    }
    kd::topk_candidates(base_, k_gamma, short_head_.rows, short_map_, cand_val_, cand_idx_,
                        cand_row_, topk_ws_, stream, enable_pdl_, seg_short_ + 1);
    kd::markov_pre(rnn_w_, h, f_rnn_, part_, stream, enable_pdl_);
    const auto* w1_anchor = static_cast<const uint16_t*>(w1_host_.device_ptr());
    kd::markov_decode(rnn_w_, rnn_b_, w1_rows_, w1_anchor, tok_to_row_, part_, fold_w_, fold_s_,
                      fold_b_, cand_val_, cand_idx_, cand_row_, state_, latent_, cand_logits_,
                      picks_, prev_cand_, draft_logits_, k_logits_stride_elems, tokens_, conf_,
                      qstats_, params_, markov_bar_, markov_grid_ctas_, stream, enable_pdl_,
                      effective_min_confidence(),
                      (tree_mode || emit_linear_tree_) ? tree_prop_ : nullptr,
                      tree_mode ? tree_ws_ : nullptr);
}

void Dspark::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                         int start_token_pos, Stream stream) {
    last_stream_ = stream;
    if (tokens.empty()) return;
    note_tokens(tokens, stream);
    commit_taps(taps_bf16_dev, static_cast<int>(tokens.size()), start_token_pos, stream);
}

Proposal Dspark::propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                         Stream stream) {
    last_stream_ = stream;
    const int32_t safe_anchor = sanitize_token_id(anchor_token, models::inkling2::k_image_placeholder_token_id);
    SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < vocab_,
                 "draft::dspark::propose: anchor out of range");
    SEPPIA_CHECK(token_pos >= 0, "draft::dspark::propose: negative token_pos");
    ensure_seed(seed, stream);
    kd::set_inputs(params_, safe_anchor, token_pos, temperature, stream);
    launch_draft(token_pos, temperature, stream);
    return make_proposal();
}

Proposal Dspark::advance(std::span<const int32_t> verified_tokens,
                         const int32_t* verified_tokens_dev,
                         const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                         float temperature, uint64_t seed, Stream stream) {
    last_stream_ = stream;
    SEPPIA_CHECK(!verified_tokens.empty(), "draft::dspark::advance: verified_tokens is empty");
    SEPPIA_CHECK(first_verified_pos >= 1, "draft::dspark::advance: first_verified_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr, "draft::dspark::advance: null verified taps");

    const int commit_rows = static_cast<int>(verified_tokens.size());
    const int commit_start = first_verified_pos - 1;
    const int next_pos = commit_start + commit_rows;

    note_tokens(verified_tokens, stream);
    ensure_seed(seed, stream);
    commit_taps(verified_taps_bf16_dev, commit_rows, commit_start, stream);

    if (verified_tokens_dev != nullptr) {
        kd::set_inputs(params_, 0, next_pos, temperature, stream);
        CUDA_CHECK(cudaMemcpyAsync(&params_->anchor, verified_tokens_dev + (commit_rows - 1),
                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    } else {
        const int32_t safe_anchor = sanitize_token_id(verified_tokens.back(), models::inkling2::k_image_placeholder_token_id);
        SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < vocab_,
                     "draft::dspark::advance: anchor out of range");
        kd::set_inputs(params_, safe_anchor, next_pos, temperature, stream);
    }

    launch_draft(next_pos, temperature, stream);
    return make_proposal();
}

void Dspark::finish_round(std::span<const int32_t> accepted_tokens,
                          const int32_t* accepted_tokens_dev,
                          const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                          Stream stream) {
    (void)accepted_tokens_dev;
    last_stream_ = stream;
    SEPPIA_CHECK(first_accepted_pos >= 1,
                 "draft::dspark::finish_round: first_accepted_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr,
                 "draft::dspark::finish_round: null verified taps");
    if (!accepted_tokens.empty()) note_tokens(accepted_tokens, stream);
    const int commit_rows = static_cast<int>(accepted_tokens.size()) + 1;
    const int commit_start = first_accepted_pos - 1;
    commit_taps(verified_taps_bf16_dev, commit_rows, commit_start, stream);
}

void Dspark::transfer_checkpoint(bool save, bool transfer_global, int token_len, Stream stream) {
    std::size_t off = 0;
    auto copy_ckpt = [&](void* dev, std::size_t bytes) {
        if (bytes > 0) {
            void* dst = save ? static_cast<void*>(checkpoint_buf_ + off) : dev;
            const void* src = save ? dev : static_cast<const void*>(checkpoint_buf_ + off);
            CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream));
        }
        off += bytes;
    };
    for (int l : {0, 2}) {
        copy_ckpt(layers_[static_cast<std::size_t>(l)].k_ctx, k_local_ring_bytes);
        copy_ckpt(layers_[static_cast<std::size_t>(l)].v_ctx, k_local_ring_bytes);
    }
    for (int l : {0, 2}) {
        copy_ckpt(layers_[static_cast<std::size_t>(l)].ctx_pos,
                  std::size_t(kd::k_window) * sizeof(int32_t));
    }
    copy_ckpt(f_rnn_, std::size_t(k_hidden) * sizeof(uint16_t));
    if (transfer_global) {
        const std::size_t live = std::size_t(std::min(token_len, ctx_)) * k_global_slot_bytes;
        if (live > 0) {
            void* k_buf = checkpoint_buf_ + off;
            void* v_buf = checkpoint_buf_ + off + std::size_t(ctx_) * k_global_slot_bytes;
            CUDA_CHECK(cudaMemcpyAsync(save ? k_buf : layers_[1].k_ctx,
                                       save ? layers_[1].k_ctx : k_buf, live, cudaMemcpyDefault,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(save ? v_buf : layers_[1].v_ctx,
                                       save ? layers_[1].v_ctx : v_buf, live, cudaMemcpyDefault,
                                       stream));
        }
    }
}

void Dspark::save_checkpoint(Stream stream) {
    last_stream_ = stream;
    transfer_checkpoint(true, true, length_, stream);
    has_checkpoint_ = true;
    checkpoint_length_ = length_;
    checkpoint_clobbered_ = false;
    checkpoint_extra_ = short_extra_;
}

void Dspark::restore_checkpoint(Stream stream) {
    last_stream_ = stream;
    SEPPIA_CHECK(has_checkpoint_, "draft::dspark::restore_checkpoint: no saved checkpoint");
    transfer_checkpoint(false, checkpoint_clobbered_, checkpoint_length_, stream);
    length_ = checkpoint_length_;
    checkpoint_clobbered_ = false;
    has_seed_ = false;

    const bool is_prefix =
        short_extra_.size() >= checkpoint_extra_.size() &&
        std::equal(checkpoint_extra_.begin(), checkpoint_extra_.end(), short_extra_.begin());
    set_context_rows(is_prefix ? static_cast<int>(checkpoint_extra_.size()) : 0, stream);
    if (!is_prefix && !checkpoint_extra_.empty()) {
        note_tokens(checkpoint_extra_, stream);
    }
}

std::vector<ConstDeviceSpan> Dspark::checkpoint_read_spans() const {
    return {ConstDeviceSpan{checkpoint_buf_, checkpoint_total_bytes(), 0, 1}};
}

std::vector<DeviceSpan> Dspark::checkpoint_write_spans() {
    return {DeviceSpan{checkpoint_buf_, checkpoint_total_bytes(), 0, 1}};
}

std::span<const int32_t> Dspark::context_tokens() const noexcept { return checkpoint_extra_; }

bool Dspark::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    last_stream_ = stream;
    has_checkpoint_ = true;
    checkpoint_length_ = ctx_;
    checkpoint_clobbered_ = true;
    checkpoint_extra_.assign(ctx_tokens.begin(), ctx_tokens.end());
    return true;
}

float Dspark::effective_min_confidence() const noexcept {
    return (min_confidence_explicit_ || std::fabs(min_confidence_ - k_default_min_confidence) > 1e-6f)
               ? min_confidence_
               : -1.0f;
}

}  // namespace seppia::draft


namespace seppia::draft {
namespace {

class SuffixDrafter final : public Drafter {
  public:
    SuffixDrafter(const Settings& settings, int max_ctx_tokens, Stream stream)
        : max_tokens_(std::clamp(settings.max_tokens, 1, kd::k_gamma)),
          wide_max_tokens_(wide_max_tokens(settings.max_tokens_explicit, settings.max_tokens)),
          suffix_(std::max(max_ctx_tokens, k_suffix_hist_cap), models::inkling2::k_image_placeholder_token_id),
          buf_dev_(static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t)),
          upload_done_(cuda::Event::create(cudaEventDisableTiming)),
          last_stream_(stream) {
        if (settings.suffix_corpus_path.has_value()) {
            suffix_.load_corpus(*settings.suffix_corpus_path);
        }
        const std::size_t stage_bytes = static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t);
        stage_pinned_ = cuda::try_pin(stage_bytes);
        if (!stage_pinned_.has_value()) {
            stage_fallback_.resize(static_cast<std::size_t>(max_tokens_ + 1), 0);
            perf::state().note("suffix_pageable_stage",
                               "host RAM tight; suffix staging fell back to pageable RAM");
        }
        buf_dev_.zero_async(stream);

        uint64_t fp = math::fnv1a64("seppia.draft.suffix.v1");
        fp = math::hash_combine(fp, static_cast<uint64_t>(Kind::suffix));
        fp = math::hash_combine(fp, static_cast<uint64_t>(max_tokens_));
        fp = math::hash_combine(fp, suffix_.corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    ~SuffixDrafter() noexcept override {
        if (upload_inflight_) cuda::drain_teardown(upload_done_);
        cuda::drain_teardown(last_stream_);
    }

    Kind kind() const noexcept override { return Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    Proposal proposal_buffers() const noexcept override { return make_proposal(-1); }

    int wide_draft_tokens(std::span<int32_t> out_tokens,
                          float temperature) const noexcept override {
        return lookup_wide_suffix(suffix_, aimd_, wide_max_tokens_, out_tokens, temperature);
    }

    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
        aimd_.on_round(proposed_tokens, accepted_tokens);
    }

    void reset(Stream stream) override {
        last_stream_ = stream;
        suffix_.reset();
        aimd_.reset();
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        (void)taps_bf16_dev;
        last_stream_ = stream;
        suffix_.append(start_token_pos, tokens);
    }

    Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                     Stream stream) override {
        (void)temperature;
        (void)seed;
        last_stream_ = stream;
        const int32_t safe = sanitize_token_id(anchor_token, models::inkling2::k_image_placeholder_token_id);
        suffix_.append(token_pos, std::span<const int32_t>(&safe, 1));
        return match_and_upload(stream);
    }

    Proposal advance(std::span<const int32_t> verified_tokens, const int32_t* verified_tokens_dev,
                     const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                     float temperature, uint64_t seed, Stream stream) override {
        (void)verified_tokens_dev;
        (void)verified_taps_bf16_dev;
        (void)temperature;
        (void)seed;
        last_stream_ = stream;
        SEPPIA_CHECK(!verified_tokens.empty(), "draft::suffix::advance: verified_tokens is empty");
        suffix_.append(first_verified_pos, verified_tokens);
        return match_and_upload(stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        (void)accepted_tokens_dev;
        (void)verified_taps_bf16_dev;
        last_stream_ = stream;
        if (!accepted_tokens.empty()) suffix_.append(first_accepted_pos, accepted_tokens);
    }

    void save_checkpoint(Stream stream) override {
        last_stream_ = stream;
        suffix_.save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        last_stream_ = stream;
        suffix_.restore_checkpoint();
        aimd_.reset();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        (void)ctx_tokens;
        last_stream_ = stream;
        suffix_.reset();
        suffix_.save_checkpoint();
        aimd_.reset();
        return true;
    }

  private:
    Proposal make_proposal(int host_count) const noexcept {
        const auto* base = static_cast<const int32_t*>(buf_dev_.data());
        return Proposal{
            .mode = Mode::greedy_only,
            .tokens_dev = base,
            .logits_dev = nullptr,
            .confidences_dev = nullptr,
            .count_dev = base + max_tokens_,
            .logits_stride_elems = 0,
            .max_tokens = max_tokens_,
            .host_count = host_count,
        };
    }

    int32_t* stage_ptr() {
        if (upload_inflight_) {
            cuda::sync_stage(upload_done_);
            upload_inflight_ = false;
        }
        return stage_pinned_.has_value()
                   ? reinterpret_cast<int32_t*>(stage_pinned_->data())
                   : stage_fallback_.data();
    }

    Proposal match_and_upload(Stream stream) {
        const SuffixMatch m = suffix_.lookup(max_tokens_);
        const int min_ml = m.from_corpus ? 5 : 3;
        if (m.count <= 0 || m.match_len < min_ml) return make_proposal(0);

        const int w8_ml = m.from_corpus ? 7 : 5;
        const int width_cap = m.match_len >= w8_ml ? max_tokens_ : std::min(max_tokens_, 3);
        const int n = std::min(m.count, width_cap);
        int32_t* stage = stage_ptr();
        for (int i = 0; i < max_tokens_; ++i) {
            stage[i] = i < n ? m.tokens[i] : 0;
        }
        stage[max_tokens_] = n;
        CUDA_CHECK(cudaMemcpyAsync(buf_dev_.data(), stage,
                                   static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        upload_done_.record(stream);
        upload_inflight_ = true;
        return make_proposal(-1);
    }

    int max_tokens_ = kd::k_gamma;
    int wide_max_tokens_ = k_suffix_wide_max_tokens;
    uint64_t fingerprint_hash_ = 0;
    SuffixIndex suffix_;
    SuffixAimd aimd_{};
    cuda::DeviceBuffer buf_dev_;
    std::optional<cuda::PinnedHost> stage_pinned_;
    std::vector<int32_t> stage_fallback_;
    cuda::Event upload_done_;
    bool upload_inflight_ = false;
    Stream last_stream_ = nullptr;
};

class HybridDrafter final : public models::SuffixHybridMixin<Dspark, DeviceDrafter> {
  public:
    HybridDrafter(const Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                  const std::filesystem::path& model_path, const SharedWeights& shared_weights,
                  int max_ctx_tokens, Stream stream)
        : SuffixHybridMixin("seppia.draft.hybrid.v1", settings, max_ctx_tokens,
                            models::inkling2::k_image_placeholder_token_id, settings, facts, use_cuda_graphs,
                            model_path, shared_weights, max_ctx_tokens, stream) {}

    void reset(Stream stream) override {
        SuffixHybridMixin::reset(stream);
        last_grafted_ = false;
    }

    Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                     Stream stream) override {
        last_temperature_ = temperature;
        const int32_t safe = sanitize_token_id(anchor_token, placeholder_id_);
        suffix_.append(token_pos, std::span<const int32_t>(&safe, 1));
        Proposal prop = inner_.propose(anchor_token, token_pos, temperature, seed, stream);
        maybe_graft(stream);
        return prop;
    }

    Proposal advance(std::span<const int32_t> verified_tokens, const int32_t* verified_tokens_dev,
                     const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                     float temperature, uint64_t seed, Stream stream) override {
        last_temperature_ = temperature;
        suffix_.append(first_verified_pos, verified_tokens);
        Proposal prop = inner_.advance(verified_tokens, verified_tokens_dev,
                                       verified_taps_bf16_dev, first_verified_pos, temperature,
                                       seed, stream);
        maybe_graft(stream);
        return prop;
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        last_grafted_ = false;
        SuffixHybridMixin::finish_round(accepted_tokens, accepted_tokens_dev,
                                        verified_taps_bf16_dev, first_accepted_pos, stream);
    }

    void restore_checkpoint(Stream stream) override {
        SuffixHybridMixin::restore_checkpoint(stream);
        last_grafted_ = false;
    }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        if (!SuffixHybridMixin::adopt_checkpoint(ctx_tokens, stream)) return false;
        last_grafted_ = false;
        return true;
    }

    const kd::TreeProposal* tree_proposal_dev() const noexcept override {
        return inner_.tree_proposal_dev();
    }
    bool native_tree_enabled_at(int pos) const noexcept override {
        return last_grafted_ || inner_.native_tree_enabled_at(pos);
    }
    bool has_round_binding(const RoundBinding& in) const noexcept override {
        return inner_.has_round_binding(in);
    }
    void bind_round(const RoundBinding& in, Stream stream) override {
        inner_.bind_round(in, stream);
    }
    Proposal advance_device(int round_start_pos, Stream stream) override {
        return inner_.advance_device(round_start_pos, stream);
    }
    void finish_overlapped(std::span<const int32_t> tokens, int committed_rows,
                           Stream stream) override {
        const int first_pos = inner_.length() + 1;
        inner_.finish_overlapped(tokens, committed_rows, stream);
        last_grafted_ = false;
        if (!tokens.empty()) {
            suffix_.append(first_pos, tokens);
            if (static_cast<int>(tokens.size()) == committed_rows) maybe_graft(stream);
        }
    }

  private:
    void maybe_graft(Stream stream) {
        last_grafted_ = false;
        if (inner_.max_tokens() < kd::k_gamma) return;
        const auto m = strong_suffix_match(last_temperature_);
        if (!m.has_value()) return;
        kd::SuffixGraft sg{};
        sg.count = std::min(m->count, kd::k_gamma);
        sg.match_len = m->match_len;
        sg.strong_upgrade = 1;
        for (int i = 0; i < sg.count; ++i) sg.tokens[i] = m->tokens[i];
        last_grafted_ = true;
        kd::tree_graft_suffix(inner_.mutable_tree_proposal_dev(), sg, stream,
                              inner_.pdl_enabled());
    }

    float last_temperature_ = 0.0f;
    bool last_grafted_ = false;
};

}  // namespace

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings, const gpu::Facts& facts,
                              bool use_cuda_graphs, const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights, int max_ctx_tokens,
                              Stream stream) {
    switch (kind) {
        case Kind::none:
            return nullptr;
        case Kind::dspark:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: DSpark requires shared target weights");
            return std::make_unique<Dspark>(settings, facts, use_cuda_graphs, model_path,
                                            *shared_weights, max_ctx_tokens, stream);
        case Kind::dflash2:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: DFlash2 requires shared target weights");
            if (dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return dflash2::make_hybrid_dflash2(settings, facts, use_cuda_graphs, model_path,
                                                    *shared_weights, max_ctx_tokens, stream);
            }
            return dflash2::make_dflash2(settings, facts, use_cuda_graphs, model_path,
                                         *shared_weights, max_ctx_tokens, stream);
        case Kind::mtp:
            throw std::invalid_argument("draft::make: mtp requires a model with native MTP weights");
        case Kind::suffix:
            return std::make_unique<SuffixDrafter>(settings, max_ctx_tokens, stream);
        case Kind::hybrid:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: hybrid requires shared target weights");
            if (dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return dflash2::make_hybrid_dflash2(settings, facts, use_cuda_graphs, model_path,
                                                    *shared_weights, max_ctx_tokens, stream);
            }
            return std::make_unique<HybridDrafter>(settings, facts, use_cuda_graphs, model_path,
                                                   *shared_weights, max_ctx_tokens, stream);
    }
    throw std::invalid_argument("draft::make: unknown drafter kind");
}

}  // namespace seppia::draft
