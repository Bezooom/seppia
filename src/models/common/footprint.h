#pragma once

#include "core/checkpoint.h"
#include "core/math.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/weight_layout.h"
#include "seppia/kv.h"
#include "seppia/memory_plan.h"
#include "seppia/model_config.h"
#include "seppia/weights_policy.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

inline void fill_gqa_kv_footprints(const ModelConfig& cfg, gpu::ModelFootprint& fp,
                                   kv::Format default_fmt = kv::Format::fp8,
                                   bool allow_low_bit = true,
                                   std::size_t extra_bytes_per_token = 0) noexcept {
    fp.default_kv_format = default_fmt;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_fmt;
        const kv::Spec sp = kv::spec(fmt, cfg.head_dim);
        if (!allow_low_bit && sp.is_low_bit) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = std::max(1, sp.block_tokens);
        const std::size_t per_visit =
            static_cast<std::size_t>(cfg.kv_heads) *
            (sp.k_block_bytes + sp.v_block_bytes + sp.aux_block_bytes);
        const std::size_t page_bytes =
            static_cast<std::size_t>(cfg.effective_full_visits()) * per_visit +
            extra_bytes_per_token * static_cast<std::size_t>(page_tokens);
        fp.kv_by_format[i] = gpu::KvFormatFootprint{
            .page_tokens = page_tokens,
            .bytes_per_page = page_bytes,
            .fixed_bytes = kv::fixed_bytes(fmt, cfg),
        };
    }
}

inline void fill_mla_kv_footprints(const ModelConfig& cfg, gpu::ModelFootprint& fp,
                                   kv::Format default_fmt = kv::Format::fp8,
                                   bool allow_low_bit = true) noexcept {
    fp.default_kv_format = default_fmt;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_fmt;
        const kv::Spec sp = kv::spec(fmt, cfg.head_dim > 0 ? cfg.head_dim : 128);
        if (!allow_low_bit && sp.is_low_bit) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const kv::MlaSpec mla = kv::mla_spec(fmt, cfg);
        const std::size_t page_bytes =
            static_cast<std::size_t>(cfg.effective_full_visits()) * mla.page_bytes();
        fp.kv_by_format[i] = gpu::KvFormatFootprint{
            .page_tokens = mla.page_tokens,
            .bytes_per_page = page_bytes,
            .fixed_bytes = 0,
        };
    }
}

inline std::size_t sum_lora_bytes(
    std::span<const std::pair<std::filesystem::path, float>> loras) noexcept {
    std::size_t total = 0;
    for (const auto& [path, scale] : loras) {
        (void)scale;
        std::error_code ec;
        if (std::filesystem::is_regular_file(path, ec) && !ec) {
            total += static_cast<std::size_t>(std::filesystem::file_size(path, ec));
        } else if (std::filesystem::is_directory(path, ec) && !ec) {
            for (const auto& entry : std::filesystem::directory_iterator(path, ec)) {
                if (ec) break;
                if (entry.is_regular_file(ec) && !ec) {
                    const std::string ext = entry.path().extension().string();
                    if (ext == ".safetensors" || ext == ".gguf") {
                        total += static_cast<std::size_t>(entry.file_size(ec));
                    }
                }
            }
        }
    }
    return total;
}

inline std::size_t storage_tensor_bytes(const checkpoint::TensorInfo& ti,
                                        weights::DenseFormat dense_fmt) noexcept {
    std::size_t b = ti.bytes;
    const bool is_float =
        ti.storage == weights::Storage::bf16 || ti.storage == weights::Storage::f16 ||
        ti.storage == weights::Storage::f32;
    if (is_float && (dense_fmt == weights::DenseFormat::int8 ||
                     dense_fmt == weights::DenseFormat::fp8 ||
                     dense_fmt == weights::DenseFormat::mxfp8)) {
        b /= 2;
    } else if (is_float && dense_fmt == weights::DenseFormat::int4) {
        b /= 4;
    }
    return math::align_up(b, std::size_t{256});
}

inline bool is_embed_tensor_name(std::string_view name) noexcept {
    return name == "token_embd.weight" || name == "tok_embeddings.weight" ||
           name == "model.embed_tokens.weight" || name == "embed_tokens.weight" ||
           name == "model.language_model.embed_tokens.weight" ||
           name == "language_model.tok_embeddings.weight" ||
           name == "language_model.embed_tokens.weight";
}

inline bool is_head_tensor_name(std::string_view name) noexcept {
    return name == "output.weight" || name == "lm_head.weight" ||
           name == "model.lm_head.weight" || name == "lm_head.trellis" ||
           name == "model.language_model.lm_head.weight" ||
           name == "language_model.output.weight" ||
           name == "language_model.lm_head.weight";
}

inline bool is_vision_tensor_name(std::string_view name) noexcept {
    return name.starts_with("model.visual.") || name.starts_with("visual.") ||
           name.starts_with("vision_tower.") || name.starts_with("vision_encoder.") ||
           name.starts_with("vision_language_adapter.") || name.starts_with("patch_merger.") ||
           name.starts_with("pre_mm_projector_norm.") || name.starts_with("v.");
}

inline bool is_drafter_tensor_name(std::string_view name) noexcept {
    return name.starts_with("mtp.") || name.starts_with("model.mtp.") ||
           name.starts_with("mtp_");
}

inline int parse_layer_index(std::string_view name) noexcept {
    const std::string_view prefixes[] = {"blk.", "model.layers.", "model.language_model.layers.",
                                         "layers."};
    for (std::string_view pfx : prefixes) {
        if (!name.starts_with(pfx)) continue;
        std::size_t pos = pfx.size();
        int val = 0;
        bool any = false;
        while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
            val = val * 10 + (name[pos] - '0');
            any = true;
            ++pos;
        }
        if (any && pos < name.size() && name[pos] == '.') return val;
    }
    return -1;
}

inline bool is_embedded_mtp_layer_tensor(std::string_view name, int num_layers) noexcept {
    if (num_layers <= 0) return false;
    return parse_layer_index(name) >= num_layers;
}

inline bool is_moe_expert_tensor_name(std::string_view name) noexcept {
    return name.find("_exps.weight") != std::string_view::npos ||
           name.find(".mlp.experts.") != std::string_view::npos ||
           name.find(".experts.") != std::string_view::npos;
}

constexpr bool supports_cpu_miss_compute_format(weights::ExpertFormat fmt,
                                                weights::ExpertLayout layout) noexcept {
    return fmt == weights::ExpertFormat::mxfp4 && layout == weights::ExpertLayout::row_major;
}

inline bool is_lowbit_gguf_storage(weights::Storage st) noexcept {
    switch (st) {
        case weights::Storage::q2_0:
        case weights::Storage::q2_k:
        case weights::Storage::q3_k:
        case weights::Storage::q4_0:
        case weights::Storage::q4_1:
        case weights::Storage::q4_k:
        case weights::Storage::q5_0:
        case weights::Storage::q5_1:
        case weights::Storage::q5_k:
        case weights::Storage::q6_k:
        case weights::Storage::iq1_s:
        case weights::Storage::iq1_m:
        case weights::Storage::iq2_xxs:
        case weights::Storage::iq2_xs:
        case weights::Storage::iq2_s:
        case weights::Storage::iq3_xxs:
        case weights::Storage::iq3_s:
        case weights::Storage::iq4_xs:
        case weights::Storage::iq4_nl:
            return true;
        default:
            return false;
    }
}

inline bool is_excluded_fp8_repack_tensor(std::string_view name) noexcept {
    return is_embed_tensor_name(name) || is_head_tensor_name(name) ||
           name.find("ffn_gate_inp") != std::string_view::npos ||
           name.find(".mlp.gate.") != std::string_view::npos ||
           name.find("shared_expert_gate") != std::string_view::npos ||
           name.starts_with("output_hc_") ||
           name.find("hyper_connection_mixer") != std::string_view::npos;
}

inline std::size_t probe_external_drafter_bytes(const std::filesystem::path& drafter_path,
                                                const gpu::Profile& profile) noexcept {
    if (drafter_path.empty()) return 0;
    std::error_code ec;
    if (!std::filesystem::exists(drafter_path, ec) || ec) return 0;
    const weights::DenseFormat draft_fmt =
        profile.precision.dense == weights::DenseFormat::bf16 ? weights::DenseFormat::bf16
                                                              : weights::DenseFormat::int8;
    try {
        const checkpoint::Bundle bundle(drafter_path);
        std::size_t total = 0;
        for (const std::string_view name : bundle.names()) {
            if (is_embed_tensor_name(name) || is_head_tensor_name(name)) continue;
            if (const checkpoint::TensorInfo* ti = bundle.find(name); ti != nullptr) {
                total += storage_tensor_bytes(*ti, draft_fmt);
            }
        }
        if (!bundle.names().empty()) return total;
    } catch (...) {
    }
    if (std::filesystem::is_regular_file(drafter_path, ec) && !ec) {
        return static_cast<std::size_t>(std::filesystem::file_size(drafter_path, ec));
    }
    if (std::filesystem::is_directory(drafter_path, ec) && !ec) {
        std::size_t total = 0;
        for (const auto& entry : std::filesystem::directory_iterator(drafter_path, ec)) {
            if (ec) break;
            if (entry.is_regular_file(ec) && !ec) {
                const std::string ext = entry.path().extension().string();
                if (ext == ".safetensors" || ext == ".gguf") {
                    total += static_cast<std::size_t>(entry.file_size(ec));
                }
            }
        }
        return total;
    }
    return 0;
}

inline std::size_t estimate_pruned_unembed_bytes(int vocab_rows, int hidden,
                                                 weights::Storage head_storage,
                                                 weights::DenseFormat dense_fmt,
                                                 bool use_pruned_unembed) noexcept {
    if (!use_pruned_unembed || vocab_rows <= 0 ||
        !kernels::head::pruned::is_supported_cols(hidden)) {
        return 0;
    }
    if (head_storage == weights::Storage::i16) return 0;
    weights::DenseFormat eff_fmt = dense_fmt;
    if (weights::is_float_storage(head_storage)) {
        if (!kernels::head::pruned::supports_format(eff_fmt)) {
            eff_fmt = weights::DenseFormat::bf16;
        }
    } else {
        const auto mapped = model::storage_to_dense(head_storage);
        if (!mapped.has_value()) return 0;
        eff_fmt = *mapped;
    }
    if (!kernels::head::pruned::supports_format(eff_fmt)) return 0;
    return kernels::head::pruned::reserve_bytes(vocab_rows, hidden);
}

inline gpu::ModelFootprint probe_standard_footprint(
    const std::filesystem::path& model_path, const ModelConfig& cfg,
    const gpu::Profile& profile,
    std::span<const std::pair<std::filesystem::path, float>> loras,
    const std::optional<std::filesystem::path>& vision_path = std::nullopt,
    const std::optional<std::filesystem::path>& ple_path = std::nullopt,
    const std::optional<std::filesystem::path>& drafter_path = std::nullopt,
    bool has_drafter = false, bool use_pruned_unembed = true) {
    gpu::ModelFootprint fp{};
    if (cfg.is_mla()) {
        fill_mla_kv_footprints(cfg, fp, kv::Format::fp8, true);
    } else {
        fill_gqa_kv_footprints(cfg, fp, kv::Format::fp8, true);
    }
    fp.lora_bytes = sum_lora_bytes(loras);

    const std::size_t hidden = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t vocab = static_cast<std::size_t>(std::max(1, cfg.vocab_size));
    const std::size_t prefill_chunk =
        static_cast<std::size_t>(std::max(1, profile.prefill_chunk_tokens));
    fp.decode_scratch_bytes = std::max<std::size_t>(std::size_t{64} << 20, hidden * 16384u);
    fp.prefill_peak_bytes =
        std::max<std::size_t>(std::size_t{128} << 20, prefill_chunk * hidden * 32u);
    fp.graph_overhead_bytes = std::size_t{32} << 20;
    fp.vmm_plane_overhead_per_layer_bytes = std::size_t{4} << 20;
    fp.bytes_per_slot_state = std::size_t{16} << 20;

    std::vector<std::filesystem::path> extras;
    const bool has_ple_override = ple_path.has_value() && !ple_path->empty();
    if (has_ple_override) extras.push_back(*ple_path);

    if (model_path.empty()) {
        fp.embed_bytes = vocab * hidden * sizeof(uint16_t);
        fp.lm_head_bytes = vocab * hidden * sizeof(uint16_t);
        fp.pruned_unembed_bytes = estimate_pruned_unembed_bytes(
            cfg.vocab_size, cfg.hidden, weights::Storage::bf16, profile.precision.dense,
            use_pruned_unembed);
        if (has_drafter && drafter_path.has_value() && !drafter_path->empty()) {
            fp.drafter_bytes = probe_external_drafter_bytes(*drafter_path, profile);
        }
        return fp;
    }

    checkpoint::Bundle bundle(model_path, extras,
                              checkpoint::BundleOptions{.allow_override = has_ple_override});
    bool has_separate_head = false;
    bool has_embed = false;
    std::optional<weights::Storage> head_storage;
    std::optional<weights::Storage> embed_storage;
    std::size_t embed_raw = 0;
    std::size_t embedded_drafter_bytes = 0;
    std::vector<std::size_t> layer_expert_total(
        static_cast<std::size_t>(std::max(0, cfg.num_layers)), 0);
    bool has_moe_weight_tensor = false;
    bool all_moe_mxfp4_row_major = true;

    for (const std::string_view name : bundle.names()) {
        const checkpoint::TensorInfo* ti = bundle.find(name);
        if (ti == nullptr) continue;
        if (name.find("per_layer_token_embd") != std::string_view::npos ||
            name.find(".ple_embedding.") != std::string_view::npos) {
            fp.aux_mmap_bytes += ti->bytes;
            continue;
        }
        if (is_vision_tensor_name(name)) {
            fp.vision_bytes += math::align_up(ti->bytes, std::size_t{256});
            continue;
        }
        if (is_drafter_tensor_name(name) || is_embedded_mtp_layer_tensor(name, cfg.num_layers)) {
            embedded_drafter_bytes += math::align_up(ti->bytes, std::size_t{256});
            continue;
        }
        if (is_embed_tensor_name(name)) {
            has_embed = true;
            if (!embed_storage.has_value()) embed_storage = ti->storage;
            embed_raw += math::align_up(ti->bytes, std::size_t{256});
            continue;
        }
        if (is_head_tensor_name(name)) {
            has_separate_head = true;
            if (!head_storage.has_value()) head_storage = ti->storage;
            fp.lm_head_bytes += math::align_up(ti->bytes, std::size_t{256});
            continue;
        }
        if (cfg.experts > 0 && is_moe_expert_tensor_name(name)) {
            const int l = parse_layer_index(name);
            if (l >= 0 && static_cast<std::size_t>(l) < layer_expert_total.size()) {
                layer_expert_total[static_cast<std::size_t>(l)] +=
                    math::align_up(ti->bytes, std::size_t{256});
                if (!name.ends_with(".bias") && !name.ends_with("_bias")) {
                    has_moe_weight_tensor = true;
                    const auto fmt = model::storage_to_expert(ti->storage);
                    if (!fmt.has_value() ||
                        !supports_cpu_miss_compute_format(*fmt, weights::ExpertLayout::row_major)) {
                        all_moe_mxfp4_row_major = false;
                    }
                }
                continue;
            }
        }
        fp.static_dense_bytes += storage_tensor_bytes(*ti, profile.precision.dense);
        if (bundle.gguf() != nullptr && ti->shape.size() == 2 &&
            !is_excluded_fp8_repack_tensor(name)) {
            const bool is_float = ti->storage == weights::Storage::bf16 ||
                                  ti->storage == weights::Storage::f16 ||
                                  ti->storage == weights::Storage::f32;
            const std::size_t cols =
                ti->shape[0] > 0 ? static_cast<std::size_t>(ti->shape[0]) : 0u;
            const std::size_t rows =
                ti->shape[1] > 0 ? static_cast<std::size_t>(ti->shape[1]) : 0u;
            if (!is_float && weights::can_repack_dense_to_fp8(ti->storage) && rows >= 32 &&
                cols >= 16 && (cols % 16) == 0) {
                fp.has_gguf_quant_dense = true;
                if (is_lowbit_gguf_storage(ti->storage)) {
                    fp.has_lowbit_gguf_dense = true;
                    const std::size_t fp8_bytes =
                        math::align_up(rows * cols, std::size_t{256}) +
                        math::align_up(rows * sizeof(float), std::size_t{256});
                    const std::size_t orig_bytes = math::align_up(ti->bytes, std::size_t{256});
                    if (fp8_bytes > orig_bytes) {
                        fp.dense_fp8_repack_delta_bytes += (fp8_bytes - orig_bytes);
                    }
                }
            }
        }
    }

    if (has_separate_head) {
        fp.embed_bytes = embed_raw;
    } else if (has_embed) {
        fp.embed_bytes = 0;
        fp.lm_head_bytes = embed_raw;
    }
    const std::optional<weights::Storage> eff_head_storage =
        has_separate_head ? head_storage : embed_storage;
    if (eff_head_storage.has_value()) {
        fp.pruned_unembed_bytes = estimate_pruned_unembed_bytes(
            cfg.vocab_size, cfg.hidden, *eff_head_storage, profile.precision.dense,
            use_pruned_unembed);
    }

    if (vision_path.has_value() && !vision_path->empty() && fp.vision_bytes == 0) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(*vision_path, ec) && !ec) {
            fp.vision_bytes = static_cast<std::size_t>(std::filesystem::file_size(*vision_path, ec));
        }
    }
    if (fp.vision_bytes > 0) {
        fp.vision_dynamic_peak_bytes = fp.vision_bytes + (std::size_t{128} << 20);
    }
    if (has_drafter) {
        const std::size_t ext_drafter =
            (drafter_path.has_value() && !drafter_path->empty())
                ? probe_external_drafter_bytes(*drafter_path, profile)
                : std::size_t{0};
        if (ext_drafter > 0) {
            fp.drafter_bytes = ext_drafter;
        } else if (profile.drafter != draft::Kind::none &&
                   profile.drafter != draft::Kind::suffix &&
                   profile.drafter != draft::Kind::dflash2) {
            fp.drafter_bytes = embedded_drafter_bytes;
        }
    }

    if (cfg.experts > 0) {
        for (int l = 0; l < cfg.num_layers; ++l) {
            const std::size_t layer_bytes = layer_expert_total[static_cast<std::size_t>(l)];
            if (layer_bytes == 0) continue;
            const std::size_t slab =
                math::ceil_div(layer_bytes, static_cast<std::size_t>(cfg.experts));
            fp.moe_layers.push_back(gpu::LayerExpertFootprint{
                .layer = l,
                .experts = cfg.experts,
                .top_k = cfg.top_k,
                .expert_slab_bytes = slab,
                .size_class_id = 0,
            });
        }
        fp.supports_cpu_miss_compute =
            has_moe_weight_tensor && all_moe_mxfp4_row_major && !fp.moe_layers.empty();
    }
    return fp;
}

}  // namespace seppia::models
