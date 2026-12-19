#include "models/qwen4/probe.h"

#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/prompt.h"

#include <cstdint>

namespace seppia::models::qwen4 {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("qwen4") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::qwen4_35b_a3b(); }

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    cfg.shared_inter_size = json_int(text, "shared_expert_intermediate_size", cfg.shared_inter_size);
    cfg.hc_count = json_int(text, "hc_count", cfg.hc_count);
    cfg.hc_lowrank = json_int(text, "hc_lowrank", cfg.hc_lowrank);
    cfg.full_attn_interval = json_int(text, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = json_int(text, "linear_num_key_heads", cfg.gdn_k_heads);
    cfg.gdn_v_heads = json_int(text, "linear_num_value_heads", cfg.gdn_v_heads);
    cfg.gdn_head_dim = json_int(text, "linear_key_head_dim", cfg.gdn_head_dim);
    cfg.gdn_conv_k = json_int(text, "linear_conv_kernel_dim", cfg.gdn_conv_k);
    cfg.indexer_q_heads = json_int(text, "indexer_n_heads", cfg.indexer_q_heads);
    cfg.indexer_kv_heads = json_int(text, "indexer_kv_heads", cfg.indexer_kv_heads);
    cfg.indexer_head_dim = json_int(text, "indexer_head_dim", cfg.indexer_head_dim);
    cfg.indexer_budget = json_int(text, "indexer_budget", cfg.indexer_budget);
    cfg.indexer_compress_ratio = json_int(text, "indexer_compress_ratio", cfg.indexer_compress_ratio);
    cfg.ple_embed_dim = json_int(text, "ple_embed_dim", cfg.ple_embed_dim);
    cfg.ple_ngram_size = json_int(text, "ngram_size", cfg.ple_ngram_size);
    cfg.ple_heads_per_ngram = json_int(text, "heads_per_ngram", cfg.ple_heads_per_ngram);
    cfg.ple_conv_k = json_int(text, "ple_conv_kernel_size", cfg.ple_conv_k);
    cfg.ple_vocab_base = json_int(text, "ngram_vocab_size_base", cfg.ple_vocab_base);
    cfg.ple_vocab_divisor = json_int(text, "make_ngram_vocab_size_divisible_by", cfg.ple_vocab_divisor);
    if (auto it = text.find("ple_layer_ids"); it != text.end() && it->is_array()) {
        cfg.ple_layer_idx = (!it->empty() && (*it)[0].is_number_integer()) ? ((*it)[0].get<int>() - 1) : -1;
    }
    if (auto it = text.find("eos_token_id"); it != text.end()) {
        if (it->is_number_integer()) {
            cfg.ple_eos_token_id = it->get<int>();
        } else if (it->is_array() && !it->empty() && (*it)[0].is_number_integer()) {
            cfg.ple_eos_token_id = (*it)[0].get<int>();
        }
    }
    cfg.ple_image_token_id =
        json_int(root, "image_token_id", json_int(text, "image_token_id", cfg.ple_image_token_id));
    if (text.contains("mtp") && text["mtp"].is_object()) cfg.has_mtp = true;
    finalize_standard_transformer(&view, cfg);
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", 0);
    if (nextn > 0 && cfg.num_layers > nextn) cfg.num_layers -= nextn;

    cfg.shared_inter_size = gguf_int(file, pfx, "expert_shared_feed_forward_length", cfg.shared_inter_size);
    cfg.hc_count = gguf_int(file, pfx, "hyper_connection.count", cfg.hc_count);
    cfg.hc_lowrank = gguf_int(file, pfx, "hyper_connection.low_rank", cfg.hc_lowrank);
    cfg.full_attn_interval = gguf_int(file, pfx, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = gguf_int(file, pfx, "ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_v_heads = gguf_int(file, pfx, "ssm.time_step_rank", cfg.gdn_v_heads);
    cfg.gdn_head_dim = gguf_int(file, pfx, "ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_conv_k = gguf_int(file, pfx, "ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.indexer_q_heads = gguf_int(file, pfx, "attention.indexer.head_count", cfg.indexer_q_heads);
    cfg.indexer_head_dim = gguf_int(file, pfx, "attention.indexer.key_length", cfg.indexer_head_dim);
    cfg.indexer_budget = gguf_int(file, pfx, "attention.indexer.top_k", cfg.indexer_budget);
    for (uint64_t r : gguf_u64_arr(file, pfx, "attention.compress_ratios")) {
        if (r > 0) {
            cfg.indexer_compress_ratio = static_cast<int>(r);
            break;
        }
    }
    const auto ple_layers = gguf_u64_arr(file, pfx, "ple.layers");
    if (!ple_layers.empty()) {
        cfg.ple_layer_idx = static_cast<int>(ple_layers[0]);
        cfg.ple_ngram_size = gguf_int(file, pfx, "ple.ngram_size", cfg.ple_ngram_size);
        cfg.ple_heads_per_ngram = gguf_int(file, pfx, "ple.heads_per_ngram", cfg.ple_heads_per_ngram);
        cfg.ple_conv_k = gguf_int(file, pfx, "ple.conv_kernel", cfg.ple_conv_k);
        cfg.ple_eos_token_id = gguf_int(file, pfx, "ple.eos_token_id", cfg.ple_eos_token_id);
        cfg.ple_image_token_id = gguf_int(file, pfx, "ple.image_token_id", cfg.ple_image_token_id);
        const int head_dim_ple = gguf_int(file, pfx, "embedding_length_per_layer_input", 0);
        const int n_heads_ple = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        if (head_dim_ple > 0 && n_heads_ple > 0) cfg.ple_embed_dim = head_dim_ple * n_heads_ple;
    } else {
        cfg.ple_layer_idx = -1;
    }
    finalize_standard_transformer(nullptr, cfg);
}

gpu::ModelFootprint probe_qwen4_footprint(const FootprintProbeInput& in) {
    const ModelConfig cfg = in.config.hidden > 0 ? in.config : default_config();
    gpu::ModelFootprint fp =
        probe_standard_footprint(in.model_path, cfg, in.profile, in.loras, in.vision_path,
                                 in.ple_path, in.drafter_path, in.has_drafter,
                                 in.use_pruned_unembed);
    fp.supports_nvme_experts = false;
    bool is_safetensors = false;
    if (!in.model_path.empty()) {
        try {
            is_safetensors = checkpoint::Bundle(in.model_path).gguf() == nullptr;
        } catch (...) {
        }
    }
    const weights::DenseFormat dense_fmt = in.profile.precision.dense;
    if (is_safetensors &&
        (dense_fmt == weights::DenseFormat::fp8 || dense_fmt == weights::DenseFormat::mxfp8 ||
         dense_fmt == weights::DenseFormat::int8 || dense_fmt == weights::DenseFormat::int4)) {
        const int hidden = cfg.hidden > 0 ? cfg.hidden : k_hidden;
        const int idx_qh = cfg.indexer_q_heads > 0 ? cfg.indexer_q_heads : k_idx_q_heads;
        const int idx_kvh = cfg.indexer_kv_heads > 0 ? cfg.indexer_kv_heads : k_idx_kv_heads;
        const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
        const std::size_t idx_elems =
            static_cast<std::size_t>(num_full_layers(cfg)) *
            static_cast<std::size_t>((idx_qh + idx_kvh) * idx_hd) *
            static_cast<std::size_t>(hidden);
        std::size_t ple_elems = 0;
        if (cfg.ple_layer_idx >= 0) {
            const int hc = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
            const int ple_dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
            ple_elems = static_cast<std::size_t>(hc * hidden + hidden) *
                        static_cast<std::size_t>(ple_dim);
        }
        const std::size_t bf16_bytes = (idx_elems + ple_elems) * sizeof(uint16_t);
        fp.static_dense_bytes +=
            (dense_fmt == weights::DenseFormat::int4) ? (bf16_bytes * 3u / 4u) : (bf16_bytes / 2u);
    }
    fp.default_kv_format = kv::Format::int8;
    fp.prefer_default_kv_format = true;
    const std::size_t full_layers = static_cast<std::size_t>(num_full_layers(cfg));
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = kv::Format::int8;
        if (!is_supported_kv_format(fmt)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = kernels::attn::k_kv_page_tokens;
        const std::size_t page_bytes =
            full_layers * single_layer_kv_bytes(fmt, page_tokens, cfg).sum();
        fp.kv_by_format[i] = gpu::KvFormatFootprint{
            .page_tokens = page_tokens,
            .bytes_per_page = page_bytes,
            .fixed_bytes = kv::fixed_bytes(fmt, cfg),
        };
    }
    const std::size_t gdn_b =
        static_cast<std::size_t>(num_gdn_layers(cfg)) *
        (2u * math::align_up(gdn_conv_layer_elems(cfg), std::size_t{64}) +
         math::align_up(gdn_rec_layer_elems(cfg), std::size_t{64})) *
        sizeof(float);
    const std::size_t ple_b =
        cfg.ple_layer_idx >= 0
            ? math::align_up(ple_conv_state_bytes(cfg) / sizeof(float), std::size_t{64}) *
                  sizeof(float)
            : std::size_t{0};
    const kv::Format probe_kv_fmt = is_supported_kv_format(in.profile.precision.kv)
                                        ? in.profile.precision.kv
                                        : fp.default_kv_format;
    const std::size_t seal_b =
        kv::is_sealed(probe_kv_fmt)
            ? full_layers * 2u *
                  (math::align_up(kv::seal_sink_visit_bytes(cfg), std::size_t{256}) +
                   math::align_up(kv::seal_win_visit_bytes(cfg), std::size_t{256}))
            : std::size_t{0};
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        full_layers *
        math::align_up(static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd),
                       std::size_t{64}) *
        sizeof(float);
    const std::size_t ckpt_bytes = gdn_b + ple_b + seal_b + tail_b;
    fp.has_slot_checkpoints = (num_gdn_layers(cfg) > 0 || cfg.ple_layer_idx >= 0);
    fp.bytes_per_checkpoint = fp.has_slot_checkpoints ? ckpt_bytes : std::size_t{0};
    fp.bytes_per_slot_state = std::max(fp.bytes_per_slot_state, ckpt_bytes);
    return fp;
}

}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::qwen4,
        .name = "qwen4",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_qwen4_footprint,
    };
    return k_family;
}

}
