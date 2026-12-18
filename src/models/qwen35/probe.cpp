#include "models/qwen35/probe.h"

#include "models/common/footprint_helpers.h"
#include "models/common/probe_helpers.h"
#include "models/qwen35/arch.h"
#include "models/qwen35/prompt.h"

#include <cstdint>

namespace seppia::models::qwen35 {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch == "qwen35" ||
           lower_arch.find("qwen3_5_moe") != std::string_view::npos ||
           lower_arch.find("qwen3_5moe") != std::string_view::npos ||
           lower_arch.find("qwen35moe") != std::string_view::npos ||
           lower_arch.find("qwen35_moe") != std::string_view::npos ||
           lower_arch.find("qwen3.5_moe") != std::string_view::npos ||
           lower_arch.find("qwen3_6_moe") != std::string_view::npos ||
           lower_arch.find("qwen3_6moe") != std::string_view::npos ||
           lower_arch.find("qwen36moe") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::qwen35_35b_a3b(); }

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    cfg.shared_inter_size =
        json_int(text, "shared_expert_intermediate_size", cfg.shared_inter_size);
    cfg.full_attn_interval = json_int(text, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = json_int(text, "linear_num_key_heads", cfg.gdn_k_heads);
    cfg.gdn_v_heads = json_int(text, "linear_num_value_heads", cfg.gdn_v_heads);
    cfg.gdn_head_dim = json_int(text, "linear_key_head_dim", cfg.gdn_head_dim);
    cfg.gdn_conv_k = json_int(text, "linear_conv_kernel_dim", cfg.gdn_conv_k);
    cfg.hc_count = 1;
    cfg.hc_lowrank = 0;
    cfg.ple_layer_idx = -1;
    cfg.indexer_q_heads = 0;
    cfg.indexer_kv_heads = 0;
    cfg.indexer_head_dim = 0;
    cfg.indexer_budget = 0;
    cfg.indexer_compress_ratio = 0;

    if (auto it = text.find("eos_token_id"); it != text.end()) {
        if (it->is_number_integer()) {
            cfg.ple_eos_token_id = it->get<int>();
        } else if (it->is_array() && !it->empty() && (*it)[0].is_number_integer()) {
            cfg.ple_eos_token_id = (*it)[0].get<int>();
        }
    }
    cfg.ple_image_token_id =
        json_int(root, "image_token_id", json_int(text, "image_token_id", cfg.ple_image_token_id));

    const int mtp_layers =
        json_int(text, "mtp_num_hidden_layers",
                 json_int(text, "num_nextn_predict_layers", cfg.num_nextn_predict_layers));
    cfg.num_nextn_predict_layers = mtp_layers;
    if (mtp_layers > 0 || (text.contains("mtp") && text["mtp"].is_object())) {
        cfg.has_mtp = true;
    } else if (text.contains("mtp_num_hidden_layers") && mtp_layers == 0) {
        cfg.has_mtp = false;
    }
    finalize_standard_transformer(&view, cfg);
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", 0);
    if (nextn > 0) {
        if (cfg.num_layers > nextn) cfg.num_layers -= nextn;
        cfg.num_nextn_predict_layers = nextn;
        cfg.has_mtp = true;
    } else {
        cfg.num_nextn_predict_layers = 0;
        cfg.has_mtp = false;
    }
    cfg.shared_inter_size =
        gguf_int(file, pfx, "expert_shared_feed_forward_length", cfg.shared_inter_size);
    cfg.full_attn_interval = gguf_int(file, pfx, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = gguf_int(file, pfx, "ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_v_heads = gguf_int(file, pfx, "ssm.time_step_rank", cfg.gdn_v_heads);
    cfg.gdn_head_dim = gguf_int(file, pfx, "ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_conv_k = gguf_int(file, pfx, "ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.hc_count = 1;
    cfg.hc_lowrank = 0;
    cfg.ple_layer_idx = -1;
    cfg.indexer_q_heads = 0;
    cfg.indexer_kv_heads = 0;
    cfg.indexer_head_dim = 0;
    cfg.indexer_budget = 0;
    cfg.indexer_compress_ratio = 0;
    finalize_standard_transformer(nullptr, cfg);
}

gpu::ModelFootprint probe_footprint(const FootprintProbeInput& in) {
    const ModelConfig cfg = in.config.hidden > 0 ? in.config : default_config();
    gpu::ModelFootprint fp = probe_standard_footprint(
        in.model_path, cfg, in.profile, in.loras, in.vision_path, std::nullopt, in.drafter_path,
        in.has_drafter, in.use_pruned_unembed);
    fp.default_kv_format = kv::Format::int8;
    fp.prefer_default_kv_format = true;
    const std::size_t full_layers = static_cast<std::size_t>(full_layer_count(cfg));
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = kv::Format::int8;
        if (!supports_kv_format(fmt)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = kernels::attn::k_kv_page_tokens;
        const std::size_t page_bytes = full_layers * layer_kv_bytes(fmt, page_tokens, cfg).total();
        fp.kv_by_format[i] = gpu::KvFormatFootprint{
            .page_tokens = page_tokens,
            .bytes_per_page = page_bytes,
            .fixed_bytes = kv::fixed_bytes(fmt, cfg),
        };
    }
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = math::align_up(gdn_state_bytes(cfg), std::size_t{1} << 20);
    return fp;
}

}  // namespace

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::qwen35,
        .name = "qwen35",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_footprint,
    };
    return k_family;
}

}  // namespace seppia::models::qwen35
