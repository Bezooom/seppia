#include "models/inkling2/names.h"

#include <array>
#include <charconv>
#include <stdexcept>
#include <utility>

namespace seppia::model {
namespace {

using seppia::models::inkling2::is_full_layer;
using seppia::models::inkling2::is_loop_layer;

struct GlobalEntry {
    TensorRole role;
    std::string_view canonical;
    std::string_view safetensors;
    std::string_view gguf;
};

struct LayerEntry {
    TensorRole role;
    std::string_view canonical_suffix;
    std::string_view safetensors_suffix;
    std::string_view gguf_suffix;
};

inline constexpr auto k_global_entries = seppia_to_array<GlobalEntry>({
    {TensorRole::embed, "embed", "model.llm.embed.weight", "token_embd.weight"},
    {TensorRole::embed_norm, "embed_norm", "model.llm.embed_norm.weight", "token_embd_norm.weight"},
    {TensorRole::final_query, "final_query", "model.llm.attn_res.output_query",
     "output_res_query.weight"},
    {TensorRole::final_norm, "final_norm", "model.llm.norm.weight", "output_norm.weight"},
    {TensorRole::unembed, "unembed", "model.llm.unembed.weight", "output.weight"},
    {TensorRole::loop_cross_pass_queries, "loop.cross_pass_queries",
     "model.llm.middle_cycle_cross_pass_queries", {}},
    {TensorRole::loop_cross_pass_kv_queries, "loop.cross_pass_kv_queries",
     "model.llm.middle_cycle_cross_pass_kv_queries", {}},
});

inline constexpr auto k_layer_entries = seppia_to_array<LayerEntry>({
    {TensorRole::attn_norm, "attn_norm", "attn_norm.weight", "attn_norm.weight"},
    {TensorRole::q_input_norm, "q_input_norm", "q_input_norm.weight", "attn_q_inp_norm.weight"},
    {TensorRole::k_input_norm, "k_input_norm", "k_input_norm.weight", "attn_k_inp_norm.weight"},
    {TensorRole::v_input_norm, "v_input_norm", "v_input_norm.weight", "attn_v_inp_norm.weight"},
    {TensorRole::mlp_norm, "mlp_norm", "mlp_norm.weight", "ffn_norm.weight"},

    {TensorRole::attn_wproj, "attn.wproj", {}, "attn_qkv.weight"},
    {TensorRole::attn_wq, "attn.wq", "attn.wq_du.weight", "attn_q.weight"},
    {TensorRole::attn_wgate, "attn.wgate", "attn.gate_attn.weight", "attn_gate.weight"},
    {TensorRole::attn_wr, "attn.wr", "attn.wr_du.weight", "attn_rel.weight"},
    {TensorRole::attn_wsink, "attn.wsink", "attn.attn_sink_proj.weight", "attn_sink_proj.weight"},
    {TensorRole::attn_wk, "attn.wk", "attn.wk_dv.weight", "attn_k.weight"},
    {TensorRole::attn_wv, "attn.wv", "attn.wv_dv.weight", "attn_v.weight"},
    {TensorRole::attn_wk_dyn, "attn.wk_dyn", "attn.k_sconv.weight_proj", "attn_k_conv_proj.weight"},
    {TensorRole::attn_wv_dyn, "attn.wv_dyn", "attn.v_sconv.weight_proj", "attn_v_conv_proj.weight"},
    {TensorRole::attn_wo, "attn.wo", "attn.wo_ud.weight", "attn_output.weight"},

    {TensorRole::attn_q_scale, "attn.q_scale", "attn.q_l2_clip.scale", "attn_q_clip.weight"},
    {TensorRole::attn_r_scale, "attn.r_scale", "attn.rel_l2_clip.scale", "attn_rel_clip.weight"},
    {TensorRole::attn_rel_proj, "attn.rel_proj", "attn.rel_logits_proj.proj",
     "attn_rel_bias.weight"},
    {TensorRole::attn_k_sconv_static, "attn.k_sconv_static", "attn.k_sconv.static_w",
     "attn_k_conv.weight"},
    {TensorRole::attn_v_sconv_static, "attn.v_sconv_static", "attn.v_sconv.static_w",
     "attn_v_conv.weight"},
    {TensorRole::attn_k_sconv_weight, "attn.k_sconv_weight", "attn.k_sconv.weight",
     "attn_k_conv.weight"},
    {TensorRole::attn_v_sconv_weight, "attn.v_sconv_weight", "attn.v_sconv.weight",
     "attn_v_conv.weight"},
    {TensorRole::attn_sconv_weight, "attn_sconv", "attn_sconv.weight", "attn_post_conv.weight"},
    {TensorRole::mlp_sconv_weight, "mlp_sconv", "mlp_sconv.weight", "ffn_post_conv.weight"},

    {TensorRole::router_weight, "mlp.router.weight", "mlp.gate.weight", "ffn_gate_inp.weight"},
    {TensorRole::router_bias, "mlp.router.bias", "mlp.gate.bias", "exp_probs_b.bias"},
    {TensorRole::attn_res_query, "attn_res_query", {}, "attn_res_query.weight"},
    {TensorRole::mlp_res_query, "mlp_res_query", {}, "ffn_res_query.weight"},

    {TensorRole::loop_msg_query, "loop.msg_query", {}, "loop_msg_query.weight"},
    {TensorRole::loop_attn_down, "loop.attn.down", "controllers.attn.down_weight",
     "loop_q_ctrl_down.weight"},
    {TensorRole::loop_attn_forget, "loop.attn.forget", "controllers.attn.forget_weight",
     "loop_q_ctrl_forget.weight"},
    {TensorRole::loop_attn_gain, "loop.attn.gain", "controllers.attn.gain_weight",
     "loop_q_ctrl_gain.weight"},
    {TensorRole::loop_k_down, "loop.k.down", "controllers.k.down_weight",
     "loop_k_ctrl_down.weight"},
    {TensorRole::loop_k_forget, "loop.k.forget", "controllers.k.forget_weight",
     "loop_k_ctrl_forget.weight"},
    {TensorRole::loop_k_gain, "loop.k.gain", "controllers.k.gain_weight",
     "loop_k_ctrl_gain.weight"},
    {TensorRole::loop_v_down, "loop.v.down", "controllers.v.down_weight",
     "loop_v_ctrl_down.weight"},
    {TensorRole::loop_v_forget, "loop.v.forget", "controllers.v.forget_weight",
     "loop_v_ctrl_forget.weight"},
    {TensorRole::loop_v_gain, "loop.v.gain", "controllers.v.gain_weight",
     "loop_v_ctrl_gain.weight"},
    {TensorRole::loop_mlp_down, "loop.mlp.down", "controllers.mlp.down_weight",
     "loop_ffn_ctrl_down.weight"},
    {TensorRole::loop_mlp_forget, "loop.mlp.forget", "controllers.mlp.forget_weight",
     "loop_ffn_ctrl_forget.weight"},
    {TensorRole::loop_mlp_gain, "loop.mlp.gain", "controllers.mlp.gain_weight",
     "loop_ffn_ctrl_gain.weight"},

    {TensorRole::experts_w13, "mlp.experts.w13", "mlp.experts.w13_weight",
     "ffn_gate_up_exps.weight"},
    {TensorRole::experts_w13_scale, "mlp.experts.w13_scale", "mlp.experts.w13_weight_scale", {}},
    {TensorRole::experts_w13_amax, "mlp.experts.w13_amax", "mlp.experts.w13_weight_amax", {}},
    {TensorRole::experts_w13_outer_scale_denom, "mlp.experts.w13_outer_scale_denom",
     "mlp.experts.w13_weight_outer_scale_denominator", {}},
    {TensorRole::experts_w13_factor, "mlp.experts.w13_factor", {}, "ffn_gate_up_exps.scale"},
    {TensorRole::experts_w2, "mlp.experts.w2", "mlp.experts.w2_weight", "ffn_down_exps.weight"},
    {TensorRole::experts_w2_scale, "mlp.experts.w2_scale", "mlp.experts.w2_weight_scale", {}},
    {TensorRole::experts_w2_amax, "mlp.experts.w2_amax", "mlp.experts.w2_weight_amax", {}},
    {TensorRole::experts_w2_outer_scale_denom, "mlp.experts.w2_outer_scale_denom",
     "mlp.experts.w2_weight_outer_scale_denominator", {}},
    {TensorRole::experts_w2_factor, "mlp.experts.w2_factor", {}, "ffn_down_exps.scale"},
});

bool is_loop_only_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::loop_msg_query:
        case TensorRole::loop_attn_down:
        case TensorRole::loop_attn_forget:
        case TensorRole::loop_attn_gain:
        case TensorRole::loop_k_down:
        case TensorRole::loop_k_forget:
        case TensorRole::loop_k_gain:
        case TensorRole::loop_v_down:
        case TensorRole::loop_v_forget:
        case TensorRole::loop_v_gain:
        case TensorRole::loop_mlp_down:
        case TensorRole::loop_mlp_forget:
        case TensorRole::loop_mlp_gain:
            return true;
        default:
            return false;
    }
}

bool is_full_only_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::q_input_norm:
        case TensorRole::k_input_norm:
        case TensorRole::v_input_norm:
        case TensorRole::attn_wk_dyn:
        case TensorRole::attn_wv_dyn:
        case TensorRole::attn_k_sconv_static:
        case TensorRole::attn_v_sconv_static:
            return true;
        default:
            return false;
    }
}

bool is_sliding_only_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::attn_norm:
        case TensorRole::attn_k_sconv_weight:
        case TensorRole::attn_v_sconv_weight:
            return true;
        default:
            return false;
    }
}

bool is_valid_key(TensorRole role, int layer) noexcept {
    if (!is_layer_role(role)) return layer == -1;
    if (layer < 0 || layer >= seppia::models::inkling2::k_layers) return false;
    if (role == TensorRole::attn_res_query && layer == 0) return false;
    if (is_loop_only_role(role) && !is_loop_layer(layer)) return false;
    if (is_full_only_role(role) && !is_full_layer(layer)) return false;
    if (is_sliding_only_role(role) && is_full_layer(layer)) return false;
    return true;
}

void require_valid_key(TensorRole role, int layer) {
    if (!is_valid_key(role, layer)) {
        throw std::invalid_argument("name_map: invalid layer " + std::to_string(layer) + " for role");
    }
}

const GlobalEntry& find_global(TensorRole role) {
    for (const auto& entry : k_global_entries) {
        if (entry.role == role) return entry;
    }
    throw std::invalid_argument("name_map: unknown global role");
}

const LayerEntry& find_layer(TensorRole role) {
    for (const auto& entry : k_layer_entries) {
        if (entry.role == role) return entry;
    }
    throw std::invalid_argument("name_map: unknown layer role");
}

std::optional<int> parse_non_negative_int(std::string_view text) noexcept {
    if (text.empty()) return std::nullopt;
    int value = 0;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end || value < 0) return std::nullopt;
    return value;
}

std::optional<std::pair<int, std::string_view>> split_layer_prefix(
    std::string_view name, std::string_view prefix) noexcept {
    if (!name.starts_with(prefix)) return std::nullopt;
    const std::string_view rest = name.substr(prefix.size());
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) return std::nullopt;
    const std::optional<int> layer = parse_non_negative_int(rest.substr(0, dot));
    if (!layer || *layer >= seppia::models::inkling2::k_layers) return std::nullopt;
    return std::pair{*layer, rest.substr(dot + 1)};
}

std::optional<GptqPart> parse_gptq_part(std::string_view part) noexcept {
    if (part == "qweight") return GptqPart::qweight;
    if (part == "scales") return GptqPart::scales;
    if (part == "qzeros") return GptqPart::qzeros;
    return std::nullopt;
}

}  // namespace

void validate_gguf_arch(std::string_view arch) {
    if (arch == k_gguf_arch) return;
    if (arch == k_legacy_gguf_arch) {
        throw std::runtime_error(
            "legacy 'inkling2' GGUF architecture is unsupported; re-export with arch 'inkling2_loop'");
    }
    throw std::runtime_error("unsupported GGUF architecture '" + std::string(arch) +
                             "'; expected 'inkling2_loop'");
}

std::string canonical_name(TensorRole role, int layer) {
    require_valid_key(role, layer);
    if (!is_layer_role(role)) return std::string(find_global(role).canonical);
    return "layers." + std::to_string(layer) + "." + std::string(find_layer(role).canonical_suffix);
}

std::string safetensors_name(TensorRole role, int layer) {
    require_valid_key(role, layer);
    if (!is_layer_role(role)) return std::string(find_global(role).safetensors);
    if (role == TensorRole::attn_res_query) {
        return "model.llm.attn_res.attn_queries." + std::to_string(layer - 1);
    }
    if (role == TensorRole::mlp_res_query) {
        return "model.llm.attn_res.mlp_queries." + std::to_string(layer);
    }
    const std::string_view suffix = find_layer(role).safetensors_suffix;
    if (suffix.empty()) {
        throw std::invalid_argument("name_map: role has no Safetensors tensor name");
    }
    return "model.llm.layers." + std::to_string(layer) + "." + std::string(suffix);
}

std::string gguf_name(TensorRole role, int layer) {
    require_valid_key(role, layer);
    if (!is_layer_role(role)) {
        const std::string_view name = find_global(role).gguf;
        if (name.empty()) {
            throw std::invalid_argument("name_map: role has no GGUF tensor name");
        }
        return std::string(name);
    }
    const std::string_view suffix = find_layer(role).gguf_suffix;
    if (suffix.empty()) {
        throw std::invalid_argument("name_map: role has no GGUF tensor name");
    }
    return "blk." + std::to_string(layer) + "." + std::string(suffix);
}

std::string gguf_scale_name(std::string_view tensor_name) {
    if (tensor_name.empty()) {
        throw std::invalid_argument("name_map: empty GGUF tensor name for scale");
    }
    constexpr std::string_view k_weight_suffix = ".weight";
    if (tensor_name.size() > k_weight_suffix.size() && tensor_name.ends_with(k_weight_suffix)) {
        tensor_name.remove_suffix(k_weight_suffix.size());
    }
    return std::string(tensor_name) + ".scale";
}

GptqNames gptq_names(TensorRole role, int layer) {
    std::string base;
    if (role == TensorRole::unembed) {
        if (layer != -1) throw std::invalid_argument("name_map: unembed GPTQ role takes layer = -1");
        base = "unembed";
    } else if (role == TensorRole::attn_wproj || role == TensorRole::attn_wo) {
        require_valid_key(role, layer);
        base = "layers." + std::to_string(layer) +
               (role == TensorRole::attn_wproj ? ".attn.wproj" : ".attn.wo");
    } else {
        throw std::invalid_argument("name_map: role does not support GPTQ override");
    }
    return GptqNames{base + ".qweight", base + ".scales", base + ".qzeros"};
}

std::optional<TensorKey> parse_canonical(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (entry.canonical == name) return TensorKey{entry.role, -1};
    }
    const auto split = split_layer_prefix(name, "layers.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (entry.canonical_suffix == split->second && is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<TensorKey> parse_safetensors(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (entry.safetensors == name) return TensorKey{entry.role, -1};
    }
    constexpr std::string_view k_attn_res_prefix = "model.llm.attn_res.attn_queries.";
    if (name.starts_with(k_attn_res_prefix)) {
        const auto idx = parse_non_negative_int(name.substr(k_attn_res_prefix.size()));
        if (idx && *idx + 1 < seppia::models::inkling2::k_layers) {
            return TensorKey{TensorRole::attn_res_query, *idx + 1};
        }
        return std::nullopt;
    }
    constexpr std::string_view k_mlp_res_prefix = "model.llm.attn_res.mlp_queries.";
    if (name.starts_with(k_mlp_res_prefix)) {
        const auto idx = parse_non_negative_int(name.substr(k_mlp_res_prefix.size()));
        if (idx && *idx < seppia::models::inkling2::k_layers) {
            return TensorKey{TensorRole::mlp_res_query, *idx};
        }
        return std::nullopt;
    }
    const auto split = split_layer_prefix(name, "model.llm.layers.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (!entry.safetensors_suffix.empty() && entry.safetensors_suffix == split->second &&
            is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<TensorKey> parse_gguf(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (!entry.gguf.empty() && entry.gguf == name) return TensorKey{entry.role, -1};
    }
    const auto split = split_layer_prefix(name, "blk.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (!entry.gguf_suffix.empty() && entry.gguf_suffix == split->second &&
            is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<GptqKey> parse_gptq(std::string_view name) {
    constexpr std::string_view k_unembed_prefix = "unembed.";
    if (name.starts_with(k_unembed_prefix)) {
        const auto part = parse_gptq_part(name.substr(k_unembed_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::unembed, -1, *part};
    }
    const auto split = split_layer_prefix(name, "layers.");
    if (!split) return std::nullopt;
    constexpr std::string_view k_wproj_prefix = "attn.wproj.";
    if (split->second.starts_with(k_wproj_prefix)) {
        const auto part = parse_gptq_part(split->second.substr(k_wproj_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::attn_wproj, split->first, *part};
    }
    constexpr std::string_view k_wo_prefix = "attn.wo.";
    if (split->second.starts_with(k_wo_prefix)) {
        const auto part = parse_gptq_part(split->second.substr(k_wo_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::attn_wo, split->first, *part};
    }
    return std::nullopt;
}

std::optional<std::string> safetensors_to_canonical(std::string_view name) {
    const auto key = parse_safetensors(name);
    if (!key) return std::nullopt;
    return canonical_name(key->role, key->layer);
}

std::optional<std::string> gguf_to_canonical(std::string_view name) {
    const auto key = parse_gguf(name);
    if (!key) return std::nullopt;
    return canonical_name(key->role, key->layer);
}

std::optional<std::string> canonical_to_safetensors(std::string_view name) {
    const auto key = parse_canonical(name);
    if (!key) return std::nullopt;
    if (is_layer_role(key->role) && key->role != TensorRole::attn_res_query &&
        key->role != TensorRole::mlp_res_query && find_layer(key->role).safetensors_suffix.empty()) {
        return std::nullopt;
    }
    return safetensors_name(key->role, key->layer);
}

std::optional<std::string> canonical_to_gguf(std::string_view name) {
    const auto key = parse_canonical(name);
    if (!key) return std::nullopt;
    if (!is_layer_role(key->role)) {
        if (find_global(key->role).gguf.empty()) return std::nullopt;
    } else if (find_layer(key->role).gguf_suffix.empty()) {
        return std::nullopt;
    }
    return gguf_name(key->role, key->layer);
}

}  // namespace seppia::model

namespace seppia::models::inkling2 {
namespace {

std::optional<lora::Alias> map_lora_alias(const void*, std::string_view raw_key) {
    using seppia::model::TensorRole;
    using seppia::model::canonical_name;

    std::string_view key = lora::strip_weight_suffix(raw_key);
    if (key.starts_with("llm.")) key.remove_prefix(4);

    if (key == "unembed" || key == "lm_head" || key == "output") {
        return lora::Alias{canonical_name(TensorRole::unembed), 0, false};
    }
    if (key == "embed" || key == "embed_tokens" || key == "token_embd") {
        return lora::Alias{canonical_name(TensorRole::embed), 0, false};
    }

    std::string_view rest;
    if (key.starts_with("layers.")) {
        rest = key.substr(7);
    } else if (key.starts_with("blk.")) {
        rest = key.substr(4);
    } else {
        return std::nullopt;
    }

    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) return std::nullopt;
    int layer = 0;
    for (std::size_t i = 0; i < dot; ++i) {
        const char ch = rest[i];
        if (ch < '0' || ch > '9') return std::nullopt;
        layer = layer * 10 + (ch - '0');
        if (layer >= k_layers) return std::nullopt;
    }
    const std::string_view part = rest.substr(dot + 1);
    const std::string wproj_key = canonical_name(TensorRole::attn_wproj, layer);

    if (part == "attn.wproj" || part == "attn_qkv") return lora::Alias{wproj_key, 0, false};
    if (part == "attn.wq_du" || part == "attn.wq" || part == "attn_q") {
        return lora::Alias{wproj_key, k_seg_begin[seg_index(Seg::q)], false};
    }
    if (part == "attn.gate_attn" || part == "attn.wgate" || part == "attn_gate") {
        return lora::Alias{wproj_key, k_seg_begin[seg_index(Seg::gate)], false};
    }
    if (part == "attn.wr_du" || part == "attn.wr" || part == "attn_rel") {
        return lora::Alias{wproj_key, k_seg_begin[seg_index(Seg::rel)], false};
    }
    if (part == "attn.attn_sink_proj" || part == "attn.wsink" || part == "attn_sink_proj") {
        return lora::Alias{wproj_key, k_seg_begin[seg_index(Seg::sink)], false};
    }
    if (part == "attn.wk_dv" || part == "attn.wk" || part == "attn_k") {
        return lora::Alias{wproj_key, k_seg_begin[seg_index(Seg::k)], false};
    }
    if (part == "attn.wv_dv" || part == "attn.wv" || part == "attn_v") {
        return lora::Alias{wproj_key, k_seg_begin[seg_index(Seg::v)], false};
    }
    if (is_full_layer(layer)) {
        if (part == "attn.k_sconv.weight_proj" || part == "attn.wk_dyn" ||
            part == "attn_k_conv_proj") {
            return lora::Alias{wproj_key, k_seg_begin[seg_index(Seg::k_dyn)], false};
        }
        if (part == "attn.v_sconv.weight_proj" || part == "attn.wv_dyn" ||
            part == "attn_v_conv_proj") {
            return lora::Alias{wproj_key, k_seg_begin[seg_index(Seg::v_dyn)], false};
        }
    }
    if (part == "attn.wo_ud" || part == "attn.wo" || part == "attn_output") {
        return lora::Alias{canonical_name(TensorRole::attn_wo, layer), 0, false};
    }
    if (part == "mlp.gate" || part == "mlp.router" || part == "ffn_gate_inp") {
        return lora::Alias{canonical_name(TensorRole::router_weight, layer), 0, false};
    }
    if (part == "mlp.experts.w1" || part == "mlp.experts.gate_proj" || part == "ffn_gate_exps") {
        return lora::Alias{lora_expert_key(layer, "w1"), 0, false};
    }
    if (part == "mlp.experts.w3" || part == "mlp.experts.up_proj" || part == "ffn_up_exps") {
        return lora::Alias{lora_expert_key(layer, "w3"), 0, false};
    }
    if (part == "mlp.experts.w2" || part == "mlp.experts.down_proj" || part == "ffn_down_exps") {
        return lora::Alias{lora_expert_key(layer, "w2"), 0, false};
    }

    if (is_loop_layer(layer)) {
        struct CtrlMap {
            std::string_view hf;
            std::string_view canonical;
            std::string_view gguf;
            TensorRole role;
        };
        static constexpr std::array<CtrlMap, 12> k_ctrl_maps = {{
            {"controllers.attn.down_weight", "loop.attn.down", "loop_q_ctrl_down",
             TensorRole::loop_attn_down},
            {"controllers.attn.forget_weight", "loop.attn.forget", "loop_q_ctrl_forget",
             TensorRole::loop_attn_forget},
            {"controllers.attn.gain_weight", "loop.attn.gain", "loop_q_ctrl_gain",
             TensorRole::loop_attn_gain},
            {"controllers.k.down_weight", "loop.k.down", "loop_k_ctrl_down",
             TensorRole::loop_k_down},
            {"controllers.k.forget_weight", "loop.k.forget", "loop_k_ctrl_forget",
             TensorRole::loop_k_forget},
            {"controllers.k.gain_weight", "loop.k.gain", "loop_k_ctrl_gain",
             TensorRole::loop_k_gain},
            {"controllers.v.down_weight", "loop.v.down", "loop_v_ctrl_down",
             TensorRole::loop_v_down},
            {"controllers.v.forget_weight", "loop.v.forget", "loop_v_ctrl_forget",
             TensorRole::loop_v_forget},
            {"controllers.v.gain_weight", "loop.v.gain", "loop_v_ctrl_gain",
             TensorRole::loop_v_gain},
            {"controllers.mlp.down_weight", "loop.mlp.down", "loop_ffn_ctrl_down",
             TensorRole::loop_mlp_down},
            {"controllers.mlp.forget_weight", "loop.mlp.forget", "loop_ffn_ctrl_forget",
             TensorRole::loop_mlp_forget},
            {"controllers.mlp.gain_weight", "loop.mlp.gain", "loop_ffn_ctrl_gain",
             TensorRole::loop_mlp_gain},
        }};
        for (const CtrlMap& cm : k_ctrl_maps) {
            if (part == cm.hf || part == cm.canonical || part == cm.gguf) {
                return lora::Alias{canonical_name(cm.role, layer), 0, false};
            }
        }
    }
    return std::nullopt;
}

}  // namespace

std::string lora_expert_key(int layer, std::string_view proj) {
    return "layers." + std::to_string(layer) + ".mlp.experts." + std::string(proj);
}

std::vector<lora::Linear> lora_linears(int emb_rows) {
    using seppia::model::TensorRole;
    using seppia::model::canonical_name;

    std::vector<lora::Linear> out;
    out.reserve(static_cast<std::size_t>(k_layers) * 12 + 2);
    const int eff_emb_rows = emb_rows > 0 ? emb_rows : k_vocab_padded;
    out.push_back({canonical_name(TensorRole::embed), eff_emb_rows, k_hidden,
                   eff_emb_rows > k_vocab_unpadded ? k_vocab_unpadded : 0});
    out.push_back({canonical_name(TensorRole::unembed), std::max(k_vocab_padded, k_logits_stride),
                   k_hidden, k_vocab_unpadded});

    for (int l = 0; l < k_layers; ++l) {
        out.push_back({canonical_name(TensorRole::attn_wproj, l), proj_rows(is_full_layer(l)),
                       k_hidden});
        out.push_back({canonical_name(TensorRole::attn_wo, l), k_hidden, k_q_heads * k_head_dim});
        out.push_back({canonical_name(TensorRole::router_weight, l), k_experts, k_hidden});
        out.push_back({lora_expert_key(l, "w1"), k_inter, k_hidden, 0, false, k_experts});
        out.push_back({lora_expert_key(l, "w3"), k_inter, k_hidden, 0, false, k_experts});
        out.push_back({lora_expert_key(l, "w2"), k_hidden, k_inter, 0, false, k_experts});
        if (is_loop_layer(l)) {
            constexpr std::array<TensorRole, 4> k_down = {
                TensorRole::loop_attn_down,
                TensorRole::loop_k_down,
                TensorRole::loop_v_down,
                TensorRole::loop_mlp_down,
            };
            constexpr std::array<TensorRole, 8> k_up = {
                TensorRole::loop_attn_forget, TensorRole::loop_attn_gain,
                TensorRole::loop_k_forget,    TensorRole::loop_k_gain,
                TensorRole::loop_v_forget,    TensorRole::loop_v_gain,
                TensorRole::loop_mlp_forget,  TensorRole::loop_mlp_gain,
            };
            for (TensorRole r : k_down) {
                out.push_back({canonical_name(r, l), k_gate_rank, 2 * k_hidden});
            }
            for (TensorRole r : k_up) {
                out.push_back({canonical_name(r, l), k_hidden, k_gate_rank});
            }
        }
    }
    return out;
}

lora::KeyPolicy lora_policy(std::string expected_arch) {
    lora::KeyPolicy p{};
    p.alias = &map_lora_alias;
    p.expected_arch = std::move(expected_arch);
    return p;
}

}  // namespace seppia::models::inkling2
