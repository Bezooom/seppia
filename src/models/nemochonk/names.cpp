#include "models/nemochonk/names.h"

#include <charconv>
#include <stdexcept>

namespace seppia::models::nemochonk {
namespace {

bool parse_prefix_index(std::string_view s, std::string_view prefix, int& out_idx,
                        std::string_view& out_rest) noexcept {
    if (!s.starts_with(prefix)) return false;
    s.remove_prefix(prefix.size());
    const std::size_t dot = s.find('.');
    if (dot == std::string_view::npos || dot == 0) return false;
    int val = -1;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + dot, val);
    if (ec != std::errc{} || ptr != s.data() + dot || val < 0) return false;
    out_idx = val;
    out_rest = s.substr(dot + 1);
    return true;
}

std::string map_block_rest(int bid, std::string_view rest, bool is_mtp, bool& is_scale,
                           int& expert_idx) {
    is_scale = false;
    expert_idx = -1;
    const std::string pfx = is_mtp ? "mtp.blk.0." : ("blk." + std::to_string(bid) + ".");

    std::string_view base = rest;
    std::string_view exl3_suf;
    if (base.ends_with(".qscale_weight")) {
        is_scale = true;
        base.remove_suffix(std::string_view(".qscale_weight").size());
    } else if (base.ends_with(".weight_scale")) {
        is_scale = true;
        base.remove_suffix(std::string_view(".weight_scale").size());
    } else {
        for (std::string_view suf : {".trellis", ".suh", ".svh", ".mcg", ".mul1"}) {
            if (base.ends_with(suf)) {
                exl3_suf = suf;
                base.remove_suffix(suf.size());
                break;
            }
        }
    }

    auto map_exact = [&](std::string_view src, std::string_view dst) -> std::optional<std::string> {
        if (rest == src) return pfx + std::string(dst);
        return std::nullopt;
    };

    if (auto m = map_exact("attention_connection.reader.read_logit", "hc_attn_read.weight"))
        return *m;
    if (auto m = map_exact("attention_connection.writer.write_logit", "hc_attn_write.weight"))
        return *m;
    if (auto m = map_exact("attention_connection.writer.discount.retention_logit",
                           "hc_attn_mix.weight"))
        return *m;
    if (auto m = map_exact("ffn_connection.reader.read_logit", "hc_ffn_read.weight")) return *m;
    if (auto m = map_exact("ffn_connection.writer.write_logit", "hc_ffn_write.weight")) return *m;
    if (auto m = map_exact("ffn_connection.writer.discount.retention_logit", "hc_ffn_mix.weight"))
        return *m;
    if (auto m = map_exact("shortcut_moe_reader.read_logit", "hc_moe_read.weight")) return *m;

    if (auto m = map_exact("attention_norm.weight", "attn_norm.weight")) return *m;
    if (auto m = map_exact("ffn_norm.weight", "ffn_norm.weight")) return *m;
    if (auto m = map_exact("shortcut_moe_pre_norm.weight", "ffn_pre_exp_norm.weight")) return *m;
    if (auto m = map_exact("routed_expert_norm.weight", "ffn_routed_norm.weight")) return *m;

    if (auto m = map_exact("attention.decay.A_log", "ssm_a.weight")) return *m;
    if (auto m = map_exact("attention.decay.dt_bias", "ssm_dt.bias")) return *m;
    if (auto m = map_exact("attention.o_norm.weight", "ssm_norm.weight")) return *m;
    if (auto m = map_exact("attention.q_conv1d.weight", "ssm_q_conv1d.weight")) return *m;
    if (auto m = map_exact("attention.k_conv1d.weight", "ssm_k_conv1d.weight")) return *m;
    if (auto m = map_exact("attention.v_conv1d.weight", "ssm_v_conv1d.weight")) return *m;

    if (auto m = map_exact("attention.indexer.q_input_norm.weight", "indexer.q_norm.weight"))
        return *m;
    if (auto m = map_exact("attention.indexer.q_input_norm.bias", "indexer.q_norm.bias"))
        return *m;
    if (auto m = map_exact("attention.indexer.k_norm.weight", "indexer.k_norm.weight")) return *m;
    if (auto m = map_exact("attention.indexer.k_norm.bias", "indexer.k_norm.bias")) return *m;

    if (auto m = map_exact("router_biases", "exp_probs_b.bias")) return *m;

    auto map_linear = [&](std::string_view src_base,
                          std::string_view dst_base) -> std::optional<std::string> {
        if (!exl3_suf.empty()) {
            if (base == src_base) return pfx + std::string(dst_base) + std::string(exl3_suf);
            return std::nullopt;
        }
        if (is_scale) {
            if (base == src_base) return pfx + std::string(dst_base) + ".qscale";
            return std::nullopt;
        }
        if (rest == std::string(src_base) + ".weight") {
            return pfx + std::string(dst_base) + ".weight";
        }
        return std::nullopt;
    };

    if (auto m = map_linear("attention.wq", "attn_q")) return *m;
    if (auto m = map_linear("attention.wk", "attn_k")) return *m;
    if (auto m = map_linear("attention.wv", "attn_v")) return *m;
    if (auto m = map_linear("attention.wo", "attn_output")) return *m;
    if (auto m = map_linear("attention.wo_gate", "attn_gate")) return *m;
    if (auto m = map_linear("attention.w_decay", "ssm_alpha")) return *m;
    if (auto m = map_linear("attention.w_beta", "ssm_beta")) return *m;

    if (auto m = map_linear("attention.indexer.wq_b", "indexer.attn_q_b")) return *m;
    if (auto m = map_linear("attention.indexer.wk", "indexer.attn_k")) return *m;
    if (auto m = map_linear("attention.indexer.weights_proj", "indexer.proj")) return *m;

    if (auto m = map_linear("ffn.ffn.w1", "ffn_up")) return *m;
    if (auto m = map_linear("ffn.ffn.w2", "ffn_down")) return *m;
    if (auto m = map_linear("feed_forward.w1", "ffn_up")) return *m;
    if (auto m = map_linear("feed_forward.w2", "ffn_down")) return *m;
    if (auto m = map_linear("gate", "ffn_gate_inp")) return *m;
    if (auto m = map_linear("routed_expert_down_proj", "ffn_latent_down")) return *m;
    if (auto m = map_linear("routed_expert_up_proj", "ffn_latent_up")) return *m;
    if (auto m = map_linear("shared_experts.w1", "ffn_up_shexp")) return *m;
    if (auto m = map_linear("shared_experts.w2", "ffn_down_shexp")) return *m;

    int eidx = -1;
    std::string_view erest;
    if (parse_prefix_index(rest, "experts.", eidx, erest)) {
        expert_idx = eidx;
        if (erest == "w1.weight") return pfx + "experts." + std::to_string(eidx) + ".w1.weight";
        if (erest == "w1.weight_scale") {
            is_scale = true;
            return pfx + "experts." + std::to_string(eidx) + ".w1.weight_scale";
        }
        if (erest == "w2.weight") return pfx + "experts." + std::to_string(eidx) + ".w2.weight";
        if (erest == "w2.weight_scale") {
            is_scale = true;
            return pfx + "experts." + std::to_string(eidx) + ".w2.weight_scale";
        }
        for (std::string_view suf : {".trellis", ".suh", ".svh", ".mcg", ".mul1"}) {
            if (erest == std::string("w1") + std::string(suf)) {
                return pfx + "experts." + std::to_string(eidx) + ".w1" + std::string(suf);
            }
            if (erest == std::string("w2") + std::string(suf)) {
                return pfx + "experts." + std::to_string(eidx) + ".w2" + std::string(suf);
            }
        }
    }

    return {};
}

}  // namespace

bool is_ignored_safetensors_key(std::string_view key) noexcept {
    return key.ends_with(".qscale_act") ||
           key.find(".image_tokens_fake_quantizer") != std::string_view::npos;
}

bool is_bf16_excluded_from_mxfp8(std::string_view canonical_key, bool is_gdp_block,
                                 bool gdp_layer_lacks_gate_scales) noexcept {
    if (canonical_key == "token_embd.weight" || canonical_key == "output.weight") return true;
    if (canonical_key.find("ffn_latent_down") != std::string_view::npos ||
        canonical_key.find("ffn_latent_up") != std::string_view::npos) {
        return true;
    }
    if (canonical_key.find("indexer.attn_k") != std::string_view::npos ||
        canonical_key.find("indexer.proj") != std::string_view::npos) {
        return true;
    }
    if (canonical_key.find("ffn_gate_inp") != std::string_view::npos) return true;
    if (canonical_key.find("conv1d") != std::string_view::npos) return true;
    if (is_gdp_block && gdp_layer_lacks_gate_scales) {
        if (canonical_key.find("attn_q") != std::string_view::npos ||
            canonical_key.find("attn_k") != std::string_view::npos ||
            canonical_key.find("attn_v") != std::string_view::npos ||
            canonical_key.find("attn_output") != std::string_view::npos ||
            canonical_key.find("attn_gate") != std::string_view::npos ||
            canonical_key.find("ssm_alpha") != std::string_view::npos ||
            canonical_key.find("ssm_beta") != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

std::optional<MappedKey> map_safetensors_key(std::string_view key, const Schedule& sched) {
    if (is_ignored_safetensors_key(key)) {
        return MappedKey{.canonical = {}, .is_ignored = true};
    }

    if (key == "tok_embeddings.weight" || key == "mm_embeddings.tok_embeddings.weight") {
        return MappedKey{.canonical = "token_embd.weight"};
    }
    if (key == "output.weight") {
        return MappedKey{.canonical = "output.weight"};
    }
    if (key == "output.qscale_weight") {
        return MappedKey{.canonical = "output.qscale", .is_scale = true};
    }
    for (std::string_view suf : {".trellis", ".suh", ".svh", ".mcg", ".mul1"}) {
        if (key == std::string("output") + std::string(suf)) {
            return MappedKey{.canonical = "output" + std::string(suf)};
        }
        if (key == std::string("mtp_linear") + std::string(suf)) {
            return MappedKey{.canonical = "mtp.eh_proj" + std::string(suf), .is_mtp = true};
        }
    }
    if (key == "norm.weight") {
        return MappedKey{.canonical = "output_norm.weight"};
    }
    if (key == "wide_residual_readout.read_logit") {
        return MappedKey{.canonical = "hc_head_read.weight"};
    }

    if (key == "mtp_linear.weight") {
        return MappedKey{.canonical = "mtp.eh_proj.weight", .is_mtp = true};
    }
    if (key == "mtp_linear.qscale_weight") {
        return MappedKey{.canonical = "mtp.eh_proj.qscale", .is_scale = true, .is_mtp = true};
    }
    if (key == "mtp_norm_e.weight") {
        return MappedKey{.canonical = "mtp.enorm.weight", .is_mtp = true};
    }
    if (key == "mtp_norm_h.weight") {
        return MappedKey{.canonical = "mtp.hnorm.weight", .is_mtp = true};
    }
    if (key == "mtp_norm.weight") {
        return MappedKey{.canonical = "mtp.shared_head_norm.weight", .is_mtp = true};
    }

    if (key.starts_with("mtp_layers.0.")) {
        const std::string_view rest = key.substr(std::string_view("mtp_layers.0.").size());
        bool is_scale = false;
        int eidx = -1;
        std::string mapped = map_block_rest(0, rest, true, is_scale, eidx);
        if (mapped.empty()) return std::nullopt;
        return MappedKey{
            .canonical = std::move(mapped),
            .is_scale = is_scale,
            .is_mtp = true,
            .block_idx = 0,
            .expert_idx = eidx,
        };
    }

    std::string_view vis = key;
    if (vis.starts_with("mm_embeddings.")) {
        vis.remove_prefix(std::string_view("mm_embeddings.").size());
    }
    if (vis == "vision_language_adapter.w_in.weight" ||
        vis == "vision_language_projection.0.weight") {
        return MappedKey{.canonical = "vision.adapter.w_in.weight", .is_vision = true};
    }
    if (vis == "vision_language_adapter.w_out.weight" ||
        vis == "vision_language_projection.2.weight") {
        return MappedKey{.canonical = "vision.adapter.w_out.weight", .is_vision = true};
    }
    if (vis == "pre_mm_projector_norm.weight") {
        return MappedKey{.canonical = "vision.pre_mm_norm.weight", .is_vision = true};
    }
    if (vis == "patch_merger.merging_layer.weight") {
        return MappedKey{.canonical = "vision.patch_merge.weight", .is_vision = true};
    }
    if (vis.starts_with("vision_encoder.")) {
        return MappedKey{
            .canonical = "vision." + std::string(vis),
            .is_vision = true,
        };
    }

    int sublayer = -1;
    std::string_view rest;
    if (parse_prefix_index(key, "layers.", sublayer, rest)) {
        if (sublayer < 0 || static_cast<std::size_t>(sublayer) >= sched.sublayer_to_block.size()) {
            throw std::invalid_argument("nemochonk: sublayer index out of range in key '" +
                                        std::string(key) + "'");
        }
        const int bid = sched.sublayer_to_block[static_cast<std::size_t>(sublayer)];
        bool is_scale = false;
        int eidx = -1;
        std::string mapped = map_block_rest(bid, rest, false, is_scale, eidx);
        if (mapped.empty()) return std::nullopt;
        return MappedKey{
            .canonical = std::move(mapped),
            .is_scale = is_scale,
            .block_idx = bid,
            .expert_idx = eidx,
        };
    }

    return std::nullopt;
}

std::unordered_map<std::string, std::string> build_safetensors_key_map(
    const std::vector<std::string_view>& keys, const Schedule& sched) {
    std::unordered_map<std::string, std::string> out;
    out.reserve(keys.size());
    for (std::string_view k : keys) {
        const auto mapped = map_safetensors_key(k, sched);
        if (!mapped.has_value() || mapped->is_ignored) continue;
        const auto [it, inserted] = out.emplace(mapped->canonical, std::string(k));
        if (!inserted) {
            throw std::invalid_argument("nemochonk: duplicate mapped tensor key '" +
                                        mapped->canonical + "' from '" + it->second + "' and '" +
                                        std::string(k) + "'");
        }
    }
    return out;
}

std::string gguf_block_key(int block_idx, std::string_view suffix) {
    return "blk." + std::to_string(block_idx) + "." + std::string(suffix);
}

bool is_mtp_key(std::string_view key, int trunk_blocks) noexcept {
    if (key.starts_with("mtp_") || key.starts_with("mtp.")) return true;
    if (key.find(".nextn.") != std::string_view::npos) return true;
    if (trunk_blocks >= 0) {
        int b = -1;
        std::string_view rest;
        if (parse_prefix_index(key, "blk.", b, rest) && b >= trunk_blocks) return true;
    }
    return false;
}

bool is_vision_key(std::string_view key) noexcept {
    return key.starts_with("vision_encoder.") || key.starts_with("mm_embeddings.vision_encoder.") ||
           key.starts_with("mm_embeddings.patch_merger.") ||
           key.starts_with("mm_embeddings.pre_mm_projector_norm.") ||
           key.starts_with("patch_merger.") || key.starts_with("pre_mm_projector_norm.") ||
           key.starts_with("vision_language_adapter.") ||
           key.starts_with("vision_language_projection.") || key.starts_with("v.") ||
           key.starts_with("mm.");
}

}  // namespace seppia::models::nemochonk
