#include "models/nemochonk/probe.h"

#include "core/checkpoint.h"
#include "models/common/exl3_helpers.h"
#include "models/common/footprint_helpers.h"
#include "models/common/probe_helpers.h"
#include "models/nemochonk/load_host.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/prompt.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace seppia::models::nemochonk {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("nemochonk") != std::string_view::npos;
}

bool has_object(const nlohmann::json& j, const char* key) noexcept {
    const auto it = j.find(key);
    return it != j.end() && it->is_object();
}

bool has_nonempty_string(const nlohmann::json& j, const char* key) noexcept {
    const auto it = j.find(key);
    return it != j.end() && it->is_string() && !it->get_ref<const std::string&>().empty();
}

bool matches_json(const JsonProbeView& view) noexcept {
    if (!view.text.is_object()) return false;
    if (has_nonempty_string(view.text, "hybrid_layer_pattern") && has_object(view.text, "gdp") &&
        has_object(view.text, "residual")) {
        const auto res = view.text.find("residual");
        if (has_object(*res, "wide_residual")) return true;
    }
    return false;
}

ModelConfig default_config() noexcept { return default_nano_model_config(); }

Sampling default_sampling() noexcept {
    Sampling s{};
    s.temperature = 1.0f;
    s.top_p = 1.0f;
    s.min_p = 0.005f;
    return s;
}

bool json_bool(const nlohmann::json& j, const char* key, bool fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_boolean()) return fallback;
    return it->get<bool>();
}

std::string json_str(const nlohmann::json& j, const char* key, std::string_view fallback) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_string()) return std::string(fallback);
    return it->get<std::string>();
}

RouterScore parse_router_bias_space(std::string_view s) {
    if (s == "score") return RouterScore::normalized_sigmoid_score_bias;
    if (s == "logit") return RouterScore::normalized_sigmoid_logit_bias;
    throw std::invalid_argument("nemochonk: invalid router_bias_space '" + std::string(s) + "'");
}

MtpNormStrategy parse_mtp_norm_strategy(std::string_view s) {
    if (s == "megatron") return MtpNormStrategy::megatron;
    if (s == "eagle") return MtpNormStrategy::eagle;
    throw std::invalid_argument("nemochonk: invalid mtp.norm_strategy '" + std::string(s) + "'");
}

bool bundle_has_mtp(const std::filesystem::path& path, int trunk_blocks) noexcept {
    if (path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return false;
    try {
        const checkpoint::Bundle bundle(path);
        for (const std::string_view name : bundle.names()) {
            if (is_mtp_key(name, trunk_blocks)) return true;
        }
    } catch (...) {
    }
    return false;
}

std::size_t probe_extra_mtp_bytes(const FootprintProbeInput& in, int trunk_blocks,
                                  bool& found_mtp) noexcept {
    std::size_t total = 0;
    if (in.drafter_path.has_value() && !in.drafter_path->empty()) {
        if (bundle_has_mtp(*in.drafter_path, trunk_blocks)) found_mtp = true;
        total += probe_external_drafter_bytes(*in.drafter_path, in.profile);
    }
    for (const auto& ew : in.extra_weights) {
        if (ew.empty()) continue;
        if (in.drafter_path.has_value() && ew == *in.drafter_path) continue;
        if (bundle_has_mtp(ew, trunk_blocks)) {
            found_mtp = true;
            total += probe_external_drafter_bytes(ew, in.profile);
        }
    }
    return total;
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const ArchConfig arch = parse_arch_json(view);
    cfg = arch.base;
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const ArchConfig arch = parse_arch_gguf(file, pfx);
    cfg = arch.base;
}

gpu::ModelFootprint probe_nemochonk_footprint(const FootprintProbeInput& in) {
    ArchConfig arch{};
    if (!in.model_path.empty()) {
        arch = load_arch_config(in.model_path);
    } else {
        arch.base = in.config.hidden > 0 ? in.config : default_config();
        arch.schedule = parse_hybrid_pattern(k_nano_pattern);
        arch.base.num_layers = arch.schedule.num_blocks();
        arch.base.num_visits = arch.schedule.num_blocks();
        arch.base.full_visits = arch.schedule.num_dsa;
        arch.base.sliding_visits = 0;
    }

    const ModelConfig& cfg = arch.base;
    const bool has_fp8 =
        in.facts.cc_major > 0
            ? in.facts.has_fp8
            : (in.profile.precision.kv == kv::Format::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::mxfp8);
    const bool has_block_scaled =
        in.facts.cc_major > 0
            ? in.facts.has_block_scaled_mma
            : (in.profile.precision.dense == weights::DenseFormat::mxfp8);

    std::optional<checkpoint::Bundle> bundle_opt;
    if (!in.model_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(in.model_path, ec) && !ec) {
            try {
                bundle_opt.emplace(in.model_path, in.extra_weights);
            } catch (const std::runtime_error&) {
            }
        }
    }
    const bool is_safetensors_ckpt = bundle_opt.has_value() && bundle_opt->gguf() == nullptr;

    gpu::Profile probe_profile = in.profile;
    if (is_safetensors_ckpt && !has_block_scaled &&
        probe_profile.precision.dense != weights::DenseFormat::q8_0 &&
        probe_profile.precision.dense != weights::DenseFormat::q6_k) {
        probe_profile.precision.dense = weights::DenseFormat::bf16;
    }

    gpu::ModelFootprint fp =
        probe_standard_footprint(in.model_path, cfg, probe_profile, in.loras, in.vision_path,
                                 in.ple_path, in.drafter_path, in.has_drafter);
    fp.supports_nvme_experts = false;

    bool has_mtp = arch.mtp.enabled || (fp.drafter_bytes > 0);
    if (!in.model_path.empty() && !has_mtp) {
        has_mtp = bundle_has_mtp(in.model_path, arch.schedule.num_blocks());
    }
    const std::size_t extra_mtp_bytes = probe_extra_mtp_bytes(in, arch.schedule.num_blocks(), has_mtp);
    if (extra_mtp_bytes > fp.drafter_bytes) {
        fp.drafter_bytes = extra_mtp_bytes;
    }

    const kv::Format default_kv = has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    fp.default_kv_format = default_kv;
    fp.prefer_default_kv_format = true;

    if (cfg.hidden > 0 && (cfg.hidden % 256) == 0 && cfg.vocab_size > 0) {
        const std::size_t q6_head_bytes = math::align_up(
            static_cast<std::size_t>(cfg.vocab_size) * static_cast<std::size_t>(cfg.hidden / 256) *
                std::size_t{210},
            std::size_t{256});
        if (fp.lm_head_bytes > q6_head_bytes) {
            fp.lm_head_q6_bytes = q6_head_bytes;
        }
    }

    if (in.use_pruned_unembed) {
        weights::Storage head_storage = weights::Storage::bf16;
        if (bundle_opt.has_value()) {
            for (const std::string_view nm : {"output.weight", "lm_head.weight",
                                              "language_model.output.weight",
                                              "language_model.lm_head.weight"}) {
                if (const auto* ti = bundle_opt->find(nm); ti != nullptr) {
                    head_storage = ti->storage;
                    break;
                }
            }
        }
        const weights::DenseFormat head_fmt =
            (has_block_scaled && in.profile.precision.dense == weights::DenseFormat::mxfp8)
                ? weights::DenseFormat::mxfp8
                : probe_profile.precision.dense;
        const std::size_t est_pruned = models::estimate_pruned_unembed_bytes(
            cfg.vocab_size, cfg.hidden, head_storage, head_fmt, true);
        if (est_pruned > fp.pruned_unembed_bytes) fp.pruned_unembed_bytes = est_pruned;
    }

    const std::size_t dsa_layers =
        static_cast<std::size_t>(arch.schedule.num_dsa) + (has_mtp ? std::size_t{1} : std::size_t{0});
    ModelConfig kv_cfg = cfg;
    kv_cfg.full_visits = static_cast<int>(dsa_layers);

    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_kv;
        if (!is_supported_kv_format(fmt)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = kernels::attn::k_kv_page_tokens;
        const std::size_t page_bytes =
            dsa_layers * single_layer_kv_bytes(fmt, page_tokens, kv_cfg).sum();
        fp.kv_by_format[i] = gpu::KvFormatFootprint{
            .page_tokens = page_tokens,
            .bytes_per_page = page_bytes,
            .fixed_bytes = kv::fixed_bytes(fmt, kv_cfg),
        };
    }

    fp.bytes_per_slot_state = gdp_state_bytes(arch.schedule.num_gdp, cfg.gdn_k_heads,
                                              cfg.gdn_head_dim, arch.gdp_v_head_dim,
                                              cfg.gdn_conv_k, arch.num_householder);
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = std::max<std::size_t>(std::size_t{64} << 20, fp.bytes_per_slot_state * 2u);

    if (!in.model_path.empty() && cfg.experts > 0) {
        const std::size_t w1_slab =
            static_cast<std::size_t>(arch.moe_inter_size) *
            static_cast<std::size_t>(arch.moe_latent_dim) / 32u * 17u;
        const std::size_t w2_slab =
            static_cast<std::size_t>(arch.moe_latent_dim) *
            static_cast<std::size_t>(arch.moe_inter_size) / 32u * 17u;
        std::size_t est_slab = math::align_up(w1_slab + w2_slab, std::size_t{256});
        bool is_exl3 = false;
        bool has_mxfp4_scales = false;
        const bool is_safetensors = bundle_opt.has_value() && bundle_opt->gguf() == nullptr;
        if (is_safetensors) {
            std::size_t qat_bf16_bytes = 0;
            std::size_t misclassified_expert_bytes = 0;
            for (std::string_view nm : bundle_opt->names()) {
                if (nm.ends_with(".qscale_weight")) {
                    const std::string wname =
                        std::string(nm.substr(0, nm.size() - std::string_view(".qscale_weight").size())) +
                        ".weight";
                    if (const auto* wti = bundle_opt->find(wname);
                        wti != nullptr && wti->storage == weights::Storage::bf16) {
                        qat_bf16_bytes += wti->bytes;
                    }
                }
                if (is_moe_expert_tensor_name(nm)) {
                    const int raw_l = parse_layer_index(nm);
                    if (raw_l >= cfg.num_layers) {
                        if (const auto* ti = bundle_opt->find(nm); ti != nullptr) {
                            misclassified_expert_bytes +=
                                storage_tensor_bytes(*ti, probe_profile.precision.dense);
                        }
                    }
                }
                if (!is_exl3 && nm.find(".experts.0.w1.trellis") != std::string_view::npos) {
                    is_exl3 = true;
                    if (const auto* ti = bundle_opt->find(nm); ti != nullptr) {
                        const int bits = model::parse_exl3_trellis_bits(
                            *ti, arch.moe_inter_size, arch.moe_latent_dim, "probe");
                        const std::size_t e1 = model::exl3_trellis_bytes(
                            arch.moe_inter_size, arch.moe_latent_dim, bits);
                        const std::size_t e2 = model::exl3_trellis_bytes(
                            arch.moe_latent_dim, arch.moe_inter_size, bits);
                        est_slab = math::align_up(e1 + e2, std::size_t{256});
                    }
                }
                if (nm.find(".experts.0.w1.weight_scale") != std::string_view::npos) {
                    has_mxfp4_scales = true;
                }
            }
            if (has_block_scaled &&
                (in.profile.precision.dense == weights::DenseFormat::fp8 ||
                 in.profile.precision.dense == weights::DenseFormat::mxfp8)) {
                const std::size_t saved = (qat_bf16_bytes * 15u) / 32u;
                if (fp.static_dense_bytes > saved) fp.static_dense_bytes -= saved;
            }
            if (misclassified_expert_bytes > 0) {
                fp.static_dense_bytes = fp.static_dense_bytes > misclassified_expert_bytes
                                            ? (fp.static_dense_bytes - misclassified_expert_bytes)
                                            : 0u;
            }
        }
        const std::size_t expected_moe = static_cast<std::size_t>(arch.schedule.num_moe);
        if (fp.moe_layers.empty() || (is_safetensors && fp.moe_layers.size() != expected_moe)) {
            fp.moe_layers.clear();
            for (int b = 0; b < arch.schedule.num_blocks(); ++b) {
                if (arch.schedule.blocks[static_cast<std::size_t>(b)].ffn != FfnKind::moe) continue;
                fp.moe_layers.push_back(gpu::LayerExpertFootprint{
                    .layer = b,
                    .experts = cfg.experts,
                    .top_k = cfg.top_k,
                    .expert_slab_bytes = est_slab,
                    .size_class_id = 0,
                });
            }
        }
        if (is_safetensors && !fp.moe_layers.empty()) {
            fp.supports_cpu_miss_compute = !is_exl3 && has_mxfp4_scales;
        }
        fp.supports_mmap_experts = fp.supports_cpu_miss_compute;
    }

    if (fp.moe_layers.size() == k_moe_miss_weights.size()) {
        for (std::size_t mi = 0; mi < fp.moe_layers.size(); ++mi) {
            fp.moe_layers[mi].slot_weight = k_moe_miss_weights[mi];
        }
    }

    return fp;
}

}  // namespace

ArchConfig parse_arch_json(const JsonProbeView& view) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    ArchConfig arch{};
    arch.base = default_nano_model_config();

    ModelConfig& cfg = arch.base;
    cfg.hidden = json_int(text, "dim", json_int(text, "hidden_size", cfg.hidden));
    cfg.vocab_size = json_int(text, "vocab_size", cfg.vocab_size);
    cfg.vocab_padded = cfg.vocab_size;
    cfg.q_heads = json_int(text, "n_heads", json_int(text, "num_attention_heads", cfg.q_heads));
    cfg.kv_heads = json_int(text, "n_kv_heads", json_int(text, "num_key_value_heads", cfg.kv_heads));
    cfg.head_dim = json_int(text, "head_dim", cfg.head_dim);
    cfg.rms_norm_eps = json_float(text, "norm_eps", json_float(text, "rms_norm_eps", cfg.rms_norm_eps));
    cfg.rope_theta = json_float(text, "rope_theta", cfg.rope_theta);
    cfg.rope_kind = RopeKind::none;
    cfg.rotary_dim = 0;

    arch.dense_inter_size = json_int(text, "hidden_dim", json_int(text, "intermediate_size", k_dense_inter));
    arch.act_clamp = json_float(text, "squared_relu_tanh_clamp_scale", k_act_clamp);

    if (const auto it = text.find("softmax_tanh_gating"); it != text.end() && !it->is_null()) {
        if (!it->is_number()) {
            throw std::invalid_argument("nemochonk: softmax_tanh_gating must be number or null");
        }
        const float cap = it->get<float>();
        if (!std::isfinite(cap) || cap <= 0.0f) {
            throw std::invalid_argument("nemochonk: softmax_tanh_gating must be finite and > 0");
        }
        arch.softmax_tanh_gating = cap;
    }

    const std::string pat = json_str(text, "hybrid_layer_pattern", k_nano_pattern);
    const int n_sublayers = json_int(text, "n_layers", static_cast<int>(pat.size()));
    if (static_cast<int>(pat.size()) != n_sublayers) {
        throw std::invalid_argument(
            "nemochonk: hybrid_layer_pattern length does not match n_layers");
    }
    arch.schedule = parse_hybrid_pattern(pat);
    cfg.num_layers = arch.schedule.num_blocks();
    cfg.num_visits = arch.schedule.num_blocks();
    cfg.full_visits = arch.schedule.num_dsa;
    cfg.sliding_visits = 0;

    if (const auto res = text.find("residual"); res != text.end() && res->is_object()) {
        if (const auto wr = res->find("wide_residual"); wr != res->end() && wr->is_object()) {
            cfg.hc_count = json_int(*wr, "num_residuals", cfg.hc_count);
            if (const auto ret = wr->find("retention"); ret != wr->end() && ret->is_object()) {
                arch.wide_max_forget = json_float(*ret, "max_forget", arch.wide_max_forget);
            }
        }
    }

    if (const auto gdp = text.find("gdp"); gdp != text.end() && gdp->is_object()) {
        cfg.gdn_k_heads = json_int(*gdp, "n_qk_heads", cfg.gdn_k_heads);
        cfg.gdn_v_heads = json_int(*gdp, "n_v_heads", cfg.gdn_k_heads);
        cfg.gdn_head_dim = json_int(*gdp, "qk_head_dim", cfg.gdn_head_dim);
        arch.gdp_v_head_dim = json_int(*gdp, "v_head_dim", arch.gdp_v_head_dim);
        cfg.gdn_conv_k = json_int(*gdp, "conv_kernel_size", cfg.gdn_conv_k);
        arch.num_householder = json_int(*gdp, "num_householder", arch.num_householder);
        if (const auto dec = gdp->find("decay"); dec != gdp->end() && dec->is_object()) {
            if (const auto lb = dec->find("lower_bound"); lb != dec->end() && !lb->is_null()) {
                if (!lb->is_number()) {
                    throw std::invalid_argument("nemochonk: gdp.decay.lower_bound must be number");
                }
                arch.gdp_decay_min = lb->get<float>();
            }
        }
    }

    if (const auto dsa = text.find("dsa"); dsa != text.end() && dsa->is_object()) {
        cfg.indexer_q_heads = json_int(*dsa, "n_heads", cfg.indexer_q_heads);
        cfg.indexer_kv_heads = 1;
        cfg.indexer_head_dim = json_int(*dsa, "head_dim", cfg.indexer_head_dim);
        cfg.indexer_budget = json_int(*dsa, "topk", cfg.indexer_budget);
        cfg.indexer_compress_ratio = 1;
        arch.indexer_norm_eps = json_float(*dsa, "norm_eps", arch.indexer_norm_eps);
        arch.fp8_kv_cache = json_bool(*dsa, "fp8_kv_cache", true);
    }

    if (const auto moe = text.find("moe"); moe != text.end() && moe->is_object()) {
        cfg.experts = json_int(*moe, "num_experts", cfg.experts);
        cfg.top_k = json_int(*moe, "num_experts_per_tok", cfg.top_k);
        arch.num_shared_experts = json_int(*moe, "num_shared_experts", arch.num_shared_experts);
        arch.moe_inter_size = json_int(*moe, "expert_hidden_dim", arch.moe_inter_size);
        arch.moe_latent_dim = json_int(*moe, "expert_latent_dim", arch.moe_latent_dim);
        cfg.inter_size = arch.moe_inter_size;
        cfg.shared_inter_size = arch.moe_inter_size;
        cfg.routed_scaling_factor = json_float(*moe, "routed_scale", cfg.routed_scaling_factor);
        arch.shortcut_moe_pos1 = json_bool(*moe, "shortcut_moe_pos1", true);
        const std::string renorm = json_str(*moe, "renorm_strategy", "NORMALIZED_SIGMOID");
        if (renorm != "NORMALIZED_SIGMOID") {
            throw std::invalid_argument("nemochonk: unsupported moe.renorm_strategy '" + renorm + "'");
        }
        arch.expert_weights_norm = true;
        const std::string bspace = json_str(*moe, "router_bias_space", "score");
        cfg.router_score = parse_router_bias_space(bspace);
    }

    if (const auto mtp = text.find("mtp"); mtp != text.end() && mtp->is_object()) {
        arch.mtp.enabled = true;
        cfg.has_mtp = true;
        arch.mtp.n_layers = json_int(*mtp, "n_layers", 1);
        arch.mtp.depth = json_int(*mtp, "depth", k_mtp_default_depth);
        arch.mtp.is_moe = json_bool(*mtp, "is_moe", true);
        arch.mtp.shortcut_moe = json_bool(*mtp, "shortcut_moe", true);
        arch.mtp.norm_strategy = parse_mtp_norm_strategy(json_str(*mtp, "norm_strategy", "megatron"));
        arch.mtp.index_share_for_mtp_iteration =
            json_bool(*mtp, "index_share_for_mtp_iteration", false);
        arch.mtp.fp8_kv_cache = arch.fp8_kv_cache;
        arch.mtp.dsa_heads = cfg.indexer_q_heads;
        arch.mtp.dsa_head_dim = cfg.indexer_head_dim;
        arch.mtp.dsa_topk = cfg.indexer_budget;
        arch.mtp.dsa_norm_eps = arch.indexer_norm_eps;
        if (const auto mdsa = mtp->find("dsa"); mdsa != mtp->end() && mdsa->is_object()) {
            arch.mtp.dsa_heads = json_int(*mdsa, "n_heads", arch.mtp.dsa_heads);
            arch.mtp.dsa_head_dim = json_int(*mdsa, "head_dim", arch.mtp.dsa_head_dim);
            arch.mtp.dsa_topk = json_int(*mdsa, "topk", arch.mtp.dsa_topk);
            arch.mtp.dsa_norm_eps = json_float(*mdsa, "norm_eps", arch.mtp.dsa_norm_eps);
            arch.mtp.fp8_kv_cache = json_bool(*mdsa, "fp8_kv_cache", arch.fp8_kv_cache);
        }
    } else {
        arch.mtp.enabled = false;
        cfg.has_mtp = false;
    }

    const nlohmann::json* vis = nullptr;
    if (const auto it = root.find("vision_encoder"); it != root.end() && it->is_object()) {
        vis = &(*it);
    } else if (const auto it2 = root.find("vision_config"); it2 != root.end() && it2->is_object()) {
        vis = &(*it2);
    } else if (const auto it3 = text.find("vision_encoder"); it3 != text.end() && it3->is_object()) {
        vis = &(*it3);
    }
    if (vis != nullptr) {
        arch.has_vision = true;
        cfg.has_vision = true;
        arch.vision.num_layers = json_int(*vis, "n_layers", json_int(*vis, "num_hidden_layers", k_vision_layers));
        arch.vision.hidden = json_int(*vis, "hidden_size", k_vision_hidden);
        arch.vision.heads = json_int(*vis, "n_heads", json_int(*vis, "num_attention_heads", k_vision_heads));
        arch.vision.head_dim = json_int(*vis, "head_dim", arch.vision.hidden / std::max(1, arch.vision.heads));
        arch.vision.ffn_hidden = json_int(*vis, "intermediate_size", k_vision_ffn);
        arch.vision.patch_size = json_int(*vis, "patch_size", k_vision_patch_size);
        arch.vision.spatial_merge = json_int(*vis, "spatial_merge_size", k_vision_spatial_merge);
        arch.vision.max_image_size = json_int(*vis, "max_image_size", k_vision_max_image_size);
        arch.vision.rope_theta = json_float(*vis, "rope_theta", k_vision_rope_theta);
        arch.vision.norm_eps = json_float(*vis, "norm_eps", k_vision_norm_eps);
        arch.vision.image_token_id = json_int(*vis, "image_token_id", k_img_token_id);
        arch.vision.image_break_id = json_int(*vis, "image_break_token_id", k_img_break_token_id);
        arch.vision.image_end_id = json_int(*vis, "image_end_token_id", k_img_end_token_id);
        arch.vision.gelu_tanh = json_bool(*vis, "gelu_tanh", true);
    } else {
        arch.has_vision = false;
        cfg.has_vision = false;
    }

    validate_arch_config(arch);
    return arch;
}

ArchConfig parse_arch_gguf(const gguf::File& file, std::string_view pfx) {
    ArchConfig arch{};
    arch.base = default_nano_model_config();
    ModelConfig& cfg = arch.base;

    parse_common_gguf(file, pfx, cfg);

    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", 0);
    int total_blocks = gguf_int(file, pfx, "block_count", cfg.num_layers);
    if (nextn > 0 && total_blocks > nextn) {
        total_blocks -= nextn;
        arch.mtp.enabled = true;
        arch.mtp.n_layers = nextn;
        cfg.has_mtp = true;
    } else {
        arch.mtp.enabled = false;
        cfg.has_mtp = false;
    }

    const auto kv_arr = gguf_u64_arr(file, pfx, "attention.head_count_kv");
    const auto ffn_arr = gguf_u64_arr(file, pfx, "feed_forward_length");
    const auto exp_ffn_arr = gguf_u64_arr(file, pfx, "expert_feed_forward_length");

    if (!kv_arr.empty() || !ffn_arr.empty() || !exp_ffn_arr.empty()) {
        arch.schedule = schedule_from_gguf_arrays(total_blocks, kv_arr, ffn_arr, exp_ffn_arr);
        int nz_kv = 0;
        for (uint64_t v : kv_arr) {
            if (v > 0) {
                nz_kv = static_cast<int>(v);
                break;
            }
        }
        if (nz_kv > 0) cfg.kv_heads = nz_kv;
        int nz_dense = 0;
        for (uint64_t v : ffn_arr) {
            if (v > 0) {
                nz_dense = static_cast<int>(v);
                break;
            }
        }
        if (nz_dense > 0) arch.dense_inter_size = nz_dense;
        int nz_exp = 0;
        for (uint64_t v : exp_ffn_arr) {
            if (v > 0) {
                nz_exp = static_cast<int>(v);
                break;
            }
        }
        if (nz_exp > 0) {
            arch.moe_inter_size = nz_exp;
            cfg.inter_size = nz_exp;
            cfg.shared_inter_size = nz_exp;
        }
    } else {
        const std::string pat_key = std::string(pfx) + "hybrid_layer_pattern";
        if (const auto pat = file.kv_string(pat_key); pat.has_value() && !pat->empty()) {
            arch.schedule = parse_hybrid_pattern(*pat);
        } else {
            arch.schedule = parse_hybrid_pattern(k_nano_pattern);
        }
    }

    cfg.num_layers = arch.schedule.num_blocks();
    cfg.num_visits = arch.schedule.num_blocks();
    cfg.full_visits = arch.schedule.num_dsa;
    cfg.sliding_visits = 0;
    cfg.rope_kind = RopeKind::none;
    cfg.rotary_dim = 0;
    cfg.vocab_padded = cfg.vocab_size;

    cfg.hc_count = gguf_int(file, pfx, "hyper_connection.count", cfg.hc_count);
    arch.indexer_norm_eps = gguf_float(file, pfx, "attention.layer_norm_epsilon", arch.indexer_norm_eps);
    arch.moe_latent_dim = gguf_int(file, pfx, "moe_latent_size", arch.moe_latent_dim);
    arch.num_shared_experts = gguf_int(file, pfx, "expert_shared_count", arch.num_shared_experts);
    cfg.routed_scaling_factor = gguf_float(file, pfx, "expert_weights_scale", cfg.routed_scaling_factor);

    if (const auto norm_b = file.kv_bool(std::string(pfx) + "expert_weights_norm")) {
        arch.expert_weights_norm = *norm_b;
    }

    if (const auto rbs = file.kv_string(std::string(pfx) + "router_bias_space")) {
        cfg.router_score = parse_router_bias_space(*rbs);
    }

    cfg.gdn_conv_k = gguf_int(file, pfx, "ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.gdn_k_heads = gguf_int(file, pfx, "ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_head_dim = gguf_int(file, pfx, "ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_v_heads = gguf_int(file, pfx, "ssm.time_step_rank", cfg.gdn_k_heads);
    const int ssm_inner = gguf_int(file, pfx, "ssm.inner_size", cfg.gdn_v_heads * arch.gdp_v_head_dim);
    if (cfg.gdn_v_heads > 0 && ssm_inner > 0 && (ssm_inner % cfg.gdn_v_heads) == 0) {
        arch.gdp_v_head_dim = ssm_inner / cfg.gdn_v_heads;
    }
    if (const auto dm = file.kv_f64(std::string(pfx) + "ssm.decay_min")) {
        arch.gdp_decay_min = static_cast<float>(*dm);
    }

    cfg.indexer_q_heads = gguf_int(file, pfx, "attention.indexer.head_count", cfg.indexer_q_heads);
    cfg.indexer_kv_heads = 1;
    cfg.indexer_head_dim = gguf_int(file, pfx, "attention.indexer.key_length", cfg.indexer_head_dim);
    cfg.indexer_budget = gguf_int(file, pfx, "attention.indexer.top_k", cfg.indexer_budget);
    cfg.indexer_compress_ratio = 1;

    if (const auto cap = file.kv_f64(std::string(pfx) + "final_logit_softcapping")) {
        const float c = static_cast<float>(*cap);
        if (!std::isfinite(c) || c <= 0.0f) {
            throw std::invalid_argument("nemochonk: invalid final_logit_softcapping");
        }
        arch.softmax_tanh_gating = c;
    }

    if (arch.mtp.enabled) {
        arch.mtp.dsa_heads = cfg.indexer_q_heads;
        arch.mtp.dsa_head_dim = cfg.indexer_head_dim;
        arch.mtp.dsa_topk = cfg.indexer_budget;
        arch.mtp.dsa_norm_eps = arch.indexer_norm_eps;
        const int mtp_bid = arch.schedule.num_blocks();
        const bool has_enorm =
            file.find(gguf_block_key(mtp_bid, "nextn.enorm.weight")) != nullptr;
        arch.mtp.norm_strategy = has_enorm ? MtpNormStrategy::megatron : MtpNormStrategy::eagle;
        arch.mtp.is_moe =
            file.find(gguf_block_key(mtp_bid, "ffn_gate_inp.weight")) != nullptr;
        arch.mtp.shortcut_moe =
            file.find(gguf_block_key(mtp_bid, "ffn_pre_exp_norm.weight")) != nullptr;
    }

    arch.has_vision = false;
    cfg.has_vision = false;

    validate_arch_config(arch);
    return arch;
}

ArchConfig load_arch_config(const std::filesystem::path& model_path) {
    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    if (auto pg = checkpoint::open_primary_gguf(resolved)) {
        const std::string arch(pg->kv_string("general.architecture").value_or("nemochonk"));
        return parse_arch_gguf(*pg, arch + ".");
    }
    if (const auto text = checkpoint::read_optional_meta_text(resolved, "params.json")) {
        const nlohmann::json j = nlohmann::json::parse(*text);
        const nlohmann::json& sub =
            (j.contains("text_config") && j["text_config"].is_object()) ? j["text_config"] : j;
        return parse_arch_json(JsonProbeView{j, sub});
    }
    if (const auto text = checkpoint::read_optional_meta_text(resolved, "config.json")) {
        const nlohmann::json j = nlohmann::json::parse(*text);
        const nlohmann::json& sub =
            (j.contains("text_config") && j["text_config"].is_object()) ? j["text_config"] : j;
        return parse_arch_json(JsonProbeView{j, sub});
    }
    throw std::runtime_error("nemochonk: missing GGUF, params.json, or config.json at " +
                             resolved.string());
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::nemochonk,
        .name = "nemochonk",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_nemochonk_footprint,
        .matches_json = &matches_json,
        .default_sampling = &default_sampling,
    };
    return k_family;
}

}  // namespace seppia::models::nemochonk
