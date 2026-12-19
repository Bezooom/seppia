#include "models/qwen4/mtp.h"
#include "models/qwen4/internal.h"

#include "core/cuda_check.h"
#include "core/uploader.h"
#include "core/check.h"
#include "core/log.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "lora/lora.h"
#include "models/common/exl3_helpers.h"
#include "models/common/stage.h"
#include "models/common/weight_helpers.h"
#include "models/common/nvfp4_reorder.h"
#include "nn/moe.h"
#include "seppia/kv.h"
#include "weights/repack_moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

using seppia::weights::is_float_storage;

constexpr double k_mib_bytes = 1048576.0;
constexpr double k_gib_bytes = 1073741824.0;

constexpr weights::ExpertFormat mixed_gate_up_format(weights::Storage sg,
                                                     weights::Storage su) noexcept {
    return (is_float_storage(sg) || is_float_storage(su)) ? weights::ExpertFormat::bf16
                                                          : weights::ExpertFormat::q8_0;
}

constexpr std::size_t mixed_half_bytes(weights::ExpertFormat fmt, int inter,
                                       int hidden) noexcept {
    const auto st =
        fmt == weights::ExpertFormat::bf16 ? weights::Storage::bf16 : weights::Storage::q8_0;
    return weights::storage_bytes(st, static_cast<std::size_t>(hidden),
                                  static_cast<std::size_t>(inter))
        .value_or(0);
}

bool is_uniform_separate_gate_up(const checkpoint::TensorInfo& wg,
                                 const checkpoint::TensorInfo& wu) noexcept {
    return wg.storage == wu.storage && wg.bytes == wu.bytes &&
           model::storage_to_expert(wg.storage).has_value();
}

const std::byte* host_src_at(const checkpoint::TensorInfo& t, std::size_t off) noexcept {
    return t.mapped ? nullptr : (t.data ? (t.data + off) : nullptr);
}

constexpr std::size_t split_half_off(int expert, std::size_t half_idx,
                                     std::size_t half_bytes) noexcept {
    return (static_cast<std::size_t>(expert) * 2u + half_idx) * half_bytes;
}

using model::check_exl3_vec;
using model::detect_exl3_codebook;
using model::has_exl3_module;
using model::parse_exl3_trellis_bits;

bool has_hf_linear(const checkpoint::Bundle& bundle, std::string_view weight_name) {
    if (bundle.contains(weight_name)) return true;
    const std::string_view stem = lora::strip_weight_suffix(weight_name);
    return has_exl3_module(bundle, stem) || model::detect_ct_nvfp4(bundle, stem).has_value();
}

struct LoraMap {
    const checkpoint::Bundle* bundle = nullptr;
    bool is_gguf = false;
    std::string hf_prefix;
    std::string embed_name;
    std::string head_name;
    int num_layers = 0;
    int full_iv = 0;
    int q_rows = 0;
    int kv_rows = 0;
    int gdn_qkv_dim = 0;
    int gdn_val_dim = 0;
    int gdn_v_heads = 0;
    int idx_q_rows = 0;
    int hc_lowrank = 0;
};

bool parse_layer_key(std::string_view key, int num_layers, int& out_layer,
                     std::string_view& out_part) noexcept {
    std::string_view rest;
    if (key.starts_with("blk.")) {
        rest = key.substr(4);
    } else if (key.starts_with("layers.")) {
        rest = key.substr(7);
    } else {
        return false;
    }
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) return false;
    int il = 0;
    for (std::size_t i = 0; i < dot; ++i) {
        const char ch = rest[i];
        if (ch < '0' || ch > '9') return false;
        il = il * 10 + (ch - '0');
        if (il >= num_layers) return false;
    }
    out_layer = il;
    out_part = rest.substr(dot + 1);
    return true;
}

std::optional<lora::Alias> resolve_lora_alias(const void* ctx, std::string_view raw_key) {
    const auto& m = *static_cast<const LoraMap*>(ctx);
    const std::string_view key = lora::strip_weight_suffix(raw_key);

    if (key == "lm_head" || key == "output") return lora::Alias{m.head_name, 0, false};
    if (key == "embed_tokens" || key == "token_embd") return lora::Alias{m.embed_name, 0, false};
    if (key == "output_hc_up" || key == "hyper_connection_mixer.input_mix_weight_up") {
        return lora::Alias{m.is_gguf ? std::string("output_hc_up.weight")
                                     : (m.hf_prefix + "hyper_connection_mixer.input_mix_weight_up.weight"),
                           0, false};
    }
    if (key == "output_hc_down" || key == "hyper_connection_mixer.input_mix_weight_down") {
        return lora::Alias{m.is_gguf ? std::string("output_hc_down.weight")
                                     : (m.hf_prefix + "hyper_connection_mixer.input_mix_weight_down.weight"),
                           0, false};
    }

    int il = 0;
    std::string_view part;
    if (!parse_layer_key(key, m.num_layers, il, part)) return std::nullopt;
    const std::string gp = "blk." + std::to_string(il) + ".";
    const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
    auto target = [&](std::string_view g, std::string_view h) -> std::string {
        return m.is_gguf ? (gp + std::string(g)) : (hp + std::string(h));
    };

    if (is_full_attn(il, m.full_iv)) {
        const bool fused_qkv = m.is_gguf && m.bundle->contains(gp + "attn_qkv.weight");
        if (part == "attn_q" || part == "self_attn.q_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_q.weight", "self_attn.q_proj.weight"),
                               0, false};
        }
        if (part == "attn_k" || part == "self_attn.k_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_k.weight", "self_attn.k_proj.weight"),
                               fused_qkv ? m.q_rows : 0, false};
        }
        if (part == "attn_v" || part == "self_attn.v_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_v.weight", "self_attn.v_proj.weight"),
                               fused_qkv ? (m.q_rows + m.kv_rows) : 0, false};
        }
        if (part == "attn_output" || part == "self_attn.o_proj") {
            return lora::Alias{target("attn_output.weight", "self_attn.o_proj.weight"), 0, false};
        }
        if (part == "indexer.q_proj" || part == "self_attn.indexer.q_proj") {
            return lora::Alias{target("indexer.q_proj.weight", "self_attn.indexer.index_qk_proj.weight"),
                               0, false};
        }
        if (part == "indexer.k_proj" || part == "self_attn.indexer.k_proj") {
            return lora::Alias{target("indexer.k_proj.weight", "self_attn.indexer.index_qk_proj.weight"),
                               m.is_gguf ? 0 : m.idx_q_rows, false};
        }
    } else {
        const bool fused_qkv_z = m.is_gguf && m.bundle->contains(gp + "attn_qkv_gate.weight");
        const bool fused_ba = m.is_gguf && m.bundle->contains(gp + "ssm_beta_alpha.weight");
        if (part == "attn_qkv" || part == "linear_attn.in_proj_qkv") {
            return lora::Alias{fused_qkv_z ? (gp + "attn_qkv_gate.weight")
                                           : target("attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
                               0, false};
        }
        if (part == "attn_gate" || part == "linear_attn.in_proj_z") {
            return lora::Alias{fused_qkv_z ? (gp + "attn_qkv_gate.weight")
                                           : target("attn_gate.weight", "linear_attn.in_proj_z.weight"),
                               fused_qkv_z ? m.gdn_qkv_dim : 0, false};
        }
        if (part == "linear_attn.in_proj_qkvz" && fused_qkv_z) {
            return lora::Alias{gp + "attn_qkv_gate.weight", 0, false};
        }
        if (part == "ssm_beta" || part == "linear_attn.in_proj_b") {
            return lora::Alias{fused_ba ? (gp + "ssm_beta_alpha.weight")
                                        : target("ssm_beta.weight", "linear_attn.in_proj_b.weight"),
                               0, false};
        }
        if (part == "ssm_alpha" || part == "linear_attn.in_proj_a") {
            return lora::Alias{fused_ba ? (gp + "ssm_beta_alpha.weight")
                                        : target("ssm_alpha.weight", "linear_attn.in_proj_a.weight"),
                               fused_ba ? m.gdn_v_heads : 0, false};
        }
        if (part == "ssm_out" || part == "linear_attn.out_proj") {
            return lora::Alias{target("ssm_out.weight", "linear_attn.out_proj.weight"), 0, false};
        }
    }

    if (part == "ffn_gate_shexp" || part == "mlp.shared_expert.gate_proj" ||
        part == "mlp.gate_proj") {
        return lora::Alias{target("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                           0, false};
    }
    if (part == "ffn_up_shexp" || part == "mlp.shared_expert.up_proj" || part == "mlp.up_proj") {
        return lora::Alias{target("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                           0, false};
    }
    if (part == "ffn_down_shexp" || part == "mlp.shared_expert.down_proj" ||
        part == "mlp.down_proj") {
        return lora::Alias{target("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
                           0, false};
    }
    if (part == "ffn_gate_inp_shexp" || part == "mlp.shared_expert_gate") {
        return lora::Alias{target("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
                           0, false};
    }
    if (part == "ffn_down_exps" || part == "mlp.experts.down_proj") {
        return lora::Alias{target("ffn_down_exps.weight", "mlp.experts.down_proj.weight"), 0,
                           false};
    }
    auto map_hc = [&](std::string_view g_pfx, std::string_view h_pfx) -> std::optional<lora::Alias> {
        const std::string fused_name = gp + std::string(g_pfx) + "_down_inject.weight";
        const bool fused_di = m.is_gguf && m.bundle->contains(fused_name);
        if (part == std::string(g_pfx) + "_up" ||
            part == std::string(h_pfx) + ".input_mix_weight_up") {
            return lora::Alias{target(std::string(g_pfx) + "_up.weight",
                                      std::string(h_pfx) + ".input_mix_weight_up.weight"),
                               0, false};
        }
        if (part == std::string(g_pfx) + "_down" ||
            part == std::string(h_pfx) + ".input_mix_weight_down") {
            return lora::Alias{fused_di ? fused_name
                                        : target(std::string(g_pfx) + "_down.weight",
                                                 std::string(h_pfx) + ".input_mix_weight_down.weight"),
                               0, false};
        }
        if (part == std::string(g_pfx) + "_inject" ||
            part == std::string(h_pfx) + ".block_inject_weight") {
            return lora::Alias{fused_di ? fused_name
                                        : target(std::string(g_pfx) + "_inject.weight",
                                                 std::string(h_pfx) + ".block_inject_weight.weight"),
                               fused_di ? m.hc_lowrank : 0, false};
        }
        return std::nullopt;
    };
    if (auto a = map_hc("hc_attn", "attn_hyper_connection")) return a;
    if (auto a = map_hc("hc_ffn", "mlp_hyper_connection")) return a;
    return std::nullopt;
}

std::vector<lora::Linear> collect_dense_linears(const LoraMap& m, const ModelConfig& model,
                                                bool is_embed_host) {
    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int head_dim = model.head_dim;
    const int idx_kv_heads = model.indexer_kv_heads > 0 ? model.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int ple_embed_dim = model.ple_embed_dim > 0 ? model.ple_embed_dim : k_ple_embed_dim;

    std::vector<lora::Linear> out;
    out.reserve(static_cast<std::size_t>(m.num_layers) * 16 + 8);
    if (!is_embed_host || m.head_name == m.embed_name) {
        out.push_back({m.embed_name, vocab, hidden});
    }
    if (m.head_name != m.embed_name) {
        out.push_back({m.head_name, vocab, hidden});
    }
    if (m.is_gguf) {
        out.push_back({"output_hc_up.weight", hc_dim, m.hc_lowrank});
        out.push_back({"output_hc_down.weight", m.hc_lowrank, hc_dim});
    } else {
        out.push_back({m.hf_prefix + "hyper_connection_mixer.input_mix_weight_up.weight", hc_dim,
                       m.hc_lowrank});
        out.push_back({m.hf_prefix + "hyper_connection_mixer.input_mix_weight_down.weight",
                       m.hc_lowrank, hc_dim});
    }

    for (int il = 0; il < m.num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
        auto add_hc = [&](std::string_view g_pfx, std::string_view h_pfx) {
            if (m.is_gguf) {
                const std::string p = gp + std::string(g_pfx);
                out.push_back({p + "_up.weight", hc_dim, m.hc_lowrank});
                if (m.bundle->contains(p + "_down_inject.weight")) {
                    out.push_back({p + "_down_inject.weight", m.hc_lowrank + hc_count, hc_dim});
                } else {
                    out.push_back({p + "_down.weight", m.hc_lowrank, hc_dim});
                    out.push_back({p + "_inject.weight", hc_count, hc_dim});
                }
            } else {
                const std::string p = hp + std::string(h_pfx) + ".";
                out.push_back({p + "input_mix_weight_up.weight", hc_dim, m.hc_lowrank});
                out.push_back({p + "input_mix_weight_down.weight", m.hc_lowrank, hc_dim});
                out.push_back({p + "block_inject_weight.weight", hc_count, hc_dim});
            }
        };
        add_hc("hc_attn", "attn_hyper_connection");
        add_hc("hc_ffn", "mlp_hyper_connection");

        if (is_full_attn(il, m.full_iv)) {
            if (m.is_gguf) {
                if (m.bundle->contains(gp + "attn_qkv.weight")) {
                    out.push_back({gp + "attn_qkv.weight", m.q_rows + 2 * m.kv_rows, hidden});
                } else {
                    out.push_back({gp + "attn_q.weight", m.q_rows, hidden});
                    out.push_back({gp + "attn_k.weight", m.kv_rows, hidden});
                    out.push_back({gp + "attn_v.weight", m.kv_rows, hidden});
                }
                out.push_back({gp + "attn_output.weight", hidden, q_heads * head_dim});
                out.push_back({gp + "indexer.q_proj.weight", m.idx_q_rows, hidden});
                out.push_back({gp + "indexer.k_proj.weight", idx_kv_heads * idx_hd, hidden});
            } else {
                const std::string ap = hp + "self_attn.";
                out.push_back({ap + "q_proj.weight", m.q_rows, hidden});
                out.push_back({ap + "k_proj.weight", m.kv_rows, hidden});
                out.push_back({ap + "v_proj.weight", m.kv_rows, hidden});
                out.push_back({ap + "o_proj.weight", hidden, q_heads * head_dim});
                out.push_back({ap + "indexer.index_qk_proj.weight",
                               m.idx_q_rows + idx_kv_heads * idx_hd, hidden});
            }
        } else {
            if (m.is_gguf) {
                if (m.bundle->contains(gp + "attn_qkv_gate.weight")) {
                    out.push_back({gp + "attn_qkv_gate.weight", m.gdn_qkv_dim + m.gdn_val_dim, hidden});
                } else {
                    out.push_back({gp + "attn_qkv.weight", m.gdn_qkv_dim, hidden});
                    out.push_back({gp + "attn_gate.weight", m.gdn_val_dim, hidden});
                }
                if (m.bundle->contains(gp + "ssm_beta_alpha.weight")) {
                    out.push_back({gp + "ssm_beta_alpha.weight", 2 * m.gdn_v_heads, hidden});
                } else {
                    out.push_back({gp + "ssm_beta.weight", m.gdn_v_heads, hidden});
                    out.push_back({gp + "ssm_alpha.weight", m.gdn_v_heads, hidden});
                }
                out.push_back({gp + "ssm_out.weight", hidden, m.gdn_val_dim});
            } else {
                const std::string lp = hp + "linear_attn.";
                out.push_back({lp + "in_proj_qkv.weight", m.gdn_qkv_dim, hidden});
                out.push_back({lp + "in_proj_z.weight", m.gdn_val_dim, hidden});
                out.push_back({lp + "in_proj_b.weight", m.gdn_v_heads, hidden});
                out.push_back({lp + "in_proj_a.weight", m.gdn_v_heads, hidden});
                out.push_back({lp + "out_proj.weight", hidden, m.gdn_val_dim});
            }
        }

        if (il == model.ple_layer_idx) {
            if (m.is_gguf && m.bundle->contains(gp + "ple_key.weight")) {
                out.push_back({gp + "ple_key.weight", hc_dim, ple_embed_dim});
                out.push_back({gp + "ple_value.weight", hidden, ple_embed_dim});
            } else if (!m.is_gguf && has_hf_linear(*m.bundle, hp + "ple.key_proj.weight")) {
                out.push_back({hp + "ple.key_proj.weight", hc_dim, ple_embed_dim});
                out.push_back({hp + "ple.value_proj.weight", hidden, ple_embed_dim});
            }
        }

        if (m.is_gguf) {
            out.push_back({gp + "ffn_gate_shexp.weight", sh_inter, hidden});
            out.push_back({gp + "ffn_up_shexp.weight", sh_inter, hidden});
            out.push_back({gp + "ffn_down_shexp.weight", hidden, sh_inter});
            out.push_back({gp + "ffn_gate_inp_shexp.weight", 1, hidden});
            if (model.experts > 0 && model.inter_size > 0) {
                out.push_back({gp + "ffn_down_exps.weight", hidden, model.inter_size, 0, false,
                               model.experts});
            }
        } else {
            const std::string mp = hp + "mlp.";
            out.push_back({mp + "shared_expert.gate_proj.weight", sh_inter, hidden});
            out.push_back({mp + "shared_expert.up_proj.weight", sh_inter, hidden});
            out.push_back({mp + "shared_expert.down_proj.weight", hidden, sh_inter});
            out.push_back({mp + "shared_expert_gate.weight", 1, hidden});
        }
    }
    return out;
}



class Loader {
  public:
    Loader(const checkpoint::Bundle& bundle, cuda::Uploader& uploader, cuda::Heap& heap,
           Stream stream, weights::DenseFormat target_dense,
           weights::Exl3DenseMode exl3_dense_mode = weights::Exl3DenseMode::native,
           bool dense_fp8_repack = false)
        : bundle_(bundle),
          uploader_(uploader),
          heap_(heap),
          stream_(stream),
          target_dense_(target_dense),
          exl3_dense_mode_(exl3_dense_mode),
          dense_fp8_repack_(dense_fp8_repack),
          is_gguf_(bundle.container() == weights::Container::gguf) {
        if (!is_gguf_) {
            if (bundle_.contains("model.language_model.embed_tokens.weight")) {
                hf_prefix_ = "model.language_model.";
            } else {
                hf_prefix_ = "model.";
            }
        }
    }

    bool is_gguf() const noexcept { return is_gguf_; }
    void set_lora(const lora::Stack* lora) noexcept { lora_ = lora; }
    bool has_lora(std::string_view name) const noexcept {
        return lora_ != nullptr && lora::has_entries(*lora_, lora::Apply::fold, name);
    }
    int lora_tensors() const noexcept { return lora_tensors_; }
    int lora_expert_tensors() const noexcept { return lora_expert_tensors_; }
    std::size_t lora_bytes() const noexcept { return lora_bytes_; }
    const std::unordered_set<std::string>& lora_applied_targets() const noexcept {
        return lora_applied_;
    }
    kernels::moe::ExpertLora load_experts_lora(int layer, int expected_out_rows) {
        kernels::moe::ExpertLora out{};
        if (lora_ == nullptr) return out;
        const std::string key = "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
        if (!has_lora(key)) return out;
        const std::size_t bytes = lora::moe_factor_bytes(*lora_, lora::Apply::fold, key);
        if (bytes == 0) return out;
        void* mem = heap_.alloc(bytes, 256);
        const std::vector<lora::MoeFactors> items =
            lora::read_moe_factors(*lora_, lora::Apply::fold, key, mem, stream_, &uploader_);
        SEPPIA_CHECK(items.size() <=
                         static_cast<std::size_t>(kernels::moe::ExpertLora::k_max_adapters),
                     "qwen4 load: too many stacked MoE LoRA adapters on " + key);
        for (const lora::MoeFactors& mf : items) {
            SEPPIA_CHECK(mf.row_offset == 0 && mf.out_rows == expected_out_rows,
                         "qwen4 load: sliced MoE LoRA rows unsupported on " + key);
            out.w2[out.n_w2++] = kernels::moe::LoraProj{
                mf.a, mf.b, mf.a_experts, mf.b_experts, mf.rank, mf.scale};
        }
        lora_applied_.insert(std::string(lora::strip_prefixes(key)));
        lora_bytes_ += bytes;
        lora_expert_tensors_ += static_cast<int>(items.size());
        return out;
    }
    const std::string& hf_prefix() const noexcept { return hf_prefix_; }
    const checkpoint::Bundle& bundle() const noexcept { return bundle_; }
    weights::Exl3DenseMode exl3_dense_mode() const noexcept { return exl3_dense_mode_; }

    ~Loader() noexcept {
        if (quant_stage_ || q8_stage_ || exl3_stage_ || exl3_f32_stage_ || exl3_bad_cnt_ ||
            lora_wbf_stage_ || lora_raw_stage_ || lora_factor_stage_ || lora_fold_scratch_ ||
            mixed_stage_) {
            cuda::drain_teardown(stream_);
        }
    }

    void release_scratch() noexcept {
        quant_stage_.reset();
        fp8_raw_stage_.reset();
        q8_stage_.reset();
        q8_stage_used_ = 0;
        exl3_stage_.reset();
        exl3_stage_used_ = 0;
        exl3_f32_stage_.reset();
        exl3_bad_cnt_.reset();
        lora_wbf_stage_.reset();
        lora_raw_stage_.reset();
        lora_factor_stage_.reset();
        lora_fold_scratch_.reset();
        mixed_stage_.reset();
        nvfp4_raw_.clear();
        nvfp4_raw_.shrink_to_fit();
        nvfp4_pack_codes_.clear();
        nvfp4_pack_codes_.shrink_to_fit();
        nvfp4_pack_scales_.clear();
        nvfp4_pack_scales_.shrink_to_fit();
        exl3_suh_buf_.clear();
        exl3_suh_buf_.shrink_to_fit();
    }

    int mixed_gate_up_layers() const noexcept { return mixed_gate_up_layers_; }
    weights::DenseFormat target_dense() const noexcept { return target_dense_; }
    std::size_t mixed_gate_up_bytes() const noexcept { return mixed_gate_up_bytes_; }
    int fp8_repack_count() const noexcept { return fp8_repack_count_; }
    std::size_t fp8_repack_bytes() const noexcept { return fp8_repack_bytes_; }

    int exl3_dense_count() const noexcept { return exl3_dense_count_; }
    int exl3_transcoded_count() const noexcept { return exl3_transcoded_count_; }
    int exl3_stacked_hc_di() const noexcept { return exl3_stacked_hc_di_; }
    int exl3_stacked_qkv_z() const noexcept { return exl3_stacked_qkv_z_; }
    int exl3_stacked_ba() const noexcept { return exl3_stacked_ba_; }
    int exl3_stacked_qsa_qkv() const noexcept { return exl3_stacked_qsa_qkv_; }
    int exl3_moe_layers() const noexcept { return exl3_moe_layers_; }
    int exl3_shared_suh_layers() const noexcept { return exl3_shared_suh_layers_; }
    int exl3_stripped_moe_layers() const noexcept { return exl3_stripped_moe_layers_; }
    std::size_t exl3_gpu_bytes() const noexcept { return exl3_gpu_bytes_; }
    std::size_t exl3_transcoded_bytes() const noexcept { return exl3_transcoded_bytes_; }

    uint32_t read_exl3_bad_count() const {
        if (!exl3_bad_cnt_) return 0u;
        uint32_t host_cnt = 0u;
        CUDA_CHECK(cudaMemcpyAsync(&host_cnt, exl3_bad_cnt_.data(), sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream_));
        cuda::sync_download(stream_);
        return host_cnt;
    }

    void flush() {
        host_stage_.flush_to(pending_, uploader_, stream_);
        if (!pending_host_reads_.empty()) {
            uploader_.read_host_batch(pending_host_reads_);
            pending_host_reads_.clear();
        }
        if (!pending_q8_.empty() || !pending_s8tc_.empty()) {
            const auto* base = static_cast<const std::byte*>(q8_stage_.data());
            for (const Q8SplitJob& j : pending_q8_) {
                kernels::dense::split_q8_0(base + j.src_off, j.num_blocks, j.dst_qs, j.dst_ds,
                                           stream_);
            }
            for (const S8tcRepackJob& j : pending_s8tc_) {
                kernels::dense::repack_to_s8tc(base + j.src_off, j.fmt, j.rows, j.cols, j.dst_tiles,
                                               stream_);
            }
            pending_q8_.clear();
            pending_s8tc_.clear();
            q8_stage_used_ = 0;
        }
        if (!pending_exl3_repack_.empty() || !pending_exl3_transcode_.empty()) {
            const auto* base = static_cast<const std::byte*>(exl3_stage_.data());
            for (const Exl3RepackJob& j : pending_exl3_repack_) {
                if (j.count > 1) {
                    kernels::dense::exl3_repack_strips_batched(base + j.src_off, j.dst, j.count,
                                                               j.rows, j.cols, j.bits, stream_);
                } else {
                    kernels::dense::exl3_repack_strips(base + j.src_off, j.dst, j.rows, j.cols,
                                                       j.bits, stream_);
                }
            }
            pending_exl3_repack_.clear();

            if (!pending_exl3_transcode_.empty()) {
                if (!exl3_bad_cnt_) {
                    exl3_bad_cnt_ = cuda::DeviceBuffer(256);
                    CUDA_CHECK(cudaMemsetAsync(exl3_bad_cnt_.data(), 0, sizeof(uint32_t), stream_));
                }
                auto* bad_ptr = static_cast<uint32_t*>(exl3_bad_cnt_.data());
                for (const Exl3TranscodeJob& j : pending_exl3_transcode_) {
                    if (j.is_bf16) {
                        kernels::dense::exl3_quant_bf16_to_split_q8_0(
                            base + j.tr_off, j.rows, j.cols, j.dst_data, j.dst_scales, bad_ptr,
                            stream_);
                    } else {
                        const std::size_t min_f32 =
                            std::size_t{128} * static_cast<std::size_t>(j.cols) * sizeof(float);
                        if (!exl3_f32_stage_ || exl3_f32_stage_.bytes() < min_f32) {
                            if (exl3_f32_stage_) cuda::sync_setup(stream_);
                            exl3_f32_stage_ = cuda::DeviceBuffer(
                                std::max(min_f32, std::size_t{4} << 20));
                        }
                        weights::Dense src{};
                        src.data = base + j.tr_off;
                        src.scales = base + j.suh_off;
                        src.zeros = base + j.svh_off;
                        src.rows = j.rows;
                        src.cols = j.cols;
                        src.group_elems = 128;
                        src.format = weights::DenseFormat::exl3;
                        src.exl3_bits = static_cast<uint8_t>(j.bits);
                        src.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
                        src.exl3_flags = 0u;
                        kernels::dense::exl3_transcode_dense_chunked(
                            src, j.dst_data, j.dst_scales,
                            static_cast<float*>(exl3_f32_stage_.data()), exl3_f32_stage_.bytes(),
                            bad_ptr, stream_);
                    }
                }
                pending_exl3_transcode_.clear();
            }
            exl3_stage_used_ = 0;
        }
    }

    void queue_host_slice(const checkpoint::TensorInfo& t, void* dst_host, std::size_t byte_off = 0,
                          std::size_t byte_len = 0) {
        const std::size_t n = byte_len == 0 ? (t.bytes - byte_off) : byte_len;
        SEPPIA_CHECK(byte_off <= t.bytes && n <= t.bytes - byte_off,
                     "qwen4 load: host read slice out of bounds");
        pending_host_reads_.push_back(cuda::HostReadSlice{
            t.mapped,
            t.file_offset + byte_off,
            n,
            dst_host,
            t.mapped ? nullptr : (t.data ? (t.data + byte_off) : nullptr),
        });
    }

    void queue_slice(const checkpoint::TensorInfo& t, void* dst, std::size_t byte_off = 0,
                     std::size_t byte_len = 0) {
        const std::size_t n = byte_len == 0 ? (t.bytes - byte_off) : byte_len;
        SEPPIA_CHECK(byte_off <= t.bytes && n <= t.bytes - byte_off,
                     "qwen4 load: upload slice out of bounds");
        pending_.push_back(cuda::UploadSlice{
            t.mapped,
            t.file_offset + byte_off,
            n,
            dst,
            t.mapped ? nullptr : (t.data ? (t.data + byte_off) : nullptr),
        });
    }

    void* raw_upload(const checkpoint::TensorInfo& t) {
        void* d = heap_.alloc(t.bytes, 256);
        queue_slice(t, d);
        return d;
    }

    const float* upload_f32(std::span<const float> vals) {
        return host_stage_.upload_f32(vals, heap_, uploader_, stream_);
    }

    const __nv_bfloat16* upload_bf16_from_f32(std::span<const float> vals) {
        return host_stage_.upload_bf16_from_f32<__nv_bfloat16>(vals, heap_, uploader_, stream_);
    }

    const float* norm_f32(std::string_view name, std::size_t expect_numel, bool add_one_hf) {
        std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(expect_numel == 0 || vals.size() == expect_numel,
                     "qwen4 load: norm numel mismatch for " + std::string(name));
        if (add_one_hf && !is_gguf_) {
            for (float& v : vals) v += 1.0f;
        }
        return upload_f32(vals);
    }

    const __nv_bfloat16* bf16_matrix(std::string_view name, int rows, int cols) {
        const checkpoint::TensorInfo& t = bundle_.require(name);
        const std::size_t expect_elems = static_cast<std::size_t>(rows) * cols;
        if (t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == expect_elems * sizeof(uint16_t),
                         "qwen4 load: bf16 matrix size mismatch for " + std::string(name));
            return static_cast<const __nv_bfloat16*>(raw_upload(t));
        }
        const std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(vals.size() == expect_elems,
                     "qwen4 load: bf16 matrix numel mismatch for " + std::string(name));
        return upload_bf16_from_f32(vals);
    }

    void verify_mcg_scalar(const checkpoint::TensorInfo& mcg_ti, std::string_view stem) {
        SEPPIA_CHECK(mcg_ti.storage == weights::Storage::i32 && mcg_ti.bytes == sizeof(uint32_t),
                     "qwen4 load: EXL3 mcg must be I32 scalar for " + std::string(stem));
        if (exl3_mcg_verified_) return;
        uint32_t val = 0;
        uploader_.read_host(&val, mcg_ti.mapped, mcg_ti.file_offset, sizeof(uint32_t),
                            mcg_ti.mapped ? nullptr : mcg_ti.data);
        SEPPIA_CHECK(val == weights::k_exl3_mcg_mult,
                     "qwen4 load: unexpected EXL3 mcg multiplier for " + std::string(stem));
        exl3_mcg_verified_ = true;
    }

    weights::Dense dense_exl3(std::string_view stem, int rows, int cols) {
        const std::string s(stem);
        const checkpoint::TensorInfo& tr = bundle_.require(s + ".trellis");
        const checkpoint::TensorInfo& suh = bundle_.require(s + ".suh");
        const checkpoint::TensorInfo& svh = bundle_.require(s + ".svh");
        const int bits = parse_exl3_trellis_bits(tr, rows, cols, stem);
        check_exl3_vec(suh, cols, s + ".suh");
        check_exl3_vec(svh, rows, s + ".svh");
        const weights::Exl3Codebook cb = detect_exl3_codebook(bundle_, stem);
        if (cb == weights::Exl3Codebook::mcg) {
            verify_mcg_scalar(bundle_.require(s + ".mcg"), stem);
        }
        void* d_tr = nullptr;
        uint8_t flags = 0;
        if (model::is_supported_exl3_bits(bits)) {
            d_tr = heap_.alloc(tr.bytes, 256);
            const std::size_t aligned_need = math::align_up(tr.bytes, std::size_t{256});
            if (aligned_need > k_exl3_batch_bytes) {
                cuda::DeviceBuffer temp_stage(aligned_need);
                const cuda::UploadSlice sl{tr.mapped, tr.file_offset, tr.bytes, temp_stage.data(),
                                           tr.mapped ? nullptr : tr.data};
                uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
                kernels::dense::exl3_repack_strips(temp_stage.data(), d_tr, rows, cols, bits,
                                                   stream_);
                cuda::sync_setup(stream_);
            } else {
                if (!exl3_stage_) {
                    exl3_stage_ = cuda::DeviceBuffer(k_exl3_batch_bytes);
                } else if (exl3_stage_used_ + aligned_need > exl3_stage_.bytes()) {
                    flush();
                }
                auto* stage_dst = static_cast<std::byte*>(exl3_stage_.data()) + exl3_stage_used_;
                queue_slice(tr, stage_dst);
                pending_exl3_repack_.push_back(
                    Exl3RepackJob{exl3_stage_used_, d_tr, rows, cols, bits});
                exl3_stage_used_ += aligned_need;
            }
            flags = weights::k_exl3_flag_strips;
        } else {
            d_tr = raw_upload(tr);
        }
        void* d_suh = raw_upload(suh);
        void* d_svh = raw_upload(svh);
        ++exl3_dense_count_;
        exl3_gpu_bytes_ += math::align_up(tr.bytes, std::size_t{256}) +
                           math::align_up(suh.bytes, std::size_t{256}) +
                           math::align_up(svh.bytes, std::size_t{256});
        weights::Dense out{};
        out.data = d_tr;
        out.scales = d_suh;
        out.zeros = d_svh;
        out.row_map = nullptr;
        out.rows = rows;
        out.cols = cols;
        out.group_elems = 128;
        out.format = weights::DenseFormat::exl3;
        out.exl3_bits = static_cast<uint8_t>(bits);
        out.exl3_codebook = static_cast<uint8_t>(cb);
        out.exl3_flags = flags;
        return out;
    }

    std::size_t reserve_exl3_stage(std::size_t bytes) {
        const std::size_t need = math::align_up(bytes, std::size_t{256});
        SEPPIA_CHECK(need <= k_exl3_batch_bytes,
                     "qwen4 load: EXL3 staging request exceeds 64 MiB batch buffer");
        if (!exl3_stage_) {
            exl3_stage_ = cuda::DeviceBuffer(k_exl3_batch_bytes);
        } else if (exl3_stage_used_ + need > exl3_stage_.bytes()) {
            flush();
        }
        const std::size_t off = exl3_stage_used_;
        exl3_stage_used_ += need;
        return off;
    }

    void queue_exl3_transcode_slice(std::string_view stem, int rows, int cols,
                                    std::byte* base_data, std::byte* base_scales, int row_offset) {
        const std::string s(stem);
        const checkpoint::TensorInfo& tr = bundle_.require(s + ".trellis");
        const checkpoint::TensorInfo& suh = bundle_.require(s + ".suh");
        const checkpoint::TensorInfo& svh = bundle_.require(s + ".svh");
        const int bits = parse_exl3_trellis_bits(tr, rows, cols, stem);
        SEPPIA_CHECK(bits == 4 || bits == 8,
                     "qwen4 load: EXL3 transcode requires 4-bit or 8-bit trellis for " + s);
        check_exl3_vec(suh, cols, s + ".suh");
        check_exl3_vec(svh, rows, s + ".svh");
        const weights::Exl3Codebook cb = detect_exl3_codebook(bundle_, stem);
        SEPPIA_CHECK(cb == weights::Exl3Codebook::mcg,
                     "qwen4 load: EXL3 transcode requires MCG codebook for " + s);
        verify_mcg_scalar(bundle_.require(s + ".mcg"), stem);
        SEPPIA_CHECK((rows % 128) == 0 && (cols % 128) == 0,
                     "qwen4 load: EXL3 transcode requires 128-aligned shape for " + s);

        const std::size_t tr_a = math::align_up(tr.bytes, std::size_t{256});
        const std::size_t suh_a = math::align_up(suh.bytes, std::size_t{256});
        const std::size_t svh_a = math::align_up(svh.bytes, std::size_t{256});
        const std::size_t base_off = reserve_exl3_stage(tr_a + suh_a + svh_a);
        auto* st_ptr = static_cast<std::byte*>(exl3_stage_.data());
        queue_slice(tr, st_ptr + base_off);
        queue_slice(suh, st_ptr + base_off + tr_a);
        queue_slice(svh, st_ptr + base_off + tr_a + suh_a);

        std::byte* dst_d = base_data + static_cast<std::size_t>(row_offset) * cols;
        std::byte* dst_s =
            base_scales + static_cast<std::size_t>(row_offset) * (cols / 32) * sizeof(uint16_t);
        pending_exl3_transcode_.push_back(Exl3TranscodeJob{
            base_off, base_off + tr_a, base_off + tr_a + suh_a, dst_d, dst_s, rows, cols, bits,
            false});
        ++exl3_transcoded_count_;
    }

    void queue_bf16_to_q8_slice(std::string_view name, int rows, int cols, std::byte* base_data,
                                std::byte* base_scales, int row_offset) {
        const checkpoint::TensorInfo& ti = bundle_.require(name);
        const std::size_t elems = static_cast<std::size_t>(rows) * cols;
        const std::size_t bf_bytes = elems * sizeof(uint16_t);
        const std::size_t off = reserve_exl3_stage(bf_bytes);
        auto* st_dst = static_cast<std::byte*>(exl3_stage_.data()) + off;
        if (ti.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(ti.bytes == bf_bytes,
                         "qwen4 load: bf16 slice size mismatch for " + std::string(name));
            queue_slice(ti, st_dst);
        } else {
            const std::vector<float> vals = bundle_.read_f32(name);
            SEPPIA_CHECK(vals.size() == elems,
                         "qwen4 load: float slice numel mismatch for " + std::string(name));
            std::vector<uint16_t> bf(elems);
            for (std::size_t i = 0; i < elems; ++i) bf[i] = f32_to_bf16(vals[i]);
            host_stage_.stage_bytes(st_dst, bf.data(), bf_bytes, uploader_, stream_);
        }
        std::byte* dst_d = base_data + static_cast<std::size_t>(row_offset) * cols;
        std::byte* dst_s =
            base_scales + static_cast<std::size_t>(row_offset) * (cols / 32) * sizeof(uint16_t);
        pending_exl3_transcode_.push_back(
            Exl3TranscodeJob{off, 0, 0, dst_d, dst_s, rows, cols, 0, true});
    }

    weights::Dense alloc_transcoded_q8(int total_rows, int cols) {
        const std::size_t qs_b = static_cast<std::size_t>(total_rows) * cols;
        const std::size_t ds_b =
            static_cast<std::size_t>(total_rows) * (cols / 32) * sizeof(uint16_t);
        const std::size_t tot_b = qs_b + ds_b;
        auto* d = static_cast<std::byte*>(heap_.alloc(tot_b, 256));
        exl3_transcoded_bytes_ += math::align_up(tot_b, std::size_t{256});
        return weights::Dense{d, d + qs_b, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::q8_0};
    }

    weights::Dense dense_exl3_transcode(std::string_view stem, int rows, int cols) {
        weights::Dense out = alloc_transcoded_q8(rows, cols);
        queue_exl3_transcode_slice(stem, rows, cols,
                                   static_cast<std::byte*>(const_cast<void*>(out.data)),
                                   static_cast<std::byte*>(const_cast<void*>(out.scales)), 0);
        return out;
    }

    weights::Dense load_hc_down_inject_exl3_q8(std::string_view down_stem,
                                               std::string_view inject_name, int down_rows,
                                               int inject_rows, int cols) {
        weights::Dense out = alloc_transcoded_q8(down_rows + inject_rows, cols);
        auto* d = static_cast<std::byte*>(const_cast<void*>(out.data));
        auto* s = static_cast<std::byte*>(const_cast<void*>(out.scales));
        queue_exl3_transcode_slice(down_stem, down_rows, cols, d, s, 0);
        queue_bf16_to_q8_slice(inject_name, inject_rows, cols, d, s, down_rows);
        ++exl3_stacked_hc_di_;
        return out;
    }

    weights::Dense load_stacked_exl3_2(std::string_view stem_a, int rows_a,
                                       std::string_view stem_b, int rows_b, int cols) {
        weights::Dense out = alloc_transcoded_q8(rows_a + rows_b, cols);
        auto* d = static_cast<std::byte*>(const_cast<void*>(out.data));
        auto* s = static_cast<std::byte*>(const_cast<void*>(out.scales));
        queue_exl3_transcode_slice(stem_a, rows_a, cols, d, s, 0);
        queue_exl3_transcode_slice(stem_b, rows_b, cols, d, s, rows_a);
        ++exl3_stacked_qkv_z_;
        return out;
    }

    weights::Dense load_stacked_exl3_3(std::string_view stem_a, int rows_a,
                                       std::string_view stem_b, int rows_b,
                                       std::string_view stem_c, int rows_c, int cols) {
        weights::Dense out = alloc_transcoded_q8(rows_a + rows_b + rows_c, cols);
        auto* d = static_cast<std::byte*>(const_cast<void*>(out.data));
        auto* s = static_cast<std::byte*>(const_cast<void*>(out.scales));
        queue_exl3_transcode_slice(stem_a, rows_a, cols, d, s, 0);
        queue_exl3_transcode_slice(stem_b, rows_b, cols, d, s, rows_a);
        queue_exl3_transcode_slice(stem_c, rows_c, cols, d, s, rows_a + rows_b);
        ++exl3_stacked_qsa_qkv_;
        return out;
    }

    struct StackedPart {
        std::string_view name;
        int rows = 0;
    };

    bool can_stack_float(std::initializer_list<StackedPart> parts) const {
        for (const StackedPart& p : parts) {
            if (p.rows <= 0 || has_lora(p.name)) return false;
            const checkpoint::TensorInfo* ti = bundle_.find(p.name);
            if (ti == nullptr || !is_float_storage(ti->storage)) return false;
        }
        return parts.size() > 0;
    }

    weights::Dense load_stacked_float(std::initializer_list<StackedPart> parts, int cols,
                                      std::optional<weights::DenseFormat> force_fmt = std::nullopt) {
        int total_rows = 0;
        for (const StackedPart& p : parts) total_rows += p.rows;
        SEPPIA_CHECK(total_rows > 0 && cols > 0, "qwen4 load: invalid stacked float dims");
        const weights::DenseFormat req = force_fmt.value_or(target_dense_);
        const bool is_mxfp8 =
            (req == weights::DenseFormat::mxfp8) && total_rows >= 32 && (cols % 32) == 0;
        const bool quantize =
            is_mxfp8 || ((req == weights::DenseFormat::fp8 || req == weights::DenseFormat::int8) &&
                         total_rows >= 32 && (cols % 16) == 0);
        const std::size_t row_b = static_cast<std::size_t>(cols) * sizeof(uint16_t);
        const std::size_t elems =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);

        if (!quantize) {
            auto* d = static_cast<std::byte*>(heap_.alloc(elems * sizeof(uint16_t), 256));
            int r_off = 0;
            for (const StackedPart& p : parts) {
                const checkpoint::TensorInfo& ti = bundle_.require(p.name);
                std::byte* dst = d + static_cast<std::size_t>(r_off) * row_b;
                const std::size_t part_elems =
                    static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
                if (ti.storage == weights::Storage::bf16) {
                    SEPPIA_CHECK(ti.bytes == part_elems * sizeof(uint16_t),
                                 "qwen4 load: stacked bf16 size mismatch for " +
                                     std::string(p.name));
                    queue_slice(ti, dst);
                } else {
                    const std::vector<float> vals = bundle_.read_f32(p.name);
                    SEPPIA_CHECK(vals.size() == part_elems,
                                 "qwen4 load: stacked float numel mismatch for " +
                                     std::string(p.name));
                    host_stage_.upload_bf16_to(dst, vals, uploader_, stream_);
                }
                r_off += p.rows;
            }
            return weights::Dense{d, nullptr, nullptr, nullptr, total_rows, cols, 0,
                                  weights::DenseFormat::bf16};
        }

        const std::size_t stage_bytes = elems * sizeof(uint16_t);
        auto upload_stage = [&](void* stage_ptr) {
            auto* base = static_cast<std::byte*>(stage_ptr);
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(parts.size());
            int r_off = 0;
            for (const StackedPart& p : parts) {
                const checkpoint::TensorInfo& ti = bundle_.require(p.name);
                std::byte* dst = base + static_cast<std::size_t>(r_off) * row_b;
                const std::size_t part_elems =
                    static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
                if (ti.storage == weights::Storage::bf16) {
                    SEPPIA_CHECK(ti.bytes == part_elems * sizeof(uint16_t),
                                 "qwen4 load: stacked bf16 size mismatch for " +
                                     std::string(p.name));
                    slices.push_back(cuda::UploadSlice{ti.mapped, ti.file_offset, ti.bytes, dst,
                                                       ti.mapped ? nullptr : ti.data});
                } else {
                    const std::vector<float> vals = bundle_.read_f32(p.name);
                    SEPPIA_CHECK(vals.size() == part_elems,
                                 "qwen4 load: stacked quantize numel mismatch for " +
                                     std::string(p.name));
                    host_stage_.upload_bf16_to(dst, vals, uploader_, stream_);
                }
                r_off += p.rows;
            }
            if (!slices.empty()) {
                uploader_.upload(std::span<const cuda::UploadSlice>(slices.data(), slices.size()),
                                 stream_);
            }
            host_stage_.flush(uploader_, stream_);
        };

        void* q_dev = heap_.alloc(elems, 256);
        const std::size_t sc_bytes =
            is_mxfp8 ? (elems / 32u) : (static_cast<std::size_t>(total_rows) * sizeof(float));
        void* sc_dev = heap_.alloc(sc_bytes, 256);
        const bool want_swz = is_mxfp8 && total_rows >= 64 && (total_rows % 16) == 0 && cols >= 256;
        void* sc_swz =
            want_swz
                ? heap_.alloc(kernels::dense::mxfp8_swizzled_scale_bytes(total_rows, cols), 256)
                : nullptr;
        auto run_quant = [&](const void* stage_ptr) {
            if (is_mxfp8) {
                kernels::dense::quantize_mxfp8_rows(stage_ptr, total_rows, total_rows, cols,
                                                    static_cast<uint8_t*>(q_dev),
                                                    static_cast<uint8_t*>(sc_dev),
                                                    static_cast<uint8_t*>(sc_swz), stream_);
            } else if (req == weights::DenseFormat::int8) {
                kernels::dense::quantize_int8_rows(stage_ptr, total_rows, cols, q_dev,
                                                   static_cast<float*>(sc_dev), stream_);
            } else {
                kernels::dense::quantize_fp8_rows(stage_ptr, total_rows, cols, q_dev,
                                                  static_cast<float*>(sc_dev), stream_);
            }
        };

        if (stage_bytes <= k_quant_stage_retain_bytes) {
            if (quant_stage_.bytes() < stage_bytes) {
                if (quant_stage_) cuda::sync_setup(stream_);
                const std::size_t alloc_bytes = std::min(
                    k_quant_stage_retain_bytes, std::max(stage_bytes, std::size_t{32} << 20));
                quant_stage_ = cuda::DeviceBuffer(alloc_bytes);
            }
            upload_stage(quant_stage_.data());
            run_quant(quant_stage_.data());
        } else {
            cuda::DeviceBuffer temp_stage(stage_bytes);
            upload_stage(temp_stage.data());
            run_quant(temp_stage.data());
            cuda::sync_setup(stream_);
        }
        weights::Dense out{q_dev, sc_dev, nullptr, nullptr, total_rows, cols, 0, req};
        out.swizzled_scales = sc_swz;
        return out;
    }

    void note_exl3_stacked_ba() noexcept { ++exl3_stacked_ba_; }

    weights::Dense dense(std::string_view name, int rows, int cols,
                         std::optional<weights::DenseFormat> force_fmt = std::nullopt,
                         bool allow_exl3_transcode = true, bool allow_s8tc = true,
                         bool allow_fp8_repack = true) {
        if (has_lora(name)) {
            return dense_lora(name, rows, cols, force_fmt, allow_fp8_repack);
        }
        if (!is_gguf_ && !bundle_.contains(name)) {
            const std::string_view stem = lora::strip_weight_suffix(name);
            if (const auto ct = model::detect_ct_nvfp4(bundle_, stem); ct.has_value()) {
                SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % 16) == 0,
                             "qwen4 load: CT-NVFP4 dense requires cols % 16 == 0 for " +
                                 std::string(name));
                const checkpoint::TensorInfo& tp = bundle_.require(ct->weight_packed);
                const checkpoint::TensorInfo& ts = bundle_.require(ct->weight_scale);
                const std::size_t expect_w =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);
                const std::size_t expect_s =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
                SEPPIA_CHECK(tp.bytes == expect_w && ts.bytes == expect_s,
                             "qwen4 load: CT-NVFP4 dense size mismatch for " + std::string(name));
                const std::vector<float> gs = bundle_.read_f32(ct->weight_global_scale);
                SEPPIA_CHECK(gs.size() == 1u && std::isfinite(gs[0]) && gs[0] > 0.0f,
                             "qwen4 load: invalid CT-NVFP4 weight_global_scale for " +
                                 std::string(name));
                void* d_ptr = raw_upload(tp);
                void* sc_ptr = raw_upload(ts);
                weights::Dense out{};
                out.data = d_ptr;
                out.scales = sc_ptr;
                out.rows = rows;
                out.cols = cols;
                out.format = weights::DenseFormat::nvfp4;
                out.global_scale = 1.0f / gs[0];
                return out;
            }
            if (has_exl3_module(bundle_, stem)) {
                if (allow_exl3_transcode && exl3_dense_mode_ == weights::Exl3DenseMode::q8_0) {
                    const std::string stem_s(stem);
                    const std::size_t need =
                        math::align_up(bundle_.require(stem_s + ".trellis").bytes,
                                       std::size_t{256}) +
                        math::align_up(bundle_.require(stem_s + ".suh").bytes, std::size_t{256}) +
                        math::align_up(bundle_.require(stem_s + ".svh").bytes, std::size_t{256});
                    if ((rows % 128) == 0 && (cols % 128) == 0 && need <= k_exl3_batch_bytes) {
                        return dense_exl3_transcode(stem, rows, cols);
                    }
                }
                return dense_exl3(stem, rows, cols);
            }
        }
        const checkpoint::TensorInfo& t = bundle_.require(name);
        if (!is_float_storage(t.storage)) {
            const auto fmt = model::storage_to_dense(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "qwen4 load: unsupported quantized dense format for " + std::string(name));
            if (dense_fp8_repack_ && allow_fp8_repack && force_fmt != weights::DenseFormat::bf16 &&
                weights::can_repack_dense_to_fp8(*fmt) && rows >= 32 && cols >= 16 &&
                (cols % 16) == 0) {
                const std::array<std::pair<const checkpoint::TensorInfo*, int>, 1> part{
                    std::pair{&t, rows}};
                if (const auto repacked = upload_fp8_repack(part, rows, cols, *fmt, t.bytes)) {
                    return *repacked;
                }
            }
            if (allow_s8tc && kernels::dense::s8tc_matrix_bytes(*fmt, rows, cols) > 0) {
                const std::array<std::pair<const checkpoint::TensorInfo*, int>, 1> part{
                    std::pair{&t, rows}};
                if (const auto packed = upload_s8tc(part, rows, cols, *fmt, t.bytes)) {
                    return *packed;
                }
            }
            if (*fmt == weights::DenseFormat::q8_0) {
                const std::array<std::pair<const checkpoint::TensorInfo*, int>, 1> part{
                    std::pair{&t, rows}};
                if (const auto split = upload_q8_split(part, rows, cols, t.bytes)) {
                    return *split;
                }
            }
            void* d = raw_upload(t);
            return weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
        }

        return load_stacked_float({{name, rows}}, cols, force_fmt);
    }

    void* acquire_stage(cuda::DeviceBuffer& retained, std::size_t need_bytes,
                        std::size_t cap_bytes, cuda::DeviceBuffer& temp_out) {
        const std::size_t aligned = math::align_up(need_bytes, std::size_t{256});
        if (aligned > cap_bytes) {
            temp_out = cuda::DeviceBuffer(aligned);
            return temp_out.data();
        }
        if (retained.bytes() < aligned) {
            if (retained) cuda::sync_setup(stream_);
            retained = cuda::DeviceBuffer(aligned);
        }
        return retained.data();
    }

    weights::Dense dense_lora(std::string_view name, int rows, int cols,
                              std::optional<weights::DenseFormat> force_fmt,
                              bool allow_fp8_repack = true) {
        const std::string nm(name);
        SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % 32) == 0,
                     "qwen4 load: LoRA target needs cols % 32 == 0: " + nm);
        const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const std::size_t wbf_bytes = elems * sizeof(uint16_t);
        cuda::DeviceBuffer temp_wbf;
        cuda::DeviceBuffer temp_raw;
        cuda::DeviceBuffer temp_fac;
        void* wbf_ptr = acquire_stage(lora_wbf_stage_, wbf_bytes, k_quant_stage_retain_bytes, temp_wbf);

        bool float_base = false;
        if (!is_gguf_ && !bundle_.contains(name)) {
            const std::string_view stem = lora::strip_weight_suffix(name);
            SEPPIA_CHECK(has_exl3_module(bundle_, stem),
                         "qwen4 load: missing LoRA base tensor " + nm);
            const std::string s(stem);
            const checkpoint::TensorInfo& tr = bundle_.require(s + ".trellis");
            const checkpoint::TensorInfo& suh = bundle_.require(s + ".suh");
            const checkpoint::TensorInfo& svh = bundle_.require(s + ".svh");
            const int bits = parse_exl3_trellis_bits(tr, rows, cols, stem);
            check_exl3_vec(suh, cols, s + ".suh");
            check_exl3_vec(svh, rows, s + ".svh");
            const weights::Exl3Codebook cb = detect_exl3_codebook(bundle_, stem);
            if (cb == weights::Exl3Codebook::mcg) {
                verify_mcg_scalar(bundle_.require(s + ".mcg"), stem);
            }
            const std::size_t tr_a = math::align_up(tr.bytes, std::size_t{256});
            const std::size_t suh_a = math::align_up(suh.bytes, std::size_t{256});
            const std::size_t svh_a = math::align_up(svh.bytes, std::size_t{256});
            auto* raw_base = static_cast<std::byte*>(
                acquire_stage(lora_raw_stage_, tr_a + suh_a + svh_a, k_quant_stage_retain_bytes,
                              temp_raw));
            const std::array<cuda::UploadSlice, 3> slices{
                cuda::UploadSlice{tr.mapped, tr.file_offset, tr.bytes, raw_base,
                                  tr.mapped ? nullptr : tr.data},
                cuda::UploadSlice{suh.mapped, suh.file_offset, suh.bytes, raw_base + tr_a,
                                  suh.mapped ? nullptr : suh.data},
                cuda::UploadSlice{svh.mapped, svh.file_offset, svh.bytes, raw_base + tr_a + suh_a,
                                  svh.mapped ? nullptr : svh.data},
            };
            uploader_.upload(slices, stream_);
            weights::Dense src{};
            src.data = raw_base;
            src.scales = raw_base + tr_a;
            src.zeros = raw_base + tr_a + suh_a;
            src.rows = rows;
            src.cols = cols;
            src.group_elems = 128;
            src.format = weights::DenseFormat::exl3;
            src.exl3_bits = static_cast<uint8_t>(bits);
            src.exl3_codebook = static_cast<uint8_t>(cb);
            kernels::dense::dequant_rows(src, wbf_ptr, stream_);
        } else {
            const checkpoint::TensorInfo& t = bundle_.require(name);
            float_base = is_float_storage(t.storage);
            if (float_base) {
                if (t.storage == weights::Storage::bf16) {
                    SEPPIA_CHECK(t.bytes == wbf_bytes,
                                 "qwen4 load: bf16 LoRA base size mismatch for " + nm);
                    const cuda::UploadSlice sl{t.mapped, t.file_offset, t.bytes, wbf_ptr,
                                               t.mapped ? nullptr : t.data};
                    uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
                } else {
                    const std::vector<float> vals = bundle_.read_f32(name);
                    SEPPIA_CHECK(vals.size() == elems,
                                 "qwen4 load: float LoRA base numel mismatch for " + nm);
                    host_stage_.upload_bf16_to(wbf_ptr, vals, uploader_, stream_);
                }
            } else {
                const auto fmt = model::storage_to_dense(t.storage);
                SEPPIA_CHECK(fmt.has_value(), "qwen4 load: unsupported LoRA base format for " + nm);
                const std::size_t raw_a = math::align_up(t.bytes, std::size_t{256});
                const std::size_t split_a =
                    (*fmt == weights::DenseFormat::q8_0)
                        ? math::align_up(elems + (elems / 32) * sizeof(uint16_t), std::size_t{256})
                        : 0;
                auto* raw_base = static_cast<std::byte*>(
                    acquire_stage(lora_raw_stage_, raw_a + split_a, k_quant_stage_retain_bytes,
                                  temp_raw));
                const cuda::UploadSlice sl{t.mapped, t.file_offset, t.bytes, raw_base,
                                           t.mapped ? nullptr : t.data};
                uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
                weights::Dense src{raw_base, nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
                if (*fmt == weights::DenseFormat::q8_0) {
                    const std::size_t n_blk = elems / 32;
                    SEPPIA_CHECK(t.bytes == n_blk * 34,
                                 "qwen4 load: q8_0 LoRA base size mismatch for " + nm);
                    std::byte* qs = raw_base + raw_a;
                    kernels::dense::split_q8_0(raw_base, n_blk, qs, qs + elems, stream_);
                    src = weights::Dense{qs, qs + elems, nullptr, nullptr, rows, cols, 0,
                                         weights::DenseFormat::q8_0};
                }
                kernels::dense::dequant_rows(src, wbf_ptr, stream_);
            }
        }

        const std::size_t fac_bytes = lora::factor_bytes(*lora_, lora::Apply::fold, name);
        void* fac_ptr = acquire_stage(lora_factor_stage_, fac_bytes, k_quant_stage_retain_bytes,
                                      temp_fac);
        const std::vector<lora::Factors> factors =
            lora::read_factors(*lora_, lora::Apply::fold, name, fac_ptr, stream_, &uploader_);
        if (!lora_fold_scratch_) {
            lora_fold_scratch_ = cuda::DeviceBuffer(k_lora_fold_scratch_bytes);
        }
        lora::fold_bf16(wbf_ptr, rows, cols, factors, stream_, lora_fold_scratch_.data(),
                        lora_fold_scratch_.bytes());

        weights::Dense out{};
        if (!float_base && force_fmt != weights::DenseFormat::bf16 && dense_fp8_repack_ &&
            allow_fp8_repack && rows >= 32 && (cols % 16) == 0) {
            void* q_dev = heap_.alloc(elems, 256);
            void* sc_dev = heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float), 256);
            kernels::dense::quantize_fp8_rows(wbf_ptr, rows, cols, q_dev,
                                              static_cast<float*>(sc_dev), stream_);
            out = weights::Dense{q_dev, sc_dev, nullptr, nullptr, rows, cols, 0,
                                 weights::DenseFormat::fp8};
            const std::size_t bytes = elems + static_cast<std::size_t>(rows) * sizeof(float);
            lora_bytes_ += bytes;
            ++fp8_repack_count_;
            fp8_repack_bytes_ += bytes;
        } else if (!float_base && force_fmt != weights::DenseFormat::bf16) {
            const std::size_t qs_b = elems;
            const std::size_t ds_b = (elems / 32) * sizeof(uint16_t);
            auto* d = static_cast<std::byte*>(heap_.alloc(qs_b + ds_b, 256));
            if (!exl3_bad_cnt_) {
                exl3_bad_cnt_ = cuda::DeviceBuffer(256);
                CUDA_CHECK(cudaMemsetAsync(exl3_bad_cnt_.data(), 0, sizeof(uint32_t), stream_));
            }
            kernels::dense::exl3_quant_bf16_to_split_q8_0(
                wbf_ptr, rows, cols, d, d + qs_b, static_cast<uint32_t*>(exl3_bad_cnt_.data()),
                stream_);
            out = weights::Dense{d, d + qs_b, nullptr, nullptr, rows, cols, 0,
                                 weights::DenseFormat::q8_0};
            lora_bytes_ += qs_b + ds_b;
        } else {
            const weights::DenseFormat req = force_fmt.value_or(target_dense_);
            const bool is_mxfp8 =
                (req == weights::DenseFormat::mxfp8) && rows >= 32 && (cols % 32) == 0;
            const bool quantize =
                is_mxfp8 || ((req == weights::DenseFormat::fp8 || req == weights::DenseFormat::int8) &&
                             rows >= 32 && (cols % 16) == 0);
            if (quantize) {
                void* q_dev = heap_.alloc(elems, 256);
                const std::size_t sc_bytes =
                    is_mxfp8 ? (elems / 32u)
                             : (static_cast<std::size_t>(rows) * sizeof(float));
                void* sc_dev = heap_.alloc(sc_bytes, 256);
                const bool want_swz =
                    is_mxfp8 && rows >= 64 && (rows % 16) == 0 && cols >= 256;
                const std::size_t swz_bytes =
                    want_swz ? kernels::dense::mxfp8_swizzled_scale_bytes(rows, cols) : 0u;
                void* sc_swz = want_swz ? heap_.alloc(swz_bytes, 256) : nullptr;
                if (is_mxfp8) {
                    kernels::dense::quantize_mxfp8_rows(wbf_ptr, rows, rows, cols,
                                                        static_cast<uint8_t*>(q_dev),
                                                        static_cast<uint8_t*>(sc_dev),
                                                        static_cast<uint8_t*>(sc_swz), stream_);
                } else if (req == weights::DenseFormat::int8) {
                    kernels::dense::quantize_int8_rows(wbf_ptr, rows, cols, q_dev,
                                                       static_cast<float*>(sc_dev), stream_);
                } else {
                    kernels::dense::quantize_fp8_rows(wbf_ptr, rows, cols, q_dev,
                                                      static_cast<float*>(sc_dev), stream_);
                }
                out = weights::Dense{q_dev, sc_dev, nullptr, nullptr, rows, cols, 0, req};
                out.swizzled_scales = sc_swz;
                lora_bytes_ += elems + sc_bytes + swz_bytes;
            } else {
                void* d = heap_.alloc(wbf_bytes, 256);
                CUDA_CHECK(cudaMemcpyAsync(d, wbf_ptr, wbf_bytes, cudaMemcpyDeviceToDevice, stream_));
                out = weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0,
                                     weights::DenseFormat::bf16};
                lora_bytes_ += wbf_bytes;
            }
        }
        if (temp_wbf || temp_raw || temp_fac) cuda::sync_setup(stream_);
        lora_applied_.insert(std::string(lora::strip_prefixes(name)));
        ++lora_tensors_;
        return out;
    }

    std::optional<weights::Dense> upload_s8tc(
        std::span<const std::pair<const checkpoint::TensorInfo*, int>> parts, int total_rows,
        int cols, weights::DenseFormat fmt, std::size_t total_bytes) {
        const std::size_t dst_bytes = kernels::dense::s8tc_matrix_bytes(fmt, total_rows, cols);
        if (dst_bytes == 0 || (cols % 256) != 0) return std::nullopt;
        for (const auto& [tp, rp] : parts) {
            if (tp == nullptr || (tp->mapped == nullptr && tp->data == nullptr) || rp < 0) {
                return std::nullopt;
            }
        }
        void* dst = heap_.alloc(dst_bytes, 256);
        const std::size_t aligned_need = math::align_up(total_bytes, std::size_t{256});

        if (aligned_need > k_q8_batch_bytes) {
            cuda::DeviceBuffer temp_stage(aligned_need);
            auto* dst_base = static_cast<std::byte*>(temp_stage.data());
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(parts.size());
            std::size_t part_off = 0;
            for (const auto& [tp, rp] : parts) {
                slices.push_back(cuda::UploadSlice{
                    tp->mapped,
                    tp->file_offset,
                    tp->bytes,
                    dst_base + part_off,
                    tp->mapped ? nullptr : tp->data,
                });
                part_off += tp->bytes;
            }
            uploader_.upload(slices, stream_);
            kernels::dense::repack_to_s8tc(temp_stage.data(), fmt, total_rows, cols, dst, stream_);
            cuda::sync_setup(stream_);
            return weights::Dense{dst, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt, 0, 0,
                                  0, weights::DenseLayout::s8tc_16x32};
        }

        if (!q8_stage_) {
            q8_stage_ = cuda::DeviceBuffer(k_q8_batch_bytes);
        } else if (q8_stage_used_ + aligned_need > q8_stage_.bytes()) {
            flush();
        }
        auto* dst_base = static_cast<std::byte*>(q8_stage_.data()) + q8_stage_used_;
        std::size_t part_off = 0;
        for (const auto& [tp, rp] : parts) {
            queue_slice(*tp, dst_base + part_off);
            part_off += tp->bytes;
        }
        pending_s8tc_.push_back(S8tcRepackJob{q8_stage_used_, fmt, total_rows, cols, dst});
        q8_stage_used_ += aligned_need;
        return weights::Dense{dst, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt, 0, 0, 0,
                              weights::DenseLayout::s8tc_16x32};
    }

    std::optional<weights::Dense> upload_q8_split(
        std::span<const std::pair<const checkpoint::TensorInfo*, int>> parts, int total_rows,
        int cols, std::size_t total_bytes) {
        if (total_rows < 1 || (cols % 32) != 0) return std::nullopt;
        const std::size_t n_blk =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 32);
        if (total_bytes != n_blk * 34) return std::nullopt;
        for (const auto& [tp, rp] : parts) {
            if (tp == nullptr || (tp->mapped == nullptr && tp->data == nullptr) || rp < 0) {
                return std::nullopt;
            }
        }
        const std::size_t qs_bytes = static_cast<std::size_t>(total_rows) * cols;
        void* d = heap_.alloc(total_bytes, 256);
        auto* ds_dst = static_cast<uint8_t*>(d) + qs_bytes;
        const std::size_t aligned_need = math::align_up(total_bytes, std::size_t{256});

        if (aligned_need > k_q8_batch_bytes) {
            cuda::DeviceBuffer temp_stage(aligned_need);
            auto* dst_base = static_cast<std::byte*>(temp_stage.data());
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(parts.size());
            std::size_t part_off = 0;
            for (const auto& [tp, rp] : parts) {
                slices.push_back(cuda::UploadSlice{
                    tp->mapped,
                    tp->file_offset,
                    tp->bytes,
                    dst_base + part_off,
                    tp->mapped ? nullptr : tp->data,
                });
                part_off += tp->bytes;
            }
            uploader_.upload(slices, stream_);
            kernels::dense::split_q8_0(temp_stage.data(), n_blk, d, ds_dst, stream_);
            cuda::sync_setup(stream_);
            return weights::Dense{d, ds_dst, nullptr, nullptr, total_rows, cols, 0,
                                  weights::DenseFormat::q8_0};
        }

        if (!q8_stage_) {
            q8_stage_ = cuda::DeviceBuffer(k_q8_batch_bytes);
        } else if (q8_stage_used_ + aligned_need > q8_stage_.bytes()) {
            flush();
        }
        auto* dst_base = static_cast<std::byte*>(q8_stage_.data()) + q8_stage_used_;
        std::size_t part_off = 0;
        for (const auto& [tp, rp] : parts) {
            queue_slice(*tp, dst_base + part_off);
            part_off += tp->bytes;
        }
        pending_q8_.push_back(Q8SplitJob{q8_stage_used_, n_blk, d, ds_dst});
        q8_stage_used_ += aligned_need;
        return weights::Dense{d, ds_dst, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::q8_0};
    }

    std::optional<weights::Dense> upload_fp8_repack(
        std::span<const std::pair<const checkpoint::TensorInfo*, int>> parts, int total_rows,
        int cols, weights::DenseFormat fmt, std::size_t total_bytes) {
        if (total_rows < 32 || cols < 16 || (cols % 16) != 0) return std::nullopt;
        if (!weights::can_repack_dense_to_fp8(fmt) || fmt == weights::DenseFormat::bf16) {
            return std::nullopt;
        }
        const std::size_t elems =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
        if (fmt == weights::DenseFormat::q8_0 && total_bytes != (elems / 32) * 34) {
            return std::nullopt;
        }
        for (const auto& [tp, rp] : parts) {
            if (tp == nullptr || (tp->mapped == nullptr && tp->data == nullptr) || rp < 0) {
                return std::nullopt;
            }
        }
        const std::size_t raw_a = math::align_up(total_bytes, std::size_t{256});
        const std::size_t split_a =
            (fmt == weights::DenseFormat::q8_0)
                ? math::align_up(elems + (elems / 32) * sizeof(uint16_t), std::size_t{256})
                : 0u;
        const std::size_t bf16_bytes = elems * sizeof(uint16_t);
        cuda::DeviceBuffer temp_raw;
        cuda::DeviceBuffer temp_bf16;
        auto* raw_base = static_cast<std::byte*>(
            acquire_stage(fp8_raw_stage_, raw_a + split_a, k_quant_stage_retain_bytes, temp_raw));
        void* bf16_ptr =
            acquire_stage(quant_stage_, bf16_bytes, k_quant_stage_retain_bytes, temp_bf16);

        std::vector<cuda::UploadSlice> slices;
        slices.reserve(parts.size());
        std::size_t part_off = 0;
        for (const auto& [tp, rp] : parts) {
            (void)rp;
            slices.push_back(cuda::UploadSlice{
                tp->mapped,
                tp->file_offset,
                tp->bytes,
                raw_base + part_off,
                tp->mapped ? nullptr : tp->data,
            });
            part_off += tp->bytes;
        }
        uploader_.upload(slices, stream_);

        weights::Dense src{raw_base, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt};
        if (fmt == weights::DenseFormat::q8_0) {
            const std::size_t n_blk = elems / 32;
            std::byte* qs = raw_base + raw_a;
            kernels::dense::split_q8_0(raw_base, n_blk, qs, qs + elems, stream_);
            src = weights::Dense{qs, qs + elems, nullptr, nullptr, total_rows, cols, 0,
                                 weights::DenseFormat::q8_0};
        }
        kernels::dense::dequant_rows(src, bf16_ptr, stream_);

        void* q_dev = heap_.alloc(elems, 256);
        void* sc_dev = heap_.alloc(static_cast<std::size_t>(total_rows) * sizeof(float), 256);
        kernels::dense::quantize_fp8_rows(bf16_ptr, total_rows, cols, q_dev,
                                          static_cast<float*>(sc_dev), stream_);
        if (temp_raw || temp_bf16) cuda::sync_setup(stream_);
        ++fp8_repack_count_;
        fp8_repack_bytes_ += elems + static_cast<std::size_t>(total_rows) * sizeof(float);
        return weights::Dense{q_dev, sc_dev, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::fp8};
    }

    weights::Dense dense_stacked(std::initializer_list<StackedPart> spec, int cols,
                                 bool allow_raw_fallback = true, bool allow_fp8_repack = true) {
        if (spec.size() == 0) return {};
        std::vector<std::pair<const checkpoint::TensorInfo*, int>> parts;
        parts.reserve(spec.size());
        weights::Storage storage{};
        int total_rows = 0;
        std::size_t total_bytes = 0;
        for (const StackedPart& p : spec) {
            if (p.rows <= 0 || has_lora(p.name)) return {};
            const checkpoint::TensorInfo& ti = bundle_.require(p.name);
            if (is_float_storage(ti.storage)) return {};
            if (parts.empty()) {
                storage = ti.storage;
            } else if (ti.storage != storage) {
                return {};
            }
            parts.emplace_back(&ti, p.rows);
            total_rows += p.rows;
            total_bytes += ti.bytes;
        }
        const auto fmt = model::storage_to_dense(storage);
        if (!fmt.has_value()) return {};
        if (dense_fp8_repack_ && allow_fp8_repack && weights::can_repack_dense_to_fp8(*fmt) &&
            total_rows >= 32 && cols >= 16 && (cols % 16) == 0) {
            if (const auto repacked =
                    upload_fp8_repack(parts, total_rows, cols, *fmt, total_bytes)) {
                return *repacked;
            }
        }
        if (kernels::dense::s8tc_matrix_bytes(*fmt, total_rows, cols) > 0) {
            if (const auto packed = upload_s8tc(parts, total_rows, cols, *fmt, total_bytes)) {
                return *packed;
            }
        }
        if (*fmt == weights::DenseFormat::q8_0) {
            if (const auto split = upload_q8_split(parts, total_rows, cols, total_bytes)) {
                return *split;
            }
        }
        if (!allow_raw_fallback) return {};
        auto* d = static_cast<std::byte*>(heap_.alloc(total_bytes, 256));
        std::size_t off = 0;
        for (const auto& [tp, rp] : parts) {
            (void)rp;
            queue_slice(*tp, d + off);
            off += tp->bytes;
        }
        return weights::Dense{d, nullptr, nullptr, nullptr, total_rows, cols, 0, *fmt};
    }

    weights::Expert experts_for_layer(int layer, int num_experts, int inter, int hidden,
                                      std::string_view hf_layer_prefix = {},
                                      std::vector<cuda::PinnedHost>* moe_pinned = nullptr) {
        weights::Expert ex{};
        ex.gate_up = weights::GateUpLayout::split;
        const bool on_host = moe_pinned != nullptr;

        auto alloc_host = [&](std::size_t bytes, std::string_view tensor_name) -> cuda::PinnedHost& {
            std::string err;
            auto pinned = cuda::try_pin(bytes, cuda::k_default_pin_headroom_bytes, &err);
            void* dev = pinned ? pinned->device_ptr(&err) : nullptr;
            if (!pinned || dev == nullptr) {
                char hdr[256];
                std::snprintf(hdr, sizeof(hdr),
                              "qwen4 load: insufficient pinned host RAM for MoE offload "
                              "(layer %d, tensor '%.*s', requested %.1f MiB): ",
                              layer, static_cast<int>(tensor_name.size()), tensor_name.data(),
                              static_cast<double>(bytes) / k_mib_bytes);
                SEPPIA_CHECK(false, std::string(hdr) + (err.empty() ? "unknown error" : err));
            }
            moe_pinned->push_back(std::move(*pinned));
            return moe_pinned->back();
        };

        auto load_single_3d = [&](const checkpoint::TensorInfo& t, int rows_per_exp, int cols,
                                  bool is_gate_up, const void*& out_w, const void*& out_sc,
                                  const float*& out_fac, weights::ExpertFormat& out_fmt) {
            if (t.storage == weights::Storage::nvfp4_ggml) {
                const void* raw_ptr = model::read_cold_tensor(t, nvfp4_raw_, uploader_);
                std::vector<uint8_t> codes(static_cast<std::size_t>(num_experts) * rows_per_exp *
                                           (cols / 2));
                std::vector<uint8_t> scales(static_cast<std::size_t>(num_experts) * rows_per_exp *
                                            (cols / 16));
                if (is_gate_up) {
                    model::reorder_nvfp4_gate_up_experts(raw_ptr, num_experts, rows_per_exp / 2,
                                                         cols, codes.data(), scales.data());
                    ex.gate_up = weights::GateUpLayout::interleaved;
                } else {
                    model::reorder_nvfp4_down_experts(raw_ptr, num_experts, rows_per_exp, cols,
                                                      codes.data(), scales.data());
                }
                if (on_host) {
                    cuda::PinnedHost& mc = alloc_host(codes.size(), t.name + ".codes");
                    std::memcpy(mc.data(), codes.data(), codes.size());
                    cuda::PinnedHost& ms = alloc_host(scales.size(), t.name + ".scales");
                    std::memcpy(ms.data(), scales.data(), scales.size());
                    out_w = mc.device_ptr();
                    out_sc = ms.device_ptr();
                } else {
                    model::upload_pair(codes.data(), codes.size(), scales.data(), scales.size(),
                                       heap_, uploader_, stream_, out_w, out_sc);
                }
                std::vector<float> gguf_sc;
                std::string sc_name = t.name;
                if (const std::size_t pos = sc_name.rfind(".weight"); pos != std::string::npos) {
                    sc_name.replace(pos, 7, ".scale");
                }
                if (bundle_.contains(sc_name)) gguf_sc = bundle_.read_f32(sc_name);
                std::vector<float> factors(static_cast<std::size_t>(num_experts));
                model::resolve_nvfp4_factors(gguf_sc, num_experts, factors);
                out_fac = upload_f32(factors);
                out_fmt = weights::ExpertFormat::nvfp4;
                return;
            }
            if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
                const std::vector<float> vals = bundle_.read_f32(t.name);
                if (on_host) {
                    cuda::PinnedHost& m = alloc_host(vals.size() * sizeof(uint16_t), t.name);
                    auto* bf = reinterpret_cast<uint16_t*>(m.data());
                    for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
                    out_w = m.device_ptr();
                } else {
                    out_w = upload_bf16_from_f32(vals);
                }
                out_fmt = weights::ExpertFormat::bf16;
                return;
            }
            const auto fmt = model::storage_to_expert(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "qwen4 load: unsupported expert format for " + t.name);
            if (on_host) {
                cuda::PinnedHost& m = alloc_host(t.bytes, t.name);
                queue_host_slice(t, m.data());
                out_w = m.device_ptr();
            } else {
                out_w = raw_upload(t);
            }
            out_fmt = *fmt;
        };

        if (!is_gguf_) {
            const std::string pfx =
                hf_layer_prefix.empty()
                    ? (hf_prefix_ + "layers." + std::to_string(layer) + ".mlp.experts.")
                    : (std::string(hf_layer_prefix) + "mlp.experts.");
            if (bundle_.contains(pfx + "0.gate_proj.trellis")) {
                const std::string g0 = pfx + "0.gate_proj";
                const std::string u0 = pfx + "0.up_proj";
                const std::string d0 = pfx + "0.down_proj";
                const checkpoint::TensorInfo& tg0 = bundle_.require(g0 + ".trellis");
                const checkpoint::TensorInfo& tu0 = bundle_.require(u0 + ".trellis");
                const checkpoint::TensorInfo& td0 = bundle_.require(d0 + ".trellis");
                const int w13_bits = parse_exl3_trellis_bits(tg0, inter, hidden, g0);
                const int up_bits = parse_exl3_trellis_bits(tu0, inter, hidden, u0);
                SEPPIA_CHECK(up_bits == w13_bits,
                             "qwen4 load: mismatched EXL3 gate/up bitrate at " + pfx);
                const int w2_bits = parse_exl3_trellis_bits(td0, hidden, inter, d0);
                const weights::Exl3Codebook cb = detect_exl3_codebook(bundle_, g0);
                SEPPIA_CHECK(detect_exl3_codebook(bundle_, u0) == cb &&
                                 detect_exl3_codebook(bundle_, d0) == cb,
                             "qwen4 load: mixed EXL3 expert codebooks at " + pfx);
                if (cb == weights::Exl3Codebook::mcg) {
                    verify_mcg_scalar(bundle_.require(g0 + ".mcg"), g0);
                }

                const std::size_t e_cnt = static_cast<std::size_t>(num_experts);
                const std::size_t gu_tr_b = tg0.bytes;
                const std::size_t dn_tr_b = td0.bytes;
                const std::size_t gu_suh_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
                const std::size_t gu_svh_b = static_cast<std::size_t>(inter) * sizeof(uint16_t);
                const std::size_t dn_suh_b = static_cast<std::size_t>(inter) * sizeof(uint16_t);
                const std::size_t dn_svh_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);

                const std::size_t w13_total_b = e_cnt * 2u * gu_tr_b;
                const std::size_t w13_svh_total_b = e_cnt * 2u * gu_svh_b;
                const std::size_t w2_total_b = e_cnt * dn_tr_b;
                const std::size_t w2_suh_total_b = e_cnt * dn_suh_b;
                const std::size_t w2_svh_total_b = e_cnt * dn_svh_b;

                std::byte* w13_dst = nullptr;
                std::byte* w13_svh_dst = nullptr;
                std::byte* w2_dst = nullptr;
                std::byte* w2_suh_dst = nullptr;
                std::byte* w2_svh_dst = nullptr;
                if (on_host) {
                    cuda::PinnedHost& m_w13 = alloc_host(w13_total_b, pfx + "w13.trellis");
                    cuda::PinnedHost& m_w13_svh = alloc_host(w13_svh_total_b, pfx + "w13.svh");
                    cuda::PinnedHost& m_w2 = alloc_host(w2_total_b, pfx + "w2.trellis");
                    cuda::PinnedHost& m_w2_suh = alloc_host(w2_suh_total_b, pfx + "w2.suh");
                    cuda::PinnedHost& m_w2_svh = alloc_host(w2_svh_total_b, pfx + "w2.svh");
                    w13_dst = m_w13.data();
                    w13_svh_dst = m_w13_svh.data();
                    w2_dst = m_w2.data();
                    w2_suh_dst = m_w2_suh.data();
                    w2_svh_dst = m_w2_svh.data();
                    ex.w13 = m_w13.device_ptr();
                    ex.w13_svh = m_w13_svh.device_ptr();
                    ex.w2 = m_w2.device_ptr();
                    ex.w2_scale = m_w2_suh.device_ptr();
                    ex.w2_svh = m_w2_svh.device_ptr();
                } else {
                    w13_dst = static_cast<std::byte*>(heap_.alloc(w13_total_b, 256));
                    w13_svh_dst = static_cast<std::byte*>(heap_.alloc(w13_svh_total_b, 256));
                    w2_dst = static_cast<std::byte*>(heap_.alloc(w2_total_b, 256));
                    w2_suh_dst = static_cast<std::byte*>(heap_.alloc(w2_suh_total_b, 256));
                    w2_svh_dst = static_cast<std::byte*>(heap_.alloc(w2_svh_total_b, 256));
                    ex.w13 = w13_dst;
                    ex.w13_svh = w13_svh_dst;
                    ex.w2 = w2_dst;
                    ex.w2_scale = w2_suh_dst;
                    ex.w2_svh = w2_svh_dst;
                }

                exl3_suh_buf_.resize(e_cnt * 2u * gu_suh_b);
                std::vector<cuda::HostReadSlice> suh_reads;
                suh_reads.reserve(e_cnt * 2u);

                SEPPIA_CHECK(cb == weights::Exl3Codebook::mcg && w13_bits == 4 && w2_bits == 4 &&
                                 (inter % 128) == 0 && (hidden % 128) == 0 &&
                                 (2u * gu_tr_b <= k_exl3_batch_bytes) &&
                                 (dn_tr_b <= k_exl3_batch_bytes),
                             "qwen4 load: EXL3 MoE requires 4-bit MCG 128-aligned experts");
                std::vector<const checkpoint::TensorInfo*> tg_list;
                std::vector<const checkpoint::TensorInfo*> tu_list;
                std::vector<const checkpoint::TensorInfo*> td_list;
                tg_list.reserve(e_cnt);
                tu_list.reserve(e_cnt);
                td_list.reserve(e_cnt);

                for (int e = 0; e < num_experts; ++e) {
                    const std::string ep = pfx + std::to_string(e) + ".";
                    const std::string gp = ep + "gate_proj";
                    const std::string up = ep + "up_proj";
                    const std::string dp = ep + "down_proj";
                    const checkpoint::TensorInfo& tg = bundle_.require(gp + ".trellis");
                    const checkpoint::TensorInfo& tu = bundle_.require(up + ".trellis");
                    const checkpoint::TensorInfo& td = bundle_.require(dp + ".trellis");
                    const checkpoint::TensorInfo& sg_in = bundle_.require(gp + ".suh");
                    const checkpoint::TensorInfo& su_in = bundle_.require(up + ".suh");
                    const checkpoint::TensorInfo& sg_out = bundle_.require(gp + ".svh");
                    const checkpoint::TensorInfo& su_out = bundle_.require(up + ".svh");
                    const checkpoint::TensorInfo& sd_in = bundle_.require(dp + ".suh");
                    const checkpoint::TensorInfo& sd_out = bundle_.require(dp + ".svh");
                    SEPPIA_CHECK(tg.storage == weights::Storage::i16 && tg.bytes == gu_tr_b &&
                                     tu.storage == weights::Storage::i16 && tu.bytes == gu_tr_b &&
                                     td.storage == weights::Storage::i16 && td.bytes == dn_tr_b,
                                 "qwen4 load: non-uniform EXL3 expert trellis at " + ep);
                    SEPPIA_CHECK(sg_in.storage == weights::Storage::f16 && sg_in.bytes == gu_suh_b &&
                                     su_in.storage == weights::Storage::f16 &&
                                     su_in.bytes == gu_suh_b &&
                                     sg_out.storage == weights::Storage::f16 &&
                                     sg_out.bytes == gu_svh_b &&
                                     su_out.storage == weights::Storage::f16 &&
                                     su_out.bytes == gu_svh_b &&
                                     sd_in.storage == weights::Storage::f16 &&
                                     sd_in.bytes == dn_suh_b &&
                                     sd_out.storage == weights::Storage::f16 &&
                                     sd_out.bytes == dn_svh_b,
                                 "qwen4 load: EXL3 expert suh/svh mismatch at " + ep);
                    if (cb == weights::Exl3Codebook::mcg) {
                        SEPPIA_CHECK(bundle_.contains(gp + ".mcg") &&
                                         bundle_.contains(up + ".mcg") &&
                                         bundle_.contains(dp + ".mcg"),
                                     "qwen4 load: missing EXL3 mcg marker at " + ep);
                    }
                    const auto ei = static_cast<std::size_t>(e);
                    tg_list.push_back(&tg);
                    tu_list.push_back(&tu);
                    td_list.push_back(&td);
                    queue_expert_dst(sg_out, w13_svh_dst + (2u * ei + 0u) * gu_svh_b, on_host);
                    queue_expert_dst(su_out, w13_svh_dst + (2u * ei + 1u) * gu_svh_b, on_host);
                    queue_expert_dst(sd_in, w2_suh_dst + ei * dn_suh_b, on_host);
                    queue_expert_dst(sd_out, w2_svh_dst + ei * dn_svh_b, on_host);

                    std::byte* g_host = exl3_suh_buf_.data() + (2u * ei + 0u) * gu_suh_b;
                    std::byte* u_host = exl3_suh_buf_.data() + (2u * ei + 1u) * gu_suh_b;
                    suh_reads.push_back(cuda::HostReadSlice{
                        sg_in.mapped, sg_in.file_offset, gu_suh_b, g_host,
                        sg_in.mapped ? nullptr : sg_in.data});
                    suh_reads.push_back(cuda::HostReadSlice{
                        su_in.mapped, su_in.file_offset, gu_suh_b, u_host,
                        su_in.mapped ? nullptr : su_in.data});
                }

                {
                    if (!exl3_stage_) {
                        exl3_stage_ = cuda::DeviceBuffer(k_exl3_batch_bytes);
                    } else if (exl3_stage_used_ > 0) {
                        flush();
                    }
                    auto* stage_base = static_cast<std::byte*>(exl3_stage_.data());
                    auto* w13_dev_dst = static_cast<std::byte*>(const_cast<void*>(ex.w13));
                    auto* w2_dev_dst = static_cast<std::byte*>(const_cast<void*>(ex.w2));
                    const int e_chunk_gu =
                        std::max(1, static_cast<int>(exl3_stage_.bytes() / (2u * gu_tr_b)));
                    for (int e0 = 0; e0 < num_experts; e0 += e_chunk_gu) {
                        const int cnt = std::min(e_chunk_gu, num_experts - e0);
                        for (int k = 0; k < cnt; ++k) {
                            const auto ki = static_cast<std::size_t>(k);
                            const auto ei = static_cast<std::size_t>(e0 + k);
                            queue_slice(*tg_list[ei], stage_base + (2u * ki + 0u) * gu_tr_b);
                            queue_slice(*tu_list[ei], stage_base + (2u * ki + 1u) * gu_tr_b);
                        }
                        pending_exl3_repack_.push_back(Exl3RepackJob{
                            0, w13_dev_dst + static_cast<std::size_t>(e0) * 2u * gu_tr_b, inter,
                            hidden, w13_bits, 2 * cnt});
                        exl3_stage_used_ = static_cast<std::size_t>(cnt) * 2u * gu_tr_b;
                        flush();
                    }
                    const int e_chunk_dn =
                        std::max(1, static_cast<int>(exl3_stage_.bytes() / dn_tr_b));
                    for (int e0 = 0; e0 < num_experts; e0 += e_chunk_dn) {
                        const int cnt = std::min(e_chunk_dn, num_experts - e0);
                        for (int k = 0; k < cnt; ++k) {
                            queue_slice(*td_list[static_cast<std::size_t>(e0 + k)],
                                        stage_base + static_cast<std::size_t>(k) * dn_tr_b);
                        }
                        pending_exl3_repack_.push_back(Exl3RepackJob{
                            0, w2_dev_dst + static_cast<std::size_t>(e0) * dn_tr_b, hidden, inter,
                            w2_bits, cnt});
                        exl3_stage_used_ = static_cast<std::size_t>(cnt) * dn_tr_b;
                        flush();
                    }
                    ex.exl3_flags |= weights::k_exl3_flag_moe_strips;
                    ++exl3_stripped_moe_layers_;
                }

                uploader_.read_host_batch(suh_reads);
                const std::byte* ref_suh = exl3_suh_buf_.data();
                for (std::size_t i = 1; i < e_cnt * 2u; ++i) {
                    SEPPIA_CHECK(
                        std::memcmp(ref_suh, exl3_suh_buf_.data() + i * gu_suh_b, gu_suh_b) == 0,
                        "qwen4 load: EXL3 MoE requires shared gate/up suh across experts");
                }
                const std::size_t w13_suh_alloc_b = gu_suh_b;
                if (on_host) {
                    cuda::PinnedHost& m_suh = alloc_host(gu_suh_b, pfx + "w13.suh");
                    std::memcpy(m_suh.data(), ref_suh, gu_suh_b);
                    ex.w13_scale = m_suh.device_ptr();
                } else {
                    void* d_suh = heap_.alloc(gu_suh_b, 256);
                    host_stage_.stage_bytes(d_suh, ref_suh, gu_suh_b, uploader_, stream_);
                    ex.w13_scale = d_suh;
                }
                ex.exl3_flags |= weights::k_exl3_flag_shared_w13_suh;
                ++exl3_shared_suh_layers_;

                ex.w13_format = weights::ExpertFormat::exl3;
                ex.w2_format = weights::ExpertFormat::exl3;
                ex.gate_up = weights::GateUpLayout::split;
                ex.exl3_w13_bits = static_cast<uint8_t>(w13_bits);
                ex.exl3_w2_bits = static_cast<uint8_t>(w2_bits);
                ex.exl3_codebook = static_cast<uint8_t>(cb);
                ++exl3_moe_layers_;
                if (!on_host) {
                    exl3_gpu_bytes_ += math::align_up(w13_total_b, std::size_t{256}) +
                                       math::align_up(w13_suh_alloc_b, std::size_t{256}) +
                                       math::align_up(w13_svh_total_b, std::size_t{256}) +
                                       math::align_up(w2_total_b, std::size_t{256}) +
                                       math::align_up(w2_suh_total_b, std::size_t{256}) +
                                       math::align_up(w2_svh_total_b, std::size_t{256});
                }
                return ex;
            }
            if (bundle_.contains(pfx + "0.gate_proj.weight") &&
                bundle_.contains(pfx + "0.gate_proj.weight_scale_inv")) {
                const Fp8BlockExpertPlanes planes =
                    fp8_block_expert_planes(num_experts, inter, hidden);
                SEPPIA_CHECK(planes.w13_total_bytes > 0,
                             "qwen4 load: fp8_block experts require inter and hidden % 128 == 0");

                std::byte* w13_dst =
                    alloc_expert_plane(planes.w13_total_bytes, pfx + "w13", on_host, alloc_host,
                                       ex.w13);
                std::byte* w13_sc_dst =
                    alloc_expert_plane(planes.w13_scale_total_bytes, pfx + "w13_scale", on_host,
                                       alloc_host, ex.w13_scale);
                std::byte* w2_dst =
                    alloc_expert_plane(planes.w2_total_bytes, pfx + "w2", on_host, alloc_host,
                                       ex.w2);
                std::byte* w2_sc_dst =
                    alloc_expert_plane(planes.w2_scale_total_bytes, pfx + "w2_scale", on_host,
                                       alloc_host, ex.w2_scale);

                for (int e = 0; e < num_experts; ++e) {
                    const std::string ep = pfx + std::to_string(e) + ".";
                    const checkpoint::TensorInfo& tg = bundle_.require(ep + "gate_proj.weight");
                    const checkpoint::TensorInfo& sg =
                        bundle_.require(ep + "gate_proj.weight_scale_inv");
                    const checkpoint::TensorInfo& tu = bundle_.require(ep + "up_proj.weight");
                    const checkpoint::TensorInfo& su =
                        bundle_.require(ep + "up_proj.weight_scale_inv");
                    const checkpoint::TensorInfo& td = bundle_.require(ep + "down_proj.weight");
                    const checkpoint::TensorInfo& sd =
                        bundle_.require(ep + "down_proj.weight_scale_inv");

                    SEPPIA_CHECK(tg.storage == weights::Storage::fp8_e4m3 &&
                                     tg.bytes == planes.gate_w_bytes &&
                                     tu.storage == weights::Storage::fp8_e4m3 &&
                                     tu.bytes == planes.gate_w_bytes &&
                                     td.storage == weights::Storage::fp8_e4m3 &&
                                     td.bytes == planes.down_w_bytes,
                                 "qwen4 load: unexpected fp8_block expert weight at " + ep);
                    SEPPIA_CHECK(sg.storage == weights::Storage::f32 &&
                                     sg.bytes == planes.gate_sc_bytes &&
                                     su.storage == weights::Storage::f32 &&
                                     su.bytes == planes.gate_sc_bytes &&
                                     sd.storage == weights::Storage::f32 &&
                                     sd.bytes == planes.down_sc_bytes,
                                 "qwen4 load: unexpected fp8_block expert scale at " + ep);

                    const auto eu = static_cast<std::size_t>(e);
                    queue_expert_dst(tg, w13_dst + (2u * eu) * planes.gate_w_bytes, on_host);
                    queue_expert_dst(tu, w13_dst + (2u * eu + 1u) * planes.gate_w_bytes, on_host);
                    queue_expert_dst(sg, w13_sc_dst + (2u * eu) * planes.gate_sc_bytes, on_host);
                    queue_expert_dst(su, w13_sc_dst + (2u * eu + 1u) * planes.gate_sc_bytes,
                                     on_host);
                    queue_expert_dst(td, w2_dst + eu * planes.down_w_bytes, on_host);
                    queue_expert_dst(sd, w2_sc_dst + eu * planes.down_sc_bytes, on_host);
                }

                ex.w13_format = weights::ExpertFormat::fp8_block;
                ex.w2_format = weights::ExpertFormat::fp8_block;
                ex.gate_up = weights::GateUpLayout::split;
                return ex;
            }
            if (model::has_modelopt_nvfp4_experts(bundle_, pfx)) {
                return load_modelopt_nvfp4_experts(pfx, num_experts, inter, hidden, on_host,
                                                   alloc_host, false);
            }
            if (model::detect_ct_nvfp4(bundle_, pfx + "0.gate_proj").has_value() &&
                model::detect_ct_nvfp4(bundle_, pfx + "0.up_proj").has_value() &&
                model::detect_ct_nvfp4(bundle_, pfx + "0.down_proj").has_value()) {
                return load_modelopt_nvfp4_experts(pfx, num_experts, inter, hidden, on_host,
                                                   alloc_host, true);
            }

            const checkpoint::TensorInfo& w13 = bundle_.require(pfx + "gate_up_proj");
            const checkpoint::TensorInfo& w2 = bundle_.require(pfx + "down_proj");
            load_single_3d(w13, 2 * inter, hidden, true, ex.w13, ex.w13_scale, ex.w13_factor,
                           ex.w13_format);
            load_single_3d(w2, hidden, inter, false, ex.w2, ex.w2_scale, ex.w2_factor,
                           ex.w2_format);
            return ex;
        }

        const std::string pfx = "blk." + std::to_string(layer) + ".";
        if (const checkpoint::TensorInfo* merged = bundle_.find(pfx + "ffn_gate_up_exps.weight");
            merged != nullptr) {
            load_single_3d(*merged, 2 * inter, hidden, true, ex.w13, ex.w13_scale, ex.w13_factor,
                           ex.w13_format);
        } else {
            const checkpoint::TensorInfo& wg = bundle_.require(pfx + "ffn_gate_exps.weight");
            const checkpoint::TensorInfo& wu = bundle_.require(pfx + "ffn_up_exps.weight");
            auto alloc_w13 = [&](std::size_t bytes) -> std::byte* {
                if (on_host) {
                    cuda::PinnedHost& m = alloc_host(bytes, wg.name + "+" + wu.name);
                    ex.w13 = m.device_ptr();
                    return m.data();
                }
                auto* d = static_cast<std::byte*>(heap_.alloc(bytes, 256));
                ex.w13 = d;
                return d;
            };
            if (is_uniform_separate_gate_up(wg, wu)) {
                SEPPIA_CHECK((wg.bytes % static_cast<std::size_t>(num_experts)) == 0,
                             "qwen4 load: expert byte alignment mismatch");
                const std::size_t exp_bytes = wg.bytes / static_cast<std::size_t>(num_experts);
                std::byte* dst = alloc_w13(wg.bytes + wu.bytes);
                for (int e = 0; e < num_experts; ++e) {
                    const std::size_t src_off = static_cast<std::size_t>(e) * exp_bytes;
                    const std::size_t dst_off = split_half_off(e, 0, exp_bytes);
                    if (on_host) {
                        queue_host_slice(wg, dst + dst_off, src_off, exp_bytes);
                        queue_host_slice(wu, dst + dst_off + exp_bytes, src_off, exp_bytes);
                    } else {
                        queue_slice(wg, dst + dst_off, src_off, exp_bytes);
                        queue_slice(wu, dst + dst_off + exp_bytes, src_off, exp_bytes);
                    }
                }
                ex.w13_format = *model::storage_to_expert(wg.storage);
            } else {
                SEPPIA_CHECK(wg.shape.size() == 3 && wu.shape.size() == 3 && wg.shape == wu.shape &&
                                 wg.shape[0] == hidden && wg.shape[1] == inter &&
                                 wg.shape[2] == num_experts,
                             "qwen4 load: mismatched separate gate/up expert shapes");
                SEPPIA_CHECK(hidden > 0 && inter > 0 && num_experts > 0 && (hidden % 32) == 0,
                             "qwen4 load: invalid separate gate/up expert dimensions");
                const weights::ExpertFormat target_fmt =
                    mixed_gate_up_format(wg.storage, wu.storage);
                const std::size_t dst_half_bytes = mixed_half_bytes(target_fmt, inter, hidden);
                const std::size_t dst_total_bytes =
                    static_cast<std::size_t>(num_experts) * 2u * dst_half_bytes;
                std::byte* dst = alloc_w13(dst_total_bytes);
                load_mixed_separate_gate_up(wg, wu, num_experts, inter, hidden, dst, on_host,
                                            target_fmt, dst_half_bytes);
                ex.w13_format = target_fmt;
                ++mixed_gate_up_layers_;
                mixed_gate_up_bytes_ += math::align_up(dst_total_bytes, std::size_t{256});
            }
        }

        const checkpoint::TensorInfo& w2 = bundle_.require(pfx + "ffn_down_exps.weight");
        load_single_3d(w2, hidden, inter, false, ex.w2, ex.w2_scale, ex.w2_factor, ex.w2_format);
        return ex;
    }

  private:
    template <class AllocHostFn>
    std::byte* alloc_expert_plane(std::size_t bytes, std::string_view tag, bool on_host,
                                  AllocHostFn&& alloc_host, const void*& dev_out) {
        if (on_host) {
            cuda::PinnedHost& m = alloc_host(bytes, tag);
            dev_out = m.device_ptr();
            return m.data();
        }
        auto* d = static_cast<std::byte*>(heap_.alloc(bytes, 256));
        dev_out = d;
        return d;
    }

    void queue_expert_dst(const checkpoint::TensorInfo& ti, std::byte* dst, bool on_host) {
        if (on_host) queue_host_slice(ti, dst);
        else queue_slice(ti, dst);
    }

    template <class AllocHostFn>
    weights::Expert load_modelopt_nvfp4_experts(const std::string& pfx, int num_experts, int inter,
                                                int hidden, bool on_host, AllocHostFn&& alloc_host,
                                                bool ct_nvfp4 = false) {
        weights::Expert ex{};
        const model::Nvfp4ExpertPlanes planes =
            model::nvfp4_expert_planes(num_experts, inter, hidden);
        SEPPIA_CHECK(planes.w13_total_bytes > 0,
                     "qwen4 load: nvfp4 experts require inter and hidden % 16 == 0");

        std::byte* w13_dst =
            alloc_expert_plane(planes.w13_total_bytes, pfx + "w13", on_host, alloc_host, ex.w13);
        std::byte* w13_sc_dst =
            alloc_expert_plane(planes.w13_scale_total_bytes, pfx + "w13_scale", on_host,
                               alloc_host, ex.w13_scale);
        std::byte* w2_dst =
            alloc_expert_plane(planes.w2_total_bytes, pfx + "w2", on_host, alloc_host, ex.w2);
        std::byte* w2_sc_dst =
            alloc_expert_plane(planes.w2_scale_total_bytes, pfx + "w2_scale", on_host, alloc_host,
                               ex.w2_scale);

        const auto e_cnt = static_cast<std::size_t>(num_experts);
        std::vector<const checkpoint::TensorInfo*> tg_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> sg_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> tu_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> su_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> s2_list(e_cnt * 3u);

        auto check_scalar_s2 = [&](const checkpoint::TensorInfo& ti, const std::string& ep) {
            const std::size_t expect_b =
                ti.storage == weights::Storage::f32 ? sizeof(float) : sizeof(uint16_t);
            SEPPIA_CHECK(is_float_storage(ti.storage) && ti.bytes == expect_b,
                         "qwen4 load: unexpected nvfp4 global scale at " + ep);
        };

        const char* w_sfx = ct_nvfp4 ? ".weight_packed" : ".weight";
        const char* s2_sfx = ct_nvfp4 ? ".weight_global_scale" : ".weight_scale_2";
        bool all_s2_f32 = true;
        for (int e = 0; e < num_experts; ++e) {
            const std::string ep = pfx + std::to_string(e) + ".";
            const checkpoint::TensorInfo& tg = bundle_.require(ep + "gate_proj" + w_sfx);
            const checkpoint::TensorInfo& sg = bundle_.require(ep + "gate_proj.weight_scale");
            const checkpoint::TensorInfo& sg2 = bundle_.require(ep + "gate_proj" + s2_sfx);
            const checkpoint::TensorInfo& tu = bundle_.require(ep + "up_proj" + w_sfx);
            const checkpoint::TensorInfo& su = bundle_.require(ep + "up_proj.weight_scale");
            const checkpoint::TensorInfo& su2 = bundle_.require(ep + "up_proj" + s2_sfx);
            const checkpoint::TensorInfo& td = bundle_.require(ep + "down_proj" + w_sfx);
            const checkpoint::TensorInfo& sd = bundle_.require(ep + "down_proj.weight_scale");
            const checkpoint::TensorInfo& sd2 = bundle_.require(ep + "down_proj" + s2_sfx);

            SEPPIA_CHECK(tg.storage == weights::Storage::u8 && tg.bytes == planes.gate_w_bytes &&
                             tu.storage == weights::Storage::u8 &&
                             tu.bytes == planes.gate_w_bytes &&
                             td.storage == weights::Storage::u8 && td.bytes == planes.down_w_bytes,
                         "qwen4 load: unexpected nvfp4 expert weight at " + ep);
            SEPPIA_CHECK(sg.storage == weights::Storage::fp8_e4m3 &&
                             sg.bytes == planes.gate_sc_bytes &&
                             su.storage == weights::Storage::fp8_e4m3 &&
                             su.bytes == planes.gate_sc_bytes &&
                             sd.storage == weights::Storage::fp8_e4m3 &&
                             sd.bytes == planes.down_sc_bytes,
                         "qwen4 load: unexpected nvfp4 expert scale at " + ep);
            check_scalar_s2(sg2, ep);
            check_scalar_s2(su2, ep);
            check_scalar_s2(sd2, ep);
            if (sg2.storage != weights::Storage::f32 || su2.storage != weights::Storage::f32 ||
                sd2.storage != weights::Storage::f32) {
                all_s2_f32 = false;
            }

            const auto eu = static_cast<std::size_t>(e);
            tg_list[eu] = &tg;
            sg_list[eu] = &sg;
            tu_list[eu] = &tu;
            su_list[eu] = &su;
            s2_list[eu] = &sg2;
            s2_list[e_cnt + eu] = &su2;
            s2_list[2u * e_cnt + eu] = &sd2;

            queue_expert_dst(td, w2_dst + eu * planes.down_w_bytes, on_host);
            queue_expert_dst(sd, w2_sc_dst + eu * planes.down_sc_bytes, on_host);
        }

        std::vector<float> s2_vals(e_cnt * 3u, 0.0f);
        if (all_s2_f32) {
            std::vector<cuda::HostReadSlice> s2_reads;
            s2_reads.reserve(s2_list.size());
            for (std::size_t i = 0; i < s2_list.size(); ++i) {
                const checkpoint::TensorInfo& ti = *s2_list[i];
                s2_reads.push_back(cuda::HostReadSlice{
                    ti.mapped, ti.file_offset, sizeof(float), &s2_vals[i],
                    ti.mapped ? nullptr : ti.data});
            }
            uploader_.read_host_batch(s2_reads);
        } else {
            for (std::size_t i = 0; i < s2_list.size(); ++i) {
                const std::vector<float> v = bundle_.read_f32(s2_list[i]->name);
                SEPPIA_CHECK(v.size() == 1u, "qwen4 load: non-scalar nvfp4 global scale");
                s2_vals[i] = v[0];
            }
        }
        for (float& v : s2_vals) {
            if (ct_nvfp4) {
                SEPPIA_CHECK(std::isfinite(v) && v > 0.0f,
                             "qwen4 load: invalid CT-NVFP4 weight_global_scale at " + pfx);
                v = 1.0f / v;
            } else {
                SEPPIA_CHECK(std::isfinite(v) && v >= 0.0f,
                             "qwen4 load: invalid ModelOpt nvfp4 weight_scale_2 at " + pfx);
            }
        }

        const std::span<const float> gate_s2(s2_vals.data(), e_cnt);
        const std::span<const float> up_s2(s2_vals.data() + e_cnt, e_cnt);
        const std::span<const float> down_s2(s2_vals.data() + 2u * e_cnt, e_cnt);
        std::vector<float> w13_factors(e_cnt, 0.0f);

        const std::size_t per_exp_bytes = 2u * (planes.gate_w_bytes + planes.gate_sc_bytes);
        const int chunk_experts = std::max(
            1, std::min(num_experts,
                        static_cast<int>(k_nvfp4_chunk_bytes /
                                         std::max<std::size_t>(per_exp_bytes, 1u))));
        std::vector<cuda::HostReadSlice> gu_reads;
        gu_reads.reserve(static_cast<std::size_t>(chunk_experts) * 4u);

        for (int e0 = 0; e0 < num_experts; e0 += chunk_experts) {
            const int cnt = std::min(chunk_experts, num_experts - e0);
            const auto cnt_u = static_cast<std::size_t>(cnt);
            const std::size_t gw_chunk = cnt_u * planes.gate_w_bytes;
            const std::size_t gs_chunk = cnt_u * planes.gate_sc_bytes;
            nvfp4_raw_.resize(2u * (gw_chunk + gs_chunk));
            std::byte* g_raw = nvfp4_raw_.data();
            std::byte* gs_raw = g_raw + gw_chunk;
            std::byte* u_raw = gs_raw + gs_chunk;
            std::byte* us_raw = u_raw + gw_chunk;

            gu_reads.clear();
            auto push_read = [&](const checkpoint::TensorInfo& ti, std::byte* dst) {
                gu_reads.push_back(cuda::HostReadSlice{
                    ti.mapped, ti.file_offset, ti.bytes, dst, ti.mapped ? nullptr : ti.data});
            };
            for (int k = 0; k < cnt; ++k) {
                const auto ei = static_cast<std::size_t>(e0 + k);
                const auto ku = static_cast<std::size_t>(k);
                push_read(*tg_list[ei], g_raw + ku * planes.gate_w_bytes);
                push_read(*sg_list[ei], gs_raw + ku * planes.gate_sc_bytes);
                push_read(*tu_list[ei], u_raw + ku * planes.gate_w_bytes);
                push_read(*su_list[ei], us_raw + ku * planes.gate_sc_bytes);
            }
            uploader_.read_host_batch(gu_reads);

            const std::size_t e0_u = static_cast<std::size_t>(e0);
            const std::size_t out_w_off = e0_u * 2u * planes.gate_w_bytes;
            const std::size_t out_s_off = e0_u * 2u * planes.gate_sc_bytes;
            uint8_t* pack_codes = nullptr;
            uint8_t* pack_scales = nullptr;
            if (on_host) {
                pack_codes = reinterpret_cast<uint8_t*>(w13_dst + out_w_off);
                pack_scales = reinterpret_cast<uint8_t*>(w13_sc_dst + out_s_off);
            } else {
                nvfp4_pack_codes_.resize(2u * gw_chunk);
                nvfp4_pack_scales_.resize(2u * gs_chunk);
                pack_codes = nvfp4_pack_codes_.data();
                pack_scales = nvfp4_pack_scales_.data();
            }

            model::pack_modelopt_nvfp4_gate_up_batch(
                reinterpret_cast<const uint8_t*>(g_raw), reinterpret_cast<const uint8_t*>(gs_raw),
                gate_s2.subspan(e0_u, cnt_u), reinterpret_cast<const uint8_t*>(u_raw),
                reinterpret_cast<const uint8_t*>(us_raw), up_s2.subspan(e0_u, cnt_u), cnt, inter,
                hidden, pack_codes, pack_scales, std::span<float>(w13_factors.data() + e0_u, cnt_u));

            if (!on_host) {
                const std::array<cuda::UploadSlice, 2> up_slices{{
                    {nullptr, 0, 2u * gw_chunk, w13_dst + out_w_off,
                     reinterpret_cast<const std::byte*>(pack_codes)},
                    {nullptr, 0, 2u * gs_chunk, w13_sc_dst + out_s_off,
                     reinterpret_cast<const std::byte*>(pack_scales)},
                }};
                uploader_.upload(up_slices, stream_);
            }
        }

        ex.w13_factor = upload_f32(w13_factors);
        ex.w2_factor = upload_f32(down_s2);
        ex.w13_format = weights::ExpertFormat::nvfp4;
        ex.w2_format = weights::ExpertFormat::nvfp4;
        ex.gate_up = weights::GateUpLayout::interleaved;
        return ex;
    }

    void load_mixed_half_float(const checkpoint::TensorInfo& t, std::size_t half_idx,
                               int num_experts, int inter, int hidden, std::byte* dst,
                               bool on_host) {
        const std::size_t exp_elems =
            static_cast<std::size_t>(inter) * static_cast<std::size_t>(hidden);
        const std::size_t dst_half_bytes = exp_elems * sizeof(uint16_t);
        const bool is_f32 = (t.storage == weights::Storage::f32);
        const std::size_t src_exp_bytes = exp_elems * (is_f32 ? sizeof(float) : sizeof(uint16_t));
        const int chunk = std::max(
            1, std::min(num_experts,
                        static_cast<int>((std::size_t{16} << 20) /
                                         std::max<std::size_t>(dst_half_bytes, 1))));
        std::vector<std::byte> raw_buf(static_cast<std::size_t>(chunk) * src_exp_bytes);
        std::vector<uint16_t> bf_buf(static_cast<std::size_t>(chunk) * exp_elems);
        std::vector<cuda::UploadSlice> slices;
        if (!on_host) slices.reserve(static_cast<std::size_t>(chunk));

        for (int e0 = 0; e0 < num_experts; e0 += chunk) {
            const int cnt = std::min(chunk, num_experts - e0);
            const std::size_t src_off = static_cast<std::size_t>(e0) * src_exp_bytes;
            uploader_.read_host(raw_buf.data(), t.mapped, t.file_offset + src_off,
                                static_cast<std::size_t>(cnt) * src_exp_bytes,
                                host_src_at(t, src_off));
            const std::size_t n = static_cast<std::size_t>(cnt) * exp_elems;
            for (std::size_t i = 0; i < n; ++i) {
                if (is_f32) {
                    float v = 0.0f;
                    std::memcpy(&v, raw_buf.data() + i * sizeof(float), sizeof(float));
                    bf_buf[i] = f32_to_bf16(v);
                } else {
                    uint16_t h = 0;
                    std::memcpy(&h, raw_buf.data() + i * sizeof(uint16_t), sizeof(uint16_t));
                    bf_buf[i] = f32_to_bf16(f16_to_f32(h));
                }
            }
            if (on_host) {
                for (int k = 0; k < cnt; ++k) {
                    std::memcpy(dst + split_half_off(e0 + k, half_idx, dst_half_bytes),
                                bf_buf.data() + static_cast<std::size_t>(k) * exp_elems,
                                dst_half_bytes);
                }
            } else {
                slices.clear();
                for (int k = 0; k < cnt; ++k) {
                    slices.push_back(cuda::UploadSlice{
                        nullptr,
                        0,
                        dst_half_bytes,
                        dst + split_half_off(e0 + k, half_idx, dst_half_bytes),
                        reinterpret_cast<const std::byte*>(
                            bf_buf.data() + static_cast<std::size_t>(k) * exp_elems),
                    });
                }
                uploader_.upload(slices, stream_);
            }
        }
    }

    void load_mixed_half_quant(const checkpoint::TensorInfo& t, std::size_t half_idx,
                               int num_experts, int inter, int hidden, std::byte* dst,
                               bool on_host, weights::ExpertFormat target_fmt,
                               std::size_t dst_half_bytes) {
        const auto src_fmt = model::storage_to_dense(t.storage);
        SEPPIA_CHECK(src_fmt.has_value(),
                     "qwen4 load: unsupported separate expert format for " + t.name);
        const bool need_pack = (target_fmt == weights::ExpertFormat::q8_0);
        const std::size_t src_exp_bytes = t.bytes / static_cast<std::size_t>(num_experts);
        const std::size_t bf16_half_bytes =
            static_cast<std::size_t>(inter) * static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        const std::size_t per_exp_stage =
            src_exp_bytes + bf16_half_bytes + (need_pack ? dst_half_bytes : 0);
        constexpr std::size_t k_mixed_chunk_budget = std::size_t{32} << 20;
        const int chunk = std::max(
            1, std::min(num_experts,
                        static_cast<int>(k_mixed_chunk_budget /
                                         std::max<std::size_t>(per_exp_stage, 1))));
        const std::size_t raw_a =
            math::align_up(static_cast<std::size_t>(chunk) * src_exp_bytes, std::size_t{256});
        const std::size_t bf_a =
            math::align_up(static_cast<std::size_t>(chunk) * bf16_half_bytes, std::size_t{256});
        const std::size_t out_a =
            need_pack
                ? math::align_up(static_cast<std::size_t>(chunk) * dst_half_bytes, std::size_t{256})
                : 0;
        cuda::DeviceBuffer temp_stage;
        auto* stage = static_cast<std::byte*>(
            acquire_stage(mixed_stage_, raw_a + bf_a + out_a, k_quant_stage_retain_bytes,
                          temp_stage));
        std::byte* raw_dev = stage;
        std::byte* bf_dev = stage + raw_a;
        std::byte* out_dev = need_pack ? (bf_dev + bf_a) : bf_dev;
        const cudaMemcpyKind copy_kind =
            on_host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;

        for (int e0 = 0; e0 < num_experts; e0 += chunk) {
            const int cnt = std::min(chunk, num_experts - e0);
            const std::size_t src_off = static_cast<std::size_t>(e0) * src_exp_bytes;
            const cuda::UploadSlice sl{t.mapped, t.file_offset + src_off,
                                       static_cast<std::size_t>(cnt) * src_exp_bytes, raw_dev,
                                       host_src_at(t, src_off)};
            uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
            const weights::Dense src{raw_dev, nullptr, nullptr, nullptr, cnt * inter, hidden, 0,
                                     *src_fmt};
            kernels::dense::dequant_rows(src, bf_dev, stream_);
            if (need_pack) {
                kernels::dense::pack_bf16_to_q8_0(bf_dev, cnt * inter, hidden, out_dev, stream_);
            }
            CUDA_CHECK(cudaMemcpy2DAsync(dst + split_half_off(e0, half_idx, dst_half_bytes),
                                         2u * dst_half_bytes, out_dev, dst_half_bytes,
                                         dst_half_bytes, static_cast<std::size_t>(cnt), copy_kind,
                                         stream_));
        }
        if (temp_stage) cuda::sync_setup(stream_);
    }

    void load_mixed_separate_gate_up(const checkpoint::TensorInfo& wg,
                                     const checkpoint::TensorInfo& wu, int num_experts, int inter,
                                     int hidden, std::byte* dst, bool on_host,
                                     weights::ExpertFormat target_fmt,
                                     std::size_t dst_half_bytes) {
        const weights::Storage target_storage = target_fmt == weights::ExpertFormat::bf16
                                                    ? weights::Storage::bf16
                                                    : weights::Storage::q8_0;
        const std::size_t total_rows =
            static_cast<std::size_t>(inter) * static_cast<std::size_t>(num_experts);
        const std::array<const checkpoint::TensorInfo*, 2> halves{&wg, &wu};
        for (const checkpoint::TensorInfo* tp : halves) {
            SEPPIA_CHECK(is_float_storage(tp->storage) ||
                             model::storage_to_dense(tp->storage).has_value(),
                         "qwen4 load: unsupported separate expert format for " + tp->name);
            const auto expect_b = weights::storage_bytes(
                tp->storage, static_cast<std::size_t>(hidden), total_rows);
            SEPPIA_CHECK(expect_b.has_value() && tp->bytes == *expect_b,
                         "qwen4 load: separate expert byte size mismatch for " + tp->name);
        }

        auto load_direct = [&](const checkpoint::TensorInfo& t, std::size_t half_idx) {
            std::vector<cuda::HostReadSlice> reads;
            if (on_host) reads.reserve(static_cast<std::size_t>(num_experts));
            for (int e = 0; e < num_experts; ++e) {
                const std::size_t src_off = static_cast<std::size_t>(e) * dst_half_bytes;
                std::byte* dst_ptr = dst + split_half_off(e, half_idx, dst_half_bytes);
                if (on_host) {
                    reads.push_back(cuda::HostReadSlice{t.mapped, t.file_offset + src_off,
                                                        dst_half_bytes, dst_ptr,
                                                        host_src_at(t, src_off)});
                } else {
                    queue_slice(t, dst_ptr, src_off, dst_half_bytes);
                }
            }
            if (on_host) uploader_.read_host_batch(reads);
        };

        for (std::size_t h = 0; h < 2; ++h) {
            const checkpoint::TensorInfo& t = *halves[h];
            if (t.storage == target_storage) {
                load_direct(t, h);
            } else if (is_float_storage(t.storage)) {
                load_mixed_half_float(t, h, num_experts, inter, hidden, dst, on_host);
            }
        }
        for (std::size_t h = 0; h < 2; ++h) {
            const checkpoint::TensorInfo& t = *halves[h];
            if (t.storage != target_storage && !is_float_storage(t.storage)) {
                load_mixed_half_quant(t, h, num_experts, inter, hidden, dst, on_host, target_fmt,
                                      dst_half_bytes);
            }
        }
    }

    const checkpoint::Bundle& bundle_;
    cuda::Uploader& uploader_;
    cuda::Heap& heap_;
    Stream stream_ = nullptr;
    weights::DenseFormat target_dense_ = weights::DenseFormat::bf16;
    weights::Exl3DenseMode exl3_dense_mode_ = weights::Exl3DenseMode::native;
    bool dense_fp8_repack_ = false;
    bool is_gguf_ = false;
    std::string hf_prefix_;
    static constexpr std::size_t k_q8_batch_bytes = std::size_t{32} << 20;
    static constexpr std::size_t k_exl3_batch_bytes = std::size_t{64} << 20;
    static constexpr std::size_t k_nvfp4_chunk_bytes = std::size_t{32} << 20;
    static constexpr std::size_t k_quant_stage_retain_bytes = std::size_t{64} << 20;
    static constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{32} << 20;

    struct Q8SplitJob {
        std::size_t src_off = 0;
        std::size_t num_blocks = 0;
        void* dst_qs = nullptr;
        void* dst_ds = nullptr;
    };

    struct S8tcRepackJob {
        std::size_t src_off = 0;
        weights::DenseFormat fmt = weights::DenseFormat::q8_0;
        int rows = 0;
        int cols = 0;
        void* dst_tiles = nullptr;
    };

    struct Exl3RepackJob {
        std::size_t src_off = 0;
        void* dst = nullptr;
        int rows = 0;
        int cols = 0;
        int bits = 0;
        int count = 1;
    };

    struct Exl3TranscodeJob {
        std::size_t tr_off = 0;
        std::size_t suh_off = 0;
        std::size_t svh_off = 0;
        void* dst_data = nullptr;
        void* dst_scales = nullptr;
        int rows = 0;
        int cols = 0;
        int bits = 0;
        bool is_bf16 = false;
    };

    std::vector<cuda::UploadSlice> pending_;
    std::vector<cuda::HostReadSlice> pending_host_reads_;
    model::HostStage host_stage_;
    cuda::DeviceBuffer quant_stage_;
    cuda::DeviceBuffer fp8_raw_stage_;
    cuda::DeviceBuffer q8_stage_;
    std::size_t q8_stage_used_ = 0;
    std::vector<Q8SplitJob> pending_q8_;
    std::vector<S8tcRepackJob> pending_s8tc_;
    cuda::DeviceBuffer exl3_stage_;
    std::size_t exl3_stage_used_ = 0;
    std::vector<Exl3RepackJob> pending_exl3_repack_;
    std::vector<Exl3TranscodeJob> pending_exl3_transcode_;
    cuda::DeviceBuffer exl3_f32_stage_;
    cuda::DeviceBuffer exl3_bad_cnt_;
    const lora::Stack* lora_ = nullptr;
    int lora_tensors_ = 0;
    int lora_expert_tensors_ = 0;
    std::size_t lora_bytes_ = 0;
    std::unordered_set<std::string> lora_applied_;
    cuda::DeviceBuffer lora_wbf_stage_;
    cuda::DeviceBuffer lora_raw_stage_;
    cuda::DeviceBuffer lora_factor_stage_;
    cuda::DeviceBuffer lora_fold_scratch_;
    cuda::DeviceBuffer mixed_stage_;
    std::vector<std::byte> nvfp4_raw_;
    std::vector<uint8_t> nvfp4_pack_codes_;
    std::vector<uint8_t> nvfp4_pack_scales_;
    std::vector<std::byte> exl3_suh_buf_;
    bool exl3_mcg_verified_ = false;
    int mixed_gate_up_layers_ = 0;
    std::size_t mixed_gate_up_bytes_ = 0;
    int exl3_dense_count_ = 0;
    int exl3_transcoded_count_ = 0;
    int exl3_stacked_hc_di_ = 0;
    int exl3_stacked_qkv_z_ = 0;
    int exl3_stacked_ba_ = 0;
    int exl3_stacked_qsa_qkv_ = 0;
    int exl3_moe_layers_ = 0;
    int exl3_shared_suh_layers_ = 0;
    int exl3_stripped_moe_layers_ = 0;
    std::size_t exl3_gpu_bytes_ = 0;
    std::size_t exl3_transcoded_bytes_ = 0;
    int fp8_repack_count_ = 0;
    std::size_t fp8_repack_bytes_ = 0;
};

HcWeights load_hc(Loader& ld, std::string_view gguf_prefix, std::string_view hf_prefix,
                  int hc_count, int hidden, int hc_lowrank, bool with_inject,
                  std::optional<weights::DenseFormat> force_fmt = std::nullopt,
                  bool allow_fp8_repack = true) {
    const std::optional<weights::DenseFormat> eff_fmt =
        force_fmt.has_value()
            ? force_fmt
            : (ld.target_dense() == weights::DenseFormat::mxfp8
                   ? std::optional<weights::DenseFormat>(weights::DenseFormat::fp8)
                   : std::nullopt);
    HcWeights hc{};
    const int hc_dim = hc_count * hidden;
    if (ld.is_gguf()) {
        const std::string p(gguf_prefix);
        hc.norm = ld.norm_f32(p + "_norm.weight", static_cast<std::size_t>(hc_dim), false);
        hc.up = ld.dense(p + "_up.weight", hc_dim, hc_lowrank, eff_fmt, true, true,
                         allow_fp8_repack);
        if (with_inject && ld.bundle().contains(p + "_down_inject.weight")) {
            hc.down_inject = ld.dense(p + "_down_inject.weight", hc_lowrank + hc_count, hc_dim,
                                      eff_fmt, true, true, allow_fp8_repack);
        } else {
            hc.down = ld.dense(p + "_down.weight", hc_lowrank, hc_dim, eff_fmt, true, true,
                               allow_fp8_repack);
            if (with_inject) {
                hc.inject = ld.dense(p + "_inject.weight", hc_count, hc_dim,
                                     weights::DenseFormat::bf16, true, true, false);
            }
        }
    } else {
        const std::string p(hf_prefix);
        hc.norm = ld.norm_f32(p + "hc_norm.weight", static_cast<std::size_t>(hc_dim), true);
        if (with_inject && !force_fmt.has_value() &&
            !ld.has_lora(p + "input_mix_weight_down.weight") &&
            !ld.has_lora(p + "block_inject_weight.weight") &&
            ld.exl3_dense_mode() != weights::Exl3DenseMode::native &&
            has_exl3_module(ld.bundle(), p + "input_mix_weight_down") &&
            ld.bundle().contains(p + "block_inject_weight.weight") && (hc_lowrank % 128) == 0 &&
            (hc_dim % 128) == 0) {
            hc.down_inject = ld.load_hc_down_inject_exl3_q8(
                p + "input_mix_weight_down", p + "block_inject_weight.weight", hc_lowrank, hc_count,
                hc_dim);
        } else if (with_inject && !force_fmt.has_value() &&
                   ld.can_stack_float({{p + "input_mix_weight_down.weight", hc_lowrank},
                                       {p + "block_inject_weight.weight", hc_count}})) {
            hc.down_inject = ld.load_stacked_float(
                {{p + "input_mix_weight_down.weight", hc_lowrank},
                 {p + "block_inject_weight.weight", hc_count}},
                hc_dim, eff_fmt);
        } else {
            hc.down = ld.dense(p + "input_mix_weight_down.weight", hc_lowrank, hc_dim, eff_fmt,
                               true, true, allow_fp8_repack);
            if (with_inject) {
                hc.inject = ld.dense(p + "block_inject_weight.weight", hc_count, hc_dim,
                                     weights::DenseFormat::bf16, true, true, false);
            }
        }
        hc.up = ld.dense(p + "input_mix_weight_up.weight", hc_dim, hc_lowrank, eff_fmt, true,
                         true, allow_fp8_repack);
    }
    return hc;
}

gpu::LayerExpertPlan layer_expert_plan_for(const gpu::MemoryPlan& plan, int layer,
                                           int experts) noexcept {
    for (const gpu::LayerExpertPlan& lp : plan.expert_layers) {
        if (lp.layer == layer) return lp;
    }
    return gpu::LayerExpertPlan{.layer = layer, .primary_vram_slots = experts};
}

bool is_layer_spilled(const gpu::LayerExpertPlan& lp, int experts) noexcept {
    return lp.peer_vram_slots == 0 && lp.primary_vram_slots < experts;
}

std::size_t pinned_bytes(const std::vector<cuda::PinnedHost>& pool, const void* dev) noexcept {
    if (dev == nullptr) return 0;
    for (const cuda::PinnedHost& m : pool) {
        if (m.device_ptr() == dev) return m.bytes();
    }
    return 0;
}

void repack_moe_s8tc_layer(weights::Expert& ex, std::vector<cuda::PinnedHost>* moe_pinned,
                           std::vector<weights::MoeS8tcHostJob>* host_jobs, int experts, int inter,
                           int hidden, Stream stream) {
    auto repack_one = [&](const void* ptr, int rows, int cols, weights::ExpertFormat fmt,
                          weights::ExpertLayout& layout) {
        if (moe_pinned != nullptr && host_jobs != nullptr) {
            for (cuda::PinnedHost& pin : *moe_pinned) {
                if (pin.device_ptr() == ptr) {
                    host_jobs->push_back(
                        weights::MoeS8tcHostJob{pin.data(), experts, rows, cols, fmt});
                    layout = weights::ExpertLayout::s8tc_16x256;
                    return;
                }
            }
        }
        kernels::moe::repack_s8tc_inplace(const_cast<void*>(ptr), experts, rows, cols, fmt, stream);
        layout = weights::ExpertLayout::s8tc_16x256;
    };
    if (ex.w13 != nullptr &&
        kernels::supports_moe_s8tc_gate_up(ex.w13_format, ex.gate_up, inter, hidden)) {
        repack_one(ex.w13, 2 * inter, hidden, ex.w13_format, ex.w13_layout);
    }
    if (ex.w2 != nullptr && kernels::supports_moe_s8tc(ex.w2_format, hidden, inter)) {
        repack_one(ex.w2, hidden, inter, ex.w2_format, ex.w2_layout);
    }
}

void repack_moe_s8tc_weights(Weights& w, int experts, int inter, int hidden, Stream stream) {
    std::vector<weights::MoeS8tcHostJob> host_jobs;
    host_jobs.reserve(w.layers.size() * 2u);
    for (LayerWeights& lw : w.layers) {
        repack_moe_s8tc_layer(lw.moe.experts, &w.moe_pinned, &host_jobs, experts, inter, hidden,
                              stream);
    }
    weights::repack_moe_s8tc_host_batch(host_jobs);
    cuda::sync_setup(stream);
}

constexpr std::size_t k_vmm_plane_min_bytes = std::size_t{2} << 20;

std::size_t cache_layer(Weights& w, LayerWeights& lw, int experts, int lru_slots,
                        int fetch_scratch_slots, Stream stream) {
    namespace cache = kernels::moe::cache;
    weights::Expert& ex = lw.moe.experts;
    if (ex.w13_format == weights::ExpertFormat::exl3 ||
        ex.w2_format == weights::ExpertFormat::exl3) {
        w.exl3_lru_disabled = true;
        return 0;
    }
    const auto e = static_cast<std::size_t>(experts);
    const std::array<const void*, cache::k_max_planes> src{
        ex.w13, ex.w13_scale, ex.w13_factor, ex.w2, ex.w2_scale, ex.w2_factor};
    const std::array<std::size_t, cache::k_max_planes> total{
        pinned_bytes(w.moe_pinned, ex.w13),
        pinned_bytes(w.moe_pinned, ex.w13_scale),
        ex.w13_factor != nullptr ? e * sizeof(float) : 0,
        pinned_bytes(w.moe_pinned, ex.w2),
        pinned_bytes(w.moe_pinned, ex.w2_scale),
        ex.w2_factor != nullptr ? e * sizeof(float) : 0,
    };
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (src[i] != nullptr && (total[i] == 0 || total[i] % e != 0)) return 0;
    }
    const int total_slots = fetch_scratch_slots + lru_slots;
    if (total_slots <= 0) return 0;
    std::size_t vram = cache::bytes(experts, lru_slots, fetch_scratch_slots);
    cache::Table t = cache::bind(w.heap.alloc(vram, 256), experts, lru_slots, fetch_scratch_slots);
    std::array<void*, cache::k_max_planes> dst{};
    std::size_t layer_slot_bytes = 0;
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (src[i] == nullptr) continue;
        const std::size_t stride = total[i] / e;
        const std::size_t pool = static_cast<std::size_t>(total_slots) * stride;
        if (cuda::vmm_supported() && pool >= k_vmm_plane_min_bytes) {
            MoeCachePlane mp{};
            mp.stride_bytes = stride;
            mp.fetch_scratch_slots = fetch_scratch_slots;
            mp.heap.reserve(pool);
            const std::size_t gran = mp.heap.granularity_bytes();
            mp.chunk_bytes = gran;
            mp.heap.grow(pool, gran);
            dst[i] = mp.heap.base();
            vram += mp.heap.mapped_bytes();
            layer_slot_bytes += stride;
            w.moe_cache_planes.push_back(std::move(mp));
        } else {
            dst[i] = w.heap.alloc(pool, 256);
            vram += pool;
        }
        t.planes[static_cast<std::size_t>(t.plane_count++)] = cache::Plane{
            static_cast<const std::byte*>(src[i]), static_cast<std::byte*>(dst[i]), stride};
    }
    ex.w13 = dst[0] != nullptr ? dst[0] : ex.w13;
    ex.w13_scale = dst[1] != nullptr ? dst[1] : ex.w13_scale;
    ex.w13_factor = dst[2] != nullptr ? static_cast<const float*>(dst[2]) : ex.w13_factor;
    ex.w2 = dst[3] != nullptr ? dst[3] : ex.w2;
    ex.w2_scale = dst[4] != nullptr ? dst[4] : ex.w2_scale;
    ex.w2_factor = dst[5] != nullptr ? static_cast<const float*>(dst[5]) : ex.w2_factor;
    cache::seed(t, stream);
    lw.moe.cache = t;
    w.moe_cache_slot_bytes += layer_slot_bytes;
    return vram;
}

void build_caches(Weights& w, const RuntimeConfig& cfg, const ModelConfig& model, Stream stream) {
    const gpu::MemoryPlan& mem_plan = cfg.memory_plan;
    const int experts = model.experts;
    if (mem_plan.resolved_spill_mode == SpillMode::hybrid && mem_plan.has_spilled_experts) {
        SpillMoeConfig scfg{};
        scfg.device_id =
            mem_plan.cards.empty() ? 0 : mem_plan.cards[0].device_id;
        scfg.max_decode_rows = k_spill_max_decode_rows;
        scfg.is_wddm = os::k_is_windows;
        scfg.use_l2_prefetch = true;
        scfg.use_vmm = cfg.kv_grow;
        std::vector<std::size_t> spill_layer_indices;
        int total_spilled_layers = 0;
        const auto e_cnt = static_cast<std::size_t>(experts);
        for (std::size_t il = 0; il < w.layers.size(); ++il) {
            const gpu::LayerExpertPlan lp =
                layer_expert_plan_for(mem_plan, static_cast<int>(il), experts);
            if (!is_layer_spilled(lp, experts)) continue;
            ++total_spilled_layers;
            if (lp.primary_vram_slots <= 0) continue;
            const weights::Expert& ex = w.layers[il].moe.experts;
            if (ex.w13_format != weights::ExpertFormat::mxfp4 ||
                ex.w2_format != weights::ExpertFormat::mxfp4 ||
                ex.w13_layout != weights::ExpertLayout::row_major ||
                ex.w2_layout != weights::ExpertLayout::row_major) {
                continue;
            }
            const std::size_t w13_tot = pinned_bytes(w.moe_pinned, ex.w13);
            const std::size_t w2_tot = pinned_bytes(w.moe_pinned, ex.w2);
            if (w13_tot == 0 || w2_tot == 0 || (w13_tot % e_cnt) != 0 || (w2_tot % e_cnt) != 0) {
                continue;
            }
            SpillMoeLayerDesc desc{};
            desc.layer = static_cast<int>(il);
            desc.vram_slots = lp.primary_vram_slots;
            desc.slot_weight = 1.0f;
            desc.w13_stride_bytes = w13_tot / e_cnt;
            desc.w2_stride_bytes = w2_tot / e_cnt;
            desc.host_experts = ex;
            desc.shape = nn::moe_shape(model, false);
            scfg.layers.push_back(desc);
            spill_layer_indices.push_back(il);
        }
        if (!scfg.layers.empty() &&
            static_cast<int>(scfg.layers.size()) == total_spilled_layers) {
            w.spill_moe = SpillMoe::create(scfg, cfg.facts, stream);
            for (std::size_t si = 0; si < spill_layer_indices.size(); ++si) {
                LayerWeights& lw = w.layers[spill_layer_indices[si]];
                lw.moe.experts = w.spill_moe->layer_gpu_view(static_cast<int>(si));
                lw.moe.spill_index = static_cast<int>(si);
            }
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "qwen4: spill-moe hybrid active (%zu layers, m_cross=%d, %.2f GiB pinned host)",
                          spill_layer_indices.size(), w.spill_moe->crossover_tokens(),
                          static_cast<double>(cuda::PinnedHost::total_pinned_bytes()) / k_gib_bytes);
            log::info(msg);
            return;
        }
    }

    std::size_t vram = 0;
    int cached = 0;
    int min_lru_slots = 0;
    bool has_fetch_scratch = false;
    w.moe_cache_planes.reserve(w.layers.size() * 2);
    for (std::size_t il = 0; il < w.layers.size(); ++il) {
        const gpu::LayerExpertPlan lp =
            layer_expert_plan_for(mem_plan, static_cast<int>(il), experts);
        if (!is_layer_spilled(lp, experts)) continue;
        if (lp.primary_vram_slots <= 0 && lp.fetch_scratch_slots <= 0) continue;
        const std::size_t b = cache_layer(w, w.layers[il], experts, lp.primary_vram_slots,
                                          lp.fetch_scratch_slots, stream);
        if (b == 0) {
            perf::state().note("moe_cache", "unsupported expert layout: layer stays zero-copy");
            continue;
        }
        vram += b;
        min_lru_slots =
            (cached == 0) ? lp.primary_vram_slots : std::min(min_lru_slots, lp.primary_vram_slots);
        if (lp.fetch_scratch_slots > 0) has_fetch_scratch = true;
        ++cached;
    }
    cuda::sync_setup(stream);
    if (cached == 0) return;
    w.moe_cache_max_slots = min_lru_slots;
    w.moe_cache_live_slots = min_lru_slots;
    w.moe_cache_floor_slots = has_fetch_scratch ? 0 : std::min(1, min_lru_slots);
    char msg[224];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: moe-cache %d/%d slots x %d layers (%.2f GiB VRAM), %.2f GiB pinned host",
                  min_lru_slots, experts, cached, static_cast<double>(vram) / k_gib_bytes,
                  static_cast<double>(cuda::PinnedHost::total_pinned_bytes()) / k_gib_bytes);
    log::info(msg);
}

struct CheckpointLoad {
    std::unique_ptr<Weights> weights;
    bool has_exl3 = false;
    std::vector<std::array<uint8_t, 32>> pack_ids;
};

uint64_t hash_extra_files(uint64_t h, std::span<const std::filesystem::path> extras,
                          std::span<const std::array<uint8_t, 32>> pack_ids) {
    for (const auto& pid : pack_ids) {
        h = math::fnv1a64(pid.data(), pid.size(), h);
    }
    for (const std::filesystem::path& p : extras) {
        if (p.empty()) continue;
        std::error_code ec;
        h = math::fnv1a64(os::path_utf8(p), h);
        const uint64_t sz = std::filesystem::file_size(p, ec);
        const auto mtime = std::filesystem::last_write_time(p, ec);
        h = math::hash_combine(h, sz);
        h = math::hash_combine(h, static_cast<uint64_t>(mtime.time_since_epoch().count()));
    }
    return h;
}

CheckpointLoad load_checkpoint_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                       Stream stream) {
    std::vector<std::filesystem::path> extra = cfg.extra_weights;
    const bool has_ple_override = cfg.ple_path.has_value() && !cfg.ple_path->empty();
    if (has_ple_override) {
        extra.push_back(*cfg.ple_path);
    }
    checkpoint::Bundle bundle(cfg.model_path, extra,
                              checkpoint::BundleOptions{.allow_override = has_ple_override});
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("qwen4 load: Pack v3 SHA-256 verification failed");
    }
    std::vector<std::array<uint8_t, 32>> pack_ids = bundle.pack_ids();
    cuda::Uploader uploader;

    auto w = std::make_unique<Weights>();

    weights::DenseFormat dense_fmt = cfg.profile.precision.dense;
    if (dense_fmt == weights::DenseFormat::mxfp8 && !cfg.facts.has_block_scaled_mma) {
        dense_fmt = cfg.facts.has_fp8 ? weights::DenseFormat::fp8 : weights::DenseFormat::int8;
    }
    if (dense_fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        dense_fmt = weights::DenseFormat::int8;
    }
    const bool dense_fp8_repack = cfg.policy.dense_fp8_repack && cfg.facts.has_fp8;
    Loader ld(bundle, uploader, w->heap, stream, dense_fmt, cfg.profile.precision.exl3_dense,
              dense_fp8_repack);

    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int gdn_k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int gdn_conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k;
    const int gdn_key_dim = gdn_k_heads * gdn_hd;
    const int gdn_val_dim = gdn_v_heads * gdn_hd;
    const int gdn_qkv_dim = 2 * gdn_key_dim + gdn_val_dim;
    const int idx_q_heads = model.indexer_q_heads > 0 ? model.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model.indexer_kv_heads > 0 ? model.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int full_iv = model.full_attn_interval > 0 ? model.full_attn_interval : k_full_interval;
    const int ple_embed_dim = model.ple_embed_dim > 0 ? model.ple_embed_dim : k_ple_embed_dim;
    const int ple_conv_k = model.ple_conv_k > 0 ? model.ple_conv_k : k_ple_conv_k;

    const std::string embed_name =
        ld.is_gguf() ? std::string("token_embd.weight") : (ld.hf_prefix() + "embed_tokens.weight");
    const std::string head_name =
        ld.is_gguf() ? (bundle.contains("output.weight") ? std::string("output.weight") : embed_name)
                     : (has_hf_linear(bundle, "lm_head.weight") ? std::string("lm_head.weight")
                                                                : embed_name);

    std::unique_ptr<lora::Stack> lora_stack;
    if (!cfg.loras.empty()) {
        LoraMap lmap{};
        lmap.bundle = &bundle;
        lmap.is_gguf = ld.is_gguf();
        lmap.hf_prefix = ld.hf_prefix();
        lmap.embed_name = embed_name;
        lmap.head_name = head_name;
        lmap.num_layers = model.num_layers;
        lmap.full_iv = full_iv;
        lmap.q_rows = q_heads * head_dim * 2;
        lmap.kv_rows = kv_heads * head_dim;
        lmap.gdn_qkv_dim = gdn_qkv_dim;
        lmap.gdn_val_dim = gdn_val_dim;
        lmap.gdn_v_heads = gdn_v_heads;
        lmap.idx_q_rows = idx_q_heads * idx_hd;
        lmap.hc_lowrank = hc_lowrank;

        std::vector<lora::File> lfiles;
        lfiles.reserve(cfg.loras.size());
        for (const auto& [path, scale] : cfg.loras) {
            lfiles.push_back(lora::File{path, scale, lora::Apply::fold});
        }
        const std::vector<lora::Linear> linears =
            collect_dense_linears(lmap, model, cfg.policy.is_embed_host);
        lora::KeyPolicy policy{};
        policy.ctx = &lmap;
        policy.alias = &resolve_lora_alias;
        if (const gguf::File* gf = bundle.gguf()) {
            if (const auto arch = gf->kv_string("general.architecture")) {
                policy.expected_arch = std::string(*arch);
            }
        }
        lora_stack = std::make_unique<lora::Stack>(lora::open(lfiles, linears, std::move(policy)));
        ld.set_lora(lora_stack.get());
    }

    const checkpoint::TensorInfo& embed_ti = bundle.require(embed_name);
    if (cfg.policy.is_embed_host) {
        const bool native_quant = !is_float_storage(embed_ti.storage);
        const std::optional<weights::DenseFormat> efmt_opt =
            native_quant ? model::storage_to_dense(embed_ti.storage)
                         : std::optional<weights::DenseFormat>{weights::DenseFormat::bf16};
        SEPPIA_CHECK(efmt_opt.has_value(), "qwen4 load: unsupported quantized embed storage");
        const weights::DenseFormat efmt = *efmt_opt;
        const std::size_t host_bytes =
            native_quant ? embed_ti.bytes
                         : (static_cast<std::size_t>(vocab) * hidden * sizeof(uint16_t));
        auto copy_embed_host = [&](void* dst) {
            if (native_quant || embed_ti.storage == weights::Storage::bf16) {
                uploader.read_host(dst, embed_ti.mapped, embed_ti.file_offset, host_bytes,
                                   embed_ti.data);
            } else {
                const std::vector<float> vals = bundle.read_f32(embed_name);
                auto* bf = static_cast<uint16_t*>(dst);
                for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
            }
        };
        const std::size_t headroom_bytes = os::host_pin_headroom_bytes();
        bool embed_uva_ok = false;
        if (os::has_ram_headroom(host_bytes, headroom_bytes)) {
            if (auto mapped = cuda::try_map(host_bytes, headroom_bytes)) {
                copy_embed_host(mapped->data());
                w->embed = weights::Dense{mapped->device_ptr(), nullptr, nullptr, nullptr, vocab,
                                          hidden, 0, efmt};
                w->embed_mapped = std::move(*mapped);
                w->embed_on_host = false;
                embed_uva_ok = true;
            } else if (auto pinned = cuda::try_pin(host_bytes, headroom_bytes)) {
                if (void* dev_ptr = pinned->device_ptr(); dev_ptr != nullptr) {
                    copy_embed_host(pinned->data());
                    w->embed = weights::Dense{dev_ptr, nullptr, nullptr, nullptr, vocab, hidden, 0,
                                              efmt};
                    w->embed_pinned = std::move(*pinned);
                    w->embed_on_host = false;
                    embed_uva_ok = true;
                }
            }
        }
        if (!embed_uva_ok) {
            perf::state().note("embed_host_unmapped",
                               "qwen4 load: embedding table fell back from UVA to host staging");
            const std::size_t bf_bytes =
                static_cast<std::size_t>(vocab) * hidden * sizeof(uint16_t);
            auto pinned = os::has_ram_headroom(bf_bytes, headroom_bytes)
                              ? cuda::try_pin(bf_bytes, headroom_bytes)
                              : std::nullopt;
            if (!pinned) {
                perf::state().note("unpinned_host",
                                   "qwen4 load: host embedding table fell back to pageable");
            }
            w->embed_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(bf_bytes);
            if (embed_ti.storage == weights::Storage::bf16) {
                uploader.read_host(w->embed_pinned.data(), embed_ti.mapped, embed_ti.file_offset,
                                   bf_bytes, embed_ti.data);
            } else if (native_quant) {
                SEPPIA_CHECK(vocab > 0 && (embed_ti.bytes % static_cast<std::size_t>(vocab)) == 0,
                             "qwen4 load: quantized embed row stride mismatch");
                const std::size_t row_q_bytes = embed_ti.bytes / static_cast<std::size_t>(vocab);
                constexpr int k_chunk_rows = 4096;
                const int max_chunk = std::min(vocab, k_chunk_rows);
                cuda::DeviceBuffer d_raw(static_cast<std::size_t>(max_chunk) * row_q_bytes);
                cuda::DeviceBuffer d_bf16(static_cast<std::size_t>(max_chunk) *
                                          static_cast<std::size_t>(hidden) * sizeof(uint16_t));
                auto* dst_bf = reinterpret_cast<uint16_t*>(w->embed_pinned.data());
                for (int r0 = 0; r0 < vocab; r0 += max_chunk) {
                    const int rows = std::min(max_chunk, vocab - r0);
                    const std::size_t q_off = static_cast<std::size_t>(r0) * row_q_bytes;
                    const std::size_t q_bytes = static_cast<std::size_t>(rows) * row_q_bytes;
                    const cuda::UploadSlice sl{
                        embed_ti.mapped,
                        embed_ti.file_offset + q_off,
                        q_bytes,
                        d_raw.data(),
                        embed_ti.mapped ? nullptr : (embed_ti.data ? (embed_ti.data + q_off) : nullptr),
                    };
                    uploader.upload(std::span<const cuda::UploadSlice>{&sl, 1}, stream);
                    kernels::dense::dequant_rows(
                        weights::Dense{d_raw.data(), nullptr, nullptr, nullptr, rows, hidden, 0,
                                       efmt},
                        d_bf16.data(), stream);
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst_bf + static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden),
                        d_bf16.data(),
                        static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden) *
                            sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, stream));
                }
                cuda::sync_setup(stream);
            } else {
                const std::vector<float> vals = bundle.read_f32(embed_name);
                auto* bf = reinterpret_cast<uint16_t*>(w->embed_pinned.data());
                for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
            }
            w->embed = weights::Dense{w->embed_pinned.data(), nullptr, nullptr, nullptr, vocab,
                                      hidden, 0, weights::DenseFormat::bf16};
            w->embed_on_host = true;
        }
    } else {
        w->embed = ld.dense(embed_name, vocab, hidden, weights::DenseFormat::bf16, true, false,
                            false);
        w->embed_on_host = false;
    }

    const bool is_exl3_ckpt =
        !ld.is_gguf() &&
        (has_exl3_module(bundle, lora::strip_weight_suffix(head_name)) ||
         has_exl3_module(bundle, ld.hf_prefix() + "layers.0.mlp.experts.0.gate_proj"));
    const std::optional<weights::DenseFormat> hc_head_fmt =
        is_exl3_ckpt ? std::optional<weights::DenseFormat>(weights::DenseFormat::bf16)
                     : std::nullopt;
    w->hc_head = load_hc(ld, "output_hc", ld.hf_prefix() + "hyper_connection_mixer.", hc_count,
                         hidden, hc_lowrank, false, hc_head_fmt, false);
    const bool allow_head_s8tc =
        ld.is_gguf() && bundle.contains(head_name) &&
        bundle.require(head_name).storage == weights::Storage::q6_k;
    weights::DenseFormat head_fmt =
        (cfg.policy.head == weights::DenseFormat::mxfp8) ? weights::DenseFormat::fp8
                                                         : cfg.policy.head;
    if (head_fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        head_fmt = weights::DenseFormat::int8;
    }
    w->lm_head =
        ld.dense(head_name, vocab, hidden, head_fmt, false, allow_head_s8tc, false);

    w->layers.resize(static_cast<std::size_t>(model.num_layers));
    w->resolved_policy.wproj.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.wo.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.w13_expert.resize(static_cast<std::size_t>(model.num_layers),
                                         weights::ExpertFormat::bf16);
    w->resolved_policy.w2_expert.resize(static_cast<std::size_t>(model.num_layers),
                                        weights::ExpertFormat::bf16);
    w->resolved_policy.head = w->lm_head.format;
    w->resolved_policy.embed = w->embed.format;
    w->resolved_policy.is_embed_host = cfg.policy.is_embed_host;
    w->resolved_policy.dense_fp8_repack = dense_fp8_repack;

    int spilled_layers = 0;
    for (int il = 0; il < model.num_layers; ++il) {
        if (is_layer_spilled(layer_expert_plan_for(cfg.memory_plan, il, experts), experts)) {
            ++spilled_layers;
        }
    }
    w->moe_host_layers = spilled_layers;
    w->moe_host_bytes = cfg.memory_plan.expert_ram_bytes;
    if (spilled_layers > 0) {
        w->moe_pinned.reserve(static_cast<std::size_t>(spilled_layers) * 6);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "qwen4: moe-host %d/%d layers backed in pinned host RAM",
                      spilled_layers, model.num_layers);
        log::info(msg);
    }

    log::progress("load", "done=0 total=" + std::to_string(model.num_layers) + " label=weights");
    for (int il = 0; il < model.num_layers; ++il) {
        LayerWeights& lw = w->layers[static_cast<std::size_t>(il)];
        lw.idx = il;
        lw.full_attn = is_full_attn(il, full_iv);
        lw.has_ple = (il == model.ple_layer_idx);

        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = ld.hf_prefix() + "layers." + std::to_string(il) + ".";

        lw.hc_attn = load_hc(ld, gp + "hc_attn", hp + "attn_hyper_connection.", hc_count, hidden,
                             hc_lowrank, true);
        lw.hc_mlp = load_hc(ld, gp + "hc_ffn", hp + "mlp_hyper_connection.", hc_count, hidden,
                            hc_lowrank, true);

        if (lw.full_attn) {
            if (ld.is_gguf()) {
                if (bundle.contains(gp + "attn_qkv.weight")) {
                    const int total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
                    lw.qsa.qkv = ld.dense(gp + "attn_qkv.weight", total_qkv, hidden);
                } else {
                    lw.qsa.qkv = ld.dense_stacked({{gp + "attn_q.weight", q_heads * head_dim * 2},
                                                   {gp + "attn_k.weight", kv_heads * head_dim},
                                                   {gp + "attn_v.weight", kv_heads * head_dim}},
                                                  hidden);
                    if (lw.qsa.qkv.data == nullptr) {
                        lw.qsa.q = ld.dense(gp + "attn_q.weight", q_heads * head_dim * 2, hidden);
                        lw.qsa.k = ld.dense(gp + "attn_k.weight", kv_heads * head_dim, hidden);
                        lw.qsa.v = ld.dense(gp + "attn_v.weight", kv_heads * head_dim, hidden);
                    }
                }
                lw.qsa.o = ld.dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
                lw.qsa.q_norm = ld.norm_f32(gp + "attn_q_norm.weight", head_dim, false);
                lw.qsa.k_norm = ld.norm_f32(gp + "attn_k_norm.weight", head_dim, false);
                lw.qsa.idx_q = ld.dense(gp + "indexer.q_proj.weight", idx_q_heads * idx_hd, hidden,
                                        weights::DenseFormat::bf16);
                lw.qsa.idx_k = ld.dense(gp + "indexer.k_proj.weight", idx_kv_heads * idx_hd, hidden,
                                        weights::DenseFormat::bf16);
                lw.qsa.idx_q_norm = ld.norm_f32(gp + "indexer.q_norm.weight", idx_hd, false);
                lw.qsa.idx_k_norm = ld.norm_f32(gp + "indexer.k_norm.weight", idx_hd, false);
            } else {
                const std::string ap = hp + "self_attn.";
                const int q_rows = q_heads * head_dim * 2;
                const int kv_rows = kv_heads * head_dim;
                if (!ld.has_lora(ap + "q_proj.weight") && !ld.has_lora(ap + "k_proj.weight") &&
                    !ld.has_lora(ap + "v_proj.weight") &&
                    ld.exl3_dense_mode() == weights::Exl3DenseMode::q8_0 &&
                    has_exl3_module(bundle, ap + "q_proj") &&
                    has_exl3_module(bundle, ap + "k_proj") &&
                    has_exl3_module(bundle, ap + "v_proj") && (q_rows % 128) == 0 &&
                    (kv_rows % 128) == 0 && (hidden % 128) == 0) {
                    lw.qsa.qkv = ld.load_stacked_exl3_3(ap + "q_proj", q_rows, ap + "k_proj",
                                                        kv_rows, ap + "v_proj", kv_rows, hidden);
                } else if (ld.can_stack_float({{ap + "q_proj.weight", q_rows},
                                               {ap + "k_proj.weight", kv_rows},
                                               {ap + "v_proj.weight", kv_rows}})) {
                    lw.qsa.qkv = ld.load_stacked_float({{ap + "q_proj.weight", q_rows},
                                                        {ap + "k_proj.weight", kv_rows},
                                                        {ap + "v_proj.weight", kv_rows}},
                                                       hidden);
                } else {
                    lw.qsa.q = ld.dense(ap + "q_proj.weight", q_rows, hidden);
                    lw.qsa.k = ld.dense(ap + "k_proj.weight", kv_rows, hidden);
                    lw.qsa.v = ld.dense(ap + "v_proj.weight", kv_rows, hidden);
                }
                lw.qsa.o = ld.dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
                lw.qsa.q_norm = ld.norm_f32(ap + "q_norm.weight", head_dim, true);
                lw.qsa.k_norm = ld.norm_f32(ap + "k_norm.weight", head_dim, true);
                lw.qsa.idx_qk = ld.dense(ap + "indexer.index_qk_proj.weight",
                                         (idx_q_heads + idx_kv_heads) * idx_hd, hidden,
                                         weights::DenseFormat::bf16);
                lw.qsa.idx_q_norm = ld.norm_f32(ap + "indexer.q_layernorm.weight", idx_hd, true);
                lw.qsa.idx_k_norm = ld.norm_f32(ap + "indexer.k_layernorm.weight", idx_hd, true);
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.qsa.qkv.data ? lw.qsa.qkv.format : lw.qsa.q.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.qsa.o.format;
        } else {
            if (ld.is_gguf()) {
                const bool has_qkv_gate = bundle.contains(gp + "attn_qkv_gate.weight");
                const bool has_ba = bundle.contains(gp + "ssm_beta_alpha.weight");
                const bool ba_slice_aligned =
                    ((gdn_qkv_dim + gdn_val_dim) % 16) == 0 && ((2 * gdn_v_heads) % 16) == 0;
                if (has_qkv_gate && has_ba && ba_slice_aligned) {
                    lw.gdn.qkv_z =
                        ld.dense_stacked({{gp + "attn_qkv_gate.weight", gdn_qkv_dim + gdn_val_dim},
                                          {gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads}},
                                         hidden, false);
                    if (lw.gdn.qkv_z.data != nullptr) {
                        const auto qkvz_slice =
                            weights::slice_rows(lw.gdn.qkv_z, 0, gdn_qkv_dim + gdn_val_dim);
                        const auto ba_slice = weights::slice_rows(
                            lw.gdn.qkv_z, gdn_qkv_dim + gdn_val_dim, 2 * gdn_v_heads);
                        SEPPIA_CHECK(qkvz_slice.has_value() && ba_slice.has_value(),
                                     "qwen4 load: failed to slice stacked gdn.qkv_z_ba");
                        lw.gdn.ba = *ba_slice;
                        lw.gdn.qkv_z_has_ba = true;
                    }
                }
                if (!lw.gdn.qkv_z_has_ba) {
                    if (has_qkv_gate) {
                        lw.gdn.qkv_z =
                            ld.dense(gp + "attn_qkv_gate.weight", gdn_qkv_dim + gdn_val_dim, hidden);
                    } else {
                        lw.gdn.qkv = ld.dense(gp + "attn_qkv.weight", gdn_qkv_dim, hidden);
                        lw.gdn.z = ld.dense(gp + "attn_gate.weight", gdn_val_dim, hidden);
                    }
                    if (has_ba) {
                        lw.gdn.ba = ld.dense(gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads, hidden,
                                             weights::DenseFormat::bf16);
                    } else {
                        lw.gdn.b = ld.dense(gp + "ssm_beta.weight", gdn_v_heads, hidden,
                                            weights::DenseFormat::bf16);
                        lw.gdn.a = ld.dense(gp + "ssm_alpha.weight", gdn_v_heads, hidden,
                                            weights::DenseFormat::bf16);
                    }
                }
                lw.gdn.conv_w = ld.norm_f32(
                    gp + "ssm_conv1d.weight",
                    static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k, false);
                lw.gdn.a_log = ld.norm_f32(gp + "ssm_a", gdn_v_heads, false);
                lw.gdn.dt_bias = ld.norm_f32(gp + "ssm_dt.bias", gdn_v_heads, false);
                lw.gdn.norm_w = ld.norm_f32(gp + "ssm_norm.weight", gdn_hd, false);
                lw.gdn.out = ld.dense(gp + "ssm_out.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = true;
                lw.gdn.head_map = kernels::gdn::HeadMap::tiled;
            } else {
                const std::string lp = hp + "linear_attn.";
                const bool exl3_qkvz = !ld.has_lora(lp + "in_proj_qkv.weight") &&
                                       !ld.has_lora(lp + "in_proj_z.weight") &&
                                       ld.exl3_dense_mode() == weights::Exl3DenseMode::q8_0 &&
                                       has_exl3_module(bundle, lp + "in_proj_qkv") &&
                                       has_exl3_module(bundle, lp + "in_proj_z") &&
                                       (gdn_qkv_dim % 128) == 0 && (gdn_val_dim % 128) == 0 &&
                                       (hidden % 128) == 0;
                if (exl3_qkvz) {
                    lw.gdn.qkv_z = ld.load_stacked_exl3_2(lp + "in_proj_qkv", gdn_qkv_dim,
                                                          lp + "in_proj_z", gdn_val_dim, hidden);
                } else if (ld.can_stack_float({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                               {lp + "in_proj_z.weight", gdn_val_dim},
                                               {lp + "in_proj_b.weight", gdn_v_heads},
                                               {lp + "in_proj_a.weight", gdn_v_heads}})) {
                    lw.gdn.qkv_z = ld.load_stacked_float({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                                          {lp + "in_proj_z.weight", gdn_val_dim},
                                                          {lp + "in_proj_b.weight", gdn_v_heads},
                                                          {lp + "in_proj_a.weight", gdn_v_heads}},
                                                         hidden);
                    const auto qkvz_slice =
                        weights::slice_rows(lw.gdn.qkv_z, 0, gdn_qkv_dim + gdn_val_dim);
                    const auto ba_slice = weights::slice_rows(
                        lw.gdn.qkv_z, gdn_qkv_dim + gdn_val_dim, 2 * gdn_v_heads);
                    SEPPIA_CHECK(qkvz_slice.has_value() && ba_slice.has_value(),
                                 "qwen4 load: failed to slice stacked gdn.ba");
                    lw.gdn.ba = *ba_slice;
                    lw.gdn.qkv_z_has_ba = true;
                    ld.note_exl3_stacked_ba();
                } else if (ld.can_stack_float({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                               {lp + "in_proj_z.weight", gdn_val_dim}})) {
                    lw.gdn.qkv_z = ld.load_stacked_float({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                                          {lp + "in_proj_z.weight", gdn_val_dim}},
                                                         hidden);
                } else {
                    lw.gdn.qkv = ld.dense(lp + "in_proj_qkv.weight", gdn_qkv_dim, hidden);
                    lw.gdn.z = ld.dense(lp + "in_proj_z.weight", gdn_val_dim, hidden);
                }
                if (!lw.gdn.qkv_z_has_ba) {
                    if (ld.can_stack_float({{lp + "in_proj_b.weight", gdn_v_heads},
                                            {lp + "in_proj_a.weight", gdn_v_heads}})) {
                        lw.gdn.ba = ld.load_stacked_float({{lp + "in_proj_b.weight", gdn_v_heads},
                                                           {lp + "in_proj_a.weight", gdn_v_heads}},
                                                          hidden, weights::DenseFormat::bf16);
                        ld.note_exl3_stacked_ba();
                    } else {
                        lw.gdn.b = ld.dense(lp + "in_proj_b.weight", gdn_v_heads, hidden,
                                            weights::DenseFormat::bf16);
                        lw.gdn.a = ld.dense(lp + "in_proj_a.weight", gdn_v_heads, hidden,
                                            weights::DenseFormat::bf16);
                    }
                }
                lw.gdn.conv_w = ld.norm_f32(
                    lp + "conv1d.weight",
                    static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k, false);
                lw.gdn.a_log = ld.norm_f32(lp + "A_log", gdn_v_heads, false);
                lw.gdn.dt_bias = ld.norm_f32(lp + "dt_bias", gdn_v_heads, false);
                lw.gdn.norm_w = ld.norm_f32(lp + "norm.weight", gdn_hd, false);
                lw.gdn.out = ld.dense(lp + "out_proj.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = false;
                lw.gdn.head_map = kernels::gdn::HeadMap::grouped;
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.gdn.qkv_z.data ? lw.gdn.qkv_z.format : lw.gdn.qkv.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.gdn.out.format;
        }

        if (lw.has_ple) {
            if (ld.is_gguf()) {
                if (bundle.contains(gp + "ple_key.weight")) {
                    lw.ple.key = ld.dense(gp + "ple_key.weight", hc_dim, ple_embed_dim,
                                          weights::DenseFormat::bf16);
                    lw.ple.value = ld.dense(gp + "ple_value.weight", hidden, ple_embed_dim,
                                            weights::DenseFormat::bf16);
                    lw.ple.norm_key = ld.norm_f32(gp + "ple_norm_key.weight", hc_dim, false);
                    lw.ple.norm_query = ld.norm_f32(gp + "ple_norm_query.weight", hc_dim, false);
                    lw.ple.norm_conv = ld.norm_f32(gp + "ple_norm_conv.weight", hc_dim, false);
                    lw.ple.conv_w = ld.norm_f32(
                        gp + "ple_conv1d.weight",
                        static_cast<std::size_t>(hc_dim) * ple_conv_k, false);
                }
            } else {
                const std::string pp = hp + "ple.";
                if (has_hf_linear(bundle, pp + "key_proj.weight")) {
                    lw.ple.key = ld.dense(pp + "key_proj.weight", hc_dim, ple_embed_dim,
                                          weights::DenseFormat::bf16);
                    lw.ple.value = ld.dense(pp + "value_proj.weight", hidden, ple_embed_dim,
                                            weights::DenseFormat::bf16);
                    lw.ple.norm_key = ld.norm_f32(pp + "norm_key.weight", hc_dim, true);
                    lw.ple.norm_query = ld.norm_f32(pp + "norm_query.weight", hc_dim, true);
                    lw.ple.norm_conv = ld.norm_f32(pp + "norm_conv.weight", hc_dim, true);
                    lw.ple.conv_w = ld.norm_f32(
                        pp + "conv1d.weight",
                        static_cast<std::size_t>(hc_dim) * ple_conv_k, false);
                }
            }
        }

        const gpu::LayerExpertPlan layer_plan =
            layer_expert_plan_for(cfg.memory_plan, il, experts);
        std::vector<cuda::PinnedHost>* host_pool =
            is_layer_spilled(layer_plan, experts) ? &w->moe_pinned : nullptr;
        if (ld.is_gguf()) {
            lw.moe.router_w = ld.bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden);
            lw.moe.experts = ld.experts_for_layer(il, experts, moe_inter, hidden, {}, host_pool);
            lw.moe.shared_gate = ld.dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
            lw.moe.shared_up = ld.dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
            lw.moe.shared_down = ld.dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
            lw.moe.shared_gate_inp =
                ld.dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, weights::DenseFormat::bf16);
        } else {
            const std::string mp = hp + "mlp.";
            lw.moe.router_w = ld.bf16_matrix(mp + "gate.weight", experts, hidden);
            lw.moe.experts = ld.experts_for_layer(il, experts, moe_inter, hidden, {}, host_pool);
            lw.moe.shared_gate = ld.dense(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
            lw.moe.shared_up = ld.dense(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
            lw.moe.shared_down = ld.dense(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
            lw.moe.shared_gate_inp = ld.dense(mp + "shared_expert_gate.weight", 1, hidden,
                                              weights::DenseFormat::bf16);
        }
        lw.moe.expert_lora = ld.load_experts_lora(il, hidden);
        w->resolved_policy.w13_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w13_format;
        w->resolved_policy.w2_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w2_format;
        if (ld.exl3_moe_layers() > 0 && ((il + 1) % 8) == 0) {
            ld.flush();
        }
        log::progress("load", "done=" + std::to_string(il + 1) + " total=" +
                                  std::to_string(model.num_layers) + " label=weights");
    }

    ld.flush();
    uploader.drain();
    cuda::sync_setup(stream);
    repack_moe_s8tc_weights(*w, experts, moe_inter, hidden, stream);
    if (lora_stack) {
        lora::verify_all_applied(*lora_stack, lora::Apply::fold, ld.lora_applied_targets(),
                                 "qwen4 load");
        SEPPIA_CHECK(ld.read_exl3_bad_count() == 0u,
                     "qwen4 load: nonfinite or FP16-overflow weight after LoRA fold");
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: folded LoRA into %d dense tensor(s) (%.3f GiB) and %d expert adapter(s)",
                      ld.lora_tensors(), static_cast<double>(ld.lora_bytes()) / k_gib_bytes,
                      ld.lora_expert_tensors());
        log::info(msg);
    }
    const bool has_exl3 = ld.exl3_dense_count() > 0 || ld.exl3_transcoded_count() > 0 ||
                          ld.exl3_moe_layers() > 0;
    if (has_exl3) {
        const uint32_t bad_cnt = ld.read_exl3_bad_count();
        SEPPIA_CHECK(bad_cnt == 0u,
                     "qwen4 load: nonfinite or FP16-overflow weight during EXL3 dense transcode");
        const std::string_view hc_dn_s = weights::name_of(w->hc_head.down.format);
        const std::string_view hc_up_s = weights::name_of(w->hc_head.up.format);
        const std::string_view head_s = weights::name_of(w->lm_head.format);
        const std::string_view mode_s = weights::name_of(ld.exl3_dense_mode());
        char msg[512];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: loaded EXL3 (%d native dense, %d transcoded dense [mode=%.*s, "
                      "%.3f GiB, stacked=%d hc_di/%d qkv_z/%d ba/%d qsa_qkv, bad=%u], %d MoE layers, "
                      "%d shared-suh, %d stripped-moe, %.3f GiB EXL3 VRAM; hc_head=%.*s/%.*s, "
                      "head=%.*s; mtp skipped)",
                      ld.exl3_dense_count(), ld.exl3_transcoded_count(),
                      static_cast<int>(mode_s.size()), mode_s.data(),
                      static_cast<double>(ld.exl3_transcoded_bytes()) / k_gib_bytes,
                      ld.exl3_stacked_hc_di(), ld.exl3_stacked_qkv_z(), ld.exl3_stacked_ba(),
                      ld.exl3_stacked_qsa_qkv(), bad_cnt, ld.exl3_moe_layers(),
                      ld.exl3_shared_suh_layers(), ld.exl3_stripped_moe_layers(),
                      static_cast<double>(ld.exl3_gpu_bytes()) / k_gib_bytes,
                      static_cast<int>(hc_dn_s.size()), hc_dn_s.data(),
                      static_cast<int>(hc_up_s.size()), hc_up_s.data(),
                      static_cast<int>(head_s.size()), head_s.data());
        log::info(msg);
    }
    if (ld.fp8_repack_count() > 0) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: repacked %d GGUF dense tensor(s) to FP8 (%.3f GiB)",
                      ld.fp8_repack_count(),
                      static_cast<double>(ld.fp8_repack_bytes()) / k_gib_bytes);
        log::info(msg);
    }
    if (ld.mixed_gate_up_layers() > 0) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: transcoded %d mixed gate/up MoE layer(s) (%.3f GiB)",
                      ld.mixed_gate_up_layers(),
                      static_cast<double>(ld.mixed_gate_up_bytes()) / k_gib_bytes);
        log::info(msg);
    }
    build_caches(*w, cfg, model, stream);
    w->heap.trim();
    ld.release_scratch();

    if (model.ple_layer_idx >= 0) {
        const PleParams ple_params = PleParams::from_bundle(model, bundle);
        w->has_ple_table = w->ple_table.load_from_bundle(ple_params, bundle, false);
    }

    if (ld.is_gguf()) {
        const std::string mtp_pfx = "blk." + std::to_string(model.num_layers) + ".";
        w->has_mtp_tensors = bundle.contains(mtp_pfx + "nextn.eh_proj.weight") &&
                             bundle.contains(mtp_pfx + "nextn.enorm.weight") &&
                             bundle.contains(mtp_pfx + "nextn.hnorm.weight");
    } else {
        w->has_mtp_tensors = bundle.contains("mtp.fc_embedding.weight") &&
                             bundle.contains("mtp.fc_hidden.weight") &&
                             bundle.contains("mtp.layers.0.self_attn.q_proj.weight");
        if (!w->has_mtp_tensors && ld.exl3_moe_layers() > 0) {
            for (const std::string_view n : bundle.names()) {
                if ((n.starts_with("mtp.") || n.starts_with("model.mtp.")) &&
                    n.ends_with(".trellis")) {
                    w->exl3_mtp_disabled = true;
                    break;
                }
            }
        }
    }

    return CheckpointLoad{std::move(w), has_exl3, std::move(pack_ids)};
}

}  // namespace

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream) {
    CheckpointLoad loaded = load_checkpoint_weights(cfg, model, stream);
    std::unique_ptr<Weights> w = std::move(loaded.weights);

    if (model.ple_layer_idx >= 0) {
        if (!w->has_ple_table) {
            log::warn("qwen4: PLE n-gram table not found in checkpoint; "
                      "running with PLE disabled (pass --ple-path to load external table)");
        } else {
            os::trim_working_set();
            const bool can_uva = w->ple_table.loaded() &&
                                 kernels_q4::supports_ple_uva_storage(w->ple_table.storage()) &&
                                 (w->ple_table.params().head_dim % 32) == 0;
            const bool want_uva =
                cfg.ple_io == PleIoPreference::auto_pick || cfg.ple_io == PleIoPreference::ram;
            bool uva_ok = false;
            if (want_uva && can_uva) {
                const std::size_t ple_bytes = w->ple_table.total_bytes();
                const std::size_t headroom_bytes = os::host_pin_headroom_bytes();
                std::string pin_err;
                if (auto pinned = cuda::try_pin(ple_bytes, headroom_bytes, &pin_err);
                    pinned.has_value()) {
                    if (void* dev_ptr = pinned->device_ptr(&pin_err); dev_ptr != nullptr) {
                        w->ple_table.copy_all_shards_to(pinned->data());
                        w->ple_uva_pinned = std::move(*pinned);
                        w->ple_uva_dev_ptr = dev_ptr;
                        w->ple_table.adopt_external_contiguous(w->ple_uva_pinned.data());

                        const PleParams& pp = w->ple_table.params();
                        kernels_q4::PleDeviceParams dp{};
                        for (int i = 0; i < k_max_ple_ngram; ++i) {
                            dp.multipliers[i] = pp.multipliers[static_cast<std::size_t>(i)];
                        }
                        for (int h = 0; h < k_max_ple_heads; ++h) {
                            dp.head_vocab_sizes[h] =
                                pp.head_vocab_sizes[static_cast<std::size_t>(h)];
                            dp.head_offsets[h] = pp.head_offsets[static_cast<std::size_t>(h)];
                        }
                        dp.total_rows = w->ple_table.total_rows();
                        dp.ngram_size = pp.ngram_size;
                        dp.heads_per_ngram = pp.heads_per_ngram;
                        dp.n_heads = pp.n_heads;
                        dp.head_dim = pp.head_dim;
                        dp.eos_token_id = pp.eos_token_id;
                        dp.fallback_token_id =
                            pp.image_token_id != 0 ? pp.image_token_id : pp.eos_token_id;
                        dp.fp8_scale = w->ple_table.fp8_scale();
                        w->ple_dev_params = dp;
                        uva_ok = true;

                        char msg[160];
                        std::snprintf(msg, sizeof(msg),
                                      "qwen4: PLE io=ram (UVA pinned %.2f GiB, zero-copy GPU gather)",
                                      static_cast<double>(ple_bytes) / k_gib_bytes);
                        log::info(msg);
                    }
                }
                if (!uva_ok && !pin_err.empty()) {
                    perf::state().note("ple_uva_fallback", pin_err.c_str());
                    log::info("qwen4: PLE UVA pin skipped (" + pin_err + "); using host staging");
                }
            } else if (cfg.ple_io == PleIoPreference::ram && !can_uva) {
                perf::state().note("ple_uva_fallback",
                                   "qwen4: PLE table incompatible with UVA; using host staging");
                log::info("qwen4: PLE io=ram requested but table incompatible with UVA; using host staging");
            }
            if (!uva_ok) {
                const std::size_t ple_bytes = w->ple_table.total_bytes();
                const bool use_direct =
                    cfg.ple_io == PleIoPreference::direct ||
                    (cfg.ple_io == PleIoPreference::auto_pick &&
                     select_ple_host_io_mode(ple_bytes) == PleIoMode::direct);
                if (use_direct) {
                    const std::size_t cache_bytes =
                        select_ple_cache_bytes(ple_bytes, cfg.ple_cache_bytes);
                    const bool unbuffered = w->ple_table.enable_direct_io(cache_bytes);
                    perf::state().note(
                        "ple_direct_io",
                        cfg.ple_io == PleIoPreference::direct
                            ? "qwen4: streaming PLE table via direct SSD reads (--ple-io direct)"
                            : "qwen4: host RAM tight; streaming PLE table via direct SSD reads");
                    const char* io_desc = unbuffered ? "unbuffered SSD" : "O_DIRECT unavailable";
                    char msg[224];
                    if (w->ple_table.has_ram_cache()) {
                        std::snprintf(
                            msg, sizeof(msg),
                            "qwen4: PLE io=direct (%.2f GiB %s, %.0f MiB RAM cache, %zu slots)",
                            static_cast<double>(ple_bytes) / k_gib_bytes, io_desc,
                            static_cast<double>(w->ple_table.ram_cache_bytes()) / k_mib_bytes,
                            w->ple_table.ram_cache_slots());
                    } else {
                        std::snprintf(msg, sizeof(msg),
                                      "qwen4: PLE io=direct (%.2f GiB %s, 0 B host RAM)",
                                      static_cast<double>(ple_bytes) / k_gib_bytes, io_desc);
                    }
                    log::info(msg);
                } else {
                    w->ple_table.start_prefault();
                    char msg[160];
                    std::snprintf(msg, sizeof(msg), "qwen4: PLE io=mmap (%.2f GiB)",
                                  static_cast<double>(ple_bytes) / k_gib_bytes);
                    log::info(msg);
                }
            }
        }
    }

    uint64_t h = 14695981039346656037ULL;
    h = math::fnv1a64(&model, sizeof(model), h);
    const std::string path_s = os::path_utf8(cfg.model_path);
    h = math::fnv1a64(path_s, h);
    h = hash_extra_files(h, cfg.extra_weights, loaded.pack_ids);
    h = lora::hash_files(h, cfg.loras);
    h = math::hash_combine(h, static_cast<uint64_t>(w->resolved_policy.dense_fp8_repack ? 1 : 0));
    if (loaded.has_exl3) {
        h = math::hash_combine(h, static_cast<uint64_t>(cfg.profile.precision.exl3_dense));
        h = math::hash_combine(h, static_cast<uint64_t>(w->hc_head.down.format));
        h = math::hash_combine(h, static_cast<uint64_t>(w->hc_head.up.format));
    }
    w->hash = h;

    return w;
}

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream) {
    log::progress("load", "done=0 total=0 label=mtp drafter");
    checkpoint::Bundle bundle(cfg.model_path, cfg.extra_weights);
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("qwen4 mtp load: Pack v3 SHA-256 verification failed");
    }
    const std::vector<std::array<uint8_t, 32>> mtp_pack_ids = bundle.pack_ids();
    cuda::Uploader uploader;

    auto w = std::make_unique<MtpWeights>();

    weights::DenseFormat dense_fmt = cfg.profile.precision.dense;
    if (dense_fmt == weights::DenseFormat::mxfp8 && !cfg.facts.has_block_scaled_mma) {
        dense_fmt = cfg.facts.has_fp8 ? weights::DenseFormat::fp8 : weights::DenseFormat::int8;
    }
    if (dense_fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        dense_fmt = weights::DenseFormat::int8;
    }
    const bool dense_fp8_repack = cfg.policy.dense_fp8_repack && cfg.facts.has_fp8;
    Loader ld(bundle, uploader, w->heap, stream, dense_fmt, cfg.profile.precision.exl3_dense,
              dense_fp8_repack);

    const int hidden = model.hidden;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int mtp_idx = model.num_layers;

    LayerWeights& lw = w->layer;
    lw.idx = mtp_idx;
    lw.full_attn = true;
    lw.has_ple = false;

    if (ld.is_gguf()) {
        const std::string gp = "blk." + std::to_string(mtp_idx) + ".";
        w->enorm = ld.norm_f32(gp + "nextn.enorm.weight", static_cast<std::size_t>(hidden), false);
        w->hnorm = ld.norm_f32(gp + "nextn.hnorm.weight", static_cast<std::size_t>(hc_dim), false);
        w->eh_proj = ld.dense(gp + "nextn.eh_proj.weight", hidden, 2 * hidden, std::nullopt, true,
                              false);
        w->hc_head = load_hc(ld, gp + "nextn.hc_head", "", hc_count, hidden, hc_lowrank, false,
                             std::nullopt, false);

        lw.hc_attn = load_hc(ld, gp + "hc_attn", "", hc_count, hidden, hc_lowrank, true);
        lw.hc_mlp = load_hc(ld, gp + "hc_ffn", "", hc_count, hidden, hc_lowrank, true);

        if (bundle.contains(gp + "attn_qkv.weight")) {
            const int total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
            lw.qsa.qkv = ld.dense(gp + "attn_qkv.weight", total_qkv, hidden);
        } else {
            lw.qsa.q = ld.dense(gp + "attn_q.weight", q_heads * head_dim * 2, hidden);
            lw.qsa.k = ld.dense(gp + "attn_k.weight", kv_heads * head_dim, hidden);
            lw.qsa.v = ld.dense(gp + "attn_v.weight", kv_heads * head_dim, hidden);
        }
        lw.qsa.o = ld.dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
        lw.qsa.q_norm =
            ld.norm_f32(gp + "attn_q_norm.weight", static_cast<std::size_t>(head_dim), false);
        lw.qsa.k_norm =
            ld.norm_f32(gp + "attn_k_norm.weight", static_cast<std::size_t>(head_dim), false);

        lw.moe.router_w = ld.bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden);
        lw.moe.experts = ld.experts_for_layer(mtp_idx, experts, moe_inter, hidden);
        lw.moe.shared_gate = ld.dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, weights::DenseFormat::bf16);
    } else {
        const std::string lp = "mtp.layers.0.";
        w->enorm = ld.norm_f32("mtp.pre_fc_norm_embedding.weight",
                               static_cast<std::size_t>(hidden), true);
        w->hnorm = ld.norm_f32("mtp.pre_fc_norm_hidden.weight",
                               static_cast<std::size_t>(hc_dim), true);
        w->fc_embedding = ld.dense("mtp.fc_embedding.weight", hidden, hidden);
        w->fc_hidden = ld.dense("mtp.fc_hidden.weight", hidden, hidden);
        w->hc_head =
            load_hc(ld, "", "mtp.hyper_connection_mixer.", hc_count, hidden, hc_lowrank, false);

        lw.hc_attn = load_hc(ld, "", lp + "attn_hyper_connection.", hc_count, hidden, hc_lowrank,
                             true);
        lw.hc_mlp =
            load_hc(ld, "", lp + "mlp_hyper_connection.", hc_count, hidden, hc_lowrank, true);

        const std::string ap = lp + "self_attn.";
        const int q_rows = q_heads * head_dim * 2;
        const int kv_rows = kv_heads * head_dim;
        if (ld.can_stack_float({{ap + "q_proj.weight", q_rows},
                                {ap + "k_proj.weight", kv_rows},
                                {ap + "v_proj.weight", kv_rows}})) {
            lw.qsa.qkv = ld.load_stacked_float({{ap + "q_proj.weight", q_rows},
                                                {ap + "k_proj.weight", kv_rows},
                                                {ap + "v_proj.weight", kv_rows}},
                                               hidden);
        } else {
            lw.qsa.q = ld.dense(ap + "q_proj.weight", q_rows, hidden);
            lw.qsa.k = ld.dense(ap + "k_proj.weight", kv_rows, hidden);
            lw.qsa.v = ld.dense(ap + "v_proj.weight", kv_rows, hidden);
        }
        lw.qsa.o = ld.dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
        lw.qsa.q_norm =
            ld.norm_f32(ap + "q_norm.weight", static_cast<std::size_t>(head_dim), true);
        lw.qsa.k_norm =
            ld.norm_f32(ap + "k_norm.weight", static_cast<std::size_t>(head_dim), true);

        const std::string mp = lp + "mlp.";
        lw.moe.router_w = ld.bf16_matrix(mp + "gate.weight", experts, hidden);
        lw.moe.experts = ld.experts_for_layer(0, experts, moe_inter, hidden, lp);
        lw.moe.shared_gate = ld.dense(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.dense(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.dense(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.dense(mp + "shared_expert_gate.weight", 1, hidden, weights::DenseFormat::bf16);
    }

    ld.flush();
    uploader.drain();
    repack_moe_s8tc_layer(w->layer.moe.experts, nullptr, nullptr, experts, moe_inter, hidden,
                          stream);
    w->heap.trim();
    cuda::sync_setup(stream);
    ld.release_scratch();

    uint64_t h = 14695981039346656037ULL;
    h = math::fnv1a64(&model, sizeof(model), h);
    const std::string path_s = os::path_utf8(cfg.model_path);
    h = math::fnv1a64(path_s, h);
    h = hash_extra_files(h, cfg.extra_weights, mtp_pack_ids);
    h = math::fnv1a64(&mtp_idx, sizeof(mtp_idx), h);
    w->hash = h;

    return w;
}

}  // namespace seppia::models::qwen4
