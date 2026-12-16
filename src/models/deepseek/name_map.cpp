#include "models/deepseek/name_map.h"

#include "core/check.h"

#include <array>
#include <stdexcept>
#include <string>

namespace seppia::models::deepseek {
namespace {

bool has_tensor(const checkpoint::Bundle& b, const std::string& name) noexcept {
    return b.find(name) != nullptr;
}

std::string find_any(const checkpoint::Bundle& b, std::initializer_list<std::string> names) {
    for (const std::string& n : names) {
        if (has_tensor(b, n)) return n;
    }
    return {};
}

TensorSlot slot_from(const checkpoint::Bundle& b, std::initializer_list<std::string> weights) {
    TensorSlot s{};
    s.weight = find_any(b, weights);
    if (s.weight.empty()) return s;

    const std::string stem = s.weight.size() > 7 && s.weight.ends_with(".weight")
                                 ? s.weight.substr(0, s.weight.size() - 7)
                                 : s.weight;
    s.scale = find_any(b, {
                              s.weight + "_scale_inv",
                              s.weight + "_scale",
                              stem + ".weight_scale_inv",
                              stem + ".weight_scale",
                              stem + ".scales",
                          });
    s.factor = find_any(b, {
                               s.weight + "_scale_2",
                               stem + ".weight_scale_2",
                           });
    return s;
}

}  // namespace

std::optional<std::string> resolve_first_present(const checkpoint::Bundle& bundle,
                                                 std::span<const std::string> candidates) {
    for (const std::string& c : candidates) {
        if (has_tensor(bundle, c)) return c;
    }
    return std::nullopt;
}

CheckpointStyle detect_checkpoint_style(const checkpoint::Bundle& bundle) noexcept {
    if (has_tensor(bundle, "token_embd.weight") || has_tensor(bundle, "blk.0.attn_norm.weight")) {
        return CheckpointStyle::gguf;
    }
    if (has_tensor(bundle, "model.layers.0.self_attn.wq_a.weight_scale_2") ||
        has_tensor(bundle, "model.layers.0.mlp.experts.0.gate_proj.weight_scale_2")) {
        return CheckpointStyle::nvidia_nvfp4;
    }
    if (has_tensor(bundle, "pack.embed.weight")) {
        return CheckpointStyle::pack_v3;
    }
    return CheckpointStyle::hf_fp8_mxfp4;
}

GlobalTensorMap resolve_global_tensors(const checkpoint::Bundle& bundle) {
    GlobalTensorMap g{};
    g.style = detect_checkpoint_style(bundle);
    g.embed = slot_from(bundle, {"model.embed_tokens.weight", "token_embd.weight",
                                 "language_model.model.embed_tokens.weight", "pack.embed.weight"});
    g.final_norm = slot_from(bundle, {"model.norm.weight", "output_norm.weight",
                                      "language_model.model.norm.weight", "pack.norm.weight"});
    g.lm_head = slot_from(bundle, {"lm_head.weight", "output.weight",
                                   "language_model.lm_head.weight", "pack.lm_head.weight"});
    return g;
}

LayerTensorMap resolve_layer_tensors(const checkpoint::Bundle& bundle, int layer,
                                     bool is_kv_source, bool is_index_source, bool is_engram) {
    LayerTensorMap m{};
    const std::string hp = "model.layers." + std::to_string(layer) + ".";
    const std::string lmp = "language_model." + hp;
    const std::string gp = "blk." + std::to_string(layer) + ".";

    m.hc_attn_fn = slot_from(bundle, {hp + "hc_attn.fn.weight", hp + "mhc_attn.fn.weight",
                                      lmp + "hc_attn.fn.weight", gp + "hc_attn_fn.weight"});
    m.hc_attn_bias = slot_from(bundle, {hp + "hc_attn.bias", hp + "mhc_attn.bias",
                                        lmp + "hc_attn.bias", gp + "hc_attn_base.weight",
                                        gp + "hc_attn_bias.weight"});
    m.hc_attn_scale = slot_from(bundle, {hp + "hc_attn.scale", hp + "mhc_attn.scale",
                                         lmp + "hc_attn.scale", gp + "hc_attn_scale.weight"});
    m.hc_ffn_fn = slot_from(bundle, {hp + "hc_ffn.fn.weight", hp + "mhc_ffn.fn.weight",
                                     lmp + "hc_ffn.fn.weight", gp + "hc_ffn_fn.weight"});
    m.hc_ffn_bias = slot_from(bundle, {hp + "hc_ffn.bias", hp + "mhc_ffn.bias",
                                       lmp + "hc_ffn.bias", gp + "hc_ffn_base.weight",
                                       gp + "hc_ffn_bias.weight"});
    m.hc_ffn_scale = slot_from(bundle, {hp + "hc_ffn.scale", hp + "mhc_ffn.scale",
                                        lmp + "hc_ffn.scale", gp + "hc_ffn_scale.weight"});

    m.input_norm = slot_from(bundle, {hp + "input_layernorm.weight",
                                      lmp + "input_layernorm.weight", gp + "attn_norm.weight"});
    m.post_attn_norm = slot_from(bundle, {hp + "post_attention_layernorm.weight",
                                          lmp + "post_attention_layernorm.weight",
                                          gp + "ffn_norm.weight"});

    m.wq_a = slot_from(bundle, {hp + "self_attn.wq_a.weight", hp + "self_attn.q_a_proj.weight",
                                lmp + "self_attn.wq_a.weight", gp + "attn_q_a.weight"});
    m.q_norm = slot_from(bundle, {hp + "self_attn.q_norm.weight",
                                  hp + "self_attn.q_a_layernorm.weight",
                                  lmp + "self_attn.q_norm.weight", gp + "attn_q_a_norm.weight"});
    m.wq_b = slot_from(bundle, {hp + "self_attn.wq_b.weight", hp + "self_attn.q_b_proj.weight",
                                lmp + "self_attn.wq_b.weight", gp + "attn_q_b.weight"});
    m.wkv_a = slot_from(bundle, {hp + "self_attn.wkv_a.weight",
                                 hp + "self_attn.kv_a_proj_with_mqa.weight",
                                 lmp + "self_attn.wkv_a.weight", gp + "attn_kv.weight",
                                 gp + "attn_kv_a_mqa.weight"});
    m.kv_norm = slot_from(bundle, {hp + "self_attn.kv_norm.weight",
                                   hp + "self_attn.kv_a_layernorm.weight",
                                   lmp + "self_attn.kv_norm.weight", gp + "attn_kv_a_norm.weight"});
    m.wo_a = slot_from(bundle, {hp + "self_attn.wo_a.weight", hp + "self_attn.o_a_proj.weight",
                                lmp + "self_attn.wo_a.weight", gp + "attn_output_a.weight",
                                gp + "attn_o_a.weight"});
    m.wo_b = slot_from(bundle, {hp + "self_attn.wo_b.weight", hp + "self_attn.o_b_proj.weight",
                                lmp + "self_attn.wo_b.weight", gp + "attn_output_b.weight",
                                gp + "attn_o_b.weight"});
    m.attn_sink = slot_from(bundle, {hp + "self_attn.attn_sink", hp + "self_attn.sinks",
                                     lmp + "self_attn.attn_sink", gp + "attn_sinks.weight"});

    if (is_kv_source) {
        m.compress_kv =
            slot_from(bundle, {hp + "self_attn.compressor.kv.weight",
                               hp + "self_attn.compress_kv.weight",
                               gp + "attn_compressor_kv.weight"});
        m.compress_gate =
            slot_from(bundle, {hp + "self_attn.compressor.gate.weight",
                               hp + "self_attn.compress_gate.weight",
                               gp + "attn_compressor_gate.weight", gp + "attn_comp_gate.weight"});
        m.compress_norm =
            slot_from(bundle, {hp + "self_attn.compressor.norm.weight",
                               hp + "self_attn.compress_norm.weight",
                               gp + "attn_compressor_norm.weight", gp + "attn_comp_norm.weight"});
        m.indexer_wk =
            slot_from(bundle, {hp + "self_attn.indexer.wk.weight", gp + "indexer.attn_k.weight",
                               gp + "attn_indexer_wk.weight"});
        m.indexer_k_norm_w =
            slot_from(bundle, {hp + "self_attn.indexer.k_norm.weight",
                               gp + "indexer.k_norm.weight", gp + "attn_indexer_k_norm.weight"});
        m.indexer_k_norm_b =
            slot_from(bundle, {hp + "self_attn.indexer.k_norm.bias", gp + "indexer.k_norm.bias",
                               gp + "attn_indexer_k_norm.bias"});
    }
    if (is_kv_source || is_index_source) {
        m.indexer_wq =
            slot_from(bundle, {hp + "self_attn.indexer.wq_b.weight",
                               hp + "self_attn.indexer.wq.weight", gp + "indexer.attn_q_b.weight",
                               gp + "attn_indexer_wq.weight"});
        m.indexer_w_proj =
            slot_from(bundle, {hp + "self_attn.indexer.weights_proj.weight",
                               hp + "self_attn.indexer.w_proj.weight", gp + "indexer.proj.weight",
                               gp + "attn_indexer_w_proj.weight"});
    }

    m.router_w = slot_from(bundle, {hp + "mlp.gate.weight", lmp + "mlp.gate.weight",
                                    gp + "ffn_gate_inp.weight"});
    m.router_bias = slot_from(bundle, {hp + "mlp.gate.e_score_correction_bias",
                                       hp + "mlp.gate.bias", gp + "exp_probs_b.bias",
                                       gp + "ffn_exp_probs_b.weight", gp + "ffn_gate_inp.bias"});
    m.router_bias_vl = slot_from(bundle, {hp + "mlp.gate.e_score_correction_bias_vl",
                                          hp + "mlp.gate.bias_vl", gp + "exp_probs_b_vl.bias",
                                          gp + "ffn_exp_probs_b_vl.weight",
                                          gp + "ffn_gate_inp_vl.bias"});
    m.shared_gate = slot_from(bundle, {hp + "mlp.shared_experts.gate_proj.weight",
                                       gp + "ffn_gate_shexp.weight"});
    m.shared_up = slot_from(bundle, {hp + "mlp.shared_experts.up_proj.weight",
                                     gp + "ffn_up_shexp.weight"});
    m.shared_down = slot_from(bundle, {hp + "mlp.shared_experts.down_proj.weight",
                                       gp + "ffn_down_shexp.weight"});

    m.experts_w13_packed = find_any(bundle, {hp + "mlp.experts.w13.weight",
                                             hp + "mlp.experts.gate_up_proj.weight",
                                             gp + "ffn_gate_up_exps.weight"});
    if (!m.experts_w13_packed.empty()) {
        const auto s = slot_from(bundle, {m.experts_w13_packed});
        m.experts_w13_scale = s.scale;
        m.experts_w13_factor = s.factor;
    } else {
        m.experts_w1_packed = find_any(bundle, {gp + "ffn_gate_exps.weight",
                                                hp + "mlp.experts.w1.weight",
                                                hp + "mlp.experts.gate_proj.weight"});
        if (!m.experts_w1_packed.empty()) {
            const auto s = slot_from(bundle, {m.experts_w1_packed});
            m.experts_w1_scale = s.scale;
            m.experts_w1_factor = s.factor;
        }
        m.experts_w3_packed = find_any(bundle, {gp + "ffn_up_exps.weight",
                                                hp + "mlp.experts.w3.weight",
                                                hp + "mlp.experts.up_proj.weight"});
        if (!m.experts_w3_packed.empty()) {
            const auto s = slot_from(bundle, {m.experts_w3_packed});
            m.experts_w3_scale = s.scale;
            m.experts_w3_factor = s.factor;
        }
    }
    m.experts_w2_packed = find_any(bundle, {hp + "mlp.experts.w2.weight",
                                            hp + "mlp.experts.down_proj.weight",
                                            gp + "ffn_down_exps.weight"});
    if (!m.experts_w2_packed.empty()) {
        const auto s = slot_from(bundle, {m.experts_w2_packed});
        m.experts_w2_scale = s.scale;
        m.experts_w2_factor = s.factor;
    }

    if (is_engram) {
        m.engram_wkv = slot_from(bundle, {hp + "engram.wkv.weight", gp + "engram_kv.weight",
                                          gp + "engram_wkv.weight"});
        m.engram_gate = slot_from(bundle, {gp + "engram_gate.weight", hp + "engram.gate.weight"});
        m.engram_q_norm =
            slot_from(bundle, {hp + "engram.q_norm.weight", gp + "engram_q_norm.weight"});
        m.engram_k_norm =
            slot_from(bundle, {hp + "engram.k_norm.weight", gp + "engram_k_norm.weight"});
        const std::string single =
            find_any(bundle, {gp + "engram_embd.weight", hp + "engram.table.weight",
                              gp + "engram_table.weight"});
        if (!single.empty()) {
            m.engram_table_shards.push_back(single);
        } else {
            for (int s = 0; s < 64; ++s) {
                const std::string cand =
                    find_any(bundle, {hp + "engram.table." + std::to_string(s) + ".weight",
                                      gp + "engram_table." + std::to_string(s) + ".weight"});
                if (cand.empty()) break;
                m.engram_table_shards.push_back(cand);
            }
            if (m.engram_table_shards.empty() && has_tensor(bundle, "per_layer_token_embd.weight")) {
                m.engram_table_shards.push_back("per_layer_token_embd.weight");
                m.engram_table_is_concat = true;
            }
        }
    }
    return m;
}

MtpTensorMap resolve_mtp_tensors(const checkpoint::Bundle& bundle, int mtp_idx,
                                 int num_backbone_layers) {
    MtpTensorMap m{};
    const std::string mp = "model.mtp." + std::to_string(mtp_idx) + ".";
    const std::string gp = "blk." + std::to_string(num_backbone_layers + mtp_idx) + ".";

    m.main_proj = slot_from(bundle, {mp + "main_proj.weight", mp + "eh_proj.weight",
                                     gp + "mtp_main_proj.weight"});
    m.main_norm = slot_from(bundle, {mp + "main_norm.weight", mp + "hnorm.weight",
                                     gp + "mtp_main_norm.weight"});
    m.block = resolve_layer_tensors(bundle, num_backbone_layers + mtp_idx, false, false);
    if (m.block.wq_a.weight.empty()) {
        m.block.input_norm = slot_from(bundle, {mp + "input_layernorm.weight"});
        m.block.post_attn_norm = slot_from(bundle, {mp + "post_attention_layernorm.weight"});
        m.block.wq_a = slot_from(bundle, {mp + "self_attn.wq_a.weight"});
        m.block.q_norm = slot_from(bundle, {mp + "self_attn.q_norm.weight"});
        m.block.wq_b = slot_from(bundle, {mp + "self_attn.wq_b.weight"});
        m.block.wkv_a = slot_from(bundle, {mp + "self_attn.wkv_a.weight"});
        m.block.kv_norm = slot_from(bundle, {mp + "self_attn.kv_norm.weight"});
        m.block.wo_a = slot_from(bundle, {mp + "self_attn.wo_a.weight"});
        m.block.wo_b = slot_from(bundle, {mp + "self_attn.wo_b.weight"});
        m.block.attn_sink = slot_from(bundle, {mp + "self_attn.attn_sink"});
        m.block.router_w = slot_from(bundle, {mp + "mlp.gate.weight"});
        m.block.router_bias = slot_from(bundle, {mp + "mlp.gate.e_score_correction_bias",
                                                 mp + "mlp.gate.bias"});
        m.block.shared_gate = slot_from(bundle, {mp + "mlp.shared_experts.gate_proj.weight"});
        m.block.shared_up = slot_from(bundle, {mp + "mlp.shared_experts.up_proj.weight"});
        m.block.shared_down = slot_from(bundle, {mp + "mlp.shared_experts.down_proj.weight"});
        m.block.experts_w13_packed = find_any(bundle, {mp + "mlp.experts.w13.weight",
                                                       mp + "mlp.experts.gate_up_proj.weight"});
        m.block.experts_w2_packed = find_any(bundle, {mp + "mlp.experts.w2.weight",
                                                      mp + "mlp.experts.down_proj.weight"});
    }
    m.final_norm = slot_from(bundle, {mp + "norm.weight", gp + "mtp_norm.weight"});
    m.markov_w1 = slot_from(bundle, {mp + "markov_w1.weight", "model.mtp.markov_w1.weight",
                                     gp + "mtp_markov_w1.weight"});
    m.markov_w2 = slot_from(bundle, {mp + "markov_w2.weight", "model.mtp.markov_w2.weight",
                                     gp + "mtp_markov_w2.weight"});
    m.conf_proj = slot_from(bundle, {mp + "conf_proj.weight", "model.mtp.conf_proj.weight",
                                     gp + "mtp_conf_proj.weight"});
    return m;
}

void repack_mxfp4_hf_to_ggml(std::span<const uint8_t> hf_codes, std::span<const uint8_t> hf_scales,
                             std::span<uint8_t> ggml_blocks, int rows, int cols) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % 32) == 0,
                 "deepseek::repack_mxfp4_hf_to_ggml: cols must be positive multiple of 32");
    const std::size_t n_blocks =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
    SEPPIA_CHECK(hf_codes.size() >= n_blocks * 16u,
                 "deepseek::repack_mxfp4_hf_to_ggml: hf_codes too small");
    SEPPIA_CHECK(hf_scales.size() >= n_blocks,
                 "deepseek::repack_mxfp4_hf_to_ggml: hf_scales too small");
    SEPPIA_CHECK(ggml_blocks.size() >= n_blocks * 17u,
                 "deepseek::repack_mxfp4_hf_to_ggml: ggml_blocks too small");

    for (std::size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* src = hf_codes.data() + b * 16u;
        uint8_t* dst = ggml_blocks.data() + b * 17u;
        dst[0] = hf_scales[b];
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo =
                (j & 1) ? static_cast<uint8_t>(src[j >> 1] >> 4)
                        : static_cast<uint8_t>(src[j >> 1] & 0x0Fu);
            const int hi_idx = j + 16;
            const uint8_t hi =
                (hi_idx & 1) ? static_cast<uint8_t>(src[hi_idx >> 1] >> 4)
                             : static_cast<uint8_t>(src[hi_idx >> 1] & 0x0Fu);
            dst[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

}  // namespace seppia::models::deepseek
