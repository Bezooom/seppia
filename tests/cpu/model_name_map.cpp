#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/name_map.h"
#include "test_support.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::model;

template <class Fn>
void check_throws_runtime(Fn&& fn, std::string_view expected_substr, int line) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(expected_substr) != std::string_view::npos) return;
        seppia::test::fail_at(__FILE__, line,
                              std::string("unexpected error message: ") + e.what());
    } catch (...) {
        seppia::test::fail_at(__FILE__, line, "wrong exception type");
    }
    seppia::test::fail_at(__FILE__, line, "expected std::runtime_error");
}

void test_gguf_arch_validation() {
    SEPPIA_TEST_CHECK(is_supported_gguf_arch("inkling2_loop"));
    SEPPIA_TEST_CHECK(!is_supported_gguf_arch("inkling2"));
    SEPPIA_TEST_CHECK(!is_supported_gguf_arch("llama"));
    validate_gguf_arch("inkling2_loop");

    check_throws_runtime([] { validate_gguf_arch("inkling2"); }, "legacy 'inkling2'", __LINE__);
    check_throws_runtime([] { validate_gguf_arch("inkling2"); }, "inkling2_loop", __LINE__);
    check_throws_runtime([] { validate_gguf_arch(""); }, "unsupported GGUF architecture", __LINE__);
    check_throws_runtime([] { validate_gguf_arch("llama"); }, "llama", __LINE__);
    check_throws_runtime([] { validate_gguf_arch("INKLING2_LOOP"); }, "INKLING2_LOOP", __LINE__);
}

void test_global_mappings() {
    struct Case {
        TensorRole role;
        const char* canonical;
        const char* safetensors;
        const char* gguf;
    };
    constexpr Case cases[] = {
        {TensorRole::embed, "embed", "model.llm.embed.weight", "token_embd.weight"},
        {TensorRole::embed_norm, "embed_norm", "model.llm.embed_norm.weight", "token_embd_norm.weight"},
        {TensorRole::final_query, "final_query", "model.llm.attn_res.output_query", "output_res_q.weight"},
        {TensorRole::final_norm, "final_norm", "model.llm.norm.weight", "output_norm.weight"},
        {TensorRole::unembed, "unembed", "model.llm.unembed.weight", "output.weight"},
        {TensorRole::loop_cross_pass_queries, "loop.cross_pass_queries",
         "model.llm.middle_cycle_cross_pass_queries", "loop_cross_pass_q.weight"},
        {TensorRole::loop_cross_pass_kv_queries, "loop.cross_pass_kv_queries",
         "model.llm.middle_cycle_cross_pass_kv_queries", "loop_cross_pass_kv_q.weight"},
    };
    for (const auto& c : cases) {
        SEPPIA_TEST_CHECK(canonical_name(c.role) == c.canonical);
        SEPPIA_TEST_CHECK(safetensors_name(c.role) == c.safetensors);
        SEPPIA_TEST_CHECK(gguf_name(c.role) == c.gguf);
        SEPPIA_TEST_CHECK(parse_canonical(c.canonical) == TensorKey{c.role, -1});
        SEPPIA_TEST_CHECK(parse_safetensors(c.safetensors) == TensorKey{c.role, -1});
        SEPPIA_TEST_CHECK(parse_gguf(c.gguf) == TensorKey{c.role, -1});
        SEPPIA_TEST_CHECK(safetensors_to_canonical(c.safetensors) == std::string(c.canonical));
        SEPPIA_TEST_CHECK(gguf_to_canonical(c.gguf) == std::string(c.canonical));
        SEPPIA_TEST_CHECK(canonical_to_safetensors(c.canonical) == std::string(c.safetensors));
        SEPPIA_TEST_CHECK(canonical_to_gguf(c.canonical) == std::string(c.gguf));
        SEPPIA_TEST_THROWS((void)canonical_name(c.role, 0);, std::invalid_argument);
    }
}

void test_layer_mappings() {
    for (int l = 0; l < seppia::models::inkling2::k_layers; ++l) {
        const std::string ls = std::to_string(l);
        const bool full = (l == 5 || l == 11 || l == 17 || l == 23);
        const bool loop = (l >= 6 && l < 18);
        SEPPIA_TEST_CHECK(is_full_layer(l) == full);
        SEPPIA_TEST_CHECK(is_loop_layer(l) == loop);

        SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_wproj, l) == "blk." + ls + ".attn_qkv.weight");
        SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_qkv.weight") == TensorKey{TensorRole::attn_wproj, l});
        SEPPIA_TEST_CHECK(gguf_to_canonical("blk." + ls + ".attn_qkv.weight") == "layers." + ls + ".attn.wproj");
        SEPPIA_TEST_CHECK(!canonical_to_safetensors("layers." + ls + ".attn.wproj").has_value());
        SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::attn_wproj, l);, std::invalid_argument);

        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_wo, l) == "model.llm.layers." + ls + ".attn.wo_ud.weight");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_wo, l) == "blk." + ls + ".attn_output.weight");
        SEPPIA_TEST_CHECK(parse_safetensors("model.llm.layers." + ls + ".attn.wo_ud.weight") ==
              TensorKey{TensorRole::attn_wo, l});
        SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_output.weight") == TensorKey{TensorRole::attn_wo, l});

        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::router_weight, l) == "model.llm.layers." + ls + ".mlp.gate.weight");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::router_weight, l) == "blk." + ls + ".ffn_gate_inp.weight");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::router_bias, l) == "model.llm.layers." + ls + ".mlp.gate.bias");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::router_bias, l) == "blk." + ls + ".ffn_gate_inp.bias");

        const std::string w13_gguf = gguf_name(TensorRole::experts_w13, l);
        const std::string w2_gguf = gguf_name(TensorRole::experts_w2, l);
        SEPPIA_TEST_CHECK(w13_gguf == "blk." + ls + ".ffn_gate_up_exps.weight");
        SEPPIA_TEST_CHECK(w2_gguf == "blk." + ls + ".ffn_down_exps.weight");
        SEPPIA_TEST_CHECK(gguf_scale_name(w13_gguf) == "blk." + ls + ".ffn_gate_up_exps.weight.scale");
        SEPPIA_TEST_CHECK(gguf_scale_name(w2_gguf) == "blk." + ls + ".ffn_down_exps.weight.scale");
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::experts_w13_factor, l) == gguf_scale_name(w13_gguf));
        SEPPIA_TEST_CHECK(gguf_name(TensorRole::experts_w2_factor, l) == gguf_scale_name(w2_gguf));
        SEPPIA_TEST_CHECK(parse_gguf(gguf_scale_name(w13_gguf)) == TensorKey{TensorRole::experts_w13_factor, l});
        SEPPIA_TEST_CHECK(parse_gguf(gguf_scale_name(w2_gguf)) == TensorKey{TensorRole::experts_w2_factor, l});

        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w13, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w13_weight");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w13_scale, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w13_weight_scale");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w13_amax, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w13_weight_amax");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w13_outer_scale_denom, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w13_weight_outer_scale_denominator");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w2, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w2_weight");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w2_scale, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w2_weight_scale");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w2_amax, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w2_weight_amax");
        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::experts_w2_outer_scale_denom, l) ==
              "model.llm.layers." + ls + ".mlp.experts.w2_weight_outer_scale_denominator");

        SEPPIA_TEST_CHECK(safetensors_name(TensorRole::mlp_res_query, l) == "model.llm.attn_res.mlp_queries." + ls);
        SEPPIA_TEST_CHECK(parse_safetensors("model.llm.attn_res.mlp_queries." + ls) ==
              TensorKey{TensorRole::mlp_res_query, l});
        if (l == 0) {
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::attn_res_query, 0);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_canonical("layers.0.attn_res_query").has_value());
        } else {
            const std::string expected_st = "model.llm.attn_res.attn_queries." + std::to_string(l - 1);
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_res_query, l) == expected_st);
            SEPPIA_TEST_CHECK(parse_safetensors(expected_st) == TensorKey{TensorRole::attn_res_query, l});
            SEPPIA_TEST_CHECK(gguf_name(TensorRole::attn_res_query, l) == "blk." + ls + ".attn_res_attn_q.weight");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_res_attn_q.weight") ==
                  TensorKey{TensorRole::attn_res_query, l});
        }

        if (full) {
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::q_input_norm, l) ==
                  "model.llm.layers." + ls + ".q_input_norm.weight");
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_wk_dyn, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.weight_proj");
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_k_sconv_static, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.static_w");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_k_sconv.static_w") ==
                  TensorKey{TensorRole::attn_k_sconv_static, l});
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::attn_norm, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".attn_norm.weight").has_value());
        } else {
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_norm, l) ==
                  "model.llm.layers." + ls + ".attn_norm.weight");
            SEPPIA_TEST_CHECK(safetensors_name(TensorRole::attn_k_sconv_weight, l) ==
                  "model.llm.layers." + ls + ".attn.k_sconv.weight");
            SEPPIA_TEST_CHECK(parse_gguf("blk." + ls + ".attn_k_sconv.weight") ==
                  TensorKey{TensorRole::attn_k_sconv_weight, l});
            SEPPIA_TEST_THROWS((void)safetensors_name(TensorRole::q_input_norm, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".q_input_norm.weight").has_value());
        }

        if (loop) {
            constexpr TensorRole loop_roles[] = {
                TensorRole::loop_attn_down,  TensorRole::loop_attn_forget, TensorRole::loop_attn_gain,
                TensorRole::loop_k_down,     TensorRole::loop_k_forget,    TensorRole::loop_k_gain,
                TensorRole::loop_v_down,     TensorRole::loop_v_forget,    TensorRole::loop_v_gain,
                TensorRole::loop_mlp_down,   TensorRole::loop_mlp_forget,  TensorRole::loop_mlp_gain,
            };
            for (const TensorRole r : loop_roles) {
                const std::string c = canonical_name(r, l);
                const std::string st = safetensors_name(r, l);
                const std::string gg = gguf_name(r, l);
                SEPPIA_TEST_CHECK(parse_canonical(c) == TensorKey{r, l});
                SEPPIA_TEST_CHECK(parse_safetensors(st) == TensorKey{r, l});
                SEPPIA_TEST_CHECK(parse_gguf(gg) == TensorKey{r, l});
            }
        } else {
            SEPPIA_TEST_THROWS((void)canonical_name(TensorRole::loop_attn_down, l);, std::invalid_argument);
            SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.layers." + ls + ".controllers.attn.down_weight").has_value());
            SEPPIA_TEST_CHECK(!parse_gguf("blk." + ls + ".loop_attn_down.weight").has_value());
        }
    }

    SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.attn_res.attn_queries.23").has_value());
    SEPPIA_TEST_CHECK(!parse_safetensors("model.llm.attn_res.mlp_queries.24").has_value());
    SEPPIA_TEST_CHECK(!parse_gguf("blk.24.attn_output.weight").has_value());
    SEPPIA_TEST_CHECK(!parse_canonical("layers.24.attn.wo").has_value());
    SEPPIA_TEST_THROWS((void)gguf_scale_name("");, std::invalid_argument);
}

void test_gptq_mappings() {
    const GptqNames unembed = gptq_names(TensorRole::unembed);
    SEPPIA_TEST_CHECK(unembed.qweight == "unembed.qweight");
    SEPPIA_TEST_CHECK(unembed.scales == "unembed.scales");
    SEPPIA_TEST_CHECK(unembed.qzeros == "unembed.qzeros");
    SEPPIA_TEST_CHECK(parse_gptq(unembed.qweight) == GptqKey{TensorRole::unembed, -1, GptqPart::qweight});
    SEPPIA_TEST_CHECK(parse_gptq(unembed.scales) == GptqKey{TensorRole::unembed, -1, GptqPart::scales});
    SEPPIA_TEST_CHECK(parse_gptq(unembed.qzeros) == GptqKey{TensorRole::unembed, -1, GptqPart::qzeros});

    for (int l : {0, 5, 11, 23}) {
        const std::string ls = std::to_string(l);
        const GptqNames wp = gptq_names(TensorRole::attn_wproj, l);
        SEPPIA_TEST_CHECK(wp.qweight == "layers." + ls + ".attn.wproj.qweight");
        SEPPIA_TEST_CHECK(wp.scales == "layers." + ls + ".attn.wproj.scales");
        SEPPIA_TEST_CHECK(wp.qzeros == "layers." + ls + ".attn.wproj.qzeros");
        SEPPIA_TEST_CHECK(parse_gptq(wp.qweight) == GptqKey{TensorRole::attn_wproj, l, GptqPart::qweight});
        SEPPIA_TEST_CHECK(parse_gptq(wp.scales) == GptqKey{TensorRole::attn_wproj, l, GptqPart::scales});
        SEPPIA_TEST_CHECK(parse_gptq(wp.qzeros) == GptqKey{TensorRole::attn_wproj, l, GptqPart::qzeros});

        const GptqNames wo = gptq_names(TensorRole::attn_wo, l);
        SEPPIA_TEST_CHECK(wo.qweight == "layers." + ls + ".attn.wo.qweight");
        SEPPIA_TEST_CHECK(wo.scales == "layers." + ls + ".attn.wo.scales");
        SEPPIA_TEST_CHECK(wo.qzeros == "layers." + ls + ".attn.wo.qzeros");
        SEPPIA_TEST_CHECK(parse_gptq(wo.qweight) == GptqKey{TensorRole::attn_wo, l, GptqPart::qweight});
        SEPPIA_TEST_CHECK(parse_gptq(wo.scales) == GptqKey{TensorRole::attn_wo, l, GptqPart::scales});
        SEPPIA_TEST_CHECK(parse_gptq(wo.qzeros) == GptqKey{TensorRole::attn_wo, l, GptqPart::qzeros});
    }

    SEPPIA_TEST_CHECK(!parse_gptq("layers.24.attn.wo.qweight").has_value());
    SEPPIA_TEST_CHECK(!parse_gptq("layers.0.attn.wo.bias").has_value());
    SEPPIA_TEST_THROWS((void)gptq_names(TensorRole::embed);, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)gptq_names(TensorRole::unembed, 0);, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)gptq_names(TensorRole::attn_wo, 24);, std::invalid_argument);
}

void test_inkling2_lora_mappings() {
    namespace i2 = seppia::models::inkling2;
    const lora::KeyPolicy policy = i2::lora_policy();
    SEPPIA_TEST_CHECK(policy.alias != nullptr);

    auto resolve = [&](std::string_view raw) {
        return policy.alias(policy.ctx, lora::strip_prefixes(raw));
    };

    const auto lm_head = resolve("language_model.lm_head");
    SEPPIA_TEST_CHECK(lm_head.has_value() && lm_head->target_key == "unembed" &&
                      lm_head->row_offset == 0);
    const auto st_unembed = resolve("model.llm.unembed.weight");
    SEPPIA_TEST_CHECK(st_unembed.has_value() && st_unembed->target_key == "unembed");
    const auto gguf_emb = resolve("token_embd.weight");
    SEPPIA_TEST_CHECK(gguf_emb.has_value() && gguf_emb->target_key == "embed");

    const auto q0 = resolve("language_model.layers.0.attn.wq_du");
    SEPPIA_TEST_CHECK(q0.has_value() && q0->target_key == "layers.0.attn.wproj" &&
                      q0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::q)]);
    const auto g0 = resolve("language_model.layers.0.attn.gate_attn");
    SEPPIA_TEST_CHECK(g0.has_value() && g0->target_key == "layers.0.attn.wproj" &&
                      g0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::gate)]);
    const auto r0 = resolve("language_model.layers.0.attn.wr_du");
    SEPPIA_TEST_CHECK(r0.has_value() && r0->target_key == "layers.0.attn.wproj" &&
                      r0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::rel)]);
    const auto k0 = resolve("language_model.layers.0.attn.wk_dv");
    SEPPIA_TEST_CHECK(k0.has_value() && k0->target_key == "layers.0.attn.wproj" &&
                      k0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::k)]);
    const auto v0 = resolve("language_model.layers.0.attn.wv_dv");
    SEPPIA_TEST_CHECK(v0.has_value() && v0->target_key == "layers.0.attn.wproj" &&
                      v0->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::v)]);
    const auto o0 = resolve("language_model.layers.0.attn.wo_ud");
    SEPPIA_TEST_CHECK(o0.has_value() && o0->target_key == "layers.0.attn.wo" && o0->row_offset == 0);
    const auto router0 = resolve("blk.0.ffn_gate_inp.weight");
    SEPPIA_TEST_CHECK(router0.has_value() && router0->target_key == "layers.0.mlp.router.weight");

    SEPPIA_TEST_CHECK(!resolve("layers.0.attn.k_sconv.weight_proj").has_value());
    const auto kd5 = resolve("model.llm.layers.5.attn.k_sconv.weight_proj");
    SEPPIA_TEST_CHECK(kd5.has_value() && kd5->target_key == "layers.5.attn.wproj" &&
                      kd5->row_offset == i2::k_seg_begin[i2::seg_index(i2::Seg::k_dyn)]);

    SEPPIA_TEST_CHECK(!resolve("layers.5.controllers.attn.down_weight").has_value());
    const auto ctrl6 = resolve("model.llm.layers.6.controllers.attn.down_weight");
    SEPPIA_TEST_CHECK(ctrl6.has_value() && ctrl6->target_key == "layers.6.loop.attn.down");

    test::TempDir tmp("seppia_inkling2_lora");
    const std::filesystem::path dir = tmp.child("rosetta_mini");
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg(dir / "adapter_config.json", std::ios::binary);
        cfg << R"({"r": 4, "lora_alpha": 4, "use_rslora": false})";
    }
    const std::vector<std::byte> a_h(static_cast<std::size_t>(4) * i2::k_hidden * 2u, std::byte{0});
    const std::vector<std::byte> b_q(static_cast<std::size_t>(i2::k_q_heads * i2::k_head_dim) * 4u * 2u,
                                     std::byte{0});
    const std::vector<std::byte> b_k(static_cast<std::size_t>(i2::k_kv_dim) * 4u * 2u, std::byte{0});
    const std::vector<std::byte> a_o(static_cast<std::size_t>(4) * (i2::k_q_heads * i2::k_head_dim) * 2u,
                                     std::byte{0});
    const std::vector<std::byte> b_o(static_cast<std::size_t>(i2::k_hidden) * 4u * 2u, std::byte{0});
    const std::vector<std::byte> b_head(static_cast<std::size_t>(i2::k_vocab_padded) * 4u * 2u,
                                        std::byte{0});
    const std::vector<std::byte> a_w1(static_cast<std::size_t>(1) * 4u * i2::k_hidden * 2u,
                                      std::byte{0});
    const std::vector<std::byte> b_w1(static_cast<std::size_t>(i2::k_experts) * i2::k_inter * 4u * 2u,
                                      std::byte{0});
    const std::vector<std::byte> a_w2(static_cast<std::size_t>(i2::k_experts) * 4u * i2::k_inter * 2u,
                                      std::byte{0});
    const std::vector<std::byte> b_w2(static_cast<std::size_t>(1) * i2::k_hidden * 4u * 2u,
                                      std::byte{0});

    const std::vector<safetensors::WriteTensor> tensors = {
        {"language_model.layers.0.attn.wq_du.lora_A.weight", weights::Storage::bf16,
         {4, static_cast<uint64_t>(i2::k_hidden)}, a_h},
        {"language_model.layers.0.attn.wq_du.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_q_heads * i2::k_head_dim), 4}, b_q},
        {"language_model.layers.0.attn.wk_dv.lora_A.weight", weights::Storage::bf16,
         {4, static_cast<uint64_t>(i2::k_hidden)}, a_h},
        {"language_model.layers.0.attn.wk_dv.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_kv_dim), 4}, b_k},
        {"language_model.layers.0.attn.wo_ud.lora_A.weight", weights::Storage::bf16,
         {4, static_cast<uint64_t>(i2::k_q_heads * i2::k_head_dim)}, a_o},
        {"language_model.layers.0.attn.wo_ud.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_hidden), 4}, b_o},
        {"language_model.lm_head.lora_A.weight", weights::Storage::bf16,
         {4, static_cast<uint64_t>(i2::k_hidden)}, a_h},
        {"language_model.lm_head.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_vocab_padded), 4}, b_head},
        {"language_model.layers.0.mlp.experts.w1.lora_A.weight", weights::Storage::bf16,
         {1, 4, static_cast<uint64_t>(i2::k_hidden)}, a_w1},
        {"language_model.layers.0.mlp.experts.w1.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_experts), static_cast<uint64_t>(i2::k_inter), 4}, b_w1},
        {"language_model.layers.0.mlp.experts.w3.lora_A.weight", weights::Storage::bf16,
         {1, 4, static_cast<uint64_t>(i2::k_hidden)}, a_w1},
        {"language_model.layers.0.mlp.experts.w3.lora_B.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_experts), static_cast<uint64_t>(i2::k_inter), 4}, b_w1},
        {"language_model.layers.0.mlp.experts.w2.lora_A.weight", weights::Storage::bf16,
         {static_cast<uint64_t>(i2::k_experts), 4, static_cast<uint64_t>(i2::k_inter)}, a_w2},
        {"language_model.layers.0.mlp.experts.w2.lora_B.weight", weights::Storage::bf16,
         {1, static_cast<uint64_t>(i2::k_hidden), 4}, b_w2},
    };
    safetensors::write_file(dir / "adapter_model.safetensors", tensors);

    const std::vector<lora::File> files = {lora::File{dir, 1.0f, lora::Apply::fold}};
    const lora::Stack stack =
        lora::open(files, i2::lora_linears(i2::k_vocab_padded), i2::lora_policy());
    SEPPIA_TEST_EQ(stack.stats.size(), std::size_t{1});
    SEPPIA_TEST_EQ(stack.stats[0].matched_adapters, std::size_t{7});
    SEPPIA_TEST_EQ(stack.stats[0].skipped_tensors, std::size_t{0});
    SEPPIA_TEST_CHECK(lora::has_entries(stack, lora::Apply::fold, "layers.0.attn.wproj"));
    SEPPIA_TEST_CHECK(lora::has_entries(stack, lora::Apply::fold, "layers.0.attn.wo"));
    SEPPIA_TEST_CHECK(lora::has_entries(stack, lora::Apply::fold, "unembed"));
    SEPPIA_TEST_CHECK(lora::has_entries(stack, lora::Apply::fold, "layers.0.mlp.experts.w1"));
    SEPPIA_TEST_CHECK(lora::has_entries(stack, lora::Apply::fold, "layers.0.mlp.experts.w3"));
    SEPPIA_TEST_CHECK(lora::has_entries(stack, lora::Apply::fold, "layers.0.mlp.experts.w2"));

    const std::size_t w1_bytes =
        lora::moe_factor_bytes(stack, lora::Apply::fold, "layers.0.mlp.experts.w1");
    SEPPIA_TEST_CHECK(w1_bytes >= a_w1.size() + b_w1.size());
    std::vector<std::byte> w1_buf(w1_bytes);
    const std::vector<lora::MoeFactors> w1_items = lora::read_moe_factors_host(
        stack, lora::Apply::fold, "layers.0.mlp.experts.w1", w1_buf.data(),
        reinterpret_cast<std::uintptr_t>(w1_buf.data()));
    SEPPIA_TEST_EQ(w1_items.size(), std::size_t{1});
    SEPPIA_TEST_EQ(w1_items[0].a_experts, 1);
    SEPPIA_TEST_EQ(w1_items[0].b_experts, i2::k_experts);
    SEPPIA_TEST_EQ(w1_items[0].rank, 4);
    SEPPIA_TEST_EQ(w1_items[0].out_rows, i2::k_inter);

    const std::size_t w2_bytes =
        lora::moe_factor_bytes(stack, lora::Apply::fold, "layers.0.mlp.experts.w2");
    std::vector<std::byte> w2_buf(w2_bytes);
    const std::vector<lora::MoeFactors> w2_items = lora::read_moe_factors_host(
        stack, lora::Apply::fold, "layers.0.mlp.experts.w2", w2_buf.data(),
        reinterpret_cast<std::uintptr_t>(w2_buf.data()));
    SEPPIA_TEST_EQ(w2_items.size(), std::size_t{1});
    SEPPIA_TEST_EQ(w2_items[0].a_experts, i2::k_experts);
    SEPPIA_TEST_EQ(w2_items[0].b_experts, 1);
    SEPPIA_TEST_EQ(w2_items[0].rank, 4);
    SEPPIA_TEST_EQ(w2_items[0].out_rows, i2::k_hidden);

    const lora::HostFactors wp =
        lora::read_host(stack, lora::Apply::fold, "layers.0.attn.wproj");
    SEPPIA_TEST_EQ(wp.items.size(), std::size_t{2});
    SEPPIA_TEST_EQ(wp.items[0].row_offset, i2::k_seg_begin[i2::seg_index(i2::Seg::q)]);
    SEPPIA_TEST_EQ(wp.items[1].row_offset, i2::k_seg_begin[i2::seg_index(i2::Seg::k)]);
}

}  // namespace

int main() {
    return seppia::test::run("model_name_map", [] {
        test_gguf_arch_validation();
        test_global_mappings();
        test_layer_mappings();
        test_gptq_mappings();
        test_inkling2_lora_mappings();
    });
}
