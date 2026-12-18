#include "l1_common.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/nemochonk.h"
#include "seppia/draft.h"
#include "seppia/edit.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test;

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<StEntry>& entries) {
    nlohmann::json header = nlohmann::json::object();
    std::size_t off = 0;
    for (const auto& e : entries) {
        header[e.name] = {
            {"dtype", e.dtype},
            {"shape", e.shape},
            {"data_offsets", {off, off + e.bytes.size()}},
        };
        off += e.bytes.size();
    }
    const std::string hdr_str = header.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
        out.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

StEntry make_bf16(const std::string& name, std::vector<int64_t> shape, float val, uint32_t salt = 0) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        const float jitter = 0.65f + 0.55f * std::sin(static_cast<float>((i + salt) % 131) * 0.41f);
        const uint16_t v = f32_to_bf16(val * jitter);
        std::memcpy(b.data() + i * 2, &v, 2);
    }
    return {name, "BF16", std::move(shape), std::move(b)};
}

StEntry make_f32(const std::string& name, std::vector<int64_t> shape, float val, uint32_t salt = 0) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 4);
    for (std::size_t i = 0; i < n; ++i) {
        const float v = salt == 0 ? val : (val * (0.9f + 0.15f * std::cos(static_cast<float>((i + salt) % 37) * 0.5f)));
        std::memcpy(b.data() + i * 4, &v, 4);
    }
    return {name, "F32", std::move(shape), std::move(b)};
}

StEntry make_u8(const std::string& name, std::vector<int64_t> shape, uint8_t base, uint8_t mask,
                uint32_t salt = 0) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n);
    for (std::size_t i = 0; i < n; ++i) {
        const uint8_t v = static_cast<uint8_t>(base + (((i * 17u + salt * 7u) & mask)));
        b[i] = static_cast<std::byte>(v);
    }
    return {name, "U8", std::move(shape), std::move(b)};
}

class MockRejectDrafter final : public draft::Drafter {
  public:
    MockRejectDrafter() : draft_dev_(3u * sizeof(int32_t)) {}

    draft::Kind kind() const noexcept override { return draft::Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 3; }
    uint64_t fingerprint_hash() const noexcept override { return 0xBEEFu; }
    draft::Proposal proposal_buffers() const noexcept override {
        return draft::Proposal{.mode = draft::Mode::greedy_only,
                               .tokens_dev = static_cast<const int32_t*>(draft_dev_.data()),
                               .max_tokens = 3};
    }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t anchor, int, float, uint64_t, Stream stream) override {
        const std::array<int32_t, 3> bogus = {
            (anchor + 53) % 256,
            (anchor + 107) % 256,
            (anchor + 179) % 256,
        };
        CUDA_CHECK(cudaMemcpyAsync(draft_dev_.data(), bogus.data(), bogus.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        return proposal_buffers();
    }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return proposal_buffers();
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }

  private:
    cuda::DeviceBuffer draft_dev_;
};

std::filesystem::path build_synthetic_nemochonk_dir(bool with_mtp) {
    const auto dir = std::filesystem::path(
        with_mtp ? "/mnt/stash4t/tmp/seppia_test_nemochonk_contract_mtp"
                 : "/mnt/stash4t/tmp/seppia_test_nemochonk_contract");
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    constexpr int k_h = 256;
    constexpr int k_vocab = 256;
    constexpr int k_qh = 4;
    constexpr int k_kvh = 1;
    constexpr int k_hd = 256;
    constexpr int k_gdp_h = 4;
    constexpr int k_gdp_qk = 128;
    constexpr int k_gdp_v = 64;
    constexpr int k_gdp_r = 3;
    constexpr int k_conv_k = 4;
    constexpr int k_idx_h = 4;
    constexpr int k_idx_d = 128;
    constexpr int k_idx_topk = 32;
    constexpr int k_dense_inter = 128;
    constexpr int k_moe_inter = 64;
    constexpr int k_moe_latent = 128;
    constexpr int k_experts = 8;
    constexpr int k_topk = 2;

    nlohmann::json params = {
        {"dim", k_h},
        {"n_layers", 5},
        {"hybrid_layer_pattern", "M-M*E"},
        {"vocab_size", k_vocab},
        {"n_heads", k_qh},
        {"n_kv_heads", k_kvh},
        {"head_dim", k_hd},
        {"hidden_dim", k_dense_inter},
        {"norm_eps", 1e-5},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", 3},
                {"retention", {{"max_forget", 0.2}}},
            }},
        }},
        {"gdp", {
            {"n_qk_heads", k_gdp_h},
            {"n_v_heads", k_gdp_h},
            {"qk_head_dim", k_gdp_qk},
            {"v_head_dim", k_gdp_v},
            {"conv_kernel_size", k_conv_k},
            {"num_householder", k_gdp_r},
            {"decay", {{"lower_bound", -2.0}}},
        }},
        {"dsa", {
            {"n_heads", k_idx_h},
            {"head_dim", k_idx_d},
            {"topk", k_idx_topk},
            {"norm_eps", 1e-5},
            {"fp8_kv_cache", true},
        }},
        {"moe", {
            {"num_experts", k_experts},
            {"num_experts_per_tok", k_topk},
            {"num_shared_experts", 1},
            {"expert_hidden_dim", k_moe_inter},
            {"expert_latent_dim", k_moe_latent},
            {"routed_scale", 3.16},
            {"shortcut_moe_pos1", true},
            {"renorm_strategy", "NORMALIZED_SIGMOID"},
            {"router_bias_space", "score"},
        }},
    };
    if (with_mtp) {
        params["mtp"] = {
            {"n_layers", 1},
            {"depth", 3},
            {"is_moe", true},
            {"shortcut_moe", true},
            {"norm_strategy", "megatron"},
            {"index_share_for_mtp_iteration", false},
            {"dsa", {
                {"n_heads", k_idx_h},
                {"head_dim", k_idx_d},
                {"topk", k_idx_topk},
                {"norm_eps", 1e-5},
                {"fp8_kv_cache", true},
            }},
        };
    }
    std::ofstream(dir / "params.json") << params.dump(2);

    std::vector<StEntry> ts;
    ts.push_back(make_bf16("tok_embeddings.weight", {k_vocab, k_h}, 0.08f, 1));
    ts.push_back(make_f32("norm.weight", {k_h}, 1.0f));
    ts.push_back(make_f32("wide_residual_readout.read_logit", {3}, 0.0f, 2));
    ts.push_back(make_bf16("output.weight", {k_vocab, k_h}, 0.05f, 3));

    auto add_gdp = [&](const std::string& p, uint32_t salt) {
        ts.push_back(make_f32(p + "attention_connection.reader.read_logit", {3}, 0.1f, salt + 1));
        ts.push_back(make_f32(p + "attention_connection.writer.write_logit", {3}, 0.1f, salt + 2));
        ts.push_back(make_f32(p + "attention_connection.writer.discount.retention_logit", {3}, 0.5f, salt + 3));
        ts.push_back(make_f32(p + "attention_norm.weight", {k_h}, 1.0f));
        ts.push_back(make_bf16(p + "attention.wq.weight", {k_gdp_h * k_gdp_qk, k_h}, 0.02f, salt + 4));
        ts.push_back(make_bf16(p + "attention.wk.weight", {k_gdp_h * k_gdp_r * k_gdp_qk, k_h}, 0.02f, salt + 5));
        ts.push_back(make_bf16(p + "attention.wv.weight", {k_gdp_h * k_gdp_r * k_gdp_v, k_h}, 0.02f, salt + 6));
        ts.push_back(make_bf16(p + "attention.wo.weight", {k_h, k_gdp_h * k_gdp_v}, 0.02f, salt + 7));
        ts.push_back(make_bf16(p + "attention.wo_gate.weight", {k_gdp_h * k_gdp_v, k_h}, 0.02f, salt + 8));
        ts.push_back(make_bf16(p + "attention.w_decay.weight", {k_gdp_h, k_h}, 0.02f, salt + 9));
        ts.push_back(make_bf16(p + "attention.w_beta.weight", {k_gdp_h * k_gdp_r, k_h}, 0.02f, salt + 10));
        ts.push_back(make_f32(p + "attention.decay.A_log", {k_gdp_h}, -0.2f, salt + 11));
        ts.push_back(make_f32(p + "attention.decay.dt_bias", {k_gdp_h}, 0.1f, salt + 12));
        ts.push_back(make_f32(p + "attention.o_norm.weight", {k_gdp_h * k_gdp_v}, 1.0f));
        ts.push_back(make_f32(p + "attention.q_conv1d.weight", {k_gdp_h * k_gdp_qk, 1, k_conv_k}, 0.15f, salt + 13));
        ts.push_back(make_f32(p + "attention.k_conv1d.weight", {k_gdp_h * k_gdp_r * k_gdp_qk, 1, k_conv_k}, 0.15f, salt + 14));
        ts.push_back(make_f32(p + "attention.v_conv1d.weight", {k_gdp_h * k_gdp_r * k_gdp_v, 1, k_conv_k}, 0.15f, salt + 15));
    };

    auto add_dense_ffn = [&](const std::string& p, uint32_t salt) {
        ts.push_back(make_f32(p + "ffn_connection.reader.read_logit", {3}, 0.1f, salt + 1));
        ts.push_back(make_f32(p + "ffn_connection.writer.write_logit", {3}, 0.1f, salt + 2));
        ts.push_back(make_f32(p + "ffn_connection.writer.discount.retention_logit", {3}, 0.5f, salt + 3));
        ts.push_back(make_f32(p + "ffn_norm.weight", {k_h}, 1.0f));
        ts.push_back(make_bf16(p + "feed_forward.w1.weight", {k_dense_inter, k_h}, 0.03f, salt + 4));
        ts.push_back(make_bf16(p + "feed_forward.w2.weight", {k_h, k_dense_inter}, 0.03f, salt + 5));
    };

    auto add_dsa = [&](const std::string& p, bool wide_conn, uint32_t salt) {
        if (wide_conn) {
            ts.push_back(make_f32(p + "attention_connection.reader.read_logit", {3}, 0.1f, salt + 1));
            ts.push_back(make_f32(p + "attention_connection.writer.write_logit", {3}, 0.1f, salt + 2));
            ts.push_back(make_f32(p + "attention_connection.writer.discount.retention_logit", {3}, 0.5f, salt + 3));
        }
        ts.push_back(make_f32(p + "attention_norm.weight", {k_h}, 1.0f));
        ts.push_back(make_bf16(p + "attention.wq.weight", {k_qh * k_hd, k_h}, 0.02f, salt + 4));
        ts.push_back(make_bf16(p + "attention.wk.weight", {k_kvh * k_hd, k_h}, 0.02f, salt + 5));
        ts.push_back(make_bf16(p + "attention.wv.weight", {k_kvh * k_hd, k_h}, 0.02f, salt + 6));
        ts.push_back(make_bf16(p + "attention.wo.weight", {k_h, k_qh * k_hd}, 0.02f, salt + 7));
        ts.push_back(make_bf16(p + "attention.wo_gate.weight", {k_qh * k_hd, k_h}, 0.02f, salt + 8));
        ts.push_back(make_f32(p + "attention.indexer.q_input_norm.weight", {k_h}, 1.0f));
        ts.push_back(make_f32(p + "attention.indexer.q_input_norm.bias", {k_h}, 0.0f));
        ts.push_back(make_bf16(p + "attention.indexer.wq_b.weight", {k_idx_h * k_idx_d, k_h}, 0.02f, salt + 9));
        ts.push_back(make_bf16(p + "attention.indexer.wk.weight", {k_idx_d, k_h}, 0.02f, salt + 10));
        ts.push_back(make_f32(p + "attention.indexer.k_norm.weight", {k_idx_d}, 1.0f));
        ts.push_back(make_f32(p + "attention.indexer.k_norm.bias", {k_idx_d}, 0.0f));
        ts.push_back(make_bf16(p + "attention.indexer.weights_proj.weight", {k_idx_h, k_h}, 0.02f, salt + 11));
    };

    auto add_moe = [&](const std::string& p, bool wide_conn, uint32_t salt) {
        if (wide_conn) {
            ts.push_back(make_f32(p + "ffn_connection.reader.read_logit", {3}, 0.1f, salt + 1));
            ts.push_back(make_f32(p + "ffn_connection.writer.write_logit", {3}, 0.1f, salt + 2));
            ts.push_back(make_f32(p + "ffn_connection.writer.discount.retention_logit", {3}, 0.5f, salt + 3));
            ts.push_back(make_f32(p + "shortcut_moe_reader.read_logit", {3}, 0.1f, salt + 4));
        }
        ts.push_back(make_f32(p + "ffn_norm.weight", {k_h}, 1.0f));
        ts.push_back(make_f32(p + "shortcut_moe_pre_norm.weight", {k_h}, 1.0f));
        ts.push_back(make_f32(p + "routed_expert_norm.weight", {k_moe_latent}, 1.0f));
        ts.push_back(make_bf16(p + "gate.weight", {k_experts, k_h}, 0.03f, salt + 5));
        ts.push_back(make_f32(p + "router_biases", {k_experts}, 0.0f, salt + 6));
        ts.push_back(make_bf16(p + "routed_expert_down_proj.weight", {k_moe_latent, k_h}, 0.03f, salt + 7));
        ts.push_back(make_bf16(p + "routed_expert_up_proj.weight", {k_h, k_moe_latent}, 0.03f, salt + 8));
        ts.push_back(make_bf16(p + "shared_experts.w1.weight", {k_moe_inter, k_h}, 0.03f, salt + 9));
        ts.push_back(make_bf16(p + "shared_experts.w2.weight", {k_h, k_moe_inter}, 0.03f, salt + 10));
        for (int e = 0; e < k_experts; ++e) {
            const std::string ep = p + "experts." + std::to_string(e) + ".";
            ts.push_back(make_u8(ep + "w1.weight", {k_moe_inter, k_moe_latent / 2}, 0x11u, 0x22u,
                                 salt + 20 + e));
            ts.push_back(make_u8(ep + "w1.weight_scale", {k_moe_inter, k_moe_latent / 32}, 122u,
                                 0x03u, salt + 30 + e));
            ts.push_back(make_u8(ep + "w2.weight", {k_moe_latent, k_moe_inter / 2}, 0x11u, 0x22u,
                                 salt + 40 + e));
            ts.push_back(make_u8(ep + "w2.weight_scale", {k_moe_latent, k_moe_inter / 32}, 122u,
                                 0x03u, salt + 50 + e));
        }
    };

    add_gdp("layers.0.", 100);
    add_dense_ffn("layers.1.", 200);
    add_gdp("layers.2.", 300);
    add_dsa("layers.3.", true, 400);
    add_moe("layers.4.", true, 500);

    if (with_mtp) {
        ts.push_back(make_f32("mtp_norm_e.weight", {k_h}, 1.0f));
        ts.push_back(make_f32("mtp_norm_h.weight", {k_h}, 1.0f));
        ts.push_back(make_bf16("mtp_linear.weight", {k_h, 2 * k_h}, 0.02f, 600));
        ts.push_back(make_f32("mtp_norm.weight", {k_h}, 1.0f));
        add_dsa("mtp_layers.0.", false, 700);
        add_moe("mtp_layers.0.", false, 800);
    }

    write_safetensors(dir / "model.safetensors", ts);
    return dir;
}

int32_t argmax_of(const std::vector<float>& v) {
    int32_t best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[static_cast<std::size_t>(best)]) best = static_cast<int32_t>(i);
    }
    return best;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    models::nemochonk::register_family();

    const auto dir = build_synthetic_nemochonk_dir(false);
    const auto detected = models::detect_model(dir);
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::nemochonk);
    SEPPIA_TEST_EQ(detected.config.num_layers, 3);
    SEPPIA_TEST_EQ(detected.config.full_visits, 1);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = dir;
    rcfg.model = detected.config;
    rcfg.facts = gpu::read(0);
    rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
    rcfg.profile.precision.kv = kv::Format::bf16;
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = true;
    rcfg.allow_prompt_skip = true;

    {
        models::RuntimeConfig bad_cfg = rcfg;
        bad_cfg.profile.precision.kv = kv::Format::k8v4;
        bool threw = false;
        try {
            (void)models::open_model(bad_cfg, edit::Plan{});
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }

    auto run_contract = [&]() {
        auto rt = models::open_model(rcfg, edit::Plan{});
        SEPPIA_TEST_EQ(rt->family_name(), "nemochonk");
        const auto vg = rt->vision_grid();
        SEPPIA_TEST_EQ(vg.tile_px, 28);
        SEPPIA_TEST_EQ(vg.max_side_px, 1540);
        SEPPIA_TEST_EQ(vg.row_extra_tokens, 1);
        SEPPIA_TEST_EQ(vg.image_extra_tokens, 0);

        models::PoolConfig pcfg{};
        pcfg.max_slots = 2;
        pcfg.reserved_kv_pages = 32;
        pcfg.initial_kv_pages = 32;
        pcfg.checkpoint_slots = 1;
        pcfg.max_spec_verify_rows = 8;
        rt->init_batch_pool(pcfg);
        const models::BatchSpec bs = rt->batch_spec();
        SEPPIA_TEST_EQ(bs.max_slots, 2);
        SEPPIA_TEST_CHECK(bs.kv_page_bytes > 0);
        SEPPIA_TEST_CHECK(bs.slot_state_bytes > 0);

        const std::vector<int32_t> pages0 = {0, 1, 2, 3, 4, 5, 6, 7};
        const std::vector<int32_t> pages1 = {8, 9, 10, 11, 12, 13, 14, 15};
        rt->set_slot_pages(0, pages0);
        rt->set_slot_pages(1, pages1);

        const std::vector<int32_t> prompt = {1, 10, 20, 30, 40, 50};
        models::PrefillRequest req{};
        req.tokens = prompt;
        const auto pr = rt->prefill(req);
        SEPPIA_TEST_EQ(pr.processed_tokens, 6);
        SEPPIA_TEST_CHECK(pr.last_logits_dev != nullptr);

        const models::SlotRef slot0{0, models::SlotKind::active};
        const models::SlotRef slot1{1, models::SlotKind::active};
        const models::SlotRef ckpt0{0, models::SlotKind::checkpoint};
        rt->copy_slot(ckpt0, slot0);

        std::vector<float> l_eager(static_cast<std::size_t>(rt->vocab_size()));
        std::vector<float> l_graph(static_cast<std::size_t>(rt->vocab_size()));
        const int32_t tok = 7;
        rt->set_inputs(std::span<const int32_t>(&tok, 1), 6);
        rt->copy_logits_to_host(rt->run_step_eager(1), l_eager);

        rt->copy_slot(slot0, ckpt0);
        perf::state().decode_graph.reset();
        rt->set_inputs(std::span<const int32_t>(&tok, 1), 6);
        rt->copy_logits_to_host(rt->run_step(1), l_graph);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen.load());
        SEPPIA_TEST_CHECK(!perf::state().decode_graph.off.load());
        for (std::size_t i = 0; i < l_eager.size(); ++i) {
            SEPPIA_TEST_CHECK(std::isfinite(l_eager[i]));
            SEPPIA_TEST_CHECK(std::abs(l_eager[i] - l_graph[i]) < 1e-4f);
        }

        const int32_t solo_tok = argmax_of(l_graph);

        rt->copy_slot(slot0, ckpt0);
        rt->copy_slot(slot1, ckpt0);
        models::SlotInput si[2]{};
        si[0] = {.slot_id = 0, .token_id = tok, .seq_tokens = 6, .offset_rows = 0};
        si[1] = {.slot_id = 1, .token_id = tok, .seq_tokens = 6, .offset_rows = 1};
        models::SlotSampling greedy[2]{};
        greedy[0].params.temperature = 0.0f;
        greedy[1].params.temperature = 0.0f;
        models::BatchRequest breq{};
        breq.bucket_slots = 2;
        breq.active_slots = 2;
        breq.total_rows = 2;
        breq.slots = std::span<const models::SlotInput>(si, 2);
        breq.sampling = std::span<const models::SlotSampling>(greedy, 2);
        breq.allow_graph = true;
        const models::BatchResult bres = rt->step_batch(breq);
        SEPPIA_TEST_CHECK(bres.sampled_tokens.size() >= std::size_t{2});
        SEPPIA_TEST_EQ(bres.sampled_tokens[0], solo_tok);
        SEPPIA_TEST_EQ(bres.sampled_tokens[1], solo_tok);

        const int n_pages = (6 + bs.page_tokens - 1) / bs.page_tokens;
        const std::size_t pack_bytes =
            static_cast<std::size_t>(n_pages) * bs.kv_page_bytes + bs.slot_state_bytes;
        cuda::DeviceBuffer packed_dev(pack_bytes);
        rt->copy_slot(slot0, ckpt0);
        const std::size_t written = rt->pack_pages(
            std::span<const int32_t>(pages0.data(), static_cast<std::size_t>(n_pages)), slot0,
            packed_dev.data(), pack_bytes);
        SEPPIA_TEST_EQ(written, pack_bytes);
        rt->reset_slot(0);
        rt->unpack_pages(
            std::span<const int32_t>(pages0.data(), static_cast<std::size_t>(n_pages)), slot0,
            packed_dev.data(), pack_bytes);
        rt->set_inputs(std::span<const int32_t>(&tok, 1), 6);
        std::vector<float> l_unpacked(static_cast<std::size_t>(rt->vocab_size()));
        rt->copy_logits_to_host(rt->run_step_eager(1), l_unpacked);
        for (std::size_t i = 0; i < l_eager.size(); ++i) {
            SEPPIA_TEST_CHECK(std::abs(l_unpacked[i] - l_eager[i]) < 1e-4f);
        }

        SEPPIA_TEST_CHECK(rt->sleep_to_ram(0));
        SEPPIA_TEST_CHECK(rt->wake_from_ram());
        rt->clear_caches();

        std::atomic<uint8_t> cancelled{static_cast<uint8_t>(CancelReason::client_disconnect)};
        models::PrefillRequest creq{};
        creq.tokens = prompt;
        creq.cancel = CancelToken{&cancelled};
        const auto cr = rt->prefill(creq);
        SEPPIA_TEST_CHECK(cr.cancelled);

        rt->reset_state();
        models::PrefillRequest req_plain{};
        req_plain.tokens = prompt;
        const auto pr_ref = rt->prefill(req_plain);
        Sampling greedy_s{};
        greedy_s.temperature = 0.0f;
        std::vector<float> ref_l(static_cast<std::size_t>(rt->vocab_size()));
        rt->copy_logits_to_host(pr_ref.last_logits_dev, ref_l);
        std::vector<int32_t> ref_toks;
        int32_t cur_tok = argmax_of(ref_l);
        ref_toks.push_back(cur_tok);
        for (int s = 0; s < 4; ++s) {
            const float* nxt = rt->decode_logits(cur_tok, static_cast<int>(prompt.size()) + s);
            rt->copy_logits_to_host(nxt, ref_l);
            cur_tok = argmax_of(ref_l);
            ref_toks.push_back(cur_tok);
        }

        rt->reset_state();
        const auto pr_spec = rt->prefill(req_plain);
        MockRejectDrafter drafter;
        std::vector<int32_t> spec_toks;
        const auto sstats = rt->run_spec_decode(
            pr_spec.last_logits_dev, static_cast<int>(prompt.size()), 5, greedy_s, {}, drafter,
            [&](std::span<const int32_t> emitted) {
                spec_toks.insert(spec_toks.end(), emitted.begin(), emitted.end());
                return true;
            },
            CancelToken{});
        SEPPIA_TEST_EQ(sstats.generated_tokens, 5);
        SEPPIA_TEST_CHECK(sstats.rounds >= 3);
        SEPPIA_TEST_EQ(spec_toks, ref_toks);
    };

    run_contract();
    VramScope vram;
    run_contract();
    vram.check_clean("model_contract_nemochonk");

    {
        const auto mtp_dir = build_synthetic_nemochonk_dir(true);
        const auto mtp_det = models::detect_model(mtp_dir);
        SEPPIA_TEST_CHECK(mtp_det.config.has_mtp);
        models::RuntimeConfig mcfg = rcfg;
        mcfg.model_path = mtp_dir;
        mcfg.model = mtp_det.config;
        auto mrt = models::open_model(mcfg, edit::Plan{});
        SEPPIA_TEST_CHECK(mrt->default_drafter_kind() == draft::Kind::mtp);
        mrt->finalize_ctx_and_graphs(256);

        const std::vector<int32_t> prompt = {1, 10, 20, 30, 40, 50};
        models::PrefillRequest req{};
        req.tokens = prompt;
        const auto pr_ref = mrt->prefill(req);
        Sampling greedy_s{};
        greedy_s.temperature = 0.0f;
        std::vector<float> ref_l(static_cast<std::size_t>(mrt->vocab_size()));
        mrt->copy_logits_to_host(pr_ref.last_logits_dev, ref_l);
        std::vector<int32_t> ref_toks;
        int32_t cur_tok = argmax_of(ref_l);
        ref_toks.push_back(cur_tok);
        for (int s = 0; s < 5; ++s) {
            const float* nxt = mrt->decode_logits(cur_tok, static_cast<int>(prompt.size()) + s);
            mrt->copy_logits_to_host(nxt, ref_l);
            cur_tok = argmax_of(ref_l);
            ref_toks.push_back(cur_tok);
        }

        draft::Settings dset{};
        dset.max_tokens = 3;
        auto drafter = mrt->make_native_drafter(draft::Kind::mtp, dset, 256);
        SEPPIA_TEST_CHECK(drafter != nullptr);
        SEPPIA_TEST_CHECK(drafter->kind() == draft::Kind::mtp);

        mrt->reset_state();
        const auto pr_spec = mrt->prefill(req);
        std::vector<int32_t> spec_toks;
        const auto sstats = mrt->run_spec_decode(
            pr_spec.last_logits_dev, static_cast<int>(prompt.size()), 6, greedy_s, {}, *drafter,
            [&](std::span<const int32_t> emitted) {
                spec_toks.insert(spec_toks.end(), emitted.begin(), emitted.end());
                return true;
            },
            CancelToken{});
        SEPPIA_TEST_EQ(sstats.generated_tokens, 6);
        SEPPIA_TEST_EQ(spec_toks, ref_toks);

        std::error_code ec_mtp;
        std::filesystem::remove_all(mtp_dir, ec_mtp);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("[PASS] model_contract_nemochonk\n");
    return 0;
}
