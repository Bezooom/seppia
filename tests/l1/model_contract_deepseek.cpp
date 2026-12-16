#include "l1_common.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/deepseek.h"
#include "models/deepseek/engram_host.h"
#include "seppia/draft.h"
#include "seppia/edit.h"

#include <nlohmann/json.hpp>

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

StEntry make_bf16(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        const float jitter = 1.0f + 0.35f * std::sin(static_cast<float>(i % 97) * 0.37f);
        const uint16_t v = f32_to_bf16(val * jitter);
        std::memcpy(b.data() + i * 2, &v, 2);
    }
    return {name, "BF16", std::move(shape), std::move(b)};
}

StEntry make_f32(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 4);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 4, &val, 4);
    return {name, "F32", std::move(shape), std::move(b)};
}

class MockRejectDrafter final : public draft::Drafter {
  public:
    MockRejectDrafter() : draft_dev_(3u * sizeof(int32_t)) {}

    draft::Kind kind() const noexcept override { return draft::Kind::dspark; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 3; }
    uint64_t fingerprint_hash() const noexcept override { return 0xCAFEu; }
    draft::Proposal proposal_buffers() const noexcept override {
        return draft::Proposal{.mode = draft::Mode::greedy_only,
                               .tokens_dev = static_cast<const int32_t*>(draft_dev_.data()),
                               .max_tokens = 3};
    }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t anchor, int, float, uint64_t, Stream stream) override {
        const std::array<int32_t, 3> bogus = {
            (anchor + 137) % 512,
            (anchor + 251) % 512,
            (anchor + 389) % 512,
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

std::filesystem::path build_synthetic_deepseek_dir(bool with_engram = false) {
    const auto dir = std::filesystem::path(
        with_engram ? "/mnt/stash4t/tmp/seppia_test_deepseek_contract_engram"
                    : "/mnt/stash4t/tmp/seppia_test_deepseek_contract");
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    constexpr int k_layers = 4;
    constexpr int k_h = 256;
    constexpr int k_vocab = 512;
    constexpr int k_q_heads = 16;
    constexpr int k_hd = 512;
    constexpr int k_q_lora = 128;
    constexpr int k_o_lora = 64;
    constexpr int k_o_groups = 4;
    constexpr int k_experts = 8;
    constexpr int k_topk = 2;
    constexpr int k_inter = 128;

    nlohmann::json cfg = {
        {"architectures", {"DeepseekV41ForCausalLM"}},
        {"model_type", "deepseek_v41"},
        {"vocab_size", k_vocab},
        {"hidden_size", k_h},
        {"num_hidden_layers", k_layers},
        {"num_attention_heads", k_q_heads},
        {"head_dim", k_hd},
        {"qk_rope_head_dim", 64},
        {"q_lora_rank", k_q_lora},
        {"o_lora_rank", k_o_lora},
        {"o_groups", k_o_groups},
        {"sliding_window", 128},
        {"n_routed_experts", k_experts},
        {"num_experts_per_tok", k_topk},
        {"moe_intermediate_size", k_inter},
        {"shared_intermediate_size", k_inter},
        {"hc_count", 4},
        {"hc_sinkhorn_iters", 20},
        {"hc_eps", 1e-6},
        {"routed_scaling_factor", 1.5},
        {"swiglu_limit", 10.0},
        {"rms_norm_eps", 1e-6},
        {"rope_theta", 10000.0},
        {"yarn_rope_theta", 160000.0},
        {"orig_max_position_embeddings", 65536},
        {"indexer_n_heads", 32},
        {"indexer_head_dim", 128},
        {"indexer_topk", 512},
        {"candidate_block_size", 8},
        {"candidate_topk_blocks", 64},
        {"compress_ratios", {0, 0, 2, 0}},
        {"kv_source_layer_ids", {-1, -1, 2, 2}},
        {"index_source_layer_ids", {-1, -1, 2, 2}},
        {"engram_layer_ids", with_engram ? nlohmann::json::array({1}) : nlohmann::json::array()},
        {"engram_vocab_base", 64},
        {"has_vision", false},
        {"num_nextn_predict_layers", 0},
    };
    std::ofstream(dir / "config.json") << cfg.dump(2);

    std::vector<StEntry> ts;
    ts.push_back(make_bf16("model.embed_tokens.weight", {k_vocab, k_h}, 0.05f));
    ts.push_back(make_f32("model.norm.weight", {k_h}, 1.0f));
    ts.push_back(make_bf16("lm_head.weight", {k_vocab, k_h}, 0.02f));

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        ts.push_back(make_bf16(p + "hc_attn.fn.weight", {24, 4 * k_h}, 0.005f));
        ts.push_back(make_f32(p + "hc_attn.bias", {24}, 0.0f));
        ts.push_back(make_f32(p + "hc_attn.scale", {24}, 1.0f));
        ts.push_back(make_bf16(p + "hc_ffn.fn.weight", {24, 4 * k_h}, 0.005f));
        ts.push_back(make_f32(p + "hc_ffn.bias", {24}, 0.0f));
        ts.push_back(make_f32(p + "hc_ffn.scale", {24}, 1.0f));
        ts.push_back(make_f32(p + "input_layernorm.weight", {k_h}, 1.0f));
        ts.push_back(make_f32(p + "post_attention_layernorm.weight", {k_h}, 1.0f));
        ts.push_back(make_bf16(p + "self_attn.wq_a.weight", {k_q_lora, k_h}, 0.01f));
        ts.push_back(make_f32(p + "self_attn.q_norm.weight", {k_q_lora}, 1.0f));
        ts.push_back(make_bf16(p + "self_attn.wq_b.weight", {k_q_heads * k_hd, k_q_lora}, 0.01f));
        ts.push_back(make_bf16(p + "self_attn.wkv_a.weight", {k_hd, k_h}, 0.01f));
        ts.push_back(make_f32(p + "self_attn.kv_norm.weight", {k_hd}, 1.0f));
        ts.push_back(make_bf16(p + "self_attn.wo_a.weight",
                               {k_o_groups * k_o_lora, (k_q_heads * k_hd) / k_o_groups}, 0.01f));
        ts.push_back(make_bf16(p + "self_attn.wo_b.weight", {k_h, k_o_groups * k_o_lora}, 0.01f));
        ts.push_back(make_f32(p + "self_attn.attn_sink", {k_q_heads}, 0.1f));
        if (l == 2) {
            ts.push_back(make_f32(p + "self_attn.compress_gate.weight", {k_hd}, 0.05f));
            ts.push_back(make_f32(p + "self_attn.compress_norm.weight", {k_hd}, 1.0f));
            ts.push_back(make_bf16(p + "self_attn.indexer.wq.weight", {32 * 128, k_q_lora}, 0.01f));
            ts.push_back(make_bf16(p + "self_attn.indexer.wk.weight", {128, k_hd}, 0.01f));
            ts.push_back(make_bf16(p + "self_attn.indexer.weights_proj.weight", {32, k_h}, 0.01f));
            ts.push_back(make_f32(p + "self_attn.indexer.k_norm.weight", {128}, 1.0f));
            ts.push_back(make_f32(p + "self_attn.indexer.k_norm.bias", {128}, 0.0f));
        }
        ts.push_back(make_bf16(p + "mlp.gate.weight", {k_experts, k_h}, 0.01f));
        ts.push_back(make_f32(p + "mlp.gate.e_score_correction_bias", {k_experts}, 0.0f));
        ts.push_back(make_bf16(p + "mlp.shared_experts.gate_proj.weight", {k_inter, k_h}, 0.01f));
        ts.push_back(make_bf16(p + "mlp.shared_experts.up_proj.weight", {k_inter, k_h}, 0.01f));
        ts.push_back(make_bf16(p + "mlp.shared_experts.down_proj.weight", {k_h, k_inter}, 0.01f));
        ts.push_back(make_bf16(p + "mlp.experts.w13.weight", {k_experts, 2 * k_inter, k_h}, 0.01f));
        ts.push_back(make_bf16(p + "mlp.experts.w2.weight", {k_experts, k_h, k_inter}, 0.01f));
        if (with_engram && l == 1) {
            ts.push_back(make_bf16(p + "engram.wkv.weight", {5 * k_h, 6144}, 0.005f));
            ts.push_back(make_f32(p + "engram.gate.weight", {4, k_h}, 0.25f));
            models::deepseek::EngramHashConfig ehc{};
            ehc.layer_id = 1;
            ehc.vocab_size = k_vocab;
            ehc.vocab_base = 64;
            const auto ep = models::deepseek::EngramParams::build(ehc);
            std::vector<std::byte> tbl_bytes(static_cast<std::size_t>(ep.total_rows) * 264u);
            for (std::size_t i = 0; i < tbl_bytes.size(); ++i) {
                tbl_bytes[i] = static_cast<std::byte>((i * 29u + 7u) & 0x3Fu);
            }
            ts.push_back({p + "engram.table.weight",
                          "I8",
                          {static_cast<int64_t>(ep.total_rows), 264},
                          std::move(tbl_bytes)});
        }
    }

    write_safetensors(dir / "model.safetensors", ts);
    return dir;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return 0;
    models::deepseek::register_family();

    const auto dir = build_synthetic_deepseek_dir();
    const auto detected = models::detect_model(dir);
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(detected.config.num_layers, 4);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = dir;
    rcfg.model = detected.config;
    rcfg.facts = gpu::read(0);
    rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = true;
    rcfg.allow_prompt_skip = true;

    auto run_contract = [&]() {
        auto rt = models::open_model(rcfg, edit::Plan{});
        SEPPIA_TEST_EQ(rt->default_model_id(), "deepseek-v4.1-flash");
        SEPPIA_TEST_CHECK(rt->default_drafter_kind() == draft::Kind::none);
        SEPPIA_TEST_EQ(rt->vision_grid().tile_px, 42);
        SEPPIA_TEST_EQ(rt->vision_grid().row_extra_tokens, 1);
        SEPPIA_TEST_EQ(rt->vision_grid().image_extra_tokens, 2);

        rt->finalize_ctx_and_graphs(256);
        const models::BatchSpec bs = rt->batch_spec();
        SEPPIA_TEST_EQ(bs.max_slots, 1);
        SEPPIA_TEST_CHECK(bs.kv_page_bytes > 0);

        const std::vector<int32_t> prompt = {1, 10, 20, 30, 40, 50};
        models::PrefillRequest req{};
        req.tokens = prompt;
        const auto pr = rt->prefill(req);
        SEPPIA_TEST_EQ(pr.processed_tokens, 6);
        SEPPIA_TEST_CHECK(pr.last_logits_dev != nullptr);

        std::vector<float> l_eager(static_cast<std::size_t>(rt->vocab_size()));
        std::vector<float> l_graph(static_cast<std::size_t>(rt->vocab_size()));

        const models::SlotRef active_slot{0, models::SlotKind::active};
        const models::SlotRef ckpt_slot{0, models::SlotKind::checkpoint};
        rt->copy_slot(ckpt_slot, active_slot);
        const int32_t tok = 7;
        rt->set_inputs(std::span<const int32_t>(&tok, 1), 6);
        const float* le = rt->run_step_eager(1);
        rt->copy_logits_to_host(le, l_eager);

        rt->copy_slot(active_slot, ckpt_slot);
        rt->set_inputs(std::span<const int32_t>(&tok, 1), 6);
        const float* lg = rt->run_step(1);
        rt->copy_logits_to_host(lg, l_graph);

        for (std::size_t i = 0; i < l_eager.size(); ++i) {
            SEPPIA_TEST_CHECK(std::isfinite(l_eager[i]));
            SEPPIA_TEST_CHECK(std::abs(l_eager[i] - l_graph[i]) < 1e-4f);
        }

        models::SlotSampling greedy{};
        greedy.params.temperature = 0.0f;
        const models::SlotSampleResult sr = rt->sample_slot_logits(0, greedy);
        SEPPIA_TEST_CHECK(sr.error == models::SlotError::none);
        SEPPIA_TEST_CHECK(sr.token_id >= 0 && sr.token_id < rt->vocab_size());

        models::SlotInput si{};
        si.slot_id = 0;
        si.token_id = sr.token_id;
        si.seq_tokens = 7;
        models::BatchRequest breq{};
        breq.bucket_slots = 1;
        breq.active_slots = 1;
        breq.total_rows = 1;
        breq.slots = std::span<const models::SlotInput>(&si, 1);
        breq.sampling = std::span<const models::SlotSampling>(&greedy, 1);
        breq.allow_graph = true;
        const models::BatchResult bres = rt->step_batch(breq);
        SEPPIA_TEST_EQ(bres.sampled_tokens.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(bres.sampled_tokens[0] >= 0 && bres.sampled_tokens[0] < rt->vocab_size());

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
        const auto pr_ref = rt->prefill(req);
        Sampling greedy_s{};
        greedy_s.temperature = 0.0f;
        std::vector<float> ref_l(static_cast<std::size_t>(rt->vocab_size()));
        rt->copy_logits_to_host(pr_ref.last_logits_dev, ref_l);
        auto argmax_of = [](const std::vector<float>& v) -> int32_t {
            int32_t best = 0;
            for (std::size_t i = 1; i < v.size(); ++i) {
                if (v[i] > v[static_cast<std::size_t>(best)]) best = static_cast<int32_t>(i);
            }
            return best;
        };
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
        const auto pr_spec = rt->prefill(req);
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
    vram.check_clean("model_contract_deepseek");

    {
        const auto eng_dir = build_synthetic_deepseek_dir(true);
        const auto eng_det = models::detect_model(eng_dir);
        models::RuntimeConfig ercfg = rcfg;
        ercfg.model_path = eng_dir;
        ercfg.model = eng_det.config;
        ercfg.use_cuda_graphs = true;
        auto ert = models::open_model(ercfg, edit::Plan{});
        ert->finalize_ctx_and_graphs(256);

        const std::vector<int32_t> prompt = {1, 10, 20, 30, 40, 50};
        models::PrefillRequest req{};
        req.tokens = prompt;
        (void)ert->prefill(req);

        const models::SlotRef active_slot{0, models::SlotKind::active};
        const models::SlotRef ckpt_slot{0, models::SlotKind::checkpoint};
        ert->copy_slot(ckpt_slot, active_slot);

        std::vector<float> l_eager(static_cast<std::size_t>(ert->vocab_size()));
        std::vector<float> l_graph(static_cast<std::size_t>(ert->vocab_size()));
        const int32_t tok0 = 11;
        const int32_t tok1 = 22;
        ert->set_inputs(std::span<const int32_t>(&tok0, 1), 6);
        (void)ert->run_step_eager(1);
        ert->set_inputs(std::span<const int32_t>(&tok1, 1), 7);
        ert->copy_logits_to_host(ert->run_step_eager(1), l_eager);

        ert->copy_slot(active_slot, ckpt_slot);
        perf::state().decode_graph.reset();
        ert->set_inputs(std::span<const int32_t>(&tok0, 1), 6);
        (void)ert->run_step(1);
        ert->set_inputs(std::span<const int32_t>(&tok1, 1), 7);
        ert->copy_logits_to_host(ert->run_step(1), l_graph);

        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen.load());
        SEPPIA_TEST_CHECK(!perf::state().decode_graph.off.load());
        for (std::size_t i = 0; i < l_eager.size(); ++i) {
            SEPPIA_TEST_CHECK(std::isfinite(l_graph[i]));
            SEPPIA_TEST_CHECK(std::abs(l_eager[i] - l_graph[i]) < 1e-4f);
        }
        std::error_code ec_eng;
        std::filesystem::remove_all(eng_dir, ec_eng);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("[PASS] model_contract_deepseek\n");
    return 0;
}
