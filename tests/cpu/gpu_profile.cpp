#include "seppia/gpu.h"
#include "seppia/memory_plan.h"
#include "test_support.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

seppia::gpu::Facts make_3090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 6;
    f.sms = 82;
    f.l2_bytes = 6ULL << 20;
    f.persisting_l2_max_bytes = 3ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = false;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_4090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 9;
    f.sms = 128;
    f.l2_bytes = 72ULL << 20;
    f.persisting_l2_max_bytes = 48ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_5090(bool sm120a) {
    seppia::gpu::Facts f{};
    f.cc_major = 12;
    f.cc_minor = 0;
    f.sms = 170;
    f.l2_bytes = 96ULL << 20;
    f.persisting_l2_max_bytes = 60ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 32ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = sm120a;
    return f;
}

}  // namespace

int main() {
    return seppia::test::run("gpu_profile", [] {
    using namespace seppia;
    using namespace seppia::gpu;

    const Facts f3090 = make_3090();
    const Facts f4090 = make_4090();
    const Facts f5090 = make_5090(true);
    const Facts f5090_no120a = make_5090(false);

    SEPPIA_TEST_CHECK(is_supported(kv::Format::fp8, f3090));
    SEPPIA_TEST_CHECK(!is_supported(weights::DenseFormat::fp8, f3090));
    SEPPIA_TEST_CHECK(is_supported(weights::DenseFormat::fp8, f4090));
    SEPPIA_TEST_CHECK(is_supported(weights::DenseFormat::int8, f3090));
    SEPPIA_TEST_CHECK(is_supported(weights::ExpertFormat::nvfp4, f3090));

    {
        const Profile p = pick(f3090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::k8v4);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 512000}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 2048);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(p.is_embed_host);
        SEPPIA_TEST_CHECK(p.vision_mode == VisionMode::off);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::off);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f3090));
    }

    {
        const Profile p = pick(f4090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::k8v4);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 512000}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 2048);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(p.is_embed_host);
        SEPPIA_TEST_CHECK(p.vision_mode == VisionMode::off);
        SEPPIA_TEST_CHECK(p.precision.paths.sliding_prefill == SlidingPrefillPath::split_1024_l2);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::pinned_algo);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f4090));
    }

    {
        const Profile p = pick(f5090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::fp8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::fixed, 262144}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 8192);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(p.vision_mode == VisionMode::resident);
        SEPPIA_TEST_CHECK(p.precision.paths.moe_mma == MoeMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.dense_mma == DenseMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.dense_m1 == DenseM1Path::auto_pick);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::heuristic);
        SEPPIA_TEST_CHECK(p.precision.paths.pdl == PdlMode::on);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f5090));

        Overrides keep_int8{};
        keep_int8.dense = weights::DenseFormat::int8;
        const Profile p_int8 = pick(f5090, Preset::auto_pick, keep_int8);
        SEPPIA_TEST_CHECK(p_int8.precision.dense == weights::DenseFormat::int8);

        const Profile p_no120a = pick(f5090_no120a, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p_no120a.precision.paths.moe_mma == MoeMmaPath::bf16_dequant);
        SEPPIA_TEST_CHECK(p_no120a.precision.paths.dense_mma == DenseMmaPath::bf16_dequant);
    }

    {
        const Profile p3090_none = pick(f3090, Preset::none);
        SEPPIA_TEST_CHECK(p3090_none.precision.dense == weights::DenseFormat::bf16);
        SEPPIA_TEST_CHECK(p3090_none.precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(p3090_none.ctx == (CtxLimit{CtxMode::fixed, 65536}));
        SEPPIA_TEST_CHECK(p3090_none.vision_mode == VisionMode::resident);

        const Profile p4090_none = pick(f4090, Preset::none);
        SEPPIA_TEST_CHECK(p4090_none.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p4090_none.vision_mode == VisionMode::resident);
    }

    {
        Facts gb10{};
        gb10.cc_major = 12;
        gb10.cc_minor = 1;
        gb10.sms = 48;
        gb10.vram_bytes = 128ULL << 30;
        gb10.cuda_runtime_version = 13000;
        gb10.cuda_driver_version = 13000;
        gb10.has_fp8 = true;
        gb10.has_clusters = false;
        gb10.has_pdl = true;
        gb10.has_l2_evict_first = false;
        gb10.has_coop_launch = true;
        gb10.has_graph_conditionals = true;
        gb10.has_block_scaled_mma = true;
        const Profile p = pick(gb10, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.precision.paths.attn == AttnPath::atomic_reduce);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(p.precision.paths.pdl == PdlMode::on);
        SEPPIA_TEST_CHECK(p.precision.paths.moe_mma == MoeMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.dense_mma == DenseMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.dense_m1 == DenseM1Path::auto_pick);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, gb10));

        Overrides bad_cluster{};
        bad_cluster.paths.attn = AttnPath::cluster_reduce;
        SEPPIA_TEST_THROWS((void)pick(gb10, Preset::auto_pick, bad_cluster);, std::invalid_argument);
    }

    {
        Facts h100{};
        h100.cc_major = 9;
        h100.cc_minor = 0;
        h100.sms = 132;
        h100.vram_bytes = 80ULL << 30;
        h100.has_fp8 = true;
        h100.has_clusters = true;
        h100.has_pdl = true;
        h100.has_l2_evict_first = true;
        h100.has_coop_launch = true;
        const Profile p = pick(h100, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::untested);
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 4096);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, h100));
    }

    {
        Facts rtx_pro_6000{};
        rtx_pro_6000.cc_major = 12;
        rtx_pro_6000.cc_minor = 0;
        rtx_pro_6000.sms = 188;
        rtx_pro_6000.l2_bytes = 128ULL << 20;
        rtx_pro_6000.persisting_l2_max_bytes = 60ULL << 20;
        rtx_pro_6000.access_policy_max_window_bytes = 128ULL << 20;
        rtx_pro_6000.vram_bytes = 96ULL << 30;
        rtx_pro_6000.cuda_runtime_version = 13040;
        rtx_pro_6000.cuda_driver_version = 13040;
        rtx_pro_6000.has_fp8 = true;
        rtx_pro_6000.has_clusters = true;
        rtx_pro_6000.has_pdl = true;
        rtx_pro_6000.has_l2_evict_first = true;
        rtx_pro_6000.has_coop_launch = true;
        rtx_pro_6000.has_graph_conditionals = true;
        rtx_pro_6000.has_block_scaled_mma = true;
        const Profile p = pick(rtx_pro_6000, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 8192);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::fp8);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(p.precision.paths.attn == AttnPath::cluster_reduce);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::heuristic);
        SEPPIA_TEST_CHECK(p.precision.paths.pdl == PdlMode::on);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, rtx_pro_6000));

        Facts small_persist = rtx_pro_6000;
        small_persist.persisting_l2_max_bytes = 8ULL << 20;
        const Profile p_small = pick(small_persist, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p_small.precision.paths.l2_persist == L2PersistMode::off);
    }

    {
        Overrides bad_pdl{};
        bad_pdl.paths.pdl = PdlMode::on;
        SEPPIA_TEST_THROWS((void)pick(f3090, Preset::rtx_3090, bad_pdl);, std::invalid_argument);

        Overrides bad_dense_fp8{};
        bad_dense_fp8.dense = weights::DenseFormat::fp8;
        SEPPIA_TEST_THROWS((void)pick(f3090, Preset::rtx_3090, bad_dense_fp8);,
                           std::invalid_argument);

        Paths bad_l2_persist = pick(f3090, Preset::rtx_3090).precision.paths;
        bad_l2_persist.l2_persist = L2PersistMode::active_state;
        SEPPIA_TEST_CHECK(!is_supported(bad_l2_persist, f3090));

        Overrides bad_cluster{};
        bad_cluster.paths.attn = AttnPath::cluster_reduce;
        SEPPIA_TEST_THROWS((void)pick(f5090, Preset::rtx_5090, bad_cluster);, std::invalid_argument);

        Overrides bad_mma{};
        bad_mma.paths.moe_mma = MoeMmaPath::block_scaled_120a;
        SEPPIA_TEST_THROWS((void)pick(f4090, Preset::rtx_4090, bad_mma);, std::invalid_argument);

        Overrides bad_dense_mma{};
        bad_dense_mma.paths.dense_mma = DenseMmaPath::block_scaled_120a;
        SEPPIA_TEST_THROWS((void)pick(f4090, Preset::rtx_4090, bad_dense_mma);, std::invalid_argument);
    }

    {
        const std::size_t one_block = kv::total_bytes(kv::Format::k8v4, 16);
        const KvFormatFootprint ink_k8v4{.page_tokens = 16, .bytes_per_page = one_block,
                                         .fixed_bytes = kv::fixed_bytes(kv::Format::k8v4)};
        SEPPIA_TEST_EQ(largest_context(one_block * 10, ink_k8v4, 512000), 160);
        SEPPIA_TEST_EQ(largest_context(one_block * 10, ink_k8v4, 159), 159);
        SEPPIA_TEST_EQ(largest_context(one_block * 10, ink_k8v4, 161), 160);
        SEPPIA_TEST_EQ(largest_context(0, ink_k8v4, 512000), 0);
        const int fitted =
            largest_context((6ULL << 30) - (512ULL << 20), ink_k8v4, 512000);
        SEPPIA_TEST_CHECK(fitted > 0 && fitted <= 512000);
        SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, fitted) <= (6ULL << 30) - (512ULL << 20));

        ModelConfig llama32{};
        llama32.num_layers = 32;
        llama32.q_heads = 32;
        llama32.kv_heads = 8;
        llama32.head_dim = 128;
        const std::size_t llama_block = kv::total_bytes(kv::Format::k8v4, 16, llama32);
        SEPPIA_TEST_CHECK(llama_block == one_block * 4);
        const KvFormatFootprint llama_k8v4{.page_tokens = 16, .bytes_per_page = llama_block,
                                           .fixed_bytes = kv::fixed_bytes(kv::Format::k8v4)};
        SEPPIA_TEST_EQ(largest_context(llama_block * 5, llama_k8v4, 512000), 80);
    }

    {
        Precision pr{};
        pr.dense = weights::DenseFormat::q4_k;
        pr.w13_expert = weights::ExpertFormat::q4_k;
        pr.w2_expert = weights::ExpertFormat::q6_k;
        pr.kv = kv::Format::k8v4;
        const std::string desc = describe(pr);
        SEPPIA_TEST_CHECK(desc.find("q4_k/q6_k") != std::string::npos);
        SEPPIA_TEST_CHECK(desc.find("k8v4") != std::string::npos);
    }

    {
        SEPPIA_TEST_CHECK(format_cuda_version(0).empty());
        SEPPIA_TEST_CHECK(format_cuda_version(12080) == "12.8");
        SEPPIA_TEST_CHECK(format_cuda_version(13040) == "13.4");

        SEPPIA_TEST_CHECK(l2_hints_build_off_reason(12080) == "built with CUDA 12.8, needs 13.4+");
        SEPPIA_TEST_CHECK(l2_hints_build_off_reason(13040) == "disabled at build time (SEPPIA_L2_HINTS=0)");
        SEPPIA_TEST_CHECK(l2_hints_build_off_reason(0) == "needs CUDA 13.4+ toolkit");

        Facts f = make_4090();
        f.cuda_toolkit_version = 13040;
        f.cuda_runtime_version = 13040;
        f.cuda_driver_version = 13050;
        f.has_l2_hints_compiled = true;
        f.has_l2_evict_first = true;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "disabled by profile");

        f.has_l2_evict_first = false;
        f.has_l2_hints_compiled = false;
        f.cuda_toolkit_version = 12080;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "built with CUDA 12.8, needs 13.4+");

        Overrides want_l2{};
        want_l2.paths.l2_hints = L2HintMode::evict_first;
        bool caught = false;
        try {
            (void)pick(f, Preset::rtx_4090, want_l2);
        } catch (const std::invalid_argument& e) {
            caught = std::string(e.what()).find("built with CUDA 12.8, needs 13.4+") != std::string::npos;
        }
        SEPPIA_TEST_CHECK(caught);

        f.cuda_toolkit_version = 13040;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "disabled at build time (SEPPIA_L2_HINTS=0)");

        f.has_l2_hints_compiled = true;
        f.cc_major = 7;
        f.cc_minor = 5;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "requires sm_80+");

        f.cc_major = 8;
        f.cc_minor = 9;
        f.cuda_runtime_version = 12080;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "runtime 12.8, needs 13.4+");

        f.cuda_runtime_version = 13040;
        f.cuda_driver_version = 12020;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "driver 12.2, needs 12.4+");

        f.cuda_driver_version = 0;
        SEPPIA_TEST_CHECK(l2_hints_off_reason(f) == "driver < 12.4");
    }

    {
        ModelConfig hc4_model{};
        hc4_model.hc_count = 4;
        SEPPIA_TEST_CHECK(pick(f3090, Preset::auto_pick, {}, hc4_model).prefill_chunk_tokens ==
                          4096);
        SEPPIA_TEST_CHECK(pick(f4090, Preset::auto_pick, {}, hc4_model).prefill_chunk_tokens ==
                          4096);
        Facts generic_24g = f4090;
        generic_24g.sms = 96;
        SEPPIA_TEST_CHECK(
            pick(generic_24g, Preset::auto_pick, {}, hc4_model).prefill_chunk_tokens == 4096);
        SEPPIA_TEST_CHECK(pick(generic_24g, Preset::auto_pick).prefill_chunk_tokens == 2048);
        Overrides ov{};
        ov.prefill_chunk_tokens = 1024;
        SEPPIA_TEST_CHECK(pick(f4090, Preset::auto_pick, ov, hc4_model).prefill_chunk_tokens ==
                          1024);
    }

    });
}
