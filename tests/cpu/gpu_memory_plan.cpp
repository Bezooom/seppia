#include "cli/plan_core.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "models/common/footprint.h"
#include "models/common/registry.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/memory_plan.h"
#include "seppia/vram.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace seppia;

constexpr std::size_t k_kib = std::size_t{1} << 10;
constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;

gpu::DeviceSnapshot make_dev(int id, std::size_t total_gib, std::size_t free_gib,
                             bool wddm = false, bool uma = false, bool blas_warm = true) {
    gpu::DeviceSnapshot d{};
    d.device_id = id;
    d.total_vram_bytes = total_gib * k_gib;
    d.cuda_free_bytes = free_gib * k_gib;
    d.is_wddm = wddm;
    d.is_unified_memory = uma;
    d.is_blas_prewarmed = blas_warm;
    d.supports_p2p_to_primary = (id != 0);
    d.facts.cc_major = 8;
    d.facts.cc_minor = 9;
    d.facts.sms = 128;
    d.facts.vram_bytes = total_gib * k_gib;
    d.facts.has_fp8 = true;
    d.facts.has_l2_evict_first = true;
    d.facts.has_coop_launch = true;
    return d;
}

gpu::HostSnapshot make_host(std::size_t total_gib, std::size_t avail_gib,
                            bool is_windows = false, std::size_t pinned_bytes = 0) {
    gpu::HostSnapshot h{};
    h.mem.total_bytes = total_gib * k_gib;
    h.mem.available_bytes = avail_gib * k_gib;
    h.mem.commit_available_bytes = avail_gib * k_gib;
    h.pinned_bytes = pinned_bytes;
    h.pin_limit_bytes = default_host_pin_limit_bytes(h.mem.total_bytes, is_windows);
    h.pin_headroom_bytes = is_windows ? (std::size_t{2} * k_gib) : (std::size_t{1} * k_gib);
    h.page_bytes = 4096;
    h.is_windows = is_windows;
    return h;
}

gpu::ModelFootprint make_moe_footprint(int num_layers, int experts, int top_k,
                                       std::size_t slab_bytes,
                                       std::size_t static_dense = 1800 * k_mib,
                                       std::size_t embed = 500 * k_mib) {
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = static_dense;
    fp.embed_bytes = embed;
    fp.lm_head_bytes = 200 * k_mib;
    fp.vision_bytes = 450 * k_mib;
    fp.vision_dynamic_peak_bytes = 700 * k_mib;
    fp.drafter_bytes = 300 * k_mib;
    fp.decode_scratch_bytes = 96 * k_mib;
    fp.prefill_peak_bytes = 192 * k_mib;
    fp.graph_overhead_bytes = 64 * k_mib;
    fp.vmm_plane_overhead_per_layer_bytes = 2 * k_mib;
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = 4 * k_mib;
    fp.default_kv_format = kv::Format::fp8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_fallback[i] = kv::Format::fp8;
    }
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)] = {16, 320 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)] = {16, 112 * k_kib, 12 * k_mib};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] = {16, 64 * k_kib, 12 * k_mib};
    fp.moe_layers.reserve(static_cast<std::size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        fp.moe_layers.push_back(gpu::LayerExpertFootprint{
            .layer = l,
            .experts = experts,
            .top_k = top_k,
            .expert_slab_bytes = slab_bytes,
            .size_class_id = 0,
        });
    }
    return fp;
}

gpu::ModelFootprint make_dense_footprint() {
    gpu::ModelFootprint fp{};
    fp.static_dense_bytes = 4 * k_gib;
    fp.embed_bytes = 512 * k_mib;
    fp.lm_head_bytes = 256 * k_mib;
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.prefill_peak_bytes = 256 * k_mib;
    fp.graph_overhead_bytes = 64 * k_mib;
    fp.default_kv_format = kv::Format::k8v4;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_fallback[i] = kv::Format::k8v4;
    }
    models::fill_gqa_kv_footprints(ModelConfig::inkling2_mini(), fp);
    return fp;
}

void assert_plan_conservation(const gpu::MemoryPlan& plan,
                              std::span<const gpu::DeviceSnapshot> devs,
                              const gpu::ModelFootprint& fp) {
    SEPPIA_TEST_CHECK(plan.is_feasible);
    SEPPIA_TEST_EQ(plan.cards.size(), devs.size());
    for (std::size_t i = 0; i < devs.size(); ++i) {
        const auto& c = plan.cards[i];
        SEPPIA_TEST_CHECK(c.estimated_free_vram_bytes >= c.vram_floor_bytes);
        const std::size_t raw_free =
            devs[i].has_nvml_free
                ? std::min(devs[i].cuda_free_bytes,
                           std::min(devs[i].nvml_free_bytes, devs[i].total_vram_bytes))
                : devs[i].cuda_free_bytes;
        const std::size_t blas_delta = devs[i].is_blas_prewarmed ? 0 : gpu::k_cublas_prewarm_bytes;
        const std::size_t used = vram::sat_add(
            vram::sat_add(c.static_weights_bytes, c.expert_vram_bytes),
            vram::sat_add(c.kv_initial_mapped_bytes, c.scratch_and_graph_bytes));
        SEPPIA_TEST_CHECK(used <= vram::sat_sub(raw_free, blas_delta) + (std::size_t{64} << 30));
    }
    SEPPIA_TEST_EQ(plan.expert_layers.size(), fp.moe_layers.size());
    std::size_t ram_sum = 0;
    for (std::size_t l = 0; l < fp.moe_layers.size(); ++l) {
        const auto& lp = plan.expert_layers[l];
        const auto& lf = fp.moe_layers[l];
        if (lp.primary_vram_slots == lf.experts && lp.peer_vram_slots == 0 &&
            lp.ram_slots == 0 && lp.nvme_slots == 0) {
            SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        } else if (lp.primary_vram_slots == lf.experts && lp.peer_vram_slots == 0 &&
                   lp.ram_slots == lf.experts && lp.nvme_slots == 0) {
            SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        } else if (lp.peer_vram_slots == lf.experts) {
            SEPPIA_TEST_EQ(lp.primary_vram_slots, 0);
            SEPPIA_TEST_EQ(lp.ram_slots, 0);
            SEPPIA_TEST_EQ(lp.nvme_slots, 0);
        } else {
            SEPPIA_TEST_CHECK(lp.fetch_scratch_slots + lp.primary_vram_slots < lf.experts);
            SEPPIA_TEST_EQ(lp.ram_slots + lp.nvme_slots, lf.experts);
        }
        ram_sum += static_cast<std::size_t>(lp.ram_slots) * lf.expert_slab_bytes;
    }
    SEPPIA_TEST_EQ(plan.expert_ram_bytes, ram_sum);
}

int oracle_recommended_max_slots(const gpu::ModelFootprint& fp,
                                 const gpu::MemoryPlan& plan,
                                 int max_batch_slots) {
    const int cap = std::max(1, max_batch_slots);
    if (fp.moe_layers.empty()) return cap;
    int best = cap;
    constexpr std::array<int, 7> k_candidates{1, 2, 4, 8, 16, 32, 64};
    for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
        const auto& lf = fp.moe_layers[i];
        const auto& lp = plan.expert_layers[i];
        if (lp.primary_vram_slots >= lf.experts || lf.experts <= 0) continue;
        if (lp.primary_vram_slots <= 0) return 1;
        int layer_best = 1;
        for (int b : k_candidates) {
            if (b > cap) break;
            const double p_miss = 1.0 - static_cast<double>(lf.top_k) / static_cast<double>(lf.experts);
            const double expected_unique =
                static_cast<double>(lf.experts) * (1.0 - std::pow(p_miss, static_cast<double>(b)));
            if (expected_unique <= 0.75 * static_cast<double>(lp.primary_vram_slots)) {
                layer_best = b;
            }
        }
        best = std::min(best, layer_best);
    }
    return std::max(1, best);
}

void test_layer1_vram_and_host_budget() {
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    SEPPIA_TEST_EQ(vram::sat_add(k_max - 5, 10), k_max);
    SEPPIA_TEST_EQ(vram::sat_add(3, 4), std::size_t{7});
    SEPPIA_TEST_EQ(vram::sat_sub(3, 10), std::size_t{0});
    SEPPIA_TEST_EQ(vram::sat_sub(10, 3), std::size_t{7});

    SEPPIA_TEST_EQ(vram::mul_div_floor(100, 3, 0), std::size_t{0});
    SEPPIA_TEST_EQ(vram::mul_div_floor(100, 0, 3), std::size_t{0});
    SEPPIA_TEST_EQ(vram::mul_div_floor(0, 3, 2), std::size_t{0});
    SEPPIA_TEST_EQ(vram::mul_div_floor(100, 5, 2), std::size_t{250});
    SEPPIA_TEST_EQ(vram::mul_div_floor(k_max, 1, 1), k_max);
    SEPPIA_TEST_EQ(vram::mul_div_floor(k_max, 2, 1), k_max);
    SEPPIA_TEST_EQ(vram::mul_div_floor(k_max - 1, 35, 100), (k_max - 1) / 100 * 35 + ((k_max - 1) % 100 * 35) / 100);
    SEPPIA_TEST_EQ(vram::mul_div_floor(k_max, k_max - 1, k_max), k_max - 1);

    SEPPIA_TEST_EQ(vram::safety_bytes(512 * k_mib), 128 * k_mib);
    SEPPIA_TEST_EQ(vram::safety_bytes(4 * k_gib), 256 * k_mib);
    SEPPIA_TEST_EQ(vram::safety_bytes(24 * k_gib), 512 * k_mib);

    SEPPIA_TEST_EQ(vram::usable_from_free(10 * k_gib, 8 * k_gib, true, 0, 0, 0),
                   vram::budget_from_raw(8 * k_gib));
    SEPPIA_TEST_EQ(vram::usable_from_free(10 * k_gib, 8 * k_gib, false, 0, 0, 0),
                   vram::budget_from_raw(10 * k_gib));
    SEPPIA_TEST_EQ(vram::usable_from_free(10 * k_gib, 12 * k_gib, true, 0, 6 * k_gib, 1 * k_gib),
                   vram::sat_sub(vram::budget_from_raw(6 * k_gib - vram::k_ctx_overhead_bytes), 1 * k_gib));

    const std::array<std::size_t, 4> blocks{1 * k_gib, 2 * k_gib, 2 * k_gib, 4 * k_gib};
    const std::array<std::size_t, 4> extra{256 * k_mib, 256 * k_mib, 0, 0};
    SEPPIA_TEST_EQ(vram::fit_resident(3 * k_gib, blocks), 2);
    SEPPIA_TEST_EQ(vram::fit_resident(3 * k_gib, blocks, extra), 1);
    SEPPIA_TEST_EQ(vram::fit_resident(20 * k_gib, blocks), 4);

    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(64 * k_gib, true), 32 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(64 * k_gib, false), 48 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(4 * k_gib, true), 2 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(4 * k_gib, false), 2 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(6 * k_gib, true), 2 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(6 * k_gib, false), 2 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(16 * k_gib, false), 12 * k_gib);

    const HostMemInfo m64{64 * k_gib, 20 * k_gib, 20 * k_gib, 0};
    SEPPIA_TEST_EQ(vram::probe_host_budget(m64, 0, 28 * k_gib, 1 * k_gib, false, false, true),
                   std::size_t{0});
    SEPPIA_TEST_EQ(vram::probe_host_budget(m64, 10 * k_gib, 28 * k_gib, 1 * k_gib, false, false, false),
                   20 * k_gib - 4352 * k_mib);
    SEPPIA_TEST_EQ(vram::probe_host_budget(m64, 10 * k_gib, 28 * k_gib, 6 * k_gib, false, false, false),
                   14 * k_gib);

    for (std::size_t total : {16 * k_gib, 32 * k_gib, 48 * k_gib, 48 * k_gib + 1, 64 * k_gib}) {
        const HostMemInfo wm{total, total - 4 * k_gib, total - 4 * k_gib, 0};
        const std::size_t limit = default_host_pin_limit_bytes(total, true);
        const std::size_t got =
            vram::probe_host_budget(wm, 0, limit, 2 * k_gib, false, true, false);
        if (total <= 48 * k_gib) {
            SEPPIA_TEST_CHECK(got <= 16 * k_gib);
        } else {
            SEPPIA_TEST_CHECK(got > 16 * k_gib);
        }
    }
    {
        const HostMemInfo wm{32 * k_gib, 28 * k_gib, 28 * k_gib, 0};
        const std::size_t no_ov =
            vram::probe_host_budget(wm, 0, 20 * k_gib, 2 * k_gib, false, true, false);
        const std::size_t with_ov =
            vram::probe_host_budget(wm, 0, 20 * k_gib, 2 * k_gib, true, true, false);
        SEPPIA_TEST_CHECK(with_ov > no_ov);
        SEPPIA_TEST_EQ(with_ov, 20 * k_gib);
    }
}

void test_hardware_and_issue192_matrix() {
    const gpu::ModelFootprint q4_fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);

    {
        auto d3080 = make_dev(0, 10, 8, true, false, true);
        d3080.has_nvml_free = true;
        d3080.nvml_free_bytes = 8 * k_gib;
        const auto h31 = make_host(31, 24, true);
        gpu::ModelFootprint r3080_fp =
            make_moe_footprint(40, 256, 8, 2 * k_mib, 3500 * k_mib, 500 * k_mib);
        r3080_fp.supports_nvme_experts = true;
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::seal2;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 65536};
        req.kv_grow = true;
        req.max_decode_m = 4;
        req.max_batch_slots = 4;
        const std::array<gpu::DeviceSnapshot, 1> devs{d3080};
        const gpu::MemoryPlan plan = gpu::plan_memory(devs, h31, r3080_fp, req);
        assert_plan_conservation(plan, devs, r3080_fp);
        SEPPIA_TEST_CHECK(plan.is_embed_host);
        SEPPIA_TEST_EQ(plan.recommended_max_slots,
                       oracle_recommended_max_slots(r3080_fp, plan, req.max_batch_slots));
        SEPPIA_TEST_EQ(plan.expert_layers[0].fetch_scratch_slots, 0);
        SEPPIA_TEST_CHECK(plan.expert_layers[0].primary_vram_slots >= req.max_decode_m * 8);
    }

    for (std::size_t vram_gib : {12u, 24u, 32u, 96u}) {
        const auto dev = make_dev(0, vram_gib, vram_gib - 1, false, false, true);
        const auto host = make_host(64, 48, false);
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 65536};
        req.kv_grow = true;
        req.max_decode_m = 4;
        req.max_batch_slots = 8;
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        const gpu::MemoryPlan plan = gpu::plan_memory(devs, host, q4_fp, req);
        assert_plan_conservation(plan, devs, q4_fp);
        if (vram_gib >= 32) {
            SEPPIA_TEST_EQ(plan.expert_ram_bytes, std::size_t{0});
            SEPPIA_TEST_EQ(plan.recommended_max_slots, 8);
        }
    }

    {
        const auto d0 = make_dev(0, 12, 11, false, false, true);
        const auto d1 = make_dev(1, 12, 11, false, false, true);
        const auto host = make_host(32, 24, false);
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 16384};
        req.kv_grow = true;
        req.peer_gpu_ids = {1};
        const std::array<gpu::DeviceSnapshot, 2> devs{d0, d1};
        const gpu::MemoryPlan plan = gpu::plan_memory(devs, host, q4_fp, req);
        assert_plan_conservation(plan, devs, q4_fp);
        SEPPIA_TEST_CHECK(plan.cards[1].expert_slots_total > 0);
        int peer_layers = 0;
        for (const auto& lp : plan.expert_layers) {
            if (lp.peer_device_id == 1 && lp.peer_vram_slots > 0) ++peer_layers;
        }
        SEPPIA_TEST_CHECK(peer_layers > 0);
    }

    {
        gpu::ModelFootprint huge_fp =
            make_moe_footprint(60, 384, 8, 20 * k_mib, 4 * k_gib, 1 * k_gib);
        huge_fp.supports_nvme_experts = true;
        const auto d0 = make_dev(0, 24, 22, false, false, true);
        const auto d1 = make_dev(1, 24, 22, false, false, true);
        const auto host = make_host(128, 96, false);
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
        req.kv_grow = true;
        req.peer_gpu_ids = {1};
        const std::array<gpu::DeviceSnapshot, 2> devs{d0, d1};
        const gpu::MemoryPlan plan = gpu::plan_memory(devs, host, huge_fp, req);
        assert_plan_conservation(plan, devs, huge_fp);
        int peer_total = 0;
        int ram_total = 0;
        int nvme_total = 0;
        for (const auto& lp : plan.expert_layers) {
            peer_total += lp.peer_vram_slots;
            ram_total += lp.ram_slots;
            nvme_total += lp.nvme_slots;
        }
        SEPPIA_TEST_CHECK(peer_total > 0 && ram_total > 0 && nvme_total > 0);
    }

    {
        gpu::ModelFootprint mixed = make_moe_footprint(6, 32, 2, 16 * k_mib, 1 * k_gib, 128 * k_mib);
        mixed.moe_layers[0].size_class_id = 0;
        mixed.moe_layers[0].expert_slab_bytes = 8 * k_mib;
        mixed.moe_layers[1].size_class_id = 0;
        mixed.moe_layers[1].expert_slab_bytes = 8 * k_mib;
        mixed.moe_layers[2].size_class_id = 1;
        mixed.moe_layers[2].expert_slab_bytes = 16 * k_mib;
        mixed.moe_layers[3].size_class_id = 1;
        mixed.moe_layers[3].expert_slab_bytes = 16 * k_mib;
        mixed.moe_layers[4].size_class_id = 2;
        mixed.moe_layers[4].expert_slab_bytes = 32 * k_mib;
        mixed.moe_layers[5].size_class_id = 2;
        mixed.moe_layers[5].expert_slab_bytes = 32 * k_mib;

        const auto dev = make_dev(0, 6, 4, false, false, true);
        const auto host = make_host(32, 24, false);
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
        req.kv_grow = true;
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        const gpu::MemoryPlan plan = gpu::plan_memory(devs, host, mixed, req);
        assert_plan_conservation(plan, devs, mixed);
        for (int l = 0; l < 6; ++l) {
            SEPPIA_TEST_CHECK(plan.expert_layers[static_cast<std::size_t>(l)].primary_vram_slots >= 1);
        }
    }
}

void test_mutation_proof_and_conservation_invariants() {
    const gpu::ModelFootprint fp = make_moe_footprint(20, 64, 4, 4 * k_mib);
    const auto host = make_host(64, 48, false);
    gpu::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 16384};
    req.kv_grow = true;

    {
        auto d_cap = make_dev(0, 24, 20, true, false, true);
        d_cap.has_nvml_free = true;
        d_cap.nvml_free_bytes = 12 * k_gib;
        const std::array<gpu::DeviceSnapshot, 1> devs_cap{d_cap};
        const auto p_cap = gpu::plan_memory(devs_cap, host, fp, req);
        assert_plan_conservation(p_cap, devs_cap, fp);

        auto d_nocap = make_dev(0, 24, 20, true, false, true);
        const std::array<gpu::DeviceSnapshot, 1> devs_nocap{d_nocap};
        const auto p_nocap = gpu::plan_memory(devs_nocap, host, fp, req);
        SEPPIA_TEST_CHECK(p_cap.cards[0].estimated_free_vram_bytes <
                          p_nocap.cards[0].estimated_free_vram_bytes);

        auto d_ecc = make_dev(0, 24, 23, false, false, true);
        d_ecc.has_nvml_free = true;
        d_ecc.nvml_free_bytes = 25 * k_gib;
        const std::array<gpu::DeviceSnapshot, 1> devs_ecc{d_ecc};
        const auto p_ecc = gpu::plan_memory(devs_ecc, host, fp, req);
        assert_plan_conservation(p_ecc, devs_ecc, fp);
    }

    {
        const gpu::ModelFootprint dense = make_dense_footprint();
        const auto d_warm = make_dev(0, 24, 20, false, false, true);
        const auto d_cold = make_dev(0, 24, 20, false, false, false);
        gpu::PlanRequest dreq{};
        dreq.kv_format = kv::Format::k8v4;
        dreq.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
        dreq.kv_grow = true;
        const std::array<gpu::DeviceSnapshot, 1> w{d_warm};
        const std::array<gpu::DeviceSnapshot, 1> c{d_cold};
        const auto pw = gpu::plan_memory(w, host, dense, dreq);
        const auto pc = gpu::plan_memory(c, host, dense, dreq);
        SEPPIA_TEST_CHECK(pw.is_feasible && pc.is_feasible);
        SEPPIA_TEST_EQ(pw.cards[0].estimated_free_vram_bytes - pc.cards[0].estimated_free_vram_bytes,
                       gpu::k_cublas_prewarm_bytes);

        for (std::size_t reserve : {std::size_t{0}, 64 * k_mib, 2048 * k_mib}) {
            gpu::PlanRequest r = dreq;
            r.vram_reserve_bytes = reserve;
            const auto pr = gpu::plan_memory(w, host, dense, r);
            SEPPIA_TEST_CHECK(pr.is_feasible);
            SEPPIA_TEST_EQ(pr.cards[0].vram_floor_bytes, reserve);
        }
    }

    {
        auto d_uma = make_dev(0, 24, 24, false, true, true);
        const auto h_uma = make_host(24, 10, false);
        gpu::PlanRequest ureq{};
        ureq.kv_format = kv::Format::fp8;
        ureq.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
        ureq.kv_grow = true;
        ureq.reclaim_bytes = {{0, 2 * k_gib}};
        gpu::ModelFootprint ufp = make_moe_footprint(4, 16, 2, 16 * k_mib, 2 * k_gib, 512 * k_mib);
        ufp.aux_pinned_ram_bytes = 256 * k_mib;
        const std::array<gpu::DeviceSnapshot, 1> devs{d_uma};
        const auto pu = gpu::plan_memory(devs, h_uma, ufp, ureq);
        SEPPIA_TEST_CHECK(pu.is_feasible);
        SEPPIA_TEST_CHECK(!pu.is_embed_host);
        SEPPIA_TEST_EQ(pu.expert_ram_bytes, std::size_t{0});
        const std::size_t used_total = pu.cards[0].static_weights_bytes +
                                       pu.cards[0].expert_vram_bytes +
                                       pu.cards[0].kv_initial_mapped_bytes +
                                       pu.cards[0].scratch_and_graph_bytes +
                                       ufp.aux_pinned_ram_bytes;
        SEPPIA_TEST_CHECK(used_total <= 12 * k_gib - pu.cards[0].vram_floor_bytes);
    }

    {
        const gpu::ModelFootprint dense = make_dense_footprint();
        const auto dev = make_dev(0, 24, 20, false, false, true);
        const auto h128 = make_host(128, 110, false);
        gpu::PlanRequest r_auto{};
        r_auto.kv_format = kv::Format::k8v4;
        r_auto.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 32768};
        r_auto.kv_host_mode = tier::HostMode::auto_size;
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        const auto p_auto = gpu::plan_memory(devs, h128, dense, r_auto);
        SEPPIA_TEST_CHECK(p_auto.is_feasible);
        SEPPIA_TEST_CHECK(p_auto.host_kv_budget_bytes <= 32 * k_gib);
        SEPPIA_TEST_CHECK(p_auto.host_kv_budget_bytes > 0);

        gpu::PlanRequest r_fixed = r_auto;
        r_fixed.kv_host_mode = tier::HostMode::fixed_bytes;
        r_fixed.kv_host_budget_bytes = 100 * k_gib;
        const auto p_bad = gpu::plan_memory(devs, h128, dense, r_fixed);
        SEPPIA_TEST_CHECK(!p_bad.is_feasible);

        r_fixed.kv_host_budget_bytes = 4 * k_gib;
        const auto p_ok = gpu::plan_memory(devs, h128, dense, r_fixed);
        SEPPIA_TEST_CHECK(p_ok.is_feasible);
        SEPPIA_TEST_EQ(p_ok.host_kv_budget_bytes, 4 * k_gib);
    }

    {
        const auto dev = make_dev(0, 12, 11, false, false, true);
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        gpu::PlanRequest r_nogrow = req;
        r_nogrow.kv_grow = false;
        r_nogrow.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 65536};
        const auto p_ng = gpu::plan_memory(devs, host, fp, r_nogrow);
        assert_plan_conservation(p_ng, devs, fp);
        SEPPIA_TEST_EQ(p_ng.kv_initial_mapped_pages, p_ng.kv_reserved_pages);
        SEPPIA_TEST_CHECK(p_ng.fitted_ctx_tokens >= 16 && p_ng.fitted_ctx_tokens <= 65536);

        gpu::ModelFootprint tied = fp;
        tied.embed_bytes = 0;
        const auto p_tied = gpu::plan_memory(devs, host, tied, r_nogrow);
        assert_plan_conservation(p_tied, devs, tied);
    }

    {
        const auto dev = make_dev(0, 24, 20, false, false, true);
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        gpu::PlanRequest r_fb = req;
        r_fb.kv_format = kv::Format::k8v4;
        r_fb.is_kv_format_explicit = false;
        const auto p_fb = gpu::plan_memory(devs, host, fp, r_fb);
        SEPPIA_TEST_CHECK(p_fb.is_feasible);
        SEPPIA_TEST_CHECK(p_fb.resolved_kv_format == kv::Format::fp8);

        r_fb.is_kv_format_explicit = true;
        const auto p_rej = gpu::plan_memory(devs, host, fp, r_fb);
        SEPPIA_TEST_CHECK(!p_rej.is_feasible);
        SEPPIA_TEST_CHECK(!p_rej.reject_reason.empty());
    }

    {
        const auto dev = make_dev(0, 12, 11, false, false, true);
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        gpu::ModelFootprint aux_fp = fp;
        aux_fp.aux_mmap_bytes = 100 * k_gib;
        const auto p_mmap = gpu::plan_memory(devs, make_host(16, 12, false), aux_fp, req);
        assert_plan_conservation(p_mmap, devs, aux_fp);

        gpu::ModelFootprint vis_fp = make_moe_footprint(4, 16, 2, 16 * k_mib, 2 * k_gib, 128 * k_mib);
        vis_fp.vision_dynamic_peak_bytes = 12 * k_gib;
        gpu::PlanRequest r_vis = req;
        r_vis.vision_mode = gpu::VisionMode::dynamic;
        const auto p_vis_bad = gpu::plan_memory(devs, host, vis_fp, r_vis);
        SEPPIA_TEST_CHECK(!p_vis_bad.is_feasible);
        vis_fp.vision_dynamic_peak_bytes = 1 * k_gib;
        const auto p_vis_ok = gpu::plan_memory(devs, host, vis_fp, r_vis);
        SEPPIA_TEST_CHECK(p_vis_ok.is_feasible);
        SEPPIA_TEST_CHECK(p_vis_ok.vision_mode == gpu::VisionMode::dynamic);
    }

    {
        const gpu::KvFormatFootprint seal2{16, 64 * k_kib, 12 * k_mib};
        const gpu::KvFormatFootprint mla{1, 920, 0};
        SEPPIA_TEST_EQ(gpu::largest_context(11 * k_mib, seal2, 512000), 0);
        SEPPIA_TEST_CHECK(gpu::largest_context(16 * k_mib, seal2, 512000) > 0);
        SEPPIA_TEST_CHECK(gpu::largest_context(32 * k_mib, seal2, 512000) >=
                          gpu::largest_context(16 * k_mib, seal2, 512000));
        SEPPIA_TEST_EQ(gpu::largest_context(920 * 1000, mla, 512000), 1000);
    }

    {
        const auto host_big = make_host(64, 48, false);
        const gpu::ModelFootprint cliff_fp = make_moe_footprint(8, 32, 4, 8 * k_mib, 1 * k_gib, 128 * k_mib);
        gpu::PlanRequest r_cliff = req;
        r_cliff.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
        for (std::size_t free_mib = 2048; free_mib <= 5120; free_mib += 16) {
            gpu::DeviceSnapshot d = make_dev(0, 8, 8, false, false, true);
            d.cuda_free_bytes = free_mib * k_mib;
            const std::array<gpu::DeviceSnapshot, 1> devs{d};
            const auto p = gpu::plan_memory(devs, host_big, cliff_fp, r_cliff);
            if (p.is_feasible) assert_plan_conservation(p, devs, cliff_fp);
        }
    }
}

void test_recommended_max_slots_oracle() {
    const gpu::ModelFootprint dense = make_dense_footprint();
    const auto d24 = make_dev(0, 24, 20, false, false, true);
    const auto host = make_host(64, 48, false);
    const std::array<gpu::DeviceSnapshot, 1> devs{d24};
    gpu::PlanRequest req{};
    req.kv_format = kv::Format::k8v4;
    req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
    req.max_batch_slots = 32;
    const auto p_dense = gpu::plan_memory(devs, host, dense, req);
    SEPPIA_TEST_EQ(p_dense.recommended_max_slots, 32);

    const gpu::ModelFootprint moe_fp = make_moe_footprint(4, 256, 8, 16 * k_mib, 1 * k_gib, 128 * k_mib);
    gpu::PlanRequest mreq{};
    mreq.kv_format = kv::Format::fp8;
    mreq.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
    mreq.max_batch_slots = 64;
    mreq.max_decode_m = 1;
    std::vector<int> seen_b;
    for (std::size_t free_mib = 3072; free_mib <= 20480; free_mib += 256) {
        gpu::DeviceSnapshot d = make_dev(0, 24, 24, false, false, true);
        d.cuda_free_bytes = free_mib * k_mib;
        const std::array<gpu::DeviceSnapshot, 1> ds{d};
        const auto p = gpu::plan_memory(ds, host, moe_fp, mreq);
        if (!p.is_feasible) continue;
        const int want = oracle_recommended_max_slots(moe_fp, p, 64);
        SEPPIA_TEST_EQ(p.recommended_max_slots, want);
        if (std::find(seen_b.begin(), seen_b.end(), want) == seen_b.end()) {
            seen_b.push_back(want);
        }
    }
    SEPPIA_TEST_CHECK(seen_b.size() >= 5);
}

void write_synthetic_qwen4_gguf(const std::filesystem::path& path) {
    test::GgufWriter w;
    w.header(5, 27);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.embedding_length", 2048);
    w.kv_u32("qwen4exp.block_count", 40);
    w.kv_u32("qwen4exp.attention.head_count", 16);
    w.kv_u32("qwen4exp.attention.head_count_kv", 2);
    w.kv_u32("qwen4exp.attention.key_length", 256);
    w.kv_u32("qwen4exp.expert_feed_forward_length", 512);
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length", 512);
    w.kv_u32("qwen4exp.expert_count", 256);
    w.kv_u32("qwen4exp.expert_used_count", 8);
    w.kv_u32("qwen4exp.vocab_size", 248320);
    w.kv_u32("qwen4exp.rope.dimension_count", 64);
    w.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32("qwen4exp.full_attention_interval", 4);
    w.kv_u32("qwen4exp.hyper_connection.count", 4);
    w.kv_u32("qwen4exp.hyper_connection.low_rank", 256);
    w.kv_u32("qwen4exp.ssm.group_count", 16);
    w.kv_u32("qwen4exp.ssm.time_step_rank", 32);
    w.kv_u32("qwen4exp.ssm.state_size", 128);
    w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
    w.kv_u32("qwen4exp.attention.indexer.head_count", 4);
    w.kv_u32("qwen4exp.attention.indexer.key_length", 128);
    w.kv_u32("qwen4exp.attention.indexer.top_k", 2048);
    const std::array<uint32_t, 4> cr{0, 0, 0, 4};
    w.kv_u32_array("qwen4exp.attention.compress_ratios", cr);
    const std::array<uint32_t, 1> ple_l{1};
    w.kv_u32_array("qwen4exp.ple.layers", ple_l);
    w.kv_u32("qwen4exp.embedding_length_per_layer_input", 128);

    uint64_t off = 0;
    auto add_tensor = [&](const char* name, std::initializer_list<uint64_t> dims,
                          uint64_t byte_len) {
        w.str(name);
        w.pod<uint32_t>(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) w.pod<uint64_t>(d);
        w.pod<uint32_t>(30u);
        w.pod<uint64_t>(off);
        off += ((byte_len + 31u) / 32u) * 32u;
    };
    add_tensor("token_embd.weight", {32, 64}, 32ULL * 64 * 2);
    add_tensor("output.weight", {32, 64}, 32ULL * 64 * 2);
    add_tensor("blk.0.attn_q.weight", {64, 64}, 64ULL * 64 * 2);
    add_tensor("blk.0.ffn_gate_exps.weight", {32, 16, 4}, 32ULL * 16 * 4 * 2);
    add_tensor("blk.2.ffn_gate_exps.weight", {32, 16, 4}, 32ULL * 16 * 4 * 2);

    w.pad_to(32);
    std::vector<std::byte> zeros(static_cast<std::size_t>(off), std::byte{0});
    w.raw(zeros.data(), zeros.size());
    w.write_to(path);
}

void test_probe_footprint_and_cli_plan() {
    test::TempDir tmp("seppia_r4_plan");
    const auto q4_gguf = tmp.child("qwen4_meta.gguf");
    write_synthetic_qwen4_gguf(q4_gguf);

    const models::DetectedModel det_q4 = models::detect_model(q4_gguf);
    models::FootprintProbeInput in_q4{};
    in_q4.model_path = q4_gguf;
    in_q4.profile = gpu::pick(make_dev(0, 24, 22).facts, gpu::Preset::auto_pick, {}, det_q4.config);
    const gpu::ModelFootprint fp_q4 = models::probe_footprint(det_q4, in_q4);
    SEPPIA_TEST_EQ(fp_q4.moe_layers.size(), std::size_t{2});
    SEPPIA_TEST_EQ(fp_q4.moe_layers[0].layer, 0);
    SEPPIA_TEST_EQ(fp_q4.moe_layers[1].layer, 2);
    SEPPIA_TEST_CHECK(fp_q4.embed_bytes > 0 && fp_q4.lm_head_bytes > 0);
    SEPPIA_TEST_CHECK(fp_q4.default_kv_format == kv::Format::int8);
    SEPPIA_TEST_CHECK(fp_q4.prefer_default_kv_format);
    for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
                           kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const auto& kv_fp = fp_q4.kv_by_format[static_cast<std::size_t>(fmt)];
        SEPPIA_TEST_EQ(kv_fp.page_tokens, 16);
        SEPPIA_TEST_CHECK(kv_fp.bytes_per_page > 0);
    }
    const std::size_t fp8_b = fp_q4.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)].bytes_per_page;
    const std::size_t i8_b = fp_q4.kv_by_format[static_cast<std::size_t>(kv::Format::int8)].bytes_per_page;
    SEPPIA_TEST_EQ(i8_b - fp8_b, static_cast<std::size_t>(det_q4.config.effective_full_visits()) * 16 *
                                     det_q4.config.kv_heads * (32 - 8));
    SEPPIA_TEST_EQ(fp8_b, static_cast<std::size_t>(det_q4.config.effective_full_visits()) *
                              (16 * det_q4.config.kv_heads * (det_q4.config.head_dim * 2 + 8) + 4 * 128));
    for (kv::Format fmt : {kv::Format::k8v4, kv::Format::int4, kv::Format::fp4, kv::Format::tq4,
                           kv::Format::tq3}) {
        SEPPIA_TEST_EQ(fp_q4.kv_by_format[static_cast<std::size_t>(fmt)].bytes_per_page,
                       std::size_t{0});
        SEPPIA_TEST_CHECK(fp_q4.kv_fallback[static_cast<std::size_t>(fmt)] == kv::Format::int8);
    }
    SEPPIA_TEST_CHECK(fp_q4.static_dense_bytes > 0);

    {
        const std::array<gpu::DeviceSnapshot, 1> dev3090{make_dev(0, 24, 22, false, false, false)};
        const std::array<gpu::DeviceSnapshot, 1> dev4090{make_dev(0, 24, 22, false, false, true)};
        const std::array<gpu::DeviceSnapshot, 1> dev5090{make_dev(0, 32, 30, false, false, true)};
        const gpu::HostSnapshot host = make_host(64, 48);
        for (const auto& devs : {dev3090, dev4090, dev5090}) {
            for (kv::Format auto_req : {kv::Format::k8v4, kv::Format::fp8, kv::Format::int8}) {
                gpu::PlanRequest r{};
                r.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
                r.kv_format = auto_req;
                r.is_kv_format_explicit = false;
                const auto p = gpu::plan_memory(devs, host, fp_q4, r);
                SEPPIA_TEST_CHECK(p.is_feasible);
                SEPPIA_TEST_CHECK(p.resolved_kv_format == kv::Format::int8);
            }
        }
        for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                               kv::Format::seal4, kv::Format::seal42, kv::Format::seal3,
                               kv::Format::seal2}) {
            gpu::PlanRequest r{};
            r.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
            r.kv_format = fmt;
            r.is_kv_format_explicit = true;
            const auto p = gpu::plan_memory(dev4090, host, fp_q4, r);
            SEPPIA_TEST_CHECK(p.is_feasible);
            SEPPIA_TEST_CHECK(p.resolved_kv_format == fmt);
        }
        for (kv::Format fmt : {kv::Format::k8v4, kv::Format::int4, kv::Format::fp4,
                               kv::Format::tq4, kv::Format::tq3}) {
            gpu::PlanRequest r{};
            r.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
            r.kv_format = fmt;
            r.is_kv_format_explicit = true;
            const auto p = gpu::plan_memory(dev4090, host, fp_q4, r);
            SEPPIA_TEST_CHECK(!p.is_feasible);
            SEPPIA_TEST_CHECK(p.reject_reason.find("unsupported") != std::string::npos);
        }
    }

    const auto ink_dir = tmp.child("inkling_meta");
    test::write_text_file(
        ink_dir / "config.json",
        R"({"model_type":"gemma4","hidden_size":1536,"num_hidden_layers":12,"num_attention_heads":8,
            "num_key_value_heads":2,"head_dim":256,"intermediate_size":6144,"vocab_size":262144})");
    const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
    const safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16, {16, 16},
                                      dummy_embed};
    safetensors::write_file(ink_dir / "model.safetensors", std::span(&wt, 1));
    const models::DetectedModel det_ink = models::detect_model(ink_dir);
    models::FootprintProbeInput in_ink{};
    in_ink.model_path = ink_dir;
    in_ink.profile = gpu::pick(make_dev(0, 24, 22).facts, gpu::Preset::auto_pick, {}, det_ink.config);
    const gpu::ModelFootprint fp_ink = models::probe_footprint(det_ink, in_ink);
    SEPPIA_TEST_CHECK(fp_ink.moe_layers.empty());
    SEPPIA_TEST_CHECK(fp_ink.kv_by_format[static_cast<std::size_t>(kv::Format::k8v4)].bytes_per_page > 0);
    SEPPIA_TEST_CHECK(
        models::probe_standard_footprint(ink_dir, det_ink.config, in_ink.profile, {}, std::nullopt,
                                         std::nullopt)
            .kv_by_format[static_cast<std::size_t>(kv::Format::fp8)]
            .bytes_per_page > 0);

    const std::string q4_str = q4_gguf.string();
    {
        std::ostringstream out;
        std::ostringstream err;
        std::vector<std::string> storage{"seppia", q4_str, "--json"};
        std::vector<char*> argv;
        for (auto& s : storage) argv.push_back(s.data());
        const int rc = cli::run_plan(
            static_cast<int>(argv.size()), argv.data(),
            [](const Options&) {
                return cli::PlanHardware{{make_dev(0, 24, 22)}, make_host(64, 48)};
            },
            out, err);
        SEPPIA_TEST_EQ(rc, 0);
        const auto j = nlohmann::json::parse(out.str());
        SEPPIA_TEST_CHECK(j.at("is_feasible").get<bool>());
        SEPPIA_TEST_CHECK(j.at("cards").size() == 1);
        SEPPIA_TEST_CHECK(j.at("recommended_max_slots").get<int>() >= 1);
    }
    {
        std::ostringstream out;
        std::ostringstream err;
        std::vector<std::string> storage{"seppia", q4_str, "--json"};
        std::vector<char*> argv;
        for (auto& s : storage) argv.push_back(s.data());
        const int rc = cli::run_plan(
            static_cast<int>(argv.size()), argv.data(),
            [](const Options&) {
                gpu::DeviceSnapshot tiny = make_dev(0, 1, 1);
                tiny.cuda_free_bytes = 64 * k_mib;
                tiny.total_vram_bytes = 128 * k_mib;
                return cli::PlanHardware{{tiny}, make_host(4, 2)};
            },
            out, err);
        SEPPIA_TEST_EQ(rc, 2);
        const auto j = nlohmann::json::parse(out.str());
        SEPPIA_TEST_CHECK(!j.at("is_feasible").get<bool>());
        SEPPIA_TEST_CHECK(!j.at("reject_reason").get<std::string>().empty());
    }
}

void test_dense_fp8_repack_planning() {
    gpu::ModelFootprint fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);
    fp.has_lowbit_gguf_dense = true;
    fp.has_gguf_quant_dense = true;
    fp.dense_fp8_repack_delta_bytes = 400 * k_mib;

    const auto host = make_host(64, 48, false);
    gpu::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 65536};
    req.kv_grow = true;
    req.max_decode_m = 4;
    req.max_batch_slots = 8;

    const auto dev5090 = make_dev(0, 32, 31, false, false, true);
    const std::array<gpu::DeviceSnapshot, 1> d32{dev5090};

    const auto plan_auto_32 = gpu::plan_memory(d32, host, fp, req);
    assert_plan_conservation(plan_auto_32, d32, fp);
    SEPPIA_TEST_CHECK(plan_auto_32.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_auto_32.dense_fp8_repack_bytes, gpu::k_dense_fp8_repack_reserve_bytes);

    gpu::PlanRequest req_native = req;
    req_native.dense_repack = gpu::DenseRepackMode::native;
    const auto plan_native_32 = gpu::plan_memory(d32, host, fp, req_native);
    assert_plan_conservation(plan_native_32, d32, fp);
    SEPPIA_TEST_CHECK(!plan_native_32.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_native_32.dense_fp8_repack_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(plan_auto_32.cards[0].static_weights_bytes -
                       plan_native_32.cards[0].static_weights_bytes,
                   gpu::k_dense_fp8_repack_reserve_bytes);

    const auto dev4090 = make_dev(0, 24, 23, false, false, true);
    const std::array<gpu::DeviceSnapshot, 1> d24{dev4090};
    const auto plan_auto_24 = gpu::plan_memory(d24, host, fp, req);
    assert_plan_conservation(plan_auto_24, d24, fp);
    SEPPIA_TEST_CHECK(!plan_auto_24.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_auto_24.dense_fp8_repack_bytes, std::size_t{0});

    gpu::PlanRequest req_fp8 = req;
    req_fp8.dense_repack = gpu::DenseRepackMode::fp8;
    const auto plan_fp8_24 = gpu::plan_memory(d24, host, fp, req_fp8);
    assert_plan_conservation(plan_fp8_24, d24, fp);
    SEPPIA_TEST_CHECK(plan_fp8_24.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_fp8_24.dense_fp8_repack_bytes, gpu::k_dense_fp8_repack_reserve_bytes);

    auto dev3090_big = make_dev(0, 32, 31, false, false, true);
    dev3090_big.facts.cc_major = 8;
    dev3090_big.facts.cc_minor = 6;
    dev3090_big.facts.has_fp8 = false;
    const std::array<gpu::DeviceSnapshot, 1> d_nofp8{dev3090_big};
    const auto plan_nofp8_auto = gpu::plan_memory(d_nofp8, host, fp, req);
    assert_plan_conservation(plan_nofp8_auto, d_nofp8, fp);
    SEPPIA_TEST_CHECK(!plan_nofp8_auto.dense_fp8_repack);
    const auto plan_nofp8_force = gpu::plan_memory(d_nofp8, host, fp, req_fp8);
    SEPPIA_TEST_CHECK(!plan_nofp8_force.is_feasible);

    const std::size_t tight_free =
        plan_native_32.cards[0].static_weights_bytes + plan_native_32.cards[0].expert_vram_bytes +
        plan_native_32.cards[0].kv_initial_mapped_bytes +
        plan_native_32.cards[0].scratch_and_graph_bytes + plan_native_32.cards[0].vram_floor_bytes +
        128 * k_mib;
    auto dev_tight = dev5090;
    dev_tight.cuda_free_bytes = tight_free;
    const std::array<gpu::DeviceSnapshot, 1> d_tight{dev_tight};
    const auto plan_tight = gpu::plan_memory(d_tight, host, fp, req);
    assert_plan_conservation(plan_tight, d_tight, fp);
    SEPPIA_TEST_CHECK(!plan_tight.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_tight.expert_ram_bytes, std::size_t{0});

    const auto j = nlohmann::json::parse(gpu::format_plan(plan_auto_32, true));
    SEPPIA_TEST_CHECK(j.at("dense_fp8_repack").get<bool>());
    SEPPIA_TEST_EQ(j.at("dense_fp8_repack_bytes").get<std::size_t>(),
                   gpu::k_dense_fp8_repack_reserve_bytes);
}

void test_vram_budget_floor_and_hardware_tier_sweep() {
    SEPPIA_TEST_EQ(vram::budget_floor_bytes(20 * k_gib, 0), std::size_t{0});
    SEPPIA_TEST_EQ(vram::budget_floor_bytes(13500 * k_mib, 11 * k_gib),
                   vram::sat_sub(13500 * k_mib, 11 * k_gib - vram::k_ctx_overhead_bytes));
    SEPPIA_TEST_EQ(vram::budget_floor_bytes(8 * k_gib, 11 * k_gib), std::size_t{0});
    SEPPIA_TEST_EQ(vram::budget_floor_bytes(10 * k_gib, 200 * k_mib), 10 * k_gib);
    SEPPIA_TEST_EQ(vram::effective_floor_bytes(550 * k_mib, 13500 * k_mib, 11 * k_gib),
                   vram::budget_floor_bytes(13500 * k_mib, 11 * k_gib));
    SEPPIA_TEST_EQ(vram::effective_floor_bytes(4 * k_gib, 13500 * k_mib, 11 * k_gib), 4 * k_gib);
    SEPPIA_TEST_EQ(vram::usable_above_floor(5 * k_gib, 4 * k_gib, true, 3 * k_gib), 1 * k_gib);
    SEPPIA_TEST_EQ(vram::usable_above_floor(5 * k_gib, 5 * k_gib, false, 128 * k_mib),
                   5 * k_gib - vram::safety_bytes(5 * k_gib));
    SEPPIA_TEST_EQ(vram::usable_above_floor(2 * k_gib, 2 * k_gib, false, 3 * k_gib),
                   std::size_t{0});

    const gpu::ModelFootprint fp = make_moe_footprint(40, 256, 8, 2 * k_mib, 3 * k_gib, 512 * k_mib);
    const auto host = make_host(64, 48, false);
    struct TierCase {
        std::size_t total_gib;
        std::size_t free_mib;
        std::size_t budget_gib;
    };
    const std::array<TierCase, 10> cases{{
        {16, 15 * 1024, 0},
        {16, 15 * 1024, 11},
        {24, 13824, 11},
        {24, 23 * 1024, 11},
        {24, 23 * 1024, 16},
        {24, 23 * 1024, 0},
        {32, 31 * 1024, 16},
        {32, 31 * 1024, 24},
        {96, 94 * 1024, 32},
        {96, 94 * 1024, 0},
    }};
    for (const TierCase& tc : cases) {
        gpu::DeviceSnapshot dev = make_dev(0, tc.total_gib, tc.total_gib, false, false, true);
        dev.cuda_free_bytes = tc.free_mib * k_mib;
        dev.nvml_free_bytes = tc.free_mib * k_mib;
        const std::array<gpu::DeviceSnapshot, 1> devs{dev};
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
        req.max_batch_slots = 4;
        req.max_decode_m = 8;
        req.kv_grow = true;
        if (tc.budget_gib > 0) req.vram_budget_bytes = tc.budget_gib * k_gib;

        const auto plan = gpu::plan_memory(devs, host, fp, req);
        assert_plan_conservation(plan, devs, fp);
        if (tc.budget_gib > 0) {
            const std::size_t budget = tc.budget_gib * k_gib;
            const std::size_t expected_budget_floor =
                vram::budget_floor_bytes(dev.cuda_free_bytes, budget);
            SEPPIA_TEST_CHECK(plan.cards[0].vram_floor_bytes >= expected_budget_floor);
            const std::size_t max_post_load_alloc =
                vram::sat_sub(dev.cuda_free_bytes, plan.cards[0].vram_floor_bytes);
            SEPPIA_TEST_CHECK(vram::sat_add(max_post_load_alloc, vram::k_ctx_overhead_bytes) <=
                              budget);
        }
    }
}

void test_zero_silent_kv_downgrade_contract() {
    test::TempDir tmp("seppia_kv_contract");
    const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
    const safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16, {16, 16},
                                      dummy_embed};
    safetensors::write_file(tmp.child("model.safetensors"), std::span(&wt, 1));

    const std::array<gpu::DeviceSnapshot, 1> devs{make_dev(0, 96, 94)};
    const gpu::HostSnapshot host = make_host(128, 96);

    auto make_fp = [&](models::ArchFamily family_id, const ModelConfig& cfg) {
        models::DetectedModel det{};
        det.family = family_id;
        det.config = cfg;
        models::FootprintProbeInput in{};
        in.model_path = tmp.path();
        in.config = cfg;
        in.profile = gpu::pick(make_dev(0, 96, 94).facts, gpu::Preset::auto_pick, {}, cfg);
        return models::probe_footprint(det, in);
    };

    const auto check_family = [&](models::ArchFamily fam, const ModelConfig& cfg,
                                  const std::vector<kv::Format>& expected_supported,
                                  bool expected_nvme_experts) {
        const gpu::ModelFootprint fp = make_fp(fam, cfg);
        SEPPIA_TEST_EQ(fp.supports_nvme_experts, expected_nvme_experts);
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            const auto fmt = static_cast<kv::Format>(i);
            const bool want_ok = std::find(expected_supported.begin(), expected_supported.end(),
                                           fmt) != expected_supported.end();
            const bool has_fp = fp.kv_by_format[i].bytes_per_page > 0;
            SEPPIA_TEST_EQ(has_fp, want_ok);

            gpu::PlanRequest req{};
            req.kv_format = fmt;
            req.is_kv_format_explicit = true;
            req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
            req.max_batch_slots = 4;
            req.max_decode_m = 8;
            const auto plan = gpu::plan_memory(devs, host, fp, req);
            if (want_ok) {
                SEPPIA_TEST_CHECK(plan.is_feasible);
                SEPPIA_TEST_CHECK(plan.resolved_kv_format == fmt);
            } else {
                SEPPIA_TEST_CHECK(!plan.is_feasible);
                SEPPIA_TEST_CHECK(plan.reject_reason.find("unsupported") != std::string::npos);
            }
        }
    };

    check_family(models::ArchFamily::qwen4, ModelConfig::qwen4_35b_a3b(),
                 {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
                  kv::Format::seal42, kv::Format::seal3, kv::Format::seal2},
                 false);

    ModelConfig ds_cfg{};
    ds_cfg.hidden = 4096;
    ds_cfg.num_layers = 8;
    ds_cfg.q_heads = 32;
    ds_cfg.kv_heads = 32;
    ds_cfg.head_dim = 128;
    ds_cfg.vocab_size = 65536;
    check_family(models::ArchFamily::deepseek, ds_cfg, {kv::Format::bf16, kv::Format::fp8}, true);

    ModelConfig ink_cfg{};
    ink_cfg.hidden = 1536;
    ink_cfg.num_layers = 12;
    ink_cfg.q_heads = 8;
    ink_cfg.kv_heads = 2;
    ink_cfg.head_dim = 256;
    ink_cfg.vocab_size = 65536;
    check_family(models::ArchFamily::inkling2, ink_cfg,
                 {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::k8v4,
                  kv::Format::int4, kv::Format::fp4, kv::Format::tq4, kv::Format::tq3,
                  kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2},
                 false);

    gpu::Facts sm86{};
    sm86.cc_major = 8;
    sm86.cc_minor = 6;
    sm86.sms = 82;
    sm86.vram_bytes = std::size_t{24} << 30;
    sm86.l2_bytes = std::size_t{6} << 20;
    sm86.has_fp8 = false;
    for (gpu::Preset preset : {gpu::Preset::auto_pick, gpu::Preset::rtx_3090, gpu::Preset::none}) {
        const gpu::Profile p = gpu::pick(sm86, preset, {}, ModelConfig::qwen4_35b_a3b());
        SEPPIA_TEST_CHECK(p.precision.kv != kv::Format::fp8);
        SEPPIA_TEST_CHECK(p.precision.dense != weights::DenseFormat::fp8);
    }
}

void test_moe_host_budget_matrix() {
    const gpu::ModelFootprint fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);
    gpu::ModelFootprint fp_nvme = fp;
    fp_nvme.supports_nvme_experts = true;

    const std::array<gpu::DeviceSnapshot, 1> devs{make_dev(0, 24, 23, false, false, true)};
    const gpu::HostSnapshot host = make_host(64, 48, false);
    const std::size_t over_pin_cap = 50 * k_gib;

    gpu::PlanRequest base_req{};
    base_req.kv_format = kv::Format::fp8;
    base_req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
    base_req.kv_grow = true;
    base_req.max_decode_m = 4;
    base_req.max_batch_slots = 4;

    for (std::size_t vram_gib : {std::size_t{12}, std::size_t{16}, std::size_t{24}}) {
        gpu::PlanRequest auto_req = base_req;
        auto_req.vram_budget_bytes = vram_gib * k_gib;
        const auto p_auto = gpu::plan_memory(devs, host, fp, auto_req);
        assert_plan_conservation(p_auto, devs, fp);

        for (std::size_t moe_budget : {std::size_t{0}, 4 * k_gib, 8 * k_gib, over_pin_cap}) {
            gpu::PlanRequest r = auto_req;
            r.moe_host_bytes = moe_budget;
            const auto p = gpu::plan_memory(devs, host, fp, r);

            if (moe_budget == over_pin_cap) {
                SEPPIA_TEST_CHECK(!p.is_feasible);
                SEPPIA_TEST_CHECK(p.reject_reason.find("--moe-host-budget") != std::string::npos);
                SEPPIA_TEST_CHECK(p.reject_reason.find("--moe-host-mb") == std::string::npos);
                continue;
            }

            if (vram_gib == 24) {
                assert_plan_conservation(p, devs, fp);
                SEPPIA_TEST_EQ(p.expert_ram_bytes, std::size_t{0});
                SEPPIA_TEST_CHECK(!p.is_embed_host);
                for (const auto& lp : p.expert_layers) {
                    SEPPIA_TEST_EQ(lp.primary_vram_slots, 256);
                    SEPPIA_TEST_EQ(lp.ram_slots, 0);
                    SEPPIA_TEST_EQ(lp.nvme_slots, 0);
                }
            } else if (vram_gib == 16 && moe_budget == 8 * k_gib) {
                assert_plan_conservation(p, devs, fp);
                SEPPIA_TEST_CHECK(p.expert_ram_bytes > 0 && p.expert_ram_bytes <= moe_budget);
                int packed_res = 0;
                for (const auto& lp : p.expert_layers) {
                    if (lp.primary_vram_slots == 256) ++packed_res;
                }
                SEPPIA_TEST_CHECK(packed_res >= 20);
            } else {
                SEPPIA_TEST_CHECK(!p.is_feasible);
                SEPPIA_TEST_CHECK(p.reject_reason.find("--moe-host-budget") != std::string::npos);

                const auto p_nvme = gpu::plan_memory(devs, host, fp_nvme, r);
                assert_plan_conservation(p_nvme, devs, fp_nvme);
                SEPPIA_TEST_CHECK(p_nvme.expert_ram_bytes <= moe_budget);
                SEPPIA_TEST_EQ(p_nvme.cards[0].expert_slots_total,
                               p_auto.cards[0].expert_slots_total);
                for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
                    SEPPIA_TEST_EQ(p_nvme.expert_layers[i].primary_vram_slots,
                                   p_auto.expert_layers[i].primary_vram_slots);
                }
                if (moe_budget == 0) {
                    SEPPIA_TEST_EQ(p_nvme.expert_ram_bytes, std::size_t{0});
                }
            }
        }
    }

    const gpu::ModelFootprint small_moe = make_moe_footprint(12, 256, 8, 1600 * k_kib);
    gpu::PlanRequest fit_req = base_req;
    fit_req.vram_budget_bytes = 6 * k_gib;
    fit_req.max_decode_m = 1;
    fit_req.moe_host_bytes = 8 * k_gib;
    const auto p_fit = gpu::plan_memory(devs, host, small_moe, fit_req);
    assert_plan_conservation(p_fit, devs, small_moe);
    SEPPIA_TEST_CHECK(p_fit.expert_ram_bytes > 0 && p_fit.expert_ram_bytes <= 8 * k_gib);
    for (const auto& lp : p_fit.expert_layers) {
        SEPPIA_TEST_EQ(lp.nvme_slots, 0);
    }
}

void test_low_host_ram_fail_closed() {
    const gpu::ModelFootprint fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);
    const std::array<gpu::DeviceSnapshot, 1> devs{make_dev(0, 12, 11, false, false, true)};

    gpu::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
    req.kv_grow = true;
    req.max_decode_m = 4;

    for (std::size_t ram_gib : {std::size_t{8}, std::size_t{12}}) {
        const gpu::HostSnapshot host = make_host(ram_gib, ram_gib - 2, false);
        const auto plan = gpu::plan_memory(devs, host, fp, req);
        SEPPIA_TEST_CHECK(!plan.is_feasible);
        SEPPIA_TEST_CHECK(plan.reject_reason.find("SEPPIA_HOST_PIN_LIMIT_MB") != std::string::npos);
        SEPPIA_TEST_CHECK(plan.reject_reason.find("deficit") != std::string::npos);
    }
    for (std::size_t ram_gib : {std::size_t{16}, std::size_t{20}}) {
        const gpu::HostSnapshot host = make_host(ram_gib, ram_gib - 2, false);
        const auto plan = gpu::plan_memory(devs, host, fp, req);
        assert_plan_conservation(plan, devs, fp);
        int res_layers = 0;
        for (const auto& lp : plan.expert_layers) {
            if (lp.primary_vram_slots == 256) ++res_layers;
        }
        SEPPIA_TEST_CHECK(res_layers > 0);
    }

    gpu::ModelFootprint fp_nvme = fp;
    fp_nvme.supports_nvme_experts = true;
    const auto ok_nvme = gpu::plan_memory(devs, make_host(16, 14, false), fp_nvme, req);
    assert_plan_conservation(ok_nvme, devs, fp_nvme);
    int nvme_total = 0;
    for (const auto& lp : ok_nvme.expert_layers) nvme_total += lp.nvme_slots;
    SEPPIA_TEST_CHECK(nvme_total > 0);
}

void test_extreme_low_vram_decode_m() {
    const gpu::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1600 * k_kib, 1400 * k_mib, 500 * k_mib);
    const std::array<gpu::DeviceSnapshot, 1> devs{make_dev(0, 24, 23, false, false, true)};
    const gpu::HostSnapshot host = make_host(64, 48, false);

    auto make_req = [](std::size_t vram_gib, int decode_m) {
        gpu::PlanRequest r{};
        r.kv_format = kv::Format::fp8;
        r.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
        r.kv_grow = true;
        r.max_decode_m = decode_m;
        r.vram_budget_bytes = vram_gib * k_gib;
        return r;
    };

    const auto p4_m8 = gpu::plan_memory(devs, host, fp, make_req(4, 8));
    SEPPIA_TEST_CHECK(!p4_m8.is_feasible);
    SEPPIA_TEST_CHECK(p4_m8.reject_reason.find("minimum live slots") != std::string::npos);

    const auto p4_m1 = gpu::plan_memory(devs, host, fp, make_req(4, 1));
    assert_plan_conservation(p4_m1, devs, fp);
    SEPPIA_TEST_EQ(p4_m1.expert_layers[0].fetch_scratch_slots, 0);

    const auto p6_m8 = gpu::plan_memory(devs, host, fp, make_req(6, 8));
    SEPPIA_TEST_CHECK(!p6_m8.is_feasible);
    SEPPIA_TEST_CHECK(p6_m8.reject_reason.find("minimum live slots") != std::string::npos);

    const auto p6_m1 = gpu::plan_memory(devs, host, fp, make_req(6, 1));
    assert_plan_conservation(p6_m1, devs, fp);
    SEPPIA_TEST_CHECK(p6_m1.cards[0].expert_slots_total > p4_m1.cards[0].expert_slots_total);

    const auto p8_m8 = gpu::plan_memory(devs, host, fp, make_req(8, 8));
    const auto p8_m1 = gpu::plan_memory(devs, host, fp, make_req(8, 1));
    assert_plan_conservation(p8_m8, devs, fp);
    assert_plan_conservation(p8_m1, devs, fp);
    SEPPIA_TEST_EQ(p8_m8.expert_layers[0].fetch_scratch_slots, 0);
    SEPPIA_TEST_EQ(p8_m1.expert_layers[0].fetch_scratch_slots, 0);
    SEPPIA_TEST_CHECK(p8_m8.expert_layers[0].primary_vram_slots >= 64);
    SEPPIA_TEST_CHECK(p8_m1.kv_elastic_reclaimable_bytes > p8_m8.kv_elastic_reclaimable_bytes);
}

void test_ple_io_modes_planning() {
    gpu::ModelFootprint fp = make_dense_footprint();
    fp.aux_mmap_bytes = 6 * k_gib;
    const std::array<gpu::DeviceSnapshot, 1> devs{make_dev(0, 24, 22, false, false, true)};
    const gpu::HostSnapshot host_big = make_host(64, 48, false);
    const gpu::HostSnapshot host_tight = make_host(8, 6, false);

    gpu::PlanRequest req{};
    req.kv_format = kv::Format::k8v4;
    req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};

    {
        gpu::PlanRequest r = req;
        r.ple_io = PleIoPreference::ram;
        const auto p_ok = gpu::plan_memory(devs, host_big, fp, r);
        assert_plan_conservation(p_ok, devs, fp);
        SEPPIA_TEST_CHECK(p_ok.resolved_ple_io == PleIoPreference::ram);
        SEPPIA_TEST_EQ(p_ok.ple_host_ram_bytes, 6 * k_gib);
        const auto j = nlohmann::json::parse(gpu::format_plan(p_ok, true));
        SEPPIA_TEST_EQ(j.at("resolved_ple_io").get<std::string>(), std::string("ram"));
        SEPPIA_TEST_EQ(j.at("ple_host_ram_bytes").get<std::size_t>(), 6 * k_gib);
        SEPPIA_TEST_CHECK(gpu::format_plan(p_ok, false).find("ple=6.00 GiB (ram)") !=
                          std::string::npos);

        const auto p_bad = gpu::plan_memory(devs, host_tight, fp, r);
        SEPPIA_TEST_CHECK(!p_bad.is_feasible);
        SEPPIA_TEST_CHECK(p_bad.reject_reason.find("--ple-io ram") != std::string::npos);
    }

    {
        gpu::PlanRequest r = req;
        r.ple_io = PleIoPreference::mmap;
        const auto p_mmap = gpu::plan_memory(devs, host_tight, fp, r);
        assert_plan_conservation(p_mmap, devs, fp);
        SEPPIA_TEST_CHECK(p_mmap.resolved_ple_io == PleIoPreference::mmap);
        SEPPIA_TEST_EQ(p_mmap.ple_host_ram_bytes, std::size_t{0});
    }

    {
        gpu::PlanRequest r = req;
        r.ple_io = PleIoPreference::direct;
        r.ple_cache_bytes = 256 * k_mib;
        const auto p_dir = gpu::plan_memory(devs, host_tight, fp, r);
        assert_plan_conservation(p_dir, devs, fp);
        SEPPIA_TEST_CHECK(p_dir.resolved_ple_io == PleIoPreference::direct);
        SEPPIA_TEST_EQ(p_dir.ple_host_ram_bytes, 256 * k_mib);
        const auto j = nlohmann::json::parse(gpu::format_plan(p_dir, true));
        SEPPIA_TEST_EQ(j.at("resolved_ple_io").get<std::string>(), std::string("direct"));
        SEPPIA_TEST_EQ(j.at("ple_host_ram_bytes").get<std::size_t>(), 256 * k_mib);

        r.ple_cache_bytes = std::size_t{0};
        const auto p_dir_off = gpu::plan_memory(devs, host_tight, fp, r);
        assert_plan_conservation(p_dir_off, devs, fp);
        SEPPIA_TEST_EQ(p_dir_off.ple_host_ram_bytes, std::size_t{0});
    }

    {
        gpu::PlanRequest r = req;
        r.ple_io = PleIoPreference::auto_pick;
        const auto p_auto_big = gpu::plan_memory(devs, host_big, fp, r);
        assert_plan_conservation(p_auto_big, devs, fp);
        SEPPIA_TEST_CHECK(p_auto_big.resolved_ple_io == PleIoPreference::ram);
        SEPPIA_TEST_EQ(p_auto_big.ple_host_ram_bytes, 6 * k_gib);

        const auto p_auto_tight = gpu::plan_memory(devs, host_tight, fp, r);
        assert_plan_conservation(p_auto_tight, devs, fp);
        SEPPIA_TEST_CHECK(p_auto_tight.resolved_ple_io == PleIoPreference::mmap);
        SEPPIA_TEST_EQ(p_auto_tight.ple_host_ram_bytes, std::size_t{0});
    }
}

void test_external_drafter_path_probing() {
    test::TempDir tmp("seppia_ext_drafter_plan");
    const auto q4_gguf = tmp.child("qwen4_meta.gguf");
    write_synthetic_qwen4_gguf(q4_gguf);

    const auto dflash_dir = tmp.child("dflash2");
    test::write_text_file(
        dflash_dir / "config.json",
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":512,
            "num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,
            "vocab_size":1024,"dflash_config":{"block_size":8,"mask_token_id":1,
            "selector_rank":16,"selector_top_k":16,"target_layer_ids":[0]}})");
    const std::vector<std::byte> draft_blob(1024 * 1024 * 2, std::byte{0});
    const safetensors::WriteTensor dt{"layers.0.mlp.weight", weights::Storage::bf16, {1024, 1024},
                                      draft_blob};
    safetensors::write_file(dflash_dir / "model.safetensors", std::span(&dt, 1));

    const models::DetectedModel det = models::detect_model(q4_gguf);
    models::FootprintProbeInput in{};
    in.model_path = q4_gguf;
    in.drafter_path = dflash_dir;
    in.profile = gpu::pick(make_dev(0, 24, 22).facts, gpu::Preset::auto_pick, {}, det.config);

    in.has_drafter = true;
    const gpu::ModelFootprint fp_on = models::probe_footprint(det, in);
    SEPPIA_TEST_CHECK(fp_on.drafter_bytes > 0);

    in.has_drafter = false;
    const gpu::ModelFootprint fp_off = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp_off.drafter_bytes, std::size_t{0});

    auto run_cli_plan = [&](std::vector<std::string> args) {
        std::ostringstream out;
        std::ostringstream err;
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(s.data());
        const int rc = cli::run_plan(
            static_cast<int>(argv.size()), argv.data(),
            [](const Options&) {
                return cli::PlanHardware{{make_dev(0, 24, 22)}, make_host(64, 48)};
            },
            out, err);
        SEPPIA_TEST_EQ(rc, 0);
        return nlohmann::json::parse(out.str());
    };

    const auto j_on = run_cli_plan({"seppia", q4_gguf.string(), "--drafter", "dflash2",
                                    "--drafter-path", dflash_dir.string(), "--json"});
    const auto j_auto = run_cli_plan({"seppia", q4_gguf.string(), "--json"});
    const auto j_off = run_cli_plan({"seppia", q4_gguf.string(), "--drafter", "none", "--json"});
    const std::size_t static_on = j_on.at("cards").at(0).at("static_weights_bytes").get<std::size_t>();
    const std::size_t static_auto =
        j_auto.at("cards").at(0).at("static_weights_bytes").get<std::size_t>();
    const std::size_t static_off =
        j_off.at("cards").at(0).at("static_weights_bytes").get<std::size_t>();
    SEPPIA_TEST_EQ(static_on - static_off, fp_on.drafter_bytes);
    SEPPIA_TEST_EQ(static_auto - static_off, fp_on.drafter_bytes);
}

void test_vram_budget_below_static_and_ctx_overhead() {
    const gpu::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1600 * k_kib, 3 * k_gib, 512 * k_mib);
    const std::array<gpu::DeviceSnapshot, 1> devs{make_dev(0, 24, 23, false, false, true)};
    const gpu::HostSnapshot host = make_host(64, 48, false);

    gpu::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
    req.kv_grow = true;
    req.max_decode_m = 1;

    for (std::size_t budget : {std::size_t{1}, 100 * k_mib, vram::k_ctx_overhead_bytes - 1,
                               vram::k_ctx_overhead_bytes, vram::k_ctx_overhead_bytes + 64 * k_mib,
                               2 * k_gib}) {
        gpu::PlanRequest r = req;
        r.vram_budget_bytes = budget;
        const auto plan = gpu::plan_memory(devs, host, fp, r);
        SEPPIA_TEST_CHECK(!plan.is_feasible);
        SEPPIA_TEST_CHECK(!plan.reject_reason.empty());
        for (int max_ctx : plan.max_startable_ctx_by_fmt) {
            SEPPIA_TEST_EQ(max_ctx, 0);
        }
        const std::size_t floor_b = vram::budget_floor_bytes(devs[0].cuda_free_bytes, budget);
        SEPPIA_TEST_CHECK(floor_b <= devs[0].cuda_free_bytes);
        if (budget <= vram::k_ctx_overhead_bytes) {
            SEPPIA_TEST_EQ(vram::usable_from_free(devs[0].cuda_free_bytes, 0, false, 0, budget, 0),
                           std::size_t{0});
        }
    }
}

void test_wave2c_hybrid_spill_mode_and_weighted_slots() {
    const std::array<gpu::DeviceSnapshot, 1> disc_dev{make_dev(0, 24, 22, false, false, true)};
    gpu::HostSnapshot host = make_host(128, 96, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    {
        const std::array<gpu::DeviceSnapshot, 1> uma_dev{make_dev(0, 24, 24, false, true, true)};
        gpu::HostSnapshot uma_host = make_host(24, 10, false);
        uma_host.supports_avx2 = true;
        uma_host.usable_physical_cores = 16;

        gpu::ModelFootprint res_fp = make_moe_footprint(4, 16, 2, 16 * k_mib, 2 * k_gib, 512 * k_mib);
        res_fp.supports_cpu_miss_compute = true;
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
        req.kv_grow = true;
        const auto p_res = gpu::plan_memory(uma_dev, uma_host, res_fp, req);
        SEPPIA_TEST_CHECK(p_res.is_feasible);
        SEPPIA_TEST_CHECK(!p_res.has_spilled_experts);

        gpu::ModelFootprint spill_fp =
            make_moe_footprint(16, 64, 4, 32 * k_mib, 2 * k_gib, 512 * k_mib);
        spill_fp.supports_cpu_miss_compute = true;
        for (SpillMode sm : {SpillMode::auto_pick, SpillMode::hybrid, SpillMode::gpu}) {
            gpu::PlanRequest r = req;
            r.spill_mode = sm;
            const auto p_spill = gpu::plan_memory(uma_dev, uma_host, spill_fp, r);
            SEPPIA_TEST_CHECK(!p_spill.is_feasible);
            SEPPIA_TEST_CHECK(p_spill.reject_reason.find("unified-memory") != std::string::npos);
        }
    }

    {
        gpu::ModelFootprint fp = make_moe_footprint(24, 128, 8, 8 * k_mib, 2 * k_gib, 512 * k_mib);
        fp.supports_cpu_miss_compute = true;
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
        req.kv_grow = true;
        req.max_decode_m = 8;
        req.spill_mode = SpillMode::auto_pick;

        const auto p_hyb = gpu::plan_memory(disc_dev, host, fp, req);
        assert_plan_conservation(p_hyb, disc_dev, fp);
        SEPPIA_TEST_CHECK(p_hyb.has_spilled_experts);
        SEPPIA_TEST_EQ(p_hyb.resolved_spill_mode, SpillMode::hybrid);
        SEPPIA_TEST_CHECK(p_hyb.spill_mode_fallback_reason.empty());
        for (const auto& lp : p_hyb.expert_layers) {
            SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        }

        std::size_t expected_reclaim = 0;
        for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
            const auto& lf = fp.moe_layers[i];
            const auto& lp = p_hyb.expert_layers[i];
            if (lp.primary_vram_slots < lf.experts) {
                const int floor_s = std::min(lp.primary_vram_slots, lf.top_k);
                expected_reclaim +=
                    static_cast<std::size_t>(lp.primary_vram_slots - floor_s) * lf.expert_slab_bytes;
            }
        }
        const std::size_t gran = std::size_t{2} << 20;
        SEPPIA_TEST_EQ(p_hyb.kv_elastic_reclaimable_bytes, (expected_reclaim / gran) * gran);

        const std::array<gpu::DeviceSnapshot, 1> tight_dev{make_dev(0, 18, 17, false, false, true)};
        gpu::PlanRequest req_nogrow = req;
        req_nogrow.kv_grow = false;
        req_nogrow.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 512000};
        const auto p_hyb_ng = gpu::plan_memory(tight_dev, host, fp, req_nogrow);
        assert_plan_conservation(p_hyb_ng, tight_dev, fp);
        SEPPIA_TEST_EQ(p_hyb_ng.resolved_spill_mode, SpillMode::hybrid);
        for (const auto& lp : p_hyb_ng.expert_layers) {
            SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        }

        gpu::PlanRequest req_gpu_ng = req_nogrow;
        req_gpu_ng.spill_mode = SpillMode::gpu;
        const auto p_gpu_ng = gpu::plan_memory(tight_dev, host, fp, req_gpu_ng);
        SEPPIA_TEST_CHECK(p_gpu_ng.is_feasible);
        SEPPIA_TEST_EQ(p_gpu_ng.resolved_spill_mode, SpillMode::gpu);
        SEPPIA_TEST_CHECK(p_gpu_ng.spill_mode_fallback_reason.empty());
        SEPPIA_TEST_CHECK(p_hyb_ng.fitted_ctx_tokens > p_gpu_ng.fitted_ctx_tokens);

        gpu::PlanRequest req_lora = req;
        req_lora.has_dynamic_moe_lora = true;
        const auto p_lora_auto = gpu::plan_memory(disc_dev, host, fp, req_lora);
        SEPPIA_TEST_CHECK(p_lora_auto.is_feasible);
        SEPPIA_TEST_EQ(p_lora_auto.resolved_spill_mode, SpillMode::gpu);
        SEPPIA_TEST_CHECK(!p_lora_auto.spill_mode_fallback_reason.empty());

        req_lora.spill_mode = SpillMode::hybrid;
        const auto p_lora_hyb = gpu::plan_memory(disc_dev, host, fp, req_lora);
        SEPPIA_TEST_CHECK(!p_lora_hyb.is_feasible);

        gpu::HostSnapshot no_avx2 = host;
        no_avx2.supports_avx2 = false;
        const auto p_noavx = gpu::plan_memory(disc_dev, no_avx2, fp, req);
        SEPPIA_TEST_CHECK(p_noavx.is_feasible);
        SEPPIA_TEST_EQ(p_noavx.resolved_spill_mode, SpillMode::gpu);
        SEPPIA_TEST_CHECK(!p_noavx.spill_mode_fallback_reason.empty());

        gpu::PlanRequest req_hyb_explicit = req;
        req_hyb_explicit.spill_mode = SpillMode::hybrid;
        SEPPIA_TEST_CHECK(!gpu::plan_memory(disc_dev, no_avx2, fp, req_hyb_explicit).is_feasible);

        const auto js = nlohmann::json::parse(gpu::format_plan(p_hyb, true));
        SEPPIA_TEST_EQ(js.at("resolved_spill_mode").get<std::string>(), std::string("hybrid"));
        SEPPIA_TEST_CHECK(js.at("has_spilled_experts").get<bool>());
        SEPPIA_TEST_CHECK(gpu::format_plan(p_hyb, false).find("spill_mode=hybrid") !=
                          std::string::npos);
    }

    {
        gpu::ModelFootprint wfp = make_moe_footprint(5, 64, 4, 32 * k_mib, 2 * k_gib, 512 * k_mib);
        wfp.supports_cpu_miss_compute = true;
        wfp.moe_layers[0].slot_weight = 3.0f;
        wfp.moe_layers[1].slot_weight = 1.0f;
        wfp.moe_layers[2].slot_weight = 3.0f;
        wfp.moe_layers[3].slot_weight = 1.0f;
        wfp.moe_layers[4].is_resident_preferred = true;

        const std::array<gpu::DeviceSnapshot, 1> d8{make_dev(0, 10, 8, false, false, true)};
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 2048};
        req.kv_grow = true;
        req.spill_mode = SpillMode::hybrid;

        const auto plan = gpu::plan_memory(d8, host, wfp, req);
        assert_plan_conservation(plan, d8, wfp);
        SEPPIA_TEST_EQ(plan.expert_layers[4].primary_vram_slots, 64);
        SEPPIA_TEST_CHECK(plan.expert_layers[0].primary_vram_slots >
                          plan.expert_layers[1].primary_vram_slots * 2);
        SEPPIA_TEST_CHECK(plan.expert_layers[0].primary_vram_slots >=
                          plan.expert_layers[2].primary_vram_slots);
        SEPPIA_TEST_CHECK(plan.expert_layers[0].primary_vram_slots -
                              plan.expert_layers[2].primary_vram_slots <=
                          1);

        wfp.moe_layers[0].slot_weight = 0.0f;
        SEPPIA_TEST_CHECK(!gpu::plan_memory(d8, host, wfp, req).is_feasible);
        wfp.moe_layers[0].slot_weight = std::numeric_limits<float>::quiet_NaN();
        SEPPIA_TEST_CHECK(!gpu::plan_memory(d8, host, wfp, req).is_feasible);
    }

    {
        for (const auto& [total_gib, free_gib, num_layers, experts, slab_kib, static_mib] :
             std::array<std::tuple<std::size_t, std::size_t, int, int, std::size_t, std::size_t>, 2>{
                 {{32, 31, 48, 256, 3840, 4700}, {24, 23, 48, 256, 4608, 4200}}}) {
            const std::array<gpu::DeviceSnapshot, 1> card{
                make_dev(0, total_gib, free_gib, false, false, true)};
            gpu::ModelFootprint big_fp = make_moe_footprint(
                num_layers, experts, 8, slab_kib * k_kib, static_mib * k_mib, 512 * k_mib);
            big_fp.supports_cpu_miss_compute = true;
            big_fp.vmm_plane_overhead_per_layer_bytes = 0;

            for (SpillMode sm : {SpillMode::hybrid, SpillMode::gpu}) {
                gpu::PlanRequest r{};
                r.kv_format = kv::Format::fp8;
                r.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
                r.kv_grow = true;
                r.spill_mode = sm;
                const auto p = gpu::plan_memory(card, host, big_fp, r);
                assert_plan_conservation(p, card, big_fp);
                SEPPIA_TEST_CHECK(p.has_spilled_experts);
                const std::size_t min_floor =
                    (sm == SpillMode::hybrid) ? (1536 * k_mib) : (956 * k_mib);
                SEPPIA_TEST_CHECK(p.cards[0].vram_floor_bytes >= min_floor);
                SEPPIA_TEST_CHECK(p.cards[0].estimated_free_vram_bytes >= min_floor);
                if (sm == SpillMode::gpu) {
                    SEPPIA_TEST_EQ(p.cards[0].vram_floor_bytes, 956 * k_mib);
                }

                std::size_t worst_case_vmm_expert_bytes = 0;
                for (std::size_t i = 0; i < big_fp.moe_layers.size(); ++i) {
                    const auto& lf = big_fp.moe_layers[i];
                    const auto& lp = p.expert_layers[i];
                    const std::size_t raw_slots_bytes =
                        static_cast<std::size_t>(lp.fetch_scratch_slots + lp.primary_vram_slots) *
                        lf.expert_slab_bytes;
                    const bool spilled = lp.primary_vram_slots < lf.experts;
                    worst_case_vmm_expert_bytes +=
                        raw_slots_bytes + (spilled ? (std::size_t{4} * k_mib) : 0);
                }
                SEPPIA_TEST_CHECK(p.cards[0].expert_vram_bytes >= worst_case_vmm_expert_bytes);
                const std::size_t phys_committed = p.cards[0].static_weights_bytes +
                                                   worst_case_vmm_expert_bytes +
                                                   p.cards[0].kv_initial_mapped_bytes +
                                                   p.cards[0].scratch_and_graph_bytes;
                SEPPIA_TEST_CHECK(phys_committed + min_floor <= card[0].cuda_free_bytes);
            }
        }
    }

    {
        gpu::ModelFootprint nc_fp = make_moe_footprint(
            28, 512, 10, std::size_t{3342336}, std::size_t{4500} * k_mib, std::size_t{1536} * k_mib);
        nc_fp.lm_head_bytes = std::size_t{1536} * k_mib;
        nc_fp.lm_head_q6_bytes = std::size_t{630} * k_mib;
        nc_fp.supports_cpu_miss_compute = true;
        nc_fp.supports_mmap_experts = true;

        const std::array<gpu::DeviceSnapshot, 1> rtx4090{make_dev(0, 24, 23, false, false, true)};
        gpu::HostSnapshot host60_cg38 = make_host(38, 34, false);
        host60_cg38.supports_avx2 = true;
        host60_cg38.usable_physical_cores = 16;

        gpu::HostSnapshot host32 = make_host(32, 26, false);
        host32.supports_avx2 = true;
        host32.usable_physical_cores = 8;

        gpu::HostSnapshot host128 = make_host(128, 100, false);
        host128.supports_avx2 = true;
        host128.usable_physical_cores = 16;

        gpu::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 8192};
        req.kv_grow = true;
        req.spill_mode = SpillMode::hybrid;

        const auto p38 = gpu::plan_memory(rtx4090, host60_cg38, nc_fp, req);
        assert_plan_conservation(p38, rtx4090, nc_fp);
        SEPPIA_TEST_CHECK(p38.has_spilled_experts);
        SEPPIA_TEST_EQ(p38.resolved_spill_mode, SpillMode::hybrid);
        SEPPIA_TEST_EQ(p38.expert_backing, gpu::ExpertBacking::file_mmap);
        SEPPIA_TEST_EQ(p38.expert_ram_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(p38.expert_mmap_bytes, std::size_t{28} * 512u * 3342336u);
        SEPPIA_TEST_CHECK(p38.expert_disjoint_host_bytes > 0 &&
                          p38.expert_disjoint_host_bytes < p38.expert_mmap_bytes);
        SEPPIA_TEST_CHECK(!p38.lm_head_q6);
        const auto j38 = nlohmann::json::parse(gpu::format_plan(p38, true));
        SEPPIA_TEST_EQ(j38.at("expert_backing").get<std::string>(), std::string("file_mmap"));
        SEPPIA_TEST_EQ(j38.at("expert_mmap_bytes").get<std::size_t>(), p38.expert_mmap_bytes);
        SEPPIA_TEST_CHECK(!j38.at("lm_head_q6").get<bool>());
        SEPPIA_TEST_CHECK(gpu::format_plan(p38, false).find("expert_backing=file_mmap") !=
                          std::string::npos);

        const auto p32 = gpu::plan_memory(rtx4090, host32, nc_fp, req);
        assert_plan_conservation(p32, rtx4090, nc_fp);
        SEPPIA_TEST_EQ(p32.expert_backing, gpu::ExpertBacking::file_mmap);
        SEPPIA_TEST_EQ(p32.expert_ram_bytes, std::size_t{0});

        const auto p128 = gpu::plan_memory(rtx4090, host128, nc_fp, req);
        assert_plan_conservation(p128, rtx4090, nc_fp);
        SEPPIA_TEST_EQ(p128.expert_backing, gpu::ExpertBacking::pinned_ram);
        SEPPIA_TEST_EQ(p128.expert_ram_bytes, std::size_t{28} * 512u * 3342336u);
        SEPPIA_TEST_EQ(p128.expert_mmap_bytes, std::size_t{0});

        gpu::PlanRequest req_q6 = req;
        req_q6.lm_head_q6 = true;
        const auto p38_q6 = gpu::plan_memory(rtx4090, host60_cg38, nc_fp, req_q6);
        assert_plan_conservation(p38_q6, rtx4090, nc_fp);
        SEPPIA_TEST_CHECK(p38_q6.lm_head_q6);
        SEPPIA_TEST_EQ(p38.cards[0].static_weights_bytes - p38_q6.cards[0].static_weights_bytes,
                       nc_fp.lm_head_bytes - nc_fp.lm_head_q6_bytes);
        SEPPIA_TEST_CHECK(p38_q6.cards[0].expert_slots_total >=
                          p38.cards[0].expert_slots_total + 250);
        SEPPIA_TEST_CHECK(p38_q6.expert_disjoint_host_bytes < p38.expert_disjoint_host_bytes);
        SEPPIA_TEST_CHECK(gpu::format_plan(p38_q6, false).find("lm_head_q6=on") !=
                          std::string::npos);
    }
}

void test_embedded_mtp_vmm_overhead_and_qwen4_probe_taxes() {
    test::TempDir tmp("planner_embedded_mtp_and_taxes");
    const std::filesystem::path gguf_path = tmp.child("qwen4_with_mtp.gguf");
    {
        test::GgufWriter w;
        w.header(5, 13);
        w.kv_str("general.architecture", "qwen4exp");
        w.kv_u32("qwen4exp.block_count", 41);
        w.kv_u32("qwen4exp.nextn_predict_layers", 1);
        w.kv_u32("qwen4exp.embedding_length", 2048);
        w.kv_u32("qwen4exp.attention.head_count", 16);
        w.kv_u32("qwen4exp.attention.head_count_kv", 2);
        w.kv_u32("qwen4exp.attention.key_length", 256);
        w.kv_u32("qwen4exp.full_attention_interval", 4);
        w.kv_u32("qwen4exp.ssm.group_count", 16);
        w.kv_u32("qwen4exp.ssm.time_step_rank", 32);
        w.kv_u32("qwen4exp.ssm.state_size", 128);
        w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
        w.kv_u32("qwen4exp.expert_count", 256);

        uint64_t off = 0;
        auto add_bf16 = [&](const char* name, std::initializer_list<uint64_t> dims,
                            uint64_t byte_len) {
            w.str(name);
            w.pod<uint32_t>(static_cast<uint32_t>(dims.size()));
            for (uint64_t d : dims) w.pod<uint64_t>(d);
            w.pod<uint32_t>(30u);
            w.pod<uint64_t>(off);
            off += ((byte_len + 31u) / 32u) * 32u;
        };
        add_bf16("token_embd.weight", {64, 64}, 64ULL * 64 * 2);
        add_bf16("blk.0.attn_q.weight", {64, 64}, 64ULL * 64 * 2);
        add_bf16("blk.40.attn_q.weight", {1024, 2048}, 1024ULL * 2048 * 2);
        add_bf16("blk.40.ffn_gate_exps.weight", {1024, 2048}, 1024ULL * 2048 * 2);
        add_bf16("blk.40.ffn_down_exps.weight", {1024, 2048}, 1024ULL * 2048 * 2);

        w.pad_to(32);
        std::vector<std::byte> zeros(static_cast<std::size_t>(off), std::byte{0});
        w.raw(zeros.data(), zeros.size());
        w.write_to(gguf_path);
    }

    const models::DetectedModel det = models::detect_model(gguf_path);
    SEPPIA_TEST_EQ(det.config.num_layers, 40);

    models::FootprintProbeInput in{};
    in.model_path = gguf_path;
    in.profile = gpu::pick(make_dev(0, 24, 22).facts, gpu::Preset::auto_pick, {}, det.config);
    in.profile.precision.dense = weights::DenseFormat::fp8;
    in.profile.drafter = draft::Kind::none;
    in.has_drafter = false;
    const gpu::ModelFootprint fp_no_draft = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp_no_draft.drafter_bytes, std::size_t{0});
    SEPPIA_TEST_CHECK(fp_no_draft.static_dense_bytes < (1u << 20));
    SEPPIA_TEST_EQ(fp_no_draft.vmm_plane_overhead_per_layer_bytes, std::size_t{4} << 20);
    SEPPIA_TEST_CHECK(fp_no_draft.has_slot_checkpoints);
    SEPPIA_TEST_CHECK(fp_no_draft.bytes_per_checkpoint > (std::size_t{64} << 20));

    in.profile.drafter = draft::Kind::suffix;
    in.has_drafter = true;
    const gpu::ModelFootprint fp_suffix = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp_suffix.drafter_bytes, std::size_t{0});

    in.profile.drafter = draft::Kind::mtp;
    in.has_drafter = true;
    const gpu::ModelFootprint fp_mtp = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp_mtp.drafter_bytes, std::size_t{12} << 20);
    SEPPIA_TEST_EQ(fp_mtp.static_dense_bytes, fp_no_draft.static_dense_bytes);
}

void test_host_budget_layer_packing_20g_win_32g_ram() {
    gpu::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1905 * k_kib, 3200 * k_mib, 500 * k_mib);
    fp.supports_nvme_experts = false;
    fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;

    const std::array<gpu::DeviceSnapshot, 1> dev20g{make_dev(0, 20, 19, true, false, true)};
    gpu::HostSnapshot win32 = make_host(32, 24, true);
    win32.pin_limit_bytes = 7680 * k_mib;
    win32.has_pin_limit_override = true;

    gpu::PlanRequest req{};
    req.kv_format = kv::Format::int8;
    req.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 65536};
    req.kv_grow = true;
    req.max_decode_m = 8;
    req.spill_mode = SpillMode::gpu;

    const gpu::MemoryPlan plan = gpu::plan_memory(dev20g, win32, fp, req);
    assert_plan_conservation(plan, dev20g, fp);
    SEPPIA_TEST_CHECK(plan.is_feasible);
    SEPPIA_TEST_CHECK(plan.expert_ram_bytes <= 7680 * k_mib);
    int full_resident_layers = 0;
    for (const auto& lp : plan.expert_layers) {
        SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        if (lp.primary_vram_slots == 256) {
            ++full_resident_layers;
            SEPPIA_TEST_EQ(lp.ram_slots, 0);
        } else {
            SEPPIA_TEST_CHECK(lp.primary_vram_slots >= 64);
            SEPPIA_TEST_EQ(lp.ram_slots, 256);
        }
    }
    SEPPIA_TEST_CHECK(full_resident_layers >= 20);

    const std::array<gpu::DeviceSnapshot, 1> dev8g{make_dev(0, 8, 7, true, false, true)};
    gpu::HostSnapshot win16 = make_host(16, 10, true);
    win16.pin_limit_bytes = 4 * k_gib;
    win16.has_pin_limit_override = true;
    const gpu::MemoryPlan infeasible = gpu::plan_memory(dev8g, win16, fp, req);
    SEPPIA_TEST_CHECK(!infeasible.is_feasible);
}

void test_elastic_full_24g_1m_and_resident_vs_spill_cliff() {
    auto make_q4_kv_fp = [](std::size_t slab_bytes, std::size_t static_bytes) {
        gpu::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, slab_bytes, static_bytes, 500 * k_mib);
        fp.supports_nvme_experts = false;
        fp.vmm_plane_overhead_per_layer_bytes = 4 * k_mib;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)] = {16, 94 * k_kib, 0};
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] = {16, 56 * k_kib, 0};
        return fp;
    };

    {
        const gpu::ModelFootprint fp = make_q4_kv_fp(1760 * k_kib, 2800 * k_mib);
        const std::array<gpu::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
        const gpu::HostSnapshot host64 = make_host(64, 48, false);

        for (kv::Format fmt : {kv::Format::seal2, kv::Format::fp8}) {
            gpu::PlanRequest req{};
            req.kv_format = fmt;
            req.is_kv_format_explicit = true;
            req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
            req.kv_grow = true;
            req.max_decode_m = 8;

            const gpu::MemoryPlan plan = gpu::plan_memory(dev24, host64, fp, req);
            assert_plan_conservation(plan, dev24, fp);
            SEPPIA_TEST_CHECK(plan.is_feasible);
            SEPPIA_TEST_EQ(plan.fitted_ctx_tokens, 1048576);
            SEPPIA_TEST_CHECK(plan.kv_elastic_reclaimable_bytes > 0);
            SEPPIA_TEST_CHECK(!plan.has_spilled_experts);
            SEPPIA_TEST_EQ(plan.expert_backing, gpu::ExpertBacking::pinned_ram);
            int elastic_layers = 0;
            for (const auto& lp : plan.expert_layers) {
                SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
                SEPPIA_TEST_EQ(lp.primary_vram_slots, 256);
                if (lp.ram_slots == 256) ++elastic_layers;
            }
            SEPPIA_TEST_CHECK(elastic_layers > 0 && elastic_layers < 40);
            SEPPIA_TEST_EQ(plan.expert_layers.front().ram_slots, 0);
            SEPPIA_TEST_EQ(plan.expert_layers.back().ram_slots, 256);
        }
    }

    {
        const gpu::ModelFootprint fp_iq4xs = make_q4_kv_fp(1440 * k_kib, 3100 * k_mib);
        const std::array<gpu::DeviceSnapshot, 1> dev20_win{make_dev(0, 20, 19, true, false, true)};
        gpu::HostSnapshot win32 = make_host(32, 24, true);
        win32.pin_limit_bytes = 7680 * k_mib;
        win32.has_pin_limit_override = true;

        for (int ctx : {65536, 262144}) {
            gpu::PlanRequest req{};
            req.kv_format = kv::Format::fp8;
            req.is_kv_format_explicit = true;
            req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, ctx};
            req.kv_grow = true;
            req.has_drafter = true;
            req.max_decode_m = 8;

            const gpu::MemoryPlan plan = gpu::plan_memory(dev20_win, win32, fp_iq4xs, req);
            assert_plan_conservation(plan, dev20_win, fp_iq4xs);
            SEPPIA_TEST_CHECK(plan.is_feasible);
            SEPPIA_TEST_EQ(plan.fitted_ctx_tokens, ctx);
        }

        const std::array<gpu::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
        const gpu::HostSnapshot host64 = make_host(64, 48, false);
        gpu::PlanRequest req_1m_seal4{};
        req_1m_seal4.kv_format = kv::Format::seal4;
        req_1m_seal4.is_kv_format_explicit = true;
        req_1m_seal4.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
        req_1m_seal4.kv_grow = true;
        req_1m_seal4.has_drafter = true;
        req_1m_seal4.max_decode_m = 8;
        const gpu::MemoryPlan p_seal4 = gpu::plan_memory(dev24, host64, fp_iq4xs, req_1m_seal4);
        assert_plan_conservation(p_seal4, dev24, fp_iq4xs);
        SEPPIA_TEST_CHECK(p_seal4.is_feasible);
        SEPPIA_TEST_EQ(p_seal4.fitted_ctx_tokens, 1048576);
    }
}

}  // namespace

int main() {
    return seppia::test::run("gpu_memory_plan", [] {
        test_layer1_vram_and_host_budget();
        test_hardware_and_issue192_matrix();
        test_mutation_proof_and_conservation_invariants();
        test_recommended_max_slots_oracle();
        test_probe_footprint_and_cli_plan();
        test_dense_fp8_repack_planning();
        test_vram_budget_floor_and_hardware_tier_sweep();
        test_zero_silent_kv_downgrade_contract();
        test_moe_host_budget_matrix();
        test_low_host_ram_fail_closed();
        test_extreme_low_vram_decode_m();
        test_ple_io_modes_planning();
        test_external_drafter_path_probing();
        test_vram_budget_below_static_and_ctx_overhead();
        test_wave2c_hybrid_spill_mode_and_weighted_slots();
        test_embedded_mtp_vmm_overhead_and_qwen4_probe_taxes();
        test_host_budget_layer_packing_20g_win_32g_ram();
        test_elastic_full_24g_1m_and_resident_vs_spill_cliff();
    });
}
