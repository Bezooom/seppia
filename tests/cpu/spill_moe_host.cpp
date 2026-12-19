#include "core/convert.h"
#include "core/os.h"
#include "models/common/spill_moe_host.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models;

constexpr std::size_t k_mxfp4_block_bytes = 17;
constexpr std::array<double, 16> k_e2m1_f64 = {
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

struct SplitMix64 {
    uint64_t s = 0x123456789ABCDEF0ULL;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

std::vector<uint8_t> make_mxfp4_matrix(SplitMix64& rng, int rows, int cols,
                                       bool extreme_ue8m0 = false) {
    const int nblocks = cols / 32;
    std::vector<uint8_t> out(static_cast<std::size_t>(rows) * nblocks * k_mxfp4_block_bytes);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            uint8_t* p =
                out.data() + (static_cast<std::size_t>(r) * nblocks + b) * k_mxfp4_block_bytes;
            uint8_t e = static_cast<uint8_t>(122 + (rng.next() % 9u));
            if (extreme_ue8m0 && ((r + b) % 5 == 0)) {
                e = ((r + b) & 1) ? uint8_t{0x00} : uint8_t{0x7E};
            }
            p[0] = e;
            for (int j = 0; j < 16; ++j) p[1 + j] = static_cast<uint8_t>(rng.next() & 0xFFu);
        }
    }
    return out;
}

std::vector<double> dequant_mxfp4_f64(const std::vector<uint8_t>& raw, int rows, int cols) {
    const int nblocks = cols / 32;
    std::vector<double> out(static_cast<std::size_t>(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* p =
                raw.data() + (static_cast<std::size_t>(r) * nblocks + b) * k_mxfp4_block_bytes;
            const double sc = static_cast<double>(ue8m0_to_f32(p[0]));
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = p[1 + j];
                out[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                    k_e2m1_f64[byte & 0x0Fu] * sc;
                out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] =
                    k_e2m1_f64[byte >> 4] * sc;
            }
        }
    }
    return out;
}

double rel_l2_f64(std::span<const float> got, std::span<const double> ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

double rel_l2_f32(std::span<const float> got, std::span<const float> ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void test_lru_in_flight_evict_before_land_and_accepted_only() {
    LruPolicyConfig cfg{};
    cfg.admit_uses = 2;
    cfg.admit_margin = 2;
    cfg.use_half_life_tokens = 128;
    cfg.victim_half_life_tokens = 256;
    cfg.max_claims_per_row = 128;
    cfg.look_cap = 15;

    LayerLruState lru(8, 2, cfg);
    lru.seed_initial(2);
    SEPPIA_TEST_EQ(lru.expert_to_slot()[0], 0);
    SEPPIA_TEST_EQ(lru.expert_to_slot()[1], 1);
    SEPPIA_TEST_EQ(lru.slot_state(0), SlotState::resident);
    SEPPIA_TEST_EQ(lru.slot_state(1), SlotState::resident);

    std::vector<PromoClaim> claims;
    const std::array<int32_t, 1> miss5{5};
    lru.observe_window(1, 1, miss5, 3, claims);
    SEPPIA_TEST_EQ(claims.size(), std::size_t{0});
    lru.observe_window(1, 1, miss5, 3, claims);
    SEPPIA_TEST_EQ(claims.size(), std::size_t{0});
    lru.observe_window(1, 1, miss5, 3, claims);
    SEPPIA_TEST_EQ(claims.size(), std::size_t{1});

    const PromoClaim c = claims[0];
    SEPPIA_TEST_EQ(c.layer, 3);
    SEPPIA_TEST_EQ(c.new_expert, 5);
    SEPPIA_TEST_EQ(c.evicted_expert, 0);
    SEPPIA_TEST_EQ(c.dst_slot, 0);
    SEPPIA_TEST_CHECK(lru.has_promo_in_flight());
    SEPPIA_TEST_CHECK(lru.is_dirty());
    SEPPIA_TEST_EQ(lru.expert_to_slot()[0], -1);
    SEPPIA_TEST_EQ(lru.expert_to_slot()[5], -1);
    SEPPIA_TEST_EQ(lru.slot_state(0), SlotState::in_flight);

    claims.clear();
    const std::array<int32_t, 1> miss6{6};
    for (int i = 0; i < 4; ++i) lru.observe_window(1, 1, miss6, 3, claims);
    SEPPIA_TEST_EQ(claims.size(), std::size_t{0});

    lru.clear_dirty();
    lru.land_claim(c);
    SEPPIA_TEST_CHECK(!lru.has_promo_in_flight());
    SEPPIA_TEST_CHECK(lru.is_dirty());
    SEPPIA_TEST_EQ(lru.slot_state(0), SlotState::resident);
    SEPPIA_TEST_EQ(lru.expert_to_slot()[5], 0);

    lru.begin_spec_window();
    const uint64_t stamp1_before = lru.slot_stamp(1);
    const int looks1_before = lru.slot_looks(1);
    const std::array<int32_t, 4> spec_ids{5, 1, 1, 1};
    claims.clear();
    lru.observe_window(4, 1, spec_ids, 3, claims);
    SEPPIA_TEST_CHECK(lru.slot_stamp(1) > stamp1_before);

    lru.settle_accepted(1, 1, spec_ids);
    SEPPIA_TEST_EQ(lru.slot_stamp(1), stamp1_before);
    SEPPIA_TEST_EQ(lru.slot_looks(1), looks1_before);

    LayerLruState cap_lru(16, 4, LruPolicyConfig{.admit_uses = 1, .admit_margin = 0, .max_claims_per_row = 1});
    std::vector<PromoClaim> cap_claims;
    const std::array<int32_t, 4> four_misses{4, 5, 6, 7};
    cap_lru.observe_window(1, 4, four_misses, 0, cap_claims);
    SEPPIA_TEST_EQ(cap_claims.size(), std::size_t{1});

    cap_lru.observe_window(0, 4, {}, 0, cap_claims);
    SEPPIA_TEST_EQ(cap_claims.size(), std::size_t{1});

    LayerLruState decay_lru(8, 2, LruPolicyConfig{.use_half_life_tokens = 4, .victim_half_life_tokens = 8});
    decay_lru.seed_initial(2);
    const std::array<int32_t, 1> hit0{0};
    for (int i = 0; i < 3; ++i) decay_lru.observe_window(1, 1, hit0, 0, cap_claims);
    const int use_before = decay_lru.use_count(0);
    SEPPIA_TEST_CHECK(use_before >= 3);
    const std::array<int32_t, 1> hit1{1};
    decay_lru.observe_window(1, 1, hit1, 0, cap_claims);
    SEPPIA_TEST_CHECK(decay_lru.use_count(0) < use_before);

    LayerLruState seed_lru(16, 4, LruPolicyConfig{.admit_uses = 2, .admit_margin = 0});
    const std::array<int32_t, 5> ranked{12, 13, 12, 14, 15};
    seed_lru.seed_experts(ranked);
    SEPPIA_TEST_EQ(seed_lru.slot_to_expert(0), 12);
    SEPPIA_TEST_EQ(seed_lru.slot_to_expert(1), 13);
    SEPPIA_TEST_EQ(seed_lru.slot_to_expert(2), 14);
    SEPPIA_TEST_EQ(seed_lru.slot_to_expert(3), 15);
    SEPPIA_TEST_EQ(seed_lru.expert_to_slot()[12], 0);
    SEPPIA_TEST_EQ(seed_lru.expert_to_slot()[15], 3);
    SEPPIA_TEST_EQ(seed_lru.slot_state(0), SlotState::resident);

    std::vector<PromoClaim> settle_claims;
    const std::array<int32_t, 1> miss7{7};
    seed_lru.begin_spec_window();
    seed_lru.settle_accepted(1, 1, miss7, 0, &settle_claims);
    SEPPIA_TEST_EQ(seed_lru.use_count(7), 1);
    SEPPIA_TEST_EQ(settle_claims.size(), std::size_t{0});
    seed_lru.begin_spec_window();
    seed_lru.settle_accepted(1, 1, miss7, 0, &settle_claims);
    SEPPIA_TEST_EQ(seed_lru.use_count(7), 2);
    SEPPIA_TEST_EQ(settle_claims.size(), std::size_t{1});
    SEPPIA_TEST_EQ(settle_claims[0].new_expert, 7);
}

void test_pe128_ranking() {
    std::vector<float> scores;
    compute_pe128_scores(16, 0, 2, {}, scores);
    SEPPIA_TEST_EQ(scores.size(), std::size_t{16});
    SEPPIA_TEST_CHECK(rank_experts_pe128(scores, 4).empty());

    std::vector<int32_t> ids(256 * 2, 0);
    for (int t = 0; t < 256; ++t) {
        ids[static_cast<std::size_t>(t) * 2 + 0] = (t < 128) ? 2 : 7;
        ids[static_cast<std::size_t>(t) * 2 + 1] = (t == 255) ? 5 : 4;
    }
    compute_pe128_scores(16, 256, 2, ids, scores);
    SEPPIA_TEST_CHECK(scores[7] > scores[2]);
    const auto ranked = rank_experts_pe128(scores, 4);
    SEPPIA_TEST_EQ(ranked.size(), std::size_t{4});
    SEPPIA_TEST_EQ(ranked[0], 4);
    SEPPIA_TEST_EQ(ranked[1], 7);

    const std::array<float, 4> tied{1.0f, 2.0f, 2.0f, 0.0f};
    const auto tie_rank = rank_experts_pe128(tied, 4);
    SEPPIA_TEST_EQ(tie_rank.size(), std::size_t{3});
    SEPPIA_TEST_EQ(tie_rank[0], 1);
    SEPPIA_TEST_EQ(tie_rank[1], 2);
    SEPPIA_TEST_EQ(tie_rank[2], 0);
}

void test_crossover_and_pool_plan() {
    const std::size_t slab_2048_512 = static_cast<std::size_t>(3) * 2048u * 512u * 17u / 32u;

    CrossoverInput rtx4090_avx512{};
    rtx4090_avx512.dram_gbps = 80.0;
    rtx4090_avx512.pcie_h2d_gbps = 24.0;
    rtx4090_avx512.hbm_gbps = 1008.0;
    rtx4090_avx512.cpu_gflops = 3200.0;
    rtx4090_avx512.experts = 512;
    rtx4090_avx512.top_k = 8;
    rtx4090_avx512.hidden = 2048;
    rtx4090_avx512.expert_slab_bytes = slab_2048_512;
    const int m_4090 = compute_crossover_tokens(rtx4090_avx512);
    SEPPIA_TEST_CHECK(m_4090 >= 1500 && m_4090 <= 2048);

    CrossoverInput rtx5090_avx2 = rtx4090_avx512;
    rtx5090_avx2.pcie_h2d_gbps = 52.0;
    rtx5090_avx2.hbm_gbps = 1792.0;
    rtx5090_avx2.cpu_gflops = 1000.0;
    const int m_5090 = compute_crossover_tokens(rtx5090_avx2);
    SEPPIA_TEST_CHECK(m_5090 >= 250 && m_5090 <= 400);

    CrossoverInput slow_ddr4 = rtx4090_avx512;
    slow_ddr4.dram_gbps = 15.0;
    SEPPIA_TEST_EQ(compute_crossover_tokens(slow_ddr4), 64);

    CrossoverInput coarse_moe = rtx4090_avx512;
    coarse_moe.experts = 32;
    coarse_moe.top_k = 8;
    const int m_coarse = compute_crossover_tokens(coarse_moe);
    SEPPIA_TEST_CHECK(m_coarse >= 32 && m_coarse < 300);

    os::CpuTopology i9_14900kf{};
    i9_14900kf.logical_cpus = 32;
    i9_14900kf.physical_cores = 24;
    i9_14900kf.perf_cores = 8;
    i9_14900kf.eff_cores = 16;
    i9_14900kf.usable_physical_cores = 24;
    i9_14900kf.numa_node_count = 1;
    const ExpertPoolPlan p_14900 = plan_expert_pool(i9_14900kf, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_14900.worker_count, 15);

    os::CpuTopology cgroup_topo = i9_14900kf;
    cgroup_topo.perf_cores = 0;
    cgroup_topo.eff_cores = 0;
    cgroup_topo.cgroup_cpu_quota = 6;
    const ExpertPoolPlan p_cg = plan_expert_pool(cgroup_topo, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_cg.worker_count, 5);

    os::CpuTopology huge_topo{};
    huge_topo.logical_cpus = 256;
    huge_topo.physical_cores = 128;
    huge_topo.usable_physical_cores = 128;
    const ExpertPoolPlan p_huge = plan_expert_pool(huge_topo, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_huge.worker_count, k_max_pool_workers);

    os::CpuTopology dual_sock{};
    dual_sock.logical_cpus = 64;
    dual_sock.physical_cores = 32;
    dual_sock.usable_physical_cores = 32;
    dual_sock.numa_node_count = 2;
    os::CpuL3Group n0_g0{.numa_node = 0, .physical_cpu_ids = {0, 1, 2, 3, 4, 5, 6, 7}};
    os::CpuL3Group n0_g1{.numa_node = 0, .physical_cpu_ids = {8, 9, 10, 11, 12, 13, 14, 15}};
    os::CpuL3Group n1_g0{.numa_node = 1, .physical_cpu_ids = {16, 17, 18, 19, 20, 21, 22, 23}};
    os::CpuL3Group n1_g1{.numa_node = 1, .physical_cpu_ids = {24, 25, 26, 27, 28, 29, 30, 31}};
    dual_sock.l3_groups = {n0_g0, n0_g1, n1_g0, n1_g1};

    const ExpertPoolPlan p_no_shrink =
        plan_expert_pool(dual_sock, 1, 10ULL << 30, 64ULL << 30, true);
    SEPPIA_TEST_EQ(p_no_shrink.worker_count, 30);
    SEPPIA_TEST_CHECK(!p_no_shrink.is_numa_pinned);

    dual_sock.usable_physical_cores = 16;
    const ExpertPoolPlan p_pin =
        plan_expert_pool(dual_sock, 1, 10ULL << 30, 64ULL << 30, true);
    SEPPIA_TEST_EQ(p_pin.worker_count, 15);
    SEPPIA_TEST_CHECK(p_pin.is_numa_pinned);
    SEPPIA_TEST_EQ(p_pin.pinned_numa_node, 1);
    for (const auto& cpus : p_pin.worker_cpu_sets) {
        SEPPIA_TEST_CHECK(!cpus.empty());
        SEPPIA_TEST_CHECK(cpus[0] >= 16 && cpus[0] < 32);
    }

    const ExpertPoolPlan p_low_ram =
        plan_expert_pool(dual_sock, 1, 80ULL << 30, 64ULL << 30, true);
    SEPPIA_TEST_CHECK(!p_low_ram.is_numa_pinned);

    const ExpertPoolPlan p_disallowed =
        plan_expert_pool(dual_sock, 1, 10ULL << 30, 64ULL << 30, false);
    SEPPIA_TEST_CHECK(!p_disallowed.is_numa_pinned);

    os::CpuTopology x3d_dual_ccd{};
    x3d_dual_ccd.logical_cpus = 32;
    x3d_dual_ccd.physical_cores = 16;
    x3d_dual_ccd.usable_physical_cores = 16;
    x3d_dual_ccd.numa_node_count = 1;
    x3d_dual_ccd.l3_groups = {
        os::CpuL3Group{.numa_node = 0,
                       .physical_cpu_ids = {0, 1, 2, 3, 4, 5, 6, 7},
                       .l3_size_bytes = std::size_t{96} << 20},
        os::CpuL3Group{.numa_node = 0,
                       .physical_cpu_ids = {8, 9, 10, 11, 12, 13, 14, 15},
                       .l3_size_bytes = std::size_t{32} << 20},
    };
    const ExpertPoolPlan p_x3d = plan_expert_pool(x3d_dual_ccd, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_x3d.worker_count, 8);
    for (const auto& cpus : p_x3d.worker_cpu_sets) {
        SEPPIA_TEST_EQ(cpus.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(cpus[0] >= 0 && cpus[0] < 8);
    }

    os::CpuTopology uniform_dual_ccd = x3d_dual_ccd;
    uniform_dual_ccd.l3_groups[0].l3_size_bytes = std::size_t{32} << 20;
    const ExpertPoolPlan p_uniform = plan_expert_pool(uniform_dual_ccd, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_uniform.worker_count, 15);
    int ccd0_workers = 0;
    int ccd1_workers = 0;
    for (const auto& cpus : p_uniform.worker_cpu_sets) {
        SEPPIA_TEST_EQ(cpus.size(), std::size_t{1});
        if (cpus[0] < 8) ++ccd0_workers;
        else ++ccd1_workers;
    }
    SEPPIA_TEST_CHECK(ccd0_workers >= 7 && ccd1_workers >= 7);

    const os::CpuTopology live_topo = os::probe_cpu_topology();
    SEPPIA_TEST_CHECK(live_topo.logical_cpus >= 1);
    SEPPIA_TEST_CHECK(live_topo.usable_physical_cores >= 1);
    os::trim_heap();
}

void test_mxfp4_quant_and_isa_parity() {
    const os::CpuFeatures feats = os::probe_cpu_features();
    SplitMix64 rng{0xBEEF0042ULL};

    const std::array<std::pair<int, int>, 2> shapes{{{64, 96}, {73, 160}}};
    const std::array<int, 8> nts{1, 2, 3, 4, 5, 7, 8, 16};

    for (const auto& [rows, cols] : shapes) {
        for (bool extreme : {false, true}) {
            const auto w_raw = make_mxfp4_matrix(rng, rows, cols, extreme);
            const auto w_f64 = dequant_mxfp4_f64(w_raw, rows, cols);

            for (int nt : nts) {
                std::vector<float> x_f32(static_cast<std::size_t>(nt) * cols);
                std::vector<uint16_t> x_bf16(static_cast<std::size_t>(nt) * cols);
                for (float& v : x_f32) v = bf16_to_f32(f32_to_bf16(rng.uniform(-1.5f, 1.5f)));
                for (int t = 0; t < nt; ++t) {
                    convert_row_bf16(x_f32.data() + static_cast<std::size_t>(t) * cols, cols,
                                     x_bf16.data() + static_cast<std::size_t>(t) * cols);
                }

                std::vector<double> ref_f64(static_cast<std::size_t>(nt) * rows, 0.0);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < cols; ++c) {
                            acc += w_f64[static_cast<std::size_t>(r) * cols + c] *
                                   static_cast<double>(x_f32[static_cast<std::size_t>(t) * cols + c]);
                        }
                        ref_f64[static_cast<std::size_t>(t) * rows + r] = acc;
                    }
                }

                std::vector<float> y_scalar_bf16(static_cast<std::size_t>(nt) * rows, 0.0f);
                std::vector<float> y_scalar_f32(static_cast<std::size_t>(nt) * rows, 0.0f);
                detail::mxfp4_matvec_scalar_bf16(w_raw.data(), 0, rows, cols, x_bf16.data(), nt,
                                                 y_scalar_bf16.data(), rows);
                detail::mxfp4_matvec_scalar_f32(w_raw.data(), 0, rows, cols, x_f32.data(), nt,
                                                y_scalar_f32.data(), rows);
                SEPPIA_TEST_CHECK(rel_l2_f64(y_scalar_bf16, ref_f64) < 1e-5);
                SEPPIA_TEST_CHECK(rel_l2_f64(y_scalar_f32, ref_f64) < 1e-5);

                if (feats.has_avx2 && feats.has_fma) {
                    std::vector<float> y_avx2(static_cast<std::size_t>(nt) * rows, 0.0f);
                    detail::mxfp4_matvec_avx2(w_raw.data(), 0, rows, cols, x_f32.data(), nt,
                                              y_avx2.data(), rows);
                    SEPPIA_TEST_CHECK(rel_l2_f64(y_avx2, ref_f64) < 1e-5);
                    SEPPIA_TEST_CHECK(rel_l2_f32(y_avx2, y_scalar_f32) < 1e-5);
                }
                if (feats.has_avx512f && feats.has_avx512bw && feats.has_avx512vl &&
                    feats.has_avx512dq && feats.has_avx512_vnni) {
                    std::vector<float> y_avx512(static_cast<std::size_t>(nt) * rows, 0.0f);
                    detail::mxfp4_matvec_avx512_f32(w_raw.data(), 0, rows, cols, x_f32.data(), nt,
                                                    y_avx512.data(), rows);
                    SEPPIA_TEST_CHECK(rel_l2_f64(y_avx512, ref_f64) < 1e-5);
                    SEPPIA_TEST_CHECK(rel_l2_f32(y_avx512, y_scalar_f32) < 1e-5);
                }
                if (feats.has_avx512f && feats.has_avx512bw && feats.has_avx512vl &&
                    feats.has_avx512dq && feats.has_avx512_bf16 && feats.has_avx512_vbmi) {
                    std::vector<float> y_bf16(static_cast<std::size_t>(nt) * rows, 0.0f);
                    detail::mxfp4_matvec_avx512_bf16(w_raw.data(), 0, rows, cols, x_bf16.data(), nt,
                                                     y_bf16.data(), rows);
                    SEPPIA_TEST_CHECK(rel_l2_f64(y_bf16, ref_f64) < 2e-3);
                    SEPPIA_TEST_CHECK(rel_l2_f32(y_bf16, y_scalar_bf16) < 1e-3);
                }
            }
        }
    }

    std::vector<uint8_t> nan_blk(k_mxfp4_block_bytes, 0x11u);
    nan_blk[0] = 0xFFu;
    std::vector<float> x_one(32, 1.0f);
    std::vector<uint16_t> x_one_bf16(32);
    convert_row_bf16(x_one.data(), 32, x_one_bf16.data());
    float y_nan = 0.0f;
    detail::mxfp4_matvec_scalar_bf16(nan_blk.data(), 0, 1, 32, x_one_bf16.data(), 1, &y_nan, 1);
    SEPPIA_TEST_CHECK(std::isnan(y_nan));
    y_nan = 0.0f;
    detail::mxfp4_matvec_scalar_f32(nan_blk.data(), 0, 1, 32, x_one.data(), 1, &y_nan, 1);
    SEPPIA_TEST_CHECK(std::isnan(y_nan));
    if (feats.has_avx2 && feats.has_fma) {
        y_nan = 0.0f;
        detail::mxfp4_matvec_avx2(nan_blk.data(), 0, 1, 32, x_one.data(), 1, &y_nan, 1);
        SEPPIA_TEST_CHECK(std::isnan(y_nan));
    }
    if (feats.has_avx512f && feats.has_avx512bw && feats.has_avx512vl && feats.has_avx512dq &&
        feats.has_avx512_vnni) {
        y_nan = 0.0f;
        detail::mxfp4_matvec_avx512_f32(nan_blk.data(), 0, 1, 32, x_one.data(), 1, &y_nan, 1);
        SEPPIA_TEST_CHECK(std::isnan(y_nan));
    }
    if (feats.has_avx512f && feats.has_avx512bw && feats.has_avx512vl && feats.has_avx512dq &&
        feats.has_avx512_bf16 && feats.has_avx512_vbmi) {
        y_nan = 0.0f;
        detail::mxfp4_matvec_avx512_bf16(nan_blk.data(), 0, 1, 32, x_one_bf16.data(), 1, &y_nan, 1);
        SEPPIA_TEST_CHECK(std::isnan(y_nan));
    }

    SEPPIA_TEST_EQ(eval_up_act_host(kernels::UpActMode::nongated_sqrelu_tanh, -3.5f, 0.0f, 0.0f,
                                    10.0f),
                   0.0f);
    SEPPIA_TEST_EQ(
        eval_up_act_host(kernels::UpActMode::nongated_sqrelu_tanh, 0.0f, 0.0f, 0.0f, 10.0f), 0.0f);
    SEPPIA_TEST_CHECK(std::isnan(eval_up_act_host(
        kernels::UpActMode::nongated_sqrelu_tanh, std::numeric_limits<float>::quiet_NaN(), 0.0f,
        0.0f, 10.0f)));
    const float pos_sq =
        eval_up_act_host(kernels::UpActMode::nongated_sqrelu_tanh, 2.0f, 0.0f, 0.0f, 10.0f);
    const float ref_sq = (10.0f * std::tanh(2.0f / 10.0f)) * (10.0f * std::tanh(2.0f / 10.0f));
    SEPPIA_TEST_CHECK(std::fabs(pos_sq - ref_sq) < 1e-6f);

    if (feats.has_avx2 && feats.has_fma) {
        struct ActParityCase {
            kernels::UpActMode mode;
            float swiglu_limit;
            float act_clamp;
        };
        const std::array<ActParityCase, 6> act_cases{{
            {kernels::UpActMode::nongated_sqrelu_tanh, 0.0f, 16.0f},
            {kernels::UpActMode::nongated_sqrelu_tanh, 0.0f, 0.0f},
            {kernels::UpActMode::gated_interleaved, 0.0f, 0.0f},
            {kernels::UpActMode::gated_interleaved_softcap, 0.0f, 0.0f},
            {kernels::UpActMode::gated_split, 7.0f, 0.0f},
            {kernels::UpActMode::gated_split_softcap, 0.0f, 0.0f},
        }};
        for (int count : {1, 7, 8, 13, 67}) {
            std::vector<float> gate(static_cast<std::size_t>(2 * count));
            std::vector<float> up(static_cast<std::size_t>(count));
            for (int i = 0; i < 2 * count; ++i) gate[static_cast<std::size_t>(i)] = rng.uniform(-25.0f, 25.0f);
            for (int i = 0; i < count; ++i) up[static_cast<std::size_t>(i)] = rng.uniform(-25.0f, 25.0f);
            if (count >= 13) {
                gate[0] = -100.0f;
                gate[1] = -0.0f;
                gate[2] = 0.0f;
                gate[3] = 0.05f;
                gate[4] = 16.0f;
                gate[5] = 100.0f;
                gate[6] = -10.0f;
                gate[7] = -2.0f;
                for (int i = 8; i < 16 && i < 2 * count; ++i) gate[static_cast<std::size_t>(i)] = -1.0f;
            }
            std::vector<float> got(static_cast<std::size_t>(count), 0.0f);
            for (const ActParityCase& ac : act_cases) {
                const bool is_interleaved =
                    (ac.mode == kernels::UpActMode::gated_interleaved ||
                     ac.mode == kernels::UpActMode::gated_interleaved_softcap);
                const float* up_ptr =
                    (ac.mode == kernels::UpActMode::gated_split ||
                     ac.mode == kernels::UpActMode::gated_split_softcap)
                        ? up.data()
                        : nullptr;
                detail::eval_up_act_row_avx2(ac.mode, gate.data(), up_ptr, count, ac.swiglu_limit,
                                             ac.act_clamp, got.data());
                for (int i = 0; i < count; ++i) {
                    const float g = is_interleaved ? gate[static_cast<std::size_t>(2 * i)]
                                                   : gate[static_cast<std::size_t>(i)];
                    const float u = is_interleaved ? gate[static_cast<std::size_t>(2 * i + 1)]
                                                   : (up_ptr != nullptr ? up_ptr[i] : 0.0f);
                    const float ref = bf16_to_f32(f32_to_bf16(
                        eval_up_act_host(ac.mode, g, u, ac.swiglu_limit, ac.act_clamp)));
                    const float abs_diff = std::fabs(got[static_cast<std::size_t>(i)] - ref);
                    const float tol = std::max(1e-5f, std::fabs(ref) * 1e-4f);
                    SEPPIA_TEST_CHECK(abs_diff <= tol);
                }
            }
        }
        std::array<float, 8> nan_in{-1.0f, -2.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f,
                                    -3.0f, -4.0f, -5.0f, -6.0f};
        std::array<float, 8> nan_out{};
        detail::eval_up_act_row_avx2(kernels::UpActMode::nongated_sqrelu_tanh, nan_in.data(),
                                     nullptr, 8, 0.0f, 16.0f, nan_out.data());
        SEPPIA_TEST_CHECK(std::isnan(nan_out[2]));
        SEPPIA_TEST_EQ(nan_out[0], 0.0f);
        SEPPIA_TEST_EQ(nan_out[7], 0.0f);

        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::array<float, 8> ext_g{-1e30f, -inf, inf, qnan, -200.0f, 200.0f, -10.0f, 10.0f};
        std::array<float, 8> ext_u{1e20f, 1.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        std::array<float, 8> ext_out{};
        detail::eval_up_act_row_avx2(kernels::UpActMode::gated_split, ext_g.data(), ext_u.data(), 8,
                                     0.0f, 0.0f, ext_out.data());
        SEPPIA_TEST_EQ(ext_out[0], 0.0f);
        SEPPIA_TEST_CHECK(std::isnan(ext_out[1]));
        SEPPIA_TEST_CHECK(std::isinf(ext_out[2]) && ext_out[2] > 0.0f);
        SEPPIA_TEST_CHECK(std::isnan(ext_out[3]));
        SEPPIA_TEST_EQ(ext_out[4], 0.0f);
        SEPPIA_TEST_EQ(ext_out[5], 200.0f);
    }
}

void test_expert_pool_end_to_end_and_quarter_tail() {
    for (int parts : {1, 2, 4, 7, 8, 16}) {
        int prev_end = 0;
        for (int p = 0; p < parts; ++p) {
            const auto [r0, r1] = partition_rows_quarter_tail(257, parts, p);
            SEPPIA_TEST_EQ(r0, prev_end);
            SEPPIA_TEST_CHECK(r1 >= r0);
            prev_end = r1;
        }
        SEPPIA_TEST_EQ(prev_end, 257);
        if (parts >= 8) {
            const auto head = partition_rows_quarter_tail(256, parts, 0);
            const auto tail = partition_rows_quarter_tail(256, parts, parts - 1);
            SEPPIA_TEST_CHECK((head.second - head.first) > (tail.second - tail.first));
        }
    }

    SplitMix64 rng{0xCAFEF00DULL};
    const int hidden = 128;
    const int inter = 96;
    const int experts = 6;
    const int top_k = 3;

    struct ModeCase {
        kernels::GateUpLayout layout;
        kernels::MoeAct act;
        bool softcap;
        float swiglu_limit;
        float act_clamp;
    };
    const std::array<ModeCase, 5> cases{{
        {kernels::GateUpLayout::nongated, kernels::MoeAct::squared_relu_tanh, false, 0.0f, 10.0f},
        {kernels::GateUpLayout::interleaved, kernels::MoeAct::swiglu, false, 0.0f, 0.0f},
        {kernels::GateUpLayout::interleaved, kernels::MoeAct::swiglu, true, 0.0f, 0.0f},
        {kernels::GateUpLayout::split, kernels::MoeAct::swiglu, false, 7.0f, 0.0f},
        {kernels::GateUpLayout::split, kernels::MoeAct::swiglu, true, 0.0f, 0.0f},
    }};

    ExpertPoolPlan plan{};
    plan.worker_count = 4;
    ExpertPool pool(plan, hidden, inter, 16, top_k);

    for (const ModeCase& mc : cases) {
        const int w13_r = kernels::w13_rows(mc.layout, inter);
        const auto w13_raw = make_mxfp4_matrix(rng, experts * w13_r, hidden, false);
        const auto w2_raw = make_mxfp4_matrix(rng, experts * hidden, inter, false);
        const auto w13_f64 = dequant_mxfp4_f64(w13_raw, experts * w13_r, hidden);
        const auto w2_f64 = dequant_mxfp4_f64(w2_raw, experts * hidden, inter);

        kernels::Expert ex{};
        ex.w13 = w13_raw.data();
        ex.w2 = w2_raw.data();
        ex.w13_format = kernels::ExpertFormat::mxfp4;
        ex.w2_format = kernels::ExpertFormat::mxfp4;
        ex.gate_up = mc.layout;
        ex.w13_layout = kernels::ExpertLayout::row_major;
        ex.w2_layout = kernels::ExpertLayout::row_major;

        kernels::MoeShape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = mc.softcap;
        shape.swiglu_limit = mc.swiglu_limit;
        shape.act = mc.act;
        shape.act_clamp = mc.act_clamp;

        const std::size_t w13_stride =
            static_cast<std::size_t>(w13_r) * (hidden / 32) * k_mxfp4_block_bytes;
        const std::size_t w2_stride =
            static_cast<std::size_t>(hidden) * (inter / 32) * k_mxfp4_block_bytes;

        for (int rows : {0, 1, 4, 16}) {
            std::vector<float> x_host(static_cast<std::size_t>(rows) * hidden);
            for (float& v : x_host) v = bf16_to_f32(f32_to_bf16(rng.uniform(-0.8f, 0.8f)));
            std::vector<int32_t> ids_host(static_cast<std::size_t>(rows) * top_k, -1);
            for (int r = 0; r < rows; ++r) {
                ids_host[static_cast<std::size_t>(r) * top_k + 0] = (r % 2 == 0) ? (r % experts) : -1;
                ids_host[static_cast<std::size_t>(r) * top_k + 1] = (r + 1) % experts;
                ids_host[static_cast<std::size_t>(r) * top_k + 2] = -1;
            }
            std::vector<float> out_host(static_cast<std::size_t>(rows) * top_k * hidden, -999.0f);
            pool.run_layer(ex, shape, w13_stride, w2_stride, rows, ids_host, x_host, out_host);

            const CpuMoeIsa used_isa = pool.active_isa(rows);
            (void)used_isa;
            constexpr double max_err = 3e-3;
            const kernels::UpActMode act_mode = kernels::resolve_up_act_mode(mc.layout, shape);
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < top_k; ++k) {
                    const int pid = r * top_k + k;
                    const int e = ids_host[static_cast<std::size_t>(pid)];
                    float* got_p = out_host.data() + static_cast<std::size_t>(pid) * hidden;
                    if (e < 0) {
                        SEPPIA_TEST_EQ(got_p[0], -999.0f);
                        continue;
                    }
                    std::vector<double> act_ref(static_cast<std::size_t>(inter), 0.0);
                    for (int c = 0; c < inter; ++c) {
                        const int rg =
                            (mc.layout == kernels::GateUpLayout::interleaved) ? (2 * c) : c;
                        double g = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            g += w13_f64[(static_cast<std::size_t>(e) * w13_r + rg) * hidden + h] *
                                 static_cast<double>(x_host[static_cast<std::size_t>(r) * hidden + h]);
                        }
                        double u = 0.0;
                        if (mc.layout != kernels::GateUpLayout::nongated) {
                            const int ru = (mc.layout == kernels::GateUpLayout::interleaved)
                                               ? (2 * c + 1)
                                               : (inter + c);
                            for (int h = 0; h < hidden; ++h) {
                                u += w13_f64[(static_cast<std::size_t>(e) * w13_r + ru) * hidden +
                                             h] *
                                     static_cast<double>(
                                         x_host[static_cast<std::size_t>(r) * hidden + h]);
                            }
                        }
                        act_ref[static_cast<std::size_t>(c)] = static_cast<double>(
                            eval_up_act_host(act_mode, static_cast<float>(g), static_cast<float>(u),
                                             mc.swiglu_limit, mc.act_clamp));
                    }
                    std::vector<double> out_ref(static_cast<std::size_t>(hidden), 0.0);
                    for (int h = 0; h < hidden; ++h) {
                        double acc = 0.0;
                        for (int c = 0; c < inter; ++c) {
                            acc += w2_f64[(static_cast<std::size_t>(e) * hidden + h) * inter + c] *
                                   act_ref[static_cast<std::size_t>(c)];
                        }
                        out_ref[static_cast<std::size_t>(h)] = acc;
                    }
                    const double err = rel_l2_f64(std::span<const float>(got_p, hidden), out_ref);
                    SEPPIA_TEST_CHECK(err < max_err);
                }
            }
        }
    }
}

void test_expert_pool_worker_exception_and_tsan_stress() {
    SplitMix64 rng{0x99887766ULL};
    const int hidden = 64;
    const int inter = 64;
    const int experts = 4;
    const int top_k = 2;
    const auto w13_raw = make_mxfp4_matrix(rng, experts * 2 * inter, hidden, false);
    const auto w2_raw = make_mxfp4_matrix(rng, experts * hidden, inter, false);

    kernels::Expert ex{};
    ex.w13 = w13_raw.data();
    ex.w2 = w2_raw.data();
    ex.w13_format = kernels::ExpertFormat::mxfp4;
    ex.w2_format = kernels::ExpertFormat::mxfp4;
    ex.gate_up = kernels::GateUpLayout::interleaved;
    ex.w13_layout = kernels::ExpertLayout::row_major;
    ex.w2_layout = kernels::ExpertLayout::row_major;

    kernels::MoeShape shape{};
    shape.hidden = hidden;
    shape.inter = inter;
    shape.experts = experts;
    shape.top_k = top_k;
    shape.softcap_act = false;

    const std::size_t w13_stride =
        static_cast<std::size_t>(2 * inter) * (hidden / 32) * k_mxfp4_block_bytes;
    const std::size_t w2_stride =
        static_cast<std::size_t>(hidden) * (inter / 32) * k_mxfp4_block_bytes;

    std::vector<float> x_host(static_cast<std::size_t>(2) * hidden, 0.25f);
    std::vector<float> out_host(static_cast<std::size_t>(2) * top_k * hidden, 0.0f);

    for (int cycle = 0; cycle < 20; ++cycle) {
        ExpertPoolPlan plan{};
        plan.worker_count = (cycle % 4) + 2;
        ExpertPool pool(plan, hidden, inter, 8, top_k);

        const std::array<int32_t, 4> bad_ids{0, experts + 5, 1, -1};
        bool threw = false;
        try {
            pool.run_layer(ex, shape, w13_stride, w2_stride, 2, bad_ids, x_host, out_host);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);

        const std::array<int32_t, 4> ok_ids{0, 1, 2, -1};
        pool.run_layer(ex, shape, w13_stride, w2_stride, 2, ok_ids, x_host, out_host);
        SEPPIA_TEST_CHECK(std::isfinite(out_host[0]));
    }

    {
        ExpertPoolPlan plan{};
        plan.worker_count = 4;
        ExpertPool pool(plan, hidden, inter, 4, top_k);
        const std::array<int32_t, 2> ok_ids{0, 1};
        for (int it = 0; it < 200; ++it) {
            pool.run_layer(ex, shape, w13_stride, w2_stride, 1, ok_ids, x_host, out_host);
        }
        for (int wake_cycle = 0; wake_cycle < 3; ++wake_cycle) {
            std::this_thread::sleep_for(std::chrono::milliseconds(6));
            for (int it = 0; it < 16; ++it) {
                pool.run_layer(ex, shape, w13_stride, w2_stride, 1, ok_ids, x_host, out_host);
            }
            SEPPIA_TEST_CHECK(std::isfinite(out_host[0]));
        }
    }

    {
        std::vector<std::thread> probers;
        probers.reserve(16);
        std::atomic<int> ok_count{0};
        for (int t = 0; t < 16; ++t) {
            probers.emplace_back([&]() {
                const os::CpuFeatures f = os::probe_cpu_features();
                const os::CpuTopology topo = os::probe_cpu_topology();
                const HostComputeProbe p = probe_host_compute(1);
                if (topo.usable_physical_cores >= 1 && p.dram_gbps > 0.0 && p.cpu_gflops > 0.0) {
                    (void)f;
                    ok_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& th : probers) th.join();
        SEPPIA_TEST_EQ(ok_count.load(), 16);
    }
}

}  // namespace

int main() {
    return seppia::test::run("spill_moe_host", [] {
        test_lru_in_flight_evict_before_land_and_accepted_only();
        test_pe128_ranking();
        test_crossover_and_pool_plan();
        test_mxfp4_quant_and_isa_parity();
        test_expert_pool_end_to_end_and_quarter_tail();
        test_expert_pool_worker_exception_and_tsan_stress();
    });
}
