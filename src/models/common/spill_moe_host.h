#pragma once

#include "core/os.h"
#include "kernels/common/expert_types.h"

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::models {

inline constexpr int k_max_pool_workers = 32;
inline constexpr int k_spill_max_decode_rows = 32;
inline constexpr int k_spill_tile_nt = 8;

enum class SlotState : uint8_t {
    empty = 0,
    resident = 1,
    in_flight = 2,
};

enum class CpuMoeIsa : uint8_t {
    scalar = 0,
    avx2 = 1,
    avx512_vnni = 2,
    avx512_bf16 = 3,
};

struct LruPolicyConfig {
    int admit_uses = 2;
    int use_half_life_tokens = 128;
    int victim_half_life_tokens = 256;
    int admit_margin = 2;
    int max_claims_per_row = 128;
    int look_cap = 15;
};
static_assert(std::is_trivially_copyable_v<LruPolicyConfig>);

struct PromoClaim {
    int layer = 0;
    int new_expert = -1;
    int evicted_expert = -1;
    int dst_slot = -1;
};
static_assert(std::is_trivially_copyable_v<PromoClaim>);

class LayerLruState {
  public:
    LayerLruState() = default;
    LayerLruState(int experts, int slots, LruPolicyConfig cfg = {});

    void reset(int experts, int slots, LruPolicyConfig cfg = {});
    void seed_initial(int live_slots);
    void seed_experts(std::span<const int32_t> experts);
    void resize_live_slots(int new_live_slots);

    void begin_spec_window();
    void observe_window(int rows, int top_k, std::span<const int32_t> ids, int layer_id,
                        std::vector<PromoClaim>& claims_out);
    void land_claim(const PromoClaim& claim);
    void cancel_in_flight();
    void settle_accepted(int accepted_rows, int top_k, std::span<const int32_t> ids,
                         int layer_id = 0, std::vector<PromoClaim>* claims_out = nullptr);

    std::span<const int32_t> expert_to_slot() const noexcept { return expert_to_slot_; }
    SlotState slot_state(int slot) const noexcept;
    int slot_to_expert(int slot) const noexcept;
    uint64_t slot_stamp(int slot) const noexcept;
    int slot_looks(int slot) const noexcept;
    int use_count(int expert) const noexcept;

    bool is_dirty() const noexcept { return is_dirty_; }
    void clear_dirty() noexcept { is_dirty_ = false; }
    bool has_promo_in_flight() const noexcept { return promo_in_flight_; }
    int live_slots() const noexcept { return live_slots_; }
    int capacity_slots() const noexcept { return capacity_slots_; }
    int experts() const noexcept { return experts_; }

  private:
    void advance_decay_and_stamp(int rows, int top_k, std::span<const int32_t> ids,
                                 bool allow_claims, int layer_id,
                                 std::vector<PromoClaim>* claims_out);

    int experts_ = 0;
    int capacity_slots_ = 0;
    int live_slots_ = 0;
    LruPolicyConfig cfg_{};
    uint64_t stamp_clock_ = 0;
    uint64_t tokens_seen_ = 0;
    uint64_t next_use_decay_tokens_ = 0;
    uint64_t next_victim_decay_tokens_ = 0;
    bool is_dirty_ = false;
    bool promo_in_flight_ = false;

    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<SlotState> slot_state_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<int> slot_looks_;
    std::vector<int> use_count_;
    std::vector<uint8_t> scratch_in_window_;

    bool has_spec_snapshot_ = false;
    uint64_t snap_stamp_clock_ = 0;
    uint64_t snap_tokens_seen_ = 0;
    uint64_t snap_next_use_decay_tokens_ = 0;
    uint64_t snap_next_victim_decay_tokens_ = 0;
    std::vector<uint64_t> snap_slot_stamp_;
    std::vector<int> snap_slot_looks_;
    std::vector<int> snap_use_count_;
};

void compute_pe128_scores(int experts, int tokens, int top_k, std::span<const int32_t> ids,
                          std::vector<float>& scores_out);
std::vector<int32_t> rank_experts_pe128(std::span<const float> scores, int limit);

struct ExpertPoolPlan {
    int worker_count = 1;
    int pinned_numa_node = -1;
    bool is_numa_pinned = false;
    std::vector<std::vector<int>> worker_cpu_sets;
};

ExpertPoolPlan plan_expert_pool(const os::CpuTopology& topo, int gpu_numa_node,
                                std::size_t host_expert_bytes, std::size_t gpu_numa_free_bytes,
                                bool is_gpu_numa_allowed) noexcept;

struct HostComputeProbe {
    double dram_gbps = 0.0;
    double cpu_gflops = 0.0;
};
static_assert(std::is_trivially_copyable_v<HostComputeProbe>);

HostComputeProbe probe_host_compute(int worker_count);

struct CrossoverInput {
    double dram_gbps = 0.0;
    double pcie_h2d_gbps = 0.0;
    double hbm_gbps = 0.0;
    double cpu_gflops = 0.0;
    double hit_rate = 0.5;
    int experts = 128;
    int top_k = 8;
    int hidden = 2048;
    std::size_t expert_slab_bytes = 0;
    double eff_bytes_per_weight = 17.0 / 32.0;
};
static_assert(std::is_trivially_copyable_v<CrossoverInput>);

int compute_crossover_tokens(const CrossoverInput& in) noexcept;

CpuMoeIsa select_cpu_moe_isa(const os::CpuFeatures& features, int rows) noexcept;
std::pair<int, int> partition_rows_quarter_tail(int total_rows, int parts, int part_idx) noexcept;

struct alignas(32) Q8Block {
    int8_t qs[32]{};
    float scale = 0.0f;
    int32_t sum_q = 0;
};
static_assert(sizeof(Q8Block) == 64 && alignof(Q8Block) == 32);
static_assert(std::is_trivially_copyable_v<Q8Block>);

void quantize_row_q8_0(const float* src, int cols, Q8Block* dst) noexcept;
void convert_row_bf16(const float* src, int cols, uint16_t* dst) noexcept;
float eval_up_act_host(kernels::UpActMode mode, float gate, float up, float swiglu_limit,
                       float act_clamp) noexcept;

namespace detail {

inline constexpr std::size_t k_mxfp4_block_bytes = 17;
inline constexpr int k_mxfp4_qk = 32;

constexpr std::array<float, 256> make_e8m0_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t u = (i == 0xFF) ? 0x7FC00000u
                         : (i == 0x00) ? 0x00400000u
                                       : (static_cast<uint32_t>(i) << 23);
        lut[static_cast<std::size_t>(i)] = std::bit_cast<float>(u);
    }
    return lut;
}

constexpr std::array<float, 256> make_e8m0_half_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t u = (i == 0xFF) ? 0x7FC00000u
                         : (i < 2)     ? (0x00200000u << static_cast<unsigned>(i))
                                       : (static_cast<uint32_t>(i - 1) << 23);
        lut[static_cast<std::size_t>(i)] = std::bit_cast<float>(u);
    }
    return lut;
}

inline constexpr std::array<float, 256> k_e8m0_lut = make_e8m0_lut();
inline constexpr std::array<float, 256> k_e8m0_half_lut = make_e8m0_half_lut();

alignas(32) inline constexpr uint8_t k_mxfp4_u8_lut[32] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

void mxfp4_matvec_scalar_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept;
void mxfp4_matvec_scalar_q8(const uint8_t* w_base, int row_begin, int row_end, int cols,
                            const Q8Block* x_q8, int x_blk_stride, int nt, float* y_out,
                            int y_stride) noexcept;
void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const Q8Block* x_q8, int x_blk_stride, int nt, float* y_out,
                       int y_stride) noexcept;
void mxfp4_matvec_avx512_vnni(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const Q8Block* x_q8, int x_blk_stride, int nt, float* y_out,
                              int y_stride) noexcept;
void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept;

bool warm_down_until_ready(const uint8_t* ptr, std::size_t bytes,
                           const std::atomic<uint8_t>& ready,
                           const std::atomic<uint8_t>& epoch_abort) noexcept;

}  // namespace detail

class ExpertPool {
  public:
    ExpertPool(const ExpertPoolPlan& plan, int max_hidden, int max_inter,
               int max_decode_rows = k_spill_max_decode_rows, int max_top_k = 16,
               std::optional<CpuMoeIsa> forced_isa = std::nullopt);
    ~ExpertPool() noexcept;

    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;
    ExpertPool(ExpertPool&&) = delete;
    ExpertPool& operator=(ExpertPool&&) = delete;

    void run_layer(const kernels::Expert& host_expert, const kernels::MoeShape& shape,
                   std::size_t w13_stride_bytes, std::size_t w2_stride_bytes, int rows,
                   std::span<const int32_t> ids_host, std::span<const float> x_host,
                   std::span<float> out_host);

    int worker_count() const noexcept;
    CpuMoeIsa active_isa(int rows) const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::models
