#include "models/common/spill_moe_host.h"

#include "core/check.h"
#include "core/convert.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::models {
namespace {

using detail::k_mxfp4_block_bytes;
using detail::k_mxfp4_qk;
constexpr int k_spin_check_stride = 256;
constexpr int k_worker_spin_us = 4000;
constexpr int k_caller_spin_us = 2000;

constexpr std::array<float, 16> k_e2m1_f32 = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

struct AlignedBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    AlignedBuffer() noexcept = default;
    explicit AlignedBuffer(std::size_t n_bytes) {
        if (n_bytes > 0) {
            ptr = os::alloc_aligned(n_bytes, 64);
            bytes = n_bytes;
        }
    }
    ~AlignedBuffer() noexcept {
        if (ptr != nullptr) os::free_aligned(ptr);
    }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), bytes(std::exchange(other.bytes, 0)) {}
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr != nullptr) os::free_aligned(ptr);
            ptr = std::exchange(other.ptr, nullptr);
            bytes = std::exchange(other.bytes, 0);
        }
        return *this;
    }

    template <class T>
    T* as() noexcept {
        return static_cast<T*>(ptr);
    }
    template <class T>
    const T* as() const noexcept {
        return static_cast<const T*>(ptr);
    }
};

float round_bf16_host(float x) noexcept { return bf16_to_f32(f32_to_bf16(x)); }

struct alignas(64) ExpertEpochState {
    std::atomic<int> gu_left{0};
    std::atomic<uint8_t> ready{0};
    int expert_id = -1;
    int pair_count = 0;
    int pair_indices[k_spill_max_decode_rows]{};
    int row_indices[k_spill_max_decode_rows]{};
};

struct alignas(64) WorkerScratch {
    AlignedBuffer x_bf16_buf;
    AlignedBuffer x_f32_buf;
    AlignedBuffer temp_gu_buf;
    AlignedBuffer temp_down_buf;
};

void dispatch_matvec_bf16(CpuMoeIsa isa, const uint8_t* w_base, int row_begin, int row_end,
                          int cols, const uint16_t* x_bf16, int nt, float* y_out,
                          int y_stride) noexcept {
    if (isa == CpuMoeIsa::avx512_bf16) {
        detail::mxfp4_matvec_avx512_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out,
                                         y_stride);
    } else {
        detail::mxfp4_matvec_scalar_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out,
                                         y_stride);
    }
}

void dispatch_matvec_f32(CpuMoeIsa isa, const uint8_t* w_base, int row_begin, int row_end, int cols,
                         const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    if (isa == CpuMoeIsa::avx512_vnni) {
        detail::mxfp4_matvec_avx512_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out,
                                        y_stride);
    } else if (isa == CpuMoeIsa::avx2) {
        detail::mxfp4_matvec_avx2(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
    } else {
        detail::mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out,
                                        y_stride);
    }
}

void eval_up_act_row_scalar(kernels::UpActMode mode, const float* gate, const float* up, int count,
                            float swiglu_limit, float act_clamp, float* dst) noexcept {
    if (mode == kernels::UpActMode::nongated_sqrelu_tanh) {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(eval_up_act_host(mode, gate[c], 0.0f, swiglu_limit, act_clamp));
        }
    } else if (mode == kernels::UpActMode::gated_interleaved ||
               mode == kernels::UpActMode::gated_interleaved_softcap) {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(
                eval_up_act_host(mode, gate[2 * c], gate[2 * c + 1], swiglu_limit, act_clamp));
        }
    } else {
        for (int c = 0; c < count; ++c) {
            dst[c] =
                round_bf16_host(eval_up_act_host(mode, gate[c], up[c], swiglu_limit, act_clamp));
        }
    }
}

}  // namespace

LayerLruState::LayerLruState(int experts, int slots, LruPolicyConfig cfg) {
    reset(experts, slots, cfg);
}

void LayerLruState::reset(int experts, int slots, LruPolicyConfig cfg) {
    SEPPIA_CHECK(experts >= 0 && slots >= 0, "LayerLruState::reset: negative count");
    experts_ = experts;
    capacity_slots_ = slots;
    live_slots_ = slots;
    cfg_ = cfg;
    stamp_clock_ = 0;
    tokens_seen_ = 0;
    next_use_decay_tokens_ =
        cfg_.use_half_life_tokens > 0 ? static_cast<uint64_t>(cfg_.use_half_life_tokens) : 0;
    next_victim_decay_tokens_ =
        cfg_.victim_half_life_tokens > 0 ? static_cast<uint64_t>(cfg_.victim_half_life_tokens) : 0;
    is_dirty_ = true;
    promo_in_flight_ = false;
    has_spec_snapshot_ = false;

    expert_to_slot_.assign(static_cast<std::size_t>(experts_), -1);
    slot_to_expert_.assign(static_cast<std::size_t>(capacity_slots_), -1);
    slot_state_.assign(static_cast<std::size_t>(capacity_slots_), SlotState::empty);
    slot_stamp_.assign(static_cast<std::size_t>(capacity_slots_), 0);
    slot_looks_.assign(static_cast<std::size_t>(capacity_slots_), 0);
    use_count_.assign(static_cast<std::size_t>(experts_), 0);
    scratch_in_window_.assign(static_cast<std::size_t>(experts_), 0);
}

void LayerLruState::seed_initial(int live_slots) {
    const int clamped = std::clamp(live_slots, 0, capacity_slots_);
    live_slots_ = clamped;
    const int n = std::min(live_slots_, experts_);
    std::vector<int32_t> initial(static_cast<std::size_t>(n));
    for (int s = 0; s < n; ++s) initial[static_cast<std::size_t>(s)] = s;
    seed_experts(initial);
}

void LayerLruState::seed_experts(std::span<const int32_t> experts) {
    std::fill(expert_to_slot_.begin(), expert_to_slot_.end(), -1);
    std::fill(slot_to_expert_.begin(), slot_to_expert_.end(), -1);
    std::fill(slot_state_.begin(), slot_state_.end(), SlotState::empty);
    std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0);
    std::fill(slot_looks_.begin(), slot_looks_.end(), 0);
    promo_in_flight_ = false;
    int slot = 0;
    for (int32_t e : experts) {
        if (slot >= live_slots_) break;
        if (e < 0 || e >= experts_) continue;
        const auto eu = static_cast<std::size_t>(e);
        if (expert_to_slot_[eu] >= 0) continue;
        const auto su = static_cast<std::size_t>(slot);
        expert_to_slot_[eu] = slot;
        slot_to_expert_[su] = e;
        slot_state_[su] = SlotState::resident;
        slot_stamp_[su] = ++stamp_clock_;
        slot_looks_[su] = 1;
        ++slot;
    }
    is_dirty_ = true;
}

void LayerLruState::resize_live_slots(int new_live_slots) {
    const int clamped = std::clamp(new_live_slots, 0, capacity_slots_);
    if (clamped < live_slots_) {
        for (int s = clamped; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const int e = slot_to_expert_[su];
            if (e >= 0 && e < experts_ && expert_to_slot_[static_cast<std::size_t>(e)] == s) {
                expert_to_slot_[static_cast<std::size_t>(e)] = -1;
            }
            slot_to_expert_[su] = -1;
            slot_state_[su] = SlotState::empty;
            slot_stamp_[su] = 0;
            slot_looks_[su] = 0;
        }
        is_dirty_ = true;
    }
    live_slots_ = clamped;
    promo_in_flight_ = false;
    for (int s = 0; s < live_slots_; ++s) {
        if (slot_state_[static_cast<std::size_t>(s)] == SlotState::in_flight) {
            promo_in_flight_ = true;
            break;
        }
    }
}

void LayerLruState::begin_spec_window() {
    has_spec_snapshot_ = true;
    snap_stamp_clock_ = stamp_clock_;
    snap_tokens_seen_ = tokens_seen_;
    snap_next_use_decay_tokens_ = next_use_decay_tokens_;
    snap_next_victim_decay_tokens_ = next_victim_decay_tokens_;
    snap_slot_stamp_ = slot_stamp_;
    snap_slot_looks_ = slot_looks_;
    snap_use_count_ = use_count_;
}

void LayerLruState::advance_decay_and_stamp(int rows, int top_k, std::span<const int32_t> ids,
                                            bool allow_claims, int layer_id,
                                            std::vector<PromoClaim>* claims_out) {
    if (rows <= 0 || top_k <= 0 || experts_ <= 0) return;
    const std::size_t total_pairs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(top_k);
    SEPPIA_CHECK(ids.size() >= total_pairs, "LayerLruState: ids span smaller than rows * top_k");

    tokens_seen_ += static_cast<uint64_t>(rows);
    if (cfg_.use_half_life_tokens > 0 && next_use_decay_tokens_ > 0) {
        while (tokens_seen_ >= next_use_decay_tokens_) {
            for (int& c : use_count_) c >>= 1;
            next_use_decay_tokens_ += static_cast<uint64_t>(cfg_.use_half_life_tokens);
        }
    }
    if (cfg_.victim_half_life_tokens > 0 && next_victim_decay_tokens_ > 0) {
        while (tokens_seen_ >= next_victim_decay_tokens_) {
            for (int s = 0; s < live_slots_; ++s) {
                slot_looks_[static_cast<std::size_t>(s)] >>= 1;
            }
            next_victim_decay_tokens_ += static_cast<uint64_t>(cfg_.victim_half_life_tokens);
        }
    }

    std::fill(scratch_in_window_.begin(), scratch_in_window_.end(), 0);
    for (std::size_t i = 0; i < total_pairs; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && e < experts_) scratch_in_window_[static_cast<std::size_t>(e)] = 1;
    }

    const int max_claims =
        (cfg_.max_claims_per_row > 0)
            ? static_cast<int>(std::min<int64_t>(
                  static_cast<int64_t>(rows) * static_cast<int64_t>(cfg_.max_claims_per_row),
                  std::numeric_limits<int>::max()))
            : 0;
    int emitted = 0;

    for (std::size_t i = 0; i < total_pairs; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= experts_) continue;
        const auto eu = static_cast<std::size_t>(e);
        if (scratch_in_window_[eu] == 2) continue;
        scratch_in_window_[eu] = 2;

        use_count_[eu] = std::min(cfg_.look_cap, use_count_[eu] + 1);
        const int slot = expert_to_slot_[eu];
        if (slot >= 0 && slot < live_slots_) {
            const auto su = static_cast<std::size_t>(slot);
            slot_stamp_[su] = ++stamp_clock_;
            slot_looks_[su] = std::min(cfg_.look_cap, slot_looks_[su] + 1);
            continue;
        }

        if (!allow_claims || promo_in_flight_ || live_slots_ <= 0 || claims_out == nullptr) {
            continue;
        }
        if (emitted >= max_claims || use_count_[eu] < cfg_.admit_uses) continue;

        bool already_in_flight = false;
        for (int s = 0; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (slot_state_[su] == SlotState::in_flight && slot_to_expert_[su] == e) {
                already_in_flight = true;
                break;
            }
        }
        if (already_in_flight) continue;

        int best_slot = -1;
        for (int s = 0; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (slot_state_[su] == SlotState::in_flight) continue;
            if (slot_state_[su] == SlotState::empty) {
                best_slot = s;
                break;
            }
            const int cur_e = slot_to_expert_[su];
            if (cur_e >= 0 && cur_e < experts_ &&
                scratch_in_window_[static_cast<std::size_t>(cur_e)] != 0) {
                continue;
            }
            if (best_slot < 0) {
                best_slot = s;
                continue;
            }
            const auto bu = static_cast<std::size_t>(best_slot);
            if (slot_looks_[su] < slot_looks_[bu] ||
                (slot_looks_[su] == slot_looks_[bu] && slot_stamp_[su] < slot_stamp_[bu])) {
                best_slot = s;
            }
        }
        if (best_slot < 0) continue;

        const auto bu = static_cast<std::size_t>(best_slot);
        if (slot_state_[bu] != SlotState::empty &&
            use_count_[eu] < slot_looks_[bu] + cfg_.admit_margin) {
            continue;
        }

        const int evicted = (slot_state_[bu] == SlotState::resident) ? slot_to_expert_[bu] : -1;
        if (evicted >= 0 && evicted < experts_) {
            expert_to_slot_[static_cast<std::size_t>(evicted)] = -1;
        }
        slot_to_expert_[bu] = e;
        slot_state_[bu] = SlotState::in_flight;
        slot_looks_[bu] = 0;
        slot_stamp_[bu] = ++stamp_clock_;
        is_dirty_ = true;
        ++emitted;
        claims_out->push_back(PromoClaim{
            .layer = layer_id,
            .new_expert = e,
            .evicted_expert = evicted,
            .dst_slot = best_slot,
        });
    }
    if (emitted > 0) promo_in_flight_ = true;
}

void LayerLruState::observe_window(int rows, int top_k, std::span<const int32_t> ids, int layer_id,
                                   std::vector<PromoClaim>& claims_out) {
    advance_decay_and_stamp(rows, top_k, ids, !promo_in_flight_, layer_id, &claims_out);
}

void LayerLruState::land_claim(const PromoClaim& claim) {
    if (claim.dst_slot < 0 || claim.dst_slot >= live_slots_ || claim.new_expert < 0 ||
        claim.new_expert >= experts_) {
        return;
    }
    const auto su = static_cast<std::size_t>(claim.dst_slot);
    if (slot_state_[su] == SlotState::in_flight && slot_to_expert_[su] == claim.new_expert) {
        slot_state_[su] = SlotState::resident;
        expert_to_slot_[static_cast<std::size_t>(claim.new_expert)] = claim.dst_slot;
        slot_stamp_[su] = ++stamp_clock_;
        slot_looks_[su] =
            std::max(1, std::min(cfg_.look_cap, use_count_[static_cast<std::size_t>(claim.new_expert)]));
        is_dirty_ = true;
    }
    promo_in_flight_ = false;
    for (int s = 0; s < live_slots_; ++s) {
        if (slot_state_[static_cast<std::size_t>(s)] == SlotState::in_flight) {
            promo_in_flight_ = true;
            break;
        }
    }
}

void LayerLruState::cancel_in_flight() {
    for (int s = 0; s < live_slots_; ++s) {
        const auto su = static_cast<std::size_t>(s);
        if (slot_state_[su] == SlotState::in_flight) {
            slot_state_[su] = SlotState::empty;
            slot_to_expert_[su] = -1;
            slot_looks_[su] = 0;
            is_dirty_ = true;
        }
    }
    promo_in_flight_ = false;
}

void LayerLruState::settle_accepted(int accepted_rows, int top_k, std::span<const int32_t> ids,
                                    int layer_id, std::vector<PromoClaim>* claims_out) {
    if (has_spec_snapshot_) {
        stamp_clock_ = snap_stamp_clock_;
        tokens_seen_ = snap_tokens_seen_;
        next_use_decay_tokens_ = snap_next_use_decay_tokens_;
        next_victim_decay_tokens_ = snap_next_victim_decay_tokens_;
        slot_stamp_ = snap_slot_stamp_;
        slot_looks_ = snap_slot_looks_;
        use_count_ = snap_use_count_;
        has_spec_snapshot_ = false;
    }
    if (accepted_rows > 0 && top_k > 0) {
        const bool allow_claims = (claims_out != nullptr && !promo_in_flight_);
        advance_decay_and_stamp(accepted_rows, top_k, ids, allow_claims, layer_id, claims_out);
    }
}

SlotState LayerLruState::slot_state(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return SlotState::empty;
    return slot_state_[static_cast<std::size_t>(slot)];
}

int LayerLruState::slot_to_expert(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return -1;
    return slot_to_expert_[static_cast<std::size_t>(slot)];
}

uint64_t LayerLruState::slot_stamp(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return 0;
    return slot_stamp_[static_cast<std::size_t>(slot)];
}

int LayerLruState::slot_looks(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return 0;
    return slot_looks_[static_cast<std::size_t>(slot)];
}

int LayerLruState::use_count(int expert) const noexcept {
    if (expert < 0 || expert >= experts_) return 0;
    return use_count_[static_cast<std::size_t>(expert)];
}

void compute_pe128_scores(int experts, int tokens, int top_k, std::span<const int32_t> ids,
                          std::vector<float>& scores_out) {
    scores_out.assign(static_cast<std::size_t>(std::max(0, experts)), 0.0f);
    if (experts <= 0 || tokens <= 0 || top_k <= 0) return;
    const std::size_t need = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    SEPPIA_CHECK(ids.size() >= need, "compute_pe128_scores: ids span too small");
    for (int t = 0; t < tokens; ++t) {
        const float weight = std::exp2(-static_cast<float>(tokens - 1 - t) / 128.0f);
        const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = ids[row_off + static_cast<std::size_t>(k)];
            if (e >= 0 && e < experts) {
                scores_out[static_cast<std::size_t>(e)] += weight;
            }
        }
    }
}

std::vector<int32_t> rank_experts_pe128(std::span<const float> scores, int limit) {
    std::vector<int32_t> out;
    if (limit <= 0 || scores.empty()) return out;
    out.reserve(scores.size());
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (scores[i] > 0.0f) out.push_back(static_cast<int32_t>(i));
    }
    const std::size_t keep = std::min(out.size(), static_cast<std::size_t>(limit));
    std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(keep), out.end(),
                      [&](int32_t a, int32_t b) {
                          const float sa = scores[static_cast<std::size_t>(a)];
                          const float sb = scores[static_cast<std::size_t>(b)];
                          if (sa != sb) return sa > sb;
                          return a < b;
                      });
    out.resize(keep);
    return out;
}

ExpertPoolPlan plan_expert_pool(const os::CpuTopology& topo, int gpu_numa_node,
                                std::size_t host_expert_bytes, std::size_t gpu_numa_free_bytes,
                                bool is_gpu_numa_allowed) noexcept {
    ExpertPoolPlan plan{};
    const int usable = std::max(1, topo.usable_physical_cores);
    int n = std::max(1, usable - 1);
    if (n >= 16) --n;
    const bool is_hybrid = topo.perf_cores > 0 && topo.eff_cores > 0;
    if (is_hybrid) {
        const int hybrid_cap = std::max(1, topo.perf_cores - 1 + topo.eff_cores / 2);
        n = std::min(n, hybrid_cap);
    }
    if (topo.cgroup_cpu_quota > 0) {
        n = std::min(n, std::max(1, topo.cgroup_cpu_quota - 1));
    }
    n = std::clamp(n, 1, k_max_pool_workers);
    plan.worker_count = n;

    std::vector<const os::CpuL3Group*> selected_groups;
    const bool can_pin_numa = topo.numa_node_count > 1 && gpu_numa_node >= 0 &&
                              is_gpu_numa_allowed && gpu_numa_free_bytes >= host_expert_bytes;
    if (can_pin_numa) {
        int local_cores = 0;
        std::vector<const os::CpuL3Group*> local_groups;
        for (const os::CpuL3Group& g : topo.l3_groups) {
            if (g.numa_node == gpu_numa_node && !g.physical_cpu_ids.empty()) {
                local_groups.push_back(&g);
                local_cores += static_cast<int>(g.physical_cpu_ids.size());
            }
        }
        if (local_cores >= n) {
            plan.is_numa_pinned = true;
            plan.pinned_numa_node = gpu_numa_node;
            selected_groups = std::move(local_groups);
        }
    }

    if (selected_groups.empty() && !is_hybrid) {
        for (const os::CpuL3Group& g : topo.l3_groups) {
            if (!g.physical_cpu_ids.empty()) selected_groups.push_back(&g);
        }
    }

    if (selected_groups.size() >= 2u && !is_hybrid) {
        std::size_t min_l3 = std::numeric_limits<std::size_t>::max();
        std::size_t max_l3 = 0;
        int total_group_cores = 0;
        for (const os::CpuL3Group* g : selected_groups) {
            min_l3 = std::min(min_l3, g->l3_size_bytes);
            max_l3 = std::max(max_l3, g->l3_size_bytes);
            total_group_cores += static_cast<int>(g->physical_cpu_ids.size());
        }
        if (min_l3 > 0 && max_l3 > min_l3) {
            std::vector<const os::CpuL3Group*> large_groups;
            int large_cores = 0;
            for (const os::CpuL3Group* g : selected_groups) {
                if (g->l3_size_bytes == max_l3) {
                    large_groups.push_back(g);
                    large_cores += static_cast<int>(g->physical_cpu_ids.size());
                }
            }
            if (large_cores >= 4 && large_cores * 2 >= total_group_cores) {
                selected_groups = std::move(large_groups);
                n = std::clamp(std::min(n, large_cores), 1, k_max_pool_workers);
                plan.worker_count = n;
            }
        }
    }

    plan.worker_cpu_sets.resize(static_cast<std::size_t>(n));
    if (!selected_groups.empty()) {
        std::vector<std::size_t> cursor(selected_groups.size(), 0);
        for (int w = 0; w < n; ++w) {
            const std::size_t start_g = static_cast<std::size_t>(w) % selected_groups.size();
            for (std::size_t off = 0; off < selected_groups.size(); ++off) {
                const std::size_t gi = (start_g + off) % selected_groups.size();
                const auto& ids = selected_groups[gi]->physical_cpu_ids;
                if (cursor[gi] < ids.size()) {
                    plan.worker_cpu_sets[static_cast<std::size_t>(w)] = {ids[cursor[gi]++]};
                    break;
                }
            }
            if (plan.worker_cpu_sets[static_cast<std::size_t>(w)].empty()) {
                plan.worker_cpu_sets[static_cast<std::size_t>(w)] =
                    selected_groups[start_g]->physical_cpu_ids;
            }
        }
    }
    return plan;
}

int compute_crossover_tokens(const CrossoverInput& in) noexcept {
    constexpr int k_min_cross = 32;
    constexpr int k_max_cross = 2048;
    if (in.pcie_h2d_gbps <= 0.0 || in.cpu_gflops <= 0.0 || in.experts <= 0 || in.top_k <= 0 ||
        in.hidden <= 0 || in.expert_slab_bytes == 0 || in.eff_bytes_per_weight <= 0.0) {
        return 64;
    }
    if (in.dram_gbps < 0.85 * in.pcie_h2d_gbps) return 64;
    const double alpha = std::clamp(in.hit_rate, 0.0, 1.0);
    const double hbm_term = (in.hbm_gbps > 0.0) ? ((1.0 - alpha) / in.hbm_gbps) : 0.0;
    const double num = (1.0 / in.pcie_h2d_gbps) + hbm_term;
    const double den = (2.0 / (in.eff_bytes_per_weight * in.cpu_gflops)) +
                       (6.0 * static_cast<double>(in.hidden)) /
                           (static_cast<double>(in.expert_slab_bytes) * in.pcie_h2d_gbps);
    if (den <= 0.0 || !std::isfinite(num / den)) return 64;
    const double m_cross = num / den;
    const double raw = (static_cast<double>(in.experts) / static_cast<double>(in.top_k)) * m_cross;
    if (!std::isfinite(raw)) return k_max_cross;
    return std::clamp(static_cast<int>(std::floor(raw)), k_min_cross, k_max_cross);
}

CpuMoeIsa select_cpu_moe_isa(const os::CpuFeatures& features, int rows) noexcept {
    (void)rows;
#if defined(__x86_64__) || defined(_M_X64)
    if (features.has_avx512f && features.has_avx512bw && features.has_avx512vl &&
        features.has_avx512dq) {
        if (features.has_avx512_bf16 && features.has_avx512_vbmi) {
            return CpuMoeIsa::avx512_bf16;
        }
        if (features.has_avx512_vnni) return CpuMoeIsa::avx512_vnni;
    }
    if (features.has_avx2 && features.has_fma) {
        return CpuMoeIsa::avx2;
    }
#else
    (void)features;
#endif
    return CpuMoeIsa::scalar;
}

std::pair<int, int> partition_rows_quarter_tail(int total_rows, int parts, int part_idx) noexcept {
    if (total_rows <= 0) return {0, 0};
    if (parts <= 1) return {0, total_rows};
    const int clamped_idx = std::clamp(part_idx, 0, parts - 1);
    const int tail_parts = std::max(1, parts / 4);
    const int head_parts = parts - tail_parts;
    const int64_t total_w = static_cast<int64_t>(2) * head_parts + tail_parts;
    const int64_t w0 = (clamped_idx <= head_parts)
                           ? (static_cast<int64_t>(2) * clamped_idx)
                           : (static_cast<int64_t>(2) * head_parts + (clamped_idx - head_parts));
    const int64_t w1 = w0 + ((clamped_idx < head_parts) ? 2 : 1);
    const int r0 = static_cast<int>((static_cast<int64_t>(total_rows) * w0) / total_w);
    const int r1 = (clamped_idx + 1 == parts)
                       ? total_rows
                       : static_cast<int>((static_cast<int64_t>(total_rows) * w1) / total_w);
    return {r0, r1};
}

void convert_row_bf16(const float* src, int cols, uint16_t* dst) noexcept {
    for (int i = 0; i < cols; ++i) dst[i] = f32_to_bf16(src[i]);
}

float eval_up_act_host(kernels::UpActMode mode, float gate, float up, float swiglu_limit,
                       float act_clamp) noexcept {
    if (mode == kernels::UpActMode::nongated_sqrelu_tanh) {
        const float x = round_bf16_host(gate);
        if (x <= 0.0f) return 0.0f;
        const float t = act_clamp > 0.0f ? (act_clamp * std::tanh(x / act_clamp)) : x;
        const float r = t > 0.0f ? t : 0.0f;
        return std::isnan(gate) ? gate : (r * r);
    }
    const float g_bf = round_bf16_host(gate);
    const float u_bf = round_bf16_host(up);
    if (mode == kernels::UpActMode::gated_interleaved_softcap ||
        mode == kernels::UpActMode::gated_split_softcap) {
        const float sig = 1.0f / (1.0f + std::exp(-g_bf));
        return ((std::tanh(g_bf * 0.25f) * 4.0f) * sig) * (std::tanh(u_bf * 0.04f) * 25.0f);
    }
    const float g = swiglu_limit > 0.0f ? std::min(g_bf, swiglu_limit) : g_bf;
    const float u =
        swiglu_limit > 0.0f ? std::max(-swiglu_limit, std::min(u_bf, swiglu_limit)) : u_bf;
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (g * sig) * u;
}

namespace detail {

void mxfp4_matvec_scalar_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        for (int r = row_begin; r < row_end; ++r) {
            const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = w_row + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc = ue8m0_to_f32(blk[0]);
                const uint8_t* qs = blk + 1;
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const uint16_t* xt =
                        x_bf16 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    float dot = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dot += k_e2m1_f32[byte & 0x0Fu] * bf16_to_f32(xt[j]);
                        dot += k_e2m1_f32[byte >> 4] * bf16_to_f32(xt[j + 16]);
                    }
                    acc[dt] += dot * sc;
                }
            }
            const int local_r = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + local_r] = acc[dt];
            }
        }
    }
}

void mxfp4_matvec_scalar_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        for (int r = row_begin; r < row_end; ++r) {
            const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = w_row + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc = k_e8m0_lut[blk[0]];
                const uint8_t* qs = blk + 1;
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const float* xt = x_f32 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    float dot = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dot += k_e2m1_f32[byte & 0x0Fu] * xt[j];
                        dot += k_e2m1_f32[byte >> 4] * xt[j + 16];
                    }
                    acc[dt] += dot * sc;
                }
            }
            const int local_r = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + local_r] = acc[dt];
            }
        }
    }
}

#if !defined(__x86_64__) && !defined(_M_X64)
void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
}

void mxfp4_matvec_avx512_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
}

void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    mxfp4_matvec_scalar_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out, y_stride);
}

void eval_up_act_row_avx2(kernels::UpActMode mode, const float* gate, const float* up, int count,
                          float swiglu_limit, float act_clamp, float* dst) noexcept {
    eval_up_act_row_scalar(mode, gate, up, count, swiglu_limit, act_clamp, dst);
}
#endif

bool warm_down_until_ready(const uint8_t* ptr, std::size_t bytes,
                           const std::atomic<uint8_t>& ready,
                           const std::atomic<uint8_t>& epoch_abort) noexcept {
    std::size_t off = 0;
    uint8_t sink = 0;
    while (ready.load(std::memory_order_acquire) == 0) {
        if (epoch_abort.load(std::memory_order_acquire) != 0) return false;
        if (ptr != nullptr && off < bytes) {
            const std::size_t end = std::min(bytes, off + std::size_t{4096});
            for (; off < end; off += 64) {
                sink ^= *static_cast<const volatile uint8_t*>(ptr + off);
            }
        } else {
            os::cpu_relax();
        }
    }
    (void)sink;
    return epoch_abort.load(std::memory_order_acquire) == 0;
}

}  // namespace detail

HostComputeProbe probe_host_compute(int worker_count) {
    const int n_workers = std::clamp(worker_count, 1, k_max_pool_workers);
    constexpr std::size_t k_dram_bytes = std::size_t{16} << 20;
    AlignedBuffer dram_buf(k_dram_bytes);
    auto* dram_u64 = dram_buf.as<uint64_t>();
    const std::size_t n_u64 = k_dram_bytes / sizeof(uint64_t);
    for (std::size_t i = 0; i < n_u64; ++i) dram_u64[i] = i * 0x9E3779B97F4A7C15ULL;

    std::atomic<uint64_t> sink{0};
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() {
                const std::size_t beg = (n_u64 * static_cast<std::size_t>(w)) / n_workers;
                const std::size_t end = (n_u64 * static_cast<std::size_t>(w + 1)) / n_workers;
                uint64_t acc = 0;
                for (std::size_t i = beg; i < end; i += 8) acc += dram_u64[i];
                sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (std::thread& th : threads) th.join();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double dram_s =
        std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());

    constexpr int k_probe_rows = 512;
    constexpr int k_probe_cols = 512;
    constexpr int k_probe_nt = 8;
    const int nblocks = k_probe_cols / k_mxfp4_qk;
    const std::size_t w_bytes =
        static_cast<std::size_t>(k_probe_rows) * nblocks * k_mxfp4_block_bytes;
    AlignedBuffer w_buf(w_bytes);
    auto* w_ptr = w_buf.as<uint8_t>();
    for (std::size_t i = 0; i < w_bytes; ++i) {
        w_ptr[i] = ((i % k_mxfp4_block_bytes) == 0) ? uint8_t{127} : uint8_t{0x35};
    }

    AlignedBuffer x_f32_buf(static_cast<std::size_t>(k_probe_nt) * k_probe_cols * sizeof(float));
    AlignedBuffer x_bf16_buf(
        static_cast<std::size_t>(k_probe_nt) * k_probe_cols * sizeof(uint16_t));
    AlignedBuffer y_buf(static_cast<std::size_t>(k_probe_nt) * k_probe_rows * sizeof(float));
    for (int i = 0; i < k_probe_nt * k_probe_cols; ++i) {
        x_f32_buf.as<float>()[i] = 0.05f * static_cast<float>((i & 15) - 7);
    }
    for (int t = 0; t < k_probe_nt; ++t) {
        convert_row_bf16(x_f32_buf.as<float>() + static_cast<std::size_t>(t) * k_probe_cols,
                         k_probe_cols,
                         x_bf16_buf.as<uint16_t>() + static_cast<std::size_t>(t) * k_probe_cols);
    }

    const CpuMoeIsa isa = select_cpu_moe_isa(os::probe_cpu_features(), k_probe_nt);
    constexpr int k_iters = 4;
    const auto c0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() {
                const int r0 = (k_probe_rows * w) / n_workers;
                const int r1 = (k_probe_rows * (w + 1)) / n_workers;
                if (r0 >= r1) return;
                for (int it = 0; it < k_iters; ++it) {
                    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::scalar) {
                        dispatch_matvec_bf16(isa, w_ptr, r0, r1, k_probe_cols,
                                             x_bf16_buf.as<uint16_t>(), k_probe_nt,
                                             y_buf.as<float>() + r0, k_probe_rows);
                    } else {
                        dispatch_matvec_f32(isa, w_ptr, r0, r1, k_probe_cols,
                                            x_f32_buf.as<float>(), k_probe_nt,
                                            y_buf.as<float>() + r0, k_probe_rows);
                    }
                }
            });
        }
        for (std::thread& th : threads) th.join();
    }
    const auto c1 = std::chrono::steady_clock::now();
    const double compute_s =
        std::max(1e-6, std::chrono::duration<double>(c1 - c0).count());
    const double flops = 2.0 * static_cast<double>(k_probe_rows) *
                         static_cast<double>(k_probe_cols) * static_cast<double>(k_probe_nt) *
                         static_cast<double>(k_iters);
    HostComputeProbe out{};
    out.dram_gbps = (static_cast<double>(k_dram_bytes) / 1e9) / dram_s;
    out.cpu_gflops = (flops / 1e9) / compute_s;
    dram_buf = AlignedBuffer{};
    os::trim_heap();
    return out;
}

struct alignas(64) ExpertPool::Impl {
    int worker_count = 1;
    int max_hidden = 0;
    int max_inter = 0;
    int max_decode_rows = 0;
    int max_pairs = 0;
    os::CpuFeatures features{};
    std::optional<CpuMoeIsa> forced_isa;

    std::vector<std::thread> workers;
    std::vector<WorkerScratch> scratches;

    std::vector<ExpertEpochState> expert_states;
    AlignedBuffer x_bf16_all;
    AlignedBuffer act_f32_all;
    AlignedBuffer act_bf16_all;

    struct EpochJob {
        kernels::Expert host_expert{};
        kernels::MoeShape shape{};
        std::size_t w13_stride_bytes = 0;
        std::size_t w2_stride_bytes = 0;
        int rows = 0;
        int n_missed = 0;
        int pg = 1;
        int pd = 1;
        int total_tasks = 0;
        CpuMoeIsa isa = CpuMoeIsa::scalar;
        bool use_avx2_act = false;
        const float* x_host = nullptr;
        float* out_host = nullptr;
    };

    struct alignas(64) WakeLine {
        std::atomic<uint64_t> generation{0};
        std::atomic<uint32_t> sleeping_workers{0};
        std::atomic<bool> stop{false};
    };

    struct alignas(64) JobLine {
        EpochJob job{};
    };

    struct alignas(64) TicketLine {
        std::atomic<int> next_task{0};
    };

    struct alignas(64) DoneLine {
        std::atomic<int> remaining_workers{0};
        std::atomic<uint64_t> done_generation{0};
        std::atomic<bool> caller_sleeping{false};
        std::atomic<uint8_t> epoch_abort{0};
    };

    struct alignas(64) SleepSync {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
    };

    WakeLine wake_line{};
    JobLine job_line{};
    TicketLine ticket_line{};
    DoneLine done_line{};
    SleepSync sleep_sync{};
    std::mutex err_mu;
    std::exception_ptr epoch_err;

    Impl(const ExpertPoolPlan& plan, int mh, int mi, int mr, int mk, std::optional<CpuMoeIsa> fisa)
        : worker_count(std::clamp(plan.worker_count, 1, k_max_pool_workers)),
          max_hidden(std::max(32, mh)),
          max_inter(std::max(32, mi)),
          max_decode_rows(std::clamp(mr, 1, k_spill_max_decode_rows)),
          max_pairs(std::max(1, max_decode_rows * std::max(1, mk))),
          features(os::probe_cpu_features()),
          forced_isa(fisa),
          scratches(static_cast<std::size_t>(worker_count + 1)),
          expert_states(static_cast<std::size_t>(max_pairs)),
          x_bf16_all(static_cast<std::size_t>(max_decode_rows) * max_hidden * sizeof(uint16_t)),
          act_f32_all(static_cast<std::size_t>(max_pairs) * max_inter * sizeof(float)),
          act_bf16_all(static_cast<std::size_t>(max_pairs) * max_inter * sizeof(uint16_t)) {
        const int max_dim = std::max(max_hidden, max_inter);
        for (int w = 0; w <= worker_count; ++w) {
            WorkerScratch& ws = scratches[static_cast<std::size_t>(w)];
            ws.x_bf16_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * max_dim *
                                          sizeof(uint16_t));
            ws.x_f32_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * max_dim *
                                         sizeof(float));
            ws.temp_gu_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * 2u *
                                           max_inter * sizeof(float));
            ws.temp_down_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) *
                                             max_hidden * sizeof(float));
        }

        workers.reserve(static_cast<std::size_t>(worker_count));
        for (int w = 0; w < worker_count; ++w) {
            std::vector<int> cpu_set;
            if (static_cast<std::size_t>(w) < plan.worker_cpu_sets.size()) {
                cpu_set = plan.worker_cpu_sets[static_cast<std::size_t>(w)];
            }
            workers.emplace_back([this, w, cpus = std::move(cpu_set)]() {
                if (!cpus.empty()) (void)os::pin_current_thread(cpus);
                worker_loop(w);
            });
        }
        os::trim_heap();
    }

    ~Impl() noexcept {
        {
            std::lock_guard lk(sleep_sync.mu);
            wake_line.stop.store(true, std::memory_order_seq_cst);
        }
        sleep_sync.cv_work.notify_all();
        for (std::thread& th : workers) {
            if (th.joinable()) th.join();
        }
    }

    CpuMoeIsa resolve_isa(int rows) const noexcept {
        return forced_isa.value_or(select_cpu_moe_isa(features, rows));
    }

    void apply_up_act_row(kernels::UpActMode act_mode, const float* gate, const float* up,
                          int count, float* dst) const noexcept {
        const EpochJob& job = job_line.job;
        if (job.use_avx2_act) {
            detail::eval_up_act_row_avx2(act_mode, gate, up, count, job.shape.swiglu_limit,
                                         job.shape.act_clamp, dst);
        } else {
            eval_up_act_row_scalar(act_mode, gate, up, count, job.shape.swiglu_limit,
                                   job.shape.act_clamp, dst);
        }
    }

    void run_gate_up_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        ExpertEpochState& st = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = st.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts,
                     "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w13 != nullptr, "ExpertPool: null host w13 pointer");

        const auto [c0, c1] = partition_rows_quarter_tail(job.shape.inter, job.pg, part_idx);
        const int chunk_cols = c1 - c0;
        if (chunk_cols > 0) {
            WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
            const auto* w13_e = static_cast<const uint8_t*>(job.host_expert.w13) +
                                static_cast<std::size_t>(e) * job.w13_stride_bytes;
            const kernels::UpActMode act_mode =
                kernels::resolve_up_act_mode(job.host_expert.gate_up, job.shape);
            const bool is_bf16_path =
                (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);

            for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
                const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
                const uint16_t* x_bf16_ptr = nullptr;
                const float* x_f32_ptr = nullptr;
                if (is_bf16_path) {
                    if (nt == 1) {
                        x_bf16_ptr = x_bf16_all.as<uint16_t>() +
                                     static_cast<std::size_t>(st.row_indices[p0]) *
                                         job.shape.hidden;
                    } else {
                        auto* x_tile = ws.x_bf16_buf.as<uint16_t>();
                        for (int t = 0; t < nt; ++t) {
                            const int row_id = st.row_indices[p0 + t];
                            std::memcpy(
                                x_tile + static_cast<std::size_t>(t) * job.shape.hidden,
                                x_bf16_all.as<uint16_t>() +
                                    static_cast<std::size_t>(row_id) * job.shape.hidden,
                                static_cast<std::size_t>(job.shape.hidden) * sizeof(uint16_t));
                        }
                        x_bf16_ptr = x_tile;
                    }
                } else {
                    if (nt == 1) {
                        x_f32_ptr = job.x_host +
                                    static_cast<std::size_t>(st.row_indices[p0]) * job.shape.hidden;
                    } else {
                        auto* x_tile = ws.x_f32_buf.as<float>();
                        for (int t = 0; t < nt; ++t) {
                            const int row_id = st.row_indices[p0 + t];
                            std::memcpy(x_tile + static_cast<std::size_t>(t) * job.shape.hidden,
                                        job.x_host +
                                            static_cast<std::size_t>(row_id) * job.shape.hidden,
                                        static_cast<std::size_t>(job.shape.hidden) * sizeof(float));
                        }
                        x_f32_ptr = x_tile;
                    }
                }

                float* gu_tmp = ws.temp_gu_buf.as<float>();
                if (job.host_expert.gate_up == kernels::GateUpLayout::nongated) {
                    if (is_bf16_path) {
                        dispatch_matvec_bf16(job.isa, w13_e, c0, c1, job.shape.hidden, x_bf16_ptr,
                                             nt, gu_tmp, chunk_cols);
                    } else {
                        dispatch_matvec_f32(job.isa, w13_e, c0, c1, job.shape.hidden, x_f32_ptr, nt,
                                            gu_tmp, chunk_cols);
                    }
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* g_src = gu_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        apply_up_act_row(act_mode, g_src, nullptr, chunk_cols, dst);
                    }
                } else if (job.host_expert.gate_up == kernels::GateUpLayout::interleaved) {
                    const int gu_rows = 2 * chunk_cols;
                    if (is_bf16_path) {
                        dispatch_matvec_bf16(job.isa, w13_e, 2 * c0, 2 * c1, job.shape.hidden,
                                             x_bf16_ptr, nt, gu_tmp, gu_rows);
                    } else {
                        dispatch_matvec_f32(job.isa, w13_e, 2 * c0, 2 * c1, job.shape.hidden,
                                            x_f32_ptr, nt, gu_tmp, gu_rows);
                    }
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* src = gu_tmp + static_cast<std::size_t>(t) * gu_rows;
                        apply_up_act_row(act_mode, src, nullptr, chunk_cols, dst);
                    }
                } else {
                    float* g_tmp = gu_tmp;
                    float* u_tmp = gu_tmp + static_cast<std::size_t>(k_spill_tile_nt) * chunk_cols;
                    if (is_bf16_path) {
                        dispatch_matvec_bf16(job.isa, w13_e, c0, c1, job.shape.hidden, x_bf16_ptr,
                                             nt, g_tmp, chunk_cols);
                        dispatch_matvec_bf16(job.isa, w13_e, job.shape.inter + c0,
                                             job.shape.inter + c1, job.shape.hidden, x_bf16_ptr, nt,
                                             u_tmp, chunk_cols);
                    } else {
                        dispatch_matvec_f32(job.isa, w13_e, c0, c1, job.shape.hidden, x_f32_ptr, nt,
                                            g_tmp, chunk_cols);
                        dispatch_matvec_f32(job.isa, w13_e, job.shape.inter + c0,
                                            job.shape.inter + c1, job.shape.hidden, x_f32_ptr, nt,
                                            u_tmp, chunk_cols);
                    }
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* g_src = g_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        const float* u_src = u_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        apply_up_act_row(act_mode, g_src, u_src, chunk_cols, dst);
                    }
                }
            }
        }

        if (st.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const bool is_bf16_path =
                (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);
            if (is_bf16_path) {
                for (int p = 0; p < st.pair_count; ++p) {
                    const int pid = st.pair_indices[p];
                    const float* src =
                        act_f32_all.as<float>() + static_cast<std::size_t>(pid) * job.shape.inter;
                    convert_row_bf16(src, job.shape.inter,
                                     act_bf16_all.as<uint16_t>() +
                                         static_cast<std::size_t>(pid) * job.shape.inter);
                }
            }
            st.ready.store(1, std::memory_order_release);
        }
    }

    void run_down_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        const ExpertEpochState& st = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = st.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts,
                     "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w2 != nullptr, "ExpertPool: null host w2 pointer");

        const auto [r0, r1] = partition_rows_quarter_tail(job.shape.hidden, job.pd, part_idx);
        const int chunk_rows = r1 - r0;
        if (chunk_rows <= 0) return;
        const int i_blocks = job.shape.inter / k_mxfp4_qk;
        const std::size_t row_bytes = static_cast<std::size_t>(i_blocks) * k_mxfp4_block_bytes;
        const auto* w2_e = static_cast<const uint8_t*>(job.host_expert.w2) +
                           static_cast<std::size_t>(e) * job.w2_stride_bytes;
        const uint8_t* warm_ptr = w2_e + static_cast<std::size_t>(r0) * row_bytes;
        const std::size_t warm_bytes = static_cast<std::size_t>(chunk_rows) * row_bytes;

        if (!detail::warm_down_until_ready(warm_ptr, warm_bytes, st.ready, done_line.epoch_abort)) {
            return;
        }

        WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
        const bool is_bf16_path =
            (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);
        float* d_tmp = ws.temp_down_buf.as<float>();

        for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
            const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
            if (nt == 1) {
                const int pid = st.pair_indices[p0];
                float* dst =
                    job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden + r0;
                if (is_bf16_path) {
                    const uint16_t* a_ptr = act_bf16_all.as<uint16_t>() +
                                            static_cast<std::size_t>(pid) * job.shape.inter;
                    dispatch_matvec_bf16(job.isa, w2_e, r0, r1, job.shape.inter, a_ptr, 1, dst,
                                         chunk_rows);
                } else {
                    const float* a_ptr = act_f32_all.as<float>() +
                                         static_cast<std::size_t>(pid) * job.shape.inter;
                    dispatch_matvec_f32(job.isa, w2_e, r0, r1, job.shape.inter, a_ptr, 1, dst,
                                        chunk_rows);
                }
                continue;
            }
            if (is_bf16_path) {
                auto* a_tile = ws.x_bf16_buf.as<uint16_t>();
                for (int t = 0; t < nt; ++t) {
                    const int pid = st.pair_indices[p0 + t];
                    std::memcpy(a_tile + static_cast<std::size_t>(t) * job.shape.inter,
                                act_bf16_all.as<uint16_t>() +
                                    static_cast<std::size_t>(pid) * job.shape.inter,
                                static_cast<std::size_t>(job.shape.inter) * sizeof(uint16_t));
                }
                dispatch_matvec_bf16(job.isa, w2_e, r0, r1, job.shape.inter, a_tile, nt, d_tmp,
                                     chunk_rows);
            } else {
                auto* a_tile = ws.x_f32_buf.as<float>();
                for (int t = 0; t < nt; ++t) {
                    const int pid = st.pair_indices[p0 + t];
                    std::memcpy(a_tile + static_cast<std::size_t>(t) * job.shape.inter,
                                act_f32_all.as<float>() +
                                    static_cast<std::size_t>(pid) * job.shape.inter,
                                static_cast<std::size_t>(job.shape.inter) * sizeof(float));
                }
                dispatch_matvec_f32(job.isa, w2_e, r0, r1, job.shape.inter, a_tile, nt, d_tmp,
                                    chunk_rows);
            }
            for (int t = 0; t < nt; ++t) {
                const int pid = st.pair_indices[p0 + t];
                float* dst =
                    job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden + r0;
                std::memcpy(dst, d_tmp + static_cast<std::size_t>(t) * chunk_rows,
                            static_cast<std::size_t>(chunk_rows) * sizeof(float));
            }
        }
    }

    void execute_epoch(int worker_idx) {
        const EpochJob& job = job_line.job;
        const int gu_total = job.n_missed * job.pg;
        for (;;) {
            if (done_line.epoch_abort.load(std::memory_order_acquire) != 0) return;
            const int task = ticket_line.next_task.fetch_add(1, std::memory_order_relaxed);
            if (task >= job.total_tasks) return;
            if (task < gu_total) {
                run_gate_up_task(worker_idx, task / job.pg, task % job.pg);
            } else {
                const int d_task = task - gu_total;
                run_down_task(worker_idx, d_task / job.pd, d_task % job.pd);
            }
        }
    }

    void worker_loop(int worker_idx) {
        uint64_t seen_gen = 0;
        for (;;) {
            uint64_t cur = wake_line.generation.load(std::memory_order_acquire);
            if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                    os::cpu_relax();
                    cur = wake_line.generation.load(std::memory_order_acquire);
                    if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) break;
                }
                if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                    const auto deadline = std::chrono::steady_clock::now() +
                                          std::chrono::microseconds(k_worker_spin_us);
                    while (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                        for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                            os::cpu_relax();
                            cur = wake_line.generation.load(std::memory_order_acquire);
                            if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) {
                                break;
                            }
                        }
                        if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) {
                            break;
                        }
                        if (std::chrono::steady_clock::now() >= deadline) break;
                    }
                }
            }
            if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                std::unique_lock lk(sleep_sync.mu);
                wake_line.sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                sleep_sync.cv_work.wait(lk, [&] {
                    return wake_line.generation.load(std::memory_order_seq_cst) != seen_gen ||
                           wake_line.stop.load(std::memory_order_seq_cst);
                });
                wake_line.sleeping_workers.fetch_sub(1, std::memory_order_acq_rel);
                cur = wake_line.generation.load(std::memory_order_acquire);
            }
            if (wake_line.stop.load(std::memory_order_acquire) && cur == seen_gen) return;
            seen_gen = cur;

            struct ActiveGuard {
                Impl* self;
                uint64_t gen;
                ~ActiveGuard() noexcept {
                    if (self->done_line.remaining_workers.fetch_sub(1, std::memory_order_acq_rel) ==
                        1) {
                        self->done_line.done_generation.store(gen, std::memory_order_seq_cst);
                        if (self->done_line.caller_sleeping.load(std::memory_order_seq_cst)) {
                            {
                                std::lock_guard lk(self->sleep_sync.mu);
                            }
                            self->sleep_sync.cv_done.notify_one();
                        }
                    }
                }
            } guard{this, cur};

            try {
                execute_epoch(worker_idx);
            } catch (...) {
                {
                    std::lock_guard elk(err_mu);
                    if (!epoch_err) epoch_err = std::current_exception();
                }
                done_line.epoch_abort.store(1, std::memory_order_release);
            }
        }
    }
};

ExpertPool::ExpertPool(const ExpertPoolPlan& plan, int max_hidden, int max_inter,
                       int max_decode_rows, int max_top_k, std::optional<CpuMoeIsa> forced_isa)
    : impl_(std::make_unique<Impl>(plan, max_hidden, max_inter, max_decode_rows, max_top_k,
                                   forced_isa)) {}

ExpertPool::~ExpertPool() noexcept = default;

int ExpertPool::worker_count() const noexcept { return impl_->worker_count; }

CpuMoeIsa ExpertPool::active_isa(int rows) const noexcept { return impl_->resolve_isa(rows); }

void ExpertPool::run_layer(const kernels::Expert& host_expert, const kernels::MoeShape& shape,
                           std::size_t w13_stride_bytes, std::size_t w2_stride_bytes, int rows,
                           std::span<const int32_t> ids_host, std::span<const float> x_host,
                           std::span<float> out_host) {
    if (rows <= 0) return;
    SEPPIA_CHECK(rows <= impl_->max_decode_rows, "ExpertPool::run_layer: rows exceeds capacity");
    SEPPIA_CHECK(shape.hidden > 0 && shape.hidden <= impl_->max_hidden &&
                     (shape.hidden % k_mxfp4_qk) == 0,
                 "ExpertPool::run_layer: invalid hidden dim");
    SEPPIA_CHECK(shape.inter > 0 && shape.inter <= impl_->max_inter &&
                     (shape.inter % k_mxfp4_qk) == 0,
                 "ExpertPool::run_layer: invalid inter dim");
    SEPPIA_CHECK(shape.top_k > 0 && rows * shape.top_k <= impl_->max_pairs,
                 "ExpertPool::run_layer: rows * top_k exceeds capacity");
    SEPPIA_CHECK(host_expert.w13_format == kernels::ExpertFormat::mxfp4 &&
                     host_expert.w2_format == kernels::ExpertFormat::mxfp4 &&
                     host_expert.w13_layout == kernels::ExpertLayout::row_major &&
                     host_expert.w2_layout == kernels::ExpertLayout::row_major,
                 "ExpertPool::run_layer: only MXFP4 row_major supported");
    SEPPIA_CHECK(kernels::is_supported_moe_act_layout(host_expert.gate_up, shape.act),
                 "ExpertPool::run_layer: unsupported gate_up/act combination");

    const std::size_t total_pairs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(shape.top_k);
    SEPPIA_CHECK(ids_host.size() >= total_pairs, "ExpertPool::run_layer: ids_host too small");
    SEPPIA_CHECK(x_host.size() >= static_cast<std::size_t>(rows) * shape.hidden,
                 "ExpertPool::run_layer: x_host too small");
    SEPPIA_CHECK(out_host.size() >= total_pairs * shape.hidden,
                 "ExpertPool::run_layer: out_host too small");

    int n_missed = 0;
    std::array<uint8_t, k_spill_max_decode_rows> row_needed{};
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < shape.top_k; ++k) {
            const int pid = r * shape.top_k + k;
            const int32_t e = ids_host[static_cast<std::size_t>(pid)];
            if (e < 0) continue;
            row_needed[static_cast<std::size_t>(r)] = 1;
            int found = -1;
            for (int m = 0; m < n_missed; ++m) {
                if (impl_->expert_states[static_cast<std::size_t>(m)].expert_id == e) {
                    found = m;
                    break;
                }
            }
            if (found < 0) {
                found = n_missed++;
                ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(found)];
                st.expert_id = e;
                st.pair_count = 0;
            }
            ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(found)];
            SEPPIA_CHECK(st.pair_count < k_spill_max_decode_rows,
                         "ExpertPool::run_layer: expert pair count overflow");
            st.pair_indices[st.pair_count] = pid;
            st.row_indices[st.pair_count] = r;
            ++st.pair_count;
        }
    }
    if (n_missed == 0) return;

    const CpuMoeIsa isa = impl_->resolve_isa(rows);
    const bool is_bf16_path = (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::scalar);
    if (is_bf16_path) {
        for (int r = 0; r < rows; ++r) {
            if (row_needed[static_cast<std::size_t>(r)] == 0) continue;
            const float* src = x_host.data() + static_cast<std::size_t>(r) * shape.hidden;
            convert_row_bf16(src, shape.hidden,
                             impl_->x_bf16_all.as<uint16_t>() +
                                 static_cast<std::size_t>(r) * shape.hidden);
        }
    }

    const int active_threads = impl_->worker_count + 1;
    const int pg = std::clamp(std::max(1, (active_threads * 2 + n_missed - 1) / n_missed), 1,
                              std::max(1, shape.inter / 16));
    const int pd = std::clamp(std::max(1, (active_threads * 2 + n_missed - 1) / n_missed), 1,
                              std::max(1, shape.hidden / 16));
    for (int m = 0; m < n_missed; ++m) {
        ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(m)];
        st.gu_left.store(pg, std::memory_order_relaxed);
        st.ready.store(0, std::memory_order_relaxed);
    }

    const bool use_avx2_act =
        (isa != CpuMoeIsa::scalar) && impl_->features.has_avx2 && impl_->features.has_fma;
    impl_->job_line.job = Impl::EpochJob{
        .host_expert = host_expert,
        .shape = shape,
        .w13_stride_bytes = w13_stride_bytes,
        .w2_stride_bytes = w2_stride_bytes,
        .rows = rows,
        .n_missed = n_missed,
        .pg = pg,
        .pd = pd,
        .total_tasks = n_missed * (pg + pd),
        .isa = isa,
        .use_avx2_act = use_avx2_act,
        .x_host = x_host.data(),
        .out_host = out_host.data(),
    };
    impl_->ticket_line.next_task.store(0, std::memory_order_relaxed);
    impl_->done_line.epoch_abort.store(0, std::memory_order_relaxed);
    impl_->epoch_err = nullptr;
    impl_->done_line.remaining_workers.store(impl_->worker_count, std::memory_order_relaxed);

    const uint64_t next_gen = impl_->wake_line.generation.load(std::memory_order_relaxed) + 1u;
    impl_->wake_line.generation.store(next_gen, std::memory_order_seq_cst);
    if (impl_->wake_line.sleeping_workers.load(std::memory_order_seq_cst) != 0u) {
        {
            std::lock_guard lk(impl_->sleep_sync.mu);
        }
        impl_->sleep_sync.cv_work.notify_all();
    }

    try {
        impl_->execute_epoch(impl_->worker_count);
    } catch (...) {
        {
            std::lock_guard elk(impl_->err_mu);
            if (!impl_->epoch_err) impl_->epoch_err = std::current_exception();
        }
        impl_->done_line.epoch_abort.store(1, std::memory_order_release);
    }

    if (impl_->done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
        for (int sp = 0; sp < k_spin_check_stride; ++sp) {
            os::cpu_relax();
            if (impl_->done_line.done_generation.load(std::memory_order_acquire) == next_gen) {
                break;
            }
        }
        if (impl_->done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::microseconds(k_caller_spin_us);
            while (impl_->done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
                for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                    os::cpu_relax();
                    if (impl_->done_line.done_generation.load(std::memory_order_acquire) ==
                        next_gen) {
                        break;
                    }
                }
                if (impl_->done_line.done_generation.load(std::memory_order_acquire) == next_gen) {
                    break;
                }
                if (std::chrono::steady_clock::now() >= deadline) break;
            }
        }
        if (impl_->done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
            std::unique_lock lk(impl_->sleep_sync.mu);
            impl_->done_line.caller_sleeping.store(true, std::memory_order_seq_cst);
            impl_->sleep_sync.cv_done.wait(lk, [&] {
                return impl_->done_line.done_generation.load(std::memory_order_seq_cst) == next_gen;
            });
            impl_->done_line.caller_sleeping.store(false, std::memory_order_release);
        }
    }
    if (impl_->epoch_err) std::rethrow_exception(impl_->epoch_err);
}

}  // namespace seppia::models
