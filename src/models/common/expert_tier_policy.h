#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <vector>

namespace seppia::models {

inline constexpr double k_ema_decay_short = 0.9785720620877001;
inline constexpr double k_ema_decay_long = 0.9999653432599562;
inline constexpr uint64_t k_min_profile_tokens = 256;
inline constexpr uint32_t k_max_profile_layers = 512;
inline constexpr uint32_t k_max_profile_experts = 4096;

enum class SwapState : uint8_t {
    idle = 0,
    usage_in_flight = 1,
    demote_copy = 2,
    promote_copy = 3,
    finalize = 4,
};

struct ExpertSwapCandidate {
    int layer = 0;
    int promote_expert = -1;
    int demote_expert = -1;
    int active_rows = 0;
    float score_delta = 0.0f;
};

struct SizeClassFloorInput {
    int layer = 0;
    uint16_t size_class_id = 0;
    std::size_t slab_bytes = 0;
    int max_extra_slots = 0;
};

struct ExpertUsageProfile {
    uint64_t model_hash = 0;
    uint64_t total_tokens = 0;
    std::vector<std::vector<float>> scores;
};

class ExpertTierPolicy {
  public:
    ExpertTierPolicy() = default;
    explicit ExpertTierPolicy(std::span<const int> experts_per_layer, uint64_t model_hash = 0);

    ExpertTierPolicy(const ExpertTierPolicy&) = delete;
    ExpertTierPolicy& operator=(const ExpertTierPolicy&) = delete;

    void reset(std::span<const int> experts_per_layer, uint64_t model_hash = 0);
    void record_hits(int layer, std::span<const int32_t> expert_ids, uint64_t tokens = 1);
    float combined_score(int layer, int expert) const;
    uint64_t total_tokens() const noexcept;

    std::vector<ExpertSwapCandidate> select_swaps(int layer,
                                                  std::span<const uint8_t> is_resident,
                                                  int max_swaps,
                                                  int active_rows = 1) const;

    SwapState swap_state() const noexcept;
    bool try_begin_swap();
    bool advance_swap(SwapState expected, SwapState next);
    void unwind_swap() noexcept;

    bool begin_vmm_reclaim();
    void end_vmm_reclaim() noexcept;
    bool is_vmm_reclaim_active() const noexcept;

    ExpertUsageProfile snapshot_profile() const;
    void apply_profile(const ExpertUsageProfile& profile);

  private:
    struct LayerEma {
        std::vector<float> ema_short;
        std::vector<float> ema_long;
    };

    mutable std::mutex mu_;
    uint64_t model_hash_ = 0;
    uint64_t total_tokens_ = 0;
    std::vector<LayerEma> layers_;
    SwapState swap_state_ = SwapState::idle;
    bool vmm_reclaim_active_ = false;
};

std::vector<ExpertSwapCandidate> bus_by_rows(std::span<const ExpertSwapCandidate> candidates);

std::vector<int> compute_size_class_floor(std::span<const SizeClassFloorInput> layers,
                                          std::size_t budget_bytes);

bool save_usage_profile(const std::filesystem::path& path, const ExpertUsageProfile& profile);

ExpertUsageProfile load_usage_profile(const std::filesystem::path& path,
                                      uint64_t expected_model_hash,
                                      std::span<const int> expected_experts_per_layer = {});

}  // namespace seppia::models
