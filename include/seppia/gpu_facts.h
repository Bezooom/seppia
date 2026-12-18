#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::gpu {

struct Facts {
    std::array<char, 128> name{};
    int cc_major = 0;
    int cc_minor = 0;
    int sms = 0;
    int smem_per_sm_bytes = 0;
    int smem_block_bytes = 0;
    int smem_block_optin_bytes = 0;
    int sm_clock_khz = 0;
    int cuda_toolkit_version = 0;
    int cuda_runtime_version = 0;
    int cuda_driver_version = 0;
    std::size_t l2_bytes = 0;
    std::size_t persisting_l2_max_bytes = 0;
    std::size_t access_policy_max_window_bytes = 0;
    std::size_t vram_bytes = 0;
    std::size_t mem_bw_gbps = 0;
    bool has_fp8 = false;
    bool has_clusters = false;
    bool has_pdl = false;
    bool has_l2_hints_compiled = false;
    bool has_l2_evict_first = false;
    bool has_coop_launch = false;
    bool has_graph_conditionals = false;
    bool has_block_scaled_mma = false;

    constexpr int cc() const noexcept { return cc_major * 10 + cc_minor; }
};

enum class AttnPath : uint8_t { atomic_reduce, cluster_reduce };
enum class DenseM1Path : uint8_t { auto_pick, cuda_core, tensor_core };
enum class DenseMmaPath : uint8_t { bf16_dequant, block_scaled_120a };
enum class MoeDownPath : uint8_t { fused_persistent, split_k };
enum class MoeMmaPath : uint8_t { bf16_dequant, block_scaled_120a };
enum class PrefillGemmPath : uint8_t { heuristic, pinned_algo };
enum class SlidingPrefillPath : uint8_t { whole_chunk, split_1024_l2 };
enum class GatesRouterPath : uint8_t { coop_grid, non_coop, cluster_reduce };
enum class L2HintMode : uint8_t { off, evict_first };
enum class L2PersistMode : uint8_t { off, active_state };
enum class PdlMode : uint8_t { off, on };
enum class VisionFormat : uint8_t { auto_pick, bf16, fp8, mxfp8, int8, nvfp4, int4 };
enum class VisionMode : uint8_t { off, resident, dynamic };

struct Paths {
    AttnPath attn = AttnPath::atomic_reduce;
    DenseM1Path dense_m1 = DenseM1Path::auto_pick;
    DenseMmaPath dense_mma = DenseMmaPath::bf16_dequant;
    MoeDownPath moe_down_nvfp4 = MoeDownPath::split_k;
    MoeDownPath moe_down_mxfp8 = MoeDownPath::fused_persistent;
    MoeMmaPath moe_mma = MoeMmaPath::bf16_dequant;
    PrefillGemmPath prefill_gemm = PrefillGemmPath::heuristic;
    SlidingPrefillPath sliding_prefill = SlidingPrefillPath::whole_chunk;
    GatesRouterPath gates_router = GatesRouterPath::non_coop;
    L2HintMode l2_hints = L2HintMode::off;
    L2PersistMode l2_persist = L2PersistMode::off;
    PdlMode pdl = PdlMode::off;

    constexpr bool operator==(const Paths&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<Facts>);
static_assert(std::is_trivially_copyable_v<Paths>);

}  // namespace seppia::gpu
