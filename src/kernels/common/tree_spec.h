#pragma once

#include <cstdint>
#include <type_traits>

namespace seppia::kernels {

inline constexpr int k_max_tree_nodes = 8;
inline constexpr int k_max_tree_stack = 3;
inline constexpr int k_max_commit_tokens = 128;
inline constexpr int k_max_batch_tree_slots = 8;

struct TreeSpec {
    int8_t parent[k_max_tree_nodes];
    int8_t depth[k_max_tree_nodes];
    int8_t load_slot[k_max_tree_nodes];
    int8_t save_slot[k_max_tree_nodes];
    int8_t gdn_anc[k_max_tree_nodes][3];
    int8_t ple_anc[k_max_tree_nodes][3];
    uint8_t attn_mask[k_max_tree_nodes];
    uint8_t child_mask[k_max_tree_nodes];
    int32_t num_nodes;
    int32_t tokens[k_max_tree_nodes];
};

static_assert(std::is_trivially_copyable_v<TreeSpec>);
static_assert(!std::is_polymorphic_v<TreeSpec>);

struct TreeCommit {
    int32_t count;
    int16_t path[k_max_commit_tokens];
};

static_assert(std::is_trivially_copyable_v<TreeCommit>);
static_assert(!std::is_polymorphic_v<TreeCommit>);

struct alignas(4) SlotTreeCommit {
    int8_t count = 0;
    int8_t path[k_max_tree_nodes]{};
    int8_t pad[3]{};
};

static_assert(std::is_trivially_copyable_v<SlotTreeCommit>);
static_assert(!std::is_polymorphic_v<SlotTreeCommit>);
static_assert(sizeof(SlotTreeCommit) == 12);

inline constexpr TreeSpec make_linear_tree_spec(int num_nodes) noexcept {
    TreeSpec ts{};
    ts.num_nodes = num_nodes;
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        ts.parent[i] = static_cast<int8_t>(i - 1);
        ts.depth[i] = static_cast<int8_t>(i);
        ts.load_slot[i] = -1;
        ts.save_slot[i] = -1;
        ts.gdn_anc[i][0] = static_cast<int8_t>(i - 3);
        ts.gdn_anc[i][1] = static_cast<int8_t>(i - 2);
        ts.gdn_anc[i][2] = static_cast<int8_t>(i - 1);
        ts.ple_anc[i][0] = static_cast<int8_t>(i - 9);
        ts.ple_anc[i][1] = static_cast<int8_t>(i - 6);
        ts.ple_anc[i][2] = static_cast<int8_t>(i - 3);
        ts.attn_mask[i] = static_cast<uint8_t>((1u << (i + 1)) - 1u);
        ts.child_mask[i] =
            (i + 1 < num_nodes) ? static_cast<uint8_t>(1u << (i + 1)) : uint8_t{0};
    }
    return ts;
}

}  // namespace seppia::kernels
