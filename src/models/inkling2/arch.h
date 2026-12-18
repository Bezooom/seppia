#pragma once

#include "core/math.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace seppia::models::inkling2 {

inline constexpr int k_layers = 24;
inline constexpr int k_loop_start = 6;
inline constexpr int k_loop_end = 18;
inline constexpr int k_loop_passes = 3;
inline constexpr int k_visits = 48;
inline constexpr int k_full_visits = 8;
inline constexpr int k_sliding_visits = 40;
inline constexpr int k_hidden = 2304;
inline constexpr int k_q_heads = 24;
inline constexpr int k_kv_heads = 8;
inline constexpr int k_head_dim = 128;
inline constexpr int k_kv_dim = k_kv_heads * k_head_dim;
inline constexpr int k_d_rel = 16;
inline constexpr int k_rel_extent = 1024;
inline constexpr int k_window = 1024;
inline constexpr int k_conv_k = 4;
inline constexpr int k_inter = 1152;
inline constexpr int k_experts = 128;
inline constexpr int k_top_k = 8;
inline constexpr int k_gate_rank = 64;
inline constexpr int k_block_layers = 6;
inline constexpr int k_vocab_padded = 201024;
inline constexpr int k_vocab_unpadded = 200058;
inline constexpr int k_logits_stride = math::align_up(k_vocab_unpadded, 16);
inline constexpr int k_num_taps = 4;
inline constexpr int32_t k_image_placeholder_token_id = 200054;
inline constexpr float k_default_spec_threshold = 0.8f;
inline constexpr float k_logit_softcap = 30.0f;
inline constexpr int k_page_tokens = 16;

inline constexpr std::array<int, 5> k_decode_widths = {1, 2, 4, 6, 8};
inline constexpr std::array<int, 4> k_verify_widths = {2, 4, 6, 8};
inline constexpr std::array<int, 3> k_tap_visits = {5, 23, 41};

constexpr bool is_full_layer(int layer) noexcept {
    return layer == 5 || layer == 11 || layer == 17 || layer == 23;
}

constexpr bool is_loop_layer(int layer) noexcept {
    return layer >= k_loop_start && layer < k_loop_end;
}

struct Visit {
    int layer = 0;
    int pass = 0;
};

inline constexpr std::array<Visit, k_visits> k_visit_plan = [] {
    std::array<Visit, k_visits> plan{};
    int v = 0;
    for (int l = 0; l < k_loop_start; ++l) plan[v++] = {l, 0};
    for (int p = 0; p < k_loop_passes; ++p) {
        for (int l = k_loop_start; l < k_loop_end; ++l) plan[v++] = {l, p};
    }
    for (int l = k_loop_end; l < k_layers; ++l) plan[v++] = {l, 0};
    return plan;
}();

inline constexpr std::array<int, k_visits> k_ring_index = [] {
    std::array<int, k_visits> out{};
    int next = 0;
    for (int v = 0; v < k_visits; ++v) {
        out[v] = is_full_layer(k_visit_plan[v].layer) ? -1 : next++;
    }
    return out;
}();

inline constexpr std::array<int, k_visits> k_full_index = [] {
    std::array<int, k_visits> out{};
    int next = 0;
    for (int v = 0; v < k_visits; ++v) {
        out[v] = is_full_layer(k_visit_plan[v].layer) ? next++ : -1;
    }
    return out;
}();

enum class Seg : int {
    q = 0,
    gate = 1,
    rel = 2,
    sink = 3,
    k = 4,
    v = 5,
    k_dyn = 6,
    v_dyn = 7,
    count = 8,
};

inline constexpr int k_num_segs = static_cast<int>(Seg::count);

constexpr int seg_index(Seg s) noexcept { return static_cast<int>(s); }

inline constexpr std::array<int, k_num_segs> k_seg_rows = {
    k_q_heads * k_head_dim,
    k_q_heads * k_head_dim,
    k_q_heads * k_d_rel,
    k_q_heads,
    k_kv_dim,
    k_kv_dim,
    k_kv_heads * k_conv_k,
    k_kv_heads * k_conv_k,
};

inline constexpr std::array<int, k_num_segs> k_seg_input = {0, 0, 0, 0, 1, 2, 1, 2};

inline constexpr std::array<int, k_num_segs + 1> k_seg_begin = [] {
    std::array<int, k_num_segs + 1> b{};
    for (int s = 0; s < k_num_segs; ++s) b[s + 1] = b[s] + k_seg_rows[s];
    return b;
}();

inline constexpr int k_proj_rows_sliding = k_seg_begin[seg_index(Seg::k_dyn)];
inline constexpr int k_proj_rows_full = k_seg_begin[k_num_segs];

constexpr int num_segs(bool full) noexcept { return full ? k_num_segs : seg_index(Seg::k_dyn); }
constexpr int proj_rows(bool full) noexcept { return full ? k_proj_rows_full : k_proj_rows_sliding; }

constexpr int width_slot(int m) noexcept {
    switch (m) {
        case 1: return 0;
        case 2: return 1;
        case 4: return 2;
        case 6: return 3;
        case 8: return 4;
        default: return -1;
    }
}

}
