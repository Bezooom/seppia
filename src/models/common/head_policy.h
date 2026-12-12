#pragma once

#include <cstdint>

namespace seppia::models {

enum class HeadPath : uint8_t {
    dense_logits = 0,
    pruned_argmax,
    pruned_topk,
    s8tc_q6k_topk,
};

struct HeadQuery {
    int m = 1;
    int top_k = 0;
    int pruned_max_m = 8;
    int pruned_max_k = 64;
    bool has_pruned = false;
    bool has_s8tc_q6k = false;
};

constexpr HeadPath select_head_path(const HeadQuery& q) noexcept {
    if (q.m <= 0 || q.top_k <= 0) return HeadPath::dense_logits;
    const bool pruned_ok =
        q.has_pruned && q.m <= q.pruned_max_m && q.top_k <= q.pruned_max_k;
    if (q.top_k == 1) {
        if (pruned_ok) return HeadPath::pruned_argmax;
        if (q.has_s8tc_q6k) return HeadPath::s8tc_q6k_topk;
        return HeadPath::dense_logits;
    }
    if (q.has_s8tc_q6k && q.m > 1) return HeadPath::s8tc_q6k_topk;
    if (pruned_ok) return HeadPath::pruned_topk;
    if (q.has_s8tc_q6k) return HeadPath::s8tc_q6k_topk;
    return HeadPath::dense_logits;
}

}  // namespace seppia::models
