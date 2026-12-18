#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {

struct alignas(64) MoeBell {
    uint32_t ring_ticket = 0;
    uint32_t meta = 0;
    uint32_t pad0[14]{};
    uint32_t done_ticket = 0;
    uint32_t abort = 0;
    uint32_t pad1[14]{};
};

static_assert(sizeof(MoeBell) == 128 && alignof(MoeBell) == 64);
static_assert(offsetof(MoeBell, done_ticket) == 64);
static_assert(std::is_trivially_copyable_v<MoeBell>);

struct SpillRingArgs {
    int layer = 0;
    int rows = 0;
    int top_k = 0;
    int hidden = 0;
    int experts = 0;
    const int32_t* slot_table_dev = nullptr;
    const int32_t* ids_dev = nullptr;
    int32_t* remapped_ids_dev = nullptr;
    int32_t* log_dst_dev = nullptr;
    const uint16_t* x_bf16_dev = nullptr;
    uint32_t* seq_dev = nullptr;
    MoeBell* bell_dev = nullptr;
    int32_t* ids_host_dev = nullptr;
    float* x_host_dev = nullptr;
};
static_assert(std::is_trivially_copyable_v<SpillRingArgs>);

struct SpillMergeArgs {
    int rows = 0;
    int top_k = 0;
    int hidden = 0;
    int experts = 0;
    bool is_per_slot_output = false;
    const int32_t* slot_table_dev = nullptr;
    const int32_t* ids_dev = nullptr;
    const float* wts_dev = nullptr;
    const uint32_t* seq_dev = nullptr;
    uint32_t* merge_state_dev = nullptr;
    const MoeBell* bell_dev = nullptr;
    const float* out_host_dev = nullptr;
    float* out_f32_dev = nullptr;
    const void* prefetch_ptr = nullptr;
    std::size_t prefetch_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<SpillMergeArgs>);

void launch_spill_ring(const SpillRingArgs& args, Stream stream, bool enable_pdl = false);
void launch_spill_merge(const SpillMergeArgs& args, Stream stream, bool enable_pdl = false);

}  // namespace seppia::kernels::moe
