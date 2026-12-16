#pragma once

#include <cstdint>
#include <type_traits>

namespace seppia::kernels {

inline constexpr int k_max_active_slots = 64;
inline constexpr int k_max_spec_verify_rows = 128;

enum class SlotError : uint8_t {
    none = 0,
    invalid_logits = 1,
};

struct SlotInput {
    int32_t slot_id = -1;
    int32_t token_id = 0;
    int32_t seq_tokens = 0;
    int32_t new_page_id = -1;
    int32_t new_logical_page = -1;
    int32_t draft_tokens = 0;
    int32_t offset_rows = 0;
};

static_assert(std::is_trivially_copyable_v<SlotInput>);
static_assert(!std::is_polymorphic_v<SlotInput>);

}  // namespace seppia::kernels
