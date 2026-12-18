#pragma once

#include "models/nemochonk/internal.h"

namespace seppia::models::nemochonk {

void clear_slot_gdp_state(State& st, const ArchConfig& arch, int slot_id, Stream stream);

void copy_slot_gdp_state(State& st, const ArchConfig& arch, int dst_slot, int src_slot,
                         Stream stream);

std::size_t slot_gdp_bytes(const ArchConfig& arch) noexcept;

}  // namespace seppia::models::nemochonk
