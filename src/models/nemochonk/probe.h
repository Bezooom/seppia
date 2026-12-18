#pragma once

#include "core/gguf.h"
#include "models/common/registry.h"
#include "models/nemochonk/arch.h"

#include <filesystem>
#include <string_view>

namespace seppia::models::nemochonk {

ArchConfig parse_arch_json(const JsonProbeView& view);

ArchConfig parse_arch_gguf(const gguf::File& file, std::string_view pfx);

ArchConfig load_arch_config(const std::filesystem::path& model_path);

const Family& family() noexcept;

}  // namespace seppia::models::nemochonk
