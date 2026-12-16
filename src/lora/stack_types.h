#pragma once

#include "core/gguf.h"
#include "core/safetensors.h"
#include "lora/lora.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::lora::detail {

struct SourceFile {
    std::unique_ptr<safetensors::File> st;
    std::unique_ptr<gguf::File> gf;

    SourceFile() noexcept = default;
    SourceFile(const SourceFile&) = delete;
    SourceFile& operator=(const SourceFile&) = delete;
    SourceFile(SourceFile&&) noexcept = default;
    SourceFile& operator=(SourceFile&&) noexcept = default;

    bool is_gguf() const noexcept { return gf != nullptr; }

    const std::filesystem::path& path() const noexcept { return gf ? gf->path() : st->path(); }

    std::vector<float> read_f32(std::string_view name) const {
        return gf ? gf->read_f32(name) : st->read_f32(name);
    }

    const std::byte* raw_bf16_if_exact(std::string_view name, int dr, int dc,
                                       bool swap_halves) const;
    std::vector<uint16_t> read_bf16_2d(std::string_view name, int sr, int sc, int dr, int dc,
                                       bool swap_halves) const;
};

struct Entry {
    std::size_t file_idx = 0;
    AdapterKind kind = AdapterKind::lora;
    int row_offset = 0;
    int out_rows = 0;
    int in_cols = 0;
    bool swap_up_halves = false;
    float alpha_scale = 1.0f;
    float strength = 1.0f;
    float scale = 0.0f;
    std::string dora_name;
    bool dora_input_axis = false;
    int dora_elems = 0;
    int rank = 0;
    int rank_in = 0;
    int a_experts = 0;
    int b_experts = 0;
    int r1 = 0;
    int c1 = 0;
    int r2 = 0;
    int c2 = 0;
    int loha_r1 = 0;
    int loha_r2 = 0;
    std::string t0;
    std::string t1;
    std::string t2;
    std::string t3;
    std::string t4;
    std::string t5;
    std::string t6;
};

struct BiasEntry {
    std::size_t file_idx = 0;
    std::string name;
    int row_offset = 0;
    int rows = 0;
    bool swap_halves = false;
    float strength = 1.0f;
};

struct ParsedAdapter {
    SourceFile source;
    std::vector<std::pair<std::string, Entry>> entries;
    std::vector<std::pair<std::string, BiasEntry>> bias_entries;
    FileStats stats;
    std::filesystem::path resolved_path;

    ParsedAdapter() noexcept = default;
    ParsedAdapter(const ParsedAdapter&) = delete;
    ParsedAdapter& operator=(const ParsedAdapter&) = delete;
    ParsedAdapter(ParsedAdapter&&) noexcept = default;
    ParsedAdapter& operator=(ParsedAdapter&&) noexcept = default;
};

std::unordered_map<std::string, const Linear*> build_linear_index(std::span<const Linear> linears);
ParsedAdapter parse_adapter_file(std::size_t file_idx, const File& file,
                                 const std::unordered_map<std::string, const Linear*>& by_key,
                                 const KeyPolicy& policy);
std::string join_samples(const std::vector<std::string>& samples);

}  // namespace seppia::lora::detail
