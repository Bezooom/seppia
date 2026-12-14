#pragma once

#include "core/checkpoint.h"
#include "core/os.h"
#include "models/qwen4/arch.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::qwen4 {

struct PleParams {
    int layer_idx = k_ple_layer;
    int ngram_size = k_ple_ngram_size;
    int heads_per_ngram = k_ple_heads_per_ngram;
    int n_heads = k_ple_n_heads;
    int head_dim = k_ple_head_dim;
    int embed_dim = k_ple_embed_dim;
    int conv_k = k_ple_conv_k;
    int eos_token_id = 248044;
    int image_token_id = 248056;
    std::array<uint64_t, k_max_ple_ngram> multipliers{};
    std::array<uint32_t, k_max_ple_heads> head_vocab_sizes{};
    std::array<uint32_t, k_max_ple_heads> head_offsets{};
    uint64_t total_rows = 0;

    static PleParams from_config(const ModelConfig& cfg, uint64_t seed = 42, int ple_index = 0);
    static PleParams from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle);
};

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows) noexcept;

std::size_t storage_row_bytes(weights::Storage storage, int cols);

enum class PleIoMode : uint8_t {
    mmap,
    direct,
    ram,
};

struct PleCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t dedup_hits = 0;
    uint64_t disk_reads = 0;
};

PleIoMode select_ple_host_io_mode(std::size_t table_bytes) noexcept;
std::size_t select_ple_cache_bytes(std::size_t table_bytes,
                                   std::optional<std::size_t> requested);

class PleHostTable {
  public:
    PleHostTable() noexcept;
    ~PleHostTable() noexcept;
    PleHostTable(const PleHostTable&) = delete;
    PleHostTable& operator=(const PleHostTable&) = delete;
    PleHostTable(PleHostTable&& other) noexcept;
    PleHostTable& operator=(PleHostTable&& other) noexcept;

    bool load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle,
                          bool auto_prefault = true);

    bool loaded() const noexcept { return !shards_.empty(); }
    bool is_single_shard() const noexcept { return shards_.size() == 1; }
    PleIoMode io_mode() const noexcept { return io_mode_; }
    bool is_unbuffered_direct() const noexcept {
        return io_mode_ == PleIoMode::direct && is_unbuffered_direct_;
    }
    std::size_t total_bytes() const noexcept {
        return static_cast<std::size_t>(total_rows_) * row_bytes_;
    }
    void copy_all_shards_to(std::byte* dst);
    void adopt_external_contiguous(const std::byte* data) noexcept;
    bool enable_direct_io(std::size_t cache_bytes = 0) noexcept;
    bool has_ram_cache() const noexcept;
    std::size_t ram_cache_bytes() const noexcept;
    std::size_t ram_cache_slots() const noexcept;
    PleCacheStats cache_stats() const noexcept;
    void start_prefault();
    const PleParams& params() const noexcept { return params_; }
    weights::Storage storage() const noexcept { return storage_; }
    float fp8_scale() const noexcept { return fp8_scale_; }
    std::size_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t total_rows() const noexcept { return total_rows_; }
    bool prefault_done() const noexcept { return prefaulter_.finished(); }
    std::size_t prefaulted_bytes() const noexcept { return prefaulter_.prefaulted_bytes(); }
    void stop_prefault() noexcept { prefaulter_.stop(); }

    void gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const;

  private:
    struct Shard {
        const std::byte* data = nullptr;
        uint64_t row_begin = 0;
        uint64_t row_count = 0;
        std::size_t file_index = 0;
        std::size_t file_offset = 0;
    };

    struct RamCache;
    const Shard* find_shard(uint64_t row) const noexcept;
    void gather_rows_direct(std::span<const int32_t> row_ids, std::byte* dst) const;

    PleParams params_{};
    weights::Storage storage_ = weights::Storage::bf16;
    float fp8_scale_ = 1.0f;
    std::size_t row_bytes_ = 0;
    uint64_t total_rows_ = 0;
    std::vector<os::MappedFile> owned_files_;
    std::vector<Shard> shards_;
    std::vector<std::size_t> direct_align_bytes_;
    std::size_t max_direct_align_bytes_ = 0;
    PleIoMode io_mode_ = PleIoMode::mmap;
    bool is_unbuffered_direct_ = false;
    std::unique_ptr<RamCache> ram_cache_;
    os::AsyncPrefaulter prefaulter_;
};

}  // namespace seppia::models::qwen4
