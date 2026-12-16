#pragma once

#include "core/checkpoint.h"
#include "models/common/host_table.h"
#include "models/deepseek/arch.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace seppia::models::deepseek {

struct EngramHashConfig {
    int layer_id = 1;
    int vocab_size = k_vocab_size;
    int max_ngram_size = k_engram_max_ngram;
    int heads_per_ngram = k_engram_heads_per_ngram;
    int head_dim = k_engram_head_dim;
    int vocab_base = k_engram_vocab_base;
    int32_t pad_token_id = k_pad_token_id;
    int32_t image_token_id = k_image_token_id;
    int layer_ordinal = 0;
};

struct EngramParams {
    EngramHashConfig cfg{};
    int total_heads = k_engram_total_heads;
    int32_t compressed_vocab_size = 0;
    int32_t compressed_pad_id = 0;
    std::vector<int32_t> compressed_vocab;
    std::array<uint64_t, k_engram_max_ngram> multipliers{};
    std::array<uint64_t, k_engram_total_heads> head_primes{};
    std::array<uint64_t, k_engram_total_heads> head_offsets{};
    uint64_t total_rows = 0;

    static EngramParams build(const EngramHashConfig& cfg,
                              std::span<const std::string> vocab_pieces = {});

    static EngramParams from_bundle(const EngramHashConfig& cfg, const checkpoint::Bundle& bundle,
                                    std::span<const std::string> vocab_pieces = {});
};

std::vector<uint64_t> compute_engram_primes(int vocab_base, int count);

std::array<uint64_t, k_engram_max_ngram> compute_engram_multipliers(int layer_id,
                                                                    int compressed_vocab_size);

void hash_engram_tokens(const EngramParams& params, std::span<const int32_t> tokens,
                        std::span<const int32_t> prev_tokens, std::span<uint64_t> out_rows) noexcept;

std::size_t engram_storage_row_bytes(weights::Storage storage, int head_dim = k_engram_head_dim);

class EngramHostTable {
  public:
    EngramHostTable() noexcept = default;
    ~EngramHostTable() noexcept = default;
    EngramHostTable(const EngramHostTable&) = delete;
    EngramHostTable& operator=(const EngramHostTable&) = delete;
    EngramHostTable(EngramHostTable&&) noexcept = default;
    EngramHostTable& operator=(EngramHostTable&&) noexcept = default;

    bool load_from_shards(const EngramParams& params, const checkpoint::Bundle& bundle,
                          std::span<const std::string> shard_names, bool auto_prefault = false);

    void bind_memory_view(const EngramParams& params, const std::byte* data, uint64_t row_count,
                          weights::Storage storage);

    bool loaded() const noexcept { return table_.loaded(); }
    HostTableIoMode io_mode() const noexcept { return table_.io_mode(); }
    bool is_unbuffered_direct() const noexcept { return table_.is_unbuffered_direct(); }
    std::size_t row_bytes() const noexcept { return table_.row_bytes(); }
    uint64_t total_rows() const noexcept { return table_.total_rows(); }
    std::size_t total_bytes() const noexcept { return table_.total_bytes(); }
    weights::Storage storage() const noexcept { return storage_; }
    const EngramParams& params() const noexcept { return params_; }
    const HostTable& host_table() const noexcept { return table_; }

    bool enable_direct_io(std::size_t cache_bytes = 0) noexcept {
        return table_.enable_direct_io(cache_bytes, "engram_cache_alloc_failed");
    }
    bool has_ram_cache() const noexcept { return table_.has_ram_cache(); }
    std::size_t ram_cache_bytes() const noexcept { return table_.ram_cache_bytes(); }
    std::size_t ram_cache_slots() const noexcept { return table_.ram_cache_slots(); }
    HostTableCacheStats cache_stats() const noexcept { return table_.cache_stats(); }
    void stop_prefault() noexcept { table_.stop_prefault(); }

    void gather_rows(std::span<const uint64_t> row_ids, std::byte* dst) const {
        table_.gather_rows_u64(row_ids, dst);
    }

  private:
    EngramParams params_{};
    weights::Storage storage_ = weights::Storage::fp8_e8m0;
    HostTable table_;
};

}  // namespace seppia::models::deepseek
